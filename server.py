#!/usr/bin/env python3
"""
Aii local search service.

Free web search for Aii's time-sensitive path, backed by the `ddgs` library
(which aggregates Google, Bing, DuckDuckGo, Brave and Yandex). Zero paid API
calls, which is the entire point: OpenRouter's hosted web_search is $0.005 per
request, and every "who is the current X" question would burn credit.

Design constraints that come from being called from a chat request:

  - Never 500. This runs on the hot path for time-sensitive queries, and a
    search failure must degrade to a normal parametric answer, not take down a
    chat turn. Every backend call is wrapped and returns [] on failure.
  - Never block for long. 8s is the per-call ceiling, and Aii gives this a 5s
    client timeout on top, so the worst case is bounded twice over.
  - Never hammer. 30 requests/minute across all clients, and a 10-minute
    result cache. The upstreams are public scrapers with rate limits of their
    own; a burst from here becomes their outage.

Endpoints:
  GET  /health          liveness plus uptime
  POST /search          {"query": str, "max_results": int = 5, "kind": "text"|"news"}
  POST /search/batch    {"queries": [str], "max_results": int, "kind": str}
"""

import functools
import hashlib
import ipaddress
import json
import logging
import os
import socket
import sqlite3
import threading
import uuid
import time
from collections import deque
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

SEARCH_TIMEOUT_S = float(os.environ.get("PYSEARCH_TIMEOUT", "8"))
CACHE_TTL_S = float(os.environ.get("PYSEARCH_CACHE_TTL", "600"))  # 10 minutes
RATE_LIMIT_PER_MIN = int(os.environ.get("PYSEARCH_RATE_LIMIT", "30"))
MAX_RESULTS_CAP = 10

# --------------------------------------------------------------------------
# Article extraction (/fetch)
# --------------------------------------------------------------------------
#
# DDGS gives 100-200 chars of teaser per result. For a live story that teaser
# is often the lede and nothing more — enough to identify the story, not enough
# to answer "what happened". Trafilatura pulls the body out of the page.
#
# The body is cached in the same search_cache table the Go side uses for search
# results, keyed by a "fetch|" prefix so the two key spaces cannot collide: the
# Go side writes bare SHA-256 hex, which never contains a pipe.
#
# TTL is deliberately 30 minutes, the same as search results, and NOT the 24h
# that reads as the natural choice for a document. These extractions are only
# ever requested for queries isTimeSensitive flagged, which are by definition
# live events — an article body is stable but the situation in it is not, and a
# 24h-old cached story about a dispute in progress is the same staleness bug as
# an over-long answer cache, one layer down.

DB_PATH = os.environ.get(
    "PYSEARCH_DB",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "search_cache.db"),
)
FETCH_CACHE_TTL_MIN = int(os.environ.get("FETCH_CACHE_TTL_MIN", "30"))
FETCH_MAX_CHARS_CAP = 20000

# An extraction shorter than this is not an article. Measured against real DDGS
# results: a good news page yields ~2800 chars, a blocked page yields 0, and a
# paywalled listing page yields a few hundred chars of subscription
# navigation. Without a floor those two failure shapes are indistinguishable
# from a short but real article.
FETCH_MIN_CHARS = 250

# Pages behind a paywall or a JS wall extract to their own marketing. Handing
# that to the model as retrieved context is worse than handing it the DDGS
# snippet: the snippet at least contains the fact. Checked only against the
# opening of the extraction, because a long real article can legitimately
# contain the word "subscribe" somewhere in its body.
FETCH_BOILERPLATE_MARKERS = (
    "sign in to unlock",
    "sign up to continue",
    "member-only benefits",
    "member only benefits",
    "you don't have any active subscription",
    "you do not have any active subscription",
    "subscribe to continue reading",
    "this content is for subscribers",
    "enable javascript to continue",
    "please log in to continue",
    "create an account to continue",
)


def _fetch_ttl():
    return timedelta(minutes=FETCH_CACHE_TTL_MIN)


def _fetch_cache_key(url):
    digest = hashlib.sha256(url.strip().encode("utf-8")).hexdigest()
    return "fetch|" + digest


def _db():
    """A short-lived connection to the shared cache.

    Opened per call rather than held open: this endpoint is called a handful of
    times per time-sensitive query and a module-level connection would have to
    be shared across FastAPI's worker threads. busy_timeout covers the window
    where the Go side holds the write lock — WAL allows one writer, and this
    process is now a second one.
    """
    conn = sqlite3.connect(DB_PATH, timeout=5.0)
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def _fetch_cache_get(url):
    try:
        with _db() as conn:
            row = conn.execute(
                "SELECT results_json FROM search_cache"
                " WHERE query_hash = ? AND kind = 'fetch'"
                " AND expires_at > CURRENT_TIMESTAMP",
                (_fetch_cache_key(url),),
            ).fetchone()
    except Exception as exc:
        # A missing table, a locked db, a moved file. Extraction still works
        # without the cache, so this is logged and treated as a miss.
        _log({"event": "fetch_cache_read_failed", "error": str(exc)[:200]})
        return None
    if not row:
        return None
    try:
        payload = json.loads(row[0])
        if isinstance(payload, list) and payload:
            return str(payload[0].get("text") or "")
    except Exception:
        return None
    return None


def _fetch_cache_put(url, text):
    if not text:
        # Never cache an empty extraction. "Blocked" and "not yet readable" are
        # both transient, and a cached empty result would suppress a retry for
        # the whole TTL.
        return
    expires = (datetime.now(timezone.utc) + _fetch_ttl()).strftime("%Y-%m-%d %H:%M:%S")
    payload = json.dumps([{"url": url, "text": text, "chars": len(text)}])
    try:
        with _db() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO search_cache"
                " (query_hash, query, kind, results_json, source, created_at, expires_at, hit_count)"
                " VALUES (?, ?, 'fetch', ?, 'trafilatura', CURRENT_TIMESTAMP, ?, 0)",
                (_fetch_cache_key(url), url, payload, expires),
            )
    except Exception as exc:
        _log({"event": "fetch_cache_write_failed", "error": str(exc)[:200]})


def _looks_like_boilerplate(text):
    head = text[:600].lower()
    return any(marker in head for marker in FETCH_BOILERPLATE_MARKERS)


def _reaches_private_network(url):
    """True if resolving this host yields a loopback, private or link-local IP.

    The scheme allowlist stops file:// but says nothing about where http://
    points, so /fetch would happily fetch http://169.254.169.254/ (the cloud
    metadata service) or any other service reachable from this container and
    hand the body back as "article text". The hostname is resolved rather than
    string-matched, because the attack is in the name: a host that resolves to
    127.0.0.1 looks like anything.

    Returns True when resolution itself fails — an unresolvable host cannot be
    fetched anyway, so refusing it costs nothing and keeps the caller's error
    path identical for both cases.

    Known gap, stated rather than hidden: this checks the address the host
    resolves to at check time, and trafilatura then opens its own connection
    that may follow a redirect. A host that answers with a 302 to 169.254.x is
    not caught here. Closing that needs the redirect chain inspected at
    connect time, which trafilatura does not expose.
    """
    from urllib.parse import urlparse

    try:
        host = urlparse(url).hostname
    except Exception:
        return True
    if not host:
        return True

    try:
        infos = socket.getaddrinfo(host, None)
    except Exception:
        return True

    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            return True
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return True
    return False


def _extract(url, max_chars):
    """Fetch one URL and return its article body, or "" if there isn't one.

    Returns "" rather than raising for every failure: an unreadable page is the
    normal case for a third of search results, and the caller's correct response
    to it is to fall back to the DDGS snippet it already has.
    """
    try:
        import trafilatura
    except Exception as exc:
        _log({"event": "trafilatura_import_failed", "error": str(exc)})
        return ""

    started = time.time()
    try:
        with _backend_lock:
            doc = trafilatura.fetch_url(url)
            if not doc:
                _log({"event": "fetch_blocked", "url": url[:200]})
                return ""
            text = trafilatura.extract(doc)
    except Exception as exc:
        _log({"event": "fetch_failed", "url": url[:200], "error": str(exc)[:200]})
        return ""

    if not text:
        _log({"event": "fetch_empty", "url": url[:200], "html": len(doc)})
        return ""

    if len(text) < FETCH_MIN_CHARS or _looks_like_boilerplate(text):
        # Logged and discarded rather than returned. Returning it would put
        # "Sign in to unlock member-only benefits!" in front of the model as
        # retrieved context for a question about a government policy dispute.
        _log(
            {
                "event": "fetch_rejected_low_quality",
                "url": url[:200],
                "chars": len(text),
                "boilerplate": _looks_like_boilerplate(text),
            }
        )
        return ""

    _log({"event": "fetch", "url": url[:200], "chars": len(text),
          "seconds": round(time.time() - started, 3)})
    return text[:max_chars]

LOG_PATH = os.environ.get(
    "PYSEARCH_LOG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "search.log")
)

BOOT = time.time()
app = FastAPI(title="aii-pysearch", version="1.0")

# The cache is a plain dict guarded by one lock rather than a TTL library. It
# holds at most a few hundred entries and the process is restarted with the
# box; anything more elaborate would be structure without a problem to solve.
_cache: dict = {}
_cache_lock = threading.Lock()

# One shared DDGS instance per call rather than a module-level singleton: the
# library holds per-instance state and reusing it across threads is not part of
# its contract. Calls are serialised by _backend_lock so we cannot end up with
# many concurrent scrapes from many chat requests.
_backend_lock = threading.Lock()

_rate_window = deque()
_rate_lock = threading.Lock()


def _log(event: dict) -> None:
    """Append one JSON line. Never raises — logging must not break a search."""
    try:
        event["ts"] = datetime.now(timezone.utc).isoformat()
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _configure_engine_logging() -> None:
    """Route search_engines' logging into search.log.

    The per-engine diagnostics in search_engines.py have always been written —
    `engine google: 0 results in 1.2s`, `multi_search ok=[bing] empty=[ddgs]`,
    one line per engine with its count and its latency. None of it was ever
    visible, because that module calls logging.getLogger("search_engines") and
    nothing attaches a handler to it or sets its level. Python's last-resort
    handler emits WARNING and above to stderr only, so:

      - every INFO line was discarded outright, which is all of them
      - the WARNING lines went to the uvicorn console, not to search.log,
        which is the file anyone reads when a query came back empty

    Verified before this change: `grep -c "engine google" search.log` was 0
    against a log with thousands of successful searches in it.

    The handler goes through _log rather than a plain StreamHandler so the
    per-engine lines land in the same JSON stream as everything else in this
    service, and so a broken engine cannot take the search service down by
    writing to a closed stream.
    """
    logger = logging.getLogger("search_engines")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if getattr(logger, "_aii_json_handler", False):
        return

    class _JSONLogHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            try:
                _log({
                    "event": "engine",
                    "level": record.levelname.lower(),
                    "logger": record.name,
                    "message": record.getMessage()[:400],
                })
            except Exception:  # noqa: BLE001 - logging must never break a search
                pass

    handler = _JSONLogHandler()
    handler._aii_json_handler = True
    logger.addHandler(handler)
    _log({"event": "engine_logging_configured", "level": "INFO", "sink": LOG_PATH})


_configure_engine_logging()


def _rate_ok() -> bool:
    """Sliding one-minute window. Returns False when the caller is over budget."""
    now = time.time()
    with _rate_lock:
        while _rate_window and now - _rate_window[0] > 60.0:
            _rate_window.popleft()
        if len(_rate_window) >= RATE_LIMIT_PER_MIN:
            return False
        _rate_window.append(now)
        return True


def _cache_key(query: str, kind: str) -> str:
    return hashlib.md5(f"{query.strip().lower()}|{kind}".encode()).hexdigest()


def _cache_get(key: str):
    with _cache_lock:
        hit = _cache.get(key)
        if hit is None:
            return None
        stored_at, payload = hit
        if time.time() - stored_at > CACHE_TTL_S:
            _cache.pop(key, None)
            return None
        return payload


def _cache_put(key: str, payload: list) -> None:
    with _cache_lock:
        _cache[key] = (time.time(), payload)


def _first_str(d: dict, *keys) -> str:
    """ddgs has changed result field names across versions (title/heading,
    href/url/link, body/snippet). Take the first that is present and non-empty
    rather than pinning one schema and breaking on upgrade."""
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _normalise(raw: list, kind: str) -> list:
    out = []
    now = datetime.now(timezone.utc).isoformat()
    for r in raw or []:
        if not isinstance(r, dict):
            continue
        out.append(
            {
                "title": _first_str(r, "title", "heading"),
                "url": _first_str(r, "href", "url", "link"),
                "snippet": _first_str(r, "body", "snippet", "description", "excerpt"),
                "source": _first_str(r, "source", "publisher", "site") or "web",
                "fetched_at": now,
            }
        )
    return out


def _search_once(query: str, max_results: int, kind: str) -> list:
    """One backend call. Returns [] on any failure — never raises."""
    try:
        from ddgs import DDGS
    except Exception as exc:  # library missing entirely
        _log({"event": "import_failed", "error": str(exc)})
        return []

    try:
        # Serialised: concurrent scrapes from many requests would trip the
        # upstream rate limits that make ddgs unreliable in the first place.
        with _backend_lock:
            ddgs = DDGS(timeout=SEARCH_TIMEOUT_S)
            if kind == "news":
                raw = list(ddgs.news(query, max_results=max_results))
            else:
                raw = list(ddgs.text(query, max_results=max_results))
        return _normalise(raw, kind)
    except Exception as exc:
        # A blocked upstream, a parse error, a timeout — all the same here. The
        # caller cannot act on the difference, and must not see an exception.
        _log({"event": "backend_failed", "kind": kind, "error": str(exc)[:300]})
        return []


def _search(query: str, max_results: int, kind: str) -> list:
    q = (query or "").strip()
    if not q:
        return []
    kind = kind if kind in ("text", "news") else "text"
    n = max(1, min(int(max_results or 5), MAX_RESULTS_CAP))

    key = _cache_key(q, kind)
    cached = _cache_get(key)
    if cached is not None:
        _log({"event": "cache_hit", "query": q[:160], "kind": kind, "n": len(cached)})
        return cached

    if not _rate_ok():
        # Over budget: serve nothing rather than queue. Queuing would turn the
        # rate limit into unbounded latency on the chat path, which is worse
        # than a missing search.
        _log({"event": "rate_limited", "query": q[:160], "kind": kind})
        return []

    started = time.time()
    results = _search_once(q, n, kind)
    took = round(time.time() - started, 3)

    if results:
        _cache_put(key, results)
    _log(
        {
            "event": "search",
            "query": q[:160],
            "kind": kind,
            "requested": n,
            "returned": len(results),
            "seconds": took,
            "cached": False,
        }
    )
    return results


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------


class SearchReq(BaseModel):
    # Every field has a default and nothing is required, so a malformed or
    # partial body from a future caller cannot 500 the service.
    query: str = ""
    max_results: int = 5
    kind: str = "text"


class BatchReq(BaseModel):
    queries: list = Field(default_factory=list)
    max_results: int = 5
    kind: str = "text"


# Catch-all. FastAPI rejects a malformed body with 422 before any handler
# runs, which is correct REST but wrong for this service: Aii's Go client treats
# any non-200 as "search unavailable" and would skip the cache, whereas an empty
# result set is a normal answer meaning "nothing found". One exception handler
# collapses both into the same shape the caller already handles.
@app.exception_handler(Exception)
async def unhandled(_request: Request, exc: Exception):
    """Last line of defence. A 500, not the 200 this used to return.

    The 200 was fail-open on purpose and wrong in practice. It made a crashed
    handler indistinguishable from a handler that ran and found nothing, so
    the Go client logged "no results" and the turn answered from parametric
    memory — which is how a dead sidecar produced ten ordinary-looking answers
    and no alert. A 5xx is the one signal that means "this did not run", and
    every caller here already fails open on it: they check the status code,
    log, and fall back. The body keeps the results key so a caller that decodes
    before checking the status still gets a well-formed empty answer.
    """
    _log({"event": "unhandled", "error": str(exc)[:300],
          "type": type(exc).__name__})
    return JSONResponse(status_code=500,
                        content={"results": [], "error": str(exc)[:300]})


def _failsafe(fn):
    """Wrap a route so one bad request cannot take the service down.

    The global handler above already prevents a crash, but it reports the
    failure only after the traceback has unwound and cannot name the route.
    This catches at the boundary and returns a body shaped for whichever
    caller is on the other end, which matters because they do not all fail the
    same way: /multi_search falls back to the single engine on a bad status,
    /fetch_wikipedia returns an empty page.

    A decorator rather than hand-written try/except in six bodies, because a
    decorator cannot be forgotten on the next route added — which is how seven
    routes came to be unwrapped in the first place.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            _log({"event": "route_failed", "route": fn.__name__,
                  "error": str(exc)[:300], "type": type(exc).__name__})
            return JSONResponse(status_code=500, content={
                "results": [], "items": [], "page": {}, "error": str(exc)[:300]})
    return wrapper


@app.on_event("startup")
def _purge_expired_on_start():
    """Sweep expired extraction rows once, when the service comes up.

    The Go worker sweeps the same table every 5 minutes, but it only runs when
    the Go process is alive. This service writes kind='fetch' rows itself, so if
    it is restarted on its own schedule — or the Go server is down for hours —
    those rows are the only thing that accumulates, and a fetch cache that only
    ever grows is a cache that eventually answers every query from a stale
    article.

    Best-effort: a missing table or a locked database must not stop the search
    service from starting.
    """
    try:
        with _db() as conn:
            cur = conn.execute(
                "DELETE FROM search_cache WHERE expires_at <= CURRENT_TIMESTAMP"
            )
            n = cur.rowcount
        if n:
            _log({"event": "startup_purge", "purged": n})
    except Exception as exc:
        _log({"event": "startup_purge_failed", "error": str(exc)[:200]})


@app.get("/health")
def health():
    return {
        "status": "ok",
        "backends": ["bing", "ddgs", "google"],
        "uptime_s": int(time.time() - BOOT),
        "cache_entries": len(_cache),
    }


@app.post("/search")
@_failsafe
async def search(req: SearchReq, request: Request):
    try:
        results = _search(req.query, req.max_results, req.kind)
        return {"results": results}
    except Exception as exc:
        # Last line of defence. A search service that returns 500 makes Aii's
        # caller believe the whole subsystem is down rather than one query.
        _log({"event": "handler_failed", "error": str(exc)[:300]})
        return JSONResponse(status_code=200, content={"results": [], "error": "search failed"})


class FetchReq(BaseModel):
    # Same defensive shape as SearchReq: every field defaulted, nothing
    # required, so a partial or malformed body cannot 500.
    url: str = ""
    max_chars: int = 3000


class ExtractReq(BaseModel):
    # Same defensive shape as SearchReq and FetchReq.
    text: str = ""
    source_url: str = ""
    domain: str = ""


@app.post("/extract")
def extract_facts(req: ExtractReq):
    """Extract (subject, predicate, object) facts from text.

    Synchronous def for the same reason /fetch is one: the model's forward pass
    is a blocking CUDA call measured at 0.1-0.7s, and as an async handler it
    would block the event loop for that whole duration — stalling /search and
    /health for every other caller on a service that answers the chat path.

    Fail-open like everything else here: any error, including the model failing
    to load at all, comes back as an empty fact list with a 200. The caller is
    a backfill sweep over hundreds of articles, and one bad article must not
    end the sweep or take the search service down with it.
    """
    try:
        from extractor import extract

        facts = extract(req.text or "", req.source_url or "", req.domain or "")
        return {"facts": facts}
    except Exception as exc:  # noqa: BLE001 - last line of defence
        _log({"event": "extract_failed", "error": str(exc)[:300]})
        return JSONResponse(status_code=200, content={"facts": [], "error": "extraction failed"})


@app.post("/fetch")
def fetch_article(req: FetchReq):
    """Return one URL's article body.

    Synchronous def, not async. trafilatura.fetch_url is blocking network I/O
    that took 0.4-1.2s per page in testing; as an async handler it would block
    the event loop for that whole duration and stall /search and /health for
    every other caller. A plain def puts it on FastAPI's threadpool, where
    blocking is what threads are for.

    Fail-open on every path. The caller already holds a DDGS snippet for this
    URL, so the useful answer to every failure is an empty text with a reason —
    never an exception, and never a 5xx the caller would have to special-case.
    """
    url = (req.url or "").strip()
    if not url:
        return {"url": "", "text": "", "chars": 0, "cached": False, "error": "no url"}
    # Only http(s). Without this the endpoint is a file:// reader for anything
    # the container can see.
    if not url.lower().startswith(("http://", "https://")):
        return {"url": url, "text": "", "chars": 0, "cached": False, "error": "unsupported scheme"}

    # Checked before the cache read on purpose: a private-network URL should
    # never be recorded in search_cache in the first place, even as a stored
    # rejection.
    if _reaches_private_network(url):
        _log({"event": "fetch_blocked_private", "url": url[:200]})
        return {"url": url, "text": "", "chars": 0, "cached": False, "error": "private address"}

    max_chars = max(1, min(int(req.max_chars or 3000), FETCH_MAX_CHARS_CAP))

    cached = _fetch_cache_get(url)
    if cached:
        return {"url": url, "text": cached, "chars": len(cached), "cached": True,
                "source": "trafilatura"}

    # Same budget as /search. Extraction is a real outbound fetch per result, so
    # an unbounded /fetch is an amplification vector against this host and the
    # sites it scrapes — and it shares the counter rather than doubling it.
    if not _rate_ok():
        _log({"event": "fetch_rate_limited", "url": url[:200]})
        return {"url": url, "text": "", "chars": 0, "cached": False, "error": "rate limited"}

    try:
        text = _extract(url, max_chars)
    except Exception as exc:  # last line of defence; _extract already catches
        _log({"event": "fetch_handler_failed", "url": url[:200], "error": str(exc)[:200]})
        return {"url": url, "text": "", "chars": 0, "cached": False, "error": "fetch failed"}

    if not text:
        return {"url": url, "text": "", "chars": 0, "cached": False,
                "error": "no article extracted"}

    _fetch_cache_put(url, text)
    return {"url": url, "text": text, "chars": len(text), "cached": False,
            "source": "trafilatura"}


@app.post("/search/batch")
async def search_batch(req: BatchReq):
    out = []
    try:
        queries = req.queries if isinstance(req.queries, list) else []
        # Bounded: an unbounded batch is a denial-of-service the rate limiter
        # would eventually catch but only after doing the work.
        for q in queries[:10]:
            out.append(_search(str(q), req.max_results, req.kind))
    except Exception as exc:
        _log({"event": "batch_failed", "error": str(exc)[:300]})
        return JSONResponse(status_code=200, content={"results": []})
    return {"results": out}

# --------------------------------------------------------------------------
# Deep web: ArXiv and Hacker News
# --------------------------------------------------------------------------
#
# These are not "more search engines". They are structured APIs over corpora
# that a keyword web search is bad at, and they are here because DDGS is both
# slow (5-12s measured) and noisy: "large language models research paper"
# returns marketing pages about LLM products, not papers.
#
# Both are free, keyless, and far more predictable than a scraper. ArXiv is a
# documented Atom API and HN is Algolia's public index; neither rate-limits a
# cache-filling workload the way Google does.


class ArxivReq(BaseModel):
    # Same defensive shape as SearchReq: nothing required, so a partial or
    # malformed body cannot 500 the service.
    query: str = ""
    max_results: int = 3


class HnReq(BaseModel):
    query: str = ""
    max_results: int = 3


def _clean_ws(text: str) -> str:
    """Collapse whitespace. ArXiv abstracts carry newlines and indentation."""
    return " ".join((text or "").split())


def _strip_html(text: str) -> str:
    """Return plain text from an HTML fragment.

    Algolia's story_text is raw user-submitted HTML, and passing it through
    unchanged puts literal "<a href=...>" into the prompt — measured on a live
    front-page story, where the whole body was one anchor tag with the URL
    escaped twice. That is worse than an empty snippet: it burns context on
    markup and invites the model to quote tags back at the user.
    """
    import html as _html
    import re as _re

    if not text:
        return ""
    stripped = _re.sub(r"<[^>]+>", " ", text)
    return _clean_ws(_html.unescape(stripped))


# Conversational scaffolding to strip before handing a query to a search API.
#
# Both deep-web backends take a keyword query, and the Go router hands them the
# user's whole sentence. That sentence is mostly words the backend has no use
# for: "Find me a recent research paper on large language models" carries its
# actual subject in the last four words and spends the rest on how the question
# was phrased.
#
# The two sets are separate on purpose. GENERIC_STOP is safe everywhere.
# _ARXIV_META is only dropped for ArXiv, because those words are the *subject*
# for Hacker News — "startup" and "paper" are real HN search terms, and
# stripping them would search HN for nothing at all.
_GENERIC_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "for", "to", "in", "on", "about", "and", "or", "but",
    "i", "me", "my", "we", "our", "you", "your", "it", "its", "this", "that",
    "there", "here", "can", "could", "would", "should", "will", "shall",
    "do", "does", "did", "have", "has", "had", "with", "from", "at", "as",
    "please", "what", "whats", "how", "why", "when", "where", "which", "who",
    "tell", "give", "show", "find", "search", "look", "need", "want", "get",
    "some", "any", "me", "up",
}

# Recency and newsworthiness are expressed to the API as sort parameters, not
# as query terms. Left in the text they dilute the phrase match and, on ArXiv,
# "recent" matches a large number of papers that merely say the word.
_INTENT_WORDS = {
    "now", "right", "currently", "today", "latest", "recent", "recently",
    "trending", "moment", "currently", "week", "month", "year", "day",
    "news", "news", "update", "updates", "happening", "today's",
}

# Meta-words describing the *kind* of thing asked for. Dropped for ArXiv only.
_ARXIV_META = {
    "paper", "papers", "research", "study", "studies", "article", "articles",
    "publication", "publications", "preprint", "preprints", "journal",
    "abstract", "abstracts", "cite", "citation", "citations", "literature",
    "arxiv",
}


# The source's own name. Dropped for Hacker News only.
#
# "What is trending on Hacker News right now?" cleans to "Hacker" without
# these, which searches HN for the word "Hacker" and returns thin matches
# rather than the front page. The name of the site being asked about is never
# the subject of the question.
_HN_PLATFORM = {"hacker", "hn", "ycombinator", "ycombinator's", "show"}


def _content_words(query: str, drop_meta: bool = False,
                   drop_platform: bool = False) -> str:
    """Strip scaffolding, intent words and (optionally) meta/platform words.

    Order is preserved and repeats are kept: "large language model" must stay
    in that order for ArXiv phrase matching, and deduplicating would change
    "deep learning for deep learning" into something the user did not ask for.
    """
    drop = _GENERIC_STOP | _INTENT_WORDS
    if drop_meta:
        drop = drop | _ARXIV_META
    if drop_platform:
        drop = drop | _HN_PLATFORM
    words = [w for w in _clean_ws(query).split() if w.lower().strip("?!.,") not in drop]
    return " ".join(words).strip()


class WikiReq(BaseModel):
    # Nothing required, for the same reason as every other request model here:
    # a partial or malformed body must come back as an empty result, not as a
    # 500 that makes the caller think the whole search subsystem is down.
    query: str = ""


@app.post("/fetch_wikipedia")
@_failsafe
def fetch_wikipedia(req: WikiReq):
    """Resolve a question to its Wikipedia page and return the page's facts.

    A different answer shape from every other handler here, deliberately. /search
    returns ranked snippets, and a snippet is a sentence somebody wrote to
    advertise a page — "this is a list of Tamil films released in 2015" is a
    description of a list, not the list. That is enough to confirm the page
    exists and not enough to answer "which films came out in 2015", so a model
    handed five such snippets has learned the topic and nothing about it, and
    answers from memory. Which is what happened.

    So this returns the page: its resolved title, its lead paragraph, and the
    entries of the list or table the article is actually built around. The
    caller can put the entries in a prompt and the model has something to be
    wrong about.

    Fail-open like the rest: no page, no infobox, a network error or a rate
    limit all come back as an empty page with a 200.
    """
    started = time.time()
    raw = (req.query or "").strip()
    if not raw:
        return {"page": {}}

    try:
        from wikipedia_client import fetch_page_facts
        facts = fetch_page_facts(raw) or {}
    except Exception as exc:  # noqa: BLE001
        _log({"event": "wikipedia_endpoint_failed", "query": raw[:160],
              "error": str(exc)[:200]})
        return {"page": {}}

    page = {
        "title": facts.get("title", ""),
        "description": facts.get("description", ""),
        "url": facts.get("url", ""),
        "summary": facts.get("summary", ""),
        "items": facts.get("items", []),
        "source": "wikipedia",
    }
    _log({"event": "wikipedia_endpoint_ok", "query": raw[:160],
          "title": page["title"][:160], "items": len(page["items"]),
          "ms": int((time.time() - started) * 1000)})
    return {"page": page}


class OfficeReq(BaseModel):
    # Same reasoning as WikiReq: nothing required, malformed body comes back as
    # an empty result rather than a 500.
    office: str = ""


@app.post("/fetch_officeholder")
def fetch_officeholder(req: OfficeReq):
    """Return the current holder(s) of a political office.

    A dedicated endpoint rather than a /search with a cleverer query string,
    because an officeholder is the one fact in this system that a search engine
    answers worst. A general index returns pages *about* the office — the office
    page, a list of former holders, an article about a handover three years ago
    — and ranking them is a matter of SEO rather than of who is in the post. A
    knowledge graph has the answer as a statement with a start date attached.

    The Go side calls this once a week for a fixed list of offices and upserts
    the result into structured_facts, so "who is the chief minister of Tamil
    Nadu" is answered from SQLite in microseconds instead of costing a live
    scrape every time it is asked.

    Fail-open like the rest of this file: an unknown office, a throttle, or a
    network error all come back as an empty list with a 200. The weekly sync
    treats that as "no new information" and leaves the previous row alone, which
    is the correct behaviour — a transient outage must not blank out a fact that
    was true yesterday.
    """
    started = time.time()
    office = (req.office or "").strip()
    if not office:
        return {"holders": [], "reason": "empty_request"}

    # Throttle is checked BEFORE the call rather than inferred from an empty
    # result, because the two are indistinguishable from the outside: a
    # rate-limited knowledge graph and an office it has no statement for both
    # come back as []. The Go caller uses this to decide whether to stop the
    # whole sweep or skip one office and carry on, and guessing wrong there
    # either way is bad — stopping on a genuinely absent office throws away the
    # other nine, and continuing through a throttle hammers a host that just
    # asked us to wait.
    try:
        from wikidata_client import _throttled
        if _throttled():
            _log({"event": "officeholder_skipped_throttled", "office": office[:160]})
            return {"holders": [], "reason": "throttled"}
    except Exception:  # noqa: BLE001
        # The private import is a convenience, not a contract. If it ever
        # moves, fall through and infer from the result as before.
        pass

    try:
        from wikidata_client import query_officeholder
        raw = query_officeholder(office) or []
    except Exception as exc:  # noqa: BLE001
        _log({"event": "officeholder_endpoint_failed", "office": office[:160],
              "error": str(exc)[:200]})
        return {"holders": [], "reason": "error"}

    holders = []
    for r in raw:
        if not isinstance(r, dict):
            continue
        person = (r.get("person") or "").strip()
        if not person:
            continue
        holders.append({
            "person": person,
            "since": (r.get("since") or "").strip(),
            "office": (r.get("office") or office).strip(),
            "source": r.get("source") or "wikidata",
            "qid": r.get("qid") or "",
            "office_qid": r.get("office_qid") or "",
            "url": r.get("url") or "",
        })

    _log({"event": "officeholder_endpoint_ok", "office": office[:160],
          "n": len(holders),
          "ms": int((time.time() - started) * 1000)})
    return {"holders": holders, "reason": "ok" if holders else "no_data"}


class TTSReq(BaseModel):
    text: str = ""
    voice: str = "en-US-ChristopherNeural"


# Audio is written here rather than into a temp directory because the Go side
# registers the file in media_files and serves it from this path, so the two
# have to agree on where a file lives. Created at import rather than per request
# because a request that fails to create its own output directory is a request
# that has already half-failed, and the mkdir race is not worth a lock.
AUDIO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "media", "audio")
os.makedirs(AUDIO_DIR, exist_ok=True)

# Voices edge-tts knows. Validated rather than passed through: the parameter
# reaches Microsoft's endpoint, and an unvalidated string from a POST body is
# not something to forward to a third party. An unknown voice falls back to the
# default instead of failing the request, because a slightly wrong voice is a
# worse experience than a caller that asked for a fictional one.
TTS_VOICES = {
    "en-US-ChristopherNeural", "en-US-AriaNeural", "en-US-GuyNeural",
    "en-US-JennyNeural", "en-GB-SoniaNeural", "en-GB-RyanNeural",
    "en-IN-NeerjaNeural", "en-IN-PrabhatNeural", "ta-IN-SarikaNeural",
    "hi-IN-SwaraNeural", "es-ES-ElviraNeural", "fr-FR-DeniseNeural",
    "de-DE-KatjaNeural", "ja-JP-NanamiNeural", "zh-CN-XiaoxiaoNeural",
}
TTS_DEFAULT_VOICE = "en-US-ChristopherNeural"


@app.post("/tts")
@_failsafe
def tts(req: TTSReq):
    """Synthesise speech with edge-tts and return a URL for the mp3.

    edge-tts rather than a provider TTS API because it needs no key, no account
    and no per-character billing, which is what makes it appropriate for a
    feature that is still a placeholder in the UI. It is a Microsoft service
    reached without authentication, so it is not something to depend on for a
    feature that will eventually need to be reliable; the response says which
    engine produced the file so that is visible if it ever is depended on.

    Returns a URL under /media/audio rather than the Go media download
    endpoint, because nothing has registered the file in media_files yet — that
    endpoint is owner-scoped and would 404. The Go side registers it and
    rewrites this into the canonical URL; this one is what makes a direct curl
    against this service return something playable.
    """
    text = (req.text or "").strip()
    if not text:
        return {"error": "text required"}

    voice = req.voice if req.voice in TTS_VOICES else TTS_DEFAULT_VOICE
    if req.voice and req.voice not in TTS_VOICES:
        _log({"event": "tts_unknown_voice", "requested": req.voice[:60]})

    name = uuid.uuid4().hex + ".mp3"
    path = os.path.join(AUDIO_DIR, name)

    import asyncio

    import edge_tts

    async def speak():
        await edge_tts.Communicate(text, voice).save(path)

    # edge_tts is async and this handler is sync, so the loop is run here
    # rather than at import: a module-level loop breaks under uvicorn's own
    # worker loop, and a thread here is not worth it for a request this cheap.
    started = time.time()
    asyncio.new_event_loop().run_until_complete(speak())

    size = os.path.getsize(path) if os.path.exists(path) else 0
    if size == 0:
        raise RuntimeError("edge-tts produced no audio")

    _log({"event": "tts_ok", "voice": voice, "bytes": size, "chars": len(text),
          "ms": int((time.time() - started) * 1000)})
    return {
        "url": "/media/audio/" + name,
        "filename": name,
        "path": path,
        "bytes": size,
        "voice": voice,
        "engine": "edge-tts",
    }


@app.get("/media/audio/{filename}")
def tts_audio(filename: str):
    """Serve a synthesised mp3. Sanitised before it touches the filesystem."""
    # Reject rather than sanitise: the generated names are a hex string and a
    # .mp3, so anything else is not one of ours and there is no legitimate
    # reading of a traversal attempt here.
    if (not filename.endswith(".mp3")) or "/" in filename or "\\" in filename \
            or filename.startswith("."):
        return JSONResponse(status_code=400, content={"error": "bad filename"})
    path = os.path.join(AUDIO_DIR, filename)
    if not os.path.isfile(path):
        return JSONResponse(status_code=404, content={"error": "not found"})
    from fastapi.responses import FileResponse
    return FileResponse(path, media_type="audio/mpeg",
                        headers={"Cache-Control": "private, max-age=3600"})


@app.post("/fetch_arxiv")
@_failsafe
def fetch_arxiv(req: ArxivReq):
    """Return recent ArXiv papers matching a query.

    Uses the export.arxiv.org Atom API rather than scraping arxiv.org: it is a
    documented, stable, keyless endpoint that returns XML instead of HTML, so
    there is no layout to break and no CAPTCHA to fail.

    Fail-open like every other handler here: a network error, an unparseable
    body or a query ArXiv rejects all come back as an empty result list with a
    200, because the caller falls back to general web search and a 500 would
    make it think the whole search subsystem was down.
    """
    started = time.time()
    raw = (req.query or "").strip()
    limit = max(1, min(int(req.max_results or 3), 10))
    if not raw:
        return {"results": []}

    try:
        import httpx
        from xml.etree import ElementTree as ET

        # Cleaned and quoted. Both parts are load-bearing, and the failure mode
        # without them is silent rather than loud: an unquoted multi-word
        # all:<query> is an OR over the individual terms, so "large language
        # models" matches any paper mentioning "model" and, sorted by date,
        # returns diffusion and robotics papers — measured, not theorised.
        # Quoting makes it a phrase match and returns LLM papers for an LLM
        # query.
        terms = _content_words(raw, drop_meta=True)
        if not terms:
            # "show me a paper" with no subject. An empty all: returns every
            # paper ever posted, which is not a useful answer to anything.
            _log({"event": "arxiv_no_terms", "query": raw[:80]})
            return {"results": []}
        phrase = 'all:"%s"' % terms.replace('"', "")

        # Sent as a parameter so httpx does the encoding. sortBy submittedDate
        # rather than relevance: the user asked for a *recent* paper, and a
        # relevance sort surfaces famous old ones instead.
        r = httpx.get(
            "https://export.arxiv.org/api/query",
            params={"search_query": phrase, "max_results": limit,
                    "sortBy": "submittedDate", "sortOrder": "descending"},
            timeout=20.0,
            follow_redirects=True,
        )
        if r.status_code != 200:
            _log({"event": "arxiv_failed", "status": r.status_code})
            return {"results": []}

        # Atom namespaces. Declared as constants rather than inlined so a typo
        # in one place cannot silently match nothing and look like "no papers".
        ATOM = "{http://www.w3.org/2005/Atom}"
        root = ET.fromstring(r.text)

        out = []
        for entry in root.findall(f"{ATOM}entry"):
            # ArXiv returns an "Entry does not exist" stub — HTTP 200, no
            # error — for a query it cannot satisfy. Title is the cheapest
            # reliable signal that the entry is real.
            title = _clean_ws(entry.findtext(f"{ATOM}title", ""))
            if not title:
                continue
            out.append({
                "title": title,
                "summary": _clean_ws(entry.findtext(f"{ATOM}summary", "")),
                "url": (entry.findtext(f"{ATOM}id", "") or "").strip(),
                "published": _clean_ws(entry.findtext(f"{ATOM}published", "")),
            })

        _log({"event": "arxiv", "query": terms[:80], "n": len(out),
              "seconds": round(time.time() - started, 2)})
        return {"results": out}
    except Exception as exc:  # noqa: BLE001 - fail-open is the contract
        _log({"event": "arxiv_failed", "query": raw[:80], "error": str(exc)[:200]})
        return {"results": []}


@app.post("/fetch_hn")
@_failsafe
def fetch_hn(req: HnReq):
    """Return top Hacker News stories matching a query.

    Algolia's public HN index rather than scraping news.ycombinator.com. The
    API is keyless, returns JSON, and — unlike the site — is not rate-limited
    for this volume. Search is relevance-ranked; a "trending" phrasing with no
    real query terms still returns the site's most recent stories, which is
    what "what is trending on Hacker News" actually wants.
    """
    started = time.time()
    raw = (req.query or "").strip()
    limit = max(1, min(int(req.max_results or 3), 10))
    if not raw:
        return {"results": []}

    try:
        import httpx

        # "What is trending on Hacker News right now?" cleans down to nothing —
        # every word in it is scaffolding or intent, and there is no subject to
        # search for. Searching Algolia for the literal sentence returns two
        # near-empty matches, which is worse than useless: it looks like HN has
        # nothing and the user concludes HN is dead.
        #
        # An empty cleaned query therefore means the user is asking what is on
        # the front page, which is a different endpoint. This is the shape most
        # "trending" questions actually have once the boilerplate is removed.
        terms = _content_words(raw, drop_platform=True)
        use_front_page = not terms

        if use_front_page:
            r = httpx.get("https://hn.algolia.com/api/v1/search",
                          params={"tags": "front_page"}, timeout=15.0)
        else:
            r = httpx.get(
                "https://hn.algolia.com/api/v1/search",
                params={"query": terms, "hitsPerPage": limit, "tags": "story"},
                timeout=15.0,
            )
        if r.status_code != 200:
            _log({"event": "hn_failed", "status": r.status_code})
            return {"results": []}

        data = r.json()
        hits = data.get("hits") if isinstance(data, dict) else None
        if not isinstance(hits, list):
            return {"results": []}

        out = []
        for h in hits:
            # Applied on both paths. The front_page query is the reason this
            # needs to be here rather than in the request params: tags=front_page
            # returns the whole page (19 stories, measured) and ignores
            # hitsPerPage, so without this the caller gets 19 titles prepended
            # to a prompt that asked for 3.
            if len(out) >= limit:
                break
            title = _clean_ws(h.get("title") or h.get("story_title") or "")
            if not title:
                continue
            # HN comments are not stories and have no url; skip rather than
            # render an empty link back to the user.
            url = (h.get("url") or h.get("story_url") or "").strip()
            if not url:
                continue
            out.append({
                "title": title,
                "url": url,
                "snippet": _strip_html(h.get("story_text") or "")[:300],
                "points": h.get("points"),
                "num_comments": h.get("num_comments"),
                "hn_url": ("https://news.ycombinator.com/item?id="
                           + str(h.get("objectID"))),
            })

        _log({"event": "hn", "query": (terms or "front_page")[:80], "n": len(out),
              "seconds": round(time.time() - started, 2)})
        return {"results": out}
    except Exception as exc:  # noqa: BLE001 - fail-open is the contract
        _log({"event": "hn_failed", "query": raw[:80], "error": str(exc)[:200]})
        return {"results": []}


class MultiSearchReq(BaseModel):
    # Same defensive shape as every other request model here.
    query: str = ""
    num_results: int = 5


class GDELTReq(BaseModel):
    """Every field defaulted, same defensive shape as SearchReq."""
    query: str = ""
    days: int = 7
    max_records: int = 5


@app.post("/fetch_gdelt")
def fetch_gdelt(req: GDELTReq):
    """Real news articles from GDELT, for queries a general index answers with
    landing pages.

    Sync `def` rather than async for the same reason /fetch is: httpx is
    blocking network I/O and this service is shared with the chat path.

    Fails open to an empty list with a 200, always. GDELT's documented limit is
    one request every five seconds and it is enforced per IP without a
    Retry-After, so "rate limited" is an expected answer here rather than an
    incident — and the caller's next step on an empty list is its normal
    retrieval path, which is exactly where it should be.
    """
    try:
        from gdelt_client import fetch_events

        rows = fetch_events(req.query or "", max(1, int(req.days or 7)))
        limit = max(1, min(int(req.max_records or 5), 10))
        out = []
        for r in rows[:limit]:
            title = (r.get("title") or "").strip()
            url = (r.get("url") or "").strip()
            if not title or not url:
                continue
            # GDELT has no snippet field — it is an article index, not a search
            # engine — so the "snippet" is the article title. That is honest and
            # it is short, which is why this endpoint is a fallback rather than
            # the primary route: a block of titles alone is rarely enough for a
            # model to answer "who won", and the caller fetches the article body
            # for the top hit the same way it does for a web search.
            out.append({
                "title": title,
                "url": url,
                "snippet": title,
                "domain": r.get("domain", ""),
                "published": r.get("seendate", ""),
                "source": "gdelt",
            })
        _log({"event": "fetch_gdelt", "query": (req.query or "")[:80], "n": len(out)})
        return {"results": out}
    except Exception as exc:  # noqa: BLE001 - never take the search service down
        _log({"event": "fetch_gdelt_failed", "query": (req.query or "")[:80],
              "error": str(exc)[:300]})
        return JSONResponse(status_code=200, content={"results": [], "error": "gdelt unavailable"})


@app.post("/multi_search")
@_failsafe
async def multi_search(req: MultiSearchReq):
    """Search Google, Bing and DDGS together and return the deduplicated union.

    Async rather than sync, unlike /search and /extract: each engine is a
    blocking HTTP call to a third party and this handler runs three of them.
    As a sync def FastAPI would hold one threadpool thread for the whole ~7.9s,
    and this service is shared with the chat path. run_in_executor moves the
    blocking work off the event loop entirely.

    Fail-open to an empty result list with a 200, so the Go caller falls back to
    the single-engine /search rather than treating this as an outage.
    """
    import asyncio
    from functools import partial

    try:
        from search_engines import multi_search as _multi

        limit = max(1, min(int(req.num_results or 5), 10))
        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(
            None, partial(_multi, req.query or "", limit))

        # One log line naming which engines actually answered. This is the field
        # that distinguishes "Google is blocked" from "the web had nothing",
        # which are otherwise the same empty list.
        engines = sorted({r.get("source", "?") for r in results if r.get("source")})
        _log({"event": "multi_search", "query": (req.query or "")[:80],
              "n": len(results), "engines": engines})
        return {"results": results, "engines": engines}
    except Exception as exc:  # noqa: BLE001 - last line of defence
        _log({"event": "multi_search_failed", "error": str(exc)[:300]})
        return JSONResponse(status_code=200,
                            content={"results": [], "error": "multi_search failed"})

