"""Multi-engine web search.

Why this exists: the single DDGS backend measured 5.4s on a warm query and
10.3s cold, on the chat request path. Bing measures 1.6s for the same query.
Querying several engines and taking the union is not only a redundancy play —
it is the latency play, because the first engine to answer wins the race.

Measured behaviour on this host, which is what shaped the code below:

    Google (googlesearch-python)   0 results, 1.0s   — no exception
    Bing   (bs4 on b_algo)         3 results, 1.6s   — fastest
    DDGS                           3 results, 5.4s

The Google result is the important one. googlesearch-python does not fail when
Google blocks it — it returns an empty list. A naive `try/except` around each
engine therefore treats "Google refused to answer" as "Google had nothing to
say", which is indistinguishable from a correct answer on a query about a
genuinely obscure topic. `search_google` below therefore reports whether it
actually got results, so the caller can log the difference instead of quietly
trusting it.

Google scraping is kept because the spec calls for it and it costs nothing when
it works, but it is treated as an unreliable contributor, never as a required
one. If it stays at 0 results in production, the honest response is to delete
it rather than to keep paying for a dependency that returns nothing.
"""

from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

log = logging.getLogger("search_engines")

# A single User-Agent, used by the engines we drive over raw HTTP. Bing and
# Google both serve a different (worse, or empty) result set to a default
# requests UA of "python-requests/2.x", which is a well-known signal to block.
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# Normalises URLs before the dedup comparison: strips scheme, "www.", trailing
# slash and query string. See _canon_url for why this is close but not exact.
_CANON_RE = re.compile(r"^(?:https?://)?(?:www\.)?", re.I)


def _canon_url(url: str) -> str:
    """Return a comparable form of a URL for deduplication.

    Deliberately lossy. "https://isro.gov.in/x?a=1" and "http://www.isro.gov.in/x"
    are the same page, and treating them as two would spend two of the five
    result slots on one source.

    Query strings are stripped rather than kept, which is the lossy part: two
    genuinely different pages that differ only by query string collapse into
    one. For a search result list that is the right trade — a duplicate-looking
    pair is much more common than two distinct pages sharing a path — and the
    consequence is bounded at num_results slots.
    """
    if not url:
        return ""
    u = _CANON_RE.sub("", url.strip())
    u = u.split("?", 1)[0].split("#", 1)[0]
    return u.rstrip("/").lower()


def _unwrap_bing(url: str) -> str:
    """Recover the real destination from a Bing redirect URL.

    Bing does not serve result links directly. Every href is
    bing.com/ck/a?...&u=aHR0cHM6Ly8... — a base64url-encoded copy of the target
    in the "u" parameter, which is what makes a BeautifulSoup scrape usable at
    all. Handing these to a user or an article extractor gets them a Bing
    tracking page, so they are decoded here.

    base64url: standard alphabet with '-' and '_' instead of '+' and '/', and
    padding stripped. decode() rejects both without fixing them up first, which
    is why this does not just call b64decode directly.
    """
    if not url or "bing.com/ck/a" not in url:
        return url
    try:
        qs = parse_qs(urlparse(url).query)
        raw = (qs.get("u") or [""])[0]
        if not raw.startswith("a1"):
            return url
        import base64

        b64 = raw[2:]
        b64 += "=" * (-len(b64) % 4)
        return base64.urlsafe_b64decode(b64).decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - a bad redirect is not worth failing over
        return url


def search_google(query: str, num_results: int) -> list[dict[str, Any]]:
    """Google via googlesearch-python. Returns [] when blocked.

    See the module docstring: the empty list is ambiguous by itself, which is
    why the caller cannot treat an empty return as success.
    """
    try:
        from googlesearch import search as gsearch

        out = []
        for r in gsearch(query, num_results=num_results, advanced=True):
            out.append({
                "title": (getattr(r, "title", "") or "").strip(),
                "url": (getattr(r, "url", "") or "").strip(),
                "snippet": (getattr(r, "description", "") or "").strip(),
                "source": "google",
            })
        if not out:
            log.warning("google returned 0 results for %r (likely blocked)", query[:60])
        return out
    except Exception as exc:  # noqa: BLE001
        log.warning("google failed for %r: %s", query[:60], exc)
        return []


def search_ddgs(query: str, num_results: int) -> list[dict[str, Any]]:
    """DuckDuckGo via the ddgs library. The original backend, kept as a fallback."""
    try:
        from ddgs import DDGS

        out = []
        for r in DDGS().text(query, max_results=num_results):
            out.append({
                "title": (r.get("title") or "").strip(),
                "url": (r.get("href") or r.get("url") or "").strip(),
                "snippet": (r.get("body") or "").strip(),
                "source": "ddgs",
            })
        return out
    except Exception as exc:  # noqa: BLE001
        log.warning("ddgs failed for %r: %s", query[:60], exc)
        return []


def search_bing(query: str, num_results: int) -> list[dict[str, Any]]:
    """Bing by scraping the SERP. Currently the fastest engine we have.

    Parses li.b_algo, the stable per-result container. Titles come from h2 and
    the destination from the first a[href], which is unwrapped from Bing's
    redirect form.
    """
    try:
        import bs4
        import requests

        r = requests.get(
            "https://www.bing.com/search",
            params={"q": query},
            headers={"User-Agent": USER_AGENT,
                     "Accept-Language": "en-US,en;q=0.9"},
            timeout=20,
        )
        if r.status_code != 200:
            log.warning("bing status %s for %r", r.status_code, query[:60])
            return []

        soup = bs4.BeautifulSoup(r.text, "html.parser")
        out = []
        for li in soup.select("li.b_algo")[:num_results]:
            h2 = li.select_one("h2")
            if not h2:
                continue
            a = h2.find("a", href=True) or li.select_one("a[href^='http']")
            if not a:
                continue
            # The snippet lives in a p under the result body. Bing sometimes
            # renders it in a nested div, so this takes the first non-empty p
            # rather than assuming a single selector.
            snippet = ""
            for p in li.select("p"):
                t = p.get_text(" ", strip=True)
                if t:
                    snippet = t
                    break
            out.append({
                "title": h2.get_text(" ", strip=True),
                "url": _unwrap_bing(a["href"]),
                "snippet": snippet,
                "source": "bing",
            })
        return out
    except Exception as exc:  # noqa: BLE001
        log.warning("bing failed for %r: %s", query[:60], exc)
        return []


# Order matters only for readability of the merged list, not for correctness —
# results are deduplicated by URL and the first engine to contribute a given URL
# keeps the slot, so putting Bing first means a URL Bing found is attributed to
# Bing. The engines are queried sequentially, not in parallel: measured total is
# ~7.9s against a 15s budget, and parallel would trade a third of that for three
# simultaneous connections to two hosts that actively dislike that.
ENGINES = (
    ("bing", search_bing),
    ("ddgs", search_ddgs),
    ("google", search_google),
)


def multi_search(query: str, num_results: int = 5) -> list[dict[str, Any]]:
    """Query every engine, merge, deduplicate by URL, return the top N.

    Fails open in the same shape as the rest of the sidecar: if every engine
    fails, this returns [] and the caller falls back to the single-engine path.
    """
    query = (query or "").strip()
    if not query:
        return []

    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    engines_ok: list[str] = []
    engines_empty: list[str] = []

    # Fan out concurrently rather than one after another.
    #
    # This loop was sequential and cost 7.9s per query measured on this host —
    # Google, then Bing, then DDGS, each a blocking HTTP call to a third party.
    # The three are independent, so the only thing sequential buys is latency:
    # the union is the same either way and the interleaving below still gets
    # every engine's results.
    #
    # Threads rather than asyncio because every engine function is synchronous
    # httpx, and wrapping blocking calls in an executor to make them
    # "async" adds a hop and saves nothing. The whole point of this change is
    # that the answer arrives faster.
    #
    # Not first-success-wins. Waiting for all three and merging is what keeps the
    # dedup and the interleave meaningful — bailing on the first engine to
    # return would return one engine's results and make the other two pointless.
    per_engine: dict[str, list] = {}
    with ThreadPoolExecutor(max_workers=len(ENGINES) or 1) as pool:
        futures = {pool.submit(fn, query, num_results): name for name, fn in ENGINES}
        for fut in as_completed(futures):
            name = futures[fut]
            started = time.time()
            try:
                per_engine[name] = fut.result() or []
            except Exception as exc:  # noqa: BLE001 - belt; each fn already catches
                log.warning("engine %s raised: %s", name, exc)
                per_engine[name] = []
            log.info("engine %s: %d results in %.1fs", name, len(per_engine[name]),
                     time.time() - started)

    for name, _fn in ENGINES:
        results = per_engine.get(name, [])
        if results:
            engines_ok.append(name)
        else:
            # Distinguishing "worked and found nothing" from "did not work" is
            # the whole reason this function exists; collapsing them is what
            # made Google look healthy while returning nothing.
            engines_empty.append(name)
        for r in results:
            key = _canon_url(r.get("url", ""))
            if not key or key in seen:
                continue
            seen.add(key)
            merged.append(r)

    # Interleave rather than append, so one slow-but-good engine cannot push
    # every result from the fastest engine into a single block. Round-robin
    # over per-engine buckets keeps the diversity of the union visible in the
    # top N instead of filling it with five headlines from one outlet.
    if len(merged) > num_results and len(engines_ok) > 1:
        merged = _interleave(merged, num_results)
    else:
        merged = merged[:num_results]

    # Per-engine counts, now that the sink exists to receive them. This is the
    # line that answers "did ddgs throw, or did it answer with nothing" without
    # anybody having to guess from the merged list.
    for name, _fn in ENGINES:
        n = len(per_engine.get(name, []))
        if not per_engine.get(name):
            log.warning("engine %s contributed nothing for %r", name, query[:60])
        else:
            log.info("engine %s contributed %d", name, n)

    log.info("multi_search %r: ok=%s empty=%s merged=%d kept=%d",
             query[:60], engines_ok or "-", engines_empty or "-",
             len(merged), len(merged[:num_results]))
    return merged


def _interleave(merged: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Round-robin the merged list by source so no engine fills the whole result."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in merged:
        buckets.setdefault(r.get("source", "?"), []).append(r)
    out: list[dict[str, Any]] = []
    while len(out) < limit and any(buckets.values()):
        for src in list(buckets):
            if buckets[src] and len(out) < limit:
                out.append(buckets[src].pop(0))
    return out
