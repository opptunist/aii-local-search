#!/usr/bin/env python3
"""
Wikidata client — tier 1 structured source.

Wikidata is a public knowledge graph. Every claim in it is a triple with a
citation, so nothing here has to be inferred: "who currently holds office X" is
a query, not a classification task.

Why this is the source that replaces prose extraction. The GLiNER sweep
measured 0.08 facts/body across 25 real news bodies — people were found
reliably, offices unreliably, and every relation rule needs both. Wikidata asks
the opposite question and answers it directly. The article about C. Joseph
Vijay yielded zero facts because the extractor never emitted a `role_title`
span; Wikidata already knows the answer as Q528496.

TWO API SHAPES WORTH KNOWING (both measured, not documented)

1. The office entity has to be found before it can be queried. There is no
   "office named X" lookup in SPARQL itself, so this uses the
   wbsearchentities API to get a QID and then queries P1308 (officeholder)
   against it.

2. The officeholder often has NO English label. Q528496 — which is C. Joseph
   Vijay — has `labels: {ta: 'விஜய்'}` and no `en` label at all, so
   `SERVICE wikibase:label` returns the bare QID as the label. The fix is a
   fallback chain: English label, then any label, then the enwiki sitelink
   title, then the QID itself. For Q528496 the sitelink is exactly
   "C. Joseph Vijay", so the answer is recoverable without guessing.

Fail-open on every path. Network down, throttled, malformed JSON, no such
office: all return an empty list.
"""

import hashlib
import json
import os
import threading
import time

import httpx

WIKIDATA_API = "https://www.wikidata.org/w/api.php"
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
USER_AGENT = "Aii/1.0 (structured-facts)"

# One request a second. The SPARQL endpoint is a shared public service and
# throttles anonymous callers harder than this, but the sweep worker asks it
# bounded questions on a six-hour cadence, so 1/s keeps it well inside that.
WIKIDATA_MIN_INTERVAL_S = float(os.environ.get("AII_WIKIDATA_INTERVAL", "1"))

# Fifteen minutes. An officeholder does not change on the timescale of a chat
# session, and the answer is a well-formed triple either way, so holding it for
# a quarter of an hour costs nothing in freshness and removes the repeat
# traffic that would otherwise spend the rate budget on questions already
# answered.
WIKIDATA_CACHE_TTL_S = float(os.environ.get("AII_WIKIDATA_CACHE_TTL", "900"))

_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()
_LAST_CALL = 0.0

# Set when the endpoint answers 429. Both the SPARQL service and wbsearchentities
# are shared, anonymous, public infrastructure: they throttle hard, and the
# SPARQL service answers a burst with `Retry-After: 1000`. Hammering a throttled
# endpoint does not make it answer sooner, it only extends the penalty and
# spends the worker's whole time budget being told to stop. So the client stops
# asking until the penalty has elapsed, and returns empty in the meantime —
# which is indistinguishable, to the caller, from "no answer available".
_BLOCKED_UNTIL = 0.0

# Upper bound on how long a single penalty is honoured. A 429 that asks for
# 1000s would otherwise silence the source for 17 minutes, which is longer than
# the 15-minute cache and long enough for a scheduled worker to wake up, find
# the source asleep, and do nothing. The cache TTL is the natural ceiling: by
# the time the block expires every cached answer has aged out anyway.
_MAX_BLOCK_S = float(os.environ.get("AII_WIKIDATA_MAX_BLOCK", str(WIKIDATA_CACHE_TTL_S)))


def _throttled() -> bool:
    return time.time() < _BLOCKED_UNTIL


def _note_throttle(resp) -> None:
    """Honour Retry-After, capped, and stop calling until it passes."""
    global _BLOCKED_UNTIL
    raw = ""
    try:
        raw = (resp.headers.get("retry-after") or "").strip()
    except Exception:
        raw = ""
    try:
        wait = float(raw)
    except (TypeError, ValueError):
        wait = WIKIDATA_MIN_INTERVAL_S * 5
    wait = max(WIKIDATA_MIN_INTERVAL_S, min(wait, _MAX_BLOCK_S))
    _BLOCKED_UNTIL = time.time() + wait
    _log({"event": "wikidata_throttled", "retry_after_s": wait})

# P1308 is officeholder, as a statement (not a direct truth value): it carries
# qualifiers such as P580 (start time) and P582 (end time) that a plain
# truthy lookup would throw away.
_HOLDER_QUERY = """
SELECT ?holder ?holderLabel ?start ?end WHERE {{
  wd:{qid} p:P1308 ?statement .
  ?statement ps:P1308 ?holder .
  OPTIONAL {{ ?statement pq:P580 ?start }}
  OPTIONAL {{ ?statement pq:P582 ?end }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
"""


def _log(event: dict) -> None:
    event.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    try:
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "logs", "structured_sources.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _cache_key(prefix: str, *parts: str) -> str:
    return hashlib.sha256(
        f"{prefix}|{'|'.join(p.strip().lower() for p in parts)}".encode()).hexdigest()


def _cached(key: str):
    """Return a cached value if it is still fresh, else None."""
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit and (time.time() - hit["at"]) < WIKIDATA_CACHE_TTL_S:
            return hit["value"]
    return None


def _store(key: str, value) -> None:
    with _CACHE_LOCK:
        _CACHE[key] = {"at": time.time(), "value": value}


def _throttle() -> None:
    """Block until the minimum interval since the last request has elapsed.

    Under the same lock as the cache: two threads arriving together must not
    both read a stale _LAST_CALL and both spend the interval.
    """
    global _LAST_CALL
    with _CACHE_LOCK:
        wait = WIKIDATA_MIN_INTERVAL_S - (time.time() - _LAST_CALL)
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL = time.time()


def _search_entity(name: str) -> str:
    """Resolve a human-readable office name to a Wikidata QID. '' on failure."""
    name = (name or "").strip()
    if not name:
        return ""
    if _throttled():
        _log({"event": "wikidata_skipped_throttled", "call": "search",
              "name": name[:120]})
        return ""
    key = _cache_key("entity", name)
    hit = _cached(key)
    if hit is not None:
        return hit
    try:
        _throttle()
        resp = httpx.get(
            WIKIDATA_API,
            params={
                "action": "wbsearchentities",
                "search": name,
                "language": "en",
                "uselang": "en",
                "format": "json",
                "limit": 5,
                "type": "item",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=30.0,
        )
        if resp.status_code == 429:
            _note_throttle(resp)
            return ""
        if resp.status_code != 200:
            return ""
        hits = (resp.json() or {}).get("search") or []
    except Exception as exc:  # noqa: BLE001
        _log({"event": "wikidata_search_failed", "name": name[:120],
              "error": str(exc)[:200]})
        return ""

    # Exact label match wins outright. The search is relevance-ranked, so for a
    # name that does exist as an item, a later fuzzy hit must not displace it.
    qid = ""
    for h in hits:
        if (h.get("label") or "").strip().lower() == name.lower():
            qid = h.get("id") or ""
            break
    if not qid:
        qid = (hits[0].get("id") if hits else "") or ""
    _store(key, qid)
    return qid


def _human_name(qid: str) -> str:
    """Best available human-readable name for a QID.

    English label, then any label at all, then the English Wikipedia sitelink,
    then the QID. The sitelink step is what makes C. Joseph Vijay resolvable:
    the item carries no English label, so the sitelink is the only English text
    attached to it.
    """
    if not qid:
        return ""
    if _throttled():
        return qid
    key = _cache_key("human", qid)
    hit = _cached(key)
    if hit is not None:
        return hit
    try:
        _throttle()
        resp = httpx.get(
            WIKIDATA_API,
            params={
                "action": "wbgetentities",
                "ids": qid,
                "props": "labels|sitelinks/urls",
                "languages": "en|ta|hi|ta-IN|en-IN",
                "sitefilter": "enwiki",
                "format": "json",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=30.0,
        )
        if resp.status_code != 200:
            return qid
        entity = ((resp.json() or {}).get("entities") or {}).get(qid) or {}
    except Exception as exc:  # noqa: BLE001
        _log({"event": "wikidata_label_failed", "qid": qid,
              "error": str(exc)[:200]})
        return qid

    labels = entity.get("labels") or {}
    # English label first.
    for key in ("en", "en-in"):
        val = (labels.get(key) or {}).get("value")
        if val:
            _store(key, val)
            return val
    # Then the English Wikipedia article title, and deliberately BEFORE any
    # non-English label. Q528496 — C. Joseph Vijay — carries only a Tamil
    # label ("விஜய்"), so taking the first label in any language returns a
    # name an English-language caller cannot use. Its enwiki sitelink is
    # exactly "C. Joseph Vijay", which is the name that belongs in a prompt.
    sitelink = (entity.get("sitelinks") or {}).get("enwiki") or {}
    if sitelink.get("title"):
        _store(key, sitelink["title"])
        return sitelink["title"]
    # Then any label at all, so a person with no English article is still
    # represented by their name in some script rather than by a QID.
    for lab in labels.values():
        if (lab or {}).get("value"):
            _store(key, lab["value"])
            return lab["value"]
    _store(key, qid)
    return qid


def query_officeholder(office_name: str) -> list[dict]:
    """Query Wikidata for the current officeholders of a position.

    Args:
        office_name: Human-readable office, e.g. "Chief Minister of Tamil Nadu".

    Returns:
        [{"person": "C. Joseph Vijay", "since": "2026-05-10",
          "office": "Chief Minister of Tamil Nadu", "source": "wikidata",
          "qid": "Q528496", "office_qid": "Q24040821", "url": "https://..."}]
        Empty list on any failure, including "no such office".
    """
    office_name = (office_name or "").strip()
    if not office_name:
        return []

    if _throttled():
        _log({"event": "wikidata_skipped_throttled", "call": "office",
              "office": office_name[:120]})
        return []

    cache_key = _cache_key("office", office_name)
    hit = _cached(cache_key)
    if hit is not None:
        _log({"event": "wikidata_cache_hit", "office": office_name[:120],
              "n": len(hit)})
        return list(hit)

    qid = _search_entity(office_name)
    if not qid:
        _log({"event": "wikidata_office_not_found", "office": office_name[:120]})
        return []

    try:
        _throttle()
        resp = httpx.get(
            WIKIDATA_SPARQL,
            params={"query": _HOLDER_QUERY.format(qid=qid), "format": "json"},
            headers={"User-Agent": USER_AGENT,
                     "Accept": "application/sparql-results+json"},
            timeout=45.0,
        )
        if resp.status_code == 429:
            _note_throttle(resp)
            _log({"event": "wikidata_sparql_throttled",
                  "office": office_name[:120]})
            return []
        if resp.status_code != 200:
            _log({"event": "wikidata_sparql_error",
                  "status": resp.status_code, "office": office_name[:120]})
            return []
        bindings = ((resp.json() or {}).get("results") or {}).get("bindings") or []
    except Exception as exc:  # noqa: BLE001
        _log({"event": "wikidata_sparql_failed", "office": office_name[:120],
              "error": str(exc)[:200]})
        return []

    out = []
    for b in bindings:
        holder_qid = (b.get("holder") or {}).get("value", "").rsplit("/", 1)[-1]
        if not holder_qid:
            continue
        # The label service hands back the QID when no English label exists,
        # which is a value and not a placeholder — it has to be detected, or
        # the row says "Q528496" where it should say "C. Joseph Vijay".
        label = (b.get("holderLabel") or {}).get("value") or ""
        person = label if label and not label.startswith("Q") else _human_name(holder_qid)
        since = (b.get("start") or {}).get("value", "") or ""
        until = (b.get("end") or {}).get("value", "") or ""
        out.append({
            "person": person,
            "since": since[:10],
            "until": until[:10],
            "office": office_name,
            "source": "wikidata",
            "qid": holder_qid,
            "office_qid": qid,
            "url": f"https://www.wikidata.org/wiki/{holder_qid}",
        })

    _store(cache_key, out)
    _log({"event": "wikidata_officeholder_ok", "office": office_name[:120],
          "office_qid": qid, "n": len(out)})
    return out


def _selftest() -> None:
    """Smallest test that proves the endpoint works end to end."""
    for office in ("Chief Minister of Tamil Nadu",
                   "Prime Minister of India",
                   "President of India",
                   "Office of the Prime Minister of Nowhere"):
        rows = query_officeholder(office)
        print(f"\nquery_officeholder({office!r}) -> {len(rows)}")
        for r in rows:
            print(f"    {r['person']!r} since {r['since'] or '?'} "
                  f"[{r['qid']}] via {r['office_qid']}")

    print("\nfail-open checks:")
    print(f"  empty name -> {query_officeholder('')}")


if __name__ == "__main__":
    _selftest()
