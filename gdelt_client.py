#!/usr/bin/env python3
"""
GDELT DOC 2.0 client — tier 1 structured source.

GDELT indexes world news continuously and serves it as JSON. No key, no
account. Where the prose extractor has to infer that an article asserts
something, GDELT has already decided which 65 languages are newsworthy and when
each was published; what comes back is a list of real articles with real
timestamps.

Why this exists. The prose pipeline measured 0.08 facts/body across 25 news
bodies — GLiNER finds people reliably and offices unreliably, and the relation
rules need both. GDELT needs neither: it hands back documents, not assertions,
and the timestamps come from the index rather than from a model.

RATE LIMIT — read this before changing anything below.
GDELT's published limit is one request every five seconds, and it enforces it
with a hard 429 that does not carry Retry-After. Measured on this host: three
consecutive 429s at 12s and 30s intervals, then a 200 on the fourth. A limiter
of one second — the figure most docs quote — is enough to get throttled.

Fail-open on every path. A 429 returns an empty list and is logged; it never
raises. This sits behind the same query path the chat depends on, and a source
that can raise is a source that can take the answer down with it.
"""

import hashlib
import json
import os
import time

import httpx

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

# Seconds between requests. GDELT's own 429 message says "one every 5 seconds".
GDELT_MIN_INTERVAL_S = float(os.environ.get("AII_GDELT_INTERVAL", "5"))

# Responses are held for this long. GDELT's index moves on the order of
# minutes, so a 15-minute cache is stale by less than a single update cycle and
# removes almost all repeat traffic — which matters precisely because the limit
# is so tight that a retry storm would starve every other caller.
GDELT_CACHE_TTL_S = float(os.environ.get("AII_GDELT_CACHE_TTL", "900"))

USER_AGENT = "Aii/1.0 (structured-facts)"

# Process-wide: a module-level cache and a module-level lock are correct here
# because there is one query path per process, and the alternative is a limiter
# that two goroutines can both pass.
_CACHE: dict = {}
_CACHE_LOCK = __import__("threading").Lock()
_LAST_CALL = 0.0

# Set when GDELT answers 429. It sends no Retry-After, so the penalty is
# inferred from the interval already in force, scaled up on each consecutive
# refusal. Hammering a throttled endpoint does not make it answer sooner — it
# only extends the penalty — so the client stops asking and returns empty,
# which the caller cannot tell apart from "no coverage".
_BLOCKED_UNTIL = 0.0
_CONSECUTIVE_429 = 0


def _throttled() -> bool:
    return time.time() < _BLOCKED_UNTIL


def _note_throttle() -> None:
    """Back off exponentially; GDELT sends no Retry-After to honour."""
    global _BLOCKED_UNTIL, _CONSECUTIVE_429
    _CONSECUTIVE_429 += 1
    wait = min(GDELT_MIN_INTERVAL_S * (2 ** _CONSECUTIVE_429), 600.0)
    _BLOCKED_UNTIL = time.time() + wait
    _log({"event": "gdelt_backoff", "consecutive_429": _CONSECUTIVE_429,
          "wait_s": round(wait, 1)})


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


def _cache_key(topic: str, days: int) -> str:
    return hashlib.sha256(f"{topic.strip().lower()}|{days}".encode()).hexdigest()


def _throttle() -> None:
    """Block until the minimum interval since the last request has elapsed."""
    global _LAST_CALL
    wait = GDELT_MIN_INTERVAL_S - (time.time() - _LAST_CALL)
    if wait > 0:
        time.sleep(wait)
    _LAST_CALL = time.time()


def fetch_events(topic: str, days: int = 7) -> list[dict]:
    """Query GDELT DOC 2.0 for recent articles matching a topic.

    Args:
        topic: Free text. GDELT matches against article titles and bodies.
        days: How far back to look. Sent as a timespan, not a date filter.

    Returns:
        list of {"title", "url", "domain", "seendate", "source", "language",
                 "topic"}. Empty on every failure path — a dead or throttled
        GDELT must not be distinguishable from a topic with no coverage.
    """
    topic = (topic or "").strip()
    if not topic:
        return []

    if _throttled():
        _log({"event": "gdelt_skipped_backoff", "topic": topic[:120]})
        return []

    key = _cache_key(topic, days)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit and (time.time() - hit["at"]) < GDELT_CACHE_TTL_S:
            _log({"event": "gdelt_cache_hit", "topic": topic[:120],
                  "n": len(hit["rows"])})
            return list(hit["rows"])

    params = {
        "query": topic,
        "mode": "artlist",
        "format": "json",
        "maxrecords": "25",
        "timespan": f"{max(1, int(days))}d",
    }

    try:
        with _CACHE_LOCK:
            _throttle()
        resp = httpx.get(GDELT_URL, params=params,
                         headers={"User-Agent": USER_AGENT}, timeout=30.0)
    except Exception as exc:  # noqa: BLE001 — fail-open is the contract
        _log({"event": "gdelt_request_failed", "topic": topic[:120],
              "error": str(exc)[:200]})
        return []

    if resp.status_code == 429:
        # The documented limit. Not an error to raise on — it is the API
        # telling us to slow down, and the caller has a cache and a later
        # question to answer.
        _note_throttle()
        _log({"event": "gdelt_rate_limited", "topic": topic[:120],
              "interval_s": GDELT_MIN_INTERVAL_S})
        return []
    if resp.status_code != 200:
        _log({"event": "gdelt_http_error", "status": resp.status_code,
              "topic": topic[:120]})
        return []

    try:
        articles = (resp.json() or {}).get("articles") or []
    except Exception as exc:  # noqa: BLE001
        _log({"event": "gdelt_bad_json", "topic": topic[:120],
              "error": str(exc)[:200]})
        return []

    rows = []
    for a in articles:
        rows.append({
            "title": (a.get("title") or "").strip(),
            "url": (a.get("url") or "").strip(),
            "domain": (a.get("domain") or "").strip(),
            "seendate": (a.get("seendate") or "").strip(),
            "source": "gdelt",
            "language": (a.get("language") or "").strip(),
            "topic": topic,
        })

    global _CONSECUTIVE_429
    _CONSECUTIVE_429 = 0
    with _CACHE_LOCK:
        _CACHE[key] = {"at": time.time(), "rows": rows}
    _log({"event": "gdelt_ok", "topic": topic[:120], "n": len(rows)})
    return rows


def _selftest() -> None:
    """Smallest test that proves the endpoint works with the limiter in place."""
    t0 = time.time()
    rows = fetch_events("starlink india", days=7)
    print(f"fetch_events('starlink india', 7) -> {len(rows)} articles "
          f"in {time.time() - t0:.1f}s")
    for r in rows[:5]:
        print(f"  {r['seendate']}  {r['domain']:<34} {r['title'][:56]!r}")

    print("\nsecond call (should be served from cache, no network):")
    t0 = time.time()
    rows2 = fetch_events("starlink india", days=7)
    print(f"  {len(rows2)} articles in {time.time() - t0:.3f}s")

    print("\nfail-open checks:")
    print(f"  empty topic      -> {fetch_events('')}")
    print(f"  degenerate timespan -> {len(fetch_events('tamil nadu', days=0))} articles")


if __name__ == "__main__":
    _selftest()
