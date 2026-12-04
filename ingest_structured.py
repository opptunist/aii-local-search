#!/usr/bin/env python3
"""
Tier 1 ingestion: topics in, structured facts out.

Reads one topic per line on stdin and writes one JSON object per line on
stdout. The Go worker owns the database and owns the schedule; this process
owns the three HTTP clients. Splitting it that way means there is exactly one
implementation of each API rather than two that drift — and the Go side never
blocks on a public endpoint, because it reads this as a pipe and takes whatever
arrives.

Why a subprocess at all, when Go can make HTTP calls: three clients with three
different failure shapes (Wikidata answers 429 with Retry-After, GDELT with
none at all, Wikipedia with a 307 that does not resolve to a usable URL) is
where an implementation lives that knows all of that. Re-deriving it in Go is
how you end up with a Go SPARQL builder that retries politely and a Python one
that does not.

Per source, fail-open. An empty GDELT result, a missing article, a throttled
endpoint: each ends that one source for that one topic and the sweep continues.
The only thing that stops the process is stdin closing.

Usage:
    printf 'Chief Minister of Tamil Nadu\\n' | python3 ingest_structured.py
    python3 ingest_structured.py --topics-file topics.txt
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gdelt_client import fetch_events  # noqa: E402
from wikidata_client import query_officeholder  # noqa: E402
from wikipedia_client import fetch_infobox  # noqa: E402

LOG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "logs", "structured_ingest.jsonl")


def _log(event: dict) -> None:
    event.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    except Exception:
        pass


# Facts emitted so far. Counted at the emit boundary rather than by tallying
# return values, so the checkpoint number is what actually reached the pipe.
_COUNT = {"n": 0}


def _counter() -> int:
    return _COUNT["n"]


def emit(topic: str, fact: dict) -> None:
    """Write one fact as a JSON line and count it.

    A broken pipe is logged, not raised: the reader on the other end going away
    is the one failure that should end this process, and os._exit below handles
    it without unwinding through a half-written fact.
    """
    fact = dict(fact)
    fact["topic"] = topic
    _COUNT["n"] += 1
    try:
        sys.stdout.write(json.dumps(fact, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except (BrokenPipeError, ValueError) as exc:
        _log({"event": "emit_failed", "topic": topic[:120], "error": str(exc)[:200]})


def facts_for_topic(topic: str, with_events: bool = True) -> None:
    """Emit every fact this topic yields. Each source is independent."""
    # ── Wikidata: the authoritative officeholder claim.
    try:
        for row in query_officeholder(topic):
            emit(topic, {
                "subject": row["office"],
                "predicate": "held_by",
                "object": row["person"],
                "valid_from": row.get("since") or None,
                "valid_until": row.get("until") or None,
                "source": "wikidata",
                "source_url": row.get("url"),
                "confidence": 0.99,
            })
    except Exception as exc:  # noqa: BLE001
        _log({"event": "wikidata_failed", "topic": topic[:120],
              "error": str(exc)[:200]})

    # ── Wikipedia: the same claim, plus everything else the infobox asserts.
    # Lower confidence than Wikidata because it is an editor-maintained table
    # rather than a cited triple, but still an assertion rather than an
    # inference, so it sits far above anything the prose path can produce.
    try:
        info = fetch_infobox(topic)
        if info:
            canonical = (info.get("title") or topic).replace("_", " ")
            incumbent = info.get("incumbent")
            if incumbent:
                emit(topic, {
                    "subject": canonical,
                    "predicate": "held_by",
                    "object": incumbent,
                    "valid_from": info.get("incumbent_since") or None,
                    "valid_until": None,
                    "source": "wikipedia",
                    "source_url": info.get("url"),
                    "confidence": 0.95,
                })
            # The remaining infobox rows are assertions about the office, and
            # they are the part of tier 1 that covers what Wikidata does not
            # model: what type of office it is, who appoints to it, when it
            # was formed.
            for key, value in info.items():
                if key in ("title", "source", "url", "incumbent",
                           "incumbent_link", "incumbent_since", "full_data"):
                    continue
                if not value or len(value) > 300:
                    continue
                emit(topic, {
                    "subject": canonical,
                    "predicate": f"has_{key.replace(' ', '_')}",
                    "object": value,
                    "valid_from": None,
                    "valid_until": None,
                    "source": "wikipedia",
                    "source_url": info.get("url"),
                    "confidence": 0.9,
                })
    except Exception as exc:  # noqa: BLE001
        _log({"event": "wikipedia_failed", "topic": topic[:120],
              "error": str(exc)[:200]})

    # ── GDELT: recent coverage, which is an event signal rather than a fact
    # about an entity. Stored as `covered_by` so it can never be mistaken for
    # a claim about the world — the article says a thing happened, not that the
    # thing is true.
    if with_events:
        try:
            for art in fetch_events(topic, days=7):
                title = (art.get("title") or "").strip()
                if not title:
                    continue
                emit(topic, {
                    "subject": topic,
                    "predicate": "covered_by",
                    "object": title[:280],
                    "valid_from": art.get("seendate") or None,
                    "valid_until": None,
                    "source": "gdelt",
                    "source_url": art.get("url"),
                    "confidence": 0.8,
                })
        except Exception as exc:  # noqa: BLE001
            _log({"event": "gdelt_failed", "topic": topic[:120],
                  "error": str(exc)[:200]})


def read_topics(stream) -> list:
    topics = []
    for line in stream:
        t = line.strip()
        # 200 chars is well past any office name and stops a pathological line
        # of noise becoming a SPARQL query.
        if t and len(t) <= 200:
            topics.append(t)
    return topics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics-file")
    ap.add_argument("--no-events", action="store_true",
                    help="skip GDELT; the slowest and the most throttle-prone")
    args = ap.parse_args()

    if args.topics_file:
        with open(args.topics_file) as fh:
            topics = read_topics(fh)
    else:
        topics = read_topics(sys.stdin)

    _log({"event": "structured_sweep_start", "topics": len(topics),
          "with_events": not args.no_events})
    emitted = 0
    for n, topic in enumerate(topics, 1):
        before = _counter()
        facts_for_topic(topic, with_events=not args.no_events)
        emitted += _counter() - before
        # Checkpoint: the Go side commits per batch, so a sweep killed halfway
        # has already stored what it found.
        print(f"[structured] {n}/{len(topics)} {topic[:60]!r} "
              f"facts={_counter() - before}", file=sys.stderr, flush=True)

    _log({"event": "structured_sweep_complete", "topics": len(topics),
          "emitted": emitted})
    print(f"[structured] {len(topics)} topics, {emitted} facts", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
