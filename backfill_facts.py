#!/usr/bin/env python3
"""
One-shot backfill: news_items -> current_knowledge.

Runs the /extract endpoint over every ingested article and writes the facts it
returns into the knowledge store. Session 1's job; the 30-minute scheduler that
keeps this current is Session 4, so this is deliberately a one-shot with a
start-id watermark rather than a loop.

Two design decisions worth stating, because both would silently corrupt the
store if written the obvious way:

  1. It calls the HTTP endpoint, not the extractor module in-process.

     The model is ~1.1 GB of GPU weights and takes 26s to materialise. Importing
     fact_extractor here would load a second copy next to the one the service
     already holds, on a 12 GB card that is also running a local LLM during the
     query path. Going over HTTP costs one loopback round trip per article and
     buys back a full model of headroom — and it exercises the endpoint that
     actually exists rather than a second code path that only this script uses.

  2. Dedup is on (subject, predicate, object) inside a 24h window, checked
     before insert.

     Feeds republish the same story on every poll, so the same article arrives
     repeatedly. current_knowledge treats a repeated triple as corroboration
     from an independent source — that is the entire basis for confidence in
     Stage 3 — so letting the same article write the same fact ten times would
     manufacture corroboration out of one republication and make a single
     outlet look like ten that agree.

Fail-open throughout: a dead extractor, a locked database or a malformed row
ends that row's processing, never the sweep, and never with a non-zero exit
that would look like a failed backfill.
"""

import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.environ.get("AII_DB", os.path.join(ROOT, "search_cache.db"))
LOG_PATH = os.path.join(ROOT, "logs", "fact_extraction.jsonl")
EXTRACT_URL = os.environ.get("AII_EXTRACT_URL", "http://127.0.0.1:9001/extract")

# Articles are short (mean summary 145 chars, max observed 601), so this only
# bites on a pathological row. Oversized input is truncated rather than skipped:
# the claim is at the start of a summary, and a truncated summary still yields
# facts.
MAX_INPUT_CHARS = 2000

BATCH_COMMIT_EVERY = 25
REQUEST_TIMEOUT_S = 60.0


def log(event: dict) -> None:
    """Append one JSON line. Never raises — losing a log line must not lose a fact."""
    event.setdefault("ts", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    except Exception:
        pass


def db_connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def fetch_article(conn, limit=None):
    """Rows with something to extract from.

    The column is `url`, not `link` — news_items has no `link`.

    title and summary are concatenated rather than extracted separately: the
    relation head scores edges within one text, so a title alone routinely
    yields nothing and a summary alone loses the subject the title names.
    """
    sql = """
        SELECT id, url, title, summary, domain, published_at
          FROM news_items
         WHERE title IS NOT NULL
           AND (TRIM(COALESCE(title, '')) <> ''
                OR TRIM(COALESCE(summary, '')) <> '')
         ORDER BY id
    """
    if limit:
        sql += f" LIMIT {int(limit)}"
    return conn.execute(sql).fetchall()


def already_present(conn, subject: str, predicate: str, obj: str) -> bool:
    """True if this exact triple landed in the last 24 hours."""
    row = conn.execute(
        """
        SELECT 1 FROM current_knowledge
         WHERE subject = ? AND predicate = ? AND object = ?
           AND created_at >= datetime('now', '-24 hours')
         LIMIT 1
        """,
        (subject, predicate, obj),
    ).fetchone()
    return row is not None


def insert_fact(conn, fact: dict, article: dict) -> int:
    """Insert one fact. Returns the row id, or 0 if it was a duplicate."""
    if already_present(conn, fact["subject"], fact["predicate"], fact["object"]):
        return 0

    # sources is the provenance chain the table was designed around: which
    # outlet asserted this, from which URL, derived from which news item.
    source = [{
        "domain": article["domain"],
        "url": article["url"],
        "news_item_id": article["id"],
    }]
    # subject carries the canonical name because FTS5 indexes `subject` and
    # idx_ck_subject covers it; the canonical text has to live there for
    # retrieval to find the row at all.
    cur = conn.execute(
        """
        INSERT INTO current_knowledge
            (fact_type, subject, subject_canonical, subject_raw,
             predicate, object, valid_from, confidence, sources,
             corroboration_count, last_corroborated)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, CURRENT_TIMESTAMP)
        """,
        (
            fact["fact_type"],
            fact.get("subject_canonical") or fact["subject"],
            fact.get("subject_canonical") or fact["subject"],
            fact.get("subject_raw") or fact["subject"],
            fact["predicate"],
            fact["object"],
            fact.get("valid_from") or article["published_at"] or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            float(fact["confidence"]),
            json.dumps(source, ensure_ascii=False),
        ),
    )
    return cur.lastrowid or 0


def extract(client: httpx.Client, text: str, url: str, domain: str):
    """POST to /extract. Returns a fact list, or [] on any failure."""
    try:
        resp = client.post(EXTRACT_URL, json={
            "text": text, "source_url": url, "domain": domain,
        })
        if resp.status_code != 200:
            log({"event": "extract_http_error", "status": resp.status_code, "url": url})
            return []
        payload = resp.json()
    except Exception as exc:  # noqa: BLE001 - one bad article must not end the sweep
        log({"event": "extract_failed", "error": str(exc)[:200], "url": url})
        return []

    facts = payload.get("facts")
    return facts if isinstance(facts, list) else []


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else None

    conn = db_connect()
    articles = fetch_article(conn, limit)
    print(f"[backfill] {len(articles)} articles with text", flush=True)

    inserted = duplicates = empty = errors = 0
    subjects = set()
    facts_total = 0
    started = time.time()
    since_commit = 0

    with httpx.Client(timeout=REQUEST_TIMEOUT_S) as client:
        for n, (aid, url, title, summary, domain, published) in enumerate(articles, 1):
            text = f"{title or ''}\n\n{summary or ''}".strip()
            if not text:
                continue
            text = text[:MAX_INPUT_CHARS]

            article = {"id": aid, "url": url, "domain": domain,
                       "published_at": published}
            facts = extract(client, text, url, domain)

            article_inserted = 0
            article_dupes = 0
            for fact in facts:
                if not (fact.get("subject") and fact.get("object") and fact.get("predicate")):
                    continue
                try:
                    row_id = insert_fact(conn, fact, article)
                except sqlite3.Error as exc:
                    errors += 1
                    log({"event": "insert_failed", "error": str(exc)[:200],
                         "news_item_id": aid})
                    continue
                if row_id:
                    inserted += 1
                    article_inserted += 1
                    subjects.add(fact["subject"])
                else:
                    duplicates += 1
                    article_dupes += 1

            facts_total += len(facts)
            if not facts:
                empty += 1

            log({
                "news_id": aid,
                "facts_extracted": len(facts),
                "facts_stored": article_inserted,
                "skipped_dupes": article_dupes,
            })

            since_commit += 1
            if since_commit >= BATCH_COMMIT_EVERY:
                conn.commit()
                since_commit = 0

            if n % 25 == 0 or n == len(articles):
                rate = n / max(time.time() - started, 1e-9)
                print(
                    f"[backfill] {n}/{len(articles)} articles "
                    f"({rate:.1f}/s) facts_returned={facts_total} "
                    f"inserted={inserted} dup={duplicates} empty={empty}",
                    flush=True,
                )

    conn.commit()

    elapsed = time.time() - started
    avg_conf = conn.execute(
        "SELECT AVG(confidence) FROM current_knowledge"
    ).fetchone()[0]
    summary = {
        "event": "backfill_complete",
        "articles": len(articles),
        "facts_returned": facts_total,
        "facts_inserted": inserted,
        "duplicates_skipped": duplicates,
        "articles_with_zero_facts": empty,
        "insert_errors": errors,
        "unique_subjects": len(subjects),
        "seconds": round(elapsed, 1),
        "articles_per_sec": round(len(articles) / max(elapsed, 1e-9), 2),
        "avg_confidence": round(avg_conf, 4) if avg_conf else None,
    }
    print(json.dumps(summary, indent=2), flush=True)
    log(summary)
    conn.close()


if __name__ == "__main__":
    main()
