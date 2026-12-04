# aii-local-search

**Zero-Paid-API Local Search, SSRF-Safe Article Extraction, and Structured Fact Ingestion Service (FastAPI + SQLite + Wikipedia/Wikidata/GDELT).**

By [Aswin V (@opptunist)](https://github.com/opptunist) · Apache-2.0 License

---

## Why This Exists

Hosted web-search APIs bill per query and turn agentic search loops into recurring SaaS costs, while naive `try/except` scraper wrappers confuse upstream blocks (e.g., empty 0-result responses) with empty search results. `aii-local-search` packages the production search and structured-fact retrieval layer for local AI assistants:

1. **Multi-Engine Race + Cache (`search_engines.py`, `server.py`):** Queries `ddgs` + Bing HTML unwrapping (`base64` redirect decode) + optional fallback engines under an `8s` [F:server.py] per-call ceiling, `30 req/min` [F:server.py] global rate guard, SQLite TTL cache, and fail-open degradation (never returns HTTP `500` on chat paths).
2. **SSRF-Hardened Article Extraction (`server.py` -> `_reaches_private_network`):** Resolves hostnames with `socket.getaddrinfo` before fetching via `trafilatura` to block loopback, RFC-1918 private, and `169.254.169.254` cloud-metadata targets.
3. **Structured Fact Ingestion (`wikipedia_client.py`, `wikidata_client.py`, `gdelt_client.py`, `ingest_structured.py`):** Fetches officeholders/entities from Wikidata SPARQL (respecting `429 Retry-After`), Wikipedia infoboxes, and GDELT news feeds.
4. **Precision-First Fact Extraction (`extractor.py`, `backfill_facts.py`):** Combines GLiNER entity spans with literal connective matching after proving relation-head-only extractors fail on interrogative/conditional prose.

---

## Repository Layout

```text
aii-local-search/
├── server.py               # FastAPI search & /fetch extraction service (SQLite cache + SSRF guard)
├── search_engines.py       # Multi-engine search, URL canonicalizer, Bing redirect unwrapper
├── extractor.py            # GLiNER + literal-connective (S, P, O) triple extractor
├── wikipedia_client.py     # Wikipedia REST + infobox fact client
├── wikidata_client.py      # Wikidata SPARQL officeholder & entity client
├── gdelt_client.py         # GDELT live news event client
├── ingest_structured.py    # Stdin/stdout Tier-1 structured ingestion worker
├── backfill_facts.py       # Deduplicated news -> SQLite fact backfill
├── tests/
│   └── test_search_core.py # Offline URL canonicalization, Bing unwrap & SSRF tests
└── requirements.txt
```

---

## Quickstart

```bash
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 9001

# Run offline core tests (requires fastapi + pydantic; ddgs/trafilatura only needed at runtime)
python -m unittest discover -s tests -v
```

*(Note: Configure the SQLite cache file path via `PYSEARCH_DB=./search_cache.db`.)*
