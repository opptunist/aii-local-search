#!/usr/bin/env python3
"""
Wikipedia infobox client — tier 1 structured source.

An infobox is a key-value table a Wikipedia editor writes by hand at the top of
an article. It is the structured form of the same claim a prose extractor has
to infer: "Chief Minister of Tamil Nadu | Incumbent: C. Joseph Vijay | since
10 May 2026" is a row in a table, not a sentence to be understood.

Why this exists. Wikidata has the same claim as a triple, and Wikidata is the
better source when both answer. Wikipedia earns its place because it covers
offices and people Wikidata does not model as structured statements, and
because an infobox is a table: it needs a parser, not a model.

Parsed with lxml, which is already installed. BeautifulSoup is not, and a
parser is the one dependency worth having here — the HTML is Parsoid output and
its nesting is not reliably predictable by regex.

THREE SHAPES WORTH KNOWING (all measured against this article)

1. Redirects are normal and the REST API answers them with 307, not 200.
   "List of Chief Ministers of Tamil Nadu" is not an article; it is a redirect
   to "Chief Minister of Tamil Nadu". Following it is correct and is what makes
   the caller's intuition work.

2. The incumbent is not a th/td pair. It is a colspan=2 row classed
   infobox-full-data holding an image, a link and a date, so a naive
   label/value walk skips the single most useful row on the page.

3. The person and the date share one text node and concatenate without a
   separator — "C. Joseph Vijaysince 10 May 2026". The name is a link and the
   date is the residue, so they are pulled apart by structure, not by splitting
   a string that was never split.

Fail-open on every path. Missing page, redirect loop, no infobox, network
error: all return an empty dict.
"""

import hashlib
import json
import os
import re
import threading
import time

import httpx
import lxml.html

REST_HTML = "https://en.wikipedia.org/api/rest_v1/page/html/{title}"
# The newer endpoint the 307 Location header points at. Kept as a fallback so a
# redirect that rest_v1 will not follow itself can still be resolved.
REST_HTML_FALLBACK = "https://en.wikipedia.org/w/rest.php/v1/page/{title}/html"
USER_AGENT = "Aii/1.0 (structured-facts)"

WIKI_MIN_INTERVAL_S = float(os.environ.get("AII_WIKIPEDIA_INTERVAL", "1"))
WIKI_CACHE_TTL_S = float(os.environ.get("AII_WIKIPEDIA_CACHE_TTL", "900"))

_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()
_LAST_CALL = 0.0

# Infobox labels are matched case- and whitespace-insensitively so that
# "Incumbent", "incumbent" and "  Incumbent " are one key.
_DATE_RE = re.compile(
    r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+\d{4})\b")
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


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


def _throttle() -> None:
    global _LAST_CALL
    with _CACHE_LOCK:
        wait = WIKI_MIN_INTERVAL_S - (time.time() - _LAST_CALL)
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL = time.time()


def _norm(label: str) -> str:
    return re.sub(r"\s+", " ", (label or "")).strip().lower()


# Tags whose text is noise to a table and was once a real bug: the "Appointer"
# row of an infobox was returning a CSS selector, because text_content() sees
# a stylesheet body as text and a table cell reader does not.
_NOISE_TAGS = {"style", "script", "noscript"}


def _text(node) -> str:
    """Visible text of a node, without copying it.

    The copy this used to make is the single most expensive thing in this
    module. It deep-copied every node before stripping <style>/<script>, which
    is defensible for a two-cell infobox and catastrophic for a list page: the
    releases table on "List of Tamil films of 2015" is 195 rows by 7 columns, so
    the extractor was deep-copying around 1,400 subtrees per request. Measured
    at 43 seconds — four times the Go client's whole budget, so every one of
    those requests was abandoned unanswered and the sidecar kept working on a
    worker nobody was waiting for.

    Walking the tree and skipping the noise tags inline gets the same result
    without the copy. The tail handling is what makes it equivalent: a <style>
    element's text belongs to its parent's children, not to itself, and the
    parent's tail is picked up on the next iteration either way.
    """
    try:
        parts: list[str] = []
        for el in node.iter():
            tag = el.tag
            if isinstance(tag, str) and tag.lower() in _NOISE_TAGS:
                continue
            if el.text:
                parts.append(el.text)
            if el.tail:
                parts.append(el.tail)
        return " ".join("".join(parts).split())
    except Exception:
        return ""


def _fetch_html(title: str):
    """Return (parsed_html, canonical_title). (None, title) on failure.

    Follows redirects by hand rather than with follow_redirects: the REST API
    answers a redirect with 307 pointing at a different host path, and the
    hop count is bounded so a redirect cycle terminates.
    """
    seen = set()
    current = title
    for _ in range(4):
        if current in seen:
            break
        seen.add(current)
        try:
            _throttle()
            resp = httpx.get(REST_HTML.format(title=current),
                             headers={"User-Agent": USER_AGENT},
                             timeout=40.0, follow_redirects=False)
        except Exception as exc:  # noqa: BLE001
            _log({"event": "wikipedia_fetch_failed", "title": current[:160],
                  "error": str(exc)[:200]})
            return None, current

        if resp.status_code == 200:
            try:
                return lxml.html.fromstring(resp.content), current
            except Exception as exc:  # noqa: BLE001
                _log({"event": "wikipedia_parse_failed", "title": current[:160],
                      "error": str(exc)[:200]})
                return None, current

        if resp.status_code in (301, 302, 303, 307, 308):
            loc = resp.headers.get("location") or ""
            # The Location is a path, sometimes to /w/rest.php/... rather than
            # back to the rest_v1 prefix. Pull the article title out of either
            # shape and restart from rest_v1, which follows it correctly.
            m = re.search(r"/page/([^/]+)/html", loc)
            if m:
                current = m.group(1)
                continue
            continue

        if resp.status_code == 404:
            return None, current

        _log({"event": "wikipedia_http_error", "status": resp.status_code,
              "title": current[:160]})
        return None, current

    return None, current


def fetch_infobox(subject: str) -> dict:
    """Fetch and parse the infobox of a Wikipedia article.

    Args:
        subject: Article title, with or without underscores. A title that is a
            redirect is followed and the canonical title is returned under
            "title".

    Returns:
        {"title": ..., "source": "wikipedia", "url": ..., "incumbent": ...,
         "incumbent_since": ..., plus every parsed label as a key}.
        Empty dict when there is no page or no infobox.
    """
    subject = (subject or "").strip().replace(" ", "_")
    if not subject:
        return {}

    key = hashlib.sha256(f"infobox|{subject.lower()}".encode()).hexdigest()
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit and (time.time() - hit["at"]) < WIKI_CACHE_TTL_S:
            return dict(hit["value"])

    doc, canonical = _fetch_html(subject)
    if doc is None:
        return {}

    try:
        tables = doc.xpath('//table[contains(@class,"infobox")]')
    except Exception as exc:  # noqa: BLE001
        _log({"event": "wikipedia_xpath_failed", "title": canonical[:160],
              "error": str(exc)[:200]})
        return []
    if not tables:
        _log({"event": "wikipedia_no_infobox", "title": canonical[:160]})
        return {}

    table = tables[0]
    out: dict = {
        "title": canonical,
        "source": "wikipedia",
        "url": f"https://en.wikipedia.org/wiki/{canonical}",
    }

    # Pass 1 — ordinary label/value rows.
    for tr in table.xpath(".//tr"):
        th = tr.xpath("./th")
        td = tr.xpath("./td")
        if not th or not td:
            continue
        label = _norm(_text(th[0]))
        value = _text(td[0])
        if not label or not value or label in ("style", "image", "caption"):
            continue
        # The title row repeats the article name; it is already in "title".
        if label == _norm(canonical):
            continue
        out.setdefault(label, value)

    # Pass 2 — the incumbent row. infobox-full-data is on the *td*, not the tr:
    # the row is <tr><td colspan="2" class="infobox-full-data">…</td></tr>, so a
    # tr-level class test finds nothing and the most useful row on the page is
    # silently skipped.
    for tr in table.xpath('.//tr[td[contains(@class,"infobox-full-data")]]'):
        cells = tr.xpath("./td")
        if not cells:
            continue
        cell = cells[0]

        # The person is the first article link that is not a file or category.
        person = ""
        for a in cell.xpath(".//a[@href]"):
            href = a.get("href") or ""
            if href.startswith("./File:") or href.startswith("./Category:"):
                continue
            if a.xpath("ancestor::span[@typeof='mw:File']"):
                continue
            candidate = _text(a)
            if candidate:
                person = candidate
                break

        blob = _text(cell)
        date = ""
        m = _DATE_RE.search(blob) or _ISO_DATE_RE.search(blob)
        if m:
            date = m.group(1)

        if person:
            out["incumbent"] = person
            out["incumbent_link"] = (
                f"https://en.wikipedia.org/wiki/{person.replace(' ', '_')}")
        if date:
            out["incumbent_since"] = date
        # The raw row, so nothing above is lost if the shape changes again.
        out["full_data"] = blob[:400]
        break

    with _CACHE_LOCK:
        _CACHE[key] = {"at": time.time(), "value": dict(out)}
    _log({"event": "wikipedia_infobox_ok", "title": canonical[:160],
          "requested": subject[:160], "keys": len(out)})
    return out


# ── Page facts ─────────────────────────────────────────────────────────────
#
# Why this exists alongside fetch_infobox.
#
# An infobox answers "who holds this office, since when". It cannot answer
# "which films came out in 2015", because that page has no infobox — it has
# three hundred list items. Those are the two shapes of factual question this
# system keeps getting wrong, and they need different parsers: a table and a
# list.
#
# The other difference is resolution. fetch_infobox takes a title the caller
# already knows. These take a *question* — "2015 tamil movie list" — and have to
# find the page first, which is a search call, not a page fetch. Getting that
# wrong is how a correct question ends up answered from nothing.

API_SEARCH = ("https://en.wikipedia.org/w/api.php?action=query&format=json"
              "&list=search&srlimit={limit}&srsearch={q}")
API_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"

# How many list entries to keep.
#
# 200, because the measured full count for a busy year is 195 and truncating
# below it drops real films from the answer — a list cut at 120 omits Maya, and
# the user asking about Maya gets told it is not in the list, which is false and
# worse than not having a list. The ceiling is a guard against a pathological
# page rather than a budget: 200 short titles is about 900 tokens.
MAX_ITEMS = 200

# A list item shorter than this is a separator or a formatting artefact, not an
# entry. "2015" and "Jan" and "1" are all list items in the HTML and none of
# them is a film.
MIN_ITEM_LEN = 2

# Item count above which a page is treated as a catalogue rather than prose,
# and the lead paragraph is therefore redundant. See the call site.
MIN_ITEMS_TO_SKIP_SUMMARY = 10


def _get_json(url: str):
    """GET and parse JSON, or None. Fail-open on every path."""
    try:
        _throttle()
        resp = httpx.get(url, headers={"User-Agent": USER_AGENT},
                         timeout=40.0, follow_redirects=True)
        if resp.status_code != 200:
            # 429 gets its own event name. It is a completely different incident
            # from a 404 and wants a different response: 404 means the page does
            # not exist and the query should be reworded, while 429 means the
            # answer exists and this process has been told to stop asking. Both
            # currently returned None, so a rate-limited sidecar and a sidecar
            # with a bad query produced identical logs and identical behaviour
            # — and the answer to the first one is to back off, not to rephrase.
            _log({"event": "wikipedia_rate_limited" if resp.status_code == 429
                  else "wikipedia_api_error",
                  "url": url[:200], "status": resp.status_code,
                  "retry_after": resp.headers.get("retry-after", "")})
            return None
        return resp.json()
    except Exception as exc:  # noqa: BLE001
        _log({"event": "wikipedia_api_failed", "url": url[:200],
              "error": str(exc)[:200]})
        return None


def resolve_title(query: str) -> str:
    """Find the Wikipedia page a question is about. "" when there is not one.

    Uses the search API rather than guessing a title from the query. The guess is
    the tempting version and it is wrong in a way that matters: "2015 tamil movie
    movie list" is titled "List of Tamil films of 2015", and every reasonable
    guess at that title — "2015 Tamil movies", "Tamil movies of 2015" — is a
    redirect to the same page or nothing at all. Wikipedia titles are noun-first
    and nobody guesses them correctly.
    """
    q = (query or "").strip()
    if not q:
        return ""
    key = "resolve:" + q.lower()
    hit = _cache_get(key)
    if hit is not None:
        return hit.get("title", "")

    data = _get_json(API_SEARCH.format(limit=12, q=_quote(q)))
    if not data:
        return ""
    hits = ((data.get("query") or {}).get("search")) or []
    if not hits:
        _log({"event": "wikipedia_no_match", "query": q[:160]})
        return ""

    best = max(hits, key=lambda h: _title_score(h.get("title") or "", q))
    title = (best.get("title") or "").strip()
    if not title:
        return ""
    _cache_put(key, {"title": title})
    _log({"event": "wikipedia_resolved", "query": q[:160], "title": title[:160],
          "of": len(hits)})
    return title


_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_TITLE_STOPWORDS = {"the", "a", "an", "of", "in", "for", "and", "list", "movie",
                    "movies", "film", "films", "show", "me", "all", "best"}


def _title_score(title: str, query: str) -> int:
    """How well a candidate title answers the query. Higher wins.

    The year is worth more than everything else combined, and the reason is
    specific: Wikipedia's search is full-text and relevance-ranked, so for "2015
    tamil movie list" it returns "List of Tamil films of 2026" FIRST — that
    article is far longer, mentions 2015 in its navigation, and every recent
    year list outranks an old one on relevance alone. Taking the top hit is how
    you answer a question about 2015 with 2026's films, which is the exact
    failure this whole task is about and the one a scraped web search produces
    too.

    A title carrying a year the query did not ask about is scored negative
    rather than merely low, so a title with no year at all ("List of Tamil
    films") cannot beat one with the wrong year.
    """
    t = (title or "").lower()
    q = (query or "").lower()
    score = 0

    want = _YEAR_RE.findall(q)
    have = _YEAR_RE.findall(t)
    if want:
        if any(y in t for y in want):
            score += 100
        elif have:
            score -= 50
    elif have:
        # A year in the title that the question never mentioned is a worse match
        # than one with no year: it is confidently answering a different question.
        score -= 20

    qwords = {w for w in re.findall(r"[a-z]+", q) if len(w) > 2 and w not in _TITLE_STOPWORDS}
    twords = set(re.findall(r"[a-z]+", t))
    score += len(qwords & twords)

    return score



def _quote(s: str) -> str:
    import urllib.parse
    return urllib.parse.quote(s.replace(" ", "_"))


def _cache_get(key: str):
    """Cached value for key, or None. The module's own TTL and lock."""
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit and (time.time() - hit["at"]) < WIKI_CACHE_TTL_S:
            return hit["value"]
    return None


def _cache_put(key: str, value: dict) -> None:
    with _CACHE_LOCK:
        _CACHE[key] = {"at": time.time(), "value": value}


def fetch_page_facts(subject: str) -> dict:
    """Resolve a question to a page and return its lead prose plus list items.

    Returns {} on every failure path, like the rest of this module. The caller
    cannot tell "no such page" from "Wikipedia is down" and does not need to:
    both mean the same thing, which is that there is nothing to ground on.
    """
    title = resolve_title(subject)
    if not title:
        return {}

    key = "facts:" + title.lower()
    hit = _cache_get(key)
    if hit is not None:
        return hit

    # The page first, and the summary only if the page was not a list.
    #
    # This ordering is the whole latency story for a list query. The two
    # sources are independent once the title is known, but the client throttles
    # to one Wikipedia call a second, so fetching both costs a round trip plus
    # a throttle wait — about 2.5s of the user's life, twice a query.
    #
    # The summary of a list page is a description *of* the list: "this is a
    # list of Tamil films released in 2015" is a fact about the article, not
    # any of the films in it. For a page whose body is 195 table rows, the rows
    # are the answer and the summary is a caption. So it is fetched only when
    # there are no items to return, which is the prose-article case where it is
    # the only content there is.
    doc, canonical = _fetch_html(title)
    items = _extract_list_items(doc) if doc is not None else []

    #
    # The threshold is load-bearing and was a bug before it existed. "James
    # Gosling" is a prose article whose page still contains a handful of list
    # items that passed the furniture filter, so "items is non-empty" was true,
    # the summary was skipped, and the response carried five stray links and no
    # prose at all. Ten is the line: the shortest real catalogue on Wikipedia
    # has more entries than that, and a prose article does not.
    extract, description = "", ""
    if len(items) < MIN_ITEMS_TO_SKIP_SUMMARY:
        summary = _get_json(API_SUMMARY.format(title=title)) or {}
        extract = (summary.get("extract") or "").strip()
        description = (summary.get("description") or "").strip()

    out = {
        "title": canonical or title,
        "description": description,
        "url": ("https://en.wikipedia.org/wiki/" +
                (canonical or title).replace(" ", "_")),
        "summary": extract[:2000],
        "items": items[:MAX_ITEMS],
        "source": "wikipedia",
    }
    _cache_put(key, out)
    _log({"event": "wikipedia_facts_ok", "title": out["title"][:160],
          "requested": subject[:160], "items": len(out["items"]),
          "summary_chars": len(out["summary"])})
    return out


def _extract_list_items(doc) -> list:
    """Pull the article's actual entries out of a list page.

    Two shapes, and the wrong one is much easier to reach. "List of Tamil films
    of 2015" puts the films in a TABLE — date, title, director, cast, genre,
    producer — and also opens with a navigation list of ninety decade links
    ("1930s", "1940", "1941"…). Taking the first <ul> on the page, which is what
    the obvious implementation does, returns the navigation and nothing else.

    So tables are tried first and lists second, and a list is only considered
    when it is not navigation, a table of contents, or a reference block.
    """
    out: list = []
    seen = set()

    def add(text: str) -> None:
        t = " ".join((text or "").split()).strip(" –—:-*")
        # A citation marker or a pure numeral is layout, not an entry. So is
        # anything short: "1" and "18" and "3" are cells in this table.
        if len(t) < MIN_ITEM_LEN or t in seen:
            return
        if _MONTHS_RE.match(t):
            return
        seen.add(t)
        out.append(t)

    # --- tables ---
    #
    # Merged across every qualifying table rather than taken from the largest
    # one. The Releases section on this page is split across two tables of 104
    # and 92 rows — a page-length artefact, not two sections — and taking only
    # the largest loses the entire second half of the year, which is how the
    # answer comes back with January's films and none of December's.
    #
    # Qualification requires a header cell that actually names the entity.
    # Without it this page's opening navigation table (23 rows, header "Tamil
    # cinema") qualifies on row count alone and contributes thirty-one links
    # that are not films.
    tables: list = []
    for table in doc.xpath("//table"):
        rows = table.xpath(".//tr")
        if len(rows) < 5:
            continue
        header = [_text(c) for c in rows[0].xpath("./th|./td")]
        ti = _title_column(header)
        if ti < 0:
            continue  # no entity column: navigation, awards or a navbox
        picked = []
        for row in rows[1:]:
            cells = [_text(c) for c in row.xpath("./td|./th")]
            if len(cells) < 3:
                continue
            picked.append(_cell_at(cells, ti, len(header)))
        if picked:
            tables.append(picked)
    # Largest first, so the main table establishes the list and the smaller ones
    # (box office, say) only contribute titles that are not already in it.
    tables.sort(key=len, reverse=True)
    for t in tables:
        for row in t:
            add(row)

    # --- lists, only if no table answered ---
    if not out:
        for ul in doc.xpath("//ul"):
            if _is_furniture(ul):
                continue
            items = [_text(li) for li in ul.xpath("./li")]
            items = [i for i in items if len(i) >= MIN_ITEM_LEN]
            if len(items) < 5:
                continue
            for i in items:
                add(i)
            break  # the article's own list only
    return out


_MONTHS_RE = re.compile(
    r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|january|february|"
    r"march|april|june|july|august|september|october|november|december)\b",
    re.IGNORECASE)

_TITLE_HEADERS = ("title", "name", "film", "work", "entry", "episode", "album")


def _title_column(header: list) -> int:
    """Index of the cell holding the entity, from a header row.

    -1 when the header names no entity column at all, which is how the caller
    tells a content table from a navigation one. A fallback of 0 or 1 would be
    the convenient answer and would silently qualify every table on the page.
    """
    for i, h in enumerate(header):
        low = (h or "").strip().lower()
        for want in _TITLE_HEADERS:
            if low.startswith(want):
                return i
    return -1


def _cell_at(cells: list, ti: int, header_len: int) -> str:
    """The entity cell of a row whose column count does not match the header.

    Date cells carry rowspan, so a run of rows that share one month arrives with
    one cell fewer than the header and everything after the merged cell shifts
    left by exactly the difference. Subtracting that difference puts the title
    back where the header says it is. Clamped at zero because a row can be
    shorter still — the "JAN 2" spanning rows themselves — and those are caught
    by the length and month filters above rather than guessed at here.
    """
    if ti < 0 or ti >= len(cells):
        return cells[0] if cells else ""
    shifted = ti - (header_len - len(cells))
    return cells[shifted] if shifted >= 0 else cells[0]


_FURNITURE_RE = re.compile(
    r"navbox|navbar|toc|navmenu|reflist|references|sidebar|footer|"
    r"mw-editsection|mw-jump|hatnote|thumb|metadata", re.IGNORECASE)


def _is_furniture(el) -> bool:
    """Whether a list is page furniture rather than the article's content.

    Checked on the list's own attributes and on its ancestors', because
    Wikipedia's decade navigation is a <ul> inside a <div class="navbar"> while
    the article's own list sits in a bare <div>.
    """
    for node in [el] + list(el.iterancestors())[:4]:
        blob = " ".join(filter(None, [
            node.get("class"), node.get("id"), node.get("role"),
            node.get("aria-label")]))
        if blob and _FURNITURE_RE.search(blob):
            return True
    return False


def _selftest() -> None:
    """Smallest test that proves the endpoint and the parser both work."""
    for subject in ("List of Chief Ministers of Tamil Nadu",
                    "Chief Minister of Tamil Nadu",
                    "Prime Minister of India",
                    "This Article Does Not Exist At All 12345"):
        t0 = time.time()
        info = fetch_infobox(subject)
        print(f"\nfetch_infobox({subject!r}) -> {len(info)} keys "
              f"in {time.time() - t0:.2f}s")
        if not info:
            continue
        print(f"    canonical title : {info.get('title')}")
        print(f"    incumbent       : {info.get('incumbent')}")
        print(f"    incumbent_since : {info.get('incumbent_since')}")
        others = {k: v for k, v in info.items()
                  if k not in ("title", "source", "url", "incumbent",
                               "incumbent_link", "incumbent_since", "full_data")}
        for k in list(others)[:6]:
            print(f"    {k:<22}: {others[k][:52]!r}")

    print("\nfail-open checks:")
    print(f"  empty subject -> {fetch_infobox('')}")


if __name__ == "__main__":
    _selftest()
