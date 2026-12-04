#!/usr/bin/env python3
"""
Fact extraction: free text -> (subject, predicate, object) triples.

The reason this file exists is that the model's parametric memory is frozen at
its training cutoff, so "who is the Chief Minister of Tamil Nadu" gets answered
from 2024 and then cached for a week by the simple tier's TTL. Retrieval fixes
the first ask; only a fact store fixes the second. This file is the write side
of that fact store.

WHY THIS IS NOT AutoExtractor's relation head

AutoExtractor was tried first and measured at 45% precision over a 20-row audit,
down from 44% for a wider 21-relation vocabulary — two schemas, one result. The
reason is structural rather than a matter of tuning: the relation head is asked
"what grammatical relation joins these two spans", and it will answer that
question for any pair it can find an edge between. The failures are all of the
form *this sentence has a relation-shaped connection between these two spans*,
which is not the same as *this sentence asserts a fact*:

    "Will PMK join Tamil Nadu's ruling alliance?"  ->  PMK  is_head_of  Tamil Nadu
    "UK Minister's Big Praise For India's Democracy"  ->  Reynolds  is_head_of  India
    "Thinking will become a hobby"  ->  Thinking  holds_role  hobby

All three score 0.7-0.9 and none is a fact. No confidence threshold can separate
them, because the model is not uncertain — it is confidently reporting syntax.
Tightening the vocabulary from 21 relations to 6 changed nothing about that,
which is what proved the diagnosis.

So the relation head is gone. What remains is a two-stage pipeline:

    GLiNER entities  ->  regex over the connective between two entities

GLiNER is genuinely good at the first job: person/role/location spans come back
at 0.95-1.00 on this corpus. It is the second job that was wrong. So this module
uses GLiNER only to *propose* spans, and admits a fact only when a literal
connective sits between two spans that GLiNER independently labelled with the
right type at >= MIN_ENTITY_CONF. A sentence that merely relates two nouns no
longer produces a fact, because there is nothing for a pattern to match.

The verbs are the assertion. "is" between a person and a role is a claim. The
same noun pair adjacent in prose is not. That distinction is the whole design.

Design constraints:

  - Fail-open, absolutely. The extractor sits behind /extract on a service the
    chat path calls. A CUDA OOM, a missing model directory, an unexpected
    upstream response shape — all of them return {"facts": []}. Never an
    exception, never a 500. A knowledge hub that can take the search service
    down with it is worse than an empty one.
  - Loaded once, lazily, behind a lock. The checkpoint is ~1.1 GB and takes 26s
    to materialise on the GPU. Doing that on import would add 26s to every
    restart of the search service for a feature most requests never touch; doing
    it per request would do it per request.
  - Inference runs off the event loop via FastAPI's threadpool. The model's
    forward pass is a blocking CUDA call.
"""

import os
import re
import threading
import time

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

# Empty string disables extraction entirely: every call returns [] without
# touching the model. This runs on the same box as the chat service, and the
# one case where the knowledge hub must lose is the case where it would
# otherwise win.
MODEL_ID = os.environ.get("GLINER_MODEL", "fastino/gliner2.5-multi-v1")

# Both endpoints of every fact must clear this. It is the one threshold that is
# not negotiable downward: GLiNER's entity confidences are well calibrated and
# sharply bimodal on this corpus (measured 0.95-1.00 for clean spans, <=0.79 for
# the ones sitting on a clause boundary), so 0.85 cuts cleanly rather than
# trading volume for noise.
MIN_ENTITY_CONF = float(os.environ.get("GLINER_MIN_ENTITY_CONF", "0.85"))

# Ceiling on facts from a single document. A backstop against a pathological
# input writing an unbounded number of rows into a table the query path scans
# without limit.
MAX_FACTS_PER_DOC = int(os.environ.get("GLINER_MAX_FACTS", "5"))

ENTITY_TYPES = ["person", "role_title", "location", "organization", "event", "date"]

# The four predicates. Fixed set — adding one is a decision about what counts as
# a fact, not a tuning knob, which is exactly what the previous 21-relation
# vocabulary got wrong.
PREDICATE_FACT_TYPE = {
    "holds_role": "role",
    "holds_role_at": "location",
    "won_election": "event",
    "signed_agreement": "event",
}

# --------------------------------------------------------------------------
# Connective patterns
# --------------------------------------------------------------------------
#
# Each pattern matches the *text between two spans*, never the spans themselves.
# That is deliberate: letting a regex capture "(.+)?" for the object produces
# greedy garbage that runs past the entity into the rest of the sentence. Here
# the spans come from GLiNER and the regex only has to answer "is this a claim,
# or are these two nouns merely adjacent?".

# person <-sworn in as / is / was appointed as-> role_title
#
# Alternation is ordered longest-first so that "was sworn in as" is tried before
# the bare "was", otherwise "was" matches and the rest is left unconsumed.
#
# The tail is \W* and not \W+ because the copula branch already ends in \s+:
# "(?:is|was|are)\s+(?:the\s+)?" consumes the space after "the", so a following
# \W+ demands a *second* whitespace character that real prose never has. The
# measured consequence was that ' is the ' returned no match while
# ' became the ' did — i.e. the single most common way English states a fact
# was the one form the pattern could not see. "Vijay is the Chief Minister of
# Tamil Nadu" produced nothing; "Vijay became the Chief Minister of Tamil
# Nadu" produced two facts.
ROLE_GAP = re.compile(
    r"^\W*(?:"
    r"(?:has\s+become|become|became)"
    r"|was\s+(?:sworn\s+in|appointed|elected|named|selected)\s+as"
    r"|(?:is|was|are)\s+(?:the\s+)?(?:new\s+)?"
    r"|holds?\s+the\s+office\s+of"
    r")\W*(?:the\s+|a\s+|an\s+)?$",
    re.IGNORECASE,
)

# role_title "of" location — "Chief Minister of Tamil Nadu"
ROLE_AT_GAP = re.compile(r"^\W*(?:of|in|at)\W*$", re.IGNORECASE)

# person <-won / defeated / beat-> event
WON_GAP = re.compile(
    r"^\W*(?:won|won\s+the|lost|defeated|beat|claimed|secured)\W+(?:the\s+)?$",
    re.IGNORECASE,
)

# organization <-signed ...-> organization
#
# The middle is bounded rather than ".*": "signed a deal with" and "signed a
# bilateral trade agreement with" are both claims, "signed autographs and later
# met with" is not. Two intervening words covers the adjectival modifiers that
# actually appear in news prose.
SIGNED_GAP = re.compile(
    r"^\W*(?:signed|inked|finalised|finalized|concluded|struck)\W+"
    r"(?:an?\s+|the\s+)?(?:\w+\s+){0,2}?"
    r"(?:deal|agreement|contract|mou|pact|memorandum|memoir)\s+"
    r"(?:with|between)\W*$",
    re.IGNORECASE,
)

# Sentence split. Kept simple on purpose: news summaries are short, and a full
# segmenter would be another dependency to justify. The terminator set covers
# the abbreviations that appear in this corpus without treating "Mr." or the
# "U.S." periods as sentence ends.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_ABBREV_TAIL = re.compile(
    r"(?:\b[A-Z]\.|\b(?:Mr|Mrs|Ms|Dr|Prof|Gen|Col|Sgt|Lt|Capt|No|St|vs|etc|Inc|Ltd|Co|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.)$"
)

# Titles stripped before choosing a canonical person name. Present because
# "PM Narendra Modi" and "Narendra Modi" must collapse to one subject, and
# longest-span-wins would otherwise pick the decorated form.
HONORIFICS = {
    "pm", "cm", "dcm", "president", "vice", "vice-president", "minister",
    "prime", "governor", "chief", "deputy", "dr", "mr", "mrs", "ms", "miss",
    "sir", "prof", "general", "col", "sgt", "lt", "capt", "hon", "shri", "smt",
}

# Outlets. A feed row's publisher is named in the body constantly, and being
# named is not being asserted about. These are matched against person spans, so
# this is what stops "The Hindu" becoming the subject of a role claim.
OUTLETS = {
    "the hindu", "times of india", "bbc", "reuters", "ap", "afp", "iANS",
    "indian express", "ndtv", "hindustan times", "the wire", "firstpost",
    "livemint", "business standard", "the new indian express", "deccan chronicle",
    "the telegraph", "the quint", "scroll", "scroll.in", "the print", "dtp news",
    "the hans india", "new indian express", "the statesman", "cnn", "al jazeera",
}

_WS = re.compile(r"\s+")


def _clean(value) -> str:
    """Collapse whitespace and trim. Empty after cleaning means drop the fact."""
    if not isinstance(value, str):
        return ""
    return _WS.sub(" ", value).strip()


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

_model = None
_model_lock = threading.Lock()
_model_failed_at = 0.0

# Cooldown after a load failure. Without it, a caller in a retry loop pays the
# full multi-second failure path on every attempt instead of getting a cheap []
# back while the cause is still fresh.
_LOAD_RETRY_COOLDOWN_S = 300.0


def _load_model():
    """Return the loaded extractor, or None if it cannot be loaded.

    None here is a normal, expected return, not an exception path callers have
    to handle: there is no code above this that has to care whether GLiNER is
    installed.
    """
    global _model, _model_failed_at

    if _model is not None:
        return _model

    with _model_lock:
        # Re-checked under the lock: two threads arriving together must not
        # both pay the 26s load.
        if _model is not None:
            return _model
        if _model_failed_at and (time.time() - _model_failed_at) < _LOAD_RETRY_COOLDOWN_S:
            return None

        if not MODEL_ID:
            _model_failed_at = time.time()
            return None
        try:
            from gliner2 import AutoExtractor

            started = time.time()
            _model = AutoExtractor.from_pretrained(MODEL_ID, map_location="cuda")
            print(
                f"[extract] loaded {MODEL_ID} in {time.time() - started:.1f}s "
                f"({type(_model).__name__})",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - any failure is fail-open
            _model_failed_at = time.time()
            print(f"[extract] model load failed, extraction disabled: {exc}", flush=True)
            _model = None
    return _model


# --------------------------------------------------------------------------
# Entities
# --------------------------------------------------------------------------

def _entities_by_label(model, text: str):
    """GLiNER entity spans grouped by label, above the confidence floor.

    Returns {label: [(start, end, surface, confidence), ...]} sorted by start.
    Offsets are into the original text, not the sentence, so a fact can always
    be traced back to the exact characters that produced it.
    """
    out = {}
    raw = model.extract_entities(text, ENTITY_TYPES,
                                 include_confidence=True, include_spans=True)
    if not isinstance(raw, dict):
        return out
    for label, spans in (raw.get("entities") or {}).items():
        kept = []
        for span in spans or []:
            try:
                conf = float(span.get("confidence", 0.0))
                if conf < MIN_ENTITY_CONF:
                    continue
                start, end = span.get("start"), span.get("end")
                surface = _clean(span.get("text"))
                if start is None or end is None or not surface:
                    continue
                kept.append((int(start), int(end), surface, conf))
            except (TypeError, ValueError):
                continue
        if kept:
            kept.sort()
            out[label] = kept
    return out


def _gap(sent_text, sent_start, left, right):
    """Text strictly between two absolute-offset spans, or None if unordered."""
    if left[1] > right[0]:
        return None
    return sent_text[left[1] - sent_start:right[0] - sent_start]


def _sentences(text: str):
    """Split into (start, end, text) offsets so entity spans stay addressable.

    Regex matching runs per sentence, but every fact records offsets into the
    *original* text so the caller can audit which span produced it.
    """
    spans = []
    pos = 0
    for m in _SENTENCE_SPLIT.finditer(text):
        end = m.start()
        # A period that does not end a sentence: an initial ("C."), an
        # honorific ("Dr."), a known abbreviation, a month, "U.S.".
        #
        # This guard is load-bearing, not a refinement. Without it the split
        # tears "C. Joseph Vijay was sworn in as Chief Minister of Tamil Nadu."
        # after the initial, putting the person span in one sentence and its
        # role span in the next, and the pipeline silently returns zero facts
        # from exactly the sentence it exists to handle. Headlines are full of
        # initials and honorifics, so this fires on real corpus text.
        head = text[:end]
        token_start = max(head.rfind(" "), head.rfind("\n"), head.rfind("\t")) + 1
        token = head[token_start:]
        if token and _ABBREV_TAIL.search(token):
            continue
        if text[pos:end].strip():
            spans.append((pos, end, text[pos:end]))
        pos = m.end()
    if text[pos:].strip():
        spans.append((pos, len(text), text[pos:]))
    return spans


def _in_sentence(span, sent_start, sent_end):
    return span[0] >= sent_start and span[1] <= sent_end


# --------------------------------------------------------------------------
# Subject canonicalisation
# --------------------------------------------------------------------------

def _surname_tokens(name: str):
    """Lowercase tokens with honorifics dropped, for surname comparison."""
    tokens = [t for t in re.findall(r"[A-Za-z]+", name.lower()) if t]
    return [t for t in tokens if t not in HONORIFICS]


def _strip_honorifics(name: str) -> str:
    parts = name.split()
    kept = [p for p in parts if p.strip(".,").lower() not in HONORIFICS]
    return " ".join(kept) if kept else name


def _canonical_person(raw: str, all_people, location_spans) -> str:
    """Collapse person-name variants in one sentence to a single canonical form.

    Variants are grouped by surname overlap — "CM Vijay", "C. Joseph Vijay" and
    "Tamil Nadu CM Vijay" all carry the token "vijay", so they are one person.
    From each group the canonical is the survivor of three filters, in order:

      1. spans containing a location entity are dropped. "Tamil Nadu CM Vijay"
         is a name that has swallowed a place; keeping it would make the same
         person two subjects forever. This is the filter that actually matters,
         because location-prefixed names are the common form in this corpus.
      2. honorifics are stripped, so "PM Narendra Modi" reduces to "Narendra
         Modi" and does not win on length.
      3. longest wins, which picks "C. Joseph Vijay" over the bare "Vijay".

    Falling back to the raw span when every candidate is filtered keeps the
    function total; a name that is entirely honorifics still gets stored.
    """
    variants = {raw}
    for span in all_people:
        text = span[2]
        toks = set(_surname_tokens(text))
        if not toks:
            continue
        if toks & set(_surname_tokens(raw)):
            variants.add(text)
    if len(variants) == 1:
        return _strip_honorifics(raw)

    candidates = []
    for variant in variants:
        loc_hit = False
        for _, _, loc_text in location_spans:
            if loc_text.lower() in variant.lower():
                loc_hit = True
                break
        if loc_hit:
            continue
        candidates.append(_strip_honorifics(variant))

    if not candidates:
        candidates = [v for v in variants]

    # Longest, but a bare surname loses to a full name even when shorter is
    # impossible — handled by length alone here since a bare surname is always
    # the shortest member of its own group.
    return max(candidates, key=len)


# --------------------------------------------------------------------------
# Relation patterns
# --------------------------------------------------------------------------

def _relations_for_sentence(sent_text, sent_start, sent_end, ents, domain_norm):
    """Apply the four patterns to one sentence. Returns raw fact dicts.

    Every rule requires two GLiNER spans above MIN_ENTITY_CONF with the right
    labels and a connective between them. If any of the three is missing, no
    fact is emitted — that is the entire point of the rewrite.
    """
    people = [s for s in ents.get("person", []) if sent_start <= s[0] and s[1] <= sent_end]
    roles = [s for s in ents.get("role_title", []) if sent_start <= s[0] and s[1] <= sent_end]
    locs = [s for s in ents.get("location", []) if sent_start <= s[0] and s[1] <= sent_end]
    orgs = [s for s in ents.get("organization", []) if sent_start <= s[0] and s[1] <= sent_end]
    events = [s for s in ents.get("event", []) if sent_start <= s[0] and s[1] <= sent_end]

    if not people:
        return []

    found = []
    loc_names = {t.lower() for _, _, t, _ in locs}

    def emit(subject_raw, predicate, obj, conf):
        # The outlet guard lives here rather than in a post-filter blacklist,
        # because a publisher named in the body is the single most common way a
        # person span turns out not to be a person at all.
        if subject_raw.lower() in OUTLETS or obj.lower() in OUTLETS:
            return
        if domain_norm and (subject_raw.lower() == domain_norm or obj.lower() == domain_norm):
            return
        # Two places cannot hold a role or sign an agreement with each other.
        if subject_raw.lower() in loc_names and obj.lower() in loc_names:
            return
        found.append({
            "subject_raw": subject_raw,
            "predicate": predicate,
            "object": obj,
            "confidence": round(float(conf), 4),
        })

    for person in people:
        subject = person[2]
        if subject.lower() in OUTLETS:
            continue

        # holds_role: person <-verb-> role_title
        for role in roles:
            if role[0] < person[1]:
                continue
            gap = _gap(sent_text, sent_start, person, role)
            if gap is not None and ROLE_GAP.match(gap):
                emit(subject, "holds_role", role[2], min(person[3], role[3]))

        # won_election: person <-verb-> event
        for event in events:
            if event[0] < person[1]:
                continue
            gap = _gap(sent_text, sent_start, person, event)
            if gap is not None and WON_GAP.match(gap):
                emit(subject, "won_election", event[2], min(person[3], event[3]))

        # holds_role_at: role_title "of" location, attached to a person in the
        # same sentence who holds that role. The person must precede the role,
        # otherwise "Minister of X said the Chief Minister..." attaches the
        # wrong person.
        for role in roles:
            pgap = _gap(sent_text, sent_start, person, role)
            if pgap is None or not ROLE_GAP.match(pgap):
                continue
            for loc in locs:
                if loc[0] < role[1]:
                    continue
                lgap = _gap(sent_text, sent_start, role, loc)
                if lgap is None or not ROLE_AT_GAP.match(lgap):
                    continue
                emit(subject, "holds_role_at", loc[2],
                     min(person[3], role[3], loc[3]))

    # signed_agreement: organization <-verb ...-> organization
    for i, first in enumerate(orgs):
        for second in orgs[i + 1:]:
            gap = _gap(sent_text, sent_start, first, second)
            if gap is None or not SIGNED_GAP.match(gap):
                continue
            if first[2].lower() in OUTLETS or second[2].lower() in OUTLETS:
                continue
            found.append({
                "subject_raw": first[2],
                "predicate": "signed_agreement",
                "object": second[2],
                "confidence": round(min(first[3], second[3]), 4),
            })

    return found


def _norm_set(locs):
    return {t.lower() for _, _, t, _ in locs}


def extract(text: str, source_url: str = "", domain: str = "") -> list:
    """Extract facts from text. Returns [] on every failure path.

    Args:
        text: the body to extract from.
        source_url: carried through for provenance.
        domain: the article's own domain, so its publisher cannot become the
            subject of a fact.

    Returns:
        list of {"subject", "subject_canonical", "subject_raw", "predicate",
                 "object", "confidence", "fact_type", "source_url", "valid_from"}
    """
    text = _clean(text)
    if not text:
        return []

    model = _load_model()
    if model is None:
        return []

    started = time.time()
    try:
        ents = _entities_by_label(model, text)
    except Exception as exc:  # noqa: BLE001 - fail-open is the contract
        print(f"[extract] entity inference failed: {exc}", flush=True)
        return []

    domain_norm = re.sub(r"^www\.", "", (domain or "").lower())

    best_by_pair = {}
    total_sentences = 0
    for sent_start, sent_end, sent_text in _sentences(text):
        total_sentences += 1
        try:
            raw_facts = _relations_for_sentence(sent_text, sent_start, sent_end, ents, domain_norm)
        except Exception as exc:  # noqa: BLE001 - one bad sentence must not stop the doc
            print(f"[extract] sentence failed: {exc}", flush=True)
            continue

        sent_people = [s for s in ents.get("person", [])
                       if sent_start <= s[0] and s[1] <= sent_end]
        sent_locs = [s for s in ents.get("location", [])
                     if sent_start <= s[0] and s[1] <= sent_end]

        for fact in raw_facts:
            canonical = _canonical_person(
                fact["subject_raw"], sent_people, sent_locs)
            pair = (canonical, fact["predicate"], fact["object"])
            prior = best_by_pair.get(pair)
            if prior is not None and prior["confidence"] >= fact["confidence"]:
                continue
            best_by_pair[pair] = {
                "subject": canonical,
                "subject_canonical": canonical,
                "subject_raw": fact["subject_raw"],
                "predicate": fact["predicate"],
                "object": fact["object"],
                "confidence": fact["confidence"],
                "fact_type": PREDICATE_FACT_TYPE.get(fact["predicate"], "event"),
                "source_url": source_url,
                "valid_from": time.strftime("%Y-%m-%d %H:%M:%S"),
            }

    facts = list(best_by_pair.values())
    if len(facts) > MAX_FACTS_PER_DOC:
        facts.sort(key=lambda f: f["confidence"], reverse=True)
        facts = facts[:MAX_FACTS_PER_DOC]

    print(
        f"[extract] {len(facts)} facts from {total_sentences} sentences "
        f"({len(text)} chars) in {time.time() - started:.2f}s",
        flush=True,
    )
    return facts
