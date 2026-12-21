"""Text helpers: sentence splitting, citation markers, numbers, entities and tokens.

Everything here is plain regex and string work so the checker runs offline,
with no model download, and gives the same answer every time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Words that end in a period without ending the sentence.
ABBREVIATIONS = {
    "e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "prof", "inc", "ltd",
    "co", "corp", "no", "approx", "fig", "st", "jan", "feb", "mar", "apr",
    "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "u.s", "u.k",
}

STOPWORDS = set(
    """a an the and or but if then than so of to in on at by for from with as is are was were be been
    being it its this that these those there their they them he she his her we our you your i my me
    do does did done has have had having will would shall should can could may might must also just
    about into over under after before between through during per via up down out off again more most
    such only own same other any each all both few some very too which who whom whose what when where
    why how while because until within upon onto across against among around however therefore thus
    already yet still even ever both either neither one's here yes okay ok""".split()
)

NEGATIONS = {"not", "no", "never", "cannot", "without", "none", "nor", "neither"}

_WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45,
    "fifty": 50, "sixty": 60, "ninety": 90, "hundred": 100,
}

_MULTIPLIERS = {
    "k": 1e3, "thousand": 1e3, "lakh": 1e5, "lakhs": 1e5, "million": 1e6,
    "mn": 1e6, "m": 1e6, "crore": 1e7, "crores": 1e7, "billion": 1e9, "bn": 1e9,
}

_BRACKET_RE = re.compile(r"\[([^\[\]\n]{1,40})\]")
_CITE_PART_RE = re.compile(r"^[A-Za-z_]{0,10}-?\d+$")
_RANGE_RE = re.compile(r"^([A-Za-z_]{0,10})(\d+)\s*[-\u2013]\s*\1?(\d+)$")

_NUMBER_RE = re.compile(
    r"(?<![\w.])(?P<cur>[$\u20b9\u20ac\u00a3])?\s?"
    r"(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<pct>%|percent\b|per cent\b))?"
    r"(?:\s?(?P<mult>k|thousand|lakhs?|million|mn|m|crores?|billion|bn)\b)?",
    re.IGNORECASE,
)
_WORD_NUMBER_RE = re.compile(
    r"\b(" + "|".join(sorted(_WORD_NUMBERS, key=len, reverse=True)) + r")\b"
    r"(?=\s+(?:days?|hours?|minutes?|weeks?|months?|years?|percent|users?|seats?|times|business))",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z][a-z0-9]*(?:'[a-z]+)?")
_LEADING_CITES_RE = re.compile(r"((?:\s*\[[^\[\]\n]{1,40}\])+)\s+(\S.*)")
_BULLET_RE = re.compile(r"^\s*(?:[-*\u2022]|\d{1,2}[.)])\s+")


@dataclass(frozen=True)
class Number:
    value: float
    kind: str  # "percent", "money" or "plain"
    text: str


def extract_citations(text: str, known_ids: set[str] | None = None) -> tuple[list[str], str]:
    """Return (citation ids in order, text with the markers removed).

    Recognises [1], [1, 2], [1-3], [S2] and [doc4]. A bracket whose parts are
    not citation-shaped (for example "[sic]" or "[optional]") is left as text,
    unless every part is one of ``known_ids``.
    """
    ids: list[str] = []
    known = {k.lower(): k for k in (known_ids or set())}

    def resolve(part: str) -> list[str] | None:
        part = part.strip()
        if part.lower() in known:
            return [known[part.lower()]]
        m = _RANGE_RE.match(part)
        if m:
            prefix, lo, hi = m.group(1), int(m.group(2)), int(m.group(3))
            if lo <= hi and hi - lo <= 20:
                return [f"{prefix}{i}" for i in range(lo, hi + 1)]
            return None
        if _CITE_PART_RE.match(part):
            return [part]
        return None

    def repl(m: re.Match) -> str:
        parts = re.split(r"[;,]", m.group(1))
        found: list[str] = []
        for p in parts:
            r = resolve(p)
            if r is None:
                return m.group(0)
            found.extend(r)
        for f in found:
            if f not in ids:
                ids.append(f)
        return ""

    stripped = _BRACKET_RE.sub(repl, text)
    stripped = re.sub(r"\s+([.,;:!?])", r"\1", stripped)
    return ids, re.sub(r"\s{2,}", " ", stripped).strip()


def _ends_with_abbreviation(chunk: str) -> bool:
    m = re.search(r"([A-Za-z.]+)\.$", chunk.strip())
    if not m:
        return False
    word = m.group(1).lower().rstrip(".")
    return word in ABBREVIATIONS or (len(word) == 1 and word.isalpha())


def _is_citation_only(chunk: str) -> bool:
    return bool(re.fullmatch(r"(?:\s*\[[^\[\]\n]{1,40}\]\s*[.,;]?)+", chunk))


def split_sentences(text: str) -> list[str]:
    """Split an answer into sentences, keeping citation markers with their sentence.

    Each line is handled on its own, so bullet lists and numbered steps become
    separate sentences. A citation written after the full stop ("...30 days. [2]")
    stays with the sentence before it.
    """
    out: list[str] = []
    for raw_line in text.splitlines():
        line = _BULLET_RE.sub("", raw_line).strip()
        if not line or line.startswith("#") or re.fullmatch(r"[-=*_]{3,}", line):
            continue
        pieces = re.split(r"(?<=[.!?])\s+(?=[\[\"'(A-Z0-9\u20b9$])", line)
        merged: list[str] = []
        for piece in pieces:
            if merged and (_ends_with_abbreviation(merged[-1]) or _is_citation_only(piece)):
                merged[-1] = f"{merged[-1]} {piece}"
                continue
            lead = _LEADING_CITES_RE.match(piece)
            if merged and lead and lead.group(2):
                # "...30 days. [2] Next sentence" -> the [2] belongs to the sentence before.
                merged[-1] = f"{merged[-1]} {lead.group(1).strip()}"
                piece = lead.group(2)
            merged.append(piece)
        # A citation-only piece left at the very start of a line belongs to the previous line.
        for piece in merged:
            if _is_citation_only(piece) and out:
                out[-1] = f"{out[-1]} {piece.strip()}"
            else:
                out.append(piece.strip())
    return [s for s in out if s]


def extract_numbers(text: str) -> list[Number]:
    """Numbers with their kind. "1,200", "$20", "12%", "1.5 million", "two lakh", "thirty days"."""
    found: list[Number] = []
    for m in _NUMBER_RE.finditer(text):
        raw = m.group("num").replace(",", "")
        try:
            value = float(raw)
        except ValueError:  # pragma: no cover - regex guarantees digits
            continue
        mult = (m.group("mult") or "").lower()
        if mult == "m" and not m.group("cur"):
            mult = ""  # "5 m" is more often metres or minutes than millions
        value *= _MULTIPLIERS.get(mult, 1)
        if m.group("pct"):
            kind = "percent"
        elif m.group("cur"):
            kind = "money"
        else:
            kind = "plain"
        found.append(Number(round(value, 6), kind, m.group(0).strip()))
    for m in _WORD_NUMBER_RE.finditer(text):
        found.append(Number(float(_WORD_NUMBERS[m.group(1).lower()]), "plain", m.group(1)))
    return found


def _stem(word: str) -> str:
    word = _strip_inflection(word)
    if word.endswith("ation") and len(word) - 5 >= 3:
        return word[:-5]
    if word.endswith("ion") and len(word) - 3 >= 4:
        return word[:-3]
    return word


def _strip_inflection(word: str) -> str:
    for suffix, repl in (("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", ""), ("ly", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "es" and not word.endswith(("ses", "xes", "ches", "shes", "zes")):
                return word[:-1]
            if suffix == "s" and word.endswith("ss"):
                return word
            return word[: -len(suffix)] + repl
    return word


def content_tokens(text: str) -> list[str]:
    """Lower-cased, stemmed words with stopwords, negations and numbers removed."""
    words = _TOKEN_RE.findall(text.lower().replace("\u2019", "'"))
    out = []
    for w in words:
        w = w.split("'")[0]
        if w in STOPWORDS or w in NEGATIONS or w in _WORD_NUMBERS or len(w) < 2:
            continue
        out.append(_stem(w))
    return out


def is_negated(text: str) -> bool:
    low = text.lower().replace("\u2019", "'")
    if re.search(r"\b\w+n't\b", low):
        return True
    return any(re.search(rf"\b{w}\b", low) for w in NEGATIONS)


def extract_entities(text: str) -> list[str]:
    """Capitalised names and acronyms that are not just the sentence's first word."""
    entities: list[str] = []
    matches = list(re.finditer(r"[A-Za-z][A-Za-z0-9&'-]*", text))

    def name_like(w: str) -> bool:
        return w[0].isupper() and w.lower() not in STOPWORDS

    i = 0
    while i < len(matches):
        w = matches[i].group(0)
        if name_like(w):
            j = i
            # Extend over capitalised words separated only by spaces ("Business Plan"), not commas.
            while (
                j + 1 < len(matches)
                and name_like(matches[j + 1].group(0))
                and text[matches[j].end() : matches[j + 1].start()].strip() == ""
            ):
                j += 1
            phrase = " ".join(m.group(0) for m in matches[i : j + 1])
            acronym = len(w) >= 2 and w.isupper()
            if i > 0 or j > i or acronym:
                entities.append(phrase)
            i = j + 1
        else:
            i += 1
    return entities
