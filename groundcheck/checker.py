"""Sentence-level grounding check of an answer against the passages it cites."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .text import (
    Number,
    content_tokens,
    extract_citations,
    extract_entities,
    extract_numbers,
    is_negated,
    split_sentences,
)

SEVERITY_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}

_META_RE = re.compile(
    r"^(here (is|are)|in summary|to summari[sz]e|sure\b|let me know|i hope|hope this|"
    r"based on the (provided |above )?(sources|documents|context)|according to the (sources|documents)|"
    r"feel free|please (note|contact)|thanks|thank you)",
    re.IGNORECASE,
)


@dataclass
class Settings:
    support: float = 0.6   # share of a claim's content words that must appear in one evidence window
    partial: float = 0.35  # below this a claim is unsupported
    min_claim_tokens: int = 3


@dataclass
class Source:
    id: str
    text: str
    title: str = ""
    sentences: list[str] = field(default_factory=list)
    numbers: list[Number] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.sentences = split_sentences(self.text) or [self.text]
        self.numbers = extract_numbers(self.text)
        self._low = self.text.lower()
        self._windows = []
        for size in (1, 2):
            for i in range(len(self.sentences) - size + 1):
                chunk = " ".join(self.sentences[i : i + size])
                self._windows.append((chunk, set(content_tokens(chunk)), is_negated(chunk)))

    def contains(self, phrase: str) -> bool:
        return phrase.lower() in self._low


@dataclass
class ClaimResult:
    index: int
    sentence: str
    text: str
    citations: list[str]
    verdict: str
    severity: str
    score: float
    evidence: str = ""
    evidence_source: str = ""
    missing_terms: list[str] = field(default_factory=list)
    missing_numbers: list[str] = field(default_factory=list)
    missing_entities: list[str] = field(default_factory=list)
    suggested_sources: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class CheckResult:
    id: str
    question: str
    claims: list[ClaimResult]
    skipped: list[str]

    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.claims:
            out[c.verdict] = out.get(c.verdict, 0) + 1
        return out

    @property
    def faithfulness(self) -> float:
        """Share of claims that some provided passage backs, cited or not (partial counts half)."""
        if not self.claims:
            return 1.0
        total = 0.0
        for c in self.claims:
            if c.verdict == "supported" or (c.suggested_sources and c.verdict in {"uncited", "wrong-citation", "bad-citation"}):
                total += 1
            elif c.verdict == "partial":
                total += 0.5
        return round(total / len(self.claims), 3)

    @property
    def citation_accuracy(self) -> float:
        """Share of claims backed by the passages they actually cite (partial counts half)."""
        if not self.claims:
            return 1.0
        total = sum(1 if c.verdict == "supported" else 0.5 if c.verdict == "partial" else 0 for c in self.claims)
        return round(total / len(self.claims), 3)

    @property
    def worst_severity(self) -> str:
        worst = "none"
        for c in self.claims:
            if SEVERITY_RANK[c.severity] > SEVERITY_RANK[worst]:
                worst = c.severity
        return worst

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "question": self.question,
            "faithfulness": self.faithfulness,
            "citation_accuracy": self.citation_accuracy,
            "worst_severity": self.worst_severity,
            "counts": self.counts,
            "claims": [asdict(c) for c in self.claims],
            "skipped": self.skipped,
        }


def _numbers_match(claim: Number, found: Number) -> bool:
    if abs(claim.value - found.value) > 1e-6 * max(1.0, abs(claim.value)):
        return False
    if claim.kind == "plain" or found.kind == "plain":
        return True
    return claim.kind == found.kind


def _is_claim(text: str, tokens: list[str], numbers: list[Number], settings: Settings) -> bool:
    stripped = text.strip()
    if not stripped or stripped.endswith("?") or stripped.endswith(":"):
        return False
    if _META_RE.match(stripped) and len(tokens) <= 8 and not numbers:
        return False
    return len(set(tokens)) >= settings.min_claim_tokens or bool(numbers)


def _evaluate(text: str, sources: list[Source], settings: Settings) -> dict:
    claim_tokens = set(content_tokens(text))
    claim_numbers = extract_numbers(text)
    claim_entities = extract_entities(text)
    claim_negated = is_negated(text)

    best = (0.0, "", "", set(), False)  # recall, chunk, source id, tokens, negated
    for src in sources:
        for chunk, toks, neg in src._windows:
            recall = len(claim_tokens & toks) / len(claim_tokens) if claim_tokens else 0.0
            if recall > best[0] + 1e-9 or (abs(recall - best[0]) < 1e-9 and len(chunk) < len(best[1])):
                best = (recall, chunk, src.id, toks, neg)
    recall, chunk, src_id, toks, neg = best
    if not claim_tokens and claim_numbers:
        recall = 1.0  # a bare figure ("Yes, 30 days.") is judged on the number alone

    pool = [n for s in sources for n in s.numbers]
    missing_numbers = [n.text for n in claim_numbers if not any(_numbers_match(n, f) for f in pool)]
    missing_entities = [e for e in claim_entities if not any(s.contains(e) for s in sources)]
    missing_terms = sorted(claim_tokens - toks) if chunk else sorted(claim_tokens)
    if chunk:
        # Judge negation on the clause that shares most words with the claim, so that
        # "not refundable, but you can cancel any time" does not contradict a claim about cancelling.
        clauses = [c for c in re.split(r"[;,]|\bbut\b|\bwhereas\b|\bhowever\b", chunk) if c.strip()]
        best_clause = max(clauses, key=lambda c: len(claim_tokens & set(content_tokens(c))))
        neg = is_negated(best_clause)
        claim_clauses = [c for c in re.split(r"[;,]|\bbut\b|\bwhereas\b|\bhowever\b", text) if c.strip()]
        claim_negated = is_negated(max(claim_clauses, key=lambda c: len(set(content_tokens(c)) & toks)))
    negation_flip = bool(chunk) and recall >= settings.support and claim_negated != neg

    if negation_flip:
        verdict = "contradicted"
    elif missing_numbers and recall >= settings.partial:
        verdict = "number-mismatch"
    elif recall >= settings.support and not missing_entities and not missing_numbers:
        verdict = "supported"
    elif recall >= settings.partial:
        verdict = "partial"
    else:
        verdict = "unsupported"
    return {
        "verdict": verdict,
        "score": round(recall, 3),
        "evidence": chunk,
        "evidence_source": src_id,
        "missing_terms": missing_terms,
        "missing_numbers": missing_numbers,
        "missing_entities": missing_entities,
        "negation_flip": negation_flip,
    }


def _reason(ev: dict, settings: Settings) -> str:
    v = ev["verdict"]
    if v == "contradicted":
        return "the closest passage says the opposite (one side is negated)"
    if v == "number-mismatch":
        out = "figure(s) not in the cited passage: " + ", ".join(ev["missing_numbers"])
        if ev["missing_entities"]:
            out += "; names not found: " + ", ".join(ev["missing_entities"])
        return out
    if v == "supported":
        return ""
    bits = [f"only {ev['score']:.0%} of the claim's key words appear in the best passage"]
    if ev["missing_entities"]:
        bits.append("names not found: " + ", ".join(ev["missing_entities"]))
    if ev["score"] >= settings.support and ev["missing_entities"]:
        bits = ["names not found in the cited passage: " + ", ".join(ev["missing_entities"])]
    return "; ".join(bits)


_SEVERITY = {
    "supported": "none",
    "partial": "low",
    "uncited": "low",
    "wrong-citation": "medium",
    "bad-citation": "medium",
    "unsupported": "medium",
    "number-mismatch": "high",
    "contradicted": "high",
}


def _normalise_sources(sources) -> list[Source]:
    out: list[Source] = []
    if isinstance(sources, dict):
        items = []
        for k, v in sources.items():
            if isinstance(v, dict):
                items.append({"id": k, **v})
            else:
                items.append({"id": k, "text": v})
        sources = items
    for s in sources or []:
        if isinstance(s, Source):
            out.append(s)
            continue
        if not isinstance(s, dict) or "text" not in s or "id" not in s:
            raise ValueError("each source needs an 'id' and a 'text'")
        out.append(Source(id=str(s["id"]), text=str(s["text"]), title=str(s.get("title", ""))))
    return out


def check_answer(answer: str, sources, *, id: str = "answer", question: str = "",
                 settings: Settings | None = None) -> CheckResult:
    """Check every claim sentence in ``answer`` against the sources it cites.

    ``sources`` may be a list of {"id", "text", "title"?} dicts, a dict of
    id -> text, or a dict of id -> {"text", "title"?}.
    """
    settings = settings or Settings()
    srcs = _normalise_sources(sources)
    by_id = {s.id: s for s in srcs}
    claims: list[ClaimResult] = []
    skipped: list[str] = []

    for sentence in split_sentences(answer):
        cites, text = extract_citations(sentence, set(by_id))
        tokens = content_tokens(text)
        if not _is_claim(text, tokens, extract_numbers(text), settings):
            skipped.append(sentence)
            continue
        valid = [c for c in cites if c in by_id]
        invalid = [c for c in cites if c not in by_id]

        def alternatives(exclude: set[str]) -> list[str]:
            return [s.id for s in srcs if s.id not in exclude and _evaluate(text, [s], settings)["verdict"] == "supported"]

        if valid:
            ev = _evaluate(text, [by_id[c] for c in valid], settings)
            verdict = ev["verdict"]
            reason = _reason(ev, settings)
            suggested: list[str] = []
            if verdict != "supported":
                suggested = alternatives(set(valid))
                if suggested and verdict in {"unsupported", "partial", "number-mismatch"}:
                    verdict = "wrong-citation"
                    reason = f"cited {', '.join(valid)} does not back it; {', '.join(suggested)} does"
            if invalid:
                reason = (reason + "; " if reason else "") + "also cites missing source(s): " + ", ".join(invalid)
        else:
            ev = _evaluate(text, srcs, settings)
            suggested = alternatives(set())
            if invalid:
                verdict = "bad-citation"
                reason = "cites source(s) that were not provided: " + ", ".join(invalid)
                reason += f"; {', '.join(suggested)} would back it" if suggested else "; no provided passage backs it"
            else:
                verdict = "uncited"
                reason = "no citation" + (f"; {', '.join(suggested)} would back it" if suggested else "; no provided passage backs it")

        severity = _SEVERITY[verdict]
        if verdict == "uncited" and not suggested:
            severity = "medium"
        claims.append(
            ClaimResult(
                index=len(claims) + 1,
                sentence=sentence,
                text=text,
                citations=cites,
                verdict=verdict,
                severity=severity,
                score=ev["score"],
                evidence=ev["evidence"],
                evidence_source=ev["evidence_source"],
                missing_terms=ev["missing_terms"] if verdict != "supported" else [],
                missing_numbers=ev["missing_numbers"],
                missing_entities=ev["missing_entities"],
                suggested_sources=suggested,
                reason=reason,
            )
        )
    return CheckResult(id=id, question=question, claims=claims, skipped=skipped)
