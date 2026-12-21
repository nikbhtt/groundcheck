"""Load answer records and render results as text, Markdown or JSON."""

from __future__ import annotations

import json
from pathlib import Path

from .checker import CheckResult

ICONS = {
    "supported": "ok",
    "partial": "PARTIAL",
    "uncited": "UNCITED",
    "wrong-citation": "WRONG CITE",
    "bad-citation": "BAD CITE",
    "unsupported": "UNSUPPORTED",
    "number-mismatch": "NUMBER",
    "contradicted": "CONTRADICTED",
}


def load_records(path: str | Path) -> list[dict]:
    """Read one record (.json object), a list of records (.json array) or JSON Lines (.jsonl)."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        records = []
        for n, line in enumerate(raw.splitlines(), 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{n}: not valid JSON ({exc.msg})") from None
    else:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: not valid JSON ({exc.msg})") from None
        records = data if isinstance(data, list) else [data]
    for n, r in enumerate(records, 1):
        if not isinstance(r, dict) or not isinstance(r.get("answer"), str):
            raise ValueError(f"record {n}: needs an 'answer' string")
        if not r.get("sources"):
            raise ValueError(f"record {n}: needs a non-empty 'sources' list or object")
        r.setdefault("id", f"record-{n}")
    return records


def _clip(text: str, n: int = 140) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "\u2026"


def summary(results: list[CheckResult]) -> dict:
    claims = [c for r in results for c in r.claims]
    counts: dict[str, int] = {}
    for c in claims:
        counts[c.verdict] = counts.get(c.verdict, 0) + 1
    n = len(results) or 1
    return {
        "answers": len(results),
        "claims": len(claims),
        "mean_faithfulness": round(sum(r.faithfulness for r in results) / n, 3),
        "mean_citation_accuracy": round(sum(r.citation_accuracy for r in results) / n, 3),
        "counts": counts,
    }


def to_text(results: list[CheckResult]) -> str:
    lines = []
    for r in results:
        lines.append(
            f"{r.id}: faithfulness {r.faithfulness:.0%}, citation accuracy {r.citation_accuracy:.0%}, "
            f"{len(r.claims)} claims"
        )
        for c in r.claims:
            cites = ",".join(c.citations) or "-"
            lines.append(f"  [{ICONS[c.verdict]:>12}] #{c.index} cites {cites}: {_clip(c.text, 90)}")
            if c.reason:
                lines.append(f"  {'':>14} {c.reason}")
    s = summary(results)
    lines.append(
        f"\n{s['answers']} answer(s), {s['claims']} claims, mean faithfulness {s['mean_faithfulness']:.0%}, "
        f"mean citation accuracy {s['mean_citation_accuracy']:.0%}"
    )
    return "\n".join(lines)


def to_markdown(results: list[CheckResult]) -> str:
    s = summary(results)
    out = [
        "# Citation grounding report",
        "",
        f"{s['answers']} answer(s), {s['claims']} claims. Mean faithfulness **{s['mean_faithfulness']:.0%}**, "
        f"mean citation accuracy **{s['mean_citation_accuracy']:.0%}**.",
        "",
        "| Verdict | Claims |",
        "| --- | ---: |",
    ]
    for verdict, n in sorted(s["counts"].items(), key=lambda kv: -kv[1]):
        out.append(f"| {verdict} | {n} |")
    for r in results:
        out += ["", f"## {r.id}", ""]
        if r.question:
            out += [f"**Question:** {r.question}", ""]
        out += [
            f"Faithfulness {r.faithfulness:.0%} · citation accuracy {r.citation_accuracy:.0%} · worst severity {r.worst_severity}",
            "",
            "| # | Claim | Cites | Verdict | Why | Best evidence |",
            "| ---: | --- | --- | --- | --- | --- |",
        ]
        for c in r.claims:
            ev = f"[{c.evidence_source}] {_clip(c.evidence, 110)}" if c.evidence else ""
            row = [str(c.index), _clip(c.text, 110), ", ".join(c.citations) or "none", c.verdict, c.reason or "", ev]
            out.append("| " + " | ".join(x.replace("|", "\\|") for x in row) + " |")
    return "\n".join(out) + "\n"


def to_json(results: list[CheckResult]) -> str:
    return json.dumps({"summary": summary(results), "results": [r.to_dict() for r in results]}, indent=2)
