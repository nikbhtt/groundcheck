"""Command line: groundcheck check FILE [--md out.md] [--json out.json] [--min-faithfulness 0.8]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .checker import SEVERITY_RANK, Settings, check_answer
from .report import load_records, to_json, to_markdown, to_text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="groundcheck", description="Check LLM answers against the passages they cite.")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="check one answer (.json) or many (.jsonl / JSON array)")
    c.add_argument("file", help="answer record(s): {id, question, answer, sources}")
    c.add_argument("--md", help="write a Markdown report here")
    c.add_argument("--json", help="write the full JSON result here")
    c.add_argument("--min-faithfulness", type=float, default=0.8,
                   help="fail if any answer's faithfulness is below this (default 0.8)")
    c.add_argument("--min-citation-accuracy", type=float, default=0.0,
                   help="fail if any answer's citation accuracy is below this (default 0, off)")
    c.add_argument("--fail-on", choices=["low", "medium", "high", "never"], default="high",
                   help="fail if any claim has a finding this severe or worse (default high)")
    c.add_argument("--support", type=float, default=Settings.support,
                   help="share of a claim's key words that must appear in the evidence (default 0.6)")
    c.add_argument("--quiet", action="store_true", help="print only the one-line summary")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        records = load_records(args.file)
    except (OSError, ValueError) as exc:
        print(f"groundcheck: {exc}", file=sys.stderr)
        return 2
    if not 0 < args.support <= 1:
        print("groundcheck: --support must be between 0 and 1", file=sys.stderr)
        return 2
    settings = Settings(support=args.support, partial=min(Settings.partial, args.support))

    try:
        results = [
            check_answer(r["answer"], r["sources"], id=str(r["id"]), question=str(r.get("question", "")), settings=settings)
            for r in records
        ]
    except ValueError as exc:
        print(f"groundcheck: {exc}", file=sys.stderr)
        return 2

    text = to_text(results)
    print(text.splitlines()[-1].strip() if args.quiet else text)
    if args.md:
        Path(args.md).write_text(to_markdown(results), encoding="utf-8")
    if args.json:
        Path(args.json).write_text(to_json(results), encoding="utf-8")

    failed = []
    for r in results:
        if r.faithfulness < args.min_faithfulness:
            failed.append(f"{r.id}: faithfulness {r.faithfulness:.0%} < {args.min_faithfulness:.0%}")
        if r.citation_accuracy < args.min_citation_accuracy:
            failed.append(f"{r.id}: citation accuracy {r.citation_accuracy:.0%} < {args.min_citation_accuracy:.0%}")
        if args.fail_on != "never" and SEVERITY_RANK[r.worst_severity] >= SEVERITY_RANK[args.fail_on]:
            failed.append(f"{r.id}: has {r.worst_severity}-severity findings")
    for f in failed:
        print(f"FAIL {f}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
