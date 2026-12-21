"""Check whether each sentence of an LLM answer is backed by the passages it cites."""

from .checker import CheckResult, ClaimResult, check_answer
from .text import extract_citations, extract_numbers, split_sentences

__all__ = [
    "CheckResult",
    "ClaimResult",
    "check_answer",
    "extract_citations",
    "extract_numbers",
    "split_sentences",
]
__version__ = "0.1.0"
