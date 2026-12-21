import json
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def sources():
    return json.loads((EXAMPLES / "grounded-answer.json").read_text())["sources"]


@pytest.fixture
def examples():
    return EXAMPLES
