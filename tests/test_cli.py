import json

from groundcheck.cli import main


def test_grounded_answer_passes(examples, capsys):
    assert main(["check", str(examples / "grounded-answer.json")]) == 0
    assert "faithfulness 100%" in capsys.readouterr().out


def test_batch_fails_gate_and_writes_reports(examples, tmp_path, capsys):
    md, js = tmp_path / "r.md", tmp_path / "r.json"
    assert main(["check", str(examples / "answers.jsonl"), "--md", str(md), "--json", str(js)]) == 1
    data = json.loads(js.read_text())
    assert data["summary"]["answers"] == 3 and data["summary"]["claims"] == 14
    assert data["summary"]["counts"]["contradicted"] == 2
    assert "| number-mismatch | 2 |" in md.read_text()
    assert "FAIL support-0413" in capsys.readouterr().err


def test_gate_can_be_relaxed(examples):
    args = ["check", str(examples / "hallucinated-answer.json"), "--fail-on", "never", "--min-faithfulness", "0", "--quiet"]
    assert main(args) == 0


def test_bad_input_exits_2(tmp_path, capsys):
    bad = tmp_path / "x.jsonl"
    bad.write_text('{"answer": "hi", "sources": []}\n')
    assert main(["check", str(bad)]) == 2
    assert "sources" in capsys.readouterr().err
