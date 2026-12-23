"""Recalculate the paired audit under a network guard with only local files."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.evaluation.evidence import audit, inventory

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "src/demo/receipts.pdf"
CASES = PDF.with_suffix(".json")
OFFLINE = """
import sys
def guard(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("Unexpected network access")
sys.addaudithook(guard)
from src.main import main
main()
"""


def cli(cwd, *args, error=None):
    result = subprocess.run(
        [sys.executable, "-s", "-B", "-c", OFFLINE, "audit", *args],
        cwd=cwd,
        env={"HOME": str(cwd), "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1"},
        text=True,
        capture_output=True,
        timeout=20,
    )
    if error:
        assert result.returncode == 2, result
        assert error in result.stderr
        assert "Traceback" not in result.stderr
    else:
        assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.fixture
def bank():
    return json.loads(CASES.read_bytes())


@pytest.fixture(scope="module")
def source():
    return inventory(PDF.read_bytes())


def test_replay_reextracts_and_detects_modified_results(tmp_path):
    first = cli(tmp_path, "--json")
    assert first == cli(tmp_path, "--json")
    assert str(tmp_path) not in first and str(ROOT) not in first
    trace = json.loads(first)
    assert trace["pdf_sha256"] == hashlib.sha256(PDF.read_bytes()).hexdigest()
    assert trace["cases_sha256"] == hashlib.sha256(CASES.read_bytes()).hexdigest()
    saved = tmp_path / "trace.json"
    saved.write_text(first)
    assert "Verified" in cli(tmp_path, "--verify", saved)
    cli(tmp_path, "--verify", saved, "--top-k", "1", error="Trace mismatch")
    saved.write_text(first.replace('"grounded_matches": 6', '"grounded_matches": 5'))
    cli(tmp_path, "--verify", saved, error="Trace mismatch")


def test_rankings_and_multicell_recall(source, bank):
    result = audit(source, bank, 2)
    runs = result["runs"]
    flat = runs["flat"]["results"]
    labeled = runs["with_header"]["results"]
    assert flat["E"]["recall_at_k"] == 0.5
    assert flat["E"]["missing_at_k"] == ["p2.t1.r1.c4"]
    assert runs["flat"]["summary"]["mean_recall_at_k"] == pytest.approx(5.5 / 6)
    assert labeled["E"]["citations"] == ["p1.t1.r1.c3", "p2.t1.r1.c4"]
    assert labeled["E"]["answers"] == ["12", "21"]
    assert labeled["E"]["ranking"][0]["terms"] == [
        "accepted",
        "cedar",
        "north",
        "units",
    ]
    assert labeled["F"]["answers"] == ["7", "7"]
    assert labeled["G"]["ranking"] == []
    assert labeled["G"]["recall_at_k"] is None
    assert labeled["H"]["answers"] and not labeled["H"]["grounded_match"]
    assert runs["with_header"]["summary"] == {
        "answerable": 6,
        "mean_recall_at_k": 1.0,
        "value_matches": 6,
        "grounded_matches": 6,
        "unanswerable": 2,
        "correct_abstentions": 1,
    }


def test_correct_number_wrong_cell_and_incomplete_duplicate(source, bank):
    result = audit(source, bank, 1)
    flat = result["runs"]["flat"]["results"]
    assert flat["C"]["value_match"] and not flat["C"]["grounded_match"]
    assert flat["C"]["citations"] == ["p1.t1.r2.c3"]
    assert flat["C"]["missing_at_k"] == ["p1.t1.r2.c4"]
    assert not flat["F"]["value_match"]
    assert flat["F"]["recall_at_k"] == 0.5


def test_retrieval_does_not_depend_on_gold(source, bank):
    first = audit(source, bank, 2)
    bank["questions"][0]["evidence"] = []
    second = audit(source, bank, 2)
    for strategy in first["runs"]:
        before = first["runs"][strategy]["results"]["A"]
        after = second["runs"][strategy]["results"]["A"]
        for key in ("ranking", "citations", "answers"):
            assert before[key] == after[key]
        assert after["recall_at_k"] is None


def test_custom_inventory_to_verified_trace(tmp_path):
    # A different document, bank and row schema exercise the public CLI.
    pdf = ROOT / "src/demo/depot-ledger.pdf"
    source = json.loads(cli(tmp_path, "--pdf", pdf, "--inventory"))
    assert source["rows"][3]["Accepted units"] == {"id": "p2.t1.r2.c3", "value": "18"}
    bank = {
        "pdf_sha256": source["pdf_sha256"],
        "row_keys": ["Depot", "Part"],
        "questions": [
            {
                "id": "01",
                "question": "Accepted units for South Flint?",
                "evidence": [{"id": "p2.t1.r2.c3", "value": "18"}],
            }
        ],
    }
    cases = tmp_path / "local.json"
    cases.write_text(json.dumps(bank))
    args = ["--pdf", pdf, "--cases", cases]
    report = cli(tmp_path, *args, "--json")
    assert json.loads(report)["runs"]["flat"]["results"]["01"]["grounded_match"]
    saved = tmp_path / "trace.json"
    saved.write_text(report)
    assert "Verified" in cli(tmp_path, *args, "--verify", saved)
    cases.write_text(json.dumps(bank, indent=2))
    cli(tmp_path, *args, "--verify", saved, error="Trace mismatch")
    cli(tmp_path, "--pdf", PDF, "--cases", cases, error="pdf_sha256 mismatch")


@pytest.mark.parametrize(
    "args, problem",
    [
        (["--top-k", "0"], "positive"),
        (["--pdf", PDF], "both"),
        (["--inventory", "--cases", CASES], "Omit --cases"),
        (["--pdf", CASES, "--inventory"], "Audit failed"),
    ],
)
def test_cli_input_errors(tmp_path, args, problem):
    cli(tmp_path, *args, error=problem)


@pytest.mark.parametrize(
    "evidence, problem",
    [
        (None, "evidence list"),
        ([{"id": "p1.t1.r1.c1", "value": "North"}], "unknown cell"),
        ([{"id": "p1.t1.r1.c3", "value": "13"}], "disagrees"),
        ([{"id": "p1.t1.r1.c3", "value": "12"}] * 2, "duplicate"),
    ],
)
def test_invalid_evidence_is_not_scored(source, bank, evidence, problem):
    bank["questions"][0]["evidence"] = evidence
    with pytest.raises(ValueError, match=problem):
        audit(source, bank, 1)


def test_no_answerable_questions_and_input_validation(source, bank):
    bank["questions"] = bank["questions"][-2:]
    summary = audit(source, bank, 2)["runs"]["flat"]["summary"]
    assert summary["mean_recall_at_k"] is None
    bank["questions"] *= 2
    with pytest.raises(ValueError, match="Duplicate question"):
        audit(source, bank, 2)
    bank["row_keys"] = ["Missing"]
    with pytest.raises(ValueError, match="row_keys"):
        audit(source, bank, 2)
