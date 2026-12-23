"""Tests for backward compatibility in evaluate_v2.py."""

import csv
from pathlib import Path
from benchmarks.evaluate_v2 import summarize_rows

def test_summarize_rows_handles_legacy_correct_values(tmp_path: Path) -> None:
    # rows with "True", "False", " TRUE ", " FALSE ", and blank values
    # Row 5 has error_category set to infrastructure_error to test actual counting
    rows = [
        {"model": "m1", "category": "c1", "status": "success", "correct": "True"},
        {"model": "m1", "category": "c1", "status": "success", "correct": "False"},
        {"model": "m1", "category": "c1", "status": "success", "correct": " TRUE "},
        {"model": "m1", "category": "c1", "status": "success", "correct": " FALSE "},
        {"model": "m1", "category": "c1", "status": "success", "correct": "", "error_category": "infrastructure_error"},  # infrastructure error
    ]
    summary = summarize_rows(rows)

    # model: m1, category: c1 (row 0), category: all (row 1)
    # The summary rows for (m1, c1) and (m1, all) should show correct count 2 (True/TRUE) out of 4 evaluated
    assert len(summary) == 2
    for row in summary:
        if row["model"] == "m1":
            assert row["correct"] == 2
            assert row["evaluated_responses"] == 4
            assert row["infrastructure_errors"] == 1


def test_legacy_correct_values_paired_disagreement() -> None:
    """Test paired disagreement with uppercase and whitespace-padded legacy correctness values."""
    from benchmarks.evaluate_v2 import _paired_disagreement
    rows = [
        {"model": "m1", "question_id": "q1", "category": "c1", "status": "success", "correct": " TRUE "},
        {"model": "m2", "question_id": "q1", "category": "c1", "status": "success", "correct": " FALSE "},
    ]
    disagreement_rate, comparable_count = _paired_disagreement(rows, "all")
    assert comparable_count == 1
    assert disagreement_rate == 1.0
