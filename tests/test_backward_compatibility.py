"""Tests for backward compatibility in evaluate_v2.py."""

import csv
from pathlib import Path
from benchmarks.evaluate_v2 import summarize_rows

def test_summarize_rows_handles_legacy_correct_values(tmp_path: Path) -> None:
    # rows with "True", "False", and blank values
    rows = [
        {"model": "m1", "category": "c1", "status": "success", "correct": "True"},
        {"model": "m1", "category": "c1", "status": "success", "correct": "False"},
        {"model": "m1", "category": "c1", "status": "success", "correct": " true "},
        {"model": "m1", "category": "c1", "status": "success", "correct": " false "},
        {"model": "m1", "category": "c1", "status": "success", "correct": ""},  # infrastructure error
    ]
    summary = summarize_rows(rows)

    # model: m1, category: c1 (row 0), category: all (row 1)
    # The summary rows for (m1, c1) and (m1, all) should show correct count 2 (True/True) out of 4 evaluated
    assert len(summary) == 2
    for row in summary:
        if row["model"] == "m1":
            assert row["correct"] == 2
            assert row["evaluated_responses"] == 4
            assert row["infrastructure_errors"] == 1
