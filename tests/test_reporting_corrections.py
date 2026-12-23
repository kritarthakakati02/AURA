"""Tests for Phase 2 Step 2.1 evaluation reporting corrections."""

from __future__ import annotations
import pytest
from pathlib import Path
from benchmarks.evaluate_v2 import summarize_rows, _calculate_paired_disagreement

def test_reporting_new_metrics() -> None:
    """Test that new metrics are correctly calculated and exposed."""
    rows = [
        # Model 1, Question 1: Inference failure (status != success)
        {"model": "m1", "question_id": "q1", "category": "cat", "status": "failed", "correct": ""},
        # Model 1, Question 2: Eval infrastructure error (status == success, error_category == infrastructure_error)
        {"model": "m1", "question_id": "q2", "category": "cat", "status": "success", "correct": "", "error_category": "infrastructure_error"},
        # Model 1, Question 3: Success, correct
        {"model": "m1", "question_id": "q3", "category": "cat", "status": "success", "correct": "true", "error_category": ""},
        # Model 1, Question 4: Success, incorrect
        {"model": "m1", "question_id": "q4", "category": "cat", "status": "success", "correct": "false", "error_category": "wrong_answer"},

        # Model 2, Question 3: Success, correct (comparable with m1)
        {"model": "m2", "question_id": "q3", "category": "cat", "status": "success", "correct": "true", "error_category": ""},
        # Model 2, Question 4: Success, correct (disagreement with m1)
        {"model": "m2", "question_id": "q4", "category": "cat", "status": "success", "correct": "true", "error_category": ""},
    ]

    summary = summarize_rows(rows)
    m1_summary = next(s for s in summary if s["model"] == "m1" and s["category"] == "all")

    # Check inference failures (status != success)
    assert m1_summary["inference_failures"] == 1
    assert m1_summary["inference_failure_rate"] == 0.25  # 1/4 attempts

    # Check evaluation infrastructure errors (error_category == infrastructure_error)
    assert m1_summary["eval_infrastructure_errors"] == 1
    assert m1_summary["eval_infrastructure_error_rate"] == 1/3  # 1/3 valid responses (status == success)

    # Check accuracy (excludes infrastructure errors and inference failures)
    # Evaluated responses for m1: q3 (true), q4 (false) -> accuracy 0.5
    assert m1_summary["evaluated_responses"] == 2
    assert m1_summary["correct"] == 1
    assert m1_summary["accuracy"] == 0.5

    # Check paired disagreement
    # Comparable questions: q3 (m1:true, m2:true), q4 (m1:false, m2:true)
    # Disagreement: 1/2 = 0.5
    assert m1_summary["paired_disagreement_rate"] == 0.5
    assert m1_summary["paired_comparable_questions"] == 2

    # Backward compatibility
    assert m1_summary["failure_rate"] == 0.25
    assert m1_summary["infrastructure_errors"] == 1

def test_last_attempt_wins_behavior() -> None:
    """Test that deduplication happens before filtering (last-attempt-wins)."""
    rows = [
        # m1, q1: success then failure -> should be excluded from evaluation
        {"model": "m1", "question_id": "q1", "category": "cat", "status": "success", "correct": "true"},
        {"model": "m1", "question_id": "q1", "category": "cat", "status": "failed", "correct": ""},
        # m2, q1: success -> only m2 has valid outcome for q1
        {"model": "m2", "question_id": "q1", "category": "cat", "status": "success", "correct": "true"},
    ]

    rate, count = _calculate_paired_disagreement(rows, "all")
    assert count == 0  # No comparable questions because m1,q1 was overwritten by a failure

    rows = [
        # m1, q1: failure then success -> should be included in evaluation
        {"model": "m1", "question_id": "q1", "category": "cat", "status": "failed", "correct": ""},
        {"model": "m1", "question_id": "q1", "category": "cat", "status": "success", "correct": "true"},
        # m2, q1: success -> both models have valid outcome
        {"model": "m2", "question_id": "q1", "category": "cat", "status": "success", "correct": "true"},
    ]

    rate, count = _calculate_paired_disagreement(rows, "all")
    assert count == 1
    assert rate == 0.0

def test_no_comparable_pairs() -> None:
    """Test behavior when no questions have at least two models with valid outcomes."""
    rows = [
        {"model": "m1", "question_id": "q1", "category": "cat", "status": "success", "correct": "true"},
        {"model": "m2", "question_id": "q2", "category": "cat", "status": "success", "correct": "true"},
    ]

    summary = summarize_rows(rows)
    for s in summary:
        assert s["paired_disagreement_rate"] == ""
        assert s["paired_comparable_questions"] == 0

def test_metric_independence_per_model() -> None:
    """Verify inference failures and infrastructure errors are counted separately for each model."""
    rows = [
        # m1: 1 failure
        {"model": "m1", "question_id": "q1", "status": "failed"},
        # m2: 2 failures
        {"model": "m2", "question_id": "q1", "status": "failed"},
        {"model": "m2", "question_id": "q2", "status": "failed"},
        # m1: 1 infra error
        {"model": "m1", "question_id": "q2", "status": "success", "error_category": "infrastructure_error"},
        # m2: 0 infra errors
        {"model": "m2", "question_id": "q3", "status": "success", "correct": "true"},
    ]

    summary = summarize_rows(rows)
    m1_summary = next(s for s in summary if s["model"] == "m1" and s["category"] == "all")
    m2_summary = next(s for s in summary if s["model"] == "m2" and s["category"] == "all")

    assert m1_summary["inference_failures"] == 1
    assert m1_summary["eval_infrastructure_errors"] == 1
    assert m2_summary["inference_failures"] == 2
    assert m2_summary["eval_infrastructure_errors"] == 0

def test_render_text_summary_includes_new_metrics(tmp_path: Path) -> None:
    """Test text summary rendering with new metrics."""
    from benchmarks.evaluate_v2 import evaluate_file
    import csv

    csv_file = tmp_path / "results.csv"
    with open(csv_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "question_id", "status", "correct", "error_category", "category"])
        writer.writeheader()
        # Add two rows for paired disagreement test
        writer.writerow({"model": "m1", "question_id": "q1", "status": "success", "correct": "true", "error_category": "", "category": "cat1"})
        writer.writerow({"model": "m2", "question_id": "q1", "status": "success", "correct": "false", "error_category": "", "category": "cat1"})

    csv_path, txt_path = evaluate_file(csv_file, tmp_path)
    content = txt_path.read_text()

    # Assert cross-model explanation in text summary
    assert "cross-model, category-level metric" in content
    assert "paired disagreement" in content
    assert "comparable questions" in content

    # Verify CSV has new columns and correct values
    with open(csv_path, "r") as f:
        reader = list(csv.DictReader(f))
        m1_row = next(r for r in reader if r["model"] == "m1" and r["category"] == "cat1")

        assert m1_row["paired_disagreement_rate"] == "1.0"
        assert m1_row["paired_comparable_questions"] == "1"
        assert m1_row["eval_infrastructure_errors"] == "0"

def test_category_metric_separation() -> None:
    """Verify category-specific inference failures and infra errors per model."""
    rows = [
        {"model": "m1", "question_id": "q1", "category": "cat1", "status": "failed"},
        {"model": "m1", "question_id": "q2", "category": "cat2", "status": "success", "error_category": "infrastructure_error"},
    ]
    summary = summarize_rows(rows)

    # Check cat1
    cat1 = next(s for s in summary if s["model"] == "m1" and s["category"] == "cat1")
    assert cat1["inference_failures"] == 1
    assert cat1["eval_infrastructure_errors"] == 0

    # Check cat2
    cat2 = next(s for s in summary if s["model"] == "m1" and s["category"] == "cat2")
    assert cat2["inference_failures"] == 0
    assert cat2["eval_infrastructure_errors"] == 1
