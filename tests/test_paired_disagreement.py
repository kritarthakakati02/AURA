"""Tests for _paired_disagreement logic in evaluate_v2.py."""

from benchmarks.evaluate_v2 import _paired_disagreement

def test_paired_disagreement_last_attempt_wins() -> None:
    # 1. success then failed (failed wins). A failed attempt has blank/invalid correct or isn't success,
    # but the last attempt for m1 has status="failed", so its correctness is not "true"/"false" (or it gets overwritten by the last row).
    rows = [
        {"question_id": "q1", "model": "m1", "status": "success", "correct": "true", "category": "all"},
        {"question_id": "q1", "model": "m1", "status": "failed", "correct": "", "category": "all"},
        {"question_id": "q1", "model": "m2", "status": "success", "correct": "true", "category": "all"},
    ]
    # m1 last attempt has status="failed" and correct="", so it's excluded. Only m2 has valid outcome. Comparable count = 0.
    rate, count = _paired_disagreement(rows, "all")
    assert count == 0

    # 2. correct then infra error (earlier correct doesn't count, last attempt wins)
    rows = [
        {"question_id": "q1", "model": "m1", "status": "success", "correct": "true", "category": "all"},
        {"question_id": "q1", "model": "m1", "status": "success", "correct": "", "category": "all"},
        {"question_id": "q1", "model": "m2", "status": "success", "correct": "false", "category": "all"},
    ]
    # m1 last is infra error (blank correct), excluded. Only m2 valid. Count 0.
    rate, count = _paired_disagreement(rows, "all")
    assert count == 0

def test_paired_disagreement_basic_logic() -> None:
    # Two questions:
    # q1: m1=true, m2=true (no disagreement)
    # q2: m1=true, m2=false (disagreement)
    rows = [
        {"question_id": "q1", "model": "m1", "status": "success", "correct": "true"},
        {"question_id": "q1", "model": "m2", "status": "success", "correct": "true"},
        {"question_id": "q2", "model": "m1", "status": "success", "correct": "true"},
        {"question_id": "q2", "model": "m2", "status": "success", "correct": "false"},
    ]
    rate, count = _paired_disagreement(rows, "all")
    assert count == 2
    assert rate == 0.5
