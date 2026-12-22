"""Tests for prompt audit accuracy in run_models.py."""

from unittest.mock import Mock
from benchmarks.run_models import build_result_row

def test_prompt_enhanced_flag_only_set_when_changed() -> None:
    question = {
        "prompt": "Write a function.",
        "category": "python_coding",
        "evaluation_type": "python_tests",
        "question_id": "mbpp_0001",
        "test_spec": {"function_name": "f", "cases": []}
    }
    result = Mock()
    result.response = "def f(): pass"
    result.status = "success"
    result.to_dict.return_value = {}

    # Case 1: Prompt changed (should be enhanced)
    row_changed = build_result_row("m1", question, "enhanced", result, 2.0, True, "signature_added")
    assert row_changed["prompt_enhanced"] is True

    # Case 2: Prompt unchanged (should NOT be enhanced)
    row_unchanged = build_result_row("m1", question, "original", result, 2.0, False, "")
    assert row_unchanged["prompt_enhanced"] is False
