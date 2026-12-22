"""Regression tests for Phase 1 correctness improvements."""

from __future__ import annotations
from unittest.mock import Mock, patch
import subprocess
import pytest

from benchmarks.evaluation_result import EvaluationResult
from benchmarks.code_eval_v2 import evaluate_python_response, _validate_test_spec
from benchmarks.prompt_builder import (
    build_coding_prompt,
    _infer_signature,
    _has_explicit_signature,
    _count_parameters,
    _generate_neutral_param_names
)
from benchmarks.evaluate_v2 import summarize_rows, _paired_disagreement


class TestTestSpecValidation:
    """Test malformed test specification detection."""

    def test_missing_function_name(self):
        """Infrastructure error when function_name is missing."""
        test_spec = {"cases": [{"args": [1], "expected": 2}]}
        result = evaluate_python_response("def f(): pass", test_spec)
        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "function_name" in result.error_message

    def test_invalid_function_identifier(self):
        """Infrastructure error when function_name is not a valid identifier."""
        test_spec = {
            "function_name": "123invalid",
            "cases": [{"args": [], "expected": 1}]
        }
        result = evaluate_python_response("def f(): return 1", test_spec)
        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "not a valid Python identifier" in result.error_message

    def test_function_name_is_keyword(self):
        """Infrastructure error when function_name is a Python keyword."""
        test_spec = {
            "function_name": "class",
            "cases": [{"args": [], "expected": 1}]
        }
        result = evaluate_python_response("def f(): return 1", test_spec)
        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "keyword" in result.error_message.lower()

    def test_function_name_keyword_def(self):
        """Infrastructure error for keyword 'def'."""
        test_spec = {
            "function_name": "def",
            "cases": [{"args": [], "expected": 1}]
        }
        result = evaluate_python_response("def f(): return 1", test_spec)
        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "keyword" in result.error_message.lower()

    def test_function_name_keyword_return(self):
        """Infrastructure error for keyword 'return'."""
        test_spec = {
            "function_name": "return",
            "cases": [{"args": [], "expected": 1}]
        }
        result = evaluate_python_response("def f(): return 1", test_spec)
        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "keyword" in result.error_message.lower()

    def test_function_name_with_spaces(self):
        """Infrastructure error when function_name contains spaces."""
        test_spec = {
            "function_name": "my function",
            "cases": [{"args": [], "expected": 1}]
        }
        result = evaluate_python_response("def f(): return 1", test_spec)
        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "not a valid Python identifier" in result.error_message

    def test_missing_cases(self):
        """Infrastructure error when cases are missing."""
        test_spec = {"function_name": "add"}
        result = evaluate_python_response("def add(a, b): return a + b", test_spec)
        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "cases" in result.error_message

    def test_empty_cases_list(self):
        """Infrastructure error when cases list is empty."""
        test_spec = {"function_name": "add", "cases": []}
        result = evaluate_python_response("def add(a, b): return a + b", test_spec)
        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "non-empty list" in result.error_message

    def test_case_missing_args(self):
        """Infrastructure error when test case lacks args."""
        test_spec = {
            "function_name": "add",
            "cases": [{"expected": 5}]
        }
        result = evaluate_python_response("def add(a, b): return a + b", test_spec)
        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "args" in result.error_message

    def test_case_missing_expected(self):
        """Infrastructure error when test case lacks expected."""
        test_spec = {
            "function_name": "add",
            "cases": [{"args": [2, 3]}]
        }
        result = evaluate_python_response("def add(a, b): return a + b", test_spec)
        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "expected" in result.error_message

    def test_inconsistent_argument_counts(self):
        """Infrastructure error when test cases have different argument counts."""
        test_spec = {
            "function_name": "func",
            "cases": [
                {"args": [1], "expected": 1},
                {"args": [1, 2], "expected": 3},
            ]
        }
        result = evaluate_python_response("def func(a): return a", test_spec)
        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "inconsistent argument counts" in result.error_message

    def test_non_json_serializable_args(self):
        """Infrastructure error when args contain non-serializable values."""
        import datetime
        test_spec = {
            "function_name": "process",
            "cases": [{"args": [datetime.datetime.now()], "expected": 1}]
        }
        result = evaluate_python_response("def process(x): return 1", test_spec)
        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "not JSON-serializable" in result.error_message

    def test_non_json_serializable_expected(self):
        """Infrastructure error when expected value is not serializable."""
        test_spec = {
            "function_name": "get_func",
            "cases": [{"args": [], "expected": lambda x: x}]
        }
        result = evaluate_python_response("def get_func(): return 1", test_spec)
        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "not JSON-serializable" in result.error_message


class TestErrorCategoryStructured:
    """Test that error categories are structured, not parsed."""

    def test_syntax_error_category(self):
        """Syntax errors return structured category."""
        test_spec = {
            "function_name": "broken",
            "cases": [{"args": [], "expected": 1}]
        }
        result = evaluate_python_response("def broken(\n    return 1", test_spec)
        assert isinstance(result, EvaluationResult)
        assert not result.correct
        assert result.error_category == "syntax_error"
        assert result.error_message is not None

    def test_function_name_mismatch_category(self):
        """Function name mismatches return structured category."""
        test_spec = {
            "function_name": "expected_name",
            "cases": [{"args": [], "expected": 1}]
        }
        result = evaluate_python_response("def wrong_name(): return 1", test_spec)
        assert isinstance(result, EvaluationResult)
        assert not result.correct
        assert result.error_category == "function_name_mismatch"

    def test_wrong_answer_category(self):
        """Wrong answers return structured category."""
        test_spec = {
            "function_name": "add",
            "cases": [{"args": [2, 3], "expected": 5}]
        }
        result = evaluate_python_response("def add(a, b): return a - b", test_spec)
        assert isinstance(result, EvaluationResult)
        assert not result.correct
        assert result.error_category == "wrong_answer"

    def test_success_has_no_category(self):
        """Successful evaluations have None error_category."""
        test_spec = {
            "function_name": "add",
            "cases": [{"args": [2, 3], "expected": 5}]
        }
        result = evaluate_python_response("def add(a, b): return a + b", test_spec)
        assert isinstance(result, EvaluationResult)
        assert result.correct
        assert result.error_category is None
        assert result.error_message is None


class TestSubprocessProtocol:
    """Test subprocess protocol and exit code handling."""

    def test_model_exception_is_execution_error(self):
        """Model code raising exception is execution_error (exit0+ error JSON)."""
        test_spec = {
            "function_name": "divide",
            "cases": [{"args": [1, 0], "expected": 0}]
        }
        result = evaluate_python_response("def divide(a, b): return a / b", test_spec)
        assert not result.correct
        assert result.error_category == "execution_error"
        assert "ZeroDivisionError" in result.error_message or "division" in result.error_message.lower()

    def test_success_exit_0_with_passed_json(self):
        """Exit0 + valid passed JSON = success."""
        test_spec = {
            "function_name": "add",
            "cases": [{"args": [2, 3], "expected": 5}]
        }
        result = evaluate_python_response("def add(a, b): return a + b", test_spec)
        assert result.correct
        assert result.error_category is None


class TestSubprocessExitCodeEnforcement:
    """Test that non-zero exit codes are always infrastructure_error."""

    @patch('subprocess.run')
    def test_nonzero_exit_with_valid_json_is_infrastructure_error(self, mock_run):
        """Non-zero exit + valid JSON = infrastructure_error (not model error)."""
        mock_result = Mock()
        mock_result.returncode = 1
        mock_result.stdout = '{"passed": [true]}'
        mock_result.stderr = ""
        mock_run.return_value = mock_result

        test_spec = {
            "function_name": "add",
            "cases": [{"args": [2, 3], "expected": 5}]
        }
        result = evaluate_python_response("def add(a, b): return a + b", test_spec)

        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "exited with code 1" in result.error_message

    @patch('subprocess.run')
    def test_nonzero_exit_with_empty_output_is_infrastructure_error(self, mock_run):
        """Non-zero exit + empty output = infrastructure_error."""
        mock_result = Mock()
        mock_result.returncode = 127
        mock_result.stdout = ""
        mock_result.stderr = "command not found"
        mock_run.return_value = mock_result

        test_spec = {
            "function_name": "add",
            "cases": [{"args": [2, 3], "expected": 5}]
        }
        result = evaluate_python_response("def add(a, b): return a + b", test_spec)

        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "exited with code 127" in result.error_message

    @patch('subprocess.run')
    def test_zero_exit_with_malformed_json_is_infrastructure_error(self, mock_run):
        """Exit 0 + malformed JSON = infrastructure_error."""
        mock_result = Mock()
        mock_result.returncode = 0
        mock_result.stdout = '{"passed": [true'  # Missing closing
        mock_result.stderr = ""
        mock_run.return_value = mock_result

        test_spec = {
            "function_name": "add",
            "cases": [{"args": [2, 3], "expected": 5}]
        }
        result = evaluate_python_response("def add(a, b): return a + b", test_spec)

        assert not result.correct
        assert result.error_category == "infrastructure_error"
        assert "not valid JSON" in result.error_message

    @patch('subprocess.run')
    def test_zero_exit_with_valid_passed_json_is_success(self, mock_run):
        """Exit 0 + valid passed JSON = success."""
        mock_result = Mock()
        mock_result.returncode = 0
        mock_result.stdout = '{"passed": [true, true]}'
        mock_result.stderr = ""
        mock_run.return_value = mock_result

        test_spec = {
            "function_name": "add",
            "cases": [
                {"args": [2, 3], "expected": 5},
                {"args": [10, 20], "expected": 30}
            ]
        }
        result = evaluate_python_response("def add(a, b): return a + b", test_spec)

        assert result.correct
        assert result.error_category is None


class TestAnnotationPolicy:
    """Test evaluator-level annotation handling."""

    def test_simple_parameter_annotations_accepted(self):
        """Simple parameter annotations without brackets are accepted."""
        test_spec = {
            "function_name": "typed_add",
            "cases": [{"args": [2, 3], "expected": 5}]
        }
        code = """
def typed_add(a: int, b: int):
    return a + b
"""
        result = evaluate_python_response(code, test_spec)
        assert result.correct
        assert result.error_category is None

    def test_return_annotations_rejected(self):
        """Return type annotations are rejected by evaluator."""
        test_spec = {
            "function_name": "typed_add",
            "cases": [{"args": [2, 3], "expected": 5}]
        }
        code = """
def typed_add(a, b) -> int:
    return a + b
"""
        result = evaluate_python_response(code, test_spec)
        assert not result.correct
        assert result.error_category == "unsupported_syntax"
        assert "type annotations are not allowed" in result.error_message.lower()


class TestSignatureInference:
    """Test signature inference improvements."""

    def test_neutral_parameter_names(self):
        """Parameter names are neutral (a, b, c)."""
        cases = [{"args": [1, 2], "expected": 3}]
        sig, error = _infer_signature("add", cases)
        assert error is None
        assert sig == "add(a, b)"

    def test_many_parameters_neutral_names(self):
        """Many parameters use a, b, ..., z, a1, a2, ..."""
        cases = [{"args": list(range(28)), "expected": 0}]
        sig, error = _infer_signature("func", cases)
        assert error is None
        expected_params = [chr(ord('a') + i) for i in range(26)] + ["a1", "a2"]
        expected = f"func({', '.join(expected_params)})"
        assert sig == expected

    def test_inconsistent_arg_counts_error(self):
        """Inconsistent argument counts return error."""
        cases = [
            {"args": [1], "expected": 1},
            {"args": [1, 2], "expected": 3},
        ]
        sig, error = _infer_signature("func", cases)
        assert error is not None
        assert "inconsistent" in error.lower() or sig is None

    def test_all_cases_examined(self):
        """All test cases are examined for consistency."""
        cases = [
            {"args": [1, 2], "expected": 3},
            {"args": [1, 2], "expected": 3},
            {"args": [1], "expected": 1},
        ]
        sig, error = _infer_signature("func", cases)
        assert error is not None
        assert "inconsistent" in error.lower() or sig is None


class TestSignatureParsingWithQuotes:
    """Test function signature parsing with quote and escape handling."""

    def test_count_simple_parameters(self):
        """Count simple parameters correctly."""
        assert _count_parameters("a, b, c") == 3
        assert _count_parameters("") == 0
        assert _count_parameters("x") == 1

    def test_count_parameters_with_annotations(self):
        """Count parameters with simple type annotations."""
        assert _count_parameters("a: int, b: str") == 2
        assert _count_parameters("x: int") == 1
        assert _count_parameters("a: int, b: str, c: bool") == 3

    def test_count_parameters_with_defaults(self):
        """Count parameters with default values."""
        assert _count_parameters("a, b=5") == 2
        assert _count_parameters("a=1, b=2, c=3") == 3
        assert _count_parameters('x="text", y=None') == 2

    def test_count_parameters_with_quoted_commas(self):
        """Quoted commas don't split parameters."""
        assert _count_parameters('message="hello, world"') == 1
        assert _count_parameters('a, b="x, y, z"') == 2
        assert _count_parameters('text="foo, bar", count=5') == 2

    def test_count_parameters_with_single_quotes(self):
        """Single-quoted strings handled correctly."""
        assert _count_parameters("message='hello, world'") == 1
        assert _count_parameters("a, b='x, y'") == 2

    def test_count_parameters_mixed_quotes(self):
        """Mixed quote styles handled correctly."""
        assert _count_parameters('a="text", b=\'other\'') == 2

    def test_count_parameters_with_escaped_quotes(self):
        """Escaped quotes handled correctly."""
        assert _count_parameters(r'text="say \"hello\""') == 1
        assert _count_parameters(r"msg='don\'t panic'") == 1
        assert _count_parameters(r'a="test\"", b=5') == 2

    def test_count_parameters_with_double_backslash(self):
        """Double backslash (escaped backslash) before quote."""
        assert _count_parameters(r'path="C:\\Users\\test"') == 1
        assert _count_parameters(r'a="ends with\\", b=1') == 2

    def test_count_parameters_with_triple_backslash(self):
        """Triple backslash = escaped backslash + escaped quote (stays in string)."""
        # r'text="foo\\\"' = foo plus backslash-quote (stays in string)
        assert _count_parameters(r'text="foo\\\""') == 1

    def test_unparseable_nested_brackets(self):
        """Nested brackets return None."""
        assert _count_parameters("a: Callable[[int], int]") is None
        assert _count_parameters("a: List[int], b: str") is None

    def test_unparseable_nested_parens(self):
        """Nested parentheses return None."""
        assert _count_parameters("a=func(b, c)") is None
        assert _count_parameters("x, y=call()") is None

    def test_unparseable_unbalanced(self):
        """Unbalanced brackets/parens return None."""
        assert _count_parameters("a: List[int") is None
        assert _count_parameters("a, b]") is None

    def test_unparseable_unclosed_string(self):
        """Unclosed strings return None."""
        assert _count_parameters('a="unclosed') is None
        assert _count_parameters("a, b='missing") is None

    def test_parameter_name_is_keyword(self):
        """Keywords in parameter names return None."""
        assert _count_parameters("class, def") is None
        assert _count_parameters("return") is None

    def test_has_explicit_signature_with_quoted_defaults(self):
        """Signatures with quoted default values parsed correctly."""
        prompt = 'Write def greet(name, message="hello, world"): pass'
        has_sig, count, parse_error = _has_explicit_signature(prompt, "greet", expected_param_count=2)
        assert has_sig is True
        assert count == 2
        assert parse_error is None

    def test_has_explicit_signature_with_escaped_quotes(self):
        """Signatures with escaped quotes in defaults."""
        prompt = r'Write def func(text="say \"hi\""): pass'
        has_sig, count, parse_error = _has_explicit_signature(prompt, "func", expected_param_count=1)
        assert has_sig is True
        assert count == 1
        assert parse_error is None


class TestPromptEnhancementAudit:
    """Test prompt enhancement audit trail."""

    def test_signature_added_reason(self):
        """Enhancement reason is signature_added when added."""
        question = {
            "prompt": "Write a function to add two numbers.",
            "test_spec": {
                "function_name": "add",
                "cases": [{"args": [2, 3], "expected": 5}]
            }
        }
        enhanced, reason = build_coding_prompt(question)
        assert enhanced != question["prompt"]
        assert reason == "signature_added"
        assert "def add(a, b)" in enhanced

    def test_signature_present_reason(self):
        """Enhancement reason is signature_present when already present."""
        question = {
            "prompt": "Write a function: def add(a, b) that adds numbers.",
            "test_spec": {
                "function_name": "add",
                "cases": [{"args": [2, 3], "expected": 5}]
            }
        }
        enhanced, reason = build_coding_prompt(question)
        assert enhanced == question["prompt"]
        assert reason == "signature_present"

    def test_signature_conflict_reason(self):
        """Enhancement reason is signature_conflict when counts mismatch."""
        question = {
            "prompt": "Write def add(a) that adds.",
            "test_spec": {
                "function_name": "add",
                "cases": [{"args": [2, 3], "expected": 5}]
            }
        }
        enhanced, reason = build_coding_prompt(question)
        assert enhanced != question["prompt"]
        assert reason == "signature_conflict"

    def test_signature_unparseable_reason(self):
        """Enhancement reason is signature_unparseable for complex signatures."""
        question = {
            "prompt": "Write def process(fn: Callable[[int], int]): pass",
            "test_spec": {
                "function_name": "process",
                "cases": [{"args": [[1, 2]], "expected": 1}]
            }
        }
        enhanced, reason = build_coding_prompt(question)
        assert reason == "signature_unparseable"
        assert enhanced != question["prompt"]

    def test_missing_signature_data_reason(self):
        """Enhancement reason is missing_signature_data when test_spec incomplete."""
        question = {
            "prompt": "Write a function.",
            "test_spec": {}
        }
        enhanced, reason = build_coding_prompt(question)
        assert enhanced == question["prompt"]
        assert reason == "missing_signature_data"

    def test_invalid_signature_data_reason(self):
        """Enhancement reason is invalid_signature_data for inconsistent arg counts."""
        question = {
            "prompt": "Write a function.",
            "test_spec": {
                "function_name": "func",
                "cases": [
                    {"args": [1], "expected": 1},
                    {"args": [1, 2], "expected": 3},
                ]
            }
        }
        enhanced, reason = build_coding_prompt(question)
        assert reason == "invalid_signature_data"


class TestSummaryMetrics:
    """Test summary metrics calculation."""

    def test_infrastructure_errors_excluded_from_accuracy(self):
        """Infrastructure errors don't count toward accuracy."""
        rows = [
            {"model": "m1", "category": "cat", "status": "success", "correct": "",
             "error_category": "infrastructure_error"},
            {"model": "m1", "category": "cat", "status": "success", "correct": "true",
             "error_category": ""},
            {"model": "m1", "category": "cat", "status": "success", "correct": "false",
             "error_category": "wrong_answer"},
        ]
        summary = summarize_rows(rows)
        all_summary = [s for s in summary if s["category"] == "all"][0]

        assert all_summary["evaluated_responses"] == 2
        assert all_summary["infrastructure_errors"] == 1
        assert all_summary["correct"] == 1
        assert all_summary["accuracy"] == 0.5

    def test_blank_correctness_for_infrastructure_error(self):
        """Infrastructure errors have blank correctness in CSV."""
        rows = [
            {"model": "m1", "category": "cat", "status": "success", "correct": "",
             "error_category": "infrastructure_error"},
        ]
        summary = summarize_rows(rows)
        all_summary = [s for s in summary if s["category"] == "all"][0]

        assert all_summary["evaluated_responses"] == 0
        assert all_summary["infrastructure_errors"] == 1

    def test_old_csv_compatibility(self):
        """Old CSVs without error_category column still work."""
        rows = [
            {"model": "m1", "category": "cat", "status": "success", "correct": "true"},
            {"model": "m1", "category": "cat", "status": "success", "correct": "false"},
        ]
        summary = summarize_rows(rows)
        all_summary = [s for s in summary if s["category"] == "all"][0]

        assert all_summary["evaluated_responses"] == 2
        assert all_summary["infrastructure_errors"] == 0
        assert all_summary["accuracy"] == 0.5

    def test_paired_disagreement_excludes_infrastructure(self):
        """Infrastructure errors excluded from paired disagreement."""
        rows = [
            {"model": "m1", "question_id": "q1", "category": "cat", "status": "success",
             "correct": "true", "error_category": ""},
            {"model": "m2", "question_id": "q1", "category": "cat", "status": "success",
             "correct": "", "error_category": "infrastructure_error"},
            {"model": "m1", "question_id": "q2", "category": "cat", "status": "success",
             "correct": "true", "error_category": ""},
            {"model": "m2", "question_id": "q2", "category": "cat", "status": "success",
             "correct": "false", "error_category": "wrong_answer"},
        ]
        disagreement_rate, comparable_questions = _paired_disagreement(rows, "all")

        assert comparable_questions == 1
        assert disagreement_rate == 1.0

    def test_paired_disagreement_no_comparable_pairs(self):
        """No comparable pairs returns empty string and 0."""
        rows = [
            {"model": "m1", "question_id": "q1", "category": "cat", "status": "success",
             "correct": "", "error_category": "infrastructure_error"},
        ]

        disagreement_rate, comparable_questions = _paired_disagreement(rows, "all")

        assert comparable_questions == 0
        assert disagreement_rate == ""

    def test_paired_disagreement_both_models_agree(self):
        """Both models with valid outcomes agree."""
        rows = [
            {"model": "m1", "question_id": "q1", "category": "cat", "status": "success",
             "correct": "true", "error_category": ""},
            {"model": "m2", "question_id": "q1", "category": "cat", "status": "success",
             "correct": "true", "error_category": ""},
        ]

        disagreement_rate, comparable_questions = _paired_disagreement(rows, "all")

        assert comparable_questions == 1
        assert disagreement_rate == 0.0

    def test_paired_disagreement_three_models(self):
        """Disagreement works with more than two models."""
        rows = [
            {"model": "m1", "question_id": "q1", "category": "cat", "status": "success",
             "correct": "true", "error_category": ""},
            {"model": "m2", "question_id": "q1", "category": "cat", "status": "success",
             "correct": "true", "error_category": ""},
            {"model": "m3", "question_id": "q1", "category": "cat", "status": "success",
             "correct": "false", "error_category": "wrong_answer"},
        ]

        disagreement_rate, comparable_questions = _paired_disagreement(rows, "all")

        assert comparable_questions == 1
        assert disagreement_rate == 1.0

    def test_paired_disagreement_duplicate_handling_last_wins(self):
        """Duplicate records - last one wins BEFORE filtering."""
        rows = [
            {"model": "m1", "question_id": "q1", "category": "cat", "status": "success",
             "correct": "true", "error_category": ""},
            {"model": "m1", "question_id": "q1", "category": "cat", "status": "success",
             "correct": "", "error_category": "infrastructure_error"},
            {"model": "m2", "question_id": "q1", "category": "cat", "status": "success",
             "correct": "true", "error_category": ""},
        ]

        disagreement_rate, comparable_questions = _paired_disagreement(rows, "all")

        assert comparable_questions == 0
        assert disagreement_rate == ""

    def test_paired_disagreement_duplicate_handling_valid_retry(self):
        """Last valid retry after initial failure."""
        rows = [
            {"model": "m1", "question_id": "q1", "category": "cat", "status": "success",
             "correct": "false", "error_category": "wrong_answer"},
            {"model": "m1", "question_id": "q1", "category": "cat", "status": "success",
             "correct": "true", "error_category": ""},
            {"model": "m2", "question_id": "q1", "category": "cat", "status": "success",
             "correct": "true", "error_category": ""},
        ]

        disagreement_rate, comparable_questions = _paired_disagreement(rows, "all")

        assert comparable_questions == 1
        assert disagreement_rate == 0.0