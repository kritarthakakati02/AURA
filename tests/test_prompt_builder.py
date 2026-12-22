"""Tests for improved coding prompt construction."""

from __future__ import annotations

import pytest

from benchmarks.prompt_builder import (
    build_coding_prompt,
    extract_function_name_from_prompt,
    _infer_signature,
    _has_explicit_signature,
    _count_parameters,
)


def test_build_prompt_adds_function_name_and_signature() -> None:
    """Test that function name and signature are added to generic prompts."""
    question = {
        "prompt": "Write a function to add two numbers.",
        "test_spec": {
            "function_name": "add_numbers",
            "cases": [
                {"args": [2, 3], "expected": 5},
                {"args": [5, 7], "expected": 12},
            ]
        }
    }

    enhanced, reason = build_coding_prompt(question)
    assert "add_numbers" in enhanced
    assert "def add_numbers(a, b)" in enhanced
    assert "Write a function to add two numbers." in enhanced
    assert "exact signature" in enhanced.lower()
    assert reason == "signature_added"


def test_build_prompt_preserves_explicit_signature() -> None:
    """Test that prompts with explicit signature are preserved."""
    question = {
        "prompt": "Write a Python function named is_even(number) that returns True when an integer is even.",
        "test_spec": {
            "function_name": "is_even",
            "cases": [{"args": [4], "expected": True}]
        }
    }

    enhanced, reason = build_coding_prompt(question)
    # Should preserve because signature pattern is present
    assert enhanced == "Write a Python function named is_even(number) that returns True when an integer is even."
    assert reason == "signature_present"


def test_build_prompt_handles_missing_test_spec() -> None:
    """Test that questions without test_spec return original prompt."""
    question = {
        "prompt": "Explain the concept of recursion.",
    }

    enhanced, reason = build_coding_prompt(question)
    assert enhanced == "Explain the concept of recursion."
    assert reason == "missing_signature_data"


def test_build_prompt_handles_list_parameter() -> None:
    """Test signature inference for list parameters."""
    question = {
        "prompt": "Write a function to reverse a list.",
        "test_spec": {
            "function_name": "reverse_list",
            "cases": [
                {"args": [[1, 2, 3]], "expected": [3, 2, 1]},
            ]
        }
    }

    enhanced, reason = build_coding_prompt(question)
    assert "reverse_list" in enhanced
    assert "a" in enhanced  # Neutral parameter name
    assert reason == "signature_added"


def test_build_prompt_handles_string_parameter() -> None:
    """Test signature inference for string parameters."""
    question = {
        "prompt": "Write a function to count vowels.",
        "test_spec": {
            "function_name": "count_vowels",
            "cases": [
                {"args": ["hello"], "expected": 2},
            ]
        }
    }

    enhanced, reason = build_coding_prompt(question)
    assert "count_vowels" in enhanced
    assert "a" in enhanced  # Neutral parameter name
    assert reason == "signature_added"


def test_build_prompt_handles_multiple_parameters() -> None:
    """Test signature inference for multiple parameters."""
    question = {
        "prompt": "Write a function to check divisibility.",
        "test_spec": {
            "function_name": "is_divisible",
            "cases": [
                {"args": [10, 5], "expected": True},
                {"args": [7, 3], "expected": False},
            ]
        }
    }

    enhanced, reason = build_coding_prompt(question)
    assert "is_divisible" in enhanced
    assert "def is_divisible(a, b)" in enhanced
    assert reason == "signature_added"


def test_infer_signature_no_args() -> None:
    """Test signature inference for zero-argument function."""
    signature, error = _infer_signature("get_value", [])
    assert error is None
    assert signature == "get_value()"


def test_infer_signature_single_arg() -> None:
    """Test signature inference for single argument."""
    signature, error = _infer_signature("double", [{"args": [5], "expected": 10}])
    assert error is None
    assert signature == "double(a)"


def test_infer_signature_multiple_args() -> None:
    """Test signature inference for multiple arguments."""
    signature, error = _infer_signature("add", [{"args": [2, 3], "expected": 5}])
    assert error is None
    assert signature == "add(a, b)"


def test_infer_signature_list_arg() -> None:
    """Test signature inference recognizes lists - neutral names."""
    signature, error = _infer_signature("process", [{"args": [[1, 2, 3]], "expected": 6}])
    assert error is None
    assert signature == "process(a)"


def test_infer_signature_string_arg() -> None:
    """Test signature inference recognizes strings - neutral names."""
    signature, error = _infer_signature("reverse", [{"args": ["hello"], "expected": "olleh"}])
    assert error is None
    assert signature == "reverse(a)"


def test_extract_function_name_from_named_pattern() -> None:
    """Test extracting function name from 'function named X' pattern."""
    prompt = "Write a Python function named add_numbers(a, b) that returns the sum."
    name = extract_function_name_from_prompt(prompt)
    assert name == "add_numbers"


def test_extract_function_name_from_def_pattern() -> None:
    """Test extracting function name from 'def X(' pattern."""
    prompt = "Implement: def calculate_sum(a, b):"
    name = extract_function_name_from_prompt(prompt)
    assert name == "calculate_sum"


def test_extract_function_name_not_found() -> None:
    """Test that None is returned when no function name found."""
    prompt = "Write a function to add two numbers."
    name = extract_function_name_from_prompt(prompt)
    assert name is None


def test_build_prompt_realistic_mbpp() -> None:
    """Test with realistic MBPP-style question."""
    question = {
        "prompt": "Write a function to find the largest subset where each pair is divisible.\nReturn Python code defining the required function.",
        "test_spec": {
            "function_name": "largest_subset",
            "description": "Find largest divisible subset",
            "cases": [
                {"args": [[1, 3, 6, 13, 17, 18], 6], "expected": 4},
            ]
        }
    }

    enhanced, reason = build_coding_prompt(question)
    assert "largest_subset" in enhanced
    assert "exact signature" in enhanced.lower()
    assert "must be named 'largest_subset' exactly" in enhanced.lower()
    assert reason == "signature_added"


def test_build_prompt_mentions_name_but_no_signature() -> None:
    """Test that prompts mentioning function name without signature get enhanced."""
    question = {
        "prompt": "Write a function called add_numbers that adds two integers.",
        "test_spec": {
            "function_name": "add_numbers",
            "cases": [
                {"args": [2, 3], "expected": 5},
            ]
        }
    }

    enhanced, reason = build_coding_prompt(question)
    # Should enhance because signature is not explicitly provided
    assert "add_numbers" in enhanced
    assert "def add_numbers(a, b)" in enhanced
    assert "exact signature" in enhanced.lower()
    assert reason == "signature_added"


def test_build_prompt_has_exact_def_signature() -> None:
    """Test that prompts with exact 'def func(params):' are preserved."""
    question = {
        "prompt": "Implement the function:\ndef add_numbers(a, b):\n    pass",
        "test_spec": {
            "function_name": "add_numbers",
            "cases": [
                {"args": [2, 3], "expected": 5},
            ]
        }
    }

    enhanced, reason = build_coding_prompt(question)
    # Should preserve because exact signature is present
    assert enhanced == "Implement the function:\ndef add_numbers(a, b):\n    pass"
    assert reason == "signature_present"


def test_build_prompt_has_function_named_with_parens() -> None:
    """Test that 'function named X(' pattern is recognized."""
    question = {
        "prompt": "Write a function named calculate_sum(a, b) that returns the sum.",
        "test_spec": {
            "function_name": "calculate_sum",
            "cases": [
                {"args": [2, 3], "expected": 5},
            ]
        }
    }

    enhanced, reason = build_coding_prompt(question)
    # Should preserve because signature pattern is present
    assert enhanced == "Write a function named calculate_sum(a, b) that returns the sum."
    assert reason == "signature_present"


def test_build_prompt_wrong_name_in_prompt() -> None:
    """Test that prompt with different function name gets enhanced with correct one."""
    question = {
        "prompt": "Write a function called my_add that adds two numbers.",
        "test_spec": {
            "function_name": "add_numbers",
            "cases": [
                {"args": [2, 3], "expected": 5},
            ]
        }
    }

    enhanced, reason = build_coding_prompt(question)
    # Should enhance because the signature doesn't match expected function
    assert "add_numbers" in enhanced
    assert "def add_numbers(a, b)" in enhanced
    assert reason == "signature_added"


def test_has_explicit_signature_detects_def_pattern() -> None:
    """Test that _has_explicit_signature detects def pattern."""
    has_sig, count, parse_error = _has_explicit_signature("def func_name(a, b):", "func_name")
    assert has_sig is True
    assert count == 2
    assert parse_error is None

    has_sig, count, parse_error = _has_explicit_signature("def other_name(a, b):", "func_name")
    assert has_sig is False


def test_has_explicit_signature_detects_function_named_pattern() -> None:
    """Test that _has_explicit_signature detects 'function named' pattern."""
    has_sig, count, parse_error = _has_explicit_signature("function named func_name(a, b)", "func_name")
    assert has_sig is True
    assert count == 2
    assert parse_error is None

    has_sig, count, parse_error = _has_explicit_signature("function called func_name that does X", "func_name")
    assert has_sig is False


def test_build_prompt_preserves_original_task_wording() -> None:
    """Test that original task wording is preserved when enhancing."""
    question = {
        "prompt": "Write a Python function to calculate factorial of n.",
        "test_spec": {
            "function_name": "factorial",
            "cases": [
                {"args": [5], "expected": 120},
            ]
        }
    }

    enhanced, reason = build_coding_prompt(question)

    # Original wording preserved
    assert "Write a Python function to calculate factorial of n." in enhanced
    # Enhancement added
    assert "Implement a Python function with this exact signature:" in enhanced
    assert "def factorial(a)" in enhanced
    assert "must be named 'factorial' exactly" in enhanced
    assert reason == "signature_added"


# New tests for the updated _count_parameters function
def test_count_parameters_simple() -> None:
    """Test counting simple parameters."""
    assert _count_parameters("a, b, c") == 3
    assert _count_parameters("") == 0
    assert _count_parameters("x") == 1


def test_count_parameters_with_annotations() -> None:
    """Test counting parameters with type annotations."""
    assert _count_parameters("a: int, b: str") == 2
    assert _count_parameters("x: int") == 1


def test_count_parameters_with_defaults() -> None:
    """Test counting parameters with default values."""
    assert _count_parameters("a, b=5") == 2
    assert _count_parameters('x="text", y=None') == 2


def test_count_parameters_with_quoted_commas() -> None:
    """Test that quoted commas don't split parameters."""
    assert _count_parameters('message="hello, world"') == 1
    assert _count_parameters('a, b="x, y, z"') == 2


def test_count_parameters_with_escaped_quotes() -> None:
    """Test escaped quotes handling."""
    assert _count_parameters(r'text="say \"hello\""') == 1
    assert _count_parameters(r"msg='don\'t panic'") == 1


def test_count_parameters_unparseable_nested() -> None:
    """Test unparseable signatures return None."""
    assert _count_parameters("a: Callable[[int], int]") is None
    assert _count_parameters("a=func(b, c)") is None


def test_count_parameters_keyword_names() -> None:
    """Test that keywords in parameter names return None."""
    assert _count_parameters("class, def") is None
    assert _count_parameters("return") is None


def test_generate_neutral_param_names() -> None:
    """Test neutral parameter name generation."""
    from benchmarks.prompt_builder import _generate_neutral_param_names
    assert _generate_neutral_param_names(1) == ["a"]
    assert _generate_neutral_param_names(3) == ["a", "b", "c"]
    assert _generate_neutral_param_names(26) == [chr(ord('a') + i) for i in range(26)]
    # Beyond 26
    names = _generate_neutral_param_names(28)
    assert names[:26] == [chr(ord('a') + i) for i in range(26)]
    assert names[26] == "a1"
    assert names[27] == "a2"