"""Tests for signature parser robustness in prompt_builder.py."""

from benchmarks.prompt_builder import _count_parameters

def test_count_parameters_rejects_malformed_signatures() -> None:
    # Empty segments and trailing comma variants
    assert _count_parameters(",b") is None
    assert _count_parameters("a,,b") is None
    assert _count_parameters("a,") is None
    assert _count_parameters("a, ") is None
    assert _count_parameters("a,  ") is None
    assert _count_parameters(",a") is None
    assert _count_parameters(" , ") is None

    # Valid empty and non-empty signatures
    assert _count_parameters("") == 0
    assert _count_parameters("   ") == 0
    assert _count_parameters("a, b") == 2
    assert _count_parameters("a") == 1
    assert _count_parameters('a, b="foo,bar"') == 2
