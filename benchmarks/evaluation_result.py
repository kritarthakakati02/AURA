"""Structured evaluation outcomes for benchmark responses."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

ErrorCategory = Literal[
    "syntax_error",
    "missing_function",
    "function_name_mismatch",
    "unsupported_syntax",
    "execution_error",
    "timeout",
    "wrong_answer",
    "infrastructure_error",
]

@dataclass(frozen=True)
class EvaluationResult:
    """Structured evaluation outcome.

    Attributes:
        correct: Whether the response passed all tests
        error_category: Classification of failure (None if correct=True)
        error_message: Detailed error description (None if correct=True)
    """
    correct: bool
    error_category: ErrorCategory | None
    error_message: str | None

    @classmethod
    def success(cls) -> EvaluationResult:
        """Create a successful evaluation result."""
        return cls(correct=True, error_category=None, error_message=None)

    @classmethod
    def failure(cls, category: ErrorCategory, message: str) -> EvaluationResult:
        """Create a failed evaluation result."""
        return cls(correct=False, error_category=category, error_message=message)

    def to_legacy_tuple(self) -> tuple[bool, str | None]:
        """Convert to legacy (bool, str|None) format for backward compatibility."""
        return (self.correct, self.error_message)
