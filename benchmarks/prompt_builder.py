"""Build improved prompts for coding tasks that explicitly specify function names and signatures.

This module enhances MBPP and other coding task prompts to include the exact function name
and signature that the evaluator expects, reducing function name mismatches.

Type Annotation Support:
- Supported: simple type names without brackets (int, str, float, bool, list, dict, set, tuple)
- Supported: default values with simple literals (a=5, b="text", c=None, d=True)
- NOT supported: complex annotations with brackets like Callable[[int], int], List[int]
- NOT supported: default values with function calls like a=func()
- NOT supported: *args, **kwargs

When a signature cannot be reliably parsed, enhancement_reason will indicate
signature_unparseable rather than treating it as a valid matching signature.
"""

from __future__ import annotations

import keyword
import re
from typing import Any


def build_coding_prompt(question: dict[str, Any]) -> tuple[str, str]:
    """Build an improved prompt for coding tasks that includes function name and signature.

    For tasks with test_spec, extracts function name and infers signature from test cases,
    then constructs a prompt that explicitly tells the model what to implement.

    The original task wording is always preserved. If the exact expected function signature
    is not already present, it is appended with explicit instructions.

    Args:
        question: Question dict with 'prompt' and optionally 'test_spec'

    Returns:
        Tuple of (enhanced_prompt, enhancement_reason)
    """
    base_prompt = question.get("prompt", "").strip()

    # Only enhance if test_spec is available
    test_spec = question.get("test_spec")
    if not test_spec or not isinstance(test_spec, dict):
        return base_prompt, "missing_signature_data"

    function_name = test_spec.get("function_name")
    cases = test_spec.get("cases", [])

    if not function_name or not cases:
        return base_prompt, "missing_signature_data"

    # Check for inconsistent argument counts
    arg_counts = {len(case.get("args", [])) for case in cases if isinstance(case, dict) and "args" in case}
    if len(arg_counts) > 1:
        return base_prompt, "invalid_signature_data"

    # Infer parameter signature from test cases
    signature_result = _infer_signature(function_name, cases)
    if signature_result is None:
        return base_prompt, "signature_unparseable"

    param_signature, parse_error = signature_result
    if parse_error:
        return base_prompt, "invalid_signature_data"

    # Check if the exact expected function signature is already explicitly provided
    expected_arg_count = next(iter(arg_counts)) if arg_counts else 0
    has_sig_result = _has_explicit_signature(base_prompt, function_name, expected_param_count=expected_arg_count)
    has_sig, param_count, sig_parse_error = has_sig_result

    if has_sig:
        if sig_parse_error == "parameter count mismatch":
            # Signature present but wrong parameter count - enhance with correct one
            # Fall through to enhancement with signature_conflict reason
            pass
        elif sig_parse_error in ("unparseable signature", "unclosed parenthesis"):
            # Signature present but cannot parse it - enhance with correct one
            # Fall through to enhancement with signature_unparseable reason
            pass
        else:
            # Signature present and matches - preserve
            return base_prompt, "signature_present"

    # Original task wording is preserved; append signature and instructions
    enhanced_parts = [base_prompt]
    enhanced_parts.append(f"\nImplement a Python function with this exact signature:")
    enhanced_parts.append(f"def {param_signature}")
    enhanced_parts.append(f"\nIMPORTANT: The function must be named '{function_name}' exactly.")
    enhanced_parts.append("Return only the function code.")

    # Determine enhancement reason based on signature check
    if has_sig:
        if sig_parse_error == "parameter count mismatch":
            return "\n".join(enhanced_parts), "signature_conflict"
        elif sig_parse_error in ("unparseable signature", "unclosed parenthesis"):
            return "\n".join(enhanced_parts), "signature_unparseable"
    return "\n".join(enhanced_parts), "signature_added"


def _has_explicit_signature(prompt: str, function_name: str, expected_param_count: int | None = None) -> tuple[bool, int | None, str | None]:
    """Check if the prompt already contains an explicit function signature.

    An explicit signature is one of:
    - def function_name(...): with the correct function name and opening parenthesis
    - "function named function_name(...)" with opening parenthesis showing it specifies parameters

    Args:
        prompt: The prompt text
        function_name: Expected function name
        expected_param_count: Expected number of parameters from test cases

    Returns:
        Tuple of (has_signature, param_count, parse_error)
    """
    # Pattern 1: def function_name(
    def_pattern = rf"\bdef\s+{re.escape(function_name)}\s*\("
    def_match = re.search(def_pattern, prompt)
    if def_match:
        # Extract the full signature
        start = def_match.start()
        # Find the matching closing parenthesis
        paren_count = 0
        end = start
        for i, char in enumerate(prompt[start:]):
            if char == '(':
                paren_count += 1
            elif char == ')':
                paren_count -= 1
                if paren_count == 0:
                    end = start + i + 1
                    break
        else:
            # Unclosed parenthesis
            return True, None, "unclosed parenthesis"

        # Extract parameters
        sig_text = prompt[start:end]
        params_str = sig_text[sig_text.find('(')+1:-1]
        param_count = _count_parameters(params_str)
        if param_count is None:
            return True, None, "unparseable signature"

        if expected_param_count is not None and param_count != expected_param_count:
            return True, param_count, "parameter count mismatch"

        return True, param_count, None

    # Pattern 2: function named function_name(
    func_named_pattern = rf"\bfunction\s+named\s+{re.escape(function_name)}\s*\("
    func_named_match = re.search(func_named_pattern, prompt, re.IGNORECASE)
    if func_named_match:
        start = func_named_match.end() - 1  # Position of '('
        paren_count = 0
        end = start
        for i, char in enumerate(prompt[start:]):
            if char == '(':
                paren_count += 1
            elif char == ')':
                paren_count -= 1
                if paren_count == 0:
                    end = start + i + 1
                    break
        else:
            return True, None, "unclosed parenthesis"

        sig_text = prompt[start:end]
        params_str = sig_text[sig_text.find('(')+1:-1]
        param_count = _count_parameters(params_str)
        if param_count is None:
            return True, None, "unparseable signature"

        if expected_param_count is not None and param_count != expected_param_count:
            return True, param_count, "parameter count mismatch"

        return True, param_count, None

    return False, None, None


def _count_parameters(params_str: str) -> int | None:
    """Count parameters in a signature string.

    Returns:
        Number of parameters if parseable, None if unparseable
    """
    if not params_str.strip():
        return 0
    # State machine for parsing
    depth = 0  # Bracket/paren depth
    in_string = False
    string_char = None  # Current quote character (' or ")
    escape_count = 0  # Count consecutive backslashes
    current_param = []
    params = []
    trailing_comma = False  # True if last processed char was a comma separator

    for char in params_str:
        # Count consecutive backslashes for escape handling
        if char == '\\':
            escape_count += 1
            current_param.append(char)
            continue

        # Handle string delimiters
        if char in ('"', "'"):
            if not in_string:
                # Starting a string
                in_string = True
                string_char = char
            elif char == string_char:
                # Potentially ending the string - check if escaped
                if escape_count % 2 == 1:
                    # Escaped quote - stay in string
                    pass
                else:
                    # Not escaped - end string
                    in_string = False
                    string_char = None
            # else: different quote character inside string, keep going
            current_param.append(char)
            escape_count = 0
            continue

        # Track bracket/paren depth
        if char in '([':
            depth += 1
            if depth > 0:  # Any nesting means unparseable
                return None
            current_param.append(char)
            trailing_comma = False
        elif char in ')]':
            depth -= 1
            if depth < 0:  # Unbalanced
                return None
            current_param.append(char)
            trailing_comma = False
        elif char == ',' and depth == 0 and not in_string:
            # Parameter separator at depth 0, not inside string
            param = ''.join(current_param).strip()
            if not param:
                return None  # Reject empty parameter segments
            params.append(param)
            current_param = []
            trailing_comma = True  # Remember comma may be trailing
        else:
            # Only reset trailing_comma if char is not whitespace;
            # this preserves the trailing-comma flag when whitespace
            # follows a trailing comma (e.g. "a, " or "a,  ")
            if not char.isspace():
                trailing_comma = False
            current_param.append(char)

    # Handle last parameter
    param = ''.join(current_param).strip()
    if param:
        params.append(param)
    elif trailing_comma:
        # Trailing comma with no parameter after it (or only whitespace)
        return None

    # Check for unclosed strings or brackets
    if in_string or depth != 0:
        return None

    # Validate each parameter name
    for param in params:
        # Extract parameter name (before : or =)
        match = re.match(r'([a-zA-Z_][a-zA-Z0-9_]*)', param)
        if not match:
            return None
        param_name = match.group(1)
        # Check if it's a keyword
        if keyword.iskeyword(param_name):
            return None

    return len(params)


def _infer_signature(function_name: str, cases: list[dict[str, Any]]) -> tuple[str, str | None] | None:
    """Infer function signature from ALL test cases.

    Args:
        function_name: Name of the function
        cases: List of test cases with 'args' field

    Returns:
        Tuple of (signature_string, None) if successful
        Tuple of (None, error_message) if cases are inconsistent
        None if unparseable (malformed cases structure)
    """
    if not cases:
        return f"{function_name}()", None

    # Check ALL test cases for consistent argument count
    arg_counts = set()
    for case in cases:
        if not isinstance(case, dict) or "args" not in case:
            return None
        args = case["args"]
        if not isinstance(args, list):
            return None
        arg_counts.add(len(args))

    if len(arg_counts) > 1:
        return None, "inconsistent argument counts"

    arg_count = arg_counts.pop() if arg_counts else 0

    if arg_count == 0:
        return f"{function_name}()", None

    # Generate neutral parameter names
    param_names = _generate_neutral_param_names(arg_count)
    params = ", ".join(param_names)

    return f"{function_name}({params})", None


def _generate_neutral_param_names(count: int) -> list[str]:
    """Generate neutral parameter names (a, b, c, ..., z, a1, a2, ...).

    Args:
        count: Number of parameters

    Returns:
        List of neutral parameter name strings
    """
    if count <= 26:
        return [chr(ord('a') + i) for i in range(count)]
    else:
        # Beyond 26: a, b, ..., z, a1, a2, ...
        names = [chr(ord('a') + i) for i in range(26)]
        for i in range(count - 26):
            names.append(f"a{i+1}")
        return names


def extract_function_name_from_prompt(prompt: str) -> str | None:
    """Try to extract function name from prompt text.

    Looks for patterns like:
    - "function named func_name"
    - "def func_name("
    - "func_name(args)"

    Args:
        prompt: Prompt text

    Returns:
        Function name if found, None otherwise
    """
    # Pattern: "function named func_name"
    match = re.search(r'function\s+named\s+([a-z_][a-z0-9_]*)', prompt, re.IGNORECASE)
    if match:
        return match.group(1)

    # Pattern: "def func_name("
    match = re.search(r'def\s+([a-z_][a-z0-9_]*)\s*\(', prompt, re.IGNORECASE)
    if match:
        return match.group(1)

    return None