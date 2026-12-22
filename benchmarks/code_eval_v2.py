"""Improved restricted, time-limited subprocess evaluation for generated Python code.

Changes from code_eval.py:
1. Improved code extraction: handles Python fenced blocks, unlabeled blocks, and plain responses
2. Improved AST validation: accepts valid function definitions with top-level example/demo code
3. Granular error categories: distinguishes syntax, missing function, wrong name, unsupported syntax, etc.
4. Clean execution: extracts only permitted function definitions for safe execution
5. More detailed diagnostic messages preserved in error strings
6. Test spec validation before execution
7. Subprocess protocol hardening: enforce exit code 0, validate JSON structure, classify infrastructure errors

Error taxonomy:
- syntax_error: Invalid Python syntax (parse failure)
- missing_function: No function definitions found
- function_name_mismatch: Expected function name not present
- unsupported_syntax: Disallowed AST nodes (imports, decorators, dunder names, etc.)
- execution_error: Runtime errors during test execution
- timeout: Execution exceeded time limit
- wrong_answer: Tests executed but failed
- infrastructure_error: Evaluation framework issues

Security note: subprocess timeout and restricted built-ins provide limited defense-in-depth
but are NOT a complete security sandbox. Do not treat arbitrary model-generated Python as
fully isolated. The subprocess can still consume CPU, memory, and has access to the Python
interpreter's capabilities within the restricted built-in namespace.

Subprocess protocol:
The child process must:
1. Exit with code 0 (success)
2. Output exactly one line of JSON to stdout:
   - Success: {"passed": [true, false, true, ...]}
   - Model error: {"error": "ExceptionType: message"}

Protocol violations (infrastructure_error):
- Non-zero exit code (even if stdout contains valid JSON)
- Empty stdout
- Non-JSON output
- Missing required keys ("passed" or "error")
- Malformed structure (wrong types, wrong array length)
"""

from __future__ import annotations

import ast
import json
import keyword
import re
import subprocess
import sys
from typing import Any

from benchmarks.evaluation_result import EvaluationResult

MAX_SOURCE_LENGTH = 50_000
MAX_AST_NODES = 5_000
SAFE_BUILTIN_NAMES = {
    "abs", "all", "any", "bool", "enumerate", "float", "int", "len", "max",
    "min", "range", "round", "sorted", "str", "sum", "zip", "list", "dict",
    "set", "tuple",
}

# Permitted AST node types for function definitions
_ALLOWED_NODE_TYPES = {
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign,
    ast.AugAssign, ast.If, ast.For, ast.While, ast.Break, ast.Continue, ast.Expr,
    ast.Pass, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Call, ast.Name,
    ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.Subscript, ast.Slice, ast.IfExp, ast.ListComp, ast.DictComp, ast.SetComp,
    ast.comprehension, ast.And, ast.Or, ast.Not, ast.Invert, ast.Add, ast.Sub,
    ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.Eq, ast.NotEq, ast.Lt,
    ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.USub, ast.UAdd, ast.Attribute,
    ast.Is, ast.IsNot, ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift,
}

_SAFE_STRING_METHODS = {"lower", "casefold", "upper", "strip", "lstrip", "rstrip", "split", "join", "replace", "count", "find", "startswith", "endswith"}
_SAFE_LIST_METHODS = {"append", "extend", "pop", "remove", "reverse", "sort", "copy", "count", "index"}

_CHILD_SCRIPT = r'''
import json
import sys

safe_builtins = {
    "abs": abs, "all": all, "any": any, "bool": bool, "enumerate": enumerate,
    "float": float, "int": int, "len": len, "max": max, "min": min,
    "range": range, "round": round, "sorted": sorted, "str": str,
    "sum": sum, "zip": zip, "list": list, "dict": dict, "set": set, "tuple": tuple,
}
payload = json.load(sys.stdin)
namespace = {"__builtins__": safe_builtins}
try:
    exec(compile(payload["source"], "<benchmark-answer>", "exec"), namespace)
    function = namespace.get(payload["function_name"])
    if not callable(function):
        raise ValueError("expected function was not defined")
    passed = [function(*case["args"]) == case["expected"] for case in payload["cases"]]
    print(json.dumps({"passed": passed}))
except BaseException as exc:
    print(json.dumps({"error": type(exc).__name__ + ": " + str(exc)}))
'''


def _validate_test_spec(test_spec: dict[str, Any]) -> EvaluationResult | None:
    """Validate test specification structure.

    Returns:
        None if valid
        EvaluationResult with infrastructure_error if invalid
    """
    # Check basic structure
    if not isinstance(test_spec, dict):
        return EvaluationResult.failure(
            "infrastructure_error",
            "infrastructure_error: test_spec must be a dictionary"
        )

    # Validate function_name
    if "function_name" not in test_spec:
        return EvaluationResult.failure(
            "infrastructure_error",
            "infrastructure_error: test_spec missing required field 'function_name'"
        )

    function_name = test_spec["function_name"]
    if not isinstance(function_name, str):
        return EvaluationResult.failure(
            "infrastructure_error",
            f"infrastructure_error: function_name must be a string, got {type(function_name).__name__}"
        )

    if not function_name.isidentifier():
        return EvaluationResult.failure(
            "infrastructure_error",
            f"infrastructure_error: function_name '{function_name}' is not a valid Python identifier"
        )

    if keyword.iskeyword(function_name):
        return EvaluationResult.failure(
            "infrastructure_error",
            f"infrastructure_error: function_name '{function_name}' is a Python keyword"
        )

    # Validate cases
    if "cases" not in test_spec:
        return EvaluationResult.failure(
            "infrastructure_error",
            "infrastructure_error: test_spec missing required field 'cases'"
        )

    cases = test_spec["cases"]
    if not isinstance(cases, list):
        return EvaluationResult.failure(
            "infrastructure_error",
            f"infrastructure_error: test_spec 'cases' must be a list, got {type(cases).__name__}"
        )

    if not cases:
        return EvaluationResult.failure(
            "infrastructure_error",
            "infrastructure_error: test_spec 'cases' must be a non-empty list"
        )

    # Validate each case and check argument count consistency
    arg_counts = set()
    for i, case in enumerate(cases):
        if not isinstance(case, dict):
            return EvaluationResult.failure(
                "infrastructure_error",
                f"infrastructure_error: test case {i} must be a dictionary"
            )

        if "args" not in case:
            return EvaluationResult.failure(
                "infrastructure_error",
                f"infrastructure_error: test case {i} missing required field 'args'"
            )

        if "expected" not in case:
            return EvaluationResult.failure(
                "infrastructure_error",
                f"infrastructure_error: test case {i} missing required field 'expected'"
            )

        args = case["args"]
        if not isinstance(args, list):
            return EvaluationResult.failure(
                "infrastructure_error",
                f"infrastructure_error: test case {i} 'args' must be a list"
            )

        arg_counts.add(len(args))

        # Check JSON serializability
        try:
            json.dumps(args)
        except (TypeError, ValueError) as exc:
            return EvaluationResult.failure(
                "infrastructure_error",
                f"infrastructure_error: test case {i} 'args' is not JSON-serializable: {exc}"
            )

        try:
            json.dumps(case["expected"])
        except (TypeError, ValueError) as exc:
            return EvaluationResult.failure(
                "infrastructure_error",
                f"infrastructure_error: test case {i} 'expected' is not JSON-serializable: {exc}"
            )

    # Check for inconsistent argument counts
    if len(arg_counts) > 1:
        return EvaluationResult.failure(
            "infrastructure_error",
            f"infrastructure_error: test cases have inconsistent argument counts: {sorted(arg_counts)}"
        )

    return None


def extract_python_source(response: str) -> str:
    """Extract Python source from model response.

    Preference order:
    1. Python-labeled fenced code block (```python or ```py)
    2. Unlabeled fenced code block (```)
    3. Plain response (if no fenced blocks found)
    """
    # Try Python-labeled blocks first
    python_blocks = re.findall(
        r"```(?:python|py)\s*\n(.*?)```",
        response,
        flags=re.IGNORECASE | re.DOTALL
    )
    if python_blocks:
        return python_blocks[0].strip()

    # Try any fenced blocks
    any_blocks = re.findall(
        r"```(?:[a-z]*)\s*\n(.*?)```",
        response,
        flags=re.IGNORECASE | re.DOTALL
    )
    if any_blocks:
        return any_blocks[0].strip()

    # Fall back to treating entire response as code
    return response.strip()


def evaluate_python_response(
    response: str,
    test_spec: dict[str, Any],
    timeout_seconds: float = 2.0,
) -> EvaluationResult:
    """Run allowlisted source in a child interpreter; return structured result."""
    # Validate test_spec FIRST
    validation_error = _validate_test_spec(test_spec)
    if validation_error is not None:
        return validation_error

    source = extract_python_source(response)
    validated_source, error_message = _validate_and_extract_source(source, test_spec["function_name"])
    if error_message:
        # Parse the error message to create EvaluationResult
        if error_message.startswith("syntax_error:"):
            return EvaluationResult.failure("syntax_error", error_message)
        elif error_message.startswith("missing_function:"):
            return EvaluationResult.failure("missing_function", error_message)
        elif error_message.startswith("function_name_mismatch:"):
            return EvaluationResult.failure("function_name_mismatch", error_message)
        elif error_message.startswith("unsupported_syntax:"):
            return EvaluationResult.failure("unsupported_syntax", error_message)
        else:
            return EvaluationResult.failure("infrastructure_error", error_message)

    payload = {
        "source": validated_source,
        "function_name": test_spec["function_name"],
        "cases": test_spec["cases"],
    }

    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _CHILD_SCRIPT],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return EvaluationResult.failure(
            "timeout",
            f"timeout: Execution exceeded {timeout_seconds:g} second timeout"
        )
    except OSError as exc:
        return EvaluationResult.failure(
            "infrastructure_error",
            f"infrastructure_error: Could not start evaluation subprocess: {exc}"
        )

    # ENFORCE: Non-zero exit code is always infrastructure_error
    if completed.returncode != 0:
        stderr_info = completed.stderr.strip() or "(no stderr)"
        stdout_info = completed.stdout.strip()[:200] if completed.stdout.strip() else "(no stdout)"
        return EvaluationResult.failure(
            "infrastructure_error",
            f"infrastructure_error: Subprocess exited with code {completed.returncode}. "
            f"Stdout: {stdout_info}. Stderr: {stderr_info}"
        )

    # Check for empty output
    if not completed.stdout.strip():
        stderr_info = completed.stderr.strip() or "(no stderr)"
        return EvaluationResult.failure(
            "infrastructure_error",
            f"infrastructure_error: Subprocess produced no output despite exit code 0. Stderr: {stderr_info}"
        )

    # Parse JSON response
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        stdout_snippet = completed.stdout[:200]
        return EvaluationResult.failure(
            "infrastructure_error",
            f"infrastructure_error: Subprocess output is not valid JSON: {exc}. Output: {stdout_snippet}"
        )

    # Check protocol structure
    if not isinstance(result, dict):
        return EvaluationResult.failure(
            "infrastructure_error",
            f"infrastructure_error: Subprocess output is not a JSON object: {type(result).__name__}"
        )

    # Handle model execution error
    if "error" in result:
        if not isinstance(result["error"], str):
            return EvaluationResult.failure(
                "infrastructure_error",
                f"infrastructure_error: Subprocess error field is not a string: {type(result['error']).__name__}"
            )
        return EvaluationResult.failure("execution_error", f"execution_error: {result['error']}")

    # Handle test results
    if "passed" not in result:
        return EvaluationResult.failure(
            "infrastructure_error",
            "infrastructure_error: Subprocess output missing required 'passed' field"
        )

    passed = result["passed"]
    if not isinstance(passed, list):
        return EvaluationResult.failure(
            "infrastructure_error",
            f"infrastructure_error: Subprocess 'passed' field is not a list: {type(passed).__name__}"
        )

    if len(passed) != len(test_spec["cases"]):
        return EvaluationResult.failure(
            "infrastructure_error",
            f"infrastructure_error: Subprocess returned {len(passed)} results but expected {len(test_spec['cases'])}"
        )

    # Validate all elements are boolean
    for i, p in enumerate(passed):
        if not isinstance(p, bool):
            return EvaluationResult.failure(
                "infrastructure_error",
                f"infrastructure_error: Test result {i} is not a boolean: {type(p).__name__}"
            )

    if all(passed):
        return EvaluationResult.success()
    else:
        failed_count = sum(1 for p in passed if not p)
        return EvaluationResult.failure(
            "wrong_answer",
            f"wrong_answer: {failed_count} of {len(passed)} test case(s) failed"
        )


def _validate_and_extract_source(source: str, expected_function_name: str) -> tuple[str, str | None]:
    """Validate source and extract only permitted function definitions for execution.

    Returns:
        (cleaned_source, None) if validation passes
        (empty_string, error_message) if validation fails
    """
    if not source:
        return "", "missing_function: No Python source was returned"

    if len(source) > MAX_SOURCE_LENGTH:
        return "", f"unsupported_syntax: Python source exceeds {MAX_SOURCE_LENGTH} characters"

    # Parse the source
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return "", f"syntax_error: {exc.msg} at line {exc.lineno}"

    if len(list(ast.walk(tree))) > MAX_AST_NODES:
        return "", f"unsupported_syntax: Python source exceeds {MAX_AST_NODES} AST nodes"

    if not tree.body:
        return "", "missing_function: Response contains no Python statements"

    # Separate function definitions from other top-level nodes
    function_defs = []
    non_function_nodes = []

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            function_defs.append(node)
        else:
            # Track disallowed top-level nodes for error reporting
            non_function_nodes.append(type(node).__name__)

    if not function_defs:
        # No functions found - check if there are imports or other disallowed top-level statements
        if non_function_nodes:
            return "", f"unsupported_syntax: Found disallowed top-level statements: {', '.join(set(non_function_nodes))}. Only function definitions are allowed."
        return "", "missing_function: No function definitions found in response"

    function_names = {func.name for func in function_defs}

    # Check if the expected function exists
    if expected_function_name not in function_names:
        available = ", ".join(sorted(function_names))
        return "", f"function_name_mismatch: Expected function '{expected_function_name}' not found (available: {available})"

    # Validate each function definition's AST
    for func_def in function_defs:
        error = _validate_function_def(func_def, function_names)
        if error:
            return "", error

    # Build clean execution source with only function definitions
    # Top-level example calls and imports are discarded
    clean_module = ast.Module(body=function_defs, type_ignores=[])
    try:
        clean_source = ast.unparse(clean_module)
    except Exception as exc:
        return "", f"infrastructure_error: Failed to reconstruct source: {exc}"

    return clean_source, None


def _validate_function_def(func_def: ast.FunctionDef, all_function_names: set[str]) -> str | None:
    """Validate a function definition's AST for security and compatibility.

    Returns None if valid, error message string if invalid.
    """
    # Check function-level restrictions
    if func_def.decorator_list:
        return f"unsupported_syntax: Function decorators are not allowed (function: {func_def.name})"

    if func_def.args.defaults or func_def.args.kw_defaults:
        return f"unsupported_syntax: Function default arguments are not allowed (function: {func_def.name})"

    if func_def.args.vararg or func_def.args.kwarg or func_def.args.kwonlyargs:
        return f"unsupported_syntax: Variadic arguments (*args, **kwargs) are not allowed (function: {func_def.name})"

    if func_def.returns is not None:
        return f"unsupported_syntax: Function type annotations are not allowed (function: {func_def.name})"

    # Validate all nodes in the function body
    for node in ast.walk(func_def):
        if type(node) not in _ALLOWED_NODE_TYPES:
            return f"unsupported_syntax: Disallowed AST node {type(node).__name__} in function {func_def.name}"

        # Check for dunder names
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return f"unsupported_syntax: Names beginning with '__' are not allowed (in function: {func_def.name})"

        # Check attribute access
        if isinstance(node, ast.Attribute):
            if node.attr not in _SAFE_STRING_METHODS | _SAFE_LIST_METHODS:
                return f"unsupported_syntax: Attribute access '{node.attr}' is not in the approved list (function: {func_def.name})"

        # Check for large integer literals
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value.bit_length() > 128:
            return f"unsupported_syntax: Integer literals larger than 128 bits are not allowed (function: {func_def.name})"

        # Validate function calls
        if isinstance(node, ast.Call):
            # Check for keyword arguments
            if node.keywords:
                return f"unsupported_syntax: Keyword arguments in function calls are not allowed (function: {func_def.name})"

            # Check if it's a safe call
            safe_name_call = (
                isinstance(node.func, ast.Name)
                and node.func.id in SAFE_BUILTIN_NAMES | all_function_names
            )
            safe_method_call = (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in _SAFE_STRING_METHODS | _SAFE_LIST_METHODS
            )

            if not (safe_name_call or safe_method_call):
                if isinstance(node.func, ast.Name):
                    return f"unsupported_syntax: Function call to '{node.func.id}' is not in the approved list (function: {func_def.name})"
                else:
                    return f"unsupported_syntax: Only calls to approved built-ins, solution functions, or safe methods are allowed (function: {func_def.name})"

    return None