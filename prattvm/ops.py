"""Shared value semantics and unary/binary operators for optimizer and VM."""

from __future__ import annotations

from typing import Any

from .errors import VMRuntimeError


def is_number(value: Any) -> bool:
    """Return True for int/float while strictly excluding bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_truthy(value: Any) -> bool:
    """Language truthiness: null, false, 0, 0.0, and '' are falsy."""
    if value is None or value is False:
        return False
    if is_number(value) and value == 0:
        return False
    if isinstance(value, str) and len(value) == 0:
        return False
    return True


def values_equal(left: Any, right: Any) -> bool:
    """Compare values for equality without conflating bool with int/float."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    return bool(left == right)


def format_value(value: Any) -> str:
    """Format a runtime value for CLI output and str()."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def eval_unary(op: str, operand: Any, line: int | None = None, col: int | None = None) -> Any:
    """Evaluate a unary operator ('-' or 'not')."""
    if op == "not":
        return not is_truthy(operand)
    if op == "-":
        if not is_number(operand):
            raise VMRuntimeError(f"Unary '-' requires a number, got {type_name(operand)}", line, col)
        return -operand
    raise VMRuntimeError(f"Unknown unary operator '{op}'", line, col)


def eval_binary(
    op: str,
    left: Any,
    right: Any,
    line: int | None = None,
    col: int | None = None,
) -> Any:
    """Evaluate a binary arithmetic, string, or comparison operator."""
    if op == "==":
        return values_equal(left, right)
    if op == "!=":
        return not values_equal(left, right)

    if op == "+" and isinstance(left, str) and isinstance(right, str):
        return left + right

    if op in ("<", "<=", ">", ">="):
        if (isinstance(left, str) and isinstance(right, str)) or (is_number(left) and is_number(right)):
            if op == "<":
                return left < right
            if op == "<=":
                return left <= right
            if op == ">":
                return left > right
            return left >= right
        raise VMRuntimeError(
            f"Operator '{op}' unsupported for {type_name(left)} and {type_name(right)}",
            line,
            col,
        )

    if not (is_number(left) and is_number(right)):
        raise VMRuntimeError(
            f"Operator '{op}' unsupported for {type_name(left)} and {type_name(right)}",
            line,
            col,
        )

    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    if op == "/":
        if right == 0:
            raise VMRuntimeError("Division by zero", line, col)
        return left / right
    if op == "//":
        if right == 0:
            raise VMRuntimeError("Floor division by zero", line, col)
        return left // right
    if op == "%":
        if right == 0:
            raise VMRuntimeError("Modulo by zero", line, col)
        return left % right
    if op == "**":
        try:
            result = left**right
        except ZeroDivisionError as exc:
            raise VMRuntimeError("Zero cannot be raised to a negative power", line, col) from exc
        except OverflowError as exc:
            raise VMRuntimeError("Numeric overflow in exponentiation", line, col) from exc
        if isinstance(result, complex):
            raise VMRuntimeError("Negative base cannot be raised to a fractional exponent", line, col)
        return result

    raise VMRuntimeError(f"Unknown binary operator '{op}'", line, col)


def type_name(value: Any) -> str:
    """Return the language-level type name of a runtime value."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    return type(value).__name__
