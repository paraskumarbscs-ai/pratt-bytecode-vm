"""Immutable AST node definitions and pretty-printer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union


@dataclass(frozen=True, slots=True)
class LiteralExpr:
    value: int | float | str | bool | None
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class VarExpr:
    name: str
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class UnaryExpr:
    op: str
    operand: Expr
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class BinaryExpr:
    op: str
    left: Expr
    right: Expr
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class LogicalExpr:
    op: str  # "and" | "or"
    left: Expr
    right: Expr
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class AssignExpr:
    name: str
    value: Expr
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class CallExpr:
    callee: Expr
    args: tuple[Expr, ...]
    line: int
    col: int


Expr = Union[
    LiteralExpr,
    VarExpr,
    UnaryExpr,
    BinaryExpr,
    LogicalExpr,
    AssignExpr,
    CallExpr,
]


@dataclass(frozen=True, slots=True)
class ExprStmt:
    expr: Expr
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class LetStmt:
    name: str
    value: Expr
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class BlockStmt:
    statements: tuple[Stmt, ...]
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class IfStmt:
    condition: Expr
    then_branch: BlockStmt
    else_branch: BlockStmt | IfStmt | None
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class WhileStmt:
    condition: Expr
    body: BlockStmt
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class BreakStmt:
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class ContinueStmt:
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class ReturnStmt:
    value: Expr | None
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class FnStmt:
    name: str
    params: tuple[str, ...]
    body: BlockStmt
    line: int
    col: int


Stmt = Union[
    ExprStmt,
    LetStmt,
    BlockStmt,
    IfStmt,
    WhileStmt,
    BreakStmt,
    ContinueStmt,
    ReturnStmt,
    FnStmt,
]


@dataclass(frozen=True, slots=True)
class Program:
    statements: tuple[Stmt, ...]


def format_ast(node: Program | Stmt | Expr, indent: int = 0) -> str:
    """Render an AST node into a human-readable indented tree string."""
    pad = "  " * indent
    if isinstance(node, Program):
        lines = [f"{pad}Program"]
        for stmt in node.statements:
            lines.append(format_ast(stmt, indent + 1))
        return "\n".join(lines)
    if isinstance(node, LetStmt):
        return f"{pad}Let({node.name})\n{format_ast(node.value, indent + 1)}"
    if isinstance(node, ExprStmt):
        return f"{pad}ExprStmt\n{format_ast(node.expr, indent + 1)}"
    if isinstance(node, BlockStmt):
        lines = [f"{pad}Block"]
        for stmt in node.statements:
            lines.append(format_ast(stmt, indent + 1))
        return "\n".join(lines)
    if isinstance(node, IfStmt):
        lines = [f"{pad}If", format_ast(node.condition, indent + 1), format_ast(node.then_branch, indent + 1)]
        if node.else_branch is not None:
            lines.append(f"{pad}Else")
            lines.append(format_ast(node.else_branch, indent + 1))
        return "\n".join(lines)
    if isinstance(node, WhileStmt):
        return f"{pad}While\n{format_ast(node.condition, indent + 1)}\n{format_ast(node.body, indent + 1)}"
    if isinstance(node, BreakStmt):
        return f"{pad}Break"
    if isinstance(node, ContinueStmt):
        return f"{pad}Continue"
    if isinstance(node, ReturnStmt):
        if node.value is None:
            return f"{pad}Return(null)"
        return f"{pad}Return\n{format_ast(node.value, indent + 1)}"
    if isinstance(node, FnStmt):
        params = ", ".join(node.params)
        return f"{pad}Fn {node.name}({params})\n{format_ast(node.body, indent + 1)}"
    if isinstance(node, LiteralExpr):
        return f"{pad}Literal({node.value!r})"
    if isinstance(node, VarExpr):
        return f"{pad}Var({node.name})"
    if isinstance(node, UnaryExpr):
        return f"{pad}Unary({node.op})\n{format_ast(node.operand, indent + 1)}"
    if isinstance(node, BinaryExpr):
        return (
            f"{pad}Binary({node.op})\n"
            f"{format_ast(node.left, indent + 1)}\n"
            f"{format_ast(node.right, indent + 1)}"
        )
    if isinstance(node, LogicalExpr):
        return (
            f"{pad}Logical({node.op})\n"
            f"{format_ast(node.left, indent + 1)}\n"
            f"{format_ast(node.right, indent + 1)}"
        )
    if isinstance(node, AssignExpr):
        return f"{pad}Assign({node.name})\n{format_ast(node.value, indent + 1)}"
    if isinstance(node, CallExpr):
        lines = [f"{pad}Call", format_ast(node.callee, indent + 1)]
        for arg in node.args:
            lines.append(format_ast(arg, indent + 1))
        return "\n".join(lines)
    raise TypeError(f"Unsupported AST node: {type(node).__name__}")
