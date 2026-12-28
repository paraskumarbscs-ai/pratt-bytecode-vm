"""AST optimization passes: constant folding, short-circuiting, and dead-branch pruning."""

from __future__ import annotations

from dataclasses import dataclass

from .ast_nodes import (
    AssignExpr,
    BinaryExpr,
    BlockStmt,
    BreakStmt,
    CallExpr,
    ContinueStmt,
    Expr,
    ExprStmt,
    FnStmt,
    IfStmt,
    LetStmt,
    LiteralExpr,
    LogicalExpr,
    Program,
    ReturnStmt,
    Stmt,
    UnaryExpr,
    VarExpr,
    WhileStmt,
)
from .errors import VMRuntimeError
from .ops import eval_binary, eval_unary, is_number, is_truthy


@dataclass
class OptimizationStats:
    """Counts transformations applied during an optimizer pass."""

    constants_folded: int = 0
    branches_eliminated: int = 0
    short_circuits_simplified: int = 0

    @property
    def total(self) -> int:
        return self.constants_folded + self.branches_eliminated + self.short_circuits_simplified


def optimize_program(program: Program) -> tuple[Program, OptimizationStats]:
    """Run constant folding and dead-branch elimination over a parsed program."""
    stats = OptimizationStats()
    optimized = tuple(_optimize_stmt(stmt, stats) for stmt in program.statements)
    return Program(optimized), stats


def _optimize_stmt(stmt: Stmt, stats: OptimizationStats) -> Stmt:
    if isinstance(stmt, ExprStmt):
        return ExprStmt(_optimize_expr(stmt.expr, stats), stmt.line, stmt.col)
    if isinstance(stmt, LetStmt):
        return LetStmt(stmt.name, _optimize_expr(stmt.value, stats), stmt.line, stmt.col)
    if isinstance(stmt, BlockStmt):
        return BlockStmt(tuple(_optimize_stmt(s, stats) for s in stmt.statements), stmt.line, stmt.col)
    if isinstance(stmt, ReturnStmt):
        val = _optimize_expr(stmt.value, stats) if stmt.value is not None else None
        return ReturnStmt(val, stmt.line, stmt.col)
    if isinstance(stmt, FnStmt):
        body = _optimize_stmt(stmt.body, stats)
        assert isinstance(body, BlockStmt)
        return FnStmt(stmt.name, stmt.params, body, stmt.line, stmt.col)
    if isinstance(stmt, IfStmt):
        cond = _optimize_expr(stmt.condition, stats)
        then_b = _optimize_stmt(stmt.then_branch, stats)
        assert isinstance(then_b, BlockStmt)
        else_b = _optimize_stmt(stmt.else_branch, stats) if stmt.else_branch is not None else None
        if isinstance(cond, LiteralExpr):
            stats.branches_eliminated += 1
            if is_truthy(cond.value):
                return then_b
            if else_b is not None:
                return else_b
            return BlockStmt((), stmt.line, stmt.col)
        assert else_b is None or isinstance(else_b, (BlockStmt, IfStmt))
        return IfStmt(cond, then_b, else_b, stmt.line, stmt.col)
    if isinstance(stmt, WhileStmt):
        cond = _optimize_expr(stmt.condition, stats)
        body = _optimize_stmt(stmt.body, stats)
        assert isinstance(body, BlockStmt)
        if isinstance(cond, LiteralExpr) and not is_truthy(cond.value):
            stats.branches_eliminated += 1
            return BlockStmt((), stmt.line, stmt.col)
        return WhileStmt(cond, body, stmt.line, stmt.col)
    if isinstance(stmt, (BreakStmt, ContinueStmt)):
        return stmt
    raise TypeError(f"Unsupported statement node: {type(stmt).__name__}")


def _optimize_expr(expr: Expr, stats: OptimizationStats) -> Expr:
    if isinstance(expr, (LiteralExpr, VarExpr)):
        return expr
    if isinstance(expr, AssignExpr):
        return AssignExpr(expr.name, _optimize_expr(expr.value, stats), expr.line, expr.col)
    if isinstance(expr, CallExpr):
        callee = _optimize_expr(expr.callee, stats)
        args = tuple(_optimize_expr(a, stats) for a in expr.args)
        return CallExpr(callee, args, expr.line, expr.col)
    if isinstance(expr, UnaryExpr):
        operand = _optimize_expr(expr.operand, stats)
        if isinstance(operand, LiteralExpr):
            try:
                folded = eval_unary(expr.op, operand.value, expr.line, expr.col)
            except VMRuntimeError:
                return UnaryExpr(expr.op, operand, expr.line, expr.col)
            stats.constants_folded += 1
            return LiteralExpr(folded, expr.line, expr.col)
        return UnaryExpr(expr.op, operand, expr.line, expr.col)
    if isinstance(expr, LogicalExpr):
        left = _optimize_expr(expr.left, stats)
        if isinstance(left, LiteralExpr):
            stats.short_circuits_simplified += 1
            if expr.op == "and":
                return _optimize_expr(expr.right, stats) if is_truthy(left.value) else left
            return left if is_truthy(left.value) else _optimize_expr(expr.right, stats)
        right = _optimize_expr(expr.right, stats)
        return LogicalExpr(expr.op, left, right, expr.line, expr.col)
    if isinstance(expr, BinaryExpr):
        left = _optimize_expr(expr.left, stats)
        right = _optimize_expr(expr.right, stats)
        if isinstance(left, LiteralExpr) and isinstance(right, LiteralExpr):
            if expr.op == "**" and is_number(right.value) and abs(right.value) > 1000:
                return BinaryExpr(expr.op, left, right, expr.line, expr.col)
            try:
                folded = eval_binary(expr.op, left.value, right.value, expr.line, expr.col)
            except VMRuntimeError:
                return BinaryExpr(expr.op, left, right, expr.line, expr.col)
            stats.constants_folded += 1
            return LiteralExpr(folded, expr.line, expr.col)
        return BinaryExpr(expr.op, left, right, expr.line, expr.col)
    raise TypeError(f"Unsupported expression node: {type(expr).__name__}")
