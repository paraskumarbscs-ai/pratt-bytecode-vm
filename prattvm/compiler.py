"""Bytecode compiler transforming AST Program nodes into CodeObject chunks."""

from __future__ import annotations

from dataclasses import dataclass, field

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
from .bytecode import CodeObject, ConstantValue, Instruction, OpCode
from .errors import CompileError

_BINARY_OPCODES: dict[str, OpCode] = {
    "+": OpCode.ADD,
    "-": OpCode.SUB,
    "*": OpCode.MUL,
    "/": OpCode.DIV,
    "//": OpCode.FLOORDIV,
    "%": OpCode.MOD,
    "**": OpCode.POW,
    "==": OpCode.EQ,
    "!=": OpCode.NE,
    "<": OpCode.LT,
    "<=": OpCode.LE,
    ">": OpCode.GT,
    ">=": OpCode.GE,
}


@dataclass
class _LoopContext:
    start_ip: int
    break_jumps: list[int] = field(default_factory=list)
    continue_jumps: list[int] = field(default_factory=list)


@dataclass
class _ChunkBuilder:
    name: str
    arity: int
    is_function: bool
    constants: list[ConstantValue] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    instructions: list[Instruction] = field(default_factory=list)
    scopes: list[dict[str, int]] = field(default_factory=lambda: [{}])
    local_names: list[str] = field(default_factory=list)
    loops: list[_LoopContext] = field(default_factory=list)

    def add_constant(self, value: ConstantValue) -> int:
        # Deduplicate constants while preserving bool vs int identity.
        for idx, existing in enumerate(self.constants):
            if type(existing) is type(value) and existing == value:
                return idx
        self.constants.append(value)
        return len(self.constants) - 1

    def add_name(self, name: str) -> int:
        for idx, existing in enumerate(self.names):
            if existing == name:
                return idx
        self.names.append(name)
        return len(self.names) - 1

    def emit(self, op: OpCode, arg: int = 0, line: int = 0, col: int = 0) -> int:
        self.instructions.append(Instruction(op, arg, line, col))
        return len(self.instructions) - 1

    def patch_jump(self, ins_idx: int, target_ip: int | None = None) -> None:
        dest = len(self.instructions) if target_ip is None else target_ip
        ins = self.instructions[ins_idx]
        self.instructions[ins_idx] = Instruction(ins.op, dest, ins.line, ins.col)

    def current_ip(self) -> int:
        return len(self.instructions)

    def push_scope(self) -> None:
        self.scopes.append({})

    def pop_scope(self) -> None:
        self.scopes.pop()

    def declare_local(self, name: str, line: int, col: int) -> int:
        current = self.scopes[-1]
        if name in current:
            raise CompileError(f"Variable '{name}' already declared in this scope", line, col)
        slot = len(self.local_names)
        self.local_names.append(name)
        current[name] = slot
        return slot

    def resolve_local(self, name: str) -> int | None:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def build(self) -> CodeObject:
        return CodeObject(
            name=self.name,
            arity=self.arity,
            num_locals=len(self.local_names),
            local_names=tuple(self.local_names),
            constants=tuple(self.constants),
            names=tuple(self.names),
            instructions=tuple(self.instructions),
        )


class Compiler:
    """Compiles a parsed (and optionally optimized) AST Program into a CodeObject."""

    def __init__(self) -> None:
        self._frames: list[_ChunkBuilder] = []

    def compile(self, program: Program) -> CodeObject:
        """Compile a top-level Program into an executable CodeObject."""
        module = _ChunkBuilder(name="<module>", arity=0, is_function=False)
        self._frames = [module]

        stmts = program.statements
        returned_expr = False
        for idx, stmt in enumerate(stmts):
            is_last = idx == len(stmts) - 1
            if is_last and isinstance(stmt, ExprStmt):
                self._compile_expr(stmt.expr)
                returned_expr = True
            else:
                self._compile_stmt(stmt)

        if not returned_expr:
            none_idx = module.add_constant(None)
            module.emit(OpCode.LOAD_CONST, none_idx, 0, 0)
        module.emit(OpCode.HALT, 0, 0, 0)
        return module.build()

    @property
    def _cur(self) -> _ChunkBuilder:
        return self._frames[-1]

    def _is_global_declaration_scope(self) -> bool:
        return not self._cur.is_function and len(self._cur.scopes) == 1

    def _in_enclosing_function_scope(self, name: str) -> bool:
        for frame in self._frames[:-1]:
            if frame.is_function and frame.resolve_local(name) is not None:
                return True
            if not frame.is_function and any(name in s for s in frame.scopes[1:]):
                return True
        return False

    def _compile_stmt(self, stmt: Stmt) -> None:
        if isinstance(stmt, ExprStmt):
            self._compile_expr(stmt.expr)
            self._cur.emit(OpCode.POP, 0, stmt.line, stmt.col)
            return

        if isinstance(stmt, LetStmt):
            self._compile_expr(stmt.value)
            if self._is_global_declaration_scope():
                idx = self._cur.add_name(stmt.name)
                self._cur.emit(OpCode.DEFINE_GLOBAL, idx, stmt.line, stmt.col)
            else:
                slot = self._cur.declare_local(stmt.name, stmt.line, stmt.col)
                self._cur.emit(OpCode.STORE_LOCAL, slot, stmt.line, stmt.col)
            return

        if isinstance(stmt, BlockStmt):
            self._cur.push_scope()
            for inner in stmt.statements:
                self._compile_stmt(inner)
            self._cur.pop_scope()
            return

        if isinstance(stmt, IfStmt):
            self._compile_expr(stmt.condition)
            else_jump = self._cur.emit(OpCode.JUMP_IF_FALSE, 0, stmt.line, stmt.col)
            self._compile_stmt(stmt.then_branch)
            if stmt.else_branch is not None:
                end_jump = self._cur.emit(OpCode.JUMP, 0, stmt.line, stmt.col)
                self._cur.patch_jump(else_jump)
                self._compile_stmt(stmt.else_branch)
                self._cur.patch_jump(end_jump)
            else:
                self._cur.patch_jump(else_jump)
            return

        if isinstance(stmt, WhileStmt):
            loop_start = self._cur.current_ip()
            loop_ctx = _LoopContext(start_ip=loop_start)
            self._cur.loops.append(loop_ctx)

            self._compile_expr(stmt.condition)
            exit_jump = self._cur.emit(OpCode.JUMP_IF_FALSE, 0, stmt.line, stmt.col)
            self._compile_stmt(stmt.body)
            self._cur.emit(OpCode.JUMP, loop_start, stmt.line, stmt.col)
            self._cur.patch_jump(exit_jump)

            for brk in loop_ctx.break_jumps:
                self._cur.patch_jump(brk)
            for cont in loop_ctx.continue_jumps:
                self._cur.patch_jump(cont, loop_start)
            self._cur.loops.pop()
            return

        if isinstance(stmt, BreakStmt):
            if not self._cur.loops:
                raise CompileError("'break' used outside of a loop", stmt.line, stmt.col)
            jmp = self._cur.emit(OpCode.JUMP, 0, stmt.line, stmt.col)
            self._cur.loops[-1].break_jumps.append(jmp)
            return

        if isinstance(stmt, ContinueStmt):
            if not self._cur.loops:
                raise CompileError("'continue' used outside of a loop", stmt.line, stmt.col)
            jmp = self._cur.emit(OpCode.JUMP, 0, stmt.line, stmt.col)
            self._cur.loops[-1].continue_jumps.append(jmp)
            return

        if isinstance(stmt, ReturnStmt):
            if not self._cur.is_function:
                raise CompileError("'return' used outside of a function", stmt.line, stmt.col)
            if stmt.value is not None:
                self._compile_expr(stmt.value)
            else:
                none_idx = self._cur.add_constant(None)
                self._cur.emit(OpCode.LOAD_CONST, none_idx, stmt.line, stmt.col)
            self._cur.emit(OpCode.RETURN, 0, stmt.line, stmt.col)
            return

        if isinstance(stmt, FnStmt):
            if self._is_global_declaration_scope():
                fn_code = self._compile_function(stmt)
                const_idx = self._cur.add_constant(fn_code)
                self._cur.emit(OpCode.LOAD_CONST, const_idx, stmt.line, stmt.col)
                name_idx = self._cur.add_name(stmt.name)
                self._cur.emit(OpCode.DEFINE_GLOBAL, name_idx, stmt.line, stmt.col)
            else:
                slot = self._cur.declare_local(stmt.name, stmt.line, stmt.col)
                fn_code = self._compile_function(stmt)
                const_idx = self._cur.add_constant(fn_code)
                self._cur.emit(OpCode.LOAD_CONST, const_idx, stmt.line, stmt.col)
                self._cur.emit(OpCode.STORE_LOCAL, slot, stmt.line, stmt.col)
            return

        raise TypeError(f"Unsupported statement node: {type(stmt).__name__}")

    def _compile_function(self, stmt: FnStmt) -> CodeObject:
        builder = _ChunkBuilder(name=stmt.name, arity=len(stmt.params), is_function=True)
        for param in stmt.params:
            builder.declare_local(param, stmt.line, stmt.col)

        self._frames.append(builder)
        try:
            for inner in stmt.body.statements:
                self._compile_stmt(inner)
            none_idx = builder.add_constant(None)
            builder.emit(OpCode.LOAD_CONST, none_idx, stmt.line, stmt.col)
            builder.emit(OpCode.RETURN, 0, stmt.line, stmt.col)
            return builder.build()
        finally:
            self._frames.pop()

    def _compile_expr(self, expr: Expr) -> None:
        if isinstance(expr, LiteralExpr):
            idx = self._cur.add_constant(expr.value)
            self._cur.emit(OpCode.LOAD_CONST, idx, expr.line, expr.col)
            return

        if isinstance(expr, VarExpr):
            slot = self._cur.resolve_local(expr.name)
            if slot is not None:
                self._cur.emit(OpCode.LOAD_LOCAL, slot, expr.line, expr.col)
                return
            if self._in_enclosing_function_scope(expr.name):
                raise CompileError(
                    f"Cannot capture enclosing local '{expr.name}'; pass it as a parameter",
                    expr.line,
                    expr.col,
                )
            name_idx = self._cur.add_name(expr.name)
            self._cur.emit(OpCode.LOAD_GLOBAL, name_idx, expr.line, expr.col)
            return

        if isinstance(expr, AssignExpr):
            self._compile_expr(expr.value)
            self._cur.emit(OpCode.DUP, 0, expr.line, expr.col)
            slot = self._cur.resolve_local(expr.name)
            if slot is not None:
                self._cur.emit(OpCode.STORE_LOCAL, slot, expr.line, expr.col)
                return
            if self._in_enclosing_function_scope(expr.name):
                raise CompileError(
                    f"Cannot capture enclosing local '{expr.name}'; pass it as a parameter",
                    expr.line,
                    expr.col,
                )
            name_idx = self._cur.add_name(expr.name)
            self._cur.emit(OpCode.STORE_GLOBAL, name_idx, expr.line, expr.col)
            return

        if isinstance(expr, UnaryExpr):
            self._compile_expr(expr.operand)
            op = OpCode.NEG if expr.op == "-" else OpCode.NOT
            self._cur.emit(op, 0, expr.line, expr.col)
            return

        if isinstance(expr, BinaryExpr):
            self._compile_expr(expr.left)
            self._compile_expr(expr.right)
            self._cur.emit(_BINARY_OPCODES[expr.op], 0, expr.line, expr.col)
            return

        if isinstance(expr, LogicalExpr):
            self._compile_expr(expr.left)
            jump_op = OpCode.JUMP_IF_FALSE_OR_POP if expr.op == "and" else OpCode.JUMP_IF_TRUE_OR_POP
            end_jump = self._cur.emit(jump_op, 0, expr.line, expr.col)
            self._compile_expr(expr.right)
            self._cur.patch_jump(end_jump)
            return

        if isinstance(expr, CallExpr):
            self._compile_expr(expr.callee)
            for arg in expr.args:
                self._compile_expr(arg)
            self._cur.emit(OpCode.CALL, len(expr.args), expr.line, expr.col)
            return

        raise TypeError(f"Unsupported expression node: {type(expr).__name__}")
