"""Pure-Python Pratt parser, AST optimizer, bytecode compiler, and stack VM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TextIO

from .bytecode import CodeObject, deserialize_code, disassemble, serialize_code
from .compiler import Compiler
from .errors import (
    BytecodeFormatError,
    CompileError,
    LexerError,
    ParseError,
    PrattVMError,
    VMRuntimeError,
)
from .lexer import Lexer
from .optimizer import OptimizationStats, optimize_program
from .parser import Parser
from .vm import VirtualMachine

__version__ = "0.1.0"

__all__ = [
    "BytecodeFormatError",
    "CodeObject",
    "CompilationResult",
    "CompileError",
    "LexerError",
    "OptimizationStats",
    "ParseError",
    "PrattVMError",
    "VMRuntimeError",
    "VirtualMachine",
    "__version__",
    "compile_source",
    "deserialize_code",
    "disassemble",
    "run_source",
    "serialize_code",
]


@dataclass(frozen=True, slots=True)
class CompilationResult:
    """Compiled bytecode alongside optimization statistics."""

    code: CodeObject
    stats: OptimizationStats


def compile_source(source: str, *, optimize: bool = True) -> CompilationResult:
    """Lex, parse, optionally optimize, and compile source text to bytecode."""
    tokens = Lexer(source).tokenize()
    program = Parser(tokens).parse_program()
    if optimize:
        program, stats = optimize_program(program)
    else:
        stats = OptimizationStats()
    code = Compiler().compile(program)
    return CompilationResult(code=code, stats=stats)


def run_source(
    source: str,
    *,
    optimize: bool = True,
    stdout: TextIO | None = None,
    max_steps: int = 1_000_000,
    max_call_depth: int = 256,
    trace: bool = False,
) -> Any:
    """Compile and execute source text in a fresh VirtualMachine."""
    compiled = compile_source(source, optimize=optimize)
    vm = VirtualMachine(
        stdout=stdout,
        max_steps=max_steps,
        max_call_depth=max_call_depth,
        trace=trace,
    )
    return vm.execute(compiled.code)
