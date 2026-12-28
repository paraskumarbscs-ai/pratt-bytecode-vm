"""Structured exception hierarchy with source location metadata."""

from __future__ import annotations


class PrattVMError(Exception):
    """Base exception for all compiler and virtual machine errors."""

    def __init__(self, message: str, line: int | None = None, col: int | None = None) -> None:
        self.message = message
        self.line = line
        self.col = col
        if line is not None and col is not None:
            formatted = f"[line {line}, col {col}] {message}"
        elif line is not None:
            formatted = f"[line {line}] {message}"
        else:
            formatted = message
        super().__init__(formatted)


class LexerError(PrattVMError):
    """Raised on invalid characters or malformed literals during tokenization."""


class ParseError(PrattVMError):
    """Raised when token streams violate language grammar."""


class CompileError(PrattVMError):
    """Raised during semantic validation or bytecode emission."""


class VMRuntimeError(PrattVMError):
    """Raised during bytecode execution (type errors, division by zero, limits)."""


class BytecodeFormatError(PrattVMError):
    """Raised when reading malformed or incompatible .pbc binary files."""
