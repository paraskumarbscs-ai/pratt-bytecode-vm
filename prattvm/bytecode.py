"""Bytecode instruction set, CodeObject container, disassembler, and .pbc binary codec."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Union

from .errors import BytecodeFormatError

MAGIC = b"PVM1"
FORMAT_VERSION = 1


class OpCode(IntEnum):
    """Stack-VM bytecode opcodes."""

    LOAD_CONST = 1
    POP = 2
    DUP = 3
    LOAD_LOCAL = 4
    STORE_LOCAL = 5
    LOAD_GLOBAL = 6
    STORE_GLOBAL = 7
    DEFINE_GLOBAL = 8

    ADD = 10
    SUB = 11
    MUL = 12
    DIV = 13
    FLOORDIV = 14
    MOD = 15
    POW = 16
    NEG = 17
    NOT = 18

    EQ = 19
    NE = 20
    LT = 21
    LE = 22
    GT = 23
    GE = 24

    JUMP = 25
    JUMP_IF_FALSE = 26
    JUMP_IF_FALSE_OR_POP = 27
    JUMP_IF_TRUE_OR_POP = 28

    CALL = 29
    RETURN = 30
    HALT = 31


_JUMP_OPS = {
    OpCode.JUMP,
    OpCode.JUMP_IF_FALSE,
    OpCode.JUMP_IF_FALSE_OR_POP,
    OpCode.JUMP_IF_TRUE_OR_POP,
}


@dataclass(frozen=True, slots=True)
class Instruction:
    """Single bytecode operation with optional integer operand and source line."""

    op: OpCode
    arg: int
    line: int
    col: int


ConstantValue = Union[None, bool, int, float, str, "CodeObject"]


@dataclass(frozen=True, slots=True)
class CodeObject:
    """Compiled bytecode chunk for module top-level or a user-defined function."""

    name: str
    arity: int
    num_locals: int
    local_names: tuple[str, ...]
    constants: tuple[ConstantValue, ...]
    names: tuple[str, ...]
    instructions: tuple[Instruction, ...]


def disassemble(code: CodeObject) -> str:
    """Render a CodeObject and any nested function CodeObjects into readable text."""
    sections: list[str] = []
    _disassemble_recursive(code, sections)
    return "\n\n".join(sections)


def _disassemble_recursive(code: CodeObject, sections: list[str]) -> None:
    lines = [f"== {code.name} (arity={code.arity}, locals={code.num_locals}) =="]
    for idx, ins in enumerate(code.instructions):
        op_name = ins.op.name
        detail = _format_operand_detail(code, ins)
        arg_str = str(ins.arg) if _has_operand(ins.op) else ""
        lines.append(f"  {idx:04d}  L{ins.line:<4d} {op_name:<22s} {arg_str:<6s} {detail}".rstrip())
    sections.append("\n".join(lines))

    for const in code.constants:
        if isinstance(const, CodeObject):
            _disassemble_recursive(const, sections)


def _has_operand(op: OpCode) -> bool:
    return op in (
        OpCode.LOAD_CONST,
        OpCode.LOAD_LOCAL,
        OpCode.STORE_LOCAL,
        OpCode.LOAD_GLOBAL,
        OpCode.STORE_GLOBAL,
        OpCode.DEFINE_GLOBAL,
        OpCode.CALL,
    ) or op in _JUMP_OPS


def _format_operand_detail(code: CodeObject, ins: Instruction) -> str:
    op, arg = ins.op, ins.arg
    if op == OpCode.LOAD_CONST:
        val = code.constants[arg]
        if isinstance(val, CodeObject):
            return f"(<fn {val.name}/{val.arity}>)"
        return f"({val!r})"
    if op in (OpCode.LOAD_LOCAL, OpCode.STORE_LOCAL):
        name = code.local_names[arg] if arg < len(code.local_names) else f"slot_{arg}"
        return f"({name})"
    if op in (OpCode.LOAD_GLOBAL, OpCode.STORE_GLOBAL, OpCode.DEFINE_GLOBAL):
        return f"({code.names[arg]})"
    if op in _JUMP_OPS:
        return f"(-> {arg:04d})"
    if op == OpCode.CALL:
        return f"(argc={arg})"
    return ""


# Binary .pbc format tags
_TAG_NONE = 0
_TAG_FALSE = 1
_TAG_TRUE = 2
_TAG_INT = 3
_TAG_FLOAT = 4
_TAG_STR = 5
_TAG_CODE = 6


def serialize_code(code: CodeObject) -> bytes:
    """Serialize a compiled CodeObject tree into compact .pbc binary format."""
    buf = bytearray()
    buf.extend(MAGIC)
    buf.extend(struct.pack("!H", FORMAT_VERSION))
    _encode_code_object(code, buf)
    return bytes(buf)


def deserialize_code(data: bytes) -> CodeObject:
    """Deserialize a .pbc binary payload back into a CodeObject tree."""
    if len(data) < 6 or data[:4] != MAGIC:
        raise BytecodeFormatError("Invalid .pbc magic header")
    (version,) = struct.unpack("!H", data[4:6])
    if version != FORMAT_VERSION:
        raise BytecodeFormatError(f"Unsupported .pbc format version: {version}")
    reader = _BinaryReader(data, 6)
    code = reader.read_code_object()
    if reader.remaining() != 0:
        raise BytecodeFormatError(f"Unexpected trailing bytes ({reader.remaining()}) in .pbc file")
    return code


def _pack_str(text: str, buf: bytearray) -> None:
    encoded = text.encode("utf-8")
    buf.extend(struct.pack("!I", len(encoded)))
    buf.extend(encoded)


def _encode_code_object(code: CodeObject, buf: bytearray) -> None:
    _pack_str(code.name, buf)
    buf.extend(struct.pack("!II", code.arity, code.num_locals))
    buf.extend(struct.pack("!I", len(code.local_names)))
    for name in code.local_names:
        _pack_str(name, buf)

    buf.extend(struct.pack("!I", len(code.constants)))
    for const in code.constants:
        _encode_constant(const, buf)

    buf.extend(struct.pack("!I", len(code.names)))
    for name in code.names:
        _pack_str(name, buf)

    buf.extend(struct.pack("!I", len(code.instructions)))
    for ins in code.instructions:
        buf.extend(struct.pack("!Biii", int(ins.op), ins.arg, ins.line, ins.col))


def _encode_constant(value: ConstantValue, buf: bytearray) -> None:
    if value is None:
        buf.append(_TAG_NONE)
    elif value is False:
        buf.append(_TAG_FALSE)
    elif value is True:
        buf.append(_TAG_TRUE)
    elif isinstance(value, int):
        buf.append(_TAG_INT)
        bit_len = value.bit_length() + 1
        byte_len = max(1, (bit_len + 7) // 8)
        raw = value.to_bytes(byte_len, "big", signed=True)
        buf.extend(struct.pack("!I", len(raw)))
        buf.extend(raw)
    elif isinstance(value, float):
        buf.append(_TAG_FLOAT)
        buf.extend(struct.pack("!d", value))
    elif isinstance(value, str):
        buf.append(_TAG_STR)
        _pack_str(value, buf)
    elif isinstance(value, CodeObject):
        buf.append(_TAG_CODE)
        _encode_code_object(value, buf)
    else:
        raise BytecodeFormatError(f"Unsupported constant type in bytecode: {type(value).__name__}")


class _BinaryReader:
    def __init__(self, data: bytes, offset: int) -> None:
        self._data = data
        self._pos = offset

    def remaining(self) -> int:
        return len(self._data) - self._pos

    def read_bytes(self, n: int) -> bytes:
        if n < 0 or self._pos + n > len(self._data):
            raise BytecodeFormatError("Unexpected end of .pbc bytecode stream")
        chunk = self._data[self._pos : self._pos + n]
        self._pos += n
        return chunk

    def unpack(self, fmt: str) -> tuple[object, ...]:
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read_bytes(size))

    def read_str(self) -> str:
        (length,) = self.unpack("!I")
        assert isinstance(length, int)
        raw = self.read_bytes(length)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise BytecodeFormatError("Invalid UTF-8 string in .pbc file") from exc

    def read_code_object(self) -> CodeObject:
        name = self.read_str()
        arity, num_locals, local_count = self.unpack("!III")
        assert isinstance(arity, int) and isinstance(num_locals, int) and isinstance(local_count, int)
        local_names = tuple(self.read_str() for _ in range(local_count))

        (const_count,) = self.unpack("!I")
        assert isinstance(const_count, int)
        constants = tuple(self._read_constant() for _ in range(const_count))

        (name_count,) = self.unpack("!I")
        assert isinstance(name_count, int)
        names = tuple(self.read_str() for _ in range(name_count))

        (ins_count,) = self.unpack("!I")
        assert isinstance(ins_count, int)
        instructions: list[Instruction] = []
        for _ in range(ins_count):
            op_raw, arg, line, col = self.unpack("!Biii")
            assert isinstance(op_raw, int) and isinstance(arg, int) and isinstance(line, int) and isinstance(col, int)
            try:
                op = OpCode(op_raw)
            except ValueError as exc:
                raise BytecodeFormatError(f"Unknown opcode {op_raw} in .pbc file") from exc
            instructions.append(Instruction(op, arg, line, col))

        return CodeObject(
            name=name,
            arity=arity,
            num_locals=num_locals,
            local_names=local_names,
            constants=constants,
            names=names,
            instructions=tuple(instructions),
        )

    def _read_constant(self) -> ConstantValue:
        (tag,) = self.unpack("!B")
        if tag == _TAG_NONE:
            return None
        if tag == _TAG_FALSE:
            return False
        if tag == _TAG_TRUE:
            return True
        if tag == _TAG_INT:
            (byte_len,) = self.unpack("!I")
            assert isinstance(byte_len, int)
            return int.from_bytes(self.read_bytes(byte_len), "big", signed=True)
        if tag == _TAG_FLOAT:
            (val,) = self.unpack("!d")
            assert isinstance(val, float)
            return val
        if tag == _TAG_STR:
            return self.read_str()
        if tag == _TAG_CODE:
            return self.read_code_object()
        raise BytecodeFormatError(f"Unknown constant tag {tag} in .pbc file")
