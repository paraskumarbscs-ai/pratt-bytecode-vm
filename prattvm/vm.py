"""Stack-based Virtual Machine executing compiled CodeObject chunks."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Callable, TextIO

from .bytecode import CodeObject, Instruction, OpCode
from .errors import VMRuntimeError
from .ops import eval_binary, eval_unary, format_value, is_number, is_truthy, type_name

_OPCODE_TO_BINARY: dict[OpCode, str] = {
    OpCode.ADD: "+",
    OpCode.SUB: "-",
    OpCode.MUL: "*",
    OpCode.DIV: "/",
    OpCode.FLOORDIV: "//",
    OpCode.MOD: "%",
    OpCode.POW: "**",
    OpCode.EQ: "==",
    OpCode.NE: "!=",
    OpCode.LT: "<",
    OpCode.LE: "<=",
    OpCode.GT: ">",
    OpCode.GE: ">=",
}


@dataclass(frozen=True, slots=True)
class BuiltinFunction:
    """Native function callable from bytecode."""

    name: str
    fn: Callable[..., Any]


@dataclass(frozen=True, slots=True)
class UserFunction:
    """Runtime representation of a compiled user function."""

    code: CodeObject


@dataclass(slots=True)
class CallFrame:
    """Active execution frame on the VM call stack."""

    code: CodeObject
    ip: int
    locals: list[Any]
    stack_base: int


@dataclass(frozen=True, slots=True)
class TraceEntry:
    """Single instruction trace snapshot emitted when trace=True."""

    step: int
    function: str
    ip: int
    op: OpCode
    arg: int
    stack: tuple[str, ...]


class VirtualMachine:
    """Executes compiled CodeObject programs with configurable limits and trace logging."""

    def __init__(
        self,
        *,
        stdout: TextIO | None = None,
        max_steps: int = 1_000_000,
        max_call_depth: int = 256,
        trace: bool = False,
    ) -> None:
        self.stdout: TextIO = stdout if stdout is not None else sys.stdout
        self.max_steps = max_steps
        self.max_call_depth = max_call_depth
        self.trace = trace
        self.trace_log: list[TraceEntry] = []
        self.globals: dict[str, Any] = {}
        self.reset_globals()

    def reset_globals(self) -> None:
        """Reset global environment to the standard built-in functions."""
        self.globals = {
            "print": BuiltinFunction("print", self._builtin_print),
            "abs": BuiltinFunction("abs", self._builtin_abs),
            "min": BuiltinFunction("min", self._builtin_min),
            "max": BuiltinFunction("max", self._builtin_max),
            "len": BuiltinFunction("len", self._builtin_len),
            "str": BuiltinFunction("str", self._builtin_str),
            "int": BuiltinFunction("int", self._builtin_int),
            "float": BuiltinFunction("float", self._builtin_float),
            "type": BuiltinFunction("type", self._builtin_type),
            "assert": BuiltinFunction("assert", self._builtin_assert),
        }

    def execute(self, code: CodeObject) -> Any:
        """Execute a compiled CodeObject and return the resulting top-level value."""
        self.trace_log.clear()
        stack: list[Any] = []
        frames: list[CallFrame] = [
            CallFrame(code=code, ip=0, locals=[None] * code.num_locals, stack_base=0)
        ]
        steps = 0

        while frames:
            frame = frames[-1]
            if frame.ip >= len(frame.code.instructions):
                raise VMRuntimeError("Instruction pointer fell off end of bytecode chunk")

            ins = frame.code.instructions[frame.ip]
            if self.trace:
                self.trace_log.append(
                    TraceEntry(
                        step=steps,
                        function=frame.code.name,
                        ip=frame.ip,
                        op=ins.op,
                        arg=ins.arg,
                        stack=tuple(self._repr_value(v) for v in stack[-6:]),
                    )
                )

            steps += 1
            if steps > self.max_steps:
                raise VMRuntimeError(
                    f"Execution step limit ({self.max_steps}) exceeded",
                    ins.line,
                    ins.col,
                )

            frame.ip += 1
            op = ins.op

            if op == OpCode.LOAD_CONST:
                const = frame.code.constants[ins.arg]
                stack.append(UserFunction(const) if isinstance(const, CodeObject) else const)
            elif op == OpCode.POP:
                stack.pop()
            elif op == OpCode.DUP:
                stack.append(stack[-1])
            elif op == OpCode.LOAD_LOCAL:
                stack.append(frame.locals[ins.arg])
            elif op == OpCode.STORE_LOCAL:
                frame.locals[ins.arg] = stack.pop()
            elif op == OpCode.LOAD_GLOBAL:
                name = frame.code.names[ins.arg]
                if name not in self.globals:
                    raise VMRuntimeError(f"Undefined variable '{name}'", ins.line, ins.col)
                stack.append(self.globals[name])
            elif op == OpCode.DEFINE_GLOBAL:
                name = frame.code.names[ins.arg]
                self.globals[name] = stack.pop()
            elif op == OpCode.STORE_GLOBAL:
                name = frame.code.names[ins.arg]
                if name not in self.globals:
                    raise VMRuntimeError(f"Cannot assign undefined variable '{name}'", ins.line, ins.col)
                self.globals[name] = stack.pop()
            elif op == OpCode.NEG:
                stack.append(eval_unary("-", stack.pop(), ins.line, ins.col))
            elif op == OpCode.NOT:
                stack.append(eval_unary("not", stack.pop(), ins.line, ins.col))
            elif op in _OPCODE_TO_BINARY:
                right = stack.pop()
                left = stack.pop()
                stack.append(eval_binary(_OPCODE_TO_BINARY[op], left, right, ins.line, ins.col))
            elif op == OpCode.JUMP:
                frame.ip = ins.arg
            elif op == OpCode.JUMP_IF_FALSE:
                if not is_truthy(stack.pop()):
                    frame.ip = ins.arg
            elif op == OpCode.JUMP_IF_FALSE_OR_POP:
                if not is_truthy(stack[-1]):
                    frame.ip = ins.arg
                else:
                    stack.pop()
            elif op == OpCode.JUMP_IF_TRUE_OR_POP:
                if is_truthy(stack[-1]):
                    frame.ip = ins.arg
                else:
                    stack.pop()
            elif op == OpCode.CALL:
                self._handle_call(ins, stack, frames)
            elif op == OpCode.RETURN:
                ret_val = stack.pop()
                finished = frames.pop()
                del stack[finished.stack_base :]
                stack.append(ret_val)
            elif op == OpCode.HALT:
                return stack.pop() if stack else None
            else:
                raise VMRuntimeError(f"Unsupported opcode {op!r}", ins.line, ins.col)

        return stack[-1] if stack else None

    def _handle_call(self, ins: Instruction, stack: list[Any], frames: list[CallFrame]) -> None:
        argc = ins.arg
        args = [stack.pop() for _ in range(argc)]
        args.reverse()
        callee = stack.pop()

        if isinstance(callee, BuiltinFunction):
            try:
                stack.append(callee.fn(*args))
            except VMRuntimeError as exc:
                raise VMRuntimeError(exc.message, ins.line, ins.col) from exc
            return

        if isinstance(callee, UserFunction):
            fn_code = callee.code
            if argc != fn_code.arity:
                raise VMRuntimeError(
                    f"Function '{fn_code.name}' expects {fn_code.arity} argument(s), got {argc}",
                    ins.line,
                    ins.col,
                )
            if len(frames) >= self.max_call_depth:
                raise VMRuntimeError(
                    f"Maximum call stack depth ({self.max_call_depth}) exceeded",
                    ins.line,
                    ins.col,
                )
            local_slots: list[Any] = [None] * fn_code.num_locals
            local_slots[:argc] = args
            frames.append(
                CallFrame(code=fn_code, ip=0, locals=local_slots, stack_base=len(stack))
            )
            return

        raise VMRuntimeError(f"Object of type '{type_name(callee)}' is not callable", ins.line, ins.col)

    def _repr_value(self, value: Any) -> str:
        if isinstance(value, UserFunction):
            return f"<fn {value.code.name}>"
        if isinstance(value, BuiltinFunction):
            return f"<builtin {value.name}>"
        return repr(value)

    def _builtin_print(self, *args: Any) -> None:
        self.stdout.write(" ".join(format_value(a) for a in args) + "\n")
        return None

    def _builtin_abs(self, *args: Any) -> int | float:
        if len(args) != 1:
            raise VMRuntimeError(f"abs() expects 1 argument, got {len(args)}")
        val = args[0]
        if not is_number(val):
            raise VMRuntimeError(f"abs() requires a number, got {type_name(val)}")
        return abs(val)

    def _builtin_min(self, *args: Any) -> Any:
        return self._builtin_extremum("min", min, args)

    def _builtin_max(self, *args: Any) -> Any:
        return self._builtin_extremum("max", max, args)

    def _builtin_extremum(self, name: str, fn: Callable[..., Any], args: tuple[Any, ...]) -> Any:
        if not args:
            raise VMRuntimeError(f"{name}() requires at least 1 argument")
        first = args[0]
        if not (is_number(first) or isinstance(first, str)):
            raise VMRuntimeError(f"{name}() does not support {type_name(first)}")
        for item in args[1:]:
            if isinstance(first, str) != isinstance(item, str) or not (is_number(item) or isinstance(item, str)):
                raise VMRuntimeError(f"{name}() cannot compare {type_name(first)} and {type_name(item)}")
        return fn(args)

    def _builtin_len(self, *args: Any) -> int:
        if len(args) != 1:
            raise VMRuntimeError(f"len() expects 1 argument, got {len(args)}")
        if not isinstance(args[0], str):
            raise VMRuntimeError(f"len() requires a string, got {type_name(args[0])}")
        return len(args[0])

    def _builtin_str(self, *args: Any) -> str:
        if len(args) != 1:
            raise VMRuntimeError(f"str() expects 1 argument, got {len(args)}")
        return format_value(args[0])

    def _builtin_int(self, *args: Any) -> int:
        if len(args) != 1:
            raise VMRuntimeError(f"int() expects 1 argument, got {len(args)}")
        val = args[0]
        if isinstance(val, bool):
            return 1 if val else 0
        if isinstance(val, (int, float)):
            return int(val)
        if isinstance(val, str):
            try:
                return int(val.strip(), 10)
            except ValueError as exc:
                raise VMRuntimeError(f"Cannot convert {val!r} to int") from exc
        raise VMRuntimeError(f"Cannot convert {type_name(val)} to int")

    def _builtin_float(self, *args: Any) -> float:
        if len(args) != 1:
            raise VMRuntimeError(f"float() expects 1 argument, got {len(args)}")
        val = args[0]
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
        if isinstance(val, str):
            try:
                return float(val.strip())
            except ValueError as exc:
                raise VMRuntimeError(f"Cannot convert {val!r} to float") from exc
        raise VMRuntimeError(f"Cannot convert {type_name(val)} to float")

    def _builtin_type(self, *args: Any) -> str:
        if len(args) != 1:
            raise VMRuntimeError(f"type() expects 1 argument, got {len(args)}")
        val = args[0]
        if isinstance(val, UserFunction):
            return "fn"
        if isinstance(val, BuiltinFunction):
            return "builtin"
        return type_name(val)

    def _builtin_assert(self, *args: Any) -> None:
        if not 1 <= len(args) <= 2:
            raise VMRuntimeError(f"assert() expects 1 or 2 arguments, got {len(args)}")
        if not is_truthy(args[0]):
            msg = format_value(args[1]) if len(args) == 2 else "Assertion failed"
            raise VMRuntimeError(msg)
        return None
