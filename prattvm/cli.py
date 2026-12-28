"""Command-line interface and interactive REPL for pratt-bytecode-vm."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence, TextIO

from . import compile_source
from .ast_nodes import format_ast
from .bytecode import MAGIC, CodeObject, deserialize_code, disassemble, serialize_code
from .errors import PrattVMError
from .lexer import Lexer
from .ops import format_value
from .optimizer import optimize_program
from .parser import Parser
from .vm import VirtualMachine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prattvm",
        description="Pratt parser, AST optimizer, binary bytecode compiler, and stack VM.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Compile and evaluate an inline source snippet")
    p_eval.add_argument("source", help="Source code string to evaluate")
    _add_exec_flags(p_eval)
    p_eval.add_argument("--ast", action="store_true", help="Print AST before execution")

    p_run = sub.add_parser("run", help="Execute a source file or compiled .pbc bytecode file")
    p_run.add_argument("path", type=Path, help="Path to source or .pbc file")
    _add_exec_flags(p_run)

    p_comp = sub.add_parser("compile", help="Compile source file into binary .pbc bytecode")
    p_comp.add_argument("path", type=Path, help="Input source file")
    p_comp.add_argument("-o", "--output", type=Path, required=True, help="Output .pbc file")
    p_comp.add_argument("--no-opt", action="store_true", help="Disable AST optimization pass")
    p_comp.add_argument("--stats", action="store_true", help="Print optimizer statistics")

    p_dis = sub.add_parser("disasm", help="Disassemble source or .pbc bytecode")
    p_dis.add_argument("path", type=Path, help="Input source or .pbc file")
    p_dis.add_argument("--no-opt", action="store_true", help="Disable AST optimization pass")
    p_dis.add_argument("--ast", action="store_true", help="Print AST instead of bytecode")

    p_repl = sub.add_parser("repl", help="Start interactive REPL session")
    p_repl.add_argument("--no-opt", action="store_true", help="Disable AST optimization pass")
    p_repl.add_argument("--disasm", action="store_true", help="Print bytecode on each turn")

    return parser


def _add_exec_flags(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument("--no-opt", action="store_true", help="Disable AST optimization pass")
    cmd.add_argument("--disasm", action="store_true", help="Print disassembled bytecode")
    cmd.add_argument("--trace", action="store_true", help="Print instruction execution trace")
    cmd.add_argument("--stats", action="store_true", help="Print optimizer statistics")
    cmd.add_argument("--max-steps", type=int, default=1_000_000, help="VM step limit")


def _load_code_from_path(path: Path, *, optimize: bool) -> tuple[CodeObject, str | None]:
    raw_bytes = path.read_bytes()
    if path.suffix == ".pbc" or raw_bytes.startswith(MAGIC):
        return deserialize_code(raw_bytes), None
    source = raw_bytes.decode("utf-8")
    compiled = compile_source(source, optimize=optimize)
    stats_msg = (
        f"opt: folded={compiled.stats.constants_folded} "
        f"branches={compiled.stats.branches_eliminated} "
        f"short_circuits={compiled.stats.short_circuits_simplified}"
    )
    return compiled.code, stats_msg


def run_repl(
    *,
    optimize: bool = True,
    show_disasm: bool = False,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Run an interactive REPL retaining VM globals across evaluations."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr
    vm = VirtualMachine(stdout=out_stream)

    out_stream.write("prattvm REPL (:help for commands, :quit to exit)\n")
    while True:
        out_stream.write("pratt> ")
        out_stream.flush()
        line = in_stream.readline()
        if not line:
            out_stream.write("\n")
            break
        text = line.strip()
        if not text:
            continue
        if text in (":quit", ":exit"):
            break
        if text == ":help":
            out_stream.write("Commands: :disasm, :opt, :vars, :reset, :quit\n")
            continue
        if text == ":disasm":
            show_disasm = not show_disasm
            out_stream.write(f"disasm = {show_disasm}\n")
            continue
        if text == ":opt":
            optimize = not optimize
            out_stream.write(f"optimize = {optimize}\n")
            continue
        if text == ":vars":
            user_vars = {k: v for k, v in vm.globals.items() if k not in _BUILTIN_NAMES}
            out_stream.write(f"{len(user_vars)} user symbol(s): {', '.join(sorted(user_vars)) or '(none)'}\n")
            continue
        if text == ":reset":
            vm.reset_globals()
            out_stream.write("Environment reset.\n")
            continue

        try:
            compiled = compile_source(text, optimize=optimize)
            if show_disasm:
                out_stream.write(disassemble(compiled.code) + "\n")
            result = vm.execute(compiled.code)
            if result is not None:
                out_stream.write(format_value(result) + "\n")
        except PrattVMError as exc:
            err_stream.write(f"Error: {exc}\n")
    return 0


_BUILTIN_NAMES = frozenset(VirtualMachine().globals.keys())


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    stdin: TextIO | None = None,
) -> int:
    """CLI entry point returning process exit code."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "eval":
            optimize = not args.no_opt
            if args.ast:
                prog = Parser(Lexer(args.source).tokenize()).parse_program()
                if optimize:
                    prog, _ = optimize_program(prog)
                out.write(format_ast(prog) + "\n")
            compiled = compile_source(args.source, optimize=optimize)
            if args.stats:
                out.write(
                    f"opt: folded={compiled.stats.constants_folded} "
                    f"branches={compiled.stats.branches_eliminated} "
                    f"short_circuits={compiled.stats.short_circuits_simplified}\n"
                )
            if args.disasm:
                out.write(disassemble(compiled.code) + "\n")
            vm = VirtualMachine(stdout=out, max_steps=args.max_steps, trace=args.trace)
            result = vm.execute(compiled.code)
            if args.trace:
                _write_trace(vm, out)
            if result is not None:
                out.write(format_value(result) + "\n")
            return 0

        if args.command == "run":
            if not args.path.exists():
                err.write(f"File not found: {args.path}\n")
                return 2
            code, stats_msg = _load_code_from_path(args.path, optimize=not args.no_opt)
            if args.stats and stats_msg:
                out.write(stats_msg + "\n")
            if args.disasm:
                out.write(disassemble(code) + "\n")
            vm = VirtualMachine(stdout=out, max_steps=args.max_steps, trace=args.trace)
            result = vm.execute(code)
            if args.trace:
                _write_trace(vm, out)
            if result is not None:
                out.write(format_value(result) + "\n")
            return 0

        if args.command == "compile":
            if not args.path.exists():
                err.write(f"File not found: {args.path}\n")
                return 2
            source = args.path.read_text(encoding="utf-8")
            compiled = compile_source(source, optimize=not args.no_opt)
            payload = serialize_code(compiled.code)
            args.output.write_bytes(payload)
            if args.stats:
                out.write(
                    f"opt: folded={compiled.stats.constants_folded} "
                    f"branches={compiled.stats.branches_eliminated} "
                    f"short_circuits={compiled.stats.short_circuits_simplified}\n"
                )
            out.write(f"Wrote {len(payload)} bytes to {args.output}\n")
            return 0

        if args.command == "disasm":
            if not args.path.exists():
                err.write(f"File not found: {args.path}\n")
                return 2
            if args.ast:
                raw_bytes = args.path.read_bytes()
                if args.path.suffix == ".pbc" or raw_bytes.startswith(MAGIC):
                    err.write("Cannot show AST for binary .pbc file\n")
                    return 2
                prog = Parser(Lexer(raw_bytes.decode("utf-8")).tokenize()).parse_program()
                if not args.no_opt:
                    prog, _ = optimize_program(prog)
                out.write(format_ast(prog) + "\n")
                return 0
            code, _ = _load_code_from_path(args.path, optimize=not args.no_opt)
            out.write(disassemble(code) + "\n")
            return 0

        if args.command == "repl":
            return run_repl(
                optimize=not args.no_opt,
                show_disasm=args.disasm,
                stdin=stdin,
                stdout=out,
                stderr=err,
            )

    except PrattVMError as exc:
        err.write(f"Error: {exc}\n")
        return 1

    return 0


def _write_trace(vm: VirtualMachine, out: TextIO) -> None:
    out.write("-- execution trace --\n")
    for entry in vm.trace_log:
        out.write(
            f"[{entry.step:04d}] {entry.function}@{entry.ip:04d} "
            f"{entry.op.name:<20s} arg={entry.arg:<4d} stack={list(entry.stack)}\n"
        )
