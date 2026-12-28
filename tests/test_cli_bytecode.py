"""Unit tests for binary .pbc serialization, disassembly, and CLI/REPL."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

from prattvm import (
    BytecodeFormatError,
    VirtualMachine,
    compile_source,
    deserialize_code,
    disassemble,
    serialize_code,
)
from prattvm.cli import main as cli_main


class BytecodeCodecAndCLITests(unittest.TestCase):
    def test_binary_roundtrip_and_disassembly(self) -> None:
        src = """
        fn greet(name) {
            let big = 123456789012345678901234567890;
            print("hello", name, big, -3.25, true, false, null);
            return name + "!";
        }
        greet("world");
        """
        compiled = compile_source(src)
        blob = serialize_code(compiled.code)
        restored = deserialize_code(blob)

        self.assertEqual(disassemble(compiled.code), disassemble(restored))
        out = io.StringIO()
        result = VirtualMachine(stdout=out).execute(restored)
        self.assertEqual(result, "world!")
        self.assertIn("123456789012345678901234567890", out.getvalue())

    def test_corrupted_bytecode_raises_format_error(self) -> None:
        blob = serialize_code(compile_source("1 + 2;").code)
        bad_payloads = [
            b"BAD!",
            b"PVM1\x00\x99" + blob[6:],
            blob[:-3],
            blob + b"\x00",
        ]
        for payload in bad_payloads:
            with self.assertRaises(BytecodeFormatError):
                deserialize_code(payload)

    def test_cli_eval_compile_run_disasm(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        rc = cli_main(["eval", "2 + 3 * 4", "--ast", "--stats", "--disasm", "--trace"], stdout=out, stderr=err)
        self.assertEqual(rc, 0)
        self.assertEqual(err.getvalue(), "")
        self.assertIn("14", out.getvalue())
        self.assertIn("execution trace", out.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_path = tmp_dir / "prog.pratt"
            pbc_path = tmp_dir / "prog.pbc"
            src_path.write_text("fn sq(n) { return n * n; } sq(9);", encoding="utf-8")

            c_out = io.StringIO()
            self.assertEqual(
                cli_main(["compile", str(src_path), "-o", str(pbc_path), "--stats"], stdout=c_out, stderr=err),
                0,
            )
            self.assertTrue(pbc_path.exists())

            r_out = io.StringIO()
            self.assertEqual(cli_main(["run", str(pbc_path)], stdout=r_out, stderr=err), 0)
            self.assertEqual(r_out.getvalue().strip(), "81")

            d_out = io.StringIO()
            self.assertEqual(cli_main(["disasm", str(pbc_path)], stdout=d_out, stderr=err), 0)
            self.assertIn("== sq (arity=1, locals=1) ==", d_out.getvalue())

            a_out = io.StringIO()
            self.assertEqual(cli_main(["disasm", str(src_path), "--ast"], stdout=a_out, stderr=err), 0)
            self.assertIn("Fn sq(n)", a_out.getvalue())

            bad_out = io.StringIO()
            bad_err = io.StringIO()
            self.assertEqual(cli_main(["run", str(tmp_dir / "missing.pratt")], stdout=bad_out, stderr=bad_err), 2)

    def test_cli_repl_and_error_handling(self) -> None:
        stdin = io.StringIO(
            "\n".join(
                [
                    ":help",
                    "let x = 21;",
                    "x * 2",
                    ":vars",
                    ":disasm",
                    ":opt",
                    "1 / 0",
                    ":reset",
                    ":vars",
                    ":quit",
                ]
            )
            + "\n"
        )
        out = io.StringIO()
        err = io.StringIO()
        rc = cli_main(["repl"], stdin=stdin, stdout=out, stderr=err)
        self.assertEqual(rc, 0)
        self.assertIn("42", out.getvalue())
        self.assertIn("1 user symbol(s): x", out.getvalue())
        self.assertIn("0 user symbol(s): (none)", out.getvalue())
        self.assertIn("Division by zero", err.getvalue())

        err2 = io.StringIO()
        rc2 = cli_main(["eval", "unknown_sym"], stdout=io.StringIO(), stderr=err2)
        self.assertEqual(rc2, 1)
        self.assertIn("Undefined variable", err2.getvalue())


if __name__ == "__main__":
    unittest.main()
