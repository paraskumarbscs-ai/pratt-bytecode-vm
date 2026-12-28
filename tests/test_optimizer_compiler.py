"""Unit tests for the AST optimizer and bytecode compiler checks."""

from __future__ import annotations

import io
import unittest

from prattvm import CompileError, compile_source, run_source
from prattvm.ast_nodes import BinaryExpr, BlockStmt, ExprStmt, LiteralExpr
from prattvm.lexer import Lexer
from prattvm.optimizer import optimize_program
from prattvm.parser import Parser


class OptimizerAndCompilerTests(unittest.TestCase):
    def test_constant_folding_and_dead_branch_pruning(self) -> None:
        src = """
        let x = 2 + 3 * 4 ** 2;
        let msg = "pratt" + "-" + "vm";
        let b = (true == 1) or false;
        if (false) {
            x = 999;
        } else {
            x = x + 1;
        }
        while (false) {
            x = 0;
        }
        x;
        """
        prog = Parser(Lexer(src).tokenize()).parse_program()
        opt, stats = optimize_program(prog)
        self.assertGreaterEqual(stats.constants_folded, 4)
        self.assertEqual(stats.branches_eliminated, 2)
        self.assertEqual(stats.short_circuits_simplified, 1)

        # Verify first statement folded directly to 50 and dead while became empty block
        let_stmt = opt.statements[0]
        self.assertIsInstance(let_stmt.value, LiteralExpr)  # type: ignore[union-attr]
        self.assertEqual(let_stmt.value.value, 50)  # type: ignore[union-attr]
        msg_stmt = opt.statements[1]
        self.assertIsInstance(msg_stmt.value, LiteralExpr)  # type: ignore[union-attr]
        self.assertEqual(msg_stmt.value.value, "pratt-vm")  # type: ignore[union-attr]
        self.assertEqual(opt.statements[4], BlockStmt((), 10, 9))

    def test_unsafe_folds_preserved_for_runtime(self) -> None:
        for expr_src in ("1 / 0", "1 // 0", "1 % 0", "2 ** 5000"):
            prog = Parser(Lexer(expr_src).tokenize()).parse_program()
            opt, stats = optimize_program(prog)
            self.assertEqual(stats.constants_folded, 0)
            stmt = opt.statements[0]
            assert isinstance(stmt, ExprStmt)
            self.assertIsInstance(stmt.expr, BinaryExpr)

    def test_short_circuit_folding_preserves_semantics(self) -> None:
        src = """
        let hit = false;
        fn ping() { hit = true; return 42; }
        let a = false and ping();
        let b = 7 or ping();
        let c = true and 99;
        a == false and b == 7 and c == 99 and !hit;
        """
        self.assertTrue(run_source(src, optimize=True))
        self.assertTrue(run_source(src, optimize=False))

    def test_optimized_vs_unoptimized_equivalence(self) -> None:
        program = """
        fn sum_even(limit) {
            let i = 0;
            let acc = 0;
            while (i <= limit) {
                i = i + 1;
                if (i % 2 != 0) { continue; }
                if (i > 10) { break; }
                acc = acc + i;
            }
            return acc;
        }
        let bonus = 2 ** 3 ** 2 - 500;
        if (true and (3 < 5)) {
            print("sum", sum_even(15));
        } else {
            print("dead");
        }
        sum_even(15) + bonus;
        """
        out_opt = io.StringIO()
        out_raw = io.StringIO()
        res_opt = run_source(program, optimize=True, stdout=out_opt)
        res_raw = run_source(program, optimize=False, stdout=out_raw)
        self.assertEqual(res_opt, 42)
        self.assertEqual(res_opt, res_raw)
        self.assertEqual(out_opt.getvalue(), out_raw.getvalue())

    def test_compile_errors(self) -> None:
        invalid_sources = [
            "break;",
            "continue;",
            "return 1;",
            "{ let a = 1; let a = 2; }",
            "fn outer(x) { fn inner() { return x; } return inner(); }",
            "{ fn f(n) { if (n == 0) { return 0; } return f(n - 1); } f(1); }",
        ]
        for src in invalid_sources:
            with self.subTest(source=src):
                with self.assertRaises(CompileError):
                    compile_source(src)


if __name__ == "__main__":
    unittest.main()
