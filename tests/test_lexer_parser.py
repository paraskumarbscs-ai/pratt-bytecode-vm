"""Unit tests for lexical scanning and Pratt expression/statement parsing."""

from __future__ import annotations

import unittest

from prattvm import LexerError, ParseError
from prattvm.ast_nodes import (
    AssignExpr,
    BinaryExpr,
    CallExpr,
    IfStmt,
    LiteralExpr,
    UnaryExpr,
    VarExpr,
    format_ast,
)
from prattvm.lexer import Lexer
from prattvm.parser import Parser
from prattvm.tokens import TokenKind


class LexerTests(unittest.TestCase):
    def test_numbers_strings_comments_and_operators(self) -> None:
        source = """
        # single line comment
        let x = 1_000 + 2.5e2;
        /* multi-line
           comment */
        let s = "hi\\n\\t\\"ok\\"";
        let flag = !false && true || (x ** 2 // 3 != 0);
        """
        tokens = Lexer(source).tokenize()
        kinds = [t.kind for t in tokens]
        self.assertIn(TokenKind.INT, kinds)
        self.assertIn(TokenKind.FLOAT, kinds)
        self.assertIn(TokenKind.STRING, kinds)
        self.assertIn(TokenKind.STAR_STAR, kinds)
        self.assertIn(TokenKind.SLASH_SLASH, kinds)
        self.assertIn(TokenKind.AMP_AMP, kinds)
        self.assertIn(TokenKind.PIPE_PIPE, kinds)
        self.assertEqual(tokens[-1].kind, TokenKind.EOF)

        int_tok = next(t for t in tokens if t.kind == TokenKind.INT)
        float_tok = next(t for t in tokens if t.kind == TokenKind.FLOAT)
        str_tok = next(t for t in tokens if t.kind == TokenKind.STRING)
        self.assertEqual(int_tok.literal, 1000)
        self.assertEqual(float_tok.literal, 250.0)
        self.assertEqual(str_tok.literal, 'hi\n\t"ok"')

    def test_lexer_errors_include_coordinates(self) -> None:
        cases = [
            ('"unterminated', 1, 1),
            ("/* open", 1, 1),
            ("1.", 1, 1),
            ("1e+", 1, 1),
            ("123abc", 1, 1),
            ("123_", 1, 1),
            ("a & b", 1, 3),
            ("a | b", 1, 3),
            ('"bad\\q"', 1, None),
            ("@", 1, 1),
        ]
        for bad_src, expected_line, expected_col in cases:
            with self.subTest(source=bad_src):
                with self.assertRaises(LexerError) as ctx:
                    Lexer(bad_src).tokenize()
                self.assertEqual(ctx.exception.line, expected_line)
                if expected_col is not None:
                    self.assertEqual(ctx.exception.col, expected_col)


class ParserTests(unittest.TestCase):
    def _parse_expr(self, source: str):
        return Parser(Lexer(source).tokenize()).parse_expression()

    def test_pratt_precedence_and_right_associativity(self) -> None:
        # 2 + 3 * 4 ** 2 -> 2 + (3 * (4 ** 2))
        ast = self._parse_expr("2 + 3 * 4 ** 2")
        self.assertIsInstance(ast, BinaryExpr)
        assert isinstance(ast, BinaryExpr)
        self.assertEqual(ast.op, "+")
        self.assertIsInstance(ast.right, BinaryExpr)
        assert isinstance(ast.right, BinaryExpr)
        self.assertEqual(ast.right.op, "*")
        self.assertIsInstance(ast.right.right, BinaryExpr)
        assert isinstance(ast.right.right, BinaryExpr)
        self.assertEqual(ast.right.right.op, "**")

        # 2 ** 3 ** 2 -> 2 ** (3 ** 2)
        pow_ast = self._parse_expr("2 ** 3 ** 2")
        assert isinstance(pow_ast, BinaryExpr)
        self.assertEqual(pow_ast.left, LiteralExpr(2, 1, 1))
        self.assertIsInstance(pow_ast.right, BinaryExpr)

        # -2 ** 2 -> -(2 ** 2)
        neg_pow = self._parse_expr("-2 ** 2")
        self.assertIsInstance(neg_pow, UnaryExpr)
        assert isinstance(neg_pow, UnaryExpr)
        self.assertEqual(neg_pow.op, "-")
        self.assertIsInstance(neg_pow.operand, BinaryExpr)

    def test_chained_assignment_and_calls(self) -> None:
        assign_ast = self._parse_expr("a = b = 5")
        self.assertIsInstance(assign_ast, AssignExpr)
        assert isinstance(assign_ast, AssignExpr)
        self.assertEqual(assign_ast.name, "a")
        self.assertIsInstance(assign_ast.value, AssignExpr)

        call_ast = self._parse_expr("get_fn()(1, 2 + 3)")
        self.assertIsInstance(call_ast, CallExpr)
        assert isinstance(call_ast, CallExpr)
        self.assertIsInstance(call_ast.callee, CallExpr)
        self.assertEqual(len(call_ast.args), 2)

    def test_else_if_chain_and_format_ast(self) -> None:
        src = """
        fn clamp(x) {
            if (x < 0) { return 0; }
            else if (x > 10) { return 10; }
            else { return x; }
        }
        """
        prog = Parser(Lexer(src).tokenize()).parse_program()
        rendered = format_ast(prog)
        self.assertIn("Fn clamp(x)", rendered)
        self.assertIsInstance(prog.statements[0].body.statements[0], IfStmt)  # type: ignore[union-attr]

    def test_parse_errors(self) -> None:
        bad_programs = [
            "(a + b) = 1;",
            "fn dup(x, x) { return x; }",
            "let 123 = 1;",
            "let x = ;",
            "if (true) { let x = 1;",
            "let x = 1 let y = 2;",
        ]
        for bad in bad_programs:
            with self.subTest(source=bad):
                with self.assertRaises(ParseError):
                    Parser(Lexer(bad).tokenize()).parse_program()
                # Also verify VarExpr unused import is checked by simple assertion
        self.assertEqual(VarExpr("v", 1, 1).name, "v")


if __name__ == "__main__":
    unittest.main()
