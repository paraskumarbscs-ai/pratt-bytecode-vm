"""Pratt (top-down operator precedence) parser and statement recursive descent."""

from __future__ import annotations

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
from .errors import ParseError
from .tokens import Token, TokenKind

# Binding powers: (left_bp, right_bp). Right-associative operators use rbp < lbp.
_INFIX_BP: dict[TokenKind, tuple[int, int]] = {
    TokenKind.ASSIGN: (10, 9),
    TokenKind.OR: (20, 21),
    TokenKind.PIPE_PIPE: (20, 21),
    TokenKind.AND: (30, 31),
    TokenKind.AMP_AMP: (30, 31),
    TokenKind.EQ: (40, 41),
    TokenKind.NE: (40, 41),
    TokenKind.LT: (50, 51),
    TokenKind.LE: (50, 51),
    TokenKind.GT: (50, 51),
    TokenKind.GE: (50, 51),
    TokenKind.PLUS: (60, 61),
    TokenKind.MINUS: (60, 61),
    TokenKind.STAR: (70, 71),
    TokenKind.SLASH: (70, 71),
    TokenKind.SLASH_SLASH: (70, 71),
    TokenKind.PERCENT: (70, 71),
    TokenKind.STAR_STAR: (90, 89),
    TokenKind.LPAREN: (100, 0),
}

_PREFIX_RBP = 80

_LOGICAL_OPS: dict[TokenKind, str] = {
    TokenKind.AND: "and",
    TokenKind.AMP_AMP: "and",
    TokenKind.OR: "or",
    TokenKind.PIPE_PIPE: "or",
}


class Parser:
    """Parses a token stream into an AST :class:`Program` or standalone :class:`Expr`."""

    def __init__(self, tokens: list[Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def parse_program(self) -> Program:
        """Parse a sequence of top-level statements until EOF."""
        statements: list[Stmt] = []
        while not self._check(TokenKind.EOF):
            statements.append(self._parse_statement())
        return Program(tuple(statements))

    def parse_expression(self, min_bp: int = 0) -> Expr:
        """Parse an expression using Pratt top-down operator precedence."""
        left = self._parse_nud()
        while True:
            tok = self._peek()
            bp = _INFIX_BP.get(tok.kind)
            if bp is None or bp[0] < min_bp:
                break
            left = self._parse_led(left, bp[1])
        return left

    def _peek(self, offset: int = 0) -> Token:
        idx = self._pos + offset
        if idx >= len(self._tokens):
            return self._tokens[-1]
        return self._tokens[idx]

    def _advance(self) -> Token:
        tok = self._tokens[self._pos]
        if self._pos < len(self._tokens) - 1:
            self._pos += 1
        return tok

    def _check(self, kind: TokenKind) -> bool:
        return self._peek().kind == kind

    def _match(self, *kinds: TokenKind) -> Token | None:
        if self._peek().kind in kinds:
            return self._advance()
        return None

    def _expect(self, kind: TokenKind, message: str) -> Token:
        tok = self._peek()
        if tok.kind != kind:
            raise ParseError(message, tok.line, tok.col)
        return self._advance()

    def _consume_semicolon(self, *, allow_eof_or_rbrace: bool = True) -> None:
        if self._match(TokenKind.SEMICOLON) is not None:
            return
        tok = self._peek()
        if allow_eof_or_rbrace and tok.kind in (TokenKind.EOF, TokenKind.RBRACE):
            return
        raise ParseError(f"Expected ';' after statement, got {tok.lexeme or tok.kind.name}", tok.line, tok.col)

    def _parse_statement(self) -> Stmt:
        tok = self._peek()
        if tok.kind == TokenKind.LET:
            return self._parse_let_stmt()
        if tok.kind == TokenKind.FN:
            return self._parse_fn_stmt()
        if tok.kind == TokenKind.IF:
            return self._parse_if_stmt()
        if tok.kind == TokenKind.WHILE:
            return self._parse_while_stmt()
        if tok.kind == TokenKind.RETURN:
            return self._parse_return_stmt()
        if tok.kind == TokenKind.BREAK:
            self._advance()
            self._consume_semicolon()
            return BreakStmt(tok.line, tok.col)
        if tok.kind == TokenKind.CONTINUE:
            self._advance()
            self._consume_semicolon()
            return ContinueStmt(tok.line, tok.col)
        if tok.kind == TokenKind.LBRACE:
            return self._parse_block()

        expr = self.parse_expression()
        self._consume_semicolon()
        return ExprStmt(expr, tok.line, tok.col)

    def _parse_let_stmt(self) -> LetStmt:
        kw = self._advance()
        ident = self._expect(TokenKind.IDENT, "Expected variable name after 'let'")
        self._expect(TokenKind.ASSIGN, "Expected '=' in variable declaration")
        value = self.parse_expression()
        self._consume_semicolon()
        return LetStmt(ident.lexeme, value, kw.line, kw.col)

    def _parse_fn_stmt(self) -> FnStmt:
        kw = self._advance()
        ident = self._expect(TokenKind.IDENT, "Expected function name after 'fn'")
        self._expect(TokenKind.LPAREN, "Expected '(' after function name")
        params: list[str] = []
        seen: set[str] = set()
        if not self._check(TokenKind.RPAREN):
            while True:
                param = self._expect(TokenKind.IDENT, "Expected parameter name")
                if param.lexeme in seen:
                    raise ParseError(f"Duplicate parameter '{param.lexeme}'", param.line, param.col)
                seen.add(param.lexeme)
                params.append(param.lexeme)
                if self._match(TokenKind.COMMA) is None:
                    break
        self._expect(TokenKind.RPAREN, "Expected ')' after function parameters")
        body = self._parse_block()
        return FnStmt(ident.lexeme, tuple(params), body, kw.line, kw.col)

    def _parse_block(self) -> BlockStmt:
        lbrace = self._expect(TokenKind.LBRACE, "Expected '{' to start block")
        statements: list[Stmt] = []
        while not self._check(TokenKind.RBRACE) and not self._check(TokenKind.EOF):
            statements.append(self._parse_statement())
        self._expect(TokenKind.RBRACE, "Expected '}' after block")
        return BlockStmt(tuple(statements), lbrace.line, lbrace.col)

    def _parse_if_stmt(self) -> IfStmt:
        kw = self._advance()
        condition = self._parse_condition_expr()
        then_branch = self._parse_block()
        else_branch: BlockStmt | IfStmt | None = None
        if self._match(TokenKind.ELSE) is not None:
            if self._check(TokenKind.IF):
                else_branch = self._parse_if_stmt()
            else:
                else_branch = self._parse_block()
        return IfStmt(condition, then_branch, else_branch, kw.line, kw.col)

    def _parse_while_stmt(self) -> WhileStmt:
        kw = self._advance()
        condition = self._parse_condition_expr()
        body = self._parse_block()
        return WhileStmt(condition, body, kw.line, kw.col)

    def _parse_condition_expr(self) -> Expr:
        if self._match(TokenKind.LPAREN) is not None:
            expr = self.parse_expression()
            self._expect(TokenKind.RPAREN, "Expected ')' after condition")
            return expr
        return self.parse_expression()

    def _parse_return_stmt(self) -> ReturnStmt:
        kw = self._advance()
        if self._check(TokenKind.SEMICOLON) or self._check(TokenKind.RBRACE) or self._check(TokenKind.EOF):
            self._consume_semicolon()
            return ReturnStmt(None, kw.line, kw.col)
        value = self.parse_expression()
        self._consume_semicolon()
        return ReturnStmt(value, kw.line, kw.col)

    def _parse_nud(self) -> Expr:
        tok = self._advance()
        if tok.kind in (TokenKind.INT, TokenKind.FLOAT, TokenKind.STRING, TokenKind.TRUE, TokenKind.FALSE):
            return LiteralExpr(tok.literal, tok.line, tok.col)
        if tok.kind == TokenKind.NULL:
            return LiteralExpr(None, tok.line, tok.col)
        if tok.kind == TokenKind.IDENT:
            return VarExpr(tok.lexeme, tok.line, tok.col)
        if tok.kind in (TokenKind.MINUS, TokenKind.BANG, TokenKind.NOT):
            op = "not" if tok.kind in (TokenKind.BANG, TokenKind.NOT) else "-"
            operand = self.parse_expression(_PREFIX_RBP)
            return UnaryExpr(op, operand, tok.line, tok.col)
        if tok.kind == TokenKind.LPAREN:
            expr = self.parse_expression()
            self._expect(TokenKind.RPAREN, "Expected ')' after grouped expression")
            return expr
        raise ParseError(f"Expected expression, got {tok.lexeme or tok.kind.name}", tok.line, tok.col)

    def _parse_led(self, left: Expr, right_bp: int) -> Expr:
        tok = self._advance()
        if tok.kind == TokenKind.ASSIGN:
            if not isinstance(left, VarExpr):
                raise ParseError("Invalid assignment target", tok.line, tok.col)
            value = self.parse_expression(right_bp)
            return AssignExpr(left.name, value, tok.line, tok.col)

        if tok.kind == TokenKind.LPAREN:
            args: list[Expr] = []
            if not self._check(TokenKind.RPAREN):
                while True:
                    args.append(self.parse_expression())
                    if self._match(TokenKind.COMMA) is None:
                        break
            self._expect(TokenKind.RPAREN, "Expected ')' after call arguments")
            return CallExpr(left, tuple(args), tok.line, tok.col)

        if tok.kind in _LOGICAL_OPS:
            right = self.parse_expression(right_bp)
            return LogicalExpr(_LOGICAL_OPS[tok.kind], left, right, tok.line, tok.col)

        right = self.parse_expression(right_bp)
        return BinaryExpr(tok.lexeme, left, right, tok.line, tok.col)
