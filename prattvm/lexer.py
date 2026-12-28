"""Single-pass lexical scanner with line/column tracking."""

from __future__ import annotations

from .errors import LexerError
from .tokens import KEYWORDS, Token, TokenKind

_ESCAPE_MAP: dict[str, str] = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "\\": "\\",
    '"': '"',
    "'": "'",
    "0": "\0",
}

_SINGLE_CHAR_TOKENS: dict[str, TokenKind] = {
    "+": TokenKind.PLUS,
    "-": TokenKind.MINUS,
    "%": TokenKind.PERCENT,
    "(": TokenKind.LPAREN,
    ")": TokenKind.RPAREN,
    "{": TokenKind.LBRACE,
    "}": TokenKind.RBRACE,
    ",": TokenKind.COMMA,
    ";": TokenKind.SEMICOLON,
}


class Lexer:
    """Converts source text into a list of :class:`Token` instances."""

    def __init__(self, source: str) -> None:
        self._src = source
        self._len = len(source)
        self._pos = 0
        self._line = 1
        self._col = 1

    def tokenize(self) -> list[Token]:
        """Scan the entire source string and return tokens ending with EOF."""
        tokens: list[Token] = []
        while not self._at_end():
            self._skip_whitespace_and_comments()
            if self._at_end():
                break
            tokens.append(self._scan_token())
        tokens.append(Token(TokenKind.EOF, "", None, self._line, self._col))
        return tokens

    def _at_end(self) -> bool:
        return self._pos >= self._len

    def _peek(self, offset: int = 0) -> str:
        idx = self._pos + offset
        if idx >= self._len:
            return "\0"
        return self._src[idx]

    def _advance(self) -> str:
        ch = self._src[self._pos]
        self._pos += 1
        if ch == "\n":
            self._line += 1
            self._col = 1
        else:
            self._col += 1
        return ch

    def _match(self, expected: str) -> bool:
        if self._peek() != expected:
            return False
        self._advance()
        return True

    def _skip_whitespace_and_comments(self) -> None:
        while not self._at_end():
            ch = self._peek()
            if ch in (" ", "\t", "\r", "\n"):
                self._advance()
            elif ch == "/" and self._peek(1) == "/":
                while not self._at_end() and self._peek() != "\n":
                    self._advance()
            elif ch == "/" and self._peek(1) == "*":
                start_line, start_col = self._line, self._col
                self._advance()  # /
                self._advance()  # *
                closed = False
                while not self._at_end():
                    if self._peek() == "*" and self._peek(1) == "/":
                        self._advance()
                        self._advance()
                        closed = True
                        break
                    self._advance()
                if not closed:
                    raise LexerError("Unterminated block comment", start_line, start_col)
            else:
                break

    def _scan_token(self) -> Token:
        line, col = self._line, self._col
        ch = self._advance()

        if ch in _SINGLE_CHAR_TOKENS:
            return Token(_SINGLE_CHAR_TOKENS[ch], ch, None, line, col)

        if ch == "*":
            if self._match("*"):
                return Token(TokenKind.STAR_STAR, "**", None, line, col)
            return Token(TokenKind.STAR, "*", None, line, col)

        if ch == "/":
            if self._match("/"):
                return Token(TokenKind.SLASH_SLASH, "//", None, line, col)
            return Token(TokenKind.SLASH, "/", None, line, col)

        if ch == "=":
            if self._match("="):
                return Token(TokenKind.EQ, "==", None, line, col)
            return Token(TokenKind.ASSIGN, "=", None, line, col)

        if ch == "!":
            if self._match("="):
                return Token(TokenKind.NE, "!=", None, line, col)
            return Token(TokenKind.BANG, "!", None, line, col)

        if ch == "<":
            if self._match("="):
                return Token(TokenKind.LE, "<=", None, line, col)
            return Token(TokenKind.LT, "<", None, line, col)

        if ch == ">":
            if self._match("="):
                return Token(TokenKind.GE, ">=", None, line, col)
            return Token(TokenKind.GT, ">", None, line, col)

        if ch == "&":
            if self._match("&"):
                return Token(TokenKind.AMP_AMP, "&&", None, line, col)
            raise LexerError("Unexpected '&'; use '&&' or 'and'", line, col)

        if ch == "|":
            if self._match("|"):
                return Token(TokenKind.PIPE_PIPE, "||", None, line, col)
            raise LexerError("Unexpected '|'; use '||' or 'or'", line, col)

        if ch in ('"', "'"):
            return self._scan_string(ch, line, col)

        if ch.isdigit():
            return self._scan_number(ch, line, col)

        if ch.isalpha() or ch == "_":
            return self._scan_identifier(ch, line, col)

        raise LexerError(f"Unexpected character {ch!r}", line, col)

    def _scan_string(self, quote: str, start_line: int, start_col: int) -> Token:
        chars: list[str] = []
        raw: list[str] = [quote]
        while not self._at_end():
            ch = self._advance()
            raw.append(ch)
            if ch == quote:
                return Token(TokenKind.STRING, "".join(raw), "".join(chars), start_line, start_col)
            if ch == "\n":
                raise LexerError("Unterminated string literal", start_line, start_col)
            if ch == "\\":
                if self._at_end():
                    raise LexerError("Unterminated escape sequence in string", start_line, start_col)
                esc = self._advance()
                raw.append(esc)
                if esc not in _ESCAPE_MAP:
                    raise LexerError(f"Unknown escape sequence '\\{esc}'", self._line, self._col - 1)
                chars.append(_ESCAPE_MAP[esc])
            else:
                chars.append(ch)
        raise LexerError("Unterminated string literal", start_line, start_col)

    def _scan_number(self, first: str, start_line: int, start_col: int) -> Token:
        digits = [first]
        self._consume_digits(digits, allow_leading_underscore=True)
        is_float = False

        if self._peek() == ".":
            if not self._peek(1).isdigit():
                raise LexerError("Malformed float literal after decimal point", start_line, start_col)
            is_float = True
            digits.append(self._advance())  # '.'
            self._consume_digits(digits, allow_leading_underscore=False)

        if self._peek() in ("e", "E"):
            is_float = True
            digits.append(self._advance())
            if self._peek() in ("+", "-"):
                digits.append(self._advance())
            if not self._peek().isdigit():
                raise LexerError("Malformed scientific notation exponent", start_line, start_col)
            self._consume_digits(digits, allow_leading_underscore=False)

        if self._peek() == "_" or self._peek().isalpha():
            raise LexerError("Invalid trailing character in numeric literal", start_line, start_col)

        lexeme = "".join(digits)
        clean = lexeme.replace("_", "")
        if is_float:
            return Token(TokenKind.FLOAT, lexeme, float(clean), start_line, start_col)
        return Token(TokenKind.INT, lexeme, int(clean, 10), start_line, start_col)

    def _consume_digits(self, buf: list[str], *, allow_leading_underscore: bool) -> None:
        while not self._at_end():
            ch = self._peek()
            if ch.isdigit():
                buf.append(self._advance())
            elif ch == "_" and (allow_leading_underscore or buf[-1].isdigit()) and self._peek(1).isdigit():
                buf.append(self._advance())
            else:
                break

    def _scan_identifier(self, first: str, start_line: int, start_col: int) -> Token:
        buf = [first]
        while not self._at_end() and (self._peek().isalnum() or self._peek() == "_"):
            buf.append(self._advance())
        lexeme = "".join(buf)
        kind = KEYWORDS.get(lexeme, TokenKind.IDENT)
        if kind == TokenKind.TRUE:
            literal: bool | None = True
        elif kind == TokenKind.FALSE:
            literal = False
        else:
            literal = None
        return Token(kind, lexeme, literal, start_line, start_col)
