from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
import re


class TokenKind(Enum):
    IDENT = auto()
    NUMBER = auto()
    STRING = auto()
    PARAM = auto()
    OP = auto()
    PUNCT = auto()
    TX_MARKER = auto()
    EOF = auto()


@dataclass(frozen=True)
class Token:
    kind: TokenKind
    value: str
    line: int
    col: int

    def is_kw(self, *words: str) -> bool:
        return self.kind == TokenKind.IDENT and self.value.upper() in words


_TX_RE = re.compile(r"^\s*@tx\s+([A-Za-z_][A-Za-z0-9_.-]*)(?:\s+(.*))?$")


def tokenize(sql: str) -> list[Token]:
    tokens: list[Token] = []
    i = 0
    n = len(sql)
    line = 1
    col = 1

    def advance(steps: int = 1) -> str:
        nonlocal i, line, col
        chunk = sql[i : i + steps]
        for ch in chunk:
            if ch == "\n":
                line += 1
                col = 1
            else:
                col += 1
        i += steps
        return chunk

    while i < n:
        ch = sql[i]
        if ch.isspace():
            advance()
            continue

        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            start_line, start_col = line, col
            advance(2)
            end = sql.find("\n", i)
            if end == -1:
                comment = sql[i:]
                advance(n - i)
            else:
                comment = sql[i:end]
                advance(end - i)
            m = _TX_RE.match(comment)
            if m:
                tokens.append(Token(TokenKind.TX_MARKER, m.group(1), start_line, start_col))
            continue

        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            advance(2)
            end = sql.find("*/", i)
            if end == -1:
                advance(n - i)
            else:
                advance(end - i + 2)
            continue

        start_line, start_col = line, col

        if ch == "'":
            advance()
            buf: list[str] = []
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        buf.append("'")
                        advance(2)
                        continue
                    advance()
                    break
                buf.append(advance())
            tokens.append(Token(TokenKind.STRING, "".join(buf), start_line, start_col))
            continue

        if ch == '"':
            advance()
            buf = []
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        buf.append('"')
                        advance(2)
                        continue
                    advance()
                    break
                buf.append(advance())
            tokens.append(Token(TokenKind.IDENT, "".join(buf), start_line, start_col))
            continue

        if ch == ":" and i + 1 < n and (sql[i + 1].isalpha() or sql[i + 1] == "_"):
            advance()
            start = i
            while i < n and (sql[i].isalnum() or sql[i] == "_"):
                advance()
            tokens.append(Token(TokenKind.PARAM, ":" + sql[start:i], start_line, start_col))
            continue

        if ch == "$" and i + 1 < n and sql[i + 1].isdigit():
            advance()
            start = i
            while i < n and sql[i].isdigit():
                advance()
            tokens.append(Token(TokenKind.PARAM, "$" + sql[start:i], start_line, start_col))
            continue

        if ch == "?":
            advance()
            tokens.append(Token(TokenKind.PARAM, "?", start_line, start_col))
            continue

        if ch == "%" and i + 1 < n and sql[i + 1] == "s":
            advance(2)
            tokens.append(Token(TokenKind.PARAM, "%s", start_line, start_col))
            continue

        if ch.isdigit():
            start = i
            while i < n and sql[i].isdigit():
                advance()
            if i + 1 < n and sql[i] == "." and sql[i + 1].isdigit():
                advance()
                while i < n and sql[i].isdigit():
                    advance()
            tokens.append(Token(TokenKind.NUMBER, sql[start:i], start_line, start_col))
            continue

        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (sql[i].isalnum() or sql[i] == "_"):
                advance()
            tokens.append(Token(TokenKind.IDENT, sql[start:i], start_line, start_col))
            continue

        two = sql[i : i + 2]
        if two in ("!=", "<>", "<=", ">=", "::"):
            advance(2)
            tokens.append(Token(TokenKind.OP, two, start_line, start_col))
            continue

        if ch in "=<>+-*/":
            advance()
            tokens.append(Token(TokenKind.OP, ch, start_line, start_col))
            continue

        if ch in "(),.;":
            advance()
            tokens.append(Token(TokenKind.PUNCT, ch, start_line, start_col))
            continue

        advance()

    tokens.append(Token(TokenKind.EOF, "", line, col))
    return tokens
