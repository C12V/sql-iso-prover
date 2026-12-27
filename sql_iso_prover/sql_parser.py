from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .lexer import Token, TokenKind, tokenize
from .predicates import LiteralVal, PredicateAtom, PredicateFormula

VERSION_COLUMNS = {"version", "ver", "rev", "revision", "etag", "row_version"}


@dataclass
class ColumnDef:
    name: str
    data_type: str
    primary_key: bool = False
    unique: bool = False


@dataclass
class ForeignKeyDef:
    columns: list[str]
    ref_table: str
    ref_columns: list[str]


@dataclass
class TableDef:
    name: str
    columns: dict[str, ColumnDef] = field(default_factory=dict)
    primary_key: list[str] = field(default_factory=list)
    unique_constraints: list[list[str]] = field(default_factory=list)
    foreign_keys: list[ForeignKeyDef] = field(default_factory=list)

    def unique_sets(self) -> list[frozenset[str]]:
        out: list[frozenset[str]] = []
        if self.primary_key:
            out.append(frozenset(c.lower() for c in self.primary_key))
        for u in self.unique_constraints:
            if u:
                out.append(frozenset(c.lower() for c in u))
        return out


@dataclass
class Schema:
    tables: dict[str, TableDef] = field(default_factory=dict)

    def get(self, name: str) -> TableDef | None:
        return self.tables.get(name.lower())


@dataclass
class Statement:
    kind: str  # "SELECT", "INSERT", "UPDATE", "DELETE"
    raw_sql: str = ""
    line: int = 0
    tables: list[str] = field(default_factory=list)
    table_aliases: dict[str, str] = field(default_factory=dict)
    read_cols: dict[str, set[str]] = field(default_factory=dict)
    write_cols: dict[str, set[str]] = field(default_factory=dict)
    predicate: PredicateFormula = field(default_factory=PredicateFormula)
    lock_mode: str | None = None  # "FOR UPDATE", "FOR NO KEY UPDATE", "FOR SHARE", "FOR KEY SHARE"
    has_aggregate: bool = False
    is_rmw_link: bool = False
    rmw_source_var: str | None = None
    atomic_cols: set[str] = field(default_factory=set)
    optimistic_lock: bool = False
    assigned_values: dict[str, LiteralVal | None] = field(default_factory=dict)
    inserted_values: dict[str, LiteralVal | None] = field(default_factory=dict)
    on_conflict_cols: list[str] = field(default_factory=list)
    on_conflict_action: str | None = None  # "DO NOTHING" or "DO UPDATE"
    all_cols_read: bool = False

    @property
    def primary_table(self) -> str:
        return self.tables[0] if self.tables else ""

    def read_columns_for(self, table: str) -> set[str]:
        t = table.lower()
        return self.read_cols.get(t, set()) | self.predicate.columns_for_table(t)

    def write_columns_for(self, table: str) -> set[str]:
        return self.write_cols.get(table.lower(), set())


@dataclass
class Transaction:
    name: str
    statements: list[Statement] = field(default_factory=list)
    isolation_hint: str | None = None
    source: str = "sql"


@dataclass
class ParseWarning:
    code: str
    message: str
    line: int = 0


@dataclass
class ParseResult:
    schema: Schema = field(default_factory=Schema)
    transactions: list[Transaction] = field(default_factory=list)
    warnings: list[ParseWarning] = field(default_factory=list)


class _Parser:
    def __init__(self, tokens: list[Token], raw_sql: str):
        self.tokens = tokens
        self.raw_sql = raw_sql
        self.pos = 0
        self.result = ParseResult()
        self._current_tx: Transaction | None = None
        self._auto_tx_count = 0

    def peek(self, offset: int = 0) -> Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def advance(self) -> Token:
        tok = self.peek()
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def match_kw(self, *words: str) -> bool:
        if self.peek().is_kw(*words):
            self.advance()
            return True
        return False

    def match_punct(self, ch: str) -> bool:
        if self.peek().kind == TokenKind.PUNCT and self.peek().value == ch:
            self.advance()
            return True
        return False

    def match_op(self, *ops: str) -> Token | None:
        if self.peek().kind == TokenKind.OP and self.peek().value in ops:
            return self.advance()
        return None

    def _warn_unsupported(self, detail: str, line: int) -> None:
        self.result.warnings.append(
            ParseWarning(code="UNSUPPORTED_CONSTRUCT", message=detail, line=line)
        )

    def _ensure_tx(self) -> Transaction:
        if self._current_tx is None:
            self._auto_tx_count += 1
            self._current_tx = Transaction(name=f"tx_{self._auto_tx_count}")
        return self._current_tx

    def _close_tx(self) -> None:
        if self._current_tx is not None and self._current_tx.statements:
            self.result.transactions.append(self._current_tx)
        self._current_tx = None

    def _consume_until_semi(self) -> None:
        while self.peek().kind != TokenKind.EOF:
            if self.peek().kind == TokenKind.TX_MARKER:
                break
            tok = self.advance()
            if tok.kind == TokenKind.PUNCT and tok.value == ";":
                break

    def parse(self) -> ParseResult:
        while self.peek().kind != TokenKind.EOF:
            tok = self.peek()
            if tok.kind == TokenKind.PUNCT and tok.value == ";":
                self.advance()
                continue
            if tok.kind == TokenKind.TX_MARKER:
                self._close_tx()
                self.advance()
                self._current_tx = Transaction(name=tok.value)
                continue
            if tok.is_kw("BEGIN", "START"):
                if self._current_tx is not None and self._current_tx.statements:
                    self._close_tx()
                self._consume_until_semi()
                self._ensure_tx()
                continue
            if tok.is_kw("COMMIT", "END", "ROLLBACK"):
                self._consume_until_semi()
                self._close_tx()
                continue
            if tok.is_kw("SET"):
                self._parse_set()
                continue
            if tok.is_kw("CREATE"):
                self._parse_create()
                continue
            if tok.is_kw("WITH"):
                self._warn_unsupported("CTE (WITH clause) is not fully modeled", tok.line)
                self._consume_until_semi()
                continue
            if tok.is_kw("SELECT"):
                stmt = self._parse_select()
                self._ensure_tx().statements.append(stmt)
                continue
            if tok.is_kw("INSERT"):
                stmt = self._parse_insert()
                self._ensure_tx().statements.append(stmt)
                continue
            if tok.is_kw("UPDATE"):
                stmt = self._parse_update()
                self._ensure_tx().statements.append(stmt)
                continue
            if tok.is_kw("DELETE"):
                stmt = self._parse_delete()
                self._ensure_tx().statements.append(stmt)
                continue
            self._consume_until_semi()
        self._close_tx()
        return self.result

    def _parse_set(self) -> None:
        words: list[str] = []
        while self.peek().kind != TokenKind.EOF:
            if self.peek().kind == TokenKind.PUNCT and self.peek().value == ";":
                self.advance()
                break
            words.append(self.advance().value.upper())
        joined = " ".join(words)
        if "SERIALIZABLE" in joined:
            self._ensure_tx().isolation_hint = "SERIALIZABLE"
        elif "REPEATABLE READ" in joined:
            self._ensure_tx().isolation_hint = "SNAPSHOT ISOLATION"
        elif "READ COMMITTED" in joined:
            self._ensure_tx().isolation_hint = "READ COMMITTED"

    def _parse_create(self) -> None:
        start_tok = self.advance()
        if self.peek().is_kw("TRIGGER", "OR"):
            if self.peek().is_kw("OR"):
                self.advance()
                self.match_kw("REPLACE")
            if self.peek().is_kw("TRIGGER", "FUNCTION", "PROCEDURE"):
                kind = self.advance().value.upper()
                self._warn_unsupported(f"CREATE {kind} is not statically modeled", start_tok.line)
                self._consume_until_semi()
                return
        if self.match_kw("TABLE"):
            self.match_kw("IF")
            self.match_kw("NOT")
            self.match_kw("EXISTS")
            name = self._parse_table_name()
            tdef = TableDef(name=name)
            if self.match_punct("("):
                self._parse_table_elements(tdef)
                self.match_punct(")")
            self.result.schema.tables[name.lower()] = tdef
            self._consume_until_semi()
            return
        self._consume_until_semi()

    def _parse_table_elements(self, tdef: TableDef) -> None:
        while self.peek().kind != TokenKind.EOF and not (
            self.peek().kind == TokenKind.PUNCT and self.peek().value == ")"
        ):
            if self.match_kw("CONSTRAINT"):
                self.advance()
            if self.match_kw("PRIMARY"):
                self.match_kw("KEY")
                cols = self._parse_paren_idents()
                tdef.primary_key = [c.lower() for c in cols]
            elif self.match_kw("UNIQUE"):
                cols = self._parse_paren_idents()
                tdef.unique_constraints.append([c.lower() for c in cols])
            elif self.match_kw("FOREIGN"):
                self.match_kw("KEY")
                cols = [c.lower() for c in self._parse_paren_idents()]
                ref_table = ""
                ref_cols: list[str] = []
                if self.match_kw("REFERENCES"):
                    ref_table = self._parse_table_name()
                    if self.peek().kind == TokenKind.PUNCT and self.peek().value == "(":
                        ref_cols = [c.lower() for c in self._parse_paren_idents()]
                tdef.foreign_keys.append(ForeignKeyDef(cols, ref_table, ref_cols))
                self._skip_until_comma_or_rparen()
            elif self.match_kw("CHECK"):
                self._skip_balanced_or_until_comma()
            else:
                col_tok = self.advance()
                col_name = col_tok.value.lower()
                dtype = self.advance().value if self.peek().kind == TokenKind.IDENT else ""
                if self.peek().kind == TokenKind.PUNCT and self.peek().value == "(":
                    self._skip_balanced_parens()
                cdef = ColumnDef(name=col_name, data_type=dtype)
                while self.peek().kind != TokenKind.EOF and not (
                    self.peek().kind == TokenKind.PUNCT and self.peek().value in (",", ")")
                ):
                    if self.match_kw("PRIMARY"):
                        self.match_kw("KEY")
                        cdef.primary_key = True
                        if col_name not in tdef.primary_key:
                            tdef.primary_key.append(col_name)
                    elif self.match_kw("UNIQUE"):
                        cdef.unique = True
                        tdef.unique_constraints.append([col_name])
                    elif self.match_kw("REFERENCES"):
                        ref_table = self._parse_table_name()
                        ref_cols = []
                        if self.peek().kind == TokenKind.PUNCT and self.peek().value == "(":
                            ref_cols = [c.lower() for c in self._parse_paren_idents()]
                        tdef.foreign_keys.append(ForeignKeyDef([col_name], ref_table, ref_cols))
                    else:
                        self.advance()
                tdef.columns[col_name] = cdef
            self.match_punct(",")

    def _parse_paren_idents(self) -> list[str]:
        cols: list[str] = []
        if not self.match_punct("("):
            return cols
        while self.peek().kind != TokenKind.EOF and not (
            self.peek().kind == TokenKind.PUNCT and self.peek().value == ")"
        ):
            if self.peek().kind == TokenKind.IDENT:
                cols.append(self.advance().value.lower())
            elif self.match_punct(","):
                continue
            else:
                self.advance()
        self.match_punct(")")
        return cols

    def _skip_balanced_parens(self) -> None:
        if not self.match_punct("("):
            return
        depth = 1
        while self.peek().kind != TokenKind.EOF and depth > 0:
            tok = self.advance()
            if tok.kind == TokenKind.PUNCT and tok.value == "(":
                depth += 1
            elif tok.kind == TokenKind.PUNCT and tok.value == ")":
                depth -= 1

    def _skip_until_comma_or_rparen(self) -> None:
        depth = 0
        while self.peek().kind != TokenKind.EOF:
            tok = self.peek()
            if tok.kind == TokenKind.PUNCT:
                if tok.value == "(":
                    depth += 1
                elif tok.value == ")":
                    if depth == 0:
                        return
                    depth -= 1
                elif tok.value == "," and depth == 0:
                    return
            self.advance()

    def _skip_balanced_or_until_comma(self) -> None:
        self._skip_until_comma_or_rparen()

    def _parse_table_name(self) -> str:
        name = self.advance().value.lower()
        if self.match_punct(".") and self.peek().kind == TokenKind.IDENT:
            name = self.advance().value.lower()
        return name

    def _parse_col_ref(self) -> tuple[str, str]:
        first = self.advance().value.lower()
        if self.match_punct(".") and self.peek().kind == TokenKind.IDENT:
            return first, self.advance().value.lower()
        return "", first

    def _resolve_table(self, alias_or_table: str, aliases: dict[str, str], default_table: str) -> str:
        if not alias_or_table:
            return default_table
        key = alias_or_table.lower()
        return aliases.get(key, key)

    def _parse_literal(self) -> LiteralVal | None:
        tok = self.peek()
        if tok.kind == TokenKind.OP and tok.value in ("+", "-"):
            sign = -1 if self.advance().value == "-" else 1
            if self.peek().kind == TokenKind.NUMBER:
                raw = self.advance().value
                val = float(raw) if "." in raw else int(raw)
                return LiteralVal("num", sign * val)
            return None
        if tok.kind == TokenKind.NUMBER:
            raw = self.advance().value
            val = float(raw) if "." in raw else int(raw)
            return LiteralVal("num", val)
        if tok.kind == TokenKind.STRING:
            return LiteralVal("str", self.advance().value)
        if tok.kind == TokenKind.PARAM:
            return LiteralVal("param", self.advance().value)
        if tok.is_kw("TRUE"):
            self.advance()
            return LiteralVal("bool", True)
        if tok.is_kw("FALSE"):
            self.advance()
            return LiteralVal("bool", False)
        if tok.is_kw("NULL"):
            self.advance()
            return LiteralVal("null", None)
        return None

    def _parse_select(self) -> Statement:
        start_tok = self.advance()
        stmt = Statement(kind="SELECT", line=start_tok.line)

        select_exprs: list[tuple[str, str]] = []
        while self.peek().kind != TokenKind.EOF and not self.peek().is_kw(
            "FROM", "WHERE", "GROUP", "HAVING", "ORDER", "LIMIT", "FOR", "UNION"
        ) and not (self.peek().kind == TokenKind.PUNCT and self.peek().value == ";"):
            tok = self.peek()
            if tok.is_kw("OVER"):
                self._warn_unsupported("Window function (OVER clause) is not fully modeled", tok.line)
                self.advance()
                self._skip_balanced_parens()
                continue
            if tok.is_kw("COUNT", "SUM", "AVG", "MIN", "MAX"):
                stmt.has_aggregate = True
                self.advance()
                continue
            if tok.kind == TokenKind.OP and tok.value == "*":
                stmt.all_cols_read = True
                self.advance()
                continue
            if tok.is_kw("DISTINCT", "AS"):
                self.advance()
                continue
            if tok.kind == TokenKind.IDENT:
                if self.peek(1).kind == TokenKind.PUNCT and self.peek(1).value == "(":
                    self.advance()
                    continue
                if self.peek(1).kind == TokenKind.PUNCT and self.peek(1).value == ".":
                    tbl = self.advance().value.lower()
                    self.advance()
                    if self.peek().kind == TokenKind.OP and self.peek().value == "*":
                        stmt.all_cols_read = True
                        self.advance()
                    elif self.peek().kind == TokenKind.IDENT:
                        col = self.advance().value.lower()
                        select_exprs.append((tbl, col))
                else:
                    col = self.advance().value.lower()
                    select_exprs.append(("", col))
                if self.match_kw("AS"):
                    if self.peek().kind == TokenKind.IDENT:
                        self.advance()
                continue
            self.advance()

        if self.match_kw("FROM"):
            self._parse_from_clause(stmt)

        if self.match_kw("WHERE"):
            stmt.predicate = self._parse_predicate(stmt)

        while self.peek().kind != TokenKind.EOF:
            tok = self.peek()
            if tok.kind == TokenKind.PUNCT and tok.value == ";":
                self.advance()
                break
            if tok.is_kw("FOR"):
                self.advance()
                if self.match_kw("UPDATE"):
                    stmt.lock_mode = "FOR UPDATE"
                elif self.match_kw("NO"):
                    self.match_kw("KEY")
                    self.match_kw("UPDATE")
                    stmt.lock_mode = "FOR NO KEY UPDATE"
                elif self.match_kw("KEY"):
                    self.match_kw("SHARE")
                    stmt.lock_mode = "FOR KEY SHARE"
                elif self.match_kw("SHARE"):
                    stmt.lock_mode = "FOR SHARE"
                self._skip_lock_options()
                continue
            if tok.is_kw("UNION", "INTERSECT", "EXCEPT"):
                self._warn_unsupported(f"Compound query ({tok.value}) is simplified", tok.line)
            if tok.is_kw("SELECT") and tok.line != start_tok.line:
                break
            if tok.kind == TokenKind.TX_MARKER or tok.is_kw("COMMIT", "ROLLBACK", "BEGIN"):
                break
            if tok.is_kw("INSERT", "UPDATE", "DELETE"):
                break
            self.advance()

        default_tbl = stmt.primary_table
        for tbl_alias, col in select_exprs:
            real_tbl = self._resolve_table(tbl_alias, stmt.table_aliases, default_tbl)
            if real_tbl and col not in ("true", "false", "null", "case", "when", "then", "else", "end"):
                stmt.read_cols.setdefault(real_tbl, set()).add(col)

        if stmt.all_cols_read and stmt.tables:
            for tbl in stmt.tables:
                tdef = self.result.schema.get(tbl)
                if tdef and tdef.columns:
                    stmt.read_cols.setdefault(tbl, set()).update(tdef.columns.keys())
                else:
                    stmt.read_cols.setdefault(tbl, set()).add("*")

        if not stmt.read_cols and stmt.tables and stmt.has_aggregate:
            for tbl in stmt.tables:
                stmt.read_cols.setdefault(tbl, set()).add("*")

        return stmt

    def _skip_lock_options(self) -> None:
        while self.peek().is_kw("OF", "NOWAIT", "SKIP", "LOCKED"):
            if self.match_kw("OF"):
                if self.peek().kind == TokenKind.IDENT:
                    self.advance()
                while self.match_punct(","):
                    if self.peek().kind == TokenKind.IDENT:
                        self.advance()
            else:
                self.advance()

    def _parse_from_clause(self, stmt: Statement) -> None:
        while self.peek().kind != TokenKind.EOF:
            if self.peek().is_kw("WHERE", "GROUP", "HAVING", "ORDER", "LIMIT", "FOR", "UNION"):
                break
            if self.peek().kind == TokenKind.PUNCT and self.peek().value == ";":
                break
            if self.peek().kind == TokenKind.PUNCT and self.peek().value == "(":
                self._warn_unsupported("Derived table subquery in FROM is not modeled", self.peek().line)
                self._skip_balanced_parens()
                if self.match_kw("AS") or (
                    self.peek().kind == TokenKind.IDENT
                    and not self.peek().is_kw("WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "CROSS", "ON")
                ):
                    self.advance()
                continue
            if self.peek().is_kw("INNER", "LEFT", "RIGHT", "FULL", "CROSS", "OUTER", "JOIN", "NATURAL"):
                self.advance()
                continue
            if self.peek().is_kw("ON"):
                self.advance()
                join_pred = self._parse_join_condition(stmt)
                for a in join_pred:
                    real_tbl = self._resolve_table(a[0], stmt.table_aliases, stmt.primary_table)
                    if real_tbl:
                        stmt.read_cols.setdefault(real_tbl, set()).add(a[1])
                continue
            if self.match_punct(","):
                continue
            if self.peek().kind == TokenKind.IDENT:
                tbl = self._parse_table_name()
                if tbl not in stmt.tables:
                    stmt.tables.append(tbl)
                stmt.table_aliases[tbl] = tbl
                if self.match_kw("AS"):
                    if self.peek().kind == TokenKind.IDENT:
                        stmt.table_aliases[self.advance().value.lower()] = tbl
                elif self.peek().kind == TokenKind.IDENT and not self.peek().is_kw(
                    "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "CROSS", "ON",
                    "GROUP", "HAVING", "ORDER", "LIMIT", "FOR", "UNION", "SET", "OUTER", "NATURAL"
                ):
                    stmt.table_aliases[self.advance().value.lower()] = tbl
                continue
            break

    def _parse_join_condition(self, stmt: Statement) -> list[tuple[str, str]]:
        refs: list[tuple[str, str]] = []
        while self.peek().kind != TokenKind.EOF:
            if self.peek().is_kw(
                "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "CROSS", "OUTER",
                "GROUP", "HAVING", "ORDER", "LIMIT", "FOR", "UNION", "NATURAL"
            ):
                break
            if self.peek().kind == TokenKind.PUNCT and self.peek().value in (";", ","):
                break
            if self.peek().kind == TokenKind.IDENT and not self.peek().is_kw("AND", "OR", "NOT"):
                refs.append(self._parse_col_ref())
                continue
            self.advance()
        return refs

    def _parse_predicate(self, stmt: Statement) -> PredicateFormula:
        clauses: list[tuple[PredicateAtom, ...]] = [()]
        all_cols: set[tuple[str, str]] = set()
        self._parse_bool_or(stmt, clauses, all_cols)
        non_empty = [c for c in clauses if c]
        if not non_empty:
            return PredicateFormula((), frozenset(all_cols))
        return PredicateFormula(tuple(non_empty), frozenset(all_cols))

    def _parse_bool_or(
        self,
        stmt: Statement,
        clauses: list[tuple[PredicateAtom, ...]],
        all_cols: set[tuple[str, str]],
    ) -> None:
        left = self._parse_bool_and(stmt, all_cols)
        branches = [left]
        while self.match_kw("OR"):
            branches.append(self._parse_bool_and(stmt, all_cols))
        clauses.clear()
        for b in branches:
            clauses.extend(b)

    def _parse_bool_and(
        self,
        stmt: Statement,
        all_cols: set[tuple[str, str]],
    ) -> list[tuple[PredicateAtom, ...]]:
        acc: list[tuple[PredicateAtom, ...]] = [()]
        first = self._parse_pred_factor(stmt, all_cols)
        acc = self._combine_and(acc, first)
        while self.match_kw("AND"):
            nxt = self._parse_pred_factor(stmt, all_cols)
            acc = self._combine_and(acc, nxt)
        return acc

    @staticmethod
    def _combine_and(
        a: list[tuple[PredicateAtom, ...]],
        b: list[tuple[PredicateAtom, ...]],
    ) -> list[tuple[PredicateAtom, ...]]:
        if not b:
            return a
        out: list[tuple[PredicateAtom, ...]] = []
        for ca in a:
            for cb in b:
                if len(out) >= 16:
                    return out
                out.append(ca + cb)
        return out

    def _parse_pred_factor(
        self,
        stmt: Statement,
        all_cols: set[tuple[str, str]],
    ) -> list[tuple[PredicateAtom, ...]]:
        if self.match_punct("("):
            sub_clauses: list[tuple[PredicateAtom, ...]] = [()]
            self._parse_bool_or(stmt, sub_clauses, all_cols)
            self.match_punct(")")
            return [c for c in sub_clauses if c]

        if self.peek().kind == TokenKind.IDENT and self.peek().is_kw("EXISTS", "NOT"):
            if self.match_kw("NOT") and self.match_kw("EXISTS"):
                self._warn_unsupported("NOT EXISTS subquery predicate is not fully modeled", self.peek().line)
                self._skip_balanced_parens()
                return []
            if self.match_kw("EXISTS"):
                self._warn_unsupported("EXISTS subquery predicate is not fully modeled", self.peek().line)
                self._skip_balanced_parens()
                return []

        if self.peek().kind != TokenKind.IDENT:
            return []

        tbl_alias, col = self._parse_col_ref()
        tbl = self._resolve_table(tbl_alias, stmt.table_aliases, stmt.primary_table)
        all_cols.add((tbl, col))

        if self.match_kw("IS"):
            negated = self.match_kw("NOT")
            if self.match_kw("NULL"):
                op = "IS_NOT_NULL" if negated else "IS_NULL"
                return [(PredicateAtom(tbl, col, op),)]
            return []

        negated = self.match_kw("NOT")
        if self.match_kw("IN"):
            vals: list[LiteralVal] = []
            if self.match_punct("("):
                if self.peek().is_kw("SELECT"):
                    self._warn_unsupported("Subquery in IN clause is not fully modeled", self.peek().line)
                    self._skip_subquery_inside_parens()
                    return []
                while self.peek().kind != TokenKind.EOF and not (
                    self.peek().kind == TokenKind.PUNCT and self.peek().value == ")"
                ):
                    lv = self._parse_literal()
                    if lv is not None:
                        vals.append(lv)
                    elif not self.match_punct(","):
                        self.advance()
                    self.match_punct(",")
                self.match_punct(")")
            op = "NOT_IN" if negated else "IN"
            return [(PredicateAtom(tbl, col, op, values=tuple(vals)),)]

        if self.match_kw("BETWEEN"):
            low = self._parse_literal()
            self.match_kw("AND")
            high = self._parse_literal()
            atoms: list[PredicateAtom] = []
            if low is not None:
                atoms.append(PredicateAtom(tbl, col, ">=", value=low))
            if high is not None:
                atoms.append(PredicateAtom(tbl, col, "<=", value=high))
            return [tuple(atoms)] if atoms else []

        op_tok = self.match_op("=", "!=", "<>", "<", "<=", ">", ">=")
        if op_tok is None:
            return []
        op = "!=" if op_tok.value == "<>" else op_tok.value
        val = self._parse_literal()
        if val is not None:
            return [(PredicateAtom(tbl, col, op, value=val),)]
        if self.peek().kind == TokenKind.IDENT:
            rtbl_alias, rcol = self._parse_col_ref()
            rtbl = self._resolve_table(rtbl_alias, stmt.table_aliases, stmt.primary_table)
            all_cols.add((rtbl, rcol))
        return []

    def _skip_subquery_inside_parens(self) -> None:
        depth = 1
        while self.peek().kind != TokenKind.EOF and depth > 0:
            tok = self.advance()
            if tok.kind == TokenKind.PUNCT and tok.value == "(":
                depth += 1
            elif tok.kind == TokenKind.PUNCT and tok.value == ")":
                depth -= 1

    def _parse_insert(self) -> Statement:
        start_tok = self.advance()
        stmt = Statement(kind="INSERT", line=start_tok.line)
        self.match_kw("INTO")
        tbl = self._parse_table_name()
        stmt.tables = [tbl]
        stmt.table_aliases[tbl] = tbl

        cols: list[str] = []
        if self.peek().kind == TokenKind.PUNCT and self.peek().value == "(":
            cols = self._parse_paren_idents()
            stmt.write_cols.setdefault(tbl, set()).update(cols)
        else:
            tdef = self.result.schema.get(tbl)
            if tdef:
                stmt.write_cols.setdefault(tbl, set()).update(tdef.columns.keys())
            else:
                stmt.write_cols.setdefault(tbl, set()).add("*")

        if self.match_kw("VALUES") and self.match_punct("("):
            vals: list[LiteralVal | None] = []
            while self.peek().kind != TokenKind.EOF and not (
                self.peek().kind == TokenKind.PUNCT and self.peek().value == ")"
            ):
                lv = self._parse_literal()
                if lv is not None:
                    vals.append(lv)
                else:
                    self.advance()
                    vals.append(None)
                if not self.match_punct(","):
                    if not (self.peek().kind == TokenKind.PUNCT and self.peek().value == ")"):
                        self.advance()
            self.match_punct(")")
            for c, v in zip(cols, vals):
                stmt.inserted_values[c] = v
        elif self.peek().is_kw("SELECT"):
            self._warn_unsupported("INSERT ... SELECT is simplified", start_tok.line)

        while self.peek().kind != TokenKind.EOF:
            tok = self.peek()
            if tok.kind == TokenKind.PUNCT and tok.value == ";":
                self.advance()
                break
            if tok.is_kw("ON"):
                self.advance()
                if self.match_kw("CONFLICT"):
                    if self.peek().kind == TokenKind.PUNCT and self.peek().value == "(":
                        stmt.on_conflict_cols = self._parse_paren_idents()
                    if self.match_kw("DO"):
                        if self.match_kw("NOTHING"):
                            stmt.on_conflict_action = "DO NOTHING"
                        elif self.match_kw("UPDATE"):
                            stmt.on_conflict_action = "DO UPDATE"
                            if self.match_kw("SET"):
                                self._parse_assignments(stmt, tbl)
                continue
            if tok.kind == TokenKind.TX_MARKER or tok.is_kw("COMMIT", "ROLLBACK", "SELECT", "INSERT", "UPDATE", "DELETE"):
                break
            self.advance()

        return stmt

    def _parse_assignments(self, stmt: Statement, tbl: str) -> None:
        while self.peek().kind != TokenKind.EOF:
            if self.peek().is_kw("WHERE", "RETURNING", "ON"):
                break
            if self.peek().kind == TokenKind.PUNCT and self.peek().value == ";":
                break
            if self.peek().kind != TokenKind.IDENT:
                self.advance()
                continue
            col = self.advance().value.lower()
            stmt.write_cols.setdefault(tbl, set()).add(col)
            if not self.match_op("="):
                continue

            # Inspect RHS up to comma/WHERE/RETURNING/semi to detect literals and atomic col = col +/- expr.
            rhs_tokens: list[Token] = []
            while self.peek().kind != TokenKind.EOF:
                tok = self.peek()
                if tok.kind == TokenKind.PUNCT and tok.value in (",", ";"):
                    break
                if tok.is_kw("WHERE", "RETURNING"):
                    break
                rhs_tokens.append(self.advance())

            if len(rhs_tokens) == 1:
                t0 = rhs_tokens[0]
                if t0.kind == TokenKind.NUMBER:
                    val = float(t0.value) if "." in t0.value else int(t0.value)
                    stmt.assigned_values[col] = LiteralVal("num", val)
                elif t0.kind == TokenKind.STRING:
                    stmt.assigned_values[col] = LiteralVal("str", t0.value)
                elif t0.is_kw("TRUE"):
                    stmt.assigned_values[col] = LiteralVal("bool", True)
                elif t0.is_kw("FALSE"):
                    stmt.assigned_values[col] = LiteralVal("bool", False)
                elif t0.is_kw("NULL"):
                    stmt.assigned_values[col] = LiteralVal("null", None)
                elif t0.kind == TokenKind.PARAM:
                    stmt.assigned_values[col] = LiteralVal("param", t0.value)
                else:
                    stmt.assigned_values[col] = None
            else:
                stmt.assigned_values[col] = None
                if (
                    len(rhs_tokens) >= 3
                    and rhs_tokens[0].kind == TokenKind.IDENT
                    and rhs_tokens[0].value.lower() == col
                    and rhs_tokens[1].kind == TokenKind.OP
                    and rhs_tokens[1].value in ("+", "-", "*")
                ):
                    stmt.atomic_cols.add(col)
                    stmt.read_cols.setdefault(tbl, set()).add(col)
                else:
                    for rt in rhs_tokens:
                        if rt.kind == TokenKind.IDENT and not rt.is_kw("EXCLUDED", "CASE", "WHEN", "THEN", "ELSE", "END"):
                            stmt.read_cols.setdefault(tbl, set()).add(rt.value.lower())

            self.match_punct(",")

    def _parse_update(self) -> Statement:
        start_tok = self.advance()
        stmt = Statement(kind="UPDATE", line=start_tok.line)
        tbl = self._parse_table_name()
        stmt.tables = [tbl]
        stmt.table_aliases[tbl] = tbl
        if self.peek().kind == TokenKind.IDENT and not self.peek().is_kw("SET"):
            stmt.table_aliases[self.advance().value.lower()] = tbl

        if self.match_kw("SET"):
            self._parse_assignments(stmt, tbl)

        if self.match_kw("WHERE"):
            stmt.predicate = self._parse_predicate(stmt)

        pred_cols = stmt.predicate.eq_columns_for_table(tbl)
        written = stmt.write_cols.get(tbl, set())
        if (pred_cols & VERSION_COLUMNS) and (written & VERSION_COLUMNS):
            stmt.optimistic_lock = True

        self._consume_until_semi()
        return stmt

    def _parse_delete(self) -> Statement:
        start_tok = self.advance()
        stmt = Statement(kind="DELETE", line=start_tok.line)
        self.match_kw("FROM")
        tbl = self._parse_table_name()
        stmt.tables = [tbl]
        stmt.table_aliases[tbl] = tbl
        if self.peek().kind == TokenKind.IDENT and not self.peek().is_kw("WHERE", "USING", "RETURNING"):
            stmt.table_aliases[self.advance().value.lower()] = tbl

        tdef = self.result.schema.get(tbl)
        if tdef and tdef.columns:
            stmt.write_cols.setdefault(tbl, set()).update(tdef.columns.keys())
        else:
            stmt.write_cols.setdefault(tbl, set()).add("*")

        if self.match_kw("WHERE"):
            stmt.predicate = self._parse_predicate(stmt)

        self._consume_until_semi()
        return stmt


def parse_sql(sql: str) -> ParseResult:
    tokens = tokenize(sql)
    return _Parser(tokens, sql).parse()
