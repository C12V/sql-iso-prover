from __future__ import annotations

from dataclasses import dataclass, field

from .lexer import Token, TokenKind, tokenize
from .predicates import LiteralVal, PredicateAtom, PredicateFormula, negate_dnf

VERSION_COLUMNS = {"version", "ver", "rev", "revision", "etag", "row_version"}
_CLAUSE_STOP_KWS = ("FROM", "WHERE", "GROUP", "HAVING", "ORDER", "LIMIT", "FOR", "UNION", "INTERSECT", "EXCEPT", "RETURNING")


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
    lock_mode: str | None = None
    has_aggregate: bool = False
    is_rmw_link: bool = False
    rmw_source_var: str | None = None
    atomic_cols: set[str] = field(default_factory=set)
    optimistic_lock: bool = False
    assigned_values: dict[str, LiteralVal | None] = field(default_factory=dict)
    inserted_values: dict[str, LiteralVal | None] = field(default_factory=dict)
    on_conflict_cols: list[str] = field(default_factory=list)
    on_conflict_action: str | None = None
    all_cols_read: bool = False
    subqueries: list[Statement] = field(default_factory=list)
    is_exists_subquery: bool = False
    is_derived_table: bool = False

    @property
    def primary_table(self) -> str:
        return self.tables[0] if self.tables else ""

    def read_columns_for(self, table: str) -> set[str]:
        t = table.lower()
        cols = set(self.read_cols.get(t, set())) | self.predicate.columns_for_table(t)
        for sq in self.subqueries:
            if t in sq.tables:
                cols |= sq.read_columns_for(t)
        return cols

    def write_columns_for(self, table: str) -> set[str]:
        return self.write_cols.get(table.lower(), set())

    def predicate_for_table(self, table: str) -> PredicateFormula:
        t = table.lower()
        base = self.predicate.filter_for_table(t)
        if not base.is_unrestricted:
            return base
        for sq in self.subqueries:
            if t in sq.tables:
                sp = sq.predicate_for_table(t)
                if not sp.is_unrestricted:
                    return sp
        return PredicateFormula()


@dataclass
class Transaction:
    name: str
    statements: list[Statement] = field(default_factory=list)
    isolation_hint: str | None = None
    begin_mode: str | None = None  # "DEFERRED", "IMMEDIATE", "EXCLUSIVE"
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
        self._cte_map: dict[str, list[Statement]] = {}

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

    def _consume_until_semi_or_rparen(self, inside_parens: bool) -> None:
        depth = 0
        while self.peek().kind != TokenKind.EOF:
            tok = self.peek()
            if tok.kind == TokenKind.TX_MARKER and not inside_parens:
                break
            if tok.kind == TokenKind.PUNCT:
                if tok.value == "(":
                    depth += 1
                elif tok.value == ")":
                    if inside_parens and depth == 0:
                        return
                    if depth > 0:
                        depth -= 1
                elif tok.value == ";" and depth == 0:
                    self.advance()
                    return
            self.advance()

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
                begin_mode = self._parse_begin()
                tx = self._ensure_tx()
                if begin_mode is not None:
                    tx.begin_mode = begin_mode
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
                stmts = self._parse_with()
                self._ensure_tx().statements.extend(stmts)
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

    def _parse_begin(self) -> str | None:
        words: list[str] = []
        while self.peek().kind != TokenKind.EOF:
            if self.peek().kind == TokenKind.PUNCT and self.peek().value == ";":
                self.advance()
                break
            words.append(self.advance().value.upper())
        for mode in ("IMMEDIATE", "EXCLUSIVE", "DEFERRED"):
            if mode in words:
                return mode
        return None

    def _parse_with(self) -> list[Statement]:
        self.advance()  # WITH
        self.match_kw("RECURSIVE")
        saved_ctes = dict(self._cte_map)
        local_ctes: dict[str, list[Statement]] = {}
        emitted: list[Statement] = []

        try:
            while self.peek().kind != TokenKind.EOF:
                if self.peek().kind != TokenKind.IDENT:
                    break
                cte_name = self.advance().value.lower()
                if self.peek().kind == TokenKind.PUNCT and self.peek().value == "(":
                    self._skip_balanced_parens()
                if not self.match_kw("AS"):
                    break
                self.match_kw("MATERIALIZED")
                if self.match_kw("NOT"):
                    self.match_kw("MATERIALIZED")
                if not self.match_punct("("):
                    break

                cte_stmts = self._parse_cte_body()
                self.match_punct(")")
                local_ctes[cte_name] = cte_stmts
                self._cte_map[cte_name] = cte_stmts

                for cs in cte_stmts:
                    if cs.kind in ("INSERT", "UPDATE", "DELETE"):
                        emitted.append(cs)

                if not self.match_punct(","):
                    break

            main_stmt: Statement | None = None
            if self.peek().is_kw("SELECT"):
                main_stmt = self._parse_select()
            elif self.peek().is_kw("INSERT"):
                main_stmt = self._parse_insert()
            elif self.peek().is_kw("UPDATE"):
                main_stmt = self._parse_update()
            elif self.peek().is_kw("DELETE"):
                main_stmt = self._parse_delete()

            if main_stmt is not None:
                # For SELECT-only CTEs, attach referenced read CTEs as subqueries if not already resolved.
                if not emitted:
                    for cte_name, cte_stmts in local_ctes.items():
                        for cs in cte_stmts:
                            if cs.kind == "SELECT" and cs not in main_stmt.subqueries:
                                main_stmt.subqueries.append(cs)
                                for tbl in cs.tables:
                                    if tbl not in main_stmt.tables:
                                        main_stmt.tables.append(tbl)
                                    for c in cs.read_columns_for(tbl):
                                        main_stmt.read_cols.setdefault(tbl, set()).add(c)
                emitted.append(main_stmt)
            return emitted
        finally:
            self._cte_map = saved_ctes

    def _parse_cte_body(self) -> list[Statement]:
        stmts: list[Statement] = []
        if self.peek().is_kw("SELECT"):
            stmts.append(self._parse_select(inside_parens=True))
        elif self.peek().is_kw("INSERT"):
            stmts.append(self._parse_insert(inside_parens=True))
        elif self.peek().is_kw("UPDATE"):
            stmts.append(self._parse_update(inside_parens=True))
        elif self.peek().is_kw("DELETE"):
            stmts.append(self._parse_delete(inside_parens=True))
        else:
            self._consume_until_semi_or_rparen(inside_parens=True)
        # Skip any trailing UNION/INTERSECT/EXCEPT branches inside the CTE body.
        while self.peek().is_kw("UNION", "INTERSECT", "EXCEPT"):
            self.advance()
            self.match_kw("ALL")
            if self.peek().is_kw("SELECT"):
                stmts.append(self._parse_select(inside_parens=True))
            else:
                self._consume_until_semi_or_rparen(inside_parens=True)
        return stmts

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

    def _merge_subquery(self, parent: Statement, sub: Statement, is_exists: bool = False, is_derived: bool = False) -> None:
        sub.is_exists_subquery = is_exists
        sub.is_derived_table = is_derived
        parent.subqueries.append(sub)
        for tbl in sub.tables:
            if tbl not in parent.tables:
                parent.tables.append(tbl)
            for col in sub.read_columns_for(tbl):
                parent.read_cols.setdefault(tbl, set()).add(col)

    def _parse_select(self, inside_parens: bool = False) -> Statement:
        start_tok = self.advance()
        stmt = Statement(kind="SELECT", line=start_tok.line)

        select_exprs: list[tuple[str, str]] = []
        paren_depth = 0
        while self.peek().kind != TokenKind.EOF:
            tok = self.peek()
            if paren_depth == 0 and tok.is_kw(*_CLAUSE_STOP_KWS):
                break
            if tok.kind == TokenKind.PUNCT and tok.value == ";" and paren_depth == 0:
                break
            if tok.kind == TokenKind.PUNCT and tok.value == ")":
                if paren_depth == 0:
                    if inside_parens:
                        break
                    self.advance()
                    continue
                paren_depth -= 1
                self.advance()
                continue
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
            if tok.kind == TokenKind.PUNCT and tok.value == "(":
                self.advance()
                if self.peek().is_kw("SELECT"):
                    sub = self._parse_select(inside_parens=True)
                    self._merge_subquery(stmt, sub)
                    self.match_punct(")")
                else:
                    paren_depth += 1
                continue
            self.advance()

        if self.match_kw("FROM"):
            self._parse_from_clause(stmt, inside_parens=inside_parens)

        if self.match_kw("WHERE"):
            stmt.predicate = self._parse_predicate(stmt)

        while self.peek().kind != TokenKind.EOF:
            tok = self.peek()
            if inside_parens and tok.kind == TokenKind.PUNCT and tok.value == ")":
                break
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
                if inside_parens:
                    break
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
                if real_tbl not in self._cte_map:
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

    def _parse_from_clause(self, stmt: Statement, inside_parens: bool = False) -> None:
        while self.peek().kind != TokenKind.EOF:
            if inside_parens and self.peek().kind == TokenKind.PUNCT and self.peek().value == ")":
                break
            if self.peek().is_kw("WHERE", "GROUP", "HAVING", "ORDER", "LIMIT", "FOR", "UNION", "INTERSECT", "EXCEPT"):
                break
            if self.peek().kind == TokenKind.PUNCT and self.peek().value == ";":
                break
            if self.peek().kind == TokenKind.PUNCT and self.peek().value == "(":
                self.advance()
                derived_sub: Statement | None = None
                if self.peek().is_kw("SELECT"):
                    derived_sub = self._parse_select(inside_parens=True)
                    self._merge_subquery(stmt, derived_sub, is_derived=True)
                else:
                    self._skip_subquery_inside_parens()
                    derived_sub = None
                if self.peek().kind == TokenKind.PUNCT and self.peek().value == ")":
                    self.advance()
                alias_name = ""
                if self.match_kw("AS"):
                    if self.peek().kind == TokenKind.IDENT:
                        alias_name = self.advance().value.lower()
                elif self.peek().kind == TokenKind.IDENT and not self.peek().is_kw(
                    "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "CROSS", "ON", "GROUP", "ORDER", "LIMIT", "FOR"
                ):
                    alias_name = self.advance().value.lower()
                if derived_sub is not None and alias_name and derived_sub.primary_table:
                    stmt.table_aliases[alias_name] = derived_sub.primary_table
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
                alias_name = ""
                if self.match_kw("AS"):
                    if self.peek().kind == TokenKind.IDENT:
                        alias_name = self.advance().value.lower()
                elif self.peek().kind == TokenKind.IDENT and not self.peek().is_kw(
                    "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "CROSS", "ON",
                    "GROUP", "HAVING", "ORDER", "LIMIT", "FOR", "UNION", "SET", "OUTER",
                    "NATURAL", "INTERSECT", "EXCEPT",
                ):
                    alias_name = self.advance().value.lower()

                if tbl in self._cte_map:
                    for cte_stmt in self._cte_map[tbl]:
                        self._merge_subquery(stmt, cte_stmt)
                        if alias_name and cte_stmt.primary_table:
                            stmt.table_aliases[alias_name] = cte_stmt.primary_table
                        if cte_stmt.primary_table:
                            stmt.table_aliases[tbl] = cte_stmt.primary_table
                else:
                    if tbl not in stmt.tables:
                        stmt.tables.append(tbl)
                    stmt.table_aliases[tbl] = tbl
                    if alias_name:
                        stmt.table_aliases[alias_name] = tbl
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
            if self.peek().kind == TokenKind.PUNCT and self.peek().value in (";", ",", ")"):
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
                if len(out) >= 32:
                    return out
                out.append(ca + cb)
        return out

    def _parse_linear_expr(
        self,
        stmt: Statement,
        all_cols: set[tuple[str, str]],
    ) -> tuple[dict[tuple[str, str], int], float, LiteralVal | None] | None:
        """Parse sum of signed column refs and numeric literals into (coeffs, const, single_lit)."""
        coeffs: dict[tuple[str, str], int] = {}
        const = 0.0
        terms = 0
        single_lit: LiteralVal | None = None

        sign = 1
        while True:
            if self.peek().kind == TokenKind.OP and self.peek().value in ("+", "-"):
                if terms == 0:
                    sign = -1 if self.advance().value == "-" else 1
                else:
                    break
            tok = self.peek()
            if tok.kind == TokenKind.IDENT and not tok.is_kw(
                "AND", "OR", "NOT", "IS", "IN", "BETWEEN", "LIKE", "ILIKE", "TRUE", "FALSE", "NULL",
                "EXISTS", "SELECT", "FROM", "WHERE", "GROUP", "ORDER", "LIMIT", "FOR", "UNION", "RETURNING",
            ):
                tbl_alias, col = self._parse_col_ref()
                tbl = self._resolve_table(tbl_alias, stmt.table_aliases, stmt.primary_table)
                all_cols.add((tbl, col))
                key = (tbl, col)
                coeffs[key] = coeffs.get(key, 0) + sign
                if coeffs[key] == 0:
                    del coeffs[key]
                terms += 1
            elif tok.kind == TokenKind.NUMBER:
                raw = self.advance().value
                val = float(raw) if "." in raw else int(raw)
                const += sign * val
                if terms == 0:
                    single_lit = LiteralVal("num", sign * val)
                else:
                    single_lit = None
                terms += 1
            else:
                if terms == 0:
                    lit = self._parse_literal()
                    if lit is not None:
                        return ({}, 0.0, lit)
                    return None
                break

            if self.peek().kind == TokenKind.OP and self.peek().value in ("+", "-"):
                sign = 1 if self.advance().value == "+" else -1
                continue
            break

        if terms == 0:
            return None
        if terms == 1 and single_lit is not None:
            return ({}, const, single_lit)
        return (coeffs, const, None)

    def _build_comparison_atom(
        self,
        lhs: tuple[dict[tuple[str, str], int], float, LiteralVal | None],
        op: str,
        rhs: tuple[dict[tuple[str, str], int], float, LiteralVal | None],
    ) -> list[tuple[PredicateAtom, ...]]:
        l_coeffs, l_const, l_lit = lhs
        r_coeffs, r_const, r_lit = rhs

        # Standard column op literal (string, bool, null, param, or number).
        if len(l_coeffs) == 1 and not r_coeffs and r_lit is not None:
            (tbl, col), coeff = next(iter(l_coeffs.items()))
            if coeff == 1 and l_const == 0.0:
                return [(PredicateAtom(tbl, col, op, value=r_lit),)]

        # Combine lhs - rhs op 0 into normalized coeffs op bound.
        diff: dict[tuple[str, str], int] = dict(l_coeffs)
        for k, v in r_coeffs.items():
            diff[k] = diff.get(k, 0) - v
            if diff[k] == 0:
                del diff[k]
        bound = r_const - l_const
        num_bound: int | float = int(bound) if float(bound).is_integer() else bound

        if len(diff) == 1:
            (tbl, col), coeff = next(iter(diff.items()))
            if coeff == 1:
                return [(PredicateAtom(tbl, col, op, value=LiteralVal("num", num_bound)),)]
            if coeff == -1:
                flip = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "=", "!=": "!="}
                nb = -num_bound
                return [(PredicateAtom(tbl, col, flip[op], value=LiteralVal("num", nb)),)]

        if len(diff) == 2:
            items = list(diff.items())
            (t1, c1), k1 = items[0]
            (t2, c2), k2 = items[1]
            if k1 == 1 and k2 == -1:
                return [(PredicateAtom(t1, c1, op, value=LiteralVal("num", num_bound), rhs_table=t2, rhs_column=c2),)]
            if k1 == -1 and k2 == 1:
                return [(PredicateAtom(t2, c2, op, value=LiteralVal("num", num_bound), rhs_table=t1, rhs_column=c1),)]

        return []

    def _parse_pred_factor(
        self,
        stmt: Statement,
        all_cols: set[tuple[str, str]],
    ) -> list[tuple[PredicateAtom, ...]]:
        if self.match_kw("NOT"):
            if self.match_kw("EXISTS"):
                if self.match_punct("(") and self.peek().is_kw("SELECT"):
                    sub = self._parse_select(inside_parens=True)
                    self._merge_subquery(stmt, sub, is_exists=True)
                    self.match_punct(")")
                else:
                    self._skip_balanced_parens()
                return []
            inner = self._parse_pred_factor(stmt, all_cols)
            return negate_dnf(inner)

        if self.match_kw("EXISTS"):
            if self.match_punct("(") and self.peek().is_kw("SELECT"):
                sub = self._parse_select(inside_parens=True)
                self._merge_subquery(stmt, sub, is_exists=True)
                self.match_punct(")")
            else:
                self._skip_balanced_parens()
            return []

        if self.match_punct("("):
            sub_clauses: list[tuple[PredicateAtom, ...]] = [()]
            self._parse_bool_or(stmt, sub_clauses, all_cols)
            self.match_punct(")")
            return [c for c in sub_clauses if c]

        if self.peek().kind not in (TokenKind.IDENT, TokenKind.NUMBER, TokenKind.OP):
            return []

        # Peek ahead for IS [NOT] NULL / [NOT] IN / BETWEEN on a plain column reference.
        saved_pos = self.pos
        if self.peek().kind == TokenKind.IDENT:
            tbl_alias, col = self._parse_col_ref()
            tbl = self._resolve_table(tbl_alias, stmt.table_aliases, stmt.primary_table)
            if self.match_kw("IS"):
                all_cols.add((tbl, col))
                negated = self.match_kw("NOT")
                if self.match_kw("NULL"):
                    op = "IS_NOT_NULL" if negated else "IS_NULL"
                    return [(PredicateAtom(tbl, col, op),)]
                return []

            if self.peek().is_kw("NOT") and self.peek(1).is_kw("IN"):
                all_cols.add((tbl, col))
                self.advance()
                self.advance()
                return self._parse_in_rhs(stmt, tbl, col, negated=True)

            if self.match_kw("IN"):
                all_cols.add((tbl, col))
                return self._parse_in_rhs(stmt, tbl, col, negated=False)

            if self.match_kw("BETWEEN"):
                all_cols.add((tbl, col))
                low = self._parse_literal()
                self.match_kw("AND")
                high = self._parse_literal()
                atoms: list[PredicateAtom] = []
                if low is not None:
                    atoms.append(PredicateAtom(tbl, col, ">=", value=low))
                if high is not None:
                    atoms.append(PredicateAtom(tbl, col, "<=", value=high))
                return [tuple(atoms)] if atoms else []

            self.pos = saved_pos

        lhs = self._parse_linear_expr(stmt, all_cols)
        if lhs is None:
            return []

        op_tok = self.match_op("=", "!=", "<>", "<", "<=", ">", ">=")
        if op_tok is None:
            return []
        op = "!=" if op_tok.value == "<>" else op_tok.value

        rhs = self._parse_linear_expr(stmt, all_cols)
        if rhs is None:
            return []

        return self._build_comparison_atom(lhs, op, rhs)

    def _parse_in_rhs(
        self,
        stmt: Statement,
        tbl: str,
        col: str,
        negated: bool,
    ) -> list[tuple[PredicateAtom, ...]]:
        vals: list[LiteralVal] = []
        if self.match_punct("("):
            if self.peek().is_kw("SELECT"):
                sub = self._parse_select(inside_parens=True)
                self._merge_subquery(stmt, sub, is_exists=True)
                self.match_punct(")")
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

    def _skip_subquery_inside_parens(self) -> None:
        depth = 1
        while self.peek().kind != TokenKind.EOF and depth > 0:
            tok = self.advance()
            if tok.kind == TokenKind.PUNCT and tok.value == "(":
                depth += 1
            elif tok.kind == TokenKind.PUNCT and tok.value == ")":
                depth -= 1

    def _parse_insert(self, inside_parens: bool = False) -> Statement:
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
            sub = self._parse_select(inside_parens=inside_parens)
            self._merge_subquery(stmt, sub)

        while self.peek().kind != TokenKind.EOF:
            tok = self.peek()
            if inside_parens and tok.kind == TokenKind.PUNCT and tok.value == ")":
                break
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
                                self._parse_assignments(stmt, tbl, inside_parens=inside_parens)
                continue
            if tok.kind == TokenKind.TX_MARKER or tok.is_kw("COMMIT", "ROLLBACK", "SELECT", "INSERT", "UPDATE", "DELETE"):
                break
            self.advance()

        return stmt

    def _parse_assignments(self, stmt: Statement, tbl: str, inside_parens: bool = False) -> None:
        while self.peek().kind != TokenKind.EOF:
            if inside_parens and self.peek().kind == TokenKind.PUNCT and self.peek().value == ")":
                break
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

            rhs_tokens: list[Token] = []
            depth = 0
            while self.peek().kind != TokenKind.EOF:
                tok = self.peek()
                if tok.kind == TokenKind.PUNCT:
                    if tok.value == "(":
                        depth += 1
                    elif tok.value == ")":
                        if depth == 0 and inside_parens:
                            break
                        if depth > 0:
                            depth -= 1
                    elif tok.value in (",", ";") and depth == 0:
                        break
                if depth == 0 and tok.is_kw("WHERE", "RETURNING"):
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

    def _parse_update(self, inside_parens: bool = False) -> Statement:
        start_tok = self.advance()
        stmt = Statement(kind="UPDATE", line=start_tok.line)
        tbl = self._parse_table_name()
        stmt.tables = [tbl]
        stmt.table_aliases[tbl] = tbl
        if self.peek().kind == TokenKind.IDENT and not self.peek().is_kw("SET"):
            stmt.table_aliases[self.advance().value.lower()] = tbl

        if self.match_kw("SET"):
            self._parse_assignments(stmt, tbl, inside_parens=inside_parens)

        if self.match_kw("WHERE"):
            stmt.predicate = self._parse_predicate(stmt)

        pred_cols = stmt.predicate.eq_columns_for_table(tbl)
        written = stmt.write_cols.get(tbl, set())
        if (pred_cols & VERSION_COLUMNS) and (written & VERSION_COLUMNS):
            stmt.optimistic_lock = True

        self._consume_until_semi_or_rparen(inside_parens)
        return stmt

    def _parse_delete(self, inside_parens: bool = False) -> Statement:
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

        self._consume_until_semi_or_rparen(inside_parens)
        return stmt


def parse_sql(sql: str) -> ParseResult:
    tokens = tokenize(sql)
    return _Parser(tokens, sql).parse()
