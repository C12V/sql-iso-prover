from __future__ import annotations

import ast
from pathlib import Path

from .sql_parser import ParseResult, ParseWarning, Schema, Statement, Transaction, parse_sql

_EXECUTE_METHODS = {"execute", "executemany"}
_FETCH_METHODS = {"fetchone", "fetchall", "fetchmany"}


def _eval_sql_expr(node: ast.AST, env: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                parts.append(part.value)
            elif isinstance(part, ast.FormattedValue):
                parts.append(":_expr")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _eval_sql_expr(node.left, env)
        right = _eval_sql_expr(node.right, env)
        if left is not None and right is not None:
            return left + right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        base = _eval_sql_expr(node.func.value, env)
        if base is not None:
            return base.replace("{}", ":_expr")
    return None


def _collect_names(node: ast.AST | None) -> set[str]:
    if node is None:
        return set()
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


class _FunctionExtractor(ast.NodeVisitor):
    def __init__(self, tx_name: str, schema: Schema, warnings: list[ParseWarning]):
        self.tx_name = tx_name
        self.schema = schema
        self.warnings = warnings
        self.sql_vars: dict[str, str] = {}
        self.fetch_vars: set[str] = set()
        self.last_select_tables: list[str] = []
        self.statements: list[Statement] = []
        self.tx_blocks: list[Transaction] = []
        self._tx_counter = 0

    def _is_execute_call(self, call: ast.Call) -> bool:
        return isinstance(call.func, ast.Attribute) and call.func.attr in _EXECUTE_METHODS

    def _is_fetch_call(self, call: ast.Call) -> bool:
        return isinstance(call.func, ast.Attribute) and call.func.attr in _FETCH_METHODS

    def _is_commit_or_rollback(self, call: ast.Call) -> str | None:
        if isinstance(call.func, ast.Attribute) and call.func.attr in ("commit", "rollback"):
            return call.func.attr
        return None

    def _flush_tx(self) -> None:
        if not self.statements:
            return
        self._tx_counter += 1
        name = self.tx_name if self._tx_counter == 1 else f"{self.tx_name}_{self._tx_counter}"
        self.tx_blocks.append(Transaction(name=name, statements=list(self.statements), source="python"))
        self.statements.clear()
        self.fetch_vars.clear()
        self.last_select_tables.clear()

    def _handle_execute(self, call: ast.Call, assigned_to: str | None = None, in_branch: bool = False) -> None:
        if not call.args:
            return
        sql = _eval_sql_expr(call.args[0], self.sql_vars)
        if sql is None:
            self.warnings.append(
                ParseWarning(
                    code="UNSUPPORTED_CONSTRUCT",
                    message="Dynamic SQL expression in execute() cannot be statically parsed",
                    line=call.lineno,
                )
            )
            return
        parsed = parse_sql(sql)
        self.warnings.extend(parsed.warnings)
        for tbl_name, tdef in parsed.schema.tables.items():
            self.schema.tables[tbl_name] = tdef

        param_names: set[str] = set()
        for extra in call.args[1:]:
            param_names.update(_collect_names(extra))
        for kw in call.keywords:
            param_names.update(_collect_names(kw.value))

        for tx in parsed.transactions:
            for stmt in tx.statements:
                stmt.line = call.lineno
                if stmt.kind == "SELECT":
                    self.last_select_tables = list(stmt.tables)
                    if assigned_to:
                        self.fetch_vars.add(assigned_to)
                elif stmt.kind in ("UPDATE", "DELETE", "INSERT"):
                    used_fetch = param_names & self.fetch_vars
                    if used_fetch or (in_branch and self.fetch_vars):
                        stmt.is_rmw_link = True
                        stmt.rmw_source_var = next(iter(used_fetch or self.fetch_vars))
                self.statements.append(stmt)

        if sql.strip().upper().startswith(("COMMIT", "ROLLBACK")):
            self._flush_tx()

    def _visit_stmt(self, node: ast.stmt, in_branch: bool = False) -> None:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if isinstance(node.value, ast.Call):
                if self._is_execute_call(node.value):
                    self._handle_execute(node.value, assigned_to=targets[0] if targets else None, in_branch=in_branch)
                    return
                if self._is_fetch_call(node.value):
                    for t in targets:
                        self.fetch_vars.add(t)
                    return
            val_sql = _eval_sql_expr(node.value, self.sql_vars)
            if val_sql is not None:
                for t in targets:
                    self.sql_vars[t] = val_sql
                return
            rhs_names = _collect_names(node.value)
            if rhs_names & self.fetch_vars:
                for t in targets:
                    self.fetch_vars.add(t)
            return

        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            if isinstance(node.value, ast.Call):
                if self._is_execute_call(node.value):
                    self._handle_execute(node.value, assigned_to=node.target.id, in_branch=in_branch)
                    return
                if self._is_fetch_call(node.value):
                    self.fetch_vars.add(node.target.id)
                    return
            val_sql = _eval_sql_expr(node.value, self.sql_vars)
            if val_sql is not None:
                self.sql_vars[node.target.id] = val_sql
            elif _collect_names(node.value) & self.fetch_vars:
                self.fetch_vars.add(node.target.id)
            return

        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            if self._is_execute_call(node.value):
                self._handle_execute(node.value, in_branch=in_branch)
                return
            if self._is_commit_or_rollback(node.value):
                self._flush_tx()
                return

        if isinstance(node, ast.If):
            cond_uses_fetch = bool(_collect_names(node.test) & self.fetch_vars)
            for child in node.body:
                self._visit_stmt(child, in_branch=in_branch or cond_uses_fetch)
            for child in node.orelse:
                self._visit_stmt(child, in_branch=in_branch or cond_uses_fetch)
            return

        if isinstance(node, (ast.With, ast.AsyncWith)):
            self._flush_tx()
            for child in node.body:
                self._visit_stmt(child, in_branch=in_branch)
            self._flush_tx()
            return

        if isinstance(node, (ast.For, ast.While, ast.Try)):
            for field_name in ("body", "orelse", "finalbody"):
                for child in getattr(node, field_name, []):
                    if isinstance(child, ast.stmt):
                        self._visit_stmt(child, in_branch=in_branch)
            for handler in getattr(node, "handlers", []):
                for child in handler.body:
                    self._visit_stmt(child, in_branch=in_branch)


def extract_from_python_source(source: str, filename: str = "<string>") -> ParseResult:
    tree = ast.parse(source, filename=filename)
    result = ParseResult()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ext = _FunctionExtractor(node.name, result.schema, result.warnings)
            for stmt in node.body:
                ext._visit_stmt(stmt)
            ext._flush_tx()
            result.transactions.extend(ext.tx_blocks)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    ext = _FunctionExtractor(f"{node.name}.{item.name}", result.schema, result.warnings)
                    for stmt in item.body:
                        ext._visit_stmt(stmt)
                    ext._flush_tx()
                    result.transactions.extend(ext.tx_blocks)

    module_stmts = [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    if module_stmts:
        ext = _FunctionExtractor("module_tx", result.schema, result.warnings)
        for stmt in module_stmts:
            ext._visit_stmt(stmt)
        ext._flush_tx()
        result.transactions.extend(ext.tx_blocks)

    return result


def extract_from_python_file(path: str | Path) -> ParseResult:
    p = Path(path)
    return extract_from_python_source(p.read_text(encoding="utf-8"), filename=str(p))
