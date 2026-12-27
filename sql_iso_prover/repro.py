from __future__ import annotations

from dataclasses import dataclass
import json
import subprocess
import sys

from .analyzer import Anomaly
from .planner import PlanReport
from .predicates import LiteralVal
from .sql_parser import Schema, Statement, Transaction


@dataclass(frozen=True)
class DynamicResult:
    anomaly_kind: str
    reproduced: bool
    details: str
    script: str = ""


def _sqlite_type(col_type: str) -> str:
    t = col_type.upper()
    if any(k in t for k in ("INT", "BOOL")):
        return "INTEGER"
    if any(k in t for k in ("REAL", "FLOAT", "DOUBLE", "DEC", "NUM")):
        return "REAL"
    return "TEXT"


def _sql_lit(val: object) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, (int, float)):
        return repr(val)
    escaped = str(val).replace("'", "''")
    return f"'{escaped}'"


def _lit_to_py(lv: LiteralVal | None, fallback: object = 1) -> object:
    if lv is None or lv.kind == "param":
        return fallback
    if lv.kind == "bool":
        return 1 if lv.value else 0
    if lv.kind == "null":
        return None
    return lv.value


def _infer_table_columns(
    table: str,
    schema: Schema,
    stmts: list[Statement],
) -> tuple[list[tuple[str, str]], str]:
    tdef = schema.get(table)
    pk_col = "id"
    cols: dict[str, str] = {}

    if tdef:
        if tdef.primary_key:
            pk_col = tdef.primary_key[0].lower()
        for cname, cdef in tdef.columns.items():
            cols[cname.lower()] = _sqlite_type(cdef.data_type)

    if pk_col not in cols:
        cols[pk_col] = "INTEGER"

    for s in stmts:
        if table not in s.tables:
            continue
        for c in s.read_columns_for(table) | s.write_columns_for(table):
            if c != "*" and c not in cols:
                cols[c] = "INTEGER"
        for c, lv in {**s.assigned_values, **s.inserted_values}.items():
            if c not in cols:
                cols[c] = "TEXT" if (lv is not None and lv.kind == "str") else "INTEGER"
            elif lv is not None and lv.kind == "str" and cols[c] == "INTEGER" and not tdef:
                cols[c] = "TEXT"
        for a in s.predicate_for_table(table).atoms():
            c = a.column.lower()
            if c not in cols:
                is_str = a.value is not None and a.value.kind == "str"
                cols[c] = "TEXT" if is_str else "INTEGER"

    ordered: list[tuple[str, str]] = [(pk_col, cols[pk_col])]
    for c in sorted(cols):
        if c != pk_col:
            ordered.append((c, cols[c]))
    return ordered, pk_col


def _predicate_sql(stmt: Statement, table: str, pk_col: str, default_pk: int) -> str:
    pred = stmt.predicate_for_table(table)
    if pred.is_unrestricted:
        return f"{pk_col} = {default_pk}"
    clause = pred.clauses[0]
    parts: list[str] = []
    for a in clause:
        if a.is_diff_atom:
            continue
        col = a.column.lower()
        if a.op == "IS_NULL":
            parts.append(f"{col} IS NULL")
        elif a.op == "IS_NOT_NULL":
            parts.append(f"{col} IS NOT NULL")
        elif a.op in ("IN", "NOT_IN"):
            kw = "IN" if a.op == "IN" else "NOT IN"
            vals = ", ".join(_sql_lit(_lit_to_py(v, default_pk)) for v in a.values)
            parts.append(f"{col} {kw} ({vals})")
        else:
            fallback = default_pk if col == pk_col else 1
            val = _lit_to_py(a.value, fallback)
            parts.append(f"{col} {a.op} {_sql_lit(val)}")
    return " AND ".join(parts) if parts else f"{pk_col} = {default_pk}"


def _extract_pk_val(stmt: Statement, table: str, pk_col: str, fallback: int) -> object:
    pred = stmt.predicate_for_table(table)
    if not pred.is_unrestricted:
        for a in pred.clauses[0]:
            if a.column.lower() == pk_col and a.op == "=" and a.value is not None and a.value.kind != "param":
                return _lit_to_py(a.value, fallback)
    if stmt.kind == "INSERT" and pk_col in stmt.inserted_values:
        return _lit_to_py(stmt.inserted_values[pk_col], fallback)
    return fallback


def _select_and_write_for_tx(tx: Transaction | None, table: str) -> tuple[Statement | None, Statement | None]:
    if tx is None:
        return None, None
    sel = next((s for s in tx.statements if s.kind == "SELECT" and table in s.tables), None)
    wrt = next((s for s in tx.statements if s.kind in ("UPDATE", "INSERT", "DELETE") and table in s.tables), None)
    return sel, wrt


def _build_skew_script(anomaly: Anomaly, report: PlanReport, schema: Schema) -> str:
    e0 = anomaly.edges[0]
    table = e0.table
    tx_map = report.result.dsg.tx_map
    tx1_name = e0.src
    tx2_name = e0.dst if e0.dst != e0.src else e0.src
    tx1 = tx_map.get(tx1_name)
    tx2 = tx_map.get(tx2_name)

    sel1, wrt1 = _select_and_write_for_tx(tx1, table)
    sel2, wrt2 = _select_and_write_for_tx(tx2, table)
    stmts = [s for s in (sel1, wrt1, sel2, wrt2) if s is not None]
    cols, pk_col = _infer_table_columns(table, schema, stmts)
    col_names = [c for c, _ in cols]
    col_defs = ", ".join(
        f"{c} {t} PRIMARY KEY" if c == pk_col else f"{c} {t}"
        for c, t in cols
    )
    create_sql = f"CREATE TABLE {table} ({col_defs})"

    if wrt1 is not None and wrt1.kind == "INSERT":
        seed_rows_sql: list[str] = []
        pred_sql = _predicate_sql(sel1, table, pk_col, 1) if sel1 else "1=1"
        r_sql = f"SELECT COUNT(*) FROM {table} WHERE {pred_sql}"

        def ins_sql(stmt: Statement | None, pk_val: int) -> str:
            vals: dict[str, object] = {}
            for c, t in cols:
                if c == pk_col:
                    vals[c] = pk_val
                elif stmt and c in stmt.inserted_values:
                    vals[c] = _lit_to_py(stmt.inserted_values[c], 1 if t != "TEXT" else "v")
                else:
                    vals[c] = 1 if t != "TEXT" else "v"
            cn = ", ".join(vals.keys())
            vs = ", ".join(_sql_lit(v) for v in vals.values())
            return f"INSERT INTO {table} ({cn}) VALUES ({vs})"

        pk1 = _extract_pk_val(wrt1, table, pk_col, 1)
        pk2 = _extract_pk_val(wrt2, table, pk_col, 2) if wrt2 else 2
        if pk2 == pk1:
            pk2 = (pk1 + 1) if isinstance(pk1, int) else 2
        w1_sql = ins_sql(wrt1, int(pk1) if isinstance(pk1, int) else 1)
        w2_sql = ins_sql(wrt2 or wrt1, int(pk2) if isinstance(pk2, int) else 2)
        expected_violation = "final_count > 1"
        init_count_expr = "0"
    else:
        pk1 = _extract_pk_val(wrt1, table, pk_col, 1) if wrt1 else 1
        pk2 = _extract_pk_val(wrt2, table, pk_col, 2) if wrt2 else 2
        if pk2 == pk1:
            pk2 = (pk1 + 1) if isinstance(pk1, int) else 2

        base_row: dict[str, object] = {}
        for c, t in cols:
            base_row[c] = "seed" if t == "TEXT" else 1
        if sel1 is not None:
            pred = sel1.predicate_for_table(table)
            if not pred.is_unrestricted:
                for a in pred.clauses[0]:
                    if a.op == "=" and not a.is_diff_atom and a.value is not None and a.value.kind != "param":
                        base_row[a.column.lower()] = _lit_to_py(a.value, base_row.get(a.column.lower(), 1))

        def make_seed(pk_val: object) -> str:
            row = dict(base_row)
            row[pk_col] = pk_val
            cn = ", ".join(col_names)
            vs = ", ".join(_sql_lit(row[c]) for c in col_names)
            return f"INSERT INTO {table} ({cn}) VALUES ({vs})"

        seed_rows_sql = [make_seed(pk1), make_seed(pk2)]
        pred_sql = _predicate_sql(sel1, table, pk_col, int(pk1) if isinstance(pk1, int) else 1) if sel1 else "1=1"
        r_sql = f"SELECT COUNT(*) FROM {table} WHERE {pred_sql}"

        def make_upd(stmt: Statement | None, pk_val: object) -> str:
            if stmt is None or stmt.kind == "DELETE":
                return f"DELETE FROM {table} WHERE {pk_col} = {_sql_lit(pk_val)}"
            assigns: list[str] = []
            for c, lv in stmt.assigned_values.items():
                if c == pk_col:
                    continue
                cur = base_row.get(c, 1)
                if lv is not None and lv.kind != "param":
                    assigns.append(f"{c} = {_sql_lit(_lit_to_py(lv, 0))}")
                else:
                    new_v = "updated" if isinstance(cur, str) else (0 if cur != 0 else 1)
                    assigns.append(f"{c} = {_sql_lit(new_v)}")
            if not assigns:
                target = next((c for c in col_names if c != pk_col), pk_col)
                cur = base_row.get(target, 1)
                new_v = "updated" if isinstance(cur, str) else (0 if cur != 0 else 1)
                assigns.append(f"{target} = {_sql_lit(new_v)}")
            return f"UPDATE {table} SET {', '.join(assigns)} WHERE {pk_col} = {_sql_lit(pk_val)}"

        w1_sql = make_upd(wrt1, pk1)
        w2_sql = make_upd(wrt2 or wrt1, pk2)
        expected_violation = "r1 >= 1 and r2 >= 1 and final_count == 0"
        init_count_expr = "2"

    seed_block = "\n".join(f"    setup.execute({s!r})" for s in seed_rows_sql)
    return f"""import json
import sqlite3
import threading
import uuid


def run_repro():
    uri = f"file:repro_{{uuid.uuid4().hex}}?mode=memory&cache=shared"
    setup = sqlite3.connect(uri, uri=True, isolation_level=None)
    setup.execute({create_sql!r})
{seed_block}

    barrier_read = threading.Barrier(2, timeout=5)
    t1_committed = threading.Event()
    observed = {{}}
    errors = []

    def worker_t1():
        conn = sqlite3.connect(uri, uri=True, isolation_level=None)
        try:
            conn.execute("PRAGMA read_uncommitted = true")
            conn.execute("BEGIN DEFERRED")
            observed["r1"] = conn.execute({r_sql!r}).fetchone()[0]
            barrier_read.wait()
            conn.execute({w1_sql!r})
            conn.execute("COMMIT")
            t1_committed.set()
        except Exception as exc:
            errors.append(f"T1: {{exc}}")
            t1_committed.set()
        finally:
            conn.close()

    def worker_t2():
        conn = sqlite3.connect(uri, uri=True, isolation_level=None)
        try:
            conn.execute("PRAGMA read_uncommitted = true")
            conn.execute("BEGIN DEFERRED")
            observed["r2"] = conn.execute({r_sql!r}).fetchone()[0]
            barrier_read.wait()
            t1_committed.wait(timeout=5)
            conn.execute({w2_sql!r})
            conn.execute("COMMIT")
        except Exception as exc:
            errors.append(f"T2: {{exc}}")
        finally:
            conn.close()

    th1 = threading.Thread(target=worker_t1)
    th2 = threading.Thread(target=worker_t2)
    th1.start()
    th2.start()
    th1.join(timeout=5)
    th2.join(timeout=5)

    final_count = setup.execute({r_sql!r}).fetchone()[0]
    setup.close()
    r1 = observed.get("r1")
    r2 = observed.get("r2")
    reproduced = (not errors) and ({expected_violation})
    return {{
        "anomaly_kind": {anomaly.kind!r},
        "reproduced": bool(reproduced),
        "details": f"init={init_count_expr}, r1={{r1}}, r2={{r2}}, final={{final_count}}" + (f", errors={{errors}}" if errors else ""),
    }}


if __name__ == "__main__":
    print(json.dumps(run_repro()))
"""


def _build_lost_update_script(anomaly: Anomaly, report: PlanReport, schema: Schema) -> str:
    e0 = anomaly.edges[0]
    table = e0.table
    tx_map = report.result.dsg.tx_map
    tx1 = tx_map.get(e0.src)
    tx2 = tx_map.get(e0.dst)
    sel1, wrt1 = _select_and_write_for_tx(tx1, table)
    _, wrt2 = _select_and_write_for_tx(tx2, table)
    stmts = [s for s in (sel1, wrt1, wrt2) if s is not None]
    cols, pk_col = _infer_table_columns(table, schema, stmts)
    col_defs = ", ".join(
        f"{c} {t} PRIMARY KEY" if c == pk_col else f"{c} {t}"
        for c, t in cols
    )
    create_sql = f"CREATE TABLE {table} ({col_defs})"

    target_col = next(
        (c for c in sorted(e0.columns) if c != "*" and c != pk_col),
        next((c for c, _ in cols if c != pk_col), pk_col),
    )
    pk_val = _extract_pk_val(wrt1 or sel1, table, pk_col, 1) if (wrt1 or sel1) else 1
    seed_vals = []
    seed_cols = []
    for c, t in cols:
        seed_cols.append(c)
        if c == pk_col:
            seed_vals.append(_sql_lit(pk_val))
        elif c == target_col:
            seed_vals.append("100")
        else:
            seed_vals.append(_sql_lit("seed" if t == "TEXT" else 0))

    seed_sql = f"INSERT INTO {table} ({', '.join(seed_cols)}) VALUES ({', '.join(seed_vals)})"
    read_sql = f"SELECT {target_col} FROM {table} WHERE {pk_col} = {_sql_lit(pk_val)}"
    w1_sql = f"UPDATE {table} SET {target_col} = ? WHERE {pk_col} = {_sql_lit(pk_val)}"
    w2_sql = f"UPDATE {table} SET {target_col} = ? WHERE {pk_col} = {_sql_lit(pk_val)}"

    return f"""import json
import sqlite3
import threading
import uuid


def run_repro():
    uri = f"file:repro_{{uuid.uuid4().hex}}?mode=memory&cache=shared"
    setup = sqlite3.connect(uri, uri=True, isolation_level=None)
    setup.execute({create_sql!r})
    setup.execute({seed_sql!r})

    barrier_read = threading.Barrier(2, timeout=5)
    t1_committed = threading.Event()
    observed = {{}}
    errors = []

    def worker_t1():
        conn = sqlite3.connect(uri, uri=True, isolation_level=None)
        try:
            conn.execute("PRAGMA read_uncommitted = true")
            conn.execute("BEGIN DEFERRED")
            val = conn.execute({read_sql!r}).fetchone()[0]
            observed["r1"] = val
            barrier_read.wait()
            conn.execute({w1_sql!r}, (val - 10,))
            conn.execute("COMMIT")
            t1_committed.set()
        except Exception as exc:
            errors.append(f"T1: {{exc}}")
            t1_committed.set()
        finally:
            conn.close()

    def worker_t2():
        conn = sqlite3.connect(uri, uri=True, isolation_level=None)
        try:
            conn.execute("PRAGMA read_uncommitted = true")
            conn.execute("BEGIN DEFERRED")
            val = conn.execute({read_sql!r}).fetchone()[0]
            observed["r2"] = val
            barrier_read.wait()
            t1_committed.wait(timeout=5)
            conn.execute({w2_sql!r}, (val - 20,))
            conn.execute("COMMIT")
        except Exception as exc:
            errors.append(f"T2: {{exc}}")
        finally:
            conn.close()

    th1 = threading.Thread(target=worker_t1)
    th2 = threading.Thread(target=worker_t2)
    th1.start()
    th2.start()
    th1.join(timeout=5)
    th2.join(timeout=5)

    final_val = setup.execute({read_sql!r}).fetchone()[0]
    setup.close()
    reproduced = (not errors) and final_val == 80
    return {{
        "anomaly_kind": {anomaly.kind!r},
        "reproduced": bool(reproduced),
        "details": f"init=100, r1={{observed.get('r1')}}, r2={{observed.get('r2')}}, final={{final_val}}, expected_serial=70" + (f", errors={{errors}}" if errors else ""),
    }}


if __name__ == "__main__":
    print(json.dumps(run_repro()))
"""


def _build_read_skew_script(anomaly: Anomaly, report: PlanReport, schema: Schema) -> str:
    e0 = anomaly.edges[0]
    table = e0.table
    cols, pk_col = _infer_table_columns(table, schema, [])
    col_defs = ", ".join(
        f"{c} {t} PRIMARY KEY" if c == pk_col else f"{c} {t}"
        for c, t in cols
    )
    target_col = next(
        (c for c in sorted(e0.columns) if c != "*" and c != pk_col),
        next((c for c, _ in cols if c != pk_col), pk_col),
    )
    create_sql = f"CREATE TABLE {table} ({col_defs})"

    def make_seed(pk_val: int, val: int) -> str:
        cs = [c for c, _ in cols]
        vs = [
            _sql_lit(pk_val) if c == pk_col else (_sql_lit(val) if c == target_col else _sql_lit(0))
            for c, _ in cols
        ]
        return f"INSERT INTO {table} ({', '.join(cs)}) VALUES ({', '.join(vs)})"

    return f"""import json
import sqlite3
import threading
import uuid


def run_repro():
    uri = f"file:repro_{{uuid.uuid4().hex}}?mode=memory&cache=shared"
    setup = sqlite3.connect(uri, uri=True, isolation_level=None)
    setup.execute({create_sql!r})
    setup.execute({make_seed(1, 100)!r})
    setup.execute({make_seed(2, 100)!r})

    t1_read1 = threading.Event()
    t2_committed = threading.Event()
    observed = {{}}
    errors = []

    def reader():
        conn = sqlite3.connect(uri, uri=True, isolation_level=None)
        try:
            conn.execute("PRAGMA read_uncommitted = true")
            r1 = conn.execute("SELECT {target_col} FROM {table} WHERE {pk_col} = 1").fetchone()[0]
            observed["r1"] = r1
            t1_read1.set()
            t2_committed.wait(timeout=5)
            r2 = conn.execute("SELECT {target_col} FROM {table} WHERE {pk_col} = 2").fetchone()[0]
            observed["r2"] = r2
        except Exception as exc:
            errors.append(f"T1: {{exc}}")
            t1_read1.set()
        finally:
            conn.close()

    def writer():
        conn = sqlite3.connect(uri, uri=True, isolation_level=None)
        try:
            t1_read1.wait(timeout=5)
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("UPDATE {table} SET {target_col} = 90 WHERE {pk_col} = 1")
            conn.execute("UPDATE {table} SET {target_col} = 110 WHERE {pk_col} = 2")
            conn.execute("COMMIT")
            t2_committed.set()
        except Exception as exc:
            errors.append(f"T2: {{exc}}")
            t2_committed.set()
        finally:
            conn.close()

    th1 = threading.Thread(target=reader)
    th2 = threading.Thread(target=writer)
    th1.start()
    th2.start()
    th1.join(timeout=5)
    th2.join(timeout=5)
    setup.close()

    r1 = observed.get("r1")
    r2 = observed.get("r2")
    reproduced = (not errors) and (r1 is not None and r2 is not None and (r1 + r2) != 200)
    return {{
        "anomaly_kind": {anomaly.kind!r},
        "reproduced": bool(reproduced),
        "details": f"r1={{r1}}, r2={{r2}}, observed_sum={{r1 + r2 if r1 is not None and r2 is not None else None}}, invariant_sum=200",
    }}


if __name__ == "__main__":
    print(json.dumps(run_repro()))
"""


def _build_deadlock_script(anomaly: Anomaly) -> str:
    edges = anomaly.edges
    steps: list[tuple[str, str, str]] = []
    if len(edges) == 1 and edges[0].src == edges[0].dst:
        parts = edges[0].table.split("->")
        r1 = parts[0] if parts else "A"
        r2 = parts[1] if len(parts) > 1 else "B"
        steps = [(f"{edges[0].src}#1", r1, r2), (f"{edges[0].src}#2", r2, r1)]
    else:
        for e in edges:
            parts = e.table.split("->")
            r1 = parts[0] if parts else "A"
            r2 = parts[1] if len(parts) > 1 else "B"
            steps.append((e.src, r1, r2))

    return f"""import json
import threading


def run_repro():
    steps = {steps!r}
    locks = {{}}
    for _, r1, r2 in steps:
        locks.setdefault(r1, threading.Lock())
        locks.setdefault(r2, threading.Lock())

    barrier = threading.Barrier(len(steps), timeout=5)
    barrier_after = threading.Barrier(len(steps), timeout=5)
    blocked = []
    guard = threading.Lock()

    def worker(name, first, second):
        locks[first].acquire()
        try:
            barrier.wait()
            got = locks[second].acquire(timeout=0.15)
            if not got:
                with guard:
                    blocked.append(f"{{name}}:WAIT({{second}})")
            else:
                locks[second].release()
            barrier_after.wait()
        finally:
            locks[first].release()

    threads = [threading.Thread(target=worker, args=s) for s in steps]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    reproduced = len(blocked) == len(steps)
    return {{
        "anomaly_kind": {anomaly.kind!r},
        "reproduced": bool(reproduced),
        "details": f"cycle_len={{len(steps)}}, blocked={{blocked}}",
    }}


if __name__ == "__main__":
    print(json.dumps(run_repro()))
"""


def generate_repro_script(report: PlanReport, schema: Schema, anomaly_index: int = 0) -> str:
    anomalies = report.result.anomalies
    if not anomalies:
        return "import json\nif __name__ == '__main__':\n    print(json.dumps({'anomaly_kind': None, 'reproduced': False, 'details': 'No anomalies'}))\n"
    anomaly = anomalies[anomaly_index]
    if anomaly.kind in ("PHANTOM_WRITE_SKEW", "WRITE_SKEW"):
        return _build_skew_script(anomaly, report, schema)
    if anomaly.kind == "LOST_UPDATE":
        return _build_lost_update_script(anomaly, report, schema)
    if anomaly.kind == "READ_SKEW":
        return _build_read_skew_script(anomaly, report, schema)
    if anomaly.kind == "LOCK_ORDER_DEADLOCK":
        return _build_deadlock_script(anomaly)
    return _build_skew_script(anomaly, report, schema)


def verify_dynamic(report: PlanReport, schema: Schema) -> list[DynamicResult]:
    results: list[DynamicResult] = []
    for idx, anomaly in enumerate(report.result.anomalies):
        script = generate_repro_script(report, schema, anomaly_index=idx)
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode != 0:
                results.append(
                    DynamicResult(
                        anomaly_kind=anomaly.kind,
                        reproduced=False,
                        details=proc.stderr.strip() or f"exit code {proc.returncode}",
                        script=script,
                    )
                )
                continue
            payload = json.loads(proc.stdout.strip())
            results.append(
                DynamicResult(
                    anomaly_kind=payload.get("anomaly_kind", anomaly.kind),
                    reproduced=bool(payload.get("reproduced", False)),
                    details=str(payload.get("details", "")),
                    script=script,
                )
            )
        except Exception as exc:
            results.append(
                DynamicResult(
                    anomaly_kind=anomaly.kind,
                    reproduced=False,
                    details=str(exc),
                    script=script,
                )
            )
    return results
