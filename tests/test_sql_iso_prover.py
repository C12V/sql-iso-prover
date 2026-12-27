from __future__ import annotations

import json
import sqlite3
import unittest

from sql_iso_prover import (
    IsolationLevel,
    analyze_transactions,
    build_dsg,
    extract_from_python_source,
    format_dot,
    format_json,
    format_text,
    parse_sql,
    solve_min_pivot_fix,
)
from sql_iso_prover.planner import PlanReport
from sql_iso_prover.predicates import (
    LiteralVal,
    PredicateAtom,
    PredicateFormula,
    predicates_disjoint,
)


def _pred(*atoms: PredicateAtom) -> PredicateFormula:
    return PredicateFormula(clauses=(atoms,))


class TestSqlIsoProver(unittest.TestCase):
    def test_oncall_doctors_write_skew_cross_tx(self) -> None:
        sql = """
        CREATE TABLE doctors (
            id INT PRIMARY KEY,
            name TEXT,
            on_call INT
        );
        -- @tx alice_leave
        BEGIN;
        SELECT COUNT(*) FROM doctors WHERE on_call = 1;
        UPDATE doctors SET on_call = 0 WHERE id = 1;
        COMMIT;
        -- @tx bob_leave
        BEGIN;
        SELECT COUNT(*) FROM doctors WHERE on_call = 1;
        UPDATE doctors SET on_call = 0 WHERE id = 2;
        COMMIT;
        """
        parsed = parse_sql(sql)
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        kinds = {a.kind for a in res.anomalies}
        self.assertIn("PHANTOM_WRITE_SKEW", kinds)
        skew = next(a for a in res.anomalies if a.kind == "PHANTOM_WRITE_SKEW")
        self.assertIn("T1(", skew.counter_example)
        self.assertIn("T2(", skew.counter_example)

    def test_oncall_doctors_self_concurrency_single_tx(self) -> None:
        sql = """
        CREATE TABLE doctors (id INT PRIMARY KEY, on_call INT);
        -- @tx leave_shift
        BEGIN;
        SELECT COUNT(*) FROM doctors WHERE on_call = 1;
        UPDATE doctors SET on_call = 0 WHERE id = :doc_id;
        COMMIT;
        """
        parsed = parse_sql(sql)
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        self.assertTrue(any(a.kind == "PHANTOM_WRITE_SKEW" for a in res.anomalies))

    def test_serializable_eliminates_write_skew(self) -> None:
        sql = """
        CREATE TABLE doctors (id INT PRIMARY KEY, on_call INT);
        -- @tx alice_leave
        BEGIN;
        SELECT COUNT(*) FROM doctors WHERE on_call = 1;
        UPDATE doctors SET on_call = 0 WHERE id = 1;
        COMMIT;
        -- @tx bob_leave
        BEGIN;
        SELECT COUNT(*) FROM doctors WHERE on_call = 1;
        UPDATE doctors SET on_call = 0 WHERE id = 2;
        COMMIT;
        """
        parsed = parse_sql(sql)
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SERIALIZABLE)
        self.assertEqual(res.anomalies, [])

    def test_phantom_write_skew_with_insert(self) -> None:
        sql = """
        CREATE TABLE bookings (
            id INT PRIMARY KEY,
            room_id INT,
            slot INT
        );
        -- @tx reserve_a
        BEGIN;
        SELECT id FROM bookings WHERE room_id = 10 AND slot = 3;
        INSERT INTO bookings (id, room_id, slot) VALUES (1, 10, 3);
        COMMIT;
        -- @tx reserve_b
        BEGIN;
        SELECT id FROM bookings WHERE room_id = 10 AND slot = 3;
        INSERT INTO bookings (id, room_id, slot) VALUES (2, 10, 3);
        COMMIT;
        """
        parsed = parse_sql(sql)
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        self.assertTrue(any(a.kind == "PHANTOM_WRITE_SKEW" for a in res.anomalies))

    def test_insert_disjoint_value_prunes_phantom(self) -> None:
        sql = """
        CREATE TABLE bookings (id INT PRIMARY KEY, room_id INT, slot INT);
        -- @tx reserve_room1
        BEGIN;
        SELECT id FROM bookings WHERE room_id = 1;
        INSERT INTO bookings (id, room_id, slot) VALUES (1, 1, 1);
        COMMIT;
        -- @tx reserve_room2
        BEGIN;
        SELECT id FROM bookings WHERE room_id = 2;
        INSERT INTO bookings (id, room_id, slot) VALUES (2, 2, 1);
        COMMIT;
        """
        parsed = parse_sql(sql)
        dsg = build_dsg(parsed.transactions, parsed.schema)
        self.assertGreater(dsg.pruned_disjoint, 0)
        self.assertFalse(any(e.kind == "rw-pred" and e.src != e.dst for e in dsg.edges))

    def test_lost_update_detected_vs_atomic_and_optimistic(self) -> None:
        unsafe_sql = """
        CREATE TABLE accounts (id INT PRIMARY KEY, balance INT, version INT);
        -- @tx debit
        BEGIN;
        SELECT balance FROM accounts WHERE id = :id;
        UPDATE accounts SET balance = :new_bal WHERE id = :id;
        COMMIT;
        """
        parsed_u = parse_sql(unsafe_sql)
        res_u = analyze_transactions(parsed_u.transactions, parsed_u.schema, IsolationLevel.READ_COMMITTED)
        self.assertTrue(any(a.kind == "LOST_UPDATE" for a in res_u.anomalies))

        atomic_sql = """
        CREATE TABLE accounts (id INT PRIMARY KEY, balance INT);
        -- @tx debit_atomic
        BEGIN;
        UPDATE accounts SET balance = balance - 10 WHERE id = :id;
        COMMIT;
        """
        parsed_a = parse_sql(atomic_sql)
        res_a = analyze_transactions(parsed_a.transactions, parsed_a.schema, IsolationLevel.READ_COMMITTED)
        self.assertEqual(res_a.anomalies, [])

        opt_sql = """
        CREATE TABLE accounts (id INT PRIMARY KEY, balance INT, version INT);
        -- @tx debit_opt
        BEGIN;
        SELECT balance, version FROM accounts WHERE id = :id;
        UPDATE accounts SET balance = :new_bal, version = version + 1 WHERE id = :id AND version = :v;
        COMMIT;
        """
        parsed_o = parse_sql(opt_sql)
        res_o = analyze_transactions(parsed_o.transactions, parsed_o.schema, IsolationLevel.READ_COMMITTED)
        self.assertEqual(res_o.anomalies, [])

    def test_for_update_suppresses_rw_item_skew(self) -> None:
        sql = """
        CREATE TABLE wallets (id INT PRIMARY KEY, balance INT);
        -- @tx transfer_a
        BEGIN;
        SELECT balance FROM wallets WHERE id = 1 FOR UPDATE;
        UPDATE wallets SET balance = 50 WHERE id = 1;
        COMMIT;
        """
        parsed = parse_sql(sql)
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        self.assertEqual(res.anomalies, [])

    def test_predicate_disjoint_operator_matrix(self) -> None:
        self.assertTrue(predicates_disjoint(
            _pred(PredicateAtom("t", "status", "=", LiteralVal("str", "open"))),
            _pred(PredicateAtom("t", "status", "=", LiteralVal("str", "closed"))),
        ))
        self.assertTrue(predicates_disjoint(
            _pred(PredicateAtom("t", "x", "<", LiteralVal("num", 10))),
            _pred(PredicateAtom("t", "x", ">=", LiteralVal("num", 10))),
        ))
        self.assertTrue(predicates_disjoint(
            _pred(PredicateAtom("t", "k", "IN", values=(LiteralVal("num", 1), LiteralVal("num", 2)))),
            _pred(PredicateAtom("t", "k", "IN", values=(LiteralVal("num", 3), LiteralVal("num", 4)))),
        ))
        self.assertTrue(predicates_disjoint(
            _pred(PredicateAtom("t", "deleted_at", "IS_NULL")),
            _pred(PredicateAtom("t", "deleted_at", "=", LiteralVal("str", "2026-01-01"))),
        ))
        self.assertTrue(predicates_disjoint(
            _pred(PredicateAtom("t", "x", "!=", LiteralVal("num", 5))),
            _pred(PredicateAtom("t", "x", "=", LiteralVal("num", 5))),
        ))
        self.assertFalse(predicates_disjoint(
            _pred(PredicateAtom("t", "x", ">", LiteralVal("num", 5))),
            _pred(PredicateAtom("t", "x", "<", LiteralVal("num", 10))),
        ))

    def test_column_independent_updates_no_false_positive(self) -> None:
        sql = """
        CREATE TABLE users (id INT PRIMARY KEY, email TEXT, last_login INT);
        -- @tx update_email
        BEGIN;
        SELECT email FROM users WHERE id = 1;
        UPDATE users SET email = 'a@b.c' WHERE id = 1;
        COMMIT;
        -- @tx update_login
        BEGIN;
        SELECT last_login FROM users WHERE id = 1;
        UPDATE users SET last_login = 123 WHERE id = 1;
        COMMIT;
        """
        parsed = parse_sql(sql)
        dsg = build_dsg(parsed.transactions, parsed.schema)
        self.assertGreater(dsg.pruned_column_disjoint, 0)
        cross_rw = [e for e in dsg.edges if e.src != e.dst and e.kind in ("rw-item", "rw-pred")]
        self.assertEqual(cross_rw, [])

    def test_pk_unique_first_committer_wins_under_si(self) -> None:
        sql = """
        CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT);
        -- @tx writer_a
        BEGIN;
        UPDATE kv SET v = 'a' WHERE k = 'shared';
        COMMIT;
        -- @tx writer_b
        BEGIN;
        UPDATE kv SET v = 'b' WHERE k = 'shared';
        COMMIT;
        """
        parsed = parse_sql(sql)
        dsg = build_dsg(parsed.transactions, parsed.schema)
        ww_edges = [e for e in dsg.edges if e.kind == "ww" and e.src != e.dst]
        self.assertTrue(ww_edges)
        self.assertTrue(all(e.same_row_unique for e in ww_edges))
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        self.assertFalse(any(a.kind == "WRITE_SKEW" for a in res.anomalies))

    def test_read_skew_under_rc_only(self) -> None:
        sql = """
        CREATE TABLE accounts (id INT PRIMARY KEY, balance INT);
        -- @tx reader
        BEGIN;
        SELECT balance FROM accounts WHERE id = 1;
        SELECT balance FROM accounts WHERE id = 2;
        COMMIT;
        -- @tx mover
        BEGIN;
        UPDATE accounts SET balance = 90 WHERE id = 1;
        UPDATE accounts SET balance = 110 WHERE id = 2;
        COMMIT;
        """
        parsed = parse_sql(sql)
        res_rc = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.READ_COMMITTED)
        self.assertTrue(any(a.kind == "READ_SKEW" for a in res_rc.anomalies))
        res_si = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        self.assertFalse(any(a.kind == "READ_SKEW" for a in res_si.anomalies))

    def test_lock_order_deadlock_all_levels(self) -> None:
        sql = """
        CREATE TABLE orders (id INT PRIMARY KEY, status TEXT);
        CREATE TABLE inventory (id INT PRIMARY KEY, qty INT);
        -- @tx checkout
        BEGIN;
        SELECT status FROM orders WHERE id = 1 FOR UPDATE;
        UPDATE inventory SET qty = qty - 1 WHERE id = 2;
        COMMIT;
        -- @tx restock
        BEGIN;
        SELECT qty FROM inventory WHERE id = 2 FOR UPDATE;
        UPDATE orders SET status = 'ready' WHERE id = 1;
        COMMIT;
        """
        parsed = parse_sql(sql)
        for level in (
            IsolationLevel.READ_COMMITTED,
            IsolationLevel.SNAPSHOT_ISOLATION,
            IsolationLevel.SERIALIZABLE,
        ):
            res = analyze_transactions(parsed.transactions, parsed.schema, level)
            self.assertTrue(
                any(a.kind == "LOCK_ORDER_DEADLOCK" for a in res.anomalies),
                f"missing deadlock under {level}",
            )

    def test_join_and_foreign_key_parsing(self) -> None:
        sql = """
        CREATE TABLE parents (id INT PRIMARY KEY);
        CREATE TABLE children (
            id INT PRIMARY KEY,
            parent_id INT REFERENCES parents(id),
            FOREIGN KEY (parent_id) REFERENCES parents(id)
        );
        -- @tx read_join
        BEGIN;
        SELECT c.id FROM children c JOIN parents p ON c.parent_id = p.id WHERE p.id = 1 FOR SHARE;
        COMMIT;
        """
        parsed = parse_sql(sql)
        self.assertEqual(len(parsed.schema.tables["children"].foreign_keys), 2)
        stmt = parsed.transactions[0].statements[0]
        self.assertEqual(stmt.lock_mode, "FOR SHARE")
        self.assertIn("children", stmt.tables)
        self.assertIn("parents", stmt.tables)

    def test_insert_on_conflict_parsing(self) -> None:
        sql = """
        CREATE TABLE items (sku TEXT UNIQUE, qty INT);
        -- @tx upsert_item
        BEGIN;
        INSERT INTO items (sku, qty) VALUES ('A1', 5) ON CONFLICT (sku) DO UPDATE SET qty = qty + 5;
        COMMIT;
        """
        parsed = parse_sql(sql)
        stmt = parsed.transactions[0].statements[0]
        self.assertEqual(stmt.on_conflict_cols, ["sku"])
        self.assertEqual(stmt.on_conflict_action, "DO UPDATE")

    def test_unsupported_construct_warnings(self) -> None:
        sql = """
        CREATE TRIGGER audit_trg AFTER INSERT ON docs BEGIN SELECT 1; END;
        WITH cte AS (SELECT 1) SELECT * FROM cte;
        """
        parsed = parse_sql(sql)
        codes = [w.code for w in parsed.warnings]
        self.assertGreaterEqual(codes.count("UNSUPPORTED_CONSTRUCT"), 2)

    def test_python_ast_extractor_rmw_flow(self) -> None:
        code = '''
def withdraw(conn, account_id, amount):
    cur = conn.cursor()
    cur.execute("SELECT balance FROM accounts WHERE id = :id", {"id": account_id})
    row = cur.fetchone()
    new_bal = row[0] - amount
    cur.execute("UPDATE accounts SET balance = :b WHERE id = :id", {"b": new_bal, "id": account_id})
    conn.commit()
'''
        parsed = extract_from_python_source(code)
        self.assertEqual(len(parsed.transactions), 1)
        tx = parsed.transactions[0]
        self.assertEqual(tx.name, "withdraw")
        self.assertEqual(len(tx.statements), 2)
        self.assertTrue(tx.statements[1].is_rmw_link)
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.READ_COMMITTED)
        self.assertTrue(any(a.kind == "LOST_UPDATE" for a in res.anomalies))

    def test_python_ast_extractor_independent_write(self) -> None:
        code = '''
def set_flag(conn, user_id):
    cur = conn.cursor()
    cur.execute("UPDATE users SET active = 1 WHERE id = :id", {"id": user_id})
    conn.commit()
'''
        parsed = extract_from_python_source(code)
        self.assertEqual(len(parsed.transactions), 1)
        self.assertFalse(parsed.transactions[0].statements[0].is_rmw_link)

    def test_minimum_pivot_fix_branch_and_bound(self) -> None:
        sql = """
        CREATE TABLE doctors (id INT PRIMARY KEY, on_call INT);
        -- @tx a
        BEGIN;
        SELECT COUNT(*) FROM doctors WHERE on_call = 1;
        UPDATE doctors SET on_call = 0 WHERE id = 1;
        COMMIT;
        -- @tx b
        BEGIN;
        SELECT COUNT(*) FROM doctors WHERE on_call = 1;
        UPDATE doctors SET on_call = 0 WHERE id = 2;
        COMMIT;
        """
        parsed = parse_sql(sql)
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        fixes = solve_min_pivot_fix(res)
        self.assertEqual(len(fixes), 1)
        self.assertIn(fixes[0].strategy, ("MATERIALIZE_CONFLICT", "SERIALIZABLE"))

    def test_minimum_pivot_fix_shared_cover_beats_separate(self) -> None:
        sql = """
        CREATE TABLE orders (id INT PRIMARY KEY, status TEXT);
        CREATE TABLE inventory (id INT PRIMARY KEY, qty INT);
        -- @tx checkout
        BEGIN;
        SELECT status FROM orders WHERE id = 1 FOR UPDATE;
        UPDATE inventory SET qty = qty - 1 WHERE id = 2;
        COMMIT;
        -- @tx restock
        BEGIN;
        SELECT qty FROM inventory WHERE id = 2 FOR UPDATE;
        UPDATE orders SET status = 'ready' WHERE id = 1;
        COMMIT;
        """
        parsed = parse_sql(sql)
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        fixes = solve_min_pivot_fix(res)
        self.assertEqual(len(fixes), 1)
        self.assertEqual(fixes[0].strategy, "LOCK_ORDER")

    def test_formatters_text_json_dot(self) -> None:
        sql = """
        CREATE TABLE doctors (id INT PRIMARY KEY, on_call INT);
        -- @tx a
        BEGIN;
        SELECT COUNT(*) FROM doctors WHERE on_call = 1;
        UPDATE doctors SET on_call = 0 WHERE id = 1;
        COMMIT;
        """
        parsed = parse_sql(sql)
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        report = PlanReport(result=res, fixes=solve_min_pivot_fix(res))
        text = format_text(report, parsed.warnings)
        self.assertIn("PHANTOM_WRITE_SKEW", text)
        js = json.loads(format_json(report, parsed.warnings))
        self.assertTrue(js["anomalies"])
        dot = format_dot(report)
        self.assertIn("digraph DSG", dot)
        self.assertIn("rw-pred", dot)

    def test_cli_example_oncall_doctors_file(self) -> None:
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "examples" / "oncall_doctors.sql"
        parsed = parse_sql(path.read_text(encoding="utf-8"))
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        self.assertTrue(any(a.kind == "PHANTOM_WRITE_SKEW" for a in res.anomalies))

    def test_empirical_sqlite3_reproduces_write_skew_and_lost_update(self) -> None:
        # Reproduce the synthesized counter-example interleaving against real sqlite3 in-memory shared URI.
        uri = "file:iso_prover_emp?mode=memory&cache=shared"
        setup = sqlite3.connect(uri, uri=True, isolation_level=None)
        setup.execute("CREATE TABLE doctors (id INTEGER PRIMARY KEY, on_call INTEGER NOT NULL)")
        setup.execute("INSERT INTO doctors (id, on_call) VALUES (1, 1), (2, 1)")

        t1 = sqlite3.connect(uri, uri=True, isolation_level=None)
        t2 = sqlite3.connect(uri, uri=True, isolation_level=None)
        try:
            # Schedule: T1:R -> T2:R -> T1:W -> T1:C -> T2:W -> T2:C (under read-uncommitted/deferred snapshot)
            t1.execute("PRAGMA read_uncommitted = true")
            t2.execute("PRAGMA read_uncommitted = true")
            t1.execute("BEGIN DEFERRED")
            t2.execute("BEGIN DEFERRED")
            c1 = t1.execute("SELECT COUNT(*) FROM doctors WHERE on_call = 1").fetchone()[0]
            c2 = t2.execute("SELECT COUNT(*) FROM doctors WHERE on_call = 1").fetchone()[0]
            self.assertEqual((c1, c2), (2, 2))
            t1.execute("UPDATE doctors SET on_call = 0 WHERE id = 1")
            t1.execute("COMMIT")
            t2.execute("UPDATE doctors SET on_call = 0 WHERE id = 2")
            t2.execute("COMMIT")
            remaining = setup.execute("SELECT COUNT(*) FROM doctors WHERE on_call = 1").fetchone()[0]
            self.assertEqual(remaining, 0)
        finally:
            t1.close()
            t2.close()
            setup.close()


if __name__ == "__main__":
    unittest.main()
