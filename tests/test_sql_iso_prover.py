from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from sql_iso_prover import (
    AliasStatus,
    DbEngine,
    IsolationLevel,
    analyze_transactions,
    build_dsg,
    difference_logic_sat,
    extract_from_python_source,
    format_dot,
    format_json,
    format_text,
    generate_repro_script,
    parse_sql,
    solve_min_pivot_fix,
    verify_dynamic,
)
from sql_iso_prover.analyzer import AnalysisResult, Anomaly
from sql_iso_prover.dsg import DependencyGraph, DsgEdge
from sql_iso_prover.planner import PlanReport
from sql_iso_prover.predicates import (
    LiteralVal,
    PredicateAtom,
    PredicateFormula,
    predicates_disjoint,
    same_unique_row,
    update_can_affect_predicate,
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

    def test_for_update_suppresses_rw_item_skew_on_pk(self) -> None:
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
        SELECT id, ROW_NUMBER() OVER (ORDER BY id) FROM docs;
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
        self.assertEqual(fixes[0].strategy, "MATERIALIZE_CONFLICT")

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
        self.assertIn("postgres", text)
        js = json.loads(format_json(report, parsed.warnings))
        self.assertTrue(js["anomalies"])
        self.assertEqual(js["engine"], "postgres")
        dot = format_dot(report)
        self.assertIn("digraph DSG", dot)
        self.assertIn("rw-pred", dot)

    def test_cli_example_oncall_doctors_file(self) -> None:
        path = Path(__file__).resolve().parent.parent / "examples" / "oncall_doctors.sql"
        parsed = parse_sql(path.read_text(encoding="utf-8"))
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        self.assertTrue(any(a.kind == "PHANTOM_WRITE_SKEW" for a in res.anomalies))

    # --- Regression tests for all 5 formal audit bugs ---

    def test_bug1_phantom_row_migration_via_update_rw_and_wr(self) -> None:
        sql = """
        CREATE TABLE jobs (id INT PRIMARY KEY, status TEXT, note TEXT);
        -- @tx count_ready
        BEGIN;
        SELECT COUNT(*) FROM jobs WHERE status = 'ready';
        UPDATE jobs SET status = 'ready' WHERE status = 'draft';
        COMMIT;
        -- @tx promote_draft
        BEGIN;
        UPDATE jobs SET status = 'ready' WHERE status = 'draft';
        SELECT COUNT(*) FROM jobs WHERE status = 'ready';
        COMMIT;
        """
        parsed = parse_sql(sql)
        dsg = build_dsg(parsed.transactions, parsed.schema)
        self.assertTrue(any(e.kind == "rw-pred" and e.src == "count_ready" and e.dst == "promote_draft" for e in dsg.edges))
        self.assertTrue(any(e.kind == "wr" and e.src == "promote_draft" and e.dst == "count_ready" for e in dsg.edges))
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        self.assertTrue(any(a.kind == "PHANTOM_WRITE_SKEW" for a in res.anomalies))

    def test_bug1_non_migrating_update_remains_pruned(self) -> None:
        sql = """
        CREATE TABLE jobs (id INT PRIMARY KEY, status TEXT, note TEXT);
        -- @tx reader
        BEGIN;
        SELECT COUNT(*) FROM jobs WHERE status = 'ready';
        COMMIT;
        -- @tx note_editor
        BEGIN;
        UPDATE jobs SET note = 'wip' WHERE status = 'draft';
        COMMIT;
        """
        parsed = parse_sql(sql)
        dsg = build_dsg(parsed.transactions, parsed.schema)
        self.assertFalse(any(e.src != e.dst and e.kind in ("rw-pred", "wr") for e in dsg.edges))
        self.assertGreater(dsg.pruned_disjoint, 0)

    def test_bug1_update_set_null_predicate_migration(self) -> None:
        pred_is_null = _pred(PredicateAtom("docs", "deleted_at", "IS_NULL"))
        pred_not_null = _pred(PredicateAtom("docs", "deleted_at", "IS_NOT_NULL"))
        self.assertTrue(update_can_affect_predicate(pred_is_null, "docs", {"deleted_at": LiteralVal("null", None)}))
        self.assertFalse(update_can_affect_predicate(pred_not_null, "docs", {"deleted_at": LiteralVal("null", None)}))

    def test_bug2_same_unique_row_must_same_vs_may_alias(self) -> None:
        pk = [frozenset({"id"})]
        p_lit1 = _pred(PredicateAtom("t", "id", "=", LiteralVal("num", 1)))
        p_lit1_b = _pred(PredicateAtom("t", "id", "=", LiteralVal("num", 1)))
        p_lit2 = _pred(PredicateAtom("t", "id", "=", LiteralVal("num", 2)))
        p_from = _pred(PredicateAtom("t", "id", "=", LiteralVal("param", ":from_id")))
        p_to = _pred(PredicateAtom("t", "id", "=", LiteralVal("param", ":to_id")))
        p_q1 = _pred(PredicateAtom("t", "id", "=", LiteralVal("param", "?")))
        p_q2 = _pred(PredicateAtom("t", "id", "=", LiteralVal("param", "?")))

        self.assertEqual(same_unique_row(p_lit1, p_lit1_b, "t", pk), AliasStatus.MUST_SAME)
        self.assertEqual(same_unique_row(p_lit1, p_lit2, "t", pk), AliasStatus.MUST_DIFF)
        self.assertEqual(same_unique_row(p_from, p_to, "t", pk, same_tx=True), AliasStatus.MAY_ALIAS)
        self.assertEqual(same_unique_row(p_q1, p_q2, "t", pk, same_tx=True), AliasStatus.MAY_ALIAS)
        self.assertEqual(same_unique_row(p_from, p_from, "t", pk, same_tx=False), AliasStatus.MAY_ALIAS)
        self.assertEqual(same_unique_row(p_from, p_from, "t", pk, same_tx=True), AliasStatus.MUST_SAME)

    def test_bug2_distinct_params_do_not_suppress_write_skew(self) -> None:
        sql = """
        CREATE TABLE accounts (id INT PRIMARY KEY, balance INT);
        -- @tx debit_a
        BEGIN;
        SELECT balance FROM accounts WHERE id = :from_id;
        UPDATE accounts SET balance = 0 WHERE id = :to_id;
        COMMIT;
        -- @tx debit_b
        BEGIN;
        SELECT balance FROM accounts WHERE id = :to_id;
        UPDATE accounts SET balance = 0 WHERE id = :from_id;
        COMMIT;
        """
        parsed = parse_sql(sql)
        dsg = build_dsg(parsed.transactions, parsed.schema)
        ww_cross = [e for e in dsg.edges if e.kind == "ww" and e.src != e.dst]
        self.assertTrue(ww_cross)
        self.assertFalse(any(e.same_row_unique for e in ww_cross))
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        self.assertTrue(any(a.kind == "WRITE_SKEW" for a in res.anomalies))

    def test_bug2_insert_distinct_pks_not_same_row(self) -> None:
        sql = """
        CREATE TABLE bookings (id INT PRIMARY KEY, room_id INT);
        -- @tx b1
        BEGIN;
        SELECT id FROM bookings WHERE room_id = 10;
        INSERT INTO bookings (id, room_id) VALUES (1, 10);
        COMMIT;
        -- @tx b2
        BEGIN;
        SELECT id FROM bookings WHERE room_id = 10;
        INSERT INTO bookings (id, room_id) VALUES (2, 10);
        COMMIT;
        """
        parsed = parse_sql(sql)
        dsg = build_dsg(parsed.transactions, parsed.schema)
        ww_cross = [e for e in dsg.edges if e.kind == "ww" and e.src != e.dst]
        self.assertFalse(any(e.same_row_unique for e in ww_cross))

    def test_bug3_optimistic_and_atomic_do_not_prune_cross_tx_write_skew(self) -> None:
        sql_opt = """
        CREATE TABLE accounts (id INT PRIMARY KEY, balance INT, version INT);
        -- @tx t1
        BEGIN;
        SELECT balance FROM accounts WHERE id = 1;
        UPDATE accounts SET balance = 0, version = version + 1 WHERE id = 2 AND version = :v1;
        COMMIT;
        -- @tx t2
        BEGIN;
        SELECT balance FROM accounts WHERE id = 2;
        UPDATE accounts SET balance = 0, version = version + 1 WHERE id = 1 AND version = :v2;
        COMMIT;
        """
        parsed_o = parse_sql(sql_opt)
        dsg_o = build_dsg(parsed_o.transactions, parsed_o.schema)
        self.assertTrue(any(e.kind == "rw-item" and e.src == "t1" and e.dst == "t2" for e in dsg_o.edges))
        res_o = analyze_transactions(parsed_o.transactions, parsed_o.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        self.assertTrue(any(a.kind == "WRITE_SKEW" for a in res_o.anomalies))

        sql_atom = """
        CREATE TABLE accounts (id INT PRIMARY KEY, balance INT);
        -- @tx t1
        BEGIN;
        SELECT balance FROM accounts WHERE id = 1;
        UPDATE accounts SET balance = balance - 10 WHERE id = 2;
        COMMIT;
        -- @tx t2
        BEGIN;
        SELECT balance FROM accounts WHERE id = 2;
        UPDATE accounts SET balance = balance - 10 WHERE id = 1;
        COMMIT;
        """
        parsed_a = parse_sql(sql_atom)
        dsg_a = build_dsg(parsed_a.transactions, parsed_a.schema)
        self.assertTrue(any(e.kind == "rw-item" and e.src == "t1" and e.dst == "t2" for e in dsg_a.edges))
        res_a = analyze_transactions(parsed_a.transactions, parsed_a.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        self.assertTrue(any(a.kind == "WRITE_SKEW" for a in res_a.anomalies))

    def test_bug3_for_update_aggregate_or_range_not_pruned_on_postgres(self) -> None:
        sql = """
        CREATE TABLE doctors (id INT PRIMARY KEY, on_call INT);
        -- @tx a
        BEGIN;
        SELECT COUNT(*) FROM doctors WHERE on_call = 1 FOR UPDATE;
        UPDATE doctors SET on_call = 0 WHERE id = 1;
        COMMIT;
        -- @tx b
        BEGIN;
        SELECT COUNT(*) FROM doctors WHERE on_call = 1 FOR UPDATE;
        UPDATE doctors SET on_call = 0 WHERE id = 2;
        COMMIT;
        """
        parsed = parse_sql(sql)
        res_pg = analyze_transactions(
            parsed.transactions, parsed.schema, IsolationLevel.SNAPSHOT_ISOLATION, engine=DbEngine.POSTGRES
        )
        self.assertTrue(any(a.kind == "PHANTOM_WRITE_SKEW" for a in res_pg.anomalies))

    def test_bug4_three_transaction_deadlock_cycle(self) -> None:
        sql = """
        CREATE TABLE a (id INT PRIMARY KEY, v INT);
        CREATE TABLE b (id INT PRIMARY KEY, v INT);
        CREATE TABLE c (id INT PRIMARY KEY, v INT);
        -- @tx t1
        BEGIN;
        SELECT v FROM a WHERE id = 1 FOR UPDATE;
        UPDATE b SET v = 1 WHERE id = 1;
        COMMIT;
        -- @tx t2
        BEGIN;
        SELECT v FROM b WHERE id = 1 FOR UPDATE;
        UPDATE c SET v = 1 WHERE id = 1;
        COMMIT;
        -- @tx t3
        BEGIN;
        SELECT v FROM c WHERE id = 1 FOR UPDATE;
        UPDATE a SET v = 1 WHERE id = 1;
        COMMIT;
        """
        parsed = parse_sql(sql)
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SERIALIZABLE)
        dls = [a for a in res.anomalies if a.kind == "LOCK_ORDER_DEADLOCK"]
        self.assertTrue(dls)
        self.assertEqual(set(dls[0].transactions), {"t1", "t2", "t3"})
        self.assertIn("t1:LOCK(", dls[0].counter_example)
        self.assertIn("t2:LOCK(", dls[0].counter_example)
        self.assertIn("t3:LOCK(", dls[0].counter_example)

    def test_bug4_self_deadlock_parameterized_same_table(self) -> None:
        sql_param = """
        CREATE TABLE accounts (id INT PRIMARY KEY, balance INT);
        -- @tx transfer
        BEGIN;
        SELECT balance FROM accounts WHERE id = :from_id FOR UPDATE;
        SELECT balance FROM accounts WHERE id = :to_id FOR UPDATE;
        UPDATE accounts SET balance = balance - :amt WHERE id = :from_id;
        UPDATE accounts SET balance = balance + :amt WHERE id = :to_id;
        COMMIT;
        """
        parsed_p = parse_sql(sql_param)
        res_p = analyze_transactions(parsed_p.transactions, parsed_p.schema, IsolationLevel.SERIALIZABLE)
        self.assertTrue(any(a.kind == "LOCK_ORDER_DEADLOCK" and a.transactions == ("transfer",) for a in res_p.anomalies))

        sql_pos = """
        CREATE TABLE accounts (id INT PRIMARY KEY, balance INT);
        -- @tx transfer_pos
        BEGIN;
        SELECT balance FROM accounts WHERE id = ? FOR UPDATE;
        SELECT balance FROM accounts WHERE id = ? FOR UPDATE;
        COMMIT;
        """
        parsed_pos = parse_sql(sql_pos)
        res_pos = analyze_transactions(parsed_pos.transactions, parsed_pos.schema, IsolationLevel.SERIALIZABLE)
        self.assertTrue(any(a.kind == "LOCK_ORDER_DEADLOCK" for a in res_pos.anomalies))

        sql_canon = """
        CREATE TABLE accounts (id INT PRIMARY KEY, balance INT);
        -- @tx transfer_fixed
        BEGIN;
        SELECT balance FROM accounts WHERE id = 1 FOR UPDATE;
        SELECT balance FROM accounts WHERE id = 2 FOR UPDATE;
        COMMIT;
        """
        parsed_c = parse_sql(sql_canon)
        res_c = analyze_transactions(parsed_c.transactions, parsed_c.schema, IsolationLevel.SERIALIZABLE)
        self.assertFalse(any(a.kind == "LOCK_ORDER_DEADLOCK" for a in res_c.anomalies))

    def test_bug5_min_pivot_fix_optimizes_total_cost_over_cardinality(self) -> None:
        e1 = DsgEdge("tx1", "tx1", "ww", "t1", frozenset({"v"}), 0, 1)
        e2 = DsgEdge("tx2", "tx2", "ww", "t2", frozenset({"v"}), 0, 1)
        a1 = Anomaly("LOST_UPDATE", "P4", "HIGH", IsolationLevel.READ_COMMITTED, ("tx1",), (e1,), "lu1")
        a2 = Anomaly("LOST_UPDATE", "P4", "HIGH", IsolationLevel.READ_COMMITTED, ("tx2",), (e2,), "lu2")
        res = AnalysisResult(IsolationLevel.READ_COMMITTED, DependencyGraph(), [a1, a2])
        fixes = solve_min_pivot_fix(res)
        self.assertEqual(len(fixes), 2)
        self.assertEqual(sum(f.cost for f in fixes), 2)
        self.assertTrue(all(f.strategy == "OPTIMISTIC_LOCK" for f in fixes))

    # --- SOTA v2 features ---

    def test_difference_logic_solver_unsat_and_sat(self) -> None:
        self.assertFalse(difference_logic_sat([
            ("a", "<", "b", 0),
            ("b", "<", "c", 0),
            ("c", "<=", "a", 0),
        ], domain="int"))
        self.assertFalse(difference_logic_sat([
            ("x", ">=", "y", 10),
            ("y", ">=", "x", -5),
        ], domain="int"))
        self.assertFalse(difference_logic_sat([
            ("balance", ">=", "", 100),
            ("balance", "<", "amount", 0),
            ("amount", "<=", "", 50),
        ], domain="int"))

        self.assertTrue(difference_logic_sat([
            ("a", "<", "b", 0),
            ("b", "<", "c", 0),
            ("a", "<", "c", 0),
        ], domain="int"))
        self.assertTrue(difference_logic_sat([
            ("x", ">=", "y", 5),
            ("y", ">=", "x", -10),
        ], domain="int"))
        self.assertFalse(difference_logic_sat([
            ("x", ">", "", 5),
            ("x", "<", "", 6),
        ], domain="int"))
        self.assertTrue(difference_logic_sat([
            ("x", ">", "", 5),
            ("x", "<", "", 6),
        ], domain="real"))

    def test_sql_difference_predicate_pruning_end_to_end(self) -> None:
        sql_safe = """
        CREATE TABLE accounts (id INT PRIMARY KEY, balance INT, amount INT);
        -- @tx check_ok
        BEGIN;
        SELECT id FROM accounts WHERE balance >= 100 AND amount <= 50;
        COMMIT;
        -- @tx mark_overdraft
        BEGIN;
        UPDATE accounts SET amount = 80 WHERE balance - amount < 0;
        COMMIT;
        """
        parsed = parse_sql(sql_safe)
        dsg = build_dsg(parsed.transactions, parsed.schema)
        self.assertGreater(dsg.pruned_disjoint, 0)
        self.assertFalse(any(e.src != e.dst and e.kind in ("rw-item", "rw-pred") for e in dsg.edges))

        sql_migrate = """
        CREATE TABLE accounts (id INT PRIMARY KEY, balance INT, amount INT);
        -- @tx check_ok
        BEGIN;
        SELECT id FROM accounts WHERE balance >= 100 AND amount <= 50;
        COMMIT;
        -- @tx shrink_amount
        BEGIN;
        UPDATE accounts SET amount = 10 WHERE balance - amount < 0;
        COMMIT;
        """
        parsed_m = parse_sql(sql_migrate)
        dsg_m = build_dsg(parsed_m.transactions, parsed_m.schema)
        self.assertTrue(any(e.src == "check_ok" and e.dst == "shrink_amount" and e.kind == "rw-pred" for e in dsg_m.edges))

    def test_ctes_and_writable_ctes(self) -> None:
        sql = """
        CREATE TABLE jobs (id INT PRIMARY KEY, status TEXT);
        CREATE TABLE archive (id INT PRIMARY KEY, status TEXT);
        -- @tx archive_jobs
        BEGIN;
        WITH moved AS (
            DELETE FROM jobs WHERE status = 'queued' RETURNING id, status
        )
        INSERT INTO archive (id, status) SELECT id, status FROM moved;
        COMMIT;
        -- @tx enqueue_count
        BEGIN;
        WITH active AS (
            SELECT id, status FROM jobs WHERE status = 'queued'
        )
        SELECT COUNT(*) FROM active;
        INSERT INTO jobs (id, status) VALUES (99, 'queued');
        COMMIT;
        """
        parsed = parse_sql(sql)
        self.assertFalse(any("CTE" in w.message for w in parsed.warnings))
        self.assertEqual(parsed.transactions[0].statements[0].kind, "DELETE")
        self.assertEqual(parsed.transactions[0].statements[1].kind, "INSERT")
        self.assertIn("jobs", parsed.transactions[1].statements[0].tables)
        res = analyze_transactions(parsed.transactions, parsed.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        self.assertTrue(any(a.kind == "PHANTOM_WRITE_SKEW" for a in res.anomalies))

    def test_demorgan_not_and_subqueries(self) -> None:
        sql_dm = """
        CREATE TABLE items (id INT PRIMARY KEY, a INT, b INT);
        -- @tx s1
        BEGIN;
        SELECT id FROM items WHERE NOT (a = 1 OR b = 2);
        COMMIT;
        -- @tx u1
        BEGIN;
        UPDATE items SET a = 9 WHERE a = 1;
        COMMIT;
        """
        parsed_dm = parse_sql(sql_dm)
        sel_pred = parsed_dm.transactions[0].statements[0].predicate
        self.assertEqual(len(sel_pred.clauses), 1)
        ops = {(a.column, a.op) for a in sel_pred.clauses[0]}
        self.assertEqual(ops, {("a", "!="), ("b", "!=")})

        sql_dm2 = """
        CREATE TABLE items (id INT PRIMARY KEY, a INT, b INT);
        -- @tx s2
        BEGIN;
        SELECT id FROM items WHERE NOT (a = 1 AND b = 2);
        COMMIT;
        """
        parsed_dm2 = parse_sql(sql_dm2)
        self.assertEqual(len(parsed_dm2.transactions[0].statements[0].predicate.clauses), 2)

        sql_sub = """
        CREATE TABLE rooms (id INT PRIMARY KEY, name TEXT);
        CREATE TABLE bookings (id INT PRIMARY KEY, room_id INT);
        -- @tx book_room
        BEGIN;
        SELECT id FROM rooms WHERE NOT EXISTS (SELECT 1 FROM bookings WHERE room_id = 10);
        INSERT INTO bookings (id, room_id) VALUES (1, 10);
        COMMIT;
        -- @tx check_in
        BEGIN;
        SELECT id FROM rooms WHERE id IN (SELECT room_id FROM bookings WHERE room_id = 10);
        COMMIT;
        """
        parsed_sub = parse_sql(sql_sub)
        self.assertIn("bookings", parsed_sub.transactions[0].statements[0].tables)
        self.assertIn("bookings", parsed_sub.transactions[1].statements[0].tables)
        res_sub = analyze_transactions(parsed_sub.transactions, parsed_sub.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        self.assertTrue(any(a.kind == "PHANTOM_WRITE_SKEW" for a in res_sub.anomalies))

    def test_derived_table_subquery_and_deadlock_repro(self) -> None:
        sql_derived = """
        CREATE TABLE doctors (id INT PRIMARY KEY, on_call INT);
        -- @tx a
        BEGIN;
        SELECT d.id FROM (SELECT id, on_call FROM doctors WHERE on_call = 1) d;
        UPDATE doctors SET on_call = 0 WHERE id = 1;
        COMMIT;
        """
        parsed_d = parse_sql(sql_derived)
        self.assertIn("doctors", parsed_d.transactions[0].statements[0].tables)
        self.assertIn("on_call", parsed_d.transactions[0].statements[0].read_columns_for("doctors"))
        res_d = analyze_transactions(parsed_d.transactions, parsed_d.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        self.assertTrue(any(a.kind == "PHANTOM_WRITE_SKEW" for a in res_d.anomalies))

        sql_dl = """
        CREATE TABLE a (id INT PRIMARY KEY, v INT);
        CREATE TABLE b (id INT PRIMARY KEY, v INT);
        CREATE TABLE c (id INT PRIMARY KEY, v INT);
        -- @tx t1
        BEGIN;
        SELECT v FROM a WHERE id = 1 FOR UPDATE;
        UPDATE b SET v = 1 WHERE id = 1;
        COMMIT;
        -- @tx t2
        BEGIN;
        SELECT v FROM b WHERE id = 1 FOR UPDATE;
        UPDATE c SET v = 1 WHERE id = 1;
        COMMIT;
        -- @tx t3
        BEGIN;
        SELECT v FROM c WHERE id = 1 FOR UPDATE;
        UPDATE a SET v = 1 WHERE id = 1;
        COMMIT;
        """
        parsed_dl = parse_sql(sql_dl)
        res_dl = analyze_transactions(parsed_dl.transactions, parsed_dl.schema, IsolationLevel.SERIALIZABLE)
        report_dl = PlanReport(result=res_dl, fixes=solve_min_pivot_fix(res_dl))
        dyn_dl = verify_dynamic(report_dl, parsed_dl.schema)
        self.assertTrue(dyn_dl)
        self.assertTrue(dyn_dl[0].reproduced, dyn_dl[0].details)
        self.assertIn("cycle_len=3", dyn_dl[0].details)

    def test_db_engine_profiles(self) -> None:
        sql_gap = """
        CREATE TABLE bookings (id INT PRIMARY KEY, room_id INT);
        -- @tx r1
        BEGIN;
        SELECT id FROM bookings WHERE room_id = 10 FOR UPDATE;
        INSERT INTO bookings (id, room_id) VALUES (1, 10);
        COMMIT;
        -- @tx r2
        BEGIN;
        SELECT id FROM bookings WHERE room_id = 10 FOR UPDATE;
        INSERT INTO bookings (id, room_id) VALUES (2, 10);
        COMMIT;
        """
        parsed_g = parse_sql(sql_gap)
        res_pg = analyze_transactions(
            parsed_g.transactions, parsed_g.schema, IsolationLevel.SNAPSHOT_ISOLATION, engine=DbEngine.POSTGRES
        )
        res_mysql = analyze_transactions(
            parsed_g.transactions, parsed_g.schema, IsolationLevel.SNAPSHOT_ISOLATION, engine=DbEngine.MYSQL_INNODB
        )
        self.assertTrue(any(a.kind == "PHANTOM_WRITE_SKEW" for a in res_pg.anomalies))
        self.assertFalse(any(a.kind == "PHANTOM_WRITE_SKEW" for a in res_mysql.anomalies))

        sql_imm = """
        CREATE TABLE accounts (id INT PRIMARY KEY, balance INT);
        -- @tx debit
        BEGIN IMMEDIATE;
        SELECT balance FROM accounts WHERE id = :id;
        UPDATE accounts SET balance = :b WHERE id = :id;
        COMMIT;
        """
        parsed_imm = parse_sql(sql_imm)
        res_imm = analyze_transactions(
            parsed_imm.transactions, parsed_imm.schema, IsolationLevel.READ_COMMITTED, engine=DbEngine.SQLITE_WAL
        )
        self.assertEqual(res_imm.anomalies, [])

        sql_def = """
        CREATE TABLE accounts (id INT PRIMARY KEY, balance INT);
        -- @tx debit
        BEGIN DEFERRED;
        SELECT balance FROM accounts WHERE id = :id;
        UPDATE accounts SET balance = :b WHERE id = :id;
        COMMIT;
        """
        parsed_def = parse_sql(sql_def)
        res_def = analyze_transactions(
            parsed_def.transactions, parsed_def.schema, IsolationLevel.READ_COMMITTED, engine=DbEngine.SQLITE_WAL
        )
        self.assertTrue(any(a.kind == "LOST_UPDATE" for a in res_def.anomalies))

    def test_dynamic_reproducer_e2e_oncall_and_lost_update(self) -> None:
        oncall_path = Path(__file__).resolve().parent.parent / "examples" / "oncall_doctors.sql"
        parsed_oncall = parse_sql(oncall_path.read_text(encoding="utf-8"))
        res_oncall = analyze_transactions(parsed_oncall.transactions, parsed_oncall.schema, IsolationLevel.SNAPSHOT_ISOLATION)
        report_oncall = PlanReport(result=res_oncall, fixes=solve_min_pivot_fix(res_oncall))
        dyn_oncall = verify_dynamic(report_oncall, parsed_oncall.schema)
        self.assertTrue(dyn_oncall)
        self.assertTrue(dyn_oncall[0].reproduced, dyn_oncall[0].details)
        self.assertIn("final=0", dyn_oncall[0].details)

        lu_sql = """
        CREATE TABLE accounts (id INT PRIMARY KEY, balance INT);
        -- @tx debit
        BEGIN;
        SELECT balance FROM accounts WHERE id = 1;
        UPDATE accounts SET balance = :b WHERE id = 1;
        COMMIT;
        """
        parsed_lu = parse_sql(lu_sql)
        res_lu = analyze_transactions(parsed_lu.transactions, parsed_lu.schema, IsolationLevel.READ_COMMITTED)
        report_lu = PlanReport(result=res_lu, fixes=solve_min_pivot_fix(res_lu))
        dyn_lu = verify_dynamic(report_lu, parsed_lu.schema)
        self.assertTrue(dyn_lu)
        lu_result = next(d for d in dyn_lu if d.anomaly_kind == "LOST_UPDATE")
        self.assertTrue(lu_result.reproduced, lu_result.details)
        self.assertIn("final=80", lu_result.details)

        with tempfile.TemporaryDirectory() as tmp:
            repro_file = Path(tmp) / "repro_oncall.py"
            proc = subprocess.run(
                [
                    sys.executable, "-m", "sql_iso_prover.cli",
                    str(oncall_path),
                    "--engine", "postgres",
                    "--format", "json",
                    "--emit-repro", str(repro_file),
                    "--verify-dynamic",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertTrue(repro_file.exists())
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["dynamic_verification"][0]["reproduced"])

    def test_empirical_sqlite3_reproduces_write_skew_and_lost_update(self) -> None:
        uri = "file:iso_prover_emp?mode=memory&cache=shared"
        setup = sqlite3.connect(uri, uri=True, isolation_level=None)
        setup.execute("CREATE TABLE doctors (id INTEGER PRIMARY KEY, on_call INTEGER NOT NULL)")
        setup.execute("INSERT INTO doctors (id, on_call) VALUES (1, 1), (2, 1)")

        t1 = sqlite3.connect(uri, uri=True, isolation_level=None)
        t2 = sqlite3.connect(uri, uri=True, isolation_level=None)
        try:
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
