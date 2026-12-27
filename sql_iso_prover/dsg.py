from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .predicates import (
    AliasStatus,
    PredicateFormula,
    insert_can_match_predicate,
    predicates_disjoint,
    same_unique_insert,
    same_unique_row,
    update_can_affect_predicate,
)
from .sql_parser import Schema, Statement, Transaction


class DbEngine(str, Enum):
    POSTGRES = "postgres"
    MYSQL_INNODB = "mysql-innodb"
    SQLITE_WAL = "sqlite-wal"

    @classmethod
    def parse(cls, value: str) -> DbEngine:
        key = value.strip().lower().replace("_", "-")
        if key in ("postgres", "postgresql", "pg"):
            return cls.POSTGRES
        if key in ("mysql-innodb", "mysql", "innodb"):
            return cls.MYSQL_INNODB
        if key in ("sqlite-wal", "sqlite", "wal"):
            return cls.SQLITE_WAL
        raise ValueError(f"Unknown database engine: {value}")


@dataclass(frozen=True)
class DsgEdge:
    src: str
    dst: str
    kind: str  # "ww", "wr", "rw-item", "rw-pred", "lock-order"
    table: str
    columns: frozenset[str]
    src_stmt_idx: int
    dst_stmt_idx: int
    same_row_unique: bool = False
    guarded_by: str | None = None
    reason: str = ""
    src_is_rmw: bool = False
    dst_is_rmw: bool = False
    atomic_safe: bool = False
    optimistic_safe: bool = False

    def short_label(self) -> str:
        cols = ",".join(sorted(self.columns)) if self.columns else "*"
        return f"{self.kind}({self.table}.{cols})"


@dataclass(frozen=True)
class _LockStep:
    table: str
    key_binding: str
    is_param: bool
    is_wild: bool
    stmt_idx: int
    mode: str

    @property
    def label(self) -> str:
        if self.key_binding == "*":
            return self.table
        return f"{self.table}[{self.key_binding}]"


@dataclass
class DependencyGraph:
    nodes: list[str] = field(default_factory=list)
    edges: list[DsgEdge] = field(default_factory=list)
    tx_map: dict[str, Transaction] = field(default_factory=dict)
    lock_order_cycles: list[list[DsgEdge]] = field(default_factory=list)
    pruned_disjoint: int = 0
    pruned_column_disjoint: int = 0
    pruned_guarded: int = 0
    engine: DbEngine = DbEngine.POSTGRES

    def adj(self, allowed_kinds: set[str] | None = None) -> dict[str, list[DsgEdge]]:
        graph: dict[str, list[DsgEdge]] = {n: [] for n in self.nodes}
        for e in self.edges:
            if allowed_kinds is not None and e.kind not in allowed_kinds:
                continue
            graph.setdefault(e.src, []).append(e)
        return graph


def _cols_overlap(a: set[str], b: set[str]) -> set[str]:
    if not a or not b:
        return set()
    if "*" in a:
        return set(b)
    if "*" in b:
        return set(a)
    return a & b


def _tx_has_prior_select_on(tx: Transaction, stmt_idx: int, table: str, cols: set[str]) -> bool:
    for j in range(stmt_idx):
        prev = tx.statements[j]
        if prev.kind == "SELECT" and table in prev.tables:
            rcols = prev.read_columns_for(table)
            if _cols_overlap(rcols, cols):
                return True
    return False


def _tx_is_atomic_only(tx: Transaction, stmt_idx: int, stmt: Statement, table: str, overlap: set[str]) -> bool:
    if stmt.kind != "UPDATE" or not stmt.atomic_cols:
        return False
    if not overlap.issubset(stmt.atomic_cols):
        return False
    return not _tx_has_prior_select_on(tx, stmt_idx, table, overlap)


def _lock_strength_conflicts(m1: str | None, m2: str | None) -> bool:
    if m1 is None or m2 is None:
        return True
    if m1 in ("FOR UPDATE", "FOR NO KEY UPDATE") or m2 in ("FOR UPDATE", "FOR NO KEY UPDATE"):
        return True
    return False


def _select_guarantees_existing_row(
    sa: Statement,
    sel_pred: PredicateFormula,
    tbl: str,
    unique_sets: list[frozenset[str]],
) -> bool:
    if sa.has_aggregate or sel_pred.is_unrestricted:
        return False
    if any(sq.is_exists_subquery and tbl in sq.tables for sq in sa.subqueries):
        return False
    if not unique_sets:
        return False
    eq_cols = sel_pred.eq_columns_for_table(tbl)
    return any(u and u.issubset(eq_cols) for u in unique_sets)


def _extract_key_binding(
    stmt: Statement,
    tbl: str,
    schema: Schema,
    pos_counter: list[int],
) -> tuple[str, bool, bool]:
    tdef = schema.get(tbl)
    unique_sets = tdef.unique_sets() if tdef else []

    if stmt.kind == "INSERT" and stmt.inserted_values:
        lowered = {k.lower(): v for k, v in stmt.inserted_values.items()}
        for u in unique_sets:
            if all(lowered.get(c) is not None for c in u):
                parts: list[str] = []
                is_param = False
                for c in sorted(u):
                    lv = lowered[c]
                    if lv is not None and lv.kind == "param":
                        is_param = True
                        if lv.value in ("?", "%s", ":_expr"):
                            pos_counter[0] += 1
                            parts.append(f"{c}={lv.value}#{pos_counter[0]}")
                        else:
                            parts.append(f"{c}={lv.value}")
                    else:
                        parts.append(f"{c}={lv}")
                return (",".join(parts), is_param, False)
        return ("*", False, True)

    pred = stmt.predicate_for_table(tbl)
    if pred.is_unrestricted or len(pred.clauses) != 1:
        return ("*", False, True)

    clause = pred.clauses[0]
    eq_vals = {}
    for a in clause:
        if a.op == "=" and not a.is_diff_atom and a.value is not None and (not a.table or a.table.lower() == tbl):
            eq_vals[a.column.lower()] = a.value

    target_cols: list[str] = []
    for u in unique_sets:
        if u and u.issubset(eq_vals.keys()):
            target_cols = sorted(u)
            break
    if not target_cols and "id" in eq_vals:
        target_cols = ["id"]

    if not target_cols:
        return ("*", False, True)

    parts = []
    is_param = False
    for c in target_cols:
        lv = eq_vals[c]
        if lv.kind == "param":
            is_param = True
            if lv.value in ("?", "%s", ":_expr"):
                pos_counter[0] += 1
                parts.append(f"{c}={lv.value}#{pos_counter[0]}")
            else:
                parts.append(f"{c}={lv.value}")
        else:
            parts.append(f"{c}={lv}")
    return (",".join(parts), is_param, False)


def _extract_lock_steps(tx: Transaction, schema: Schema) -> list[_LockStep]:
    steps: list[_LockStep] = []
    seen_concrete: set[tuple[str, str]] = set()
    pos_counter = [0]

    for idx, stmt in enumerate(tx.statements):
        mode: str | None = None
        if stmt.kind in ("UPDATE", "DELETE", "INSERT"):
            mode = "FOR UPDATE"
        elif stmt.kind == "SELECT" and stmt.lock_mode in (
            "FOR UPDATE",
            "FOR NO KEY UPDATE",
            "FOR SHARE",
            "FOR KEY SHARE",
        ):
            mode = stmt.lock_mode
        if mode is None:
            continue

        for tbl in stmt.tables:
            t = tbl.lower()
            kb, is_param, is_wild = _extract_key_binding(stmt, t, schema, pos_counter)
            if not is_param and not is_wild:
                key = (t, kb)
                if key in seen_concrete:
                    continue
                seen_concrete.add(key)
            elif is_param:
                key = (t, kb)
                if key in seen_concrete:
                    continue
                seen_concrete.add(key)
            elif is_wild:
                key = (t, "*")
                if key in seen_concrete:
                    continue
                seen_concrete.add(key)
            steps.append(_LockStep(t, kb, is_param, is_wild, idx, mode))
    return steps


def _resources_may_alias(a: _LockStep, b: _LockStep) -> bool:
    if a.table != b.table:
        return False
    if a.is_wild or b.is_wild:
        return True
    if a.is_param or b.is_param:
        return True
    return a.key_binding == b.key_binding


def _detect_lock_cycles(
    transactions: list[Transaction],
    schema: Schema,
    add_edge,
) -> list[list[DsgEdge]]:
    steps_by_tx = {tx.name: _extract_lock_steps(tx, schema) for tx in transactions}
    lock_cycles: list[list[DsgEdge]] = []
    seen_sigs: set[tuple[tuple[str, str], ...]] = set()

    # Self-deadlock: same transaction acquires conflicting parameterized locks on same table.
    for tx in transactions:
        steps = steps_by_tx[tx.name]
        for p in range(len(steps)):
            sp = steps[p]
            for q in range(p + 1, len(steps)):
                sq = steps[q]
                if sp.table != sq.table:
                    continue
                if not _lock_strength_conflicts(sp.mode, sq.mode):
                    continue
                if sp.key_binding != sq.key_binding and (sp.is_param or sq.is_param):
                    edge = DsgEdge(
                        src=tx.name,
                        dst=tx.name,
                        kind="lock-order",
                        table=f"{sp.label}->{sq.label}",
                        columns=frozenset({sp.label, sq.label}),
                        src_stmt_idx=sp.stmt_idx,
                        dst_stmt_idx=sq.stmt_idx,
                        reason=(
                            f"Concurrent calls to {tx.name} can lock {sp.label} and {sq.label} "
                            f"in opposite order (self-deadlock)"
                        ),
                    )
                    add_edge(edge)
                    sig = ((tx.name, edge.table),)
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        lock_cycles.append([edge])

    # Build Lock-Transition Graph over (tx_name, p, q) for p < q to find 2..N transaction cycles.
    transitions: list[tuple[str, int, int]] = []
    for tx in transactions:
        steps = steps_by_tx[tx.name]
        for p in range(len(steps)):
            for q in range(p + 1, len(steps)):
                if steps[p].table == steps[q].table and steps[p].key_binding == steps[q].key_binding:
                    continue
                transitions.append((tx.name, p, q))

    if len(transitions) < 2:
        return lock_cycles

    trans_adj: dict[int, list[int]] = {i: [] for i in range(len(transitions))}
    for i, (tx_a, _, qa) in enumerate(transitions):
        dst_step = steps_by_tx[tx_a][qa]
        for j, (tx_b, pb, _) in enumerate(transitions):
            if tx_a == tx_b:
                continue
            hold_step = steps_by_tx[tx_b][pb]
            if _lock_strength_conflicts(dst_step.mode, hold_step.mode) and _resources_may_alias(dst_step, hold_step):
                trans_adj[i].append(j)

    # Tarjan SCCs + Johnson elementary cycles over transition indices.
    nodes = list(range(len(transitions)))
    index_counter = 0
    indices: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    stack: list[int] = []
    on_stack: set[int] = set()
    sccs: list[list[int]] = []

    def strongconnect(v: int) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)
        for w in trans_adj[v]:
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[int] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for v in nodes:
        if v not in indices:
            strongconnect(v)

    max_cycles = 64
    for comp in sccs:
        if len(comp) < 2 or len(lock_cycles) >= max_cycles:
            continue
        comp_ordered = sorted(comp)
        for s_idx, start in enumerate(comp_ordered):
            if len(lock_cycles) >= max_cycles:
                break
            allowed = set(comp_ordered[s_idx:])
            blocked: set[int] = set()
            block_map: dict[int, set[int]] = {n: set() for n in allowed}
            path: list[int] = []

            def unblock(u: int) -> None:
                blocked.discard(u)
                while block_map[u]:
                    w = block_map[u].pop()
                    if w in blocked:
                        unblock(w)

            def circuit(v: int) -> bool:
                if len(lock_cycles) >= max_cycles:
                    return False
                found = False
                blocked.add(v)
                tx_in_path = {transitions[idx][0] for idx in path}
                for w in trans_adj[v]:
                    if w not in allowed or len(lock_cycles) >= max_cycles:
                        continue
                    if w == start:
                        full = path + [v]
                        tx_names = [transitions[idx][0] for idx in full]
                        if len(set(tx_names)) == len(tx_names):
                            cycle_edges: list[DsgEdge] = []
                            m = len(full)
                            for k in range(m):
                                tx_a, pa, qa = transitions[full[k]]
                                tx_b, pb, _ = transitions[full[(k + 1) % m]]
                                sa_p = steps_by_tx[tx_a][pa]
                                sa_q = steps_by_tx[tx_a][qa]
                                sb_p = steps_by_tx[tx_b][pb]
                                cycle_edges.append(
                                    DsgEdge(
                                        src=tx_a,
                                        dst=tx_b,
                                        kind="lock-order",
                                        table=f"{sa_p.label}->{sa_q.label}",
                                        columns=frozenset({sa_p.label, sa_q.label}),
                                        src_stmt_idx=sa_p.stmt_idx,
                                        dst_stmt_idx=sb_p.stmt_idx,
                                        reason=f"{tx_a} holds {sa_p.label} and waits for {sa_q.label} held by {tx_b}",
                                    )
                                )
                            sig = tuple((e.src, e.table) for e in cycle_edges)
                            min_pos = min(range(len(sig)), key=lambda idx: sig[idx])
                            canon = sig[min_pos:] + sig[:min_pos]
                            if canon not in seen_sigs:
                                seen_sigs.add(canon)
                                lock_cycles.append(cycle_edges)
                                for ce in cycle_edges:
                                    add_edge(ce)
                        found = True
                    elif w not in blocked and transitions[w][0] not in tx_in_path:
                        path.append(v)
                        if circuit(w):
                            found = True
                        path.pop()
                if found:
                    unblock(v)
                else:
                    for w in trans_adj[v]:
                        if w in allowed:
                            block_map[w].add(v)
                return found

            circuit(start)

    return lock_cycles


def _pair_is_same_instance_only(tx_a: Transaction, tx_b: Transaction, i: int, j: int) -> bool:
    return tx_a.name == tx_b.name and i == j


def build_dsg(
    transactions: list[Transaction],
    schema: Schema | None = None,
    engine: DbEngine = DbEngine.POSTGRES,
) -> DependencyGraph:
    schema = schema or Schema()
    dsg = DependencyGraph(
        nodes=[tx.name for tx in transactions],
        tx_map={tx.name: tx for tx in transactions},
        engine=engine,
    )
    seen_edges: set[tuple[str, str, str, str, frozenset[str], int, int]] = set()

    def add_edge(edge: DsgEdge) -> None:
        key = (edge.src, edge.dst, edge.kind, edge.table, edge.columns, edge.src_stmt_idx, edge.dst_stmt_idx)
        if key not in seen_edges:
            seen_edges.add(key)
            dsg.edges.append(edge)

    for tx_a in transactions:
        for tx_b in transactions:
            is_self = tx_a.name == tx_b.name
            for i, sa in enumerate(tx_a.statements):
                for j, sb in enumerate(tx_b.statements):
                    common_tables = [t for t in sa.tables if t in sb.tables]
                    for tbl in common_tables:
                        tdef = schema.get(tbl)
                        unique_sets = tdef.unique_sets() if tdef else []

                        a_writes = sa.write_columns_for(tbl)
                        b_writes = sb.write_columns_for(tbl)
                        a_reads = sa.read_columns_for(tbl)
                        b_reads = sb.read_columns_for(tbl)

                        # Write-Write edge (ww)
                        if a_writes and b_writes:
                            ww_overlap = _cols_overlap(a_writes, b_writes)
                            if not ww_overlap:
                                dsg.pruned_column_disjoint += 1
                            else:
                                a_pred = sa.predicate_for_table(tbl)
                                b_pred = sb.predicate_for_table(tbl)
                                if sa.kind != "INSERT" and sb.kind != "INSERT" and predicates_disjoint(a_pred, b_pred):
                                    dsg.pruned_disjoint += 1
                                else:
                                    if sa.kind == "INSERT" and sb.kind == "INSERT":
                                        same_row = (
                                            same_unique_insert(
                                                sa.inserted_values,
                                                sb.inserted_values,
                                                unique_sets,
                                                sa.on_conflict_cols or sb.on_conflict_cols,
                                                same_tx=is_self,
                                            )
                                            == AliasStatus.MUST_SAME
                                        )
                                    elif sa.kind != "INSERT" and sb.kind != "INSERT":
                                        same_row = (
                                            same_unique_row(a_pred, b_pred, tbl, unique_sets, same_tx=is_self)
                                            == AliasStatus.MUST_SAME
                                        )
                                    else:
                                        same_row = False

                                    atomic_safe = _tx_is_atomic_only(tx_a, i, sa, tbl, ww_overlap) and _tx_is_atomic_only(
                                        tx_b, j, sb, tbl, ww_overlap
                                    )
                                    opt_safe = sa.optimistic_lock or sb.optimistic_lock
                                    if atomic_safe or opt_safe:
                                        dsg.pruned_guarded += 1
                                    add_edge(
                                        DsgEdge(
                                            src=tx_a.name,
                                            dst=tx_b.name,
                                            kind="ww",
                                            table=tbl,
                                            columns=frozenset(ww_overlap),
                                            src_stmt_idx=i,
                                            dst_stmt_idx=j,
                                            same_row_unique=same_row,
                                            guarded_by="atomic" if atomic_safe else ("optimistic" if opt_safe else None),
                                            reason=f"{sa.kind} and {sb.kind} both write {tbl}.{','.join(sorted(ww_overlap))}",
                                            src_is_rmw=sa.is_rmw_link or _tx_has_prior_select_on(tx_a, i, tbl, ww_overlap),
                                            dst_is_rmw=sb.is_rmw_link or _tx_has_prior_select_on(tx_b, j, tbl, ww_overlap),
                                            atomic_safe=atomic_safe,
                                            optimistic_safe=opt_safe,
                                        )
                                    )

                        # Write-Read edge (wr) with pre-image and post-image check for UPDATE.
                        if a_writes and sb.kind == "SELECT" and b_reads:
                            wr_overlap = _cols_overlap(a_writes, b_reads)
                            if not wr_overlap:
                                dsg.pruned_column_disjoint += 1
                            else:
                                a_pred = sa.predicate_for_table(tbl)
                                b_pred = sb.predicate_for_table(tbl)
                                migrated_wr = False
                                if sa.kind == "INSERT":
                                    if not insert_can_match_predicate(b_pred, tbl, sa.inserted_values):
                                        dsg.pruned_disjoint += 1
                                        continue
                                elif sa.kind == "UPDATE":
                                    pre_disjoint = predicates_disjoint(a_pred, b_pred)
                                    post_affects = update_can_affect_predicate(b_pred, tbl, sa.assigned_values)
                                    if pre_disjoint and not post_affects:
                                        dsg.pruned_disjoint += 1
                                        continue
                                    migrated_wr = pre_disjoint and post_affects
                                elif predicates_disjoint(a_pred, b_pred):
                                    dsg.pruned_disjoint += 1
                                    continue

                                reason = (
                                    f"UPDATE migrates row into SELECT predicate ({b_pred.describe()}) on {tbl}"
                                    if migrated_wr
                                    else f"{sa.kind} writes {tbl}.{','.join(sorted(wr_overlap))} read by SELECT"
                                )
                                add_edge(
                                    DsgEdge(
                                        src=tx_a.name,
                                        dst=tx_b.name,
                                        kind="wr",
                                        table=tbl,
                                        columns=frozenset(wr_overlap),
                                        src_stmt_idx=i,
                                        dst_stmt_idx=j,
                                        reason=reason,
                                    )
                                )

                        # Read-Write anti-dependency (rw-item / rw-pred)
                        if sa.kind == "SELECT" and b_writes:
                            sel_pred = sa.predicate_for_table(tbl)
                            upd_pred = sb.predicate_for_table(tbl)
                            pred_cols = sel_pred.columns_for_table(tbl)
                            has_exists_sub = any(sq.is_exists_subquery and tbl in sq.tables for sq in sa.subqueries)
                            migrated_rw = False

                            if sb.kind == "INSERT":
                                if not insert_can_match_predicate(sel_pred, tbl, sb.inserted_values):
                                    dsg.pruned_disjoint += 1
                                    continue
                                rw_cols = frozenset(pred_cols or _cols_overlap(a_reads, b_writes) or {"*"})
                                edge_kind = "rw-pred"
                                reason = f"INSERT into {tbl} can match SELECT predicate ({sel_pred.describe()})"
                            else:
                                pre_disjoint = predicates_disjoint(sel_pred, upd_pred)
                                post_affects = (
                                    sb.kind == "UPDATE"
                                    and update_can_affect_predicate(sel_pred, tbl, sb.assigned_values)
                                )
                                if pre_disjoint and not post_affects:
                                    dsg.pruned_disjoint += 1
                                    continue
                                migrated_rw = pre_disjoint and post_affects
                                rw_overlap = _cols_overlap(a_reads, b_writes)
                                if not rw_overlap:
                                    dsg.pruned_column_disjoint += 1
                                    continue
                                rw_cols = frozenset(rw_overlap)
                                is_pred_scan = (
                                    sa.has_aggregate
                                    or has_exists_sub
                                    or migrated_rw
                                    or sb.kind == "DELETE"
                                    or bool(pred_cols & b_writes)
                                )
                                if is_pred_scan:
                                    edge_kind = "rw-pred"
                                    if migrated_rw:
                                        reason = f"UPDATE migrates row into SELECT predicate ({sel_pred.describe()}) on {tbl}"
                                    else:
                                        reason = f"{sb.kind} modifies predicate set ({sel_pred.describe()}) on {tbl}"
                                else:
                                    edge_kind = "rw-item"
                                    reason = f"SELECT reads {tbl}.{','.join(sorted(rw_overlap))} overwritten by {sb.kind}"

                            # Layer 4 (exact scope): FOR UPDATE prunes rw-item only when row existence
                            # is guaranteed (unique point lookup). InnoDB gap locks also prune rw-pred.
                            if sa.lock_mode == "FOR UPDATE":
                                if engine == DbEngine.MYSQL_INNODB:
                                    dsg.pruned_guarded += 1
                                    continue
                                if edge_kind == "rw-item" and _select_guarantees_existing_row(sa, sel_pred, tbl, unique_sets):
                                    dsg.pruned_guarded += 1
                                    continue

                            if is_self and _pair_is_same_instance_only(tx_a, tx_b, i, j):
                                continue

                            same_row = (
                                sb.kind != "INSERT"
                                and same_unique_row(sel_pred, upd_pred, tbl, unique_sets, same_tx=is_self)
                                == AliasStatus.MUST_SAME
                            )
                            atomic_guard = (
                                sb.kind == "UPDATE"
                                and _tx_is_atomic_only(tx_b, j, sb, tbl, set(rw_cols))
                            )
                            opt_guard = bool(sb.optimistic_lock)

                            add_edge(
                                DsgEdge(
                                    src=tx_a.name,
                                    dst=tx_b.name,
                                    kind=edge_kind,
                                    table=tbl,
                                    columns=rw_cols,
                                    src_stmt_idx=i,
                                    dst_stmt_idx=j,
                                    same_row_unique=same_row,
                                    guarded_by="FOR UPDATE" if sa.lock_mode == "FOR UPDATE" else (
                                        "optimistic" if opt_guard else ("atomic" if atomic_guard else None)
                                    ),
                                    reason=reason,
                                    dst_is_rmw=sb.is_rmw_link or _tx_has_prior_select_on(tx_b, j, tbl, set(rw_cols)),
                                    atomic_safe=atomic_guard,
                                    optimistic_safe=opt_guard,
                                )
                            )

    dsg.lock_order_cycles = _detect_lock_cycles(transactions, schema, add_edge)
    return dsg


def tarjan_sccs(nodes: list[str], adj: dict[str, list[DsgEdge]]) -> list[list[str]]:
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)

        neighbors = {e.dst for e in adj.get(v, [])}
        for w in sorted(neighbors):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for v in sorted(nodes):
        if v not in indices:
            strongconnect(v)
    return sccs


def find_elementary_cycles(
    dsg: DependencyGraph,
    allowed_kinds: set[str] | None = None,
    max_cycles: int = 128,
) -> list[list[DsgEdge]]:
    """Johnson's algorithm over Tarjan SCCs returning edge-labeled elementary cycles."""
    adj = dsg.adj(allowed_kinds)
    sccs = tarjan_sccs(dsg.nodes, adj)
    cycles: list[list[DsgEdge]] = []
    seen_sigs: set[tuple[tuple[str, str, str, str], ...]] = set()

    def record(edge_path: list[DsgEdge]) -> None:
        sig = tuple((e.src, e.dst, e.kind, e.table) for e in edge_path)
        min_pos = min(range(len(sig)), key=lambda idx: sig[idx])
        canon = sig[min_pos:] + sig[:min_pos]
        if canon not in seen_sigs:
            seen_sigs.add(canon)
            cycles.append(list(edge_path))

    for v in sorted(dsg.nodes):
        for e in adj.get(v, []):
            if e.dst == v and len(cycles) < max_cycles:
                record([e])

    for comp in sccs:
        if len(comp) < 2 or len(cycles) >= max_cycles:
            continue
        comp_ordered = sorted(comp)
        for s_idx, start in enumerate(comp_ordered):
            if len(cycles) >= max_cycles:
                break
            allowed = set(comp_ordered[s_idx:])
            blocked: set[str] = set()
            block_map: dict[str, set[str]] = {n: set() for n in allowed}
            edge_stack: list[DsgEdge] = []

            def unblock(u: str) -> None:
                blocked.discard(u)
                while block_map[u]:
                    w = block_map[u].pop()
                    if w in blocked:
                        unblock(w)

            def circuit(v: str) -> bool:
                if len(cycles) >= max_cycles:
                    return False
                found = False
                blocked.add(v)
                outgoing = [e for e in adj.get(v, []) if e.dst in allowed and e.dst != v]
                dedup: dict[tuple[str, str, str], DsgEdge] = {}
                for e in outgoing:
                    k = (e.dst, e.kind, e.table)
                    if k not in dedup:
                        dedup[k] = e
                for e in sorted(dedup.values(), key=lambda x: (x.dst, x.kind, x.table)):
                    if len(cycles) >= max_cycles:
                        break
                    w = e.dst
                    if w == start:
                        edge_stack.append(e)
                        record(edge_stack)
                        edge_stack.pop()
                        found = True
                    elif w not in blocked:
                        edge_stack.append(e)
                        if circuit(w):
                            found = True
                        edge_stack.pop()
                if found:
                    unblock(v)
                else:
                    for e in dedup.values():
                        block_map[e.dst].add(v)
                return found

            circuit(start)

    return cycles
