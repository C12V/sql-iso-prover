from __future__ import annotations

from dataclasses import dataclass, field

from .predicates import (
    insert_can_match_predicate,
    predicates_disjoint,
    same_unique_row,
)
from .sql_parser import Schema, Statement, Transaction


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


@dataclass
class DependencyGraph:
    nodes: list[str] = field(default_factory=list)
    edges: list[DsgEdge] = field(default_factory=list)
    tx_map: dict[str, Transaction] = field(default_factory=dict)
    pruned_disjoint: int = 0
    pruned_column_disjoint: int = 0
    pruned_guarded: int = 0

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


def _statement_lock_resources(stmt: Statement) -> list[str]:
    resources: list[str] = []
    if stmt.kind == "SELECT" and stmt.lock_mode in ("FOR UPDATE", "FOR NO KEY UPDATE", "FOR SHARE", "FOR KEY SHARE"):
        for tbl in stmt.tables:
            resources.append(tbl.lower())
    elif stmt.kind in ("UPDATE", "DELETE", "INSERT"):
        for tbl in stmt.tables:
            resources.append(tbl.lower())
    return resources


def _first_lock_order(tx: Transaction) -> list[tuple[str, int]]:
    seen: set[str] = set()
    order: list[tuple[str, int]] = []
    for idx, stmt in enumerate(tx.statements):
        for res in _statement_lock_resources(stmt):
            if res not in seen:
                seen.add(res)
                order.append((res, idx))
    return order


def _lock_strength_conflicts(m1: str | None, m2: str | None) -> bool:
    if m1 is None or m2 is None:
        return True
    if m1 in ("FOR UPDATE", "FOR NO KEY UPDATE") or m2 in ("FOR UPDATE", "FOR NO KEY UPDATE"):
        return True
    return False


def _stmt_lock_mode_for_table(tx: Transaction, table: str) -> str | None:
    for stmt in tx.statements:
        if table in stmt.tables:
            if stmt.kind in ("UPDATE", "DELETE", "INSERT"):
                return "FOR UPDATE"
            if stmt.lock_mode is not None:
                return stmt.lock_mode
    return None


def _pair_is_same_instance_only(tx_a: Transaction, tx_b: Transaction, i: int, j: int) -> bool:
    return tx_a.name == tx_b.name and i == j


def build_dsg(transactions: list[Transaction], schema: Schema | None = None) -> DependencyGraph:
    schema = schema or Schema()
    dsg = DependencyGraph(
        nodes=[tx.name for tx in transactions],
        tx_map={tx.name: tx for tx in transactions},
    )
    seen_edges: set[tuple[str, str, str, str, frozenset[str], int, int]] = set()

    def add_edge(edge: DsgEdge) -> None:
        key = (edge.src, edge.dst, edge.kind, edge.table, edge.columns, edge.src_stmt_idx, edge.dst_stmt_idx)
        if key not in seen_edges:
            seen_edges.add(key)
            dsg.edges.append(edge)

    lock_orders = {tx.name: _first_lock_order(tx) for tx in transactions}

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
                                a_pred = sa.predicate.filter_for_table(tbl)
                                b_pred = sb.predicate.filter_for_table(tbl)
                                if sa.kind != "INSERT" and sb.kind != "INSERT" and predicates_disjoint(a_pred, b_pred):
                                    dsg.pruned_disjoint += 1
                                else:
                                    same_row = (
                                        (sa.kind != "INSERT" and sb.kind != "INSERT" and same_unique_row(a_pred, b_pred, tbl, unique_sets))
                                        or (sa.kind == "INSERT" and sb.kind == "INSERT" and bool(sa.on_conflict_cols or sb.on_conflict_cols or unique_sets))
                                    )
                                    atomic_safe = _tx_is_atomic_only(tx_a, i, sa, tbl, ww_overlap) and _tx_is_atomic_only(tx_b, j, sb, tbl, ww_overlap)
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

                        # Write-Read edge (wr)
                        if a_writes and sb.kind == "SELECT" and b_reads:
                            wr_overlap = _cols_overlap(a_writes, b_reads)
                            if not wr_overlap:
                                dsg.pruned_column_disjoint += 1
                            else:
                                a_pred = sa.predicate.filter_for_table(tbl)
                                b_pred = sb.predicate.filter_for_table(tbl)
                                if sa.kind == "INSERT":
                                    if not insert_can_match_predicate(b_pred, tbl, sa.inserted_values):
                                        dsg.pruned_disjoint += 1
                                        continue
                                elif predicates_disjoint(a_pred, b_pred):
                                    dsg.pruned_disjoint += 1
                                    continue
                                add_edge(
                                    DsgEdge(
                                        src=tx_a.name,
                                        dst=tx_b.name,
                                        kind="wr",
                                        table=tbl,
                                        columns=frozenset(wr_overlap),
                                        src_stmt_idx=i,
                                        dst_stmt_idx=j,
                                        reason=f"{sa.kind} writes {tbl}.{','.join(sorted(wr_overlap))} read by SELECT",
                                    )
                                )

                        # Read-Write anti-dependency (rw-item / rw-pred)
                        if sa.kind == "SELECT" and b_writes:
                            sel_pred = sa.predicate.filter_for_table(tbl)
                            upd_pred = sb.predicate.filter_for_table(tbl)
                            pred_cols = sel_pred.columns_for_table(tbl)
                            is_pred_scan = sa.has_aggregate or (
                                not sel_pred.is_unrestricted and sb.kind in ("INSERT", "DELETE")
                            ) or bool(pred_cols & b_writes)

                            if sb.kind == "INSERT":
                                if not insert_can_match_predicate(sel_pred, tbl, sb.inserted_values):
                                    dsg.pruned_disjoint += 1
                                    continue
                                rw_cols = frozenset(pred_cols or _cols_overlap(a_reads, b_writes) or {"*"})
                                edge_kind = "rw-pred"
                                reason = f"INSERT into {tbl} can match SELECT predicate ({sel_pred.describe()})"
                            else:
                                if predicates_disjoint(sel_pred, upd_pred):
                                    dsg.pruned_disjoint += 1
                                    continue
                                rw_overlap = _cols_overlap(a_reads, b_writes)
                                if not rw_overlap:
                                    dsg.pruned_column_disjoint += 1
                                    continue
                                rw_cols = frozenset(rw_overlap)
                                if is_pred_scan and (sb.kind == "DELETE" or bool(pred_cols & b_writes) or sa.has_aggregate):
                                    edge_kind = "rw-pred"
                                    reason = f"{sb.kind} modifies predicate set ({sel_pred.describe()}) on {tbl}"
                                else:
                                    edge_kind = "rw-item"
                                    reason = f"SELECT reads {tbl}.{','.join(sorted(rw_overlap))} overwritten by {sb.kind}"

                            # Layer 4: FOR UPDATE prevents rw anti-dependency between transactions on the same row.
                            if sa.lock_mode == "FOR UPDATE" and edge_kind == "rw-item":
                                dsg.pruned_guarded += 1
                                continue
                            if sb.optimistic_lock and edge_kind == "rw-item":
                                dsg.pruned_guarded += 1
                                continue
                            if sb.kind == "UPDATE" and _tx_is_atomic_only(tx_b, j, sb, tbl, set(rw_cols)) and edge_kind == "rw-item":
                                dsg.pruned_guarded += 1
                                continue

                            # Suppress self rw edge only if statement literally is the same atomic write;
                            # a SELECT and a write in the same tx represent two concurrent instances T1/T2.
                            if is_self and _pair_is_same_instance_only(tx_a, tx_b, i, j):
                                continue

                            add_edge(
                                DsgEdge(
                                    src=tx_a.name,
                                    dst=tx_b.name,
                                    kind=edge_kind,
                                    table=tbl,
                                    columns=rw_cols,
                                    src_stmt_idx=i,
                                    dst_stmt_idx=j,
                                    same_row_unique=(
                                        sb.kind != "INSERT"
                                        and same_unique_row(sel_pred, upd_pred, tbl, unique_sets)
                                    ),
                                    guarded_by="FOR UPDATE" if sa.lock_mode == "FOR UPDATE" else None,
                                    reason=reason,
                                    dst_is_rmw=sb.is_rmw_link or _tx_has_prior_select_on(tx_b, j, tbl, set(rw_cols)),
                                )
                            )

    # Lock-order inversion graph: add A -> B edge when tx acquires lock on A before B.
    # For transactions holding conflicting locks on shared resources, detect opposite ordering.
    for tx_a in transactions:
        ord_a = lock_orders[tx_a.name]
        if len(ord_a) < 2:
            continue
        for tx_b in transactions:
            if tx_a.name == tx_b.name:
                continue
            ord_b = lock_orders[tx_b.name]
            if len(ord_b) < 2:
                continue
            pos_b = {res: idx for idx, (res, _) in enumerate(ord_b)}
            for p_idx in range(len(ord_a)):
                r1, s1 = ord_a[p_idx]
                if r1 not in pos_b:
                    continue
                for q_idx in range(p_idx + 1, len(ord_a)):
                    r2, _ = ord_a[q_idx]
                    if r2 not in pos_b:
                        continue
                    if pos_b[r1] > pos_b[r2]:
                        m1_a = _stmt_lock_mode_for_table(tx_a, r1)
                        m1_b = _stmt_lock_mode_for_table(tx_b, r1)
                        m2_a = _stmt_lock_mode_for_table(tx_a, r2)
                        m2_b = _stmt_lock_mode_for_table(tx_b, r2)
                        if _lock_strength_conflicts(m1_a, m1_b) and _lock_strength_conflicts(m2_a, m2_b):
                            add_edge(
                                DsgEdge(
                                    src=tx_a.name,
                                    dst=tx_b.name,
                                    kind="lock-order",
                                    table=f"{r1}->{r2}",
                                    columns=frozenset({r1, r2}),
                                    src_stmt_idx=s1,
                                    dst_stmt_idx=ord_b[pos_b[r2]][1],
                                    reason=f"{tx_a.name} locks {r1} before {r2}, while {tx_b.name} locks {r2} before {r1}",
                                )
                            )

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

    # Self-loops represent two concurrent instances of the same transaction template.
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
                # Prefer one representative edge per (dst, kind, table) to avoid combinatorial blowup.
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
