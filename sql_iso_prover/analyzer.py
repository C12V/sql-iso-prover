from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .dsg import DbEngine, DependencyGraph, DsgEdge, build_dsg, find_elementary_cycles
from .sql_parser import Schema, Transaction


class IsolationLevel(str, Enum):
    READ_COMMITTED = "READ COMMITTED"
    SNAPSHOT_ISOLATION = "SNAPSHOT ISOLATION"
    SERIALIZABLE = "SERIALIZABLE"

    @classmethod
    def parse(cls, value: str) -> IsolationLevel:
        key = value.strip().upper().replace("_", " ").replace("-", " ")
        if key in ("RC", "READ COMMITTED"):
            return cls.READ_COMMITTED
        if key in ("SI", "SNAPSHOT", "SNAPSHOT ISOLATION", "RR", "REPEATABLE READ"):
            return cls.SNAPSHOT_ISOLATION
        if key in ("SER", "SERIALIZABLE", "SSI"):
            return cls.SERIALIZABLE
        raise ValueError(f"Unknown isolation level: {value}")


@dataclass(frozen=True)
class Anomaly:
    kind: str  # "LOST_UPDATE", "WRITE_SKEW", "PHANTOM_WRITE_SKEW", "READ_SKEW", "LOCK_ORDER_DEADLOCK"
    code: str  # "P4", "G2-item", "G2-pred", "G-single", "DEADLOCK"
    severity: str
    isolation: IsolationLevel
    transactions: tuple[str, ...]
    edges: tuple[DsgEdge, ...]
    explanation: str
    counter_example: str = ""
    engine: DbEngine = DbEngine.POSTGRES


@dataclass
class AnalysisResult:
    isolation: IsolationLevel
    dsg: DependencyGraph
    anomalies: list[Anomaly] = field(default_factory=list)
    engine: DbEngine = DbEngine.POSTGRES


def _has_consecutive_rw(cycle: list[DsgEdge]) -> bool:
    n = len(cycle)
    if n == 1:
        return cycle[0].kind in ("rw-item", "rw-pred")
    for i in range(n):
        a = cycle[i].kind in ("rw-item", "rw-pred")
        b = cycle[(i + 1) % n].kind in ("rw-item", "rw-pred")
        if a and b:
            return True
    return False


def _synthesize_counter_example(kind: str, edges: tuple[DsgEdge, ...]) -> str:
    if not edges:
        return ""
    e0 = edges[0]
    t1 = e0.src
    t2 = e0.dst if e0.dst != e0.src else f"{e0.src}#2"
    cols0 = ",".join(sorted(e0.columns)) if e0.columns else "*"

    if kind == "LOCK_ORDER_DEADLOCK":
        if len(edges) == 1 and e0.src == e0.dst:
            parts = e0.table.split("->")
            r1 = parts[0] if parts else "A"
            r2 = parts[1] if len(parts) > 1 else "B"
            return (
                f"{e0.src}#1:LOCK({r1}) -> {e0.src}#2:LOCK({r2}) -> "
                f"{e0.src}#1:WAIT({r2}) -> {e0.src}#2:WAIT({r1}) -> DEADLOCK"
            )
        locks: list[str] = []
        waits: list[str] = []
        for e in edges:
            parts = e.table.split("->")
            r1 = parts[0] if parts else "A"
            r2 = parts[1] if len(parts) > 1 else "B"
            locks.append(f"{e.src}:LOCK({r1})")
            waits.append(f"{e.src}:WAIT({r2})")
        return " -> ".join(locks + waits + ["DEADLOCK"])

    if kind == "PHANTOM_WRITE_SKEW":
        if len(edges) == 1:
            return (
                f"T1({t1}):R({e0.table}[pred]) -> T2({t2}):R({e0.table}[pred]) -> "
                f"T1({t1}):W({e0.table}.{cols0}) -> T1:C -> "
                f"T2({t2}):W({e0.table}.{cols0}) -> T2:C"
            )
        e1 = edges[1]
        cols1 = ",".join(sorted(e1.columns)) if e1.columns else "*"
        return (
            f"T1({t1}):R({e0.table}[pred]) -> T2({t2}):R({e1.table}[pred]) -> "
            f"T1({t1}):W({e0.table}.{cols1}) -> T1:C -> "
            f"T2({t2}):W({e0.table}.{cols0}) -> T2:C"
        )

    if kind == "WRITE_SKEW":
        if len(edges) == 1:
            return (
                f"T1({t1}):R({e0.table}.{cols0}) -> T2({t2}):R({e0.table}.{cols0}) -> "
                f"T1({t1}):W({e0.table}.{cols0}) -> T1:C -> "
                f"T2({t2}):W({e0.table}.{cols0}) -> T2:C"
            )
        e1 = edges[1]
        cols1 = ",".join(sorted(e1.columns)) if e1.columns else "*"
        return (
            f"T1({t1}):R({e0.table}.{cols0}) -> T2({t2}):R({e1.table}.{cols1}) -> "
            f"T1({t1}):W({e0.table}.{cols1}) -> T1:C -> "
            f"T2({t2}):W({e0.table}.{cols0}) -> T2:C"
        )

    if kind == "LOST_UPDATE":
        return (
            f"T1({t1}):R({e0.table}.{cols0}) -> T2({t2}):R({e0.table}.{cols0}) -> "
            f"T1({t1}):W({e0.table}.{cols0}) -> T1:C -> "
            f"T2({t2}):W({e0.table}.{cols0}) -> T2:C (overwrites T1)"
        )

    if kind == "READ_SKEW":
        e1 = edges[1] if len(edges) > 1 else e0
        cols1 = ",".join(sorted(e1.columns)) if e1.columns else "*"
        return (
            f"T1({t1}):R({e0.table}.{cols0}) -> T2({t2}):W({e0.table}.{cols0}) -> "
            f"T2({t2}):W({e1.table}.{cols1}) -> T2:C -> "
            f"T1({t1}):R({e1.table}.{cols1}) -> T1:C"
        )

    return " -> ".join(f"{e.src}:{e.short_label()}->{e.dst}" for e in edges)


def _sqlite_serialized(cycle_txs: set[str], tx_map: dict[str, Transaction], engine: DbEngine) -> bool:
    if engine != DbEngine.SQLITE_WAL or not cycle_txs:
        return False
    # BEGIN IMMEDIATE / EXCLUSIVE acquires the single writer lock before reading,
    # serializing write transactions completely under SQLite WAL.
    return all(
        tx_map[name].begin_mode in ("IMMEDIATE", "EXCLUSIVE")
        for name in cycle_txs
        if name in tx_map
    )


def _classify_cycle(cycle: list[DsgEdge], isolation: IsolationLevel) -> tuple[str, str, str, str] | None:
    kinds = [e.kind for e in cycle]
    if all(k == "lock-order" for k in kinds):
        if len(cycle) == 1 and cycle[0].src == cycle[0].dst:
            return (
                "LOCK_ORDER_DEADLOCK",
                "DEADLOCK",
                "HIGH",
                cycle[0].reason or "Non-canonical parameterized lock order in the same transaction can self-deadlock.",
            )
        if len(cycle) >= 3:
            return (
                "LOCK_ORDER_DEADLOCK",
                "DEADLOCK",
                "HIGH",
                f"{len(cycle)}-transaction lock acquisition cycle can deadlock under concurrent execution.",
            )
        return (
            "LOCK_ORDER_DEADLOCK",
            "DEADLOCK",
            "HIGH",
            "Opposite lock acquisition order can deadlock under concurrent execution.",
        )

    if isolation == IsolationLevel.SERIALIZABLE:
        return None

    has_rw_pred = "rw-pred" in kinds
    has_rw_item = "rw-item" in kinds
    has_ww = "ww" in kinds
    has_wr = "wr" in kinds
    rw_count = sum(1 for k in kinds if k in ("rw-item", "rw-pred"))

    if len(cycle) == 1:
        e = cycle[0]
        if e.kind == "rw-pred":
            return (
                "PHANTOM_WRITE_SKEW",
                "G2-pred",
                "HIGH",
                f"Concurrent instances of {e.src} invalidate each other's predicate scan on {e.table}.",
            )
        if e.kind == "rw-item":
            if e.same_row_unique:
                # Optimistic lock or atomic update neutralizes Lost Update (P4) on the protected tx only.
                if e.optimistic_safe or e.atomic_safe:
                    return None
                return (
                    "LOST_UPDATE",
                    "P4",
                    "HIGH",
                    f"Concurrent instances of {e.src} read and overwrite {e.table}.{','.join(sorted(e.columns))} without locking.",
                )
            return (
                "WRITE_SKEW",
                "G2-item",
                "HIGH",
                f"Concurrent instances of {e.src} form a self-skew cycle on {e.table}.{','.join(sorted(e.columns))}.",
            )
        if e.kind == "ww" and e.src_is_rmw and not e.atomic_safe and not e.optimistic_safe:
            if isolation == IsolationLevel.READ_COMMITTED:
                return (
                    "LOST_UPDATE",
                    "P4",
                    "HIGH",
                    f"Read-modify-write on {e.table}.{','.join(sorted(e.columns))} in {e.src} can lose updates under READ COMMITTED.",
                )
        return None

    all_ww_same_row = has_ww and all(e.same_row_unique for e in cycle if e.kind == "ww")
    all_guarded_rmw = has_ww and all(e.atomic_safe or e.optimistic_safe for e in cycle if e.kind == "ww")

    # Optimistic locking and atomic updates never neutralize cross-tx Write Skew cycles.
    if has_rw_pred and _has_consecutive_rw(cycle):
        if not all_ww_same_row:
            return (
                "PHANTOM_WRITE_SKEW",
                "G2-pred",
                "HIGH",
                "Dangerous structure with predicate anti-dependency allows phantom write skew.",
            )

    if has_rw_item and _has_consecutive_rw(cycle):
        if not all_ww_same_row:
            return (
                "WRITE_SKEW",
                "G2-item",
                "HIGH",
                "Dangerous structure of consecutive rw anti-dependencies allows write skew.",
            )

    if (has_rw_item or has_rw_pred) and has_ww and not all_guarded_rmw:
        if all_ww_same_row:
            if isolation == IsolationLevel.READ_COMMITTED:
                return (
                    "LOST_UPDATE",
                    "P4",
                    "HIGH",
                    "Read-modify-write cycle on the same unique row loses updates under READ COMMITTED.",
                )
            return None
        return (
            "LOST_UPDATE",
            "P4",
            "MEDIUM",
            "Overlapping read-write and write-write cycle risks lost updates.",
        )

    if isolation == IsolationLevel.READ_COMMITTED:
        if has_ww and not has_rw_item and not has_rw_pred:
            if any(e.src_is_rmw and e.dst_is_rmw for e in cycle) and not all_guarded_rmw:
                return (
                    "LOST_UPDATE",
                    "P4",
                    "HIGH",
                    "Read-modify-write transactions overwrite each other under READ COMMITTED.",
                )
        if rw_count >= 1 and (has_wr or has_ww):
            if not all_guarded_rmw:
                return (
                    "READ_SKEW",
                    "G-single",
                    "MEDIUM",
                    "Non-repeatable / skewed read across committed writes is possible under READ COMMITTED.",
                )

    return None


def analyze_transactions(
    transactions: list[Transaction],
    schema: Schema | None = None,
    isolation: IsolationLevel = IsolationLevel.SNAPSHOT_ISOLATION,
    dsg: DependencyGraph | None = None,
    engine: DbEngine = DbEngine.POSTGRES,
) -> AnalysisResult:
    graph = dsg if dsg is not None else build_dsg(transactions, schema, engine=engine)
    active_engine = graph.engine if dsg is not None else engine
    anomalies: list[Anomaly] = []
    seen_anomalies: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()

    if active_engine != DbEngine.SQLITE_WAL:
        lock_cycles = graph.lock_order_cycles or find_elementary_cycles(graph, allowed_kinds={"lock-order"})
        for cycle in lock_cycles:
            cls = _classify_cycle(cycle, isolation)
            if cls is None:
                continue
            kind, code, severity, explanation = cls
            txs = tuple(sorted({e.src for e in cycle} | {e.dst for e in cycle}))
            tables = tuple(sorted({e.table for e in cycle}))
            sig = (kind, txs, tables)
            if sig not in seen_anomalies:
                seen_anomalies.add(sig)
                edges_t = tuple(cycle)
                anomalies.append(
                    Anomaly(
                        kind=kind,
                        code=code,
                        severity=severity,
                        isolation=isolation,
                        transactions=txs,
                        edges=edges_t,
                        explanation=explanation,
                        counter_example=_synthesize_counter_example(kind, edges_t),
                        engine=active_engine,
                    )
                )

    dep_cycles = find_elementary_cycles(graph, allowed_kinds={"ww", "wr", "rw-item", "rw-pred"})
    for cycle in dep_cycles:
        tx_set = {e.src for e in cycle} | {e.dst for e in cycle}
        if _sqlite_serialized(tx_set, graph.tx_map, active_engine):
            continue
        cls = _classify_cycle(cycle, isolation)
        if cls is None:
            continue
        kind, code, severity, explanation = cls
        txs = tuple(sorted(tx_set))
        tables = tuple(sorted({e.table for e in cycle}))
        sig = (kind, txs, tables)
        if sig not in seen_anomalies:
            seen_anomalies.add(sig)
            edges_t = tuple(cycle)
            anomalies.append(
                Anomaly(
                    kind=kind,
                    code=code,
                    severity=severity,
                    isolation=isolation,
                    transactions=txs,
                    edges=edges_t,
                    explanation=explanation,
                    counter_example=_synthesize_counter_example(kind, edges_t),
                    engine=active_engine,
                )
            )

    if isolation != IsolationLevel.SERIALIZABLE:
        for e in graph.edges:
            if e.kind == "ww" and e.src_is_rmw and e.dst_is_rmw and not e.atomic_safe and not e.optimistic_safe:
                tx_set = {e.src, e.dst}
                if _sqlite_serialized(tx_set, graph.tx_map, active_engine):
                    continue
                if e.same_row_unique and isolation == IsolationLevel.SNAPSHOT_ISOLATION:
                    continue
                txs = tuple(sorted(tx_set))
                sig = ("LOST_UPDATE", txs, (e.table,))
                if sig not in seen_anomalies and not any(
                    a.transactions == txs and a.kind in ("WRITE_SKEW", "PHANTOM_WRITE_SKEW")
                    for a in anomalies
                ):
                    seen_anomalies.add(sig)
                    anomalies.append(
                        Anomaly(
                            kind="LOST_UPDATE",
                            code="P4",
                            severity="HIGH",
                            isolation=isolation,
                            transactions=txs,
                            edges=(e,),
                            explanation=f"Unguarded read-modify-write on {e.table}.{','.join(sorted(e.columns))} can lose updates.",
                            counter_example=_synthesize_counter_example("LOST_UPDATE", (e,)),
                            engine=active_engine,
                        )
                    )

    anomalies.sort(key=lambda a: (0 if a.severity == "HIGH" else 1, a.kind, a.transactions))
    return AnalysisResult(isolation=isolation, dsg=graph, anomalies=anomalies, engine=active_engine)
