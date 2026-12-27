from __future__ import annotations

from dataclasses import dataclass, field
import json

from .analyzer import AnalysisResult, Anomaly


@dataclass(frozen=True)
class FixAction:
    id: str
    strategy: str  # "SELECT_FOR_UPDATE", "OPTIMISTIC_LOCK", "MATERIALIZE_CONFLICT", "LOCK_ORDER", "SERIALIZABLE"
    target: str
    cost: int
    description: str
    covers: frozenset[int] = field(default_factory=frozenset)


@dataclass
class PlanReport:
    result: AnalysisResult
    fixes: list[FixAction] = field(default_factory=list)
    dynamic_results: list[object] = field(default_factory=list)


def _candidate_fixes_for_anomaly(idx: int, anomaly: Anomaly) -> list[tuple[str, str, str, int, str]]:
    out: list[tuple[str, str, str, int, str]] = []

    if anomaly.kind == "LOCK_ORDER_DEADLOCK":
        resources = sorted({r for e in anomaly.edges for r in e.columns})
        order_str = " -> ".join(resources)
        out.append((
            f"lock_order:{order_str}",
            "LOCK_ORDER",
            order_str,
            1,
            f"Enforce canonical lock order ({order_str}) across {', '.join(anomaly.transactions)}",
        ))
        return out

    if anomaly.kind == "LOST_UPDATE":
        for e in anomaly.edges:
            if e.kind in ("rw-item", "ww"):
                out.append((
                    f"opt:{e.table}",
                    "OPTIMISTIC_LOCK",
                    e.table,
                    1,
                    f"Add optimistic version check (WHERE version = :v, SET version = version + 1) on {e.table}",
                ))
                out.append((
                    f"sfu:{e.src}:{e.table}",
                    "SELECT_FOR_UPDATE",
                    f"{e.src} ({e.table})",
                    2,
                    f"Add FOR UPDATE to SELECT on {e.table} inside {e.src}",
                ))

    elif anomaly.kind == "WRITE_SKEW":
        for e in anomaly.edges:
            if e.kind == "rw-item":
                out.append((
                    f"sfu:{e.src}:{e.table}",
                    "SELECT_FOR_UPDATE",
                    f"{e.src} ({e.table})",
                    2,
                    f"Add FOR UPDATE to SELECT on {e.table} inside {e.src} to break rw-item cycle",
                ))
        tx_key = ",".join(anomaly.transactions)
        out.append((
            f"ser:{tx_key}",
            "SERIALIZABLE",
            tx_key,
            4,
            f"Elevate {tx_key} to ISOLATION LEVEL SERIALIZABLE",
        ))

    elif anomaly.kind == "PHANTOM_WRITE_SKEW":
        for e in anomaly.edges:
            if e.kind == "rw-pred":
                out.append((
                    f"mat:{e.table}",
                    "MATERIALIZE_CONFLICT",
                    e.table,
                    3,
                    f"Materialize conflict via parent/guard row lock on {e.table} (or advisory lock)",
                ))
        tx_key = ",".join(anomaly.transactions)
        out.append((
            f"ser:{tx_key}",
            "SERIALIZABLE",
            tx_key,
            4,
            f"Elevate {tx_key} to ISOLATION LEVEL SERIALIZABLE",
        ))

    elif anomaly.kind == "READ_SKEW":
        tx_key = ",".join(anomaly.transactions)
        out.append((
            f"si:{tx_key}",
            "SERIALIZABLE",
            tx_key,
            3,
            f"Raise isolation for {tx_key} from READ COMMITTED to SNAPSHOT ISOLATION or SERIALIZABLE",
        ))

    out.append((
        "ser:__all__",
        "SERIALIZABLE",
        "ALL",
        10,
        "Run transactions under ISOLATION LEVEL SERIALIZABLE",
    ))
    return out


def solve_min_pivot_fix(result: AnalysisResult) -> list[FixAction]:
    """Exact branch-and-bound Minimum Hitting Set minimizing (total_cost, len(chosen))."""
    anomalies = result.anomalies
    if not anomalies:
        return []

    raw_map: dict[str, tuple[str, str, int, str, set[int]]] = {}
    for idx, anomaly in enumerate(anomalies):
        for fid, strategy, target, cost, desc in _candidate_fixes_for_anomaly(idx, anomaly):
            entry = raw_map.get(fid)
            if entry is None:
                raw_map[fid] = (strategy, target, cost, desc, {idx})
            else:
                entry[4].add(idx)

    candidates = [
        FixAction(id=fid, strategy=s, target=t, cost=c, description=d, covers=frozenset(cov))
        for fid, (s, t, c, d, cov) in raw_map.items()
    ]
    candidates.sort(key=lambda f: (f.cost, -len(f.covers), f.id))

    all_mask = (1 << len(anomalies)) - 1
    cand_masks = [sum(1 << i for i in f.covers) for f in candidates]

    best_score: tuple[int, int] = (10**9, len(candidates) + 1)
    best_indices: list[int] = []

    def search(covered_mask: int, chosen: list[int], total_cost: int) -> None:
        nonlocal best_score, best_indices
        if covered_mask == all_mask:
            score = (total_cost, len(chosen))
            if score < best_score:
                best_score = score
                best_indices = list(chosen)
            return
        if total_cost > best_score[0]:
            return
        if total_cost == best_score[0] and len(chosen) >= best_score[1]:
            return

        uncovered = all_mask & ~covered_mask
        target_bit = -1
        best_branching = len(candidates) + 1
        for i in range(len(anomalies)):
            bit = 1 << i
            if not (uncovered & bit):
                continue
            count = sum(1 for m in cand_masks if m & bit)
            if count < best_branching:
                best_branching = count
                target_bit = bit

        if target_bit == -1:
            return

        options = [idx for idx, m in enumerate(cand_masks) if m & target_bit]
        options.sort(key=lambda idx: (candidates[idx].cost, -bin(cand_masks[idx] & uncovered).count("1"), idx))
        for idx in options:
            if idx in chosen:
                continue
            next_cost = total_cost + candidates[idx].cost
            if next_cost > best_score[0]:
                continue
            if next_cost == best_score[0] and len(chosen) + 1 >= best_score[1]:
                continue
            chosen.append(idx)
            search(covered_mask | cand_masks[idx], chosen, next_cost)
            chosen.pop()

    search(0, [], 0)
    return [candidates[i] for i in best_indices]


def format_text(report: PlanReport, warnings: list[object] | None = None) -> str:
    res = report.result
    lines: list[str] = []
    lines.append(f"Engine: {res.engine.value} | Isolation Level: {res.isolation.value}")
    lines.append(
        f"DSG: {len(res.dsg.nodes)} tx node(s), {len(res.dsg.edges)} edge(s) "
        f"[pruned: col={res.dsg.pruned_column_disjoint}, pred={res.dsg.pruned_disjoint}, guard={res.dsg.pruned_guarded}]"
    )
    if warnings:
        lines.append("")
        lines.append("Warnings:")
        for w in warnings:
            code = getattr(w, "code", "WARNING")
            msg = getattr(w, "message", str(w))
            ln = getattr(w, "line", 0)
            lines.append(f"  [{code}] line {ln}: {msg}")

    if not res.anomalies:
        lines.append("")
        lines.append("No isolation anomalies detected.")
        return "\n".join(lines)

    lines.append("")
    lines.append(f"Detected Anomalies ({len(res.anomalies)}):")
    for idx, a in enumerate(res.anomalies, 1):
        lines.append(f"  {idx}. [{a.severity}] {a.kind} ({a.code}) involving {', '.join(a.transactions)}")
        lines.append(f"     {a.explanation}")
        if a.counter_example:
            lines.append(f"     Schedule: {a.counter_example}")

    if report.fixes:
        total_cost = sum(f.cost for f in report.fixes)
        lines.append("")
        lines.append(f"Minimum Pivot Fix ({len(report.fixes)} action(s), total cost={total_cost}):")
        for f in report.fixes:
            covered = ", ".join(str(i + 1) for i in sorted(f.covers))
            lines.append(f"  - [{f.strategy}] (cost={f.cost}) {f.description} (covers anomaly #{covered})")

    if report.dynamic_results:
        lines.append("")
        lines.append("Dynamic Verification:")
        for dr in report.dynamic_results:
            status = "REPRODUCED" if getattr(dr, "reproduced", False) else "NOT REPRODUCED"
            kind = getattr(dr, "anomaly_kind", "UNKNOWN")
            details = getattr(dr, "details", "")
            lines.append(f"  - [{status}] {kind}: {details}")

    return "\n".join(lines)


def format_json(report: PlanReport, warnings: list[object] | None = None) -> str:
    res = report.result
    payload = {
        "engine": res.engine.value,
        "isolation": res.isolation.value,
        "dsg": {
            "nodes": res.dsg.nodes,
            "edges": [
                {
                    "src": e.src,
                    "dst": e.dst,
                    "kind": e.kind,
                    "table": e.table,
                    "columns": sorted(e.columns),
                    "same_row_unique": e.same_row_unique,
                    "guarded_by": e.guarded_by,
                    "reason": e.reason,
                }
                for e in res.dsg.edges
            ],
            "pruned": {
                "column_disjoint": res.dsg.pruned_column_disjoint,
                "predicate_disjoint": res.dsg.pruned_disjoint,
                "guarded": res.dsg.pruned_guarded,
            },
        },
        "warnings": [
            {
                "code": getattr(w, "code", "WARNING"),
                "line": getattr(w, "line", 0),
                "message": getattr(w, "message", str(w)),
            }
            for w in (warnings or [])
        ],
        "anomalies": [
            {
                "kind": a.kind,
                "code": a.code,
                "severity": a.severity,
                "transactions": list(a.transactions),
                "explanation": a.explanation,
                "counter_example": a.counter_example,
            }
            for a in res.anomalies
        ],
        "minimum_pivot_fix": [
            {
                "strategy": f.strategy,
                "target": f.target,
                "cost": f.cost,
                "description": f.description,
                "covers": sorted(i + 1 for i in f.covers),
            }
            for f in report.fixes
        ],
    }
    if report.dynamic_results:
        payload["dynamic_verification"] = [
            {
                "anomaly_kind": getattr(dr, "anomaly_kind", "UNKNOWN"),
                "reproduced": getattr(dr, "reproduced", False),
                "details": getattr(dr, "details", ""),
            }
            for dr in report.dynamic_results
        ]
    return json.dumps(payload, indent=2)


def format_dot(report: PlanReport) -> str:
    res = report.result
    colors = {
        "rw-item": "#dc2626",
        "rw-pred": "#b91c1c",
        "ww": "#2563eb",
        "wr": "#16a34a",
        "lock-order": "#d97706",
    }
    lines = ["digraph DSG {", "  rankdir=LR;", "  node [shape=box, style=rounded, fontname=\"monospace\"];"]
    for n in res.dsg.nodes:
        safe = n.replace('"', '\\"')
        lines.append(f'  "{safe}";')
    for e in res.dsg.edges:
        src = e.src.replace('"', '\\"')
        dst = e.dst.replace('"', '\\"')
        label = e.short_label().replace('"', '\\"')
        color = colors.get(e.kind, "#334155")
        style = "dashed" if e.kind.startswith("rw") else "solid"
        lines.append(
            f'  "{src}" -> "{dst}" [label="{label}", color="{color}", fontcolor="{color}", style="{style}"];'
        )
    lines.append("}")
    return "\n".join(lines)
