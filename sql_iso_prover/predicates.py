from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AliasStatus(str, Enum):
    MUST_SAME = "MUST_SAME"
    MAY_ALIAS = "MAY_ALIAS"
    MUST_DIFF = "MUST_DIFF"


@dataclass(frozen=True)
class LiteralVal:
    kind: str  # "num", "str", "bool", "null", "param"
    value: Any

    def __str__(self) -> str:
        if self.kind == "str":
            return f"'{self.value}'"
        if self.kind == "null":
            return "NULL"
        if self.kind == "bool":
            return "true" if self.value else "false"
        return str(self.value)


@dataclass(frozen=True)
class PredicateAtom:
    table: str
    column: str
    op: str  # "=", "!=", "<", "<=", ">", ">=", "IN", "NOT_IN", "IS_NULL", "IS_NOT_NULL"
    value: LiteralVal | None = None
    values: tuple[LiteralVal, ...] = ()
    rhs_table: str = ""
    rhs_column: str = ""

    @property
    def is_diff_atom(self) -> bool:
        return bool(self.rhs_column)

    @property
    def qualified(self) -> str:
        return f"{self.table}.{self.column}" if self.table else self.column

    @property
    def rhs_qualified(self) -> str:
        return f"{self.rhs_table}.{self.rhs_column}" if self.rhs_table else self.rhs_column

    def __str__(self) -> str:
        if self.op == "IS_NULL":
            return f"{self.qualified} IS NULL"
        if self.op == "IS_NOT_NULL":
            return f"{self.qualified} IS NOT NULL"
        if self.op in ("IN", "NOT_IN"):
            keyword = "IN" if self.op == "IN" else "NOT IN"
            items = ", ".join(str(v) for v in self.values)
            return f"{self.qualified} {keyword} ({items})"
        if self.is_diff_atom:
            off = self.value.value if self.value is not None else 0
            if off == 0:
                return f"{self.qualified} {self.op} {self.rhs_qualified}"
            return f"{self.qualified} - {self.rhs_qualified} {self.op} {off}"
        return f"{self.qualified} {self.op} {self.value}"


_NEGATE_OP = {
    "=": "!=",
    "!=": "=",
    "<": ">=",
    "<=": ">",
    ">": "<=",
    ">=": "<",
    "IN": "NOT_IN",
    "NOT_IN": "IN",
    "IS_NULL": "IS_NOT_NULL",
    "IS_NOT_NULL": "IS_NULL",
}


def negate_atom(atom: PredicateAtom) -> PredicateAtom | None:
    new_op = _NEGATE_OP.get(atom.op)
    if new_op is None:
        return None
    return PredicateAtom(
        table=atom.table,
        column=atom.column,
        op=new_op,
        value=atom.value,
        values=atom.values,
        rhs_table=atom.rhs_table,
        rhs_column=atom.rhs_column,
    )


def negate_dnf(
    clauses: list[tuple[PredicateAtom, ...]],
    max_clauses: int = 32,
) -> list[tuple[PredicateAtom, ...]]:
    if not clauses:
        return []
    acc: list[tuple[PredicateAtom, ...]] = [()]
    for clause in clauses:
        neg_atoms: list[tuple[PredicateAtom, ...]] = []
        for atom in clause:
            na = negate_atom(atom)
            if na is not None:
                neg_atoms.append((na,))
        if not neg_atoms:
            return []
        next_acc: list[tuple[PredicateAtom, ...]] = []
        for left in acc:
            for right in neg_atoms:
                if len(next_acc) >= max_clauses:
                    return next_acc
                next_acc.append(left + right)
        acc = next_acc
    return acc


@dataclass(frozen=True)
class PredicateFormula:
    # Disjunctive Normal Form: OR of AND-clauses. Empty tuple means TRUE (unrestricted).
    clauses: tuple[tuple[PredicateAtom, ...], ...] = ()
    columns: frozenset[tuple[str, str]] = field(default_factory=frozenset)

    @property
    def is_unrestricted(self) -> bool:
        return len(self.clauses) == 0

    def atoms(self) -> list[PredicateAtom]:
        out: list[PredicateAtom] = []
        for clause in self.clauses:
            out.extend(clause)
        return out

    def filter_for_table(self, table: str) -> PredicateFormula:
        t = table.lower()
        new_clauses: list[tuple[PredicateAtom, ...]] = []
        cols: set[tuple[str, str]] = set()
        for clause in self.clauses:
            kept: list[PredicateAtom] = []
            for a in clause:
                lhs_ok = not a.table or a.table.lower() == t
                rhs_ok = not a.is_diff_atom or (not a.rhs_table or a.rhs_table.lower() == t)
                if lhs_ok and rhs_ok:
                    kept.append(a)
            if not kept:
                return PredicateFormula()
            for a in kept:
                cols.add((t, a.column.lower()))
                if a.is_diff_atom:
                    cols.add((t, a.rhs_column.lower()))
            new_clauses.append(tuple(kept))
        return PredicateFormula(tuple(new_clauses), frozenset(cols))

    def columns_for_table(self, table: str) -> set[str]:
        t = table.lower()
        return {c for tbl, c in self.columns if not tbl or tbl == t}

    def eq_columns_for_table(self, table: str) -> set[str]:
        if not self.clauses:
            return set()
        t = table.lower()
        common: set[str] | None = None
        for clause in self.clauses:
            eqs = {
                a.column.lower()
                for a in clause
                if a.op == "=" and not a.is_diff_atom and (not a.table or a.table.lower() == t)
            }
            common = eqs if common is None else (common & eqs)
        return common or set()

    def describe(self) -> str:
        if not self.clauses:
            return "*"
        if len(self.clauses) == 1:
            return " AND ".join(str(a) for a in self.clauses[0])
        return " OR ".join("(" + " AND ".join(str(a) for a in c) + ")" for c in self.clauses)


def _literal_eq(a: LiteralVal, b: LiteralVal) -> bool | None:
    if a.kind == "null" or b.kind == "null":
        return None
    if a.kind == "param" or b.kind == "param":
        return None
    if a.kind == b.kind:
        return a.value == b.value
    if {a.kind, b.kind} == {"num", "bool"}:
        return float(a.value) == float(b.value)
    return False


def _compare_vals(a: LiteralVal, b: LiteralVal) -> int | None:
    if a.kind in ("null", "param") or b.kind in ("null", "param"):
        return None
    if a.kind == "num" and b.kind == "num":
        if a.value < b.value:
            return -1
        if a.value > b.value:
            return 1
        return 0
    if a.kind == "str" and b.kind == "str":
        if a.value < b.value:
            return -1
        if a.value > b.value:
            return 1
        return 0
    return None


def _interval_conflict(atoms: list[PredicateAtom]) -> bool:
    lower_val: LiteralVal | None = None
    lower_inclusive = True
    upper_val: LiteralVal | None = None
    upper_inclusive = True
    eq_vals: list[LiteralVal] = []
    neq_vals: list[LiteralVal] = []
    in_sets: list[tuple[LiteralVal, ...]] = []
    not_in_vals: list[LiteralVal] = []
    must_be_null = False
    must_not_be_null = False

    for a in atoms:
        if a.is_diff_atom:
            continue
        if a.op == "IS_NULL":
            must_be_null = True
        elif a.op == "IS_NOT_NULL":
            must_not_be_null = True
        elif a.op == "=" and a.value is not None:
            must_not_be_null = True
            eq_vals.append(a.value)
        elif a.op == "!=" and a.value is not None:
            must_not_be_null = True
            neq_vals.append(a.value)
        elif a.op == "IN":
            must_not_be_null = True
            in_sets.append(a.values)
        elif a.op == "NOT_IN":
            must_not_be_null = True
            not_in_vals.extend(a.values)
        elif a.op in (">", ">=") and a.value is not None:
            must_not_be_null = True
            if lower_val is None:
                lower_val = a.value
                lower_inclusive = a.op == ">="
            else:
                cmp = _compare_vals(a.value, lower_val)
                if cmp is not None and (cmp > 0 or (cmp == 0 and a.op == ">")):
                    lower_val = a.value
                    lower_inclusive = a.op == ">="
        elif a.op in ("<", "<=") and a.value is not None:
            must_not_be_null = True
            if upper_val is None:
                upper_val = a.value
                upper_inclusive = a.op == "<="
            else:
                cmp = _compare_vals(a.value, upper_val)
                if cmp is not None and (cmp < 0 or (cmp == 0 and a.op == "<")):
                    upper_val = a.value
                    upper_inclusive = a.op == "<="

    if must_be_null and must_not_be_null:
        return True

    for i in range(len(eq_vals)):
        for j in range(i + 1, len(eq_vals)):
            if _literal_eq(eq_vals[i], eq_vals[j]) is False:
                return True

    for ev in eq_vals:
        for nv in neq_vals + not_in_vals:
            if _literal_eq(ev, nv) is True:
                return True
        if lower_val is not None:
            cmp = _compare_vals(ev, lower_val)
            if cmp is not None and (cmp < 0 or (cmp == 0 and not lower_inclusive)):
                return True
        if upper_val is not None:
            cmp = _compare_vals(ev, upper_val)
            if cmp is not None and (cmp > 0 or (cmp == 0 and not upper_inclusive)):
                return True

    if lower_val is not None and upper_val is not None:
        cmp = _compare_vals(lower_val, upper_val)
        if cmp is not None:
            if cmp > 0:
                return True
            if cmp == 0 and not (lower_inclusive and upper_inclusive):
                return True

    def allowed_by_bounds(v: LiteralVal) -> bool:
        for ev in eq_vals:
            if _literal_eq(v, ev) is False:
                return False
        for nv in neq_vals + not_in_vals:
            if _literal_eq(v, nv) is True:
                return False
        if lower_val is not None:
            cmp = _compare_vals(v, lower_val)
            if cmp is not None and (cmp < 0 or (cmp == 0 and not lower_inclusive)):
                return False
        if upper_val is not None:
            cmp = _compare_vals(v, upper_val)
            if cmp is not None and (cmp > 0 or (cmp == 0 and not upper_inclusive)):
                return False
        return True

    for s in in_sets:
        if s and all(not allowed_by_bounds(v) for v in s):
            return True

    if len(in_sets) >= 2:
        first = in_sets[0]
        if all(v.kind not in ("param", "null") for v in first):
            if all(
                all(
                    any(_literal_eq(v, w) is not False for w in other)
                    for other in in_sets[1:]
                )
                is False
                for v in first
            ):
                return True

    return False


# Weight (c, strict_eps) represents c - strict_eps * epsilon for infinitesimal epsilon > 0.
_ZERO_NODE = "__ZERO__"


def _add_weight(a: tuple[float, int], b: tuple[float, int]) -> tuple[float, int]:
    return (a[0] + b[0], a[1] + b[1])


def _lt_weight(a: tuple[float, int], b: tuple[float, int]) -> bool:
    if a[0] != b[0]:
        return a[0] < b[0]
    # Larger strict_eps means strictly smaller value (c - 2*eps < c - 1*eps).
    return a[1] > b[1]


def _atom_to_diff_edges(
    atom: PredicateAtom,
    domain: str,
) -> list[tuple[str, str, tuple[float, int]]]:
    if atom.value is None or atom.value.kind != "num":
        return []
    c = float(atom.value.value)
    u = atom.qualified.lower()
    v = atom.rhs_qualified.lower() if atom.is_diff_atom else _ZERO_NODE
    is_int = domain == "int" and c.is_integer()

    def le_edge(lhs: str, rhs: str, bound: float, strict: bool) -> tuple[str, str, tuple[float, int]]:
        if strict and is_int:
            return (rhs, lhs, (bound - 1.0, 0))
        return (rhs, lhs, (bound, 1 if strict else 0))

    op = atom.op
    if op == "<=":
        return [le_edge(u, v, c, False)]
    if op == "<":
        return [le_edge(u, v, c, True)]
    if op == ">=":
        return [le_edge(v, u, -c, False)]
    if op == ">":
        return [le_edge(v, u, -c, True)]
    if op == "=":
        return [le_edge(u, v, c, False), le_edge(v, u, -c, False)]
    return []


def check_difference_constraints_unsat(
    atoms: list[PredicateAtom] | tuple[PredicateAtom, ...],
    domain: str = "real",
) -> bool:
    """Bellman-Ford negative-cycle check for linear difference constraints x - y <= c."""
    edges: list[tuple[str, str, tuple[float, int]]] = []
    nodes: set[str] = {_ZERO_NODE}
    has_diff_atom = False

    for a in atoms:
        if a.is_diff_atom:
            has_diff_atom = True
        atom_edges = _atom_to_diff_edges(a, domain)
        for src, dst, w in atom_edges:
            edges.append((src, dst, w))
            nodes.add(src)
            nodes.add(dst)

    if not edges or (not has_diff_atom and domain != "int"):
        return False

    # Starting all nodes at (0, 0) mirrors adding a zero-weight virtual super-source.
    dist: dict[str, tuple[float, int]] = {n: (0.0, 0) for n in nodes}
    n_count = len(nodes)

    for _ in range(n_count - 1):
        changed = False
        for src, dst, w in edges:
            cand = _add_weight(dist[src], w)
            if _lt_weight(cand, dist[dst]):
                dist[dst] = cand
                changed = True
        if not changed:
            return False

    for src, dst, w in edges:
        if _lt_weight(_add_weight(dist[src], w), dist[dst]):
            return True
    return False


def difference_logic_sat(
    constraints: list[tuple[str, str, str, int | float]],
    domain: str = "int",
) -> bool:
    """Check satisfiability of (lhs, op, rhs, offset) meaning lhs - rhs op offset (rhs='' for constant)."""
    atoms = [
        PredicateAtom(
            table="",
            column=lhs,
            op=op,
            value=LiteralVal("num", offset),
            rhs_table="",
            rhs_column=rhs,
        )
        for lhs, op, rhs, offset in constraints
    ]
    return not check_difference_constraints_unsat(atoms, domain=domain)


def clauses_disjoint(
    c1: tuple[PredicateAtom, ...],
    c2: tuple[PredicateAtom, ...],
    domain: str = "real",
) -> bool:
    combined = c1 + c2
    by_col: dict[str, list[PredicateAtom]] = {}
    for a in combined:
        if not a.is_diff_atom:
            by_col.setdefault(a.column.lower(), []).append(a)
    if any(_interval_conflict(atoms) for atoms in by_col.values()):
        return True
    return check_difference_constraints_unsat(combined, domain=domain)


def predicates_disjoint(
    p1: PredicateFormula,
    p2: PredicateFormula,
    domain: str = "real",
) -> bool:
    if p1.is_unrestricted or p2.is_unrestricted:
        return False
    for c1 in p1.clauses:
        for c2 in p2.clauses:
            if not clauses_disjoint(c1, c2, domain=domain):
                return False
    return True


def update_can_affect_predicate(
    pred: PredicateFormula,
    table: str,
    assigned_values: dict[str, LiteralVal | None],
) -> bool:
    if pred.is_unrestricted:
        return True
    tpred = pred.filter_for_table(table)
    if tpred.is_unrestricted:
        return True
    lowered = {k.lower(): v for k, v in assigned_values.items()}
    relevant = tpred.columns_for_table(table)
    if not (relevant & set(lowered.keys())):
        return False

    post_atoms: list[PredicateAtom] = []
    for col in relevant:
        if col in lowered and lowered[col] is not None:
            val = lowered[col]
            if val.kind == "null":
                post_atoms.append(PredicateAtom(table=table, column=col, op="IS_NULL"))
            else:
                post_atoms.append(PredicateAtom(table=table, column=col, op="=", value=val))
    if not post_atoms:
        return True
    post_pred = PredicateFormula(
        clauses=(tuple(post_atoms),),
        columns=frozenset((table.lower(), c) for c in lowered),
    )
    return not predicates_disjoint(tpred, post_pred)


def insert_can_match_predicate(
    pred: PredicateFormula,
    table: str,
    inserted_values: dict[str, LiteralVal | None],
) -> bool:
    if pred.is_unrestricted:
        return True
    tpred = pred.filter_for_table(table)
    if tpred.is_unrestricted:
        return True
    atoms: list[PredicateAtom] = []
    for col, val in inserted_values.items():
        if val is None:
            continue
        if val.kind == "null":
            atoms.append(PredicateAtom(table=table, column=col.lower(), op="IS_NULL"))
        else:
            atoms.append(PredicateAtom(table=table, column=col.lower(), op="=", value=val))
    if not atoms:
        return True
    ins_pred = PredicateFormula(clauses=(tuple(atoms),))
    return not predicates_disjoint(tpred, ins_pred)


def _clause_eq_map(clause: tuple[PredicateAtom, ...], table: str) -> dict[str, list[LiteralVal]]:
    t = table.lower()
    out: dict[str, list[LiteralVal]] = {}
    for a in clause:
        if (
            a.op == "="
            and not a.is_diff_atom
            and a.value is not None
            and (not a.table or a.table.lower() == t)
        ):
            out.setdefault(a.column.lower(), []).append(a.value)
    return out


def _val_alias_status(v1: LiteralVal, v2: LiteralVal, same_tx: bool) -> AliasStatus:
    if v1.kind == "null" or v2.kind == "null":
        return AliasStatus.MAY_ALIAS
    if v1.kind == "param" or v2.kind == "param":
        if (
            same_tx
            and v1.kind == "param"
            and v2.kind == "param"
            and v1.value == v2.value
            and isinstance(v1.value, str)
            and v1.value.startswith(":")
            and v1.value != ":_expr"
        ):
            return AliasStatus.MUST_SAME
        return AliasStatus.MAY_ALIAS
    eq = _literal_eq(v1, v2)
    if eq is True:
        return AliasStatus.MUST_SAME
    if eq is False:
        return AliasStatus.MUST_DIFF
    return AliasStatus.MAY_ALIAS


def _clause_pair_key_alias(
    c1: tuple[PredicateAtom, ...],
    c2: tuple[PredicateAtom, ...],
    table: str,
    unique_sets: list[frozenset[str]],
    same_tx: bool,
) -> AliasStatus:
    eq1 = _clause_eq_map(c1, table)
    eq2 = _clause_eq_map(c2, table)
    saw_may = False

    for u in unique_sets:
        if not u:
            continue
        if not u.issubset(eq1.keys()) or not u.issubset(eq2.keys()):
            saw_may = True
            continue
        col_statuses: list[AliasStatus] = []
        for col in u:
            # Prefer a definite status across multiple eq constraints on the same column.
            best = AliasStatus.MAY_ALIAS
            for v1 in eq1[col]:
                for v2 in eq2[col]:
                    st = _val_alias_status(v1, v2, same_tx)
                    if st == AliasStatus.MUST_DIFF:
                        best = AliasStatus.MUST_DIFF
                        break
                    if st == AliasStatus.MUST_SAME:
                        best = AliasStatus.MUST_SAME
                if best == AliasStatus.MUST_DIFF:
                    break
            col_statuses.append(best)
        if all(s == AliasStatus.MUST_SAME for s in col_statuses):
            return AliasStatus.MUST_SAME
        if any(s == AliasStatus.MUST_DIFF for s in col_statuses):
            continue
        saw_may = True

    return AliasStatus.MAY_ALIAS if saw_may else AliasStatus.MUST_DIFF


def same_unique_row(
    p1: PredicateFormula,
    p2: PredicateFormula,
    table: str,
    unique_sets: list[frozenset[str]],
    same_tx: bool = False,
) -> AliasStatus:
    """Return MUST_SAME only when all PK/UNIQUE cols bind to identical literals (or same named param within same tx)."""
    if not unique_sets or p1.is_unrestricted or p2.is_unrestricted:
        return AliasStatus.MAY_ALIAS

    pair_statuses = [
        _clause_pair_key_alias(c1, c2, table, unique_sets, same_tx)
        for c1 in p1.clauses
        for c2 in p2.clauses
    ]
    if all(s == AliasStatus.MUST_SAME for s in pair_statuses):
        return AliasStatus.MUST_SAME
    if all(s == AliasStatus.MUST_DIFF for s in pair_statuses):
        return AliasStatus.MUST_DIFF
    return AliasStatus.MAY_ALIAS


def same_unique_insert(
    vals1: dict[str, LiteralVal | None],
    vals2: dict[str, LiteralVal | None],
    unique_sets: list[frozenset[str]],
    on_conflict_cols: list[str] | None = None,
    same_tx: bool = False,
) -> AliasStatus:
    keys: list[frozenset[str]] = list(unique_sets)
    if on_conflict_cols:
        keys.append(frozenset(c.lower() for c in on_conflict_cols))
    if not keys:
        return AliasStatus.MAY_ALIAS

    v1 = {k.lower(): v for k, v in vals1.items()}
    v2 = {k.lower(): v for k, v in vals2.items()}
    saw_may = False

    for u in keys:
        if not u:
            continue
        col_statuses: list[AliasStatus] = []
        for col in u:
            a, b = v1.get(col), v2.get(col)
            if a is None or b is None:
                col_statuses.append(AliasStatus.MAY_ALIAS)
            else:
                col_statuses.append(_val_alias_status(a, b, same_tx))
        if all(s == AliasStatus.MUST_SAME for s in col_statuses):
            return AliasStatus.MUST_SAME
        if any(s == AliasStatus.MUST_DIFF for s in col_statuses):
            continue
        saw_may = True

    return AliasStatus.MAY_ALIAS if saw_may else AliasStatus.MUST_DIFF
