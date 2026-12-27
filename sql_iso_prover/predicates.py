from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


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

    @property
    def qualified(self) -> str:
        return f"{self.table}.{self.column}" if self.table else self.column

    def __str__(self) -> str:
        if self.op == "IS_NULL":
            return f"{self.qualified} IS NULL"
        if self.op == "IS_NOT_NULL":
            return f"{self.qualified} IS NOT NULL"
        if self.op in ("IN", "NOT_IN"):
            keyword = "IN" if self.op == "IN" else "NOT IN"
            items = ", ".join(str(v) for v in self.values)
            return f"{self.qualified} {keyword} ({items})"
        return f"{self.qualified} {self.op} {self.value}"


@dataclass(frozen=True)
class PredicateFormula:
    # Disjunctive Normal Form: OR of AND-clauses. Empty list means TRUE (unrestricted).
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
            kept = tuple(a for a in clause if not a.table or a.table.lower() == t)
            if not kept:
                return PredicateFormula()
            for a in kept:
                cols.add((t, a.column.lower()))
            new_clauses.append(kept)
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
                if a.op == "=" and (not a.table or a.table.lower() == t)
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


def clauses_disjoint(c1: tuple[PredicateAtom, ...], c2: tuple[PredicateAtom, ...]) -> bool:
    by_col: dict[str, list[PredicateAtom]] = {}
    for a in c1 + c2:
        by_col.setdefault(a.column.lower(), []).append(a)
    return any(_interval_conflict(atoms) for atoms in by_col.values())


def predicates_disjoint(p1: PredicateFormula, p2: PredicateFormula) -> bool:
    if p1.is_unrestricted or p2.is_unrestricted:
        return False
    for c1 in p1.clauses:
        for c2 in p2.clauses:
            if not clauses_disjoint(c1, c2):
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
    relevant = tpred.columns_for_table(table)
    if not (relevant & set(assigned_values.keys())):
        return False

    # Check if the post-image values assigned by UPDATE can satisfy the SELECT predicate.
    post_atoms: list[PredicateAtom] = []
    for col in relevant:
        if col in assigned_values and assigned_values[col] is not None:
            post_atoms.append(PredicateAtom(table=table, column=col, op="=", value=assigned_values[col]))
    if not post_atoms:
        return True
    post_pred = PredicateFormula(clauses=(tuple(post_atoms),), columns=frozenset((table, c) for c in assigned_values))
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
            atoms.append(PredicateAtom(table=table, column=col, op="IS_NULL"))
        else:
            atoms.append(PredicateAtom(table=table, column=col, op="=", value=val))
    if not atoms:
        return True
    ins_pred = PredicateFormula(clauses=(tuple(atoms),))
    return not predicates_disjoint(tpred, ins_pred)


def same_unique_row(
    p1: PredicateFormula,
    p2: PredicateFormula,
    table: str,
    unique_sets: list[frozenset[str]],
) -> bool:
    if not unique_sets:
        return False
    eq1 = p1.eq_columns_for_table(table)
    eq2 = p2.eq_columns_for_table(table)
    common = eq1 & eq2
    if not common:
        return False
    return any(u and u.issubset(common) for u in unique_sets)
