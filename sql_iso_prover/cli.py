from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .analyzer import IsolationLevel, analyze_transactions
from .dsg import DbEngine
from .planner import PlanReport, format_dot, format_json, format_text, solve_min_pivot_fix
from .py_extractor import extract_from_python_file
from .repro import generate_repro_script, verify_dynamic
from .sql_parser import parse_sql


def _load_input(path: Path):
    if path.suffix.lower() == ".py":
        return extract_from_python_file(path)
    return parse_sql(path.read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sql-iso-prover",
        description="Static transaction isolation anomaly prover using Dependency Serialization Graphs.",
    )
    p.add_argument("input", type=Path, help="Path to .sql or .py file")
    p.add_argument(
        "--isolation",
        default="SI",
        help="Isolation level: RC, SI (default), or SERIALIZABLE",
    )
    p.add_argument(
        "--engine",
        default="postgres",
        choices=("postgres", "mysql-innodb", "sqlite-wal"),
        help="Database engine semantics profile (default: postgres)",
    )
    p.add_argument(
        "--format",
        choices=("text", "json", "dot"),
        default="text",
        help="Output format (default: text)",
    )
    p.add_argument(
        "--compare-levels",
        action="store_true",
        help="Evaluate READ COMMITTED, SNAPSHOT ISOLATION, and SERIALIZABLE side by side",
    )
    p.add_argument(
        "--emit-repro",
        type=Path,
        default=None,
        help="Write standalone Python concurrency reproducer script to PATH",
    )
    p.add_argument(
        "--verify-dynamic",
        action="store_true",
        help="Execute synthesized concurrency reproducer(s) against SQLite/threading",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.input.exists():
        print(f"Input file not found: {args.input}", file=sys.stderr)
        return 2

    parsed = _load_input(args.input)
    engine = DbEngine.parse(args.engine)

    if args.compare_levels:
        sections: list[str] = []
        for level in (
            IsolationLevel.READ_COMMITTED,
            IsolationLevel.SNAPSHOT_ISOLATION,
            IsolationLevel.SERIALIZABLE,
        ):
            res = analyze_transactions(parsed.transactions, parsed.schema, isolation=level, engine=engine)
            report = PlanReport(result=res, fixes=solve_min_pivot_fix(res))
            sections.append(format_text(report, parsed.warnings if level == IsolationLevel.READ_COMMITTED else None))
        print("\n" + ("\n" + "=" * 72 + "\n").join(sections))
        return 0

    try:
        iso = IsolationLevel.parse(args.isolation)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    res = analyze_transactions(parsed.transactions, parsed.schema, isolation=iso, engine=engine)
    report = PlanReport(result=res, fixes=solve_min_pivot_fix(res))

    if args.emit_repro is not None:
        script = generate_repro_script(report, parsed.schema)
        args.emit_repro.write_text(script, encoding="utf-8")

    if args.verify_dynamic and res.anomalies:
        report.dynamic_results = verify_dynamic(report, parsed.schema)

    if args.format == "json":
        print(format_json(report, parsed.warnings))
    elif args.format == "dot":
        print(format_dot(report))
    else:
        print(format_text(report, parsed.warnings))

    return 1 if res.anomalies else 0


if __name__ == "__main__":
    raise SystemExit(main())
