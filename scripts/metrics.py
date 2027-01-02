#!/usr/bin/env python3
"""Lightweight SQLite telemetry & guardrail checker for glam (`results/metrics.sqlite`).

Commands:
  record --metric NAME --value NUM --unit UNIT [--scope SCOPE] [--params JSON] [--note TEXT]
  history [--metric NAME] [--limit N]
  compare [--metric NAME]
  set-baseline --metric NAME [--value NUM]   (defaults to latest recorded value)
  check-guardrails                           (checks latest run against guardrails.toml)
"""

import argparse
import datetime
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "results" / "metrics.sqlite"
GUARDRAILS_PATH = ROOT / "guardrails.toml"


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts_utc TEXT NOT NULL,
            git_rev TEXT NOT NULL,
            git_dirty INTEGER NOT NULL,
            metric TEXT NOT NULL,
            scope TEXT NOT NULL,
            value REAL NOT NULL,
            unit TEXT NOT NULL,
            params_json TEXT NOT NULL,
            note TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS baselines (
            metric TEXT NOT NULL,
            scope TEXT NOT NULL,
            value REAL NOT NULL,
            unit TEXT NOT NULL,
            git_rev TEXT NOT NULL,
            updated_utc TEXT NOT NULL,
            PRIMARY KEY (metric, scope)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS stress_runs (
            test_name TEXT PRIMARY KEY,
            cone_hash TEXT NOT NULL,
            duration_s REAL NOT NULL,
            git_rev TEXT NOT NULL,
            passed_utc TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_metrics_lookup ON metrics(metric, scope, id)"
    )
    return conn


def git_info() -> tuple[str, int]:
    try:
        rev = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=ROOT,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode()
        return rev, 1 if dirty_out.strip() else 0
    except Exception:
        return "nogit", 1


def load_guardrails() -> dict:
    with open(GUARDRAILS_PATH, "rb") as f:
        return tomllib.load(f)


def cmd_record(args: argparse.Namespace) -> int:
    conn = connect()
    rev, dirty = git_info()
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    conn.execute(
        """
        INSERT INTO metrics(ts_utc, git_rev, git_dirty, metric, scope, value, unit, params_json, note)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (ts, rev, dirty, args.metric, args.scope, args.value, args.unit, args.params, args.note),
    )
    # Auto-seed baseline if none exists yet.
    cur = conn.execute(
        "SELECT value FROM baselines WHERE metric = ? AND scope = ?",
        (args.metric, args.scope),
    )
    row = cur.fetchone()
    if row is None:
        conn.execute(
            """
            INSERT INTO baselines(metric, scope, value, unit, git_rev, updated_utc)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (args.metric, args.scope, args.value, args.unit, rev, ts),
        )
    conn.commit()

    # Check drift vs baseline
    g = load_guardrails()
    warn_pct = g.get("drift", {}).get("warn_regression_pct", 15.0)
    if row is not None and row[0] > 0:
        base = row[0]
        pct = ((args.value - base) / base) * 100.0
        if pct > warn_pct:
            print(
                f"[drift warn] {args.metric} ({args.scope}): {args.value:.3f} {args.unit} "
                f"vs baseline {base:.3f} {args.unit} (+{pct:.1f}%)"
            )
    return 0


def cmd_history(args: argparse.Namespace) -> int:
    conn = connect()
    if args.metric:
        rows = conn.execute(
            """
            SELECT ts_utc, git_rev, git_dirty, metric, scope, value, unit, note
            FROM metrics WHERE metric = ? ORDER BY id DESC LIMIT ?
            """,
            (args.metric, args.limit),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT ts_utc, git_rev, git_dirty, metric, scope, value, unit, note
            FROM metrics ORDER BY id DESC LIMIT ?
            """,
            (args.limit,),
        ).fetchall()
    for ts, rev, dirty, metric, scope, val, unit, note in reversed(rows):
        d = "*" if dirty else ""
        n = f"  ({note})" if note else ""
        print(f"{ts}  {rev}{d:<1}  {metric:<28} [{scope:<12}]  {val:>10.3f} {unit}{n}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    conn = connect()
    query = """
        SELECT b.metric, b.scope, b.value, b.unit, m.value, m.ts_utc
        FROM baselines b
        JOIN metrics m ON m.id = (
            SELECT MAX(id) FROM metrics m2 WHERE m2.metric = b.metric AND m2.scope = b.scope
        )
    """
    params: list = []
    if args.metric:
        query += " WHERE b.metric = ?"
        params.append(args.metric)
    query += " ORDER BY b.metric, b.scope"
    rows = conn.execute(query, params).fetchall()
    if not rows:
        print("No metrics recorded yet.")
        return 0
    print(f"{'Metric':<28} {'Scope':<12} {'Baseline':>12} {'Latest':>12} {'Delta':>10}")
    print("-" * 78)
    for metric, scope, base, unit, latest, _ts in rows:
        delta_str = "n/a" if base == 0 else f"{((latest - base) / base) * 100.0:+.1f}%"
        print(f"{metric:<28} {scope:<12} {base:>9.2f} {unit:<2} {latest:>9.2f} {unit:<2} {delta_str:>10}")
    return 0


def cmd_set_baseline(args: argparse.Namespace) -> int:
    conn = connect()
    rev, _ = git_info()
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    if args.value is not None:
        val, unit = args.value, args.unit
    else:
        row = conn.execute(
            "SELECT value, unit FROM metrics WHERE metric = ? AND scope = ? ORDER BY id DESC LIMIT 1",
            (args.metric, args.scope),
        ).fetchone()
        if row is None:
            print(f"No recorded metric for {args.metric} ({args.scope})", file=sys.stderr)
            return 1
        val, unit = row
    conn.execute(
        """
        INSERT INTO baselines(metric, scope, value, unit, git_rev, updated_utc)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(metric, scope) DO UPDATE SET
            value=excluded.value, unit=excluded.unit, git_rev=excluded.git_rev, updated_utc=excluded.updated_utc
        """,
        (args.metric, args.scope, val, unit, rev, ts),
    )
    conn.commit()
    print(f"Baseline updated: {args.metric} ({args.scope}) = {val:.3f} {unit}")
    return 0


def cmd_check_guardrails(_args: argparse.Namespace) -> int:
    g = load_guardrails()
    conn = connect()
    checks = [
        ("fast_gate_s", "workspace", g["gates"]["fast_gate_max_s"], "s"),
        ("kernel_loc", "glam-kernel", g["tcb"]["kernel_max_loc"], "loc"),
        ("core_binary_bytes", "glam-cli", g["binary"]["core_binary_max_bytes"], "B"),
        ("cli_cold_ms", "glam-cli", g["latency"]["cli_cold_max_ms"], "ms"),
        ("incremental_1k_ms", "glam-obj", g["latency"]["incremental_1k_max_ms"], "ms"),
        ("doubling_ratio", "glam-obj", g["throughput"]["max_doubling_ratio"], "x"),
        ("parser_doubling_ratio", "glam-obj", g["throughput"]["max_doubling_ratio"], "x"),
        ("lazy_slice_10k_ms", "glam-eval", g["latency"]["lazy_slice_10k_max_ms"], "ms"),
        ("eval_doubling_ratio", "glam-eval", g["throughput"]["max_doubling_ratio"], "x"),
    ]
    failed = 0
    for metric, scope, limit, unit in checks:
        row = conn.execute(
            "SELECT value FROM metrics WHERE metric = ? AND scope = ? ORDER BY id DESC LIMIT 1",
            (metric, scope),
        ).fetchone()
        if row is None:
            continue
        val = row[0]
        ok = val <= limit
        status = "OK" if ok else "FAIL"
        print(f"[{status}] {metric:<20} ({scope:<12}): {val:>8.3f} {unit} <= {limit} {unit}")
        if not ok:
            failed += 1
    return 1 if failed else 0


def compute_cone_hash(paths: list[str], features: list[str] | tuple[str, ...] = ()) -> str:
    h = hashlib.sha256()
    sorted_feats = sorted(set(features))
    if sorted_feats:
        h.update(f"FEATURES:{','.join(sorted_feats)}\n".encode())
    files: list[Path] = []
    effective_paths = list(paths)
    # `R1H-HC-11`: always include `Cargo.lock` so dependency/solver upgrades invalidate every stress cone.
    if "Cargo.lock" not in effective_paths:
        effective_paths.append("Cargo.lock")
    for raw in effective_paths:
        p = ROOT / raw
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file():
                    files.append(child)
        else:
            # `R1V-S5-06`: fail loudly on missing cone paths instead of silently freezing a stale hash!
            raise SystemExit(f"guardrails.toml stress cone path does not exist: {raw}")
    seen: set[Path] = set()
    for f in sorted(files):
        if f in seen:
            continue
        seen.add(f)
        rel = f.relative_to(ROOT).as_posix()
        data = f.read_bytes()
        h.update(f"FILE:{rel}:{len(data)}\n".encode())
        h.update(data)
    return h.hexdigest()


def cmd_stress_plan(args: argparse.Namespace) -> int:
    g = load_guardrails()
    conn = connect()
    plan = []
    for entry in g.get("stress_tests", []):
        name = entry["name"]
        cone_hash = compute_cone_hash(entry.get("cone", []), entry.get("features", []))
        row = conn.execute(
            "SELECT cone_hash, git_rev, passed_utc FROM stress_runs WHERE test_name = ?",
            (name,),
        ).fetchone()
        if args.all:
            should_run, reason = True, "forced (--all-stress)"
        elif row is None:
            should_run, reason = True, "never run"
        elif row[0] != cone_hash:
            should_run, reason = True, f"cone changed since {row[1]}"
        else:
            should_run, reason = False, f"cone unchanged since {row[1]}"
        plan.append(
            {
                "name": name,
                "package": entry["package"],
                "target": entry["target"],
                "features": list(entry.get("features", [])),
                "cone_hash": cone_hash,
                "exclusive": bool(entry.get("exclusive", False)),
                "run": should_run,
                "reason": reason,
            }
        )
    print(json.dumps(plan))
    return 0


def cmd_stress_record(args: argparse.Namespace) -> int:
    conn = connect()
    rev, _ = git_info()
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    conn.execute(
        """
        INSERT INTO stress_runs(test_name, cone_hash, duration_s, git_rev, passed_utc)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(test_name) DO UPDATE SET
            cone_hash=excluded.cone_hash,
            duration_s=excluded.duration_s,
            git_rev=excluded.git_rev,
            passed_utc=excluded.passed_utc
        """,
        (args.name, args.cone_hash, args.duration_s, rev, ts),
    )
    conn.commit()
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("record")
    r.add_argument("--metric", required=True)
    r.add_argument("--value", type=float, required=True)
    r.add_argument("--unit", required=True)
    r.add_argument("--scope", default="workspace")
    r.add_argument("--params", default="{}")
    r.add_argument("--note", default="")
    r.set_defaults(func=cmd_record)

    h = sub.add_parser("history")
    h.add_argument("--metric")
    h.add_argument("--limit", type=int, default=20)
    h.set_defaults(func=cmd_history)

    c = sub.add_parser("compare")
    c.add_argument("--metric")
    c.set_defaults(func=cmd_compare)

    b = sub.add_parser("set-baseline")
    b.add_argument("--metric", required=True)
    b.add_argument("--scope", default="workspace")
    b.add_argument("--value", type=float)
    b.add_argument("--unit", default="")
    b.set_defaults(func=cmd_set_baseline)

    cg = sub.add_parser("check-guardrails")
    cg.set_defaults(func=cmd_check_guardrails)

    sp = sub.add_parser("stress-plan")
    sp.add_argument("--all", action="store_true")
    sp.set_defaults(func=cmd_stress_plan)

    sr = sub.add_parser("stress-record")
    sr.add_argument("--name", required=True)
    sr.add_argument("--cone-hash", required=True)
    sr.add_argument("--duration-s", type=float, required=True)
    sr.set_defaults(func=cmd_stress_record)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
