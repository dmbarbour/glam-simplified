#!/usr/bin/env python3
"""Parallel test builder & runner for `scripts/check.sh`.

- `fast`:   compiles workspace `--lib`, `--bins`, and non-stress integration tests in one
            `cargo test --no-run` pass (skipping stress-only targets from `guardrails.toml`),
            then runs all compiled test binaries concurrently.
- `stress`: queries `scripts/metrics.py stress-plan`, compiles only due stress targets in
            one `cargo test --no-run` pass, runs them concurrently, and records results.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parent.parent
GUARDRAILS_PATH = ROOT / "guardrails.toml"
RESULT_RE = re.compile(r"test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored;")


def load_guardrails() -> dict:
    with open(GUARDRAILS_PATH, "rb") as f:
        return tomllib.load(f)


def workspace_packages() -> list[dict]:
    out = subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=ROOT,
    )
    meta = json.loads(out.decode())
    members = set(meta["workspace_members"])
    return [pkg for pkg in meta["packages"] if pkg["id"] in members]


def build_test_binaries(
    cargo_args: list[str],
    manifest_to_pkg: dict[str, str],
    profile: str | None = None,
) -> tuple[float, list[dict]]:
    cmd = ["cargo", "test"]
    if profile:
        cmd.extend(["--profile", profile])
    cmd.extend([*cargo_args, "--no-run", "--message-format=json-render-diagnostics"])
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE)
    build_s = time.monotonic() - t0
    if proc.returncode != 0:
        sys.exit(proc.returncode)

    seen: set[str] = set()
    bins: list[dict] = []
    for raw in proc.stdout.decode(errors="replace").splitlines():
        if not raw.startswith("{"):
            continue
        msg = json.loads(raw)
        if (
            msg.get("reason") == "compiler-artifact"
            and msg.get("executable")
            and msg.get("profile", {}).get("test")
        ):
            exe = msg["executable"]
            if exe in seen:
                continue
            seen.add(exe)
            target = msg["target"]
            manifest_str = msg["manifest_path"]
            pkg_dir = Path(manifest_str).parent
            pkg = manifest_to_pkg.get(manifest_str, pkg_dir.name)
            bins.append(
                {
                    "pkg": pkg,
                    "kind": target["kind"][0] if target["kind"] else "test",
                    "target": target["name"],
                    "exe": exe,
                    "manifest_dir": str(pkg_dir),
                }
            )
    bins.sort(key=lambda b: (b["pkg"], b["kind"], b["target"]))
    return build_s, bins


def run_one_binary(entry: dict, extra_args: list[str], timeout_s: float) -> dict:
    env = os.environ.copy()
    env["CARGO_MANIFEST_DIR"] = entry["manifest_dir"]
    env["CARGO_PKG_NAME"] = entry["pkg"]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [entry["exe"], *extra_args],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
        )
        dur = time.monotonic() - t0
        return {
            "entry": entry,
            "ok": proc.returncode == 0,
            "timed_out": False,
            "rc": proc.returncode,
            "dur": dur,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except subprocess.TimeoutExpired as exc:
        dur = time.monotonic() - t0
        return {
            "entry": entry,
            "ok": False,
            "timed_out": True,
            "rc": 124,
            "dur": dur,
            "stdout": (exc.stdout or b"").decode(errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or ""),
            "stderr": (exc.stderr or b"").decode(errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or ""),
        }


def summarize_result(stdout: str) -> str:
    matches = RESULT_RE.findall(stdout)
    if not matches:
        return "0 passed"
    passed = sum(int(m[1]) for m in matches)
    failed = sum(int(m[2]) for m in matches)
    if failed:
        return f"{passed} passed, {failed} failed"
    return f"{passed} passed"


def cmd_fast(args: argparse.Namespace) -> int:
    g = load_guardrails()
    stress_targets = {(e["package"], e["target"]) for e in g.get("stress_tests", [])}

    pkgs = workspace_packages()
    manifest_to_pkg = {p["manifest_path"]: p["name"] for p in pkgs}
    fast_tests: list[str] = []
    for pkg in pkgs:
        pname = pkg["name"]
        for t in pkg["targets"]:
            if "test" in t["kind"] and (pname, t["name"]) not in stress_targets:
                fast_tests.append(t["name"])

    cargo_args = ["--workspace", "--lib", "--bins"]
    for tname in sorted(set(fast_tests)):
        cargo_args.extend(["--test", tname])

    build_s, bins = build_test_binaries(cargo_args, manifest_to_pkg)
    print(f"  compile fast targets ({len(bins)} test binaries): {build_s:.2f}s")

    t0 = time.monotonic()
    results = []
    workers = max(1, min(len(bins), os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(run_one_binary, b, ["--skip", "stress_test_"], args.timeout)
            for b in bins
        ]
        for fut in as_completed(futs):
            results.append(fut.result())
    exec_s = time.monotonic() - t0

    results.sort(key=lambda r: (-r["dur"], r["entry"]["pkg"], r["entry"]["target"]))
    failed = 0
    total_passed = 0
    for r in results:
        e = r["entry"]
        label = f"{e['pkg']}/{e['target']}"
        summary = summarize_result(r["stdout"])
        m = RESULT_RE.search(r["stdout"])
        if m:
            total_passed += int(m.group(2))
        if r["ok"]:
            print(f"  [ok  ] {label:<40} {r['dur']:5.2f}s  ({summary})")
        else:
            failed += 1
            reason = "TIMEOUT" if r["timed_out"] else f"exit {r['rc']}"
            print(f"  [FAIL] {label:<40} {r['dur']:5.2f}s  ({reason})")
            if r["stdout"].strip():
                print(r["stdout"].rstrip())
            if r["stderr"].strip():
                print(r["stderr"].rstrip(), file=sys.stderr)

    print(f"  execute parallel ({total_passed} passed across {len(bins)} binaries): {exec_s:.2f}s")
    return 1 if failed else 0


def cmd_stress(args: argparse.Namespace) -> int:
    plan_cmd = [sys.executable, str(ROOT / "scripts" / "metrics.py"), "stress-plan"]
    if args.all:
        plan_cmd.append("--all")
    plan = json.loads(subprocess.check_output(plan_cmd, cwd=ROOT).decode())

    groups: dict[tuple[str, str, tuple[str, ...]], list[dict]] = {}
    for item in plan:
        if not item["run"]:
            print(f"  [skip] {item['name']} ({item['reason']}, cone={item['cone_hash'][:12]})")
        else:
            feats = tuple(item.get("features", []))
            groups.setdefault((item["package"], item["target"], feats), []).append(item)

    if not groups:
        return 0

    manifest_to_pkg = {p["manifest_path"]: p["name"] for p in workspace_packages()}
    by_feat: dict[tuple[str, ...], list[tuple[str, str]]] = {}
    for pkg, target, feats in groups:
        by_feat.setdefault(feats, []).append((pkg, target))

    by_key: dict[tuple[str, str, tuple[str, ...]], dict] = {}
    total_build_s = 0.0
    for feats, pairs in sorted(by_feat.items()):
        pkgs = sorted({p for p, _t in pairs})
        targets = sorted({t for _p, t in pairs})
        cargo_args: list[str] = []
        for p in pkgs:
            cargo_args.extend(["-p", p])
        if feats:
            cargo_args.extend(["--features", ",".join(feats)])
        for t in targets:
            cargo_args.extend(["--test", t])
        build_s, bins = build_test_binaries(cargo_args, manifest_to_pkg, profile="stress")
        total_build_s += build_s
        for b in bins:
            by_key[(b["pkg"], b["target"], feats)] = b
    print(f"  compile due stress targets ({len(groups)} binaries, profile=stress): {total_build_s:.2f}s")

    for (pkg, target, feats), items in sorted(groups.items()):
        names = ", ".join(i["name"] for i in items)
        feat_tag = f" [features={','.join(feats)}]" if feats else ""
        print(f"  [run ] {pkg}/{target}{feat_tag}: {names} ({items[0]['reason']})")

    parallel_groups = {
        k: v for k, v in groups.items() if not any(i.get("exclusive") for i in v)
    }
    exclusive_groups = {
        k: v for k, v in groups.items() if any(i.get("exclusive") for i in v)
    }

    results = []
    if parallel_groups:
        workers = max(1, min(len(parallel_groups), os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {}
            for key, items in parallel_groups.items():
                entry = by_key.get(key)
                if entry is None:
                    print(f"  [FAIL] missing compiled stress binary for {key}", file=sys.stderr)
                    return 1
                test_names = [i["name"] for i in items]
                fut = pool.submit(run_one_binary, entry, ["--exact", *test_names], args.timeout)
                futs[fut] = (key, items)
            for fut in as_completed(futs):
                key, items = futs[fut]
                results.append((key, items, fut.result()))

    # Run `exclusive = true` timing/multi-core scaling benchmarks uncontended so OS CPU
    # contention from sibling stress targets cannot distort scaling ratios.
    for key, items in sorted(exclusive_groups.items()):
        entry = by_key.get(key)
        if entry is None:
            print(f"  [FAIL] missing compiled stress binary for {key}", file=sys.stderr)
            return 1
        test_names = [i["name"] for i in items]
        results.append((key, items, run_one_binary(entry, ["--exact", *test_names], args.timeout)))

    failed = 0
    for (pkg, target, feats), items, r in sorted(results, key=lambda x: -x[2]["dur"]):
        feat_tag = f" [{','.join(feats)}]" if feats else ""
        label = f"{pkg}/{target}{feat_tag}"
        matches = RESULT_RE.findall(r["stdout"])
        passed_n = sum(int(m[1]) for m in matches)
        failed_n = sum(int(m[2]) for m in matches)
        ignored_n = sum(int(m[3]) for m in matches)
        expected_n = len(items)
        # `R1V-S5-05`: fail closed if a renamed/missing/ignored `--exact` stress test exits 0
        # with `0 passed` instead of falsely recording a passing stress run!
        exact_ok = (
            r["ok"]
            and len(matches) > 0
            and failed_n == 0
            and ignored_n == 0
            and passed_n == expected_n
        )
        if exact_ok:
            summary = summarize_result(r["stdout"])
            print(f"  [pass] {label:<40} {r['dur']:5.2f}s  ({summary})")
            for item in items:
                subprocess.check_call(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "metrics.py"),
                        "stress-record",
                        "--name",
                        item["name"],
                        "--cone-hash",
                        item["cone_hash"],
                        "--duration-s",
                        f"{r['dur']:.4f}",
                    ],
                    cwd=ROOT,
                )
        else:
            failed += 1
            if r["timed_out"]:
                reason = "TIMEOUT"
            elif not r["ok"]:
                reason = f"exit {r['rc']}"
            else:
                reason = (
                    f"expected {expected_n} passed (0 failed, 0 ignored), "
                    f"got {passed_n} passed / {failed_n} failed / {ignored_n} ignored"
                )
            print(f"  [FAIL] {label:<40} {r['dur']:5.2f}s  ({reason})")
            if r["stdout"].strip():
                print(r["stdout"].rstrip())
            if r["stderr"].strip():
                print(r["stderr"].rstrip(), file=sys.stderr)

    return 1 if failed else 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("fast")
    pf.add_argument("--timeout", type=float, default=30.0)
    pf.set_defaults(func=cmd_fast)

    ps = sub.add_parser("stress")
    ps.add_argument("--all", action="store_true")
    ps.add_argument("--timeout", type=float, default=45.0)
    ps.set_defaults(func=cmd_stress)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
