#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Fast, bounded workspace gate that records timings & TCB LOC into results/metrics.sqlite.
t0=$(python3 -c 'import time; print(time.monotonic())')

echo "==> cargo fmt --check"
cargo fmt --all -- --check

echo "==> cargo clippy"
cargo clippy --workspace --all-targets -- -D warnings

echo "==> cargo test (per-crate timing)"
for crate in glam-hash glam-kernel glam-obj glam-eval glam-verify glam-db glam-cli; do
    ct0=$(python3 -c 'import time; print(time.monotonic())')
    timeout 30 cargo test -p "$crate" -- --nocapture >/dev/null
    ct1=$(python3 -c 'import time; print(time.monotonic())')
    cdur=$(python3 -c "print(f'{$ct1 - $ct0:.4f}')")
    echo "  $crate: ${cdur}s"
    python3 scripts/metrics.py record --metric crate_test_s --scope "$crate" --value "$cdur" --unit s
done

echo "==> measure glam-kernel TCB LOC"
kernel_loc=$(python3 -c '
import pathlib
total = 0
for p in sorted(pathlib.Path("crates/glam-kernel/src").rglob("*.rs")):
    in_tests = False
    for line in p.read_text().splitlines():
        s = line.strip()
        if s.startswith("#[cfg(test)]"):
            in_tests = True
        if in_tests:
            continue
        if not s or s.startswith("//"):
            continue
        total += 1
print(total)
')
echo "  glam-kernel non-test LOC: $kernel_loc"
python3 scripts/metrics.py record --metric kernel_loc --scope glam-kernel --value "$kernel_loc" --unit loc

t1=$(python3 -c 'import time; print(time.monotonic())')
total_s=$(python3 -c "print(f'{$t1 - $t0:.4f}')")
echo "==> total fast gate: ${total_s}s"
python3 scripts/metrics.py record --metric fast_gate_s --scope workspace --value "$total_s" --unit s

echo "==> check guardrails"
python3 scripts/metrics.py check-guardrails
