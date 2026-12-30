#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

FORCE_ALL_STRESS=0
for arg in "$@"; do
    case "$arg" in
        --all-stress) FORCE_ALL_STRESS=1 ;;
        *) echo "usage: $0 [--all-stress]" >&2; exit 2 ;;
    esac
done

# Auto-provide GCC system headers for bindgen (rustsat-cadical) if libclang lacks clang resource headers.
if [[ -z "${BINDGEN_EXTRA_CLANG_ARGS:-}" ]]; then
    if ! compgen -G "/usr/lib/clang/*/include/stdbool.h" >/dev/null 2>&1; then
        for d in /usr/lib/gcc/*/*/include; do
            if [[ -f "$d/stdbool.h" ]]; then
                export BINDGEN_EXTRA_CLANG_ARGS="-isystem $d"
            fi
        done
    fi
fi

# Fast, bounded workspace gate that records timings & TCB LOC into results/metrics.sqlite.
t0=$(python3 -c 'import time; print(time.monotonic())')

echo "==> cargo fmt --check"
cargo fmt --all -- --check

echo "==> cargo clippy"
cargo clippy --workspace --all-targets -- -D warnings

echo "==> cargo test (parallel fast workspace suite)"
ft0=$(python3 -c 'import time; print(time.monotonic())')
python3 scripts/run_tests.py fast
ft1=$(python3 -c 'import time; print(time.monotonic())')
fdur=$(python3 -c "print(f'{$ft1 - $ft0:.4f}')")
echo "  fast suite: ${fdur}s"
python3 scripts/metrics.py record --metric fast_tests_s --scope workspace --value "$fdur" --unit s

t1=$(python3 -c 'import time; print(time.monotonic())')
fast_gate_s=$(python3 -c "print(f'{$t1 - $t0:.4f}')")
echo "==> total fast gate (fmt + clippy + fast suite): ${fast_gate_s}s"
python3 scripts/metrics.py record --metric fast_gate_s --scope workspace --value "$fast_gate_s" --unit s

echo "==> cone-of-effect stress tests"
st0=$(python3 -c 'import time; print(time.monotonic())')
PLAN_FLAG=()
if [[ "$FORCE_ALL_STRESS" -eq 1 ]]; then
    PLAN_FLAG=(--all)
fi
python3 scripts/run_tests.py stress "${PLAN_FLAG[@]}"
st1=$(python3 -c 'import time; print(time.monotonic())')
sdur=$(python3 -c "print(f'{$st1 - $st0:.4f}')")
echo "  stress suite: ${sdur}s"
python3 scripts/metrics.py record --metric stress_tests_s --scope workspace --value "$sdur" --unit s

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

echo "==> check guardrails"
python3 scripts/metrics.py check-guardrails
