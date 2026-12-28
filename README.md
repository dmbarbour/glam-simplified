# `glam` — General Language Assembly

`glam` is a purely functional, staged, general-purpose assembly language and AI-native content-addressed code database. It pairs open-fixpoint multiple inheritance, Quantitative Type Theory (`0`/`1`/`ω`), dual-level formal verification (generator types + proof-carrying binary Hoare/SMT certificates), parallel algebraic emission, and a multi-agent transactional code store.

> **Status:** Early bootstrap & validated vertical slice. Core crates (`glam-hash`, `glam-kernel`, `glam-obj`, `glam-eval`, `glam-verify`, `glam-db`, `glam-cli`) are implemented in `#![forbid(unsafe_code)]` Rust with strict build, latency, and TCB guardrails.

---

## Core Ideas

- **Absolute Control & Zero Abstraction Floor:** Everything high-level is erased at assembly time into deterministic static artifacts (lazy Merkle `BlobRope` / `Dir` trees). Deep overrides—including types, ABI parameters, and proofs—are first-class.
- **Open-Fixpoint OOP Modules (`glam-obj`):** C3 multiple inheritance, deterministic structured `SlotPath`s (zero random UUIDs), `PathMap` (`mount`/`remap`), late-bound `inherit self.*`, a 6-form conflict lattice (`abstract` / `default` / `introduce` / `override` / `extend(SpecDelta)` / `replace`) with cooperative `@base` chaining, and `InterfaceHash`/`ImplHash` incremental caching.
- **Tiny QTT Core (`glam-kernel`):** ~1,150 LOC zero-dependency dependent type checker enforcing `0` (erased proofs/types), `1` (linear cursors/label-defs/obligations), and `ω` (unrestricted values) with strict proof irrelevance (`Prop`).
- **Parallel Algebraic Emission & Dual-Level Verification (`glam-eval`, `glam-verify`):** Deterministically parallel RV64I/RVC direct-style emission + Knaster-Tarski branch relaxation, symbolic BV64 Hoare splicing, SMT-LIB2 export, sidecar proof-carrying `Dir` packaging, and built-in timeout-guarded law mutation testing.
- **AI-Native Code Database & Multi-Agent OCC (`glam-db`, `glam-cli`):**
  - Crypto-agile `CasEnvelope`s (`HashAlg::Blake3_256` + `RefIdx(u32)` indirection for zero-parse hash migration, GC, and BFS syncing).
  - Two-tier SQLite WAL storage (`$GLAM_HOME/durable.sqlite` + `$GLAM_HOME/cache.sqlite` + lock-free `blobs/`) supporting concurrent multi-process CLI/agent writers and live `glam serve` readers.
  - Three-tier Optimistic Concurrency Control (`glam land`: Fast-Forward CAS -> Tier 1 Disjoint Commutation -> Tier 2 Semantic Read-Set Re-Verify -> Tier 3 Structured Conflict).
  - Streaming `glam-bundle-v1` export/import (eager proof verification by default) and versioned HTTP API (`/v1/projects`, `/v1/refs/<proj>/<ref>` with `ETag`/`304`, immutable `/v1/cas/<alg>/<hex>`).

---

## Workspace Crates

| Crate | Role | Third-Party Deps |
|---|---|---|
| `glam-hash` | Pure-Rust BLAKE3-256, domain-separated typed hashes, crypto-agile `CasEnvelope`, wire codec | None |
| `glam-kernel` | Tiny QTT (`0`/`1`/`ω`) checker & strict `Prop` irrelevance TCB (`<= 2,500` LOC cap) | None |
| `glam-obj` | Open-object specs, C3 MRO, 6-form conflict lattice, cooperative `@base`, incremental cache | None |
| `glam-eval` | `Monoid`/`JoinSemilattice` algebraic concurrency, lazy `BlobRope`/`Dir`, RV64I/RVC relaxation | None |
| `glam-verify` | BV64 symbolic Hoare VCs, cone-of-influence pruning, SMT-LIB2 export, sidecar PCC, law mutation | None |
| `glam-db` | SQLite WAL store, `CommitNode` DAG, 3-tier OCC, discovery index, `glam-bundle-v1` | `rusqlite` (`bundled`) |
| `glam-cli` | Thin `glam` binary: CLI verbs, `:<macro>` user profiles, `glam shell`, stdlib `glam serve`/`pull` | Workspace only |

---

## Quick Start

```bash
# Run full fast gate (fmt, clippy -D warnings, all 7 crates' tests, TCB LOC, guardrails)
./scripts/check.sh

# Build stripped release CLI binary (`target/release/glam`, ~3.7 MiB)
cargo build --release -p glam-cli

# Seed the RV64I Scenario A+B demo store and explore
export GLAM_HOME=/tmp/glam-demo
./target/release/glam seed-demo
./target/release/glam view
./target/release/glam :smoke                 # user/head macro (check + verify + mutate)
./target/release/glam diff head align-32     # semantic diff
./target/release/glam cache stats            # storage & cache spend breakdown
./target/release/glam extract head -o /tmp/glam-out
./target/release/glam serve --bind 127.0.0.1:7420
```

Global selection flags & environment variables:
- `--home <PATH>` / `$GLAM_HOME` (default `~/.glam`)
- `-p, --project <NAME>` / `$GLAM_PROJECT` (default `main`)
- `-u, --user <NAME>` / `$GLAM_USER` (default `user`, disabled via `--pure` / `--no-user`)

---

## Design Documentation

- [`docs/DesignPrinciples.md`](docs/DesignPrinciples.md) — Guiding principles, absolute control, lazy artifacts, 3-tier PCC
- [`docs/ObjectModel.md`](docs/ObjectModel.md) — Open specs, greedy `PathMap` / split `EdgeMap`, 6-form lattice, two-part hashes
- [`docs/FoundationAndEffects.md`](docs/FoundationAndEffects.md) — QTT kernel, algebraic concurrency, Hoare splicing, law mutation
- [`docs/DataAndAcceleration.md`](docs/DataAndAcceleration.md) — Second-class functions, `IsFlat` + `data`, operational refinements, NaN-free floats, coalgebras
- [`docs/AuthoringAndSpecs.md`](docs/AuthoringAndSpecs.md) — Canonical S-expr authoring IR, automatic `Interface` footprints, `META` sandbox
- [`docs/CodeDatabase.md`](docs/CodeDatabase.md) — Crypto-agile `CasEnvelope`, `$GLAM_HOME`, multi-agent OCC, `/v1/...` HTTP API
- [`docs/BootstrapAndGuardrails.md`](docs/BootstrapAndGuardrails.md) — Acyclic crate DAG, `guardrails.toml`, SQLite telemetry
- [`docs/Roadmap.md`](docs/Roadmap.md) — Phased implementation plan & design sessions

---

## License

Licensed under the [MIT License](LICENSE).
