# `glam` — General Language Assembly

`glam` is a purely functional, staged, general-purpose assembly language and AI-native content-addressed code database. It pairs open-fixpoint multiple inheritance, Quantitative Type Theory (`0`/`1`/`ω`), dual-level formal verification (generator types + proof-carrying binary Hoare/SMT certificates), parallel algebraic emission, and a multi-agent transactional code store.

> **Status:** Phases 0–4 complete; Phase 4.5 (unified prefix-object model, open `:data`/`:struct` inheritance, QTT-sigil syntax, cone-gated fast checks, and Units-of-Measure stressor) underway. Core crates (`glam-hash`, `glam-kernel`, `glam-obj`, `glam-eval`, `glam-verify`, `glam-solver`, `glam-db`, `glam-cli`) plus pure-`glam` `stdlib/` (`logic.glam`, `elf64.glam`, `isa_x86_64.glam`, `isa_rv64i.glam`, `tlv_proto.glam`, `rv64_codecs.glam`, `loops_rv64i.glam`, `units_stress.glam`) assemble, LRAT-certify (`QF_ABV`), law-mutate, bundle/re-verify offline, superoptimize (`ArgMin`), extract, and execute real Linux `x86-64` and `RV64I` ELF64 binaries under `#![forbid(unsafe_code)]` Rust with strict build, latency, and TCB guardrails.

---

## Core Ideas

- **Absolute Control & Zero Abstraction Floor:** Everything high-level is erased at assembly time into deterministic static artifacts (lazy Merkle `BlobRope` / `Dir` trees). Deep overrides—including types, ABI parameters, and proofs—are first-class.
- **Open-Fixpoint OOP Modules (`glam-obj`):** Unified prefix-object hierarchy + open extensible `:data`/`:struct` schemas (with type inheritance & polymorphic `:with`), C3 multiple inheritance, deterministic structured `SlotPath`s (zero random UUIDs), greedy `PathMap` / split `EdgeMap`, late-bound `LateBound` parents with strict relative lexical `depth` (`^`), a **7-form conflict lattice** (`abstract` / `default` / `introduce` / `override` / `extend(SpecDelta)` / `replace` / `remove`+`remove-tree`) with cooperative `prior` (`_foo`) chaining, and `InterfaceHash`/`ImplHash` incremental caching.
- **Tiny QTT Core (`glam-kernel`):** 2,308 LOC (`<= 2,500` cap) zero-dependency dependent type checker enforcing `0` (erased proofs/types), `1` (linear cursors/arrays/label-defs), and `ω` (unrestricted values), strict `Prop` irrelevance, second-class runtime functions, `IsFlat` unboxed types, fixed-width integers + `O(1)` `PrimOp` constant folding, `Bytes`, `Record`, `Array`, `Lazy`, strictly positive `data`, and structural `Rec`.
- **Erased Parallel Evaluator & Declarative Verification (`glam-eval`, `glam-verify`):** Zero-closure first-order `ObjectEvaluator` with `0`-erasure, Blelloch parallel `array_scan`/`array_reduce`/`array_tabulate`/`array_map`, linear `1` in-place `array_set`, lazy Merkle `BlobRope`/`Dir` artifacts, and declarative object-level `*.META.proof.*` / `*.META.tactic.*` / `*.META.mutant.*` BV64 Hoare verification & timeout-guarded law mutation.
- **AI-Native Authoring & Code Database (`glam-obj`, `glam-db`, `glam-cli`):**
  - Canonical context-free QTT-sigil S-expression transactions (`glam tx`) and lossless projection (`glam view --src`) with `:kw` builtins, `$x`/`!c`/`~p` binders, linear `(:seq (!c : Ty) ...)` sugar, automatic `Interface` footprints (`foo`/`^foo` `final`, `_foo`/`^_foo` `prior`, + `(:unfold ...)`), reserved `META` sandbox, and `--json` machine diagnostics.
  - Crypto-agile `CasEnvelope`s (`HashAlg::Blake3_256` + `RefIdx(u32)` indirection), two-tier SQLite WAL (`durable.sqlite` + `cache.sqlite` + `blobs/`), 3-tier multi-agent OCC (`glam land`), `glam-bundle-v1` (eager proof verification by default), and concurrent HTTP `/v1/...` + sandboxed HTML UI (`glam serve`).
- **Dual-ISA Pure-`glam` Standard Library (`stdlib/`):** Target-agnostic SMT-LIB2 (`QF_ABV`) Logic IR in [`stdlib/logic.glam`](stdlib/logic.glam), shared [`stdlib/elf64.glam`](stdlib/elf64.glam), and single-source linear `VerifiedCursor` targets [`stdlib/isa_x86_64.glam`](stdlib/isa_x86_64.glam) (native Linux x86-64 ELF64) and [`stdlib/isa_rv64i.glam`](stdlib/isa_rv64i.glam) (Linux RV64I ELF64 with typed branch labels & ghost frame obligations).

---

## Workspace Crates

| Crate | Role | Third-Party Deps |
|---|---|---|
| `glam-hash` | Pure-Rust BLAKE3-256, domain-separated typed hashes, crypto-agile `CasEnvelope`, wire codec | None |
| `glam-kernel` | Tiny QTT (`0`/`1`/`ω`) checker & strict `Prop` irrelevance TCB (`<= 2,500` LOC cap) | None |
| `glam-obj` | Unified prefix-object specs, open `:data`/`:struct`, C3 MRO, 7-form lattice, cooperative `prior` + `depth`, incremental cache | None |
| `glam-eval` | `Monoid`/`JoinSemilattice` algebraic concurrency, lazy `BlobRope`/`Dir`, RV64I/RVC relaxation | None |
| `glam-verify` | `QF_ABV` Hoare VCs, zero-dep bit-blaster + linear-time LRAT checker, parallel `ArgMin` search, scoped law mutation | None |
| `glam-solver` | Isolated untrusted discovery: CaDiCaL 2.2.1 (in-memory LRAT tracing + RUP trimming) & optional `z3`/`cvc5` SMT adapter | `rustsat`, `rustsat-cadical` |
| `glam-db` | SQLite WAL store, `CommitNode` DAG, 3-tier OCC, discovery index, offline-LRAT `glam-bundle-v1` | `rusqlite` (`bundled`) |
| `glam-cli` | Thin `glam` binary: CLI verbs, `:<macro>` user profiles, `glam shell`, stdlib `glam serve`/`pull` | Workspace only |

---

## Quick Start

```bash
# Run full fast gate (fmt, clippy -D warnings, all 8 crates' tests + cone-gated stress tests, TCB LOC, guardrails)
./scripts/check.sh

# Build stripped release CLI binary (`target/release/glam`, ~5.9 MiB)
cargo build --release -p glam-cli

# Assemble, verify, mutate, extract, and run a pure-glam Linux x86-64 ELF64 binary
export GLAM_HOME=/tmp/glam-elf
./target/release/glam init
./target/release/glam project new logic
./target/release/glam tx stdlib/logic.glam --into logic/head
LOGIC_SPEC=$(./target/release/glam query spec-hash logic/head)
./target/release/glam project new elf64
./target/release/glam tx --into elf64/head -e "(:add-parent @$LOGIC_SPEC)"
./target/release/glam tx stdlib/elf64.glam --into elf64/head
ELF_SPEC=$(./target/release/glam query spec-hash elf64/head)
./target/release/glam project new hello_x86
./target/release/glam tx --into hello_x86/head -e "(:add-parent @$ELF_SPEC)"
./target/release/glam tx stdlib/isa_x86_64.glam --into hello_x86/head
./target/release/glam verify hello_x86/head --json
./target/release/glam mutate hello_x86/head --timeout-ms 1500 --json
./target/release/glam extract hello_x86/head -o /tmp/glam-out
chmod +x /tmp/glam-out/bin/hello_x86_64 && /tmp/glam-out/bin/hello_x86_64; echo "exit=$?"
```

Global selection flags & environment variables:
- `--home <PATH>` / `$GLAM_HOME` (default `~/.glam`)
- `-p, --project <NAME>` / `$GLAM_PROJECT` (default `main`)
- `-u, --user <NAME>` / `$GLAM_USER` (default `user`, disabled via `--pure` / `--no-user`)

---

## Design Documentation

- [`docs/DesignPrinciples.md`](docs/DesignPrinciples.md) — Guiding principles, absolute control, lazy artifacts, 3-tier PCC
- [`docs/ObjectModel.md`](docs/ObjectModel.md) — Unified prefix-objects, open `:data`/`:struct`, greedy `PathMap` / split `EdgeMap`, 7-form lattice, strict `depth`, traits & two-part hashes
- [`docs/FoundationAndEffects.md`](docs/FoundationAndEffects.md) — QTT kernel, algebraic concurrency, Hoare splicing, law mutation
- [`docs/DataAndAcceleration.md`](docs/DataAndAcceleration.md) — Second-class functions, `IsFlat` + `data`, operational refinements, NaN-free floats, coalgebras
- [`docs/AuthoringAndSpecs.md`](docs/AuthoringAndSpecs.md) — Canonical S-expr authoring IR, automatic `Interface` footprints, `META` sandbox
- [`docs/VerificationAndSearch.md`](docs/VerificationAndSearch.md) — 3-tier `QF_ABV` verification, zero-dep LRAT checking, `ArgMin` superoptimization & stress tests
- [`docs/CodeDatabase.md`](docs/CodeDatabase.md) — Crypto-agile `CasEnvelope`, `$GLAM_HOME`, multi-agent OCC, `/v1/...` HTTP API
- [`docs/BootstrapAndGuardrails.md`](docs/BootstrapAndGuardrails.md) — Acyclic crate DAG, `guardrails.toml`, SQLite telemetry
- [`docs/Roadmap.md`](docs/Roadmap.md) — Phased implementation plan & design sessions

---

## License

Licensed under the [MIT License](LICENSE).
