# Pre-Phase-5 Post-Overhaul Audit Plan (Paired V+H Convergence)

- **Date:** 2027-01-02
- **Status:** Active — Round 1 Vertical (`R1-V`) in progress (quota: up to **3 paired rounds** = 6 alternating passes)
- **Baseline Commit:** `45f285d` (`origin/main` synced; post-`ErasedIr`, GADT+Quotient, Linear-State-Lenses, `FlatSlab`/`BytesCodec`, `AutoPar`, and Deterministic Concurrency C1–C5; `237/237` fast [`14.884s`], `27/27` stress incl. `shuttle`/`loom`, `9/9` guardrails, `kernel_loc = 6,013 <= 6,030`, Lean 4.37.1 `23/23` Lake jobs / `42` `#print axioms` theorems / `0 sorryAx`)
- **Predecessor:** [`PrePhase5Audit-2026-12-30.md`](PrePhase5Audit-2026-12-30.md) *(Archived — R1–R20 `569/569` C/H/M closed at `5f5955f`)*

---

## 1. Paired-Round Protocol & Convergence Criterion

Each **Round `Rk`** consists of two strictly separated passes to prevent fix interference while ensuring both local crate invariants and cross-cutting architectural boundaries converge simultaneously:

1. **Pass `Rk-V` (Vertical — 5 parallel crate-boundary slices):**
   - **`S1` (`glam-kernel`, `glam-hash`, `formal/lean/`):** QTT soundness, GADTs/`allows_large_elim`/`indices_disjoint`/`RecGuard`, `Prop` Quotients/`FunExt`, `KernelSortTable` observer hook, `ParPairLin`, BLAKE3/wire envelopes, and Lean 4 theorem fidelity.
   - **`S2` (`glam-obj`):** `ErasedIr` lowering & `specialize_ir` partial evaluation (`ir.rs`), `autopar.rs` (`FieldTrie`, `ConfluentAccum`, §2.6 `IndexAccess`/`IndexSet`, `ParState` DAG rewriter), linear state lenses (`:focus`/`:zoom`/`:split-state`/`:state`), C3/7-form lattice, `EdgeMap`, `InterfaceHash`/`ImplHash`, and S-expr/wire roundtrip.
   - **`S3` (`glam-eval`):** `ErasedIr` trampoline TCO evaluator, `ParState` placeholder projection & stitching (`ConfluentFold`, `ArrayDisjointMerge`), `FlatSlab` + `BytesCodec` (`value.rs`), `sync.rs`/`OnceLock`, `ArenaTracker`, `LazyArtifact`/`BlobRope`/`Dir`, metering, and `1T == NT` determinism.
   - **`S4` (`glam-verify`, `glam-solver`, `stdlib/*.glam`):** `lean_export.rs` (`KernelSortTable`/GADT/`Quot`), `QF_ABV` bit-blaster & LRAT checker, `vc`/`vc_value`/`hoare`/`mutate`/`search`, CaDiCaL & `z3`/`cvc5` differential oracle, and `stdlib/*.glam` proof/mutant honesty.
   - **`S5` (`glam-db`, `glam-cli`, `scripts/`):** SQLite WAL 3-tier OCC (`land_draft`), CAS blobs & bundle verification, CLI flags/errors/`glam query autopar`, HTTP server `ConnGuard`/sanitization, and `guardrails.toml` / `run_tests.py`.
   - *Action:* Independently verify every finding, filter false positives, fix all confirmed `C/H/M` (+ low-risk Lows opportunistically) with RTG tests, verify `./scripts/check.sh` (and `lake build` if Lean touched), and commit/merge to local `main` **before** launching `Rk-H`.
2. **Pass `Rk-H` (Horizontal — 3 parallel cross-cutting slices):**
   - **`HA` (AST, Wire & Representation Boundaries):** Cross-crate enum/tag sync, wire-codec roundtrips, `ObjTerm`→`Term`→`ErasedIr`→`FlatSlab`→`Lean` fidelity, sentinel smuggling, phase-separation leaks.
   - **`HB` (Invariant Duplication, TCB & Concurrency Contracts):** Duplicated invariants across crates, `KernelSortTable` vs. `check.rs` vs. `ir.rs` vs. `lean_export.rs` drift, `autopar.rs` vs. `eval.rs` vs. `AutoPar.lean` drift, and lock/atomic/memory-ordering contracts.
   - **`HC` (End-to-End Threat, Cost & Cache-Poisoning Flows):** Unmetered/superlinear DoS paths (`O(N^2)`/`O(2^N)`), stack overflows, cache-key under-invalidation (`InterfaceHash`/`ImplHash`/`GoalHash`/cone hashes), and witness/bundle trust boundaries.
   - *Action:* Verify, fix with RTG tests, verify gate, and commit/merge before advancing to `R(k+1)-V`.

- **Convergence Criterion:** A paired round `Rk` converges iff **BOTH `Rk-V` AND `Rk-H` record `0 Critical / 0 High / 0 Medium`** confirmed findings.
- **Session Quota:** **3 paired rounds (`R1`, `R2`, `R3` = 6 passes)**. Stop immediately upon convergence, or pause after `R3-H` for user review & discussion.
- **Root-Cause Clustering Rule:** Any single mechanism generating `>= 3` confirmed findings triggers a structural fix rather than layered guards.
- **Hard Guardrails:** `#![forbid(unsafe_code)]`, `0` default third-party deps in the 5 core crates, `kernel_loc <= 6,030` (prefer trimming), warm `fast_gate_s <= 15.0 s` (`<= 30.0 s` max), `9/9` guardrails green.

---

## 2. Migrated Deferred Low-Priority Backlog (6 Open from Prior Audit)

Of the 8 Lows kept deferred at the end of `PrePhase5Audit-2026-12-30.md`, **2 were superseded/deleted by `ErasedIr`** (`R12-S3-L3` `project_arg_for_param_ty`, `R12-S3-L4` `rewrite_global_key`). The remaining **6** are tracked here and will be revisited opportunistically during `R1`–`R3`:

| ID | Crate | Location | Summary | Status / Trigger |
|---|---|---|---|---|
| **R3-S3-L5** | `glam-eval` | `crates/glam-eval/src/artifact.rs` (`Dir::content_hash`) | Infallible `Dir::content_hash()` fallback on errored `Dir`s hashes entry names + error message only (`try_content_hash()` is unaffected). | Open (Low; `try_content_hash()` is canonical) |
| **R5-S1-L3** | `glam-hash` | `crates/glam-hash/src/envelope.rs` (`CasEnvelope::rehash`) | Does not verify remapped `refs` match `new_alg` / `digest_len()`. | Open (Low; revisit when adding 2nd hash alg — easy defensive check) |
| **R5-S3-L2** | `glam-eval` | `crates/glam-eval/src/artifact.rs` (`BlobRope::concat`) | `checked_add(...).expect(...)` panics on `usize::MAX` byte-length overflow (unreachable from glam terms; primary `StrVal`/`BytesVal` metering already fixed). | Open (Low; unreachable from glam) |
| **R6-S1-L2** | `glam-hash` | `crates/glam-hash/src/envelope.rs` (`ContentHash`) | `encode_wire`/`content_hash` assert `bytes.len() == alg.digest_len()` on `pub` struct fields (unreachable from wire/hex/storage decoders). | Open (Low; Rust-API encapsulation) |
| **R6-S3-L5** | `glam-eval` | `crates/glam-eval/src/value.rs` (`ArrayBuf::set_in_place`) | Generic-tier cached `sym_nodes` diagnostic doesn't account for cross-element `Arc` sharing (`FlatSlab` tier has exact `0` symbolic nodes). | Open (Low; diagnostic-only on `ArrayBuf::Generic`) |
| **R6-S4-L1** | `glam-solver` | `crates/glam-solver/src/cadical.rs` (`trim_rup_lrat`) | `has_rat` misses positive-hint-only zero-negative-hint RAT steps (fail-closed completeness nit; `verify_lrat` always checks). | Open (Low; strictly fail-closed) |

---

## 3. Round-by-Round Convergence Trajectory

| Round | Pass | Base Commit | C | H | M | L | Confirmed Actionable (C/H/M) | Fixed | Post-Fix Commit | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| **R1** | `R1-V` (S1–S5) | `45f285d` | — | — | — | — | *(in progress)* | — | — | First vertical sweep post-`ErasedIr`/GADT/`FlatSlab`/`AutoPar`/C1–C5 |

---

## 4. Findings & Adjudication Ledger

*(Populated pass-by-pass during R1–R3.)*
