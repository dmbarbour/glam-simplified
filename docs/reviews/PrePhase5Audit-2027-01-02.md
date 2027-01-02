# Pre-Phase-5 Post-Overhaul Audit Plan (Paired V+H Convergence)

- **Date:** 2027-01-02
- **Status:** Active — Round 1 Vertical (`R1-V`) **CLOSED** (`39/39` C/H/M + `5/5` L fixed across Waves `R1V-1..6`); Round 1 Horizontal (`R1-H`) starting (quota: up to **3 paired rounds** = 6 alternating passes)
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
| **R1** | `R1-V` (S1–S5) | `45f285d` | 2 | 12 | 25 | 5 | **39** (+ 5 L) | **39/39** (+ 5/5 L) | Wave `R1V-6` merge | 6 waves (`R1V-1..6`); `246/246` fast (`17.1s`), `28/28` stress, `9/9` guardrails, Lean `23/23` jobs + `24/24` exports checked live by Lean 4.37.1 |
| **R1** | `R1-H` (HA–HC) | post-`R1V-6` | — | — | — | — | *(in progress)* | — | — | Cross-cutting horizontal pass on post-`R1-V` `main` |

---

## 4. Findings & Adjudication Ledger

### Pass `R1-V` (Vertical S1–S5 — Base `45f285d` — **39/39 C/H/M + 5/5 L Fixed**)

- **Wave `R1V-1` (`glam-kernel` + `formal/lean/`, commit `a60f5c7`, merged `8b998a1`):**
  - `R1V-S1-01` (High): Separated `sort.is_prop()` vs non-`Prop` erased types in `forbid_prop_runtime_capture`, forbidding non-erased linear/unique capture inside erased `Type u` / `... -> Type u` terms while preserving second-class calls.
  - `R1V-S1-02` (High): Live-AST `SortRecorderGuard` ensuring `KernelSortTable` never records stack/freed temporary pointers.
  - `R1V-S1-03` (Medium): Fail-closed `classify_and_record_node` in `glam-kernel`.
  - `R1V-S1-04` (Medium): Polymorphic `UsageVec::absurd` for 0-arm uninhabited `Match` + Lean `IndexedInductive.lean` soundness update.
  - `R1V-S1-05` (Medium, Lean half): Fixed `AutoPar.lean` signed `hi <= 0` bound and `RespectsWholeTrie` precondition (Lean `23/23` jobs, `45` `#print axioms`, `0` warnings / `0 sorryAx`).
- **Wave `R1V-2` (`glam-obj::ir` + `glam-obj::resolve`, commit `8f905e0`, merged `29a0fea`):**
  - `R1V-S2-01` (High): Dedicated non-unfolding `residualize_expr`/`residualize_val`/`residualize_closure` in `ir.rs`.
  - `R1V-S2-02` (High): Proper `rest_args` shifting in `spec_apply`.
  - `R1V-S2-03` / `R1V-S2-11` (High / Medium): `O(1)` `SpecVal::contains_move()`, `Arc<[SpecVal]>` closure envs, `MAX_SPECIALIZE_ARENA_GROWTH = 65_536`, `count_ir_var_uses <= 1` for non-const `KnownCtor`/`KnownPair`, iterative `Let` spine peeling + `#[inline(never)]` frame isolation.
  - `R1V-S2-10` (High): Fixed `lower_split_state::build_reassemble` `Var(extra_l)` index for structural `Right` with nominal `Left`.
  - `R1V-S2-12` (Medium): Metered `rty_cost * 2` and non-nominal `RecordTy` copies in `lower_focus_field`/`lower_zoom_struct`/`lower_split_state`.
  - `R1V-S2-13` (Medium): Aligned untyped `Term::Match` inductive inference with `Term::Ctor` `Usage::Zero` stripping.
- **Wave `R1V-3` (`glam-obj::autopar`, commit `8469f63`, merged `79a201b`):**
  - `R1V-S2-04` (Critical): `mark_cross_path_reads` before `extract_trie_from_state_out` preventing read-after-write aliasing across parallel paths.
  - `R1V-S2-05` (High): Conservative body scanning for `Lam`/`Rec`/`Lazy` captures in `autopar.rs`.
  - `R1V-S2-06` (High): Per-level `lvl_owns: Vec<IrOwn>` + `count_var0_uses` deriving exact `state_in_linear`/`branch_state_own`/`wave_state_own`.
  - `R1V-S2-07` + `R1V-S1-05` Rust half (High / Medium): Split `AbsIdx::ExactDiff` vs `LoopCounterDiff`, `IntKind::U64`-strict wrapping/exact folding, and signed `IndexAccess::is_disjoint` `hi <= 0` fix.
  - `R1V-S2-08` (Medium): Iterative Tarjan reverse-topo SCC Gauss-Seidel fixed-point with sound `⊤` widening.
  - `R1V-S2-09` (High): `slot_cone_has_abstract` + kernel-checking all 4 `ConfluentAccum` `law_*` slots.
  - `R1V-S2-14` (Medium): Bottom-up `O(N)` `free_vars_cache` + iterative `Let` peeling + `MAX_CHAIN_WINDOW = 128` + Kahn wave scheduler.
- **Wave `R1V-4` (`glam-eval`, commit `93aad34`, merged `0a1e7c0`):**
  - `R1V-S3-01` (Critical): Full `PrimOp::encode`, `Match` `field_owns.len()`, and `ParState` `join`/`input_proj`/`free_outer_vars` in Merkle-DAG `hash_ir_subgraph`.
  - `R1V-S3-02` / `R1V-S3-07` (High / Medium): `CompiledIr::{static_hashes, lazy_hashes, local_cache}` + deduped `ir_free_vars`.
  - `R1V-S3-03` (High): `MAX_FLAT_LAYOUT_AST_NODES = 256` + `Arc<FlatLayout>` in `FlatLayout::FixedArray`.
  - `R1V-S3-04` (Medium): Iterative post-order `CompiledIr::materialize_static` & `static_hash` with bounds & cycle detection.
  - `R1V-S3-05` (Medium): Metered `Value::Erased` invoke, `parallel_{map,reduce,scan}` pre-checks, 0-stride `cow_clone_step_cost`, `Flat->Generic` promotion, and `ArrayDisjointMerge`.
  - `R1V-S3-06` (Medium): Chunked `eval_par_state` spawning `<= guard.reserved` threads.
  - `R1V-S3-08` (Medium): `StitchCtor`/`project_all_branches` tag/arity validation & `own != IrOwn::Erased` in `Match`.
  - `R1V-S3-09` (Medium): `stride == 0` rejection + `usize::MAX` saturation in disjoint array slices.
- **Wave `R1V-5` (`glam-verify` + `stdlib/*.glam`, commit `5d80d11`, merged `56259f1`):**
  - `R1V-S4-01` (Medium): Added `is_prop_type_inferred` / `is_prop_sigma_inferred` so stack-cloned `cur` and `whnf` temporaries never query pointer-keyed `KernelSortTable`.
  - `R1V-S4-02` (High): Unified dependent/indexed-omitted `Term::Match` Lean 4 emitter: non-dependent `@Eq` witness filtering for multi-index GADTs, `param_args` instantiation + `whnf` + recursive `check_indices_disjoint` (`TopNoMatch`/`TopDecide`/`NestedCases`/`NestedInject`) with fail-closed fallback, 0-arm `Fin 0` and `motive_arity == 0` partial GADT discharges, and `motive_arity > 0` `Comp`/`Borrow`->`Prop` rewrite + mixed-arm rejection. Verified `24/24` dumped Lean exports live with host Lean 4.37.1!
  - `R1V-S4-03` (Medium): Skip mutual `:data` SCCs mixing `:prop` and `Type` inductives; never insert `:prop` inductives into `scc_promoted`.
  - `R1V-S4-04` (Low): Removed unused `loom` feature from `glam-verify/Cargo.toml` and `glam-verify/src/sync.rs`.
  - `R1V-S4-05` (Medium): Fixed `stdlib/isa_rv64i.glam::mark_nonzero_and_define_guard` so fallthrough-only `Ne(s0, 0)` is popped from `$path` and `t0` is havoced at join (RTG non-vacuity verified on `s0 == 0`).
  - `R1V-S4-06` (Medium): Added `lit_u64_fits_imm12` (`< 2048`) VC and honest unverified `IfE` handling (`straight_line_only_if_unverified` + B/J-type bounds + `t0` havoc) in `stdlib/gadt_compiler_stress.glam`.
  - `R1V-S4-07` (Medium): Bounded `abi.stack_align` (`<= 64` x86-64, `<= 1024` RV64I) and added `< 128` signed `imm8` VCs in `stdlib/isa_x86_64.glam`.
  - `R1V-S4-08` (Low): Added `run_law_mutations_with_parallelism` and fixed `phase_c2_mutant_cancel_panic_and_barrier_handshake` to be 1-vCPU deterministic.
- **Wave `R1V-6` (`glam-db`, `glam-cli`, `scripts/`, `guardrails.toml`):**
  - `R1V-S5-01` (Medium): Full-parent bounded BFS in `collect_draft_chain` so multi-parent merge side-branches are validated and all reachable witnesses are enforced on fast-forward.
  - `R1V-S5-02` (Medium): Memoized `get_commit` by `commit_h` AND `resolve_spec`/`build_discovery_records_budgeted` by `root_spec` with shared cumulative eval-call budget & unique-spec cap during bulk import.
  - `R1V-S5-03` (Medium): `glam query autopar` now runs full cached QTT `check_spec` before AutoPar analysis.
  - `R1V-S5-04` (Medium): Added `"--threshold"` to `shell_target_spec` value flags and rejected `--threshold` on non-`autopar` queries.
  - `R1V-S5-05` (Medium): `scripts/run_tests.py` `cmd_stress` fails closed unless `passed == len(items)` with `0` failed and `0` ignored; registered `shuttle_replay_harness_smoke` in `guardrails.toml`.
  - `R1V-S5-06` (Medium): `scripts/metrics.py::compute_cone_hash` fails loudly on missing paths and includes sorted `features` + `Cargo.lock`; expanded all `shuttle`/`loom` cones in `guardrails.toml` to full transitive crate deps.
  - `R1V-S5-07` (Low): Cleaned up `.tmp.*` on `fs::write` error in `put_artifact_blob` and eliminated `exists()`/`read()` TOCTOU in `get_artifact_blob`.
  - `R1V-S5-08` (Low): Added atomic `cas_put_envelopes_and_swap_ref` (`BEGIN IMMEDIATE`) so mismatched OCC swaps leave zero orphan CAS envelopes.
  - `R1V-S5-09` (Low): Enforced `MAX_PULL_ENVELOPES` before enqueuing high-fanout `refs` in `pull_cas_wavefront_checked`.
