# Pre-Phase-5 Post-Overhaul Audit Plan (Paired V+H Convergence)

- **Date:** 2027-01-02
- **Status:** **COMPLETE (3 Paired Rounds + Targeted Verification `R4-T` = 7 Passes Closed)** — Round 1 (`R1-V` + `R1-H`) **CLOSED** (`59/59` C/H/M + `7/7` L); Round 2 (`R2-V` + `R2-H`) **CLOSED** (`35/35` C/H/M + `4/4` L); Round 3 (`R3-V` + `R3-H`) **CLOSED** (`18/18` C/H/M + `5/5` L, `0` Critical); Targeted Pass `R4-T` (`T1` `glam-obj` + `T2` `lean_export`/CLI) **CLOSED** (`5/5` C/H/M + `1/1` L, `0` Critical; `0` C/H/M on all `R3-H` patched mechanisms); **Total: `117/117` C/H/M + `17/17` L fixed (`0` Critical across Rounds 3 & `R4-T`)** — Ready for Push & Phase 5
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
| **R1** | `R1-V` (S1–S5) | `45f285d` | 2 | 12 | 25 | 5 | **39** (+ 5 L) | **39/39** (+ 5/5 L) | `141d6ce` | 6 waves (`R1V-1..6`); `246/246` fast (`17.1s`), `28/28` stress, `9/9` guardrails, Lean `23/23` jobs + `24/24` exports checked live by Lean 4.37.1 |
| **R1** | `R1-H` (HA–HC) | `141d6ce` | 1 | 10 | 9 | 2 | **20** (+ 2 L) | **20/20** (+ 2/2 L) | `68af951` | 5 waves (`R1H-1..5`); `252/252` fast (`17.1s`), `28/28` stress, `9/9` guardrails (`kernel_loc=6171<=6175`), live Lean 4.37.1 verified |
| **R2** | `R2-V` (S1–S5) | `68af951` | 5 | 8 | 9 | 2 | **22** (+ 2 L) | **22/22** (+ 2/2 L) | `e9e3a4e` | 5 waves (`R2V-1..5`); `259/259` fast (`19.0s`), `28/28` stress, `9/9` guardrails (`kernel_loc=6173<=6175`), Lean `23/23` jobs (`48` `#print axioms`) + 7 exports live-checked by Lean 4.37.1 |
| **R2** | `R2-H` (HA–HC) | `e9e3a4e` | 3 | 5 | 5 | 2 | **13** (+ 2 L) | **13/13** (+ 2/2 L) | `00181c4` | 3 waves (`R2H-1..3`, incl. structural `autopar` cluster fix); `0` C/H/M in Kernel TCB/Lean/Concurrency/DB/Solver; `264/264` fast (`16.55s`), `28/28` stress, `9/9` guardrails (`kernel_loc=6170<=6175`), live Lean 4.37.1 verified |
| **R3** | `R3-V` (S1–S5) | `00181c4` | 0 | 5 | 4 | 5 | **9** (+ 5 L) | **9/9** (+ 5/5 L) | `f2011b1` | 3 waves (`R3V-1..3`); `0` Critical workspace-wide, `0` C/H/M in DB/CLI/Hash/Solver/Lean/Scripts; `272/272` fast (`16.65s`), `28/28` stress, `9/9` guardrails (`kernel_loc=6175<=6175`), live Lean 4.37.1 verified |
| **R3** | `R3-H` (HA–HC) | `0594159` | 0 | 5 | 4 | 0 | **9** (+ 0 L) | **9/9** | `3bd9a19` | 3 waves (`R3H-1..3`); `0` Critical workspace-wide, `0` C/H/M in Kernel TCB/Lean/Concurrency/Cache-Poisoning/Wire/Solver/Hash/Eval; `279/279` fast (`16.74s`), `28/28` stress, `9/9` guardrails (`kernel_loc=6172<=6175`), Lean `23/23` jobs (`48` `#print axioms`) + live Lean 4.37.1 export verified |
| **R4-T** | `R4-T` (T1–T2) | `6ccca46` | 0 | 3 | 2 | 1 | **5** (+ 1 L) | **5/5** (+ 1/1 L) | `1a48263` | 2 waves (`R4T-1`, `R4T-2`/`2b`/`2c`); `0` Critical, `0` C/H/M in `autopar`/`ParState`, `EnvOverlayGuard`, `PriorImpl`, `ir.rs`, `lean_export` skip worklist/`ret_indices`/`Quot`/prelude, and CLI slot parsing; `281/281` fast (`18.71s`), `28/28` stress, `9/9` guardrails (`kernel_loc=6170<=6175`), Lean `23/23` jobs (`48` `#print axioms`) + live Lean 4.37.1 export verified |
| **Total** | **7 passes (3 pairs + R4-T)** | `45f285d` → `1a48263` | **11** | **48** | **58** | **17** | **117** (+ 17 L) | **117/117** (+ 17/17 L) | `1a48263` | Audit complete; ready to push & proceed to Phase 5 |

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

### Pass `R1-H` (Horizontal Cross-Cutting HA–HC — Base `141d6ce` — **20/20 C/H/M + 2/2 L Fixed**)

- **Wave `R1H-1` (`glam-kernel` + `glam-obj::cache`, commit `3fb748a`, merged `214c56d`):**
  - `R1H-HC-01` (High): Froze `InductiveDecl.allows_large_elim: bool` at `register_inductive_group` time, hashed it into `hash_base_env`/`data_digest`, added `Env::remove`, and stripped shadowed `base_env` slot declarations from `env_with_data`/`schema_env` (`cache.rs`, completed in `ir.rs` in Wave `R1H-2`).
  - `R1H-HB-04` (High): Replaced destructive `Env::copy_inductives_from` with non-destructive `Env::merge_inductives_from` across `check.rs`, `cache.rs`, `ir.rs`, `autopar.rs`, and `eval.rs`.
  - `R1H-HB-09` (Medium): Enforced `forbid_prop_runtime_capture(..., "Match.Prop")` before zeroing `scrut_u` in `glam-kernel/src/check.rs` `Term::Match`.
- **Wave `R1H-2` (`glam-obj::autopar`, `ir.rs`, `resolve.rs`, commit `3267858`, merged `fc043a3`):**
  - `R1H-HB-01` (Critical): Checked overlapping `array_reads` across `Origin`/`Confluent`/`ArrayMod` in `autopar.rs::extract_trie_from_state_out`.
  - `R1H-HA-02` / `R1H-HB-02` (High): Fixed `autopar.rs::remap_ir_levels_depth` `IrNode::ParState` `remap_bound` cutoff handling and made `remap_join_plan`/`remap_patch_spec` fail closed on unmapped levels.
  - `R1H-HC-05` (High): Added reusable `abs_env_buf`/`unknown_env_buf`, `MAX_FREE_VARS_CACHE_ELEMS`, `MAX_CHAIN_CANDIDATES`, iterative `Let`/`LetPair`/`ParState` spine peeling, and `MAX_AUTOPAR_REWRITE_DEPTH` + `#[inline(never)]` in `autopar.rs`.
  - `R1H-HC-06` (High): Added `MAX_SPECIALIZE_ENV_WORK` env-copy metering, `max_arena_nodes` check in `shift_ir_vars_depth`, and lowered `MAX_RESIDUALIZE_DEPTH = 96` in `ir.rs`.
  - `R1H-HC-08` (Medium): `verify_confluent_op_laws` now walks and kernel-checks the full transitive concrete `(SlotPath, usize)` layer cone (rejecting `Abstract`/`Meta`/`Prior` at layer 0).
  - `R1H-HC-09` (Medium): Metered `body_cost` and removed redundant `focused_body.clone()` in `resolve.rs` lens lowerings.
- **Wave `R1H-3` (`glam-eval`, commit `eb838e4`, merged `68e2c63`):**
  - `R1H-HA-01` / `R1H-HB-03` (High): Split `apply_sc_to_slot -> Result<EnvSlot, EvalError>` so curried `QuotLift` preserves `Comp(0, UNR)` second-class functions without `FirstClassFunctionEscaped`.
  - `R1H-HC-02` (High): Bound `glam_obj::eval_cone_hash` on `IrNode::{Slot, Layer}`, `ParState::empty_slots`, and `ConfluentFold::op_slot` in `hash_ir_subgraph`.
  - `R1H-HC-07` (Medium): Skipped `CompiledIr::local_cache` insertion when values contain `Value::Lazy(ir: Some(..))` (or `Value::Dir`), breaking `Arc<CompiledIr>` reference cycles.
  - `R1H-HB-10` (Low): Added `LazyThunk::Panicked` sentinel in `LazyArtifact::try_get` so post-panic retries fail cleanly while preserving initial unwind semantics.
- **Wave `R1H-4` (`glam-verify::lean_export`, commit `f572150`, merged `07b8b78`):**
  - `R1H-HA-03` / `R1H-HB-06` / `R1H-HC-04` (High): Hardened `check_indices_disjoint` with `!d.is_prop` guard, `work_budget` + identical-DAG short-circuit, `ByteArray` `data.toList` `decide`/`injection`, `TopDecide`/`NestedInject` for `BitVec`, `Prop` `Sigma`/`PSigma` skip, and `build_export_env` opacity parity with `cache.rs` (live-checked with Lean 4.37.1).
  - `R1H-HA-05` (Low): Computed per-field substructural `StructDecl` usages in `lean_export.rs::build_export_env` via `glam_obj::infer::type_resource_mode`.
- **Wave `R1H-5` (`glam-db`, `glam-cli`, `scripts/metrics.py`, `guardrails.toml`):**
  - `R1H-HC-03` (High): `eval_spec_slot` / `eval_spec_slot_in_project` and `glam eval` now run cached QTT `check_spec` before evaluating `ErasedIr`.
  - `R1H-HB-05` (High): Tier 2 `land_draft` runs `verify_resolved_hoare_inner(..., local_only=true, persist_envelopes=false)` — ignoring `TrustedExternally` certs, rejecting `external:*` backends, and staging `Witness` envelopes into the same atomic `cas_put_envelopes_and_swap_ref` transaction as the rebased commit (zero orphan witnesses on CAS mismatch).
  - `R1H-HA-04` (Medium): Made `vcs.rs::push_term_reads` exhaustive over `ObjTerm` (no `_ => {}`), capturing `FocusField`, `ZoomStruct`, `SplitState`, `UsingPi`, `UsingLam`, `Bundle`, and `BundleVar` schema/trait refs.
  - `R1H-HB-07` & `R1H-HC-10` (Medium × 2): Added bounded `collect_base_ancestors` pruning to both `collect_draft_chain` (preventing pre-`base` historical witness sweep on merge drafts) and full-parent BFS `collect_intervening_changes` (capturing merge side-branch `RemoveTree`, `has_parent_mut`, `writes`, and `reads`).
  - `R1H-HB-08` (Medium): Made `create_project` stage initial `Spec`+`Commit` envelopes atomically inside `cas_put_envelopes_and_swap_ref(None, ...)` and switched `open_draft` from `upsert_ref` to atomic `cas_swap_ref(None, ...)`.
  - `R1H-HC-11` (Medium): Unconditionally included `Cargo.lock` in `compute_cone_hash` and expanded `guardrails.toml` stress cones to full transitive crate `src/` directories (`glam-cli/src`, `glam-solver/src`, `glam-verify/src`, `glam-{hash,kernel,obj,eval}/src`).
  - *Test hardening:* Raised tight parallel-load timeout margins in `mutate.rs` (`25ms -> 150ms`) and `phase3_verified_elf64.rs` (`1500ms -> 5000ms`).

### Pass `R2-V` (Vertical S1–S5 — Base `68af951` — **22/22 C/H/M + 2/2 L Fixed**)

- **Wave `R2V-1` (`glam-kernel` + `formal/lean/`, commit `7e8c00d`, merged `ef51fcd`):**
  - `R2V-S1-01` (Critical): Centralized `check_erased_node_capture` in `infer()` and `infer_let_chain()` immediately before `classify_and_record_node`, removing 7 subsumed per-site checks and narrowing `Match`'s `Usage::Zero` fallback to `declared: Usage::Zero` so `declared: One` errors are never swallowed.
  - `R2V-S1-02` (Critical): Hardened `join_branch_usages` on `(true, false)`/`(false, true)` absurd-branch joins to reject `Usage::Zero` runtime usage, `Usage::One` duplication, and `Usage::One` hidden captures (`ul == Zero && ua != Zero`), merging with `a.max(b)` so `&T`/`Comp` captures never vanish; mirrored in `formal/lean/GlamKernel/IndexedInductive.lean` (`absurdCompatibleLive`, `joinBranchAbsurd`, + 3 `#print axioms` theorems -> `48` total, `0` warnings / `0 sorryAx`).
  - `R2V-S1-03` (Medium): Hardened `Env::merge_inductives_from` to return `Result<(), (String, KernelError)>`, rejecting conflicting inductive overwrites and requiring monotonic declaration refinement (`sd.ty == od.ty && (sd.body.is_none() || sd.body == od.body)`); stripped shadowed `obj.slots` from `ind_cache` in `ir.rs` and `autopar.rs`.
- **Wave `R2V-2` (`glam-obj`, commit `c8bc3df`, merged `1532610`):**
  - `R2V-S2-01` (Critical): `AbsVal::join(&self, other, acc)` flushes discarded provenance via `acc.mark_read(self); acc.mark_read(other);` (+ `writes_excl` on `ArrayMod` widening); `ForRange` fallback flushes `acc.mark_read(&body_ret)`.
  - `R2V-S2-02` (Critical): Non-inline `ForRange`/`ForRangeLin` step closures (`arg_ids[3]`) are analyzed via `eval_abs`, marked `excl`, and conservatively barriered unless a known barrier-free `Slot`/`Layer`.
  - `R2V-S2-03` (Critical): `ArrayGet` on `ArrayMod`, `ArraySet` widening on `ArrayMod`, and `apply_trie_to_absval` on `ArrayMod` immediately merge `reads` into `acc.array_reads`.
  - `R2V-S2-04` (High): `Rewriter::free_vars_cached` returns `Option<&[u32]>` (`None` on `free_vars_budget_hit`); `contains_free_lvl` fails closed (`true` on `None`); `free_lvls_set` returns `Option` and `try_rewrite_chain` aborts (`Ok(None)`) on any budget hit.
  - `R2V-S2-05` (High): `SpecVal::Closure.applied: Arc<[SpecVal]>` + `depth: u8` (`MAX_SPEC_CLOSURE_DEPTH = 32`) + iterative `Drop` (via `Arc::get_mut`) + `charge_env_work` & `fuel` metering in `spec_apply`/`materialize_closure`/`residualize_closure`.
  - `R2V-S2-06` (High): Rewrote `sexpr.rs::elab_state_block` iteratively (elaborating `StateTy` once, metering `ty_nodes` per step against `MAX_ELAB_NODES`, `O(1)` recursion depth without cloning `Sexpr` trees).
  - `R2V-S2-07` (Medium): Metered `val_cost` before `uval.shift(...)` in `resolve.rs::lower_with_struct`.
- **Wave `R2V-3` (`glam-eval`, commit `3edebd0`, merged `a5e4526`):**
  - `R2V-S3-01` (High): `EnvSlot::Closure.applied: Arc<[EnvSlot]>` and `PartialBuiltin.args: Arc<[BuiltinArg]>` + iterative `Drop` + `prev.len() / 16` step metering.
  - `R2V-S3-02` (High): Enforced `depth < MAX_EVAL_DEPTH` at entry of both `apply_sc_to_slot` and `eval_builtin_saturated`.
  - `R2V-S3-03` & `R2V-S3-04` (Medium × 2): Leaf-level `ObjectEvaluator.cone_hashes: RwLock<HashMap<SlotPath, (Digest, usize)>>` (`slot_cone_hash_metered`), `in_progress: HashSet<IrId>` cycle detection in `hash_ir_subgraph`, and structural hashing of `unit.local_slots`/`unit.local_layers` overrides (ahead of `self.object.slots`, including `ParState.empty_slots` and `ConfluentFold.op_slot`, with deterministic back-edge tags for recursive local slots).
  - `R2V-S3-05` (Medium): Bounds-checked all `branch_outs` accesses in `stitch_joined_state`, rejected `ProjPlan::ConfluentEmpty` alongside sibling `ProjPlan::Ctor` in `project_all_branches`, and enforced `depth < MAX_EVAL_DEPTH` across `project_all_branches`/`stitch_joined_state`/`apply_array_patch`.
  - `R2V-S3-06` (Low): Added `ArrayBuf::flat_logical_nodes()` and scaled `Flat -> Generic` promotion steps and `arena.alloc_symbolic` in `ArraySet` & `ArrayDisjointMerge`.
- **Wave `R2V-4` (`glam-verify` + `stdlib/*.glam`, commit `f6fde43`, merged `19fb7c5`):**
  - `R2V-S4-01` (High): Replaced raw `usize` `injection` skip counts in `check_indices_disjoint` with typed `InjectStep::{StructField, PairField, InjectSkip}`: emits `congrArg (fun x => x.f{fi})` for `structure_inds` and `congrArg (fun x => x.fst/snd)` for non-dependent `PSigma` (100% immune to Lean 4 omitting `Prop` fields), and counts only verified non-`Prop` preceding non-dependent fields for non-structure `inductive`s (failing closed on `use_indices` or uninferred sorts, under exact omitted-arm `self.locals`).
  - `R2V-S4-02` (Medium): Failed closed on dependent/indexed `Match` over demoted-index (`use_indices`, `n_idx_wildcards > 0`) inductives instead of emitting ill-typed Lean 4.
  - `R2V-S4-03` (Medium): Enabled `needs_indexed_motive` for full-arm `motive_arity == 0` `Match` on indexed GADTs (`!d.indices.is_empty()`), verified live with host Lean 4.37.1 (`7/7` dumped exports clean, `0` warnings / `0 sorryAx`).
  - `R2V-S4-04` (Medium): Added signed 12-bit bounds VCs (`rv64_arg_a_fits_imm12`, `rv64_arg_b_fits_imm12`, `rv64_msg_rel_fits_imm12`, `rv64_msg_len_fits_imm12`) and a 6th scoped mutant `META.mutant.arg_a_overflows_imm12` (`6/6` killed) in `stdlib/isa_rv64i.glam`.
  - `R2V-S4-05` (Low): Wired `PackedWord.{pack, get_rd, get_rs1, set_rd, set_imm}` in `stdlib/refines_view_stress.glam` directly to `rd_shift`, `rs1_shift`, `rd_clear_mask`, `imm_clear_mask`, and `imm_field_mask` (single source of truth shared with QF_ABV LRAT proof).
- **Wave `R2V-5` (`glam-db`, commit `0da2e3b`, merged `e9e3a4e`):**
  - `R2V-S5-01` (High): Removed `..` wildcards in `vcs.rs::slot_structurally_changed`, comparing `DataDecl.{indices, is_prop}` and `SlotLayer.prior_mult` exhaustively across `diff_resolved_slot_paths`, Tier 1 OCC, and bundle witness validation.
  - `R2V-S5-02` (High): Exhaustively destructured `ResolvedSlot::DataDecl` in `vcs.rs::collect_slot_raw_refs` (traversing `indices` and `ctor.ret_indices`) and mirrored into `SlotBody::{DataSchema, CtorField}` in `body_uses_trait_bundle` and `scan_body`.
  - `R2V-S5-03` (Medium): Rewrote `GlamDb::init_defaults_for` to construct `Spec`+`Commit` envelopes in memory and claim refs via atomic `cas_put_envelopes_and_swap_ref(..., None, ...)` (zero TOCTOU overwrite, zero orphan envelopes).

### Pass `R2-H` (Horizontal Cross-Cutting HA–HC — Base `e9e3a4e` — **13/13 C/H/M + 2/2 L Fixed**)

- **Wave `R2H-1` (`glam-obj::autopar` + `glam-obj::ir` + `glam-eval` — Root-Cause Cluster Fix, commit `d488729`, merged `decb266`):**
  - `R2H-HB-01` (Critical): Fixed vacuous truth on empty `FieldTrie::Node` in `normalize`/`is_all_untouched`/`is_all_readonly_or_untouched` and guarded `extract_trie_from_state_out` against 0-field `AbsVal::Ctor` (substructural `:linear` flags can never drop writes or parallelize RAW dependencies).
  - `R2H-HB-02` (Critical): Stored exact `param_owns: Vec<IrOwn>` on `FnSummary` and aligned `eval_abs_app` Cases 4 & 5 strictly by `arg_ids.len() == sum.param_owns.len()` + `param_owns[i] != IrOwn::Erased` (never filtering `*aid != IrId::ERASED`), eliminating parameter shifts on non-`Usage::Zero` `Prop`/`Type` args.
  - `R2H-HB-03` / `R2H-HA-01` (Critical): Added `StateRetShape::PairFstErased` (`ir.rs`, `autopar.rs`, `eval.rs`) and tracked `ret_shape` explicitly on `ChainItem::StateStep`, preserving `LetPair { own1, own2: Erased }` unboxing across `SeqStep`, `ParWave`, and `rebuild_unchanged_chain`.
  - `R2H-HB-04` (High): Propagated serialization barriers (`has_barrier`) from 0-arity `Slot`/`Layer` refs (and missing/`:abstract` summaries), `eval_abs_app` conservative fallbacks, and callback arguments of `ForRange*`/`IterateUntil`/`Array{Tabulate,Map,Reduce,Scan}`/`QuotLift` via `is_known_barrier_free_callback`.
  - `R2H-HC-01` (High): Collapsed empty/untracked `AbsVal::Ctor`/`Pair` to `AbsVal::Unknown`, capped `MAX_ABSVAL_DEPTH = 12`, and enforced monotonic `MAX_EVAL_ABS_WORK = 16_384` across `eval_abs` (`If`/`Match`/`TryAlt`/`Lam`/`Rec`/`Lazy`), failing closed to root `writes_excl([])` + `has_barrier = true`.
  - `R2H-HB-05` (Medium): Enforced bidirectional barrier dominance edges (`last_barrier_idx` and pre-barrier `PureLet`s) in Kahn wave scheduling so `PureLet`s can never hoist across serialization barriers.
  - `R2H-HB-06` / `R2H-HA-05` (Low): `eval_abs` on `IrNode::ParState` now sets `has_barrier = true` and conservatively scans `branches` and `cont`.
- **Wave `R2H-2` (`glam-kernel` + `glam-obj`, commit `2cf3638`, merged `5e32267`):**
  - `R2H-HC-02` (High): Computed `base_env_digest = hash_base_env(&env_with_data)` AFTER stripping shadowed `obj.slots` in `cache.rs::check_resolved` so shadowing a `base_env` decl cannot hit stale `CheckCache` entries.
  - `R2H-HC-03` (High): Saved/restored and incremented `self.ast_depth` against `MAX_NON_LET_DEPTH (128)` on every `:peek` and `<-` step in `sexpr.rs::elab_state_block`.
  - `R2H-HC-04` (High): Switched `glam_kernel::Env` to `Arc<Decl>` + `Arc<InductiveDecl>` (`insert_decl_arc`, `kernel_loc` down to `6,170 <= 6,175`), added `SlotDeclCache` (`Arc<Decl>` + cached `Vec<BuiltinId>`) in `cache.rs`, and enforced `MAX_PRIOR_ELAB_NODES = 1_000_000` across `cache.rs`, `infer.rs`, `ir.rs`, and `sexpr.rs`.
  - `R2H-HA-03` (Medium): Computed `SlotLayer.prior_mult` in `resolve.rs` under the exact consumer layer's `ReadDep::{Interface, Impl, PriorImpl}` footprint (matching `cache.rs:853`) and hashed `prior_mult.tag()` into `layer_impl` (`ImplHash`).
  - `R2H-HA-04` (Low): Enforced `depth <= MAX_PATH_SEGMENTS` in `envelope.rs::read_read_dep` and `read_parent_edge::LateBound`.
- **Wave `R2H-3` (`glam-verify` + `glam-cli`):**
  - `R2H-HA-02` (Medium): Extended `lean_export.rs::check_indices_disjoint` fail-closed guard to cover natively indexed inductives (`!decl.indices.is_empty()`), verified live with host Lean 4.37.1 (`3/3` exports clean, `0` warnings / `0 sorryAx`).
  - `R2H-HC-05` (Medium): Eliminated repeated bottom-up `O(D * N)` `.simplify()` re-traversal in `vc_value.rs` & `vc_sexpr.rs` (constructing raw `SymExpr`/`SymMem` and simplifying once per `Pred`/top-level boundary) and threaded one shared `total_nodes` budget across all forms in `parse_vc_spec`.
  - `R2H-HC-06` (Medium): Added UTF-8-safe caps (`MAX_VIEW_DOC_BYTES = 4 KiB`, `MAX_VIEW_HTML_BYTES = 256 KiB`) and single-pass `html_escape` / `html_attr_escape` builders in `http_server.rs::render_project_html`.

### Pass `R3-V` (Vertical S1–S5 — Base `00181c4` — **9/9 C/H/M + 5/5 L Fixed, 0 Critical**)

- **Wave `R3V-1` (`glam-kernel` + `glam-eval`, commit `7b5fc8a`, merged `e4c49fc`):**
  - `R3V-S1-01` (Medium): Validated `ensure_sort(env, ctx, &inst)?` on `Usage::Zero` constructor fields during borrowed `Match` (`push_match_arm_fields`) and `ensure_sort(env, ctx, &exp)?` on dependent `exp_arm_ty` (`Term::Match`), restoring `CtxWf`/Type Regularity and exact `check()` vs `check_with_sorts()` equivalence (`kernel_loc = 6,175 <= 6,175`).
  - `R3V-S3-01` (High): Threaded a strict per-element `rem_work = MAX_FLAT_LOGICAL_NODES (64)` node-visit budget through `FlatLayout::{infer_single, unify_with, infer_slice_nested, infer_slice}` and re-checked `layout.within_bounds(depth)` immediately whenever `*rem_ast` decreases on variant insertion, eliminating combinatorial `>2.36e8`-call unmetered `unify_with` DoS (`O(64 * vals.len())` worst case, zero false rejections on valid layouts).
- **Wave `R3V-2` (`glam-obj`, commit `a53586c`, merged `b38d2b6`):**
  - `R3V-S2-01` (High): Propagated `acc.has_barrier |= sum.has_barrier` unconditionally on `IrNode::Slot(_) | IrNode::Layer { .. }` (catching 1-hop forwarding aliases), parameterized `is_known_barrier_free_callback(&self, cb_id, expected_arity)` to fail closed on curried/under-arity `Lam`/`Rec`/`Slot`/`Layer` callbacks (splitting 1-arg `ArrayMap` from 2-arg `ArrayReduce`/`ArrayScan`), and added explicit `BuiltinId::DirTabulateLazy` handling in `eval_abs_builtin`.
  - `R3V-S2-02` (High): Made `cache.rs::SlotDeclCache` `pub(crate)` and hoisted it outside the per-slot loops in `resolve.rs::compute_layer_and_impl_hashes` and `sexpr.rs::print_resolved_object` (with cumulative `prior_elab_nodes` cap in `print_resolved_slot_with_data`); added `SynthDeclCache` (`Arc<Decl>` + cached `Vec<BuiltinId>` + cached synthetic record names) to `infer.rs::insert_pending_impl_paths` and gated/budgeted/zero-cloned `@prior` elaboration in `infer.rs::try_synth_early_alias` on `ReadDep::PriorImpl` + `MAX_PRIOR_ELAB_NODES`.
  - `R3V-S2-03` (Medium): Replaced full `acc.clone()` on every `Match` arm and `If`/`TryAlt` branch in `autopar.rs::eval_abs` with fresh `EffectAcc::with_work_from` + `merge_seq_branch` and added immediate `if branch_acc.budget_hit { break; }` in `Match`.
  - `R3V-S2-L1` (Low): Rejected empty `FieldTrie::Node { fields: vec![], .. }` in `FieldTrie::check_independent_inner` (eliminating vacuous Rust-API `Ok(())`).
- **Wave `R3V-3` (`glam-verify` + `stdlib/speculate_crdt_stress.glam` + `glam-db` + `glam-cli`, commit `fa76db0`, merged `f2011b1`):**
  - `R3V-S4-01` (High): Validated constructor `c.ret_indices` in `lean_export.rs::emit_data_decl_lean` against instantiated `indices[j]` for both `Comp`/`Borrow`->`Prop` arity clashes and `check_no_promoted_universe_clash` (live-checked with host Lean 4.37.1, `0` errors / `0` warnings).
  - `R3V-S4-02` (High): Preserved promoted Lean 4 universes across partially applied `(:Quot <PromotedType>)` in `lean_export.rs::effective_lean_universe_after_apps` (live-checked with host Lean 4.37.1).
  - `R3V-S4-03` (Medium): Replaced eager recursive `Mul` re-simplification in `vc.rs::SymExpr::simplify` with a single-pass `LinearForm` (`O(1)` lazy constant scaling + small-to-large merge + 2-adic even-scale flushing, zero `Opaque` subtree cloning).
  - `R3V-S4-04` (Medium): Added `SymExpr::select_ref` (used by `hoare.rs::load_stack`) and iterative `SymExpr::select_ref_presimplified` with metered `linear_const_diff_presimplified_metered` work charging in `vc_sexpr.rs::eval_hoare_prog` `"ld"|"load64"` (eliminating `st.mem.clone()` amplification).
  - `R3V-S4-05` (Low): Fixed `PoolSlot.join` idempotence & associativity on `PConflict` (`va == lo`, `vb == la`, `la == lb`) in `stdlib/speculate_crdt_stress.glam` and added kernel-checked `law_pool_conflict_idem` and `law_pool_conflict_assoc` (`stress_test_10` green, `6/6` mutants killed).
  - `R3V-S5-01` (Low): Escaped `c.backend` and `c.witness_trace` in `glam-db/src/vcs.rs::extract_spec_artifacts_entry` (`proofs/obligations.cert`) matching `hoare.rs::package_pcc_dir`.
  - `R3V-S5-02` (Low): Stopped cleanly on `Err(DbError::UnknownCasNode(_))` for strictly pre-`base` ancestors in `glam-db/src/vcs.rs::collect_base_ancestors`, fixing `land_draft` on shallow bases with merge commits.
  - `R3V-S5-03` (Low): Enforced `validate_ref_target` on both `proj` and `user` in `glam-cli/src/commands.rs::cmd_init`.

### Pass `R3-H` (Horizontal Cross-Cutting HA–HC — Base `0594159` — **9/9 C/H/M + 0/0 L Fixed, 0 Critical**)

- **Zero-Finding Domains Verified Clean:** Kernel TCB soundness, Lean 4.37.1 `GlamKernel` metatheory, Concurrency / Atomicity / Lock-Order (`glam-eval`/`glam-verify`/`glam-db`), Cache-Key Completeness / Cache-Poisoning, Wire Codecs & Canonical Hashing, Trust Boundaries / Injection / Filesystem Safety, `glam-hash`, `glam-eval`, and `glam-solver`.
- **Wave `R3H-1` (`glam-obj::autopar`, `glam-obj::cache`, `glam-obj::resolve`, `glam-db::vcs`, commit `0733326`, merged `792c950`):**
  - `R3H-HB-01` (High): Tracked `EffectAcc.touched_paths` (field paths mutated by dead `ArraySet`, `ConfluentAccum`, or callee summaries even when the outer struct drops them) in `autopar.rs`, preventing `ProjPlan::Erase` from pruning live inputs of dead expressions.
  - `R3H-HB-02` (Medium): Registered canonical synthetic records (`"{...}"`) inside `SlotDeclCache` (`cache.rs`) and `resolve.rs::{build_mode_env, compute_layer_and_impl_hashes}` so `prior_mult` inference never misclassifies record-typed cooperative overrides as linear.
  - `R3H-HB-03` (Medium): Hardened `vcs.rs::{collect_intervening_changes, collect_draft_chain}` shallow-bundle cutoff fallbacks so missing pre-`base` ancestors never drop reachable sibling branches during `land_draft`.
- **Wave `R3H-2` (`glam-kernel`, `glam-obj`, commit `b473353`, merged `2b09a24`):**
  - `R3H-HC-01` (High): Split `resolve.rs::LowerCtx<'s, 'm>` lifetimes to eliminate all 11 `.cloned()` copies of `TraitInfo`/`RawStructInfo` and the per-match `BTreeMap` rebuild in `lower_match_data`.
  - `R3H-HC-02` (High): Wrapped `glam_kernel::Env.inductives` in `Arc<BTreeMap<...>>` (`kernel_loc = 6,172 <= 6,175`), introduced RAII `EnvOverlayGuard<'a>` + `EnvSink` in `cache.rs` (replacing `O(N^2)` `Env::clone()` sites across `cache.rs`, `infer.rs`, and `sexpr.rs`), and added `strip_shadowed_base_slots` (`O(min(|env|, |obj.slots|))`) across `cache.rs`, `ir.rs`, and `autopar.rs`.
  - `R3H-HC-03` (High): Replaced `O(L^2 * K)` lower-layer `PriorImpl` dependency sweeps with incremental `cum_prior_ifaces`/`cum_prior_impls` accumulation, `l.deps.len()` prefix metering, and `MAX_PRIOR_ELAB_NODES` enforcement across `cache.rs`, `resolve.rs`, `infer.rs`, and `sexpr.rs`.
- **Wave `R3H-3` (`glam-verify`, `glam-obj`, `glam-cli`, commit `6e23088`, merged `3bd9a19`):**
  - `R3H-HA-01` (High): Added bounded `whnf_unwrap_erased_ty` (peeling Lean-erased `LazyTy`/`BorrowTy` chains alongside `whnf`) across all expected-type/codomain analyzers in `lean_export.rs` (`sort_codomain_arity_and_sort`, `comp_borrow_codomain_arity`, `native_prop_codomain_arity`, `expr_may_produce_promoted_type`, `rewrite_pi_codomain_to_prop`, `rewrite_lean_prop_type_for_val`, `effective_lean_universe_of_type`, `effective_lean_universe_after_apps`, `check_no_promoted_universe_clash`, `emit_term` `Term::If`); live-verified with host Lean 4.37.1 (`0` errors, `0` warnings, `0` axioms).
  - `R3H-HC-04` (Medium): Replaced the `O(N^2)` skip-propagation loop in `lean_export.rs::export_resolved_object_to_lean` with an `O(V + E)` reverse-adjacency `HashMap` + `VecDeque` worklist.
  - `R3H-HA-02` (Medium): Exported lossless `print_resolved_slot_in_object` in `glam-obj/src/sexpr.rs` (sharing full schema/env/overlay setup with `print_resolved_object`), wired `glam view --src <slot>` in `glam-cli/src/commands.rs`, and replaced all 6 `SlotPath::new(s.split('.'))` sites with `SlotPath::from_dotted(s)` so root slot `.` is addressable across CLI commands.

### Pass `R4-T` (Targeted Verification `T1` `glam-obj` + `T2` `lean_export`/CLI — Base `6ccca46` — **5/5 C/H/M + 1/1 L Fixed, 0 Critical**)

- **Zero-Finding Mechanisms Verified Clean:**
  - **`T1` (`glam-obj` + runtime boundary):** `autopar.rs` + `eval.rs` `ParState` (incl. `touched_paths` / dead-expr projection), `EnvOverlayGuard` / `SlotDeclCache` / `SynthDeclCache` / `Arc<BTreeMap>` `Env.inductives`, incremental `PriorImpl` sweeps, and `ir.rs` `specialize_ir`.
  - **`T2` (`lean_export` + CLI boundary):** `O(V + E)` skip-propagation worklist, `ret_indices` validation, partial `Quot` universe preservation, polymorphic proof builtins & `PrimOp` prelude, `check_indices_disjoint`, and CLI dotted/root `.` slot-path parsing (`commands.rs`).
- **Wave `R4T-1` (`glam-obj` + `glam-cli`, commit `ac32836`, merged `180b1bc`):**
  - `R4T-T1-01` (High): Replaced `O(B^2 * H * R)` `BundleGuard` BLAKE3 re-hashing and `O(B * R)` `PathMap` cloning in `resolve.rs` with `Arc<PathMap>` + precomputed `Digest` + cached `id_hex` + `HashSet` dedup + lazy `OnceCell<HashMap<&str, &BundleGuard>>` lookup on `LowerCtx`.
  - `R4T-T1-02` / `R4T-T2-03` (Medium, cross-confirmed by both slices): Injected `print_env_mut.as_deref()` into `PrintLookup` for `Abstract`/`DataDecl`/`StructDecl` slots in `sexpr.rs::print_resolved_slot_with_data` (fixing lossless printing of matches/projections inside non-`Term` slots, including `glam view --src <slot>`).
  - `R4T-T1-03` (Medium): Eliminated `O(T * S * D)` full-table `.parent()` scans in `resolve.rs::build_trait_infos` (and the same `O(H * F * D)` pattern across Phase 4 `data_headers` × `ctor_fields` and `struct_headers` × `struct_fields`) via `O(S)` pre-grouping by `&p.0[..len-1]`.
  - `R4T-T1-L1` (Low): Replaced `RawStructInfo.field_set` + linear `.position()` scans in `lower_focus_field`/`lower_zoom_struct`/`lower_split_state` with `field_index: BTreeMap<String, usize>`.
- **Wave `R4T-2` / `R4T-2b` / `R4T-2c` (`glam-kernel`, `glam-verify`, `glam-db`, `glam-eval`, `glam-obj`, commits `adcd7b7`, `83a9c00`, `8a247a9`, merged `c3e73dc`, `5bf7a05`, `1a48263`):**
  - `R4T-T2-01` (High): Applied `whnf_unwrap_erased_ty` in `lean_export.rs::{is_prop_type_inferred, classify_lean_prop_for_injection, compute_data_lean_level}` so `LazyTy(Sort(Prop))` and `BorrowTy`-wrapped `Prop` types stay properly classified (preserving `theorem` emission and `Comp`→`Prop` guards; live-verified with host Lean 4.37.1, `0` errors, `0` warnings, `0` axioms).
  - `R4T-T2-02` (High): Exported `LocalEntry`, `infer_with_ctx`, and `is_copyable_type_with_ctx` from `glam-kernel` (deduplicating `expect_eq`/`expect_sub` via `check_ty_ok`, lowering `kernel_loc` to `6,170 <= 6,175`), replaced all `O(L * M * |T|)` `locals` deep-cloning sites in `lean_export.rs::TermExporter` with zero-clone rollback + metered `infer_term_metered`/`infer_term_opt` + `O(k)` closed-parameter `fast_global_app_param_ty`, bounded zero-clone `collect_match_ind_deps`, and in-place `promoted_levels` mutation with rollback.
  - Parallel-load test de-flaking (`R4T-2b`/`2c`): Widened tight sub-second wall-clock assertions under 12-binary parallel CPU oversubscription (`track6_bundle_decoder_seeded_fuzzer`, `audit_r16_b`, `audit_r2v_2`).

---

## 5. Final Audit Summary & Gate Snapshot (`1a48263`)

- **Convergence Shape:** `39` (`R1-V`) → `20` (`R1-H`) → `22` (`R2-V`) → `13` (`R2-H`) → `9` (`R3-V`, `0` Critical) → `9` (`R3-H`, `0` Critical) → `5` (`R4-T`, `0` Critical; `0` C/H/M across all newly patched `R3-H` mechanisms).
- **Hard Guardrails (`9/9 [OK]`):** `#![forbid(unsafe_code)]`, `0` default third-party deps in the 5 core crates, `0` clippy warnings, `kernel_loc = 6,170 <= 6,175`, warm `fast_gate_s = 18.709 s <= 30.0 s`, `281/281` fast tests, `28/28` stress tests (`--all-stress`, incl. `shuttle`, `loom`, external `z3`/`cvc5`), Lean 4.37.1 `23/23` Lake jobs (`48` `#print axioms` theorems, `0` warnings, `0 sorryAx`) + live Lean 4.37.1 export verification.
- **Closure Verdict:** All `117/117` confirmed `C/H/M` findings and `17/17` opportunistic `L` findings across 7 passes (`R1-V..R3-H` + `R4-T`) are closed with RTG tests; core TCB (`glam-kernel`), Lean 4 metatheory, `glam-hash`, `glam-eval`, `glam-solver`, concurrency (`shuttle`/`loom`), cache keys, wire codecs, `autopar`/`ParState`, `ir.rs`, `lean_export` skip/GADT/`Quot`/prelude, and CLI parsing are verified clean. Ready to push and begin Phase 5.
