# Plan: Typed AST Separation (`GlobalKey` + `ObjTerm`)

- **Date:** 2026-12-31
- **Status:** Next Up *(Highest priority pre-Phase-5 architectural refactor; precedes `glam-kernel` simplification & Lean 4 work)*
- **Owner:** Cross-Cutting AST Hygiene Track
- **Prerequisite Done:** Ambient built-ins namespace collision removed (`e7a43ae`).

---

## 1. Problem Statement & Root Cause

A cross-cutting review following Rounds 1–14 revealed why `glam-obj`, `glam-eval`, and `glam-db` generated a disproportionate share of security and cache-invalidation findings (`R7-S2-08`, `R8-S2-02`, `R9-S2-02`, `R10-S2-01`, `R12-S2-01`, `R4-S5-02`, `R8-S5-02`): **`glam-obj`, `glam-eval`, and `glam-db` reused `glam_kernel::Term` directly instead of maintaining typed representations for their own layers.**

As a result, `Term::Global(String)` became a stringly-typed catch-all multiplexing **four distinct domains** via ad-hoc string prefixes:

1. **User slot references:** `"foo.bar"`, `"^foo"`, `"@prior.foo"`, `"^^@prior.a.b"`, `"@root.foo"` (`crates/glam-obj/src/path.rs`).
2. **Runtime builtins:** `":Dir"`, `":dir_empty"`, `":array_tabulate"`, ... (`crates/glam-obj/src/sexpr.rs`, `crates/glam-eval/src/eval.rs`).
3. **Pre-lowering elaboration sentinels (inside `SpecNode`s before Phase 5):** `"@infer"`, `"@auto"`, `"@new:..."`, `"@with:..."`, `"@match:..."`, `"@using:..."`, `"@bundle:T|I#gid"`, `"@bundle-var:..."`, `"@meta:..."` (`sexpr.rs`, `resolve.rs`, `infer.rs`).
4. **Post-lowering cooperative layer refs (inside `glam-eval`):** `"@layer.<k>.<slot>"`.

Additionally, `Term::DataTy { name: String, .. }` and `Term::Ctor { data_name: String, ctor_idx: usize, .. }` smuggled relative slot paths inside raw `String`s and used `ctor_idx == usize::MAX` (`u32::MAX` on wire) as a magic sentinel for named constructors.

Every crate boundary had to re-parse and police those string conventions (`reject_root_sentinel`, `validate_wire_global`, `validate_wire_data_name`, `parse_slot_symbol`, `remount_local_sym`'s prefix-splitting state machine, `!name.starts_with("@layer.") && !name.starts_with(':')` in `vcs.rs`, `builtin_spec(name)` string matching in `eval.rs`).

---

## 2. Target Architecture (Level 1 + Level 2 Together)

Separate the pipeline into **two genuinely typed AST layers** backed by a closed `BuiltinId` enum:

### Level 1 — Typed `GlobalKey` + `BuiltinId` in `glam-kernel`
Replace `Term::Global(String)` with `Term::Global(GlobalKey)` in `crates/glam-kernel/src/term.rs`:

```rust
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BuiltinId {
    Dir, Blob, Cursor, Obligation,
    DirEmpty, DirInsertBlob, DirInsertDir, DirInsertLazyBlob, DirTabulateLazy,
    ArrayTabulate, ArrayMap, ArrayReduce, ArrayScan, ArrayU32ToBytesLe,
    ArrayGet, ArraySet, ArrayLen,
    ForRange, ForRangeLin, IterateUntil, ParPair,
    // Note: evaluate retiring `:bytes_concat` in favor of `PrimOp::BytesConcat` (`:bytes.concat`).
    // Future Workstream A2 candidates: TryAlt, Lazy, LazyVal, Force.
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GlobalKey {
    /// Resolved user-defined slot (e.g. `"foo.bar"`) or unit-test axiom.
    Slot(String),
    /// Closed enum of staged runtime intrinsics (impossible to collide with `Slot`).
    Builtin(BuiltinId),
    /// Lowered prior-layer reference used by `glam-eval` cooperative `prior` chains.
    Layer { idx: u32, slot: String },
}
```

**Why this is essentially free in `glam-kernel`:**
- `glam-kernel::check` maps `Env: BTreeMap<GlobalKey, GlobalDecl>` and **never needs to match on `GlobalKey` variants** — adding ~0 logic lines to `check.rs`.
- `glam-eval` switches from string matching (`builtin_spec(name)`, `strip_prefix("@layer.")`) to exhaustive Rust `match`es over `GlobalKey` and `BuiltinId` (faster and compiler-checked).
- `glam-db` drops every `!name.starts_with("@layer.") && !name.starts_with(':')` guard in favor of matching `GlobalKey::Slot(s)`.
- Directly sets up Workstream A2 of [KernelSimplificationAndLean-2026-12-31.md](KernelSimplificationAndLean-2026-12-31.md): demoting `TryAlt` / `Lazy*` from `Term` variants simply adds variants to `BuiltinId` with zero stringly-typed hacks.

### Level 2 — Dedicated Typed `ObjTerm` in `glam-obj` (`crates/glam-obj/src/ast.rs`)
Decouple `SpecNode` / `SlotBody` / `sexpr.rs` / `envelope.rs` / Phase 1–4 of `resolve.rs` from `glam_kernel::Term` by introducing a dedicated typed `ObjTerm` enum:

```rust
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SlotRef {
    Final { depth: usize, path: SlotPath },
    Prior { depth: usize, path: SlotPath },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObjCtorRef {
    ByName(String),
    ByIdx(usize),
}
```

Key typed `ObjTerm` variants replacing all `@...:` string sentinels:
- `ObjTerm::Slot(SlotRef)` — replaces `"a.b"`, `"^a.b"`, `"@prior.a.b"` (and an internal-only `ResolvedRef` or `RootAnchored(SlotPath)` that has **no wire tag**, making wire `@root.` smuggling unrepresentable!).
- `ObjTerm::Builtin(BuiltinId)` — compact `u16` wire encoding; unknown discriminants rejected by wire decoder.
- `ObjTerm::Infer` (`:_`) and `ObjTerm::Auto { callee, args }` (`(:auto f a...)`).
- `ObjTerm::NewStruct { schema: SlotRef, fields: Vec<(String, ObjTerm)> }` (replaces `@new:`).
- `ObjTerm::WithStruct { schema: SlotRef, base: Box<ObjTerm>, updates: Vec<(String, ObjTerm)> }` (replaces `@with:`).
- `ObjTerm::MatchData { data: SlotRef, scrutinee: Box<ObjTerm>, ret_ty: Box<ObjTerm>, arms: Vec<ObjMatchArm> }` (replaces `@match:`).
- `ObjTerm::UsingLam { trait_ref: SlotRef, body: Box<ObjTerm> }` (replaces `@using:`).
- `ObjTerm::Bundle { trait_ref: SlotRef, inst_ref: SlotRef, guard_id: Option<String> }` (`guard_id` is **not wire-decoded**, only populated internally during Phase 2!) and `ObjTerm::UsingVar { var_idx: usize, trait_ref: SlotRef }` (replaces `@bundle:` / `@bundle-var:`).
- `ObjTerm::DataTy { data: SlotRef, args: Vec<ObjTerm> }` and `ObjTerm::Ctor { data: SlotRef, ctor: ObjCtorRef, type_args: Vec<ObjTerm>, fields: Vec<ObjTerm> }` (replaces string `name` + `usize::MAX` sentinel).
- Core expression variants (`Type`, `Prop`, `Var`, `Pi`, `Lam`, `App`, `Let`, `Sigma`, `Pair`, `LetPair`, `Unit*`, `Bool*`, `If`, `Int*`, `Str*`, `Bytes*`, `PrimOp`, `Record*`, `Proj`, `ArrayTy`, `Lazy*`, `Force`, `IsFlat`, `FlatProof`, `Match`, `Rec`, `Eq`, `Refl`, `Borrow*`, `TryAlt`).

**Anti-boilerplate rule for `ast.rs`:**
- Build `ObjTerm` from day 1 with an iterative `Drop` and a **single shared iterative child-traversal / `SlotRef`-mapping helper** (powering `remount`, `relativize`, `collect_refs`, `depth_check`, `encode`/`decode`, and Phase-5 lowering) so we avoid duplicating per-pass recursive walkers.
- **Deleted surface:** `reject_root_sentinel`, `validate_wire_global`, `validate_wire_data_name`, `parse_slot_symbol`, string-splitting in `remount_local_sym`, `encode_ctor_idx`/`decode_ctor_idx` `usize::MAX` sentinel, and string-prefix guards across `glam-eval`/`glam-db`.

**Synergy with Workstream A3 (`glam-kernel` arena DAG):**
Once `ObjTerm` owns surface/wire specs and Phase 5 lowers `ObjTerm -> glam_kernel::Term`, changing `glam-kernel`'s internal representation to an arena/hash-consed `TermId(u32)` DAG no longer forces churn through `SpecNode`, `sexpr.rs`, `envelope.rs`, or `glam-db`.

---

## 3. Implementation Slices (Each Independently Verified & Merged `--no-ff`)

### Slice 1 — `GlobalKey` & `BuiltinId` in `glam-kernel`, `glam-obj`, `glam-eval`, `glam-db` (Level 1)
1. Add `BuiltinId` and `GlobalKey` to `crates/glam-kernel/src/term.rs`; change `Term::Global(String)` -> `Term::Global(GlobalKey)` and update `Env` (`insert_opaque`/`insert_transparent`/lookups).
2. Remove `:bytes_concat` redundancy if nothing outside legacy tests requires it (or keep as explicit `BuiltinId::BytesConcat` if stdlib/roundtrip depends on it — verify first!).
3. Update `glam-eval` to dispatch `GlobalKey::Builtin(id)` and `GlobalKey::Layer { idx, slot }` exhaustively with zero `strip_prefix("@layer.")` or `builtin_spec(&str)` calls.
4. Update `glam-db` (`vcs.rs`, `codec.rs`, `demo.rs`) to match `GlobalKey::Slot(s)` exhaustively with zero `!name.starts_with(':') && !name.starts_with("@layer.")` checks.
5. **Gate:** `cargo fmt && cargo clippy --workspace --all-targets -- -D warnings && ./scripts/check.sh` 100% green (`kernel_loc <= 5500`).

### Slice 2 — `ObjTerm`, `SlotRef`, & Typed Wire Envelope in `glam-obj` (Level 2 Core)
1. Create `crates/glam-obj/src/ast.rs` defining `SlotRef`, `ObjCtorRef`, `ObjTerm`, iterative `Drop`, shared iterative traversal/remap helpers, and `TryFrom` / lowering to `glam_kernel::Term`.
2. Migrate `SpecNode` / `ClauseKind` / `SlotBody` (`spec.rs`) to store `ObjTerm`.
3. Update `envelope.rs` (bump wire format version byte cleanly!) to encode/decode typed `ObjTerm` + `SlotRef` + `BuiltinId(u16)` + `ObjCtorRef` directly — **deleting** `reject_root_sentinel`, `validate_wire_global`, `validate_wire_data_name`, and `usize::MAX` ctor sentinel logic! Keep `MAX_WIRE_DEPTH` / `MAX_LET_CHAIN` / `MAX_PATH_SEGMENTS` checks strictly enforced on decode.
4. Update `sexpr.rs` parser/elaborator to emit typed `ObjTerm` directly (zero `@new:`/`@with:`/`@match:`/`@using:`/`@bundle:`/`@infer`/`@auto` string formatting!).

### Slice 3 — Phase 1–5 Resolution, Implicit Synthesis & `glam-db` Cleanup (Level 2 Integration)
1. Rewrite `resolve.rs` Phase 1–4 (`remount`, `relativize`, `extract_contract_deps`, `BundleGuard` attachment, trait lowering, `schema_ref_deps`) over typed `ObjTerm` + `SlotRef` using the shared iterative walker — **deleting** `remount_local_sym`'s string-prefix parser and `parse_slot_symbol`.
2. Keep Phase 5 lowering (`lower_obj_term -> glam_kernel::Term`) + `infer.rs` (`ObjTerm` / typed `MetaVar` rather than `@meta:` strings) cleanly separated so `ResolvedObject` exposes lowered `glam_kernel::Term` to `glam-kernel` and `glam-eval`.
3. Update `glam-db/src/vcs.rs` (`collect_clause_reads`, `SpecDelta` inspection) to walk typed `ObjTerm` directly.
4. Update unit/fuzz tests (including wire fuzzer in `glam-obj` and `glam-db`) to verify invalid `BuiltinId` tags, forbidden `RootAnchored`/`guard_id` wire tags, and strict `SlotPath` segment validation fail closed.
5. **Gate:** `cargo fmt && cargo clippy --workspace --all-targets -- -D warnings && ./scripts/check.sh --all-stress` 100% green, all 9 guardrails `[OK]`.

---

## 4. Exit Criteria & Revisit Triggers

- **Zero stringly-typed sentinel prefixes anywhere in production code:** `grep` for `@new:`, `@with:`, `@match:`, `@using:`, `@bundle:`, `@bundle-var:`, `@infer`, `@auto`, `@prior.`, `@root.`, `@layer.`, `@meta:` in `crates/*/src/` returns **0 matches** (outside S-expr surface syntax documentation/tests).
- **Zero `starts_with(':')` or `starts_with('@')` dispatch logic** in `glam-obj/src/{envelope,resolve,infer}.rs`, `glam-eval/src/eval.rs`, or `glam-db/src/vcs.rs`.
- **No guardrail regression:** `fast_gate_s <= 30.0s`, `kernel_loc <= 5500`, `doubling_ratio <= 2.6x`, `incremental_1k_ms <= 50ms`, `#![forbid(unsafe_code)]`, zero 3rd-party deps in core 5 crates.
- **Revisit trigger:** If `ObjTerm` duplication of `Term`'s ~30 shared core variants becomes maintenance friction, evaluate extracting a small shared `CoreTermF<G, D, C>` / generic parameterization or keeping `ObjTerm` compact once Workstream A2 shrinks `Term`.
