# Plan: Typed AST Separation (`GlobalKey` + `ObjTerm`)

- **Date:** 2026-12-31
- **Status:** COMPLETED — Slice 1 (`GlobalKey` + `BuiltinId`) merged in `fc65191`; Slices 2 & 3 (`ObjTerm` + typed wire envelope + Phase 1–5 lowering & `glam-db`/`glam-eval`/`glam-cli` cleanup) merged in `e70d152`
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

### Slice 1 — `GlobalKey` & `BuiltinId` in `glam-kernel`, `glam-obj`, `glam-eval`, `glam-db` (Level 1) — **DONE (`fc65191`)**
- Added closed 20-variant `BuiltinId` (retiring dead zombie builtins `:bytes_concat` and `:array_len`) and typed `GlobalKey { Slot(String), Builtin(BuiltinId), Layer { idx, slot } }` in `glam-kernel/src/term.rs` (`+0` logic LOC in `check.rs`; `glam-kernel` `5,545 <= 5,550`).
- Migrated `glam-obj` (`envelope.rs` tag `41` for `BuiltinId` + rejecting `:`-prefixed `Slot` and `Layer` on wire; deleted `is_builtin_global`), `glam-eval` (exhaustive `BuiltinId` + `GlobalKey::Layer` dispatch, zero `strip_prefix("@layer.")`), and `glam-db` (zero `starts_with(':')` / `starts_with("@layer.")` guards).
- Gate verified: `166/166` fast (`19.909 s <= 30.0 s`), `10/10` stress across 8 binaries, `9/9` guardrails `[OK]`.

### Slice 2 — `ObjTerm`, `SlotRef`, `SchemaRef`, & Typed Wire Envelope in `glam-obj` (Level 2 Core) — **DONE (`e70d152`)**
1. Created `crates/glam-obj/src/ast.rs` defining `O(1)`-stack `ObjTerm`, `SlotRef` (`Final`/`Prior`/`RootAnchored`), `SchemaRef` (`Final`/`RootAnchored`), `ObjCtorRef` (`ByIdx`/`ByName`), `ObjMatchArm`, `ObjNamedMatchArm`, iterative `Drop`/`Clone`/`PartialEq`/`Debug`/`encode`/`shift`, shared iterative `try_map_refs`, and boundary conversions `obj_term_to_kernel` / `kernel_term_to_obj`.
2. Migrated `SpecNode` / `ClauseKind` / `SlotBody` (`spec.rs`) to store `ObjTerm`, added `ReadDep::RootAnchored` (eliminating `"@root"` from `ReadDep`), and deleted `final_symbol` / `prior_symbol` / `GlobalSlotRef` / `parse_slot_symbol` from `path.rs`.
3. Upgraded `envelope.rs` to encode/decode typed `ObjTerm` tags `0..=50` + `SlotRef` + `SchemaRef` + `BuiltinId(u16)` + `ObjCtorRef` directly — rejecting `SlotRef::RootAnchored`, `SchemaRef::RootAnchored`, and `ReadDep::RootAnchored` on wire decode, stripping internal `Bundle.guard_id`, and keeping `MAX_WIRE_DEPTH` / `MAX_LET_CHAIN` / `MAX_PATH_SEGMENTS` strictly enforced.
4. Migrated `sexpr.rs` parser/elaborator to emit typed `ObjTerm` directly (zero `@new:`/`@with:`/`@match:`/`@using:`/`@bundle:`/`@bundle-var:`/`@infer`/`@auto` string formatting) and formatted `GlobalKey::Layer` as `<layer#{idx}:{slot}>`.

### Slice 3 — Phase 1–5 Resolution, Implicit Synthesis & `glam-db`/`glam-eval`/`glam-cli` Cleanup (Level 2 Integration) — **DONE (`e70d152`)**
1. Extended `glam-kernel`'s `GlobalKey` with `Prior(String)` (tag `3`) and `Meta(u32)` (tag `4`) so cooperative `prior` bindings and Phase 5.5 unification metas never collide with `GlobalKey::Slot` (`glam-kernel` non-test LOC: `5,549 <= 5,550`).
2. Rewrote `resolve.rs` Phases 1–5 over typed `ObjTerm` + `SlotRef` + `SchemaRef` using `try_map_refs` — deleting `map_term_symbols`, `shift_vars`, `relativize_sym`, `remount_local_sym`, `parse_nonempty_sentinel_path`, `peel_arm_lambdas`, and all `@...:` string parsing; hashed `pending_local_guards` into transient Phase-2 guarded `local_spec` hashes; tightened `is_valid_slot_segment` checks in `remount_local_term` and `transform_term_only`.
3. Migrated `infer.rs` to typed `GlobalKey::Meta(u32)` / `GlobalKey::Prior(String)` over `PendingObjTermSlot`, lowering cleanly to finalized `glam_kernel::Term` at the Phase 5.5 → Phase 6 boundary.
4. Migrated `glam-db/src/{codec,vcs,demo,lib}.rs`, `glam-eval`, and `glam-cli` to typed `ObjTerm` (`term_uses_trait_bundle`, `push_term_reads`, `collect_term_trait_pfxs` match typed variants directly with zero prefix stripping).
5. **Final Gate Verified (`e70d152`):**
   - Hygiene grep: `0` production matches for `@new:`, `@with:`, `@match:`, `@using:`, `@bundle:`, `@bundle-var:`, `@infer`, `@auto`, `@prior.`, `@root.`, `@layer.`, `@meta:`, `"@root"`, `::Mk`; `0` `starts_with(':')`/`starts_with('@')` dispatch sites in `envelope.rs`, `resolve.rs`, `infer.rs`, `eval.rs`, `vcs.rs`.
   - `cargo fmt --check` and `cargo clippy --workspace --all-targets -- -D warnings`: 0 warnings, 0 errors.
   - `./scripts/check.sh --all-stress`: `166/166` fast tests + `11/11` stress tests PASS; warm `./scripts/check.sh` `fast_gate_s = 18.871 s <= 30.0 s`; `9/9` guardrails `[OK]` (`kernel_loc = 5,549 <= 5,550`, `doubling_ratio = 2.238x <= 2.6x`, `incremental_1k_ms = 4.090 ms <= 50.0 ms`).

---

## 4. Exit Criteria & Revisit Triggers

- **Zero stringly-typed sentinel prefixes anywhere in production code:** `grep` for `@new:`, `@with:`, `@match:`, `@using:`, `@bundle:`, `@bundle-var:`, `@infer`, `@auto`, `@prior.`, `@root.`, `@layer.`, `@meta:` in `crates/*/src/` returns **0 matches** (outside S-expr surface syntax documentation/tests).
- **Zero `starts_with(':')` or `starts_with('@')` dispatch logic** in `glam-obj/src/{envelope,resolve,infer}.rs`, `glam-eval/src/eval.rs`, or `glam-db/src/vcs.rs`.
- **No guardrail regression:** `fast_gate_s <= 30.0s` (`18.871s` warm), `kernel_loc <= 5550` (`5,549`), `doubling_ratio <= 2.6x` (`2.238x`), `incremental_1k_ms <= 50ms` (`4.090ms`), `#![forbid(unsafe_code)]`, zero 3rd-party deps in core 5 crates.
- **Revisit trigger:** If `ObjTerm` duplication of `Term`'s ~30 shared core variants becomes maintenance friction, evaluate extracting a small shared `CoreTermF<G, D, C>` / generic parameterization or keeping `ObjTerm` compact once Workstream A2 shrinks `Term`.
