# Plan: Safe Packed Little-Endian `FlatSlab` & Pluggable `BytesCodec` for `ArrayBuf`

- **Date:** 2026-12-30 *(audited, refreshed, and Phase F1 completed 2027-01-01)*
- **Status:** Phase F1 Completed & Retired to `docs/DataAndAcceleration.md` (Phase F2 pure-`glam` verified `BytesCodec` bridge / GPU `Std430` alignment deferred as an additive Phase 6 two-way door)
- **Primary Files:** `crates/glam-eval/src/value.rs`, `crates/glam-eval/src/eval.rs`, `crates/glam-eval/src/arena.rs`, `crates/glam-eval/src/artifact.rs`
- **Core Constraints:** `#![forbid(unsafe_code)]`, zero third-party deps in `glam-eval`, **`0` kernel LOC change**, `AUD-067` representation-independent `PartialEq`/`content_hash`, `R2-S3-11`/`R4-S3-03` bounded `O(N)` symbolic accounting, `1T == 4T` determinism, zero regressions in `./scripts/check.sh --all-stress`.

---

## 1. Problem Statement & Post-Desugaring Audit

Currently, `crates/glam-eval/src/value.rs` represents unboxed runtime arrays via an ad hoc per-type enum:

```rust
pub enum ArrayBuf {
    U8(Vec<u8>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    Generic {
        items: Vec<Value>,
        sym_nodes: usize,
        has_nested_array: bool,
    },
}
```

### Audit Findings (Cleanup vs. Original 2026-12-30 Draft)
1. **No kernel `Record` type anymore:** Canonical Record Desugaring (`de79269`) removed `Term::RecordTy`/`RecordVal`/`Proj` and `Value::Record` completely—every `:Record` and `:struct` is now a single-constructor `Value::Data { data_name, ctor_idx: 0, fields }`. The old draft's `FlatLayout::Record` variant is vestigial and removed; `FlatLayout::Data` with `tag_bytes = 0` covers all flat structs/records with zero tag overhead, while `tag_bytes = 1 | 2` covers multi-constructor flat enums.
2. **Missing `FlatLayout::Erased` (`stride = 0`):** `glam-kernel`'s `is_flat_in_ctx` (`check.rs:866-873`) marks `Eq`, `IsFlat`, `Prop`-inductives, and `Usage::Zero` `Sigma` halves as `:IsFlat`, and `ErasedIr` lowers them to `Value::Erased`. Including `FlatLayout::Erased` (`stride = 0`) ensures proof-carrying `Fin`/`Range` `Sigma` arrays (`Pair(Int(U64), Erased)`) pack at exact 8 bytes/element with zero proof overhead.
3. **No runtime `Term` type arg (`spine[0]`):** After `ErasedIr` (`eae7764`), `array_tabulate`/`array_map`'s type parameter is statically erased to `IrId::ERASED`. Homogeneous multi-constructor flat `Data` layouts (e.g., `Option U64` where elements span multiple `ctor_idx`es) are inferred directly in a single `O(n)` pass during `ArrayBuf::from_values` (no extra runtime type descriptors required; `set_in_place` cleanly falls back to `Generic` only if an unseen wider variant is later written).
4. **Preserve audit invariants (`AUD-067`, `R2-S3-11`, `R4-S3-03`, `artifact.rs`):**
   - `ArrayBuf::Generic` must retain its `{ items, sym_nodes, has_nested_array }` bounded DAG metadata (not bare `Generic(Vec<Value>)`).
   - `Value::encode_hash` must continue hashing `Flat` and `Generic` with the exact same `VAL_TAG_*` logical stream (`AUD-067`: `hash(Flat(xs)) == hash(Generic(xs))`) via a zero-allocation byte-slice walker directly over `FlatSlab::data`.
   - Update `crates/glam-eval/src/artifact.rs` (`drop_values_and_dirs`) alongside `value.rs`, `eval.rs`, and `arena.rs`.

### Remaining Motivation
1. **Eliminate per-type enum explosion:** Cover all 8 `IntKind`s (`U8..I64`), `Bool`, `Unit`, `Erased`, flat `Pair` (including `Fin`/`Range`), flat single- & multi-ctor `Data` (covering all desugared `:Record`/`:struct`s like `AoS3`), and nested fixed flat arrays in 2 variants instead of dozens.
2. **`O(1)` byte-slab interop & `0` symbolic arena overhead:** `array_u32_to_bytes_le` slices/moves `FlatSlab::data` directly when `layout == Int(U32)`, and `symbolic_node_count` is `0` for every `ArrayBuf::Flat(_)`.
3. **Generalize to a `BytesCodec` boundary:** Factor encoding/decoding/hashing behind a clean `FlatCodec` (`BytesCodec`) interface with a canonical packed little-endian default codec, leaving a direct seam for alternative wire/GPU codecs (big-endian, bit-packed, `std430` aligned, or user-verified `glam` `Bytes` codecs).

---

## 2. Proposed Design: `ArrayBuf::{Flat(FlatSlab), Generic { .. }}` + `FlatCodec`

```rust
pub enum ArrayBuf {
    Flat(FlatSlab),
    Generic {
        items: Vec<Value>,
        sym_nodes: usize,
        has_nested_array: bool,
    },
}
```

### 2.1 Pluggable `FlatCodec` Boundary + Default `CanonicalFlatCodec` (`FlatLayout`)

Factor byte-level element serialization behind a clean, `#![forbid(unsafe_code)]` codec abstraction:

```rust
/// Safe byte-level element codec for fixed-stride contiguous `FlatSlab` arrays.
pub trait BytesCodec: fmt::Debug + Send + Sync {
    /// Fixed byte stride per element (0 for `Unit`/`Erased`).
    fn stride(&self) -> usize;
    /// Encode `val` into `dst` (`dst.len() == self.stride()`); returns `false` on shape/type mismatch.
    fn encode_into(&self, val: &Value, dst: &mut [u8]) -> bool;
    /// Decode one logical `Value` from `src` (`src.len() == self.stride()`).
    fn decode_from(&self, src: &[u8]) -> Value;
    /// Stream exact `AUD-067` canonical `Value` hash directly from `src` (zero `Value` allocations!).
    fn encode_hash_item(&self, src: &[u8], h: &mut CanonicalHasher);
}
```

The **default data codec** is `FlatLayout` (canonical packed little-endian, matching `glam-kernel`'s `is_flat_in_ctx` one-to-one with zero vestigial `Record` variant):

```rust
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum FlatLayout {
    Erased,                       // stride = 0 (`Prop` / `Eq` / `IsFlat` / erased `Sigma` half)
    Unit,                         // stride = 0
    Bool,                         // stride = 1 (`0x00 | 0x01`)
    Int(IntKind),                 // stride = 1 | 2 | 4 | 8 (little-endian two's complement)
    Pair {
        stride: usize,
        fst: Box<FlatLayout>,
        snd: Box<FlatLayout>,
    },
    /// Flat non-recursive `Value::Data` (covers BOTH desugared `:Record`/`:struct` with
    /// `tag_bytes = 0` AND multi-ctor flat enums with `tag_bytes = 1 | 2` + zero-padded tail).
    Data {
        data_name: String,
        stride: usize,
        tag_bytes: usize,         // 0 for single-ctor structs/wrappers, 1 (<=256) or 2 (<=65536)
        /// Sorted `(ctor_idx, field_layouts)` entries observed for this `Data` family.
        variants: Vec<(usize, Vec<FlatLayout>)>,
    },
    /// Fixed-length nested flat array (e.g., `Array 4 U32` inside a flat struct).
    FixedArray {
        elem: Box<FlatLayout>,
        len: usize,
        stride: usize,
    },
}

#[derive(Clone, Debug)]
pub struct FlatSlab {
    /// Active byte codec (Phase F1 defaults to `FlatCodec::Canonical(Arc<FlatLayout>)`;
    /// cleanly extensible to `Custom(Arc<dyn BytesCodec>)` without changing `ArrayBuf`!).
    pub codec: FlatCodec,
    pub len: usize,
    /// Packed deterministic bytes (`data.len() == len * codec.stride()`).
    pub data: Vec<u8>,
}
```

### 2.2 Why Safe Byte-Codec (`from_le_bytes` / `to_le_bytes`) + `FlatCodec`?
- **100% `#![forbid(unsafe_code)]`:** Only safe slice indexing + `u16`/`u32`/`u64::from_le_bytes` / `to_le_bytes`. LLVM compiles fixed-stride little-endian loads/stores down to single instructions on x86-64/ARM64/RISC-V.
- **Zero uninitialized padding & deterministic hashes:** Unused variant tail bytes are explicitly zeroed on encode; `encode_hash_item` streams exact `VAL_TAG_*` tokens directly from `data` without heap-allocating `Value`s, preserving `AUD-067` (`hash(Flat) == hash(Generic)`) for every type and for empty arrays.
- **`O(1)` byte-view fast path:** `FlatSlab::as_canonical_u32_bytes()` / `as_flat_bytes(&FlatLayout::Int(IntKind::U32))` turns `array_u32_to_bytes_le` into a single slice copy/move of `slab.data`.
- **Clean codec extensibility:** Keeping `FlatCodec::Canonical(Arc<FlatLayout>)` (zero vtable indirection on the hot default path) alongside an optional `FlatCodec::Custom(Arc<dyn BytesCodec>)` (or future `glam`-defined verified `BytesCodec` bridge) lets custom packed/aligned/wire codecs plug straight into `FlatSlab` without re-expanding `ArrayBuf`.

---

## 3. Concrete Implementation Phases

### Phase F1 — `FlatLayout`, `BytesCodec`, & `FlatSlab` Refactor in `glam-eval` (`0` kernel LOC) — **COMPLETED**
1. **Implemented `BytesCodec`, `FlatLayout`, `FlatCodec`, and `FlatSlab` in `crates/glam-eval/src/value.rs`:**
   - Covered `Erased`, `Unit`, `Bool`, all 8 `IntKind`s (with exact signed normalization on `I8`/`I16`/`I32`/`I64`), `Pair` (packing `Fin`/`Range` `Pair(U64, Erased)` to 8 B/elem), single- & multi-ctor `Data` (covering all canonical desugared `:Record`/`:struct`s with `tag_bytes = 0`, and multi-ctor enums with `tag_bytes = 1 | 2` + canonical zero-filled tail bytes), and nested `FixedArray`.
   - Enforced `MAX_FLAT_LAYOUT_DEPTH = 8`, `MAX_FLAT_LOGICAL_NODES = 64`, `MAX_FLAT_DATA_VARIANTS = 64`, `MAX_FLAT_STRIDE = 65_536`, and `MAX_FLAT_SLAB_BYTES = 256 MiB` so recursive encode/decode/hash/drop stay strictly `O(1)` stack and flattening never erases `Arc` DAG sharing on deep/zero-stride structures (`dag40`, `dag1000`, `Array N (Array M Unit)`).
   - Replaced `ArrayBuf::{U8, U32, I32, U64, Generic}` with `ArrayBuf::{Flat(FlatSlab), Generic { items, sym_nodes, has_nested_array }}`, with atomic `FlatSlab::set_in_place` (stack-buffered for `stride <= 64` so layout-mismatch promotion to `Generic` never corrupts slab bytes), zero-alloc `encode_hash_item` preserving `AUD-067` `Flat == Generic` equality & `content_hash`, and `as_flat_bytes` fast accessor.
2. **Updated `crates/glam-eval/src/{eval,arena,lib}.rs` (`artifact.rs` & `Drop` already `O(1)`):**
   - `eval.rs`: simplified `ArrayU32ToBytesLe` to copy `slab.data` directly via `as_flat_bytes(&FlatLayout::Int(IntKind::U32))`.
   - `arena.rs`: collapsed per-scalar arms to `ArrayBuf::Flat(_) => {}` (`0` symbolic nodes for all flat arrays).
   - `lib.rs` & `refines_view_stress.rs`: added unit coverage across all 8 `IntKind`s, `Erased`/`Unit`/`Bool`, `Fin`/`Range`, `AoS3`, multi-ctor shrink-overwrite zero-padding, nested `FixedArray`, zero-stride compression bombs, pluggable `BigEndianU32Codec` (`AUD-067` parity), and end-to-end `Array 64 InsnRec` (`64 × 7 = 448 B`, `0` symbolic nodes) verification in Stressor 7.
3. **Verified:** `0` kernel LOC added (`kernel_loc = 6013`), `230/230` fast tests, `18/18` stress tests, and `9/9` guardrails green.

### Phase F2 (Future / Additive) — Pure-`glam` Verified `BytesCodec` Bridge & GPU Alignment Modes
- Add a pure-`glam` second-class `BytesCodec` trait bundle (`stride`, `encode`, `decode`, `law_len`, `law_roundtrip`) in `stdlib/` and optional `AlignMode::{Packed, Std430}` / `Endian::{Little, Big}` on `FlatLayout` when Phase 6 SIMD/GPGPU or custom wire-format arrays demand it.

---

## 4. Rationale & Revisit Triggers
- **Why packed little-endian default (`alignment = 1`)?** Canonical, padding-free across architectures under `#![forbid(unsafe_code)]`, directly matches `array_u32_to_bytes_le`, and prevents uninitialized padding leakage.
- **Revisit triggers:**
  1. **GPU / SIMD alignment (Phase 6):** Add `AlignMode::Std430` (explicit zero-filled padding) as a `FlatCodec` mode rather than changing the packed default.
  2. **Zero-copy sub-slices / strided column views:** Upgrade `FlatSlab::data` from `Vec<u8>` to `Arc<Vec<u8>>` + `(byte_offset, len)` with `Arc::make_mut` for linear `set_in_place`.
  3. **Hot-loop decode overhead:** Add direct `FlatSlab` primitive column combinators if `get()` decoding flat structs dominates profiles before Phase 6 JIT lands.
