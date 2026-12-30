# Plan: Safe Packed Little-Endian `FlatSlab` Byte-Codec for `ArrayBuf`

- **Date:** 2026-12-30
- **Status:** Queued (execute during or right after Pre-Phase-5 Audit; clean standalone refactor in `glam-eval`)
- **Primary Files:** `crates/glam-eval/src/value.rs`, `crates/glam-eval/src/eval.rs`, `crates/glam-eval/src/arena.rs`
- **Core Constraints:** `#![forbid(unsafe_code)]`, zero third-party deps in `glam-eval`, `0` kernel LOC change, `1T == 4T` bit-identical hashes, zero regressions in `./scripts/check.sh --all-stress`.

---

## 1. Problem Statement & Motivation

Currently, `crates/glam-eval/src/value.rs` represents unboxed runtime arrays via an ad hoc per-type enum:

```rust
pub enum ArrayBuf {
    U8(Vec<u8>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    Generic(Vec<Value>),
}
```

This started as a fast Phase 1 prototype (`U8`/`U32`/`U64`), then grew `I32` in Phase 4.5e when Stressor 6 (`SoA3`) needed signed immediates. Keeping per-type enum variants has four clear downsides:
1. **Combinatorial explosion:** Covering all 8 integer widths (`U8..I64`), `Bool`, `Unit`, flat `:struct` records (e.g., `AoS` instructions), flat non-recursive `:data` enums, and fixed-size nested arrays would explode match arms across `get`, `set_in_place`, `from_values`, `encode_hash`, `symbolic_node_count`, and `array_*_to_bytes_le`.
2. **Silent boxing fallback:** Any flat struct (`AoS3`), `U16`/`I8`/`I16`/`I64`, or `Bool` array silently falls back to `ArrayBuf::Generic(Vec<Value>)`, allocating heap `Value` trees and counting against symbolic arena nodes even though `glam-kernel` already proved `(:IsFlat T)`.
3. **Redundant serialization:** Operations like `array_u32_to_bytes_le` (`crates/glam-eval/src/eval.rs:1141`) and `Value::content_hash` (`value.rs:299`) loop element-by-element converting host-endian `Vec<T>` back into little-endian bytes.
4. **Misalignment with future JIT/SIMD/GPGPU:** GPU/SIMD buffers require a uniform contiguous byte slab with a known, deterministic element stride and field-offset layout—not Rust-enum-wrapped `Vec<T>`s.

---

## 2. Proposed Design: `ArrayBuf::{Flat(FlatSlab), Generic(Vec<Value>)}`

Replace the 5-variant enum with just **2 variants**:

```rust
pub enum ArrayBuf {
    Flat(FlatSlab),
    Generic(Vec<Value>),
}
```

### 2.1 Canonical Safe Packed Little-Endian `FlatLayout` + `FlatSlab`

```rust
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum FlatLayout {
    Unit,                         // stride = 0
    Bool,                         // stride = 1 (0x00 | 0x01)
    Int(IntKind),                 // stride = 1 | 2 | 4 | 8 (little-endian two's complement)
    Pair(Box<FlatLayout>, Box<FlatLayout>),
    Record {
        stride: usize,
        fields: Vec<(String, usize, FlatLayout)>, // (field_name, byte_offset, layout)
    },
    /// Flat non-recursive `DataTy` with known fixed max payload stride.
    /// Encoded as `[tag_u8 (or tag_u16), payload_bytes..., zero_pad_to_max_payload]`.
    FlatData {
        data_name: String,
        stride: usize,
        tag_bytes: usize,         // 1 for <= 256 ctors, 2 for <= 65536
        /// Payload layouts per ctor index, each with precomputed field offsets
        /// (populated from the resolved `DataTy` schema or inferred homogeneously).
        variants: Vec<Vec<(usize, FlatLayout)>>,
    },
    /// Fixed-length nested flat array (e.g., `Array 4 U32` inside a flat struct).
    FixedArray {
        elem: Box<FlatLayout>,
        len: usize,
        stride: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlatSlab {
    pub layout: Arc<FlatLayout>,
    pub len: usize,
    /// Packed canonical little-endian bytes (`data.len() == len * layout.stride()`).
    pub data: Vec<u8>,
}
```

### 2.2 Why Safe Byte-Codec (`from_le_bytes` / `to_le_bytes`) Instead of `unsafe` Transmute?
- **100% `#![forbid(unsafe_code)]`:** Uses only safe slice indexing plus `u16/u32/u64::from_le_bytes` and `to_le_bytes`. LLVM compiles fixed-stride `from_le_bytes` on little-endian x86-64/ARM64/RISC-V down to a single unaligned load instruction with zero runtime overhead.
- **Zero host-endianness dependence & zero uninitialized padding:** Every byte in `FlatSlab::data` is deterministically defined (canonical packed little-endian, explicit zero-fill for shorter enum variant tails), eliminating uninitialized-memory hash divergence or UB.
- **`O(1)` canonical hashing & byte extraction:**
  - `array_u32_to_bytes_le` (and generalized `array_flat_to_bytes_le` later) becomes an `O(1)` `slab.data` move/clone when `layout == FlatLayout::Int(IntKind::U32)`!
  - `symbolic_node_count` (`arena.rs`) stays `0` for **every** `ArrayBuf::Flat(_)` — including unboxed `AoS` structs, all 8 integer widths, `Bool`, and flat enums!

### 2.3 Canonical `PartialEq` & `content_hash` Invariant (Critical Subtlety)
An `ArrayBuf::Flat` and an `ArrayBuf::Generic` holding the exact same logical sequence of `Value`s (including empty arrays `len == 0`) MUST never silently disagree on equality or content hashing:
- **Empty arrays (`len == 0`):** Normalize empty `ArrayBuf::from_values(vec![])` consistently (or encode empty arrays with one canonical hash tag regardless of `Flat` vs `Generic` representation).
- **Non-empty arrays:** Either ensure `Value::encode_hash` hashes a canonical logical representation independent of `Flat` vs `Generic` *or* guarantee `FlatSlab` is always chosen deterministically whenever all elements share an inferable `FlatLayout` (and `set_in_place` either matches the `FlatLayout` or promotes cleanly while preserving identical logical hash/equality).
  - **Recommended:** Keep `FlatSlab` deterministic for all inferable flat values **and** verify via property tests that `hash(Flat(xs)) == hash(Generic(xs))` (or make `ArrayBuf::encode_hash` commit to `(len, layout_tag, data)` only when `Flat` is strictly canonical for that element type and never constructible as `Generic` for the same element types). Let's verify which yields faster bulk hashing with zero possibility of representation skew:
    - If `Value::encode_hash` hashes flat scalars/structs identically to their `Value` sequence **OR** if `from_values` is the sole constructor and `set_in_place` checks layout compatibility, we must still handle empty arrays (`[]`) and heterogeneous arrays. Checking `FlatLayout` equivalence in `PartialEq` + canonicalizing `len == 0` guarantees zero `PartialEq`/`Hash` discrepancy while keeping `O(n_bytes)` single-pass BLAKE3 hashing on `FlatSlab::data` for large flat arrays!

### 2.4 Layout Inference & Schema Guidance
1. **Zero-schema fast inference (`FlatLayout::infer_from_value`):** Works immediately for `Unit`, `Bool`, all 8 `IntKind`s, `Pair`, `Record` (with fixed field names/order), nested homogeneous `Array(Flat(_))`, and single-ctor flat `Data` (e.g., `Reg5`, `Imm12`, `Qty` wrappers!).
2. **Optional resolved-schema guidance (Phase 2 of this plan / additive):** For multi-constructor flat `DataTy` enums (e.g., `Option U32` where element 0 is `None` and element 1 is `Some 42`), pass the resolved `Term` element type from `array_tabulate`/`array_map` (`spine[0]`) when available so `FlatSlab` knows all constructors' max stride up front without falling back to `Generic`.

---

## 3. Concrete Implementation Steps

1. **Define `FlatLayout` & `FlatSlab` in `crates/glam-eval/src/value.rs`:**
   - Implement `stride(&self) -> usize`, `encode_into(&self, val: &Value, dst: &mut [u8]) -> bool`, `decode_from(&self, src: &[u8]) -> Value`, and `infer_from_value(val: &Value) -> Option<FlatLayout>`.
   - Replace `ArrayBuf::{U8, U32, I32, U64, Generic}` with `ArrayBuf::{Flat(FlatSlab), Generic(Vec<Value>)}`.
   - Implement `len`, `is_empty`, `get`, `set_in_place` (fast path writes directly into `&mut data[off..off+stride]`, fallback promotes to `Generic` only on layout mismatch), and `from_values`.
   - Add zero-copy/fast-slice helper `as_flat_bytes(&self, expected: &FlatLayout) -> Option<&[u8]>` and `into_flat_bytes`.
2. **Update `crates/glam-eval/src/eval.rs` & `crates/glam-eval/src/arena.rs`:**
   - Simplify `array_u32_to_bytes_le` (`eval.rs:1141`) to move/slice `FlatSlab::data` directly when `layout == FlatLayout::Int(IntKind::U32)`.
   - Simplify `symbolic_node_count` (`arena.rs:126`) to `ArrayBuf::Flat(_) => 0`.
   - Check `parallel_map` / `parallel_reduce` / `parallel_scan` (`eval.rs:1389..1510`) to ensure `FlatSlab` slices decode cleanly across worker threads with zero lock contention.
3. **Optional schema-guided multi-ctor `FlatData` construction:**
   - Wire `eval.rs`'s `array_tabulate` (`spine[0]`) and `array_map` (`spine[1]`) element-type argument into `FlatLayout::from_type(ty, resolved)` when `ty` is a closed flat `DataTy`, enabling unboxed arrays of multi-variant flat enums (e.g., `Array n (Option U64)`).
4. **Tests & Verification:**
   - Unit tests for all 8 `IntKind`s (including negative `I8`/`I16`/`I32`/`I64` sign-extension roundtrips), `Unit`, `Bool`, nested flat `Record`s (like `AoS3`), nested `Pair`s, single-ctor and multi-ctor `FlatData`, nested `FixedArray`, empty arrays, and `set_in_place` both matching and mismatching layouts.
   - Property/invariant tests verifying `get(i)` matches `Generic`, `PartialEq` symmetry across `Flat` vs `Generic`, `1T == 4T` BLAKE3 hash parity, and `symbolic_node_count == 0` for all `FlatSlab`s.
   - Run `./scripts/check.sh --all-stress` and compare `eval` throughput + peak RSS on Stressor 6 (`AoS`/`SoA`/`Packed`) and `spike2` benchmarks in `results/metrics.sqlite`.

---

## 4. Rationale & Revisit Triggers

- **Why packed stride (alignment = 1) now?** Guarantees a single canonical, padding-free wire/hash format across all host architectures under `#![forbid(unsafe_code)]`, and avoids padding-byte leakage in hashes.
- **Revisit Triggers (change this design if any of these occur):**
  1. **SIMD / GPGPU Alignment Requirements (Phase 6):** If a native JIT or Vulkan/WGPU/CUDA backend requires 4/8/16-byte aligned struct fields (`std140`/`std430`/C-ABI layout), add an explicit `AlignMode::{Packed, Std430}` parameter to `FlatLayout` (with canonical zero-filled padding bytes) rather than breaking packed wire compatibility.
  2. **Zero-Copy Sub-Slices / Column Views:** If large arrays frequently take read-only sub-slices or strided column views, replace `data: Vec<u8>` with `Arc<Vec<u8>>` + `byte_offset` + `len` (preserving Copy-on-Write / unique-ref `Arc::make_mut` for `O(1)` linear `set_in_place`).
  3. **Hot-Loop `Value` Boxing Overhead:** If `get()` decoding a flat struct back into `Value::Record` dominates CPU profiles before Phase 6 JIT lands, add specialized `FlatSlab` bulk combinators (e.g., direct primitive column scan/reduce) without re-expanding the `ArrayBuf` enum.
