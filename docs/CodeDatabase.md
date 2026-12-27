# `glam` AI-Native Code Database (Working Design)

This document captures the working design for `glam`'s content-addressed, database-first code representation, designed primarily for AI authoring and `O(change)` incremental tooling while preserving human comprehensibility.

---

## 1. Three-Plane Architecture

Rather than storing source in fragile text files parsed from scratch on every build, `glam` separates canonical semantics, human metadata/versioning, and interaction views into three clean planes:

### Plane 1: Immutable Content-Addressed Store (CAS, e.g., BLAKE3-256)
Five minimal node kinds:
1. **`SpecNode`**: Open object specification—ordered `ParentEdge`s (`Static` or `LateBound`, with `PathMap` and slot `Bindings`) and canonical slot clauses (`abstract`, `default`, `introduce`, `override`, `extend(SpecDelta)`, `replace`).
2. **`TermNode`**: Core QTT AST with explicit types, explicit `0`/`1`/`ω` multiplicities, explicit scoped slot references (`Self(depth, path)` / `Base(depth, path)`), and structured local binders.
   - *Alpha-equivalence & edit stability*: Local variable names are normalized (e.g., de Bruijn) when computing a closed slot body's content hash so local renaming never busts caches, while editable DB transactions can address local nodes by stable local IDs without index-shifting churn.
3. **`WitnessNode`**: Pinned kernel proof terms, SMT proof traces (LRAT/Alethe), or deterministic choice traces from non-deterministic proof/program search—keyed by `(GoalSemanticHash, CheckerVersion)` and decoupled from binary hashes.
4. **`ArtifactNode`**: Lazy Merkle `BlobRope` chunks and `DirNode` maps (directly mountable via FUSE).
5. **`FactNode` (Derived Memo Cache)**: Purely recomputable, shareable cache entries:
   - `Linearize(SpecHash) -> ResolvedSlotTable`
   - `TypeCheck(SlotBodyHash, FootprintInterfaceHashes) -> CheckedCoreTermHash`
   - `Eval(SlotCoreHash, FootprintImplHashes) -> FragOrValueHash`
   - `Verify(VCSemanticHash) -> Valid(WitnessHash)`

#### Two Retention Tiers (One Hash Space)
- **Durable Source & Witness Store**: `SpecNode`, `TermNode`, `BranchState`, and pinned `WitnessNode`s—small, deterministic, VCS/Git-syncable.
- **Evictable Cache & Artifact Store**: `FactNode` memo tables, derived `ArtifactNode`s, and unpinned solver caches—LRU-evictable, regenerable on demand, and shareable via remote build caches.

---

### Plane 2: Mutable Naming, Documentation & Branch Plane (Out-of-Band)
Human-facing aliases, docstrings, presentation hints, and branch pointers (`main`, `exp/rv64-taint`) live **outside** semantic hashes:
- Renaming a human alias, editing documentation, or changing syntax formatting **never alters a semantic hash or invalidates any build/proof cache**.
- Each branch commit is a compact Merkle root referencing `(RootSpecMap, DocTable, PinnedWitnesses, ParentCommits)`.

---

### Plane 3: AI & Human Interfaces (Queries, Browsing & Self-Documentation)

#### Structured Query & Browsing Interface (Iteration Speed First)
- **Structure & provenance queries**: Inspect resolved slots, C3 inheritance chains, and `abstract`/`default`/`introduce`/`override`/`extend`/`replace` history per path.
- **Footprint & blast-radius queries**: Inspect any slot's `InterfaceHash` / `ImplHash` read footprint, or compute the exact set of transitive dependents impacted by a proposed `replace`.
- **Verification & mutation-check queries**: List unfulfilled `abstract` slots, undischarged obligations, cached vs. stale VCs, Hoare contracts, and run first-class **law mutation checks** (verifying laws reject intentional mutations via constructor-built witnesses, cached per law).
- **Surgical lazy assembly & semantic diffs**: Assemble/disassemble a single function's `Fragment`, inspect section sizes/symbols, mount whole-system outputs via FUSE, or diff two `System` hashes semantically (changed contracts, invalidated proofs, changed output bytes).
- **Atomic `O(change)` & speculative transactions**: Submit typed `SpecDelta`s for instant incremental diagnostics; run multiple speculative branches concurrently on the immutable CAS with zero workspace contention.

#### Self-Documenting Object Conventions (Zero Cache Busting)
- Standard documentation and browsing conventions live in the **out-of-band metadata plane** (never altering `ImplHash` or busting binary/proof caches):
  - `doc.summary`, `doc.details`, `doc.invariants`, `doc.examples` attached per object or slot path.
  - Runnable `examples.*` / `checks.*` slices alongside definitions so both AI agents and humans can browse an object, inspect its contract, and run millisecond verification/disassembly slices in place.

#### Human Projections & Optional Round-Tripping
- **Readable projections**: Render any object or slice in concise human-friendly syntax (unambiguous short names, optional `c :=` / `&c` linear notation, collapsing unmodified inherited slots).
- **Optional editor round-tripping**: Humans can edit a projected view in an editor that parses local changes back into a typed DB transaction.

---

## 2. Distributed Sharing & Avoiding Hash Cascades

- **Zero random UUIDs**: All slot identities are deterministic structured paths (`List Segment`) scoped by `PathMap` and lexical depth—ensuring identical specs authored independently across projects hash identically and deduplicate cleanly.
- **Reference-propagated dependencies**: By declaring external libraries as `abstract` sub-objects wired at a top-level composition object (`System`), upgrading or overriding a shared library avoids Unison-style deep hash rewrites while `Hash(System)` cryptographically pins the full reproducible build.
