# `glam` AI-Native Code Database, Multi-Agent VCS & CLI Architecture

This document captures the architecture for `glam`'s content-addressed, database-first code representation, crypto-agile storage format, multi-agent transactional VCS model, and CLI/HTTP interfaces.

---

## 1. Three-Plane Architecture

Rather than storing source in text files parsed from scratch on every build, `glam` separates canonical immutable content, mutable project/draft refs, and derived/cached query surfaces into three planes:

### Plane 1: Immutable Content-Addressed Store (Crypto-Agile `CasEnvelope`)
Every `ContentHash` explicitly encodes its algorithm (`HashAlg::Blake3_256 = 0x01`, wire-encoded with algorithm ID + digest length—avoiding Git's SHA-1 migration pain). Every immutable CAS node is wrapped in a uniform **`CasEnvelope`**:

```text
CasEnvelope {
  kind:     NodeKind,          // Spec | Term | Witness | Artifact | Commit
  hash_alg: HashAlg,           // e.g., 0x01 = BLAKE3-256
  refs:     Vec<ContentHash>,  // Deduplicated outbound CAS dependencies
  body:     CanonicalBytes,    // References outbound nodes ONLY via `RefIdx(u32)` into `refs`
}
```

Separating `refs` from `body` gives three structural wins:
- **Zero-parse hash algorithm migration**: Re-hashing under a new algorithm walks bottom-up, maps `refs[i] -> new_hash`, and re-hashes `(kind, refs, body)` without parsing `body`.
- **Zero-parse GC & network wavefronts**: Reachability marking, topological bundle export, and batched fetches inspect `envelope.refs` in `O(1)` without deserializing ASTs.
- **Compact deduplication**: Repeated references inside a node are stored once in `refs` and addressed by compact `RefIdx(u32)` indices.

Five immutable node kinds + derived memo cache:
1. **`SpecNode`**: Unified prefix-object specification (`ParentEdge`s, 7-form slot clauses including non-monotonic `remove`/`remove-tree`, open `:data`/`:struct` schemas, `SpecDelta` parent edits, greedy `PathMap` / split `EdgeMap`). **`SpecHash` wraps `ContentHash` directly (`SpecHash == SpecNode::to_envelope(alg).content_hash()`)**, so there is a single crypto-agile identity per `SpecNode` across `glam-obj`, `glam-db`, CLI `@<alg>:<hex>` specifiers, and `/v1/cas/<alg>/<hex>` with zero translation table and 100% zero-parse import/pull/rehash. **Documentation (`*.META.doc.*`) and renderable views (`*.META.view.*`) live directly as typed QTT slots on assembly objects**—inheritable, live-computed from `final` object slots, exported automatically, and zero-cost for verification/binary caches because unrelated slots exclude `META.doc.*`/`META.view.*` from their read footprints.
2. **`TermNode`**: Core QTT AST with explicit types, `0`/`1`/`ω` multiplicities, and alpha-normalized de Bruijn hashing.
3. **`WitnessNode`**: Pinned kernel proof terms, SMT proof traces (LRAT/Alethe), or deterministic search choice traces—keyed by `(GoalHash, CheckerVersion)`, decoupled from binary hashes.
4. **`ArtifactNode`**: Lazy Merkle `BlobRope` chunks and `DirNode` maps (large `> 64 KB` chunks stored as lock-free loose files under `$GLAM_HOME/blobs/<aa>/<hex>`).
5. **`CommitNode`**: First-class immutable VCS commit combining a snapshot (`root_spec`), structural patch (`delta: Option<SpecDelta>`), exact read/write footprints (`read_set`, `write_set`), pinned `witnesses`, optional logical `change_id`, and provenance (`parents`, `author`, `message`).
6. **`FactNode` (Derived Memo Cache)**: Recomputable, evictable cache entries—per-layer QTT typecheck verdicts, `GoalHash` proof certificates (with explicit `VerificationStatus`), localized law mutation verdicts, cached resolved object summaries, and a derived **Discovery Index** (indexing `META.doc.*` summaries/tags, slot paths, and contracts for fast search).

#### Two Retention Tiers
- **Durable Tier (`$GLAM_HOME/durable.sqlite`, WAL)**: `CasEnvelope`s (`Spec`, `Term`, `Witness`, `Commit`), `refs`, `remotes`, and `remote_refs`—never auto-evicted.
- **Evictable Cache Tier (`$GLAM_HOME/cache.sqlite`, WAL + `$GLAM_HOME/blobs/`)**: `typecheck_facts`, `proof_certs`, `law_mutations`, `resolved_cache`, `discovery_index`, and `artifact_blobs`—safe to inspect (`glam cache stats`), selectively prune (`glam cache gc --keep-proofs`), or wipe completely at any time.

---

### Plane 2: Unified `$GLAM_HOME`, Future `glam fuse`, & Multi-Agent Transactional VCS

- **Unified `$GLAM_HOME` (No hidden `.glam/` or empty project directories)**:
  - Location precedence: `--home <PATH>` CLI flag > `$GLAM_HOME` env var > default `~/.glam`.
  - Projects live natively inside `$GLAM_HOME` as named roots (`main`, `rv64-os`, `user`, etc.), addressed via `-p <project>` (default `$GLAM_PROJECT` or `main`) or inside `glam shell`—maximizing cross-project CAS & proof deduplication with zero empty folders.
  - When a directory representation is needed:
    - **Now**: `glam extract -p <project> -o ./out` materializes a pure, reproducible Merkle `Dir` snapshot (binaries + verified proof sidecars).
    - **Later**: `glam fuse -p <project> ./mnt` mounts a live lazy FUSE filesystem over the project (including optional editable projections wired back into transactional draft edits).
- **Two Explicit Evaluation Contexts (`<user>` + `<project>` composition) & Multi-Layer CLI Flavors**:
  - **Pure Assembly Context (`<project>/<ref>`)**: Used by `check`, `verify`, `extract` (default slot `asm.result`, overridable via `--target <slot>`), `export`, and hashing. Strictly pure—never reads the user profile, guaranteeing bit-for-bit reproducible artifacts.
  - **Interactive/Tooling Context (`Compose(project, <user>/head)`)**: Used by `view`, `serve`, `shell`, and custom CLI macros (`glam :<macro>`). Selected via `-u`/`--user <SPEC>` > `$GLAM_USER` > default `user`; `<user>/head` is an ordinary versioned object in `$GLAM_HOME` using the dedicated `conf.*` namespace (`conf.cli.<macro>`, `conf.view.*`, `conf.shell.*`), disabled cleanly via `--pure` / `--no-user`.
  - **Uniform Composable Multi-Layer CLI Flavors**: Both `-p <spec>` (assembly layers) and `-u <spec>` (configuration layers) accept the exact same uniform specifier grammar—no separate asymmetric `-e` flag needed:
    1. Local ref: `<project>` or `<project>/<ref>`
    2. Content hash: `@<alg>:<hex>` (explicit algorithm required, e.g. `@blake3-256:<64-hex>`)
    3. Remote ref URL: `http://...` / `https://...` (e.g., `https://.../v1/refs/<proj>/<ref>`)
    4. Local `.glam` file: `./path.glam` or `file:///...`
    5. Inline S-expression: recognized either by leading `(` or explicit `glam:(...)` URI prefix (e.g., `glam -p rv64-app -p mod-align32 -p '(:override app.exit_code = 7u32)' extract`, or `glam -u user -u 'glam:(:override conf.cli.v = "view --src")' :v`)
    Repeated `-p` or `-u` layers compose left-to-right (rightmost layer wins via C3 / sequential parent layering) into an **anonymous ephemeral `SpecNode`** on the fly. Ephemeral composites do not clutter named `refs` and are reclaimable by `glam gc`, while still populating and hitting `cache.sqlite` via their per-layer semantic hashes.

#### Multi-Agent Transactional VCS (CAS DAG + Structural `SpecDelta` Commutation + Read-Set OCC)
Rather than unchecked headless pointer swaps (which silently clobber concurrent edits) or fragile line-based text merges (which miss semantic interface breakage), `glam` combines:
1. **Unified `refs` table (`Head | Tag | Draft | RemoteTracking`)**: Agents work on cheap named draft refs (`<project>/wip/<name>`) recording `base_commit` and optional logical `change_id`—visible in `glam serve`, safe from GC, zero file copies.
2. **Lock-free preparation + microsecond `BEGIN IMMEDIATE` CAS**: Heavy checking, verification, and mutation testing execute completely lock-free against immutable WAL snapshots; only ref validation and atomic pointer swaps acquire the SQLite write lock.
3. **Three-Tier `glam land <draft> --into <target>`**:
   - **Fast-Forward CAS** (`target_head == base_commit`): Swap ref immediately inside `BEGIN IMMEDIATE` and refresh `discovery_index`.
   - **Tier 1 — Disjoint Structural & Semantic Commutation**: If `writes(intervening) ∩ writes(draft) == ∅` (recursing cleanly through `extend` on disjoint sub-slots while flagging `remove-tree` ancestor/descendant collisions) **and** symmetric read footprints are untouched (`R(draft) ∩ W(intervening) == ∅` and `W(draft) ∩ R(intervening) == ∅`), replay `draft.delta` onto `target_head`, reuse 100% of cached checks/proofs, CAS-swap `target_head`, and refresh `discovery_index`.
   - **Tier 2 — Structurally Disjoint, Semantically Affected (Incremental Re-Verify)**: If a dependency in either read-set changed (e.g., `abi.stack_align` changed `16 -> 32` while Agent B edited `fn_bar`, or Agent B modified a slot inside a concurrent `*.META.proof.*` `eval_cone`), release the write lock, replay `draft.delta` onto `target_head`, and re-check QTT types + re-verify any affected `*.META.proof.*` obligations—landing on success or aborting with the exact changed dependency and failed check/VC.
   - **Tier 3 — True Write-Write Conflict**: Never silently clobber or inject text conflict markers. Abort cleanly with a structured 3-way object diff `(base, ours, theirs)`.

---

### Plane 3: AI & Human Interfaces (CLI, Interactive `glam shell` & `glam serve`)

- **Structured CLI (`glam`)**: `init`, `project`, `draft`, `edit`, `tx`, `land`, `check`, `eval`, `verify`, `mutate`, `view`, `query` (`slots`/`mro`/`footprint`/`blast`/`search`/`spec-hash`), `diff` (semantic classification: doc/view vs. impl vs. interface), `extract`, `export`, `import`, `remote`, `pull`, `cache stats|clear|gc`, `:<macro>`, `shell`, and `serve`.
- **Concurrent `glam serve`**: Lightweight zero-dependency stdlib HTTP server reading live `$GLAM_HOME` via SQLite WAL:
  - **Human Browser UI**: `/` (projects), `/p/<project>/<ref>` (rendered object browser with sandboxed iframe CSP for custom `META.view.html`), and `/cache` (cache spend dashboard).
  - **Versioned System API (`/v1/...`)**:
    - `GET /v1/projects` — discoverable exposed projects & refs.
    - `GET /v1/refs/<project>/<ref>` — resolves a mutable remote ref/tag with `ETag` + `If-None-Match` (`304 Not Modified`) for cheap staleness checks.
    - `GET /v1/cas/<alg>/<hex>` — canonical immutable `CasEnvelope` fetch (`Cache-Control: public, max-age=31536000, immutable`).
    - `GET /v1/bundle/<alg>/<hex>` — streaming cacheable `glam-bundle-v1` closure.

---

## 2. Storage Abstraction, Interchange Bundles & Network Sync

- **Implementation-specific storage behind `StorageBackend`**:
  - Primary local backend: **SQLite WAL** (`durable.sqlite` + `cache.sqlite`, `busy_timeout = 5000ms`) for true **multi-process concurrent readers + serialized ACID writers** with zero custom lockfiles, paired with lock-free atomic loose files under `blobs/` for `> 64 KB` binary chunks.
  - The 5 core crates (`glam-hash`, `glam-kernel`, `glam-obj`, `glam-eval`, `glam-verify`) stay zero-dependency; `glam-solver` isolates `rustsat`/`rustsat-cadical` and `glam-db` isolates `rusqlite` (`bundled`).
- **Versioned interchange format (`glam-bundle-v1`)**:
  - Streaming, `HashAlg`-tagged, BLAKE3-verified archive carrying `CasEnvelope`s in topological leaf-first order plus optional proof certificates and ref hints.
  - **Verify proofs by default on import**: Eagerly re-verifies imported VCs/certificates (`VerificationStatus::VerifiedLocally`). Explicit opt-ins: `--lazy-proofs` (`UnverifiedCandidate`, checked before use) and `--trust-proofs` (`TrustedExternally`, ready for future PKI-signed CA bundles).
- **Interactive Networked Fetch (`glam pull`)**:
  - Resolves named remote tags via `GET /v1/refs/<project>/<ref>` (caching `ETag` in `remote_refs` for `glam remote status`), then executes BFS wavefront pipelined `GET /v1/cas/<alg>/<hex>` requests only for envelopes missing from local `durable.sqlite`.
