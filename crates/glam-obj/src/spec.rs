//! Unified open prefix-object specifications (`SpecNode`), parent edges (static & late-bound
//! with relative lexical `depth` and `EdgeMap`), 7-form conflict lattice (including non-monotonic
//! `Remove` / `RemoveTree`), open `:data` / `:struct` schema bodies, `SpecDelta`, and `SpecStore`.

use std::collections::HashMap;

use glam_hash::{CanonicalHasher, CasEnvelope, HashAlg, SpecHash};
use glam_kernel::{ResourceMode, Usage};

use crate::ObjError;
use crate::ast::ObjTerm;
use crate::path::{EdgeMap, ForbiddenPath, PathMap, SlotPath};

/// Explicit per-slot read dependency distinguishing opaque contract reads
/// (`InterfaceHash`) from concrete body/fragment reads (`ImplHash`), for both
/// late-bound `final` slots and preceding `prior` layers at relative lexical `depth`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReadDep {
    /// Depends only on target `final` slot's public contract (`InterfaceHash`).
    Interface { depth: usize, path: SlotPath },
    /// Depends on target `final` slot's concrete body/output (`ImplHash`).
    Impl { depth: usize, path: SlotPath },
    /// Cooperative override depending opaquely on the preceding `prior` layer's contract.
    PriorInterface { depth: usize, path: SlotPath },
    /// Cooperative override depending transparently on the preceding `prior` layer's body.
    PriorImpl { depth: usize, path: SlotPath },
    /// Internal-only root-anchored dependency produced transiently during Phase 2 `relativize_deps`
    /// when synthesizing a sub-object's `local_spec`. Never wire-decodable.
    RootAnchored {
        is_prior: bool,
        is_impl: bool,
        path: SlotPath,
    },
}

impl ReadDep {
    pub fn interface(path: SlotPath) -> Self {
        ReadDep::Interface { depth: 0, path }
    }

    pub fn impl_dep(path: SlotPath) -> Self {
        ReadDep::Impl { depth: 0, path }
    }

    pub fn prior_interface(path: SlotPath) -> Self {
        ReadDep::PriorInterface { depth: 0, path }
    }

    pub fn prior_impl(path: SlotPath) -> Self {
        ReadDep::PriorImpl { depth: 0, path }
    }

    pub fn depth(&self) -> usize {
        match self {
            ReadDep::Interface { depth, .. }
            | ReadDep::Impl { depth, .. }
            | ReadDep::PriorInterface { depth, .. }
            | ReadDep::PriorImpl { depth, .. } => *depth,
            ReadDep::RootAnchored { .. } => 0,
        }
    }

    pub fn path(&self) -> &SlotPath {
        match self {
            ReadDep::Interface { path, .. }
            | ReadDep::Impl { path, .. }
            | ReadDep::PriorInterface { path, .. }
            | ReadDep::PriorImpl { path, .. }
            | ReadDep::RootAnchored { path, .. } => path,
        }
    }

    pub fn is_prior(&self) -> bool {
        match self {
            ReadDep::PriorInterface { .. } | ReadDep::PriorImpl { .. } => true,
            ReadDep::RootAnchored { is_prior, .. } => *is_prior,
            ReadDep::Interface { .. } | ReadDep::Impl { .. } => false,
        }
    }

    pub fn is_impl(&self) -> bool {
        match self {
            ReadDep::Impl { .. } | ReadDep::PriorImpl { .. } => true,
            ReadDep::RootAnchored { is_impl, .. } => *is_impl,
            ReadDep::Interface { .. } | ReadDep::PriorInterface { .. } => false,
        }
    }

    pub fn with_depth_and_path(&self, depth: usize, path: SlotPath) -> Self {
        match self {
            ReadDep::Interface { .. } => ReadDep::Interface { depth, path },
            ReadDep::Impl { .. } => ReadDep::Impl { depth, path },
            ReadDep::PriorInterface { .. } => ReadDep::PriorInterface { depth, path },
            ReadDep::PriorImpl { .. } => ReadDep::PriorImpl { depth, path },
            ReadDep::RootAnchored {
                is_prior, is_impl, ..
            } => match (*is_prior, *is_impl) {
                (false, false) => ReadDep::Interface { depth, path },
                (false, true) => ReadDep::Impl { depth, path },
                (true, false) => ReadDep::PriorInterface { depth, path },
                (true, true) => ReadDep::PriorImpl { depth, path },
            },
        }
    }

    /// Map a root-relative (`depth == 0`) dependency through an `EdgeMap`:
    /// `final` deps map via `edge_map.refs()`; `prior` deps map via `edge_map.defs()`.
    /// (Callers enforce strict lexical `depth <= raw_prefix.len()` prior to calling `map_edge`.)
    pub fn map_edge(&self, edge_map: &EdgeMap) -> Result<ReadDep, (bool, ForbiddenPath)> {
        let d = self.depth();
        if d > 0 {
            // Reference escaping this spec: check if `edge_map` is a mount and climb out by `d`.
            let pm = if self.is_prior() {
                edge_map.defs()
            } else {
                edge_map.refs()
            };
            if let Some(Some(mount_pfx)) = pm.rules.get(&Vec::<String>::new()) {
                let mount_sp = SlotPath(mount_pfx.clone());
                return match SlotPath::resolve_relative(&mount_sp, d, self.path()) {
                    Ok(resolved) => Ok(self.with_depth_and_path(0, resolved)),
                    Err((rem_d, rel)) => Ok(self.with_depth_and_path(rem_d, rel)),
                };
            }
            return Ok(self.clone());
        }
        match self {
            ReadDep::Interface { path, .. } => edge_map
                .refs()
                .apply_leaf(path)
                .map(|p| ReadDep::Interface { depth: 0, path: p })
                .map_err(|f| (false, f)),
            ReadDep::Impl { path, .. } => edge_map
                .refs()
                .apply_leaf(path)
                .map(|p| ReadDep::Impl { depth: 0, path: p })
                .map_err(|f| (false, f)),
            ReadDep::PriorInterface { path, .. } => edge_map
                .defs()
                .apply_leaf(path)
                .map(|p| ReadDep::PriorInterface { depth: 0, path: p })
                .map_err(|f| (true, f)),
            ReadDep::PriorImpl { path, .. } => edge_map
                .defs()
                .apply_leaf(path)
                .map(|p| ReadDep::PriorImpl { depth: 0, path: p })
                .map_err(|f| (true, f)),
            ReadDep::RootAnchored { .. } => Ok(self.clone()),
        }
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            ReadDep::Interface { depth, path } => {
                h.write_u8(0).write_usize(*depth);
                path.encode(h);
            }
            ReadDep::Impl { depth, path } => {
                h.write_u8(1).write_usize(*depth);
                path.encode(h);
            }
            ReadDep::PriorInterface { depth, path } => {
                h.write_u8(2).write_usize(*depth);
                path.encode(h);
            }
            ReadDep::PriorImpl { depth, path } => {
                h.write_u8(3).write_usize(*depth);
                path.encode(h);
            }
            ReadDep::RootAnchored {
                is_prior,
                is_impl,
                path,
            } => {
                h.write_u8(4).write_bool(*is_prior).write_bool(*is_impl);
                path.encode(h);
            }
        }
    }
}

/// Convenience constructor for a typed `ObjTerm::Slot` referencing `prior` of `path` at `depth = 0`.
pub fn prior_ref(path: &SlotPath) -> ObjTerm {
    ObjTerm::slot_prior(0, path.clone())
}

/// Inheritance edge on an object spec.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParentEdge {
    /// Content-addressed static ancestor spec.
    Static { spec: SpecHash, edge_map: EdgeMap },
    /// Late-bound prototype/data/struct inheritance from a prefix-object at `(depth, target_slot)`,
    /// resolved topologically prior to C3.
    LateBound {
        depth: usize,
        target_slot: SlotPath,
        edge_map: EdgeMap,
    },
}

impl ParentEdge {
    pub fn static_parent(spec: SpecHash) -> Self {
        ParentEdge::Static {
            spec,
            edge_map: EdgeMap::identity(),
        }
    }

    pub fn mapped(spec: SpecHash, edge_map: EdgeMap) -> Self {
        ParentEdge::Static { spec, edge_map }
    }

    pub fn mount(spec: SpecHash, prefix: impl IntoIterator<Item = impl Into<String>>) -> Self {
        ParentEdge::Static {
            spec,
            edge_map: EdgeMap::mount(prefix),
        }
    }

    pub fn remap(spec: SpecHash, remaps: impl IntoIterator<Item = (SlotPath, SlotPath)>) -> Self {
        ParentEdge::Static {
            spec,
            edge_map: EdgeMap::remap(remaps),
        }
    }

    pub fn split_mapped(spec: SpecHash, defs: PathMap, refs: PathMap) -> Self {
        ParentEdge::Static {
            spec,
            edge_map: EdgeMap::split(defs, refs),
        }
    }

    pub fn late_bound(target_slot: SlotPath) -> Self {
        ParentEdge::LateBound {
            depth: 0,
            target_slot,
            edge_map: EdgeMap::identity(),
        }
    }

    pub fn late_bound_at(depth: usize, target_slot: SlotPath) -> Self {
        ParentEdge::LateBound {
            depth,
            target_slot,
            edge_map: EdgeMap::identity(),
        }
    }

    pub fn late_bound_mapped(depth: usize, target_slot: SlotPath, edge_map: EdgeMap) -> Self {
        ParentEdge::LateBound {
            depth,
            target_slot,
            edge_map,
        }
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            ParentEdge::Static { spec, edge_map } => {
                h.write_u8(0).write_spec_hash(spec);
                edge_map.encode(h);
            }
            ParentEdge::LateBound {
                depth,
                target_slot,
                edge_map,
            } => {
                h.write_u8(1).write_usize(*depth);
                target_slot.encode(h);
                edge_map.encode(h);
            }
        }
    }
}

/// Concrete body of a leaf slot in the unified prefix-object hierarchy:
/// - `Term`: a QTT term with its read footprint.
/// - `DataSchema`: marks a prefix-object as an open extensible variant (`:data`) whose
///   constructors are named child slots (`CtorField`).
/// - `CtorField`: one named constructor of an enclosing `:data` prefix-object.
/// - `StructSchema`: marks a prefix-object as an open extensible record (`:struct`) whose
///   fields are named child slots (`StructField`).
/// - `StructField`: one named field of an enclosing `:struct` prefix-object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotBody {
    Term {
        term: ObjTerm,
        deps: Vec<ReadDep>,
    },
    DataSchema {
        params: Vec<(Usage, ObjTerm)>,
        indices: Vec<(Usage, ObjTerm)>,
        is_prop: bool,
        is_opaque: bool,
        mode: ResourceMode,
        deps: Vec<ReadDep>,
    },
    CtorField {
        fields: Vec<(Usage, ObjTerm)>,
        ret_indices: Vec<ObjTerm>,
        deps: Vec<ReadDep>,
    },
    StructSchema {
        is_opaque: bool,
        mode: ResourceMode,
    },
    StructField {
        field_ty: ObjTerm,
        deps: Vec<ReadDep>,
    },
}

impl SlotBody {
    pub fn term(term: ObjTerm, deps: Vec<ReadDep>) -> Self {
        SlotBody::Term { term, deps }
    }

    pub fn data_schema(params: Vec<(Usage, ObjTerm)>, deps: Vec<ReadDep>) -> Self {
        SlotBody::DataSchema {
            params,
            indices: Vec::new(),
            is_prop: false,
            is_opaque: false,
            mode: ResourceMode::UNRESTRICTED,
            deps,
        }
    }

    pub fn data_schema_with(
        params: Vec<(Usage, ObjTerm)>,
        is_opaque: bool,
        mode: ResourceMode,
        deps: Vec<ReadDep>,
    ) -> Self {
        SlotBody::DataSchema {
            params,
            indices: Vec::new(),
            is_prop: false,
            is_opaque,
            mode,
            deps,
        }
    }

    pub fn data_schema_indexed(
        params: Vec<(Usage, ObjTerm)>,
        indices: Vec<(Usage, ObjTerm)>,
        is_prop: bool,
        is_opaque: bool,
        mode: ResourceMode,
        deps: Vec<ReadDep>,
    ) -> Self {
        SlotBody::DataSchema {
            params,
            indices,
            is_prop,
            is_opaque,
            mode,
            deps,
        }
    }

    pub fn struct_schema() -> Self {
        SlotBody::StructSchema {
            is_opaque: false,
            mode: ResourceMode::UNRESTRICTED,
        }
    }

    pub fn struct_schema_with(is_opaque: bool, mode: ResourceMode) -> Self {
        SlotBody::StructSchema { is_opaque, mode }
    }

    pub fn ctor_field(fields: Vec<(Usage, ObjTerm)>, deps: Vec<ReadDep>) -> Self {
        SlotBody::CtorField {
            fields,
            ret_indices: Vec::new(),
            deps,
        }
    }

    pub fn ctor_field_indexed(
        fields: Vec<(Usage, ObjTerm)>,
        ret_indices: Vec<ObjTerm>,
        deps: Vec<ReadDep>,
    ) -> Self {
        SlotBody::CtorField {
            fields,
            ret_indices,
            deps,
        }
    }

    pub fn struct_field(field_ty: ObjTerm, deps: Vec<ReadDep>) -> Self {
        SlotBody::StructField { field_ty, deps }
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            SlotBody::Term { term, deps } => {
                h.write_u8(0);
                term.encode(h);
                encode_deps(deps, h);
            }
            SlotBody::DataSchema {
                params,
                indices,
                is_prop,
                is_opaque,
                mode,
                deps,
            } => {
                if indices.is_empty() && !*is_prop {
                    h.write_u8(1)
                        .write_bool(*is_opaque)
                        .write_u8(mode.tag())
                        .write_usize(params.len());
                    for (u, ty) in params {
                        h.write_u8(u.tag());
                        ty.encode(h);
                    }
                } else {
                    h.write_u8(5)
                        .write_bool(*is_opaque)
                        .write_u8(mode.tag())
                        .write_bool(*is_prop)
                        .write_usize(params.len());
                    for (u, ty) in params {
                        h.write_u8(u.tag());
                        ty.encode(h);
                    }
                    h.write_usize(indices.len());
                    for (u, ty) in indices {
                        h.write_u8(u.tag());
                        ty.encode(h);
                    }
                }
                encode_deps(deps, h);
            }
            SlotBody::CtorField {
                fields,
                ret_indices,
                deps,
            } => {
                if ret_indices.is_empty() {
                    h.write_u8(2).write_usize(fields.len());
                    for (u, ty) in fields {
                        h.write_u8(u.tag());
                        ty.encode(h);
                    }
                } else {
                    h.write_u8(6).write_usize(fields.len());
                    for (u, ty) in fields {
                        h.write_u8(u.tag());
                        ty.encode(h);
                    }
                    h.write_usize(ret_indices.len());
                    for r in ret_indices {
                        r.encode(h);
                    }
                }
                encode_deps(deps, h);
            }
            SlotBody::StructSchema { is_opaque, mode } => {
                h.write_u8(3).write_bool(*is_opaque).write_u8(mode.tag());
            }
            SlotBody::StructField { field_ty, deps } => {
                h.write_u8(4);
                field_ty.encode(h);
                encode_deps(deps, h);
            }
        }
    }
}

fn encode_deps(deps: &[ReadDep], h: &mut CanonicalHasher) {
    h.write_usize(deps.len());
    for d in deps {
        d.encode(h);
    }
}

/// Structural delta carried by an `extend` clause on any prefix-object (or top-level transaction).
///
/// Updates both the prefix-object's inheritance graph and its child slots uniformly.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpecDelta {
    /// Additional parents appended to the prefix-object's parent list.
    pub add_parents: Vec<ParentEdge>,
    /// Static parent hashes to remove from the prefix-object's parent list.
    pub remove_parents: Vec<SpecHash>,
    /// Optional full replacement of the parent list (Absolute Control).
    pub replace_parents: Option<Vec<ParentEdge>>,
    /// Additional slot clauses relative to this prefix-object.
    pub clauses: Vec<SlotClause>,
}

impl SpecDelta {
    pub fn encode(&self, h: &mut CanonicalHasher) {
        h.write_usize(self.add_parents.len());
        for p in &self.add_parents {
            p.encode(h);
        }
        h.write_usize(self.remove_parents.len());
        for r in &self.remove_parents {
            h.write_spec_hash(r);
        }
        match &self.replace_parents {
            None => {
                h.write_u8(0);
            }
            Some(ps) => {
                h.write_u8(1).write_usize(ps.len());
                for p in ps {
                    p.encode(h);
                }
            }
        }
        h.write_usize(self.clauses.len());
        for c in &self.clauses {
            c.encode(h);
        }
    }
}

/// Seven-form slot declaration/modification lattice (monotonic + non-monotonic `Remove`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClauseKind {
    /// Declares a required slot with contract/type; blocks realization of dependents until filled.
    Abstract {
        contract: ObjTerm,
        deps: Vec<ReadDep>,
    },
    /// Weak fallback implementation; silently yields to strong forms.
    Default {
        contract: Option<ObjTerm>,
        body: SlotBody,
    },
    /// Strong introduction of a new slot (or clean re-introduction after a descendant `Remove`).
    Introduce { contract: ObjTerm, body: SlotBody },
    /// Contract-preserving override; `uses_prior = true` chains cooperatively across C3 and
    /// sequential clauses, while competing non-`prior` overrides in a diamond raise `DiamondConflict`.
    Override {
        contract: Option<ObjTerm>,
        body: SlotBody,
        uses_prior: bool,
    },
    /// Scoped extension of any prefix-object (modifying both its parents and child slots).
    Extend(SpecDelta),
    /// Strong override resolving diamond conflicts and/or intentionally changing a slot's contract.
    Replace { contract: ObjTerm, body: SlotBody },
    /// Explicit non-monotonic retraction of a leaf slot (or variant constructor / struct field).
    /// Descendant `Remove` resolves ancestor conflicts; incomparable sibling `Remove` vs. `Override`
    /// raises a symmetric `DiamondConflict`; sibling `Remove` vs. `Remove` merges idempotently.
    Remove,
    /// Explicit non-monotonic retraction of an entire prefix-object subtree (`path` + `path.*` + sub-parents).
    RemoveTree,
}

impl ClauseKind {
    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            ClauseKind::Abstract { contract, deps } => {
                h.write_u8(0);
                contract.encode(h);
                encode_deps(deps, h);
            }
            ClauseKind::Default { contract, body } => {
                h.write_u8(1);
                encode_opt_term(contract.as_ref(), h);
                body.encode(h);
            }
            ClauseKind::Introduce { contract, body } => {
                h.write_u8(2);
                contract.encode(h);
                body.encode(h);
            }
            ClauseKind::Override {
                contract,
                body,
                uses_prior,
            } => {
                h.write_u8(3).write_bool(*uses_prior);
                encode_opt_term(contract.as_ref(), h);
                body.encode(h);
            }
            ClauseKind::Extend(delta) => {
                h.write_u8(4);
                delta.encode(h);
            }
            ClauseKind::Replace { contract, body } => {
                h.write_u8(5);
                contract.encode(h);
                body.encode(h);
            }
            ClauseKind::Remove => {
                h.write_u8(6);
            }
            ClauseKind::RemoveTree => {
                h.write_u8(7);
            }
        }
    }
}

fn encode_opt_term(t: Option<&ObjTerm>, h: &mut CanonicalHasher) {
    match t {
        None => {
            h.write_u8(0);
        }
        Some(term) => {
            h.write_u8(1);
            term.encode(h);
        }
    }
}

/// One slot clause targeting a canonical structured path relative to its enclosing `SpecNode` / `Extend`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotClause {
    pub path: SlotPath,
    pub kind: ClauseKind,
}

impl SlotClause {
    pub fn new(path: SlotPath, kind: ClauseKind) -> Self {
        Self { path, kind }
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        self.path.encode(h);
        self.kind.encode(h);
    }
}

/// Canonical open object specification (`SpecNode`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpecNode {
    pub parents: Vec<ParentEdge>,
    pub clauses: Vec<SlotClause>,
}

impl SpecNode {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_parent(mut self, edge: ParentEdge) -> Self {
        self.parents.push(edge);
        self
    }

    pub fn with_clause(mut self, clause: SlotClause) -> Self {
        self.clauses.push(clause);
        self
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        h.write_usize(self.parents.len());
        for p in &self.parents {
            p.encode(h);
        }
        h.write_usize(self.clauses.len());
        for c in &self.clauses {
            c.encode(h);
        }
    }

    /// Encode this `SpecNode` into its canonical crypto-agile `CasEnvelope` (`NodeKind::Spec`).
    pub fn to_envelope(&self, alg: HashAlg) -> CasEnvelope {
        crate::envelope::pack_spec_envelope(self, alg)
    }

    /// Decode a `SpecNode` from a `NodeKind::Spec` `CasEnvelope`.
    pub fn from_envelope(env: &CasEnvelope) -> Result<Self, ObjError> {
        crate::envelope::unpack_spec_envelope(env)
    }

    /// Compute the crypto-agile `SpecHash` under `alg` (identical to `to_envelope(alg).content_hash()`).
    pub fn spec_hash_with_alg(&self, alg: HashAlg) -> SpecHash {
        SpecHash::from_content_hash(self.to_envelope(alg).content_hash())
    }

    /// Compute the default BLAKE3-256 `SpecHash` (identical to `to_envelope(Blake3_256).content_hash()`).
    pub fn spec_hash(&self) -> SpecHash {
        self.spec_hash_with_alg(HashAlg::Blake3_256)
    }
}

/// In-memory content-addressed store of immutable `SpecNode`s.
#[derive(Clone, Debug, Default)]
pub struct SpecStore {
    nodes: HashMap<SpecHash, SpecNode>,
}

impl SpecStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, spec: SpecNode) -> SpecHash {
        let hash = spec.spec_hash();
        self.nodes.entry(hash.clone()).or_insert(spec);
        hash
    }

    pub fn insert_with_alg(&mut self, spec: SpecNode, alg: HashAlg) -> SpecHash {
        let hash = spec.spec_hash_with_alg(alg);
        self.nodes.entry(hash.clone()).or_insert(spec);
        hash
    }

    pub fn insert_with_hash(&mut self, hash: SpecHash, spec: SpecNode) {
        self.nodes.entry(hash).or_insert(spec);
    }

    pub fn get(&self, hash: &SpecHash) -> Option<&SpecNode> {
        self.nodes.get(hash)
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}
