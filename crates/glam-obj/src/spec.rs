//! Open object specifications (`SpecNode`), parent edges (static & late-bound),
//! 6-form slot clauses, `SpecDelta` parent edits, and the content-addressed `SpecStore`.

use std::collections::{BTreeMap, HashMap};

use glam_hash::{CanonicalHasher, SpecHash};
use glam_kernel::Term;

use crate::path::{PathMap, SlotPath};

/// Explicit per-slot read dependency distinguishing opaque contract reads
/// (`InterfaceHash`) from concrete body/fragment reads (`ImplHash`), for both
/// late-bound `self` slots and prior C3 `base` layers.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReadDep {
    /// Depends only on target `self` slot's public contract (`InterfaceHash`).
    /// Overriding the target's body while preserving its contract keeps this slot cached.
    Interface(SlotPath),
    /// Depends on target `self` slot's concrete body/output (`ImplHash`).
    Impl(SlotPath),
    /// Cooperative override depending opaquely on the prior C3 `base` layer's contract (`InterfaceHash`).
    BaseInterface(SlotPath),
    /// Cooperative override depending transparently on the prior C3 `base` layer's body (`ImplHash`).
    BaseImpl(SlotPath),
}

impl ReadDep {
    pub fn path(&self) -> &SlotPath {
        match self {
            ReadDep::Interface(p)
            | ReadDep::Impl(p)
            | ReadDep::BaseInterface(p)
            | ReadDep::BaseImpl(p) => p,
        }
    }

    pub fn map_path(&self, pm: &PathMap) -> ReadDep {
        match self {
            ReadDep::Interface(p) => ReadDep::Interface(pm.apply(p)),
            ReadDep::Impl(p) => ReadDep::Impl(pm.apply(p)),
            ReadDep::BaseInterface(p) => ReadDep::BaseInterface(pm.apply(p)),
            ReadDep::BaseImpl(p) => ReadDep::BaseImpl(pm.apply(p)),
        }
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            ReadDep::Interface(p) => {
                h.write_u8(0);
                p.encode(h);
            }
            ReadDep::Impl(p) => {
                h.write_u8(1);
                p.encode(h);
            }
            ReadDep::BaseInterface(p) => {
                h.write_u8(2);
                p.encode(h);
            }
            ReadDep::BaseImpl(p) => {
                h.write_u8(3);
                p.encode(h);
            }
        }
    }
}

/// Convenience constructor for a `Term::Global` referencing `base.<path>` inside a cooperative override.
pub fn base_ref(path: &SlotPath) -> Term {
    Term::Global(path.base_symbol())
}

/// Inheritance edge on an object spec.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParentEdge {
    /// Content-addressed static ancestor spec.
    Static { spec: SpecHash, path_map: PathMap },
    /// Late-bound prototype inheritance from a sibling/host `self` slot
    /// (e.g., `inherit self.OpProto`), resolved topologically prior to C3.
    LateBound {
        target_slot: SlotPath,
        path_map: PathMap,
    },
}

impl ParentEdge {
    pub fn static_parent(spec: SpecHash) -> Self {
        ParentEdge::Static {
            spec,
            path_map: PathMap::identity(),
        }
    }

    pub fn mount(spec: SpecHash, prefix: impl IntoIterator<Item = impl Into<String>>) -> Self {
        ParentEdge::Static {
            spec,
            path_map: PathMap::mount(prefix),
        }
    }

    pub fn remap(spec: SpecHash, remaps: impl IntoIterator<Item = (SlotPath, SlotPath)>) -> Self {
        ParentEdge::Static {
            spec,
            path_map: PathMap::remap(remaps),
        }
    }

    pub fn late_bound(target_slot: SlotPath) -> Self {
        ParentEdge::LateBound {
            target_slot,
            path_map: PathMap::identity(),
        }
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            ParentEdge::Static { spec, path_map } => {
                h.write_u8(0).write_digest(spec.digest());
                path_map.encode(h);
            }
            ParentEdge::LateBound {
                target_slot,
                path_map,
            } => {
                h.write_u8(1);
                target_slot.encode(h);
                path_map.encode(h);
            }
        }
    }
}

/// Concrete body of a slot: either a core QTT term with read footprint,
/// or a nested open object (`SpecNode`) subject to `extend(SpecDelta)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotBody {
    Term { term: Term, deps: Vec<ReadDep> },
    NestedSpec(SpecNode),
}

impl SlotBody {
    pub fn term(term: Term, deps: Vec<ReadDep>) -> Self {
        SlotBody::Term { term, deps }
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            SlotBody::Term { term, deps } => {
                h.write_u8(0);
                term.encode(h);
                h.write_usize(deps.len());
                for d in deps {
                    d.encode(h);
                }
            }
            SlotBody::NestedSpec(spec) => {
                h.write_u8(1);
                spec.encode(h);
            }
        }
    }
}

/// Structural delta carried by an `extend` clause on a nested object slot.
///
/// Supports updating *both* slot clauses and the nested object's inheritance graph
/// without replacing the entire object declaration.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpecDelta {
    /// Additional parents appended/prepended to the nested object's parent list.
    pub add_parents: Vec<ParentEdge>,
    /// Static parent hashes to remove from the nested object's parent list.
    pub remove_parents: Vec<SpecHash>,
    /// Optional full replacement of the parent list (Absolute Control).
    pub replace_parents: Option<Vec<ParentEdge>>,
    /// Additional slot clauses merged into the nested object.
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
            h.write_digest(r.digest());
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

/// Six-form slot declaration/modification lattice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClauseKind {
    /// Declares a required slot with contract/type; blocks realization of dependents until filled.
    Abstract { contract: Term },
    /// Weak fallback implementation; silently yields to `Introduce`/`Override`/`Extend`/`Replace`.
    Default {
        contract: Option<Term>,
        body: SlotBody,
    },
    /// Strong introduction of a new slot; dual unrelated introductions raise an ambiguity error.
    Introduce { contract: Term, body: SlotBody },
    /// Normal override of an inherited slot; `uses_base = true` chains cooperatively via C3,
    /// while competing non-`base` overrides in a diamond raise a conflict error.
    Override {
        contract: Option<Term>,
        body: SlotBody,
        uses_base: bool,
    },
    /// Deep structural extension of a nested object (modifying both parents and slots).
    Extend(SpecDelta),
    /// Strong override resolving diamond conflicts and/or intentionally changing a slot's contract.
    Replace { contract: Term, body: SlotBody },
}

impl ClauseKind {
    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            ClauseKind::Abstract { contract } => {
                h.write_u8(0);
                contract.encode(h);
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
                uses_base,
            } => {
                h.write_u8(3).write_bool(*uses_base);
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
        }
    }
}

fn encode_opt_term(t: Option<&Term>, h: &mut CanonicalHasher) {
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

/// One slot clause targeting a canonical structured path.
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
    /// Explicit cross-mount bindings wiring an `abstract` sub-slot to a host `self` slot
    /// (e.g., `bind rv64.std = self.std`).
    pub bindings: BTreeMap<SlotPath, SlotPath>,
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

    pub fn with_binding(mut self, target: SlotPath, source: SlotPath) -> Self {
        self.bindings.insert(target, source);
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
        h.write_usize(self.bindings.len());
        for (k, v) in &self.bindings {
            k.encode(h);
            v.encode(h);
        }
    }

    pub fn spec_hash(&self) -> SpecHash {
        let mut h = SpecHash::hasher();
        self.encode(&mut h);
        SpecHash::from_digest(h.finish())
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
        self.nodes.entry(hash).or_insert(spec);
        hash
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
