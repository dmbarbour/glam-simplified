//! Unified prefix-object resolution, 7-form conflict lattice (including symmetric non-monotonic
//! `Remove` / `RemoveTree`), cooperative `prior` layer chaining, relative lexical `depth`,
//! prefix-object C3 inheritance (including open `:data` and `:struct` inheritance), and
//! elaboration of named `:ctor` / `:match` / `:with` down to `glam-kernel::Term`.

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use glam_hash::{CanonicalHasher, Digest, ImplHash, InterfaceHash, SpecHash};
use glam_kernel::{CtorDecl, GlobalKey, ResourceMode, Term, Usage};

use crate::ObjError;
use crate::ast::{
    ObjCtorRef, ObjMatchArm, ObjNamedMatchArm, ObjTerm, SchemaRef, SlotRef, obj_term_to_kernel,
};
use crate::c3::{MappedSpec, linearize};
use crate::path::{EdgeMap, PathMap, SlotPath};
use crate::spec::{
    ClauseKind, ParentEdge, ReadDep, SlotBody, SlotClause, SpecDelta, SpecNode, SpecStore,
};

/// One layer in a concrete slot's `prior`-chaining stack (layer 0 = root concrete impl,
/// layer `k` = cooperative `uses_prior: true` wrapper referencing `@prior.<path>` = layer `k - 1`).
#[derive(Clone, Debug)]
pub struct SlotLayer {
    pub source_spec: SpecHash,
    pub contract: Term,
    pub term: Term,
    pub deps: Vec<ReadDep>,
    pub uses_prior: bool,
    /// QTT multiplicity used when elaborating `@prior` `Let`-binders (`Usage::One` for
    /// `:linear`/`:unique` slots so `elaborate_term` passes `glam_kernel::check`, `R11-S2-05`).
    pub prior_mult: Usage,
    pub interface_hash: InterfaceHash,
    pub impl_hash: ImplHash,
}

/// Resolved state of a single slot in a composed object.
#[derive(Clone, Debug)]
pub enum ResolvedSlot {
    /// Unfulfilled `abstract` slot (still usable object for unrelated concrete slots!).
    Abstract {
        contract: Term,
        impl_deps: BTreeSet<SlotPath>,
        interface_hash: InterfaceHash,
    },
    /// Concrete QTT term slot with its `prior`-chaining layer stack and two-part hashes.
    Term {
        contract: Term,
        /// Non-empty layer stack (`layers[0]` is base impl; `layers.last()` is outermost wrapper).
        layers: Vec<SlotLayer>,
        interface_hash: InterfaceHash,
        impl_hash: ImplHash,
        /// `true` if `replace` altered the slot's contract/type vs. its ancestor.
        contract_replaced: bool,
    },
    /// Resolved open inductive `:data` variant object (constructors canonically sorted by name).
    DataDecl {
        params: Vec<(Usage, Term)>,
        indices: Vec<(Usage, Term)>,
        ctors: Vec<CtorDecl>,
        is_prop: bool,
        is_opaque: bool,
        mode: ResourceMode,
        impl_deps: BTreeSet<SlotPath>,
        interface_hash: InterfaceHash,
        impl_hash: ImplHash,
    },
    /// Resolved open extensible `:struct` record schema (fields canonically sorted by name).
    StructDecl {
        fields: Vec<(String, Term)>,
        is_opaque: bool,
        mode: ResourceMode,
        impl_deps: BTreeSet<SlotPath>,
        interface_hash: InterfaceHash,
        impl_hash: ImplHash,
    },
}

impl ResolvedSlot {
    pub fn interface_hash(&self) -> InterfaceHash {
        match self {
            ResolvedSlot::Abstract { interface_hash, .. }
            | ResolvedSlot::Term { interface_hash, .. }
            | ResolvedSlot::DataDecl { interface_hash, .. }
            | ResolvedSlot::StructDecl { interface_hash, .. } => *interface_hash,
        }
    }

    pub fn impl_hash(&self) -> Option<ImplHash> {
        match self {
            ResolvedSlot::Abstract { .. } => None,
            ResolvedSlot::Term { impl_hash, .. }
            | ResolvedSlot::DataDecl { impl_hash, .. }
            | ResolvedSlot::StructDecl { impl_hash, .. } => Some(*impl_hash),
        }
    }

    /// Outermost layer's raw term (for single-layer slots, the exact term).
    pub fn top_term(&self) -> Option<&Term> {
        match self {
            ResolvedSlot::Term { layers, .. } => layers.last().map(|l| &l.term),
            _ => None,
        }
    }

    /// Union of all `ReadDep`s across layers in this slot (for blast-radius queries).
    pub fn all_deps(&self) -> Vec<&ReadDep> {
        match self {
            ResolvedSlot::Term { layers, .. } => {
                layers.iter().flat_map(|l| l.deps.iter()).collect()
            }
            _ => Vec::new(),
        }
    }

    /// Elaborate the slot's `prior`-chaining layer stack into a single closed core QTT
    /// `Let`-telescope (`let @prior = layer_0 in let @prior = layer_1 in ... layer_n`).
    pub fn elaborate_term(&self, path: &SlotPath) -> Option<Term> {
        let ResolvedSlot::Term { layers, .. } = self else {
            return None;
        };
        Some(elaborate_layers(path, layers))
    }
}

/// Cumulative node budget for repeated `PriorImpl` layer elaborations (`R2H-HC-04`).
pub(crate) const MAX_PRIOR_ELAB_NODES: usize = 1_000_000;

/// Count AST nodes in `term`, stopping early at `cap` (`O(min(|term|, cap))`, `R2H-HC-04`).
pub(crate) fn count_term_nodes_capped(term: &Term, cap: usize) -> usize {
    let mut count = 0usize;
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        count += 1;
        if count >= cap {
            return cap;
        }
        let _ = cur.try_visit_children(&mut |_, c| {
            stack.push(c);
            Ok::<(), ()>(())
        });
    }
    count
}

/// Fold a non-empty layer prefix `layers[0..=end]` into a QTT `Let`-telescope wiring
/// every `GlobalKey::Prior(<path>)` reference in layer `k` to the value of layer `k - 1`.
pub(crate) fn elaborate_layers(path: &SlotPath, layers: &[SlotLayer]) -> Term {
    debug_assert!(!layers.is_empty());
    let prior_key = GlobalKey::Prior(path.env_symbol());
    if layers.len() == 1 {
        return layers[0].term.clone();
    }
    let mut acc = replace_global_with_var(&layers[layers.len() - 1].term, &prior_key, 0);
    for k in (1..layers.len() - 1).rev() {
        let layer_body = replace_global_with_var(&layers[k].term, &prior_key, 0);
        acc = Term::let_in(
            layers[k].prior_mult,
            layers[k].contract.clone(),
            layer_body,
            acc,
        );
    }
    Term::let_in(
        layers[0].prior_mult,
        layers[0].contract.clone(),
        layers[0].term.clone(),
        acc,
    )
}

pub(crate) fn replace_global_with_var(term: &Term, target: &GlobalKey, depth: usize) -> Term {
    if matches!(term, Term::Let { .. }) {
        let mut frames = Vec::new();
        let mut cur = term;
        let mut d = depth;
        while let Term::Let {
            mult,
            ty,
            val,
            body,
        } = cur
        {
            frames.push((
                *mult,
                replace_global_with_var(ty, target, d),
                replace_global_with_var(val, target, d),
            ));
            d += 1;
            cur = body;
        }
        let mut acc = replace_global_with_var(cur, target, d);
        for (mult, ty, val) in frames.into_iter().rev() {
            acc = Term::let_in(mult, ty, val, acc);
        }
        return acc;
    }
    match term {
        Term::Var(i) => {
            if *i >= depth {
                Term::Var(*i + 1)
            } else {
                Term::Var(*i)
            }
        }
        Term::Global(key) if key == target => Term::Var(depth),
        _ => term.map_children(&mut |binders, child| {
            replace_global_with_var(child, target, depth + binders)
        }),
    }
}

/// Fully linearized and slot-resolved view of an open object (unified prefix-object tree).
#[derive(Clone, Debug)]
pub struct ResolvedObject {
    pub root_spec: SpecHash,
    pub mro: Vec<MappedSpec>,
    pub slots: BTreeMap<SlotPath, ResolvedSlot>,
    pub unfulfilled_abstracts: Vec<SlotPath>,
    /// Deterministic Phase-3 conflict-lattice provenance digest per declared path (encoding
    /// `default_only`, `currently_removed`, `has_explicit_contract`, `contract_replaced`,
    /// `active_layers.len()`, clause-kind sequence, and causal-ancestry DAG without `SpecHash`
    /// dependence) so mutant caches and `land_draft` detect `:default` vs `:introduce`, removed
    /// vs absent, and diamond sibling overrides (even same-value overrides!) without perturbing
    /// unrelated-slot cache reuse (`R8-S5-03`, `R10-S5-01`, `R10-S5-03`).
    pub slot_provenance: BTreeMap<SlotPath, Digest>,
    /// Canonical content digest of all active non-identity `EdgeMap` firewalls/remaps (MRO + Phase 2)
    /// and surviving `BundleGuard`s so downstream mutant caches invalidate whenever any access-control
    /// or virtualization firewall changes without perturbing unrelated leaf edits (`R9-S5-01`).
    pub firewall_digest: Digest,
    /// Pre-existing orphan `:ctor` / `:field` child paths (whose parent `:data`/`:struct` has no
    /// header yet) mapped to their referenced dependency paths, so mutant cache cones descend into
    /// orphans and their transitive type dependencies when a mutant adds the owning header (`R12-S5-01`).
    pub orphan_schema_deps: BTreeMap<SlotPath, Vec<SlotPath>>,
    /// Direct pre-lowering schema/reference dependencies per slot (e.g. non-nominal `:struct` refs
    /// erased into `RecordTy`/`RecordVal` during Phase 5, plus pre-lowering `Abstract`/`DataDecl`/
    /// `StructDecl` references) so downstream mutant impact cones and cache keys retain exact
    /// schema dependencies even when lowered kernel terms inline them (`R14-S5-01`).
    pub schema_ref_deps: BTreeMap<SlotPath, BTreeSet<SlotPath>>,
}

/// Precompute a domain-separated digest of a `PathMap` once per shared `Arc<PathMap>` so
/// `BundleGuard::id_hex` and `BundleGuard::encode` stay `O(hops)` instead of `O(hops * rules)`
/// (`R4T-T1-01`).
fn hash_path_map(pm: &PathMap) -> Digest {
    let mut h = CanonicalHasher::new(b"glam-bundle-pathmap-v1");
    pm.encode(&mut h);
    h.finish()
}

/// Guard pairing a Phase-1/2 rewritten `@bundle:` instance path (`mapped_inst`) with its
/// pre-remap path (`orig_inst`) and ordered chain of `(proto_strip_prefix, target_prefix, refs_map, refs_hash)`
/// hops across Phase-1 and nested Phase-2 `LateBound` mounts (`R7-S2-02`, `R8-S2-03`, `R9-S2-01`, `R4T-T1-01`).
#[derive(Clone, Debug)]
pub(crate) struct BundleGuard {
    mapped_inst: SlotPath,
    orig_inst: SlotPath,
    hops: Vec<(Option<SlotPath>, SlotPath, Arc<PathMap>, Digest)>,
    id_hex: String,
}

impl PartialEq for BundleGuard {
    fn eq(&self, other: &Self) -> bool {
        self.id_hex == other.id_hex
            && self.mapped_inst == other.mapped_inst
            && self.orig_inst == other.orig_inst
            && self.hops.len() == other.hops.len()
            && self.hops.iter().zip(&other.hops).all(|(a, b)| {
                a.0 == b.0 && a.1 == b.1 && a.3 == b.3 && (Arc::ptr_eq(&a.2, &b.2) || a.2 == b.2)
            })
    }
}

impl Eq for BundleGuard {}

impl BundleGuard {
    fn compute_id_hex(
        mapped_inst: &SlotPath,
        orig_inst: &SlotPath,
        hops: &[(Option<SlotPath>, SlotPath, Arc<PathMap>, Digest)],
    ) -> String {
        let mut h = CanonicalHasher::new(b"glam-bundle-guard-id-v1");
        Self::encode_parts(mapped_inst, orig_inst, hops, &mut h);
        let d = h.finish();
        let bytes = d.as_bytes();
        let mut s = String::with_capacity(32);
        for b in &bytes[..16] {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    fn single_arc(
        mapped_inst: SlotPath,
        orig_inst: SlotPath,
        target_prefix: SlotPath,
        refs_map: Arc<PathMap>,
        refs_hash: Digest,
    ) -> Self {
        let hops = vec![(None, target_prefix, refs_map, refs_hash)];
        let id_hex = Self::compute_id_hex(&mapped_inst, &orig_inst, &hops);
        Self {
            mapped_inst,
            orig_inst,
            hops,
            id_hex,
        }
    }

    fn set_mapped_and_maybe_push_hop(
        &mut self,
        new_mapped: SlotPath,
        hop: Option<(Option<SlotPath>, SlotPath, Arc<PathMap>, Digest)>,
    ) {
        self.mapped_inst = new_mapped;
        if let Some(h) = hop {
            self.hops.push(h);
        }
        self.id_hex = Self::compute_id_hex(&self.mapped_inst, &self.orig_inst, &self.hops);
    }

    fn resolve_member(&self, member_name: &str) -> Result<SlotPath, ObjError> {
        let mut cur = self.orig_inst.join(&SlotPath::single(member_name));
        for (idx, (strip_pfx, target_pfx, refs_pm, _)) in self.hops.iter().enumerate() {
            let to_map = if idx == 0 {
                cur
            } else if let Some(pfx) = strip_pfx {
                if let Some(rel) = cur.strip_prefix(pfx) {
                    rel
                } else {
                    // External `@root.` member outside `pfx`: untouched by this `LateBound` hop!
                    continue;
                }
            } else {
                cur
            };
            let mapped = refs_pm
                .apply_leaf(&to_map)
                .map_err(|f| ObjError::ForbiddenPath {
                    path: f.path,
                    matched_prefix: f.matched_prefix,
                    role: "bundle-member",
                })?;
            cur = if target_pfx.is_empty() {
                mapped
            } else {
                target_pfx.join(&mapped)
            };
        }
        Ok(cur)
    }

    fn encode_parts(
        mapped_inst: &SlotPath,
        orig_inst: &SlotPath,
        hops: &[(Option<SlotPath>, SlotPath, Arc<PathMap>, Digest)],
        h: &mut CanonicalHasher,
    ) {
        mapped_inst.encode(h);
        orig_inst.encode(h);
        h.write_usize(hops.len());
        for (strip_pfx, target_pfx, _, refs_hash) in hops {
            h.write_bool(strip_pfx.is_some());
            if let Some(sp) = strip_pfx {
                sp.encode(h);
            }
            target_pfx.encode(h);
            h.write_bytes(refs_hash.as_bytes());
        }
    }

    fn encode(&self, h: &mut CanonicalHasher) {
        Self::encode_parts(&self.mapped_inst, &self.orig_inst, &self.hops, h);
    }

    /// Cached deterministic per-guard tag embedded in Phase-1/2 `@bundle:<T>|<Inst>#<id>` sentinels
    /// so colliding `mapped_inst` guards in one slot or across `LateBound` hops never overwrite
    /// or alias one another (`R10-S2-01`, `R10-S2-03`, `R4T-T1-01`).
    fn id_hex(&self) -> &str {
        &self.id_hex
    }
}

/// Canonical target identity recorded alongside each non-identity Phase-2 `EdgeMap`
/// in `firewall_digest` so swapping firewalls between sibling targets invalidates caches (`R10-S5-02`).
#[derive(Clone, Debug, PartialEq, Eq)]
enum Phase2EdgeTarget {
    Static(SpecHash),
    LateBound(SlotPath),
}

impl Phase2EdgeTarget {
    fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            Phase2EdgeTarget::Static(sh) => {
                h.write_u8(0);
                h.write_str(&sh.to_uri_string());
            }
            Phase2EdgeTarget::LateBound(sp) => {
                h.write_u8(1);
                sp.encode(h);
            }
        }
    }
}

/// Preserved `bundle_guards` per `(proto_prefix, clause_idx)` across
/// synthesized Phase-2 `local_spec`s (`R9-S2-01b`).
type LocalClauseGuardsMap = HashMap<(SlotPath, usize), Vec<BundleGuard>>;

/// Preserved `LateBound` origin prefixes for synthesized `Extend` edges inside `local_spec`s (`R10-S2-01`).
/// Keyed by `(proto_prefix, clause_idx, is_replace, edge_idx)` so both `add_parents` and
/// `replace_parents` preserve `LateBound` prototype lineage across `local_spec` boundaries (`R13-S2-04`).
type LocalExtendLateTargetsMap = HashMap<(SlotPath, usize, bool, usize), SlotPath>;

/// A flattened, prefix-resolved, `EdgeMap`-mapped leaf clause ready for lattice resolution.
#[derive(Clone, Debug)]
struct FlatClause {
    source: MappedSpec,
    kind: FlatClauseKind,
    order: (usize, usize),
    /// If attached by a Phase-2 `SubParentOp`, tracks `(op.source, op.order)` so an earlier
    /// same-spec `RemoveTree` does not spuriously delete a later sibling `Extend` parent!
    origin_op: Option<(MappedSpec, (usize, usize))>,
    /// `@bundle:` firewall/virtualization guards whenever `source.edge_map.refs()` is non-identity (`R7-S2-02`, `R8-S2-03`).
    bundle_guards: Vec<BundleGuard>,
}

/// Deferred `RemoveTree` operation expanded after Phase 2 inheritance so inherited subtrees
/// are removed cleanly and diamond conflict ordering stays symmetric (AUD-041, R8-S2-08).
#[derive(Clone, Debug)]
struct RemoveTreeOp {
    source: MappedSpec,
    prefix: SlotPath,
    order: (usize, usize),
    /// Host attaching `SubParentOp` origin when deferred from a mounted static sub-parent (`R8-S2-08`).
    origin_op: Option<(MappedSpec, (usize, usize))>,
}

#[derive(Clone, Debug)]
enum FlatClauseKind {
    Abstract {
        contract: ObjTerm,
        deps: Vec<ReadDep>,
    },
    Default {
        contract: Option<ObjTerm>,
        body: SlotBody,
    },
    Introduce {
        contract: ObjTerm,
        body: SlotBody,
    },
    Override {
        contract: Option<ObjTerm>,
        body: SlotBody,
        uses_prior: bool,
    },
    Replace {
        contract: ObjTerm,
        body: SlotBody,
    },
    Remove,
}

/// Parent-list edit attached to a sub-object prefix via `Extend(SpecDelta)`.
#[derive(Clone, Debug)]
struct SubParentOp {
    source: MappedSpec,
    order: (usize, usize),
    /// Inherited causal origin when emitted from a static sub-parent (`R3-S2-07`).
    origin_op: Option<(MappedSpec, (usize, usize))>,
    /// Composed outer edge map (`ms.edge_map ∘ mount(raw_full)`) mapping relative child paths
    /// directly to host-level defs/refs (preserving split/cross-prefix remaps & firewalls, R2-S2-04).
    outer_map: EdgeMap,
    add_parents: Vec<ParentEdge>,
    /// Optional synthesized prototype prefix keys corresponding 1-to-1 with `add_parents`
    /// when unpacked from a synthesized `local_spec`'s nested `Extend` (`R10-S2-01`, `R10-S2-02`).
    add_late_origins: Vec<Option<SlotPath>>,
    remove_parents: Vec<SpecHash>,
    replace_parents: Option<Vec<ParentEdge>>,
    /// Optional synthesized prototype prefix keys corresponding 1-to-1 with `replace_parents` (`R13-S2-04`).
    replace_late_origins: Vec<Option<SlotPath>>,
}

/// Typed constructor fields + return indices paired with read dependencies (Phase 3–5 `ObjTerm`).
type TypedFieldsWithDeps = (Vec<(Usage, ObjTerm)>, Vec<ObjTerm>, Vec<ReadDep>);

/// Resolved `:data` header metadata (params, indices, is_prop, is_opaque, mode, deps; Phase 3–5 `ObjTerm`).
type DataHeaderWithDeps = (
    Vec<(Usage, ObjTerm)>,
    Vec<(Usage, ObjTerm)>,
    bool,
    bool,
    ResourceMode,
    Vec<ReadDep>,
);

pub(crate) type RawCtorSpec = (String, Vec<(Usage, ObjTerm)>, Vec<ObjTerm>);

/// Pre-kernel open `:data` schema metadata used during Phase 4–5 lowering over `ObjTerm`.
#[derive(Clone, Debug)]
pub(crate) struct RawDataInfo {
    pub(crate) params: Vec<(Usage, ObjTerm)>,
    pub(crate) indices: Vec<(Usage, ObjTerm)>,
    pub(crate) ctors: Vec<RawCtorSpec>,
    pub(crate) is_prop: bool,
    pub(crate) is_opaque: bool,
    pub(crate) mode: ResourceMode,
    pub(crate) impl_deps: BTreeSet<SlotPath>,
    ctor_index: BTreeMap<String, usize>,
}

/// Pre-kernel open `:struct` schema metadata used during Phase 4–5 lowering over `ObjTerm`.
#[derive(Clone, Debug)]
pub(crate) struct RawStructInfo {
    pub(crate) fields: Vec<(String, ObjTerm)>,
    pub(crate) is_opaque: bool,
    pub(crate) mode: ResourceMode,
    pub(crate) impl_deps: BTreeSet<SlotPath>,
    field_index: BTreeMap<String, usize>,
}

impl RawStructInfo {
    pub(crate) fn is_nominal(&self) -> bool {
        self.is_opaque || self.mode.is_substructural()
    }
}

/// Finalized kernel-level open `:data` schema metadata used during Phase 5.5 & Phase 6.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedDataInfo {
    pub(crate) params: Vec<(Usage, Term)>,
    pub(crate) indices: Vec<(Usage, Term)>,
    pub(crate) ctors: Vec<CtorDecl>,
    pub(crate) is_prop: bool,
    pub(crate) is_opaque: bool,
    pub(crate) mode: ResourceMode,
    pub(crate) impl_deps: BTreeSet<SlotPath>,
}

/// Finalized kernel-level open `:struct` schema metadata used during Phase 5.5 & Phase 6.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedStructInfo {
    pub(crate) fields: Vec<(String, Term)>,
    pub(crate) is_opaque: bool,
    pub(crate) mode: ResourceMode,
    pub(crate) impl_deps: BTreeSet<SlotPath>,
}

impl ResolvedStructInfo {
    pub(crate) fn is_nominal(&self) -> bool {
        self.is_opaque || self.mode.is_substructural()
    }
}

/// One topologically ordered member of a second-class trait prefix-object.
#[derive(Clone, Debug)]
struct TraitMember {
    name: String,
    usage: Usage,
    /// Contract with earlier sibling refs replaced by de Bruijn `Var(i - 1 - j)`.
    contract: ObjTerm,
    /// Weighted AST cost of `contract` charged whenever cloned into a `(:using ...)` binder (`R12-S2-05`).
    contract_weight: usize,
}

/// Flattened member telescope for a trait prefix-object (`(:using $m : Trait)` / `(:bundle Trait Inst)`).
#[derive(Clone, Debug)]
struct TraitInfo {
    members: Vec<TraitMember>,
    member_index: BTreeMap<String, usize>,
}

/// Interned bitset ancestor index eliminating `O(N^2 * R)` owned-`EdgeMap` deep cloning in
/// Phase 0 and Phase 2 (`R11-S2-04`). Every distinct `MappedSpec` is stored ONCE in `ids`.
struct AncestorMap {
    ids: HashMap<MappedSpec, u32>,
    anc: Vec<Vec<u64>>,
}

impl AncestorMap {
    fn with_capacity(cap: usize) -> Self {
        Self {
            ids: HashMap::with_capacity(cap),
            anc: Vec::with_capacity(cap),
        }
    }

    fn intern(&mut self, ms: &MappedSpec) -> u32 {
        if let Some(&id) = self.ids.get(ms) {
            return id;
        }
        let id = self.anc.len() as u32;
        self.ids.insert(ms.clone(), id);
        self.anc.push(Vec::new());
        id
    }

    fn set_bit(&mut self, child_id: u32, anc_id: u32) {
        let word = (anc_id / 64) as usize;
        let bit = 1u64 << (anc_id % 64);
        let row = &mut self.anc[child_id as usize];
        if row.len() <= word {
            row.resize(word + 1, 0);
        }
        row[word] |= bit;
    }

    fn has_bit(&self, child_id: u32, anc_id: u32) -> bool {
        let word = (anc_id / 64) as usize;
        self.anc
            .get(child_id as usize)
            .and_then(|row| row.get(word))
            .is_some_and(|&w| (w & (1u64 << (anc_id % 64))) != 0)
    }

    fn union_from(&mut self, child_id: u32, parent_id: u32) {
        let p_len = self.anc[parent_id as usize].len();
        if p_len == 0 || child_id == parent_id {
            return;
        }
        if self.anc[child_id as usize].len() < p_len {
            self.anc[child_id as usize].resize(p_len, 0);
        }
        for w in 0..p_len {
            let bits = self.anc[parent_id as usize][w];
            self.anc[child_id as usize][w] |= bits;
        }
    }

    fn is_ancestor(&self, prev: &MappedSpec, cur: &MappedSpec) -> bool {
        let (Some(&pid), Some(&cid)) = (self.ids.get(prev), self.ids.get(cur)) else {
            return false;
        };
        self.has_bit(cid, pid)
    }

    fn grant_to_author_and_descendants(&mut self, author: &MappedSpec, sources: &[MappedSpec]) {
        if sources.is_empty() {
            return;
        }
        let author_id = self.intern(author);
        let src_ids: Vec<u32> = sources.iter().map(|s| self.intern(s)).collect();
        for &sid in &src_ids {
            self.set_bit(author_id, sid);
        }
        let n = self.anc.len();
        for cid in 0..n {
            if self.has_bit(cid as u32, author_id) {
                for &sid in &src_ids {
                    self.set_bit(cid as u32, sid);
                }
            }
        }
    }

    fn populate_mro_bottom_up(
        &mut self,
        store: &SpecStore,
        mro_slice: &[MappedSpec],
        compose_work: &mut usize,
    ) -> Result<(), ObjError> {
        let mut seen_local: HashSet<u32> = HashSet::with_capacity(mro_slice.len());
        for ms in mro_slice.iter().rev() {
            let ms_id = self.intern(ms);
            if let Some(node) = store.get(&ms.spec) {
                for edge in &node.parents {
                    if let ParentEdge::Static { spec, edge_map } = edge {
                        let composed_em =
                            ms.edge_map
                                .try_compose_metered(edge_map, compose_work)
                                .map_err(|m| ObjError::ResourceLimitExceeded(m.to_string()))?;
                        let parent_ms = MappedSpec {
                            spec: spec.clone(),
                            edge_map: composed_em,
                        };
                        let pid = self.intern(&parent_ms);
                        if store
                            .get(&parent_ms.spec)
                            .is_some_and(|n| !n.clauses.is_empty())
                        {
                            self.set_bit(ms_id, pid);
                        }
                        if seen_local.contains(&pid) {
                            self.union_from(ms_id, pid);
                        } else {
                            let mut raw = HashSet::new();
                            let mut rule_budget = crate::c3::MAX_C3_TOTAL_RULES;
                            collect_mapped_ancestors(
                                store,
                                &parent_ms,
                                &mut raw,
                                &mut rule_budget,
                                compose_work,
                            )?;
                            for anc in raw {
                                let aid = self.intern(&anc);
                                self.set_bit(ms_id, aid);
                            }
                        }
                    }
                }
            }
            seen_local.insert(ms_id);
        }
        Ok(())
    }
}

/// Resolve an object (`root`) from `store`, returning its C3 MRO, unified resolved slots
/// (including lowered open `:data`/`:struct` schemas), two-part hashes, and unfulfilled abstracts.
pub fn resolve_object(store: &mut SpecStore, root: SpecHash) -> Result<ResolvedObject, ObjError> {
    let mro = linearize(store, root.clone())?;

    // Phase 0: Build interned bitset ancestor map bottom-up over `mro.rev()` (`R11-S2-04`, `R13-S2-02`).
    let mut ancestors = AncestorMap::with_capacity(mro.len());
    let mut phase0_compose_work = crate::c3::MAX_C3_COMPOSE_WORK;
    ancestors.populate_mro_bottom_up(store, &mro, &mut phase0_compose_work)?;

    // Phase 1: Flatten all clauses & `Extend` blocks in base-to-derived MRO order,
    // resolving relative lexical `depth` AND applying `ms.edge_map` to BOTH contracts and bodies!
    let mut clauses_by_path: BTreeMap<SlotPath, Vec<FlatClause>> = BTreeMap::new();
    let mut sub_parents: BTreeMap<SlotPath, Vec<SubParentOp>> = BTreeMap::new();
    let mut remove_trees: Vec<RemoveTreeOp> = Vec::new();
    let mut phase1_compose_work = crate::c3::MAX_C3_COMPOSE_WORK * 4;

    for (mro_rev_idx, ms) in mro.iter().rev().enumerate() {
        let node = store
            .get(&ms.spec)
            .ok_or_else(|| ObjError::UnknownSpec(ms.spec.clone()))?
            .clone();
        let mut seq = 0usize;
        flatten_clauses(
            &node.clauses,
            &SlotPath(Vec::new()),
            ms,
            mro_rev_idx + 1,
            &mut seq,
            &mut phase1_compose_work,
            &mut clauses_by_path,
            &mut sub_parents,
            &mut remove_trees,
        )?;
    }

    // Phase 2: Unified prefix-object inheritance (including `:data` & `:struct` inheritance!).
    let mut rts_retracted_sub_parent: HashSet<usize> = HashSet::new();
    let mut phase2_firewall_edges: Vec<(SlotPath, Phase2EdgeTarget, EdgeMap)> = Vec::new();
    if !sub_parents.is_empty() {
        resolve_sub_prefix_inheritance(
            store,
            &mut clauses_by_path,
            &sub_parents,
            &mut remove_trees,
            &mut rts_retracted_sub_parent,
            &mut ancestors,
            &mut phase2_firewall_edges,
        )?;
    }

    // Phase 2.5: Expand deferred `RemoveTree` ops against the complete (Phase 1 + Phase 2) slot tree!
    apply_deferred_remove_trees(
        &remove_trees,
        &rts_retracted_sub_parent,
        &mut clauses_by_path,
        &ancestors,
    );

    // Phase 3: Apply the 7-form conflict lattice per leaf path!
    let mut resolved_abstracts: BTreeMap<SlotPath, (ObjTerm, Vec<ReadDep>)> = BTreeMap::new();
    let mut abstract_bundle_guards: BTreeMap<SlotPath, Vec<BundleGuard>> = BTreeMap::new();
    let mut abstract_extra_guarded_contracts: BTreeMap<SlotPath, Vec<(ObjTerm, Vec<BundleGuard>)>> =
        BTreeMap::new();
    let mut resolved_terms: BTreeMap<SlotPath, PendingObjTermSlot> = BTreeMap::new();
    let mut data_headers: BTreeMap<SlotPath, DataHeaderWithDeps> = BTreeMap::new();
    let mut ctor_fields: BTreeMap<SlotPath, TypedFieldsWithDeps> = BTreeMap::new();
    let mut struct_headers: BTreeMap<SlotPath, (bool, ResourceMode)> = BTreeMap::new();
    let mut struct_fields: BTreeMap<SlotPath, (ObjTerm, Vec<ReadDep>)> = BTreeMap::new();
    let mut slot_provenance: BTreeMap<SlotPath, Digest> = BTreeMap::new();

    for (path, stream) in &clauses_by_path {
        let (outcome, prov) = resolve_single_slot_clauses(path, stream, &ancestors)?;
        slot_provenance.insert(path.clone(), prov);
        match outcome {
            SlotOutcome::Removed => {}
            SlotOutcome::Abstract(contract, deps, guards, extra_guarded) => {
                resolved_abstracts.insert(path.clone(), (contract, deps));
                if !guards.is_empty() {
                    abstract_bundle_guards.insert(path.clone(), guards);
                }
                if !extra_guarded.is_empty() {
                    abstract_extra_guarded_contracts.insert(path.clone(), extra_guarded);
                }
            }
            SlotOutcome::Term(pending) => {
                resolved_terms.insert(path.clone(), pending);
            }
            SlotOutcome::DataSchema(params, indices, is_prop, is_opaque, mode, deps) => {
                data_headers.insert(
                    path.clone(),
                    (params, indices, is_prop, is_opaque, mode, deps),
                );
            }
            SlotOutcome::CtorField(fields, ret_indices, deps) => {
                ctor_fields.insert(path.clone(), (fields, ret_indices, deps));
            }
            SlotOutcome::StructSchema(is_opaque, mode) => {
                struct_headers.insert(path.clone(), (is_opaque, mode));
            }
            SlotOutcome::StructField(field_ty, deps) => {
                struct_fields.insert(path.clone(), (field_ty, deps));
            }
        }
    }

    // Phase 4: Assemble open `:data` and `:struct` schemas from surviving named child slots!
    // Pre-group children by parent slice once in `O(F)` (`R4T-T1-03`: zero `parent()` clones,
    // preserving deterministic `BTreeMap` alphabetical order within each parent).
    let mut ctors_by_parent: HashMap<&[String], Vec<_>> = HashMap::new();
    for (cpath, (fields, ret_indices, fdeps)) in &ctor_fields {
        if let Some((leaf, parent)) = cpath.0.split_last() {
            ctors_by_parent.entry(parent).or_default().push((
                leaf.as_str(),
                fields,
                ret_indices,
                fdeps,
            ));
        }
    }
    let mut raw_data_schemas: BTreeMap<SlotPath, RawDataInfo> = BTreeMap::new();
    for (dpath, (params, indices, is_prop, is_opaque, mode, header_deps)) in data_headers {
        let mut ctors = Vec::new();
        let mut ctor_index = BTreeMap::new();
        let mut impl_deps: BTreeSet<SlotPath> = header_deps
            .iter()
            .filter_map(|d| match d {
                ReadDep::Impl { path, .. } => Some(path.clone()),
                _ => None,
            })
            .collect();
        if let Some(children) = ctors_by_parent.get(dpath.0.as_slice()) {
            for &(cname, fields, ret_indices, fdeps) in children {
                let idx = ctors.len();
                ctor_index.insert(cname.to_string(), idx);
                ctors.push((cname.to_string(), fields.clone(), ret_indices.clone()));
                for d in fdeps {
                    if let ReadDep::Impl { path, .. } = d {
                        impl_deps.insert(path.clone());
                    }
                }
            }
        }
        raw_data_schemas.insert(
            dpath,
            RawDataInfo {
                params,
                indices,
                ctors,
                is_prop,
                is_opaque,
                mode,
                impl_deps,
                ctor_index,
            },
        );
    }

    let mut fields_by_parent: HashMap<&[String], Vec<_>> = HashMap::new();
    for (fpath, (fty, fdeps)) in &struct_fields {
        if let Some((leaf, parent)) = fpath.0.split_last() {
            fields_by_parent
                .entry(parent)
                .or_default()
                .push((leaf.as_str(), fty, fdeps));
        }
    }
    let mut raw_struct_schemas: BTreeMap<SlotPath, RawStructInfo> = BTreeMap::new();
    for (spath, (is_opaque, mode)) in struct_headers {
        let mut fields = Vec::new();
        let mut field_index = BTreeMap::new();
        let mut impl_deps: BTreeSet<SlotPath> = BTreeSet::new();
        if let Some(children) = fields_by_parent.get(spath.0.as_slice()) {
            for &(fname, fty, fdeps) in children {
                let idx = fields.len();
                field_index.insert(fname.to_string(), idx);
                fields.push((fname.to_string(), fty.clone()));
                for d in fdeps {
                    if let ReadDep::Impl { path, .. } = d {
                        impl_deps.insert(path.clone());
                    }
                }
            }
        }
        raw_struct_schemas.insert(
            spath,
            RawStructInfo {
                fields,
                is_opaque,
                mode,
                impl_deps,
                field_index,
            },
        );
    }

    // Record orphan `:ctor` / `:field` child paths (no owning header yet) + their referenced
    // type dependencies for scoped mutant cache soundness (`R12-S5-01`, `R13-S5-01`).
    let mut orphan_schema_deps: BTreeMap<SlotPath, Vec<SlotPath>> = BTreeMap::new();
    for (cpath, (fields, ret_indices, fdeps)) in &ctor_fields {
        if !cpath
            .parent()
            .is_some_and(|p| raw_data_schemas.contains_key(&p))
        {
            let mut dep_set: BTreeSet<SlotPath> = fdeps.iter().map(|d| d.path().clone()).collect();
            for (_, fty) in fields {
                collect_obj_refs(fty, &mut dep_set);
            }
            for ridx in ret_indices {
                collect_obj_refs(ridx, &mut dep_set);
            }
            orphan_schema_deps.insert(cpath.clone(), dep_set.into_iter().collect());
        }
    }
    for (fpath, (fty, fdeps)) in &struct_fields {
        if !fpath
            .parent()
            .is_some_and(|p| raw_struct_schemas.contains_key(&p))
        {
            let mut dep_set: BTreeSet<SlotPath> = fdeps.iter().map(|d| d.path().clone()).collect();
            collect_obj_refs(fty, &mut dep_set);
            orphan_schema_deps.insert(fpath.clone(), dep_set.into_iter().collect());
        }
    }

    // Phase 5: Lower high-level typed `ObjTerm` constructs (`Ctor::ByName`, `MatchData`,
    // `NewStruct`, `WithStruct`, `UsingPi`/`UsingLam`/`Bundle`/`BundleVar`, Data/Struct type refs)
    // down to core `ObjTerm` (retaining only `Infer` / `Auto` for Phase 5.5 synthesis)!
    let empty_traits: BTreeMap<SlotPath, TraitInfo> = BTreeMap::new();
    let all_known_slots: BTreeSet<SlotPath> = resolved_abstracts
        .keys()
        .chain(resolved_terms.keys())
        .chain(raw_data_schemas.keys())
        .chain(raw_struct_schemas.keys())
        .cloned()
        .collect();

    // 5.1: Topologically lower non-nominal `:struct` field types bottom-up (O(V + E), rejecting
    // cyclic non-nominal structs with `SlotDependencyCycle` AND bounding cumulative expanded
    // `RecordTy` AST nodes against exponential DAG OOM bombs, `R2-S2-02`, `R6-S2-04`),
    // then lower nominal `:struct`s and `:data` schemas and convert finalized schemas to kernel `Term`.
    let mut lowered_obj_structs: BTreeMap<SlotPath, RawStructInfo> = BTreeMap::new();
    let mut struct_node_counts: BTreeMap<SlotPath, usize> = BTreeMap::new();
    let mut schema_ref_deps: BTreeMap<SlotPath, BTreeSet<SlotPath>> = BTreeMap::new();
    let mut total_object_lowered_nodes: usize = 0;
    {
        let mut visited: BTreeSet<SlotPath> = BTreeSet::new();
        let mut visiting: BTreeSet<SlotPath> = BTreeSet::new();
        let mut total_struct_nodes: usize = 0;

        // Iterative post-order DFS over non-nominal structs (`O(1)` Rust stack, `R9-S2-04`).
        let mut lower_non_nominal_iter =
            |root_sp: &SlotPath,
             visited: &mut BTreeSet<SlotPath>,
             visiting: &mut BTreeSet<SlotPath>,
             out: &mut BTreeMap<SlotPath, RawStructInfo>,
             struct_node_counts: &mut BTreeMap<SlotPath, usize>,
             schema_ref_deps: &mut BTreeMap<SlotPath, BTreeSet<SlotPath>>,
             object_lowered_nodes: &mut usize|
             -> Result<(), ObjError> {
                enum Step {
                    Enter(SlotPath),
                    Finish(SlotPath),
                }
                let mut stack = vec![Step::Enter(root_sp.clone())];
                while let Some(step) = stack.pop() {
                    match step {
                        Step::Enter(sp) => {
                            if visited.contains(&sp) {
                                continue;
                            }
                            if !visiting.insert(sp.clone()) {
                                return Err(ObjError::SlotDependencyCycle(sp));
                            }
                            stack.push(Step::Finish(sp.clone()));
                            let raw = &raw_struct_schemas[&sp];
                            let mut refs = BTreeSet::new();
                            for (_, fty) in &raw.fields {
                                collect_obj_refs(fty, &mut refs);
                            }
                            for dep in refs.into_iter().rev() {
                                if let Some(ds) = raw_struct_schemas.get(&dep)
                                    && !ds.is_nominal()
                                {
                                    if visiting.contains(&dep) {
                                        return Err(ObjError::SlotDependencyCycle(dep));
                                    }
                                    if !visited.contains(&dep) {
                                        stack.push(Step::Enter(dep));
                                    }
                                }
                            }
                        }
                        Step::Finish(sp) => {
                            if visited.contains(&sp) {
                                continue;
                            }
                            let mut info = raw_struct_schemas[&sp].clone();
                            let mut bdeps = Vec::new();
                            let before_nodes = total_struct_nodes;
                            let mut ctx = LowerCtx {
                                caller: &sp,
                                impl_deps: &info.impl_deps,
                                data_schemas: &raw_data_schemas,
                                struct_schemas: out,
                                struct_node_counts,
                                traits: &empty_traits,
                                known_slots: &all_known_slots,
                                bundle_guards: &[],
                                bundle_guard_index: OnceCell::new(),
                                bundle_deps: &mut bdeps,
                                lowered_nodes: &mut total_struct_nodes,
                                object_lowered_nodes,
                            };
                            for (_, fty) in &mut info.fields {
                                *fty = lower_obj_term(fty, &mut ctx)?;
                            }
                            if !bdeps.is_empty() || !info.impl_deps.is_empty() {
                                let entry = schema_ref_deps.entry(sp.clone()).or_default();
                                for d in bdeps {
                                    if d != sp {
                                        entry.insert(d);
                                    }
                                }
                                for d in &info.impl_deps {
                                    if d != &sp {
                                        entry.insert(d.clone());
                                    }
                                }
                            }
                            let own_cost = total_struct_nodes
                                .saturating_sub(before_nodes)
                                .saturating_add(1);
                            struct_node_counts.insert(sp.clone(), own_cost);
                            visiting.remove(&sp);
                            visited.insert(sp.clone());
                            out.insert(sp, info);
                        }
                    }
                }
                Ok(())
            };

        // Pre-seed all nominal structs so non-nominal structs referencing nominal structs
        // AND nominal structs referencing later-alphabetical nominal structs lower cleanly (`R3-S2-05`).
        for (sp, info) in &raw_struct_schemas {
            if info.is_nominal() {
                lowered_obj_structs.insert(sp.clone(), info.clone());
            }
        }
        for (sp, info) in &raw_struct_schemas {
            if !info.is_nominal() {
                lower_non_nominal_iter(
                    sp,
                    &mut visited,
                    &mut visiting,
                    &mut lowered_obj_structs,
                    &mut struct_node_counts,
                    &mut schema_ref_deps,
                    &mut total_object_lowered_nodes,
                )?;
            }
        }
        for (sp, info) in &raw_struct_schemas {
            if info.is_nominal() {
                let mut lowered = info.clone();
                let mut bdeps = Vec::new();
                let mut nodes = 0usize;
                let mut ctx = LowerCtx {
                    caller: sp,
                    impl_deps: &info.impl_deps,
                    data_schemas: &raw_data_schemas,
                    struct_schemas: &lowered_obj_structs,
                    struct_node_counts: &struct_node_counts,
                    traits: &empty_traits,
                    known_slots: &all_known_slots,
                    bundle_guards: &[],
                    bundle_guard_index: OnceCell::new(),
                    bundle_deps: &mut bdeps,
                    lowered_nodes: &mut nodes,
                    object_lowered_nodes: &mut total_object_lowered_nodes,
                };
                for (_, fty) in &mut lowered.fields {
                    *fty = lower_obj_term(fty, &mut ctx)?;
                }
                if !bdeps.is_empty() || !info.impl_deps.is_empty() {
                    let entry = schema_ref_deps.entry(sp.clone()).or_default();
                    for d in bdeps {
                        if &d != sp {
                            entry.insert(d);
                        }
                    }
                    for d in &info.impl_deps {
                        if d != sp {
                            entry.insert(d.clone());
                        }
                    }
                }
                lowered_obj_structs.insert(sp.clone(), lowered);
            }
        }
    }

    let mut lowered_obj_data = raw_data_schemas.clone();
    for (dp, info) in &mut lowered_obj_data {
        let mut bdeps = Vec::new();
        let mut nodes = 0usize;
        let mut ctx = LowerCtx {
            caller: dp,
            impl_deps: &info.impl_deps,
            data_schemas: &raw_data_schemas,
            struct_schemas: &lowered_obj_structs,
            struct_node_counts: &struct_node_counts,
            traits: &empty_traits,
            known_slots: &all_known_slots,
            bundle_guards: &[],
            bundle_guard_index: OnceCell::new(),
            bundle_deps: &mut bdeps,
            lowered_nodes: &mut nodes,
            object_lowered_nodes: &mut total_object_lowered_nodes,
        };
        for (_, pty) in &mut info.params {
            *pty = lower_obj_term(pty, &mut ctx)?;
        }
        for (_, ity) in &mut info.indices {
            *ity = lower_obj_term(ity, &mut ctx)?;
        }
        for (_, cfields, ret_indices) in &mut info.ctors {
            for (_, fty) in cfields {
                *fty = lower_obj_term(fty, &mut ctx)?;
            }
            for ridx in ret_indices {
                *ridx = lower_obj_term(ridx, &mut ctx)?;
            }
        }
        if !bdeps.is_empty() || !info.impl_deps.is_empty() {
            let entry = schema_ref_deps.entry(dp.clone()).or_default();
            for d in bdeps {
                if &d != dp {
                    entry.insert(d);
                }
            }
            for d in &info.impl_deps {
                if d != dp {
                    entry.insert(d.clone());
                }
            }
        }
    }

    // 5.2: Discover all second-class trait prefixes referenced by `UsingPi`/`UsingLam`/`Bundle`/`BundleVar`
    // and build their canonically sorted flattened `TraitInfo` telescopes!
    let mut trait_refs: BTreeSet<SlotPath> = BTreeSet::new();
    for (ct, _) in resolved_abstracts.values() {
        collect_trait_refs(ct, &mut trait_refs);
    }
    for pt in resolved_terms.values() {
        collect_trait_refs(&pt.contract, &mut trait_refs);
        for l in &pt.layers {
            collect_trait_refs(&l.contract, &mut trait_refs);
            collect_trait_refs(&l.term, &mut trait_refs);
        }
    }
    let traits = build_trait_infos(
        &trait_refs,
        &resolved_abstracts,
        &abstract_bundle_guards,
        &resolved_terms,
        &lowered_obj_data,
        &lowered_obj_structs,
        &struct_node_counts,
        &all_known_slots,
        &mut total_object_lowered_nodes,
    )?;

    // 5.3: Lower abstract and term contracts & bodies (enforcing subjective opacity + flattening trait bundles!).
    let mut lowered_obj_abstracts: BTreeMap<SlotPath, ObjTerm> = BTreeMap::new();
    let mut abstract_impl_deps: BTreeMap<SlotPath, BTreeSet<SlotPath>> = BTreeMap::new();
    for (p, (ct, deps)) in resolved_abstracts {
        let impl_deps: BTreeSet<SlotPath> = deps
            .iter()
            .filter_map(|d| match d {
                ReadDep::Impl { path, .. } => Some(path.clone()),
                _ => None,
            })
            .collect();
        let mut bdeps = Vec::new();
        let mut nodes = 0usize;
        let abs_guards = abstract_bundle_guards
            .get(&p)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let mut ctx = LowerCtx {
            caller: &p,
            impl_deps: &impl_deps,
            data_schemas: &lowered_obj_data,
            struct_schemas: &lowered_obj_structs,
            struct_node_counts: &struct_node_counts,
            traits: &traits,
            known_slots: &all_known_slots,
            bundle_guards: abs_guards,
            bundle_guard_index: OnceCell::new(),
            bundle_deps: &mut bdeps,
            lowered_nodes: &mut nodes,
            object_lowered_nodes: &mut total_object_lowered_nodes,
        };
        let lowered_ct = lower_obj_term(&ct, &mut ctx)?;
        if let Some(extras) = abstract_extra_guarded_contracts.get(&p) {
            for (ect, eguards) in extras {
                let mut e_bdeps = Vec::new();
                let mut e_nodes = 0usize;
                let mut ectx = LowerCtx {
                    caller: &p,
                    impl_deps: &impl_deps,
                    data_schemas: &lowered_obj_data,
                    struct_schemas: &lowered_obj_structs,
                    struct_node_counts: &struct_node_counts,
                    traits: &traits,
                    known_slots: &all_known_slots,
                    bundle_guards: eguards,
                    bundle_guard_index: OnceCell::new(),
                    bundle_deps: &mut e_bdeps,
                    lowered_nodes: &mut e_nodes,
                    object_lowered_nodes: &mut total_object_lowered_nodes,
                };
                let lowered_ect = lower_obj_term(ect, &mut ectx)?;
                if lowered_ect != lowered_ct {
                    return Err(ObjError::OverrideContractMismatch {
                        path: p.clone(),
                        expected: Box::new(lowered_ect),
                        found: Box::new(lowered_ct),
                    });
                }
            }
        }
        lowered_obj_abstracts.insert(p.clone(), lowered_ct);
        if !bdeps.is_empty() || !deps.is_empty() {
            let entry = schema_ref_deps.entry(p.clone()).or_default();
            for d in bdeps {
                if d != p {
                    entry.insert(d);
                }
            }
            for d in &deps {
                if d.path() != &p {
                    entry.insert(d.path().clone());
                }
            }
        }
        abstract_impl_deps.insert(p, impl_deps);
    }

    // Identify all concrete type-alias slots (`:Type u` or `Pi(..., :Type u)`) so references
    // automatically upgrade `ReadDep::Interface` -> `ReadDep::Impl` and unfold transparently!
    let type_aliases: BTreeSet<SlotPath> = resolved_terms
        .iter()
        .filter(|(_, pt)| is_obj_type_alias_contract(&pt.contract))
        .map(|(p, _)| p.clone())
        .collect();

    // Precompute lowered contracts of all abstract and term slots so callers referencing
    // a slot whose contract mentions a type alias automatically pull in `ReadDep::Impl(alias)`.
    let mut lowered_contracts: BTreeMap<SlotPath, ObjTerm> = lowered_obj_abstracts.clone();
    for (p, pt) in &resolved_terms {
        // Collect `ReadDep::Impl` from layers so contracts using `(:unfold OpaqueStruct)` pass (AUD-051).
        let ct_impls: BTreeSet<SlotPath> = pt
            .layers
            .iter()
            .flat_map(|l| l.deps.iter())
            .filter_map(|d| match d {
                ReadDep::Impl { path, .. } => Some(path.clone()),
                _ => None,
            })
            .collect();
        let mut bdeps = Vec::new();
        let mut nodes = 0usize;
        let mut ctx = LowerCtx {
            caller: p,
            impl_deps: &ct_impls,
            data_schemas: &lowered_obj_data,
            struct_schemas: &lowered_obj_structs,
            struct_node_counts: &struct_node_counts,
            traits: &traits,
            known_slots: &all_known_slots,
            bundle_guards: &pt.contract_bundle_guards,
            bundle_guard_index: OnceCell::new(),
            bundle_deps: &mut bdeps,
            lowered_nodes: &mut nodes,
            object_lowered_nodes: &mut total_object_lowered_nodes,
        };
        let lowered_ct = lower_obj_term(&pt.contract, &mut ctx)?;
        for (ect, eguards) in &pt.extra_guarded_contracts {
            let mut e_bdeps = Vec::new();
            let mut e_nodes = 0usize;
            let mut ectx = LowerCtx {
                caller: p,
                impl_deps: &ct_impls,
                data_schemas: &lowered_obj_data,
                struct_schemas: &lowered_obj_structs,
                struct_node_counts: &struct_node_counts,
                traits: &traits,
                known_slots: &all_known_slots,
                bundle_guards: eguards,
                bundle_guard_index: OnceCell::new(),
                bundle_deps: &mut e_bdeps,
                lowered_nodes: &mut e_nodes,
                object_lowered_nodes: &mut total_object_lowered_nodes,
            };
            let lowered_ect = lower_obj_term(ect, &mut ectx)?;
            if lowered_ect != lowered_ct {
                return Err(ObjError::OverrideContractMismatch {
                    path: p.clone(),
                    expected: Box::new(lowered_ect),
                    found: Box::new(lowered_ct),
                });
            }
        }
        lowered_contracts.insert(p.clone(), lowered_ct);
        if !bdeps.is_empty() {
            let entry = schema_ref_deps.entry(p.clone()).or_default();
            for d in bdeps {
                if &d != p {
                    entry.insert(d);
                }
            }
        }
    }

    let mut lowered_obj_terms: BTreeMap<SlotPath, PendingObjTermSlot> = BTreeMap::new();
    for (p, mut pt) in resolved_terms {
        pt.contract = lowered_contracts[&p].clone();
        for layer in &mut pt.layers {
            let impl_deps: BTreeSet<SlotPath> = layer
                .deps
                .iter()
                .filter_map(|d| match d {
                    ReadDep::Impl { path, .. } => Some(path.clone()),
                    _ => None,
                })
                .collect();
            let mut bundle_deps = Vec::new();
            let mut nodes = 0usize;
            // Lower `layer.contract` with `layer.contract_bundle_guards` (inherited from `pt.contract`
            // on contract-less `Override`/`Default`, `R9-S2-01`) so `layer.contract` and `pt.contract`
            // NEVER diverge under `EdgeMap` virtualization remaps!
            {
                let mut ct_ctx = LowerCtx {
                    caller: &p,
                    impl_deps: &impl_deps,
                    data_schemas: &lowered_obj_data,
                    struct_schemas: &lowered_obj_structs,
                    struct_node_counts: &struct_node_counts,
                    traits: &traits,
                    known_slots: &all_known_slots,
                    bundle_guards: &layer.contract_bundle_guards,
                    bundle_guard_index: OnceCell::new(),
                    bundle_deps: &mut bundle_deps,
                    lowered_nodes: &mut nodes,
                    object_lowered_nodes: &mut total_object_lowered_nodes,
                };
                layer.contract = lower_obj_term(&layer.contract, &mut ct_ctx)?;
                if layer.contract != pt.contract {
                    return Err(ObjError::OverrideContractMismatch {
                        path: p.clone(),
                        expected: Box::new(pt.contract.clone()),
                        found: Box::new(layer.contract.clone()),
                    });
                }
            }
            let mut ctx = LowerCtx {
                caller: &p,
                impl_deps: &impl_deps,
                data_schemas: &lowered_obj_data,
                struct_schemas: &lowered_obj_structs,
                struct_node_counts: &struct_node_counts,
                traits: &traits,
                known_slots: &all_known_slots,
                bundle_guards: &layer.bundle_guards,
                bundle_guard_index: OnceCell::new(),
                bundle_deps: &mut bundle_deps,
                lowered_nodes: &mut nodes,
                object_lowered_nodes: &mut total_object_lowered_nodes,
            };
            layer.term = lower_obj_term(&layer.term, &mut ctx)?;
            // Prune `ReadDep` entries pointing at `DataSchema`/`StructSchema` child markers
            // that were subsumed into their parent schema, replacing them with the parent schema dep.
            let mut norm_deps = Vec::with_capacity(layer.deps.len() + bundle_deps.len());
            for d in &layer.deps {
                let dp = d.path();
                if let Some(parent) = dp.parent()
                    && (lowered_obj_data.contains_key(&parent)
                        || lowered_obj_structs.contains_key(&parent))
                    && !lowered_contracts.contains_key(dp)
                    && !lowered_obj_data.contains_key(dp)
                    && !lowered_obj_structs.contains_key(dp)
                {
                    norm_deps.push(d.with_depth_and_path(0, parent));
                } else if let ReadDep::Interface {
                    depth,
                    path: ref ip,
                } = *d
                    && type_aliases.contains(ip)
                {
                    norm_deps.push(ReadDep::Impl {
                        depth,
                        path: ip.clone(),
                    });
                } else {
                    norm_deps.push(d.clone());
                }
            }
            for bp in bundle_deps {
                if bp != p {
                    schema_ref_deps
                        .entry(p.clone())
                        .or_default()
                        .insert(bp.clone());
                }
                if type_aliases.contains(&bp) {
                    norm_deps.push(ReadDep::Impl { depth: 0, path: bp });
                } else {
                    norm_deps.push(ReadDep::Interface { depth: 0, path: bp });
                }
            }
            // Also pull in any type aliases (and schemas) transitively exposed by lowering
            // `:struct` / `:data` schemas or `:ctor` references into `layer.contract` / `layer.term`,
            // OR mentioned in any referenced slot's contract (AUD-035)!
            let mut worklist: Vec<SlotPath> = Vec::new();
            let mut initial = BTreeSet::new();
            collect_obj_final_slots(&layer.contract, &mut initial);
            collect_obj_final_slots(&layer.term, &mut initial);
            for d in &norm_deps {
                // Do NOT seed `d.path()` itself for `PriorInterface`/`PriorImpl`: a cooperative
                // override reads `layers[idx - 1]`, NOT `final` `p` (`R4-S2-01`)!
                if !d.is_prior() {
                    initial.insert(d.path().clone());
                }
                if let Some(dep_ct) = lowered_contracts.get(d.path()) {
                    collect_obj_final_slots(dep_ct, &mut initial);
                }
            }
            worklist.extend(initial);
            let mut seen_globals: BTreeSet<SlotPath> = BTreeSet::new();
            while let Some(gsp) = worklist.pop() {
                if !seen_globals.insert(gsp.clone()) {
                    continue;
                }
                if type_aliases.contains(&gsp) {
                    norm_deps.push(ReadDep::Impl {
                        depth: 0,
                        path: gsp.clone(),
                    });
                    // Do NOT transitively flatten `alias_body_globals` into every caller's `deps`:
                    // `ReadDep::Impl` is already hashed & inserted transitively by Phase 6,
                    // `infer.rs`, and `cache.rs`, keeping `deps` `O(1)` per alias hop instead of `O(N^2)`!
                    if let Some(alias_ct) = lowered_contracts.get(&gsp) {
                        let mut next = BTreeSet::new();
                        collect_obj_final_slots(alias_ct, &mut next);
                        worklist.extend(next);
                    }
                } else if let Some(dinfo) = lowered_obj_data.get(&gsp) {
                    norm_deps.push(ReadDep::Interface {
                        depth: 0,
                        path: gsp,
                    });
                    let mut next = BTreeSet::new();
                    for (_, pty) in dinfo.params.iter().chain(dinfo.indices.iter()) {
                        collect_obj_final_slots(pty, &mut next);
                    }
                    for (_, cfields, ret_indices) in &dinfo.ctors {
                        for (_, fty) in cfields {
                            collect_obj_final_slots(fty, &mut next);
                        }
                        for r in ret_indices {
                            collect_obj_final_slots(r, &mut next);
                        }
                    }
                    worklist.extend(next);
                } else if let Some(sinfo) = lowered_obj_structs.get(&gsp) {
                    norm_deps.push(ReadDep::Interface {
                        depth: 0,
                        path: gsp,
                    });
                    let mut next = BTreeSet::new();
                    for (_, fty) in &sinfo.fields {
                        collect_obj_final_slots(fty, &mut next);
                    }
                    worklist.extend(next);
                } else if let Some(ct) = lowered_contracts.get(&gsp) {
                    // Transitive non-alias contract dependency (R2-S2-11a): e.g. `K` mentioned inside
                    // `P`'s dependent contract must enter `local_env` so kernel `is_prop` sees `K`!
                    norm_deps.push(ReadDep::Interface {
                        depth: 0,
                        path: gsp,
                    });
                    let mut next = BTreeSet::new();
                    collect_obj_final_slots(ct, &mut next);
                    worklist.extend(next);
                }
            }
            norm_deps.sort();
            norm_deps.dedup();
            layer.deps = norm_deps;
        }
        lowered_obj_terms.insert(p, pt);
    }

    // Compute deterministic `firewall_digest` over active non-identity `EdgeMap`s & surviving `BundleGuard`s (`R9-S5-01`, `R10-S5-02`).
    let mut fh = CanonicalHasher::new(b"glam:resolved-firewall:v3");
    let non_id_mro: Vec<&MappedSpec> = mro.iter().filter(|ms| !ms.edge_map.is_identity()).collect();
    fh.write_usize(non_id_mro.len());
    for ms in non_id_mro {
        let ch = ms.spec.as_content_hash();
        fh.write_u8(ch.alg.id()).write_bytes(&ch.bytes);
        ms.edge_map.encode(&mut fh);
    }
    fh.write_usize(phase2_firewall_edges.len());
    for (pfx, tgt, em) in &phase2_firewall_edges {
        pfx.encode(&mut fh);
        tgt.encode(&mut fh);
        em.encode(&mut fh);
    }
    fh.write_usize(abstract_bundle_guards.len());
    for (sp, gs) in &abstract_bundle_guards {
        sp.encode(&mut fh);
        fh.write_usize(gs.len());
        for bg in gs {
            bg.encode(&mut fh);
        }
    }
    let term_bgs: Vec<(&SlotPath, &PendingObjTermSlot)> = lowered_obj_terms
        .iter()
        .filter(|(_, pt)| {
            !pt.contract_bundle_guards.is_empty()
                || pt
                    .layers
                    .iter()
                    .any(|l| !l.bundle_guards.is_empty() || !l.contract_bundle_guards.is_empty())
        })
        .collect();
    fh.write_usize(term_bgs.len());
    for (sp, pt) in term_bgs {
        sp.encode(&mut fh);
        fh.write_usize(pt.contract_bundle_guards.len());
        for bg in &pt.contract_bundle_guards {
            bg.encode(&mut fh);
        }
        fh.write_usize(pt.layers.len());
        for l in &pt.layers {
            fh.write_usize(l.bundle_guards.len());
            for bg in &l.bundle_guards {
                bg.encode(&mut fh);
            }
            fh.write_usize(l.contract_bundle_guards.len());
            for bg in &l.contract_bundle_guards {
                bg.encode(&mut fh);
            }
        }
    }
    let firewall_digest = fh.finish();

    // Phase 5.5: Synthesize erased implicit arguments (`ObjTerm::Infer`, `ObjTerm::Auto`, omitted `:ctor` type-args),
    // desugar `:Record`/`:record`/`:proj` into canonical single-constructor inductives, lower `(:proj expr field)`
    // on nominal `:opaque`/`:linear`/`:unique` `:struct`s, AND convert all lowered schemas & `ObjTerm`s into
    // finalized `glam_kernel::Term`s before Phase 6 hashing!
    let (lowered_data, lowered_structs, lowered_terms, lowered_abstracts) =
        crate::infer::synthesize_object_implicits(
            &lowered_obj_data,
            &lowered_obj_structs,
            lowered_obj_terms,
            lowered_obj_abstracts,
            &abstract_impl_deps,
            &type_aliases,
        )?;

    // Phase 6: Compute two-part hashes (`InterfaceHash`, `ImplHash`) & assemble `ResolvedObject`.
    let mut iface_hashes: BTreeMap<SlotPath, InterfaceHash> = BTreeMap::new();
    for (p, ct) in &lowered_abstracts {
        iface_hashes.insert(p.clone(), hash_interface(ct));
    }
    for (p, t) in &lowered_terms {
        iface_hashes.insert(p.clone(), hash_interface(&t.contract));
    }
    let mut data_hashes: BTreeMap<SlotPath, (InterfaceHash, ImplHash)> = BTreeMap::new();
    for (p, info) in &lowered_data {
        let (ih, mh) = hash_data_decl(
            &info.params,
            &info.indices,
            &info.ctors,
            info.is_prop,
            info.is_opaque,
            info.mode,
        );
        iface_hashes.insert(p.clone(), ih);
        data_hashes.insert(p.clone(), (ih, mh));
    }
    let mut struct_hashes: BTreeMap<SlotPath, (InterfaceHash, ImplHash)> = BTreeMap::new();
    for (p, info) in &lowered_structs {
        let (ih, mh) = hash_struct_decl(&info.fields, info.is_opaque, info.mode);
        iface_hashes.insert(p.clone(), ih);
        struct_hashes.insert(p.clone(), (ih, mh));
    }

    let (term_layers, impl_hashes) = compute_layer_and_impl_hashes(
        &lowered_terms,
        &lowered_abstracts,
        &iface_hashes,
        &lowered_data,
        &lowered_structs,
    )?;

    let mut slots = BTreeMap::new();
    let mut unfulfilled_abstracts = Vec::new();

    for (p, contract) in lowered_abstracts {
        unfulfilled_abstracts.push(p.clone());
        let interface_hash = iface_hashes[&p];
        let impl_deps = abstract_impl_deps.remove(&p).unwrap_or_default();
        slots.insert(
            p,
            ResolvedSlot::Abstract {
                contract,
                impl_deps,
                interface_hash,
            },
        );
    }

    for (p, t) in lowered_terms {
        let interface_hash = iface_hashes[&p];
        let impl_hash = impl_hashes[&p];
        let layers = term_layers[&p].clone();
        slots.insert(
            p,
            ResolvedSlot::Term {
                contract: t.contract,
                layers,
                interface_hash,
                impl_hash,
                contract_replaced: t.contract_replaced,
            },
        );
    }
    for (p, info) in lowered_data {
        let (interface_hash, impl_hash) = data_hashes[&p];
        slots.insert(
            p,
            ResolvedSlot::DataDecl {
                params: info.params,
                indices: info.indices,
                ctors: info.ctors,
                is_prop: info.is_prop,
                is_opaque: info.is_opaque,
                mode: info.mode,
                impl_deps: info.impl_deps,
                interface_hash,
                impl_hash,
            },
        );
    }
    for (p, info) in lowered_structs {
        let (interface_hash, impl_hash) = struct_hashes[&p];
        slots.insert(
            p,
            ResolvedSlot::StructDecl {
                fields: info.fields,
                is_opaque: info.is_opaque,
                mode: info.mode,
                impl_deps: info.impl_deps,
                interface_hash,
                impl_hash,
            },
        );
    }

    Ok(ResolvedObject {
        root_spec: root,
        mro,
        slots,
        unfulfilled_abstracts,
        slot_provenance,
        firewall_digest,
        orphan_schema_deps,
        schema_ref_deps,
    })
}

// ============================================================================
// Phase 0 & 1 Helpers: Ancestry, `Extend` Flattening, Relative `depth` & `EdgeMap`
// ============================================================================

/// Iterative `O(1)`-stack non-empty ancestor closure (`R9-S2-04`, `R12-S2-04`).
/// Walks through empty intermediate `SpecNode`s via `visited` while recording only
/// ancestors whose `SpecNode` carries clauses (`!clauses.is_empty()`), enforcing
/// BOTH `MAX_C3_NODES` AND cumulative `PathMap` rule budget (`MAX_C3_TOTAL_RULES`).
fn collect_mapped_ancestors(
    store: &SpecStore,
    root_ms: &MappedSpec,
    out: &mut HashSet<MappedSpec>,
    rule_budget: &mut usize,
    compose_work: &mut usize,
) -> Result<(), ObjError> {
    let root_rules = root_ms.edge_map.rule_count();
    if root_rules > *rule_budget {
        return Err(ObjError::ResourceLimitExceeded(format!(
            "ancestor closure exceeded cumulative PathMap rule limit ({})",
            crate::c3::MAX_C3_TOTAL_RULES
        )));
    }
    *rule_budget -= root_rules;
    let mut visited: HashSet<MappedSpec> = HashSet::new();
    let mut stack = vec![root_ms.clone()];
    while let Some(ms) = stack.pop() {
        if let Some(node) = store.get(&ms.spec) {
            for edge in &node.parents {
                if let ParentEdge::Static { spec, edge_map } = edge {
                    let composed_em = ms
                        .edge_map
                        .try_compose_metered(edge_map, compose_work)
                        .map_err(|m| ObjError::ResourceLimitExceeded(m.to_string()))?;
                    let parent_ms = MappedSpec {
                        spec: spec.clone(),
                        edge_map: composed_em,
                    };
                    if visited.insert(parent_ms.clone()) {
                        if visited.len() > crate::c3::MAX_C3_NODES {
                            return Err(ObjError::ResourceLimitExceeded(format!(
                                "ancestor closure exceeded maximum node limit ({})",
                                crate::c3::MAX_C3_NODES
                            )));
                        }
                        let rcount = parent_ms.edge_map.rule_count();
                        if rcount > *rule_budget {
                            return Err(ObjError::ResourceLimitExceeded(format!(
                                "ancestor closure exceeded cumulative PathMap rule limit ({})",
                                crate::c3::MAX_C3_TOTAL_RULES
                            )));
                        }
                        *rule_budget -= rcount;
                        if store
                            .get(&parent_ms.spec)
                            .is_some_and(|n| !n.clauses.is_empty())
                        {
                            out.insert(parent_ms.clone());
                        }
                        stack.push(parent_ms);
                    }
                }
            }
        }
    }
    Ok(())
}

fn body_deps(body: &SlotBody) -> &[ReadDep] {
    match body {
        SlotBody::Term { deps, .. }
        | SlotBody::DataSchema { deps, .. }
        | SlotBody::CtorField { deps, .. }
        | SlotBody::StructField { deps, .. } => deps,
        SlotBody::StructSchema { .. } => &[],
    }
}

/// Capture `(mapped_dir, orig_dir, target_prefix, refs_map)` guards for every unguarded
/// directory-level trait/bundle reference (`Bundle.inst_ref`, `Bundle.trait_ref`,
/// `UsingPi.trait_ref`, `UsingLam.trait_ref`, `BundleVar.trait_ref`) whenever
/// `edge_map.refs()` is non-identity (`R7-S2-02`, `R8-S2-03`, `R15-S2-02`).
fn collect_term_bundle_guards(
    term: &ObjTerm,
    raw_prefix: &SlotPath,
    target_prefix: &SlotPath,
    edge_map: &EdgeMap,
    out: &mut Vec<BundleGuard>,
) {
    if edge_map.refs().is_identity() {
        return;
    }
    let mut shared_refs: Option<(Arc<PathMap>, Digest)> = None;
    let mut seen_ids: HashSet<String> = out.iter().map(|bg| bg.id_hex().to_string()).collect();
    let mut push_dir_guard = |sr: &SchemaRef| {
        if let SchemaRef::Final { depth, path } = sr
            && let Ok(orig_dir) = SlotPath::resolve_relative(raw_prefix, *depth, path)
            && let Ok(rel) = edge_map.refs().apply_dir_prefix(&orig_dir)
        {
            let mapped_dir = if target_prefix.is_empty() {
                rel
            } else {
                target_prefix.join(&rel)
            };
            let (refs_arc, refs_hash) = shared_refs.get_or_insert_with(|| {
                let pm = Arc::new(edge_map.refs().clone());
                let h = hash_path_map(&pm);
                (pm, h)
            });
            let bg = BundleGuard::single_arc(
                mapped_dir,
                orig_dir,
                target_prefix.clone(),
                Arc::clone(refs_arc),
                *refs_hash,
            );
            if seen_ids.insert(bg.id_hex().to_string()) {
                out.push(bg);
            }
        }
    };
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        match cur {
            ObjTerm::Bundle {
                trait_ref,
                inst_ref,
                guard_id,
                trait_guard_id,
            } => {
                if guard_id.is_none() {
                    push_dir_guard(inst_ref);
                }
                if trait_guard_id.is_none() {
                    push_dir_guard(trait_ref);
                }
            }
            ObjTerm::UsingPi {
                trait_ref,
                guard_id: None,
                ..
            }
            | ObjTerm::UsingLam {
                trait_ref,
                guard_id: None,
                ..
            }
            | ObjTerm::BundleVar {
                trait_ref,
                guard_id: None,
                ..
            } => {
                push_dir_guard(trait_ref);
            }
            _ => {}
        }
        let _ = cur.try_visit_children(&mut |_, c| -> Result<(), ()> {
            stack.push(c);
            Ok(())
        });
    }
}

fn collect_body_bundle_guards(
    body: &SlotBody,
    raw_prefix: &SlotPath,
    target_prefix: &SlotPath,
    edge_map: &EdgeMap,
    out: &mut Vec<BundleGuard>,
) {
    if edge_map.refs().is_identity() {
        return;
    }
    match body {
        SlotBody::Term { term, .. } => {
            collect_term_bundle_guards(term, raw_prefix, target_prefix, edge_map, out);
        }
        SlotBody::DataSchema {
            params, indices, ..
        } => {
            for (_, ty) in params.iter().chain(indices.iter()) {
                collect_term_bundle_guards(ty, raw_prefix, target_prefix, edge_map, out);
            }
        }
        SlotBody::CtorField {
            fields,
            ret_indices,
            ..
        } => {
            for (_, ty) in fields {
                collect_term_bundle_guards(ty, raw_prefix, target_prefix, edge_map, out);
            }
            for r in ret_indices {
                collect_term_bundle_guards(r, raw_prefix, target_prefix, edge_map, out);
            }
        }
        SlotBody::StructField { field_ty, .. } => {
            collect_term_bundle_guards(field_ty, raw_prefix, target_prefix, edge_map, out);
        }
        SlotBody::StructSchema { .. } => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn flatten_clauses(
    clauses: &[SlotClause],
    raw_prefix: &SlotPath,
    ms: &MappedSpec,
    mro_rev_idx: usize,
    seq: &mut usize,
    compose_work: &mut usize,
    out_clauses: &mut BTreeMap<SlotPath, Vec<FlatClause>>,
    out_parents: &mut BTreeMap<SlotPath, Vec<SubParentOp>>,
    out_remove_trees: &mut Vec<RemoveTreeOp>,
) -> Result<(), ObjError> {
    let empty_target = SlotPath(Vec::new());
    for clause in clauses {
        let raw_full = if raw_prefix.is_empty() {
            clause.path.clone()
        } else {
            raw_prefix.join(&clause.path)
        };

        match &clause.kind {
            ClauseKind::Extend(delta) => {
                let mapped_prefix =
                    ms.edge_map
                        .defs()
                        .apply_dir_prefix(&raw_full)
                        .map_err(|f| ObjError::ForbiddenPath {
                            path: f.path,
                            matched_prefix: f.matched_prefix,
                            role: "extend-prefix",
                        })?;

                // Record parent-graph edits attached to `mapped_prefix` (remapping ALL parent edges
                // through `ms.edge_map` so enclosing firewalls apply to static sub-parents too, AUD-040!).
                if !delta.add_parents.is_empty()
                    || !delta.remove_parents.is_empty()
                    || delta.replace_parents.is_some()
                {
                    let mut add_mapped = Vec::with_capacity(delta.add_parents.len());
                    for pe in &delta.add_parents {
                        add_mapped.push(map_parent_edge(
                            pe,
                            &raw_full,
                            &mapped_prefix,
                            &ms.edge_map,
                            compose_work,
                        )?);
                    }
                    let repl_mapped = match &delta.replace_parents {
                        Some(ps) => {
                            let mut v = Vec::with_capacity(ps.len());
                            for pe in ps {
                                v.push(map_parent_edge(
                                    pe,
                                    &raw_full,
                                    &mapped_prefix,
                                    &ms.edge_map,
                                    compose_work,
                                )?);
                            }
                            Some(v)
                        }
                        None => None,
                    };
                    let op_order = (mro_rev_idx, *seq);
                    *seq += 1;
                    let outer_map = ms
                        .edge_map
                        .try_compose_metered(&EdgeMap::mount(raw_full.0.clone()), compose_work)
                        .map_err(|m| ObjError::ResourceLimitExceeded(m.to_string()))?;
                    let add_late_origins = vec![None; add_mapped.len()];
                    out_parents
                        .entry(mapped_prefix)
                        .or_default()
                        .push(SubParentOp {
                            source: ms.clone(),
                            order: op_order,
                            origin_op: None,
                            outer_map,
                            add_parents: add_mapped,
                            add_late_origins,
                            remove_parents: delta.remove_parents.clone(),
                            replace_parents: repl_mapped,
                            replace_late_origins: Vec::new(),
                        });
                }

                // Recursively flatten inner clauses at lexical prefix `raw_full`!
                flatten_clauses(
                    &delta.clauses,
                    &raw_full,
                    ms,
                    mro_rev_idx,
                    seq,
                    compose_work,
                    out_clauses,
                    out_parents,
                    out_remove_trees,
                )?;
            }
            ClauseKind::RemoveTree => {
                let mapped_prefix =
                    ms.edge_map
                        .defs()
                        .apply_dir_prefix(&raw_full)
                        .map_err(|f| ObjError::ForbiddenPath {
                            path: f.path,
                            matched_prefix: f.matched_prefix,
                            role: "remove-tree",
                        })?;
                let order = (mro_rev_idx, *seq);
                *seq += 1;
                // Defer RemoveTree expansion until after Phase 2 inheritance so inherited subtrees
                // are cleanly removed and diamond ordering stays symmetric (AUD-041).
                out_remove_trees.push(RemoveTreeOp {
                    source: ms.clone(),
                    prefix: mapped_prefix,
                    order,
                    origin_op: None,
                });
            }
            ClauseKind::Remove => {
                let mapped_path = ms.edge_map.defs().apply_leaf(&raw_full).map_err(|f| {
                    ObjError::ForbiddenPath {
                        path: f.path,
                        matched_prefix: f.matched_prefix,
                        role: "remove",
                    }
                })?;
                let order = (mro_rev_idx, *seq);
                *seq += 1;
                out_clauses
                    .entry(mapped_path)
                    .or_default()
                    .push(FlatClause {
                        source: ms.clone(),
                        kind: FlatClauseKind::Remove,
                        order,
                        origin_op: None,
                        bundle_guards: Vec::new(),
                    });
            }
            ClauseKind::Abstract { contract, deps } => {
                let mapped_path = ms.edge_map.defs().apply_leaf(&raw_full).map_err(|f| {
                    ObjError::ForbiddenPath {
                        path: f.path,
                        matched_prefix: f.matched_prefix,
                        role: "define",
                    }
                })?;
                let mut bundle_guards = Vec::new();
                collect_term_bundle_guards(
                    contract,
                    raw_prefix,
                    &empty_target,
                    &ms.edge_map,
                    &mut bundle_guards,
                );
                let (m_ct, m_deps) = transform_term_and_deps(
                    contract,
                    deps,
                    raw_prefix,
                    &raw_full,
                    &mapped_path,
                    &ms.edge_map,
                )?;
                let order = (mro_rev_idx, *seq);
                *seq += 1;
                out_clauses
                    .entry(mapped_path)
                    .or_default()
                    .push(FlatClause {
                        source: ms.clone(),
                        kind: FlatClauseKind::Abstract {
                            contract: m_ct,
                            deps: m_deps,
                        },
                        order,
                        origin_op: None,
                        bundle_guards,
                    });
            }
            ClauseKind::Default { contract, body } => {
                let mapped_path = ms.edge_map.defs().apply_leaf(&raw_full).map_err(|f| {
                    ObjError::ForbiddenPath {
                        path: f.path,
                        matched_prefix: f.matched_prefix,
                        role: "define",
                    }
                })?;
                let mut bundle_guards = Vec::new();
                if let Some(c) = contract {
                    collect_term_bundle_guards(
                        c,
                        raw_prefix,
                        &empty_target,
                        &ms.edge_map,
                        &mut bundle_guards,
                    );
                }
                collect_body_bundle_guards(
                    body,
                    raw_prefix,
                    &empty_target,
                    &ms.edge_map,
                    &mut bundle_guards,
                );
                let m_ct = match contract {
                    Some(c) => Some(transform_term_only(
                        c,
                        raw_prefix,
                        &raw_full,
                        &mapped_path,
                        &ms.edge_map,
                    )?),
                    None => None,
                };
                let m_body =
                    transform_body(body, raw_prefix, &raw_full, &mapped_path, &ms.edge_map)?;
                let order = (mro_rev_idx, *seq);
                *seq += 1;
                out_clauses
                    .entry(mapped_path)
                    .or_default()
                    .push(FlatClause {
                        source: ms.clone(),
                        kind: FlatClauseKind::Default {
                            contract: m_ct,
                            body: m_body,
                        },
                        order,
                        origin_op: None,
                        bundle_guards,
                    });
            }
            ClauseKind::Introduce { contract, body } => {
                let mapped_path = ms.edge_map.defs().apply_leaf(&raw_full).map_err(|f| {
                    ObjError::ForbiddenPath {
                        path: f.path,
                        matched_prefix: f.matched_prefix,
                        role: "define",
                    }
                })?;
                let mut bundle_guards = Vec::new();
                collect_term_bundle_guards(
                    contract,
                    raw_prefix,
                    &empty_target,
                    &ms.edge_map,
                    &mut bundle_guards,
                );
                collect_body_bundle_guards(
                    body,
                    raw_prefix,
                    &empty_target,
                    &ms.edge_map,
                    &mut bundle_guards,
                );
                let m_ct = transform_term_only(
                    contract,
                    raw_prefix,
                    &raw_full,
                    &mapped_path,
                    &ms.edge_map,
                )?;
                let m_body =
                    transform_body(body, raw_prefix, &raw_full, &mapped_path, &ms.edge_map)?;
                let order = (mro_rev_idx, *seq);
                *seq += 1;
                out_clauses
                    .entry(mapped_path)
                    .or_default()
                    .push(FlatClause {
                        source: ms.clone(),
                        kind: FlatClauseKind::Introduce {
                            contract: m_ct,
                            body: m_body,
                        },
                        order,
                        origin_op: None,
                        bundle_guards,
                    });
            }
            ClauseKind::Override {
                contract,
                body,
                uses_prior,
            } => {
                let mapped_path = ms.edge_map.defs().apply_leaf(&raw_full).map_err(|f| {
                    ObjError::ForbiddenPath {
                        path: f.path,
                        matched_prefix: f.matched_prefix,
                        role: "define",
                    }
                })?;
                let mut bundle_guards = Vec::new();
                if let Some(c) = contract {
                    collect_term_bundle_guards(
                        c,
                        raw_prefix,
                        &empty_target,
                        &ms.edge_map,
                        &mut bundle_guards,
                    );
                }
                collect_body_bundle_guards(
                    body,
                    raw_prefix,
                    &empty_target,
                    &ms.edge_map,
                    &mut bundle_guards,
                );
                let m_ct = match contract {
                    Some(c) => Some(transform_term_only(
                        c,
                        raw_prefix,
                        &raw_full,
                        &mapped_path,
                        &ms.edge_map,
                    )?),
                    None => None,
                };
                let m_body =
                    transform_body(body, raw_prefix, &raw_full, &mapped_path, &ms.edge_map)?;
                let order = (mro_rev_idx, *seq);
                *seq += 1;
                out_clauses
                    .entry(mapped_path)
                    .or_default()
                    .push(FlatClause {
                        source: ms.clone(),
                        kind: FlatClauseKind::Override {
                            contract: m_ct,
                            body: m_body,
                            uses_prior: *uses_prior,
                        },
                        order,
                        origin_op: None,
                        bundle_guards,
                    });
            }
            ClauseKind::Replace { contract, body } => {
                let mapped_path = ms.edge_map.defs().apply_leaf(&raw_full).map_err(|f| {
                    ObjError::ForbiddenPath {
                        path: f.path,
                        matched_prefix: f.matched_prefix,
                        role: "define",
                    }
                })?;
                let mut bundle_guards = Vec::new();
                collect_term_bundle_guards(
                    contract,
                    raw_prefix,
                    &empty_target,
                    &ms.edge_map,
                    &mut bundle_guards,
                );
                collect_body_bundle_guards(
                    body,
                    raw_prefix,
                    &empty_target,
                    &ms.edge_map,
                    &mut bundle_guards,
                );
                let m_ct = transform_term_only(
                    contract,
                    raw_prefix,
                    &raw_full,
                    &mapped_path,
                    &ms.edge_map,
                )?;
                let m_body =
                    transform_body(body, raw_prefix, &raw_full, &mapped_path, &ms.edge_map)?;
                let order = (mro_rev_idx, *seq);
                *seq += 1;
                out_clauses
                    .entry(mapped_path)
                    .or_default()
                    .push(FlatClause {
                        source: ms.clone(),
                        kind: FlatClauseKind::Replace {
                            contract: m_ct,
                            body: m_body,
                        },
                        order,
                        origin_op: None,
                        bundle_guards,
                    });
            }
        }
    }
    Ok(())
}

fn map_parent_edge(
    edge: &ParentEdge,
    raw_prefix: &SlotPath,
    _mapped_defs_prefix: &SlotPath,
    outer_edge_map: &EdgeMap,
    compose_work: &mut usize,
) -> Result<ParentEdge, ObjError> {
    match edge {
        // Keep `edge_map` relative to `raw_prefix`; `SubParentOp::outer_map` carries the exact
        // enclosing `outer_edge_map ∘ mount(raw_prefix)` for BOTH `Static` and `LateBound` edges,
        // preserving split defs/refs, cross-prefix remaps, and firewalls without stripping (R2-S2-04)!
        ParentEdge::Static { spec, edge_map } => Ok(ParentEdge::Static {
            spec: spec.clone(),
            edge_map: edge_map.clone(),
        }),
        ParentEdge::LateBound {
            depth,
            target_slot,
            edge_map,
        } => {
            let abs_in_spec =
                SlotPath::resolve_relative(raw_prefix, *depth, target_slot).map_err(|_| {
                    ObjError::ExcessParentDepth {
                        prefix: raw_prefix.clone(),
                        depth: *depth,
                        target: target_slot.clone(),
                    }
                })?;
            let mapped = outer_edge_map
                .refs()
                .apply_dir_prefix(&abs_in_spec)
                .map_err(|f| ObjError::ForbiddenPath {
                    path: f.path,
                    matched_prefix: f.matched_prefix,
                    role: "late-bound-parent",
                })?;
            // Project any descendant forbid (`None`) or virtualization/remap rules under `abs_in_spec`
            // onto the `LateBound` edge so mounting a target subtree cannot leak forbidden or shadowed
            // host child slots (`R7-S2-02`, `R8-S2-03`)!
            let restrict_overlay = outer_edge_map
                .refs()
                .restrict_overlay_under(&abs_in_spec, &mapped);
            let eff_edge_map = if !restrict_overlay.is_identity() {
                edge_map
                    .try_compose_metered(&EdgeMap::unified(restrict_overlay), compose_work)
                    .map_err(|m| ObjError::ResourceLimitExceeded(m.to_string()))?
            } else {
                edge_map.clone()
            };
            Ok(ParentEdge::LateBound {
                depth: 0,
                target_slot: mapped,
                edge_map: eff_edge_map,
            })
        }
    }
}

fn transform_body(
    body: &SlotBody,
    raw_prefix: &SlotPath,
    raw_full: &SlotPath,
    mapped_path: &SlotPath,
    edge_map: &EdgeMap,
) -> Result<SlotBody, ObjError> {
    match body {
        SlotBody::Term { term, deps } => {
            let (t, d) =
                transform_term_and_deps(term, deps, raw_prefix, raw_full, mapped_path, edge_map)?;
            Ok(SlotBody::Term { term: t, deps: d })
        }
        SlotBody::DataSchema {
            params,
            indices,
            is_prop,
            is_opaque,
            mode,
            deps,
        } => {
            let mut m_params = Vec::with_capacity(params.len());
            for (u, ty) in params {
                m_params.push((
                    *u,
                    transform_term_only(ty, raw_prefix, raw_full, mapped_path, edge_map)?,
                ));
            }
            let mut m_indices = Vec::with_capacity(indices.len());
            for (u, ty) in indices {
                m_indices.push((
                    *u,
                    transform_term_only(ty, raw_prefix, raw_full, mapped_path, edge_map)?,
                ));
            }
            let m_deps = transform_deps(deps, raw_prefix, edge_map)?;
            Ok(SlotBody::DataSchema {
                params: m_params,
                indices: m_indices,
                is_prop: *is_prop,
                is_opaque: *is_opaque,
                mode: *mode,
                deps: m_deps,
            })
        }
        SlotBody::CtorField {
            fields,
            ret_indices,
            deps,
        } => {
            let mut m_fields = Vec::with_capacity(fields.len());
            for (u, ty) in fields {
                m_fields.push((
                    *u,
                    transform_term_only(ty, raw_prefix, raw_full, mapped_path, edge_map)?,
                ));
            }
            let mut m_ret = Vec::with_capacity(ret_indices.len());
            for r in ret_indices {
                m_ret.push(transform_term_only(
                    r,
                    raw_prefix,
                    raw_full,
                    mapped_path,
                    edge_map,
                )?);
            }
            let m_deps = transform_deps(deps, raw_prefix, edge_map)?;
            Ok(SlotBody::CtorField {
                fields: m_fields,
                ret_indices: m_ret,
                deps: m_deps,
            })
        }
        SlotBody::StructSchema { is_opaque, mode } => Ok(SlotBody::StructSchema {
            is_opaque: *is_opaque,
            mode: *mode,
        }),
        SlotBody::StructField { field_ty, deps } => {
            let m_ty = transform_term_only(field_ty, raw_prefix, raw_full, mapped_path, edge_map)?;
            let m_deps = transform_deps(deps, raw_prefix, edge_map)?;
            Ok(SlotBody::StructField {
                field_ty: m_ty,
                deps: m_deps,
            })
        }
    }
}

fn transform_deps(
    deps: &[ReadDep],
    raw_prefix: &SlotPath,
    edge_map: &EdgeMap,
) -> Result<Vec<ReadDep>, ObjError> {
    let mut out = Vec::with_capacity(deps.len());
    for d in deps {
        let abs = SlotPath::resolve_relative(raw_prefix, d.depth(), d.path()).map_err(|_| {
            ObjError::ExcessParentDepth {
                prefix: raw_prefix.clone(),
                depth: d.depth(),
                target: d.path().clone(),
            }
        })?;
        let local_d = d.with_depth_and_path(0, abs);
        let mapped =
            local_d
                .map_edge(edge_map)
                .map_err(|(is_prior, f)| ObjError::ForbiddenPath {
                    path: f.path,
                    matched_prefix: f.matched_prefix,
                    role: if is_prior {
                        "prior-reference"
                    } else {
                        "reference"
                    },
                })?;
        out.push(mapped);
    }
    Ok(out)
}

fn transform_term_and_deps(
    term: &ObjTerm,
    deps: &[ReadDep],
    raw_prefix: &SlotPath,
    raw_full: &SlotPath,
    mapped_path: &SlotPath,
    edge_map: &EdgeMap,
) -> Result<(ObjTerm, Vec<ReadDep>), ObjError> {
    let mapped_deps = transform_deps(deps, raw_prefix, edge_map)?;
    let mapped_term = transform_term_only(term, raw_prefix, raw_full, mapped_path, edge_map)?;
    Ok((mapped_term, mapped_deps))
}

/// Resolve relative lexical `depth` against `raw_prefix` and apply `edge_map` to EVERY slot
/// and schema reference inside `term` iteratively (`O(1)` stack via `ObjTerm::try_map_refs`,
/// enforcing `apply_leaf` on concrete slot/data/struct refs and `apply_dir_prefix` only for
/// trait/bundle directory prefixes, `R8-S2-01`, `R8-S2-04`).
fn transform_term_only(
    term: &ObjTerm,
    raw_prefix: &SlotPath,
    raw_full: &SlotPath,
    mapped_path: &SlotPath,
    edge_map: &EdgeMap,
) -> Result<ObjTerm, ObjError> {
    let map_path = |is_prior: bool,
                    depth: usize,
                    rel: &SlotPath,
                    is_dir_prefix: bool|
     -> Result<SlotPath, ObjError> {
        let abs_in_spec = SlotPath::resolve_relative(raw_prefix, depth, rel).map_err(|_| {
            ObjError::ExcessParentDepth {
                prefix: raw_prefix.clone(),
                depth,
                target: rel.clone(),
            }
        })?;
        // Direct self-prior reference (`_foo` inside `foo`) maps straight to `mapped_path`.
        if is_prior && abs_in_spec == *raw_full {
            return Ok(mapped_path.clone());
        }
        let pm = if is_prior {
            edge_map.defs()
        } else {
            edge_map.refs()
        };
        let mapped = if is_dir_prefix {
            pm.apply_dir_prefix(&abs_in_spec)
        } else {
            pm.apply_leaf(&abs_in_spec)
        }
        .map_err(|f| ObjError::ForbiddenPath {
            path: f.path,
            matched_prefix: f.matched_prefix,
            role: if is_prior {
                "prior-reference"
            } else {
                "reference"
            },
        })?;
        if !mapped
            .0
            .iter()
            .all(|s| crate::path::is_valid_slot_segment(s))
        {
            return Err(ObjError::ForbiddenPath {
                path: abs_in_spec,
                matched_prefix: mapped.0,
                role: "reserved-segment",
            });
        }
        Ok(mapped)
    };

    let mut shared_refs: Option<(Arc<PathMap>, Digest)> = None;
    term.try_map_refs(
        |sr| match sr {
            SlotRef::Final { depth, path } => Ok(SlotRef::Final {
                depth: 0,
                path: map_path(false, *depth, path, false)?,
            }),
            SlotRef::Prior { depth, path } => Ok(SlotRef::Prior {
                depth: 0,
                path: map_path(true, *depth, path, false)?,
            }),
            SlotRef::RootAnchored { path, .. } => Err(ObjError::EnvelopeDecode(format!(
                "unexpected RootAnchored slot reference '{}' in Phase 1",
                path.to_dotted()
            ))),
        },
        |sr| match sr {
            SchemaRef::Final { depth, path } => Ok(SchemaRef::Final {
                depth: 0,
                path: map_path(false, *depth, path, false)?,
            }),
            SchemaRef::RootAnchored(path) => Err(ObjError::EnvelopeDecode(format!(
                "unexpected RootAnchored schema reference '{}' in Phase 1",
                path.to_dotted()
            ))),
        },
        |sr, existing_gid| match sr {
            SchemaRef::Final { depth, path } => {
                let mapped_dir = map_path(false, *depth, path, true)?;
                let gid = if let Some(g) = existing_gid {
                    Some(g.to_string())
                } else if !edge_map.refs().is_identity()
                    && let Ok(orig_dir) = SlotPath::resolve_relative(raw_prefix, *depth, path)
                {
                    let (refs_arc, refs_hash) = shared_refs.get_or_insert_with(|| {
                        let pm = Arc::new(edge_map.refs().clone());
                        let h = hash_path_map(&pm);
                        (pm, h)
                    });
                    let bg = BundleGuard::single_arc(
                        mapped_dir.clone(),
                        orig_dir,
                        SlotPath(Vec::new()),
                        Arc::clone(refs_arc),
                        *refs_hash,
                    );
                    Some(bg.id_hex().to_string())
                } else {
                    None
                };
                Ok((
                    SchemaRef::Final {
                        depth: 0,
                        path: mapped_dir,
                    },
                    gid,
                ))
            }
            SchemaRef::RootAnchored(path) => Err(ObjError::EnvelopeDecode(format!(
                "unexpected RootAnchored trait/bundle reference '{}' in Phase 1",
                path.to_dotted()
            ))),
        },
    )
}

// ============================================================================
// Phase 2: Unified Prefix-Object Inheritance (`LateBound` & `Static` Sub-Parents)
// ============================================================================

fn resolve_sub_prefix_inheritance(
    store: &mut SpecStore,
    clauses_by_path: &mut BTreeMap<SlotPath, Vec<FlatClause>>,
    initial_sub_parents: &BTreeMap<SlotPath, Vec<SubParentOp>>,
    remove_trees: &mut Vec<RemoveTreeOp>,
    rts_retracted_sub_parent: &mut HashSet<usize>,
    ancestors: &mut AncestorMap,
    phase2_firewall_edges: &mut Vec<(SlotPath, Phase2EdgeTarget, EdgeMap)>,
) -> Result<(), ObjError> {
    // Filter out any `SubParentOp` causally superseded by a `RemoveTreeOp` covering its prefix (R2-S2-09),
    // UNLESS an incomparable sibling branch has clauses or sub-parents under `prefix` (`R5-S2-04`) —
    // in that diamond case, keep the `SubParentOp` so Phase 3's symmetric lattice handles it cleanly!
    let mut pending_sub_parents: BTreeMap<SlotPath, Vec<SubParentOp>> = BTreeMap::new();
    for (prefix, ops) in initial_sub_parents {
        let mut kept = Vec::new();
        for op in ops {
            let mut retracted = false;
            for (rt_idx, rt) in remove_trees.iter().enumerate() {
                if prefix.starts_with(&rt.prefix)
                    && ((op.source == rt.source && op.order < rt.order)
                        || (op.source != rt.source
                            && is_ancestor_or_same(&op.source, &rt.source, ancestors)))
                {
                    let has_incomparable_sibling =
                        clauses_by_path.iter().any(|(p, cs)| {
                            p.starts_with(prefix)
                                && cs.iter().any(|fc| {
                                    fc.source != op.source
                                        && !is_ancestor_or_same(&fc.source, &rt.source, ancestors)
                                        && !is_ancestor_or_same(&rt.source, &fc.source, ancestors)
                                })
                        }) || initial_sub_parents.iter().any(|(sp, sops)| {
                            sp.starts_with(prefix)
                                && sops.iter().any(|sop| {
                                    sop.source != op.source
                                        && !is_ancestor_or_same(&sop.source, &rt.source, ancestors)
                                        && !is_ancestor_or_same(&rt.source, &sop.source, ancestors)
                                })
                        });
                    if !has_incomparable_sibling {
                        rts_retracted_sub_parent.insert(rt_idx);
                        retracted = true;
                    }
                }
            }
            if !retracted {
                kept.push(op.clone());
            }
        }
        if !kept.is_empty() {
            pending_sub_parents.insert(prefix.clone(), kept);
        }
    }

    let mut prefix_spec_hashes: BTreeMap<SlotPath, SpecHash> = BTreeMap::new();
    let mut populated_prefixes: BTreeSet<SlotPath> = BTreeSet::new();
    let mut synthesized_locals: HashSet<SpecHash> = HashSet::new();
    // Exact per-prefix `LateBound` parent-edge provenance (`(child_sh, child_rel_em, child_proto_key)`)
    // replacing lossy `spec_hash_to_prefix` so N-hop `LateBound` chains (`C -> B -> A1`) NEVER
    // collide with unrelated prefixes sharing a `SpecHash` (`R10-S2-01`).
    type LateEdgeRec = (SpecHash, EdgeMap, SlotPath);
    let mut prefix_late_edges: HashMap<SlotPath, Vec<LateEdgeRec>> = HashMap::new();
    // Preserved `BundleGuard`s for synthesized `local_spec` clauses,
    // keyed by `(proto_prefix, clause_idx)` (`R9-S2-01b`, `R10-S2-01`).
    let mut local_clause_guards: LocalClauseGuardsMap = HashMap::new();
    let mut local_extend_late_targets: LocalExtendLateTargetsMap = HashMap::new();
    let mut deferred_local_builds: BTreeMap<SlotPath, (Vec<ParentEdge>, Vec<LateEdgeRec>)> =
        BTreeMap::new();
    let mut mounted_inherited_by_path: BTreeMap<SlotPath, Vec<FlatClause>> = BTreeMap::new();
    // `(mounted_prefix, source_ms, authors, is_sanitized_outer_map)`
    let mut mounted_inherited_sources: Vec<(SlotPath, MappedSpec, Vec<MappedSpec>, bool)> =
        Vec::new();
    let mut sanitized_sources: HashSet<MappedSpec> = HashSet::new();
    let mut non_sanitized_sources: HashSet<MappedSpec> = HashSet::new();
    // Host-declared nested sub-parents recorded per resolved descendant prefix so enclosing
    // `local_spec`s preserve nested `(:extend Child (:add-parent ...))` clauses (`R7-S2-04`, `R10-S2-02`)!
    type NestedSubEdgeRec = (
        ParentEdge,
        SpecHash,
        EdgeMap,
        MappedSpec,
        (usize, usize),
        Option<(MappedSpec, (usize, usize))>,
        bool,
        Option<SlotPath>,
    );
    let mut resolved_sub_edges: BTreeMap<SlotPath, Vec<NestedSubEdgeRec>> = BTreeMap::new();
    // Prefixes whose parent list had full `replace_parents` applied vs targeted `remove_parents`
    // (`R12-S2-03a`, `R13-S2-04`: `remove_parents` must NEVER destructively rewrite into `replace_parents`!).
    let mut prefix_had_replace_parents: HashSet<SlotPath> = HashSet::new();
    type RemovedParentRec = (
        SpecHash,
        MappedSpec,
        (usize, usize),
        Option<(MappedSpec, (usize, usize))>,
    );
    let mut prefix_removed_parents: BTreeMap<SlotPath, Vec<RemovedParentRec>> = BTreeMap::new();
    /// Cumulative Phase-2 C3/ancestor node work cap across all prefixes (`R9-S2-04`).
    const MAX_PHASE2_C3_NODES: usize = 65_536;
    let mut phase2_c3_nodes: usize = 0;
    let mut phase2_anc_rule_budget: usize = crate::c3::MAX_C3_TOTAL_RULES * 4;
    let mut phase2_compose_work: usize = crate::c3::MAX_C3_COMPOSE_WORK * 4;
    let mut round = 0usize;
    while !pending_sub_parents.is_empty() {
        round += 1;
        if round > 64 {
            let p = pending_sub_parents.keys().next().cloned().unwrap();
            return Err(ObjError::LateBoundParentCycle(p));
        }
        let sub_parents = std::mem::take(&mut pending_sub_parents);

        // 1. Compute effective parent list `(ParentEdge, outer_map, origin_op, op_source, late_origin_opt)` per prefix.
        type EffParentEntry = (
            ParentEdge,
            EdgeMap,
            (MappedSpec, (usize, usize)),
            MappedSpec,
            Option<SlotPath>,
        );
        let mut eff_parents: BTreeMap<SlotPath, Vec<EffParentEntry>> = BTreeMap::new();
        let mut prefix_removed_in_round: HashSet<SlotPath> = HashSet::new();
        for (prefix, ops) in &sub_parents {
            let mut parents: Vec<EffParentEntry> = Vec::new();
            for op in ops {
                let origin = op
                    .origin_op
                    .clone()
                    .unwrap_or_else(|| (op.source.clone(), op.order));
                if let Some(repl) = &op.replace_parents {
                    prefix_had_replace_parents.insert(prefix.clone());
                    prefix_removed_parents.remove(prefix);
                    parents = repl
                        .iter()
                        .enumerate()
                        .map(|(ei, e)| {
                            let lo = op.replace_late_origins.get(ei).cloned().flatten();
                            (
                                e.clone(),
                                op.outer_map.clone(),
                                origin.clone(),
                                op.source.clone(),
                                lo,
                            )
                        })
                        .collect();
                }
                if !op.remove_parents.is_empty() {
                    prefix_removed_in_round.insert(prefix.clone());
                    let rm_entry = prefix_removed_parents.entry(prefix.clone()).or_default();
                    for rm_sh in &op.remove_parents {
                        rm_entry.push((
                            rm_sh.clone(),
                            op.source.clone(),
                            op.order,
                            op.origin_op.clone(),
                        ));
                    }
                    parents.retain(|(e, _, _, _, _)| match e {
                        ParentEdge::Static { spec, .. } => !op.remove_parents.contains(spec),
                        ParentEdge::LateBound { .. } => true,
                    });
                }
                for (ei, e) in op.add_parents.iter().enumerate() {
                    let lo = op.add_late_origins.get(ei).cloned().flatten();
                    parents.push((
                        e.clone(),
                        op.outer_map.clone(),
                        origin.clone(),
                        op.source.clone(),
                        lo,
                    ));
                }
            }
            eff_parents.insert(prefix.clone(), parents);
        }

        // 2. Gather all prefixes participating (those with parents + any `LateBound` targets).
        let mut all_prefixes: BTreeSet<SlotPath> = eff_parents.keys().cloned().collect();
        let mut late_targets: BTreeSet<SlotPath> = BTreeSet::new();
        let mut late_deps: BTreeMap<SlotPath, Vec<SlotPath>> = BTreeMap::new();
        for (prefix, edges) in &eff_parents {
            for (edge, _, _, _, _) in edges {
                if let ParentEdge::LateBound { target_slot, .. } = edge {
                    if !prefix_spec_hashes.contains_key(target_slot) {
                        all_prefixes.insert(target_slot.clone());
                    }
                    late_targets.insert(target_slot.clone());
                    late_deps
                        .entry(prefix.clone())
                        .or_default()
                        .push(target_slot.clone());
                }
            }
        }

        let prefix_list: Vec<SlotPath> = all_prefixes.iter().cloned().collect();
        for outer in &prefix_list {
            for inner in &prefix_list {
                if inner != outer && inner.starts_with(outer) {
                    let inner_depends_on_outer = late_deps
                        .get(inner)
                        .is_some_and(|ds| ds.iter().any(|d| d == outer));
                    let outer_depends_on_inner = late_deps
                        .get(outer)
                        .is_some_and(|ds| ds.iter().any(|d| d == inner));
                    let outer_has_parents = eff_parents
                        .get(outer)
                        .is_some_and(|edges| !edges.is_empty());
                    if deferred_local_builds.contains_key(outer) && !inner_depends_on_outer {
                        late_deps
                            .entry(outer.clone())
                            .or_default()
                            .push(inner.clone());
                    } else if outer_has_parents && !outer_depends_on_inner {
                        late_deps
                            .entry(inner.clone())
                            .or_default()
                            .push(outer.clone());
                    } else if late_targets.contains(outer) && !inner_depends_on_outer {
                        late_deps
                            .entry(outer.clone())
                            .or_default()
                            .push(inner.clone());
                    }
                }
            }
        }

        // 3. Iterative `O(1)`-stack topological sort over `late_deps` (catching cycles, `R9-S2-04`).
        let mut visited = BTreeSet::new();
        let mut visiting = BTreeSet::new();
        let mut order = Vec::with_capacity(all_prefixes.len());

        enum PrefixDfsFrame<'a> {
            Enter(&'a SlotPath),
            Exit(&'a SlotPath),
        }
        let mut dfs_stack: Vec<PrefixDfsFrame<'_>> = Vec::new();
        for start in &all_prefixes {
            if visited.contains(start) {
                continue;
            }
            dfs_stack.push(PrefixDfsFrame::Enter(start));
            while let Some(frame) = dfs_stack.pop() {
                match frame {
                    PrefixDfsFrame::Enter(p) => {
                        if visited.contains(p) || !all_prefixes.contains(p) {
                            continue;
                        }
                        if !visiting.insert(p.clone()) {
                            return Err(ObjError::LateBoundParentCycle(p.clone()));
                        }
                        dfs_stack.push(PrefixDfsFrame::Exit(p));
                        if let Some(deps) = late_deps.get(p) {
                            for d in deps.iter().rev() {
                                if let Some(d_ref) = all_prefixes.get(d) {
                                    if visiting.contains(d_ref) {
                                        return Err(ObjError::LateBoundParentCycle(d_ref.clone()));
                                    }
                                    if !visited.contains(d_ref) {
                                        dfs_stack.push(PrefixDfsFrame::Enter(d_ref));
                                    }
                                }
                            }
                        }
                    }
                    PrefixDfsFrame::Exit(p) => {
                        visiting.remove(p);
                        if visited.insert(p.clone()) {
                            order.push(p.clone());
                        }
                    }
                }
            }
        }

        // 4. For each prefix in topological order: build its relative `local_spec` (for downstream
        //    `LateBound` inheritors) and mount its parents via exact `outer_map ∘ edge_map`!
        let mut discovered_nested: BTreeMap<SlotPath, Vec<SubParentOp>> = BTreeMap::new();
        let mut deferred_prefixes: BTreeSet<SlotPath> = BTreeSet::new();

        for (ord_idx, prefix_ref) in order.iter().enumerate() {
            let prefix = prefix_ref.clone();
            let raw_edges = eff_parents.get(&prefix).cloned().unwrap_or_default();
            // If an enclosing static parent in this round just discovered nested `SubParentOp`s
            // for `prefix`, a descendant of `prefix`, OR an ancestor of `prefix` (`R9-S2-06`), or
            // if an ancestor/LateBound target was deferred, defer `prefix` to the next round so no
            // `LateBound` inheritor freezes a stale `local_spec` (`R4-S2-09`, `R9-S2-06`)!
            let has_newly_discovered = discovered_nested
                .keys()
                .any(|k| k == &prefix || k.starts_with(&prefix) || prefix.starts_with(k))
                || deferred_prefixes.iter().any(|d| prefix.starts_with(d));
            let depends_on_deferred = raw_edges.iter().any(|(e, _, _, _, _)| {
                matches!(
                    e,
                    ParentEdge::LateBound { target_slot, .. }
                        if deferred_prefixes.iter().any(|d| {
                            target_slot == d
                                || target_slot.starts_with(d)
                                || d.starts_with(target_slot)
                        })
                )
            });
            if has_newly_discovered || depends_on_deferred {
                if let Some(ops) = sub_parents.get(&prefix) {
                    discovered_nested
                        .entry(prefix.clone())
                        .or_default()
                        .extend(ops.iter().cloned());
                } else {
                    discovered_nested.entry(prefix.clone()).or_default();
                }
                deferred_prefixes.insert(prefix);
                continue;
            }
            let (mut rel_edges, mut my_late_edges) = deferred_local_builds
                .remove(&prefix)
                .unwrap_or_else(|| (Vec::new(), Vec::new()));
            let mut inherited_by_path: BTreeMap<SlotPath, Vec<FlatClause>> = BTreeMap::new();
            let mut inherited_sources: HashSet<MappedSpec> = HashSet::new();
            let mut mount_edges = Vec::with_capacity(raw_edges.len());
            let mut edge_origins: HashMap<MappedSpec, (MappedSpec, (usize, usize))> =
                HashMap::new();
            // Exact per-author ancestry mapping (`R7-S2-03`): each mounted `MappedSpec` (and its
            // transitive ancestors) is granted ONLY to the specific author(s) that attached THAT edge!
            let mut edge_sources_by_author: HashMap<MappedSpec, HashSet<MappedSpec>> =
                HashMap::new();
            let mut source_authors: HashMap<MappedSpec, Vec<MappedSpec>> = HashMap::new();
            let mut mapped_proto_prefixes: HashMap<MappedSpec, Vec<SlotPath>> = HashMap::new();
            let mut prefix_sub_records: Vec<NestedSubEdgeRec> = Vec::new();
            let mount_of_prefix = EdgeMap::mount(prefix.0.clone());

            let seed_proto_lineage = |seed_ms: MappedSpec,
                                      seed_pfx: SlotPath,
                                      prefix_late_edges: &HashMap<
                SlotPath,
                Vec<(SpecHash, EdgeMap, SlotPath)>,
            >,
                                      compose_work: &mut usize,
                                      out: &mut HashMap<MappedSpec, Vec<SlotPath>>|
             -> Result<(), ObjError> {
                let mut work = vec![(seed_ms, seed_pfx)];
                let mut seen: HashSet<(MappedSpec, SlotPath)> = HashSet::new();
                while let Some((cur_ms, cur_pfx)) = work.pop() {
                    if !seen.insert((cur_ms.clone(), cur_pfx.clone())) {
                        continue;
                    }
                    if seen.len() > MAX_PHASE2_C3_NODES || out.len() > MAX_PHASE2_C3_NODES {
                        return Err(ObjError::ResourceLimitExceeded(format!(
                            "Phase-2 prototype lineage exceeded node limit ({MAX_PHASE2_C3_NODES})"
                        )));
                    }
                    let list = out.entry(cur_ms.clone()).or_default();
                    if !list.contains(&cur_pfx) {
                        list.push(cur_pfx.clone());
                    }
                    if let Some(child_edges) = prefix_late_edges.get(&cur_pfx) {
                        for (child_sh, child_em, child_pfx) in child_edges {
                            let next_em = cur_ms
                                .edge_map
                                .try_compose_metered(child_em, compose_work)
                                .map_err(|m| ObjError::ResourceLimitExceeded(m.to_string()))?;
                            work.push((
                                MappedSpec {
                                    spec: child_sh.clone(),
                                    edge_map: next_em,
                                },
                                child_pfx.clone(),
                            ));
                        }
                    }
                }
                Ok(())
            };

            let record_edge_origin_and_author =
                |ms: MappedSpec,
                 orig: &(MappedSpec, (usize, usize)),
                 op_src: &MappedSpec,
                 edge_origins: &mut HashMap<MappedSpec, (MappedSpec, (usize, usize))>,
                 by_author: &mut HashMap<MappedSpec, HashSet<MappedSpec>>,
                 src_auths: &mut HashMap<MappedSpec, Vec<MappedSpec>>|
                 -> Result<(), ObjError> {
                    // Keep the EARLIEST causal origin across shared ancestors so a later sibling
                    // edge never overwrites an earlier common ancestor's order (`R7-S2-03`)!
                    edge_origins
                        .entry(ms.clone())
                        .and_modify(|cur| {
                            if orig.1 < cur.1 {
                                *cur = orig.clone();
                            }
                        })
                        .or_insert_with(|| orig.clone());
                    if edge_origins.len() > MAX_PHASE2_C3_NODES {
                        return Err(ObjError::ResourceLimitExceeded(format!(
                            "Phase-2 edge origin table exceeded node limit ({MAX_PHASE2_C3_NODES})"
                        )));
                    }
                    by_author
                        .entry(orig.0.clone())
                        .or_default()
                        .insert(ms.clone());
                    let auth_list = src_auths.entry(ms.clone()).or_default();
                    if !auth_list.contains(&orig.0) {
                        auth_list.push(orig.0.clone());
                    }
                    if op_src != &orig.0 {
                        by_author.entry(op_src.clone()).or_default().insert(ms);
                        if !auth_list.contains(op_src) {
                            auth_list.push(op_src.clone());
                        }
                    }
                    Ok(())
                };

            for (edge, outer_map, origin, op_source, explicit_late_origin) in raw_edges {
                let orig_edge_clone = edge.clone();
                let op_origin_opt = (op_source != origin.0).then(|| origin.clone());
                let needs_sanitize = outer_map != mount_of_prefix;
                let (resolved_spec, rel_em, mounted_em, p2_target, proto_seed_opt) = match edge {
                    ParentEdge::Static { spec, edge_map } => {
                        let mounted_em = outer_map
                            .try_compose_metered(&edge_map, &mut phase2_compose_work)
                            .map_err(|m| ObjError::ResourceLimitExceeded(m.to_string()))?;
                        (
                            spec.clone(),
                            edge_map,
                            mounted_em,
                            Phase2EdgeTarget::Static(spec),
                            explicit_late_origin,
                        )
                    }
                    ParentEdge::LateBound {
                        target_slot,
                        edge_map,
                        ..
                    } => {
                        let Some(target_sh) = prefix_spec_hashes.get(&target_slot).cloned() else {
                            return Err(ObjError::UnresolvedLateBoundParent(target_slot));
                        };
                        let target_exists =
                            clauses_by_path.keys().any(|k| k.starts_with(&target_slot))
                                || eff_parents
                                    .get(&target_slot)
                                    .is_some_and(|edges| !edges.is_empty())
                                || populated_prefixes.contains(&target_slot);
                        if !target_exists {
                            return Err(ObjError::UnresolvedLateBoundParent(target_slot));
                        }
                        let mounted_em = outer_map
                            .try_compose_metered(&edge_map, &mut phase2_compose_work)
                            .map_err(|m| ObjError::ResourceLimitExceeded(m.to_string()))?;
                        (
                            target_sh,
                            edge_map,
                            mounted_em,
                            Phase2EdgeTarget::LateBound(target_slot.clone()),
                            Some(target_slot),
                        )
                    }
                };
                if !mounted_em.is_identity() {
                    phase2_firewall_edges.push((prefix.clone(), p2_target, mounted_em.clone()));
                }
                let mounted_ms = MappedSpec {
                    spec: resolved_spec.clone(),
                    edge_map: mounted_em.clone(),
                };
                if let Some(ref seed_pfx) = proto_seed_opt {
                    seed_proto_lineage(
                        mounted_ms.clone(),
                        seed_pfx.clone(),
                        &prefix_late_edges,
                        &mut phase2_compose_work,
                        &mut mapped_proto_prefixes,
                    )?;
                }
                let mut edge_ancs = HashSet::new();
                let mut edge_rule_budget =
                    crate::c3::MAX_C3_TOTAL_RULES.min(phase2_anc_rule_budget);
                let budget_before = edge_rule_budget;
                collect_mapped_ancestors(
                    store,
                    &mounted_ms,
                    &mut edge_ancs,
                    &mut edge_rule_budget,
                    &mut phase2_compose_work,
                )?;
                phase2_anc_rule_budget =
                    phase2_anc_rule_budget.saturating_sub(budget_before - edge_rule_budget);
                record_edge_origin_and_author(
                    mounted_ms.clone(),
                    &origin,
                    &op_source,
                    &mut edge_origins,
                    &mut edge_sources_by_author,
                    &mut source_authors,
                )?;
                if needs_sanitize {
                    // `outer_map` applied non-mount `defs`/`refs` remaps or `None` firewalls:
                    // mark `mounted_ms` + its ancestors as `sanitized_sources` so their ALREADY-mounted,
                    // post-`ancestors`, post-`RemoveTree` clauses materialize directly into `local_spec(prefix)`
                    // (preserving real `prefix` for `BundleGuard` stripping, nested `Extend` sub-parents,
                    // and sibling `Remove`/`Replace` semantics, `R10-S2-02`, `R11-S2-01`, `R11-S2-02`)!
                    sanitized_sources.insert(mounted_ms.clone());
                    for anc in &edge_ancs {
                        sanitized_sources.insert(anc.clone());
                    }
                } else {
                    non_sanitized_sources.insert(mounted_ms.clone());
                    for anc in &edge_ancs {
                        non_sanitized_sources.insert(anc.clone());
                    }
                    if let Some(ref seed_pfx) = proto_seed_opt {
                        my_late_edges.push((
                            resolved_spec.clone(),
                            rel_em.clone(),
                            seed_pfx.clone(),
                        ));
                    }
                    prefix_sub_records.push((
                        orig_edge_clone,
                        resolved_spec.clone(),
                        rel_em.clone(),
                        op_source.clone(),
                        origin.1,
                        op_origin_opt,
                        false,
                        proto_seed_opt,
                    ));
                    rel_edges.push(ParentEdge::Static {
                        spec: resolved_spec.clone(),
                        edge_map: rel_em,
                    });
                }
                for anc in edge_ancs {
                    record_edge_origin_and_author(
                        anc,
                        &origin,
                        &op_source,
                        &mut edge_origins,
                        &mut edge_sources_by_author,
                        &mut source_authors,
                    )?;
                }
                mount_edges.push(ParentEdge::Static {
                    spec: resolved_spec,
                    edge_map: mounted_em,
                });
            }
            let reset_this_round = prefix_had_replace_parents.contains(&prefix)
                || prefix_removed_in_round.contains(&prefix);
            if !prefix_sub_records.is_empty() || reset_this_round {
                let entry = resolved_sub_edges.entry(prefix.clone()).or_default();
                if reset_this_round {
                    *entry = prefix_sub_records;
                } else {
                    entry.extend(prefix_sub_records);
                }
            }

            // Compute inherited clauses from `mount_edges` FIRST so we know exact parent definitions
            // before constructing `prefix`'s post-RemoveTree / post-diamond `local_spec` (`R3-S2-06`).
            let mut newly_discovered_here: BTreeMap<SlotPath, Vec<SubParentOp>> = BTreeMap::new();
            if !mount_edges.is_empty() {
                let mount_sh = store.insert(SpecNode {
                    parents: mount_edges,
                    clauses: Vec::new(),
                });
                let p_mro = linearize(store, mount_sh)?;
                phase2_c3_nodes = phase2_c3_nodes.saturating_add(p_mro.len());
                if phase2_c3_nodes > MAX_PHASE2_C3_NODES {
                    return Err(ObjError::ResourceLimitExceeded(format!(
                        "Phase-2 sub-parent inheritance exceeded cumulative MRO node limit ({MAX_PHASE2_C3_NODES})"
                    )));
                }

                ancestors.populate_mro_bottom_up(store, &p_mro[1..], &mut phase2_compose_work)?;
                let mut local_remove_trees: Vec<RemoveTreeOp> = Vec::new();
                let empty_target = SlotPath(Vec::new());

                for (sub_rev_idx, sm) in p_mro.iter().skip(1).rev().enumerate() {
                    let snode = store
                        .get(&sm.spec)
                        .ok_or_else(|| ObjError::UnknownSpec(sm.spec.clone()))?
                        .clone();
                    if snode.clauses.is_empty() {
                        continue;
                    }

                    let mounted_source = sm.clone();
                    inherited_sources.insert(mounted_source.clone());

                    let allow_root_anchor = synthesized_locals.contains(&sm.spec);
                    let proto_pfxs: &[SlotPath] = if allow_root_anchor {
                        mapped_proto_prefixes
                            .get(sm)
                            .map(Vec::as_slice)
                            .unwrap_or(&[])
                    } else {
                        &[]
                    };
                    let sm_origin = edge_origins.get(sm);
                    let mut sub_seq = 0usize;
                    flatten_local_clauses(
                        &snode.clauses,
                        &SlotPath(Vec::new()),
                        &empty_target,
                        &sm.edge_map,
                        &mounted_source,
                        sub_rev_idx + 1,
                        &mut sub_seq,
                        sm_origin,
                        allow_root_anchor,
                        proto_pfxs,
                        &local_clause_guards,
                        &local_extend_late_targets,
                        &mut phase2_compose_work,
                        &mut inherited_by_path,
                        &mut local_remove_trees,
                        &mut newly_discovered_here,
                    )?;
                }

                // Expand deferred `RemoveTree`s inside mounted sub-parents symmetrically (R2-S2-09b),
                // deferring any `RemoveTree` whose target overlaps `newly_discovered_here` into the
                // outer `remove_trees` list so nested sub-parents mount BEFORE removal (`R7-S2-11`)!
                if !local_remove_trees.is_empty() {
                    let mut immediate_rts = Vec::new();
                    for rt in local_remove_trees {
                        if newly_discovered_here
                            .keys()
                            .any(|k| k.starts_with(&rt.prefix) || rt.prefix.starts_with(k))
                        {
                            remove_trees.push(rt);
                        } else {
                            immediate_rts.push(rt);
                        }
                    }
                    if !immediate_rts.is_empty() {
                        let empty_retracted = HashSet::new();
                        apply_deferred_remove_trees(
                            &immediate_rts,
                            &empty_retracted,
                            &mut inherited_by_path,
                            ancestors,
                        );
                    }
                }
            }

            // Commit `prefix`'s own mounted clauses into `clauses_by_path`, `mounted_inherited_*`,
            // and `ancestors` immediately so any nested sub-parents discovered under `prefix`
            // (e.g. `A.Inner -> ^A.Helper`, `R4-S2-09`) see sibling slots like `A.Helper` in the next round!
            // CRITICAL (`R6-S2-03`, `R7-S2-03`): Grant each mounted source ONLY to the specific
            // author(s) that attached THAT edge (and their descendants) — NEVER pollute sibling or
            // ancestor specs with another branch's sub-parents!
            if !inherited_sources.is_empty() {
                for (author, author_sources) in &edge_sources_by_author {
                    let live_sources: Vec<MappedSpec> = author_sources
                        .iter()
                        .filter(|ms| inherited_sources.contains(*ms))
                        .cloned()
                        .collect();
                    ancestors.grant_to_author_and_descendants(author, &live_sources);
                }
                for ms in &inherited_sources {
                    let auths = source_authors.get(ms).cloned().unwrap_or_default();
                    let is_san =
                        sanitized_sources.contains(ms) && !non_sanitized_sources.contains(ms);
                    mounted_inherited_sources.push((prefix.clone(), ms.clone(), auths, is_san));
                }
                for (mp, mut inh_stream) in inherited_by_path {
                    mounted_inherited_by_path
                        .entry(mp.clone())
                        .or_default()
                        .extend(inh_stream.iter().cloned());
                    if let Some(existing) = clauses_by_path.get_mut(&mp) {
                        // Place newly mounted (nested/parent) clauses before existing same-origin
                        // clauses, then stably sort by causal `effective_order` so parents always
                        // precede their children while earlier same-spec `RemoveTree`s precede later
                        // `Extend` mounts (`R5-S2-03`, `R6-S2-03`)!
                        inh_stream.append(existing);
                        inh_stream.sort_by_key(effective_order);
                        *existing = inh_stream;
                    } else {
                        clauses_by_path.insert(mp, inh_stream);
                    }
                }
            }

            // If mounting `prefix`'s own static/late-bound parents just discovered nested
            // `SubParentOp`s under `prefix` (e.g. `A -> @Outer` discovering `A.Mid -> @Inner`),
            // OR `prefix` is a `LateBound` target with unresolved host-declared descendant
            // sub-parents later in this round's `order` (`A -> @Base` + `A.Inner -> ^^Proto` +
            // `B -> ^A`, `R8-S2-07`), defer freezing `prefix`'s `local_spec` until those nested
            // sub-parents resolve (`R5-S2-03`, `R8-S2-07`)!
            let discovered_under_self = newly_discovered_here
                .keys()
                .any(|k| k == &prefix || k.starts_with(&prefix));
            let has_unresolved_desc = late_targets.contains(&prefix)
                && order[ord_idx + 1..]
                    .iter()
                    .any(|d| d != &prefix && d.starts_with(&prefix));
            for (k, ops) in newly_discovered_here {
                discovered_nested.entry(k).or_default().extend(ops);
            }
            if discovered_under_self || has_unresolved_desc {
                deferred_local_builds.insert(prefix.clone(), (rel_edges, my_late_edges));
                discovered_nested.entry(prefix.clone()).or_default();
                deferred_prefixes.insert(prefix);
                continue;
            }

            // Build `effective_inherited` from non-sanitized sub-parent clauses mounted at or under
            // `prefix` (sanitized `outer_map` clauses are materialized directly into `proto_clauses`
            // so `LateBound` inheritors preserve exact firewalls, guards, nested `Extend`s, and
            // `Remove`/`Replace` semantics, `R4-S2-09`, `R5-S2-03`, `R11-S2-01`, `R11-S2-02`).
            let own_or_desc_sources: HashSet<&MappedSpec> = mounted_inherited_sources
                .iter()
                .filter(|(mp, _, _, is_san)| mp.starts_with(&prefix) && !*is_san)
                .map(|(_, ms, _, _)| ms)
                .collect();
            let own_only_sources: HashSet<&MappedSpec> = mounted_inherited_sources
                .iter()
                .filter(|(mp, _, _, is_san)| mp == &prefix && !*is_san)
                .map(|(_, ms, _, _)| ms)
                .collect();
            let mut effective_inherited: BTreeMap<SlotPath, Vec<FlatClause>> = BTreeMap::new();
            for (mp, mstream) in &mounted_inherited_by_path {
                if mp.starts_with(&prefix) {
                    for fc in mstream {
                        if own_or_desc_sources.contains(&fc.source) {
                            effective_inherited
                                .entry(mp.clone())
                                .or_default()
                                .push(fc.clone());
                        }
                    }
                }
            }

            let own_paths_now: Vec<SlotPath> = clauses_by_path
                .keys()
                .filter(|k| k.starts_with(&prefix))
                .cloned()
                .collect();
            let mut proto_clauses: BTreeMap<SlotPath, Vec<FlatClause>> = BTreeMap::new();
            for full_p in &own_paths_now {
                if let Some(stream) = clauses_by_path.get(full_p) {
                    let host_only: Vec<FlatClause> = stream
                        .iter()
                        .filter(|fc| !own_or_desc_sources.contains(&fc.source))
                        .cloned()
                        .collect();
                    if host_only.is_empty() {
                        continue;
                    }
                    proto_clauses.insert(full_p.clone(), host_only);
                }
            }
            // Propagate nested `mounted_inherited_sources` strictly per recorded author (`R7-S2-03`).
            let desc_source_authors: Vec<(MappedSpec, Vec<MappedSpec>)> = mounted_inherited_sources
                .iter()
                .filter(|(mp, _, _, _)| mp.starts_with(&prefix) && mp != &prefix)
                .map(|(_, ms, auths, _)| (ms.clone(), auths.clone()))
                .collect();
            for (ms, auths) in &desc_source_authors {
                for author in auths {
                    ancestors.grant_to_author_and_descendants(author, std::slice::from_ref(ms));
                }
            }

            // Apply all causally relevant `RemoveTree`s (including `rt.prefix == prefix` and
            // enclosing ancestor removals!) at their exact causal order (`R3-S2-06`).
            let proto_rts: Vec<RemoveTreeOp> = remove_trees
                .iter()
                .filter(|rt| rt.prefix.starts_with(&prefix) || prefix.starts_with(&rt.prefix))
                .cloned()
                .collect();
            if !proto_rts.is_empty() {
                let empty_retracted = HashSet::new();
                apply_deferred_remove_trees(
                    &proto_rts,
                    &empty_retracted,
                    &mut proto_clauses,
                    ancestors,
                );
            }

            let mut local_clauses = Vec::new();
            let mut pending_local_guards: Vec<(usize, Vec<BundleGuard>)> = Vec::new();
            let mut emitted_rel_paths: BTreeSet<SlotPath> = BTreeSet::new();

            // Preserve host-declared nested sub-parents (`(:extend Child (:add-parent ...))`),
            // targeted `remove_parents`, and full `replace_parents` (`R7-S2-04`, `R12-S2-03a`, `R13-S2-04`)
            // inside `local_spec(prefix)` without destructively turning `remove_parents` into `replace_parents`!
            let mut all_desc_prefixes: BTreeSet<&SlotPath> = BTreeSet::new();
            for p in resolved_sub_edges.keys() {
                if p.starts_with(&prefix) && p != &prefix {
                    all_desc_prefixes.insert(p);
                }
            }
            for p in &prefix_had_replace_parents {
                if p.starts_with(&prefix) && p != &prefix {
                    all_desc_prefixes.insert(p);
                }
            }
            for p in prefix_removed_parents.keys() {
                if p.starts_with(&prefix) && p != &prefix {
                    all_desc_prefixes.insert(p);
                }
            }
            for desc_p in all_desc_prefixes {
                let Some(rel_desc) = desc_p.strip_prefix(&prefix) else {
                    continue;
                };
                let desc_had_replace = prefix_had_replace_parents.contains(desc_p);
                let mut nested_add_parents = Vec::new();
                let mut nested_late_origins: Vec<(usize, SlotPath)> = Vec::new();
                if let Some(recs) = resolved_sub_edges.get(desc_p) {
                    for (
                        orig_edge,
                        resolved_sh,
                        rel_em,
                        op_src,
                        op_ord,
                        op_orig,
                        was_sanitized,
                        late_origin_opt,
                    ) in recs
                    {
                        // Skip nested sub-parents already supplied by `prefix`'s own `rel_edges`,
                        // UNLESS `desc_p` underwent a full `replace_parents` (`R12-S2-03a`, `R13-S2-04`)!
                        if !desc_had_replace && own_only_sources.contains(op_src) {
                            continue;
                        }
                        // Skip if retracted by a causally later `proto_rt`.
                        let retracted_by_rt = proto_rts.iter().any(|rt| {
                            desc_p.starts_with(&rt.prefix)
                                && if let Some((orig_s, orig_o)) = op_orig {
                                    (*orig_s == rt.source && *orig_o < rt.order)
                                        || (*orig_s != rt.source
                                            && is_ancestor_or_same(orig_s, &rt.source, ancestors))
                                } else {
                                    (*op_src == rt.source && *op_ord < rt.order)
                                        || (*op_src != rt.source
                                            && is_ancestor_or_same(op_src, &rt.source, ancestors))
                                }
                        });
                        if retracted_by_rt {
                            continue;
                        }
                        let nested_edge = match orig_edge {
                            ParentEdge::LateBound { target_slot, .. }
                                if !*was_sanitized && target_slot.starts_with(&prefix) =>
                            {
                                let rel_tgt = target_slot
                                    .strip_prefix(&prefix)
                                    .unwrap_or_else(|| SlotPath(Vec::new()));
                                ParentEdge::LateBound {
                                    depth: rel_desc.0.len(),
                                    target_slot: rel_tgt,
                                    edge_map: rel_em.clone(),
                                }
                            }
                            _ => {
                                if let Some(lo) = late_origin_opt {
                                    nested_late_origins
                                        .push((nested_add_parents.len(), lo.clone()));
                                }
                                ParentEdge::Static {
                                    spec: resolved_sh.clone(),
                                    edge_map: rel_em.clone(),
                                }
                            }
                        };
                        nested_add_parents.push(nested_edge);
                    }
                }
                if desc_had_replace {
                    let ext_cl_idx = local_clauses.len();
                    for (ei, lo) in nested_late_origins {
                        local_extend_late_targets
                            .insert((prefix.clone(), ext_cl_idx, true, ei), lo);
                    }
                    local_clauses.push(SlotClause::new(
                        rel_desc,
                        ClauseKind::Extend(SpecDelta {
                            replace_parents: Some(nested_add_parents),
                            ..SpecDelta::default()
                        }),
                    ));
                } else {
                    let mut nested_remove_parents = Vec::new();
                    if let Some(rm_recs) = prefix_removed_parents.get(desc_p) {
                        for (rm_sh, op_src, op_ord, op_orig) in rm_recs {
                            if own_only_sources.contains(op_src) {
                                continue;
                            }
                            let retracted_by_rt = proto_rts.iter().any(|rt| {
                                desc_p.starts_with(&rt.prefix)
                                    && if let Some((orig_s, orig_o)) = op_orig {
                                        (*orig_s == rt.source && *orig_o < rt.order)
                                            || (*orig_s != rt.source
                                                && is_ancestor_or_same(
                                                    orig_s, &rt.source, ancestors,
                                                ))
                                    } else {
                                        (*op_src == rt.source && *op_ord < rt.order)
                                            || (*op_src != rt.source
                                                && is_ancestor_or_same(
                                                    op_src, &rt.source, ancestors,
                                                ))
                                    }
                            });
                            if !retracted_by_rt && !nested_remove_parents.contains(rm_sh) {
                                nested_remove_parents.push(rm_sh.clone());
                            }
                        }
                    }
                    if !nested_add_parents.is_empty() || !nested_remove_parents.is_empty() {
                        let ext_cl_idx = local_clauses.len();
                        for (ei, lo) in nested_late_origins {
                            local_extend_late_targets
                                .insert((prefix.clone(), ext_cl_idx, false, ei), lo);
                        }
                        local_clauses.push(SlotClause::new(
                            rel_desc,
                            ClauseKind::Extend(SpecDelta {
                                add_parents: nested_add_parents,
                                remove_parents: nested_remove_parents,
                                ..SpecDelta::default()
                            }),
                        ));
                    }
                }
            }

            for (full_p, stream) in &proto_clauses {
                if !full_p.starts_with(&prefix) {
                    continue;
                }
                let rel_p = full_p.strip_prefix(&prefix).expect("starts_with");
                emitted_rel_paths.insert(rel_p.clone());
                // Check whether the inherited parent actually resolves to a live (non-Removed) slot (`R4-S2-05`).
                let has_parent_def = effective_inherited.get(full_p).is_some_and(|inh_stream| {
                    !matches!(
                        resolve_single_slot_clauses(full_p, inh_stream, ancestors),
                        Ok((SlotOutcome::Removed, _))
                    )
                });

                // Prune any earlier clause causally superseded by a later `Replace` or `Remove`
                // (even when an incomparable non-conflicting `Abstract`/`Default` sibling sits
                // earlier in `stream`, `R3-S2-06`, `R12-S2-03b`).
                let mut superseded = vec![false; stream.len()];
                for (i, fc) in stream.iter().enumerate() {
                    if matches!(
                        fc.kind,
                        FlatClauseKind::Replace { .. } | FlatClauseKind::Remove
                    ) {
                        for (j, prev) in stream[..i].iter().enumerate() {
                            if is_ancestor_or_same(&prev.source, &fc.source, ancestors) {
                                superseded[j] = true;
                            }
                        }
                    }
                }
                let eff: Vec<&FlatClause> = stream
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| !superseded[*j])
                    .map(|(_, fc)| fc)
                    .collect();
                if eff.is_empty() {
                    continue;
                }
                match &eff[0].kind {
                    FlatClauseKind::Remove => {
                        // Collapse leading consecutive/idempotent diamond `Remove`s (`R6-S2-08`),
                        // and only emit a single `Remove` if a live inherited parent clause
                        // existed causally BEFORE the leading `Remove` (`R6-S2-03`)!
                        let first_non_remove = eff
                            .iter()
                            .position(|fc| !matches!(fc.kind, FlatClauseKind::Remove));
                        let has_prior_parent_def = has_parent_def
                            && effective_inherited.get(full_p).is_some_and(|inh_stream| {
                                let rem0 = eff[0];
                                let rem_eff = effective_order(rem0);
                                inh_stream.iter().any(|ic| {
                                    effective_order(ic) < rem_eff
                                        || (ic.source != rem0.source
                                            && is_ancestor_or_same(
                                                &ic.source,
                                                &rem0.source,
                                                ancestors,
                                            ))
                                })
                            });
                        if has_prior_parent_def {
                            local_clauses.push(SlotClause::new(rel_p.clone(), ClauseKind::Remove));
                        }
                        if let Some(idx) = first_non_remove {
                            for fc in &eff[idx..] {
                                if !fc.bundle_guards.is_empty() {
                                    pending_local_guards
                                        .push((local_clauses.len(), fc.bundle_guards.clone()));
                                }
                                local_clauses.push(SlotClause::new(
                                    rel_p.clone(),
                                    flat_clause_to_local_kind(&fc.kind, &prefix),
                                ));
                            }
                        }
                    }
                    FlatClauseKind::Replace { contract, body } if !has_parent_def => {
                        if !eff[0].bundle_guards.is_empty() {
                            pending_local_guards
                                .push((local_clauses.len(), eff[0].bundle_guards.clone()));
                        }
                        local_clauses.push(SlotClause::new(
                            rel_p.clone(),
                            flat_clause_to_local_kind(
                                &FlatClauseKind::Introduce {
                                    contract: contract.clone(),
                                    body: body.clone(),
                                },
                                &prefix,
                            ),
                        ));
                        for fc in &eff[1..] {
                            if !fc.bundle_guards.is_empty() {
                                pending_local_guards
                                    .push((local_clauses.len(), fc.bundle_guards.clone()));
                            }
                            local_clauses.push(SlotClause::new(
                                rel_p.clone(),
                                flat_clause_to_local_kind(&fc.kind, &prefix),
                            ));
                        }
                    }
                    _ => {
                        for fc in eff {
                            if !fc.bundle_guards.is_empty() {
                                pending_local_guards
                                    .push((local_clauses.len(), fc.bundle_guards.clone()));
                            }
                            local_clauses.push(SlotClause::new(
                                rel_p.clone(),
                                flat_clause_to_local_kind(&fc.kind, &prefix),
                            ));
                        }
                    }
                }
            }
            // If a `proto_rt` removes a live path inherited purely from `mount_edges` (or nested sub-parents), emit `Remove` for it!
            for (inh_p, inh_stream) in &effective_inherited {
                if !inh_p.starts_with(&prefix) {
                    continue;
                }
                let rel_p = inh_p.strip_prefix(&prefix).expect("starts_with");
                if emitted_rel_paths.contains(&rel_p) {
                    continue;
                }
                if matches!(
                    resolve_single_slot_clauses(inh_p, inh_stream, ancestors),
                    Ok((SlotOutcome::Removed, _))
                ) {
                    continue;
                }
                let removed_by_rt = proto_rts.iter().any(|rt| {
                    inh_p.starts_with(&rt.prefix)
                        && inh_stream.iter().any(|cl| {
                            if let Some((orig_src, orig_ord)) = &cl.origin_op
                                && *orig_src == rt.source
                                && *orig_ord > rt.order
                            {
                                return false;
                            }
                            (cl.source == rt.source && cl.order < rt.order)
                                || (cl.source != rt.source
                                    && is_ancestor_or_same(&cl.source, &rt.source, ancestors))
                        })
                });
                if removed_by_rt {
                    local_clauses.push(SlotClause::new(rel_p, ClauseKind::Remove));
                }
            }

            let is_populated = !rel_edges.is_empty()
                || !local_clauses.is_empty()
                || clauses_by_path.keys().any(|k| k.starts_with(&prefix));
            let local_spec = SpecNode {
                parents: rel_edges,
                clauses: local_clauses,
            };
            // Always hash transient synthesized `local_spec` via `SpecNode::encode` +
            // `pending_local_guards` (`R10-S2-01`, `R17-S2-01`) so internal-only Phase-2 fields
            // (`RootAnchored` `SlotRef`/`SchemaRef` paths, per-occurrence `guard_id`/`trait_guard_id`,
            // and `BundleGuard`s) NEVER collide in `SpecStore` or with wire `CasEnvelope` hashes!
            let p_sh = {
                let mut gh = CanonicalHasher::new(b"glam-obj/local-spec/v1");
                local_spec.encode(&mut gh);
                gh.write_usize(pending_local_guards.len());
                for (cl_idx, bgs) in &pending_local_guards {
                    gh.write_usize(*cl_idx).write_usize(bgs.len());
                    for bg in bgs {
                        gh.write_str(bg.id_hex());
                    }
                }
                let synth_sh = SpecHash::from_content_hash(
                    glam_hash::ContentHash::new(
                        glam_hash::HashAlg::Blake3_256,
                        gh.finish().as_bytes().to_vec(),
                    )
                    .expect("blake3-256"),
                );
                store.insert_with_hash(synth_sh.clone(), local_spec);
                synth_sh
            };
            synthesized_locals.insert(p_sh.clone());
            if !my_late_edges.is_empty() {
                prefix_late_edges.insert(prefix.clone(), my_late_edges);
            }
            for (cl_idx, bgs) in pending_local_guards {
                local_clause_guards.insert((prefix.clone(), cl_idx), bgs);
            }
            if is_populated {
                populated_prefixes.insert(prefix.clone());
            }
            prefix_spec_hashes.insert(prefix.clone(), p_sh);
        }

        pending_sub_parents = discovered_nested;
    }

    Ok(())
}

/// Recursively flatten clauses from a static sub-parent `SpecNode` (handling nested
/// `ClauseKind::Extend` parent edits and deferred symmetric `ClauseKind::RemoveTree`, R2-S2-09).
#[allow(clippy::too_many_arguments)]
fn flatten_local_clauses(
    clauses: &[SlotClause],
    raw_sub_prefix: &SlotPath,
    target_prefix: &SlotPath,
    edge_map: &EdgeMap,
    mounted_source: &MappedSpec,
    sub_mro_rev_idx: usize,
    seq: &mut usize,
    origin_op: Option<&(MappedSpec, (usize, usize))>,
    allow_root_anchor: bool,
    proto_prefixes: &[SlotPath],
    local_clause_guards: &LocalClauseGuardsMap,
    local_extend_late_targets: &LocalExtendLateTargetsMap,
    compose_work: &mut usize,
    out: &mut BTreeMap<SlotPath, Vec<FlatClause>>,
    out_remove_trees: &mut Vec<RemoveTreeOp>,
    out_nested_parents: &mut BTreeMap<SlotPath, Vec<SubParentOp>>,
) -> Result<(), ObjError> {
    for (cl_idx, cl) in clauses.iter().enumerate() {
        let raw_full = if raw_sub_prefix.is_empty() {
            cl.path.clone()
        } else {
            raw_sub_prefix.join(&cl.path)
        };
        match &cl.kind {
            ClauseKind::Extend(delta) => {
                if !delta.add_parents.is_empty()
                    || !delta.remove_parents.is_empty()
                    || delta.replace_parents.is_some()
                {
                    let rel_mapped = edge_map.defs().apply_dir_prefix(&raw_full).map_err(|f| {
                        ObjError::ForbiddenPath {
                            path: f.path,
                            matched_prefix: f.matched_prefix,
                            role: "inherited-extend-prefix",
                        }
                    })?;
                    let mounted_prefix = target_prefix.join(&rel_mapped);
                    let mut add_mapped = Vec::with_capacity(delta.add_parents.len());
                    let mut add_late_origins = Vec::with_capacity(delta.add_parents.len());
                    for (ei, pe) in delta.add_parents.iter().enumerate() {
                        add_mapped.push(map_parent_edge(
                            pe,
                            &raw_full,
                            &mounted_prefix,
                            edge_map,
                            compose_work,
                        )?);
                        let lo = if raw_sub_prefix.is_empty() {
                            proto_prefixes.iter().find_map(|ppfx| {
                                local_extend_late_targets
                                    .get(&(ppfx.clone(), cl_idx, false, ei))
                                    .cloned()
                            })
                        } else {
                            None
                        };
                        add_late_origins.push(lo);
                    }
                    let mut replace_late_origins = Vec::new();
                    let repl_mapped = match &delta.replace_parents {
                        Some(ps) => {
                            let mut v = Vec::with_capacity(ps.len());
                            replace_late_origins.reserve(ps.len());
                            for (ei, pe) in ps.iter().enumerate() {
                                v.push(map_parent_edge(
                                    pe,
                                    &raw_full,
                                    &mounted_prefix,
                                    edge_map,
                                    compose_work,
                                )?);
                                let lo = if raw_sub_prefix.is_empty() {
                                    proto_prefixes.iter().find_map(|ppfx| {
                                        local_extend_late_targets
                                            .get(&(ppfx.clone(), cl_idx, true, ei))
                                            .cloned()
                                    })
                                } else {
                                    None
                                };
                                replace_late_origins.push(lo);
                            }
                            Some(v)
                        }
                        None => None,
                    };
                    let nested_outer = EdgeMap::mount(target_prefix.0.clone())
                        .try_compose_metered(edge_map, compose_work)
                        .and_then(|em| {
                            em.try_compose_metered(
                                &EdgeMap::mount(raw_full.0.clone()),
                                compose_work,
                            )
                        })
                        .map_err(|m| ObjError::ResourceLimitExceeded(m.to_string()))?;
                    let op_order = (sub_mro_rev_idx, *seq);
                    *seq += 1;
                    out_nested_parents
                        .entry(mounted_prefix)
                        .or_default()
                        .push(SubParentOp {
                            source: mounted_source.clone(),
                            order: op_order,
                            origin_op: origin_op.cloned(),
                            outer_map: nested_outer,
                            add_parents: add_mapped,
                            add_late_origins,
                            remove_parents: delta.remove_parents.clone(),
                            replace_parents: repl_mapped,
                            replace_late_origins,
                        });
                }
                flatten_local_clauses(
                    &delta.clauses,
                    &raw_full,
                    target_prefix,
                    edge_map,
                    mounted_source,
                    sub_mro_rev_idx,
                    seq,
                    origin_op,
                    allow_root_anchor,
                    &[],
                    local_clause_guards,
                    local_extend_late_targets,
                    compose_work,
                    out,
                    out_remove_trees,
                    out_nested_parents,
                )?;
            }
            ClauseKind::RemoveTree => {
                let rel_mapped = edge_map.defs().apply_dir_prefix(&raw_full).map_err(|f| {
                    ObjError::ForbiddenPath {
                        path: f.path,
                        matched_prefix: f.matched_prefix,
                        role: "inherited-remove-tree",
                    }
                })?;
                let mounted_prefix = target_prefix.join(&rel_mapped);
                let order = (sub_mro_rev_idx, *seq);
                *seq += 1;
                out_remove_trees.push(RemoveTreeOp {
                    source: mounted_source.clone(),
                    prefix: mounted_prefix,
                    order,
                    origin_op: origin_op.cloned(),
                });
            }
            _ => {
                // ALWAYS use `apply_leaf` for concrete leaf clauses (including empty relative
                // path `SlotPath([])` inside `local_spec(Vault.secret)` so `[""] -> None`
                // from `forbid_leaf` is enforced, `R8-S2-01`)!
                let rel_mapped =
                    edge_map
                        .defs()
                        .apply_leaf(&raw_full)
                        .map_err(|f| ObjError::ForbiddenPath {
                            path: f.path,
                            matched_prefix: f.matched_prefix,
                            role: "inherited-subobject",
                        })?;
                let mounted_path = target_prefix.join(&rel_mapped);
                let mut bundle_guards = Vec::new();
                let mut seen_guard_ids: HashSet<String> = HashSet::new();
                let mut prev_guard_map: HashMap<String, String> = HashMap::new();
                let mut shared_hop_refs: Option<(Arc<PathMap>, Digest)> = None;
                // Preserve Phase-1/2 `BundleGuard`s carried by synthesized `local_spec` clauses
                // (remapping internal `mapped_inst` via `edge_map.refs()` and appending this
                // `LateBound` hop; keeping external `@root.` guards intact, `R9-S2-01b`, `R10-S2-01`, `R10-S2-03`).
                if raw_sub_prefix.is_empty() {
                    for ppfx in proto_prefixes {
                        if let Some(prev_bgs) = local_clause_guards.get(&(ppfx.clone(), cl_idx)) {
                            for prev_bg in prev_bgs {
                                let old_gid = prev_bg.id_hex().to_string();
                                let mut bg = prev_bg.clone();
                                if let Some(rel_inst) = bg.mapped_inst.strip_prefix(ppfx) {
                                    let remapped_dir = edge_map
                                        .refs()
                                        .apply_dir_prefix(&rel_inst)
                                        .map_err(|f| ObjError::ForbiddenPath {
                                            path: f.path,
                                            matched_prefix: f.matched_prefix,
                                            role: "bundle-member",
                                        })?;
                                    let new_mapped = if target_prefix.is_empty() {
                                        remapped_dir
                                    } else {
                                        target_prefix.join(&remapped_dir)
                                    };
                                    let hop = if !edge_map.refs().is_identity()
                                        || !target_prefix.is_empty()
                                    {
                                        let (refs_arc, refs_hash) = shared_hop_refs
                                            .get_or_insert_with(|| {
                                                let pm = Arc::new(edge_map.refs().clone());
                                                let h = hash_path_map(&pm);
                                                (pm, h)
                                            });
                                        Some((
                                            Some(ppfx.clone()),
                                            target_prefix.clone(),
                                            Arc::clone(refs_arc),
                                            *refs_hash,
                                        ))
                                    } else {
                                        None
                                    };
                                    bg.set_mapped_and_maybe_push_hop(new_mapped, hop);
                                }
                                let new_gid = bg.id_hex().to_string();
                                prev_guard_map.insert(old_gid, new_gid.clone());
                                if seen_guard_ids.insert(new_gid) {
                                    bundle_guards.push(bg);
                                }
                            }
                        }
                    }
                }
                if !edge_map.refs().is_identity() {
                    let mut fresh_bgs = Vec::new();
                    match &cl.kind {
                        ClauseKind::Abstract { contract, .. } => {
                            collect_term_bundle_guards(
                                contract,
                                raw_sub_prefix,
                                target_prefix,
                                edge_map,
                                &mut fresh_bgs,
                            );
                        }
                        ClauseKind::Default { contract, body }
                        | ClauseKind::Override { contract, body, .. } => {
                            if let Some(c) = contract {
                                collect_term_bundle_guards(
                                    c,
                                    raw_sub_prefix,
                                    target_prefix,
                                    edge_map,
                                    &mut fresh_bgs,
                                );
                            }
                            collect_body_bundle_guards(
                                body,
                                raw_sub_prefix,
                                target_prefix,
                                edge_map,
                                &mut fresh_bgs,
                            );
                        }
                        ClauseKind::Introduce { contract, body }
                        | ClauseKind::Replace { contract, body } => {
                            collect_term_bundle_guards(
                                contract,
                                raw_sub_prefix,
                                target_prefix,
                                edge_map,
                                &mut fresh_bgs,
                            );
                            collect_body_bundle_guards(
                                body,
                                raw_sub_prefix,
                                target_prefix,
                                edge_map,
                                &mut fresh_bgs,
                            );
                        }
                        ClauseKind::Remove | ClauseKind::RemoveTree | ClauseKind::Extend(_) => {}
                    }
                    for fbg in fresh_bgs {
                        if seen_guard_ids.insert(fbg.id_hex().to_string()) {
                            bundle_guards.push(fbg);
                        }
                    }
                }
                let mounted_kind = remount_local_clause_kind(
                    &cl.kind,
                    raw_sub_prefix,
                    target_prefix,
                    edge_map,
                    &mounted_path,
                    allow_root_anchor,
                    &prev_guard_map,
                )?;
                let order = (sub_mro_rev_idx, *seq);
                *seq += 1;
                out.entry(mounted_path).or_default().push(FlatClause {
                    source: mounted_source.clone(),
                    kind: mounted_kind,
                    order,
                    origin_op: origin_op.cloned(),
                    bundle_guards,
                });
            }
        }
    }
    Ok(())
}

/// Total causal order key for a `FlatClause`: mounted clauses (`origin_op == Some`) sort
/// immediately before their attaching `SubParentOp`'s order (`sub_kind = 0`, preserving C3 order
/// via stable sort), while direct Phase-1 clauses sort at `sub_kind = 1` (`R6-S2-03`).
fn effective_order(cl: &FlatClause) -> (usize, usize, usize) {
    match &cl.origin_op {
        Some((_, orig_ord)) => (orig_ord.0, orig_ord.1, 0),
        None => (cl.order.0, cl.order.1, 1),
    }
}

/// Expand deferred `RemoveTree` operations against the complete (Phase 1 + Phase 2) slot map
/// symmetrically: each `RemoveTree` affects every descendant path that has at least one ancestor
/// or earlier same-spec clause, inserting `Remove` at its exact causal `order` (AUD-041, R2-S2-09).
fn apply_deferred_remove_trees(
    remove_trees: &[RemoveTreeOp],
    rts_retracted_sub_parent: &HashSet<usize>,
    clauses_by_path: &mut BTreeMap<SlotPath, Vec<FlatClause>>,
    ancestors: &AncestorMap,
) {
    for (rt_idx, rt) in remove_trees.iter().enumerate() {
        // Use host attaching `origin_op` causal order for deferred sub-parent `RemoveTree`s (`R8-S2-08`).
        let rt_eff = match &rt.origin_op {
            Some((_, orig_ord)) => (orig_ord.0, orig_ord.1, 0usize),
            None => (rt.order.0, rt.order.1, 1usize),
        };
        let cl_after_rt = |cl: &FlatClause| -> bool {
            let cl_eff = effective_order(cl);
            if cl_eff != rt_eff {
                return cl_eff > rt_eff;
            }
            // Same causal mounting bucket: place strictly later same-spec clauses and strict
            // descendants AFTER `rt`, keeping ancestors BEFORE `rt` (`R8-S2-08`).
            (cl.source == rt.source && cl.order > rt.order)
                || (cl.source != rt.source
                    && is_ancestor_or_same(&rt.source, &cl.source, ancestors))
        };
        let matching_paths: Vec<SlotPath> = clauses_by_path
            .iter()
            .filter(|(p, stream)| {
                p.starts_with(&rt.prefix)
                    && stream.iter().any(|cl| {
                        if let Some((orig_src, orig_ord)) = &cl.origin_op
                            && *orig_src == rt.source
                            && *orig_ord > rt.order
                        {
                            return false;
                        }
                        (cl.source == rt.source && cl.order < rt.order)
                            || (cl.source != rt.source
                                && is_ancestor_or_same(&cl.source, &rt.source, ancestors))
                    })
            })
            .map(|(p, _)| p.clone())
            .collect();

        if matching_paths.is_empty() {
            if !rts_retracted_sub_parent.contains(&rt_idx) {
                let stream = clauses_by_path.entry(rt.prefix.clone()).or_default();
                let insert_pos = stream.iter().position(cl_after_rt).unwrap_or(stream.len());
                stream.insert(
                    insert_pos,
                    FlatClause {
                        source: rt.source.clone(),
                        kind: FlatClauseKind::Remove,
                        order: rt.order,
                        origin_op: rt.origin_op.clone(),
                        bundle_guards: Vec::new(),
                    },
                );
            }
        } else {
            for mp in matching_paths {
                let stream = clauses_by_path.entry(mp).or_default();
                let insert_pos = stream.iter().position(cl_after_rt).unwrap_or(stream.len());
                stream.insert(
                    insert_pos,
                    FlatClause {
                        source: rt.source.clone(),
                        kind: FlatClauseKind::Remove,
                        order: rt.order,
                        origin_op: rt.origin_op.clone(),
                        bundle_guards: Vec::new(),
                    },
                );
            }
        }
    }
}

/// Convert a host-level `FlatClauseKind` under `prefix` into a relative `ClauseKind`
/// where any internal reference to `prefix` or `prefix.*` becomes `@local` / `@local.*`
/// (enabling open self-recursion when inherited by another prefix `Q`!).
fn flat_clause_to_local_kind(kind: &FlatClauseKind, prefix: &SlotPath) -> ClauseKind {
    match kind {
        FlatClauseKind::Abstract { contract, deps } => ClauseKind::Abstract {
            contract: relativize_term(contract, prefix),
            deps: relativize_deps(deps, prefix),
        },
        FlatClauseKind::Default { contract, body } => ClauseKind::Default {
            contract: contract.as_ref().map(|c| relativize_term(c, prefix)),
            body: relativize_body(body, prefix),
        },
        FlatClauseKind::Introduce { contract, body } => ClauseKind::Introduce {
            contract: relativize_term(contract, prefix),
            body: relativize_body(body, prefix),
        },
        FlatClauseKind::Override {
            contract,
            body,
            uses_prior,
        } => ClauseKind::Override {
            contract: contract.as_ref().map(|c| relativize_term(c, prefix)),
            body: relativize_body(body, prefix),
            uses_prior: *uses_prior,
        },
        FlatClauseKind::Replace { contract, body } => ClauseKind::Replace {
            contract: relativize_term(contract, prefix),
            body: relativize_body(body, prefix),
        },
        FlatClauseKind::Remove => ClauseKind::Remove,
    }
}

fn relativize_body(body: &SlotBody, prefix: &SlotPath) -> SlotBody {
    match body {
        SlotBody::Term { term, deps } => SlotBody::Term {
            term: relativize_term(term, prefix),
            deps: relativize_deps(deps, prefix),
        },
        SlotBody::DataSchema {
            params,
            indices,
            is_prop,
            is_opaque,
            mode,
            deps,
        } => SlotBody::DataSchema {
            params: params
                .iter()
                .map(|(u, ty)| (*u, relativize_term(ty, prefix)))
                .collect(),
            indices: indices
                .iter()
                .map(|(u, ty)| (*u, relativize_term(ty, prefix)))
                .collect(),
            is_prop: *is_prop,
            is_opaque: *is_opaque,
            mode: *mode,
            deps: relativize_deps(deps, prefix),
        },
        SlotBody::CtorField {
            fields,
            ret_indices,
            deps,
        } => SlotBody::CtorField {
            fields: fields
                .iter()
                .map(|(u, ty)| (*u, relativize_term(ty, prefix)))
                .collect(),
            ret_indices: ret_indices
                .iter()
                .map(|r| relativize_term(r, prefix))
                .collect(),
            deps: relativize_deps(deps, prefix),
        },
        SlotBody::StructSchema { is_opaque, mode } => SlotBody::StructSchema {
            is_opaque: *is_opaque,
            mode: *mode,
        },
        SlotBody::StructField { field_ty, deps } => SlotBody::StructField {
            field_ty: relativize_term(field_ty, prefix),
            deps: relativize_deps(deps, prefix),
        },
    }
}

fn relativize_term(term: &ObjTerm, prefix: &SlotPath) -> ObjTerm {
    let rel_schema = |sr: &SchemaRef| -> SchemaRef {
        match sr {
            SchemaRef::Final { depth: 0, path } => match path.strip_prefix(prefix) {
                Some(sub) => SchemaRef::Final {
                    depth: 0,
                    path: sub,
                },
                None => SchemaRef::RootAnchored(path.clone()),
            },
            SchemaRef::Final { path, .. } | SchemaRef::RootAnchored(path) => {
                SchemaRef::RootAnchored(path.clone())
            }
        }
    };
    term.try_map_refs::<std::convert::Infallible>(
        |sr| {
            Ok(match sr {
                SlotRef::Final { depth: 0, path } => match path.strip_prefix(prefix) {
                    Some(sub) => SlotRef::Final {
                        depth: 0,
                        path: sub,
                    },
                    None => SlotRef::RootAnchored {
                        is_prior: false,
                        path: path.clone(),
                    },
                },
                SlotRef::Prior { depth: 0, path } => match path.strip_prefix(prefix) {
                    Some(sub) => SlotRef::Prior {
                        depth: 0,
                        path: sub,
                    },
                    None => SlotRef::RootAnchored {
                        is_prior: true,
                        path: path.clone(),
                    },
                },
                SlotRef::Final { path, .. } => SlotRef::RootAnchored {
                    is_prior: false,
                    path: path.clone(),
                },
                SlotRef::Prior { path, .. } => SlotRef::RootAnchored {
                    is_prior: true,
                    path: path.clone(),
                },
                SlotRef::RootAnchored { is_prior, path } => SlotRef::RootAnchored {
                    is_prior: *is_prior,
                    path: path.clone(),
                },
            })
        },
        |sr| Ok(rel_schema(sr)),
        |sr, gid| Ok((rel_schema(sr), gid.map(String::from))),
    )
    .unwrap()
}

fn relativize_deps(deps: &[ReadDep], prefix: &SlotPath) -> Vec<ReadDep> {
    deps.iter()
        .map(|d| {
            if let ReadDep::RootAnchored { .. } = d {
                return d.clone();
            }
            if d.depth() == 0 {
                if let Some(sub) = d.path().strip_prefix(prefix) {
                    return d.with_depth_and_path(0, sub);
                }
                return ReadDep::RootAnchored {
                    is_prior: d.is_prior(),
                    is_impl: d.is_impl(),
                    path: d.path().clone(),
                };
            }
            d.clone()
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn remount_local_clause_kind(
    kind: &ClauseKind,
    raw_sub_prefix: &SlotPath,
    target_prefix: &SlotPath,
    edge_map: &EdgeMap,
    mounted_path: &SlotPath,
    allow_root_anchor: bool,
    prev_guard_map: &HashMap<String, String>,
) -> Result<FlatClauseKind, ObjError> {
    match kind {
        ClauseKind::Abstract { contract, deps } => Ok(FlatClauseKind::Abstract {
            contract: remount_local_term(
                contract,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                allow_root_anchor,
                prev_guard_map,
            )?,
            deps: remount_local_deps(
                deps,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                allow_root_anchor,
            )?,
        }),
        ClauseKind::Default { contract, body } => Ok(FlatClauseKind::Default {
            contract: match contract {
                Some(c) => Some(remount_local_term(
                    c,
                    raw_sub_prefix,
                    target_prefix,
                    edge_map,
                    allow_root_anchor,
                    prev_guard_map,
                )?),
                None => None,
            },
            body: remount_local_body(
                body,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                mounted_path,
                allow_root_anchor,
                prev_guard_map,
            )?,
        }),
        ClauseKind::Introduce { contract, body } => Ok(FlatClauseKind::Introduce {
            contract: remount_local_term(
                contract,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                allow_root_anchor,
                prev_guard_map,
            )?,
            body: remount_local_body(
                body,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                mounted_path,
                allow_root_anchor,
                prev_guard_map,
            )?,
        }),
        ClauseKind::Override {
            contract,
            body,
            uses_prior,
        } => Ok(FlatClauseKind::Override {
            contract: match contract {
                Some(c) => Some(remount_local_term(
                    c,
                    raw_sub_prefix,
                    target_prefix,
                    edge_map,
                    allow_root_anchor,
                    prev_guard_map,
                )?),
                None => None,
            },
            body: remount_local_body(
                body,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                mounted_path,
                allow_root_anchor,
                prev_guard_map,
            )?,
            uses_prior: *uses_prior,
        }),
        ClauseKind::Replace { contract, body } => Ok(FlatClauseKind::Replace {
            contract: remount_local_term(
                contract,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                allow_root_anchor,
                prev_guard_map,
            )?,
            body: remount_local_body(
                body,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                mounted_path,
                allow_root_anchor,
                prev_guard_map,
            )?,
        }),
        ClauseKind::Remove | ClauseKind::RemoveTree | ClauseKind::Extend(_) => {
            Ok(FlatClauseKind::Remove)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn remount_local_body(
    body: &SlotBody,
    raw_sub_prefix: &SlotPath,
    target_prefix: &SlotPath,
    edge_map: &EdgeMap,
    _mounted_path: &SlotPath,
    allow_root_anchor: bool,
    prev_guard_map: &HashMap<String, String>,
) -> Result<SlotBody, ObjError> {
    match body {
        SlotBody::Term { term, deps } => Ok(SlotBody::Term {
            term: remount_local_term(
                term,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                allow_root_anchor,
                prev_guard_map,
            )?,
            deps: remount_local_deps(
                deps,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                allow_root_anchor,
            )?,
        }),
        SlotBody::DataSchema {
            params,
            indices,
            is_prop,
            is_opaque,
            mode,
            deps,
        } => {
            let mut mp = Vec::with_capacity(params.len());
            for (u, ty) in params {
                mp.push((
                    *u,
                    remount_local_term(
                        ty,
                        raw_sub_prefix,
                        target_prefix,
                        edge_map,
                        allow_root_anchor,
                        prev_guard_map,
                    )?,
                ));
            }
            let mut mi = Vec::with_capacity(indices.len());
            for (u, ty) in indices {
                mi.push((
                    *u,
                    remount_local_term(
                        ty,
                        raw_sub_prefix,
                        target_prefix,
                        edge_map,
                        allow_root_anchor,
                        prev_guard_map,
                    )?,
                ));
            }
            Ok(SlotBody::DataSchema {
                params: mp,
                indices: mi,
                is_prop: *is_prop,
                is_opaque: *is_opaque,
                mode: *mode,
                deps: remount_local_deps(
                    deps,
                    raw_sub_prefix,
                    target_prefix,
                    edge_map,
                    allow_root_anchor,
                )?,
            })
        }
        SlotBody::CtorField {
            fields,
            ret_indices,
            deps,
        } => {
            let mut mf = Vec::with_capacity(fields.len());
            for (u, ty) in fields {
                mf.push((
                    *u,
                    remount_local_term(
                        ty,
                        raw_sub_prefix,
                        target_prefix,
                        edge_map,
                        allow_root_anchor,
                        prev_guard_map,
                    )?,
                ));
            }
            let mut mr = Vec::with_capacity(ret_indices.len());
            for r in ret_indices {
                mr.push(remount_local_term(
                    r,
                    raw_sub_prefix,
                    target_prefix,
                    edge_map,
                    allow_root_anchor,
                    prev_guard_map,
                )?);
            }
            Ok(SlotBody::CtorField {
                fields: mf,
                ret_indices: mr,
                deps: remount_local_deps(
                    deps,
                    raw_sub_prefix,
                    target_prefix,
                    edge_map,
                    allow_root_anchor,
                )?,
            })
        }
        SlotBody::StructSchema { is_opaque, mode } => Ok(SlotBody::StructSchema {
            is_opaque: *is_opaque,
            mode: *mode,
        }),
        SlotBody::StructField { field_ty, deps } => Ok(SlotBody::StructField {
            field_ty: remount_local_term(
                field_ty,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                allow_root_anchor,
                prev_guard_map,
            )?,
            deps: remount_local_deps(
                deps,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                allow_root_anchor,
            )?,
        }),
    }
}

fn remount_local_term(
    term: &ObjTerm,
    raw_sub_prefix: &SlotPath,
    target_prefix: &SlotPath,
    edge_map: &EdgeMap,
    allow_root_anchor: bool,
    prev_guard_map: &HashMap<String, String>,
) -> Result<ObjTerm, ObjError> {
    let map_local_path = |is_prior: bool,
                          depth: usize,
                          path: &SlotPath,
                          is_dir_prefix: bool|
     -> Result<SlotPath, ObjError> {
        // Strictly uphold Inverted Access Control: `depth > raw_sub_prefix.len()` is always
        // `ExcessParentDepth` (R2-S2-03, no escape hatch into enclosing host!).
        let abs_in_sub = SlotPath::resolve_relative(raw_sub_prefix, depth, path).map_err(|_| {
            ObjError::ExcessParentDepth {
                prefix: raw_sub_prefix.clone(),
                depth,
                target: path.clone(),
            }
        })?;
        let pm = if is_prior {
            edge_map.defs()
        } else {
            edge_map.refs()
        };
        let mapped = if is_dir_prefix {
            pm.apply_dir_prefix(&abs_in_sub)
        } else {
            pm.apply_leaf(&abs_in_sub)
        }
        .map_err(|f| ObjError::ForbiddenPath {
            path: f.path,
            matched_prefix: f.matched_prefix,
            role: if is_prior {
                "prior-reference"
            } else {
                "reference"
            },
        })?;
        if !mapped
            .0
            .iter()
            .all(|s| crate::path::is_valid_slot_segment(s))
        {
            return Err(ObjError::ForbiddenPath {
                path: abs_in_sub,
                matched_prefix: mapped.0,
                role: "reserved-segment",
            });
        }
        Ok(target_prefix.join(&mapped))
    };

    let map_schema = |sr: &SchemaRef, is_dir: bool| -> Result<SchemaRef, ObjError> {
        match sr {
            SchemaRef::RootAnchored(path) => {
                if !allow_root_anchor {
                    return Err(ObjError::ExcessParentDepth {
                        prefix: raw_sub_prefix.clone(),
                        depth: raw_sub_prefix.0.len() + 1,
                        target: path.clone(),
                    });
                }
                Ok(SchemaRef::Final {
                    depth: 0,
                    path: path.clone(),
                })
            }
            SchemaRef::Final { depth, path } => Ok(SchemaRef::Final {
                depth: 0,
                path: map_local_path(false, *depth, path, is_dir)?,
            }),
        }
    };

    let mut shared_refs: Option<(Arc<PathMap>, Digest)> = None;
    term.try_map_refs(
        |sr| match sr {
            SlotRef::RootAnchored { is_prior, path } => {
                if !allow_root_anchor {
                    return Err(ObjError::ExcessParentDepth {
                        prefix: raw_sub_prefix.clone(),
                        depth: raw_sub_prefix.0.len() + 1,
                        target: path.clone(),
                    });
                }
                Ok(if *is_prior {
                    SlotRef::Prior {
                        depth: 0,
                        path: path.clone(),
                    }
                } else {
                    SlotRef::Final {
                        depth: 0,
                        path: path.clone(),
                    }
                })
            }
            SlotRef::Final { depth, path } => Ok(SlotRef::Final {
                depth: 0,
                path: map_local_path(false, *depth, path, false)?,
            }),
            SlotRef::Prior { depth, path } => Ok(SlotRef::Prior {
                depth: 0,
                path: map_local_path(true, *depth, path, false)?,
            }),
        },
        |sr| map_schema(sr, false),
        |sr, old_gid_opt| {
            let mapped = map_schema(sr, true)?;
            let gid = if let Some(old_gid) = old_gid_opt {
                Some(
                    prev_guard_map
                        .get(old_gid)
                        .cloned()
                        .unwrap_or_else(|| old_gid.to_string()),
                )
            } else if !edge_map.refs().is_identity()
                && let SchemaRef::Final { depth, path } = sr
                && let Ok(orig_dir) = SlotPath::resolve_relative(raw_sub_prefix, *depth, path)
                && let SchemaRef::Final {
                    path: ref mapped_dir,
                    ..
                } = mapped
            {
                let (refs_arc, refs_hash) = shared_refs.get_or_insert_with(|| {
                    let pm = Arc::new(edge_map.refs().clone());
                    let h = hash_path_map(&pm);
                    (pm, h)
                });
                let bg = BundleGuard::single_arc(
                    mapped_dir.clone(),
                    orig_dir,
                    target_prefix.clone(),
                    Arc::clone(refs_arc),
                    *refs_hash,
                );
                Some(bg.id_hex().to_string())
            } else {
                None
            };
            Ok((mapped, gid))
        },
    )
}

fn remount_local_deps(
    deps: &[ReadDep],
    raw_sub_prefix: &SlotPath,
    target_prefix: &SlotPath,
    edge_map: &EdgeMap,
    allow_root_anchor: bool,
) -> Result<Vec<ReadDep>, ObjError> {
    let mut out = Vec::with_capacity(deps.len());
    for d in deps {
        if let ReadDep::RootAnchored { path, .. } = d {
            if !allow_root_anchor {
                return Err(ObjError::ExcessParentDepth {
                    prefix: raw_sub_prefix.clone(),
                    depth: raw_sub_prefix.0.len() + 1,
                    target: path.clone(),
                });
            }
            out.push(d.with_depth_and_path(0, path.clone()));
        } else {
            let abs_in_sub = SlotPath::resolve_relative(raw_sub_prefix, d.depth(), d.path())
                .map_err(|_| ObjError::ExcessParentDepth {
                    prefix: raw_sub_prefix.clone(),
                    depth: d.depth(),
                    target: d.path().clone(),
                })?;
            let pm = if d.is_prior() {
                edge_map.defs()
            } else {
                edge_map.refs()
            };
            // Always use `apply_leaf` on concrete `ReadDep`s (even empty relative path, `R8-S2-01`).
            let rel = pm
                .apply_leaf(&abs_in_sub)
                .map_err(|f| ObjError::ForbiddenPath {
                    path: f.path,
                    matched_prefix: f.matched_prefix,
                    role: if d.is_prior() {
                        "prior-reference"
                    } else {
                        "reference"
                    },
                })?;
            out.push(d.with_depth_and_path(0, target_prefix.join(&rel)));
        }
    }
    Ok(out)
}

// ============================================================================
// Phase 3: 7-Form Conflict Lattice Resolution (Symmetric `Remove` + Re-Introduce!)
// ============================================================================

pub(crate) struct PendingObjLayer {
    pub(crate) source_spec: SpecHash,
    pub(crate) contract: ObjTerm,
    pub(crate) term: ObjTerm,
    pub(crate) deps: Vec<ReadDep>,
    pub(crate) uses_prior: bool,
    pub(crate) bundle_guards: Vec<BundleGuard>,
    pub(crate) contract_bundle_guards: Vec<BundleGuard>,
}

pub(crate) struct PendingObjTermSlot {
    pub(crate) contract: ObjTerm,
    pub(crate) layers: Vec<PendingObjLayer>,
    pub(crate) contract_replaced: bool,
    pub(crate) contract_bundle_guards: Vec<BundleGuard>,
    /// Additional guarded ancestor/sibling contracts whose surface text matched via
    /// `eq_ignoring_guards` and whose trait firewalls must still be validated (`R16-HA-03`).
    pub(crate) extra_guarded_contracts: Vec<(ObjTerm, Vec<BundleGuard>)>,
}

pub(crate) struct PendingLayer {
    pub(crate) source_spec: SpecHash,
    pub(crate) contract: Term,
    pub(crate) term: Term,
    pub(crate) deps: Vec<ReadDep>,
    pub(crate) uses_prior: bool,
}

pub(crate) struct PendingTermSlot {
    pub(crate) contract: Term,
    pub(crate) layers: Vec<PendingLayer>,
    pub(crate) contract_replaced: bool,
}

enum SlotOutcome {
    Removed,
    Abstract(
        ObjTerm,
        Vec<ReadDep>,
        Vec<BundleGuard>,
        Vec<(ObjTerm, Vec<BundleGuard>)>,
    ),
    Term(PendingObjTermSlot),
    DataSchema(
        Vec<(Usage, ObjTerm)>,
        Vec<(Usage, ObjTerm)>,
        bool,
        bool,
        ResourceMode,
        Vec<ReadDep>,
    ),
    CtorField(Vec<(Usage, ObjTerm)>, Vec<ObjTerm>, Vec<ReadDep>),
    StructSchema(bool, ResourceMode),
    StructField(ObjTerm, Vec<ReadDep>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BranchAction {
    /// Abstract contract declaration (conflicts symmetrically only with `Removed`, `R3-S2-11`).
    Abstract,
    /// Cooperative `Override { uses_prior: true }` (commutes with sibling `Cooperative`!).
    Cooperative,
    /// Exclusive write (`Introduce`, `Override { uses_prior: false }`, `Replace`).
    Exclusive,
    /// Removal (`Remove`, commutes only with sibling `Removed`!).
    Removed,
}

#[inline]
fn branches_conflict(a: BranchAction, b: BranchAction) -> bool {
    use BranchAction as B;
    match (a, b) {
        (B::Abstract, B::Removed) | (B::Removed, B::Abstract) => true,
        (B::Abstract, B::Abstract | B::Cooperative | B::Exclusive)
        | (B::Cooperative | B::Exclusive, B::Abstract) => false,
        (B::Cooperative, B::Cooperative) | (B::Removed, B::Removed) => false,
        (B::Cooperative, B::Exclusive | B::Removed)
        | (B::Exclusive, B::Cooperative | B::Exclusive | B::Removed)
        | (B::Removed, B::Cooperative | B::Exclusive) => true,
    }
}

fn is_ancestor_or_same(prev: &MappedSpec, cur: &MappedSpec, ancestors: &AncestorMap) -> bool {
    prev == cur || ancestors.is_ancestor(prev, cur)
}

fn supersedes_branch(
    prev_src: &MappedSpec,
    prev_act: BranchAction,
    prev_ord: (usize, usize),
    cur_cl: &FlatClause,
    ancestors: &AncestorMap,
) -> bool {
    is_ancestor_or_same(prev_src, &cur_cl.source, ancestors)
        || (prev_act == BranchAction::Removed
            && matches!(
                &cur_cl.origin_op,
                Some((orig_src, orig_ord)) if prev_src == orig_src && prev_ord < *orig_ord
            ))
}

type CausalContract = (ObjTerm, Vec<BundleGuard>);
type HistoryEntry = (usize, BranchAction, Option<CausalContract>, bool);

/// Return indices in `history` of maximal causal ancestors of `cl` (clauses strictly preceding
/// `cl` in causal order that are not superseded by any later causal ancestor of `cl`, `R7-S2-07`).
fn maximal_causal_ancestors(
    history: &[HistoryEntry],
    clauses: &[FlatClause],
    cl: &FlatClause,
    ancestors: &AncestorMap,
) -> Vec<usize> {
    let mut anc_indices: Vec<usize> = Vec::new();
    for (hi, &(ci, act, _, _)) in history.iter().enumerate() {
        let prev = &clauses[ci];
        if supersedes_branch(&prev.source, act, prev.order, cl, ancestors) {
            anc_indices.push(hi);
        }
    }
    anc_indices
        .iter()
        .copied()
        .filter(|&hi| {
            let (ci, act_i, _, _) = history[hi];
            let prev_i = &clauses[ci];
            !anc_indices.iter().any(|&hj| {
                hj > hi && {
                    let cj = history[hj].0;
                    supersedes_branch(&prev_i.source, act_i, prev_i.order, &clauses[cj], ancestors)
                }
            })
        })
        .collect()
}

type ActiveBranch = (MappedSpec, BranchAction, Option<ObjTerm>, (usize, usize));

/// True iff `branch_src` has a destructive (`Exclusive`/`Removed`) causal ancestor in `history`
/// that is NOT also a causal ancestor of `other_src` (`R12-S2-02b`): prevents a branch that
/// removed/replaced the base and then applied a cooperative `prior` override from silently
/// dropping an incomparable sibling's cooperative override in one C3 order!
fn has_unshared_destructive(
    branch_src: &MappedSpec,
    other_src: &MappedSpec,
    history: &[HistoryEntry],
    clauses: &[FlatClause],
    ancestors: &AncestorMap,
) -> bool {
    history.iter().any(|&(ci, act, _, _)| {
        matches!(act, BranchAction::Exclusive | BranchAction::Removed)
            && is_ancestor_or_same(&clauses[ci].source, branch_src, ancestors)
            && !is_ancestor_or_same(&clauses[ci].source, other_src, ancestors)
    })
}

/// Symmetric live-frontier conflict check over `active_branches` (`R11-S2-03`, `R12-S2-02b`):
/// returns `Some` iff two incomparable currently live branches conflict (either directly via
/// `branches_conflict`, or two `Cooperative` branches where one underwent an unshared destructive
/// `Exclusive`/`Removed` reset!).
fn find_active_conflict(
    active_branches: &[ActiveBranch],
    history: &[HistoryEntry],
    clauses: &[FlatClause],
    ancestors: &AncestorMap,
) -> Option<(SpecHash, SpecHash)> {
    for (i, (src_i, act_i, _, _)) in active_branches.iter().enumerate() {
        for (src_j, act_j, _, _) in &active_branches[i + 1..] {
            if !is_ancestor_or_same(src_i, src_j, ancestors)
                && !is_ancestor_or_same(src_j, src_i, ancestors)
                && (branches_conflict(*act_i, *act_j)
                    || (*act_i == BranchAction::Cooperative
                        && *act_j == BranchAction::Cooperative
                        && (has_unshared_destructive(src_i, src_j, history, clauses, ancestors)
                            || has_unshared_destructive(
                                src_j, src_i, history, clauses, ancestors,
                            ))))
            {
                return Some((src_i.spec.clone(), src_j.spec.clone()));
            }
        }
    }
    None
}

/// Symmetric live-frontier contract-mismatch check over `active_branches` (`R12-S2-02a`).
fn find_active_contract_mismatch(
    active_branches: &[ActiveBranch],
    ancestors: &AncestorMap,
) -> Option<(ObjTerm, ObjTerm)> {
    for (i, (src_i, _, c_i, _)) in active_branches.iter().enumerate() {
        let Some(ci) = c_i else {
            continue;
        };
        for (src_j, _, c_j, _) in &active_branches[i + 1..] {
            let Some(cj) = c_j else {
                continue;
            };
            if !ci.eq_ignoring_guards(cj)
                && !is_ancestor_or_same(src_i, src_j, ancestors)
                && !is_ancestor_or_same(src_j, src_i, ancestors)
            {
                return Some((ci.clone(), cj.clone()));
            }
        }
    }
    None
}

/// Check whether `max_ancs` (the immutable causal ancestors in `history`) contains any pair of
/// incomparable conflicting branches (`R11-S2-03`, `R12-S2-02b`).
fn find_max_ancs_conflict(
    max_ancs: &[usize],
    history: &[HistoryEntry],
    clauses: &[FlatClause],
    ancestors: &AncestorMap,
) -> Option<(SpecHash, SpecHash)> {
    for (idx_a, &hi) in max_ancs.iter().enumerate() {
        let (ci, act_i, _, _) = history[hi];
        let src_i = &clauses[ci].source;
        for &hj in &max_ancs[idx_a + 1..] {
            let (cj, act_j, _, _) = history[hj];
            let src_j = &clauses[cj].source;
            if !is_ancestor_or_same(src_i, src_j, ancestors)
                && !is_ancestor_or_same(src_j, src_i, ancestors)
                && (branches_conflict(act_i, act_j)
                    || (act_i == BranchAction::Cooperative
                        && act_j == BranchAction::Cooperative
                        && (has_unshared_destructive(src_i, src_j, history, clauses, ancestors)
                            || has_unshared_destructive(
                                src_j, src_i, history, clauses, ancestors,
                            ))))
            {
                return Some((src_i.spec.clone(), src_j.spec.clone()));
            }
        }
    }
    None
}

/// Check whether `max_ancs` contains any pair of incomparable branches with mismatching contracts (`R12-S2-02a`).
fn find_max_ancs_contract_mismatch(
    max_ancs: &[usize],
    history: &[HistoryEntry],
    clauses: &[FlatClause],
    ancestors: &AncestorMap,
) -> Option<(ObjTerm, ObjTerm)> {
    for (idx_a, &hi) in max_ancs.iter().enumerate() {
        let (ci, _, ref ct_i, _) = history[hi];
        let Some((ti, _)) = ct_i else {
            continue;
        };
        let src_i = &clauses[ci].source;
        for &hj in &max_ancs[idx_a + 1..] {
            let (cj, _, ref ct_j, _) = history[hj];
            let Some((tj, _)) = ct_j else {
                continue;
            };
            let src_j = &clauses[cj].source;
            if !ti.eq_ignoring_guards(tj)
                && !is_ancestor_or_same(src_i, src_j, ancestors)
                && !is_ancestor_or_same(src_j, src_i, ancestors)
            {
                return Some((ti.clone(), tj.clone()));
            }
        }
    }
    None
}

/// Extract only `ReadDep::Impl` entries from `body` whose target slot path is explicitly
/// referenced by `contract` so contract-level `:unfold` authorizations survive across
/// `Introduce`/`Default`/`Replace` -> `Override(None)` without leaking body-only `:unfold`s (`R14-S2-05`).
fn extract_contract_deps(contract: &ObjTerm, body: &SlotBody) -> Vec<ReadDep> {
    let deps = body_deps(body);
    if deps.is_empty() {
        return Vec::new();
    }
    let mut ct_paths: BTreeSet<SlotPath> = BTreeSet::new();
    collect_obj_final_slots(contract, &mut ct_paths);
    if ct_paths.is_empty() {
        return Vec::new();
    }
    deps.iter()
        .filter(|d| matches!(d, ReadDep::Impl { path, .. } if ct_paths.contains(path)))
        .cloned()
        .collect()
}

fn resolve_single_slot_clauses(
    path: &SlotPath,
    clauses: &[FlatClause],
    ancestors: &AncestorMap,
) -> Result<(SlotOutcome, Digest), ObjError> {
    let mut ever_declared = false;
    let mut currently_removed = false;
    let mut strong_introducers: Vec<MappedSpec> = Vec::new();
    let mut contract: Option<ObjTerm> = None;
    let mut contract_source: Option<MappedSpec> = None;
    let mut contract_bundle_guards: Vec<BundleGuard> = Vec::new();
    // Owner-tagged surviving contracts/guards and contract deps so `Remove`/`Replace` only
    // supersede causal ancestors and NEVER wipe incomparable sibling firewalls (`R19-S2-02`)!
    let mut extra_guarded_contracts: Vec<(MappedSpec, ObjTerm, Vec<BundleGuard>)> = Vec::new();
    let mut contract_deps: Vec<(MappedSpec, ReadDep)> = Vec::new();
    let mut active_layers: Vec<PendingObjLayer> = Vec::new();
    let mut active_data_schema: Option<DataHeaderWithDeps> = None;
    let mut active_ctor_field: Option<TypedFieldsWithDeps> = None;
    let mut active_struct_schema: Option<(bool, ResourceMode)> = None;
    let mut active_struct_field: Option<(ObjTerm, Vec<ReadDep>)> = None;
    let mut is_default_only = false;
    let mut active_branches: Vec<ActiveBranch> = Vec::new();
    // `(cl_idx, action, causal_contract_with_guards, has_concrete_term_at_point)`
    let mut history: Vec<HistoryEntry> = Vec::with_capacity(clauses.len());
    let mut pending_conflict: Option<(SpecHash, SpecHash)> = None;
    // Unresolved ancestor conflicts/contract mismatches swallowed by a non-`Replace`/non-`Remove`
    // clause (`(owner, a, b)`): cleared ONLY when a descendant `Replace` or `Remove` supersedes `owner`
    // (`R10-S5-03`, `R11-S2-03`, `R12-S2-02`).
    let mut latched_conflicts: Vec<(MappedSpec, SpecHash, SpecHash)> = Vec::new();
    let mut latched_contract_mismatches: Vec<(MappedSpec, ObjTerm, ObjTerm)> = Vec::new();
    let mut pending_ambiguous: Option<(SpecHash, SpecHash)> = None;
    let mut pending_contract_mismatch: Option<(ObjTerm, ObjTerm)> = None;
    let mut contract_replaced = false;

    let backfill_untyped_layers =
        |layers: &mut [PendingObjLayer], new_c: &ObjTerm, c_bguards: &[BundleGuard]| {
            for l in layers.iter_mut() {
                l.contract = new_c.clone();
                l.contract_bundle_guards = c_bguards.to_vec();
            }
        };

    let clear_concrete = |layers: &mut Vec<PendingObjLayer>,
                          ds: &mut Option<DataHeaderWithDeps>,
                          cf: &mut Option<TypedFieldsWithDeps>,
                          ss: &mut Option<(bool, ResourceMode)>,
                          sf: &mut Option<(ObjTerm, Vec<ReadDep>)>| {
        layers.clear();
        *ds = None;
        *cf = None;
        *ss = None;
        *sf = None;
    };

    for (cl_idx, cl) in clauses.iter().enumerate() {
        let max_ancs = maximal_causal_ancestors(&history, clauses, cl, ancestors);
        let anc_contract =
            |max_ancs: &[usize], history: &[HistoryEntry]| -> Option<CausalContract> {
                max_ancs.iter().find_map(|&hi| history[hi].2.clone())
            };
        let anc_has_concrete = max_ancs.iter().any(|&hi| history[hi].3);
        let check_anc_contract = |new_c: &ObjTerm,
                                  max_ancs: &[usize],
                                  history: &[HistoryEntry]|
         -> Result<(), ObjError> {
            for &hi in max_ancs {
                if let Some((anc_c, _)) = &history[hi].2
                    && !anc_c.eq_ignoring_guards(new_c)
                {
                    return Err(ObjError::OverrideContractMismatch {
                        path: path.clone(),
                        expected: Box::new(anc_c.clone()),
                        found: Box::new(new_c.clone()),
                    });
                }
            }
            Ok(())
        };

        match &cl.kind {
            FlatClauseKind::Abstract { contract: c, deps } => {
                // Direct causal-ancestor contract mismatch is ALWAYS an immediate error regardless
                // of incomparable siblings (`R7-S2-07b`).
                check_anc_contract(c, &max_ancs, &history)?;
                if let Some((a, b)) =
                    find_max_ancs_conflict(&max_ancs, &history, clauses, ancestors)
                {
                    latched_conflicts.push((cl.source.clone(), a, b));
                }
                if let Some((a, b)) =
                    find_max_ancs_contract_mismatch(&max_ancs, &history, clauses, ancestors)
                {
                    latched_contract_mismatches.push((cl.source.clone(), a, b));
                }
                ever_declared = true;
                // Non-writing `Abstract` MUST NOT prune ancestor `Exclusive`, `Cooperative`, OR
                // `Removed` branches, otherwise `Remove` + `Abstract` hides `DiamondConflict`
                // against sibling `Override`/`Abstract` in one C3 order (`R6-S2-02`, `R8-S2-06`)!
                active_branches.retain(|(prev, act, _, pord)| {
                    if *act == BranchAction::Abstract {
                        !supersedes_branch(prev, *act, *pord, cl, ancestors)
                    } else {
                        true
                    }
                });
                let has_incomparable = active_branches.iter().any(|(prev, act, _, pord)| {
                    !supersedes_branch(prev, *act, *pord, cl, ancestors)
                });
                // Check for incomparable `Removed` sibling symmetrically regardless of `currently_removed` (`R8-S2-06`, `R10-S2-06b`)!
                let has_incomp_removed_conflict =
                    active_branches.iter().find(|(prev, act, _, pord)| {
                        !supersedes_branch(prev, *act, *pord, cl, ancestors)
                            && branches_conflict(*act, BranchAction::Abstract)
                    });
                if let Some((prev, _, _, _)) = has_incomp_removed_conflict {
                    pending_conflict = Some((prev.spec.clone(), cl.source.spec.clone()));
                }
                if currently_removed {
                    if has_incomp_removed_conflict.is_none() {
                        currently_removed = false;
                        contract = Some(c.clone());
                        contract_source = Some(cl.source.clone());
                        contract_bundle_guards = cl.bundle_guards.clone();
                    } else {
                        // Preserve incomparable guarded/unguarded contracts and deps even while
                        // an incomparable `Remove` is active (`R20-HB-01`); a later `Replace`
                        // superseding `Remove` will clear the conflict without losing this branch!
                        extra_guarded_contracts.push((
                            cl.source.clone(),
                            c.clone(),
                            cl.bundle_guards.clone(),
                        ));
                    }
                    for d in deps {
                        contract_deps.push((cl.source.clone(), d.clone()));
                    }
                    active_branches.push((
                        cl.source.clone(),
                        BranchAction::Abstract,
                        Some(c.clone()),
                        cl.order,
                    ));
                } else if let Some(existing_c) = &contract {
                    if !existing_c.eq_ignoring_guards(c) && !has_incomparable {
                        return Err(ObjError::OverrideContractMismatch {
                            path: path.clone(),
                            expected: Box::new(existing_c.clone()),
                            found: Box::new(c.clone()),
                        });
                    }
                    // Unconditionally record `(owner, c, guards)` and `contract_deps` so a later
                    // guarded `Replace` superseding `contract_source` never drops an incomparable
                    // unguarded sibling contract (`R20-HB-01`, `R20-HA-01`); `has_any_guard` strips
                    // unguarded entries at the end with zero Phase-5 lowering cost!
                    extra_guarded_contracts.push((
                        cl.source.clone(),
                        c.clone(),
                        cl.bundle_guards.clone(),
                    ));
                    for d in deps {
                        contract_deps.push((cl.source.clone(), d.clone()));
                    }
                    active_branches.push((
                        cl.source.clone(),
                        BranchAction::Abstract,
                        Some(c.clone()),
                        cl.order,
                    ));
                } else {
                    contract = Some(c.clone());
                    contract_source = Some(cl.source.clone());
                    contract_bundle_guards = cl.bundle_guards.clone();
                    for d in deps {
                        contract_deps.push((cl.source.clone(), d.clone()));
                    }
                    backfill_untyped_layers(&mut active_layers, c, &contract_bundle_guards);
                    active_branches.push((
                        cl.source.clone(),
                        BranchAction::Abstract,
                        Some(c.clone()),
                        cl.order,
                    ));
                }
                pending_contract_mismatch =
                    find_active_contract_mismatch(&active_branches, ancestors);
                history.push((
                    cl_idx,
                    BranchAction::Abstract,
                    Some((c.clone(), cl.bundle_guards.clone())),
                    anc_has_concrete,
                ));
            }
            FlatClauseKind::Default { contract: c, body } => {
                if let Some(ct) = c {
                    check_anc_contract(ct, &max_ancs, &history)?;
                }
                if let Some((a, b)) =
                    find_max_ancs_conflict(&max_ancs, &history, clauses, ancestors)
                {
                    latched_conflicts.push((cl.source.clone(), a, b));
                }
                if let Some((a, b)) =
                    find_max_ancs_contract_mismatch(&max_ancs, &history, clauses, ancestors)
                {
                    latched_contract_mismatches.push((cl.source.clone(), a, b));
                }
                ever_declared = true;
                // Prune ONLY superseded `Abstract` branches whose contract is not strictly stronger
                // than `c` (`Default(None)` MUST NOT erase ancestor `Default(Some(C))` constraint,
                // and NEVER prune `Exclusive`/`Cooperative`/`Removed` branches, `R6-S2-02`, `R8-S2-06`)!
                active_branches.retain(|(prev, act, prev_c, pord)| {
                    if *act == BranchAction::Abstract && (c.is_some() || prev_c.is_none()) {
                        !supersedes_branch(prev, *act, *pord, cl, ancestors)
                    } else {
                        true
                    }
                });
                let has_incomparable = active_branches.iter().any(|(prev, act, _, pord)| {
                    !supersedes_branch(prev, *act, *pord, cl, ancestors)
                });
                let causal_c: Option<CausalContract> = c
                    .as_ref()
                    .map(|ct| (ct.clone(), cl.bundle_guards.clone()))
                    .or_else(|| anc_contract(&max_ancs, &history));
                let has_concrete_here = matches!(body, SlotBody::Term { .. }) || anc_has_concrete;
                let has_incomp_conflict = active_branches.iter().find(|(prev, act, _, pord)| {
                    !supersedes_branch(prev, *act, *pord, cl, ancestors)
                        && branches_conflict(*act, BranchAction::Abstract)
                });
                if let Some((prev, _, _, _)) = has_incomp_conflict {
                    pending_conflict = Some((prev.spec.clone(), cl.source.spec.clone()));
                }
                let causal_removed = c.is_none()
                    && !max_ancs.is_empty()
                    && max_ancs
                        .iter()
                        .all(|&hi| history[hi].1 == BranchAction::Removed);
                if currently_removed {
                    if has_incomp_conflict.is_some() {
                        if let Some(ct) = c {
                            extra_guarded_contracts.push((
                                cl.source.clone(),
                                ct.clone(),
                                cl.bundle_guards.clone(),
                            ));
                            for d in extract_contract_deps(ct, body) {
                                contract_deps.push((cl.source.clone(), d));
                            }
                        }
                        active_branches.push((
                            cl.source.clone(),
                            BranchAction::Abstract,
                            c.clone(),
                            cl.order,
                        ));
                        pending_contract_mismatch =
                            find_active_contract_mismatch(&active_branches, ancestors);
                        if causal_removed {
                            history.push((cl_idx, BranchAction::Removed, None, false));
                        } else {
                            history.push((
                                cl_idx,
                                BranchAction::Abstract,
                                causal_c,
                                has_concrete_here,
                            ));
                        }
                        continue;
                    }
                    if let Some(ct) = c {
                        currently_removed = false;
                        contract = Some(ct.clone());
                        contract_source = Some(cl.source.clone());
                        contract_bundle_guards = cl.bundle_guards.clone();
                        for d in extract_contract_deps(ct, body) {
                            contract_deps.push((cl.source.clone(), d));
                        }
                        active_branches.push((
                            cl.source.clone(),
                            BranchAction::Abstract,
                            Some(ct.clone()),
                            cl.order,
                        ));
                        pending_contract_mismatch =
                            find_active_contract_mismatch(&active_branches, ancestors);
                        clear_concrete(
                            &mut active_layers,
                            &mut active_data_schema,
                            &mut active_ctor_field,
                            &mut active_struct_schema,
                            &mut active_struct_field,
                        );
                        apply_body(
                            body,
                            cl.source.spec.clone(),
                            ct.clone(),
                            false,
                            &cl.bundle_guards,
                            &contract_bundle_guards,
                            &mut active_layers,
                            &mut active_data_schema,
                            &mut active_ctor_field,
                            &mut active_struct_schema,
                            &mut active_struct_field,
                        );
                        is_default_only = true;
                        history.push((cl_idx, BranchAction::Abstract, causal_c, has_concrete_here));
                    } else {
                        // Still record `Default(None)` as an active `Abstract` branch while keeping
                        // `currently_removed = true` so a later incomparable `Remove` symmetrically
                        // detects `DiamondConflict` (`R9-S2-05b`), while recording `Removed` in causal
                        // `history` when all causal ancestors removed the slot (`R10-S2-06a`)!
                        active_branches.push((
                            cl.source.clone(),
                            BranchAction::Abstract,
                            None,
                            cl.order,
                        ));
                        if causal_removed {
                            history.push((cl_idx, BranchAction::Removed, None, false));
                        } else {
                            history.push((
                                cl_idx,
                                BranchAction::Abstract,
                                causal_c,
                                has_concrete_here,
                            ));
                        }
                    }
                    continue;
                }
                if let Some(ct) = c {
                    let cdeps = extract_contract_deps(ct, body);
                    if let Some(existing_c) = &contract {
                        if !existing_c.eq_ignoring_guards(ct) && !has_incomparable {
                            return Err(ObjError::OverrideContractMismatch {
                                path: path.clone(),
                                expected: Box::new(existing_c.clone()),
                                found: Box::new(ct.clone()),
                            });
                        }
                        extra_guarded_contracts.push((
                            cl.source.clone(),
                            ct.clone(),
                            cl.bundle_guards.clone(),
                        ));
                        for d in cdeps {
                            contract_deps.push((cl.source.clone(), d));
                        }
                    } else {
                        contract = Some(ct.clone());
                        contract_source = Some(cl.source.clone());
                        contract_bundle_guards = cl.bundle_guards.clone();
                        for d in cdeps {
                            contract_deps.push((cl.source.clone(), d));
                        }
                        backfill_untyped_layers(&mut active_layers, ct, &contract_bundle_guards);
                    }
                }
                // Record ONLY `c.clone()` (never ambient `contract`) so `Default(None)` does NOT
                // capture an unrelated sibling's contract across C3 orders (`R7-S2-07a`)!
                active_branches.push((
                    cl.source.clone(),
                    BranchAction::Abstract,
                    c.clone(),
                    cl.order,
                ));
                pending_contract_mismatch =
                    find_active_contract_mismatch(&active_branches, ancestors);
                let has_strong = !is_default_only
                    && (!active_layers.is_empty()
                        || active_data_schema.is_some()
                        || active_ctor_field.is_some()
                        || active_struct_schema.is_some()
                        || active_struct_field.is_some());
                if !has_strong {
                    clear_concrete(
                        &mut active_layers,
                        &mut active_data_schema,
                        &mut active_ctor_field,
                        &mut active_struct_schema,
                        &mut active_struct_field,
                    );
                    let (layer_ct, layer_ct_guards) = causal_c
                        .clone()
                        .or_else(|| {
                            contract
                                .as_ref()
                                .map(|ct| (ct.clone(), contract_bundle_guards.clone()))
                        })
                        .unwrap_or_else(|| (ObjTerm::type_u(0), Vec::new()));
                    apply_body(
                        body,
                        cl.source.spec.clone(),
                        layer_ct,
                        false,
                        &cl.bundle_guards,
                        &layer_ct_guards,
                        &mut active_layers,
                        &mut active_data_schema,
                        &mut active_ctor_field,
                        &mut active_struct_schema,
                        &mut active_struct_field,
                    );
                    is_default_only = true;
                }
                if causal_removed {
                    history.push((cl_idx, BranchAction::Removed, None, false));
                } else {
                    history.push((cl_idx, BranchAction::Abstract, causal_c, has_concrete_here));
                }
            }
            FlatClauseKind::Introduce { contract: c, body } => {
                // If ANY maximal causal ancestor of `Introduce` is already a strong concrete branch
                // (`Exclusive` or `Cooperative`), re-introducing over it is unconditionally
                // `AmbiguousIntroduction` regardless of sibling `Remove` + join `Replace` (`R8-S2-06`)!
                if let Some(&hi) = max_ancs.iter().find(|&&hi| {
                    matches!(
                        history[hi].1,
                        BranchAction::Exclusive | BranchAction::Cooperative
                    )
                }) {
                    return Err(ObjError::AmbiguousIntroduction {
                        path: path.clone(),
                        first: clauses[history[hi].0].source.spec.clone(),
                        second: cl.source.spec.clone(),
                    });
                }
                check_anc_contract(c, &max_ancs, &history)?;
                // Record whether any concrete (`Exclusive`/`Cooperative`) branch was active BEFORE
                // pruning ancestors so `Introduce` cannot silently resolve a `Remove`-vs-`Override`
                // diamond (`R3-S2-11`), while still allowing `Remove` + re-`Introduce` against an
                // incomparable `Abstract` branch (`R6-S2-02`)!
                let had_concrete_branch = active_branches.iter().any(|(_, act, _, _)| {
                    matches!(act, BranchAction::Exclusive | BranchAction::Cooperative)
                });
                // Prune causally superseded ancestor/same-spec (and pre-mount same-spec `Removed`) branches,
                // latching any unresolved conflict AMONG the pruned causal ancestors (since `Introduce`
                // cannot resolve a diamond conflict; only `Replace`/`Remove` can, `R3-S2-11`, `R11-S2-03`).
                let (pruned, kept): (Vec<_>, Vec<_>) =
                    active_branches.drain(..).partition(|(prev, act, _, pord)| {
                        supersedes_branch(prev, *act, *pord, cl, ancestors)
                    });
                active_branches = kept;
                if let Some((a, b)) = find_active_conflict(&pruned, &history, clauses, ancestors)
                    .or_else(|| find_max_ancs_conflict(&max_ancs, &history, clauses, ancestors))
                {
                    latched_conflicts.push((cl.source.clone(), a, b));
                }
                if let Some((a, b)) =
                    find_active_contract_mismatch(&pruned, ancestors).or_else(|| {
                        find_max_ancs_contract_mismatch(&max_ancs, &history, clauses, ancestors)
                    })
                {
                    latched_contract_mismatches.push((cl.source.clone(), a, b));
                }
                if !strong_introducers.is_empty() {
                    // Direct ancestor/same-spec duplicate Introduce is always an immediate error;
                    // incomparable sibling diamond Introduce is deferred so a join `Replace`/`Remove`
                    // can resolve it cleanly (AUD-042c, `R14-S2-07`: check symmetrically even when
                    // `currently_removed` was set by an earlier `Remove` on this branch!).
                    if strong_introducers
                        .iter()
                        .any(|si| is_ancestor_or_same(si, &cl.source, ancestors))
                    {
                        return Err(ObjError::AmbiguousIntroduction {
                            path: path.clone(),
                            first: strong_introducers[0].spec.clone(),
                            second: cl.source.spec.clone(),
                        });
                    }
                    if pending_ambiguous.is_none() {
                        pending_ambiguous =
                            Some((strong_introducers[0].spec.clone(), cl.source.spec.clone()));
                    }
                }
                if !currently_removed
                    && let Some(existing_c) = &contract
                    && !existing_c.eq_ignoring_guards(c)
                    && active_branches.is_empty()
                {
                    // `Introduce` must never silently change an active `Abstract`/`Default` contract (R2-S2-11b)!
                    return Err(ObjError::OverrideContractMismatch {
                        path: path.clone(),
                        expected: Box::new(existing_c.clone()),
                        found: Box::new(c.clone()),
                    });
                }
                let intro_cdeps = extract_contract_deps(c, body);
                if !currently_removed
                    && let (Some(csrc), Some(ec)) = (contract_source.take(), contract.as_ref())
                {
                    extra_guarded_contracts.push((
                        csrc,
                        ec.clone(),
                        contract_bundle_guards.clone(),
                    ));
                }
                if currently_removed {
                    if let Some((prev, _, _, _)) = active_branches
                        .iter()
                        .find(|(_, act, _, _)| branches_conflict(*act, BranchAction::Exclusive))
                    {
                        pending_conflict = Some((prev.spec.clone(), cl.source.spec.clone()));
                    } else if !had_concrete_branch {
                        pending_conflict = None;
                    }
                    strong_introducers.retain(|si| !is_ancestor_or_same(si, &cl.source, ancestors));
                    for d in intro_cdeps {
                        contract_deps.push((cl.source.clone(), d));
                    }
                    currently_removed = false;
                } else {
                    if let Some((prev, _, _, _)) = active_branches
                        .iter()
                        .find(|(_, act, _, _)| branches_conflict(*act, BranchAction::Exclusive))
                        && pending_ambiguous.is_none()
                    {
                        pending_conflict = Some((prev.spec.clone(), cl.source.spec.clone()));
                    }
                    for d in intro_cdeps {
                        contract_deps.push((cl.source.clone(), d));
                    }
                }
                strong_introducers.push(cl.source.clone());
                ever_declared = true;
                contract = Some(c.clone());
                contract_source = Some(cl.source.clone());
                contract_bundle_guards = cl.bundle_guards.clone();
                is_default_only = false;
                active_branches.push((
                    cl.source.clone(),
                    BranchAction::Exclusive,
                    Some(c.clone()),
                    cl.order,
                ));
                if pending_ambiguous.is_none() && !had_concrete_branch {
                    pending_conflict =
                        find_active_conflict(&active_branches, &history, clauses, ancestors);
                }
                pending_contract_mismatch =
                    find_active_contract_mismatch(&active_branches, ancestors);
                clear_concrete(
                    &mut active_layers,
                    &mut active_data_schema,
                    &mut active_ctor_field,
                    &mut active_struct_schema,
                    &mut active_struct_field,
                );
                apply_body(
                    body,
                    cl.source.spec.clone(),
                    c.clone(),
                    false,
                    &cl.bundle_guards,
                    &contract_bundle_guards,
                    &mut active_layers,
                    &mut active_data_schema,
                    &mut active_ctor_field,
                    &mut active_struct_schema,
                    &mut active_struct_field,
                );
                history.push((
                    cl_idx,
                    BranchAction::Exclusive,
                    Some((c.clone(), cl.bundle_guards.clone())),
                    matches!(body, SlotBody::Term { .. }),
                ));
            }
            FlatClauseKind::Override {
                contract: c,
                body,
                uses_prior,
            } => {
                if !ever_declared {
                    return Err(ObjError::OverrideUndefined(path.clone()));
                }
                // If EVERY maximal causal ancestor of this `Override` already removed the slot,
                // overriding it is unconditionally `OverrideUndefined` regardless of siblings (`R7-S2-07c`)!
                if !max_ancs.is_empty()
                    && max_ancs
                        .iter()
                        .all(|&hi| history[hi].1 == BranchAction::Removed)
                {
                    return Err(ObjError::OverrideUndefined(path.clone()));
                }
                // If `uses_prior` on a `Term` body has causal ancestors that ALL lack a concrete
                // term layer (e.g. `Abstract`-only ancestor), fail unconditionally with `PriorUndefined`
                // BEFORE `currently_removed` short-circuit so sibling `Remove` + `Replace` cannot mask it (`R8-S2-06`)!
                if matches!(body, SlotBody::Term { .. })
                    && *uses_prior
                    && !max_ancs.is_empty()
                    && !anc_has_concrete
                {
                    return Err(ObjError::PriorUndefined(path.clone()));
                }
                if let Some(new_c) = c {
                    check_anc_contract(new_c, &max_ancs, &history)?;
                }
                // Prune ancestor/same-spec branches (fixes same-spec sequential override bug!),
                // latching any unresolved conflict AMONG the pruned causal ancestors (since `Override`
                // cannot resolve a diamond conflict; only `Replace`/`Remove` can, `R10-S5-03`, `R11-S2-03`).
                let (pruned, kept): (Vec<_>, Vec<_>) =
                    active_branches.drain(..).partition(|(prev, act, _, pord)| {
                        supersedes_branch(prev, *act, *pord, cl, ancestors)
                    });
                active_branches = kept;
                if let Some((a, b)) = find_active_conflict(&pruned, &history, clauses, ancestors)
                    .or_else(|| find_max_ancs_conflict(&max_ancs, &history, clauses, ancestors))
                {
                    latched_conflicts.push((cl.source.clone(), a, b));
                }
                if let Some((a, b)) =
                    find_active_contract_mismatch(&pruned, ancestors).or_else(|| {
                        find_max_ancs_contract_mismatch(&max_ancs, &history, clauses, ancestors)
                    })
                {
                    latched_contract_mismatches.push((cl.source.clone(), a, b));
                }

                let cur_action = if *uses_prior {
                    BranchAction::Cooperative
                } else {
                    BranchAction::Exclusive
                };
                let causal_c: Option<CausalContract> = c
                    .as_ref()
                    .map(|ct| (ct.clone(), cl.bundle_guards.clone()))
                    .or_else(|| anc_contract(&max_ancs, &history));
                let causal_c_term = causal_c.as_ref().map(|(ct, _)| ct.clone());
                let has_concrete_here = matches!(body, SlotBody::Term { .. }) || anc_has_concrete;

                if currently_removed {
                    if let Some((prev, _, _, _)) = active_branches
                        .iter()
                        .find(|(_, act, _, _)| *act == BranchAction::Removed)
                    {
                        pending_conflict = Some((prev.spec.clone(), cl.source.spec.clone()));
                        active_branches.push((
                            cl.source.clone(),
                            cur_action,
                            causal_c_term,
                            cl.order,
                        ));
                        pending_contract_mismatch =
                            find_active_contract_mismatch(&active_branches, ancestors);
                        history.push((cl_idx, cur_action, causal_c, has_concrete_here));
                        continue;
                    }
                    return Err(ObjError::OverrideUndefined(path.clone()));
                }

                if let Some(new_c) = c {
                    if let Some(existing_c) = &contract {
                        if !existing_c.eq_ignoring_guards(new_c) && active_branches.is_empty() {
                            return Err(ObjError::OverrideContractMismatch {
                                path: path.clone(),
                                expected: Box::new(existing_c.clone()),
                                found: Box::new(new_c.clone()),
                            });
                        }
                        if let Some(csrc) = contract_source.take() {
                            extra_guarded_contracts.push((
                                csrc,
                                existing_c.clone(),
                                contract_bundle_guards.clone(),
                            ));
                        }
                    }
                    if contract.is_none() {
                        backfill_untyped_layers(&mut active_layers, new_c, &cl.bundle_guards);
                    }
                    for d in extract_contract_deps(new_c, body) {
                        contract_deps.push((cl.source.clone(), d));
                    }
                    contract = Some(new_c.clone());
                    contract_source = Some(cl.source.clone());
                    contract_bundle_guards = cl.bundle_guards.clone();
                }

                // Re-evaluate live-frontier conflicts & contract mismatches symmetrically after
                // pruning superseded ancestors (`R11-S2-03`, `R12-S2-02`)!
                active_branches.push((cl.source.clone(), cur_action, causal_c_term, cl.order));
                pending_conflict =
                    find_active_conflict(&active_branches, &history, clauses, ancestors);
                pending_contract_mismatch =
                    find_active_contract_mismatch(&active_branches, ancestors);
                if strong_introducers.is_empty() {
                    strong_introducers.push(cl.source.clone());
                }
                is_default_only = false;

                if let SlotBody::Term { .. } = body
                    && *uses_prior
                    && active_layers.is_empty()
                {
                    // Only fail unconditionally with `PriorUndefined` when this `Override` has NO
                    // concrete causal ancestor; if an incomparable sibling wiped `active_layers`,
                    // defer as a symmetric `DiamondConflict` so a join `Replace` resolves both C3
                    // orders identically (`R9-S2-05a`)!
                    if !anc_has_concrete {
                        return Err(ObjError::PriorUndefined(path.clone()));
                    }
                    if pending_conflict.is_none() {
                        let other = active_branches
                            .iter()
                            .find(|(ms, _, _, _)| *ms != cl.source)
                            .map(|(ms, _, _, _)| ms.spec.clone())
                            .unwrap_or_else(|| cl.source.spec.clone());
                        pending_conflict = Some((other, cl.source.spec.clone()));
                    }
                    history.push((cl_idx, cur_action, causal_c, has_concrete_here));
                    continue;
                }
                let (layer_ct, layer_ct_guards) = causal_c
                    .clone()
                    .or_else(|| {
                        contract
                            .as_ref()
                            .map(|ct| (ct.clone(), contract_bundle_guards.clone()))
                    })
                    .unwrap_or_else(|| (ObjTerm::type_u(0), Vec::new()));
                if !*uses_prior {
                    clear_concrete(
                        &mut active_layers,
                        &mut active_data_schema,
                        &mut active_ctor_field,
                        &mut active_struct_schema,
                        &mut active_struct_field,
                    );
                }
                apply_body(
                    body,
                    cl.source.spec.clone(),
                    layer_ct,
                    *uses_prior,
                    &cl.bundle_guards,
                    &layer_ct_guards,
                    &mut active_layers,
                    &mut active_data_schema,
                    &mut active_ctor_field,
                    &mut active_struct_schema,
                    &mut active_struct_field,
                );
                history.push((cl_idx, cur_action, causal_c, has_concrete_here));
            }
            FlatClauseKind::Replace { contract: c, body } => {
                if !ever_declared {
                    return Err(ObjError::OverrideUndefined(path.clone()));
                }
                active_branches.retain(|(prev, act, _, pord)| {
                    !supersedes_branch(prev, *act, *pord, cl, ancestors)
                });
                latched_conflicts
                    .retain(|(owner, _, _)| !is_ancestor_or_same(owner, &cl.source, ancestors));
                latched_contract_mismatches
                    .retain(|(owner, _, _)| !is_ancestor_or_same(owner, &cl.source, ancestors));
                strong_introducers.retain(|si| !is_ancestor_or_same(si, &cl.source, ancestors));

                if let Some((prev, _, _, _)) = active_branches
                    .iter()
                    .find(|(_, act, _, _)| branches_conflict(*act, BranchAction::Exclusive))
                {
                    pending_conflict = Some((prev.spec.clone(), cl.source.spec.clone()));
                } else if !strong_introducers.is_empty() {
                    if pending_ambiguous.is_none() {
                        pending_ambiguous =
                            Some((strong_introducers[0].spec.clone(), cl.source.spec.clone()));
                    }
                } else {
                    pending_conflict = None;
                    pending_ambiguous = None;
                }

                active_branches.push((
                    cl.source.clone(),
                    BranchAction::Exclusive,
                    Some(c.clone()),
                    cl.order,
                ));
                if pending_ambiguous.is_none() {
                    pending_conflict =
                        find_active_conflict(&active_branches, &history, clauses, ancestors);
                }
                pending_contract_mismatch =
                    find_active_contract_mismatch(&active_branches, ancestors);
                strong_introducers.push(cl.source.clone());
                currently_removed = false;
                is_default_only = false;
                if !contract.as_ref().is_some_and(|ec| ec.eq_ignoring_guards(c)) {
                    contract_replaced = true;
                }
                if let (Some(csrc), Some(ec)) = (contract_source.take(), contract.take())
                    && !is_ancestor_or_same(&csrc, &cl.source, ancestors)
                {
                    extra_guarded_contracts.push((
                        csrc,
                        ec,
                        std::mem::take(&mut contract_bundle_guards),
                    ));
                }
                extra_guarded_contracts
                    .retain(|(owner, _, _)| !is_ancestor_or_same(owner, &cl.source, ancestors));
                contract_deps
                    .retain(|(owner, _)| !is_ancestor_or_same(owner, &cl.source, ancestors));
                contract = Some(c.clone());
                contract_source = Some(cl.source.clone());
                contract_bundle_guards = cl.bundle_guards.clone();
                for d in extract_contract_deps(c, body) {
                    contract_deps.push((cl.source.clone(), d));
                }
                clear_concrete(
                    &mut active_layers,
                    &mut active_data_schema,
                    &mut active_ctor_field,
                    &mut active_struct_schema,
                    &mut active_struct_field,
                );
                apply_body(
                    body,
                    cl.source.spec.clone(),
                    c.clone(),
                    false,
                    &cl.bundle_guards,
                    &contract_bundle_guards,
                    &mut active_layers,
                    &mut active_data_schema,
                    &mut active_ctor_field,
                    &mut active_struct_schema,
                    &mut active_struct_field,
                );
                history.push((
                    cl_idx,
                    BranchAction::Exclusive,
                    Some((c.clone(), cl.bundle_guards.clone())),
                    matches!(body, SlotBody::Term { .. }),
                ));
            }
            FlatClauseKind::Remove => {
                if !ever_declared {
                    return Err(ObjError::RemoveUndefined(path.clone()));
                }
                if !max_ancs.is_empty()
                    && max_ancs
                        .iter()
                        .all(|&hi| history[hi].1 == BranchAction::Removed)
                {
                    return Err(ObjError::RemoveUndefined(path.clone()));
                }
                active_branches.retain(|(prev, act, _, pord)| {
                    !supersedes_branch(prev, *act, *pord, cl, ancestors)
                });
                latched_conflicts
                    .retain(|(owner, _, _)| !is_ancestor_or_same(owner, &cl.source, ancestors));
                latched_contract_mismatches
                    .retain(|(owner, _, _)| !is_ancestor_or_same(owner, &cl.source, ancestors));
                strong_introducers.retain(|si| !is_ancestor_or_same(si, &cl.source, ancestors));

                if currently_removed && pending_conflict.is_none() && active_branches.is_empty() {
                    return Err(ObjError::RemoveUndefined(path.clone()));
                }

                if !active_branches
                    .iter()
                    .any(|(_, act, _, _)| branches_conflict(*act, BranchAction::Removed))
                {
                    pending_ambiguous = None;
                }

                active_branches.push((cl.source.clone(), BranchAction::Removed, None, cl.order));
                pending_conflict =
                    find_active_conflict(&active_branches, &history, clauses, ancestors);
                pending_contract_mismatch =
                    find_active_contract_mismatch(&active_branches, ancestors);
                currently_removed = true;
                if let (Some(csrc), Some(ec)) = (contract_source.take(), contract.take())
                    && !is_ancestor_or_same(&csrc, &cl.source, ancestors)
                {
                    extra_guarded_contracts.push((
                        csrc,
                        ec,
                        std::mem::take(&mut contract_bundle_guards),
                    ));
                } else {
                    contract_bundle_guards.clear();
                }
                extra_guarded_contracts
                    .retain(|(owner, _, _)| !is_ancestor_or_same(owner, &cl.source, ancestors));
                contract_deps
                    .retain(|(owner, _)| !is_ancestor_or_same(owner, &cl.source, ancestors));
                is_default_only = false;
                clear_concrete(
                    &mut active_layers,
                    &mut active_data_schema,
                    &mut active_ctor_field,
                    &mut active_struct_schema,
                    &mut active_struct_field,
                );
                history.push((cl_idx, BranchAction::Removed, None, false));
            }
        }
    }

    if let Some((first, second)) = pending_ambiguous {
        return Err(ObjError::AmbiguousIntroduction {
            path: path.clone(),
            first,
            second,
        });
    }

    if let Some((_, first, second)) = latched_conflicts.into_iter().next() {
        return Err(ObjError::DiamondConflict {
            path: path.clone(),
            first,
            second,
        });
    }

    if let Some((first, second)) = pending_conflict {
        return Err(ObjError::DiamondConflict {
            path: path.clone(),
            first,
            second,
        });
    }

    if let Some((_, expected, found)) = latched_contract_mismatches.into_iter().next() {
        return Err(ObjError::OverrideContractMismatch {
            path: path.clone(),
            expected: Box::new(expected),
            found: Box::new(found),
        });
    }

    if let Some((expected, found)) = pending_contract_mismatch {
        return Err(ObjError::OverrideContractMismatch {
            path: path.clone(),
            expected: Box::new(expected),
            found: Box::new(found),
        });
    }

    let mut ph = CanonicalHasher::new(b"glam:slot-provenance:v3");
    ph.write_bool(!currently_removed && is_default_only)
        .write_bool(currently_removed)
        .write_bool(contract.is_some())
        .write_bool(contract_replaced)
        .write_usize(active_layers.len())
        .write_usize(clauses.len());
    // Hash active orphan/schema payloads (field usages, types, and deps) into `slot_provenance`
    // so editing an orphan `:ctor` or `:field` always changes its provenance digest (`R12-S5-01`).
    if let Some((fields, ret_indices, fdeps)) = &active_ctor_field {
        ph.write_u8(1).write_usize(fields.len());
        for (u, fty) in fields {
            ph.write_u8(match u {
                Usage::Zero => 0,
                Usage::One => 1,
                Usage::Many => 2,
            });
            fty.encode(&mut ph);
        }
        if !ret_indices.is_empty() {
            ph.write_usize(ret_indices.len());
            for r in ret_indices {
                r.encode(&mut ph);
            }
        }
        ph.write_usize(fdeps.len());
        for d in fdeps {
            d.encode(&mut ph);
        }
    } else if let Some((fty, fdeps)) = &active_struct_field {
        ph.write_u8(2);
        fty.encode(&mut ph);
        ph.write_usize(fdeps.len());
        for d in fdeps {
            d.encode(&mut ph);
        }
    } else {
        ph.write_u8(0);
    }
    for cl in clauses {
        match &cl.kind {
            FlatClauseKind::Default { contract: ct, .. } => {
                ph.write_u8(1).write_bool(ct.is_some());
            }
            FlatClauseKind::Introduce { .. } => {
                ph.write_u8(2);
            }
            FlatClauseKind::Abstract { .. } => {
                ph.write_u8(3);
            }
            FlatClauseKind::Override {
                contract: ct,
                uses_prior,
                ..
            } => {
                ph.write_u8(4)
                    .write_bool(*uses_prior)
                    .write_bool(ct.is_some());
            }
            FlatClauseKind::Replace { .. } => {
                ph.write_u8(5);
            }
            FlatClauseKind::Remove => {
                ph.write_u8(6);
            }
        }
    }
    if clauses.len() <= 32 {
        for i in 1..clauses.len() {
            for j in 0..i {
                let same = clauses[j].source == clauses[i].source;
                let anc = is_ancestor_or_same(&clauses[j].source, &clauses[i].source, ancestors);
                ph.write_u8(u8::from(same) | (u8::from(anc) << 1));
            }
        }
    } else {
        for i in 1..clauses.len() {
            let same = clauses[i - 1].source == clauses[i].source;
            let anc = is_ancestor_or_same(&clauses[i - 1].source, &clauses[i].source, ancestors);
            ph.write_u8(u8::from(same) | (u8::from(anc) << 1));
        }
    }
    let prov = ph.finish();

    if currently_removed {
        return Ok((SlotOutcome::Removed, prov));
    }
    if let Some((params, indices, is_prop, is_opaque, mode, deps)) = active_data_schema {
        return Ok((
            SlotOutcome::DataSchema(params, indices, is_prop, is_opaque, mode, deps),
            prov,
        ));
    }
    if let Some((fields, ret_indices, deps)) = active_ctor_field {
        return Ok((SlotOutcome::CtorField(fields, ret_indices, deps), prov));
    }
    if let Some((is_opaque, mode)) = active_struct_schema {
        return Ok((SlotOutcome::StructSchema(is_opaque, mode), prov));
    }
    if let Some((fty, deps)) = active_struct_field {
        return Ok((SlotOutcome::StructField(fty, deps), prov));
    }
    let has_any_guard = !contract_bundle_guards.is_empty()
        || extra_guarded_contracts
            .iter()
            .any(|(_, _, g)| !g.is_empty());
    let extra_guarded_contracts: Vec<(ObjTerm, Vec<BundleGuard>)> = if has_any_guard {
        let mut deduped: Vec<(ObjTerm, Vec<BundleGuard>)> = Vec::new();
        let mut seen_unguarded: Vec<ObjTerm> = Vec::new();
        for (_, c, g) in extra_guarded_contracts {
            if g.is_empty() {
                if !seen_unguarded.contains(&c) {
                    seen_unguarded.push(c.clone());
                    deduped.push((c, g));
                }
            } else {
                deduped.push((c, g));
            }
        }
        deduped
    } else {
        Vec::new()
    };
    let mut flat_contract_deps: Vec<ReadDep> = Vec::new();
    for (_, d) in contract_deps {
        if !flat_contract_deps.contains(&d) {
            flat_contract_deps.push(d);
        }
    }
    if !active_layers.is_empty() {
        // Merge contract-level deps (e.g. `ReadDep::Impl` from `:unfold` in an `Abstract`,
        // `Default(Some)`, `Introduce`, `Override(Some)`, or `Replace` contract) into realized
        // layers so contract-less `Default(None)`/`Override(None)` never drops them (`R13-S2-08`, `R14-S2-05`).
        if !flat_contract_deps.is_empty() {
            for l in &mut active_layers {
                for d in &flat_contract_deps {
                    if !l.deps.contains(d) {
                        l.deps.push(d.clone());
                    }
                }
            }
        }
        let ct = contract.unwrap_or(ObjTerm::type_u(0));
        return Ok((
            SlotOutcome::Term(PendingObjTermSlot {
                contract: ct,
                layers: active_layers,
                contract_replaced,
                contract_bundle_guards,
                extra_guarded_contracts,
            }),
            prov,
        ));
    }
    let ct = contract.ok_or_else(|| ObjError::OverrideUndefined(path.clone()))?;
    Ok((
        SlotOutcome::Abstract(
            ct,
            flat_contract_deps,
            contract_bundle_guards,
            extra_guarded_contracts,
        ),
        prov,
    ))
}

#[allow(clippy::too_many_arguments)]
fn apply_body(
    body: &SlotBody,
    source_spec: SpecHash,
    layer_ct: ObjTerm,
    uses_prior: bool,
    bundle_guards: &[BundleGuard],
    contract_bundle_guards: &[BundleGuard],
    active_layers: &mut Vec<PendingObjLayer>,
    active_data_schema: &mut Option<DataHeaderWithDeps>,
    active_ctor_field: &mut Option<TypedFieldsWithDeps>,
    active_struct_schema: &mut Option<(bool, ResourceMode)>,
    active_struct_field: &mut Option<(ObjTerm, Vec<ReadDep>)>,
) {
    match body {
        SlotBody::Term { term, deps } => {
            let layer = PendingObjLayer {
                source_spec,
                contract: layer_ct,
                term: term.clone(),
                deps: deps.clone(),
                uses_prior,
                bundle_guards: bundle_guards.to_vec(),
                contract_bundle_guards: contract_bundle_guards.to_vec(),
            };
            if uses_prior {
                active_layers.push(layer);
            } else {
                *active_layers = vec![layer];
            }
        }
        SlotBody::DataSchema {
            params,
            indices,
            is_prop,
            is_opaque,
            mode,
            deps,
        } => {
            *active_data_schema = Some((
                params.clone(),
                indices.clone(),
                *is_prop,
                *is_opaque,
                *mode,
                deps.clone(),
            ));
        }
        SlotBody::CtorField {
            fields,
            ret_indices,
            deps,
        } => {
            *active_ctor_field = Some((fields.clone(), ret_indices.clone(), deps.clone()));
        }
        SlotBody::StructSchema { is_opaque, mode } => {
            *active_struct_schema = Some((*is_opaque, *mode));
        }
        SlotBody::StructField { field_ty, deps } => {
            *active_struct_field = Some((field_ty.clone(), deps.clone()));
        }
    }
}

// ============================================================================
// Phase 5: Lowering Named `:ctor`, `:match`, `:new`, `:with`, Opaque Access, & Traits
// ============================================================================

/// Maximum AST nodes materialized while lowering a single slot or non-nominal struct schema (`R6-S2-04`).
const MAX_LOWERED_NODES: usize = 250_000;
/// Maximum cumulative byte-weighted AST nodes materialized across an ENTIRE object during Phase 5
/// lowering, stopping multi-slot trait-bundle / `StrVal` / `BytesVal` amplification (`R12-S2-05`).
const MAX_OBJECT_LOWERED_NODES: usize = 500_000;

struct LowerCtx<'s, 'm> {
    caller: &'m SlotPath,
    impl_deps: &'m BTreeSet<SlotPath>,
    data_schemas: &'s BTreeMap<SlotPath, RawDataInfo>,
    struct_schemas: &'s BTreeMap<SlotPath, RawStructInfo>,
    struct_node_counts: &'s BTreeMap<SlotPath, usize>,
    traits: &'s BTreeMap<SlotPath, TraitInfo>,
    known_slots: &'s BTreeSet<SlotPath>,
    bundle_guards: &'m [BundleGuard],
    bundle_guard_index: OnceCell<HashMap<&'m str, &'m BundleGuard>>,
    bundle_deps: &'m mut Vec<SlotPath>,
    lowered_nodes: &'m mut usize,
    object_lowered_nodes: &'m mut usize,
}

impl<'m> LowerCtx<'_, 'm> {
    #[inline]
    fn find_bundle_guard(&self, gid: &str) -> Option<&'m BundleGuard> {
        let map = self.bundle_guard_index.get_or_init(|| {
            let mut m = HashMap::with_capacity(self.bundle_guards.len());
            for bg in self.bundle_guards {
                m.entry(bg.id_hex()).or_insert(bg);
            }
            m
        });
        map.get(gid).copied()
    }

    #[inline]
    fn charge(&mut self, n: usize) -> Result<(), ObjError> {
        *self.lowered_nodes = self.lowered_nodes.saturating_add(n);
        if *self.lowered_nodes > MAX_LOWERED_NODES {
            return Err(ObjError::ResourceLimitExceeded(format!(
                "lowering slot '{}' exceeded AST node limit ({MAX_LOWERED_NODES})",
                self.caller.to_dotted()
            )));
        }
        *self.object_lowered_nodes = self.object_lowered_nodes.saturating_add(n);
        if *self.object_lowered_nodes > MAX_OBJECT_LOWERED_NODES {
            return Err(ObjError::ResourceLimitExceeded(format!(
                "lowering object exceeded cumulative AST node limit ({MAX_OBJECT_LOWERED_NODES}) at slot '{}'",
                self.caller.to_dotted()
            )));
        }
        Ok(())
    }
}

/// Subjective opacity + Inverted Access Control:
/// Accessing internals of an `:opaque` `:data` or `:struct` at `target` is permitted ONLY
/// inside `(:extend <target> ...)` (`caller.starts_with(target)`) OR via explicit `(:unfold <target>)`
/// (`impl_deps.contains(target)`).
pub(crate) fn check_opaque_access(
    caller: &SlotPath,
    target: &SlotPath,
    is_opaque: bool,
    impl_deps: &BTreeSet<SlotPath>,
) -> Result<(), ObjError> {
    if is_opaque && !caller.starts_with(target) && !impl_deps.contains(target) {
        return Err(ObjError::OpaqueTypeViolation {
            slot: caller.clone(),
            opaque_type: target.clone(),
        });
    }
    Ok(())
}

fn schema_path(sr: &SchemaRef) -> &SlotPath {
    match sr {
        SchemaRef::Final { path, .. } | SchemaRef::RootAnchored(path) => path,
    }
}

fn resolved_schema_path<'a>(
    sr: &'a SchemaRef,
    kind: &str,
    caller: &SlotPath,
) -> Result<&'a SlotPath, ObjError> {
    match sr {
        SchemaRef::Final { depth: 0, path } => Ok(path),
        SchemaRef::Final { depth, path } => Err(ObjError::ExcessParentDepth {
            prefix: caller.clone(),
            depth: *depth,
            target: path.clone(),
        }),
        SchemaRef::RootAnchored(path) => Err(ObjError::InvalidTraitBundle {
            slot: caller.clone(),
            reason: format!(
                "unlowered root-anchored {kind} target '{}'",
                path.to_dotted()
            ),
        }),
    }
}

/// Collect ALL referenced `SlotPath`s (slots, schemas, traits, instances) in an `ObjTerm` (`O(1)` stack).
fn collect_obj_refs(term: &ObjTerm, out: &mut BTreeSet<SlotPath>) {
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        match cur {
            ObjTerm::Slot(
                SlotRef::Final { path, .. }
                | SlotRef::Prior { path, .. }
                | SlotRef::RootAnchored { path, .. },
            ) => {
                out.insert(path.clone());
            }
            ObjTerm::DataTy { data, .. }
            | ObjTerm::Ctor { data, .. }
            | ObjTerm::MatchData { data, .. } => {
                out.insert(schema_path(data).clone());
            }
            ObjTerm::NewStruct { schema, .. }
            | ObjTerm::WithStruct { schema, .. }
            | ObjTerm::FocusField { schema, .. } => {
                out.insert(schema_path(schema).clone());
            }
            ObjTerm::ZoomStruct { outer, sub, .. } => {
                out.insert(schema_path(outer).clone());
                out.insert(schema_path(sub).clone());
            }
            ObjTerm::SplitState {
                outer, left, right, ..
            } => {
                out.insert(schema_path(outer).clone());
                out.insert(schema_path(left).clone());
                out.insert(schema_path(right).clone());
            }
            ObjTerm::UsingPi { trait_ref, .. }
            | ObjTerm::UsingLam { trait_ref, .. }
            | ObjTerm::BundleVar { trait_ref, .. } => {
                out.insert(schema_path(trait_ref).clone());
            }
            ObjTerm::Bundle {
                trait_ref,
                inst_ref,
                ..
            } => {
                out.insert(schema_path(trait_ref).clone());
                out.insert(schema_path(inst_ref).clone());
            }
            _ => {}
        }
        let _ = cur.try_visit_children(&mut |_, c| -> Result<(), ()> {
            stack.push(c);
            Ok(())
        });
    }
}

/// Collect `final` (`depth == 0`) slot & schema paths in an `ObjTerm` (excluding `Prior` refs, `O(1)` stack).
pub(crate) fn collect_obj_final_slots(term: &ObjTerm, out: &mut BTreeSet<SlotPath>) {
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        match cur {
            ObjTerm::Slot(SlotRef::Final { depth: 0, path }) => {
                out.insert(path.clone());
            }
            ObjTerm::DataTy {
                data: SchemaRef::Final { depth: 0, path },
                ..
            }
            | ObjTerm::Ctor {
                data: SchemaRef::Final { depth: 0, path },
                ..
            }
            | ObjTerm::MatchData {
                data: SchemaRef::Final { depth: 0, path },
                ..
            }
            | ObjTerm::NewStruct {
                schema: SchemaRef::Final { depth: 0, path },
                ..
            }
            | ObjTerm::WithStruct {
                schema: SchemaRef::Final { depth: 0, path },
                ..
            }
            | ObjTerm::FocusField {
                schema: SchemaRef::Final { depth: 0, path },
                ..
            } => {
                out.insert(path.clone());
            }
            ObjTerm::ZoomStruct { outer, sub, .. } => {
                for s in [outer, sub] {
                    if let SchemaRef::Final { depth: 0, path } = s {
                        out.insert(path.clone());
                    }
                }
            }
            ObjTerm::SplitState {
                outer, left, right, ..
            } => {
                for s in [outer, left, right] {
                    if let SchemaRef::Final { depth: 0, path } = s {
                        out.insert(path.clone());
                    }
                }
            }
            _ => {}
        }
        let _ = cur.try_visit_children(&mut |_, c| -> Result<(), ()> {
            stack.push(c);
            Ok(())
        });
    }
}

fn is_obj_type_alias_contract(contract: &ObjTerm) -> bool {
    match contract {
        ObjTerm::Sort(_) => true,
        ObjTerm::Pi { body_ty, .. } | ObjTerm::UsingPi { body_ty, .. } => {
            is_obj_type_alias_contract(body_ty)
        }
        _ => false,
    }
}

fn count_obj_term_weight(term: &ObjTerm, limit: usize) -> Result<usize, ()> {
    let mut total = 0usize;
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        total = total.saturating_add(cur.node_weight());
        if total > limit {
            return Err(());
        }
        let _ = cur.try_visit_children(&mut |_, c| -> Result<(), ()> {
            stack.push(c);
            Ok(())
        });
    }
    Ok(total)
}

fn collect_trait_refs(term: &ObjTerm, out: &mut BTreeSet<SlotPath>) {
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        match cur {
            ObjTerm::UsingPi { trait_ref, .. }
            | ObjTerm::UsingLam { trait_ref, .. }
            | ObjTerm::Bundle { trait_ref, .. }
            | ObjTerm::BundleVar { trait_ref, .. } => {
                out.insert(schema_path(trait_ref).clone());
            }
            _ => {}
        }
        let _ = cur.try_visit_children(&mut |_, c| -> Result<(), ()> {
            stack.push(c);
            Ok(())
        });
    }
}

fn is_erased_trait_member(contract: &ObjTerm) -> bool {
    match contract {
        ObjTerm::Sort(_) | ObjTerm::Eq { .. } | ObjTerm::IsFlat(_) => true,
        ObjTerm::Pi { body_ty, .. } | ObjTerm::UsingPi { body_ty, .. } => {
            is_erased_trait_member(body_ty)
        }
        _ => false,
    }
}

/// Build a lightweight kernel `Env` (inductive schemas + nominal structs + transparent acyclic
/// type aliases + abstract contracts) so `glam_kernel::type_resource_mode` is the single source
/// of truth for `TraitMember.usage` and `SlotLayer.prior_mult` (`R12-S2-06`, `R12-S2-08`).
fn build_mode_env<'a>(
    data_schemas: &BTreeMap<SlotPath, ResolvedDataInfo>,
    struct_schemas: &BTreeMap<SlotPath, ResolvedStructInfo>,
    abstract_contracts: impl Iterator<Item = (&'a SlotPath, &'a Term)>,
    term_contracts_and_aliases: impl Iterator<Item = (&'a SlotPath, &'a Term, Option<Term>)>,
) -> glam_kernel::Env {
    let mut env = crate::infer::builtin_synth_env();
    for (p, ct) in abstract_contracts {
        crate::infer::register_used_synthetic_records(&mut env, ct);
        crate::abelian::insert_used_proof_builtins(&mut env, ct);
        env.insert_opaque(GlobalKey::slot(p.env_symbol()), ct.clone());
    }
    let mut alias_entries: BTreeMap<SlotPath, (Term, Term)> = BTreeMap::new();
    for (p, ct, alias_body_opt) in term_contracts_and_aliases {
        crate::infer::register_used_synthetic_records(&mut env, ct);
        crate::abelian::insert_used_proof_builtins(&mut env, ct);
        if let Some(body) = alias_body_opt
            && crate::infer::is_type_alias_contract(ct)
        {
            crate::infer::register_used_synthetic_records(&mut env, &body);
            crate::abelian::insert_used_proof_builtins(&mut env, &body);
            alias_entries.insert(p.clone(), (ct.clone(), body));
        } else {
            env.insert_opaque(GlobalKey::slot(p.env_symbol()), ct.clone());
        }
    }
    for info in data_schemas.values() {
        for (_, pty) in info.params.iter().chain(info.indices.iter()) {
            crate::infer::register_used_synthetic_records(&mut env, pty);
            crate::abelian::insert_used_proof_builtins(&mut env, pty);
        }
        for c in &info.ctors {
            for (_, fty) in &c.fields {
                crate::infer::register_used_synthetic_records(&mut env, fty);
                crate::abelian::insert_used_proof_builtins(&mut env, fty);
            }
            for ridx in &c.ret_indices {
                crate::infer::register_used_synthetic_records(&mut env, ridx);
                crate::abelian::insert_used_proof_builtins(&mut env, ridx);
            }
        }
    }
    for info in struct_schemas.values() {
        for (_, fty) in &info.fields {
            crate::infer::register_used_synthetic_records(&mut env, fty);
            crate::abelian::insert_used_proof_builtins(&mut env, fty);
        }
    }
    // Insert only acyclic type aliases transparently (Kahn topological filter).
    let mut indeg: BTreeMap<SlotPath, usize> =
        alias_entries.keys().map(|k| (k.clone(), 0)).collect();
    let mut rev: BTreeMap<SlotPath, Vec<SlotPath>> = BTreeMap::new();
    for (p, (_, body)) in &alias_entries {
        let mut refs = BTreeSet::new();
        crate::infer::collect_term_globals(body, &mut refs);
        let mut seen = BTreeSet::new();
        for g in refs {
            let gsp = SlotPath::from_dotted(&g);
            if alias_entries.contains_key(&gsp) && seen.insert(gsp.clone()) {
                *indeg.get_mut(p).unwrap() += 1;
                rev.entry(gsp).or_default().push(p.clone());
            }
        }
    }
    let mut ready: BTreeSet<SlotPath> = indeg
        .iter()
        .filter(|&(_, &d)| d == 0)
        .map(|(k, _)| k.clone())
        .collect();
    let mut acyclic = BTreeSet::new();
    while let Some(cur) = ready.pop_first() {
        acyclic.insert(cur.clone());
        if let Some(ds) = rev.get(&cur) {
            for d in ds {
                let deg = indeg.get_mut(d).unwrap();
                *deg -= 1;
                if *deg == 0 {
                    ready.insert(d.clone());
                }
            }
        }
    }
    for (p, (ct, body)) in alias_entries {
        if acyclic.contains(&p) {
            env.insert_transparent(GlobalKey::slot(p.env_symbol()), ct, body);
        } else {
            env.insert_opaque(GlobalKey::slot(p.env_symbol()), ct);
        }
    }
    let data_items: Vec<crate::infer::IndGroupItem> = data_schemas
        .iter()
        .map(|(p, info)| {
            glam_kernel::InductiveSpec::new(
                p.env_symbol(),
                info.params.clone(),
                info.ctors.clone(),
                info.mode,
            )
            .with_indices(info.indices.clone())
            .with_prop(info.is_prop)
        })
        .collect();
    let nom_structs: Vec<_> = struct_schemas
        .iter()
        .filter(|(_, info)| info.is_nominal())
        .map(|(p, info)| (p.env_symbol(), info.mode))
        .collect();
    if data_items.is_empty() && nom_structs.is_empty() {
        return env;
    }
    let pre_env = crate::infer::build_pre_mode_env(&env, &data_items, &nom_structs);
    let mut full_group = data_items;
    for (p, info) in struct_schemas {
        if info.is_nominal() {
            let cfields: Vec<(Usage, Term)> = info
                .fields
                .iter()
                .map(|(_, fty)| {
                    let u = if glam_kernel::type_resource_mode(&pre_env, fty).is_substructural() {
                        Usage::One
                    } else {
                        Usage::Many
                    };
                    (u, fty.clone())
                })
                .collect();
            full_group.push(glam_kernel::InductiveSpec::new(
                p.env_symbol(),
                Vec::new(),
                vec![CtorDecl::new("Mk", cfields)],
                info.mode,
            ));
        }
    }
    // Register inductives by topological SCC so an indexed/invalid SCC NEVER rolls back
    // earlier valid SCCs (e.g. `Tag` stays registered before `Indexed` and `Wrap`, `R13-S2-06`).
    let sccs = crate::infer::partition_inductives_by_scc(&full_group, &env);
    for scc in sccs {
        let scc_items: Vec<crate::infer::IndGroupItem> =
            scc.iter().map(|&i| full_group[i].clone()).collect();
        if env.register_inductive_group(scc_items).is_err() {
            for &i in &scc {
                let it = &full_group[i];
                let stub = glam_kernel::InductiveSpec::new(
                    it.name.clone(),
                    it.params.clone(),
                    Vec::new(),
                    it.mode,
                )
                .with_indices(it.indices.clone())
                .with_prop(it.is_prop);
                if env.register_inductive_group(vec![stub]).is_err() {
                    let _ = env.register_inductive_group(vec![
                        glam_kernel::InductiveSpec::new(
                            it.name.clone(),
                            Vec::new(),
                            Vec::new(),
                            it.mode,
                        )
                        .with_prop(it.is_prop),
                    ]);
                }
            }
        }
    }
    env
}

#[allow(clippy::too_many_arguments)]
fn build_trait_infos(
    trait_refs: &BTreeSet<SlotPath>,
    resolved_abstracts: &BTreeMap<SlotPath, (ObjTerm, Vec<ReadDep>)>,
    abstract_bundle_guards: &BTreeMap<SlotPath, Vec<BundleGuard>>,
    resolved_terms: &BTreeMap<SlotPath, PendingObjTermSlot>,
    lowered_obj_data: &BTreeMap<SlotPath, RawDataInfo>,
    lowered_obj_structs: &BTreeMap<SlotPath, RawStructInfo>,
    struct_node_counts: &BTreeMap<SlotPath, usize>,
    known_slots: &BTreeSet<SlotPath>,
    object_lowered_nodes: &mut usize,
) -> Result<BTreeMap<SlotPath, TraitInfo>, ObjError> {
    let empty_traits = BTreeMap::new();
    let mut out = BTreeMap::new();
    if trait_refs.is_empty() {
        return Ok(out);
    }

    // Build exact kernel `mode_env` (lowering acyclic type aliases, including multi-layer
    // cooperative `prior` aliases, and schemas without trait bundles) so `TraitMember.usage`
    // matches `glam_kernel::type_resource_mode` identically (`R12-S2-06`, `R13-S2-07`, `R14-S2-08`).
    let mut pre_env = crate::infer::builtin_synth_env();
    for (p, (ct, _)) in resolved_abstracts {
        if let Ok(k) = obj_term_to_kernel(ct, p) {
            crate::abelian::insert_used_proof_builtins(&mut pre_env, &k);
            pre_env.insert_opaque(GlobalKey::slot(p.env_symbol()), k);
        }
    }
    for (p, pt) in resolved_terms {
        if let Ok(k) = obj_term_to_kernel(&pt.contract, p) {
            crate::abelian::insert_used_proof_builtins(&mut pre_env, &k);
            pre_env.insert_opaque(GlobalKey::slot(p.env_symbol()), k);
        }
    }
    let empty_d: BTreeMap<SlotPath, ResolvedDataInfo> = BTreeMap::new();
    let empty_s: BTreeMap<SlotPath, ResolvedStructInfo> = BTreeMap::new();
    let mut tmp_data: BTreeMap<SlotPath, ResolvedDataInfo> = BTreeMap::new();
    for (dp, info) in lowered_obj_data {
        let mut k_params = Vec::with_capacity(info.params.len());
        for (u, pty) in &info.params {
            if let Some(k) =
                crate::infer::synth_term_for_mode(&mut pre_env, &empty_d, &empty_s, dp, pty)
            {
                k_params.push((*u, k));
            }
        }
        let mut k_indices = Vec::with_capacity(info.indices.len());
        for (u, ity) in &info.indices {
            if let Some(k) =
                crate::infer::synth_term_for_mode(&mut pre_env, &empty_d, &empty_s, dp, ity)
            {
                k_indices.push((*u, k));
            }
        }
        let mut k_ctors = Vec::with_capacity(info.ctors.len());
        for (cname, cfields, ret_indices) in &info.ctors {
            let mut kf = Vec::with_capacity(cfields.len());
            for (u, fty) in cfields {
                if let Some(k) =
                    crate::infer::synth_term_for_mode(&mut pre_env, &empty_d, &empty_s, dp, fty)
                {
                    kf.push((*u, k));
                }
            }
            let mut kr = Vec::with_capacity(ret_indices.len());
            for r in ret_indices {
                if let Some(k) =
                    crate::infer::synth_term_for_mode(&mut pre_env, &empty_d, &empty_s, dp, r)
                {
                    kr.push(k);
                }
            }
            k_ctors.push(CtorDecl {
                name: cname.clone(),
                fields: kf,
                ret_indices: kr,
            });
        }
        tmp_data.insert(
            dp.clone(),
            ResolvedDataInfo {
                params: k_params,
                indices: k_indices,
                ctors: k_ctors,
                is_prop: info.is_prop,
                is_opaque: info.is_opaque,
                mode: info.mode,
                impl_deps: info.impl_deps.clone(),
            },
        );
    }
    let mut tmp_structs: BTreeMap<SlotPath, ResolvedStructInfo> = BTreeMap::new();
    for (sp, info) in lowered_obj_structs {
        let mut k_fields = Vec::with_capacity(info.fields.len());
        for (fname, fty) in &info.fields {
            if let Some(k) =
                crate::infer::synth_term_for_mode(&mut pre_env, &tmp_data, &empty_s, sp, fty)
            {
                k_fields.push((fname.clone(), k));
            }
        }
        tmp_structs.insert(
            sp.clone(),
            ResolvedStructInfo {
                fields: k_fields,
                is_opaque: info.is_opaque,
                mode: info.mode,
                impl_deps: info.impl_deps.clone(),
            },
        );
    }
    let mut seed_env = build_mode_env(
        &tmp_data,
        &tmp_structs,
        std::iter::empty(),
        std::iter::empty(),
    );
    for (p, (ct, _)) in resolved_abstracts {
        if let Some(k) =
            crate::infer::synth_term_for_mode(&mut seed_env, &tmp_data, &tmp_structs, p, ct)
        {
            crate::abelian::insert_used_proof_builtins(&mut seed_env, &k);
            seed_env.insert_opaque(GlobalKey::slot(p.env_symbol()), k);
        }
    }
    let mut lowered_alias_bodies: BTreeMap<SlotPath, (Term, Term)> = BTreeMap::new();
    for (p, pt) in resolved_terms {
        if is_obj_type_alias_contract(&pt.contract) && !pt.layers.is_empty() {
            let ct_impls: BTreeSet<SlotPath> = pt
                .layers
                .iter()
                .flat_map(|l| l.deps.iter())
                .filter_map(|d| match d {
                    ReadDep::Impl { path, .. } => Some(path.clone()),
                    _ => None,
                })
                .collect();
            let mut bdeps = Vec::new();
            let mut nodes = 0usize;
            let lct_res = {
                let mut ctx = LowerCtx {
                    caller: p,
                    impl_deps: &ct_impls,
                    data_schemas: lowered_obj_data,
                    struct_schemas: lowered_obj_structs,
                    struct_node_counts,
                    traits: &empty_traits,
                    known_slots,
                    bundle_guards: &pt.contract_bundle_guards,
                    bundle_guard_index: OnceCell::new(),
                    bundle_deps: &mut bdeps,
                    lowered_nodes: &mut nodes,
                    object_lowered_nodes,
                };
                lower_obj_term(&pt.contract, &mut ctx).ok().and_then(|o| {
                    crate::infer::synth_term_for_mode(&mut seed_env, &tmp_data, &tmp_structs, p, &o)
                })
            };
            if let Some(lct) = lct_res {
                let mut lowered_layers = Vec::with_capacity(pt.layers.len());
                let mut all_ok = true;
                for l in &pt.layers {
                    let l_impls: BTreeSet<SlotPath> = l
                        .deps
                        .iter()
                        .filter_map(|d| match d {
                            ReadDep::Impl { path, .. } => Some(path.clone()),
                            _ => None,
                        })
                        .collect();
                    let lc_res = {
                        let mut ctx = LowerCtx {
                            caller: p,
                            impl_deps: &l_impls,
                            data_schemas: lowered_obj_data,
                            struct_schemas: lowered_obj_structs,
                            struct_node_counts,
                            traits: &empty_traits,
                            known_slots,
                            bundle_guards: &l.contract_bundle_guards,
                            bundle_guard_index: OnceCell::new(),
                            bundle_deps: &mut bdeps,
                            lowered_nodes: &mut nodes,
                            object_lowered_nodes,
                        };
                        lower_obj_term(&l.contract, &mut ctx).ok().and_then(|o| {
                            crate::infer::synth_term_for_mode(
                                &mut seed_env,
                                &tmp_data,
                                &tmp_structs,
                                p,
                                &o,
                            )
                        })
                    };
                    let lt_res = {
                        let mut ctx = LowerCtx {
                            caller: p,
                            impl_deps: &l_impls,
                            data_schemas: lowered_obj_data,
                            struct_schemas: lowered_obj_structs,
                            struct_node_counts,
                            traits: &empty_traits,
                            known_slots,
                            bundle_guards: &l.bundle_guards,
                            bundle_guard_index: OnceCell::new(),
                            bundle_deps: &mut bdeps,
                            lowered_nodes: &mut nodes,
                            object_lowered_nodes,
                        };
                        lower_obj_term(&l.term, &mut ctx).ok().and_then(|o| {
                            crate::infer::synth_term_for_mode(
                                &mut seed_env,
                                &tmp_data,
                                &tmp_structs,
                                p,
                                &o,
                            )
                        })
                    };
                    if let (Some(lc), Some(lt)) = (lc_res, lt_res) {
                        lowered_layers.push(PendingLayer {
                            source_spec: l.source_spec.clone(),
                            contract: lc,
                            term: lt,
                            deps: Vec::new(),
                            uses_prior: l.uses_prior,
                        });
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    let lbody = crate::infer::elaborate_pending_layers(p, &lowered_layers);
                    lowered_alias_bodies.insert(p.clone(), (lct, lbody));
                }
            }
        }
    }
    let abs_k: Vec<(&SlotPath, Term)> = resolved_abstracts
        .iter()
        .filter_map(|(p, (ct, _))| {
            crate::infer::synth_term_for_mode(&mut seed_env, &tmp_data, &tmp_structs, p, ct)
                .map(|k| (p, k))
        })
        .collect();
    let term_k: Vec<(&SlotPath, Term, Option<Term>)> = resolved_terms
        .iter()
        .filter_map(|(p, pt)| {
            if let Some((lct, lbody)) = lowered_alias_bodies.get(p) {
                Some((p, lct.clone(), Some(lbody.clone())))
            } else {
                crate::infer::synth_term_for_mode(
                    &mut seed_env,
                    &tmp_data,
                    &tmp_structs,
                    p,
                    &pt.contract,
                )
                .map(|k| (p, k, None))
            }
        })
        .collect();
    let mut mode_env = build_mode_env(
        &tmp_data,
        &tmp_structs,
        abs_k.iter().map(|(p, k)| (*p, k)),
        term_k.iter().map(|(p, k, b)| (*p, k, b.clone())),
    );

    // Pre-group abstracts and terms once by parent slice (`O(S)`, zero `parent()` clones, `R4T-T1-03`).
    let mut abstracts_by_parent: HashMap<&[String], Vec<_>> = HashMap::new();
    for (p, (ct, deps)) in resolved_abstracts {
        if let Some((leaf, parent)) = p.0.split_last()
            && leaf != "META"
        {
            abstracts_by_parent
                .entry(parent)
                .or_default()
                .push((p, leaf.as_str(), ct, deps));
        }
    }
    let mut terms_by_parent: HashMap<&[String], Vec<(&SlotPath, &str, &PendingObjTermSlot)>> =
        HashMap::new();
    for (p, pt) in resolved_terms {
        if let Some((leaf, parent)) = p.0.split_last()
            && leaf != "META"
        {
            terms_by_parent
                .entry(parent)
                .or_default()
                .push((p, leaf.as_str(), pt));
        }
    }

    for tpath in trait_refs {
        // Collect all direct child slots of `tpath` (excluding `META`) under ONE cumulative node cap (`R12-S2-05`).
        let mut raw_members: BTreeMap<String, ObjTerm> = BTreeMap::new();
        let mut total_trait_nodes = 0usize;
        if let Some(children) = abstracts_by_parent.get(tpath.0.as_slice()) {
            for &(p, leaf, ct, deps) in children {
                let impl_deps: BTreeSet<SlotPath> = deps
                    .iter()
                    .filter_map(|d| match d {
                        ReadDep::Impl { path, .. } => Some(path.clone()),
                        _ => None,
                    })
                    .collect();
                let bguards = abstract_bundle_guards
                    .get(p)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let mut bdeps = Vec::new();
                let mut ctx = LowerCtx {
                    caller: p,
                    impl_deps: &impl_deps,
                    data_schemas: lowered_obj_data,
                    struct_schemas: lowered_obj_structs,
                    struct_node_counts,
                    traits: &empty_traits,
                    known_slots,
                    bundle_guards: bguards,
                    bundle_guard_index: OnceCell::new(),
                    bundle_deps: &mut bdeps,
                    lowered_nodes: &mut total_trait_nodes,
                    object_lowered_nodes,
                };
                raw_members.insert(leaf.to_string(), lower_obj_term(ct, &mut ctx)?);
            }
        }
        if let Some(children) = terms_by_parent.get(tpath.0.as_slice()) {
            for &(p, leaf, pt) in children {
                let ct_impls: BTreeSet<SlotPath> = pt
                    .layers
                    .iter()
                    .flat_map(|l| l.deps.iter())
                    .filter_map(|d| match d {
                        ReadDep::Impl { path, .. } => Some(path.clone()),
                        _ => None,
                    })
                    .collect();
                let mut bdeps = Vec::new();
                let mut ctx = LowerCtx {
                    caller: p,
                    impl_deps: &ct_impls,
                    data_schemas: lowered_obj_data,
                    struct_schemas: lowered_obj_structs,
                    struct_node_counts,
                    traits: &empty_traits,
                    known_slots,
                    bundle_guards: &pt.contract_bundle_guards,
                    bundle_guard_index: OnceCell::new(),
                    bundle_deps: &mut bdeps,
                    lowered_nodes: &mut total_trait_nodes,
                    object_lowered_nodes,
                };
                raw_members.insert(leaf.to_string(), lower_obj_term(&pt.contract, &mut ctx)?);
            }
        }
        if raw_members.is_empty() {
            return Err(ObjError::InvalidTraitBundle {
                slot: tpath.clone(),
                reason: format!("trait '{}' has no member slots", tpath.to_dotted()),
            });
        }

        // Topologically sort trait members by intra-trait contract dependencies (Kahn's with BTreeSet tie-breaking).
        let mut indegree: BTreeMap<String, usize> =
            raw_members.keys().map(|k| (k.clone(), 0)).collect();
        let mut dependents: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (mname, ct) in &raw_members {
            let mut refs = BTreeSet::new();
            collect_obj_refs(ct, &mut refs);
            let mut deps_seen = BTreeSet::new();
            for gsp in refs {
                if let Some((dep_name, parent)) = gsp.0.split_last()
                    && parent == tpath.0.as_slice()
                    && dep_name != mname
                    && raw_members.contains_key(dep_name)
                    && deps_seen.insert(dep_name.to_string())
                {
                    *indegree.get_mut(mname).unwrap() += 1;
                    dependents
                        .entry(dep_name.to_string())
                        .or_default()
                        .push(mname.clone());
                }
            }
        }
        let mut ready: BTreeSet<String> = indegree
            .iter()
            .filter(|&(_, &deg)| deg == 0)
            .map(|(k, _)| k.clone())
            .collect();
        let mut order: Vec<String> = Vec::with_capacity(raw_members.len());
        while let Some(next) = ready.pop_first() {
            order.push(next.clone());
            if let Some(ds) = dependents.get(&next) {
                for d in ds {
                    let deg = indegree.get_mut(d).unwrap();
                    *deg -= 1;
                    if *deg == 0 {
                        ready.insert(d.clone());
                    }
                }
            }
        }
        if order.len() != raw_members.len() {
            return Err(ObjError::InvalidTraitBundle {
                slot: tpath.clone(),
                reason: format!(
                    "cyclic member contract dependencies inside trait '{}'",
                    tpath.to_dotted()
                ),
            });
        }

        // Build flattened telescope contracts with earlier sibling globals replaced by `Var(i - 1 - j)`.
        let mut member_index = BTreeMap::new();
        let mut global_to_idx: HashMap<SlotPath, usize> = HashMap::new();
        let mut members = Vec::with_capacity(order.len());
        for (i, mname) in order.into_iter().enumerate() {
            let raw_ct = &raw_members[&mname];
            let usage = if is_erased_trait_member(raw_ct) {
                Usage::Zero
            } else if crate::infer::synth_term_for_mode(
                &mut mode_env,
                &tmp_data,
                &tmp_structs,
                tpath,
                raw_ct,
            )
            .is_some_and(|k| {
                crate::abelian::insert_used_proof_builtins(&mut mode_env, &k);
                glam_kernel::type_resource_mode(&mode_env, &k).is_substructural()
            }) {
                Usage::One
            } else {
                Usage::Many
            };
            let contract = replace_trait_globals(raw_ct, &global_to_idx, i, 0);
            let contract_weight = count_obj_term_weight(&contract, MAX_LOWERED_NODES).map_err(|()| {
                ObjError::ResourceLimitExceeded(format!(
                    "trait '{}' member '{}' contract exceeded AST node limit ({MAX_LOWERED_NODES})",
                    tpath.to_dotted(),
                    mname
                ))
            })?;
            let full_path = tpath.join(&SlotPath::single(&mname));
            global_to_idx.insert(full_path, i);
            member_index.insert(mname.clone(), i);
            members.push(TraitMember {
                name: mname,
                usage,
                contract,
                contract_weight,
            });
        }
        out.insert(
            tpath.clone(),
            TraitInfo {
                members,
                member_index,
            },
        );
    }

    Ok(out)
}

fn replace_trait_globals(
    term: &ObjTerm,
    global_to_idx: &HashMap<SlotPath, usize>,
    cur_member: usize,
    depth: usize,
) -> ObjTerm {
    if matches!(term, ObjTerm::Let { .. }) {
        let mut frames = Vec::new();
        let mut cur = term;
        let mut d = depth;
        while let ObjTerm::Let {
            mult,
            ty,
            val,
            body,
        } = cur
        {
            frames.push((
                *mult,
                replace_trait_globals(ty, global_to_idx, cur_member, d),
                replace_trait_globals(val, global_to_idx, cur_member, d),
            ));
            d += 1;
            cur = body;
        }
        let mut acc = replace_trait_globals(cur, global_to_idx, cur_member, d);
        for (mult, ty, val) in frames.into_iter().rev() {
            acc = ObjTerm::let_in(mult, ty, val, acc);
        }
        return acc;
    }
    match term {
        ObjTerm::Slot(SlotRef::Final { depth: 0, path }) => {
            if let Some(&j) = global_to_idx.get(path)
                && j < cur_member
            {
                return ObjTerm::Var(depth + (cur_member - 1 - j));
            }
            term.clone()
        }
        _ => term.map_children(&mut |d, c| {
            replace_trait_globals(c, global_to_idx, cur_member, depth + d)
        }),
    }
}

/// Replace single trait-bundle binder `Var(depth)` with flattened `k` member binders
/// `Var(depth + k - 1 - j)`, shifting outer vars `> depth` up by `k - 1`, metered against
/// `LowerCtx` (enforcing both per-slot & per-object node caps) and peeling `Let`/`App` spines
/// iteratively (`R13-S2-01`).
#[inline(never)]
fn expand_using_binder_body(
    term: &ObjTerm,
    tpath: &SlotPath,
    tinfo: &TraitInfo,
    ctx: &mut LowerCtx<'_, '_>,
    depth: usize,
) -> Result<ObjTerm, ObjError> {
    ctx.charge(term.node_weight())?;
    if matches!(term, ObjTerm::Let { .. }) {
        let mut frames = Vec::new();
        let mut cur = term;
        let mut d = depth;
        while let ObjTerm::Let {
            mult,
            ty,
            val,
            body,
        } = cur
        {
            ctx.charge(1)?;
            frames.push((
                *mult,
                expand_using_binder_body(ty, tpath, tinfo, ctx, d)?,
                expand_using_binder_body(val, tpath, tinfo, ctx, d)?,
            ));
            d += 1;
            cur = body;
        }
        let mut acc = expand_using_binder_body(cur, tpath, tinfo, ctx, d)?;
        for (mult, ty, val) in frames.into_iter().rev() {
            acc = ObjTerm::let_in(mult, ty, val, acc);
        }
        return Ok(acc);
    }
    let k = tinfo.members.len();
    if matches!(term, ObjTerm::App { .. }) {
        enum AppStep<'a> {
            Plain(&'a ObjTerm),
            BundleForward(SlotPath, Option<&'a str>),
        }
        let mut steps = Vec::new();
        let mut cur = term;
        while let ObjTerm::App { fun, arg } = cur {
            ctx.charge(1)?;
            if let ObjTerm::BundleVar {
                trait_ref,
                var_idx,
                guard_id,
            } = &**arg
                && *var_idx == depth
            {
                let target_tp = resolved_schema_path(trait_ref, ":bundle", ctx.caller)?.clone();
                steps.push(AppStep::BundleForward(target_tp, guard_id.as_deref()));
            } else {
                steps.push(AppStep::Plain(arg));
            }
            cur = fun;
        }
        let mut acc = expand_using_binder_body(cur, tpath, tinfo, ctx, depth)?;
        for step in steps.into_iter().rev() {
            match step {
                AppStep::Plain(a) => {
                    let ea = expand_using_binder_body(a, tpath, tinfo, ctx, depth)?;
                    acc = ObjTerm::app(acc, ea);
                }
                AppStep::BundleForward(target_tp, guard_id) => {
                    let Some(target_info) = ctx.traits.get(&target_tp) else {
                        return Err(ObjError::InvalidTraitBundle {
                            slot: ctx.caller.clone(),
                            reason: format!("unknown trait '{}'", target_tp.to_dotted()),
                        });
                    };
                    validate_trait_guard(&target_tp, target_info, guard_id, ctx)?;
                    ctx.charge(
                        target_info
                            .members
                            .len()
                            .saturating_mul(2)
                            .saturating_add(1),
                    )?;
                    for m in &target_info.members {
                        let Some(&j) = tinfo.member_index.get(&m.name) else {
                            return Err(ObjError::InvalidTraitBundle {
                                slot: ctx.caller.clone(),
                                reason: format!(
                                    "trait '{}' lacks member '{}' required to forward as '{}'",
                                    tpath.to_dotted(),
                                    m.name,
                                    target_tp.to_dotted()
                                ),
                            });
                        };
                        acc = ObjTerm::app(acc, ObjTerm::Var(depth + (k - 1 - j)));
                    }
                }
            }
        }
        return Ok(acc);
    }
    match term {
        ObjTerm::Auto { callee, args } => {
            let l_callee = expand_using_binder_body(callee, tpath, tinfo, ctx, depth)?;
            let mut out_args = Vec::with_capacity(args.len());
            for a in args {
                if let ObjTerm::BundleVar {
                    trait_ref,
                    var_idx,
                    guard_id,
                } = a
                    && *var_idx == depth
                {
                    let target_tp = resolved_schema_path(trait_ref, ":bundle", ctx.caller)?;
                    let Some(target_info) = ctx.traits.get(target_tp) else {
                        return Err(ObjError::InvalidTraitBundle {
                            slot: ctx.caller.clone(),
                            reason: format!("unknown trait '{}'", target_tp.to_dotted()),
                        });
                    };
                    validate_trait_guard(target_tp, target_info, guard_id.as_deref(), ctx)?;
                    ctx.charge(
                        target_info
                            .members
                            .len()
                            .saturating_mul(2)
                            .saturating_add(1),
                    )?;
                    for m in &target_info.members {
                        let Some(&j) = tinfo.member_index.get(&m.name) else {
                            return Err(ObjError::InvalidTraitBundle {
                                slot: ctx.caller.clone(),
                                reason: format!(
                                    "trait '{}' lacks member '{}' required to forward as '{}'",
                                    tpath.to_dotted(),
                                    m.name,
                                    target_tp.to_dotted()
                                ),
                            });
                        };
                        out_args.push(ObjTerm::Var(depth + (k - 1 - j)));
                    }
                } else {
                    out_args.push(expand_using_binder_body(a, tpath, tinfo, ctx, depth)?);
                }
            }
            Ok(ObjTerm::Auto {
                callee: Box::new(l_callee),
                args: out_args,
            })
        }
        ObjTerm::Var(v) => {
            if *v == depth {
                Err(ObjError::InvalidTraitBundle {
                    slot: ctx.caller.clone(),
                    reason: format!(
                        "second-class trait bundle '{}' cannot be used as a first-class value; access `$m.<member>` or forward via `(:bundle {} $m)`",
                        tpath.to_dotted(),
                        tpath.to_dotted()
                    ),
                })
            } else if *v > depth {
                Ok(ObjTerm::Var(*v + k - 1))
            } else {
                Ok(ObjTerm::Var(*v))
            }
        }
        ObjTerm::BundleVar {
            trait_ref,
            var_idx,
            guard_id,
        } => {
            if *var_idx == depth {
                Err(ObjError::InvalidTraitBundle {
                    slot: ctx.caller.clone(),
                    reason: format!(
                        "forwarded trait bundle `(:bundle {} $m)` must appear in application position",
                        tpath.to_dotted()
                    ),
                })
            } else if *var_idx > depth {
                Ok(ObjTerm::BundleVar {
                    trait_ref: trait_ref.clone(),
                    var_idx: *var_idx + k - 1,
                    guard_id: guard_id.clone(),
                })
            } else {
                Ok(ObjTerm::BundleVar {
                    trait_ref: trait_ref.clone(),
                    var_idx: *var_idx,
                    guard_id: guard_id.clone(),
                })
            }
        }
        ObjTerm::Proj { expr, field } if matches!(&**expr, ObjTerm::Var(v) if *v == depth) => {
            let Some(&j) = tinfo.member_index.get(field) else {
                return Err(ObjError::InvalidTraitBundle {
                    slot: ctx.caller.clone(),
                    reason: format!("trait '{}' has no member '{field}'", tpath.to_dotted()),
                });
            };
            Ok(ObjTerm::Var(depth + (k - 1 - j)))
        }
        _ => {
            let mut err: Option<ObjError> = None;
            let res = term.map_children(&mut |d, c| {
                if err.is_some() {
                    return c.clone();
                }
                match expand_using_binder_body(c, tpath, tinfo, ctx, depth + d) {
                    Ok(t) => t,
                    Err(e) => {
                        err = Some(e);
                        c.clone()
                    }
                }
            });
            if let Some(e) = err { Err(e) } else { Ok(res) }
        }
    }
}

fn lower_obj_term(term: &ObjTerm, ctx: &mut LowerCtx<'_, '_>) -> Result<ObjTerm, ObjError> {
    ctx.charge(1)?;
    // Peel unary wrappers, `Let`, `Lam`/`Pi`, and plain `App` spines iteratively and split
    // every heavy lowering arm into `#[inline(never)]` helpers so debug stack frames stay
    // `< 1.5 KiB` and `256`-deep wire ASTs / 60-arg calls run in `O(1)` stack (`R8-S2-04`)!
    match term {
        ObjTerm::StrVal(_) | ObjTerm::BytesVal(_) => {
            ctx.charge(term.node_weight().saturating_sub(1))?;
            Ok(term.clone())
        }
        ObjTerm::Sort(_)
        | ObjTerm::Var(_)
        | ObjTerm::Builtin(_)
        | ObjTerm::UnitTy
        | ObjTerm::UnitVal
        | ObjTerm::BoolTy
        | ObjTerm::BoolVal(_)
        | ObjTerm::IntTy(_)
        | ObjTerm::IntVal(_, _)
        | ObjTerm::StrTy
        | ObjTerm::BytesTy
        | ObjTerm::Infer => Ok(term.clone()),
        ObjTerm::Let { .. } => lower_let_spine(term, ctx),
        ObjTerm::LazyVal(_)
        | ObjTerm::Force(_)
        | ObjTerm::LazyTy(_)
        | ObjTerm::BorrowTy(_)
        | ObjTerm::IsFlat(_)
        | ObjTerm::FlatProof(_)
        | ObjTerm::Proj { .. } => lower_unary_spine(term, ctx),
        ObjTerm::UsingPi {
            trait_ref,
            fn_mode,
            body_ty,
            guard_id,
        } => lower_using_pi(trait_ref, *fn_mode, body_ty, guard_id.as_deref(), ctx),
        ObjTerm::Pi { .. } => lower_pi_spine(term, ctx),
        ObjTerm::UsingLam {
            trait_ref,
            body,
            guard_id,
        } => lower_using_lam(trait_ref, body, guard_id.as_deref(), ctx),
        ObjTerm::Lam { .. } => lower_lam_spine(term, ctx),
        ObjTerm::MatchData {
            data,
            scrutinee,
            motive_arity,
            ret_ty,
            arms,
        } => lower_match_data(data, scrutinee, *motive_arity, ret_ty, arms, ctx),
        ObjTerm::NewStruct { schema, fields } => lower_new_struct(schema, fields, ctx),
        ObjTerm::WithStruct {
            schema,
            base,
            updates,
        } => lower_with_struct(schema, base, updates, ctx),
        ObjTerm::FocusField {
            schema,
            base,
            field,
            body,
        } => lower_focus_field(schema, base, field, body, ctx),
        ObjTerm::ZoomStruct {
            outer,
            sub,
            base,
            body,
            result_ty,
        } => lower_zoom_struct(outer, sub, base, body, result_ty.as_deref(), ctx),
        ObjTerm::SplitState {
            outer,
            left,
            right,
            base,
            borrow_field,
            body,
        } => lower_split_state(outer, left, right, base, borrow_field.as_deref(), body, ctx),
        ObjTerm::Auto { callee, args } => lower_auto(callee, args, ctx),
        ObjTerm::App { fun, arg } if matches!(&**arg, ObjTerm::Bundle { .. }) => {
            lower_bundle_app(fun, arg, ctx)
        }
        ObjTerm::App { .. } => lower_app_spine(term, ctx),
        ObjTerm::Ctor {
            data,
            ctor,
            type_args,
            fields,
        } => lower_ctor(data, ctor, type_args, fields, ctx),
        ObjTerm::Slot(sr) => lower_slot(sr, ctx),
        ObjTerm::Bundle { .. } | ObjTerm::BundleVar { .. } => Err(ObjError::InvalidTraitBundle {
            slot: ctx.caller.clone(),
            reason: "unconsumed trait bundle used outside valid application position".into(),
        }),
        ObjTerm::RecordVal(fields) => lower_record_val(fields, ctx),
        _ => lower_compound(term, ctx),
    }
}

#[inline(never)]
fn lower_let_spine(term: &ObjTerm, ctx: &mut LowerCtx<'_, '_>) -> Result<ObjTerm, ObjError> {
    let mut frames = Vec::new();
    let mut cur = term;
    while let ObjTerm::Let {
        mult,
        ty,
        val,
        body,
    } = cur
    {
        ctx.charge(1)?;
        frames.push((*mult, lower_obj_term(ty, ctx)?, lower_obj_term(val, ctx)?));
        cur = body;
    }
    let mut acc = lower_obj_term(cur, ctx)?;
    for (mult, ty, val) in frames.into_iter().rev() {
        acc = ObjTerm::let_in(mult, ty, val, acc);
    }
    Ok(acc)
}

#[inline(never)]
fn lower_unary_spine(term: &ObjTerm, ctx: &mut LowerCtx<'_, '_>) -> Result<ObjTerm, ObjError> {
    enum UnaryFrame<'a> {
        LazyVal,
        Force,
        LazyTy,
        BorrowTy,
        IsFlat,
        FlatProof,
        Proj(&'a str),
    }
    let mut frames = Vec::new();
    let mut cur = term;
    loop {
        match cur {
            ObjTerm::LazyVal(c) => {
                ctx.charge(1)?;
                frames.push(UnaryFrame::LazyVal);
                cur = c;
            }
            ObjTerm::Force(c) => {
                ctx.charge(1)?;
                frames.push(UnaryFrame::Force);
                cur = c;
            }
            ObjTerm::LazyTy(c) => {
                ctx.charge(1)?;
                frames.push(UnaryFrame::LazyTy);
                cur = c;
            }
            ObjTerm::BorrowTy(c) => {
                ctx.charge(1)?;
                frames.push(UnaryFrame::BorrowTy);
                cur = c;
            }
            ObjTerm::IsFlat(c) => {
                ctx.charge(1)?;
                frames.push(UnaryFrame::IsFlat);
                cur = c;
            }
            ObjTerm::FlatProof(c) => {
                ctx.charge(1)?;
                frames.push(UnaryFrame::FlatProof);
                cur = c;
            }
            ObjTerm::Proj { expr, field } => {
                if !crate::path::is_valid_slot_segment(field) {
                    return Err(ObjError::UnknownField {
                        schema: ctx.caller.clone(),
                        field: field.clone(),
                    });
                }
                ctx.charge(1)?;
                frames.push(UnaryFrame::Proj(field));
                cur = expr;
            }
            _ => break,
        }
    }
    let mut acc = lower_obj_term(cur, ctx)?;
    for fr in frames.into_iter().rev() {
        acc = match fr {
            UnaryFrame::LazyVal => ObjTerm::lazy_val(acc),
            UnaryFrame::Force => ObjTerm::force(acc),
            UnaryFrame::LazyTy => ObjTerm::lazy_ty(acc),
            UnaryFrame::BorrowTy => ObjTerm::borrow_ty(acc),
            UnaryFrame::IsFlat => ObjTerm::is_flat(acc),
            UnaryFrame::FlatProof => ObjTerm::flat_proof(acc),
            UnaryFrame::Proj(f) => ObjTerm::proj(acc, f.to_string()),
        };
    }
    Ok(acc)
}

#[inline(never)]
fn lower_pi_spine(term: &ObjTerm, ctx: &mut LowerCtx<'_, '_>) -> Result<ObjTerm, ObjError> {
    let mut frames = Vec::new();
    let mut cur = term;
    while let ObjTerm::Pi {
        mult,
        fn_mode,
        param_ty,
        body_ty,
    } = cur
    {
        ctx.charge(1)?;
        frames.push((*mult, *fn_mode, lower_obj_term(param_ty, ctx)?));
        cur = body_ty;
    }
    let mut acc = lower_obj_term(cur, ctx)?;
    for (mult, fn_mode, pty) in frames.into_iter().rev() {
        acc = ObjTerm::pi_mode(mult, fn_mode, pty, acc);
    }
    Ok(acc)
}

#[inline(never)]
fn lower_lam_spine(term: &ObjTerm, ctx: &mut LowerCtx<'_, '_>) -> Result<ObjTerm, ObjError> {
    let mut frames = Vec::new();
    let mut cur = term;
    while let ObjTerm::Lam {
        mult,
        param_ty,
        body,
    } = cur
    {
        ctx.charge(1)?;
        frames.push((*mult, lower_obj_term(param_ty, ctx)?));
        cur = body;
    }
    let mut acc = lower_obj_term(cur, ctx)?;
    for (mult, pty) in frames.into_iter().rev() {
        acc = ObjTerm::lam(mult, pty, acc);
    }
    Ok(acc)
}

#[inline(never)]
fn lower_app_spine(term: &ObjTerm, ctx: &mut LowerCtx<'_, '_>) -> Result<ObjTerm, ObjError> {
    if let Some((dpath, mut raw_args)) = extract_data_app_spine(term, ctx.data_schemas) {
        let mut l_args = Vec::with_capacity(raw_args.len());
        for a in raw_args.drain(..) {
            l_args.push(lower_obj_term(&a, ctx)?);
        }
        return Ok(ObjTerm::DataTy {
            data: SchemaRef::final_at(0, dpath),
            args: l_args,
        });
    }
    let mut args = Vec::new();
    let mut cur = term;
    while let ObjTerm::App { fun, arg } = cur {
        if matches!(&**arg, ObjTerm::Bundle { .. }) {
            break;
        }
        ctx.charge(1)?;
        args.push(arg);
        cur = fun;
    }
    let mut acc = lower_obj_term(cur, ctx)?;
    for a in args.into_iter().rev() {
        let la = lower_obj_term(a, ctx)?;
        acc = ObjTerm::app(acc, la);
    }
    Ok(acc)
}

/// Enforce `EdgeMap` firewall/virtualization guards on every member of a referenced trait
/// (`UsingPi`, `UsingLam`, `BundleVar`, and `Bundle.trait_ref`, `R15-S2-02`).
fn validate_trait_guard(
    tpath: &SlotPath,
    tinfo: &TraitInfo,
    guard_id: Option<&str>,
    ctx: &LowerCtx<'_, '_>,
) -> Result<(), ObjError> {
    let Some(gid) = guard_id else {
        return Ok(());
    };
    let Some(bg) = ctx.find_bundle_guard(gid) else {
        return Err(ObjError::InvalidTraitBundle {
            slot: ctx.caller.clone(),
            reason: format!("missing trait guard '{gid}' for '{}'", tpath.to_dotted()),
        });
    };
    for m in &tinfo.members {
        let resolved = bg.resolve_member(&m.name)?;
        let expected = tpath.join(&SlotPath::single(&m.name));
        if resolved != expected {
            return Err(ObjError::ForbiddenPath {
                path: expected,
                matched_prefix: resolved.0,
                role: "trait-member",
            });
        }
    }
    Ok(())
}

#[inline(never)]
fn lower_using_pi<'s>(
    trait_ref: &SchemaRef,
    outer_fn_mode: ResourceMode,
    body_ty: &ObjTerm,
    guard_id: Option<&str>,
    ctx: &mut LowerCtx<'s, '_>,
) -> Result<ObjTerm, ObjError> {
    let tpath = resolved_schema_path(trait_ref, ":using", ctx.caller)?.clone();
    let Some(tinfo): Option<&'s TraitInfo> = ctx.traits.get(&tpath) else {
        return Err(ObjError::InvalidTraitBundle {
            slot: ctx.caller.clone(),
            reason: format!("unknown trait '{}'", tpath.to_dotted()),
        });
    };
    validate_trait_guard(&tpath, tinfo, guard_id, ctx)?;
    let expanded = expand_using_binder_body(body_ty, &tpath, tinfo, ctx, 0)?;
    let mut acc = lower_obj_term(&expanded, ctx)?;
    let mut seen_one = false;
    let mut modes = Vec::with_capacity(tinfo.members.len());
    for m in &tinfo.members {
        modes.push(if seen_one {
            outer_fn_mode.join(ResourceMode::LINEAR_UNIQUE)
        } else {
            outer_fn_mode
        });
        if m.usage == Usage::One {
            seen_one = true;
        }
    }
    let mut mglobals = BTreeSet::new();
    for (m, fn_mode) in tinfo.members.iter().zip(modes).rev() {
        ctx.charge(m.contract_weight)?;
        collect_obj_refs(&m.contract, &mut mglobals);
        acc = ObjTerm::pi_mode(m.usage, fn_mode, m.contract.clone(), acc);
    }
    for mgsp in mglobals {
        if ctx.known_slots.contains(&mgsp) {
            ctx.bundle_deps.push(mgsp);
        }
    }
    Ok(acc)
}

#[inline(never)]
fn lower_using_lam<'s>(
    trait_ref: &SchemaRef,
    body: &ObjTerm,
    guard_id: Option<&str>,
    ctx: &mut LowerCtx<'s, '_>,
) -> Result<ObjTerm, ObjError> {
    let tpath = resolved_schema_path(trait_ref, ":using", ctx.caller)?.clone();
    let Some(tinfo): Option<&'s TraitInfo> = ctx.traits.get(&tpath) else {
        return Err(ObjError::InvalidTraitBundle {
            slot: ctx.caller.clone(),
            reason: format!("unknown trait '{}'", tpath.to_dotted()),
        });
    };
    validate_trait_guard(&tpath, tinfo, guard_id, ctx)?;
    let expanded = expand_using_binder_body(body, &tpath, tinfo, ctx, 0)?;
    let mut acc = lower_obj_term(&expanded, ctx)?;
    let mut mglobals = BTreeSet::new();
    for m in tinfo.members.iter().rev() {
        ctx.charge(m.contract_weight)?;
        collect_obj_refs(&m.contract, &mut mglobals);
        acc = ObjTerm::lam(m.usage, m.contract.clone(), acc);
    }
    for mgsp in mglobals {
        if ctx.known_slots.contains(&mgsp) {
            ctx.bundle_deps.push(mgsp);
        }
    }
    Ok(acc)
}

fn resolve_bundle_members<'s>(
    trait_ref: &SchemaRef,
    inst_ref: &SchemaRef,
    guard_id: Option<&str>,
    trait_guard_id: Option<&str>,
    ctx: &mut LowerCtx<'s, '_>,
) -> Result<Vec<ObjTerm>, ObjError> {
    let tpath = resolved_schema_path(trait_ref, ":bundle trait", ctx.caller)?.clone();
    let ipath = resolved_schema_path(inst_ref, ":bundle instance", ctx.caller)?.clone();
    let Some(tinfo): Option<&'s TraitInfo> = ctx.traits.get(&tpath) else {
        return Err(ObjError::InvalidTraitBundle {
            slot: ctx.caller.clone(),
            reason: format!("unknown trait '{}'", tpath.to_dotted()),
        });
    };
    validate_trait_guard(&tpath, tinfo, trait_guard_id, ctx)?;
    let exact_guard = match guard_id {
        Some(gid) => {
            let Some(bg) = ctx.find_bundle_guard(gid) else {
                return Err(ObjError::InvalidTraitBundle {
                    slot: ctx.caller.clone(),
                    reason: format!("missing bundle guard '{gid}' for '{}'", ipath.to_dotted()),
                });
            };
            Some(bg)
        }
        None => None,
    };
    let mut lowered_members = Vec::with_capacity(tinfo.members.len());
    for m in &tinfo.members {
        // Enforce BOTH forbid (`None`) AND multi-hop subtree virtualization/remap (`Some(target)`)
        // rules using ONLY the exact guard tagged on this `Bundle` occurrence (`R7-S2-02`, `R8-S2-03`, `R9-S2-01`, `R10-S2-03`).
        let mpath = match exact_guard {
            Some(bg) => bg.resolve_member(&m.name)?,
            None => ipath.join(&SlotPath::single(&m.name)),
        };
        if !ctx.known_slots.contains(&mpath) {
            return Err(ObjError::InvalidTraitBundle {
                slot: ctx.caller.clone(),
                reason: format!(
                    "instance '{}' is missing member '{}' required by trait '{}'",
                    ipath.to_dotted(),
                    m.name,
                    tpath.to_dotted()
                ),
            });
        }
        ctx.bundle_deps.push(mpath.clone());
        let lowered_member = lower_obj_term(&ObjTerm::slot_final(0, mpath), ctx)?;
        lowered_members.push(lowered_member);
    }
    Ok(lowered_members)
}

#[inline(never)]
fn lower_bundle_app(
    fun: &ObjTerm,
    arg: &ObjTerm,
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    let ObjTerm::Bundle {
        trait_ref,
        inst_ref,
        guard_id,
        trait_guard_id,
    } = arg
    else {
        unreachable!()
    };
    let mut acc = lower_obj_term(fun, ctx)?;
    for member in resolve_bundle_members(
        trait_ref,
        inst_ref,
        guard_id.as_deref(),
        trait_guard_id.as_deref(),
        ctx,
    )? {
        acc = ObjTerm::app(acc, member);
    }
    Ok(acc)
}

#[inline(never)]
fn lower_auto(
    callee: &ObjTerm,
    args: &[ObjTerm],
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    let l_callee = lower_obj_term(callee, ctx)?;
    let mut l_args = Vec::with_capacity(args.len());
    for a in args {
        if let ObjTerm::Bundle {
            trait_ref,
            inst_ref,
            guard_id,
            trait_guard_id,
        } = a
        {
            l_args.extend(resolve_bundle_members(
                trait_ref,
                inst_ref,
                guard_id.as_deref(),
                trait_guard_id.as_deref(),
                ctx,
            )?);
        } else {
            l_args.push(lower_obj_term(a, ctx)?);
        }
    }
    Ok(ObjTerm::Auto {
        callee: Box::new(l_callee),
        args: l_args,
    })
}

#[inline(never)]
fn lower_match_data<'s>(
    data: &SchemaRef,
    scrutinee: &ObjTerm,
    motive_arity: usize,
    ret_ty: &ObjTerm,
    arms: &[ObjNamedMatchArm],
    ctx: &mut LowerCtx<'s, '_>,
) -> Result<ObjTerm, ObjError> {
    let dpath = resolved_schema_path(data, ":match", ctx.caller)?.clone();
    enum MatchSchema<'s> {
        Data(&'s RawDataInfo),
        NominalStruct(usize),
    }
    let (is_opaque, schema_kind) = if let Some(dinfo) = ctx.data_schemas.get(&dpath) {
        (dinfo.is_opaque, MatchSchema::Data(dinfo))
    } else if let Some(sinfo) = ctx.struct_schemas.get(&dpath)
        && sinfo.is_nominal()
    {
        (
            sinfo.is_opaque,
            MatchSchema::NominalStruct(sinfo.fields.len()),
        )
    } else {
        return Err(ObjError::NotADataSchema(dpath));
    };
    check_opaque_access(ctx.caller, &dpath, is_opaque, ctx.impl_deps)?;
    ctx.bundle_deps.push(dpath.clone());
    let l_scrut = lower_obj_term(scrutinee, ctx)?;
    let l_ret_ty = lower_obj_term(ret_ty, ctx)?;
    let mut l_arms: Vec<ObjMatchArm> = Vec::with_capacity(arms.len());
    for arm in arms {
        let ctor_entry = match schema_kind {
            MatchSchema::Data(dinfo) => dinfo
                .ctor_index
                .get(&arm.ctor_name)
                .map(|&idx| (idx, dinfo.ctors[idx].1.len())),
            MatchSchema::NominalStruct(nfields) => (arm.ctor_name == "Mk").then_some((0, nfields)),
        };
        let Some((cidx, arity)) = ctor_entry else {
            return Err(ObjError::UnknownCtor {
                data: dpath.clone(),
                ctor: arm.ctor_name.clone(),
            });
        };
        if arm.binders.len() != arity {
            return Err(ObjError::UnknownCtor {
                data: dpath.clone(),
                ctor: format!(
                    "arm '{}' binder count mismatch (expected {arity} binders, got {})",
                    arm.ctor_name,
                    arm.binders.len()
                ),
            });
        }
        let body = lower_obj_term(&arm.body, ctx)?;
        l_arms.push(ObjMatchArm {
            ctor_idx: cidx,
            field_count: arity,
            body,
        });
    }
    l_arms.sort_by_key(|a| a.ctor_idx);
    Ok(ObjTerm::Match {
        scrutinee: Box::new(l_scrut),
        motive_arity,
        ret_ty: Box::new(l_ret_ty),
        arms: l_arms,
    })
}

#[inline(never)]
fn lower_new_struct<'s>(
    schema: &SchemaRef,
    raw_fields: &[(String, ObjTerm)],
    ctx: &mut LowerCtx<'s, '_>,
) -> Result<ObjTerm, ObjError> {
    let spath = resolved_schema_path(schema, ":new", ctx.caller)?.clone();
    let Some(sinfo): Option<&'s RawStructInfo> = ctx.struct_schemas.get(&spath) else {
        return Err(ObjError::NotAStructSchema(spath));
    };
    check_opaque_access(ctx.caller, &spath, sinfo.is_opaque, ctx.impl_deps)?;
    ctx.bundle_deps.push(spath.clone());
    let mut provided: BTreeMap<String, ObjTerm> = BTreeMap::new();
    for (fname, fval) in raw_fields {
        if !sinfo.field_index.contains_key(fname) {
            return Err(ObjError::UnknownField {
                schema: spath.clone(),
                field: fname.clone(),
            });
        }
        provided.insert(fname.clone(), lower_obj_term(fval, ctx)?);
    }
    let mut ordered = Vec::with_capacity(sinfo.fields.len());
    for (fname, _) in &sinfo.fields {
        let val = provided
            .remove(fname)
            .ok_or_else(|| ObjError::UnknownField {
                schema: spath.clone(),
                field: format!("missing required field '{fname}'"),
            })?;
        ordered.push((fname.clone(), val));
    }
    if sinfo.is_nominal() {
        Ok(ObjTerm::Ctor {
            data: SchemaRef::final_at(0, spath),
            ctor: ObjCtorRef::ByIdx(0),
            type_args: Vec::new(),
            fields: ordered.into_iter().map(|(_, v)| v).collect(),
        })
    } else {
        Ok(ObjTerm::RecordVal(ordered))
    }
}

#[inline(never)]
fn lower_with_struct<'s>(
    schema: &SchemaRef,
    scrut_raw: &ObjTerm,
    raw_updates: &[(String, ObjTerm)],
    ctx: &mut LowerCtx<'s, '_>,
) -> Result<ObjTerm, ObjError> {
    let spath = resolved_schema_path(schema, ":with", ctx.caller)?.clone();
    let Some(sinfo): Option<&'s RawStructInfo> = ctx.struct_schemas.get(&spath) else {
        return Err(ObjError::NotAStructSchema(spath));
    };
    check_opaque_access(ctx.caller, &spath, sinfo.is_opaque, ctx.impl_deps)?;
    ctx.bundle_deps.push(spath.clone());
    let mut updates: BTreeMap<String, (ObjTerm, usize)> = BTreeMap::new();
    for (fname, fval) in raw_updates {
        if !sinfo.field_index.contains_key(fname) {
            return Err(ObjError::UnknownField {
                schema: spath.clone(),
                field: fname.clone(),
            });
        }
        // `R2V-S2-07`: meter shifted update subtrees against `MAX_LOWERED_NODES`!
        let before = *ctx.lowered_nodes;
        let lowered_val = lower_obj_term(fval, ctx)?;
        let val_cost = ctx.lowered_nodes.saturating_sub(before);
        updates.insert(fname.clone(), (lowered_val, val_cost));
    }
    let scrut = lower_obj_term(scrut_raw, ctx)?;
    if sinfo.is_nominal() {
        let m = sinfo.fields.len();
        ctx.charge(m.saturating_add(3))?;
        let mut ctor_fields = Vec::with_capacity(m);
        for (i, (fname, _)) in sinfo.fields.iter().enumerate() {
            if let Some((uval, val_cost)) = updates.get(fname) {
                ctx.charge(*val_cost)?;
                ctor_fields.push(uval.shift(m as isize, 0));
            } else {
                ctor_fields.push(ObjTerm::Var(m - 1 - i));
            }
        }
        return Ok(ObjTerm::Match {
            scrutinee: Box::new(scrut),
            motive_arity: 0,
            ret_ty: Box::new(ObjTerm::DataTy {
                data: SchemaRef::final_at(0, spath.clone()),
                args: Vec::new(),
            }),
            arms: vec![ObjMatchArm {
                ctor_idx: 0,
                field_count: m,
                body: ObjTerm::Ctor {
                    data: SchemaRef::final_at(0, spath),
                    ctor: ObjCtorRef::ByIdx(0),
                    type_args: Vec::new(),
                    fields: ctor_fields,
                },
            }],
        });
    }
    let mut out_fields = Vec::with_capacity(sinfo.fields.len());
    for (fname, _) in &sinfo.fields {
        if let Some((uval, val_cost)) = updates.get(fname) {
            ctx.charge(*val_cost)?;
            out_fields.push((fname.clone(), uval.shift(1, 0)));
        } else {
            out_fields.push((
                fname.clone(),
                ObjTerm::Proj {
                    expr: Box::new(ObjTerm::Var(0)),
                    field: fname.clone(),
                },
            ));
        }
    }
    let struct_cost = ctx
        .struct_node_counts
        .get(&spath)
        .copied()
        .unwrap_or(sinfo.fields.len());
    ctx.charge(struct_cost)?;
    Ok(ObjTerm::let_in(
        Usage::Many,
        ObjTerm::RecordTy(sinfo.fields.clone()),
        scrut,
        ObjTerm::RecordVal(out_fields),
    ))
}

fn struct_type_obj(spath: &SlotPath, sinfo: &RawStructInfo) -> ObjTerm {
    if sinfo.is_nominal() {
        ObjTerm::DataTy {
            data: SchemaRef::final_at(0, spath.clone()),
            args: Vec::new(),
        }
    } else {
        ObjTerm::RecordTy(sinfo.fields.clone())
    }
}

fn struct_build_obj(spath: &SlotPath, sinfo: &RawStructInfo, vals: Vec<ObjTerm>) -> ObjTerm {
    if sinfo.is_nominal() {
        ObjTerm::Ctor {
            data: SchemaRef::final_at(0, spath.clone()),
            ctor: ObjCtorRef::ByIdx(0),
            type_args: Vec::new(),
            fields: vals,
        }
    } else {
        ObjTerm::RecordVal(
            sinfo
                .fields
                .iter()
                .zip(vals)
                .map(|((k, _), v)| (k.clone(), v))
                .collect(),
        )
    }
}

fn read_outer_field(sinfo: &RawStructInfo, field_idx: usize, extra_binders: usize) -> ObjTerm {
    if sinfo.is_nominal() {
        ObjTerm::Var(extra_binders + sinfo.fields.len() - 1 - field_idx)
    } else {
        ObjTerm::Proj {
            expr: Box::new(ObjTerm::Var(extra_binders)),
            field: sinfo.fields[field_idx].0.clone(),
        }
    }
}

fn wrap_outer_destruct(
    sinfo: &RawStructInfo,
    scrut: ObjTerm,
    ret_ty: ObjTerm,
    body: ObjTerm,
) -> ObjTerm {
    if sinfo.is_nominal() {
        ObjTerm::Match {
            scrutinee: Box::new(scrut),
            motive_arity: 0,
            ret_ty: Box::new(ret_ty),
            arms: vec![ObjMatchArm {
                ctor_idx: 0,
                field_count: sinfo.fields.len(),
                body,
            }],
        }
    } else {
        ObjTerm::let_in(
            Usage::Many,
            ObjTerm::RecordTy(sinfo.fields.clone()),
            scrut,
            body,
        )
    }
}

fn charge_non_nominal_struct(
    spath: &SlotPath,
    sinfo: &RawStructInfo,
    copies: usize,
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<(), ObjError> {
    if !sinfo.is_nominal() && copies > 0 {
        let cost = ctx
            .struct_node_counts
            .get(spath)
            .copied()
            .unwrap_or_else(|| sinfo.fields.len().max(1));
        ctx.charge(cost.saturating_mul(copies))?;
    }
    Ok(())
}

#[inline(never)]
fn lower_focus_field<'s>(
    schema: &SchemaRef,
    base_raw: &ObjTerm,
    field: &str,
    body_raw: &ObjTerm,
    ctx: &mut LowerCtx<'s, '_>,
) -> Result<ObjTerm, ObjError> {
    let spath = resolved_schema_path(schema, ":focus", ctx.caller)?.clone();
    let Some(sinfo): Option<&'s RawStructInfo> = ctx.struct_schemas.get(&spath) else {
        return Err(ObjError::NotAStructSchema(spath));
    };
    check_opaque_access(ctx.caller, &spath, sinfo.is_opaque, ctx.impl_deps)?;
    ctx.bundle_deps.push(spath.clone());
    let Some(t_idx) = sinfo.field_index.get(field).copied() else {
        return Err(ObjError::UnknownField {
            schema: spath,
            field: field.to_string(),
        });
    };
    let base = lower_obj_term(base_raw, ctx)?;
    let before_body = *ctx.lowered_nodes;
    let body = lower_obj_term(body_raw, ctx)?;
    let body_cost = ctx.lowered_nodes.saturating_sub(before_body);
    let m = sinfo.fields.len();
    ctx.charge(m.saturating_add(4).saturating_add(body_cost))?;
    charge_non_nominal_struct(&spath, sinfo, 2, ctx)?;
    if sinfo.is_nominal() {
        let mut focused_body = Some(body.remap_var0_and_shift(m - 1 - t_idx, m));
        let mut ctor_fields = Vec::with_capacity(m);
        for i in 0..m {
            if i == t_idx {
                ctor_fields.push(focused_body.take().unwrap());
            } else {
                ctor_fields.push(ObjTerm::Var(m - 1 - i));
            }
        }
        return Ok(ObjTerm::Match {
            scrutinee: Box::new(base),
            motive_arity: 0,
            ret_ty: Box::new(struct_type_obj(&spath, sinfo)),
            arms: vec![ObjMatchArm {
                ctor_idx: 0,
                field_count: m,
                body: struct_build_obj(&spath, sinfo, ctor_fields),
            }],
        });
    }
    let field_ty = sinfo.fields[t_idx].1.shift(1, 0);
    let mut rec_fields = Vec::with_capacity(m);
    for (i, (fname, _)) in sinfo.fields.iter().enumerate() {
        if i == t_idx {
            rec_fields.push((fname.clone(), body.shift(1, 1)));
        } else {
            rec_fields.push((
                fname.clone(),
                ObjTerm::Proj {
                    expr: Box::new(ObjTerm::Var(1)),
                    field: fname.clone(),
                },
            ));
        }
    }
    Ok(ObjTerm::let_in(
        Usage::Many,
        ObjTerm::RecordTy(sinfo.fields.clone()),
        base,
        ObjTerm::let_in(
            Usage::Many,
            field_ty,
            ObjTerm::Proj {
                expr: Box::new(ObjTerm::Var(0)),
                field: field.to_string(),
            },
            ObjTerm::RecordVal(rec_fields),
        ),
    ))
}

#[inline(never)]
fn lower_zoom_struct<'s>(
    outer_ref: &SchemaRef,
    sub_ref: &SchemaRef,
    base_raw: &ObjTerm,
    body_raw: &ObjTerm,
    result_ty_raw: Option<&ObjTerm>,
    ctx: &mut LowerCtx<'s, '_>,
) -> Result<ObjTerm, ObjError> {
    let opath = resolved_schema_path(outer_ref, ":zoom outer", ctx.caller)?.clone();
    let spath = resolved_schema_path(sub_ref, ":zoom sub", ctx.caller)?.clone();
    let Some(oinfo): Option<&'s RawStructInfo> = ctx.struct_schemas.get(&opath) else {
        return Err(ObjError::NotAStructSchema(opath));
    };
    let Some(sinfo): Option<&'s RawStructInfo> = ctx.struct_schemas.get(&spath) else {
        return Err(ObjError::NotAStructSchema(spath));
    };
    check_opaque_access(ctx.caller, &opath, oinfo.is_opaque, ctx.impl_deps)?;
    check_opaque_access(ctx.caller, &spath, sinfo.is_opaque, ctx.impl_deps)?;
    ctx.bundle_deps.push(opath.clone());
    ctx.bundle_deps.push(spath.clone());

    let m = oinfo.fields.len();
    let k = sinfo.fields.len();
    let mut sub_to_outer = Vec::with_capacity(k);
    let mut outer_to_sub: Vec<Option<usize>> = vec![None; m];
    for (j, (sf, _)) in sinfo.fields.iter().enumerate() {
        let Some(oi) = oinfo.field_index.get(sf).copied() else {
            return Err(ObjError::UnknownField {
                schema: opath,
                field: sf.clone(),
            });
        };
        sub_to_outer.push(oi);
        outer_to_sub[oi] = Some(j);
    }

    let base = lower_obj_term(base_raw, ctx)?;
    let before_body = *ctx.lowered_nodes;
    let body = lower_obj_term(body_raw, ctx)?;
    let body_cost = ctx.lowered_nodes.saturating_sub(before_body);
    let (res_ty, rty_cost) = match result_ty_raw {
        Some(rt) => {
            let before = *ctx.lowered_nodes;
            let lowered = lower_obj_term(rt, ctx)?;
            let cost = ctx.lowered_nodes.saturating_sub(before).max(1);
            (Some(lowered), cost)
        }
        None => (None, 0),
    };
    ctx.charge(
        m.saturating_add(k)
            .saturating_add(8)
            .saturating_add(body_cost),
    )?;
    // `R1V-S2-12`: charge extra cloned `rty` copies AND every emitted non-nominal `RecordTy`!
    if rty_cost > 0 {
        ctx.charge(rty_cost.saturating_mul(2))?;
    }
    charge_non_nominal_struct(&opath, oinfo, if res_ty.is_some() { 4 } else { 2 }, ctx)?;
    charge_non_nominal_struct(&spath, sinfo, 2, ctx)?;

    let outer_binders = if oinfo.is_nominal() { m } else { 1 };
    let sub_mult = if sinfo.mode.is_substructural() {
        Usage::One
    } else {
        Usage::Many
    };
    let outer_mult = if oinfo.mode.is_substructural() {
        Usage::One
    } else {
        Usage::Many
    };
    let outer_ty = struct_type_obj(&opath, oinfo);
    let sub_ty = struct_type_obj(&spath, sinfo);

    let sub_init_vals: Vec<ObjTerm> = sub_to_outer
        .iter()
        .map(|&oi| read_outer_field(oinfo, oi, 0))
        .collect();
    let sub_init = struct_build_obj(&spath, sinfo, sub_init_vals);
    let sub_call = ObjTerm::let_in(
        sub_mult,
        sub_ty.shift(outer_binders as isize, 0),
        sub_init,
        body.shift(outer_binders as isize, 1),
    );

    if let Some(rty) = res_ty {
        let top_ret_ty = ObjTerm::sigma(outer_mult, outer_ty.clone(), rty.shift(1, 0));
        let pair_ty_at_outer = top_ret_ty.shift(outer_binders as isize, 0);
        let reassemble_in_pair = if sinfo.is_nominal() {
            let mut vals = Vec::with_capacity(m);
            for (i, sub_slot) in outer_to_sub.iter().enumerate() {
                if let Some(j) = sub_slot {
                    vals.push(ObjTerm::Var(k - 1 - j));
                } else {
                    vals.push(read_outer_field(oinfo, i, 2 + k));
                }
            }
            let outer_val = struct_build_obj(&opath, oinfo, vals);
            ObjTerm::Match {
                scrutinee: Box::new(ObjTerm::Var(1)),
                motive_arity: 0,
                ret_ty: Box::new(pair_ty_at_outer.shift(2, 0)),
                arms: vec![ObjMatchArm {
                    ctor_idx: 0,
                    field_count: k,
                    body: ObjTerm::pair(
                        outer_mult,
                        outer_val,
                        ObjTerm::Var(k),
                        pair_ty_at_outer.shift((2 + k) as isize, 0),
                    ),
                }],
            }
        } else {
            let mut vals = Vec::with_capacity(m);
            for (i, sub_slot) in outer_to_sub.iter().enumerate() {
                if let Some(j) = sub_slot {
                    vals.push(ObjTerm::Proj {
                        expr: Box::new(ObjTerm::Var(1)),
                        field: sinfo.fields[*j].0.clone(),
                    });
                } else {
                    vals.push(read_outer_field(oinfo, i, 2));
                }
            }
            let outer_val = struct_build_obj(&opath, oinfo, vals);
            ObjTerm::pair(
                outer_mult,
                outer_val,
                ObjTerm::Var(0),
                pair_ty_at_outer.shift(2, 0),
            )
        };
        let lp = ObjTerm::let_pair(sub_call, reassemble_in_pair);
        return Ok(wrap_outer_destruct(oinfo, base, top_ret_ty, lp));
    }

    let reassembled = if sinfo.is_nominal() {
        let mut vals = Vec::with_capacity(m);
        for (i, sub_slot) in outer_to_sub.iter().enumerate() {
            if let Some(j) = sub_slot {
                vals.push(ObjTerm::Var(k - 1 - j));
            } else {
                vals.push(read_outer_field(oinfo, i, k));
            }
        }
        ObjTerm::Match {
            scrutinee: Box::new(sub_call),
            motive_arity: 0,
            ret_ty: Box::new(outer_ty.shift(outer_binders as isize, 0)),
            arms: vec![ObjMatchArm {
                ctor_idx: 0,
                field_count: k,
                body: struct_build_obj(&opath, oinfo, vals),
            }],
        }
    } else {
        let mut vals = Vec::with_capacity(m);
        for (i, sub_slot) in outer_to_sub.iter().enumerate() {
            if let Some(j) = sub_slot {
                vals.push(ObjTerm::Proj {
                    expr: Box::new(ObjTerm::Var(0)),
                    field: sinfo.fields[*j].0.clone(),
                });
            } else {
                vals.push(read_outer_field(oinfo, i, 1));
            }
        }
        ObjTerm::let_in(
            Usage::Many,
            sub_ty.shift(outer_binders as isize, 0),
            sub_call,
            struct_build_obj(&opath, oinfo, vals),
        )
    };
    Ok(wrap_outer_destruct(oinfo, base, outer_ty, reassembled))
}

#[inline(never)]
fn lower_split_state<'s>(
    outer_ref: &SchemaRef,
    left_ref: &SchemaRef,
    right_ref: &SchemaRef,
    base_raw: &ObjTerm,
    borrow_field: Option<&str>,
    body_raw: &ObjTerm,
    ctx: &mut LowerCtx<'s, '_>,
) -> Result<ObjTerm, ObjError> {
    let opath = resolved_schema_path(outer_ref, ":split-state outer", ctx.caller)?.clone();
    let lpath = resolved_schema_path(left_ref, ":split-state left", ctx.caller)?.clone();
    let rpath = resolved_schema_path(right_ref, ":split-state right", ctx.caller)?.clone();
    let Some(oinfo): Option<&'s RawStructInfo> = ctx.struct_schemas.get(&opath) else {
        return Err(ObjError::NotAStructSchema(opath));
    };
    let Some(linfo): Option<&'s RawStructInfo> = ctx.struct_schemas.get(&lpath) else {
        return Err(ObjError::NotAStructSchema(lpath));
    };
    let Some(rinfo): Option<&'s RawStructInfo> = ctx.struct_schemas.get(&rpath) else {
        return Err(ObjError::NotAStructSchema(rpath));
    };
    check_opaque_access(ctx.caller, &opath, oinfo.is_opaque, ctx.impl_deps)?;
    check_opaque_access(ctx.caller, &lpath, linfo.is_opaque, ctx.impl_deps)?;
    check_opaque_access(ctx.caller, &rpath, rinfo.is_opaque, ctx.impl_deps)?;
    ctx.bundle_deps.push(opath.clone());
    ctx.bundle_deps.push(lpath.clone());
    ctx.bundle_deps.push(rpath.clone());

    let m = oinfo.fields.len();
    let k1 = linfo.fields.len();
    let k2 = rinfo.fields.len();
    #[derive(Clone, Copy)]
    enum FieldOwner {
        Frame,
        Left(usize),
        Right(usize),
        Borrowed,
    }
    let mut owners = vec![FieldOwner::Frame; m];
    let mut left_to_outer = Vec::with_capacity(k1);
    for (j, (lf, _)) in linfo.fields.iter().enumerate() {
        let Some(oi) = oinfo.field_index.get(lf).copied() else {
            return Err(ObjError::UnknownField {
                schema: opath,
                field: lf.clone(),
            });
        };
        owners[oi] = FieldOwner::Left(j);
        left_to_outer.push(oi);
    }
    let mut right_to_outer = Vec::with_capacity(k2);
    for (j, (rf, _)) in rinfo.fields.iter().enumerate() {
        let Some(oi) = oinfo.field_index.get(rf).copied() else {
            return Err(ObjError::UnknownField {
                schema: opath,
                field: rf.clone(),
            });
        };
        if !matches!(owners[oi], FieldOwner::Frame) {
            return Err(ObjError::InvalidStateLens {
                slot: ctx.caller.clone(),
                reason: format!(
                    "`:split-state` on '{}' requires disjoint sub-rows, but field '{}' appears in both '{}' and '{}'",
                    opath.to_dotted(),
                    rf,
                    lpath.to_dotted(),
                    rpath.to_dotted()
                ),
            });
        }
        owners[oi] = FieldOwner::Right(j);
        right_to_outer.push(oi);
    }
    let borrow_idx = match borrow_field {
        Some(bf) => {
            let Some(oi) = oinfo.field_index.get(bf).copied() else {
                return Err(ObjError::UnknownField {
                    schema: opath,
                    field: bf.to_string(),
                });
            };
            if !matches!(owners[oi], FieldOwner::Frame) {
                return Err(ObjError::InvalidStateLens {
                    slot: ctx.caller.clone(),
                    reason: format!(
                        "`:split-state` `:borrow` field '{}' on '{}' must be disjoint from owned sub-rows '{}' and '{}'",
                        bf,
                        opath.to_dotted(),
                        lpath.to_dotted(),
                        rpath.to_dotted()
                    ),
                });
            }
            owners[oi] = FieldOwner::Borrowed;
            Some(oi)
        }
        None => None,
    };

    let base = lower_obj_term(base_raw, ctx)?;
    let before_body = *ctx.lowered_nodes;
    let body = lower_obj_term(body_raw, ctx)?;
    let body_cost = ctx.lowered_nodes.saturating_sub(before_body);
    ctx.charge(
        m.saturating_add(k1)
            .saturating_add(k2)
            .saturating_add(12)
            .saturating_add(body_cost),
    )?;
    charge_non_nominal_struct(&opath, oinfo, 3, ctx)?;
    charge_non_nominal_struct(&lpath, linfo, 1, ctx)?;
    charge_non_nominal_struct(&rpath, rinfo, 1, ctx)?;

    let outer_binders = if oinfo.is_nominal() { m } else { 1 };
    let left_mult = if linfo.mode.is_substructural() {
        Usage::One
    } else {
        Usage::Many
    };
    let right_mult = if rinfo.mode.is_substructural() {
        Usage::One
    } else {
        Usage::Many
    };
    let outer_ty = struct_type_obj(&opath, oinfo);
    let left_ty = struct_type_obj(&lpath, linfo);
    let right_ty = struct_type_obj(&rpath, rinfo);

    let build_reassemble = |has_borrow: bool| -> ObjTerm {
        let base_extra = if has_borrow { 4 } else { 2 }; // Borrow(2) + LetPair(2) vs LetPair(2)
        let extra_l = if linfo.is_nominal() { k1 } else { 0 };
        let extra_r = if rinfo.is_nominal() { k2 } else { 0 };
        let total_extra = base_extra + extra_l + extra_r;

        let mut outer_vals = Vec::with_capacity(m);
        for (i, owner) in owners.iter().enumerate() {
            let v = match *owner {
                FieldOwner::Left(j) => {
                    if linfo.is_nominal() {
                        ObjTerm::Var(extra_r + k1 - 1 - j)
                    } else {
                        ObjTerm::Proj {
                            expr: Box::new(ObjTerm::Var(extra_r + 1)),
                            field: linfo.fields[j].0.clone(),
                        }
                    }
                }
                FieldOwner::Right(j) => {
                    if rinfo.is_nominal() {
                        ObjTerm::Var(k2 - 1 - j)
                    } else {
                        // `R1V-S2-10`: `r_new` sits at `Var(extra_l)` after unpacking nominal `l_new`.
                        ObjTerm::Proj {
                            expr: Box::new(ObjTerm::Var(extra_l)),
                            field: rinfo.fields[j].0.clone(),
                        }
                    }
                }
                FieldOwner::Borrowed => {
                    // Restored borrow target sits at `Var(1)` in `Borrow.cont` -> `Var(3)` inside `LetPair`.
                    ObjTerm::Var(3 + extra_l + extra_r)
                }
                FieldOwner::Frame => read_outer_field(oinfo, i, total_extra),
            };
            outer_vals.push(v);
        }
        let mut inner = struct_build_obj(&opath, oinfo, outer_vals);
        if rinfo.is_nominal() {
            // `r_new` is `Var(extra_l)` after unpacking `l_new` (`Var(0)` before unpacking `l_new`).
            inner = ObjTerm::Match {
                scrutinee: Box::new(ObjTerm::Var(extra_l)),
                motive_arity: 0,
                ret_ty: Box::new(
                    outer_ty.shift((outer_binders + base_extra + extra_l) as isize, 0),
                ),
                arms: vec![ObjMatchArm {
                    ctor_idx: 0,
                    field_count: k2,
                    body: inner,
                }],
            };
        }
        if linfo.is_nominal() {
            // `l_new` is `Var(1)` directly inside `LetPair`.
            inner = ObjTerm::Match {
                scrutinee: Box::new(ObjTerm::Var(1)),
                motive_arity: 0,
                ret_ty: Box::new(outer_ty.shift((outer_binders + base_extra) as isize, 0)),
                arms: vec![ObjMatchArm {
                    ctor_idx: 0,
                    field_count: k1,
                    body: inner,
                }],
            };
        }
        inner
    };

    if let Some(bf_idx) = borrow_idx {
        // Inside `obs`, `&rf` sits at `Var(0)`, so outer fields sit `1` deeper (`extra = 1`).
        let left_init_vals: Vec<ObjTerm> = left_to_outer
            .iter()
            .map(|&oi| read_outer_field(oinfo, oi, 1))
            .collect();
        let right_init_vals: Vec<ObjTerm> = right_to_outer
            .iter()
            .map(|&oi| read_outer_field(oinfo, oi, 2))
            .collect();
        let left_init = struct_build_obj(&lpath, linfo, left_init_vals);
        let right_init = struct_build_obj(&rpath, rinfo, right_init_vals);
        let obs = ObjTerm::let_in(
            left_mult,
            left_ty.shift((outer_binders + 1) as isize, 0),
            left_init,
            ObjTerm::let_in(
                right_mult,
                right_ty.shift((outer_binders + 2) as isize, 0),
                right_init,
                body.shift(outer_binders as isize, 3),
            ),
        );
        let cont = ObjTerm::let_pair(ObjTerm::Var(0), build_reassemble(true));
        let borrowed = ObjTerm::borrow(read_outer_field(oinfo, bf_idx, 0), obs, cont);
        return Ok(wrap_outer_destruct(oinfo, base, outer_ty, borrowed));
    }

    let left_init_vals: Vec<ObjTerm> = left_to_outer
        .iter()
        .map(|&oi| read_outer_field(oinfo, oi, 0))
        .collect();
    let right_init_vals: Vec<ObjTerm> = right_to_outer
        .iter()
        .map(|&oi| read_outer_field(oinfo, oi, 1))
        .collect();
    let left_init = struct_build_obj(&lpath, linfo, left_init_vals);
    let right_init = struct_build_obj(&rpath, rinfo, right_init_vals);
    let pair_call = ObjTerm::let_in(
        left_mult,
        left_ty.shift(outer_binders as isize, 0),
        left_init,
        ObjTerm::let_in(
            right_mult,
            right_ty.shift((outer_binders + 1) as isize, 0),
            right_init,
            body.shift(outer_binders as isize, 2),
        ),
    );
    let lp = ObjTerm::let_pair(pair_call, build_reassemble(false));
    Ok(wrap_outer_destruct(oinfo, base, outer_ty, lp))
}

#[inline(never)]
fn lower_ctor(
    data: &SchemaRef,
    ctor: &ObjCtorRef,
    type_args: &[ObjTerm],
    fields: &[ObjTerm],
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    let dpath = resolved_schema_path(data, "Ctor", ctx.caller)?.clone();
    let mut l_ta = Vec::with_capacity(type_args.len());
    for a in type_args {
        l_ta.push(lower_obj_term(a, ctx)?);
    }
    let mut l_fields = Vec::with_capacity(fields.len());
    for f in fields {
        l_fields.push(lower_obj_term(f, ctx)?);
    }
    match ctor {
        ObjCtorRef::ByName(cname) => {
            if let Some(dinfo) = ctx.data_schemas.get(&dpath) {
                check_opaque_access(ctx.caller, &dpath, dinfo.is_opaque, ctx.impl_deps)?;
                ctx.bundle_deps.push(dpath.clone());
                let Some(&resolved_idx) = dinfo.ctor_index.get(cname) else {
                    return Err(ObjError::UnknownCtor {
                        data: dpath,
                        ctor: cname.clone(),
                    });
                };
                Ok(ObjTerm::Ctor {
                    data: SchemaRef::final_at(0, dpath),
                    ctor: ObjCtorRef::ByIdx(resolved_idx),
                    type_args: l_ta,
                    fields: l_fields,
                })
            } else if let Some(sinfo) = ctx.struct_schemas.get(&dpath)
                && sinfo.is_nominal()
                && cname == "Mk"
            {
                check_opaque_access(ctx.caller, &dpath, sinfo.is_opaque, ctx.impl_deps)?;
                ctx.bundle_deps.push(dpath.clone());
                Ok(ObjTerm::Ctor {
                    data: SchemaRef::final_at(0, dpath),
                    ctor: ObjCtorRef::ByIdx(0),
                    type_args: l_ta,
                    fields: l_fields,
                })
            } else {
                Err(ObjError::NotADataSchema(dpath))
            }
        }
        ObjCtorRef::ByIdx(ctor_idx) => {
            if let Some(dinfo) = ctx.data_schemas.get(&dpath) {
                check_opaque_access(ctx.caller, &dpath, dinfo.is_opaque, ctx.impl_deps)?;
                ctx.bundle_deps.push(dpath.clone());
            } else if let Some(sinfo) = ctx.struct_schemas.get(&dpath)
                && sinfo.is_nominal()
            {
                check_opaque_access(ctx.caller, &dpath, sinfo.is_opaque, ctx.impl_deps)?;
                ctx.bundle_deps.push(dpath.clone());
            }
            Ok(ObjTerm::Ctor {
                data: SchemaRef::final_at(0, dpath),
                ctor: ObjCtorRef::ByIdx(*ctor_idx),
                type_args: l_ta,
                fields: l_fields,
            })
        }
    }
}

#[inline(never)]
fn lower_slot(sr: &SlotRef, ctx: &mut LowerCtx<'_, '_>) -> Result<ObjTerm, ObjError> {
    match sr {
        SlotRef::Final { depth: 0, path } => {
            if ctx.data_schemas.contains_key(path) {
                ctx.bundle_deps.push(path.clone());
                return Ok(ObjTerm::DataTy {
                    data: SchemaRef::final_at(0, path.clone()),
                    args: Vec::new(),
                });
            }
            if let Some(sinfo) = ctx.struct_schemas.get(path) {
                ctx.bundle_deps.push(path.clone());
                if sinfo.is_nominal() {
                    return Ok(ObjTerm::DataTy {
                        data: SchemaRef::final_at(0, path.clone()),
                        args: Vec::new(),
                    });
                }
                let struct_cost = ctx
                    .struct_node_counts
                    .get(path)
                    .copied()
                    .unwrap_or(sinfo.fields.len());
                ctx.charge(struct_cost)?;
                return Ok(ObjTerm::RecordTy(sinfo.fields.clone()));
            }
            Ok(ObjTerm::Slot(sr.clone()))
        }
        SlotRef::Prior { depth: 0, .. } => Ok(ObjTerm::Slot(sr.clone())),
        SlotRef::Final { depth, path } | SlotRef::Prior { depth, path } => {
            Err(ObjError::ExcessParentDepth {
                prefix: ctx.caller.clone(),
                depth: *depth,
                target: path.clone(),
            })
        }
        SlotRef::RootAnchored { path, .. } => Err(ObjError::EnvelopeDecode(format!(
            "unlowered RootAnchored slot reference '{}'",
            path.to_dotted()
        ))),
    }
}

#[inline(never)]
fn lower_record_val(
    fields: &[(String, ObjTerm)],
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    let mut out = Vec::with_capacity(fields.len());
    for (k, v) in fields {
        if !crate::path::is_valid_slot_segment(k) {
            return Err(ObjError::UnknownField {
                schema: ctx.caller.clone(),
                field: k.clone(),
            });
        }
        out.push((k.clone(), lower_obj_term(v, ctx)?));
    }
    Ok(ObjTerm::RecordVal(out))
}

#[inline(never)]
fn lower_compound(term: &ObjTerm, ctx: &mut LowerCtx<'_, '_>) -> Result<ObjTerm, ObjError> {
    // Dispatch each compound variant to a tiny `#[inline(never)]` leaf helper so debug stack
    // frames stay `<= 1.5 KiB/level` even for 256-deep wire `If`/`Pair`/`Borrow` trees (`R8-S2-04`)!
    match term {
        ObjTerm::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => lower_c_sigma(*fst_mult, fst_ty, snd_ty, ctx),
        ObjTerm::Pair {
            fst_mult,
            fst,
            snd,
            sigma_ty,
        } => lower_c_pair(*fst_mult, fst, snd, sigma_ty, ctx),
        ObjTerm::LetPair { pair, body } => lower_c_let_pair(pair, body, ctx),
        ObjTerm::If {
            cond,
            then_br,
            else_br,
        } => lower_c_if(cond, then_br, else_br, ctx),
        ObjTerm::PrimOp { op, args } => lower_c_primop(*op, args, ctx),
        ObjTerm::Eq { ty, lhs, rhs } => lower_c_eq(ty, lhs, rhs, ctx),
        ObjTerm::Refl { ty, val } => lower_c_refl(ty, val, ctx),
        ObjTerm::RecordTy(fs) => lower_c_record_ty(fs, ctx),
        ObjTerm::ArrayTy { len, elem_ty } => lower_c_array_ty(len, elem_ty, ctx),
        ObjTerm::DataTy { data, args } => lower_c_data_ty(data, args, ctx),
        ObjTerm::Match {
            scrutinee,
            motive_arity,
            ret_ty,
            arms,
        } => lower_c_match(scrutinee, *motive_arity, ret_ty, arms, ctx),
        ObjTerm::Rec {
            mult,
            index_params,
            arg_ty,
            ret_ty,
            body,
        } => lower_c_rec(*mult, index_params, arg_ty, ret_ty, body, ctx),
        ObjTerm::Borrow { target, obs, cont } => lower_c_borrow(target, obs, cont, ctx),
        ObjTerm::TryAlt { primary, fallback } => lower_c_try_alt(primary, fallback, ctx),
        _ => Ok(term.clone()),
    }
}

#[inline(never)]
fn lower_c_sigma(
    fst_mult: Usage,
    fst_ty: &ObjTerm,
    snd_ty: &ObjTerm,
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    Ok(ObjTerm::sigma(
        fst_mult,
        lower_obj_term(fst_ty, ctx)?,
        lower_obj_term(snd_ty, ctx)?,
    ))
}

#[inline(never)]
fn lower_c_pair(
    fst_mult: Usage,
    fst: &ObjTerm,
    snd: &ObjTerm,
    sigma_ty: &ObjTerm,
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    Ok(ObjTerm::pair(
        fst_mult,
        lower_obj_term(fst, ctx)?,
        lower_obj_term(snd, ctx)?,
        lower_obj_term(sigma_ty, ctx)?,
    ))
}

#[inline(never)]
fn lower_c_let_pair(
    pair: &ObjTerm,
    body: &ObjTerm,
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    Ok(ObjTerm::let_pair(
        lower_obj_term(pair, ctx)?,
        lower_obj_term(body, ctx)?,
    ))
}

#[inline(never)]
fn lower_c_if(
    cond: &ObjTerm,
    then_br: &ObjTerm,
    else_br: &ObjTerm,
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    Ok(ObjTerm::If {
        cond: Box::new(lower_obj_term(cond, ctx)?),
        then_br: Box::new(lower_obj_term(then_br, ctx)?),
        else_br: Box::new(lower_obj_term(else_br, ctx)?),
    })
}

#[inline(never)]
fn lower_c_primop(
    op: glam_kernel::PrimOp,
    args: &[ObjTerm],
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    let mut out = Vec::with_capacity(args.len());
    for a in args {
        out.push(lower_obj_term(a, ctx)?);
    }
    Ok(ObjTerm::prim(op, out))
}

#[inline(never)]
fn lower_c_eq(
    ty: &ObjTerm,
    lhs: &ObjTerm,
    rhs: &ObjTerm,
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    Ok(ObjTerm::eq(
        lower_obj_term(ty, ctx)?,
        lower_obj_term(lhs, ctx)?,
        lower_obj_term(rhs, ctx)?,
    ))
}

#[inline(never)]
fn lower_c_refl(
    ty: &ObjTerm,
    val: &ObjTerm,
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    Ok(ObjTerm::refl(
        lower_obj_term(ty, ctx)?,
        lower_obj_term(val, ctx)?,
    ))
}

#[inline(never)]
fn lower_c_record_ty(
    fs: &[(String, ObjTerm)],
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    let mut out = Vec::with_capacity(fs.len());
    for (k, v) in fs {
        if !crate::path::is_valid_slot_segment(k) {
            return Err(ObjError::UnknownField {
                schema: ctx.caller.clone(),
                field: k.clone(),
            });
        }
        out.push((k.clone(), lower_obj_term(v, ctx)?));
    }
    Ok(ObjTerm::RecordTy(out))
}

#[inline(never)]
fn lower_c_array_ty(
    len: &ObjTerm,
    elem_ty: &ObjTerm,
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    Ok(ObjTerm::array_ty(
        lower_obj_term(len, ctx)?,
        lower_obj_term(elem_ty, ctx)?,
    ))
}

#[inline(never)]
fn lower_c_data_ty(
    data: &SchemaRef,
    args: &[ObjTerm],
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    let dpath = resolved_schema_path(data, "DataTy", ctx.caller)?.clone();
    let mut out = Vec::with_capacity(args.len());
    for a in args {
        out.push(lower_obj_term(a, ctx)?);
    }
    Ok(ObjTerm::DataTy {
        data: SchemaRef::final_at(0, dpath),
        args: out,
    })
}

#[inline(never)]
fn lower_c_match(
    scrutinee: &ObjTerm,
    motive_arity: usize,
    ret_ty: &ObjTerm,
    arms: &[ObjMatchArm],
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    let s = lower_obj_term(scrutinee, ctx)?;
    let r = lower_obj_term(ret_ty, ctx)?;
    let mut la = Vec::with_capacity(arms.len());
    for a in arms {
        la.push(ObjMatchArm {
            ctor_idx: a.ctor_idx,
            field_count: a.field_count,
            body: lower_obj_term(&a.body, ctx)?,
        });
    }
    Ok(ObjTerm::Match {
        scrutinee: Box::new(s),
        motive_arity,
        ret_ty: Box::new(r),
        arms: la,
    })
}

#[inline(never)]
fn lower_c_rec(
    mult: Usage,
    index_params: &[(Usage, ObjTerm)],
    arg_ty: &ObjTerm,
    ret_ty: &ObjTerm,
    body: &ObjTerm,
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    let mut lip = Vec::with_capacity(index_params.len());
    for (im, ity) in index_params {
        lip.push((*im, lower_obj_term(ity, ctx)?));
    }
    Ok(ObjTerm::Rec {
        mult,
        index_params: lip,
        arg_ty: Box::new(lower_obj_term(arg_ty, ctx)?),
        ret_ty: Box::new(lower_obj_term(ret_ty, ctx)?),
        body: Box::new(lower_obj_term(body, ctx)?),
    })
}

#[inline(never)]
fn lower_c_borrow(
    target: &ObjTerm,
    obs: &ObjTerm,
    cont: &ObjTerm,
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    Ok(ObjTerm::borrow(
        lower_obj_term(target, ctx)?,
        lower_obj_term(obs, ctx)?,
        lower_obj_term(cont, ctx)?,
    ))
}

#[inline(never)]
fn lower_c_try_alt(
    primary: &ObjTerm,
    fallback: &ObjTerm,
    ctx: &mut LowerCtx<'_, '_>,
) -> Result<ObjTerm, ObjError> {
    Ok(ObjTerm::try_alt(
        lower_obj_term(primary, ctx)?,
        lower_obj_term(fallback, ctx)?,
    ))
}

fn extract_data_app_spine(
    term: &ObjTerm,
    data_schemas: &BTreeMap<SlotPath, RawDataInfo>,
) -> Option<(SlotPath, Vec<ObjTerm>)> {
    let mut args = Vec::new();
    let mut cur = term;
    while let ObjTerm::App { fun, arg } = cur {
        args.push((**arg).clone());
        cur = fun;
    }
    if let ObjTerm::Slot(SlotRef::Final { depth: 0, path }) = cur
        && let Some(info) = data_schemas.get(path)
        && (!info.params.is_empty() || !info.indices.is_empty())
    {
        args.reverse();
        return Some((path.clone(), args));
    }
    None
}

// ============================================================================
// Phase 6: Hashing & Layer `ImplHash` Computation
// ============================================================================

fn hash_interface(contract: &Term) -> InterfaceHash {
    let mut h = InterfaceHash::hasher();
    contract.encode(&mut h);
    InterfaceHash::from_digest(h.finish())
}

fn hash_data_decl(
    params: &[(Usage, Term)],
    indices: &[(Usage, Term)],
    ctors: &[CtorDecl],
    is_prop: bool,
    is_opaque: bool,
    mode: ResourceMode,
) -> (InterfaceHash, ImplHash) {
    let mut ih = InterfaceHash::hasher();
    let has_ext = is_prop || !indices.is_empty() || ctors.iter().any(|c| !c.ret_indices.is_empty());
    if !has_ext {
        ih.write_u8(0xDA)
            .write_bool(is_opaque)
            .write_u8(mode.tag())
            .write_usize(params.len());
        for (u, ty) in params {
            ih.write_u8(u.tag());
            ty.encode(&mut ih);
        }
        ih.write_usize(ctors.len());
        for c in ctors {
            ih.write_str(&c.name).write_usize(c.fields.len());
            for (u, ty) in &c.fields {
                ih.write_u8(u.tag());
                ty.encode(&mut ih);
            }
        }
    } else {
        ih.write_u8(0xDB)
            .write_bool(is_opaque)
            .write_u8(mode.tag())
            .write_bool(is_prop)
            .write_usize(params.len());
        for (u, ty) in params {
            ih.write_u8(u.tag());
            ty.encode(&mut ih);
        }
        ih.write_usize(indices.len());
        for (u, ty) in indices {
            ih.write_u8(u.tag());
            ty.encode(&mut ih);
        }
        ih.write_usize(ctors.len());
        for c in ctors {
            ih.write_str(&c.name).write_usize(c.fields.len());
            for (u, ty) in &c.fields {
                ih.write_u8(u.tag());
                ty.encode(&mut ih);
            }
            ih.write_usize(c.ret_indices.len());
            for r in &c.ret_indices {
                r.encode(&mut ih);
            }
        }
    }
    let d = ih.finish();
    (InterfaceHash::from_digest(d), ImplHash::from_digest(d))
}

fn hash_struct_decl(
    fields: &[(String, Term)],
    is_opaque: bool,
    mode: ResourceMode,
) -> (InterfaceHash, ImplHash) {
    let mut ih = InterfaceHash::hasher();
    ih.write_u8(0x57)
        .write_bool(is_opaque)
        .write_u8(mode.tag())
        .write_usize(fields.len());
    for (name, ty) in fields {
        ih.write_str(name);
        ty.encode(&mut ih);
    }
    let d = ih.finish();
    (InterfaceHash::from_digest(d), ImplHash::from_digest(d))
}

type LayerMap = BTreeMap<SlotPath, Vec<SlotLayer>>;

fn compute_layer_and_impl_hashes(
    terms: &BTreeMap<SlotPath, PendingTermSlot>,
    abstracts: &BTreeMap<SlotPath, Term>,
    iface_hashes: &BTreeMap<SlotPath, InterfaceHash>,
    data_schemas: &BTreeMap<SlotPath, ResolvedDataInfo>,
    struct_schemas: &BTreeMap<SlotPath, ResolvedStructInfo>,
) -> Result<(LayerMap, BTreeMap<SlotPath, ImplHash>), ObjError> {
    // Only build the kernel schema `Env` when at least one slot has `layers.len() > 1` (`H2-3.1`),
    // because `SlotLayer.prior_mult` is only used when elaborating multi-layer `prior` telescopes!
    // `R2H-HA-03`: strip all slot decls after registering inductives so each layer `k` computes
    // `prior_mult` under layer `k + 1`'s EXACT `ReadDep::Interface` / `ReadDep::Impl` footprint
    // (1-for-1 parity with `cache.rs::check_resolved`)!
    let base_schema_env = terms.values().any(|pt| pt.layers.len() > 1).then(|| {
        let mut env = build_mode_env(
            data_schemas,
            struct_schemas,
            abstracts.iter(),
            terms.iter().map(|(p, pt)| {
                let alias_body = if crate::infer::is_type_alias_contract(&pt.contract)
                    && !pt.layers.is_empty()
                {
                    Some(crate::infer::elaborate_pending_layers(p, &pt.layers))
                } else {
                    None
                };
                (p, &pt.contract, alias_body)
            }),
        );
        for p in abstracts.keys().chain(terms.keys()) {
            env.remove(&GlobalKey::slot(p.env_symbol()));
        }
        env
    });
    enum HashFrame<'a> {
        Enter(&'a SlotPath),
        Exit(&'a SlotPath),
    }

    let mut impl_out: BTreeMap<SlotPath, ImplHash> = BTreeMap::new();
    let mut layer_out: LayerMap = BTreeMap::new();
    let mut visiting: BTreeSet<SlotPath> = BTreeSet::new();
    let mut stack: Vec<HashFrame<'_>> = Vec::new();
    // `R3V-S2-02`: hoist `SlotDeclCache` (`Arc<Decl>` + cached `Vec<BuiltinId>`) across all slots
    // and layers so `elaborate_layers` + builtin scanning runs at most once per dependency slot!
    let mut prior_decl_cache = crate::cache::SlotDeclCache::default();

    // Iterative post-order DFS over the slot dependency DAG (`O(1)` Rust stack even for
    // 10,000+ chained slots, `R8-S2-04`) while preserving exact cycle & missing-dep errors!
    for root_p in terms.keys() {
        if impl_out.contains_key(root_p) {
            continue;
        }
        stack.push(HashFrame::Enter(root_p));
        while let Some(frame) = stack.pop() {
            match frame {
                HashFrame::Enter(path) => {
                    if impl_out.contains_key(path) {
                        continue;
                    }
                    if !visiting.insert(path.clone()) {
                        return Err(ObjError::SlotDependencyCycle(path.clone()));
                    }
                    stack.push(HashFrame::Exit(path));
                    let slot = &terms[path];
                    let mut child_deps: Vec<&SlotPath> = Vec::new();
                    for layer in &slot.layers {
                        let owned_sorted: Vec<ReadDep>;
                        let deps_slice: &[ReadDep] = if layer.deps.windows(2).all(|w| w[0] < w[1]) {
                            &layer.deps
                        } else {
                            let mut s = layer.deps.clone();
                            s.sort();
                            s.dedup();
                            owned_sorted = s;
                            &owned_sorted
                        };
                        for dep in deps_slice {
                            match dep {
                                ReadDep::Interface { path: dp, .. }
                                | ReadDep::Impl { path: dp, .. } => {
                                    if !iface_hashes.contains_key(dp) && !impl_out.contains_key(dp)
                                    {
                                        return Err(ObjError::MissingDependency {
                                            from: path.clone(),
                                            missing: dp.clone(),
                                        });
                                    }
                                    if let Some((key_ref, _)) = terms.get_key_value(dp) {
                                        if visiting.contains(key_ref) {
                                            return Err(ObjError::SlotDependencyCycle(
                                                key_ref.clone(),
                                            ));
                                        }
                                        if !impl_out.contains_key(key_ref) {
                                            child_deps.push(key_ref);
                                        }
                                    }
                                }
                                ReadDep::PriorInterface { .. }
                                | ReadDep::PriorImpl { .. }
                                | ReadDep::RootAnchored { .. } => {}
                            }
                        }
                    }
                    for dp in child_deps.into_iter().rev() {
                        stack.push(HashFrame::Enter(dp));
                    }
                }
                HashFrame::Exit(path) => {
                    visiting.remove(path);
                    if impl_out.contains_key(path) {
                        continue;
                    }
                    let slot = &terms[path];
                    let mut built_layers = Vec::with_capacity(slot.layers.len());
                    let mut prev_iface: Option<InterfaceHash> = None;
                    let mut prev_impl: Option<ImplHash> = None;
                    // `R3H-HC-03`: precompute prefix weights (incl. `l.deps.len()`) and accumulate
                    // lower-layer deps incrementally (`O(L * K)` instead of `O(L^2 * K)`), bounded
                    // by `MAX_PRIOR_ELAB_NODES`!
                    let layer_prefix_costs: Vec<usize> = if slot.layers.len() > 1 {
                        let mut pref = Vec::with_capacity(slot.layers.len() + 1);
                        pref.push(0usize);
                        let mut sum = 0usize;
                        for l in &slot.layers {
                            let lc = count_term_nodes_capped(&l.term, MAX_PRIOR_ELAB_NODES)
                                .saturating_add(count_term_nodes_capped(
                                    &l.contract,
                                    MAX_PRIOR_ELAB_NODES,
                                ))
                                .saturating_add(l.deps.len());
                            sum = sum.saturating_add(lc);
                            pref.push(sum);
                        }
                        pref
                    } else {
                        Vec::new()
                    };
                    let mut prior_elab_nodes: usize = 0;
                    let mut cum_prior_ifaces: HashSet<SlotPath> = HashSet::new();
                    let mut cum_prior_impls: HashSet<SlotPath> = HashSet::new();
                    let mut cum_seeded_up_to: usize = 0;

                    for (layer_idx, layer) in slot.layers.iter().enumerate() {
                        let layer_iface = hash_interface(&layer.contract);
                        let mut h = ImplHash::hasher();
                        h.write_digest(layer_iface.digest());
                        layer.term.encode(&mut h);
                        h.write_bool(layer.uses_prior);
                        if layer.uses_prior {
                            let Some(pih) = prev_iface else {
                                return Err(ObjError::PriorUndefined(path.clone()));
                            };
                            path.encode(&mut h);
                            h.write_digest(pih.digest());
                        }

                        let sorted_deps = if layer.deps.windows(2).all(|w| w[0] < w[1]) {
                            layer.deps.clone()
                        } else {
                            let mut s = layer.deps.clone();
                            s.sort();
                            s.dedup();
                            s
                        };
                        h.write_usize(sorted_deps.len());

                        for dep in &sorted_deps {
                            match dep {
                                ReadDep::Interface { path: dp, .. } => {
                                    let dep_ih =
                                        iface_hashes.get(dp).copied().ok_or_else(|| {
                                            ObjError::MissingDependency {
                                                from: path.clone(),
                                                missing: dp.clone(),
                                            }
                                        })?;
                                    h.write_u8(0);
                                    dp.encode(&mut h);
                                    h.write_digest(dep_ih.digest());
                                }
                                ReadDep::Impl { path: dp, .. } => {
                                    let dep_mh = if let Some(&cached) = impl_out.get(dp) {
                                        cached
                                    } else if let Some(&ih) = iface_hashes.get(dp) {
                                        ImplHash::from_digest(ih.digest())
                                    } else {
                                        return Err(ObjError::MissingDependency {
                                            from: path.clone(),
                                            missing: dp.clone(),
                                        });
                                    };
                                    h.write_u8(1);
                                    dp.encode(&mut h);
                                    h.write_digest(dep_mh.digest());
                                }
                                ReadDep::PriorInterface { path: dp, .. } => {
                                    if dp != path {
                                        return Err(ObjError::PriorUndefined(dp.clone()));
                                    }
                                    let Some(pih) = prev_iface else {
                                        return Err(ObjError::PriorUndefined(dp.clone()));
                                    };
                                    h.write_u8(2);
                                    dp.encode(&mut h);
                                    h.write_digest(pih.digest());
                                }
                                ReadDep::PriorImpl { path: dp, .. } => {
                                    if dp != path {
                                        return Err(ObjError::PriorUndefined(dp.clone()));
                                    }
                                    let Some(pmh) = prev_impl else {
                                        return Err(ObjError::PriorUndefined(dp.clone()));
                                    };
                                    h.write_u8(3);
                                    dp.encode(&mut h);
                                    h.write_digest(pmh.digest());
                                }
                                ReadDep::RootAnchored { path: dp, .. } => {
                                    return Err(ObjError::MissingDependency {
                                        from: path.clone(),
                                        missing: dp.clone(),
                                    });
                                }
                            }
                        }

                        // `R2H-HA-03`: compute `layers[layer_idx].prior_mult` in the exact
                        // dependency footprint seen by its consumer (`layers[layer_idx + 1]` when
                        // a cooperative wrapper sits above it, or `layers[layer_idx]` for the top
                        // layer), matching `cache.rs::check_resolved`, and hash `prior_mult.tag()`
                        // into `layer_impl`!
                        let prior_mult = if let Some(ref base_env) = base_schema_env
                            && slot.layers.len() > 1
                        {
                            let mut layer_env = base_env.clone();
                            let scope_idx = if layer_idx + 1 < slot.layers.len()
                                && slot.layers[layer_idx + 1].uses_prior
                            {
                                layer_idx + 1
                            } else {
                                layer_idx
                            };
                            let scope_layer = &slot.layers[scope_idx];
                            let transparent_prior = scope_layer.deps.iter().any(
                                |d| matches!(d, ReadDep::PriorImpl { path: bp, .. } if bp == path),
                            );
                            let mut impl_work: Vec<SlotPath> = Vec::new();
                            let mut visited_impls: HashSet<SlotPath> = HashSet::new();
                            let seed_dep =
                                |d: &ReadDep,
                                 env: &mut glam_kernel::Env,
                                 decl_cache: &mut crate::cache::SlotDeclCache,
                                 impl_work: &mut Vec<SlotPath>| {
                                    match d {
                                        ReadDep::Interface { path: dp, .. } => {
                                            if !visited_impls.contains(dp) {
                                                if let Some(ct) = abstracts.get(dp) {
                                                    decl_cache.insert_opaque(env, dp, ct);
                                                } else if let Some(pt) = terms.get(dp) {
                                                    decl_cache.insert_opaque(env, dp, &pt.contract);
                                                }
                                            }
                                        }
                                        ReadDep::Impl { path: dp, .. } => {
                                            impl_work.push(dp.clone());
                                        }
                                        _ => {}
                                    }
                                };
                            if transparent_prior {
                                prior_elab_nodes =
                                    prior_elab_nodes.saturating_add(layer_prefix_costs[scope_idx]);
                                if prior_elab_nodes > MAX_PRIOR_ELAB_NODES {
                                    return Err(ObjError::ResourceLimitExceeded(format!(
                                        "cumulative PriorImpl resolution exceeded limit ({MAX_PRIOR_ELAB_NODES} nodes) at '{}'",
                                        path
                                    )));
                                }
                                while cum_seeded_up_to < scope_idx {
                                    for ld in &slot.layers[cum_seeded_up_to].deps {
                                        match ld {
                                            ReadDep::Interface { path: dp, .. } => {
                                                cum_prior_ifaces.insert(dp.clone());
                                            }
                                            ReadDep::Impl { path: dp, .. } => {
                                                cum_prior_impls.insert(dp.clone());
                                            }
                                            _ => {}
                                        }
                                    }
                                    cum_seeded_up_to += 1;
                                }
                                for dp in &cum_prior_impls {
                                    impl_work.push(dp.clone());
                                }
                                for dp in &cum_prior_ifaces {
                                    if !visited_impls.contains(dp) {
                                        if let Some(ct) = abstracts.get(dp) {
                                            prior_decl_cache.insert_opaque(&mut layer_env, dp, ct);
                                        } else if let Some(pt) = terms.get(dp) {
                                            prior_decl_cache.insert_opaque(
                                                &mut layer_env,
                                                dp,
                                                &pt.contract,
                                            );
                                        }
                                    }
                                }
                            }
                            for nd in &scope_layer.deps {
                                seed_dep(nd, &mut layer_env, &mut prior_decl_cache, &mut impl_work);
                            }
                            while let Some(dp) = impl_work.pop() {
                                if !visited_impls.insert(dp.clone()) {
                                    continue;
                                }
                                if let Some(dlayers) = layer_out.get(&dp)
                                    && let Some(pt) = terms.get(&dp)
                                {
                                    for dl in dlayers {
                                        for sub in &dl.deps {
                                            match sub {
                                                ReadDep::Impl { path: sp, .. }
                                                    if !visited_impls.contains(sp) =>
                                                {
                                                    impl_work.push(sp.clone());
                                                }
                                                ReadDep::Interface { path: sp, .. }
                                                    if !visited_impls.contains(sp) =>
                                                {
                                                    if let Some(ct) = abstracts.get(sp) {
                                                        prior_decl_cache.insert_opaque(
                                                            &mut layer_env,
                                                            sp,
                                                            ct,
                                                        );
                                                    } else if let Some(spt) = terms.get(sp) {
                                                        prior_decl_cache.insert_opaque(
                                                            &mut layer_env,
                                                            sp,
                                                            &spt.contract,
                                                        );
                                                    }
                                                }
                                                _ => {}
                                            }
                                        }
                                    }
                                    prior_decl_cache.insert_transparent(
                                        &mut layer_env,
                                        &dp,
                                        &pt.contract,
                                        dlayers,
                                    );
                                } else if let Some(ct) = abstracts.get(&dp) {
                                    prior_decl_cache.insert_opaque(&mut layer_env, &dp, ct);
                                }
                            }
                            crate::infer::register_used_synthetic_records(
                                &mut layer_env,
                                &layer.contract,
                            );
                            crate::abelian::insert_used_proof_builtins(
                                &mut layer_env,
                                &layer.contract,
                            );
                            if glam_kernel::type_resource_mode(&layer_env, &layer.contract)
                                .is_substructural()
                            {
                                Usage::One
                            } else {
                                Usage::Many
                            }
                        } else {
                            Usage::Many
                        };
                        h.write_u8(prior_mult.tag());

                        let layer_impl = ImplHash::from_digest(h.finish());
                        let cum_impl = match prev_impl {
                            None => layer_impl,
                            Some(prev_c) => {
                                let mut ch = ImplHash::hasher();
                                ch.write_u8(0xff);
                                ch.write_digest(prev_c.digest());
                                ch.write_digest(layer_impl.digest());
                                ImplHash::from_digest(ch.finish())
                            }
                        };
                        built_layers.push(SlotLayer {
                            source_spec: layer.source_spec.clone(),
                            contract: layer.contract.clone(),
                            term: layer.term.clone(),
                            deps: sorted_deps,
                            uses_prior: layer.uses_prior,
                            prior_mult,
                            interface_hash: layer_iface,
                            impl_hash: layer_impl,
                        });
                        prev_iface = Some(layer_iface);
                        prev_impl = Some(cum_impl);
                    }

                    let final_impl = prev_impl.expect("at least one layer");
                    layer_out.insert(path.clone(), built_layers);
                    impl_out.insert(path.clone(), final_impl);
                }
            }
        }
    }

    Ok((layer_out, impl_out))
}
