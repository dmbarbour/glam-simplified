//! Unified prefix-object resolution, 7-form conflict lattice (including symmetric non-monotonic
//! `Remove` / `RemoveTree`), cooperative `prior` layer chaining, relative lexical `depth`,
//! prefix-object C3 inheritance (including open `:data` and `:struct` inheritance), and
//! elaboration of named `:ctor` / `:match` / `:with` down to `glam-kernel::Term`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use glam_hash::{CanonicalHasher, Digest, ImplHash, InterfaceHash, SpecHash};
use glam_kernel::{CtorDecl, MatchArm, ResourceMode, Term, Usage};

use crate::ObjError;
use crate::c3::{MappedSpec, linearize};
use crate::path::{EdgeMap, GlobalSlotRef, PathMap, SlotPath, parse_slot_symbol};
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
        ctors: Vec<CtorDecl>,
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

/// Fold a non-empty layer prefix `layers[0..=end]` into a QTT `Let`-telescope wiring
/// every `@prior.<path>` reference in layer `k` to the value of layer `k - 1`.
pub(crate) fn elaborate_layers(path: &SlotPath, layers: &[SlotLayer]) -> Term {
    debug_assert!(!layers.is_empty());
    let prior_sym = path.prior_symbol(0);
    if layers.len() == 1 {
        return layers[0].term.clone();
    }
    let mut acc = replace_global_with_var(&layers[layers.len() - 1].term, &prior_sym, 0);
    for k in (1..layers.len() - 1).rev() {
        let layer_body = replace_global_with_var(&layers[k].term, &prior_sym, 0);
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

pub(crate) fn replace_global_with_var(term: &Term, target: &str, depth: usize) -> Term {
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
        Term::Global(name) if name == target => Term::Var(depth),
        _ => term.map_children(&mut |binders, child| {
            replace_global_with_var(child, target, depth + binders)
        }),
    }
}

fn shift_vars(term: &Term, amount: usize, cutoff: usize) -> Term {
    if amount == 0 {
        return term.clone();
    }
    if matches!(term, Term::Let { .. }) {
        let mut frames = Vec::new();
        let mut cur = term;
        let mut c = cutoff;
        while let Term::Let {
            mult,
            ty,
            val,
            body,
        } = cur
        {
            frames.push((*mult, shift_vars(ty, amount, c), shift_vars(val, amount, c)));
            c += 1;
            cur = body;
        }
        let mut acc = shift_vars(cur, amount, c);
        for (mult, ty, val) in frames.into_iter().rev() {
            acc = Term::let_in(mult, ty, val, acc);
        }
        return acc;
    }
    match term {
        Term::Var(i) => {
            if *i >= cutoff {
                Term::Var(*i + amount)
            } else {
                Term::Var(*i)
            }
        }
        _ => term.map_children(&mut |binders, child| shift_vars(child, amount, cutoff + binders)),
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
    /// Canonical content digest of all active non-identity `EdgeMap` firewalls/remaps (MRO + Phase 2),
    /// surviving `AmbientGuard`s, and `BundleGuard`s so downstream mutant caches invalidate whenever
    /// any access-control or virtualization firewall changes without perturbing unrelated leaf edits (`R9-S5-01`).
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

/// Guard pairing a Phase-1/2 rewritten `@bundle:` instance path (`mapped_inst`) with its
/// pre-remap path (`orig_inst`) and ordered chain of `(proto_strip_prefix, target_prefix, refs_map)`
/// hops across Phase-1 and nested Phase-2 `LateBound` mounts (`R7-S2-02`, `R8-S2-03`, `R9-S2-01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BundleGuard {
    mapped_inst: SlotPath,
    orig_inst: SlotPath,
    hops: Vec<(Option<SlotPath>, SlotPath, PathMap)>,
}

impl BundleGuard {
    fn single(
        mapped_inst: SlotPath,
        orig_inst: SlotPath,
        target_prefix: SlotPath,
        refs_map: PathMap,
    ) -> Self {
        Self {
            mapped_inst,
            orig_inst,
            hops: vec![(None, target_prefix, refs_map)],
        }
    }

    fn resolve_member(&self, member_name: &str) -> Result<SlotPath, ObjError> {
        let mut cur = self.orig_inst.join(&SlotPath::single(member_name));
        for (idx, (strip_pfx, target_pfx, refs_pm)) in self.hops.iter().enumerate() {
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

    fn encode(&self, h: &mut CanonicalHasher) {
        self.mapped_inst.encode(h);
        self.orig_inst.encode(h);
        h.write_usize(self.hops.len());
        for (strip_pfx, target_pfx, refs_pm) in &self.hops {
            h.write_bool(strip_pfx.is_some());
            if let Some(sp) = strip_pfx {
                sp.encode(h);
            }
            target_pfx.encode(h);
            refs_pm.encode(h);
        }
    }

    /// Deterministic per-guard tag embedded in Phase-1/2 `@bundle:<T>|<Inst>#<id>` sentinels
    /// so colliding `mapped_inst` guards in one slot or across `LateBound` hops never overwrite
    /// or alias one another (`R10-S2-01`, `R10-S2-03`).
    fn id_hex(&self) -> String {
        let mut h = CanonicalHasher::new(b"glam-bundle-guard-id-v1");
        self.encode(&mut h);
        let d = h.finish();
        let bytes = d.as_bytes();
        let mut s = String::with_capacity(32);
        for b in &bytes[..16] {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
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

/// Preserved `(bundle_guards, ambient_guards)` per `(proto_prefix, clause_idx)` across
/// synthesized Phase-2 `local_spec`s (`R9-S2-01b`).
type LocalClauseGuardsMap = HashMap<(SlotPath, usize), (Vec<BundleGuard>, Vec<AmbientGuard>)>;

/// Preserved `LateBound` origin prefixes for synthesized `Extend` edges inside `local_spec`s (`R10-S2-01`).
/// Keyed by `(proto_prefix, clause_idx, is_replace, edge_idx)` so both `add_parents` and
/// `replace_parents` preserve `LateBound` prototype lineage across `local_spec` boundaries (`R13-S2-04`).
type LocalExtendLateTargetsMap = HashMap<(SlotPath, usize, bool, usize), SlotPath>;

/// Guard recording an ambient builtin global (`:Dir`, `:dir-empty`, etc.) that bypassed a
/// default-deny or remapping `EdgeMap.refs()` in Phase 1/2 so Phase 5 rejects it if the host
/// object shadows that ambient builtin name (`R8-S2-02`).
type AmbientGuard = (SlotPath, Vec<String>);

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
    /// Ambient-builtin firewall guards checked in Phase 5 against `all_known_slots` (`R8-S2-02`).
    ambient_guards: Vec<AmbientGuard>,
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
        contract: Term,
        deps: Vec<ReadDep>,
    },
    Default {
        contract: Option<Term>,
        body: SlotBody,
    },
    Introduce {
        contract: Term,
        body: SlotBody,
    },
    Override {
        contract: Option<Term>,
        body: SlotBody,
        uses_prior: bool,
    },
    Replace {
        contract: Term,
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

/// Typed parameter/field list paired with its read dependencies.
type TypedFieldsWithDeps = (Vec<(Usage, Term)>, Vec<ReadDep>);

/// Resolved `:data` header metadata (params + opacity + substructural mode + deps).
type DataHeaderWithDeps = (Vec<(Usage, Term)>, bool, ResourceMode, Vec<ReadDep>);

/// Fully resolved open `:data` schema metadata used during Phase 5 lowering.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedDataInfo {
    pub(crate) params: Vec<(Usage, Term)>,
    pub(crate) ctors: Vec<CtorDecl>,
    pub(crate) is_opaque: bool,
    pub(crate) mode: ResourceMode,
    pub(crate) impl_deps: BTreeSet<SlotPath>,
    ctor_index: BTreeMap<String, usize>,
}

/// Fully resolved open `:struct` schema metadata used during Phase 5 lowering.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedStructInfo {
    pub(crate) fields: Vec<(String, Term)>,
    pub(crate) is_opaque: bool,
    pub(crate) mode: ResourceMode,
    pub(crate) impl_deps: BTreeSet<SlotPath>,
    field_set: BTreeSet<String>,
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
    contract: Term,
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
    let mut resolved_abstracts: BTreeMap<SlotPath, (Term, Vec<ReadDep>)> = BTreeMap::new();
    let mut abstract_bundle_guards: BTreeMap<SlotPath, Vec<BundleGuard>> = BTreeMap::new();
    let mut resolved_terms: BTreeMap<SlotPath, PendingTermSlot> = BTreeMap::new();
    let mut data_headers: BTreeMap<SlotPath, DataHeaderWithDeps> = BTreeMap::new();
    let mut ctor_fields: BTreeMap<SlotPath, TypedFieldsWithDeps> = BTreeMap::new();
    let mut struct_headers: BTreeMap<SlotPath, (bool, ResourceMode)> = BTreeMap::new();
    let mut struct_fields: BTreeMap<SlotPath, (Term, Vec<ReadDep>)> = BTreeMap::new();
    let mut slot_provenance: BTreeMap<SlotPath, Digest> = BTreeMap::new();
    let mut surviving_ambient_guards: Vec<AmbientGuard> = Vec::new();

    for (path, stream) in &clauses_by_path {
        let (outcome, prov, amb_guards) = resolve_single_slot_clauses(path, stream, &ancestors)?;
        slot_provenance.insert(path.clone(), prov);
        surviving_ambient_guards.extend(amb_guards);
        match outcome {
            SlotOutcome::Removed => {}
            SlotOutcome::Abstract(contract, deps, guards) => {
                resolved_abstracts.insert(path.clone(), (contract, deps));
                if !guards.is_empty() {
                    abstract_bundle_guards.insert(path.clone(), guards);
                }
            }
            SlotOutcome::Term(pending) => {
                resolved_terms.insert(path.clone(), pending);
            }
            SlotOutcome::DataSchema(params, is_opaque, mode, deps) => {
                data_headers.insert(path.clone(), (params, is_opaque, mode, deps));
            }
            SlotOutcome::CtorField(fields, deps) => {
                ctor_fields.insert(path.clone(), (fields, deps));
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
    let mut raw_data_schemas: BTreeMap<SlotPath, ResolvedDataInfo> = BTreeMap::new();
    for (dpath, (params, is_opaque, mode, header_deps)) in data_headers {
        let mut ctors = Vec::new();
        let mut ctor_index = BTreeMap::new();
        let mut impl_deps: BTreeSet<SlotPath> = header_deps
            .iter()
            .filter_map(|d| match d {
                ReadDep::Impl { path, .. } => Some(path.clone()),
                _ => None,
            })
            .collect();
        for (cpath, (fields, fdeps)) in &ctor_fields {
            if cpath.parent().as_ref() == Some(&dpath)
                && let Some(cname) = cpath.leaf_name()
            {
                let idx = ctors.len();
                ctor_index.insert(cname.to_string(), idx);
                ctors.push(CtorDecl {
                    name: cname.to_string(),
                    fields: fields.clone(),
                });
                for d in fdeps {
                    if let ReadDep::Impl { path, .. } = d {
                        impl_deps.insert(path.clone());
                    }
                }
            }
        }
        raw_data_schemas.insert(
            dpath,
            ResolvedDataInfo {
                params,
                ctors,
                is_opaque,
                mode,
                impl_deps,
                ctor_index,
            },
        );
    }

    let mut raw_struct_schemas: BTreeMap<SlotPath, ResolvedStructInfo> = BTreeMap::new();
    for (spath, (is_opaque, mode)) in struct_headers {
        let mut fields = Vec::new();
        let mut field_set = BTreeSet::new();
        let mut impl_deps: BTreeSet<SlotPath> = BTreeSet::new();
        for (fpath, (fty, fdeps)) in &struct_fields {
            if fpath.parent().as_ref() == Some(&spath)
                && let Some(fname) = fpath.leaf_name()
            {
                field_set.insert(fname.to_string());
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
            ResolvedStructInfo {
                fields,
                is_opaque,
                mode,
                impl_deps,
                field_set,
            },
        );
    }

    // Record orphan `:ctor` / `:field` child paths (no owning header yet) + their referenced
    // type dependencies for scoped mutant cache soundness (`R12-S5-01`, `R13-S5-01`).
    let push_orphan_global_dep = |g: &str, dep_set: &mut BTreeSet<SlotPath>| {
        if let Some(rest) = g.strip_prefix("@bundle:") {
            let core = rest.split_once('#').map_or(rest, |(c, _)| c);
            if let Some((t_sym, i_sym)) = core.split_once('|') {
                if !t_sym.is_empty() {
                    dep_set.insert(SlotPath::from_dotted(t_sym));
                }
                if !i_sym.is_empty() {
                    dep_set.insert(SlotPath::from_dotted(i_sym));
                }
                return;
            }
        }
        let raw_name = g
            .strip_prefix("@new:")
            .or_else(|| g.strip_prefix("@with:"))
            .or_else(|| g.strip_prefix("@match:"))
            .or_else(|| g.strip_prefix("@ctor:"))
            .or_else(|| g.strip_prefix("@using:"))
            .or_else(|| g.strip_prefix("@bundle-var:"))
            .unwrap_or(g);
        if !raw_name.is_empty() {
            dep_set.insert(SlotPath::from_dotted(raw_name));
        }
    };
    let mut orphan_schema_deps: BTreeMap<SlotPath, Vec<SlotPath>> = BTreeMap::new();
    for (cpath, (fields, fdeps)) in &ctor_fields {
        if !cpath
            .parent()
            .is_some_and(|p| raw_data_schemas.contains_key(&p))
        {
            let mut dep_set: BTreeSet<SlotPath> = fdeps.iter().map(|d| d.path().clone()).collect();
            let mut globals = BTreeSet::new();
            for (_, fty) in fields {
                crate::infer::collect_term_globals(fty, &mut globals);
            }
            for g in globals {
                push_orphan_global_dep(&g, &mut dep_set);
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
            let mut globals = BTreeSet::new();
            crate::infer::collect_term_globals(fty, &mut globals);
            for g in globals {
                push_orphan_global_dep(&g, &mut dep_set);
            }
            orphan_schema_deps.insert(fpath.clone(), dep_set.into_iter().collect());
        }
    }

    // Phase 5: Lower high-level constructs (`@ctor`, `@match`, `@new`, `@with`,
    // `@using`/`@bundle` second-class trait bundles, Data/Struct type refs) down to pure `glam-kernel::Term`!
    let empty_traits: BTreeMap<SlotPath, TraitInfo> = BTreeMap::new();
    let all_known_slots: BTreeSet<SlotPath> = resolved_abstracts
        .keys()
        .chain(resolved_terms.keys())
        .chain(raw_data_schemas.keys())
        .chain(raw_struct_schemas.keys())
        .cloned()
        .collect();

    // Enforce default-deny / remapped `EdgeMap.refs()` firewalls against host root slots
    // shadowing ambient builtin names (`:Dir`, `:Cursor`, `:dir-empty`, etc., `R8-S2-02`)!
    for (amb_path, matched_prefix) in &surviving_ambient_guards {
        if all_known_slots.contains(amb_path) {
            return Err(ObjError::ForbiddenPath {
                path: amb_path.clone(),
                matched_prefix: matched_prefix.clone(),
                role: "reference",
            });
        }
    }

    // 5.1: Topologically lower non-nominal `:struct` field types bottom-up (O(V + E), rejecting
    // cyclic non-nominal structs with `SlotDependencyCycle` AND bounding cumulative expanded
    // `RecordTy` AST nodes against exponential DAG OOM bombs, `R2-S2-02`, `R6-S2-04`),
    // then lower nominal `:struct`s and `:data` schemas.
    let mut lowered_structs: BTreeMap<SlotPath, ResolvedStructInfo> = BTreeMap::new();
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
             out: &mut BTreeMap<SlotPath, ResolvedStructInfo>,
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
                                crate::infer::collect_term_globals(fty, &mut refs);
                            }
                            for g in refs.into_iter().rev() {
                                let raw_name = g
                                    .strip_prefix("@with:")
                                    .or_else(|| g.strip_prefix("@new:"))
                                    .unwrap_or(&g);
                                let dep = SlotPath::from_dotted(raw_name);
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
                                bundle_deps: &mut bdeps,
                                lowered_nodes: &mut total_struct_nodes,
                                object_lowered_nodes,
                            };
                            for (_, fty) in &mut info.fields {
                                *fty = lower_term(fty, &mut ctx)?;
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
                lowered_structs.insert(sp.clone(), info.clone());
            }
        }
        for (sp, info) in &raw_struct_schemas {
            if !info.is_nominal() {
                lower_non_nominal_iter(
                    sp,
                    &mut visited,
                    &mut visiting,
                    &mut lowered_structs,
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
                    struct_schemas: &lowered_structs,
                    struct_node_counts: &struct_node_counts,
                    traits: &empty_traits,
                    known_slots: &all_known_slots,
                    bundle_guards: &[],
                    bundle_deps: &mut bdeps,
                    lowered_nodes: &mut nodes,
                    object_lowered_nodes: &mut total_object_lowered_nodes,
                };
                for (_, fty) in &mut lowered.fields {
                    *fty = lower_term(fty, &mut ctx)?;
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
                lowered_structs.insert(sp.clone(), lowered);
            }
        }
    }

    let mut lowered_data = raw_data_schemas.clone();
    for (dp, info) in &mut lowered_data {
        let mut bdeps = Vec::new();
        let mut nodes = 0usize;
        let mut ctx = LowerCtx {
            caller: dp,
            impl_deps: &info.impl_deps,
            data_schemas: &raw_data_schemas,
            struct_schemas: &lowered_structs,
            struct_node_counts: &struct_node_counts,
            traits: &empty_traits,
            known_slots: &all_known_slots,
            bundle_guards: &[],
            bundle_deps: &mut bdeps,
            lowered_nodes: &mut nodes,
            object_lowered_nodes: &mut total_object_lowered_nodes,
        };
        for (_, pty) in &mut info.params {
            *pty = lower_term(pty, &mut ctx)?;
        }
        for ctor in &mut info.ctors {
            for (_, fty) in &mut ctor.fields {
                *fty = lower_term(fty, &mut ctx)?;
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

    // 5.2: Discover all second-class trait prefixes referenced by `@using:` / `@bundle:` / `@bundle-var:`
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
        &lowered_data,
        &lowered_structs,
        &struct_node_counts,
        &all_known_slots,
        &mut total_object_lowered_nodes,
    )?;

    // 5.3: Lower abstract and term contracts & bodies (enforcing subjective opacity + flattening trait bundles!).
    let mut lowered_abstracts: BTreeMap<SlotPath, Term> = BTreeMap::new();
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
            data_schemas: &lowered_data,
            struct_schemas: &lowered_structs,
            struct_node_counts: &struct_node_counts,
            traits: &traits,
            known_slots: &all_known_slots,
            bundle_guards: abs_guards,
            bundle_deps: &mut bdeps,
            lowered_nodes: &mut nodes,
            object_lowered_nodes: &mut total_object_lowered_nodes,
        };
        lowered_abstracts.insert(p.clone(), lower_term(&ct, &mut ctx)?);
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
        .filter(|(_, pt)| crate::infer::is_type_alias_contract(&pt.contract))
        .map(|(p, _)| p.clone())
        .collect();

    // Precompute lowered contracts of all abstract and term slots so callers referencing
    // a slot whose contract mentions a type alias automatically pull in `ReadDep::Impl(alias)`.
    let mut lowered_contracts: BTreeMap<SlotPath, Term> = lowered_abstracts.clone();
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
            data_schemas: &lowered_data,
            struct_schemas: &lowered_structs,
            struct_node_counts: &struct_node_counts,
            traits: &traits,
            known_slots: &all_known_slots,
            bundle_guards: &pt.contract_bundle_guards,
            bundle_deps: &mut bdeps,
            lowered_nodes: &mut nodes,
            object_lowered_nodes: &mut total_object_lowered_nodes,
        };
        lowered_contracts.insert(p.clone(), lower_term(&pt.contract, &mut ctx)?);
        if !bdeps.is_empty() {
            let entry = schema_ref_deps.entry(p.clone()).or_default();
            for d in bdeps {
                if &d != p {
                    entry.insert(d);
                }
            }
        }
    }

    let mut lowered_terms: BTreeMap<SlotPath, PendingTermSlot> = BTreeMap::new();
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
                    data_schemas: &lowered_data,
                    struct_schemas: &lowered_structs,
                    struct_node_counts: &struct_node_counts,
                    traits: &traits,
                    known_slots: &all_known_slots,
                    bundle_guards: &layer.contract_bundle_guards,
                    bundle_deps: &mut bundle_deps,
                    lowered_nodes: &mut nodes,
                    object_lowered_nodes: &mut total_object_lowered_nodes,
                };
                layer.contract = lower_term(&layer.contract, &mut ct_ctx)?;
            }
            let mut ctx = LowerCtx {
                caller: &p,
                impl_deps: &impl_deps,
                data_schemas: &lowered_data,
                struct_schemas: &lowered_structs,
                struct_node_counts: &struct_node_counts,
                traits: &traits,
                known_slots: &all_known_slots,
                bundle_guards: &layer.bundle_guards,
                bundle_deps: &mut bundle_deps,
                lowered_nodes: &mut nodes,
                object_lowered_nodes: &mut total_object_lowered_nodes,
            };
            layer.term = lower_term(&layer.term, &mut ctx)?;
            // Prune `ReadDep` entries pointing at `DataSchema`/`StructSchema` child markers
            // that were subsumed into their parent schema, replacing them with the parent schema dep.
            let mut norm_deps = Vec::with_capacity(layer.deps.len() + bundle_deps.len());
            for d in &layer.deps {
                let dp = d.path();
                if let Some(parent) = dp.parent()
                    && (lowered_data.contains_key(&parent) || lowered_structs.contains_key(&parent))
                    && !lowered_contracts.contains_key(dp)
                    && !lowered_data.contains_key(dp)
                    && !lowered_structs.contains_key(dp)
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
            let mut worklist: Vec<String> = Vec::new();
            let mut initial = BTreeSet::new();
            crate::infer::collect_term_globals(&layer.contract, &mut initial);
            crate::infer::collect_term_globals(&layer.term, &mut initial);
            for d in &norm_deps {
                // Do NOT seed `d.path()` itself for `PriorInterface`/`PriorImpl`: a cooperative
                // override reads `layers[idx - 1]`, NOT `final` `p` (`R4-S2-01`)!
                if !matches!(
                    d,
                    ReadDep::PriorInterface { .. } | ReadDep::PriorImpl { .. }
                ) {
                    initial.insert(d.path().to_dotted());
                }
                if let Some(dep_ct) = lowered_contracts.get(d.path()) {
                    crate::infer::collect_term_globals(dep_ct, &mut initial);
                }
            }
            worklist.extend(initial);
            let mut seen_globals: BTreeSet<String> = BTreeSet::new();
            while let Some(g) = worklist.pop() {
                if !seen_globals.insert(g.clone()) {
                    continue;
                }
                let gsp = SlotPath::from_dotted(&g);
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
                        crate::infer::collect_term_globals(alias_ct, &mut next);
                        worklist.extend(next);
                    }
                } else if let Some(dinfo) = lowered_data.get(&gsp) {
                    norm_deps.push(ReadDep::Interface {
                        depth: 0,
                        path: gsp,
                    });
                    let mut next = BTreeSet::new();
                    for (_, pty) in &dinfo.params {
                        crate::infer::collect_term_globals(pty, &mut next);
                    }
                    for c in &dinfo.ctors {
                        for (_, fty) in &c.fields {
                            crate::infer::collect_term_globals(fty, &mut next);
                        }
                    }
                    worklist.extend(next);
                } else if let Some(sinfo) = lowered_structs.get(&gsp) {
                    norm_deps.push(ReadDep::Interface {
                        depth: 0,
                        path: gsp,
                    });
                    let mut next = BTreeSet::new();
                    for (_, fty) in &sinfo.fields {
                        crate::infer::collect_term_globals(fty, &mut next);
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
                    crate::infer::collect_term_globals(ct, &mut next);
                    worklist.extend(next);
                }
            }
            norm_deps.sort();
            norm_deps.dedup();
            layer.deps = norm_deps;
        }
        lowered_terms.insert(p, pt);
    }

    // Phase 5.5: Synthesize erased implicit arguments (`:_`, `(:auto ...)`, omitted `:ctor` type-args)
    // AND lower `(:proj expr field)` on nominal `:opaque`/`:linear`/`:unique` `:struct`s!
    crate::infer::synthesize_object_implicits(
        &mut lowered_terms,
        &mut lowered_abstracts,
        &abstract_impl_deps,
        &lowered_data,
        &lowered_structs,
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
        let (ih, mh) = hash_data_decl(&info.params, &info.ctors, info.is_opaque, info.mode);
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
    // Compute deterministic `firewall_digest` over active non-identity `EdgeMap`s & surviving guards (`R9-S5-01`, `R10-S5-02`).
    let mut fh = CanonicalHasher::new(b"glam:resolved-firewall:v2");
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
    let mut sorted_amb: Vec<&AmbientGuard> = surviving_ambient_guards.iter().collect();
    sorted_amb.sort();
    sorted_amb.dedup();
    fh.write_usize(sorted_amb.len());
    for (sp, mp) in sorted_amb {
        sp.encode(&mut fh);
        fh.write_path(mp);
    }
    fh.write_usize(abstract_bundle_guards.len());
    for (sp, gs) in &abstract_bundle_guards {
        sp.encode(&mut fh);
        fh.write_usize(gs.len());
        for bg in gs {
            bg.encode(&mut fh);
        }
    }
    let term_bgs: Vec<(&SlotPath, &PendingTermSlot)> = lowered_terms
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
                ctors: info.ctors,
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

/// Resolve every non-prior `ReadDep` of a single clause against `raw_prefix` so shadowed user slot
/// references (`Cursor`, `Dir`, `array_get`) are distinguished from explicit ambient builtins
/// (`:Cursor`, `:Dir`, `:array_get`, which emit no `ReadDep`, `R7-S2-08`).
fn resolve_clause_dep_targets(deps: &[ReadDep], raw_prefix: &SlotPath) -> HashSet<SlotPath> {
    let mut out = HashSet::new();
    for d in deps {
        if !d.is_prior()
            && let Ok(abs) = SlotPath::resolve_relative(raw_prefix, d.depth(), d.path())
        {
            out.insert(abs);
        }
    }
    out
}

/// Capture `(mapped_inst, orig_inst, target_prefix, refs_map)` guards for every
/// `@bundle:<Trait>|<Inst>` in `term` whenever `edge_map.refs()` is non-identity (`R7-S2-02`, `R8-S2-03`).
fn collect_term_bundle_guards(
    term: &Term,
    raw_prefix: &SlotPath,
    target_prefix: &SlotPath,
    edge_map: &EdgeMap,
    out: &mut Vec<BundleGuard>,
) {
    if edge_map.refs().is_identity() {
        return;
    }
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        if let Term::Global(g) = cur
            && let Some(rest) = g.strip_prefix("@bundle:")
            && let Some((_, i_full)) = rest.split_once('|')
            && !i_full.contains('#')
            && let Some(GlobalSlotRef::Final { depth, path }) = parse_slot_symbol(i_full)
            && let Ok(orig_inst) = SlotPath::resolve_relative(raw_prefix, depth, &path)
            && let Ok(rel) = edge_map.refs().apply_dir_prefix(&orig_inst)
        {
            let mapped_inst = if target_prefix.is_empty() {
                rel
            } else {
                target_prefix.join(&rel)
            };
            out.push(BundleGuard::single(
                mapped_inst,
                orig_inst,
                target_prefix.clone(),
                edge_map.refs().clone(),
            ));
        }
        let _ = cur.try_visit_children(&mut |_, c| -> Result<(), ()> {
            stack.push(c);
            Ok(())
        });
    }
}

/// Capture ambient builtin globals (`:Dir`, `:dir-empty`, etc.) referenced under a non-identity
/// `EdgeMap.refs()` so Phase 5 rejects binding them to a host-shadowed root slot (`R8-S2-02`).
fn collect_term_ambient_guards(
    term: &Term,
    raw_prefix: &SlotPath,
    edge_map: &EdgeMap,
    defined_in_spec: &HashSet<SlotPath>,
    out: &mut Vec<AmbientGuard>,
) {
    if edge_map.refs().is_identity() {
        return;
    }
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        if let Term::Global(g) = cur
            && is_ambient_builtin_global(g)
        {
            let builtin_sp = SlotPath::from_dotted(g);
            let shadowed = SlotPath::resolve_relative(raw_prefix, 0, &builtin_sp)
                .ok()
                .is_some_and(|p| defined_in_spec.contains(&p));
            if !shadowed {
                match edge_map.refs().apply_leaf(&builtin_sp) {
                    Err(f) => out.push((builtin_sp, f.matched_prefix)),
                    Ok(mapped) if mapped != builtin_sp => {
                        let pfx = builtin_sp.0.clone();
                        out.push((builtin_sp, pfx));
                    }
                    Ok(_) => {}
                }
            }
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
        SlotBody::DataSchema { params, .. } => {
            for (_, ty) in params {
                collect_term_bundle_guards(ty, raw_prefix, target_prefix, edge_map, out);
            }
        }
        SlotBody::CtorField { fields, .. } => {
            for (_, ty) in fields {
                collect_term_bundle_guards(ty, raw_prefix, target_prefix, edge_map, out);
            }
        }
        SlotBody::StructField { field_ty, .. } => {
            collect_term_bundle_guards(field_ty, raw_prefix, target_prefix, edge_map, out);
        }
        SlotBody::StructSchema { .. } => {}
    }
}

fn collect_body_ambient_guards(
    body: &SlotBody,
    raw_prefix: &SlotPath,
    edge_map: &EdgeMap,
    defined_in_spec: &HashSet<SlotPath>,
    out: &mut Vec<AmbientGuard>,
) {
    if edge_map.refs().is_identity() {
        return;
    }
    match body {
        SlotBody::Term { term, .. } => {
            collect_term_ambient_guards(term, raw_prefix, edge_map, defined_in_spec, out);
        }
        SlotBody::DataSchema { params, .. } => {
            for (_, ty) in params {
                collect_term_ambient_guards(ty, raw_prefix, edge_map, defined_in_spec, out);
            }
        }
        SlotBody::CtorField { fields, .. } => {
            for (_, ty) in fields {
                collect_term_ambient_guards(ty, raw_prefix, edge_map, defined_in_spec, out);
            }
        }
        SlotBody::StructField { field_ty, .. } => {
            collect_term_ambient_guards(field_ty, raw_prefix, edge_map, defined_in_spec, out);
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
                        ambient_guards: Vec::new(),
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
                let mut ambient_guards = Vec::new();
                let clause_deps = resolve_clause_dep_targets(deps, raw_prefix);
                collect_term_bundle_guards(
                    contract,
                    raw_prefix,
                    &empty_target,
                    &ms.edge_map,
                    &mut bundle_guards,
                );
                collect_term_ambient_guards(
                    contract,
                    raw_prefix,
                    &ms.edge_map,
                    &clause_deps,
                    &mut ambient_guards,
                );
                let (m_ct, m_deps) = transform_term_and_deps(
                    contract,
                    deps,
                    raw_prefix,
                    &raw_full,
                    &mapped_path,
                    &ms.edge_map,
                    &clause_deps,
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
                        ambient_guards,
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
                let mut ambient_guards = Vec::new();
                let clause_deps = resolve_clause_dep_targets(body_deps(body), raw_prefix);
                if let Some(c) = contract {
                    collect_term_bundle_guards(
                        c,
                        raw_prefix,
                        &empty_target,
                        &ms.edge_map,
                        &mut bundle_guards,
                    );
                    collect_term_ambient_guards(
                        c,
                        raw_prefix,
                        &ms.edge_map,
                        &clause_deps,
                        &mut ambient_guards,
                    );
                }
                collect_body_bundle_guards(
                    body,
                    raw_prefix,
                    &empty_target,
                    &ms.edge_map,
                    &mut bundle_guards,
                );
                collect_body_ambient_guards(
                    body,
                    raw_prefix,
                    &ms.edge_map,
                    &clause_deps,
                    &mut ambient_guards,
                );
                let m_ct = match contract {
                    Some(c) => Some(transform_term_only(
                        c,
                        raw_prefix,
                        &raw_full,
                        &mapped_path,
                        &ms.edge_map,
                        &clause_deps,
                    )?),
                    None => None,
                };
                let m_body = transform_body(
                    body,
                    raw_prefix,
                    &raw_full,
                    &mapped_path,
                    &ms.edge_map,
                    &clause_deps,
                )?;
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
                        ambient_guards,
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
                let mut ambient_guards = Vec::new();
                let clause_deps = resolve_clause_dep_targets(body_deps(body), raw_prefix);
                collect_term_bundle_guards(
                    contract,
                    raw_prefix,
                    &empty_target,
                    &ms.edge_map,
                    &mut bundle_guards,
                );
                collect_term_ambient_guards(
                    contract,
                    raw_prefix,
                    &ms.edge_map,
                    &clause_deps,
                    &mut ambient_guards,
                );
                collect_body_bundle_guards(
                    body,
                    raw_prefix,
                    &empty_target,
                    &ms.edge_map,
                    &mut bundle_guards,
                );
                collect_body_ambient_guards(
                    body,
                    raw_prefix,
                    &ms.edge_map,
                    &clause_deps,
                    &mut ambient_guards,
                );
                let m_ct = transform_term_only(
                    contract,
                    raw_prefix,
                    &raw_full,
                    &mapped_path,
                    &ms.edge_map,
                    &clause_deps,
                )?;
                let m_body = transform_body(
                    body,
                    raw_prefix,
                    &raw_full,
                    &mapped_path,
                    &ms.edge_map,
                    &clause_deps,
                )?;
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
                        ambient_guards,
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
                let mut ambient_guards = Vec::new();
                let clause_deps = resolve_clause_dep_targets(body_deps(body), raw_prefix);
                if let Some(c) = contract {
                    collect_term_bundle_guards(
                        c,
                        raw_prefix,
                        &empty_target,
                        &ms.edge_map,
                        &mut bundle_guards,
                    );
                    collect_term_ambient_guards(
                        c,
                        raw_prefix,
                        &ms.edge_map,
                        &clause_deps,
                        &mut ambient_guards,
                    );
                }
                collect_body_bundle_guards(
                    body,
                    raw_prefix,
                    &empty_target,
                    &ms.edge_map,
                    &mut bundle_guards,
                );
                collect_body_ambient_guards(
                    body,
                    raw_prefix,
                    &ms.edge_map,
                    &clause_deps,
                    &mut ambient_guards,
                );
                let m_ct = match contract {
                    Some(c) => Some(transform_term_only(
                        c,
                        raw_prefix,
                        &raw_full,
                        &mapped_path,
                        &ms.edge_map,
                        &clause_deps,
                    )?),
                    None => None,
                };
                let m_body = transform_body(
                    body,
                    raw_prefix,
                    &raw_full,
                    &mapped_path,
                    &ms.edge_map,
                    &clause_deps,
                )?;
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
                        ambient_guards,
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
                let mut ambient_guards = Vec::new();
                let clause_deps = resolve_clause_dep_targets(body_deps(body), raw_prefix);
                collect_term_bundle_guards(
                    contract,
                    raw_prefix,
                    &empty_target,
                    &ms.edge_map,
                    &mut bundle_guards,
                );
                collect_term_ambient_guards(
                    contract,
                    raw_prefix,
                    &ms.edge_map,
                    &clause_deps,
                    &mut ambient_guards,
                );
                collect_body_bundle_guards(
                    body,
                    raw_prefix,
                    &empty_target,
                    &ms.edge_map,
                    &mut bundle_guards,
                );
                collect_body_ambient_guards(
                    body,
                    raw_prefix,
                    &ms.edge_map,
                    &clause_deps,
                    &mut ambient_guards,
                );
                let m_ct = transform_term_only(
                    contract,
                    raw_prefix,
                    &raw_full,
                    &mapped_path,
                    &ms.edge_map,
                    &clause_deps,
                )?;
                let m_body = transform_body(
                    body,
                    raw_prefix,
                    &raw_full,
                    &mapped_path,
                    &ms.edge_map,
                    &clause_deps,
                )?;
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
                        ambient_guards,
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
    defined_in_spec: &HashSet<SlotPath>,
) -> Result<SlotBody, ObjError> {
    match body {
        SlotBody::Term { term, deps } => {
            let (t, d) = transform_term_and_deps(
                term,
                deps,
                raw_prefix,
                raw_full,
                mapped_path,
                edge_map,
                defined_in_spec,
            )?;
            Ok(SlotBody::Term { term: t, deps: d })
        }
        SlotBody::DataSchema {
            params,
            is_opaque,
            mode,
            deps,
        } => {
            let mut m_params = Vec::with_capacity(params.len());
            for (u, ty) in params {
                m_params.push((
                    *u,
                    transform_term_only(
                        ty,
                        raw_prefix,
                        raw_full,
                        mapped_path,
                        edge_map,
                        defined_in_spec,
                    )?,
                ));
            }
            let m_deps = transform_deps(deps, raw_prefix, edge_map)?;
            Ok(SlotBody::DataSchema {
                params: m_params,
                is_opaque: *is_opaque,
                mode: *mode,
                deps: m_deps,
            })
        }
        SlotBody::CtorField { fields, deps } => {
            let mut m_fields = Vec::with_capacity(fields.len());
            for (u, ty) in fields {
                m_fields.push((
                    *u,
                    transform_term_only(
                        ty,
                        raw_prefix,
                        raw_full,
                        mapped_path,
                        edge_map,
                        defined_in_spec,
                    )?,
                ));
            }
            let m_deps = transform_deps(deps, raw_prefix, edge_map)?;
            Ok(SlotBody::CtorField {
                fields: m_fields,
                deps: m_deps,
            })
        }
        SlotBody::StructSchema { is_opaque, mode } => Ok(SlotBody::StructSchema {
            is_opaque: *is_opaque,
            mode: *mode,
        }),
        SlotBody::StructField { field_ty, deps } => {
            let m_ty = transform_term_only(
                field_ty,
                raw_prefix,
                raw_full,
                mapped_path,
                edge_map,
                defined_in_spec,
            )?;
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
    term: &Term,
    deps: &[ReadDep],
    raw_prefix: &SlotPath,
    raw_full: &SlotPath,
    mapped_path: &SlotPath,
    edge_map: &EdgeMap,
    defined_in_spec: &HashSet<SlotPath>,
) -> Result<(Term, Vec<ReadDep>), ObjError> {
    let mapped_deps = transform_deps(deps, raw_prefix, edge_map)?;
    let mapped_term = transform_term_only(
        term,
        raw_prefix,
        raw_full,
        mapped_path,
        edge_map,
        defined_in_spec,
    )?;
    Ok((mapped_term, mapped_deps))
}

/// Iterative `O(1)`-stack symbol mapper over `Term` (`Global`, `DataTy.name`, `Ctor.data_name`),
/// shared by Phase 1 (`transform_term_only`) and Phase 2 (`remount_local_term`) so deeply nested
/// terms (`256`-deep wire ASTs, etc.) never overflow debug stacks (`R8-S2-04`).
fn map_term_symbols<F>(root: &Term, mut map_sym: F) -> Result<Term, ObjError>
where
    F: FnMut(&str, bool) -> Result<String, ObjError>,
{
    enum Work<'a> {
        Enter(&'a Term),
        BuildPi(Usage),
        BuildLam(Usage),
        BuildApp,
        BuildLet(Usage),
        BuildSigma(Usage),
        BuildPair(Usage),
        BuildLetPair,
        BuildIf,
        BuildPrimOp(glam_kernel::PrimOp, usize),
        BuildEq,
        BuildRefl,
        BuildRecordTy(Vec<String>),
        BuildRecordVal(Vec<String>),
        BuildProj(String),
        BuildArrayTy,
        BuildLazyTy,
        BuildLazyVal,
        BuildForce,
        BuildIsFlat,
        BuildFlatProof,
        BuildDataTy(String, usize),
        BuildCtor(String, usize, usize, usize),
        BuildMatch(Vec<(usize, usize)>),
        BuildRec(Usage),
        BuildBorrowTy,
        BuildBorrow,
        BuildTryAlt,
    }

    let mut work: Vec<Work<'_>> = vec![Work::Enter(root)];
    let mut vals: Vec<Term> = Vec::new();

    while let Some(item) = work.pop() {
        match item {
            Work::Enter(t) => match t {
                Term::Type(_)
                | Term::Prop
                | Term::Var(_)
                | Term::UnitTy
                | Term::UnitVal
                | Term::BoolTy
                | Term::BoolVal(_)
                | Term::IntTy(_)
                | Term::IntVal(_, _)
                | Term::StrTy
                | Term::StrVal(_)
                | Term::BytesTy
                | Term::BytesVal(_) => vals.push(t.clone()),
                Term::Global(name) => vals.push(Term::Global(map_sym(name, false)?)),
                Term::Pi {
                    mult,
                    param_ty,
                    body_ty,
                } => {
                    work.push(Work::BuildPi(*mult));
                    work.push(Work::Enter(body_ty));
                    work.push(Work::Enter(param_ty));
                }
                Term::Lam {
                    mult,
                    param_ty,
                    body,
                } => {
                    work.push(Work::BuildLam(*mult));
                    work.push(Work::Enter(body));
                    work.push(Work::Enter(param_ty));
                }
                Term::App { fun, arg } => {
                    work.push(Work::BuildApp);
                    work.push(Work::Enter(arg));
                    work.push(Work::Enter(fun));
                }
                Term::Let {
                    mult,
                    ty,
                    val,
                    body,
                } => {
                    work.push(Work::BuildLet(*mult));
                    work.push(Work::Enter(body));
                    work.push(Work::Enter(val));
                    work.push(Work::Enter(ty));
                }
                Term::Sigma {
                    fst_mult,
                    fst_ty,
                    snd_ty,
                } => {
                    work.push(Work::BuildSigma(*fst_mult));
                    work.push(Work::Enter(snd_ty));
                    work.push(Work::Enter(fst_ty));
                }
                Term::Pair {
                    fst_mult,
                    fst,
                    snd,
                    sigma_ty,
                } => {
                    work.push(Work::BuildPair(*fst_mult));
                    work.push(Work::Enter(sigma_ty));
                    work.push(Work::Enter(snd));
                    work.push(Work::Enter(fst));
                }
                Term::LetPair { pair, body } => {
                    work.push(Work::BuildLetPair);
                    work.push(Work::Enter(body));
                    work.push(Work::Enter(pair));
                }
                Term::If {
                    cond,
                    then_br,
                    else_br,
                } => {
                    work.push(Work::BuildIf);
                    work.push(Work::Enter(else_br));
                    work.push(Work::Enter(then_br));
                    work.push(Work::Enter(cond));
                }
                Term::PrimOp { op, args } => {
                    work.push(Work::BuildPrimOp(*op, args.len()));
                    for a in args.iter().rev() {
                        work.push(Work::Enter(a));
                    }
                }
                Term::Eq { ty, lhs, rhs } => {
                    work.push(Work::BuildEq);
                    work.push(Work::Enter(rhs));
                    work.push(Work::Enter(lhs));
                    work.push(Work::Enter(ty));
                }
                Term::Refl { ty, val } => {
                    work.push(Work::BuildRefl);
                    work.push(Work::Enter(val));
                    work.push(Work::Enter(ty));
                }
                Term::RecordTy(fs) => {
                    let names: Vec<String> = fs.iter().map(|(k, _)| k.clone()).collect();
                    work.push(Work::BuildRecordTy(names));
                    for (_, v) in fs.iter().rev() {
                        work.push(Work::Enter(v));
                    }
                }
                Term::RecordVal(fs) => {
                    let names: Vec<String> = fs.iter().map(|(k, _)| k.clone()).collect();
                    work.push(Work::BuildRecordVal(names));
                    for (_, v) in fs.iter().rev() {
                        work.push(Work::Enter(v));
                    }
                }
                Term::Proj { expr, field } => {
                    work.push(Work::BuildProj(field.clone()));
                    work.push(Work::Enter(expr));
                }
                Term::ArrayTy { len, elem_ty } => {
                    work.push(Work::BuildArrayTy);
                    work.push(Work::Enter(elem_ty));
                    work.push(Work::Enter(len));
                }
                Term::LazyTy(inner) => {
                    work.push(Work::BuildLazyTy);
                    work.push(Work::Enter(inner));
                }
                Term::LazyVal(inner) => {
                    work.push(Work::BuildLazyVal);
                    work.push(Work::Enter(inner));
                }
                Term::Force(inner) => {
                    work.push(Work::BuildForce);
                    work.push(Work::Enter(inner));
                }
                Term::IsFlat(inner) => {
                    work.push(Work::BuildIsFlat);
                    work.push(Work::Enter(inner));
                }
                Term::FlatProof(inner) => {
                    work.push(Work::BuildFlatProof);
                    work.push(Work::Enter(inner));
                }
                Term::DataTy { name, args } => {
                    let m_name = map_sym(name, true)?;
                    work.push(Work::BuildDataTy(m_name, args.len()));
                    for a in args.iter().rev() {
                        work.push(Work::Enter(a));
                    }
                }
                Term::Ctor {
                    data_name,
                    ctor_idx,
                    type_args,
                    fields,
                } => {
                    let m_dn = if let Some((dp, cn)) = data_name.split_once("::") {
                        if !crate::path::is_valid_slot_segment(cn) {
                            return Err(ObjError::EnvelopeDecode(format!(
                                "invalid constructor segment in Ctor data_name: '{data_name}'"
                            )));
                        }
                        format!("{}::{cn}", map_sym(dp, true)?)
                    } else {
                        map_sym(data_name, true)?
                    };
                    work.push(Work::BuildCtor(
                        m_dn,
                        *ctor_idx,
                        type_args.len(),
                        fields.len(),
                    ));
                    for f in fields.iter().rev() {
                        work.push(Work::Enter(f));
                    }
                    for a in type_args.iter().rev() {
                        work.push(Work::Enter(a));
                    }
                }
                Term::Match {
                    scrutinee,
                    ret_ty,
                    arms,
                } => {
                    let meta: Vec<(usize, usize)> =
                        arms.iter().map(|a| (a.ctor_idx, a.field_count)).collect();
                    work.push(Work::BuildMatch(meta));
                    for a in arms.iter().rev() {
                        work.push(Work::Enter(&a.body));
                    }
                    work.push(Work::Enter(ret_ty));
                    work.push(Work::Enter(scrutinee));
                }
                Term::Rec {
                    mult,
                    arg_ty,
                    ret_ty,
                    body,
                } => {
                    work.push(Work::BuildRec(*mult));
                    work.push(Work::Enter(body));
                    work.push(Work::Enter(ret_ty));
                    work.push(Work::Enter(arg_ty));
                }
                Term::BorrowTy(inner) => {
                    work.push(Work::BuildBorrowTy);
                    work.push(Work::Enter(inner));
                }
                Term::Borrow { target, obs, cont } => {
                    work.push(Work::BuildBorrow);
                    work.push(Work::Enter(cont));
                    work.push(Work::Enter(obs));
                    work.push(Work::Enter(target));
                }
                Term::TryAlt { primary, fallback } => {
                    work.push(Work::BuildTryAlt);
                    work.push(Work::Enter(fallback));
                    work.push(Work::Enter(primary));
                }
            },
            Work::BuildPi(m) => {
                let b = vals.pop().unwrap();
                let p = vals.pop().unwrap();
                vals.push(Term::pi(m, p, b));
            }
            Work::BuildLam(m) => {
                let b = vals.pop().unwrap();
                let p = vals.pop().unwrap();
                vals.push(Term::lam(m, p, b));
            }
            Work::BuildApp => {
                let a = vals.pop().unwrap();
                let f = vals.pop().unwrap();
                vals.push(Term::app(f, a));
            }
            Work::BuildLet(m) => {
                let b = vals.pop().unwrap();
                let v = vals.pop().unwrap();
                let ty = vals.pop().unwrap();
                vals.push(Term::let_in(m, ty, v, b));
            }
            Work::BuildSigma(m) => {
                let s = vals.pop().unwrap();
                let f = vals.pop().unwrap();
                vals.push(Term::sigma(m, f, s));
            }
            Work::BuildPair(m) => {
                let st = vals.pop().unwrap();
                let s = vals.pop().unwrap();
                let f = vals.pop().unwrap();
                vals.push(Term::pair(m, f, s, st));
            }
            Work::BuildLetPair => {
                let b = vals.pop().unwrap();
                let p = vals.pop().unwrap();
                vals.push(Term::let_pair(p, b));
            }
            Work::BuildIf => {
                let e = vals.pop().unwrap();
                let t = vals.pop().unwrap();
                let c = vals.pop().unwrap();
                vals.push(Term::If {
                    cond: Box::new(c),
                    then_br: Box::new(t),
                    else_br: Box::new(e),
                });
            }
            Work::BuildPrimOp(op, n) => {
                let start = vals.len() - n;
                let args = vals.split_off(start);
                vals.push(Term::prim(op, args));
            }
            Work::BuildEq => {
                let r = vals.pop().unwrap();
                let l = vals.pop().unwrap();
                let ty = vals.pop().unwrap();
                vals.push(Term::eq(ty, l, r));
            }
            Work::BuildRefl => {
                let v = vals.pop().unwrap();
                let ty = vals.pop().unwrap();
                vals.push(Term::refl(ty, v));
            }
            Work::BuildRecordTy(names) => {
                let start = vals.len() - names.len();
                let vs = vals.split_off(start);
                vals.push(Term::RecordTy(names.into_iter().zip(vs).collect()));
            }
            Work::BuildRecordVal(names) => {
                let start = vals.len() - names.len();
                let vs = vals.split_off(start);
                vals.push(Term::RecordVal(names.into_iter().zip(vs).collect()));
            }
            Work::BuildProj(field) => {
                let e = vals.pop().unwrap();
                vals.push(Term::proj(e, field));
            }
            Work::BuildArrayTy => {
                let et = vals.pop().unwrap();
                let l = vals.pop().unwrap();
                vals.push(Term::array_ty(l, et));
            }
            Work::BuildLazyTy => {
                let i = vals.pop().unwrap();
                vals.push(Term::lazy_ty(i));
            }
            Work::BuildLazyVal => {
                let i = vals.pop().unwrap();
                vals.push(Term::lazy_val(i));
            }
            Work::BuildForce => {
                let i = vals.pop().unwrap();
                vals.push(Term::force(i));
            }
            Work::BuildIsFlat => {
                let i = vals.pop().unwrap();
                vals.push(Term::is_flat(i));
            }
            Work::BuildFlatProof => {
                let i = vals.pop().unwrap();
                vals.push(Term::flat_proof(i));
            }
            Work::BuildDataTy(name, n) => {
                let start = vals.len() - n;
                let args = vals.split_off(start);
                vals.push(Term::DataTy { name, args });
            }
            Work::BuildCtor(data_name, ctor_idx, n_ta, n_f) => {
                let f_start = vals.len() - n_f;
                let fields = vals.split_off(f_start);
                let ta_start = vals.len() - n_ta;
                let type_args = vals.split_off(ta_start);
                vals.push(Term::Ctor {
                    data_name,
                    ctor_idx,
                    type_args,
                    fields,
                });
            }
            Work::BuildMatch(meta) => {
                let a_start = vals.len() - meta.len();
                let bodies = vals.split_off(a_start);
                let ret_ty = vals.pop().unwrap();
                let scrutinee = vals.pop().unwrap();
                let arms = meta
                    .into_iter()
                    .zip(bodies)
                    .map(|((ctor_idx, field_count), body)| MatchArm {
                        ctor_idx,
                        field_count,
                        body,
                    })
                    .collect();
                vals.push(Term::Match {
                    scrutinee: Box::new(scrutinee),
                    ret_ty: Box::new(ret_ty),
                    arms,
                });
            }
            Work::BuildRec(mult) => {
                let body = vals.pop().unwrap();
                let ret_ty = vals.pop().unwrap();
                let arg_ty = vals.pop().unwrap();
                vals.push(Term::Rec {
                    mult,
                    arg_ty: Box::new(arg_ty),
                    ret_ty: Box::new(ret_ty),
                    body: Box::new(body),
                });
            }
            Work::BuildBorrowTy => {
                let i = vals.pop().unwrap();
                vals.push(Term::borrow_ty(i));
            }
            Work::BuildBorrow => {
                let cont = vals.pop().unwrap();
                let obs = vals.pop().unwrap();
                let target = vals.pop().unwrap();
                vals.push(Term::borrow(target, obs, cont));
            }
            Work::BuildTryAlt => {
                let fb = vals.pop().unwrap();
                let pr = vals.pop().unwrap();
                vals.push(Term::try_alt(pr, fb));
            }
        }
    }
    Ok(vals.pop().expect("map_term_symbols root"))
}

/// Resolve relative lexical `depth` against `raw_prefix` and apply `edge_map` to EVERY slot
/// reference inside `term` iteratively (`O(1)` stack, enforcing `apply_leaf` on concrete empty
/// paths and `apply_dir_prefix` only for `@using:`/`@bundle:`/`@bundle-var:` directory prefixes,
/// `R8-S2-01`, `R8-S2-04`).
fn transform_term_only(
    term: &Term,
    raw_prefix: &SlotPath,
    raw_full: &SlotPath,
    mapped_path: &SlotPath,
    edge_map: &EdgeMap,
    defined_in_spec: &HashSet<SlotPath>,
) -> Result<Term, ObjError> {
    let map_slot_ref = |is_prior: bool,
                        depth: usize,
                        rel: &SlotPath,
                        is_dir_prefix: bool|
     -> Result<String, ObjError> {
        let abs_in_spec = SlotPath::resolve_relative(raw_prefix, depth, rel).map_err(|_| {
            ObjError::ExcessParentDepth {
                prefix: raw_prefix.clone(),
                depth,
                target: rel.clone(),
            }
        })?;
        // Direct self-prior reference (`_foo` inside `foo`) maps straight to `mapped_path`.
        if is_prior && abs_in_spec == *raw_full {
            return Ok(mapped_path.prior_symbol(0));
        }
        let pm = if is_prior {
            edge_map.defs()
        } else {
            edge_map.refs()
        };
        let res = if is_dir_prefix {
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
        Ok(if is_prior {
            res.prior_symbol(0)
        } else {
            res.final_symbol(0)
        })
    };

    map_term_symbols(term, |name, is_data_head| {
        if is_data_head {
            if let Some(GlobalSlotRef::Final { depth, path }) = parse_slot_symbol(name) {
                return map_slot_ref(false, depth, &path, false);
            }
            return Err(ObjError::EnvelopeDecode(format!(
                "invalid or empty DataTy/Ctor target symbol: '{name}'"
            )));
        }
        if !is_data_head {
            for pfx in ["@match:", "@with:", "@new:"] {
                if let Some(rest) = name.strip_prefix(pfx) {
                    if let Some(GlobalSlotRef::Final { depth, path }) = parse_slot_symbol(rest) {
                        let mapped = map_slot_ref(false, depth, &path, false)?;
                        return Ok(format!("{pfx}{mapped}"));
                    }
                    return Err(ObjError::EnvelopeDecode(format!(
                        "malformed or empty sentinel target: '{name}'"
                    )));
                }
            }
            for pfx in ["@using:", "@bundle-var:"] {
                if let Some(rest) = name.strip_prefix(pfx) {
                    if let Some(GlobalSlotRef::Final { depth, path }) = parse_slot_symbol(rest) {
                        let mapped = map_slot_ref(false, depth, &path, true)?;
                        return Ok(format!("{pfx}{mapped}"));
                    }
                    return Err(ObjError::EnvelopeDecode(format!(
                        "malformed or empty sentinel target: '{name}'"
                    )));
                }
            }
            if let Some(rest) = name.strip_prefix("@bundle:") {
                let Some((t_sym, i_full)) = rest.split_once('|') else {
                    return Err(ObjError::EnvelopeDecode(format!(
                        "malformed @bundle sentinel: '{name}'"
                    )));
                };
                let (i_sym, existing_gid) = match i_full.split_once('#') {
                    Some((base, gid)) => (base, Some(gid)),
                    None => (i_full, None),
                };
                let mt = match parse_slot_symbol(t_sym) {
                    Some(GlobalSlotRef::Final { depth, path }) => {
                        map_slot_ref(false, depth, &path, true)?
                    }
                    _ => {
                        return Err(ObjError::EnvelopeDecode(format!(
                            "malformed or empty @bundle trait target: '{name}'"
                        )));
                    }
                };
                let mi = match parse_slot_symbol(i_sym) {
                    Some(GlobalSlotRef::Final { depth, path }) => {
                        map_slot_ref(false, depth, &path, true)?
                    }
                    _ => {
                        return Err(ObjError::EnvelopeDecode(format!(
                            "malformed or empty @bundle instance target: '{name}'"
                        )));
                    }
                };
                if let Some(gid) = existing_gid {
                    return Ok(format!("@bundle:{mt}|{mi}#{gid}"));
                }
                if !edge_map.refs().is_identity()
                    && let Some(GlobalSlotRef::Final { depth, path }) = parse_slot_symbol(i_sym)
                    && let Ok(orig_inst) = SlotPath::resolve_relative(raw_prefix, depth, &path)
                    && let Ok(mapped_inst) = edge_map.refs().apply_dir_prefix(&orig_inst)
                {
                    let bg = BundleGuard::single(
                        mapped_inst,
                        orig_inst,
                        SlotPath(Vec::new()),
                        edge_map.refs().clone(),
                    );
                    return Ok(format!("@bundle:{mt}|{mi}#{}", bg.id_hex()));
                }
                return Ok(format!("@bundle:{mt}|{mi}"));
            }
            if is_ambient_builtin_global(name) {
                let builtin_sp = SlotPath::from_dotted(name);
                if let Some(matched_prefix) = edge_map.refs().explicit_forbid_match(&builtin_sp) {
                    return Err(ObjError::ForbiddenPath {
                        path: builtin_sp,
                        matched_prefix,
                        role: "reference",
                    });
                }
                let abs_cand = SlotPath::resolve_relative(raw_prefix, 0, &builtin_sp).ok();
                let shadowed = abs_cand
                    .as_ref()
                    .is_some_and(|p| defined_in_spec.contains(p));
                if !shadowed {
                    return Ok(name.to_string());
                }
            }
        }
        if name == "@infer" || name == "@auto" {
            return Ok(name.to_string());
        }
        if let Some(gref) = parse_slot_symbol(name) {
            match gref {
                GlobalSlotRef::Final { depth, path } => map_slot_ref(false, depth, &path, false),
                GlobalSlotRef::Prior { depth, path } => map_slot_ref(true, depth, &path, false),
            }
        } else {
            Err(ObjError::EnvelopeDecode(format!(
                "invalid or malformed Global symbol: '{name}'"
            )))
        }
    })
}

/// Ambient kernel/eval builtins that are NOT object slots (never remapped by `PathMap`).
pub(crate) fn is_ambient_builtin_global(name: &str) -> bool {
    matches!(
        name,
        "Dir"
            | "Blob"
            | "Cursor"
            | "Obligation"
            | "dir_empty"
            | "dir_insert_blob"
            | "dir_insert_dir"
            | "dir_insert_lazy_blob"
            | "dir_tabulate_lazy"
            | "array_tabulate"
            | "array_map"
            | "array_reduce"
            | "array_scan"
            | "array_u32_to_bytes_le"
            | "array_get"
            | "array_set"
            | "array_len"
            | "for_range"
            | "for_range_lin"
            | "iterate_until"
            | "par_pair"
            | "bytes_concat"
            | "wrap_cycles"
            | "wrap_taint"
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
    // Preserved `BundleGuard`s and `AmbientGuard`s for synthesized `local_spec` clauses,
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

            let known_slots_now: BTreeSet<SlotPath> = clauses_by_path.keys().cloned().collect();
            let mut local_clauses = Vec::new();
            let mut pending_local_guards: Vec<(usize, Vec<BundleGuard>, Vec<AmbientGuard>)> =
                Vec::new();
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
                        Ok((SlotOutcome::Removed, _, _))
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
                                if !fc.bundle_guards.is_empty() || !fc.ambient_guards.is_empty() {
                                    pending_local_guards.push((
                                        local_clauses.len(),
                                        fc.bundle_guards.clone(),
                                        fc.ambient_guards.clone(),
                                    ));
                                }
                                local_clauses.push(SlotClause::new(
                                    rel_p.clone(),
                                    flat_clause_to_local_kind(&fc.kind, &prefix, &known_slots_now),
                                ));
                            }
                        }
                    }
                    FlatClauseKind::Replace { contract, body } if !has_parent_def => {
                        if !eff[0].bundle_guards.is_empty() || !eff[0].ambient_guards.is_empty() {
                            pending_local_guards.push((
                                local_clauses.len(),
                                eff[0].bundle_guards.clone(),
                                eff[0].ambient_guards.clone(),
                            ));
                        }
                        local_clauses.push(SlotClause::new(
                            rel_p.clone(),
                            flat_clause_to_local_kind(
                                &FlatClauseKind::Introduce {
                                    contract: contract.clone(),
                                    body: body.clone(),
                                },
                                &prefix,
                                &known_slots_now,
                            ),
                        ));
                        for fc in &eff[1..] {
                            if !fc.bundle_guards.is_empty() || !fc.ambient_guards.is_empty() {
                                pending_local_guards.push((
                                    local_clauses.len(),
                                    fc.bundle_guards.clone(),
                                    fc.ambient_guards.clone(),
                                ));
                            }
                            local_clauses.push(SlotClause::new(
                                rel_p.clone(),
                                flat_clause_to_local_kind(&fc.kind, &prefix, &known_slots_now),
                            ));
                        }
                    }
                    _ => {
                        for fc in eff {
                            if !fc.bundle_guards.is_empty() || !fc.ambient_guards.is_empty() {
                                pending_local_guards.push((
                                    local_clauses.len(),
                                    fc.bundle_guards.clone(),
                                    fc.ambient_guards.clone(),
                                ));
                            }
                            local_clauses.push(SlotClause::new(
                                rel_p.clone(),
                                flat_clause_to_local_kind(&fc.kind, &prefix, &known_slots_now),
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
                    Ok((SlotOutcome::Removed, _, _))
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
            let p_sh = store.insert(local_spec);
            synthesized_locals.insert(p_sh.clone());
            if !my_late_edges.is_empty() {
                prefix_late_edges.insert(prefix.clone(), my_late_edges);
            }
            for (cl_idx, bgs, ags) in pending_local_guards {
                local_clause_guards.insert((prefix.clone(), cl_idx), (bgs, ags));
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
                let clause_deps = match &cl.kind {
                    ClauseKind::Abstract { deps, .. } => {
                        resolve_clause_dep_targets(deps, raw_sub_prefix)
                    }
                    ClauseKind::Default { body, .. }
                    | ClauseKind::Introduce { body, .. }
                    | ClauseKind::Override { body, .. }
                    | ClauseKind::Replace { body, .. } => {
                        resolve_clause_dep_targets(body_deps(body), raw_sub_prefix)
                    }
                    ClauseKind::Remove | ClauseKind::RemoveTree | ClauseKind::Extend(_) => {
                        HashSet::new()
                    }
                };
                let mut bundle_guards = Vec::new();
                let mut ambient_guards = Vec::new();
                let mut prev_guard_map: HashMap<String, String> = HashMap::new();
                // Preserve Phase-1/2 `BundleGuard`s and `AmbientGuard`s carried by synthesized
                // `local_spec` clauses (remapping internal `mapped_inst` via `edge_map.refs()`
                // and appending this `LateBound` hop; keeping external `@root.` guards intact,
                // `R9-S2-01b`, `R10-S2-01`, `R10-S2-03`).
                if raw_sub_prefix.is_empty() {
                    for ppfx in proto_prefixes {
                        if let Some((prev_bgs, prev_ags)) =
                            local_clause_guards.get(&(ppfx.clone(), cl_idx))
                        {
                            for ag in prev_ags {
                                if !ambient_guards.contains(ag) {
                                    ambient_guards.push(ag.clone());
                                }
                            }
                            for prev_bg in prev_bgs {
                                let old_gid = prev_bg.id_hex();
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
                                    bg.mapped_inst = if target_prefix.is_empty() {
                                        remapped_dir
                                    } else {
                                        target_prefix.join(&remapped_dir)
                                    };
                                    if !edge_map.refs().is_identity() || !target_prefix.is_empty() {
                                        bg.hops.push((
                                            Some(ppfx.clone()),
                                            target_prefix.clone(),
                                            edge_map.refs().clone(),
                                        ));
                                    }
                                }
                                prev_guard_map.insert(old_gid, bg.id_hex());
                                if !bundle_guards.contains(&bg) {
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
                            collect_term_ambient_guards(
                                contract,
                                raw_sub_prefix,
                                edge_map,
                                &clause_deps,
                                &mut ambient_guards,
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
                                collect_term_ambient_guards(
                                    c,
                                    raw_sub_prefix,
                                    edge_map,
                                    &clause_deps,
                                    &mut ambient_guards,
                                );
                            }
                            collect_body_bundle_guards(
                                body,
                                raw_sub_prefix,
                                target_prefix,
                                edge_map,
                                &mut fresh_bgs,
                            );
                            collect_body_ambient_guards(
                                body,
                                raw_sub_prefix,
                                edge_map,
                                &clause_deps,
                                &mut ambient_guards,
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
                            collect_term_ambient_guards(
                                contract,
                                raw_sub_prefix,
                                edge_map,
                                &clause_deps,
                                &mut ambient_guards,
                            );
                            collect_body_bundle_guards(
                                body,
                                raw_sub_prefix,
                                target_prefix,
                                edge_map,
                                &mut fresh_bgs,
                            );
                            collect_body_ambient_guards(
                                body,
                                raw_sub_prefix,
                                edge_map,
                                &clause_deps,
                                &mut ambient_guards,
                            );
                        }
                        ClauseKind::Remove | ClauseKind::RemoveTree | ClauseKind::Extend(_) => {}
                    }
                    for fbg in fresh_bgs {
                        if !bundle_guards.contains(&fbg) {
                            bundle_guards.push(fbg);
                        }
                    }
                }
                let mounted_kind = remount_local_clause_kind(
                    &cl.kind,
                    raw_sub_prefix,
                    target_prefix,
                    edge_map,
                    &clause_deps,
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
                    ambient_guards,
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
                        ambient_guards: Vec::new(),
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
                        ambient_guards: Vec::new(),
                    },
                );
            }
        }
    }
}

/// Convert a host-level `FlatClauseKind` under `prefix` into a relative `ClauseKind`
/// where any internal reference to `prefix` or `prefix.*` becomes `@local` / `@local.*`
/// (enabling open self-recursion when inherited by another prefix `Q`!).
fn flat_clause_to_local_kind(
    kind: &FlatClauseKind,
    prefix: &SlotPath,
    known_slots: &BTreeSet<SlotPath>,
) -> ClauseKind {
    match kind {
        FlatClauseKind::Abstract { contract, deps } => ClauseKind::Abstract {
            contract: relativize_term(contract, prefix, known_slots),
            deps: relativize_deps(deps, prefix),
        },
        FlatClauseKind::Default { contract, body } => ClauseKind::Default {
            contract: contract
                .as_ref()
                .map(|c| relativize_term(c, prefix, known_slots)),
            body: relativize_body(body, prefix, known_slots),
        },
        FlatClauseKind::Introduce { contract, body } => ClauseKind::Introduce {
            contract: relativize_term(contract, prefix, known_slots),
            body: relativize_body(body, prefix, known_slots),
        },
        FlatClauseKind::Override {
            contract,
            body,
            uses_prior,
        } => ClauseKind::Override {
            contract: contract
                .as_ref()
                .map(|c| relativize_term(c, prefix, known_slots)),
            body: relativize_body(body, prefix, known_slots),
            uses_prior: *uses_prior,
        },
        FlatClauseKind::Replace { contract, body } => ClauseKind::Replace {
            contract: relativize_term(contract, prefix, known_slots),
            body: relativize_body(body, prefix, known_slots),
        },
        FlatClauseKind::Remove => ClauseKind::Remove,
    }
}

fn relativize_body(
    body: &SlotBody,
    prefix: &SlotPath,
    known_slots: &BTreeSet<SlotPath>,
) -> SlotBody {
    match body {
        SlotBody::Term { term, deps } => SlotBody::Term {
            term: relativize_term(term, prefix, known_slots),
            deps: relativize_deps(deps, prefix),
        },
        SlotBody::DataSchema {
            params,
            is_opaque,
            mode,
            deps,
        } => SlotBody::DataSchema {
            params: params
                .iter()
                .map(|(u, ty)| (*u, relativize_term(ty, prefix, known_slots)))
                .collect(),
            is_opaque: *is_opaque,
            mode: *mode,
            deps: relativize_deps(deps, prefix),
        },
        SlotBody::CtorField { fields, deps } => SlotBody::CtorField {
            fields: fields
                .iter()
                .map(|(u, ty)| (*u, relativize_term(ty, prefix, known_slots)))
                .collect(),
            deps: relativize_deps(deps, prefix),
        },
        SlotBody::StructSchema { is_opaque, mode } => SlotBody::StructSchema {
            is_opaque: *is_opaque,
            mode: *mode,
        },
        SlotBody::StructField { field_ty, deps } => SlotBody::StructField {
            field_ty: relativize_term(field_ty, prefix, known_slots),
            deps: relativize_deps(deps, prefix),
        },
    }
}

fn relativize_sym(sym: &str, prefix: &SlotPath, known_slots: &BTreeSet<SlotPath>) -> String {
    for pfx in ["@match:", "@with:", "@new:", "@using:", "@bundle-var:"] {
        if let Some(rest) = sym.strip_prefix(pfx) {
            return format!("{pfx}{}", relativize_sym(rest, prefix, known_slots));
        }
    }
    if let Some(rest) = sym.strip_prefix("@bundle:")
        && let Some((t_sym, i_full)) = rest.split_once('|')
    {
        let (i_sym, gid_opt) = match i_full.split_once('#') {
            Some((base, gid)) => (base, Some(gid)),
            None => (i_full, None),
        };
        let rt = relativize_sym(t_sym, prefix, known_slots);
        let ri = relativize_sym(i_sym, prefix, known_slots);
        return match gid_opt {
            Some(gid) => format!("@bundle:{rt}|{ri}#{gid}"),
            None => format!("@bundle:{rt}|{ri}"),
        };
    }
    if is_ambient_builtin_global(sym) && !known_slots.contains(&SlotPath::from_dotted(sym)) {
        return sym.to_string();
    }
    if let Some(gref) = parse_slot_symbol(sym) {
        match gref {
            GlobalSlotRef::Final { depth: 0, path } => {
                if let Some(sub) = path.strip_prefix(prefix) {
                    return sub.final_symbol(0);
                }
                return format!("@root.{sym}");
            }
            GlobalSlotRef::Prior { depth: 0, path } => {
                if let Some(sub) = path.strip_prefix(prefix) {
                    return sub.prior_symbol(0);
                }
                return format!("@root.{sym}");
            }
            _ => return format!("@root.{sym}"),
        }
    }
    sym.to_string()
}

fn relativize_term(term: &Term, prefix: &SlotPath, known_slots: &BTreeSet<SlotPath>) -> Term {
    if matches!(term, Term::Let { .. }) {
        let mut frames = Vec::new();
        let mut cur = term;
        while let Term::Let {
            mult,
            ty,
            val,
            body,
        } = cur
        {
            frames.push((
                *mult,
                relativize_term(ty, prefix, known_slots),
                relativize_term(val, prefix, known_slots),
            ));
            cur = body;
        }
        let mut acc = relativize_term(cur, prefix, known_slots);
        for (mult, ty, val) in frames.into_iter().rev() {
            acc = Term::let_in(mult, ty, val, acc);
        }
        return acc;
    }
    match term {
        Term::Global(name) => Term::Global(relativize_sym(name, prefix, known_slots)),
        Term::DataTy { name, args } => Term::DataTy {
            name: relativize_sym(name, prefix, known_slots),
            args: args
                .iter()
                .map(|a| relativize_term(a, prefix, known_slots))
                .collect(),
        },
        Term::Ctor {
            data_name,
            ctor_idx,
            type_args,
            fields,
        } => {
            let new_dn = if let Some((dp, cn)) = data_name.split_once("::") {
                format!("{}::{cn}", relativize_sym(dp, prefix, known_slots))
            } else {
                relativize_sym(data_name, prefix, known_slots)
            };
            Term::Ctor {
                data_name: new_dn,
                ctor_idx: *ctor_idx,
                type_args: type_args
                    .iter()
                    .map(|a| relativize_term(a, prefix, known_slots))
                    .collect(),
                fields: fields
                    .iter()
                    .map(|f| relativize_term(f, prefix, known_slots))
                    .collect(),
            }
        }
        _ => term.map_children(&mut |_, child| relativize_term(child, prefix, known_slots)),
    }
}

fn relativize_deps(deps: &[ReadDep], prefix: &SlotPath) -> Vec<ReadDep> {
    deps.iter()
        .map(|d| {
            if d.depth() == 0 {
                if let Some(sub) = d.path().strip_prefix(prefix) {
                    return d.with_depth_and_path(0, sub);
                }
                let mut segs = vec!["@root".to_string()];
                segs.extend(d.path().0.iter().cloned());
                return d.with_depth_and_path(0, SlotPath(segs));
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
    defined_in_spec: &HashSet<SlotPath>,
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
                defined_in_spec,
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
                    defined_in_spec,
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
                defined_in_spec,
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
                defined_in_spec,
                allow_root_anchor,
                prev_guard_map,
            )?,
            body: remount_local_body(
                body,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                defined_in_spec,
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
                    defined_in_spec,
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
                defined_in_spec,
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
                defined_in_spec,
                allow_root_anchor,
                prev_guard_map,
            )?,
            body: remount_local_body(
                body,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                defined_in_spec,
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
    defined_in_spec: &HashSet<SlotPath>,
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
                defined_in_spec,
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
                        defined_in_spec,
                        allow_root_anchor,
                        prev_guard_map,
                    )?,
                ));
            }
            Ok(SlotBody::DataSchema {
                params: mp,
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
        SlotBody::CtorField { fields, deps } => {
            let mut mf = Vec::with_capacity(fields.len());
            for (u, ty) in fields {
                mf.push((
                    *u,
                    remount_local_term(
                        ty,
                        raw_sub_prefix,
                        target_prefix,
                        edge_map,
                        defined_in_spec,
                        allow_root_anchor,
                        prev_guard_map,
                    )?,
                ));
            }
            Ok(SlotBody::CtorField {
                fields: mf,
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
                defined_in_spec,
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

#[allow(clippy::too_many_arguments)]
fn remount_local_sym(
    sym: &str,
    raw_sub_prefix: &SlotPath,
    target_prefix: &SlotPath,
    edge_map: &EdgeMap,
    defined_in_spec: &HashSet<SlotPath>,
    allow_root_anchor: bool,
    is_dir_prefix: bool,
    skip_ambient: bool,
    prev_guard_map: &HashMap<String, String>,
) -> Result<String, ObjError> {
    if !skip_ambient {
        for pfx in ["@match:", "@with:", "@new:"] {
            if let Some(rest) = sym.strip_prefix(pfx) {
                return Ok(format!(
                    "{pfx}{}",
                    remount_local_sym(
                        rest,
                        raw_sub_prefix,
                        target_prefix,
                        edge_map,
                        defined_in_spec,
                        allow_root_anchor,
                        false,
                        true,
                        prev_guard_map,
                    )?
                ));
            }
        }
        for pfx in ["@using:", "@bundle-var:"] {
            if let Some(rest) = sym.strip_prefix(pfx) {
                return Ok(format!(
                    "{pfx}{}",
                    remount_local_sym(
                        rest,
                        raw_sub_prefix,
                        target_prefix,
                        edge_map,
                        defined_in_spec,
                        allow_root_anchor,
                        true,
                        true,
                        prev_guard_map,
                    )?
                ));
            }
        }
        if let Some(rest) = sym.strip_prefix("@bundle:") {
            let Some((t_sym, i_full)) = rest.split_once('|') else {
                return Err(ObjError::EnvelopeDecode(format!(
                    "malformed @bundle sentinel: '{sym}'"
                )));
            };
            let (i_sym, old_gid_opt) = match i_full.split_once('#') {
                Some((base, gid)) => (base, Some(gid)),
                None => (i_full, None),
            };
            let mt = remount_local_sym(
                t_sym,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                defined_in_spec,
                allow_root_anchor,
                true,
                true,
                prev_guard_map,
            )?;
            let mi = remount_local_sym(
                i_sym,
                raw_sub_prefix,
                target_prefix,
                edge_map,
                defined_in_spec,
                allow_root_anchor,
                true,
                true,
                prev_guard_map,
            )?;
            if let Some(old_gid) = old_gid_opt {
                let gid = prev_guard_map
                    .get(old_gid)
                    .map(String::as_str)
                    .unwrap_or(old_gid);
                return Ok(format!("@bundle:{mt}|{mi}#{gid}"));
            }
            if !edge_map.refs().is_identity()
                && let Some(GlobalSlotRef::Final { depth, path }) = parse_slot_symbol(i_sym)
                && let Ok(orig_inst) = SlotPath::resolve_relative(raw_sub_prefix, depth, &path)
                && let Ok(rel) = edge_map.refs().apply_dir_prefix(&orig_inst)
            {
                let mapped_inst = if target_prefix.is_empty() {
                    rel
                } else {
                    target_prefix.join(&rel)
                };
                let bg = BundleGuard::single(
                    mapped_inst,
                    orig_inst,
                    target_prefix.clone(),
                    edge_map.refs().clone(),
                );
                return Ok(format!("@bundle:{mt}|{mi}#{}", bg.id_hex()));
            }
            return Ok(format!("@bundle:{mt}|{mi}"));
        }
    }
    if let Some(anchored) = sym.strip_prefix("@root.") {
        if !allow_root_anchor {
            return Err(ObjError::ExcessParentDepth {
                prefix: raw_sub_prefix.clone(),
                depth: raw_sub_prefix.0.len() + 1,
                target: SlotPath::from_dotted(anchored),
            });
        }
        return Ok(anchored.to_string());
    }
    if sym == "@root" {
        if !allow_root_anchor {
            return Err(ObjError::ExcessParentDepth {
                prefix: raw_sub_prefix.clone(),
                depth: raw_sub_prefix.0.len() + 1,
                target: SlotPath::single("@root"),
            });
        }
        return Ok(".".to_string());
    }
    // Never bypass `EdgeMap.refs()` firewalls via ambient builtin names for directory sentinels
    // (`@using:`, `@bundle:`, `@match:`, `@with:`, `@new:`) or wire `DataTy`/`Ctor` heads (`R9-S2-02`)!
    if !skip_ambient && !is_dir_prefix && is_ambient_builtin_global(sym) {
        let builtin_sp = SlotPath::from_dotted(sym);
        if let Some(matched_prefix) = edge_map.refs().explicit_forbid_match(&builtin_sp) {
            return Err(ObjError::ForbiddenPath {
                path: builtin_sp,
                matched_prefix,
                role: "reference",
            });
        }
        let abs_cand = SlotPath::resolve_relative(raw_sub_prefix, 0, &builtin_sp).ok();
        let shadowed = abs_cand
            .as_ref()
            .is_some_and(|p| defined_in_spec.contains(p));
        if !shadowed {
            return Ok(sym.to_string());
        }
    }
    if let Some(gref) = parse_slot_symbol(sym) {
        let (is_prior, depth, path) = match gref {
            GlobalSlotRef::Final { depth, path } => (false, depth, path),
            GlobalSlotRef::Prior { depth, path } => (true, depth, path),
        };
        // Strictly uphold Inverted Access Control: `depth > raw_sub_prefix.len()` is always
        // `ExcessParentDepth` (R2-S2-03, no escape hatch into enclosing host!).
        let abs_in_sub =
            SlotPath::resolve_relative(raw_sub_prefix, depth, &path).map_err(|_| {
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
        if crate::path::has_reserved_segment(&mapped.0) {
            return Err(ObjError::ForbiddenPath {
                path: abs_in_sub,
                matched_prefix: mapped.0,
                role: "reserved-segment",
            });
        }
        let full = target_prefix.join(&mapped);
        return Ok(if is_prior {
            full.prior_symbol(0)
        } else {
            full.final_symbol(0)
        });
    }
    if !skip_ambient && (sym == "@infer" || sym == "@auto") {
        return Ok(sym.to_string());
    }
    Err(ObjError::EnvelopeDecode(format!(
        "invalid or empty sentinel/data symbol: '{sym}'"
    )))
}

fn remount_local_term(
    term: &Term,
    raw_sub_prefix: &SlotPath,
    target_prefix: &SlotPath,
    edge_map: &EdgeMap,
    defined_in_spec: &HashSet<SlotPath>,
    allow_root_anchor: bool,
    prev_guard_map: &HashMap<String, String>,
) -> Result<Term, ObjError> {
    map_term_symbols(term, |sym, is_data_head| {
        remount_local_sym(
            sym,
            raw_sub_prefix,
            target_prefix,
            edge_map,
            defined_in_spec,
            allow_root_anchor,
            false,
            is_data_head,
            prev_guard_map,
        )
    })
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
        if d.path().0.first().map(String::as_str) == Some("@root") {
            if !allow_root_anchor {
                return Err(ObjError::ExcessParentDepth {
                    prefix: raw_sub_prefix.clone(),
                    depth: raw_sub_prefix.0.len() + 1,
                    target: d.path().clone(),
                });
            }
            let orig = SlotPath(d.path().0[1..].to_vec());
            out.push(d.with_depth_and_path(0, orig));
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

pub(crate) struct PendingLayer {
    source_spec: SpecHash,
    pub(crate) contract: Term,
    pub(crate) term: Term,
    pub(crate) deps: Vec<ReadDep>,
    pub(crate) uses_prior: bool,
    pub(crate) bundle_guards: Vec<BundleGuard>,
    pub(crate) contract_bundle_guards: Vec<BundleGuard>,
    ambient_guards: Vec<AmbientGuard>,
}

pub(crate) struct PendingTermSlot {
    pub(crate) contract: Term,
    pub(crate) layers: Vec<PendingLayer>,
    contract_replaced: bool,
    contract_bundle_guards: Vec<BundleGuard>,
}

enum SlotOutcome {
    Removed,
    Abstract(Term, Vec<ReadDep>, Vec<BundleGuard>),
    Term(PendingTermSlot),
    DataSchema(Vec<(Usage, Term)>, bool, ResourceMode, Vec<ReadDep>),
    CtorField(Vec<(Usage, Term)>, Vec<ReadDep>),
    StructSchema(bool, ResourceMode),
    StructField(Term, Vec<ReadDep>),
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
    match (a, b) {
        (BranchAction::Abstract, BranchAction::Removed)
        | (BranchAction::Removed, BranchAction::Abstract) => true,
        (BranchAction::Abstract, _) | (_, BranchAction::Abstract) => false,
        (BranchAction::Cooperative, BranchAction::Cooperative)
        | (BranchAction::Removed, BranchAction::Removed) => false,
        _ => true,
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

/// Return indices in `history` of maximal causal ancestors of `cl` (clauses strictly preceding
/// `cl` in causal order that are not superseded by any later causal ancestor of `cl`, `R7-S2-07`).
fn maximal_causal_ancestors(
    history: &[(usize, BranchAction, Option<Term>, bool)],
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

type ActiveBranch = (MappedSpec, BranchAction, Option<Term>, (usize, usize));

/// True iff `branch_src` has a destructive (`Exclusive`/`Removed`) causal ancestor in `history`
/// that is NOT also a causal ancestor of `other_src` (`R12-S2-02b`): prevents a branch that
/// removed/replaced the base and then applied a cooperative `@prior` override from silently
/// dropping an incomparable sibling's cooperative override in one C3 order!
fn has_unshared_destructive(
    branch_src: &MappedSpec,
    other_src: &MappedSpec,
    history: &[(usize, BranchAction, Option<Term>, bool)],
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
    history: &[(usize, BranchAction, Option<Term>, bool)],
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
) -> Option<(Term, Term)> {
    for (i, (src_i, _, c_i, _)) in active_branches.iter().enumerate() {
        let Some(ci) = c_i else {
            continue;
        };
        for (src_j, _, c_j, _) in &active_branches[i + 1..] {
            let Some(cj) = c_j else {
                continue;
            };
            if ci != cj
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
    history: &[(usize, BranchAction, Option<Term>, bool)],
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
    history: &[(usize, BranchAction, Option<Term>, bool)],
    clauses: &[FlatClause],
    ancestors: &AncestorMap,
) -> Option<(Term, Term)> {
    for (idx_a, &hi) in max_ancs.iter().enumerate() {
        let (ci, _, ref ct_i, _) = history[hi];
        let Some(ti) = ct_i else {
            continue;
        };
        let src_i = &clauses[ci].source;
        for &hj in &max_ancs[idx_a + 1..] {
            let (cj, _, ref ct_j, _) = history[hj];
            let Some(tj) = ct_j else {
                continue;
            };
            let src_j = &clauses[cj].source;
            if ti != tj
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
fn extract_contract_deps(contract: &Term, body: &SlotBody) -> Vec<ReadDep> {
    let deps = body_deps(body);
    if deps.is_empty() {
        return Vec::new();
    }
    let mut ct_globals = BTreeSet::new();
    crate::infer::collect_term_globals(contract, &mut ct_globals);
    if ct_globals.is_empty() {
        return Vec::new();
    }
    let mut ct_paths: BTreeSet<SlotPath> = BTreeSet::new();
    for g in &ct_globals {
        if let Some(rest) = g
            .strip_prefix("@new:")
            .or_else(|| g.strip_prefix("@with:"))
            .or_else(|| g.strip_prefix("@match:"))
        {
            if !rest.is_empty() {
                ct_paths.insert(SlotPath::from_dotted(rest));
            }
        } else if let Some((dpart, _)) = g.split_once("::") {
            if !dpart.is_empty() {
                ct_paths.insert(SlotPath::from_dotted(dpart));
            }
        } else if !g.starts_with('@') && !g.starts_with('^') && !g.is_empty() {
            ct_paths.insert(SlotPath::from_dotted(g));
        }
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
) -> Result<(SlotOutcome, Digest, Vec<AmbientGuard>), ObjError> {
    let mut ever_declared = false;
    let mut currently_removed = false;
    let mut strong_introducers: Vec<MappedSpec> = Vec::new();
    let mut contract: Option<Term> = None;
    let mut contract_bundle_guards: Vec<BundleGuard> = Vec::new();
    let mut contract_ambient_guards: Vec<AmbientGuard> = Vec::new();
    let mut contract_deps: Vec<ReadDep> = Vec::new();
    let mut active_layers: Vec<PendingLayer> = Vec::new();
    let mut active_data_schema: Option<DataHeaderWithDeps> = None;
    let mut active_ctor_field: Option<TypedFieldsWithDeps> = None;
    let mut active_struct_schema: Option<(bool, ResourceMode)> = None;
    let mut active_struct_field: Option<(Term, Vec<ReadDep>)> = None;
    let mut active_schema_ambient_guards: Vec<AmbientGuard> = Vec::new();
    let mut is_default_only = false;
    let mut active_branches: Vec<ActiveBranch> = Vec::new();
    // `(cl_idx, action, causal_contract, has_concrete_term_at_point)`
    let mut history: Vec<(usize, BranchAction, Option<Term>, bool)> =
        Vec::with_capacity(clauses.len());
    let mut pending_conflict: Option<(SpecHash, SpecHash)> = None;
    // Unresolved ancestor conflicts/contract mismatches swallowed by a non-`Replace`/non-`Remove`
    // clause (`(owner, a, b)`): cleared ONLY when a descendant `Replace` or `Remove` supersedes `owner`
    // (`R10-S5-03`, `R11-S2-03`, `R12-S2-02`).
    let mut latched_conflicts: Vec<(MappedSpec, SpecHash, SpecHash)> = Vec::new();
    let mut latched_contract_mismatches: Vec<(MappedSpec, Term, Term)> = Vec::new();
    let mut pending_ambiguous: Option<(SpecHash, SpecHash)> = None;
    let mut pending_contract_mismatch: Option<(Term, Term)> = None;
    let mut contract_replaced = false;

    let backfill_untyped_layers =
        |layers: &mut [PendingLayer], new_c: &Term, c_bguards: &[BundleGuard]| {
            for l in layers.iter_mut() {
                l.contract = new_c.clone();
                l.contract_bundle_guards = c_bguards.to_vec();
            }
        };

    let clear_concrete = |layers: &mut Vec<PendingLayer>,
                          ds: &mut Option<DataHeaderWithDeps>,
                          cf: &mut Option<TypedFieldsWithDeps>,
                          ss: &mut Option<(bool, ResourceMode)>,
                          sf: &mut Option<(Term, Vec<ReadDep>)>,
                          sag: &mut Vec<AmbientGuard>| {
        layers.clear();
        *ds = None;
        *cf = None;
        *ss = None;
        *sf = None;
        sag.clear();
    };

    for (cl_idx, cl) in clauses.iter().enumerate() {
        let max_ancs = maximal_causal_ancestors(&history, clauses, cl, ancestors);
        let anc_contract =
            |max_ancs: &[usize],
             history: &[(usize, BranchAction, Option<Term>, bool)]|
             -> Option<Term> { max_ancs.iter().find_map(|&hi| history[hi].2.clone()) };
        let anc_has_concrete = max_ancs.iter().any(|&hi| history[hi].3);
        let check_anc_contract = |new_c: &Term,
                                  max_ancs: &[usize],
                                  history: &[(usize, BranchAction, Option<Term>, bool)]|
         -> Result<(), ObjError> {
            for &hi in max_ancs {
                if let Some(anc_c) = &history[hi].2
                    && anc_c != new_c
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
                        contract_bundle_guards = cl.bundle_guards.clone();
                        contract_ambient_guards = cl.ambient_guards.clone();
                        contract_deps = deps.clone();
                    }
                    active_branches.push((
                        cl.source.clone(),
                        BranchAction::Abstract,
                        Some(c.clone()),
                        cl.order,
                    ));
                } else if let Some(existing_c) = &contract {
                    if existing_c != c && !has_incomparable {
                        return Err(ObjError::OverrideContractMismatch {
                            path: path.clone(),
                            expected: Box::new(existing_c.clone()),
                            found: Box::new(c.clone()),
                        });
                    }
                    if has_incomp_removed_conflict.is_none() {
                        for d in deps {
                            if !contract_deps.contains(d) {
                                contract_deps.push(d.clone());
                            }
                        }
                    }
                    active_branches.push((
                        cl.source.clone(),
                        BranchAction::Abstract,
                        Some(c.clone()),
                        cl.order,
                    ));
                } else {
                    contract = Some(c.clone());
                    contract_bundle_guards = cl.bundle_guards.clone();
                    contract_ambient_guards = cl.ambient_guards.clone();
                    contract_deps = deps.clone();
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
                    Some(c.clone()),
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
                let causal_c = c.clone().or_else(|| anc_contract(&max_ancs, &history));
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
                        contract_bundle_guards = cl.bundle_guards.clone();
                        contract_ambient_guards = cl.ambient_guards.clone();
                        contract_deps = extract_contract_deps(ct, body);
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
                            &mut active_schema_ambient_guards,
                        );
                        apply_body(
                            body,
                            cl.source.spec.clone(),
                            ct.clone(),
                            false,
                            &cl.bundle_guards,
                            &contract_bundle_guards,
                            &cl.ambient_guards,
                            &mut active_layers,
                            &mut active_data_schema,
                            &mut active_ctor_field,
                            &mut active_struct_schema,
                            &mut active_struct_field,
                            &mut active_schema_ambient_guards,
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
                        if existing_c != ct && !has_incomparable {
                            return Err(ObjError::OverrideContractMismatch {
                                path: path.clone(),
                                expected: Box::new(existing_c.clone()),
                                found: Box::new(ct.clone()),
                            });
                        }
                        if has_incomp_conflict.is_none() {
                            for d in cdeps {
                                if !contract_deps.contains(&d) {
                                    contract_deps.push(d);
                                }
                            }
                        }
                    } else {
                        contract = Some(ct.clone());
                        contract_bundle_guards = cl.bundle_guards.clone();
                        contract_ambient_guards = cl.ambient_guards.clone();
                        contract_deps = cdeps;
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
                        &mut active_schema_ambient_guards,
                    );
                    apply_body(
                        body,
                        cl.source.spec.clone(),
                        contract.clone().unwrap_or(Term::Type(0)),
                        false,
                        &cl.bundle_guards,
                        &contract_bundle_guards,
                        &cl.ambient_guards,
                        &mut active_layers,
                        &mut active_data_schema,
                        &mut active_ctor_field,
                        &mut active_struct_schema,
                        &mut active_struct_field,
                        &mut active_schema_ambient_guards,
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
                    && existing_c != c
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
                    contract_deps = intro_cdeps;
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
                        if !contract_deps.contains(&d) {
                            contract_deps.push(d);
                        }
                    }
                }
                strong_introducers.push(cl.source.clone());
                ever_declared = true;
                contract = Some(c.clone());
                contract_bundle_guards = cl.bundle_guards.clone();
                contract_ambient_guards = cl.ambient_guards.clone();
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
                    &mut active_schema_ambient_guards,
                );
                apply_body(
                    body,
                    cl.source.spec.clone(),
                    c.clone(),
                    false,
                    &cl.bundle_guards,
                    &contract_bundle_guards,
                    &cl.ambient_guards,
                    &mut active_layers,
                    &mut active_data_schema,
                    &mut active_ctor_field,
                    &mut active_struct_schema,
                    &mut active_struct_field,
                    &mut active_schema_ambient_guards,
                );
                history.push((
                    cl_idx,
                    BranchAction::Exclusive,
                    Some(c.clone()),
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
                let causal_c = c.clone().or_else(|| anc_contract(&max_ancs, &history));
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
                            causal_c.clone(),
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
                    if let Some(existing_c) = &contract
                        && existing_c != new_c
                        && active_branches.is_empty()
                    {
                        return Err(ObjError::OverrideContractMismatch {
                            path: path.clone(),
                            expected: Box::new(existing_c.clone()),
                            found: Box::new(new_c.clone()),
                        });
                    }
                    if contract.is_none() {
                        backfill_untyped_layers(&mut active_layers, new_c, &cl.bundle_guards);
                    }
                    for d in extract_contract_deps(new_c, body) {
                        if !contract_deps.contains(&d) {
                            contract_deps.push(d);
                        }
                    }
                    contract = Some(new_c.clone());
                    contract_bundle_guards = cl.bundle_guards.clone();
                    contract_ambient_guards = cl.ambient_guards.clone();
                }

                // Re-evaluate live-frontier conflicts & contract mismatches symmetrically after
                // pruning superseded ancestors (`R11-S2-03`, `R12-S2-02`)!
                active_branches.push((cl.source.clone(), cur_action, causal_c.clone(), cl.order));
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
                let layer_ct = causal_c
                    .clone()
                    .or_else(|| contract.clone())
                    .unwrap_or(Term::Type(0));
                if !*uses_prior {
                    clear_concrete(
                        &mut active_layers,
                        &mut active_data_schema,
                        &mut active_ctor_field,
                        &mut active_struct_schema,
                        &mut active_struct_field,
                        &mut active_schema_ambient_guards,
                    );
                }
                apply_body(
                    body,
                    cl.source.spec.clone(),
                    layer_ct,
                    *uses_prior,
                    &cl.bundle_guards,
                    &contract_bundle_guards,
                    &cl.ambient_guards,
                    &mut active_layers,
                    &mut active_data_schema,
                    &mut active_ctor_field,
                    &mut active_struct_schema,
                    &mut active_struct_field,
                    &mut active_schema_ambient_guards,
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
                if contract.as_ref() != Some(c) {
                    contract_replaced = true;
                }
                contract = Some(c.clone());
                contract_bundle_guards = cl.bundle_guards.clone();
                contract_ambient_guards = cl.ambient_guards.clone();
                contract_deps = extract_contract_deps(c, body);
                clear_concrete(
                    &mut active_layers,
                    &mut active_data_schema,
                    &mut active_ctor_field,
                    &mut active_struct_schema,
                    &mut active_struct_field,
                    &mut active_schema_ambient_guards,
                );
                apply_body(
                    body,
                    cl.source.spec.clone(),
                    c.clone(),
                    false,
                    &cl.bundle_guards,
                    &contract_bundle_guards,
                    &cl.ambient_guards,
                    &mut active_layers,
                    &mut active_data_schema,
                    &mut active_ctor_field,
                    &mut active_struct_schema,
                    &mut active_struct_field,
                    &mut active_schema_ambient_guards,
                );
                history.push((
                    cl_idx,
                    BranchAction::Exclusive,
                    Some(c.clone()),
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
                contract = None;
                contract_bundle_guards.clear();
                contract_ambient_guards.clear();
                contract_deps.clear();
                is_default_only = false;
                clear_concrete(
                    &mut active_layers,
                    &mut active_data_schema,
                    &mut active_ctor_field,
                    &mut active_struct_schema,
                    &mut active_struct_field,
                    &mut active_schema_ambient_guards,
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
    if let Some((fields, fdeps)) = &active_ctor_field {
        ph.write_u8(1).write_usize(fields.len());
        for (u, fty) in fields {
            ph.write_u8(match u {
                Usage::Zero => 0,
                Usage::One => 1,
                Usage::Many => 2,
            });
            fty.encode(&mut ph);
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
        return Ok((SlotOutcome::Removed, prov, Vec::new()));
    }
    let mut surviving_amb = contract_ambient_guards;
    surviving_amb.extend(active_schema_ambient_guards);
    for l in &active_layers {
        surviving_amb.extend(l.ambient_guards.iter().cloned());
    }
    if let Some((params, is_opaque, mode, deps)) = active_data_schema {
        return Ok((
            SlotOutcome::DataSchema(params, is_opaque, mode, deps),
            prov,
            surviving_amb,
        ));
    }
    if let Some((fields, deps)) = active_ctor_field {
        return Ok((SlotOutcome::CtorField(fields, deps), prov, surviving_amb));
    }
    if let Some((is_opaque, mode)) = active_struct_schema {
        return Ok((
            SlotOutcome::StructSchema(is_opaque, mode),
            prov,
            surviving_amb,
        ));
    }
    if let Some((fty, deps)) = active_struct_field {
        return Ok((SlotOutcome::StructField(fty, deps), prov, surviving_amb));
    }
    if !active_layers.is_empty() {
        // Merge contract-level deps (e.g. `ReadDep::Impl` from `:unfold` in an `Abstract`,
        // `Default(Some)`, `Introduce`, `Override(Some)`, or `Replace` contract) into realized
        // layers so contract-less `Default(None)`/`Override(None)` never drops them (`R13-S2-08`, `R14-S2-05`).
        if !contract_deps.is_empty() {
            for l in &mut active_layers {
                for d in &contract_deps {
                    if !l.deps.contains(d) {
                        l.deps.push(d.clone());
                    }
                }
            }
        }
        let ct = contract.unwrap_or(Term::Type(0));
        return Ok((
            SlotOutcome::Term(PendingTermSlot {
                contract: ct,
                layers: active_layers,
                contract_replaced,
                contract_bundle_guards,
            }),
            prov,
            surviving_amb,
        ));
    }
    let ct = contract.ok_or_else(|| ObjError::OverrideUndefined(path.clone()))?;
    Ok((
        SlotOutcome::Abstract(ct, contract_deps, contract_bundle_guards),
        prov,
        surviving_amb,
    ))
}

#[allow(clippy::too_many_arguments)]
fn apply_body(
    body: &SlotBody,
    source_spec: SpecHash,
    layer_ct: Term,
    uses_prior: bool,
    bundle_guards: &[BundleGuard],
    contract_bundle_guards: &[BundleGuard],
    ambient_guards: &[AmbientGuard],
    active_layers: &mut Vec<PendingLayer>,
    active_data_schema: &mut Option<DataHeaderWithDeps>,
    active_ctor_field: &mut Option<TypedFieldsWithDeps>,
    active_struct_schema: &mut Option<(bool, ResourceMode)>,
    active_struct_field: &mut Option<(Term, Vec<ReadDep>)>,
    active_schema_ambient_guards: &mut Vec<AmbientGuard>,
) {
    match body {
        SlotBody::Term { term, deps } => {
            let layer = PendingLayer {
                source_spec,
                contract: layer_ct,
                term: term.clone(),
                deps: deps.clone(),
                uses_prior,
                bundle_guards: bundle_guards.to_vec(),
                contract_bundle_guards: contract_bundle_guards.to_vec(),
                ambient_guards: ambient_guards.to_vec(),
            };
            if uses_prior {
                active_layers.push(layer);
            } else {
                *active_layers = vec![layer];
            }
        }
        SlotBody::DataSchema {
            params,
            is_opaque,
            mode,
            deps,
        } => {
            *active_data_schema = Some((params.clone(), *is_opaque, *mode, deps.clone()));
            *active_schema_ambient_guards = ambient_guards.to_vec();
        }
        SlotBody::CtorField { fields, deps } => {
            *active_ctor_field = Some((fields.clone(), deps.clone()));
            *active_schema_ambient_guards = ambient_guards.to_vec();
        }
        SlotBody::StructSchema { is_opaque, mode } => {
            *active_struct_schema = Some((*is_opaque, *mode));
            *active_schema_ambient_guards = ambient_guards.to_vec();
        }
        SlotBody::StructField { field_ty, deps } => {
            *active_struct_field = Some((field_ty.clone(), deps.clone()));
            *active_schema_ambient_guards = ambient_guards.to_vec();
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

struct LowerCtx<'a> {
    caller: &'a SlotPath,
    impl_deps: &'a BTreeSet<SlotPath>,
    data_schemas: &'a BTreeMap<SlotPath, ResolvedDataInfo>,
    struct_schemas: &'a BTreeMap<SlotPath, ResolvedStructInfo>,
    struct_node_counts: &'a BTreeMap<SlotPath, usize>,
    traits: &'a BTreeMap<SlotPath, TraitInfo>,
    known_slots: &'a BTreeSet<SlotPath>,
    bundle_guards: &'a [BundleGuard],
    bundle_deps: &'a mut Vec<SlotPath>,
    lowered_nodes: &'a mut usize,
    object_lowered_nodes: &'a mut usize,
}

impl LowerCtx<'_> {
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

fn collect_trait_refs(term: &Term, out: &mut BTreeSet<SlotPath>) {
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        match cur {
            Term::Global(g) => {
                if let Some(rest) = g
                    .strip_prefix("@using:")
                    .or_else(|| g.strip_prefix("@bundle-var:"))
                {
                    out.insert(SlotPath::from_dotted(rest));
                } else if let Some(rest) = g.strip_prefix("@bundle:")
                    && let Some((t_sym, _)) = rest.split_once('|')
                {
                    out.insert(SlotPath::from_dotted(t_sym));
                }
            }
            _ => {
                let _ = cur.try_visit_children(&mut |_, c| -> Result<(), ()> {
                    stack.push(c);
                    Ok(())
                });
            }
        }
    }
}

fn is_erased_trait_member(contract: &Term) -> bool {
    match contract {
        Term::Type(_) | Term::Prop | Term::Eq { .. } | Term::IsFlat(_) => true,
        Term::Pi { body_ty, .. } => is_erased_trait_member(body_ty),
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
    let mut env = crate::infer::ambient_synth_env();
    for (p, ct) in abstract_contracts {
        env.insert_opaque(p.env_symbol(), ct.clone());
    }
    let mut alias_entries: BTreeMap<SlotPath, (Term, Term)> = BTreeMap::new();
    for (p, ct, alias_body_opt) in term_contracts_and_aliases {
        if let Some(body) = alias_body_opt
            && crate::infer::is_type_alias_contract(ct)
        {
            alias_entries.insert(p.clone(), (ct.clone(), body));
        } else {
            env.insert_opaque(p.env_symbol(), ct.clone());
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
            env.insert_transparent(p.env_symbol(), ct, body);
        } else {
            env.insert_opaque(p.env_symbol(), ct);
        }
    }
    let data_items: Vec<_> = data_schemas
        .iter()
        .map(|(p, info)| {
            (
                p.env_symbol(),
                info.params.clone(),
                info.ctors.clone(),
                info.mode,
            )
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
            full_group.push((
                p.env_symbol(),
                Vec::new(),
                vec![CtorDecl {
                    name: "Mk".to_string(),
                    fields: cfields,
                }],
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
                let (n, ps, _, m) = &full_group[i];
                if env
                    .register_inductive_group(vec![(n.clone(), ps.clone(), Vec::new(), *m)])
                    .is_err()
                {
                    let _ =
                        env.register_inductive_group(vec![(n.clone(), Vec::new(), Vec::new(), *m)]);
                }
            }
        }
    }
    env
}

#[allow(clippy::too_many_arguments)]
fn build_trait_infos(
    trait_refs: &BTreeSet<SlotPath>,
    resolved_abstracts: &BTreeMap<SlotPath, (Term, Vec<ReadDep>)>,
    abstract_bundle_guards: &BTreeMap<SlotPath, Vec<BundleGuard>>,
    resolved_terms: &BTreeMap<SlotPath, PendingTermSlot>,
    lowered_data: &BTreeMap<SlotPath, ResolvedDataInfo>,
    lowered_structs: &BTreeMap<SlotPath, ResolvedStructInfo>,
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
    // cooperative `@prior` aliases, without trait bundles) so `TraitMember.usage` matches
    // `glam_kernel::type_resource_mode` identically (`R12-S2-06`, `R13-S2-07`, `R14-S2-08`).
    let mut lowered_alias_bodies: BTreeMap<SlotPath, (Term, Term)> = BTreeMap::new();
    for (p, pt) in resolved_terms {
        if crate::infer::is_type_alias_contract(&pt.contract) && !pt.layers.is_empty() {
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
                    data_schemas: lowered_data,
                    struct_schemas: lowered_structs,
                    struct_node_counts,
                    traits: &empty_traits,
                    known_slots,
                    bundle_guards: &pt.contract_bundle_guards,
                    bundle_deps: &mut bdeps,
                    lowered_nodes: &mut nodes,
                    object_lowered_nodes,
                };
                lower_term(&pt.contract, &mut ctx)
            };
            if let Ok(lct) = lct_res {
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
                            data_schemas: lowered_data,
                            struct_schemas: lowered_structs,
                            struct_node_counts,
                            traits: &empty_traits,
                            known_slots,
                            bundle_guards: &l.contract_bundle_guards,
                            bundle_deps: &mut bdeps,
                            lowered_nodes: &mut nodes,
                            object_lowered_nodes,
                        };
                        lower_term(&l.contract, &mut ctx)
                    };
                    let lt_res = {
                        let mut ctx = LowerCtx {
                            caller: p,
                            impl_deps: &l_impls,
                            data_schemas: lowered_data,
                            struct_schemas: lowered_structs,
                            struct_node_counts,
                            traits: &empty_traits,
                            known_slots,
                            bundle_guards: &l.bundle_guards,
                            bundle_deps: &mut bdeps,
                            lowered_nodes: &mut nodes,
                            object_lowered_nodes,
                        };
                        lower_term(&l.term, &mut ctx)
                    };
                    if let (Ok(lc), Ok(lt)) = (lc_res, lt_res) {
                        lowered_layers.push(PendingLayer {
                            source_spec: l.source_spec.clone(),
                            contract: lc,
                            term: lt,
                            deps: Vec::new(),
                            uses_prior: l.uses_prior,
                            bundle_guards: Vec::new(),
                            contract_bundle_guards: Vec::new(),
                            ambient_guards: Vec::new(),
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
    let mode_env = build_mode_env(
        lowered_data,
        lowered_structs,
        resolved_abstracts.iter().map(|(p, (ct, _))| (p, ct)),
        resolved_terms.iter().map(|(p, pt)| {
            if let Some((lct, lbody)) = lowered_alias_bodies.get(p) {
                (p, lct, Some(lbody.clone()))
            } else {
                (p, &pt.contract, None)
            }
        }),
    );

    for tpath in trait_refs {
        // Collect all direct child slots of `tpath` (excluding `META`) under ONE cumulative node cap (`R12-S2-05`).
        let mut raw_members: BTreeMap<String, Term> = BTreeMap::new();
        let mut total_trait_nodes = 0usize;
        for (p, (ct, deps)) in resolved_abstracts {
            if p.parent().as_ref() == Some(tpath)
                && let Some(leaf) = p.leaf_name()
                && leaf != "META"
            {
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
                    data_schemas: lowered_data,
                    struct_schemas: lowered_structs,
                    struct_node_counts,
                    traits: &empty_traits,
                    known_slots,
                    bundle_guards: bguards,
                    bundle_deps: &mut bdeps,
                    lowered_nodes: &mut total_trait_nodes,
                    object_lowered_nodes,
                };
                raw_members.insert(leaf.to_string(), lower_term(ct, &mut ctx)?);
            }
        }
        for (p, pt) in resolved_terms {
            if p.parent().as_ref() == Some(tpath)
                && let Some(leaf) = p.leaf_name()
                && leaf != "META"
            {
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
                    data_schemas: lowered_data,
                    struct_schemas: lowered_structs,
                    struct_node_counts,
                    traits: &empty_traits,
                    known_slots,
                    bundle_guards: &pt.contract_bundle_guards,
                    bundle_deps: &mut bdeps,
                    lowered_nodes: &mut total_trait_nodes,
                    object_lowered_nodes,
                };
                raw_members.insert(leaf.to_string(), lower_term(&pt.contract, &mut ctx)?);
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
            let mut globals = BTreeSet::new();
            crate::infer::collect_term_globals(ct, &mut globals);
            let mut deps_seen = BTreeSet::new();
            for g in globals {
                let gsp = SlotPath::from_dotted(&g);
                if gsp.parent().as_ref() == Some(tpath)
                    && let Some(dep_name) = gsp.leaf_name()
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
        let mut global_to_idx: HashMap<String, usize> = HashMap::new();
        let mut members = Vec::with_capacity(order.len());
        for (i, mname) in order.into_iter().enumerate() {
            let raw_ct = &raw_members[&mname];
            let usage = if is_erased_trait_member(raw_ct) {
                Usage::Zero
            } else if glam_kernel::type_resource_mode(&mode_env, raw_ct).is_substructural() {
                Usage::One
            } else {
                Usage::Many
            };
            let contract = replace_trait_globals(raw_ct, &global_to_idx, i, 0);
            let contract_weight = crate::infer::count_term_nodes_and_vars(
                &contract,
                0,
                MAX_LOWERED_NODES,
            )
            .map(|(n, _)| n)
            .map_err(|_| {
                ObjError::ResourceLimitExceeded(format!(
                    "trait '{}' member '{}' contract exceeded AST node limit ({MAX_LOWERED_NODES})",
                    tpath.to_dotted(),
                    mname
                ))
            })?;
            let full_sym = tpath.join(&SlotPath::single(&mname)).to_dotted();
            global_to_idx.insert(full_sym, i);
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
    term: &Term,
    global_to_idx: &HashMap<String, usize>,
    cur_member: usize,
    depth: usize,
) -> Term {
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
                replace_trait_globals(ty, global_to_idx, cur_member, d),
                replace_trait_globals(val, global_to_idx, cur_member, d),
            ));
            d += 1;
            cur = body;
        }
        let mut acc = replace_trait_globals(cur, global_to_idx, cur_member, d);
        for (mult, ty, val) in frames.into_iter().rev() {
            acc = Term::let_in(mult, ty, val, acc);
        }
        return acc;
    }
    match term {
        Term::Global(g) => {
            if let Some(&j) = global_to_idx.get(g)
                && j < cur_member
            {
                return Term::Var(depth + (cur_member - 1 - j));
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
    term: &Term,
    tpath: &SlotPath,
    tinfo: &TraitInfo,
    ctx: &mut LowerCtx<'_>,
    depth: usize,
) -> Result<Term, ObjError> {
    ctx.charge(crate::infer::term_node_weight(term))?;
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
            acc = Term::let_in(mult, ty, val, acc);
        }
        return Ok(acc);
    }
    let k = tinfo.members.len();
    if matches!(term, Term::App { .. }) {
        enum AppStep<'a> {
            Plain(&'a Term),
            BundleForward(SlotPath),
        }
        let mut steps = Vec::new();
        let mut cur = term;
        while let Term::App { fun, arg } = cur {
            ctx.charge(1)?;
            if let Term::App { fun: bv, arg: v } = &**arg
                && let Term::Global(g) = &**bv
                && let Some(rest) = g.strip_prefix("@bundle-var:")
                && matches!(&**v, Term::Var(idx) if *idx == depth)
            {
                let target_tp = parse_nonempty_sentinel_path(rest, "@bundle-var", ctx.caller)?;
                steps.push(AppStep::BundleForward(target_tp));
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
                    acc = Term::app(acc, ea);
                }
                AppStep::BundleForward(target_tp) => {
                    let Some(target_info) = ctx.traits.get(&target_tp) else {
                        return Err(ObjError::InvalidTraitBundle {
                            slot: ctx.caller.clone(),
                            reason: format!("unknown trait '{}'", target_tp.to_dotted()),
                        });
                    };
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
                        acc = Term::app(acc, Term::Var(depth + (k - 1 - j)));
                    }
                }
            }
        }
        return Ok(acc);
    }
    match term {
        Term::Var(v) => {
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
                Ok(Term::Var(*v + k - 1))
            } else {
                Ok(Term::Var(*v))
            }
        }
        Term::Proj { expr, field } if matches!(&**expr, Term::Var(v) if *v == depth) => {
            let Some(&j) = tinfo.member_index.get(field) else {
                return Err(ObjError::InvalidTraitBundle {
                    slot: ctx.caller.clone(),
                    reason: format!("trait '{}' has no member '{field}'", tpath.to_dotted()),
                });
            };
            Ok(Term::Var(depth + (k - 1 - j)))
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

fn lower_term(term: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    ctx.charge(1)?;
    // Peel unary wrappers, `Let`, non-`@using:` `Lam`/`Pi`, and plain `App` spines iteratively
    // and split every heavy sentinel arm into `#[inline(never)]` helpers so debug stack frames
    // stay `< 1.5 KiB` and `256`-deep wire ASTs / 60-arg calls run in `O(1)` stack (`R8-S2-04`)!
    match term {
        Term::StrVal(_) | Term::BytesVal(_) => {
            ctx.charge(crate::infer::term_node_weight(term).saturating_sub(1))?;
            Ok(term.clone())
        }
        Term::Type(_)
        | Term::Prop
        | Term::Var(_)
        | Term::UnitTy
        | Term::UnitVal
        | Term::BoolTy
        | Term::BoolVal(_)
        | Term::IntTy(_)
        | Term::IntVal(_, _)
        | Term::StrTy
        | Term::BytesTy => Ok(term.clone()),
        Term::Let { .. } => lower_let_spine(term, ctx),
        Term::LazyVal(_)
        | Term::Force(_)
        | Term::LazyTy(_)
        | Term::BorrowTy(_)
        | Term::IsFlat(_)
        | Term::FlatProof(_)
        | Term::Proj { .. } => lower_unary_spine(term, ctx),
        Term::Pi {
            param_ty, body_ty, ..
        } if matches!(&**param_ty, Term::Global(g) if g.starts_with("@using:")) => {
            lower_pi_using(param_ty, body_ty, ctx)
        }
        Term::Pi { .. } => lower_pi_spine(term, ctx),
        Term::Lam { param_ty, body, .. } if matches!(&**param_ty, Term::Global(g) if g.starts_with("@using:")) => {
            lower_lam_using(param_ty, body, ctx)
        }
        Term::Lam { .. } => lower_lam_spine(term, ctx),
        Term::App { fun, arg } if matches!(&**arg, Term::Global(g) if g.starts_with("@bundle:")) => {
            lower_bundle(fun, arg, ctx)
        }
        Term::App { fun, arg } if matches!(&**fun, Term::Global(g) if g.starts_with("@match:")) => {
            lower_match_sentinel(fun, arg, ctx)
        }
        Term::App { fun, arg } if matches!(&**fun, Term::Global(g) if g.starts_with("@new:")) => {
            lower_new_sentinel(fun, arg, ctx)
        }
        Term::App { fun, arg }
            if matches!(
                &**fun,
                Term::App { fun: inner, .. }
                    if matches!(&**inner, Term::Global(g) if g.starts_with("@with:"))
            ) =>
        {
            lower_with_sentinel(fun, arg, ctx)
        }
        Term::App { .. } => lower_app_spine(term, ctx),
        Term::Ctor {
            data_name,
            ctor_idx,
            type_args,
            fields,
        } => lower_ctor(data_name, *ctor_idx, type_args, fields, ctx),
        Term::Global(name) => lower_global(name, term, ctx),
        Term::RecordVal(fields) => lower_record_val(fields, ctx),
        _ => lower_compound(term, ctx),
    }
}

#[inline(never)]
fn lower_let_spine(term: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    let mut frames = Vec::new();
    let mut cur = term;
    while let Term::Let {
        mult,
        ty,
        val,
        body,
    } = cur
    {
        ctx.charge(1)?;
        frames.push((*mult, lower_term(ty, ctx)?, lower_term(val, ctx)?));
        cur = body;
    }
    let mut acc = lower_term(cur, ctx)?;
    for (mult, ty, val) in frames.into_iter().rev() {
        acc = Term::let_in(mult, ty, val, acc);
    }
    Ok(acc)
}

#[inline(never)]
fn lower_unary_spine(term: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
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
            Term::LazyVal(c) => {
                ctx.charge(1)?;
                frames.push(UnaryFrame::LazyVal);
                cur = c;
            }
            Term::Force(c) => {
                ctx.charge(1)?;
                frames.push(UnaryFrame::Force);
                cur = c;
            }
            Term::LazyTy(c) => {
                ctx.charge(1)?;
                frames.push(UnaryFrame::LazyTy);
                cur = c;
            }
            Term::BorrowTy(c) => {
                ctx.charge(1)?;
                frames.push(UnaryFrame::BorrowTy);
                cur = c;
            }
            Term::IsFlat(c) => {
                ctx.charge(1)?;
                frames.push(UnaryFrame::IsFlat);
                cur = c;
            }
            Term::FlatProof(c) => {
                ctx.charge(1)?;
                frames.push(UnaryFrame::FlatProof);
                cur = c;
            }
            Term::Proj { expr, field } => {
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
    let mut acc = lower_term(cur, ctx)?;
    for fr in frames.into_iter().rev() {
        acc = match fr {
            UnaryFrame::LazyVal => Term::lazy_val(acc),
            UnaryFrame::Force => Term::force(acc),
            UnaryFrame::LazyTy => Term::lazy_ty(acc),
            UnaryFrame::BorrowTy => Term::borrow_ty(acc),
            UnaryFrame::IsFlat => Term::is_flat(acc),
            UnaryFrame::FlatProof => Term::flat_proof(acc),
            UnaryFrame::Proj(f) => Term::proj(acc, f.to_string()),
        };
    }
    Ok(acc)
}

#[inline(never)]
fn lower_pi_spine(term: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    let mut frames = Vec::new();
    let mut cur = term;
    while let Term::Pi {
        mult,
        param_ty,
        body_ty,
    } = cur
    {
        if matches!(&**param_ty, Term::Global(g) if g.starts_with("@using:")) {
            break;
        }
        ctx.charge(1)?;
        frames.push((*mult, lower_term(param_ty, ctx)?));
        cur = body_ty;
    }
    let mut acc = lower_term(cur, ctx)?;
    for (mult, pty) in frames.into_iter().rev() {
        acc = Term::pi(mult, pty, acc);
    }
    Ok(acc)
}

#[inline(never)]
fn lower_lam_spine(term: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    let mut frames = Vec::new();
    let mut cur = term;
    while let Term::Lam {
        mult,
        param_ty,
        body,
    } = cur
    {
        if matches!(&**param_ty, Term::Global(g) if g.starts_with("@using:")) {
            break;
        }
        ctx.charge(1)?;
        frames.push((*mult, lower_term(param_ty, ctx)?));
        cur = body;
    }
    let mut acc = lower_term(cur, ctx)?;
    for (mult, pty) in frames.into_iter().rev() {
        acc = Term::lam(mult, pty, acc);
    }
    Ok(acc)
}

#[inline(never)]
fn lower_app_spine(term: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    if let Some((dpath, mut raw_args)) = extract_data_app_spine(term, ctx.data_schemas) {
        let mut l_args = Vec::with_capacity(raw_args.len());
        for a in raw_args.drain(..) {
            l_args.push(lower_term(&a, ctx)?);
        }
        return Ok(Term::DataTy {
            name: dpath.env_symbol(),
            args: l_args,
        });
    }
    let mut args = Vec::new();
    let mut cur = term;
    while let Term::App { fun, arg } = cur {
        if matches!(&**arg, Term::Global(g) if g.starts_with("@bundle:"))
            || matches!(&**fun, Term::Global(g) if g.starts_with("@match:") || g.starts_with("@new:"))
            || matches!(&**fun, Term::App { fun: inner, .. } if matches!(&**inner, Term::Global(g) if g.starts_with("@with:")))
        {
            break;
        }
        ctx.charge(1)?;
        args.push(arg);
        cur = fun;
    }
    let mut acc = lower_term(cur, ctx)?;
    for a in args.into_iter().rev() {
        let la = lower_term(a, ctx)?;
        acc = Term::app(acc, la);
    }
    Ok(acc)
}

fn parse_nonempty_sentinel_path(
    rest: &str,
    kind: &str,
    caller: &SlotPath,
) -> Result<SlotPath, ObjError> {
    if !matches!(
        parse_slot_symbol(rest),
        Some(GlobalSlotRef::Final { depth: 0, .. })
    ) {
        return Err(ObjError::InvalidTraitBundle {
            slot: caller.clone(),
            reason: format!("invalid or empty {kind} target '{rest}'"),
        });
    }
    Ok(SlotPath::from_dotted(rest))
}

#[inline(never)]
fn lower_pi_using(
    param_ty: &Term,
    body_ty: &Term,
    ctx: &mut LowerCtx<'_>,
) -> Result<Term, ObjError> {
    let Term::Global(g) = param_ty else {
        unreachable!()
    };
    let tpath =
        parse_nonempty_sentinel_path(g.strip_prefix("@using:").unwrap(), "@using", ctx.caller)?;
    let Some(tinfo) = ctx.traits.get(&tpath).cloned() else {
        return Err(ObjError::InvalidTraitBundle {
            slot: ctx.caller.clone(),
            reason: format!("unknown trait '{}'", tpath.to_dotted()),
        });
    };
    let expanded = expand_using_binder_body(body_ty, &tpath, &tinfo, ctx, 0)?;
    let mut acc = lower_term(&expanded, ctx)?;
    let mut mglobals = BTreeSet::new();
    for m in tinfo.members.iter().rev() {
        ctx.charge(m.contract_weight)?;
        crate::infer::collect_term_globals(&m.contract, &mut mglobals);
        acc = Term::pi(m.usage, m.contract.clone(), acc);
    }
    for mg in mglobals {
        let mgsp = SlotPath::from_dotted(&mg);
        if ctx.known_slots.contains(&mgsp) {
            ctx.bundle_deps.push(mgsp);
        }
    }
    Ok(acc)
}

#[inline(never)]
fn lower_lam_using(param_ty: &Term, body: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    let Term::Global(g) = param_ty else {
        unreachable!()
    };
    let tpath =
        parse_nonempty_sentinel_path(g.strip_prefix("@using:").unwrap(), "@using", ctx.caller)?;
    let Some(tinfo) = ctx.traits.get(&tpath).cloned() else {
        return Err(ObjError::InvalidTraitBundle {
            slot: ctx.caller.clone(),
            reason: format!("unknown trait '{}'", tpath.to_dotted()),
        });
    };
    let expanded = expand_using_binder_body(body, &tpath, &tinfo, ctx, 0)?;
    let mut acc = lower_term(&expanded, ctx)?;
    let mut mglobals = BTreeSet::new();
    for m in tinfo.members.iter().rev() {
        ctx.charge(m.contract_weight)?;
        crate::infer::collect_term_globals(&m.contract, &mut mglobals);
        acc = Term::lam(m.usage, m.contract.clone(), acc);
    }
    for mg in mglobals {
        let mgsp = SlotPath::from_dotted(&mg);
        if ctx.known_slots.contains(&mgsp) {
            ctx.bundle_deps.push(mgsp);
        }
    }
    Ok(acc)
}

#[inline(never)]
fn lower_bundle(fun: &Term, arg: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    let Term::Global(g) = arg else { unreachable!() };
    let (t_sym, i_full) = g
        .strip_prefix("@bundle:")
        .unwrap()
        .split_once('|')
        .ok_or_else(|| ObjError::InvalidTraitBundle {
            slot: ctx.caller.clone(),
            reason: format!("malformed bundle sentinel '{g}'"),
        })?;
    let (i_sym, guard_id_opt) = match i_full.split_once('#') {
        Some((base, gid)) => (base, Some(gid)),
        None => (i_full, None),
    };
    let tpath = parse_nonempty_sentinel_path(t_sym, "@bundle trait", ctx.caller)?;
    let ipath = parse_nonempty_sentinel_path(i_sym, "@bundle instance", ctx.caller)?;
    let Some(tinfo) = ctx.traits.get(&tpath).cloned() else {
        return Err(ObjError::InvalidTraitBundle {
            slot: ctx.caller.clone(),
            reason: format!("unknown trait '{}'", tpath.to_dotted()),
        });
    };
    let exact_guard = match guard_id_opt {
        Some(gid) => {
            let Some(bg) = ctx.bundle_guards.iter().find(|bg| bg.id_hex() == gid) else {
                return Err(ObjError::InvalidTraitBundle {
                    slot: ctx.caller.clone(),
                    reason: format!("missing bundle guard '{gid}' for '{}'", ipath.to_dotted()),
                });
            };
            Some(bg)
        }
        None => None,
    };
    let mut acc = lower_term(fun, ctx)?;
    for m in &tinfo.members {
        // Enforce BOTH forbid (`None`) AND multi-hop subtree virtualization/remap (`Some(target)`)
        // rules using ONLY the exact guard tagged on this `@bundle:` occurrence (`R7-S2-02`, `R8-S2-03`, `R9-S2-01`, `R10-S2-03`).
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
        let lowered_member = lower_term(&Term::Global(mpath.env_symbol()), ctx)?;
        acc = Term::app(acc, lowered_member);
    }
    Ok(acc)
}

#[inline(never)]
fn lower_match_sentinel(fun: &Term, arg: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    let Term::Global(g) = fun else { unreachable!() };
    let dpath =
        parse_nonempty_sentinel_path(g.strip_prefix("@match:").unwrap(), "@match", ctx.caller)?;
    let Term::RecordVal(entries) = arg else {
        return Err(ObjError::NotADataSchema(dpath));
    };
    let (is_opaque, ctor_map): (bool, BTreeMap<String, (usize, usize)>) =
        if let Some(dinfo) = ctx.data_schemas.get(&dpath) {
            (
                dinfo.is_opaque,
                dinfo
                    .ctor_index
                    .iter()
                    .map(|(n, &idx)| (n.clone(), (idx, dinfo.ctors[idx].fields.len())))
                    .collect(),
            )
        } else if let Some(sinfo) = ctx.struct_schemas.get(&dpath)
            && sinfo.is_nominal()
        {
            let mut m = BTreeMap::new();
            m.insert("Mk".to_string(), (0, sinfo.fields.len()));
            (sinfo.is_opaque, m)
        } else {
            return Err(ObjError::NotADataSchema(dpath));
        };
    check_opaque_access(ctx.caller, &dpath, is_opaque, ctx.impl_deps)?;
    ctx.bundle_deps.push(dpath.clone());
    let mut scrut: Option<Term> = None;
    let mut motive: Option<Term> = None;
    let mut arms: Vec<MatchArm> = Vec::new();
    for (k, v) in entries {
        if k == "__scrut__" {
            scrut = Some(lower_term(v, ctx)?);
        } else if k == "__motive__" {
            motive = Some(lower_term(v, ctx)?);
        } else if let Some(cname) = k.strip_prefix("arm:") {
            let Some(&(cidx, arity)) = ctor_map.get(cname) else {
                return Err(ObjError::UnknownCtor {
                    data: dpath.clone(),
                    ctor: cname.to_string(),
                });
            };
            let body_raw = peel_arm_lambdas(v, arity)?;
            let body = lower_term(&body_raw, ctx)?;
            arms.push(MatchArm {
                ctor_idx: cidx,
                field_count: arity,
                body,
            });
        }
    }
    arms.sort_by_key(|a| a.ctor_idx);
    Ok(Term::Match {
        scrutinee: Box::new(scrut.ok_or_else(|| ObjError::NotADataSchema(dpath.clone()))?),
        ret_ty: Box::new(motive.ok_or(ObjError::NotADataSchema(dpath))?),
        arms,
    })
}

#[inline(never)]
fn lower_new_sentinel(fun: &Term, arg: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    let Term::Global(g) = fun else { unreachable!() };
    let spath = parse_nonempty_sentinel_path(g.strip_prefix("@new:").unwrap(), "@new", ctx.caller)?;
    let Some(sinfo) = ctx.struct_schemas.get(&spath).cloned() else {
        return Err(ObjError::NotAStructSchema(spath));
    };
    check_opaque_access(ctx.caller, &spath, sinfo.is_opaque, ctx.impl_deps)?;
    ctx.bundle_deps.push(spath.clone());
    let Term::RecordVal(raw_fields) = arg else {
        return Err(ObjError::NotAStructSchema(spath));
    };
    let mut provided: BTreeMap<String, Term> = BTreeMap::new();
    for (fname, fval) in raw_fields {
        if !sinfo.field_set.contains(fname) {
            return Err(ObjError::UnknownField {
                schema: spath.clone(),
                field: fname.clone(),
            });
        }
        provided.insert(fname.clone(), lower_term(fval, ctx)?);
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
        Ok(Term::Ctor {
            data_name: spath.env_symbol(),
            ctor_idx: 0,
            type_args: Vec::new(),
            fields: ordered.into_iter().map(|(_, v)| v).collect(),
        })
    } else {
        Ok(Term::RecordVal(ordered))
    }
}

#[inline(never)]
fn lower_with_sentinel(fun: &Term, arg: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    let Term::App {
        fun: inner,
        arg: scrut_raw,
    } = fun
    else {
        unreachable!()
    };
    let Term::Global(g) = &**inner else {
        unreachable!()
    };
    let spath =
        parse_nonempty_sentinel_path(g.strip_prefix("@with:").unwrap(), "@with", ctx.caller)?;
    let Some(sinfo) = ctx.struct_schemas.get(&spath).cloned() else {
        return Err(ObjError::NotAStructSchema(spath));
    };
    check_opaque_access(ctx.caller, &spath, sinfo.is_opaque, ctx.impl_deps)?;
    ctx.bundle_deps.push(spath.clone());
    let Term::RecordVal(raw_updates) = arg else {
        return Err(ObjError::NotAStructSchema(spath));
    };
    let mut updates: BTreeMap<String, Term> = BTreeMap::new();
    for (fname, fval) in raw_updates {
        if !sinfo.field_set.contains(fname) {
            return Err(ObjError::UnknownField {
                schema: spath.clone(),
                field: fname.clone(),
            });
        }
        let lowered_val = lower_term(fval, ctx)?;
        updates.insert(fname.clone(), lowered_val);
    }
    let scrut = lower_term(scrut_raw, ctx)?;
    if sinfo.is_nominal() {
        let m = sinfo.fields.len();
        ctx.charge(m.saturating_add(3))?;
        let mut ctor_fields = Vec::with_capacity(m);
        for (i, (fname, _)) in sinfo.fields.iter().enumerate() {
            if let Some(uval) = updates.get(fname) {
                ctor_fields.push(shift_vars(uval, m, 0));
            } else {
                ctor_fields.push(Term::Var(m - 1 - i));
            }
        }
        return Ok(Term::Match {
            scrutinee: Box::new(scrut),
            ret_ty: Box::new(Term::DataTy {
                name: spath.env_symbol(),
                args: Vec::new(),
            }),
            arms: vec![MatchArm {
                ctor_idx: 0,
                field_count: m,
                body: Term::Ctor {
                    data_name: spath.env_symbol(),
                    ctor_idx: 0,
                    type_args: Vec::new(),
                    fields: ctor_fields,
                },
            }],
        });
    }
    let mut out_fields = Vec::with_capacity(sinfo.fields.len());
    for (fname, _) in &sinfo.fields {
        if let Some(uval) = updates.get(fname) {
            out_fields.push((fname.clone(), shift_vars(uval, 1, 0)));
        } else {
            out_fields.push((
                fname.clone(),
                Term::Proj {
                    expr: Box::new(Term::Var(0)),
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
    Ok(Term::let_in(
        Usage::Many,
        Term::RecordTy(sinfo.fields.clone()),
        scrut,
        Term::RecordVal(out_fields),
    ))
}

#[inline(never)]
fn lower_ctor(
    data_name: &str,
    ctor_idx: usize,
    type_args: &[Term],
    fields: &[Term],
    ctx: &mut LowerCtx<'_>,
) -> Result<Term, ObjError> {
    let mut l_ta = Vec::with_capacity(type_args.len());
    for a in type_args {
        l_ta.push(lower_term(a, ctx)?);
    }
    let mut l_fields = Vec::with_capacity(fields.len());
    for f in fields {
        l_fields.push(lower_term(f, ctx)?);
    }
    if let Some((dpart, cname)) = data_name.split_once("::") {
        let dpath = parse_nonempty_sentinel_path(dpart, "Ctor", ctx.caller)?;
        if let Some(dinfo) = ctx.data_schemas.get(&dpath) {
            check_opaque_access(ctx.caller, &dpath, dinfo.is_opaque, ctx.impl_deps)?;
            ctx.bundle_deps.push(dpath.clone());
            let Some(&resolved_idx) = dinfo.ctor_index.get(cname) else {
                return Err(ObjError::UnknownCtor {
                    data: dpath,
                    ctor: cname.to_string(),
                });
            };
            Ok(Term::Ctor {
                data_name: dpath.env_symbol(),
                ctor_idx: resolved_idx,
                type_args: l_ta,
                fields: l_fields,
            })
        } else if let Some(sinfo) = ctx.struct_schemas.get(&dpath)
            && sinfo.is_nominal()
            && cname == "Mk"
        {
            check_opaque_access(ctx.caller, &dpath, sinfo.is_opaque, ctx.impl_deps)?;
            ctx.bundle_deps.push(dpath.clone());
            Ok(Term::Ctor {
                data_name: dpath.env_symbol(),
                ctor_idx: 0,
                type_args: l_ta,
                fields: l_fields,
            })
        } else {
            Err(ObjError::NotADataSchema(dpath))
        }
    } else {
        let dpath = parse_nonempty_sentinel_path(data_name, "Ctor", ctx.caller)?;
        if let Some(dinfo) = ctx.data_schemas.get(&dpath) {
            check_opaque_access(ctx.caller, &dpath, dinfo.is_opaque, ctx.impl_deps)?;
            ctx.bundle_deps.push(dpath.clone());
        } else if let Some(sinfo) = ctx.struct_schemas.get(&dpath)
            && sinfo.is_nominal()
        {
            check_opaque_access(ctx.caller, &dpath, sinfo.is_opaque, ctx.impl_deps)?;
            ctx.bundle_deps.push(dpath.clone());
        }
        Ok(Term::Ctor {
            data_name: dpath.env_symbol(),
            ctor_idx,
            type_args: l_ta,
            fields: l_fields,
        })
    }
}

#[inline(never)]
fn lower_global(name: &str, term: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    if name.starts_with("@bundle:")
        || name.starts_with("@using:")
        || name.starts_with("@bundle-var:")
        || name.starts_with("@match:")
        || name.starts_with("@with:")
        || name.starts_with("@new:")
    {
        return Err(ObjError::InvalidTraitBundle {
            slot: ctx.caller.clone(),
            reason: format!(
                "unconsumed lowering sentinel '{name}' used outside valid application position"
            ),
        });
    }
    if !name.starts_with('@') && !name.starts_with('^') {
        let sp = SlotPath::from_dotted(name);
        if ctx.data_schemas.contains_key(&sp) {
            ctx.bundle_deps.push(sp.clone());
            return Ok(Term::DataTy {
                name: sp.env_symbol(),
                args: Vec::new(),
            });
        }
        if let Some(sinfo) = ctx.struct_schemas.get(&sp) {
            ctx.bundle_deps.push(sp.clone());
            if sinfo.is_nominal() {
                return Ok(Term::DataTy {
                    name: sp.env_symbol(),
                    args: Vec::new(),
                });
            }
            let struct_cost = ctx
                .struct_node_counts
                .get(&sp)
                .copied()
                .unwrap_or(sinfo.fields.len());
            ctx.charge(struct_cost)?;
            return Ok(Term::RecordTy(sinfo.fields.clone()));
        }
    }
    Ok(term.clone())
}

#[inline(never)]
fn lower_record_val(fields: &[(String, Term)], ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    let mut out = Vec::with_capacity(fields.len());
    for (k, v) in fields {
        if !crate::path::is_valid_slot_segment(k) {
            return Err(ObjError::UnknownField {
                schema: ctx.caller.clone(),
                field: k.clone(),
            });
        }
        out.push((k.clone(), lower_term(v, ctx)?));
    }
    Ok(Term::RecordVal(out))
}

#[inline(never)]
fn lower_compound(term: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    // Dispatch each compound variant to a tiny `#[inline(never)]` leaf helper so debug stack
    // frames stay `<= 1.5 KiB/level` even for 256-deep wire `If`/`Pair`/`Borrow` trees (`R8-S2-04`)!
    match term {
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => lower_c_sigma(*fst_mult, fst_ty, snd_ty, ctx),
        Term::Pair {
            fst_mult,
            fst,
            snd,
            sigma_ty,
        } => lower_c_pair(*fst_mult, fst, snd, sigma_ty, ctx),
        Term::LetPair { pair, body } => lower_c_let_pair(pair, body, ctx),
        Term::If {
            cond,
            then_br,
            else_br,
        } => lower_c_if(cond, then_br, else_br, ctx),
        Term::PrimOp { op, args } => lower_c_primop(*op, args, ctx),
        Term::Eq { ty, lhs, rhs } => lower_c_eq(ty, lhs, rhs, ctx),
        Term::Refl { ty, val } => lower_c_refl(ty, val, ctx),
        Term::RecordTy(fs) => lower_c_record_ty(fs, ctx),
        Term::ArrayTy { len, elem_ty } => lower_c_array_ty(len, elem_ty, ctx),
        Term::DataTy { name, args } => lower_c_data_ty(name, args, ctx),
        Term::Match {
            scrutinee,
            ret_ty,
            arms,
        } => lower_c_match(scrutinee, ret_ty, arms, ctx),
        Term::Rec {
            mult,
            arg_ty,
            ret_ty,
            body,
        } => lower_c_rec(*mult, arg_ty, ret_ty, body, ctx),
        Term::Borrow { target, obs, cont } => lower_c_borrow(target, obs, cont, ctx),
        Term::TryAlt { primary, fallback } => lower_c_try_alt(primary, fallback, ctx),
        _ => Ok(term.clone()),
    }
}

#[inline(never)]
fn lower_c_sigma(
    fst_mult: Usage,
    fst_ty: &Term,
    snd_ty: &Term,
    ctx: &mut LowerCtx<'_>,
) -> Result<Term, ObjError> {
    Ok(Term::sigma(
        fst_mult,
        lower_term(fst_ty, ctx)?,
        lower_term(snd_ty, ctx)?,
    ))
}

#[inline(never)]
fn lower_c_pair(
    fst_mult: Usage,
    fst: &Term,
    snd: &Term,
    sigma_ty: &Term,
    ctx: &mut LowerCtx<'_>,
) -> Result<Term, ObjError> {
    Ok(Term::pair(
        fst_mult,
        lower_term(fst, ctx)?,
        lower_term(snd, ctx)?,
        lower_term(sigma_ty, ctx)?,
    ))
}

#[inline(never)]
fn lower_c_let_pair(pair: &Term, body: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    Ok(Term::let_pair(
        lower_term(pair, ctx)?,
        lower_term(body, ctx)?,
    ))
}

#[inline(never)]
fn lower_c_if(
    cond: &Term,
    then_br: &Term,
    else_br: &Term,
    ctx: &mut LowerCtx<'_>,
) -> Result<Term, ObjError> {
    Ok(Term::If {
        cond: Box::new(lower_term(cond, ctx)?),
        then_br: Box::new(lower_term(then_br, ctx)?),
        else_br: Box::new(lower_term(else_br, ctx)?),
    })
}

#[inline(never)]
fn lower_c_primop(
    op: glam_kernel::PrimOp,
    args: &[Term],
    ctx: &mut LowerCtx<'_>,
) -> Result<Term, ObjError> {
    let mut out = Vec::with_capacity(args.len());
    for a in args {
        out.push(lower_term(a, ctx)?);
    }
    Ok(Term::prim(op, out))
}

#[inline(never)]
fn lower_c_eq(ty: &Term, lhs: &Term, rhs: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    Ok(Term::eq(
        lower_term(ty, ctx)?,
        lower_term(lhs, ctx)?,
        lower_term(rhs, ctx)?,
    ))
}

#[inline(never)]
fn lower_c_refl(ty: &Term, val: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    Ok(Term::refl(lower_term(ty, ctx)?, lower_term(val, ctx)?))
}

#[inline(never)]
fn lower_c_record_ty(fs: &[(String, Term)], ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    let mut out = Vec::with_capacity(fs.len());
    for (k, v) in fs {
        if !crate::path::is_valid_slot_segment(k) {
            return Err(ObjError::UnknownField {
                schema: ctx.caller.clone(),
                field: k.clone(),
            });
        }
        out.push((k.clone(), lower_term(v, ctx)?));
    }
    Ok(Term::RecordTy(out))
}

#[inline(never)]
fn lower_c_array_ty(len: &Term, elem_ty: &Term, ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    Ok(Term::array_ty(
        lower_term(len, ctx)?,
        lower_term(elem_ty, ctx)?,
    ))
}

#[inline(never)]
fn lower_c_data_ty(name: &str, args: &[Term], ctx: &mut LowerCtx<'_>) -> Result<Term, ObjError> {
    let dpath = parse_nonempty_sentinel_path(name, "DataTy", ctx.caller)?;
    let mut out = Vec::with_capacity(args.len());
    for a in args {
        out.push(lower_term(a, ctx)?);
    }
    Ok(Term::DataTy {
        name: dpath.env_symbol(),
        args: out,
    })
}

#[inline(never)]
fn lower_c_match(
    scrutinee: &Term,
    ret_ty: &Term,
    arms: &[MatchArm],
    ctx: &mut LowerCtx<'_>,
) -> Result<Term, ObjError> {
    let s = lower_term(scrutinee, ctx)?;
    let r = lower_term(ret_ty, ctx)?;
    let mut la = Vec::with_capacity(arms.len());
    for a in arms {
        la.push(MatchArm {
            ctor_idx: a.ctor_idx,
            field_count: a.field_count,
            body: lower_term(&a.body, ctx)?,
        });
    }
    Ok(Term::Match {
        scrutinee: Box::new(s),
        ret_ty: Box::new(r),
        arms: la,
    })
}

#[inline(never)]
fn lower_c_rec(
    mult: Usage,
    arg_ty: &Term,
    ret_ty: &Term,
    body: &Term,
    ctx: &mut LowerCtx<'_>,
) -> Result<Term, ObjError> {
    Ok(Term::Rec {
        mult,
        arg_ty: Box::new(lower_term(arg_ty, ctx)?),
        ret_ty: Box::new(lower_term(ret_ty, ctx)?),
        body: Box::new(lower_term(body, ctx)?),
    })
}

#[inline(never)]
fn lower_c_borrow(
    target: &Term,
    obs: &Term,
    cont: &Term,
    ctx: &mut LowerCtx<'_>,
) -> Result<Term, ObjError> {
    Ok(Term::borrow(
        lower_term(target, ctx)?,
        lower_term(obs, ctx)?,
        lower_term(cont, ctx)?,
    ))
}

#[inline(never)]
fn lower_c_try_alt(
    primary: &Term,
    fallback: &Term,
    ctx: &mut LowerCtx<'_>,
) -> Result<Term, ObjError> {
    Ok(Term::try_alt(
        lower_term(primary, ctx)?,
        lower_term(fallback, ctx)?,
    ))
}

fn extract_data_app_spine(
    term: &Term,
    data_schemas: &BTreeMap<SlotPath, ResolvedDataInfo>,
) -> Option<(SlotPath, Vec<Term>)> {
    let mut args = Vec::new();
    let mut cur = term;
    while let Term::App { fun, arg } = cur {
        args.push((**arg).clone());
        cur = fun;
    }
    if let Term::Global(name) = cur {
        let sp = SlotPath::from_dotted(name);
        if let Some(info) = data_schemas.get(&sp)
            && !info.params.is_empty()
        {
            args.reverse();
            return Some((sp, args));
        }
    }
    None
}

fn peel_arm_lambdas(term: &Term, arity: usize) -> Result<Term, ObjError> {
    let mut cur = term;
    for _ in 0..arity {
        match cur {
            Term::Lam { body, .. } => cur = body,
            _ => {
                return Err(ObjError::UnknownCtor {
                    data: SlotPath::single("<match>"),
                    ctor: format!("arm binder count mismatch (expected {arity} binders)"),
                });
            }
        }
    }
    Ok(cur.clone())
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
    ctors: &[CtorDecl],
    is_opaque: bool,
    mode: ResourceMode,
) -> (InterfaceHash, ImplHash) {
    let mut ih = InterfaceHash::hasher();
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
    let mode_env = build_mode_env(
        data_schemas,
        struct_schemas,
        abstracts.iter(),
        terms.iter().map(|(p, pt)| {
            let alias_body =
                if crate::infer::is_type_alias_contract(&pt.contract) && !pt.layers.is_empty() {
                    Some(crate::infer::elaborate_pending_layers(p, &pt.layers))
                } else {
                    None
                };
            (p, &pt.contract, alias_body)
        }),
    );
    enum HashFrame<'a> {
        Enter(&'a SlotPath),
        Exit(&'a SlotPath),
    }

    let mut impl_out: BTreeMap<SlotPath, ImplHash> = BTreeMap::new();
    let mut layer_out: LayerMap = BTreeMap::new();
    let mut visiting: BTreeSet<SlotPath> = BTreeSet::new();
    let mut stack: Vec<HashFrame<'_>> = Vec::new();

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
                                ReadDep::PriorInterface { .. } | ReadDep::PriorImpl { .. } => {}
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

                    for layer in &slot.layers {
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
                            }
                        }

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
                        let prior_mult =
                            if glam_kernel::type_resource_mode(&mode_env, &layer.contract)
                                .is_substructural()
                            {
                                Usage::One
                            } else {
                                Usage::Many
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
