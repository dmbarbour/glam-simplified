//! Slot resolution, 6-form conflict detection, cooperative `base` layer chaining,
//! `SpecDelta` nested composition, and topological resolution of late-bound `inherit self.*` edges.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use glam_hash::{ImplHash, InterfaceHash, SpecHash};
use glam_kernel::{Term, Usage};

use crate::ObjError;
use crate::c3::{MappedSpec, linearize};
use crate::path::{EdgeMap, SlotPath};
use crate::spec::{ClauseKind, ParentEdge, ReadDep, SlotBody, SpecDelta, SpecNode, SpecStore};

/// One layer in a concrete slot's C3 `base`-chaining stack (layer 0 = root concrete impl,
/// layer `k` = cooperative `uses_base: true` wrapper referencing `@base.<path>` = layer `k - 1`).
#[derive(Clone, Debug)]
pub struct SlotLayer {
    pub source_spec: SpecHash,
    pub contract: Term,
    pub term: Term,
    pub deps: Vec<ReadDep>,
    pub uses_base: bool,
    pub interface_hash: InterfaceHash,
    pub impl_hash: ImplHash,
}

/// Resolved state of a single slot in a composed object.
#[derive(Clone, Debug)]
pub enum ResolvedSlot {
    /// Unfulfilled `abstract` slot (still usable object for unrelated concrete slots!).
    Abstract {
        contract: Term,
        interface_hash: InterfaceHash,
    },
    /// Concrete QTT term slot with its C3 `base`-chaining layer stack and two-part hashes.
    Term {
        contract: Term,
        /// Non-empty C3 layer stack (`layers[0]` is base impl; `layers.last()` is outermost wrapper).
        layers: Vec<SlotLayer>,
        interface_hash: InterfaceHash,
        impl_hash: ImplHash,
        /// `true` if `replace` altered the slot's contract/type vs. its ancestor.
        contract_replaced: bool,
    },
    /// Nested open object composed from its introducing `SpecNode` + all C3-ordered `extend` deltas.
    NestedObject {
        /// Content hash of the fully composed nested `SpecNode` (with late-bound parents resolved).
        resolved_spec_hash: SpecHash,
        /// Recursively resolved slots of the nested object.
        object: Box<ResolvedObject>,
        interface_hash: InterfaceHash,
        impl_hash: ImplHash,
    },
}

impl ResolvedSlot {
    pub fn interface_hash(&self) -> InterfaceHash {
        match self {
            ResolvedSlot::Abstract { interface_hash, .. }
            | ResolvedSlot::Term { interface_hash, .. }
            | ResolvedSlot::NestedObject { interface_hash, .. } => *interface_hash,
        }
    }

    pub fn impl_hash(&self) -> Option<ImplHash> {
        match self {
            ResolvedSlot::Abstract { .. } => None,
            ResolvedSlot::Term { impl_hash, .. } | ResolvedSlot::NestedObject { impl_hash, .. } => {
                Some(*impl_hash)
            }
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

    /// Elaborate the slot's C3 `base`-chaining layer stack into a single closed core QTT
    /// `Let`-telescope (`let @base = layer_0 in let @base = layer_1 in ... layer_n`),
    /// ready for `glam_kernel::whnf` reduction or downstream transparent unfolding.
    pub fn elaborate_term(&self, path: &SlotPath) -> Option<Term> {
        let ResolvedSlot::Term { layers, .. } = self else {
            return None;
        };
        Some(elaborate_layers(path, layers))
    }
}

/// Fold a non-empty C3 layer prefix `layers[0..=end]` into a QTT `Let`-telescope wiring
/// every `@base.<path>` reference in layer `k` to the value of layer `k - 1`.
pub(crate) fn elaborate_layers(path: &SlotPath, layers: &[SlotLayer]) -> Term {
    debug_assert!(!layers.is_empty());
    let base_sym = path.base_symbol();
    if layers.len() == 1 {
        return layers[0].term.clone();
    }
    // Build from outermost (`layers[last]`) inward so each layer `k` sees `Var(0)` = layer `k - 1`.
    let mut acc = replace_global_with_var(&layers[layers.len() - 1].term, &base_sym, 0);
    for k in (1..layers.len() - 1).rev() {
        let layer_body = replace_global_with_var(&layers[k].term, &base_sym, 0);
        acc = Term::let_in(Usage::Many, layers[k].contract.clone(), layer_body, acc);
    }
    Term::let_in(
        Usage::Many,
        layers[0].contract.clone(),
        layers[0].term.clone(),
        acc,
    )
}

/// Replace `Term::Global(target)` with `Term::Var(depth)` (incrementing `depth` under binders)
/// while shifting existing free de Bruijn variables `>= depth` up by 1 to accommodate the new `Let` binder.
fn replace_global_with_var(term: &Term, target: &str, depth: usize) -> Term {
    match term {
        Term::Var(i) => {
            if *i >= depth {
                Term::Var(*i + 1)
            } else {
                Term::Var(*i)
            }
        }
        Term::Global(name) if name == target => Term::Var(depth),
        Term::Pi {
            mult,
            param_ty,
            body_ty,
        } => Term::Pi {
            mult: *mult,
            param_ty: Box::new(replace_global_with_var(param_ty, target, depth)),
            body_ty: Box::new(replace_global_with_var(body_ty, target, depth + 1)),
        },
        Term::Lam {
            mult,
            param_ty,
            body,
        } => Term::Lam {
            mult: *mult,
            param_ty: Box::new(replace_global_with_var(param_ty, target, depth)),
            body: Box::new(replace_global_with_var(body, target, depth + 1)),
        },
        Term::App { fun, arg } => Term::App {
            fun: Box::new(replace_global_with_var(fun, target, depth)),
            arg: Box::new(replace_global_with_var(arg, target, depth)),
        },
        Term::Let {
            mult,
            ty,
            val,
            body,
        } => Term::Let {
            mult: *mult,
            ty: Box::new(replace_global_with_var(ty, target, depth)),
            val: Box::new(replace_global_with_var(val, target, depth)),
            body: Box::new(replace_global_with_var(body, target, depth + 1)),
        },
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => Term::Sigma {
            fst_mult: *fst_mult,
            fst_ty: Box::new(replace_global_with_var(fst_ty, target, depth)),
            snd_ty: Box::new(replace_global_with_var(snd_ty, target, depth + 1)),
        },
        Term::Pair {
            fst_mult,
            fst,
            snd,
            sigma_ty,
        } => Term::Pair {
            fst_mult: *fst_mult,
            fst: Box::new(replace_global_with_var(fst, target, depth)),
            snd: Box::new(replace_global_with_var(snd, target, depth)),
            sigma_ty: Box::new(replace_global_with_var(sigma_ty, target, depth)),
        },
        Term::LetPair { pair, body } => Term::LetPair {
            pair: Box::new(replace_global_with_var(pair, target, depth)),
            body: Box::new(replace_global_with_var(body, target, depth + 2)),
        },
        Term::If {
            cond,
            then_br,
            else_br,
        } => Term::If {
            cond: Box::new(replace_global_with_var(cond, target, depth)),
            then_br: Box::new(replace_global_with_var(then_br, target, depth)),
            else_br: Box::new(replace_global_with_var(else_br, target, depth)),
        },
        Term::Eq { ty, lhs, rhs } => Term::Eq {
            ty: Box::new(replace_global_with_var(ty, target, depth)),
            lhs: Box::new(replace_global_with_var(lhs, target, depth)),
            rhs: Box::new(replace_global_with_var(rhs, target, depth)),
        },
        Term::Refl { ty, val } => Term::Refl {
            ty: Box::new(replace_global_with_var(ty, target, depth)),
            val: Box::new(replace_global_with_var(val, target, depth)),
        },
        other => other.clone(),
    }
}

/// Fully linearized and slot-resolved view of an open object.
#[derive(Clone, Debug)]
pub struct ResolvedObject {
    pub root_spec: SpecHash,
    pub mro: Vec<MappedSpec>,
    pub slots: BTreeMap<SlotPath, ResolvedSlot>,
    pub unfulfilled_abstracts: Vec<SlotPath>,
}

/// Origin-tagged clause collected in base-to-derived order for one slot path.
struct AppliedClause<'a> {
    source_spec: SpecHash,
    raw_path: &'a SlotPath,
    edge_map: &'a EdgeMap,
    kind: &'a ClauseKind,
}

/// Resolve an object (`root`) from `store`, returning its C3 MRO, resolved slots,
/// two-part hashes, and any unfulfilled `abstract` slots.
pub fn resolve_object(store: &mut SpecStore, root: SpecHash) -> Result<ResolvedObject, ObjError> {
    let mro = linearize(store, root)?;

    let mut clauses_by_path: BTreeMap<SlotPath, Vec<(SpecHash, SlotPath, EdgeMap, ClauseKind)>> =
        BTreeMap::new();
    let mut ancestor_map: BTreeMap<SpecHash, HashSet<SpecHash>> = BTreeMap::new();
    for ms in &mro {
        let mut anc = HashSet::new();
        collect_ancestors(store, ms.spec, &mut anc);
        ancestor_map.insert(ms.spec, anc);
    }

    for ms in mro.iter().rev() {
        let node = store
            .get(&ms.spec)
            .ok_or(ObjError::UnknownSpec(ms.spec))?
            .clone();
        for clause in node.clauses {
            let mapped_path = ms.edge_map.defs().apply_leaf(&clause.path).map_err(|f| {
                ObjError::ForbiddenPath {
                    path: f.path,
                    matched_prefix: f.matched_prefix,
                    role: "define",
                }
            })?;
            clauses_by_path.entry(mapped_path).or_default().push((
                ms.spec,
                clause.path,
                ms.edge_map.clone(),
                clause.kind,
            ));
        }
    }

    // Phase 1: Check 6-form conflict lattice and build per-slot layer stacks or nested specs.
    let mut pending_nested: BTreeMap<SlotPath, SpecNode> = BTreeMap::new();
    let mut resolved_terms: BTreeMap<SlotPath, PendingTermSlot> = BTreeMap::new();
    let mut resolved_abstracts: BTreeMap<SlotPath, Term> = BTreeMap::new();

    for (path, raw_clauses) in &clauses_by_path {
        let applied: Vec<AppliedClause<'_>> = raw_clauses
            .iter()
            .map(|(spec, raw_path, em, kind)| AppliedClause {
                source_spec: *spec,
                raw_path,
                edge_map: em,
                kind,
            })
            .collect();
        match resolve_single_slot_clauses(path, &applied, &ancestor_map)? {
            SlotResolution::Abstract(contract) => {
                resolved_abstracts.insert(path.clone(), contract);
            }
            SlotResolution::Term(slot) => {
                resolved_terms.insert(path.clone(), slot);
            }
            SlotResolution::Nested(composed_spec) => {
                pending_nested.insert(path.clone(), composed_spec);
            }
        }
    }

    // Phase 2: Resolve nested objects in topological order of `LateBound` parent references.
    let nested_order = topo_sort_nested(&pending_nested)?;
    let mut resolved_nested_hashes: BTreeMap<SlotPath, SpecHash> = BTreeMap::new();
    let mut resolved_nested_objs: BTreeMap<SlotPath, ResolvedObject> = BTreeMap::new();

    for path in nested_order {
        let mut spec = pending_nested.remove(&path).expect("present");
        for edge in &mut spec.parents {
            if let ParentEdge::LateBound {
                target_slot,
                edge_map,
            } = edge
            {
                let target_hash = resolved_nested_hashes
                    .get(target_slot)
                    .copied()
                    .ok_or_else(|| ObjError::UnresolvedLateBoundParent(target_slot.clone()))?;
                *edge = ParentEdge::Static {
                    spec: target_hash,
                    edge_map: edge_map.clone(),
                };
            }
        }
        let concrete_hash = store.insert(spec);
        let resolved_child = resolve_object(store, concrete_hash)?;
        resolved_nested_hashes.insert(path.clone(), concrete_hash);
        resolved_nested_objs.insert(path, resolved_child);
    }

    // Phase 3: Compute `InterfaceHash` for all slots, then per-layer `ImplHash` topologically.
    let mut iface_hashes: BTreeMap<SlotPath, InterfaceHash> = BTreeMap::new();
    for (p, contract) in &resolved_abstracts {
        iface_hashes.insert(p.clone(), hash_interface(contract));
    }
    for (p, t) in &resolved_terms {
        iface_hashes.insert(p.clone(), hash_interface(&t.contract));
    }
    for (p, child) in &resolved_nested_objs {
        iface_hashes.insert(p.clone(), hash_nested_interface(child));
    }

    let (term_layers, impl_hashes) =
        compute_layer_and_impl_hashes(&resolved_terms, &resolved_nested_objs, &iface_hashes)?;

    // Assemble final `ResolvedObject`.
    let mut slots = BTreeMap::new();
    let mut unfulfilled_abstracts = Vec::new();

    for (p, contract) in resolved_abstracts {
        unfulfilled_abstracts.push(p.clone());
        let interface_hash = iface_hashes[&p];
        slots.insert(
            p,
            ResolvedSlot::Abstract {
                contract,
                interface_hash,
            },
        );
    }
    for (p, t) in resolved_terms {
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
    for (p, child) in resolved_nested_objs {
        let interface_hash = iface_hashes[&p];
        let impl_hash = impl_hashes[&p];
        let resolved_spec_hash = resolved_nested_hashes[&p];
        for sub_abs in &child.unfulfilled_abstracts {
            unfulfilled_abstracts.push(p.join(sub_abs));
        }
        slots.insert(
            p,
            ResolvedSlot::NestedObject {
                resolved_spec_hash,
                object: Box::new(child),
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
    })
}

struct PendingLayer {
    source_spec: SpecHash,
    contract: Term,
    term: Term,
    deps: Vec<ReadDep>,
    uses_base: bool,
}

struct PendingTermSlot {
    contract: Term,
    layers: Vec<PendingLayer>,
    contract_replaced: bool,
}

enum SlotResolution {
    Abstract(Term),
    Term(PendingTermSlot),
    Nested(SpecNode),
}

fn collect_ancestors(store: &SpecStore, spec: SpecHash, out: &mut HashSet<SpecHash>) {
    if let Some(node) = store.get(&spec) {
        for edge in &node.parents {
            if let ParentEdge::Static { spec: p, .. } = edge
                && out.insert(*p)
            {
                collect_ancestors(store, *p, out);
            }
        }
    }
}

/// Apply the 6-form conflict lattice (`abstract`, `default`, `introduce`, `override`, `extend`, `replace`).
fn resolve_single_slot_clauses(
    path: &SlotPath,
    clauses: &[AppliedClause<'_>],
    ancestors: &BTreeMap<SpecHash, HashSet<SpecHash>>,
) -> Result<SlotResolution, ObjError> {
    let mut declared = false;
    let mut strong_introducers: Vec<SpecHash> = Vec::new();
    let mut contract: Option<Term> = None;
    let mut active_layers: Vec<PendingLayer> = Vec::new();
    let mut is_default_only = false;
    let mut active_nested: Option<SpecNode> = None;
    // Track incomparable sibling branches that supplied a non-`default` modification.
    // A non-`base` override discards any incomparable sibling (whether that sibling wrapped or replaced),
    // raising `DiamondOverrideConflict` unless explicitly resolved by `replace`.
    let mut active_override_branches: Vec<SpecHash> = Vec::new();
    let mut pending_diamond_conflict: Option<(SpecHash, SpecHash)> = None;
    let mut contract_replaced = false;

    for cl in clauses {
        match cl.kind {
            ClauseKind::Abstract { contract: c } => {
                declared = true;
                if contract.is_none() {
                    contract = Some(c.clone());
                }
            }
            ClauseKind::Default { contract: c, body } => {
                declared = true;
                if contract.is_none()
                    && let Some(ct) = c
                {
                    contract = Some(ct.clone());
                }
                // `default` yields silently if a strong concrete definition already exists.
                if (active_layers.is_empty() || is_default_only) && active_nested.is_none() {
                    match body {
                        SlotBody::Term { term, deps } => {
                            let (mapped_term, mapped_deps) =
                                map_term_and_deps(term, deps, cl.raw_path, path, cl.edge_map)?;
                            let layer_ct = contract.clone().unwrap_or(Term::Type(0));
                            active_layers = vec![PendingLayer {
                                source_spec: cl.source_spec,
                                contract: layer_ct,
                                term: mapped_term,
                                deps: mapped_deps,
                                uses_base: false,
                            }];
                            is_default_only = true;
                        }
                        SlotBody::NestedSpec(spec) => {
                            active_nested = Some(map_nested_spec(spec, cl.edge_map)?);
                            is_default_only = true;
                        }
                    }
                }
            }
            ClauseKind::Introduce { contract: c, body } => {
                if !strong_introducers.is_empty() {
                    return Err(ObjError::AmbiguousIntroduction {
                        path: path.clone(),
                        first: strong_introducers[0],
                        second: cl.source_spec,
                    });
                }
                strong_introducers.push(cl.source_spec);
                declared = true;
                contract = Some(c.clone());
                is_default_only = false;
                match body {
                    SlotBody::Term { term, deps } => {
                        let (mapped_term, mapped_deps) =
                            map_term_and_deps(term, deps, cl.raw_path, path, cl.edge_map)?;
                        active_layers = vec![PendingLayer {
                            source_spec: cl.source_spec,
                            contract: c.clone(),
                            term: mapped_term,
                            deps: mapped_deps,
                            uses_base: false,
                        }];
                        active_nested = None;
                    }
                    SlotBody::NestedSpec(spec) => {
                        active_nested = Some(map_nested_spec(spec, cl.edge_map)?);
                        active_layers.clear();
                    }
                }
            }
            ClauseKind::Override {
                contract: c,
                body,
                uses_base,
            } => {
                if !declared {
                    return Err(ObjError::OverrideUndefined(path.clone()));
                }
                if let Some(new_c) = c {
                    if let Some(existing_c) = &contract
                        && existing_c != new_c
                    {
                        return Err(ObjError::OverrideContractMismatch {
                            path: path.clone(),
                            expected: existing_c.clone(),
                            found: new_c.clone(),
                        });
                    }
                    contract = Some(new_c.clone());
                }

                // Prune any previous override branch that is an ancestor of `cl.source_spec`.
                let my_ancestors = ancestors.get(&cl.source_spec);
                active_override_branches
                    .retain(|prev| !my_ancestors.is_some_and(|a| a.contains(prev)));

                if !*uses_base && !active_override_branches.is_empty() {
                    // This non-`base` override would silently discard an incomparable sibling override!
                    pending_diamond_conflict = Some((active_override_branches[0], cl.source_spec));
                }
                active_override_branches.push(cl.source_spec);
                is_default_only = false;

                match body {
                    SlotBody::Term { term, deps } => {
                        if *uses_base && active_layers.is_empty() {
                            return Err(ObjError::BaseUndefined(path.clone()));
                        }
                        let (mapped_term, mapped_deps) =
                            map_term_and_deps(term, deps, cl.raw_path, path, cl.edge_map)?;
                        let layer_ct = contract.clone().unwrap_or(Term::Type(0));
                        let layer = PendingLayer {
                            source_spec: cl.source_spec,
                            contract: layer_ct,
                            term: mapped_term,
                            deps: mapped_deps,
                            uses_base: *uses_base,
                        };
                        if *uses_base {
                            active_layers.push(layer);
                        } else {
                            active_layers = vec![layer];
                        }
                        active_nested = None;
                    }
                    SlotBody::NestedSpec(spec) => {
                        active_nested = Some(map_nested_spec(spec, cl.edge_map)?);
                        active_layers.clear();
                    }
                }
            }
            ClauseKind::Extend(delta) => {
                let Some(nested) = active_nested.as_mut() else {
                    return Err(ObjError::ExtendNonObject(path.clone()));
                };
                apply_spec_delta(nested, delta, cl.edge_map)?;
            }
            ClauseKind::Replace { contract: c, body } => {
                if !declared {
                    return Err(ObjError::OverrideUndefined(path.clone()));
                }
                // `replace` explicitly resolves any diamond conflict and allows changing contracts.
                active_override_branches.clear();
                active_override_branches.push(cl.source_spec);
                pending_diamond_conflict = None;
                is_default_only = false;
                if contract.as_ref() != Some(c) {
                    contract_replaced = true;
                }
                contract = Some(c.clone());
                match body {
                    SlotBody::Term { term, deps } => {
                        let (mapped_term, mapped_deps) =
                            map_term_and_deps(term, deps, cl.raw_path, path, cl.edge_map)?;
                        active_layers = vec![PendingLayer {
                            source_spec: cl.source_spec,
                            contract: c.clone(),
                            term: mapped_term,
                            deps: mapped_deps,
                            uses_base: false,
                        }];
                        active_nested = None;
                    }
                    SlotBody::NestedSpec(spec) => {
                        active_nested = Some(map_nested_spec(spec, cl.edge_map)?);
                        active_layers.clear();
                    }
                }
            }
        }
    }

    if let Some((first, second)) = pending_diamond_conflict {
        return Err(ObjError::DiamondOverrideConflict {
            path: path.clone(),
            first,
            second,
        });
    }

    if let Some(nested) = active_nested {
        return Ok(SlotResolution::Nested(nested));
    }
    if !active_layers.is_empty() {
        let ct = contract.unwrap_or(Term::Type(0));
        return Ok(SlotResolution::Term(PendingTermSlot {
            contract: ct,
            layers: active_layers,
            contract_replaced,
        }));
    }
    let ct = contract.ok_or_else(|| ObjError::OverrideUndefined(path.clone()))?;
    Ok(SlotResolution::Abstract(ct))
}

fn map_term_and_deps(
    term: &Term,
    deps: &[ReadDep],
    raw_slot_path: &SlotPath,
    mapped_slot_path: &SlotPath,
    edge_map: &EdgeMap,
) -> Result<(Term, Vec<ReadDep>), ObjError> {
    if edge_map.is_identity() {
        return Ok((term.clone(), deps.to_vec()));
    }
    let mut rewrites = BTreeMap::new();
    let mut mapped_deps = Vec::with_capacity(deps.len());
    for d in deps {
        let new_dep = d
            .map_edge(edge_map)
            .map_err(|(is_base, f)| ObjError::ForbiddenPath {
                path: f.path,
                matched_prefix: f.matched_prefix,
                role: if is_base {
                    "base-reference"
                } else {
                    "reference"
                },
            })?;
        match (d, &new_dep) {
            (
                ReadDep::Interface(old_p) | ReadDep::Impl(old_p),
                ReadDep::Interface(new_p) | ReadDep::Impl(new_p),
            ) => {
                let old = old_p.to_dotted();
                let new = new_p.to_dotted();
                if old != new {
                    rewrites.insert(old, new);
                }
            }
            (
                ReadDep::BaseInterface(old_p) | ReadDep::BaseImpl(old_p),
                ReadDep::BaseInterface(new_p) | ReadDep::BaseImpl(new_p),
            ) => {
                let old = old_p.base_symbol();
                let new = new_p.base_symbol();
                if old != new {
                    rewrites.insert(old, new);
                }
            }
            _ => {}
        }
        mapped_deps.push(new_dep);
    }
    // Always wire `@base.<raw_slot_path>` -> `@base.<mapped_slot_path>` (mapped via `defs`),
    // even if `deps` omitted an explicit `BaseInterface` entry.
    if raw_slot_path != mapped_slot_path {
        rewrites
            .entry(raw_slot_path.base_symbol())
            .or_insert_with(|| mapped_slot_path.base_symbol());
    }
    // Enforce hard-forbid `None` rules against any direct `Term::Global` reference too!
    check_forbidden_globals(term, edge_map)?;
    let mapped_term = if rewrites.is_empty() {
        term.clone()
    } else {
        rewrite_globals(term, &rewrites)
    };
    Ok((mapped_term, mapped_deps))
}

fn check_forbidden_globals(term: &Term, edge_map: &EdgeMap) -> Result<(), ObjError> {
    match term {
        Term::Global(name) => {
            if let Some(base_dotted) = name.strip_prefix("@base.") {
                let sp = SlotPath::from_dotted(base_dotted);
                if let Some(pfx) = edge_map.defs().explicit_forbid_match(&sp) {
                    return Err(ObjError::ForbiddenPath {
                        path: sp,
                        matched_prefix: pfx,
                        role: "base-reference",
                    });
                }
            } else {
                let sp = SlotPath::from_dotted(name);
                if let Some(pfx) = edge_map.refs().explicit_forbid_match(&sp) {
                    return Err(ObjError::ForbiddenPath {
                        path: sp,
                        matched_prefix: pfx,
                        role: "reference",
                    });
                }
            }
            Ok(())
        }
        Term::Pi {
            param_ty, body_ty, ..
        } => {
            check_forbidden_globals(param_ty, edge_map)?;
            check_forbidden_globals(body_ty, edge_map)
        }
        Term::Lam { param_ty, body, .. } => {
            check_forbidden_globals(param_ty, edge_map)?;
            check_forbidden_globals(body, edge_map)
        }
        Term::App { fun, arg } => {
            check_forbidden_globals(fun, edge_map)?;
            check_forbidden_globals(arg, edge_map)
        }
        Term::Let { ty, val, body, .. } => {
            check_forbidden_globals(ty, edge_map)?;
            check_forbidden_globals(val, edge_map)?;
            check_forbidden_globals(body, edge_map)
        }
        Term::Sigma { fst_ty, snd_ty, .. } => {
            check_forbidden_globals(fst_ty, edge_map)?;
            check_forbidden_globals(snd_ty, edge_map)
        }
        Term::Pair {
            fst, snd, sigma_ty, ..
        } => {
            check_forbidden_globals(fst, edge_map)?;
            check_forbidden_globals(snd, edge_map)?;
            check_forbidden_globals(sigma_ty, edge_map)
        }
        Term::LetPair { pair, body } => {
            check_forbidden_globals(pair, edge_map)?;
            check_forbidden_globals(body, edge_map)
        }
        Term::If {
            cond,
            then_br,
            else_br,
        } => {
            check_forbidden_globals(cond, edge_map)?;
            check_forbidden_globals(then_br, edge_map)?;
            check_forbidden_globals(else_br, edge_map)
        }
        Term::Eq { ty, lhs, rhs } => {
            check_forbidden_globals(ty, edge_map)?;
            check_forbidden_globals(lhs, edge_map)?;
            check_forbidden_globals(rhs, edge_map)
        }
        Term::Refl { ty, val } => {
            check_forbidden_globals(ty, edge_map)?;
            check_forbidden_globals(val, edge_map)
        }
        _ => Ok(()),
    }
}

fn map_nested_spec(spec: &SpecNode, edge_map: &EdgeMap) -> Result<SpecNode, ObjError> {
    if edge_map.is_identity() {
        return Ok(spec.clone());
    }
    let mut out = SpecNode {
        parents: Vec::with_capacity(spec.parents.len()),
        clauses: spec.clauses.clone(),
    };
    for edge in &spec.parents {
        match edge {
            ParentEdge::Static {
                spec: sh,
                edge_map: em,
            } => out.parents.push(ParentEdge::Static {
                spec: *sh,
                edge_map: em.clone(),
            }),
            ParentEdge::LateBound {
                target_slot,
                edge_map: em,
            } => {
                let mapped_target = edge_map.refs().apply_leaf(target_slot).map_err(|f| {
                    ObjError::ForbiddenPath {
                        path: f.path,
                        matched_prefix: f.matched_prefix,
                        role: "late-bound-parent",
                    }
                })?;
                out.parents.push(ParentEdge::LateBound {
                    target_slot: mapped_target,
                    edge_map: em.clone(),
                });
            }
        }
    }
    Ok(out)
}

fn rewrite_globals(term: &Term, rewrites: &BTreeMap<String, String>) -> Term {
    match term {
        Term::Global(name) => {
            Term::Global(rewrites.get(name).cloned().unwrap_or_else(|| name.clone()))
        }
        Term::Pi {
            mult,
            param_ty,
            body_ty,
        } => Term::Pi {
            mult: *mult,
            param_ty: Box::new(rewrite_globals(param_ty, rewrites)),
            body_ty: Box::new(rewrite_globals(body_ty, rewrites)),
        },
        Term::Lam {
            mult,
            param_ty,
            body,
        } => Term::Lam {
            mult: *mult,
            param_ty: Box::new(rewrite_globals(param_ty, rewrites)),
            body: Box::new(rewrite_globals(body, rewrites)),
        },
        Term::App { fun, arg } => Term::App {
            fun: Box::new(rewrite_globals(fun, rewrites)),
            arg: Box::new(rewrite_globals(arg, rewrites)),
        },
        Term::Let {
            mult,
            ty,
            val,
            body,
        } => Term::Let {
            mult: *mult,
            ty: Box::new(rewrite_globals(ty, rewrites)),
            val: Box::new(rewrite_globals(val, rewrites)),
            body: Box::new(rewrite_globals(body, rewrites)),
        },
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => Term::Sigma {
            fst_mult: *fst_mult,
            fst_ty: Box::new(rewrite_globals(fst_ty, rewrites)),
            snd_ty: Box::new(rewrite_globals(snd_ty, rewrites)),
        },
        Term::Pair {
            fst_mult,
            fst,
            snd,
            sigma_ty,
        } => Term::Pair {
            fst_mult: *fst_mult,
            fst: Box::new(rewrite_globals(fst, rewrites)),
            snd: Box::new(rewrite_globals(snd, rewrites)),
            sigma_ty: Box::new(rewrite_globals(sigma_ty, rewrites)),
        },
        Term::LetPair { pair, body } => Term::LetPair {
            pair: Box::new(rewrite_globals(pair, rewrites)),
            body: Box::new(rewrite_globals(body, rewrites)),
        },
        Term::If {
            cond,
            then_br,
            else_br,
        } => Term::If {
            cond: Box::new(rewrite_globals(cond, rewrites)),
            then_br: Box::new(rewrite_globals(then_br, rewrites)),
            else_br: Box::new(rewrite_globals(else_br, rewrites)),
        },
        Term::Eq { ty, lhs, rhs } => Term::Eq {
            ty: Box::new(rewrite_globals(ty, rewrites)),
            lhs: Box::new(rewrite_globals(lhs, rewrites)),
            rhs: Box::new(rewrite_globals(rhs, rewrites)),
        },
        Term::Refl { ty, val } => Term::Refl {
            ty: Box::new(rewrite_globals(ty, rewrites)),
            val: Box::new(rewrite_globals(val, rewrites)),
        },
        other => other.clone(),
    }
}

fn apply_spec_delta(
    target: &mut SpecNode,
    delta: &SpecDelta,
    edge_map: &EdgeMap,
) -> Result<(), ObjError> {
    if let Some(repl) = &delta.replace_parents {
        target.parents = repl.clone();
    }
    if !delta.remove_parents.is_empty() {
        target.parents.retain(|edge| match edge {
            ParentEdge::Static { spec, .. } => !delta.remove_parents.contains(spec),
            ParentEdge::LateBound { .. } => true,
        });
    }
    for edge in &delta.add_parents {
        let mapped_edge = match edge {
            ParentEdge::Static { spec, edge_map: em } => ParentEdge::Static {
                spec: *spec,
                edge_map: em.clone(),
            },
            ParentEdge::LateBound {
                target_slot,
                edge_map: em,
            } => {
                let mapped_target = edge_map.refs().apply_leaf(target_slot).map_err(|f| {
                    ObjError::ForbiddenPath {
                        path: f.path,
                        matched_prefix: f.matched_prefix,
                        role: "late-bound-parent",
                    }
                })?;
                ParentEdge::LateBound {
                    target_slot: mapped_target,
                    edge_map: em.clone(),
                }
            }
        };
        target.parents.push(mapped_edge);
    }
    for clause in &delta.clauses {
        target.clauses.push(clause.clone());
    }
    Ok(())
}

fn topo_sort_nested(nested: &BTreeMap<SlotPath, SpecNode>) -> Result<Vec<SlotPath>, ObjError> {
    let mut visited: BTreeSet<SlotPath> = BTreeSet::new();
    let mut visiting: BTreeSet<SlotPath> = BTreeSet::new();
    let mut order = Vec::with_capacity(nested.len());

    fn dfs(
        path: &SlotPath,
        nested: &BTreeMap<SlotPath, SpecNode>,
        visited: &mut BTreeSet<SlotPath>,
        visiting: &mut BTreeSet<SlotPath>,
        order: &mut Vec<SlotPath>,
    ) -> Result<(), ObjError> {
        if visited.contains(path) {
            return Ok(());
        }
        if !visiting.insert(path.clone()) {
            return Err(ObjError::LateBoundParentCycle(path.clone()));
        }
        if let Some(spec) = nested.get(path) {
            for edge in &spec.parents {
                if let ParentEdge::LateBound { target_slot, .. } = edge
                    && nested.contains_key(target_slot)
                {
                    dfs(target_slot, nested, visited, visiting, order)?;
                }
            }
        }
        visiting.remove(path);
        visited.insert(path.clone());
        order.push(path.clone());
        Ok(())
    }

    for path in nested.keys() {
        dfs(path, nested, &mut visited, &mut visiting, &mut order)?;
    }
    Ok(order)
}

fn hash_interface(contract: &Term) -> InterfaceHash {
    let mut h = InterfaceHash::hasher();
    contract.encode(&mut h);
    InterfaceHash::from_digest(h.finish())
}

fn hash_nested_interface(child: &ResolvedObject) -> InterfaceHash {
    let mut h = InterfaceHash::hasher();
    h.write_usize(child.slots.len());
    for (p, s) in &child.slots {
        p.encode(&mut h);
        h.write_digest(s.interface_hash().digest());
    }
    InterfaceHash::from_digest(h.finish())
}

type LayerMap = BTreeMap<SlotPath, Vec<SlotLayer>>;

fn compute_layer_and_impl_hashes(
    terms: &BTreeMap<SlotPath, PendingTermSlot>,
    nested: &BTreeMap<SlotPath, ResolvedObject>,
    iface_hashes: &BTreeMap<SlotPath, InterfaceHash>,
) -> Result<(LayerMap, BTreeMap<SlotPath, ImplHash>), ObjError> {
    let mut impl_out: BTreeMap<SlotPath, ImplHash> = BTreeMap::new();
    let mut layer_out: LayerMap = BTreeMap::new();

    for (p, child) in nested {
        let mut h = ImplHash::hasher();
        h.write_digest(child.root_spec.digest());
        h.write_usize(child.slots.len());
        for (sp, ss) in &child.slots {
            sp.encode(&mut h);
            h.write_digest(ss.interface_hash().digest());
            if let Some(ih) = ss.impl_hash() {
                h.write_u8(1).write_digest(ih.digest());
            } else {
                h.write_u8(0);
            }
        }
        impl_out.insert(p.clone(), ImplHash::from_digest(h.finish()));
    }

    let mut visiting: BTreeSet<SlotPath> = BTreeSet::new();
    for p in terms.keys() {
        compute_term_layers(
            p,
            terms,
            iface_hashes,
            &mut layer_out,
            &mut impl_out,
            &mut visiting,
        )?;
    }
    Ok((layer_out, impl_out))
}

fn compute_term_layers(
    path: &SlotPath,
    terms: &BTreeMap<SlotPath, PendingTermSlot>,
    iface_hashes: &BTreeMap<SlotPath, InterfaceHash>,
    layer_out: &mut LayerMap,
    impl_out: &mut BTreeMap<SlotPath, ImplHash>,
    visiting: &mut BTreeSet<SlotPath>,
) -> Result<ImplHash, ObjError> {
    if let Some(&cached) = impl_out.get(path) {
        return Ok(cached);
    }
    if !visiting.insert(path.clone()) {
        return Err(ObjError::SlotDependencyCycle(path.clone()));
    }

    let slot = &terms[path];
    let mut built_layers: Vec<SlotLayer> = Vec::with_capacity(slot.layers.len());
    // Compute each layer's `impl_hash` independently so cooperative layers cache per-layer!
    // Simultaneously compute the whole-slot `impl_hash` (combining all layer hashes so
    // `ReadDep::Impl` consumers see changes in any layer).
    let mut slot_impl_h = ImplHash::hasher();
    slot_impl_h.write_usize(slot.layers.len());

    for (idx, pending) in slot.layers.iter().enumerate() {
        let layer_iface = hash_interface(&pending.contract);
        let mut sorted_deps = pending.deps.clone();
        sorted_deps.sort();
        sorted_deps.dedup();

        let mut lh = ImplHash::hasher();
        pending.contract.encode(&mut lh);
        pending.term.encode(&mut lh);
        lh.write_bool(pending.uses_base);
        lh.write_usize(sorted_deps.len());

        // If `uses_base`, include the prior layer's InterfaceHash (default opaque) or
        // ImplHash (when `ReadDep::BaseImpl` is requested).
        if pending.uses_base && idx > 0 {
            let prev = &built_layers[idx - 1];
            let transparent_base = sorted_deps
                .iter()
                .any(|d| matches!(d, ReadDep::BaseImpl(bp) if bp == path));
            if transparent_base {
                lh.write_u8(1).write_digest(prev.impl_hash.digest());
            } else {
                lh.write_u8(0).write_digest(prev.interface_hash.digest());
            }
        }

        for dep in &sorted_deps {
            match dep {
                ReadDep::Interface(dp) => {
                    lh.write_u8(0);
                    dp.encode(&mut lh);
                    if let Some(&ih) = iface_hashes.get(dp) {
                        lh.write_digest(ih.digest());
                    }
                }
                ReadDep::Impl(dp) => {
                    lh.write_u8(1);
                    dp.encode(&mut lh);
                    if terms.contains_key(dp) {
                        let dep_impl = compute_term_layers(
                            dp,
                            terms,
                            iface_hashes,
                            layer_out,
                            impl_out,
                            visiting,
                        )?;
                        lh.write_digest(dep_impl.digest());
                    } else if let Some(&cached_impl) = impl_out.get(dp) {
                        lh.write_digest(cached_impl.digest());
                    } else if let Some(&ih) = iface_hashes.get(dp) {
                        lh.write_digest(ih.digest());
                    }
                }
                ReadDep::BaseInterface(bp) => {
                    lh.write_u8(2);
                    bp.encode(&mut lh);
                }
                ReadDep::BaseImpl(bp) => {
                    lh.write_u8(3);
                    bp.encode(&mut lh);
                }
            }
        }

        let layer_impl = ImplHash::from_digest(lh.finish());
        slot_impl_h.write_digest(layer_impl.digest());
        built_layers.push(SlotLayer {
            source_spec: pending.source_spec,
            contract: pending.contract.clone(),
            term: pending.term.clone(),
            deps: pending.deps.clone(),
            uses_base: pending.uses_base,
            interface_hash: layer_iface,
            impl_hash: layer_impl,
        });
    }

    visiting.remove(path);
    let slot_impl = ImplHash::from_digest(slot_impl_h.finish());
    layer_out.insert(path.clone(), built_layers);
    impl_out.insert(path.clone(), slot_impl);
    Ok(slot_impl)
}
