//! Incremental per-layer elaboration and verification cache keyed by
//! `(layer_interface_hash, layer_impl_hash)`.
//!
//! - Slots depending on a sibling via `ReadDep::Interface` hash only that sibling's
//!   `InterfaceHash` (opaque body) and achieve `O(1)` cache reuse on body overrides.
//! - Cooperative `uses_prior: true` override layers check and cache **per layer**:
//!   editing a top wrapper reuses all lower layers' cache entries, and overriding a
//!   prior/lower layer's body while preserving its contract reuses opaque wrappers above it!

use std::collections::{BTreeSet, HashSet};

use glam_hash::{CanonicalHasher, Digest, FactHash, SpecHash};
use glam_kernel::{CtorDecl, Env, Usage, check, type_resource_mode};

use crate::ObjError;
use crate::path::SlotPath;
use crate::resolve::{ResolvedObject, ResolvedSlot, elaborate_layers, resolve_object};
use crate::spec::{ReadDep, SpecStore};

/// Persistent/in-memory derived cache of verified per-layer `FactHash`es.
#[derive(Clone, Debug, Default)]
pub struct CheckCache {
    verified_facts: HashSet<FactHash>,
}

impl CheckCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.verified_facts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.verified_facts.is_empty()
    }

    pub fn insert_fact(&mut self, fact: FactHash) {
        self.verified_facts.insert(fact);
    }

    pub fn contains(&self, fact: &FactHash) -> bool {
        self.verified_facts.contains(fact)
    }

    pub fn iter_facts(&self) -> impl Iterator<Item = &FactHash> {
        self.verified_facts.iter()
    }
}

/// Summary of checking an object (including exact per-layer cache hit/miss counts).
#[derive(Clone, Debug)]
pub struct CheckReport {
    pub resolved: ResolvedObject,
    /// Number of concrete slot layers freshly checked by `glam-kernel`.
    pub checked_slots: usize,
    /// Number of concrete slot layers satisfied from `CheckCache` without re-checking.
    pub cached_slots: usize,
}

/// Resolve and incrementally QTT-check all concrete slot layers of `root`.
pub fn check_object(
    store: &mut SpecStore,
    cache: &mut CheckCache,
    base_env: &Env,
    root: SpecHash,
) -> Result<CheckReport, ObjError> {
    let resolved = resolve_object(store, root)?;
    let mut checked_slots = 0;
    let mut cached_slots = 0;
    check_resolved(
        &resolved,
        cache,
        base_env,
        &mut checked_slots,
        &mut cached_slots,
    )?;
    Ok(CheckReport {
        resolved,
        checked_slots,
        cached_slots,
    })
}

fn check_resolved(
    obj: &ResolvedObject,
    cache: &mut CheckCache,
    base_env: &Env,
    checked_slots: &mut usize,
    cached_slots: &mut usize,
) -> Result<(), ObjError> {
    // Register all user-declared `(:data ...)` inductives and nominal `:opaque`/`:linear`/`:unique`
    // `(:struct ...)` types into a derived `Env`, hashing their interfaces into `data_digest`.
    let mut env_with_data = base_env.clone();
    let mut data_digest_h = FactHash::hasher();
    let mut has_data = false;
    for (path, slot) in &obj.slots {
        if let ResolvedSlot::DataDecl {
            params,
            ctors,
            mode,
            interface_hash,
            ..
        } = slot
        {
            has_data = true;
            data_digest_h
                .write_path(&path.0)
                .write_digest(interface_hash.digest());
            env_with_data
                .register_inductive_with_mode(
                    path.to_dotted(),
                    params.clone(),
                    ctors.clone(),
                    *mode,
                )
                .map_err(|err| ObjError::KernelCheckFailed {
                    slot: path.clone(),
                    err,
                })?;
        }
    }
    let nominal_structs: Vec<_> = obj
        .slots
        .iter()
        .filter_map(|(path, slot)| match slot {
            ResolvedSlot::StructDecl {
                fields,
                is_opaque,
                mode,
                interface_hash,
                ..
            } if *is_opaque || mode.is_substructural() => {
                Some((path, fields, *mode, *interface_hash))
            }
            _ => None,
        })
        .collect();
    for (path, fields, mode, interface_hash) in nominal_structs {
        has_data = true;
        data_digest_h
            .write_path(&path.0)
            .write_digest(interface_hash.digest());
        let ctor_fields: Vec<(Usage, _)> = fields
            .iter()
            .map(|(_, fty)| {
                let u = if type_resource_mode(&env_with_data, fty).is_substructural() {
                    Usage::One
                } else {
                    Usage::Many
                };
                (u, fty.clone())
            })
            .collect();
        env_with_data
            .register_inductive_with_mode(
                path.to_dotted(),
                Vec::new(),
                vec![CtorDecl {
                    name: "Mk".to_string(),
                    fields: ctor_fields,
                }],
                mode,
            )
            .map_err(|err| ObjError::KernelCheckFailed {
                slot: path.clone(),
                err,
            })?;
    }
    let data_digest = has_data.then(|| data_digest_h.finish());

    for (path, slot) in &obj.slots {
        match slot {
            ResolvedSlot::Abstract { .. }
            | ResolvedSlot::DataDecl { .. }
            | ResolvedSlot::StructDecl { .. } => {}
            ResolvedSlot::Term { layers, .. } => {
                for (idx, layer) in layers.iter().enumerate() {
                    let mut fh = FactHash::hasher();
                    fh.write_digest(layer.interface_hash.digest())
                        .write_digest(layer.impl_hash.digest());
                    if let Some(dd) = data_digest {
                        fh.write_digest(dd);
                    }
                    let fact_key = FactHash::from_digest(fh.finish());

                    if cache.verified_facts.contains(&fact_key) {
                        *cached_slots += 1;
                        continue;
                    }

                    // Elaborate minimal local kernel `Env` for this layer's exact footprint.
                    let mut local_env = env_with_data.clone();

                    // Bind `@prior.<path>` to the preceding layer `layers[idx - 1]` when cooperative.
                    if layer.uses_prior && idx > 0 {
                        let prev = &layers[idx - 1];
                        let transparent_prior = layer.deps.iter().any(
                            |d| matches!(d, ReadDep::PriorImpl { path: bp, .. } if bp == path),
                        );
                        if transparent_prior {
                            let prev_term = elaborate_layers(path, &layers[..idx]);
                            local_env.insert_transparent(
                                path.prior_symbol(0),
                                prev.contract.clone(),
                                prev_term,
                            );
                        } else {
                            local_env.insert_opaque(path.prior_symbol(0), prev.contract.clone());
                        }
                    }

                    let mut visited_impls = HashSet::new();
                    for dep in &layer.deps {
                        match dep {
                            ReadDep::Interface { path: dp, .. } => {
                                let target = obj.slots.get(dp).ok_or_else(|| {
                                    ObjError::MissingDependency {
                                        from: path.clone(),
                                        missing: dp.clone(),
                                    }
                                })?;
                                match target {
                                    ResolvedSlot::Abstract { contract: ct, .. }
                                    | ResolvedSlot::Term { contract: ct, .. } => {
                                        let name = dp.to_dotted();
                                        if local_env.get(&name).is_none() {
                                            local_env.insert_opaque(name, ct.clone());
                                        }
                                    }
                                    ResolvedSlot::DataDecl { .. }
                                    | ResolvedSlot::StructDecl { .. } => {}
                                }
                            }
                            ReadDep::Impl { path: dp, .. } => {
                                insert_impl_dep_transitive(
                                    obj,
                                    path,
                                    dp,
                                    &mut local_env,
                                    &mut visited_impls,
                                )?;
                            }
                            ReadDep::PriorInterface { .. } | ReadDep::PriorImpl { .. } => {}
                        }
                    }

                    check(&local_env, &layer.term, &layer.contract).map_err(|err| {
                        ObjError::KernelCheckFailed {
                            slot: path.clone(),
                            err,
                        }
                    })?;

                    cache.verified_facts.insert(fact_key);
                    *checked_slots += 1;
                }
            }
        }
    }
    Ok(())
}

/// Insert a `ReadDep::Impl(dp)` transparently into `local_env`, along with any transitive
/// `ReadDep::Impl` dependencies of `dp` (enabling transparent Record type aliases like
/// `X86Cursor -> X86State` to unfold cleanly in `whnf`!).
fn insert_impl_dep_transitive(
    obj: &ResolvedObject,
    requester: &SlotPath,
    dp: &SlotPath,
    local_env: &mut Env,
    visited: &mut HashSet<SlotPath>,
) -> Result<(), ObjError> {
    if !visited.insert(dp.clone()) {
        return Ok(());
    }
    let target = obj
        .slots
        .get(dp)
        .ok_or_else(|| ObjError::MissingDependency {
            from: requester.clone(),
            missing: dp.clone(),
        })?;
    match target {
        ResolvedSlot::Term {
            contract: ct,
            layers: dep_layers,
            ..
        } => {
            for d in target.all_deps() {
                if let ReadDep::Impl { path: sub_dp, .. } = d {
                    insert_impl_dep_transitive(obj, dp, sub_dp, local_env, visited)?;
                } else if let ReadDep::Interface { path: sub_dp, .. } = d
                    && let Some(
                        ResolvedSlot::Abstract { contract: sct, .. }
                        | ResolvedSlot::Term { contract: sct, .. },
                    ) = obj.slots.get(sub_dp)
                {
                    let name = sub_dp.to_dotted();
                    if local_env.get(&name).is_none() {
                        local_env.insert_opaque(name, sct.clone());
                    }
                }
            }
            let body = elaborate_layers(dp, dep_layers);
            local_env.insert_transparent(dp.to_dotted(), ct.clone(), body);
        }
        ResolvedSlot::Abstract { contract: ct, .. } => {
            local_env.insert_opaque(dp.to_dotted(), ct.clone());
        }
        ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. } => {}
    }
    Ok(())
}

/// Inspect a single slot's exact blast radius: all slots in `obj` whose footprint
/// references `target` (either via `Interface` or `Impl`).
pub fn blast_radius(obj: &ResolvedObject, target: &SlotPath) -> (Vec<SlotPath>, Vec<SlotPath>) {
    let mut iface_dependents = Vec::new();
    let mut impl_dependents = Vec::new();
    for (p, slot) in &obj.slots {
        if let ResolvedSlot::Term { .. } = slot {
            for d in slot.all_deps() {
                match d {
                    ReadDep::Interface { path: dp, .. } if dp == target => {
                        iface_dependents.push(p.clone())
                    }
                    ReadDep::Impl { path: dp, .. } if dp == target => {
                        impl_dependents.push(p.clone())
                    }
                    _ => {}
                }
            }
        }
    }
    (iface_dependents, impl_dependents)
}

/// Compute the transitive runtime evaluation dependency cone of `root_slot` across ALL
/// `ReadDep` edges (`Interface`, `Impl`, `BaseInterface`, `BaseImpl`).
///
/// Any edit outside `eval_cone(obj, P)` cannot change the evaluated value of slot `P`.
pub fn eval_cone(obj: &ResolvedObject, root_slot: &SlotPath) -> BTreeSet<SlotPath> {
    let mut cone = BTreeSet::new();
    let mut stack = vec![root_slot.clone()];
    while let Some(cur) = stack.pop() {
        if !cone.insert(cur.clone()) {
            continue;
        }
        if let Some(slot) = obj.slots.get(&cur) {
            for dep in slot.all_deps() {
                let target = dep.path();
                if !cone.contains(target) {
                    stack.push(target.clone());
                }
            }
        }
    }
    cone
}

/// Content hash of a slot's full runtime evaluation dependency cone (`O(cone)`).
///
/// Identical before and after a mutation iff the evaluated value of `root_slot`
/// is mathematically guaranteed to be identical.
pub fn eval_cone_hash(obj: &ResolvedObject, root_slot: &SlotPath) -> Digest {
    let cone = eval_cone(obj, root_slot);
    let mut h = CanonicalHasher::new(b"glam:eval-cone:v1");
    h.write_path(&root_slot.0).write_usize(cone.len());
    for sp in &cone {
        h.write_path(&sp.0);
        if let Some(slot) = obj.slots.get(sp) {
            h.write_u8(1).write_digest(slot.interface_hash().digest());
            if let Some(ih) = slot.impl_hash() {
                h.write_u8(1).write_digest(ih.digest());
            } else {
                h.write_u8(0);
            }
        } else {
            h.write_u8(0);
        }
    }
    h.finish()
}
