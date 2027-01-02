//! Incremental per-layer elaboration and verification cache keyed by
//! `(layer_interface_hash, layer_impl_hash)`.
//!
//! - Slots depending on a sibling via `ReadDep::Interface` hash only that sibling's
//!   `InterfaceHash` (opaque body) and achieve `O(1)` cache reuse on body overrides.
//! - Cooperative `uses_prior: true` override layers check and cache **per layer**:
//!   editing a top wrapper reuses all lower layers' cache entries, and overriding a
//!   prior/lower layer's body while preserving its contract reuses opaque wrappers above it!

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use glam_hash::{CanonicalHasher, Digest, FactHash, SpecHash};
use glam_kernel::{
    BuiltinId, CtorDecl, Decl, Env, GlobalKey, InductiveSpec, Term, Usage, check, infer_closed,
    infer_with_locals, is_copyable_type_with_locals, type_resource_mode, whnf,
};

use crate::ObjError;
use crate::path::SlotPath;
use crate::resolve::{
    MAX_PRIOR_ELAB_NODES, ResolvedObject, ResolvedSlot, count_term_nodes_capped, elaborate_layers,
    resolve_object,
};
use crate::spec::{ReadDep, SpecStore};

/// Per-`check_resolved` memoized `Arc<Decl>` + proof-builtin table so `insert_impl_dep_transitive`
/// and `ReadDep::Interface` reuse elaborated slot declarations in `O(1)` (`R2H-HC-04`).
type CachedSlotDecl = (Arc<Decl>, Vec<BuiltinId>, Vec<String>);

/// Target for inserting `Decl`s into either an owned `Env` or a scoped `EnvOverlayGuard`
/// (`R3H-HC-02`: eliminates `O(N^2)` `Env::clone()` across per-slot/per-layer checks & printing).
pub(crate) trait EnvSink {
    fn env_mut(&mut self) -> &mut Env;
    fn put_decl_arc(&mut self, key: GlobalKey, decl: Arc<Decl>);
}

impl EnvSink for Env {
    fn env_mut(&mut self) -> &mut Env {
        self
    }
    fn put_decl_arc(&mut self, key: GlobalKey, decl: Arc<Decl>) {
        self.insert_decl_arc(key, decl);
    }
}

/// Scoped reversible overlay over `Env.decls` (`R3H-HC-02`): records ONLY modified/inserted
/// `GlobalKey`s and restores them in reverse order on `Drop` (`O(|overlay|)` vs `O(|Env.decls|)`).
pub(crate) struct EnvOverlayGuard<'a> {
    env: &'a mut Env,
    saved: Vec<(GlobalKey, Option<Arc<Decl>>)>,
    touched: HashSet<GlobalKey>,
}

impl<'a> EnvOverlayGuard<'a> {
    pub(crate) fn new(env: &'a mut Env) -> Self {
        Self {
            env,
            saved: Vec::new(),
            touched: HashSet::new(),
        }
    }

    pub(crate) fn insert_decl_arc(&mut self, key: GlobalKey, decl: Arc<Decl>) {
        let prev = self.env.insert_decl_arc(key.clone(), decl);
        if self.touched.insert(key.clone()) {
            self.saved.push((key, prev));
        }
    }

    pub(crate) fn insert_opaque(&mut self, key: GlobalKey, ty: Term) {
        self.insert_decl_arc(key, Arc::new(Decl { ty, body: None }));
    }

    pub(crate) fn insert_transparent(&mut self, key: GlobalKey, ty: Term, body: Term) {
        self.insert_decl_arc(
            key,
            Arc::new(Decl {
                ty,
                body: Some(body),
            }),
        );
    }

    pub(crate) fn env(&self) -> &Env {
        self.env
    }

    pub(crate) fn env_mut(&mut self) -> &mut Env {
        self.env
    }
}

impl EnvSink for EnvOverlayGuard<'_> {
    fn env_mut(&mut self) -> &mut Env {
        self.env
    }
    fn put_decl_arc(&mut self, key: GlobalKey, decl: Arc<Decl>) {
        self.insert_decl_arc(key, decl);
    }
}

impl Drop for EnvOverlayGuard<'_> {
    fn drop(&mut self) {
        for (key, prev) in self.saved.drain(..).rev() {
            match prev {
                Some(d) => {
                    self.env.insert_decl_arc(key, d);
                }
                None => {
                    self.env.remove(&key);
                }
            }
        }
    }
}

/// Strip any `GlobalKey::Slot` declarations in `env` shadowed by `obj.slots` in `O(|env.decls|)`
/// instead of `O(|obj.slots|)` (`R1H-HC-01`, `R3H-HC-02`: 0 iterations for `std_eval_env()`).
pub(crate) fn strip_shadowed_base_slots(env: &mut Env, obj: &ResolvedObject) {
    let to_remove: Vec<GlobalKey> = env
        .iter_decls()
        .filter_map(|(k, _)| match k {
            GlobalKey::Slot(sym) if obj.slots.contains_key(&SlotPath::from_dotted(sym)) => {
                Some(k.clone())
            }
            _ => None,
        })
        .collect();
    for k in to_remove {
        env.remove(&k);
    }
}

#[derive(Default)]
pub(crate) struct SlotDeclCache {
    opaque: HashMap<SlotPath, CachedSlotDecl>,
    transparent: HashMap<SlotPath, CachedSlotDecl>,
}

impl SlotDeclCache {
    pub(crate) fn insert_opaque(&mut self, env: &mut impl EnvSink, dp: &SlotPath, ct: &Term) {
        let (decl, builtins, recs) = self.opaque.entry(dp.clone()).or_insert_with(|| {
            let mut bset = BTreeSet::new();
            crate::abelian::collect_used_proof_builtins(ct, &mut bset);
            let mut rset = BTreeSet::new();
            crate::infer::collect_used_synthetic_records(ct, &mut rset);
            (
                Arc::new(Decl {
                    ty: ct.clone(),
                    body: None,
                }),
                bset.into_iter().collect(),
                rset.into_iter().collect(),
            )
        });
        for r in recs {
            crate::infer::ensure_canonical_record_registered(env.env_mut(), r);
        }
        crate::abelian::insert_proof_builtins(env.env_mut(), builtins);
        env.put_decl_arc(GlobalKey::slot(dp.env_symbol()), Arc::clone(decl));
    }

    pub(crate) fn insert_transparent(
        &mut self,
        env: &mut impl EnvSink,
        dp: &SlotPath,
        ct: &Term,
        layers: &[crate::resolve::SlotLayer],
    ) {
        let (decl, builtins, recs) = self.transparent.entry(dp.clone()).or_insert_with(|| {
            let body = elaborate_layers(dp, layers);
            let mut bset = BTreeSet::new();
            crate::abelian::collect_used_proof_builtins(ct, &mut bset);
            crate::abelian::collect_used_proof_builtins(&body, &mut bset);
            let mut rset = BTreeSet::new();
            crate::infer::collect_used_synthetic_records(ct, &mut rset);
            crate::infer::collect_used_synthetic_records(&body, &mut rset);
            (
                Arc::new(Decl {
                    ty: ct.clone(),
                    body: Some(body),
                }),
                bset.into_iter().collect(),
                rset.into_iter().collect(),
            )
        });
        for r in recs {
            crate::infer::ensure_canonical_record_registered(env.env_mut(), r);
        }
        crate::abelian::insert_proof_builtins(env.env_mut(), builtins);
        env.put_decl_arc(GlobalKey::slot(dp.env_symbol()), Arc::clone(decl));
    }
}

/// Deterministic cryptographic fingerprint of a kernel `Env` (all decls + inductives)
/// so `CheckCache` never returns stale hits across distinct `base_env`s (AUD-034).
fn hash_base_env(env: &Env) -> Digest {
    let mut h = CanonicalHasher::new(b"glam:base-env:v3");
    let decls: Vec<_> = env.iter_decls().collect();
    h.write_usize(decls.len());
    for (key, decl) in decls {
        key.encode(&mut h);
        decl.ty.encode(&mut h);
        match &decl.body {
            None => _ = h.write_u8(0),
            Some(body) => {
                h.write_u8(1);
                body.encode(&mut h);
            }
        }
    }
    let inds: Vec<_> = env.iter_inductives().collect();
    h.write_usize(inds.len());
    for (name, ind) in inds {
        h.write_str(name)
            .write_u8(ind.mode.tag())
            .write_u32(ind.level)
            .write_bool(ind.is_recursive)
            .write_bool(ind.is_prop)
            .write_bool(ind.allows_large_elim);
        h.write_usize(ind.param_strictly_positive.len());
        for &sp in &ind.param_strictly_positive {
            h.write_bool(sp);
        }
        h.write_usize(ind.params.len());
        for (u, pty) in &ind.params {
            h.write_u8(u.tag());
            pty.encode(&mut h);
        }
        h.write_usize(ind.indices.len());
        for (u, ity) in &ind.indices {
            h.write_u8(u.tag());
            ity.encode(&mut h);
        }
        h.write_usize(ind.ctors.len());
        for ctor in &ind.ctors {
            h.write_str(&ctor.name).write_usize(ctor.fields.len());
            for (u, fty) in &ctor.fields {
                h.write_u8(u.tag());
                fty.encode(&mut h);
            }
            h.write_usize(ctor.ret_indices.len());
            for r in &ctor.ret_indices {
                r.encode(&mut h);
            }
        }
    }
    h.finish()
}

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
    /// Exact `FactHash` keys hit during this check (avoids `O(total_db_facts)` hit updates).
    pub hit_facts: Vec<FactHash>,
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
    let mut hit_facts = Vec::new();
    check_resolved(
        &resolved,
        cache,
        base_env,
        &mut checked_slots,
        &mut cached_slots,
        &mut hit_facts,
    )?;
    Ok(CheckReport {
        resolved,
        checked_slots,
        cached_slots,
        hit_facts,
    })
}

fn check_resolved(
    obj: &ResolvedObject,
    cache: &mut CheckCache,
    base_env: &Env,
    checked_slots: &mut usize,
    cached_slots: &mut usize,
    hit_facts: &mut Vec<FactHash>,
) -> Result<(), ObjError> {
    // Register all user-declared `(:data ...)` inductives and nominal `:opaque`/`:linear`/`:unique`
    // `(:struct ...)` types into a derived `Env`, hashing their interfaces into `data_digest`.
    let mut env_with_data = base_env.clone();
    let mut schema_env = base_env.clone();
    // `R1H-HC-01` & `R3H-HC-02`: strip any `base_env` slot decls shadowed by `obj.slots` in
    // `O(|base_env.decls|)` so `env_with_data` and `schema_env` never leak stale declarations!
    strip_shadowed_base_slots(&mut env_with_data, obj);
    strip_shadowed_base_slots(&mut schema_env, obj);
    // `R2H-HC-02`: hash the POST-shadowing effective `base_env` (before user inductives are
    // registered) so shadowing a `base_env` decl cannot reuse a stale `CheckCache` hit!
    let base_env_digest = hash_base_env(&env_with_data);
    let mut decl_cache = SlotDeclCache::default();
    let mut data_digest_h = FactHash::hasher();
    let mut has_data = false;

    // Populate `schema_env` with all transparent type aliases, opaque slot contracts,
    // and canonical synthetic record inductives BEFORE registering user inductives so aliases
    // and records unfold during positivity/first-order/mode checks (AUD-033), while keeping
    // `env_with_data` strictly free of non-dep slot decls.
    for (path, slot) in &obj.slots {
        match slot {
            ResolvedSlot::Abstract { contract, .. } => {
                crate::infer::register_used_synthetic_records(&mut schema_env, contract);
                crate::abelian::insert_used_proof_builtins(&mut schema_env, contract);
                // Always override shadowed `base_env` decls with this object's slot (`R3-S2-01`).
                schema_env.insert_opaque(GlobalKey::slot(path.env_symbol()), contract.clone());
            }
            ResolvedSlot::Term {
                contract, layers, ..
            } => {
                crate::infer::register_used_synthetic_records(&mut schema_env, contract);
                crate::abelian::insert_used_proof_builtins(&mut schema_env, contract);
                for l in layers {
                    crate::infer::register_used_synthetic_records(&mut schema_env, &l.contract);
                    crate::infer::register_used_synthetic_records(&mut schema_env, &l.term);
                    crate::abelian::insert_used_proof_builtins(&mut schema_env, &l.contract);
                    crate::abelian::insert_used_proof_builtins(&mut schema_env, &l.term);
                }
                let name = path.env_symbol();
                if crate::infer::is_type_alias_contract(contract) {
                    schema_env.insert_transparent(
                        GlobalKey::slot(name),
                        contract.clone(),
                        elaborate_layers(path, layers),
                    );
                } else {
                    schema_env.insert_opaque(GlobalKey::slot(name), contract.clone());
                }
            }
            ResolvedSlot::DataDecl {
                params,
                indices,
                ctors,
                ..
            } => {
                for (_, pty) in params.iter().chain(indices.iter()) {
                    crate::infer::register_used_synthetic_records(&mut schema_env, pty);
                    crate::abelian::insert_used_proof_builtins(&mut schema_env, pty);
                }
                for c in ctors {
                    for (_, fty) in &c.fields {
                        crate::infer::register_used_synthetic_records(&mut schema_env, fty);
                        crate::abelian::insert_used_proof_builtins(&mut schema_env, fty);
                    }
                    for r in &c.ret_indices {
                        crate::infer::register_used_synthetic_records(&mut schema_env, r);
                        crate::abelian::insert_used_proof_builtins(&mut schema_env, r);
                    }
                }
            }
            ResolvedSlot::StructDecl { fields, .. } => {
                for (_, fty) in fields {
                    crate::infer::register_used_synthetic_records(&mut schema_env, fty);
                    crate::abelian::insert_used_proof_builtins(&mut schema_env, fty);
                }
            }
        }
    }

    // Collect all `DataDecl`s and nominal `StructDecl`s for one atomic group registration.
    // Expose every schema's explicit `impl_deps` AND any type-alias `ReadDep::Impl` callees
    // referenced by schemas inside a dedicated `reg_env` (copied ONLY when schemas actually
    // unfold non-aliases) so inductive checking unfolds `(:unfold f)` / alias-unfolded callees
    // without leaking non-alias bodies into `schema_env` or `env_with_data` (`R20-HB-04`/`HB-05`)!
    let mut schema_worklist: Vec<String> = Vec::new();
    let mut schema_explicit_impls: Vec<(SlotPath, SlotPath)> = Vec::new();
    for (path, slot) in &obj.slots {
        match slot {
            ResolvedSlot::DataDecl {
                params,
                indices,
                ctors,
                impl_deps,
                ..
            } => {
                has_data = true;
                for dp in impl_deps {
                    schema_explicit_impls.push((path.clone(), dp.clone()));
                }
                let mut refs = BTreeSet::new();
                for (_, pty) in params.iter().chain(indices.iter()) {
                    crate::infer::collect_term_globals(pty, &mut refs);
                }
                for c in ctors {
                    for (_, fty) in &c.fields {
                        crate::infer::collect_term_globals(fty, &mut refs);
                    }
                    for r in &c.ret_indices {
                        crate::infer::collect_term_globals(r, &mut refs);
                    }
                }
                schema_worklist.extend(refs);
            }
            ResolvedSlot::StructDecl {
                fields,
                is_opaque,
                mode,
                impl_deps,
                ..
            } if *is_opaque || mode.is_substructural() => {
                has_data = true;
                for dp in impl_deps {
                    schema_explicit_impls.push((path.clone(), dp.clone()));
                }
                let mut refs = BTreeSet::new();
                for (_, fty) in fields {
                    crate::infer::collect_term_globals(fty, &mut refs);
                }
                schema_worklist.extend(refs);
            }
            _ => {}
        }
    }
    let mut alias_refs: BTreeSet<SlotPath> = BTreeSet::new();
    if has_data {
        let mut seen_schema_refs: BTreeSet<String> = BTreeSet::new();
        while let Some(g) = schema_worklist.pop() {
            if !seen_schema_refs.insert(g.clone()) {
                continue;
            }
            let gsp = SlotPath::from_dotted(&g);
            if let Some(ResolvedSlot::Term {
                contract, layers, ..
            }) = obj.slots.get(&gsp)
                && crate::infer::is_type_alias_contract(contract)
            {
                alias_refs.insert(gsp.clone());
                for l in layers {
                    for d in &l.deps {
                        if let ReadDep::Impl { path: dp, .. } = d {
                            schema_explicit_impls.push((gsp.clone(), dp.clone()));
                        }
                    }
                }
                let mut next = BTreeSet::new();
                crate::infer::collect_term_globals(contract, &mut next);
                for l in layers {
                    crate::infer::collect_term_globals(&l.term, &mut next);
                }
                schema_worklist.extend(next);
            } else if let Some(ResolvedSlot::StructDecl { fields, .. }) = obj.slots.get(&gsp) {
                let mut next = BTreeSet::new();
                for (_, fty) in fields {
                    crate::infer::collect_term_globals(fty, &mut next);
                }
                schema_worklist.extend(next);
            }
        }
    }
    let mut reg_env_owned;
    let reg_env: &mut Env = if has_data && !schema_explicit_impls.is_empty() {
        reg_env_owned = schema_env.clone();
        let mut visited = HashSet::new();
        for (req, dp) in &schema_explicit_impls {
            insert_impl_dep_transitive(
                obj,
                req,
                dp,
                &mut reg_env_owned,
                &mut visited,
                &mut decl_cache,
            )?;
        }
        &mut reg_env_owned
    } else {
        &mut schema_env
    };

    // Pre-populate real `DataDecl` ctors alongside nominal struct modes ONLY when the object
    // actually declares a nominal `StructDecl` (avoiding redundant double inductive checking!).
    let has_nominal_struct = obj.slots.values().any(|s| {
        matches!(
            s,
            ResolvedSlot::StructDecl {
                is_opaque, mode, ..
            } if *is_opaque || mode.is_substructural()
        )
    });
    let pre_mode_env = if has_nominal_struct {
        let mut data_items = Vec::new();
        let mut nom_structs = Vec::new();
        for (path, slot) in &obj.slots {
            match slot {
                ResolvedSlot::DataDecl {
                    params,
                    indices,
                    ctors,
                    is_prop,
                    mode,
                    ..
                } => {
                    data_items.push(
                        InductiveSpec::new(path.env_symbol(), params.clone(), ctors.clone(), *mode)
                            .with_indices(indices.clone())
                            .with_prop(*is_prop),
                    );
                }
                ResolvedSlot::StructDecl {
                    is_opaque, mode, ..
                } if *is_opaque || mode.is_substructural() => {
                    nom_structs.push((path.env_symbol(), *mode));
                }
                _ => {}
            }
        }
        Some(crate::infer::build_pre_mode_env(
            reg_env,
            &data_items,
            &nom_structs,
        ))
    } else {
        None
    };

    let mut ind_group = Vec::new();
    for (path, slot) in &obj.slots {
        match slot {
            ResolvedSlot::DataDecl {
                params,
                indices,
                ctors,
                is_prop,
                mode,
                interface_hash,
                ..
            } => {
                data_digest_h
                    .write_path(&path.0)
                    .write_digest(interface_hash.digest());
                ind_group.push(
                    InductiveSpec::new(path.env_symbol(), params.clone(), ctors.clone(), *mode)
                        .with_indices(indices.clone())
                        .with_prop(*is_prop),
                );
            }
            ResolvedSlot::StructDecl {
                fields,
                is_opaque,
                mode,
                interface_hash,
                ..
            } if *is_opaque || mode.is_substructural() => {
                data_digest_h
                    .write_path(&path.0)
                    .write_digest(interface_hash.digest());
                let pe = pre_mode_env.as_ref().expect("has_nominal_struct");
                let ctor_fields: Vec<(Usage, _)> = fields
                    .iter()
                    .map(|(_, fty)| {
                        let u = if type_resource_mode(pe, fty).is_substructural() {
                            Usage::One
                        } else {
                            Usage::Many
                        };
                        (u, fty.clone())
                    })
                    .collect();
                ind_group.push(InductiveSpec::new(
                    path.env_symbol(),
                    Vec::new(),
                    vec![CtorDecl::new("Mk", ctor_fields)],
                    *mode,
                ));
            }
            _ => {}
        }
    }
    // Fold transitively referenced `:alias` bodies and explicit schema `impl_deps` into
    // `data_digest` so editing an alias or unfolded callee invalidates dependent caches (AUD-035).
    if has_data {
        let mut all_schema_impls = alias_refs;
        for (_, dp) in &schema_explicit_impls {
            all_schema_impls.insert(dp.clone());
        }
        data_digest_h.write_usize(all_schema_impls.len());
        for ap in all_schema_impls {
            if let Some(slot) = obj.slots.get(&ap) {
                data_digest_h
                    .write_path(&ap.0)
                    .write_digest(slot.interface_hash().digest());
                if let Some(ih) = slot.impl_hash() {
                    data_digest_h.write_digest(ih.digest());
                }
            }
        }
    }
    let ind_names: Vec<String> = ind_group.iter().map(|it| it.name.clone()).collect();
    for item in &ind_group {
        for (_, pty) in item.params.iter().chain(item.indices.iter()) {
            crate::abelian::insert_used_proof_builtins(reg_env, pty);
        }
        for c in &item.ctors {
            for (_, fty) in &c.fields {
                crate::abelian::insert_used_proof_builtins(reg_env, fty);
            }
            for r in &c.ret_indices {
                crate::abelian::insert_used_proof_builtins(reg_env, r);
            }
        }
    }
    for scc in crate::infer::partition_inductives_by_scc(&ind_group, reg_env) {
        let group: Vec<_> = scc.into_iter().map(|i| ind_group[i].clone()).collect();
        reg_env
            .register_inductive_group(group)
            .map_err(|(name, err)| ObjError::KernelCheckFailed {
                slot: SlotPath::from_dotted(&name),
                err,
            })?;
    }
    // Hash computed `InductiveDecl` metadata (`level`, `mode`, `is_recursive`, `psp`) into
    // `data_digest` so changes to referenced `Abstract` sorts invalidate cache (`R3-S2-02`).
    for name in &ind_names {
        if let Some(ind) = reg_env.get_inductive(name) {
            data_digest_h
                .write_str(name)
                .write_u32(ind.level)
                .write_u8(ind.mode.tag())
                .write_bool(ind.is_recursive)
                .write_bool(ind.is_prop)
                .write_bool(ind.allows_large_elim)
                .write_usize(ind.indices.len())
                .write_usize(ind.param_strictly_positive.len());
            for &sp in &ind.param_strictly_positive {
                data_digest_h.write_bool(sp);
            }
            // Hash constructor field usages (`Usage::Zero`/`One`/`Many`) so editing an
            // `:abstract` type's substructural sort invalidates nominal `:struct` caches (`R17-S2-02`).
            data_digest_h.write_usize(ind.ctors.len());
            for c in &ind.ctors {
                data_digest_h.write_usize(c.fields.len());
                for (u, _) in &c.fields {
                    data_digest_h.write_u8(u.tag());
                }
            }
        }
    }
    env_with_data
        .merge_inductives_from(reg_env)
        .map_err(|(name, err)| ObjError::KernelCheckFailed {
            slot: SlotPath::from_dotted(&name),
            err,
        })?;
    if has_data && !schema_explicit_impls.is_empty() {
        let reg_snapshot = reg_env.clone();
        schema_env
            .merge_inductives_from(&reg_snapshot)
            .map_err(|(name, err)| ObjError::KernelCheckFailed {
                slot: SlotPath::from_dotted(&name),
                err,
            })?;
    }
    let data_digest = has_data.then(|| data_digest_h.finish());
    let has_opaque_schema = obj.slots.values().any(|s| {
        matches!(
            s,
            ResolvedSlot::DataDecl {
                is_opaque: true,
                ..
            } | ResolvedSlot::StructDecl {
                is_opaque: true,
                ..
            }
        )
    });

    // Pass 1: Validate EVERY `Abstract` contract for closedness, valid sort, and non-escaping
    // `BorrowTy` (`R6-S2-01`) AND enforce `:opaque` Match access control on `Abstract`/`DataDecl`/`StructDecl`
    // using their preserved `impl_deps` (`R6-S2-09`) BEFORE checking any `Term` slot (so an invalid
    // `Abstract` contract can NEVER insert a poisoned `FactHash` into `CheckCache`!).
    for (path, slot) in &obj.slots {
        match slot {
            ResolvedSlot::Abstract {
                contract,
                impl_deps,
                ..
            } => {
                let mut abs_refs = BTreeSet::new();
                crate::infer::collect_term_globals(contract, &mut abs_refs);
                let mut abs_alias_deps: Vec<SlotPath> = Vec::new();
                for g in abs_refs {
                    let gsp = SlotPath::from_dotted(&g);
                    if let Some(ResolvedSlot::Term { contract: act, .. }) = obj.slots.get(&gsp)
                        && crate::infer::is_type_alias_contract(act)
                    {
                        abs_alias_deps.push(gsp);
                    }
                }
                let mut overlay_guard;
                let abs_env: &Env = if impl_deps.is_empty() && abs_alias_deps.is_empty() {
                    &schema_env
                } else {
                    overlay_guard = EnvOverlayGuard::new(&mut schema_env);
                    let mut visited_impls = HashSet::new();
                    for dp in impl_deps {
                        insert_impl_dep_transitive(
                            obj,
                            path,
                            dp,
                            &mut overlay_guard,
                            &mut visited_impls,
                            &mut decl_cache,
                        )?;
                    }
                    for ap in &abs_alias_deps {
                        insert_impl_dep_transitive(
                            obj,
                            path,
                            ap,
                            &mut overlay_guard,
                            &mut visited_impls,
                            &mut decl_cache,
                        )?;
                    }
                    crate::abelian::insert_used_proof_builtins(overlay_guard.env_mut(), contract);
                    overlay_guard.env()
                };
                // Wrapping as `Unit -> contract↑1` rejects free `Var(0)` (shifted to `Var(1)`),
                // non-sort terms (`42`), AND escaping top-level `BorrowTy`s, while allowing
                // valid functions accepting borrowed args (`&Tok -> U64`) (`R6-S2-01`)!
                let wrapped = Term::pi(Usage::Many, Term::UnitTy, contract.shift(1, 0));
                infer_closed(abs_env, &wrapped).map_err(|err| ObjError::KernelCheckFailed {
                    slot: path.clone(),
                    err,
                })?;
                if has_opaque_schema && term_has_match(contract) {
                    verify_match_opacity(obj, path, abs_env, contract, impl_deps)?;
                }
            }
            ResolvedSlot::DataDecl {
                params,
                indices,
                ctors,
                impl_deps,
                ..
            } => {
                if has_opaque_schema {
                    let mut overlay_guard;
                    let d_env: &Env = if impl_deps.is_empty() {
                        &schema_env
                    } else {
                        overlay_guard = EnvOverlayGuard::new(&mut schema_env);
                        let mut visited_impls = HashSet::new();
                        for dp in impl_deps {
                            insert_impl_dep_transitive(
                                obj,
                                path,
                                dp,
                                &mut overlay_guard,
                                &mut visited_impls,
                                &mut decl_cache,
                            )?;
                        }
                        overlay_guard.env()
                    };
                    let mut locals = Vec::new();
                    for (pm, pty) in params {
                        if term_has_match(pty) {
                            verify_match_opacity_with_locals(
                                obj,
                                path,
                                d_env,
                                &mut locals,
                                pty,
                                impl_deps,
                            )?;
                        }
                        locals.push((*pm, pty.clone()));
                    }
                    let p_len = locals.len();
                    for (im, ity) in indices {
                        if term_has_match(ity) {
                            verify_match_opacity_with_locals(
                                obj,
                                path,
                                d_env,
                                &mut locals,
                                ity,
                                impl_deps,
                            )?;
                        }
                        locals.push((*im, ity.clone()));
                    }
                    locals.truncate(p_len);
                    for c in ctors {
                        // Dependent CIC field telescope matching `glam-kernel` (`[params..., fields[0..fi]...]`).
                        for (fm, fty) in &c.fields {
                            if term_has_match(fty) {
                                verify_match_opacity_with_locals(
                                    obj,
                                    path,
                                    d_env,
                                    &mut locals,
                                    fty,
                                    impl_deps,
                                )?;
                            }
                            locals.push((*fm, fty.clone()));
                        }
                        for ridx in &c.ret_indices {
                            if term_has_match(ridx) {
                                verify_match_opacity_with_locals(
                                    obj,
                                    path,
                                    d_env,
                                    &mut locals,
                                    ridx,
                                    impl_deps,
                                )?;
                            }
                        }
                        locals.truncate(p_len);
                    }
                }
            }
            ResolvedSlot::StructDecl {
                fields, impl_deps, ..
            } => {
                if has_opaque_schema {
                    let mut overlay_guard;
                    let s_env: &Env = if impl_deps.is_empty() {
                        &schema_env
                    } else {
                        overlay_guard = EnvOverlayGuard::new(&mut schema_env);
                        let mut visited_impls = HashSet::new();
                        for dp in impl_deps {
                            insert_impl_dep_transitive(
                                obj,
                                path,
                                dp,
                                &mut overlay_guard,
                                &mut visited_impls,
                                &mut decl_cache,
                            )?;
                        }
                        overlay_guard.env()
                    };
                    for (_, fty) in fields {
                        if term_has_match(fty) {
                            verify_match_opacity(obj, path, s_env, fty, impl_deps)?;
                        }
                    }
                }
            }
            ResolvedSlot::Term { .. } => {}
        }
    }

    // Pass 2: Incrementally check all concrete `Term` slot layers.
    let mut prior_elab_nodes = 0usize;
    for (path, slot) in &obj.slots {
        if let ResolvedSlot::Term { layers, .. } = slot {
            // Precompute prefix node + dep weights once for multi-layer slots so `PriorImpl`
            // metering runs in `O(1)` (`R2H-HC-04`, `R3H-HC-03`: includes `l.deps.len()`).
            let layer_prefix_nodes: Vec<usize> = if layers.len() > 1 {
                let mut pref = Vec::with_capacity(layers.len() + 1);
                pref.push(0usize);
                let mut sum = 0usize;
                for l in layers {
                    let lc = count_term_nodes_capped(&l.term, MAX_PRIOR_ELAB_NODES)
                        .saturating_add(count_term_nodes_capped(&l.contract, MAX_PRIOR_ELAB_NODES))
                        .saturating_add(l.deps.len());
                    sum = sum.saturating_add(lc);
                    pref.push(sum);
                }
                pref
            } else {
                Vec::new()
            };
            // `R3H-HC-03`: incrementally accumulate lower-layer deps (`O(L * K)` instead of `O(L^2 * K)`).
            let mut cum_prior_ifaces: HashSet<SlotPath> = HashSet::new();
            let mut cum_prior_impls: HashSet<SlotPath> = HashSet::new();
            let mut cum_seeded_up_to: usize = 0;
            for (idx, layer) in layers.iter().enumerate() {
                let mut fh = FactHash::hasher();
                fh.write_digest(base_env_digest)
                    .write_digest(layer.interface_hash.digest())
                    .write_digest(layer.impl_hash.digest());
                if let Some(dd) = data_digest {
                    fh.write_digest(dd);
                }
                let fact_key = FactHash::from_digest(fh.finish());

                // Even on cache hit, enforce `:opaque` access control on any `Term::Match`
                // so a privileged `Secret.helper` cache entry cannot authorize an outside `steal`
                // slot containing a raw `Term::Match` (`R3-S2-04`)!
                let needs_opacity_check = has_opaque_schema
                    && (term_has_match(&layer.term) || term_has_match(&layer.contract));

                if cache.verified_facts.contains(&fact_key) && !needs_opacity_check {
                    *cached_slots += 1;
                    hit_facts.push(fact_key);
                    continue;
                }

                // Elaborate minimal local kernel `Env` for this layer's exact footprint.
                let mut local_env = env_with_data.clone();

                let mut visited_impls = HashSet::new();
                // Bind `@prior.<path>` to the preceding layer `layers[idx - 1]` when cooperative.
                if layer.uses_prior && idx > 0 {
                    let prev = &layers[idx - 1];
                    let transparent_prior = layer
                        .deps
                        .iter()
                        .any(|d| matches!(d, ReadDep::PriorImpl { path: bp, .. } if bp == path));
                    if transparent_prior {
                        prior_elab_nodes = prior_elab_nodes.saturating_add(layer_prefix_nodes[idx]);
                        if prior_elab_nodes > MAX_PRIOR_ELAB_NODES {
                            return Err(ObjError::ResourceLimitExceeded(format!(
                                "cumulative PriorImpl elaboration exceeded limit ({MAX_PRIOR_ELAB_NODES} nodes) at '{}'",
                                path
                            )));
                        }
                        // Advance incremental lower-layer dep accumulators up to `idx` (`R3H-HC-03`).
                        while cum_seeded_up_to < idx {
                            for ldep in &layers[cum_seeded_up_to].deps {
                                match ldep {
                                    ReadDep::Interface { path: dp, .. } => {
                                        cum_prior_ifaces.insert(dp.clone());
                                    }
                                    ReadDep::Impl { path: dp, .. } => {
                                        cum_prior_impls.insert(dp.clone());
                                    }
                                    ReadDep::PriorInterface { .. }
                                    | ReadDep::PriorImpl { .. }
                                    | ReadDep::RootAnchored { .. } => {}
                                }
                            }
                            cum_seeded_up_to += 1;
                        }
                        // Unfolding `@prior` exposes lower layers' bodies in `whnf`, so
                        // seed `local_env` with every lower layer's deduplicated dependencies (AUD-043b).
                        for dp in &cum_prior_impls {
                            insert_impl_dep_transitive(
                                obj,
                                path,
                                dp,
                                &mut local_env,
                                &mut visited_impls,
                                &mut decl_cache,
                            )?;
                        }
                        for dp in &cum_prior_ifaces {
                            if !visited_impls.contains(dp)
                                && let Some(
                                    ResolvedSlot::Abstract { contract: ct, .. }
                                    | ResolvedSlot::Term { contract: ct, .. },
                                ) = obj.slots.get(dp)
                            {
                                decl_cache.insert_opaque(&mut local_env, dp, ct);
                            }
                        }
                        let prev_term = elaborate_layers(path, &layers[..idx]);
                        crate::abelian::insert_used_proof_builtins(&mut local_env, &prev.contract);
                        crate::abelian::insert_used_proof_builtins(&mut local_env, &prev_term);
                        local_env.insert_transparent(
                            GlobalKey::Prior(path.env_symbol()),
                            prev.contract.clone(),
                            prev_term,
                        );
                    } else {
                        crate::abelian::insert_used_proof_builtins(&mut local_env, &prev.contract);
                        local_env.insert_opaque(
                            GlobalKey::Prior(path.env_symbol()),
                            prev.contract.clone(),
                        );
                    }
                }

                for dep in &layer.deps {
                    match dep {
                        ReadDep::Interface { path: dp, .. } => {
                            let target =
                                obj.slots
                                    .get(dp)
                                    .ok_or_else(|| ObjError::MissingDependency {
                                        from: path.clone(),
                                        missing: dp.clone(),
                                    })?;
                            match target {
                                ResolvedSlot::Abstract { contract: ct, .. }
                                | ResolvedSlot::Term { contract: ct, .. } => {
                                    if !visited_impls.contains(dp) {
                                        decl_cache.insert_opaque(&mut local_env, dp, ct);
                                    }
                                }
                                ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. } => {
                                }
                            }
                        }
                        ReadDep::Impl { path: dp, .. } => {
                            insert_impl_dep_transitive(
                                obj,
                                path,
                                dp,
                                &mut local_env,
                                &mut visited_impls,
                                &mut decl_cache,
                            )?;
                        }
                        ReadDep::PriorInterface { .. }
                        | ReadDep::PriorImpl { .. }
                        | ReadDep::RootAnchored { .. } => {}
                    }
                }

                crate::abelian::insert_used_proof_builtins(&mut local_env, &layer.contract);
                crate::abelian::insert_used_proof_builtins(&mut local_env, &layer.term);

                if needs_opacity_check {
                    let impl_deps: BTreeSet<SlotPath> = layer
                        .deps
                        .iter()
                        .filter_map(|d| match d {
                            ReadDep::Impl { path: dp, .. } => Some(dp.clone()),
                            _ => None,
                        })
                        .collect();
                    verify_match_opacity(obj, path, &local_env, &layer.contract, &impl_deps)?;
                    verify_match_opacity(obj, path, &local_env, &layer.term, &impl_deps)?;
                    if cache.verified_facts.contains(&fact_key) {
                        *cached_slots += 1;
                        hit_facts.push(fact_key);
                        continue;
                    }
                }

                // For cooperative overrides on `:linear`/`:unique` slots, check `@prior.<path>`
                // through a `Usage::One` `Let` binding so duplicating/dropping `@prior` fails
                // QTT linearity and matches `ResolvedSlot::elaborate_term` (`R11-S2-05`)!
                if layer.uses_prior
                    && idx > 0
                    && glam_kernel::type_resource_mode(&local_env, &layers[idx - 1].contract)
                        .is_substructural()
                {
                    let prior_key = GlobalKey::Prior(path.env_symbol());
                    let wrapped = Term::let_in(
                        Usage::One,
                        layers[idx - 1].contract.clone(),
                        Term::Global(prior_key.clone()),
                        crate::resolve::replace_global_with_var(&layer.term, &prior_key, 0),
                    );
                    check(&local_env, &wrapped, &layer.contract).map_err(|err| {
                        ObjError::KernelCheckFailed {
                            slot: path.clone(),
                            err,
                        }
                    })?;
                } else {
                    check(&local_env, &layer.term, &layer.contract).map_err(|err| {
                        ObjError::KernelCheckFailed {
                            slot: path.clone(),
                            err,
                        }
                    })?;
                }

                cache.verified_facts.insert(fact_key);
                *checked_slots += 1;
            }
        }
    }
    Ok(())
}

/// Insert a `ReadDep::Impl(dp)` transparently into `local_env`, along with any transitive
/// `ReadDep::Impl` dependencies of `dp` (`O(1)`-stack iterative post-order DFS, `R9-S2-04`,
/// sharing pre-elaborated `Arc<Decl>` via `decl_cache`, `R2H-HC-04`).
fn insert_impl_dep_transitive(
    obj: &ResolvedObject,
    requester: &SlotPath,
    root_dp: &SlotPath,
    local_env: &mut impl EnvSink,
    visited: &mut HashSet<SlotPath>,
    decl_cache: &mut SlotDeclCache,
) -> Result<(), ObjError> {
    enum Step {
        Enter(SlotPath, SlotPath),
        Emit(SlotPath),
    }
    let mut stack = vec![Step::Enter(requester.clone(), root_dp.clone())];
    while let Some(step) = stack.pop() {
        match step {
            Step::Enter(req, dp) => {
                if !visited.insert(dp.clone()) {
                    continue;
                }
                let target = obj
                    .slots
                    .get(&dp)
                    .ok_or_else(|| ObjError::MissingDependency {
                        from: req,
                        missing: dp.clone(),
                    })?;
                match target {
                    ResolvedSlot::Term { .. } => {
                        stack.push(Step::Emit(dp.clone()));
                        let deps = target.all_deps();
                        for d in deps.into_iter().rev() {
                            if let ReadDep::Impl { path: sub_dp, .. } = d {
                                if !visited.contains(sub_dp) {
                                    stack.push(Step::Enter(dp.clone(), sub_dp.clone()));
                                }
                            } else if let ReadDep::Interface { path: sub_dp, .. } = d
                                && let Some(
                                    ResolvedSlot::Abstract { contract: sct, .. }
                                    | ResolvedSlot::Term { contract: sct, .. },
                                ) = obj.slots.get(sub_dp)
                                && !visited.contains(sub_dp)
                                && !crate::infer::is_type_alias_contract(sct)
                            {
                                decl_cache.insert_opaque(local_env, sub_dp, sct);
                            }
                        }
                    }
                    ResolvedSlot::Abstract { contract: ct, .. } => {
                        decl_cache.insert_opaque(local_env, &dp, ct);
                    }
                    ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. } => {}
                }
            }
            Step::Emit(dp) => {
                if let Some(ResolvedSlot::Term {
                    contract: ct,
                    layers: dep_layers,
                    ..
                }) = obj.slots.get(&dp)
                {
                    decl_cache.insert_transparent(local_env, &dp, ct, dep_layers);
                }
            }
        }
    }
    Ok(())
}

fn term_has_match(term: &Term) -> bool {
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        if matches!(cur, Term::Match { .. }) {
            return true;
        }
        let _ = cur.try_visit_children(&mut |_, c| {
            stack.push(c);
            Ok::<(), ()>(())
        });
    }
    false
}

/// Enforce `:opaque` schema access control on every `Term::Match` (including raw `Term::Match`
/// inside untrusted wire `CasEnvelope`s) against the exact kernel `local_env` (`R3-S2-04`, `R4-S2-03`).
fn verify_match_opacity(
    obj: &ResolvedObject,
    caller: &SlotPath,
    local_env: &Env,
    term: &Term,
    impl_deps: &BTreeSet<SlotPath>,
) -> Result<(), ObjError> {
    let mut locals = Vec::new();
    verify_match_opacity_with_locals(obj, caller, local_env, &mut locals, term, impl_deps)
}

fn verify_match_opacity_with_locals(
    obj: &ResolvedObject,
    caller: &SlotPath,
    local_env: &Env,
    locals: &mut Vec<(Usage, Term)>,
    term: &Term,
    impl_deps: &BTreeSet<SlotPath>,
) -> Result<(), ObjError> {
    const OPACITY_WHNF_FUEL: usize = glam_kernel::DEFAULT_WHNF_FUEL;
    const MAX_OPACITY_SUBST_NODES: usize = glam_kernel::MAX_SUBST_NODES;

    fn unwrap_data_ty(
        env: &Env,
        mut sty: Term,
    ) -> Result<Option<(bool, String, Vec<Term>)>, glam_kernel::KernelError> {
        let mut is_b = false;
        for _ in 0..16 {
            sty = whnf(env, &sty, OPACITY_WHNF_FUEL)?;
            match &sty {
                Term::BorrowTy(inner) => {
                    is_b = true;
                    sty = (**inner).clone();
                }
                Term::DataTy { name, args } => {
                    return Ok(Some((is_b, name.clone(), args.clone())));
                }
                _ => return Ok(None),
            }
        }
        Ok(None)
    }
    struct OpacityCtx<'a> {
        obj: &'a ResolvedObject,
        caller: &'a SlotPath,
        env: &'a Env,
        impl_deps: &'a BTreeSet<SlotPath>,
        subst_budget: std::cell::Cell<usize>,
    }

    #[inline(never)]
    fn walk_match(
        ctx: &OpacityCtx<'_>,
        locals: &mut Vec<(Usage, Term)>,
        scrutinee: &Term,
        motive_arity: usize,
        ret_ty: &Term,
        arms: &[glam_kernel::MatchArm],
    ) -> Result<(), ObjError> {
        walk(ctx, locals, scrutinee)?;
        // Fail closed: a well-typed `Term::Match` must always infer an inductive scrutinee (`R4-S2-03`).
        let sty = infer_with_locals(ctx.env, locals, scrutinee).map_err(|err| {
            ObjError::KernelCheckFailed {
                slot: ctx.caller.clone(),
                err,
            }
        })?;
        let (is_b, name, args) = unwrap_data_ty(ctx.env, sty.clone())
            .map_err(|err| ObjError::KernelCheckFailed {
                slot: ctx.caller.clone(),
                err,
            })?
            .ok_or_else(|| ObjError::KernelCheckFailed {
                slot: ctx.caller.clone(),
                err: glam_kernel::KernelError::ExpectedInductive(Box::new(sty)),
            })?;
        let dpath = SlotPath::from_dotted(&name);
        let is_opaque = matches!(
            ctx.obj.slots.get(&dpath),
            Some(
                ResolvedSlot::DataDecl {
                    is_opaque: true,
                    ..
                } | ResolvedSlot::StructDecl {
                    is_opaque: true,
                    ..
                }
            )
        );
        if is_opaque && !ctx.caller.starts_with(&dpath) && !ctx.impl_deps.contains(&dpath) {
            return Err(ObjError::OpaqueTypeViolation {
                slot: ctx.caller.clone(),
                opaque_type: dpath,
            });
        }
        let decl = ctx
            .env
            .get_inductive(&name)
            .ok_or_else(|| ObjError::KernelCheckFailed {
                slot: ctx.caller.clone(),
                err: glam_kernel::KernelError::UnknownInductive(name.clone()),
            })?;
        let p = decl.params.len();
        let q = decl.indices.len();
        if args.len() != p + q {
            return Err(ObjError::KernelCheckFailed {
                slot: ctx.caller.clone(),
                err: glam_kernel::KernelError::ArityMismatch(
                    format!("DataTy::{name}"),
                    p + q,
                    args.len(),
                ),
            });
        }
        let type_args = &args[..p];
        if motive_arity == 0 {
            walk(ctx, locals, ret_ty)?;
        } else {
            let n0 = locals.len();
            let res = (|| -> Result<(), ObjError> {
                let mut budget = ctx.subst_budget.get();
                for (j, (_, ity)) in decl.indices.iter().enumerate() {
                    let inst = crate::infer::try_subst_params_under_binders(
                        ity,
                        type_args,
                        j,
                        &mut budget,
                    )
                    .map_err(|_| ObjError::KernelCheckFailed {
                        slot: ctx.caller.clone(),
                        err: glam_kernel::KernelError::ReductionFuelExhausted,
                    })?;
                    locals.push((Usage::Zero, inst));
                }
                ctx.subst_budget.set(budget);
                let mut margs: Vec<Term> =
                    type_args.iter().map(|a| a.shift(q as isize, 0)).collect();
                for j in (0..q).rev() {
                    margs.push(Term::Var(j));
                }
                let dt = Term::DataTy {
                    name: name.clone(),
                    args: margs,
                };
                locals.push((Usage::Zero, if is_b { Term::borrow_ty(dt) } else { dt }));
                walk(ctx, locals, ret_ty)
            })();
            locals.truncate(n0);
            res?;
        }
        for arm in arms {
            let n0 = locals.len();
            let c = decl
                .ctors
                .get(arm.ctor_idx)
                .ok_or_else(|| ObjError::KernelCheckFailed {
                    slot: ctx.caller.clone(),
                    err: glam_kernel::KernelError::UnknownCtor(name.clone(), arm.ctor_idx),
                })?;
            for (fi, (fm, ft)) in c.fields.iter().enumerate() {
                let mut budget = ctx.subst_budget.get();
                let inst =
                    crate::infer::try_subst_params_under_binders(ft, type_args, fi, &mut budget)
                        .map_err(|_| ObjError::KernelCheckFailed {
                            slot: ctx.caller.clone(),
                            err: glam_kernel::KernelError::ReductionFuelExhausted,
                        })?;
                ctx.subst_budget.set(budget);
                let (u, ty) = if is_b && *fm != Usage::Zero {
                    let bt = if is_copyable_type_with_locals(ctx.env, locals, &inst) {
                        inst
                    } else {
                        Term::borrow_ty(inst)
                    };
                    (Usage::Many, bt)
                } else {
                    (*fm, inst)
                };
                locals.push((u, ty));
            }
            let res = walk(ctx, locals, &arm.body);
            locals.truncate(n0);
            res?;
        }
        Ok(())
    }

    #[inline(never)]
    fn walk_let_pair(
        ctx: &OpacityCtx<'_>,
        locals: &mut Vec<(Usage, Term)>,
        pair: &Term,
        body: &Term,
    ) -> Result<(), ObjError> {
        walk(ctx, locals, pair)?;
        let (fm, ft, st) = if term_has_match(body) {
            let pt = infer_with_locals(ctx.env, locals, pair).map_err(|err| {
                ObjError::KernelCheckFailed {
                    slot: ctx.caller.clone(),
                    err,
                }
            })?;
            let w = whnf(ctx.env, &pt, OPACITY_WHNF_FUEL).map_err(|err| {
                ObjError::KernelCheckFailed {
                    slot: ctx.caller.clone(),
                    err,
                }
            })?;
            let Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } = &w
            else {
                return Err(ObjError::KernelCheckFailed {
                    slot: ctx.caller.clone(),
                    err: glam_kernel::KernelError::ExpectedSigma(Box::new(w)),
                });
            };
            (*fst_mult, (**fst_ty).clone(), (**snd_ty).clone())
        } else {
            (Usage::Many, Term::UnitTy, Term::UnitTy)
        };
        locals.push((fm, ft));
        locals.push((Usage::Many, st));
        let res = walk(ctx, locals, body);
        locals.pop();
        locals.pop();
        res
    }

    #[inline(never)]
    fn walk_rec(
        ctx: &OpacityCtx<'_>,
        locals: &mut Vec<(Usage, Term)>,
        mult: Usage,
        index_params: &[(Usage, Term)],
        arg_ty: &Term,
        ret_ty: &Term,
        body: &Term,
    ) -> Result<(), ObjError> {
        let n0 = locals.len();
        let q = index_params.len();
        let r1 = (|| -> Result<(), ObjError> {
            for (im, ity) in index_params {
                walk(ctx, locals, ity)?;
                locals.push((*im, ity.clone()));
            }
            walk(ctx, locals, arg_ty)?;
            locals.push((mult, arg_ty.clone()));
            walk(ctx, locals, ret_ty)
        })();
        locals.truncate(n0);
        r1?;
        let mut fn_ty = Term::pi(mult, arg_ty.clone(), ret_ty.clone());
        for (im, ity) in index_params.iter().rev() {
            fn_ty = Term::pi(*im, ity.clone(), fn_ty);
        }
        locals.push((Usage::Many, fn_ty));
        for (j, (im, ity)) in index_params.iter().enumerate() {
            locals.push((*im, ity.shift(1, j)));
        }
        locals.push((mult, arg_ty.shift(1, q)));
        let r2 = walk(ctx, locals, body);
        locals.truncate(n0);
        r2
    }

    #[inline(never)]
    fn walk_borrow(
        ctx: &OpacityCtx<'_>,
        locals: &mut Vec<(Usage, Term)>,
        target: &Term,
        obs: &Term,
        cont: &Term,
    ) -> Result<(), ObjError> {
        walk(ctx, locals, target)?;
        if !term_has_match(obs) && !term_has_match(cont) {
            return Ok(());
        }
        let tty = infer_with_locals(ctx.env, locals, target).map_err(|err| {
            ObjError::KernelCheckFailed {
                slot: ctx.caller.clone(),
                err,
            }
        })?;
        let borrow_ty = match whnf(ctx.env, &tty, OPACITY_WHNF_FUEL).map_err(|err| {
            ObjError::KernelCheckFailed {
                slot: ctx.caller.clone(),
                err,
            }
        })? {
            b @ Term::BorrowTy(_) => b,
            other => Term::borrow_ty(other),
        };
        locals.push((Usage::Many, borrow_ty));
        let r1 = walk(ctx, locals, obs);
        let obs_ty_res = if r1.is_ok() && term_has_match(cont) {
            Some(
                infer_with_locals(ctx.env, locals, obs)
                    .map(|t| t.shift(-1, 0))
                    .map_err(|err| ObjError::KernelCheckFailed {
                        slot: ctx.caller.clone(),
                        err,
                    }),
            )
        } else {
            None
        };
        locals.pop();
        r1?;
        if let Some(obs_ty_r) = obs_ty_res {
            let obs_ty = obs_ty_r?;
            let target_u = if is_copyable_type_with_locals(ctx.env, locals, &tty) {
                Usage::Many
            } else {
                Usage::One
            };
            let res_u = if is_copyable_type_with_locals(ctx.env, locals, &obs_ty) {
                Usage::Many
            } else {
                Usage::One
            };
            locals.push((target_u, tty));
            locals.push((res_u, obs_ty.shift(1, 0)));
            let r2 = walk(ctx, locals, cont);
            locals.pop();
            locals.pop();
            r2?;
        }
        Ok(())
    }

    fn walk(
        ctx: &OpacityCtx<'_>,
        locals: &mut Vec<(Usage, Term)>,
        mut term: &Term,
    ) -> Result<(), ObjError> {
        // Peel non-binding unary wrappers iteratively (`O(1)` stack for 256-deep `LazyVal` etc., `R8-S2-04`).
        while let Term::LazyVal(c)
        | Term::Force(c)
        | Term::LazyTy(c)
        | Term::BorrowTy(c)
        | Term::IsFlat(c)
        | Term::FlatProof(c) = term
        {
            term = c;
        }
        match term {
            Term::Match {
                scrutinee,
                motive_arity,
                ret_ty,
                arms,
            } => walk_match(ctx, locals, scrutinee, *motive_arity, ret_ty, arms),
            Term::Pi {
                mult,
                param_ty,
                body_ty,
                ..
            }
            | Term::Lam {
                mult,
                param_ty,
                body: body_ty,
            } => {
                walk(ctx, locals, param_ty)?;
                locals.push((*mult, (**param_ty).clone()));
                let res = walk(ctx, locals, body_ty);
                locals.pop();
                res
            }
            Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => {
                walk(ctx, locals, fst_ty)?;
                locals.push((*fst_mult, (**fst_ty).clone()));
                let res = walk(ctx, locals, snd_ty);
                locals.pop();
                res
            }
            Term::Let { .. } => {
                let base_n = locals.len();
                let mut cur = term;
                let res = (|| -> Result<(), ObjError> {
                    while let Term::Let {
                        mult,
                        ty,
                        val,
                        body,
                    } = cur
                    {
                        walk(ctx, locals, ty)?;
                        walk(ctx, locals, val)?;
                        locals.push((*mult, (**ty).clone()));
                        cur = body;
                    }
                    walk(ctx, locals, cur)
                })();
                locals.truncate(base_n);
                res
            }
            Term::LetPair { pair, body } => walk_let_pair(ctx, locals, pair, body),
            Term::Rec {
                mult,
                index_params,
                arg_ty,
                ret_ty,
                body,
            } => walk_rec(ctx, locals, *mult, index_params, arg_ty, ret_ty, body),
            Term::Borrow { target, obs, cont } => walk_borrow(ctx, locals, target, obs, cont),
            other => other.try_visit_children(&mut |_, c| walk(ctx, locals, c)),
        }
    }
    let ctx = OpacityCtx {
        obj,
        caller,
        env: local_env,
        impl_deps,
        subst_budget: std::cell::Cell::new(MAX_OPACITY_SUBST_NODES),
    };
    walk(&ctx, locals, term)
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
