//! Phase 5.5 erased implicit-argument synthesis (`ObjTerm::Infer`, `ObjTerm::Auto`, and omitted
//! `:ctor` `(:type-args ...)`), running entirely inside `glam-obj` before `glam-kernel`
//! so the kernel TCB stays 100% explicit and adds 0 LOC for implicit inference.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use glam_kernel::{
    BuiltinId, CtorDecl, Decl, Env, GlobalKey, InductiveDecl, InductiveSpec, KernelError, MatchArm,
    PrimOp, ResourceMode, Sort, Term, Usage, def_eq_with_locals, infer_with_locals,
    is_copyable_type_with_locals, is_flat_type, type_resource_mode, whnf,
};

use crate::ObjError;
use crate::ast::{ObjCtorRef, ObjMatchArm, ObjTerm, SchemaRef, obj_term_to_kernel};
use crate::path::SlotPath;
use crate::resolve::{
    PendingLayer, PendingObjTermSlot, PendingTermSlot, RawDataInfo, RawStructInfo,
    ResolvedDataInfo, ResolvedStructInfo, check_opaque_access, collect_obj_final_slots,
};
use crate::spec::ReadDep;

const WHNF_FUEL: usize = glam_kernel::DEFAULT_WHNF_FUEL;
const MAX_AUTO_IMPLICITS: usize = 128;
const MAX_UNIFY_DEPTH: usize = 64;
const MAX_UNIFY_STEPS: usize = 4_096;
const MAX_SYNTH_SUBST_NODES: usize = glam_kernel::MAX_SUBST_NODES;

/// Encode a canonical record's ordered `(field_name, sort)` schema into a bijective synthetic
/// inductive name `"{f0:s0,f1:s1,...}"` disjoint from every valid user `SlotPath::env_symbol()`.
pub(crate) fn canonical_record_data_name(fields: &[(String, Sort)]) -> String {
    if fields.is_empty() {
        return "{}".to_string();
    }
    let mut out = String::from("{");
    for (i, (fname, sort)) in fields.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(fname);
        out.push(':');
        match *sort {
            Sort::Prop => out.push('p'),
            Sort::Val(u, m) => {
                out.push('v');
                out.push_str(&u.to_string());
                out.push('.');
                out.push_str(&m.tag().to_string());
            }
            Sort::Comp(_, _) | Sort::Borrow(_) => {
                unreachable!("non-first-order sort rejected before canonical record naming")
            }
        }
    }
    out.push('}');
    out
}

/// Parse a canonical synthetic record inductive name `"{f0:s0,f1:s1,...}"` back into ordered
/// `(field_name, Sort)` pairs, returning `None` for any user-defined inductive name.
pub fn parse_canonical_record_data_name(name: &str) -> Option<Vec<(String, Sort)>> {
    let inner = name.strip_prefix('{')?.strip_suffix('}')?;
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for entry in inner.split(',') {
        let (fname, stag) = entry.split_once(':')?;
        if !crate::path::is_valid_slot_segment(fname) || !seen.insert(fname) {
            return None;
        }
        let sort = if stag == "p" {
            Sort::Prop
        } else {
            let rest = stag.strip_prefix('v')?;
            let (u_str, m_str) = rest.split_once('.')?;
            let u: u32 = u_str.parse().ok()?;
            let m_tag: u8 = m_str.parse().ok()?;
            Sort::Val(u, ResourceMode::from_tag(m_tag)?)
        };
        out.push((fname.to_string(), sort));
    }
    Some(out)
}

/// Build the kernel `IndGroupItem` (`params`, single `Mk` constructor, joined `ResourceMode`)
/// for a canonical synthetic record inductive `"{f0:s0,...}"`.
pub fn canonical_record_inductive_spec(name: &str, fields: &[(String, Sort)]) -> IndGroupItem {
    let k = fields.len();
    let mut params = Vec::with_capacity(k);
    let mut ctor_fields = Vec::with_capacity(k);
    let mut mode = ResourceMode::UNRESTRICTED;
    for (_, sort) in fields {
        params.push((Usage::Zero, Term::Sort(*sort)));
        let u = if sort.mode().is_substructural() {
            Usage::One
        } else {
            Usage::Many
        };
        // Dependent CIC field telescope: at field `i`, `param_i` is at index `(k + i - 1) - i = k - 1`.
        ctor_fields.push((u, Term::Var(k - 1)));
        mode = mode.join(sort.mode());
    }
    InductiveSpec::new(
        name.to_string(),
        params,
        vec![CtorDecl::new("Mk", ctor_fields)],
        mode,
    )
}

/// Ensure a canonical synthetic record inductive `"{...}"` is registered in `env`.
pub(crate) fn ensure_canonical_record_registered(env: &mut Env, name: &str) {
    if name.starts_with('{')
        && env.get_inductive(name).is_none()
        && let Some(fields) = parse_canonical_record_data_name(name)
    {
        let _ = env.register_inductive_group(vec![canonical_record_inductive_spec(name, &fields)]);
    }
}

/// Iteratively (`O(1)` stack) collect every canonical synthetic record inductive `"{...}"`
/// referenced inside `term` into `out` (`R3V-S2-02`).
pub(crate) fn collect_used_synthetic_records(term: &Term, out: &mut BTreeSet<String>) {
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        match cur {
            Term::DataTy { name, args } => {
                if name.starts_with('{') && name.ends_with('}') {
                    out.insert(name.clone());
                }
                for a in args {
                    stack.push(a);
                }
            }
            Term::Ctor {
                data_name,
                type_args,
                fields,
                ..
            } => {
                if data_name.starts_with('{') && data_name.ends_with('}') {
                    out.insert(data_name.clone());
                }
                for a in type_args {
                    stack.push(a);
                }
                for f in fields {
                    stack.push(f);
                }
            }
            _ => {
                let _ = cur.try_visit_children(&mut |_, c| {
                    stack.push(c);
                    Ok::<(), ()>(())
                });
            }
        }
    }
}

/// Iteratively (`O(1)` stack) register every canonical synthetic record inductive `"{...}"`
/// referenced inside `term` into `env`.
pub fn register_used_synthetic_records(env: &mut Env, term: &Term) {
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        match cur {
            Term::DataTy { name, args } => {
                ensure_canonical_record_registered(env, name);
                for a in args {
                    stack.push(a);
                }
            }
            Term::Ctor {
                data_name,
                type_args,
                fields,
                ..
            } => {
                ensure_canonical_record_registered(env, data_name);
                for a in type_args {
                    stack.push(a);
                }
                for f in fields {
                    stack.push(f);
                }
            }
            _ => {
                let _ = cur.try_visit_children(&mut |_, c| {
                    stack.push(c);
                    Ok::<(), ()>(())
                });
            }
        }
    }
}

/// True iff `contract` is a type-level synonym (`Sort(non-Prop)` or `Pi(..., Sort(non-Prop))`).
/// True iff `contract` is a type- or predicate-level synonym (`Sort` or `Pi(..., Sort)`).
pub fn is_type_alias_contract(contract: &Term) -> bool {
    match contract {
        Term::Sort(_) => true,
        Term::Pi { body_ty, .. } => is_type_alias_contract(body_ty),
        _ => false,
    }
}

/// Finalized `(data_schemas, struct_schemas, term_slots, abstract_contracts)` produced by Phase 5.5
/// synthesis over `ObjTerm`.
pub(crate) type SynthesizedObjectSlots = (
    BTreeMap<SlotPath, ResolvedDataInfo>,
    BTreeMap<SlotPath, ResolvedStructInfo>,
    BTreeMap<SlotPath, PendingTermSlot>,
    BTreeMap<SlotPath, Term>,
);

fn raw_data_needs_synthesis(info: &RawDataInfo, data: &BTreeMap<SlotPath, RawDataInfo>) -> bool {
    info.params
        .iter()
        .chain(info.indices.iter())
        .any(|(_, pty)| needs_synthesis(pty, data))
        || info.ctors.iter().any(|(_, fs, ridxs)| {
            fs.iter().any(|(_, fty)| needs_synthesis(fty, data))
                || ridxs.iter().any(|r| needs_synthesis(r, data))
        })
}

fn raw_struct_needs_synthesis(
    info: &RawStructInfo,
    data: &BTreeMap<SlotPath, RawDataInfo>,
) -> bool {
    info.fields
        .iter()
        .any(|(_, fty)| needs_synthesis(fty, data))
}

fn raw_data_to_resolved_direct(
    dp: &SlotPath,
    info: &RawDataInfo,
) -> Result<ResolvedDataInfo, ObjError> {
    let mut k_params = Vec::with_capacity(info.params.len());
    for (u, pty) in &info.params {
        k_params.push((*u, obj_term_to_kernel(pty, dp)?));
    }
    let mut k_indices = Vec::with_capacity(info.indices.len());
    for (u, ity) in &info.indices {
        k_indices.push((*u, obj_term_to_kernel(ity, dp)?));
    }
    let mut k_ctors = Vec::with_capacity(info.ctors.len());
    for (cname, cfields, ret_indices) in &info.ctors {
        let mut kf = Vec::with_capacity(cfields.len());
        for (u, fty) in cfields {
            kf.push((*u, obj_term_to_kernel(fty, dp)?));
        }
        let mut kr = Vec::with_capacity(ret_indices.len());
        for r in ret_indices {
            kr.push(obj_term_to_kernel(r, dp)?);
        }
        k_ctors.push(CtorDecl {
            name: cname.clone(),
            fields: kf,
            ret_indices: kr,
        });
    }
    Ok(ResolvedDataInfo {
        params: k_params,
        indices: k_indices,
        ctors: k_ctors,
        is_prop: info.is_prop,
        is_opaque: info.is_opaque,
        mode: info.mode,
        impl_deps: info.impl_deps.clone(),
    })
}

fn raw_struct_to_resolved_direct(
    sp: &SlotPath,
    info: &RawStructInfo,
) -> Result<ResolvedStructInfo, ObjError> {
    let mut k_fields = Vec::with_capacity(info.fields.len());
    for (fname, fty) in &info.fields {
        k_fields.push((fname.clone(), obj_term_to_kernel(fty, sp)?));
    }
    Ok(ResolvedStructInfo {
        fields: k_fields,
        is_opaque: info.is_opaque,
        mode: info.mode,
        impl_deps: info.impl_deps.clone(),
    })
}

/// Synthesize all `ObjTerm::Infer`, `ObjTerm::Auto`, omitted `:ctor` `type_args`,
/// canonical anonymous records (`:Record`/`:record`/`:proj`), and `:proj` projections on
/// nominal `:opaque`/`:linear`/`:unique` `:struct`s, converting every lowered `ObjTerm`
/// (including `:data` and `:struct` schemas) into finalized `glam_kernel::Term`s before Phase 6!
pub(crate) fn synthesize_object_implicits(
    lowered_obj_data: &BTreeMap<SlotPath, RawDataInfo>,
    lowered_obj_structs: &BTreeMap<SlotPath, RawStructInfo>,
    mut lowered_obj_terms: BTreeMap<SlotPath, PendingObjTermSlot>,
    lowered_obj_abstracts: BTreeMap<SlotPath, ObjTerm>,
    abstract_impl_deps: &BTreeMap<SlotPath, BTreeSet<SlotPath>>,
    type_aliases: &BTreeSet<SlotPath>,
) -> Result<SynthesizedObjectSlots, ObjError> {
    // Fast-path: check if ANY schema, layer term, layer contract, or abstract contract needs synthesis!
    let any_needed = lowered_obj_data
        .values()
        .any(|d| raw_data_needs_synthesis(d, lowered_obj_data))
        || lowered_obj_structs
            .values()
            .any(|s| raw_struct_needs_synthesis(s, lowered_obj_data))
        || lowered_obj_terms.values().any(|pt| {
            needs_synthesis(&pt.contract, lowered_obj_data)
                || pt.layers.iter().any(|l| {
                    needs_synthesis(&l.term, lowered_obj_data)
                        || needs_synthesis(&l.contract, lowered_obj_data)
                })
        })
        || lowered_obj_abstracts
            .values()
            .any(|ct| needs_synthesis(ct, lowered_obj_data));
    if !any_needed {
        let mut out_data = BTreeMap::new();
        for (dp, info) in lowered_obj_data {
            out_data.insert(dp.clone(), raw_data_to_resolved_direct(dp, info)?);
        }
        let mut out_structs = BTreeMap::new();
        for (sp, info) in lowered_obj_structs {
            out_structs.insert(sp.clone(), raw_struct_to_resolved_direct(sp, info)?);
        }
        let mut out_abstracts = BTreeMap::new();
        for (p, ct) in lowered_obj_abstracts {
            out_abstracts.insert(p.clone(), obj_term_to_kernel(&ct, &p)?);
        }
        let mut out_terms = BTreeMap::new();
        for (p, pt) in lowered_obj_terms {
            let k_ct = obj_term_to_kernel(&pt.contract, &p)?;
            let mut k_layers = Vec::with_capacity(pt.layers.len());
            for l in pt.layers {
                k_layers.push(PendingLayer {
                    source_spec: l.source_spec,
                    contract: obj_term_to_kernel(&l.contract, &p)?,
                    term: obj_term_to_kernel(&l.term, &p)?,
                    deps: l.deps,
                    uses_prior: l.uses_prior,
                });
            }
            out_terms.insert(
                p,
                PendingTermSlot {
                    contract: k_ct,
                    layers: k_layers,
                    contract_replaced: pt.contract_replaced,
                },
            );
        }
        return Ok((out_data, out_structs, out_terms, out_abstracts));
    }

    // Detect cyclic `:alias`es via Kahn's topological sort BEFORE building `base_env` so
    // cyclic aliases are NEVER inserted transparently into `whnf` during Phase 5.5 (`R7-S2-01`)!
    let paths: Vec<SlotPath> = lowered_obj_terms.keys().cloned().collect();
    let mut alias_indeg: BTreeMap<SlotPath, usize> = BTreeMap::new();
    let mut alias_rdeps: BTreeMap<SlotPath, Vec<SlotPath>> = BTreeMap::new();
    let mut self_cyclic_aliases: BTreeSet<SlotPath> = BTreeSet::new();
    for p in &paths {
        if type_aliases.contains(p) {
            alias_indeg.insert(p.clone(), 0);
        }
    }
    for a in alias_indeg.keys().cloned().collect::<Vec<_>>() {
        let mut refs = BTreeSet::new();
        if let Some(pt) = lowered_obj_terms.get(&a) {
            collect_obj_final_slots(&pt.contract, &mut refs);
            for l in &pt.layers {
                collect_obj_final_slots(&l.contract, &mut refs);
                collect_obj_final_slots(&l.term, &mut refs);
            }
        }
        let mut seen = BTreeSet::new();
        for dp in refs {
            if dp == a {
                self_cyclic_aliases.insert(a.clone());
            } else if alias_indeg.contains_key(&dp) && seen.insert(dp.clone()) {
                *alias_indeg.get_mut(&a).unwrap() += 1;
                alias_rdeps.entry(dp).or_default().push(a.clone());
            }
        }
    }
    let mut ready_aliases: BTreeSet<SlotPath> = alias_indeg
        .iter()
        .filter(|(p, deg)| **deg == 0 && !self_cyclic_aliases.contains(*p))
        .map(|(p, _)| p.clone())
        .collect();
    let mut acyclic_aliases: BTreeSet<SlotPath> = BTreeSet::new();
    while let Some(next) = ready_aliases.pop_first() {
        acyclic_aliases.insert(next.clone());
        if let Some(dependents) = alias_rdeps.get(&next) {
            for dep in dependents {
                if let Some(deg) = alias_indeg.get_mut(dep) {
                    *deg -= 1;
                    if *deg == 0 && !self_cyclic_aliases.contains(dep) {
                        ready_aliases.insert(dep.clone());
                    }
                }
            }
        }
    }
    // Order ALL term slots (aliases AND non-aliases) in ONE unified Kahn topological sort by
    // `ReadDep::Impl` + alias-to-alias references (tie-breaking acyclic aliases before non-aliases,
    // then alphabetically) so any unfolded non-alias callee (e.g. `pick` unfolded by `:alias MyRec`)
    // is finalized BEFORE the alias that unfolds it (`R20-HB-04`)!
    let mut all_indeg: BTreeMap<SlotPath, usize> = BTreeMap::new();
    let mut all_rdeps: BTreeMap<SlotPath, Vec<SlotPath>> = BTreeMap::new();
    for p in &paths {
        all_indeg.insert(p.clone(), 0);
    }
    for p in &paths {
        let mut seen = BTreeSet::new();
        let pt = &lowered_obj_terms[p];
        for l in &pt.layers {
            for d in &l.deps {
                if let ReadDep::Impl { path: dp, .. } = d
                    && dp != p
                    && all_indeg.contains_key(dp)
                    && seen.insert(dp.clone())
                {
                    *all_indeg.get_mut(p).unwrap() += 1;
                    all_rdeps.entry(dp.clone()).or_default().push(p.clone());
                }
            }
        }
        if type_aliases.contains(p) {
            let mut refs = BTreeSet::new();
            collect_obj_final_slots(&pt.contract, &mut refs);
            for l in &pt.layers {
                collect_obj_final_slots(&l.contract, &mut refs);
                collect_obj_final_slots(&l.term, &mut refs);
            }
            for dp in refs {
                if dp != *p
                    && type_aliases.contains(&dp)
                    && all_indeg.contains_key(&dp)
                    && seen.insert(dp.clone())
                {
                    *all_indeg.get_mut(p).unwrap() += 1;
                    all_rdeps.entry(dp).or_default().push(p.clone());
                }
            }
        }
    }
    let mut ready_all: BTreeSet<(bool, SlotPath)> = all_indeg
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(p, _)| (!acyclic_aliases.contains(p), p.clone()))
        .collect();
    let mut ordered_paths: Vec<SlotPath> = Vec::with_capacity(paths.len());
    let mut emitted_all: BTreeSet<SlotPath> = BTreeSet::new();
    while let Some((_, next)) = ready_all.pop_first() {
        emitted_all.insert(next.clone());
        ordered_paths.push(next.clone());
        if let Some(dependents) = all_rdeps.get(&next) {
            for dep in dependents {
                if let Some(deg) = all_indeg.get_mut(dep) {
                    *deg -= 1;
                    if *deg == 0 {
                        ready_all.insert((!acyclic_aliases.contains(dep), dep.clone()));
                    }
                }
            }
        }
    }
    // Append any remaining cyclic slots (aliases before non-aliases, alphabetically).
    for p in &paths {
        if type_aliases.contains(p) && !emitted_all.contains(p) {
            ordered_paths.push(p.clone());
        }
    }
    for p in &paths {
        if !type_aliases.contains(p) && !emitted_all.contains(p) {
            ordered_paths.push(p.clone());
        }
    }

    // Pre-convert all schemas, terms, and contracts that do NOT need synthesis directly into `Term`s.
    let mut done_data: BTreeMap<SlotPath, ResolvedDataInfo> = BTreeMap::new();
    let mut data_params_ready: BTreeMap<SlotPath, DataParamIndexTelescope> = BTreeMap::new();
    for (dp, info) in lowered_obj_data {
        if !raw_data_needs_synthesis(info, lowered_obj_data) {
            let resolved = raw_data_to_resolved_direct(dp, info)?;
            data_params_ready.insert(
                dp.clone(),
                (resolved.params.clone(), resolved.indices.clone()),
            );
            done_data.insert(dp.clone(), resolved);
        } else if info
            .params
            .iter()
            .chain(info.indices.iter())
            .all(|(_, pty)| !needs_synthesis(pty, lowered_obj_data))
        {
            let mut k_params = Vec::with_capacity(info.params.len());
            for (u, pty) in &info.params {
                k_params.push((*u, obj_term_to_kernel(pty, dp)?));
            }
            let mut k_indices = Vec::with_capacity(info.indices.len());
            for (u, ity) in &info.indices {
                k_indices.push((*u, obj_term_to_kernel(ity, dp)?));
            }
            data_params_ready.insert(dp.clone(), (k_params, k_indices));
        }
    }
    let mut done_structs: BTreeMap<SlotPath, ResolvedStructInfo> = BTreeMap::new();
    for (sp, info) in lowered_obj_structs {
        if !raw_struct_needs_synthesis(info, lowered_obj_data) {
            done_structs.insert(sp.clone(), raw_struct_to_resolved_direct(sp, info)?);
        }
    }
    let mut done_abstracts: BTreeMap<SlotPath, Option<Term>> = BTreeMap::new();
    for (p, ct) in &lowered_obj_abstracts {
        let k = if !needs_synthesis(ct, lowered_obj_data) {
            Some(obj_term_to_kernel(ct, p)?)
        } else {
            None
        };
        done_abstracts.insert(p.clone(), k);
    }
    let mut done_terms: BTreeMap<SlotPath, PartialTermSlot> = BTreeMap::new();
    for (p, pt) in &lowered_obj_terms {
        let contract = if !needs_synthesis(&pt.contract, lowered_obj_data) {
            Some(obj_term_to_kernel(&pt.contract, p)?)
        } else {
            None
        };
        let mut layer_contracts = Vec::with_capacity(pt.layers.len());
        let mut layer_terms = Vec::with_capacity(pt.layers.len());
        for l in &pt.layers {
            layer_contracts.push(if !needs_synthesis(&l.contract, lowered_obj_data) {
                Some(obj_term_to_kernel(&l.contract, p)?)
            } else {
                None
            });
            layer_terms.push(if !needs_synthesis(&l.term, lowered_obj_data) {
                Some(obj_term_to_kernel(&l.term, p)?)
            } else {
                None
            });
        }
        done_terms.insert(
            p.clone(),
            PartialTermSlot {
                contract,
                layer_contracts,
                layer_terms,
            },
        );
    }

    let elaborate_slice_layers = |path: &SlotPath,
                                  pt_layers: &[crate::resolve::PendingObjLayer],
                                  layer_cts: &[Option<Term>],
                                  layer_ts: &[Option<Term>],
                                  count: usize|
     -> Option<Term> {
        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            layers.push(PendingLayer {
                source_spec: pt_layers[i].source_spec.clone(),
                contract: layer_cts[i].clone()?,
                term: layer_ts[i].clone()?,
                deps: Vec::new(),
                uses_prior: pt_layers[i].uses_prior,
            });
        }
        if layers.is_empty() {
            None
        } else {
            Some(elaborate_pending_layers(path, &layers))
        }
    };
    let elaborate_partial_layers = |path: &SlotPath,
                                    pt: &PendingObjTermSlot,
                                    done: &PartialTermSlot,
                                    count: usize|
     -> Option<Term> {
        elaborate_slice_layers(
            path,
            &pt.layers,
            &done.layer_contracts,
            &done.layer_terms,
            count,
        )
    };

    // Build shared synthesis environment (runtime builtins + ready/placeholder inductives +
    // nominal structs + ready abstracts + ready terms, inserting ONLY acyclic ready aliases transparently).
    let mut base_env = build_synth_env(
        &lowered_obj_terms,
        &done_terms,
        &done_abstracts,
        lowered_obj_data,
        lowered_obj_structs,
        &done_data,
        &done_structs,
        &data_params_ready,
        &acyclic_aliases,
        &elaborate_partial_layers,
        None,
        None,
    );
    let slot_names: BTreeSet<SlotPath> = lowered_obj_terms
        .keys()
        .chain(lowered_obj_abstracts.keys())
        .chain(lowered_obj_data.keys())
        .chain(lowered_obj_structs.keys())
        .cloned()
        .collect();

    // `R3V-S2-02`: share `Arc<Decl>`, cached `Vec<BuiltinId>`, and cached synthetic record names
    // across all `insert_pending_impl_paths` calls so large `ReadDep::Impl` dependencies are
    // elaborated and scanned at most ONCE instead of `O(N * M)` across referencing slots/layers!
    type CachedSynthDecl = (Arc<Decl>, Vec<BuiltinId>, Vec<String>);
    #[derive(Default)]
    struct SynthDeclCache {
        opaque: HashMap<SlotPath, CachedSynthDecl>,
        transparent: HashMap<SlotPath, CachedSynthDecl>,
    }
    impl SynthDeclCache {
        fn invalidate(&mut self, dp: &SlotPath) {
            self.opaque.remove(dp);
            self.transparent.remove(dp);
        }
        fn insert_opaque(
            &mut self,
            env: &mut impl crate::cache::EnvSink,
            dp: &SlotPath,
            ct: &Term,
        ) {
            let (decl, builtins, recs) = self.opaque.entry(dp.clone()).or_insert_with(|| {
                let mut bset = BTreeSet::new();
                crate::abelian::collect_used_proof_builtins(ct, &mut bset);
                let mut rset = BTreeSet::new();
                collect_used_synthetic_records(ct, &mut rset);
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
                ensure_canonical_record_registered(env.env_mut(), r);
            }
            crate::abelian::insert_proof_builtins(env.env_mut(), builtins);
            env.put_decl_arc(GlobalKey::slot(dp.env_symbol()), Arc::clone(decl));
        }
        fn insert_transparent_or_opaque<F>(
            &mut self,
            env: &mut impl crate::cache::EnvSink,
            dp: &SlotPath,
            ct: &Term,
            pt: &PendingObjTermSlot,
            dt: &PartialTermSlot,
            elab_fn: &F,
        ) where
            F: Fn(&SlotPath, &PendingObjTermSlot, &PartialTermSlot, usize) -> Option<Term>,
        {
            if let Some((decl, builtins, recs)) = self.transparent.get(dp) {
                for r in recs {
                    ensure_canonical_record_registered(env.env_mut(), r);
                }
                crate::abelian::insert_proof_builtins(env.env_mut(), builtins);
                env.put_decl_arc(GlobalKey::slot(dp.env_symbol()), Arc::clone(decl));
                return;
            }
            if let Some(body) = elab_fn(dp, pt, dt, pt.layers.len()) {
                let mut bset = BTreeSet::new();
                crate::abelian::collect_used_proof_builtins(ct, &mut bset);
                crate::abelian::collect_used_proof_builtins(&body, &mut bset);
                let mut rset = BTreeSet::new();
                collect_used_synthetic_records(ct, &mut rset);
                collect_used_synthetic_records(&body, &mut rset);
                let builtins: Vec<BuiltinId> = bset.into_iter().collect();
                let recs: Vec<String> = rset.into_iter().collect();
                let decl = Arc::new(Decl {
                    ty: ct.clone(),
                    body: Some(body),
                });
                for r in &recs {
                    ensure_canonical_record_registered(env.env_mut(), r);
                }
                crate::abelian::insert_proof_builtins(env.env_mut(), &builtins);
                env.put_decl_arc(GlobalKey::slot(dp.env_symbol()), Arc::clone(&decl));
                self.transparent.insert(dp.clone(), (decl, builtins, recs));
            } else {
                self.insert_opaque(env, dp, ct);
            }
        }
    }
    let mut synth_decl_cache = SynthDeclCache::default();

    let insert_pending_impl_paths =
        |env: &mut crate::cache::EnvOverlayGuard<'_>,
         impl_paths: &BTreeSet<SlotPath>,
         lowered_obj_terms: &BTreeMap<SlotPath, PendingObjTermSlot>,
         done_terms: &BTreeMap<SlotPath, PartialTermSlot>,
         done_abstracts: &BTreeMap<SlotPath, Option<Term>>,
         decl_cache: &mut SynthDeclCache| {
            enum Step {
                Enter(SlotPath),
                Emit(SlotPath),
            }
            let mut visited = BTreeSet::new();
            let mut stack = Vec::new();
            for dp in impl_paths.iter().rev() {
                stack.push(Step::Enter(dp.clone()));
            }
            while let Some(step) = stack.pop() {
                match step {
                    Step::Enter(dp) => {
                        if !visited.insert(dp.clone()) {
                            continue;
                        }
                        if let Some(pt) = lowered_obj_terms.get(&dp) {
                            let dt = &done_terms[&dp];
                            // NEVER insert cyclic `:alias`es transparently into `whnf` (`R8-S2-05`)!
                            if type_aliases.contains(&dp) && !acyclic_aliases.contains(&dp) {
                                if let Some(ct) = &dt.contract {
                                    decl_cache.insert_opaque(env, &dp, ct);
                                }
                                continue;
                            }
                            stack.push(Step::Emit(dp));
                            for l in pt.layers.iter().rev() {
                                for d in l.deps.iter().rev() {
                                    match d {
                                        ReadDep::Impl { path: sub, .. }
                                            if !visited.contains(sub) =>
                                        {
                                            stack.push(Step::Enter(sub.clone()));
                                        }
                                        // Mirror `cache.rs`: when unfolding a non-alias body during
                                        // Stage-2 synthesis, ensure opaque `Interface` dependencies
                                        // referenced by that body are present in `env` (`R20-HB-05` / `HA-02`).
                                        ReadDep::Interface { path: sub, .. }
                                            if !visited.contains(sub) =>
                                        {
                                            if acyclic_aliases.contains(sub) {
                                                stack.push(Step::Enter(sub.clone()));
                                            } else if env
                                                .env()
                                                .get(&GlobalKey::slot(sub.env_symbol()))
                                                .is_none()
                                            {
                                                let sub_ct = done_abstracts
                                                    .get(sub)
                                                    .and_then(|o| o.as_ref())
                                                    .or_else(|| {
                                                        done_terms
                                                            .get(sub)
                                                            .and_then(|dt| dt.contract.as_ref())
                                                    });
                                                if let Some(ct) = sub_ct {
                                                    decl_cache.insert_opaque(env, sub, ct);
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        } else if let Some(Some(ct)) = done_abstracts.get(&dp) {
                            decl_cache.insert_opaque(env, &dp, ct);
                        }
                    }
                    Step::Emit(dp) => {
                        if let Some(pt) = lowered_obj_terms.get(&dp) {
                            let dt = &done_terms[&dp];
                            if let Some(ct) = &dt.contract {
                                decl_cache.insert_transparent_or_opaque(
                                    env,
                                    &dp,
                                    ct,
                                    pt,
                                    dt,
                                    &elaborate_partial_layers,
                                );
                            }
                        }
                    }
                }
            }
        };

    // Stage 0: Synthesize any pending `:data` parameter telescopes first so placeholder headers
    // carry exact parameter arities/types for abstracts, aliases, and schemas.
    let mut synthesized_any_data_params = false;
    for (dp, info) in lowered_obj_data {
        if data_params_ready.contains_key(dp) {
            continue;
        }
        let (k_params, k_indices) = {
            let mut overlay_guard;
            let env_ref: &mut Env = if info.impl_deps.is_empty() {
                for (_, pty) in info.params.iter().chain(info.indices.iter()) {
                    crate::abelian::insert_used_obj_proof_builtins(&mut base_env, pty);
                }
                &mut base_env
            } else {
                overlay_guard = crate::cache::EnvOverlayGuard::new(&mut base_env);
                insert_pending_impl_paths(
                    &mut overlay_guard,
                    &info.impl_deps,
                    &lowered_obj_terms,
                    &done_terms,
                    &done_abstracts,
                    &mut synth_decl_cache,
                );
                for (_, pty) in info.params.iter().chain(info.indices.iter()) {
                    crate::abelian::insert_used_obj_proof_builtins(overlay_guard.env_mut(), pty);
                }
                overlay_guard.env_mut()
            };
            let mut locals = Vec::new();
            let mut k_params = Vec::with_capacity(info.params.len());
            let mut k_indices = Vec::with_capacity(info.indices.len());
            let mut synth = SynthCtx {
                env: env_ref,
                data: &done_data,
                structs: &done_structs,
                impl_deps: &info.impl_deps,
                slot: dp,
                next_meta: 0,
                subst_budget: MAX_SYNTH_SUBST_NODES,
                strict_record_sort: false,
            };
            for (u, pty) in &info.params {
                let sp = synth.synth_term(&mut locals, pty, None)?;
                locals.push((*u, sp.clone()));
                k_params.push((*u, sp));
            }
            for (u, ity) in &info.indices {
                let si = synth.synth_term(&mut locals, ity, None)?;
                locals.push((*u, si.clone()));
                k_indices.push((*u, si));
            }
            (k_params, k_indices)
        };
        if !info.impl_deps.is_empty() {
            for (_, sp) in k_params.iter().chain(k_indices.iter()) {
                register_used_synthetic_records(&mut base_env, sp);
                crate::abelian::insert_used_proof_builtins(&mut base_env, sp);
            }
        }
        data_params_ready.insert(dp.clone(), (k_params, k_indices));
        synthesized_any_data_params = true;
    }
    if synthesized_any_data_params {
        base_env = build_synth_env(
            &lowered_obj_terms,
            &done_terms,
            &done_abstracts,
            lowered_obj_data,
            lowered_obj_structs,
            &done_data,
            &done_structs,
            &data_params_ready,
            &acyclic_aliases,
            &elaborate_partial_layers,
            None,
            None,
        );
    }

    // Stage 1: Best-effort early synthesis of pending acyclic `:alias` bodies (e.g.
    // `(:alias LinRec = (:Record (t Tok)))`) so `:data`/`:struct` fields referencing an alias
    // whose body is a `(:Record ...)` unfold accurately during schema synthesis!
    // Shared readiness check + unified trial synthesis helper (`R19-S2-03`, `R20-HB-04`) reused
    // identically across Stage 1, Stage 2 invalidated alias re-synth, and Pass 1 `AliasBody`.
    let has_pending_schemas =
        done_data.len() < lowered_obj_data.len() || done_structs.len() < lowered_obj_structs.len();
    let mut early_alias_paths: Vec<SlotPath> = Vec::new();
    let alias_non_schema_deps_ready =
        |path: &SlotPath,
         lowered_obj_terms: &BTreeMap<SlotPath, PendingObjTermSlot>,
         done_terms: &BTreeMap<SlotPath, PartialTermSlot>,
         done_abstracts: &BTreeMap<SlotPath, Option<Term>>|
         -> bool {
            let pt = &lowered_obj_terms[path];
            let mut slot_refs = BTreeSet::new();
            let mut impl_work: Vec<SlotPath> = Vec::new();
            let mut impl_seen: BTreeSet<SlotPath> = BTreeSet::new();
            for l in &pt.layers {
                collect_obj_final_slots(&l.term, &mut slot_refs);
                for d in &l.deps {
                    if let ReadDep::Impl { path: dp, .. } = d {
                        slot_refs.insert(dp.clone());
                        if impl_seen.insert(dp.clone()) {
                            impl_work.push(dp.clone());
                        }
                    }
                }
            }
            // Check transitive `ReadDep::Impl` callees (both aliases and non-aliases!) so every
            // unfolded body required during early alias synthesis is already finalized (`R20-HB-04`).
            while let Some(dp) = impl_work.pop() {
                if &dp == path {
                    continue;
                }
                if lowered_obj_abstracts.contains_key(&dp) && done_abstracts[&dp].is_none() {
                    return false;
                }
                if let Some(dt) = done_terms.get(&dp) {
                    if dt.contract.is_none()
                        || dt.layer_contracts.iter().any(Option::is_none)
                        || dt.layer_terms.iter().any(Option::is_none)
                    {
                        return false;
                    }
                    if let Some(sub_pt) = lowered_obj_terms.get(&dp) {
                        for l in &sub_pt.layers {
                            for d in &l.deps {
                                match d {
                                    ReadDep::Impl { path: sub, .. } => {
                                        if impl_seen.insert(sub.clone()) {
                                            impl_work.push(sub.clone());
                                        }
                                    }
                                    ReadDep::Interface { path: sub, .. } => {
                                        slot_refs.insert(sub.clone());
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
            for dp in slot_refs {
                if &dp == path {
                    continue;
                }
                if lowered_obj_abstracts.contains_key(&dp) && done_abstracts[&dp].is_none() {
                    return false;
                }
                if let Some(dt) = done_terms.get(&dp) {
                    if dt.contract.is_none() {
                        return false;
                    }
                    if acyclic_aliases.contains(&dp)
                        && (dt.layer_contracts.iter().any(Option::is_none)
                            || dt.layer_terms.iter().any(Option::is_none))
                    {
                        return false;
                    }
                }
            }
            true
        };
    let try_synth_early_alias = |path: &SlotPath,
                                 base_env: &mut Env,
                                 lowered_obj_terms: &mut BTreeMap<SlotPath, PendingObjTermSlot>,
                                 done_terms: &mut BTreeMap<SlotPath, PartialTermSlot>,
                                 done_abstracts: &BTreeMap<SlotPath, Option<Term>>,
                                 done_data: &BTreeMap<SlotPath, ResolvedDataInfo>,
                                 done_structs: &BTreeMap<SlotPath, ResolvedStructInfo>,
                                 decl_cache: &mut SynthDeclCache|
     -> Result<bool, ObjError> {
        let layer_count = lowered_obj_terms[path].layers.len();
        if done_terms[path].contract.is_none()
            || done_terms[path].layer_contracts.iter().any(Option::is_none)
            || done_terms[path].layer_terms.iter().all(Option::is_some)
            || !alias_non_schema_deps_ready(path, lowered_obj_terms, done_terms, done_abstracts)
        {
            return Ok(false);
        }
        let mut ok = true;
        let mut trial_terms: Vec<Option<Term>> = done_terms[path].layer_terms.clone();
        let trial_cts: Vec<Option<Term>> = done_terms[path].layer_contracts.clone();
        let mut extra_layer_deps: Vec<(usize, BTreeSet<String>)> = Vec::new();
        let mut prior_elab_nodes = 0usize;
        let mut layer_prefix_nodes: Vec<usize> = vec![0usize];
        let mut cum_prior_impls: BTreeSet<SlotPath> = BTreeSet::new();
        let mut cum_seeded_up_to: usize = 0;
        for idx in 0..layer_count {
            if let Some(ref existing) = trial_terms[idx] {
                let prev_sum = *layer_prefix_nodes.last().unwrap_or(&0);
                let lc = crate::resolve::count_term_nodes_capped(
                    existing,
                    crate::resolve::MAX_PRIOR_ELAB_NODES,
                )
                .saturating_add(lowered_obj_terms[path].layers[idx].deps.len());
                layer_prefix_nodes.push(prev_sum.saturating_add(lc));
                continue;
            }
            let pt = &lowered_obj_terms[path];
            let l = &pt.layers[idx];
            let need_prior_impl = l.uses_prior
                && idx > 0
                && l.deps
                    .iter()
                    .any(|d| matches!(d, ReadDep::PriorImpl { path: dp, .. } if dp == path));
            if need_prior_impl {
                let cost = layer_prefix_nodes
                    .get(idx)
                    .copied()
                    .unwrap_or(crate::resolve::MAX_PRIOR_ELAB_NODES);
                prior_elab_nodes = prior_elab_nodes.saturating_add(cost);
                if prior_elab_nodes > crate::resolve::MAX_PRIOR_ELAB_NODES {
                    return Err(ObjError::ResourceLimitExceeded(format!(
                        "cumulative PriorImpl synthesis elaboration exceeded limit ({}) at '{}'",
                        crate::resolve::MAX_PRIOR_ELAB_NODES,
                        path
                    )));
                }
            }
            let mut ideps: BTreeSet<SlotPath> = l
                .deps
                .iter()
                .filter_map(|d| match d {
                    ReadDep::Impl { path, .. } => Some(path.clone()),
                    _ => None,
                })
                .collect();
            // Match Pass 2 (`R5-S2-L3b`, `R20-HB-04`, `R3V-S2-02`, `R3H-HC-03`): incrementally
            // expose lower layers' `ReadDep::Impl` callees ONLY when unfolding `@prior` via `PriorImpl`!
            if need_prior_impl {
                while cum_seeded_up_to < idx {
                    for d in &pt.layers[cum_seeded_up_to].deps {
                        if let ReadDep::Impl { path: dp, .. } = d {
                            cum_prior_impls.insert(dp.clone());
                        }
                    }
                    cum_seeded_up_to += 1;
                }
                ideps.extend(cum_prior_impls.iter().cloned());
            }
            let resolved_ct = trial_cts[idx].as_ref().unwrap();
            let mut overlay_guard;
            let env_ref: &mut Env = if ideps.is_empty() && !(l.uses_prior && idx > 0) {
                register_used_synthetic_records(base_env, resolved_ct);
                crate::abelian::insert_used_obj_proof_builtins(base_env, &l.term);
                crate::abelian::insert_used_proof_builtins(base_env, resolved_ct);
                base_env
            } else {
                overlay_guard = crate::cache::EnvOverlayGuard::new(base_env);
                insert_pending_impl_paths(
                    &mut overlay_guard,
                    &ideps,
                    lowered_obj_terms,
                    done_terms,
                    done_abstracts,
                    decl_cache,
                );
                if l.uses_prior && idx > 0 {
                    let prev_ct = trial_cts[idx - 1].as_ref().unwrap();
                    register_used_synthetic_records(overlay_guard.env_mut(), prev_ct);
                    crate::abelian::insert_used_proof_builtins(overlay_guard.env_mut(), prev_ct);
                    if need_prior_impl
                        && let Some(pb) =
                            elaborate_slice_layers(path, &pt.layers, &trial_cts, &trial_terms, idx)
                    {
                        register_used_synthetic_records(overlay_guard.env_mut(), &pb);
                        crate::abelian::insert_used_proof_builtins(overlay_guard.env_mut(), &pb);
                        overlay_guard.insert_transparent(
                            GlobalKey::Prior(path.env_symbol()),
                            prev_ct.clone(),
                            pb,
                        );
                    } else {
                        overlay_guard
                            .insert_opaque(GlobalKey::Prior(path.env_symbol()), prev_ct.clone());
                    }
                }
                register_used_synthetic_records(overlay_guard.env_mut(), resolved_ct);
                crate::abelian::insert_used_obj_proof_builtins(overlay_guard.env_mut(), &l.term);
                crate::abelian::insert_used_proof_builtins(overlay_guard.env_mut(), resolved_ct);
                overlay_guard.env_mut()
            };
            let mut locals = Vec::new();
            let mut synth = SynthCtx {
                env: env_ref,
                data: done_data,
                structs: done_structs,
                impl_deps: &ideps,
                slot: path,
                next_meta: 0,
                subst_budget: MAX_SYNTH_SUBST_NODES,
                strict_record_sort: true,
            };
            match synth.synth_term(&mut locals, &l.term, Some(resolved_ct)) {
                Ok(rt) => {
                    let mut eg = BTreeSet::new();
                    collect_term_globals(&rt, &mut eg);
                    extra_layer_deps.push((idx, eg));
                    let prev_sum = *layer_prefix_nodes.last().unwrap_or(&0);
                    let lc = crate::resolve::count_term_nodes_capped(
                        &rt,
                        crate::resolve::MAX_PRIOR_ELAB_NODES,
                    )
                    .saturating_add(l.deps.len());
                    layer_prefix_nodes.push(prev_sum.saturating_add(lc));
                    trial_terms[idx] = Some(rt);
                }
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            return Ok(false);
        }
        for (idx, eg) in extra_layer_deps {
            let layer = &mut lowered_obj_terms.get_mut(path).unwrap().layers[idx];
            for g in eg {
                let sp = SlotPath::from_dotted(&g);
                if slot_names.contains(&sp) {
                    let dep = if type_aliases.contains(&sp) {
                        ReadDep::Impl { depth: 0, path: sp }
                    } else {
                        ReadDep::Interface { depth: 0, path: sp }
                    };
                    if !layer.deps.contains(&dep) {
                        layer.deps.push(dep);
                    }
                }
            }
            layer.deps.sort();
            layer.deps.dedup();
        }
        let dt = done_terms.get_mut(path).unwrap();
        dt.layer_terms = trial_terms;
        decl_cache.invalidate(path);
        if let Some(ct) = dt.contract.clone()
            && let Some(body) =
                elaborate_partial_layers(path, &lowered_obj_terms[path], dt, layer_count)
        {
            register_used_synthetic_records(base_env, &ct);
            register_used_synthetic_records(base_env, &body);
            crate::abelian::insert_used_proof_builtins(base_env, &ct);
            crate::abelian::insert_used_proof_builtins(base_env, &body);
            base_env.insert_transparent(GlobalKey::slot(path.env_symbol()), ct, body);
            return Ok(true);
        }
        Ok(false)
    };
    if has_pending_schemas {
        for path in &ordered_paths {
            if acyclic_aliases.contains(path)
                && try_synth_early_alias(
                    path,
                    &mut base_env,
                    &mut lowered_obj_terms,
                    &mut done_terms,
                    &done_abstracts,
                    &done_data,
                    &done_structs,
                    &mut synth_decl_cache,
                )?
            {
                early_alias_paths.push(path.clone());
            }
        }
    }

    // Stage 2: Finalize all `:data` and `:struct` schemas in topological SCC order with
    // incremental `base_env` registration, dirty-worklist propagation, and direct `&mut base_env`
    // borrowing when `impl_deps` is empty (`R15-S2-07`, `R16-HC-05`: reduces `O(N^3)` -> `O(N)`
    // on deep schema chains!).
    if has_pending_schemas {
        // Collect all schema nodes (`Data` ∪ `Struct`) and build their direct dependency graph
        // (expanding 1-hop through `acyclic_aliases` so alias-mediated schema chains stay ordered).
        let mut schema_nodes: Vec<SlotPath> =
            Vec::with_capacity(lowered_obj_data.len() + lowered_obj_structs.len());
        let mut schema_set: BTreeSet<SlotPath> = BTreeSet::new();
        for p in lowered_obj_data.keys().chain(lowered_obj_structs.keys()) {
            if schema_set.insert(p.clone()) {
                schema_nodes.push(p.clone());
            }
        }

        let collect_obj_schema_refs = |root: &ObjTerm, out: &mut BTreeSet<SlotPath>| {
            let mut stack: Vec<&ObjTerm> = vec![root];
            while let Some(cur) = stack.pop() {
                match cur {
                    ObjTerm::Slot(crate::ast::SlotRef::Final { depth: 0, path }) => {
                        out.insert(path.clone());
                    }
                    ObjTerm::DataTy { data, .. }
                    | ObjTerm::Ctor { data, .. }
                    | ObjTerm::MatchData { data, .. } => {
                        if let crate::ast::SchemaRef::Final { depth: 0, path } = data {
                            out.insert(path.clone());
                        }
                    }
                    ObjTerm::NewStruct { schema, .. }
                    | ObjTerm::WithStruct { schema, .. }
                    | ObjTerm::FocusField { schema, .. } => {
                        if let crate::ast::SchemaRef::Final { depth: 0, path } = schema {
                            out.insert(path.clone());
                        }
                    }
                    ObjTerm::ZoomStruct { outer, sub, .. } => {
                        for s in [outer, sub] {
                            if let crate::ast::SchemaRef::Final { depth: 0, path } = s {
                                out.insert(path.clone());
                            }
                        }
                    }
                    ObjTerm::SplitState {
                        outer, left, right, ..
                    } => {
                        for s in [outer, left, right] {
                            if let crate::ast::SchemaRef::Final { depth: 0, path } = s {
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
        };

        // Compute transitive non-schema decls referenced by any schema (tracking `impl_reached`
        // so unfolded non-alias bodies also contribute their `Interface`/`Impl` deps, `R19-S2-01`,
        // `R20-HB-05`, `R20-HA-02`).
        let mut stage2_needed_decls: BTreeSet<SlotPath> = BTreeSet::new();
        let mut impl_reached: BTreeSet<SlotPath> = BTreeSet::new();
        let mut iface_scanned: BTreeSet<SlotPath> = BTreeSet::new();
        let mut body_scanned: BTreeSet<SlotPath> = BTreeSet::new();
        let mut decl_work: Vec<SlotPath> = Vec::new();
        let mut schema_raw_refs: BTreeMap<SlotPath, BTreeSet<SlotPath>> = BTreeMap::new();
        for p in &schema_nodes {
            let mut iface_refs = BTreeSet::new();
            let mut impl_refs = BTreeSet::new();
            if let Some(info) = lowered_obj_data.get(p) {
                for (_, pty) in info.params.iter().chain(info.indices.iter()) {
                    collect_obj_schema_refs(pty, &mut iface_refs);
                }
                for (_, cfields, ret_indices) in &info.ctors {
                    for (_, fty) in cfields {
                        collect_obj_schema_refs(fty, &mut iface_refs);
                    }
                    for r in ret_indices {
                        collect_obj_schema_refs(r, &mut iface_refs);
                    }
                }
                impl_refs.extend(info.impl_deps.iter().cloned());
            } else if let Some(info) = lowered_obj_structs.get(p) {
                for (_, fty) in &info.fields {
                    collect_obj_schema_refs(fty, &mut iface_refs);
                }
                impl_refs.extend(info.impl_deps.iter().cloned());
            }
            for r in &iface_refs {
                if !schema_set.contains(r) && stage2_needed_decls.insert(r.clone()) {
                    decl_work.push(r.clone());
                }
            }
            for r in &impl_refs {
                if !schema_set.contains(r) {
                    let new_decl = stage2_needed_decls.insert(r.clone());
                    let new_impl = impl_reached.insert(r.clone());
                    if new_decl || new_impl {
                        decl_work.push(r.clone());
                    }
                }
            }
            iface_refs.extend(impl_refs);
            schema_raw_refs.insert(p.clone(), iface_refs);
        }
        while let Some(dp) = decl_work.pop() {
            let mut next_iface = BTreeSet::new();
            let mut next_impl = BTreeSet::new();
            if iface_scanned.insert(dp.clone()) {
                if let Some(ct) = lowered_obj_abstracts.get(&dp) {
                    collect_obj_schema_refs(ct, &mut next_iface);
                    if let Some(ideps) = abstract_impl_deps.get(&dp) {
                        next_impl.extend(ideps.iter().cloned());
                    }
                } else if let Some(pt) = lowered_obj_terms.get(&dp) {
                    collect_obj_schema_refs(&pt.contract, &mut next_iface);
                    for l in &pt.layers {
                        collect_obj_schema_refs(&l.contract, &mut next_iface);
                        for d in &l.deps {
                            if let ReadDep::Impl { path: ip, .. } = d {
                                next_impl.insert(ip.clone());
                            }
                        }
                    }
                }
            }
            if (acyclic_aliases.contains(&dp) || impl_reached.contains(&dp))
                && body_scanned.insert(dp.clone())
                && let Some(pt) = lowered_obj_terms.get(&dp)
            {
                for l in &pt.layers {
                    collect_obj_schema_refs(&l.term, &mut next_iface);
                    for d in &l.deps {
                        match d {
                            ReadDep::Impl { path: ip, .. } => {
                                next_impl.insert(ip.clone());
                            }
                            ReadDep::Interface { path: ip, .. } => {
                                next_iface.insert(ip.clone());
                            }
                            _ => {}
                        }
                    }
                }
            }
            for nr in next_iface {
                if !schema_set.contains(&nr) && stage2_needed_decls.insert(nr.clone()) {
                    decl_work.push(nr);
                }
            }
            for nr in next_impl {
                if !schema_set.contains(&nr) {
                    let new_decl = stage2_needed_decls.insert(nr.clone());
                    let new_impl = impl_reached.insert(nr.clone());
                    if new_decl || new_impl {
                        decl_work.push(nr);
                    }
                }
            }
        }

        // Transitive closure of schema deps through multi-hop `acyclic_aliases`, unfolded
        // `impl_reached` non-alias bodies, AND non-alias slot contracts (`R17-S2-06`, `R20-HB-05`).
        let mut alias_direct_refs: BTreeMap<SlotPath, BTreeSet<SlotPath>> = BTreeMap::new();
        for ap in &acyclic_aliases {
            if let Some(pt) = lowered_obj_terms.get(ap) {
                let mut refs = BTreeSet::new();
                collect_obj_schema_refs(&pt.contract, &mut refs);
                for l in &pt.layers {
                    collect_obj_schema_refs(&l.term, &mut refs);
                }
                alias_direct_refs.insert(ap.clone(), refs);
            }
        }
        let mut slot_contract_direct_refs: BTreeMap<SlotPath, BTreeSet<SlotPath>> = BTreeMap::new();
        for (p, ct) in &lowered_obj_abstracts {
            let mut refs = BTreeSet::new();
            collect_obj_schema_refs(ct, &mut refs);
            if !refs.is_empty() {
                slot_contract_direct_refs.insert(p.clone(), refs);
            }
        }
        for (p, pt) in &lowered_obj_terms {
            if acyclic_aliases.contains(p) {
                continue;
            }
            let mut refs = BTreeSet::new();
            collect_obj_schema_refs(&pt.contract, &mut refs);
            if impl_reached.contains(p) {
                for l in &pt.layers {
                    collect_obj_schema_refs(&l.term, &mut refs);
                }
            }
            if !refs.is_empty() {
                slot_contract_direct_refs.insert(p.clone(), refs);
            }
        }

        let expand_transitive_schema_deps =
            |seeds: &BTreeSet<SlotPath>,
             out_schemas: &mut BTreeSet<SlotPath>,
             out_aliases: &mut BTreeSet<SlotPath>| {
                let mut visited: BTreeSet<SlotPath> = BTreeSet::new();
                let mut work: Vec<SlotPath> = seeds.iter().cloned().collect();
                while let Some(r) = work.pop() {
                    if !visited.insert(r.clone()) {
                        continue;
                    }
                    if schema_set.contains(&r) {
                        out_schemas.insert(r);
                    } else if let Some(arefs) = alias_direct_refs.get(&r) {
                        out_aliases.insert(r);
                        for next in arefs {
                            if !visited.contains(next) {
                                work.push(next.clone());
                            }
                        }
                    } else if let Some(crefs) = slot_contract_direct_refs.get(&r) {
                        for next in crefs {
                            if !visited.contains(next) {
                                work.push(next.clone());
                            }
                        }
                    }
                }
            };

        let mut alias_schema_deps: BTreeMap<SlotPath, BTreeSet<SlotPath>> = BTreeMap::new();
        for (ap, seeds) in &alias_direct_refs {
            let mut deps = BTreeSet::new();
            let mut used_aliases = BTreeSet::new();
            expand_transitive_schema_deps(seeds, &mut deps, &mut used_aliases);
            if !deps.is_empty() {
                alias_schema_deps.insert(ap.clone(), deps);
            }
        }

        let mut schema_deps: BTreeMap<SlotPath, BTreeSet<SlotPath>> = BTreeMap::new();
        let mut rev_schema_deps: BTreeMap<SlotPath, Vec<SlotPath>> = BTreeMap::new();
        let mut alias_to_schema_users: BTreeMap<SlotPath, Vec<SlotPath>> = BTreeMap::new();
        let mut schema_used_aliases: BTreeMap<SlotPath, BTreeSet<SlotPath>> = BTreeMap::new();
        for p in &schema_nodes {
            let raw_refs = &schema_raw_refs[p];
            let mut deps = BTreeSet::new();
            let mut used_aliases = BTreeSet::new();
            expand_transitive_schema_deps(raw_refs, &mut deps, &mut used_aliases);
            for ap in &used_aliases {
                alias_to_schema_users
                    .entry(ap.clone())
                    .or_default()
                    .push(p.clone());
            }
            if !used_aliases.is_empty() {
                schema_used_aliases.insert(p.clone(), used_aliases);
            }
            for d in &deps {
                rev_schema_deps
                    .entry(d.clone())
                    .or_default()
                    .push(p.clone());
            }
            schema_deps.insert(p.clone(), deps);
        }

        // Seed proof builtins referenced by raw schemas into any rebuilt Stage-2 env.
        let seed_stage2_proof_builtins = |env: &mut Env| {
            for info in lowered_obj_data.values() {
                for (_, pty) in info.params.iter().chain(info.indices.iter()) {
                    crate::abelian::insert_used_obj_proof_builtins(env, pty);
                }
                for (_, cfields, ret_indices) in &info.ctors {
                    for (_, fty) in cfields {
                        crate::abelian::insert_used_obj_proof_builtins(env, fty);
                    }
                    for r in ret_indices {
                        crate::abelian::insert_used_obj_proof_builtins(env, r);
                    }
                }
            }
            for info in lowered_obj_structs.values() {
                for (_, fty) in &info.fields {
                    crate::abelian::insert_used_obj_proof_builtins(env, fty);
                }
            }
        };

        // Iterative Tarjan SCC over `schema_nodes` -> reverse topological order (deps first!).
        // Computed BEFORE initial Stage-2 `base_env` so downstream plain schemas (`W_i`) and
        // decls referencing pending schemas (`a_i : S_i`) can be staged incrementally in O(N)
        // instead of forcing O(N) full `build_synth_env` rebuilds (`R20-HC-04`).
        let schema_sccs: Vec<Vec<SlotPath>> = {
            struct Frame<'a> {
                v: &'a SlotPath,
                neighbors: Vec<&'a SlotPath>,
                next_idx: usize,
            }
            let mut index = 0usize;
            let mut indices: BTreeMap<&SlotPath, usize> = BTreeMap::new();
            let mut lowlink: BTreeMap<&SlotPath, usize> = BTreeMap::new();
            let mut on_stack: BTreeSet<&SlotPath> = BTreeSet::new();
            let mut tstack: Vec<&SlotPath> = Vec::new();
            let mut call_stack: Vec<Frame<'_>> = Vec::new();
            let mut out_sccs: Vec<Vec<SlotPath>> = Vec::new();
            for root in &schema_nodes {
                if indices.contains_key(root) {
                    continue;
                }
                indices.insert(root, index);
                lowlink.insert(root, index);
                index += 1;
                tstack.push(root);
                on_stack.insert(root);
                let neighbors = schema_deps
                    .get(root)
                    .map(|ds| ds.iter().collect())
                    .unwrap_or_default();
                call_stack.push(Frame {
                    v: root,
                    neighbors,
                    next_idx: 0,
                });
                while let Some(fr) = call_stack.last_mut() {
                    if fr.next_idx < fr.neighbors.len() {
                        let w = fr.neighbors[fr.next_idx];
                        fr.next_idx += 1;
                        if !indices.contains_key(w) {
                            indices.insert(w, index);
                            lowlink.insert(w, index);
                            index += 1;
                            tstack.push(w);
                            on_stack.insert(w);
                            let wn = schema_deps
                                .get(w)
                                .map(|ds| ds.iter().collect())
                                .unwrap_or_default();
                            call_stack.push(Frame {
                                v: w,
                                neighbors: wn,
                                next_idx: 0,
                            });
                        } else if on_stack.contains(w) {
                            let iw = indices[w];
                            let lv = lowlink.get_mut(fr.v).unwrap();
                            if iw < *lv {
                                *lv = iw;
                            }
                        }
                    } else {
                        let v = fr.v;
                        call_stack.pop();
                        if lowlink[v] == indices[v] {
                            let mut scc = Vec::new();
                            while let Some(w) = tstack.pop() {
                                on_stack.remove(w);
                                scc.push(w.clone());
                                if w == v {
                                    break;
                                }
                            }
                            scc.sort();
                            out_sccs.push(scc);
                        }
                        if let Some(parent) = call_stack.last() {
                            let lv = lowlink[v];
                            let lp = lowlink.get_mut(parent.v).unwrap();
                            if lv < *lp {
                                *lp = lv;
                            }
                        }
                    }
                }
            }
            out_sccs
        };

        let mut scc_idx_of: BTreeMap<SlotPath, usize> = BTreeMap::new();
        for (si, scc) in schema_sccs.iter().enumerate() {
            for p in scc {
                scc_idx_of.insert(p.clone(), si);
            }
        }

        // Compute `unregistered_schemas` = every schema that is pending synthesis OR downstream
        // of a pending schema (so plain wrappers `W_i` stay 0-ctor placeholders until their
        // upstream `S_i` registers in Round 0), and defer Stage-2 decls (`a_i : S_i`) until
        // every schema they reference has registered (`R20-HC-04`).
        let mut unregistered_schemas: BTreeSet<SlotPath> = BTreeSet::new();
        for scc in &schema_sccs {
            let has_pending = scc
                .iter()
                .any(|p| !done_data.contains_key(p) && !done_structs.contains_key(p));
            let dep_pending = scc.iter().any(|p| {
                schema_deps
                    .get(p)
                    .is_some_and(|ds| ds.iter().any(|d| unregistered_schemas.contains(d)))
            });
            if has_pending || dep_pending {
                unregistered_schemas.extend(scc.iter().cloned());
            }
        }

        let mut active_stage2_decls: BTreeSet<SlotPath> = BTreeSet::new();
        let mut deferred_remaining: BTreeMap<SlotPath, usize> = BTreeMap::new();
        let mut schema_to_deferred_decls: BTreeMap<SlotPath, Vec<SlotPath>> = BTreeMap::new();
        for dp in &stage2_needed_decls {
            let mut seeds = BTreeSet::new();
            if let Some(ct) = lowered_obj_abstracts.get(dp) {
                collect_obj_schema_refs(ct, &mut seeds);
            } else if let Some(pt) = lowered_obj_terms.get(dp) {
                collect_obj_schema_refs(&pt.contract, &mut seeds);
                if acyclic_aliases.contains(dp) {
                    for l in &pt.layers {
                        collect_obj_schema_refs(&l.term, &mut seeds);
                    }
                }
            }
            let mut deps = BTreeSet::new();
            let mut used_aliases = BTreeSet::new();
            expand_transitive_schema_deps(&seeds, &mut deps, &mut used_aliases);
            let unreg: Vec<SlotPath> = deps
                .into_iter()
                .filter(|s| unregistered_schemas.contains(s))
                .collect();
            if unreg.is_empty() {
                active_stage2_decls.insert(dp.clone());
            } else {
                deferred_remaining.insert(dp.clone(), unreg.len());
                for s in unreg {
                    schema_to_deferred_decls
                        .entry(s)
                        .or_default()
                        .push(dp.clone());
                }
            }
        }

        let scc_direct_decls: Vec<Vec<SlotPath>> = schema_sccs
            .iter()
            .map(|scc| {
                let mut ds = BTreeSet::new();
                for p in scc {
                    for r in &schema_raw_refs[p] {
                        if !schema_set.contains(r) {
                            ds.insert(r.clone());
                        }
                    }
                }
                ds.into_iter().collect()
            })
            .collect();

        // Build initial Stage-2 `base_env` with only `active_stage2_decls` and 0-ctor
        // placeholders for `unregistered_schemas` so Round 0 registers every acyclic SCC in O(1)!
        base_env = build_synth_env(
            &lowered_obj_terms,
            &done_terms,
            &done_abstracts,
            lowered_obj_data,
            lowered_obj_structs,
            &done_data,
            &done_structs,
            &data_params_ready,
            &acyclic_aliases,
            &elaborate_partial_layers,
            Some(&active_stage2_decls),
            Some(&unregistered_schemas),
        );
        seed_stage2_proof_builtins(&mut base_env);

        let insert_stage2_decl =
            |env: &mut Env,
             dp: &SlotPath,
             lowered_obj_terms: &BTreeMap<SlotPath, PendingObjTermSlot>,
             done_terms: &BTreeMap<SlotPath, PartialTermSlot>| {
                if let Some(Some(ct)) = done_abstracts.get(dp) {
                    register_used_synthetic_records(env, ct);
                    crate::abelian::insert_used_proof_builtins(env, ct);
                    env.insert_opaque(GlobalKey::slot(dp.env_symbol()), ct.clone());
                } else if let Some(pt) = lowered_obj_terms.get(dp) {
                    let dt = &done_terms[dp];
                    if let Some(ct) = &dt.contract {
                        register_used_synthetic_records(env, ct);
                        crate::abelian::insert_used_proof_builtins(env, ct);
                        if acyclic_aliases.contains(dp)
                            && !pt.layers.is_empty()
                            && let Some(body) =
                                elaborate_partial_layers(dp, pt, dt, pt.layers.len())
                        {
                            register_used_synthetic_records(env, &body);
                            crate::abelian::insert_used_proof_builtins(env, &body);
                            env.insert_transparent(
                                GlobalKey::slot(dp.env_symbol()),
                                ct.clone(),
                                body,
                            );
                        } else {
                            env.insert_opaque(GlobalKey::slot(dp.env_symbol()), ct.clone());
                        }
                    }
                }
            };

        // Track `(level, mode, ctors.len())` so 0-ctor placeholder -> real-ctor transitions at
        // `(0, UNRESTRICTED)` are always observed and propagated (`R19-S2-01`).
        let mut registered_meta: BTreeMap<String, (u32, ResourceMode, usize)> = schema_nodes
            .iter()
            .filter_map(|p| {
                let sym = p.env_symbol();
                base_env
                    .get_inductive(&sym)
                    .map(|ind| (sym, (ind.level, ind.mode, ind.ctors.len())))
            })
            .collect();

        let max_rounds = schema_nodes.len().saturating_add(2);
        let max_stage2_ops = schema_nodes.len().saturating_mul(16).clamp(1_024, 200_000);
        let mut stage2_ops = 0usize;
        let mut dirty: BTreeSet<SlotPath> = BTreeSet::new();

        for round in 0..max_rounds {
            let mut next_dirty: BTreeSet<SlotPath> = BTreeSet::new();
            let mut round_upgraded_schemas: BTreeSet<SlotPath> = BTreeSet::new();
            let mut need_env_rebuild = false;
            let mut stale_schemas: BTreeSet<SlotPath> = BTreeSet::new();

            for (cur_si, scc) in schema_sccs.iter().enumerate() {
                let scc_will_synth = scc.iter().any(|p| {
                    if let Some(info) = lowered_obj_data.get(p) {
                        if round == 0 {
                            !done_data.contains_key(p)
                        } else {
                            dirty.contains(p) && raw_data_needs_synthesis(info, lowered_obj_data)
                        }
                    } else if let Some(info) = lowered_obj_structs.get(p) {
                        if round == 0 {
                            !done_structs.contains_key(p)
                        } else {
                            dirty.contains(p) && raw_struct_needs_synthesis(info, lowered_obj_data)
                        }
                    } else {
                        false
                    }
                });
                let scc_depends_on_stale = !stale_schemas.is_empty()
                    && scc.iter().any(|p| {
                        schema_deps
                            .get(p)
                            .is_some_and(|ds| ds.iter().any(|d| stale_schemas.contains(d)))
                    });
                // Flush ONE rebuild before synthesizing any SCC that depends on a deferred stale
                // schema so downstream synthesis never sees a 0-ctor placeholder (`R19-S2-01`)!
                if scc_will_synth && scc_depends_on_stale {
                    stage2_ops = stage2_ops.saturating_add(schema_nodes.len().max(1));
                    if stage2_ops > max_stage2_ops {
                        return Err(ObjError::KernelCheckFailed {
                            slot: scc[0].clone(),
                            err: KernelError::ReductionFuelExhausted,
                        });
                    }
                    // Release all already-synthesized stale schemas from `unregistered_schemas`
                    // and activate any deferred decls unblocked by them before rebuilding!
                    for st in &stale_schemas {
                        if unregistered_schemas.remove(st)
                            && let Some(waiters) = schema_to_deferred_decls.get(st)
                        {
                            for dp in waiters {
                                if let Some(rem) = deferred_remaining.get_mut(dp) {
                                    *rem = rem.saturating_sub(1);
                                    if *rem == 0 {
                                        deferred_remaining.remove(dp);
                                        active_stage2_decls.insert(dp.clone());
                                    }
                                }
                            }
                        }
                    }
                    base_env = build_synth_env(
                        &lowered_obj_terms,
                        &done_terms,
                        &done_abstracts,
                        lowered_obj_data,
                        lowered_obj_structs,
                        &done_data,
                        &done_structs,
                        &data_params_ready,
                        &acyclic_aliases,
                        &elaborate_partial_layers,
                        Some(&active_stage2_decls),
                        (!unregistered_schemas.is_empty()).then_some(&unregistered_schemas),
                    );
                    seed_stage2_proof_builtins(&mut base_env);
                    for sp in &schema_nodes {
                        let sym = sp.env_symbol();
                        if let Some(ind) = base_env.get_inductive(&sym) {
                            let new_m = (ind.level, ind.mode, ind.ctors.len());
                            let old_m = registered_meta.get(&sym).copied();
                            if old_m != Some(new_m) {
                                registered_meta.insert(sym, new_m);
                                round_upgraded_schemas.insert(sp.clone());
                                if let Some(deps) = rev_schema_deps.get(sp) {
                                    for dep in deps {
                                        let dep_needs_synth =
                                            lowered_obj_data.get(dep).is_some_and(|i| {
                                                raw_data_needs_synthesis(i, lowered_obj_data)
                                            }) || lowered_obj_structs.get(dep).is_some_and(|i| {
                                                raw_struct_needs_synthesis(i, lowered_obj_data)
                                            });
                                        if !dep_needs_synth {
                                            continue;
                                        }
                                        let dep_si = scc_idx_of[dep];
                                        let will_run_this_round = dep_si >= cur_si
                                            && if round == 0 {
                                                (!done_data.contains_key(dep)
                                                    && !done_structs.contains_key(dep))
                                                    || unregistered_schemas.contains(dep)
                                            } else {
                                                dirty.contains(dep)
                                            };
                                        if !will_run_this_round {
                                            next_dirty.insert(dep.clone());
                                        }
                                    }
                                }
                            }
                        }
                    }
                    stale_schemas.clear();
                    need_env_rebuild = false;
                }

                // Rare cyclic case (`S <-> decl`): if `scc` directly references a decl still
                // deferred (because that decl depends on `scc` itself or a later SCC), force-insert
                // it into `base_env` right before synthesizing `scc`.
                if scc_will_synth && !deferred_remaining.is_empty() {
                    let mut force_work: Vec<SlotPath> = Vec::new();
                    for dp in &scc_direct_decls[cur_si] {
                        if deferred_remaining.contains_key(dp) {
                            force_work.push(dp.clone());
                        }
                    }
                    while let Some(dp) = force_work.pop() {
                        if deferred_remaining.remove(&dp).is_some()
                            && active_stage2_decls.insert(dp.clone())
                        {
                            insert_stage2_decl(&mut base_env, &dp, &lowered_obj_terms, &done_terms);
                            let mut sub_refs = BTreeSet::new();
                            if let Some(ct) = lowered_obj_abstracts.get(&dp) {
                                collect_obj_schema_refs(ct, &mut sub_refs);
                            } else if let Some(pt) = lowered_obj_terms.get(&dp) {
                                collect_obj_schema_refs(&pt.contract, &mut sub_refs);
                                if acyclic_aliases.contains(&dp) || impl_reached.contains(&dp) {
                                    for l in &pt.layers {
                                        collect_obj_schema_refs(&l.term, &mut sub_refs);
                                    }
                                }
                            }
                            for sr in sub_refs {
                                if deferred_remaining.contains_key(&sr) {
                                    force_work.push(sr);
                                }
                            }
                        }
                    }
                }

                let mut scc_changed_ast = false;
                for p in scc {
                    let is_data = lowered_obj_data.contains_key(p);
                    if is_data {
                        let info = &lowered_obj_data[p];
                        let should_synth = if round == 0 {
                            !done_data.contains_key(p)
                        } else {
                            dirty.contains(p) && raw_data_needs_synthesis(info, lowered_obj_data)
                        };
                        if !should_synth {
                            continue;
                        }
                        stage2_ops += 1;
                        if stage2_ops > max_stage2_ops {
                            return Err(ObjError::KernelCheckFailed {
                                slot: p.clone(),
                                err: KernelError::ReductionFuelExhausted,
                            });
                        }
                        let alias_impls = schema_used_aliases.get(p);
                        let mut eff_impl_deps_owned;
                        let eff_impl_deps: &BTreeSet<SlotPath> = match alias_impls {
                            Some(al) if !al.is_empty() => {
                                eff_impl_deps_owned = info.impl_deps.clone();
                                eff_impl_deps_owned.extend(al.iter().cloned());
                                &eff_impl_deps_owned
                            }
                            _ => &info.impl_deps,
                        };
                        let (k_params, k_indices, k_ctors) = {
                            let mut overlay_guard;
                            let env_ref: &mut Env = if eff_impl_deps.is_empty() {
                                &mut base_env
                            } else {
                                overlay_guard = crate::cache::EnvOverlayGuard::new(&mut base_env);
                                insert_pending_impl_paths(
                                    &mut overlay_guard,
                                    eff_impl_deps,
                                    &lowered_obj_terms,
                                    &done_terms,
                                    &done_abstracts,
                                    &mut synth_decl_cache,
                                );
                                overlay_guard.env_mut()
                            };
                            let mut locals = Vec::new();
                            let mut k_params = Vec::with_capacity(info.params.len());
                            let mut k_indices = Vec::with_capacity(info.indices.len());
                            let mut k_ctors = Vec::with_capacity(info.ctors.len());
                            let mut synth = SynthCtx {
                                env: env_ref,
                                data: &done_data,
                                structs: &done_structs,
                                impl_deps: &info.impl_deps,
                                slot: p,
                                next_meta: 0,
                                subst_budget: MAX_SYNTH_SUBST_NODES,
                                strict_record_sort: false,
                            };
                            for (u, pty) in &info.params {
                                let sp = synth.synth_term(&mut locals, pty, None)?;
                                locals.push((*u, sp.clone()));
                                k_params.push((*u, sp));
                            }
                            let p_len = locals.len();
                            for (u, ity) in &info.indices {
                                let si = synth.synth_term(&mut locals, ity, None)?;
                                locals.push((*u, si.clone()));
                                k_indices.push((*u, si));
                            }
                            locals.truncate(p_len);
                            for (cname, cfields, ret_indices) in &info.ctors {
                                let mut kf = Vec::with_capacity(cfields.len());
                                for (u, fty) in cfields {
                                    let sf = synth.synth_term(&mut locals, fty, None)?;
                                    locals.push((*u, sf.clone()));
                                    kf.push((*u, sf));
                                }
                                let k = kf.len();
                                let mut kr = Vec::with_capacity(ret_indices.len());
                                for (j, ridx) in ret_indices.iter().enumerate() {
                                    let exp_ity = k_indices.get(j).and_then(|(_, ity)| {
                                        let sh = ity.shift(k as isize, j);
                                        synth.subst_params_bounded(&sh, &kr[..j]).ok()
                                    });
                                    kr.push(synth.synth_term(
                                        &mut locals,
                                        ridx,
                                        exp_ity.as_ref(),
                                    )?);
                                }
                                locals.truncate(p_len);
                                k_ctors.push(CtorDecl {
                                    name: cname.clone(),
                                    fields: kf,
                                    ret_indices: kr,
                                });
                            }
                            (k_params, k_indices, k_ctors)
                        };
                        if !eff_impl_deps.is_empty() {
                            for (_, pty) in k_params.iter().chain(k_indices.iter()) {
                                register_used_synthetic_records(&mut base_env, pty);
                                crate::abelian::insert_used_proof_builtins(&mut base_env, pty);
                            }
                            for c in &k_ctors {
                                for (_, fty) in &c.fields {
                                    register_used_synthetic_records(&mut base_env, fty);
                                    crate::abelian::insert_used_proof_builtins(&mut base_env, fty);
                                }
                                for r in &c.ret_indices {
                                    register_used_synthetic_records(&mut base_env, r);
                                    crate::abelian::insert_used_proof_builtins(&mut base_env, r);
                                }
                            }
                        }
                        data_params_ready.insert(p.clone(), (k_params.clone(), k_indices.clone()));
                        done_data.insert(
                            p.clone(),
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
                        scc_changed_ast = true;
                    } else if let Some(info) = lowered_obj_structs.get(p) {
                        let should_synth = if round == 0 {
                            !done_structs.contains_key(p)
                        } else {
                            dirty.contains(p) && raw_struct_needs_synthesis(info, lowered_obj_data)
                        };
                        if !should_synth {
                            continue;
                        }
                        stage2_ops += 1;
                        if stage2_ops > max_stage2_ops {
                            return Err(ObjError::KernelCheckFailed {
                                slot: p.clone(),
                                err: KernelError::ReductionFuelExhausted,
                            });
                        }
                        let alias_impls = schema_used_aliases.get(p);
                        let mut eff_impl_deps_owned;
                        let eff_impl_deps: &BTreeSet<SlotPath> = match alias_impls {
                            Some(al) if !al.is_empty() => {
                                eff_impl_deps_owned = info.impl_deps.clone();
                                eff_impl_deps_owned.extend(al.iter().cloned());
                                &eff_impl_deps_owned
                            }
                            _ => &info.impl_deps,
                        };
                        let k_fields = {
                            let mut overlay_guard;
                            let env_ref: &mut Env = if eff_impl_deps.is_empty() {
                                &mut base_env
                            } else {
                                overlay_guard = crate::cache::EnvOverlayGuard::new(&mut base_env);
                                insert_pending_impl_paths(
                                    &mut overlay_guard,
                                    eff_impl_deps,
                                    &lowered_obj_terms,
                                    &done_terms,
                                    &done_abstracts,
                                    &mut synth_decl_cache,
                                );
                                overlay_guard.env_mut()
                            };
                            let mut locals = Vec::new();
                            let mut k_fields = Vec::with_capacity(info.fields.len());
                            let mut synth = SynthCtx {
                                env: env_ref,
                                data: &done_data,
                                structs: &done_structs,
                                impl_deps: &info.impl_deps,
                                slot: p,
                                next_meta: 0,
                                subst_budget: MAX_SYNTH_SUBST_NODES,
                                strict_record_sort: false,
                            };
                            for (fname, fty) in &info.fields {
                                k_fields.push((
                                    fname.clone(),
                                    synth.synth_term(&mut locals, fty, None)?,
                                ));
                            }
                            k_fields
                        };
                        if !eff_impl_deps.is_empty() {
                            for (_, fty) in &k_fields {
                                register_used_synthetic_records(&mut base_env, fty);
                                crate::abelian::insert_used_proof_builtins(&mut base_env, fty);
                            }
                        }
                        done_structs.insert(
                            p.clone(),
                            ResolvedStructInfo {
                                fields: k_fields,
                                is_opaque: info.is_opaque,
                                mode: info.mode,
                                impl_deps: info.impl_deps.clone(),
                            },
                        );
                        scc_changed_ast = true;
                    }
                }

                // Re-register this SCC's inductive group in `base_env` whenever any member
                // synthesized, was held as a Round-0 0-ctor placeholder (`R20-HC-04`), or was
                // marked dirty (e.g., upstream `(level, mode)` upgraded!).
                let scc_dirty = round > 0 && scc.iter().any(|p| dirty.contains(p));
                let scc_needs_register =
                    round == 0 && scc.iter().any(|p| unregistered_schemas.contains(p));
                if !scc_changed_ast && !scc_dirty && scc_needs_register && scc_depends_on_stale {
                    // Upstream stale schema has not been flushed yet; propagate staleness without
                    // triggering an extra rebuild until a synthesizing SCC or end-of-round flushes.
                    stale_schemas.extend(scc.iter().cloned());
                    continue;
                }
                if scc_changed_ast || scc_dirty || scc_needs_register {
                    if (scc_dirty || scc_needs_register) && !scc_changed_ast {
                        stage2_ops = stage2_ops.saturating_add(scc.len());
                        if stage2_ops > max_stage2_ops {
                            return Err(ObjError::KernelCheckFailed {
                                slot: scc[0].clone(),
                                err: KernelError::ReductionFuelExhausted,
                            });
                        }
                    }
                    let mut group: Vec<IndGroupItem> = Vec::new();
                    for p in scc {
                        if let Some(d) = done_data.get(p) {
                            group.push(
                                InductiveSpec::new(
                                    p.env_symbol(),
                                    d.params.clone(),
                                    d.ctors.clone(),
                                    d.mode,
                                )
                                .with_indices(d.indices.clone())
                                .with_prop(d.is_prop),
                            );
                        } else if let Some(s) = done_structs.get(p)
                            && s.is_nominal()
                        {
                            let ctor_fields: Vec<(Usage, Term)> = s
                                .fields
                                .iter()
                                .map(|(_, fty)| {
                                    let u = if type_resource_mode(&base_env, fty).is_substructural()
                                    {
                                        Usage::One
                                    } else {
                                        Usage::Many
                                    };
                                    (u, fty.clone())
                                })
                                .collect();
                            group.push(InductiveSpec::new(
                                p.env_symbol(),
                                Vec::new(),
                                vec![CtorDecl::new("Mk", ctor_fields)],
                                s.mode,
                            ));
                        }
                    }
                    if !group.is_empty() && base_env.replace_inductive_group(group).is_err() {
                        // A downstream inductive or declaration in `base_env` references a member
                        // of `group` (`R17-S1-01`, `R18-HB-01`); record as stale and flush ONE
                        // rebuild before any downstream synthesizing SCC or at end-of-round (`R19-S2-01`)!
                        need_env_rebuild = true;
                        stale_schemas.extend(scc.iter().cloned());
                        continue;
                    }
                    // Mark `scc` registered and unblock any deferred Stage-2 decls (`a_i : S_i`)
                    // whose schema dependencies are now all registered in `base_env` (`R20-HC-04`).
                    for p in scc {
                        if unregistered_schemas.remove(p)
                            && let Some(waiters) = schema_to_deferred_decls.get(p)
                        {
                            for dp in waiters {
                                if let Some(rem) = deferred_remaining.get_mut(dp) {
                                    *rem = rem.saturating_sub(1);
                                    if *rem == 0 {
                                        deferred_remaining.remove(dp);
                                        if active_stage2_decls.insert(dp.clone()) {
                                            insert_stage2_decl(
                                                &mut base_env,
                                                dp,
                                                &lowered_obj_terms,
                                                &done_terms,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for p in scc {
                        let sym = p.env_symbol();
                        if let Some(ind) = base_env.get_inductive(&sym) {
                            let new_m = (ind.level, ind.mode, ind.ctors.len());
                            let old_m = registered_meta.get(&sym).copied();
                            if old_m != Some(new_m) {
                                registered_meta.insert(sym, new_m);
                                round_upgraded_schemas.insert(p.clone());
                                if let Some(deps) = rev_schema_deps.get(p) {
                                    for dep in deps {
                                        let dep_si = scc_idx_of[dep];
                                        // If `dep` is in a later SCC that will still be
                                        // synthesized or registered in this round, it already sees
                                        // the updated `base_env`; otherwise queue for next round.
                                        let will_run_later_this_round = dep_si > cur_si
                                            && if round == 0 {
                                                (!done_data.contains_key(dep)
                                                    && !done_structs.contains_key(dep))
                                                    || unregistered_schemas.contains(dep)
                                            } else {
                                                dirty.contains(dep)
                                            };
                                        if !will_run_later_this_round {
                                            next_dirty.insert(dep.clone());
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if scc_depends_on_stale {
                    // Propagate staleness transitively across skipped non-synthesizing SCCs
                    // in topological order (`R19-S2-01`).
                    stale_schemas.extend(scc.iter().cloned());
                }
            }

            if need_env_rebuild {
                stage2_ops = stage2_ops.saturating_add(schema_nodes.len().max(1));
                if stage2_ops > max_stage2_ops {
                    return Err(ObjError::KernelCheckFailed {
                        slot: schema_nodes[0].clone(),
                        err: KernelError::ReductionFuelExhausted,
                    });
                }
                unregistered_schemas.clear();
                deferred_remaining.clear();
                active_stage2_decls = stage2_needed_decls.clone();
                base_env = build_synth_env(
                    &lowered_obj_terms,
                    &done_terms,
                    &done_abstracts,
                    lowered_obj_data,
                    lowered_obj_structs,
                    &done_data,
                    &done_structs,
                    &data_params_ready,
                    &acyclic_aliases,
                    &elaborate_partial_layers,
                    Some(&stage2_needed_decls),
                    None,
                );
                seed_stage2_proof_builtins(&mut base_env);
                // Sync `registered_meta` across ALL schemas in the rebuilt `base_env` (`R18-HC-01`, `R19-S2-01`):
                // non-synthesizing schemas are already re-registered at their converged `(level, mode, ctors)`,
                // so only queue downstream dependents that actually need re-synthesis!
                for sp in &schema_nodes {
                    let sym = sp.env_symbol();
                    if let Some(ind) = base_env.get_inductive(&sym) {
                        let new_m = (ind.level, ind.mode, ind.ctors.len());
                        let old_m = registered_meta.get(&sym).copied();
                        if old_m != Some(new_m) {
                            registered_meta.insert(sym, new_m);
                            round_upgraded_schemas.insert(sp.clone());
                            if let Some(deps) = rev_schema_deps.get(sp) {
                                for dep in deps {
                                    let dep_needs_synth =
                                        lowered_obj_data.get(dep).is_some_and(|i| {
                                            raw_data_needs_synthesis(i, lowered_obj_data)
                                        }) || lowered_obj_structs.get(dep).is_some_and(|i| {
                                            raw_struct_needs_synthesis(i, lowered_obj_data)
                                        });
                                    if dep_needs_synth {
                                        next_dirty.insert(dep.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // If an inductive's `(level, mode, ctors)` upgraded, invalidate affected early-synthesized
            // aliases, rebuild `base_env` so stale transparent aliases are purged BEFORE the next
            // round, and re-run lightweight trial synthesis on them against the upgraded `base_env`
            // so dependent schemas see converged levels/modes (`R17-S2-06`, `R19-S2-03`, `R20-HB-04`)!
            if !round_upgraded_schemas.is_empty() && !early_alias_paths.is_empty() {
                let mut invalidated_aliases: Vec<SlotPath> = Vec::new();
                for ap in &early_alias_paths {
                    let depends_on_upgraded = alias_schema_deps
                        .get(ap)
                        .is_some_and(|ds| ds.iter().any(|d| round_upgraded_schemas.contains(d)));
                    if !depends_on_upgraded {
                        continue;
                    }
                    let pt = &lowered_obj_terms[ap];
                    let dt = done_terms.get_mut(ap).unwrap();
                    let mut cleared_any = false;
                    for (i, l) in pt.layers.iter().enumerate() {
                        if needs_synthesis(&l.term, lowered_obj_data) {
                            dt.layer_terms[i] = None;
                            cleared_any = true;
                        }
                    }
                    if cleared_any {
                        synth_decl_cache.invalidate(ap);
                        invalidated_aliases.push(ap.clone());
                        if let Some(users) = alias_to_schema_users.get(ap) {
                            for u in users {
                                next_dirty.insert(u.clone());
                            }
                        }
                    }
                }
                if !invalidated_aliases.is_empty() {
                    stage2_ops = stage2_ops.saturating_add(schema_nodes.len().max(1));
                    if stage2_ops > max_stage2_ops {
                        return Err(ObjError::KernelCheckFailed {
                            slot: invalidated_aliases[0].clone(),
                            err: KernelError::ReductionFuelExhausted,
                        });
                    }
                    let invalidated_set: BTreeSet<SlotPath> =
                        invalidated_aliases.iter().cloned().collect();
                    early_alias_paths.retain(|ap| !invalidated_set.contains(ap));
                    unregistered_schemas.clear();
                    deferred_remaining.clear();
                    active_stage2_decls = stage2_needed_decls.clone();
                    base_env = build_synth_env(
                        &lowered_obj_terms,
                        &done_terms,
                        &done_abstracts,
                        lowered_obj_data,
                        lowered_obj_structs,
                        &done_data,
                        &done_structs,
                        &data_params_ready,
                        &acyclic_aliases,
                        &elaborate_partial_layers,
                        Some(&stage2_needed_decls),
                        None,
                    );
                    seed_stage2_proof_builtins(&mut base_env);
                    for path in &ordered_paths {
                        if invalidated_set.contains(path)
                            && try_synth_early_alias(
                                path,
                                &mut base_env,
                                &mut lowered_obj_terms,
                                &mut done_terms,
                                &done_abstracts,
                                &done_data,
                                &done_structs,
                                &mut synth_decl_cache,
                            )?
                        {
                            early_alias_paths.push(path.clone());
                        }
                    }
                }
            }

            if next_dirty.is_empty() {
                break;
            }
            dirty = next_dirty;
        }

        // Canonical single rebuild of `base_env` after Stage 2 convergence (full decls).
        base_env = build_synth_env(
            &lowered_obj_terms,
            &done_terms,
            &done_abstracts,
            lowered_obj_data,
            lowered_obj_structs,
            &done_data,
            &done_structs,
            &data_params_ready,
            &acyclic_aliases,
            &elaborate_partial_layers,
            None,
            None,
        );
    }

    // Unified Pass 1 (`R15-S2-06`): synthesize `Abstract` contracts, `Term` layer contracts, and
    // ready acyclic `:alias` bodies in ONE Kahn topological dependency order so cross-category
    // dependencies (e.g. `Abstract -> TermContract`, `TermContract -> later TermContract/Alias`,
    // `Abstract -> Alias`) always find their targets in `base_env` regardless of alphabetical order!
    #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum Pass1Item {
        Abstract(SlotPath),
        TermContract(SlotPath),
        AliasBody(SlotPath),
    }

    let pass1_order: Vec<Pass1Item> = {
        // Include ALL `Abstract` and `TermContract` nodes (even already-synthesized ones, which
        // are O(1) no-ops when visited) so transitive edges through already-synthesized contracts
        // (e.g. `AliasBody(z_alias) -> TermContract(z_rec) -> Abstract(a_abs)`) are preserved!
        let mut indeg: BTreeMap<Pass1Item, usize> = BTreeMap::new();
        for p in lowered_obj_abstracts.keys() {
            indeg.insert(Pass1Item::Abstract(p.clone()), 0);
        }
        for p in &paths {
            indeg.insert(Pass1Item::TermContract(p.clone()), 0);
        }
        for p in &acyclic_aliases {
            if done_terms[p].layer_terms.iter().any(Option::is_none) {
                indeg.insert(Pass1Item::AliasBody(p.clone()), 0);
            }
        }
        let mut rdeps: BTreeMap<Pass1Item, Vec<Pass1Item>> = BTreeMap::new();
        let all_items: Vec<Pass1Item> = indeg.keys().cloned().collect();
        for item in &all_items {
            let mut dep_items: BTreeSet<Pass1Item> = BTreeSet::new();
            let mut refs: BTreeSet<SlotPath> = BTreeSet::new();
            let self_path = match item {
                Pass1Item::Abstract(p) => {
                    collect_obj_final_slots(&lowered_obj_abstracts[p], &mut refs);
                    if let Some(ideps) = abstract_impl_deps.get(p) {
                        refs.extend(ideps.iter().cloned());
                    }
                    p
                }
                Pass1Item::TermContract(p) => {
                    for l in &lowered_obj_terms[p].layers {
                        collect_obj_final_slots(&l.contract, &mut refs);
                        for d in &l.deps {
                            if let ReadDep::Impl { path: dp, .. } = d {
                                refs.insert(dp.clone());
                            }
                        }
                    }
                    p
                }
                Pass1Item::AliasBody(p) => {
                    let tc = Pass1Item::TermContract(p.clone());
                    if indeg.contains_key(&tc) {
                        dep_items.insert(tc);
                    }
                    for l in &lowered_obj_terms[p].layers {
                        collect_obj_final_slots(&l.term, &mut refs);
                        for d in &l.deps {
                            if let ReadDep::Impl { path: dp, .. } = d {
                                refs.insert(dp.clone());
                            }
                        }
                    }
                    p
                }
            };
            for dp in refs {
                if &dp == self_path {
                    continue;
                }
                let a = Pass1Item::Abstract(dp.clone());
                if indeg.contains_key(&a) {
                    dep_items.insert(a);
                }
                let tc = Pass1Item::TermContract(dp.clone());
                if indeg.contains_key(&tc) {
                    dep_items.insert(tc);
                }
                if acyclic_aliases.contains(&dp) {
                    let ab = Pass1Item::AliasBody(dp);
                    if indeg.contains_key(&ab) {
                        dep_items.insert(ab);
                    }
                }
            }
            for dep in dep_items {
                *indeg.get_mut(item).unwrap() += 1;
                rdeps.entry(dep).or_default().push(item.clone());
            }
        }
        let mut ready: BTreeSet<Pass1Item> = indeg
            .iter()
            .filter(|&(_, &deg)| deg == 0)
            .map(|(it, _)| it.clone())
            .collect();
        let mut out = Vec::with_capacity(all_items.len());
        let mut emitted = BTreeSet::new();
        while let Some(next) = ready.pop_first() {
            emitted.insert(next.clone());
            out.push(next.clone());
            if let Some(ds) = rdeps.get(&next) {
                for dep in ds {
                    if let Some(deg) = indeg.get_mut(dep) {
                        *deg -= 1;
                        if *deg == 0 {
                            ready.insert(dep.clone());
                        }
                    }
                }
            }
        }
        // Emit any remaining cyclic items (Abstract & TermContract before AliasBody).
        for it in &all_items {
            if !emitted.contains(it) && !matches!(it, Pass1Item::AliasBody(_)) {
                emitted.insert(it.clone());
                out.push(it.clone());
            }
        }
        for it in &all_items {
            if !emitted.contains(it) {
                out.push(it.clone());
            }
        }
        out
    };

    let empty_impls = BTreeSet::new();
    for item in pass1_order {
        match item {
            Pass1Item::Abstract(ap) => {
                if done_abstracts[&ap].is_some() {
                    continue;
                }
                let raw_ct = &lowered_obj_abstracts[&ap];
                let ideps = abstract_impl_deps.get(&ap).unwrap_or(&empty_impls);
                let mut ref_slots = BTreeSet::new();
                collect_obj_final_slots(raw_ct, &mut ref_slots);
                let mut eff_ideps_owned;
                let eff_ideps: &BTreeSet<SlotPath> =
                    if ref_slots.iter().any(|r| acyclic_aliases.contains(r)) {
                        eff_ideps_owned = ideps.clone();
                        for r in ref_slots {
                            if acyclic_aliases.contains(&r) {
                                eff_ideps_owned.insert(r);
                            }
                        }
                        &eff_ideps_owned
                    } else {
                        ideps
                    };
                let resolved_ct = {
                    let mut overlay_guard;
                    let env_ref: &mut Env = if eff_ideps.is_empty() {
                        crate::abelian::insert_used_obj_proof_builtins(&mut base_env, raw_ct);
                        &mut base_env
                    } else {
                        overlay_guard = crate::cache::EnvOverlayGuard::new(&mut base_env);
                        insert_pending_impl_paths(
                            &mut overlay_guard,
                            eff_ideps,
                            &lowered_obj_terms,
                            &done_terms,
                            &done_abstracts,
                            &mut synth_decl_cache,
                        );
                        crate::abelian::insert_used_obj_proof_builtins(
                            overlay_guard.env_mut(),
                            raw_ct,
                        );
                        overlay_guard.env_mut()
                    };
                    let mut locals = Vec::new();
                    let mut synth = SynthCtx {
                        env: env_ref,
                        data: &done_data,
                        structs: &done_structs,
                        impl_deps: ideps,
                        slot: &ap,
                        next_meta: 0,
                        subst_budget: MAX_SYNTH_SUBST_NODES,
                        strict_record_sort: false,
                    };
                    synth.synth_term(&mut locals, raw_ct, None)?
                };
                if !eff_ideps.is_empty() {
                    register_used_synthetic_records(&mut base_env, &resolved_ct);
                }
                crate::abelian::insert_used_proof_builtins(&mut base_env, &resolved_ct);
                base_env.insert_opaque(GlobalKey::slot(ap.env_symbol()), resolved_ct.clone());
                synth_decl_cache.invalidate(&ap);
                done_abstracts.insert(ap, Some(resolved_ct));
            }
            Pass1Item::TermContract(path) => {
                let layer_count = lowered_obj_terms[&path].layers.len();
                let mut updated_final_ct: Option<Term> = None;
                for idx in 0..layer_count {
                    if done_terms[&path].layer_contracts[idx].is_some() {
                        continue;
                    }
                    let (raw_contract, impl_deps) = {
                        let l = &lowered_obj_terms[&path].layers[idx];
                        let ideps: BTreeSet<SlotPath> = l
                            .deps
                            .iter()
                            .filter_map(|d| match d {
                                ReadDep::Impl { path, .. } => Some(path.clone()),
                                _ => None,
                            })
                            .collect();
                        (l.contract.clone(), ideps)
                    };
                    let resolved_ct = {
                        let mut overlay_guard;
                        let env_ref: &mut Env = if impl_deps.is_empty() {
                            crate::abelian::insert_used_obj_proof_builtins(
                                &mut base_env,
                                &raw_contract,
                            );
                            &mut base_env
                        } else {
                            overlay_guard = crate::cache::EnvOverlayGuard::new(&mut base_env);
                            insert_pending_impl_paths(
                                &mut overlay_guard,
                                &impl_deps,
                                &lowered_obj_terms,
                                &done_terms,
                                &done_abstracts,
                                &mut synth_decl_cache,
                            );
                            crate::abelian::insert_used_obj_proof_builtins(
                                overlay_guard.env_mut(),
                                &raw_contract,
                            );
                            overlay_guard.env_mut()
                        };
                        let mut locals = Vec::new();
                        let mut synth = SynthCtx {
                            env: env_ref,
                            data: &done_data,
                            structs: &done_structs,
                            impl_deps: &impl_deps,
                            slot: &path,
                            next_meta: 0,
                            subst_budget: MAX_SYNTH_SUBST_NODES,
                            strict_record_sort: false,
                        };
                        synth.synth_term(&mut locals, &raw_contract, None)?
                    };
                    if !impl_deps.is_empty() {
                        register_used_synthetic_records(&mut base_env, &resolved_ct);
                    }
                    crate::abelian::insert_used_proof_builtins(&mut base_env, &resolved_ct);
                    let mut extra_globals = BTreeSet::new();
                    collect_term_globals(&resolved_ct, &mut extra_globals);
                    let pt = lowered_obj_terms.get_mut(&path).unwrap();
                    let layer = &mut pt.layers[idx];
                    for g in extra_globals {
                        let sp = SlotPath::from_dotted(&g);
                        if slot_names.contains(&sp) {
                            let dep = if type_aliases.contains(&sp) {
                                ReadDep::Impl { depth: 0, path: sp }
                            } else {
                                ReadDep::Interface { depth: 0, path: sp }
                            };
                            if !layer.deps.contains(&dep) {
                                layer.deps.push(dep);
                            }
                        }
                    }
                    layer.deps.sort();
                    layer.deps.dedup();
                    let dt = done_terms.get_mut(&path).unwrap();
                    dt.layer_contracts[idx] = Some(resolved_ct.clone());
                    if idx + 1 == layer_count {
                        dt.contract = Some(resolved_ct.clone());
                        updated_final_ct = Some(resolved_ct);
                    }
                }
                if let Some(ct) = updated_final_ct {
                    synth_decl_cache.invalidate(&path);
                    crate::abelian::insert_used_proof_builtins(&mut base_env, &ct);
                    if acyclic_aliases.contains(&path)
                        && let Some(body) = elaborate_partial_layers(
                            &path,
                            &lowered_obj_terms[&path],
                            &done_terms[&path],
                            layer_count,
                        )
                    {
                        crate::abelian::insert_used_proof_builtins(&mut base_env, &body);
                        base_env.insert_transparent(GlobalKey::slot(path.env_symbol()), ct, body);
                    } else {
                        base_env.insert_opaque(GlobalKey::slot(path.env_symbol()), ct);
                    }
                }
            }
            Pass1Item::AliasBody(path) => {
                // Best-effort synthesis of ready acyclic `:alias` bodies via the shared
                // `try_synth_early_alias` helper (`R20-HB-04`) so downstream `Abstract` and `Term`
                // contracts can unfold ready aliases while deferring aliases whose non-alias
                // `ReadDep::Impl` callees are not yet synthesized cleanly to Pass 2!
                let _ = try_synth_early_alias(
                    &path,
                    &mut base_env,
                    &mut lowered_obj_terms,
                    &mut done_terms,
                    &done_abstracts,
                    &done_data,
                    &done_structs,
                    &mut synth_decl_cache,
                )?;
            }
        }
    }

    // Pass 2: Synthesize topologically sorted acyclic `:alias` bodies first (alphabetical tie-breaking, `R4-S2-06`),
    // refreshing `base_env`, then synthesize remaining slots with transparent `ReadDep::Impl` / `ReadDep::PriorImpl`!
    for path in ordered_paths {
        let layer_count = lowered_obj_terms[&path].layers.len();
        let mut updated_alias = false;
        let mut prior_elab_nodes = 0usize;
        let mut layer_prefix_nodes: Vec<usize> = vec![0usize];
        let mut cum_prior_impls: BTreeSet<SlotPath> = BTreeSet::new();
        let mut cum_seeded_up_to: usize = 0;
        for idx in 0..layer_count {
            if done_terms[&path].layer_terms[idx].is_some() {
                if let Some(ref t) = done_terms[&path].layer_terms[idx] {
                    let prev_sum = *layer_prefix_nodes.last().unwrap_or(&0);
                    let lc = crate::resolve::count_term_nodes_capped(
                        t,
                        crate::resolve::MAX_PRIOR_ELAB_NODES,
                    )
                    .saturating_add(lowered_obj_terms[&path].layers[idx].deps.len());
                    layer_prefix_nodes.push(prev_sum.saturating_add(lc));
                }
                continue;
            }
            let (uses_prior, prev_contract, prev_body, resolved_contract, raw_term, impl_deps) = {
                let pt = &lowered_obj_terms[&path];
                let dt = &done_terms[&path];
                let l = &pt.layers[idx];
                let pc = (l.uses_prior && idx > 0)
                    .then(|| dt.layer_contracts[idx - 1].clone())
                    .flatten();
                let need_prior_impl = l.uses_prior
                    && idx > 0
                    && l.deps
                        .iter()
                        .any(|d| matches!(d, ReadDep::PriorImpl { path: dp, .. } if dp == &path));
                if need_prior_impl {
                    let cost = layer_prefix_nodes
                        .get(idx)
                        .copied()
                        .unwrap_or(crate::resolve::MAX_PRIOR_ELAB_NODES);
                    prior_elab_nodes = prior_elab_nodes.saturating_add(cost);
                    if prior_elab_nodes > crate::resolve::MAX_PRIOR_ELAB_NODES {
                        return Err(ObjError::ResourceLimitExceeded(format!(
                            "cumulative PriorImpl synthesis elaboration exceeded limit ({}) at '{}'",
                            crate::resolve::MAX_PRIOR_ELAB_NODES,
                            path
                        )));
                    }
                }
                let pb = need_prior_impl
                    .then(|| elaborate_partial_layers(&path, pt, dt, idx))
                    .flatten();
                let mut ideps: BTreeSet<SlotPath> = l
                    .deps
                    .iter()
                    .filter_map(|d| match d {
                        ReadDep::Impl { path, .. } => Some(path.clone()),
                        _ => None,
                    })
                    .collect();
                // `R5-S2-L3b` & `R3H-HC-03`: incrementally expose lower layers' `ReadDep::Impl`
                // when unfolding transparent `PriorImpl` (`O(L * K)` instead of `O(L^2 * K)`).
                if pb.is_some() {
                    while cum_seeded_up_to < idx {
                        for d in &pt.layers[cum_seeded_up_to].deps {
                            if let ReadDep::Impl { path: dp, .. } = d {
                                cum_prior_impls.insert(dp.clone());
                            }
                        }
                        cum_seeded_up_to += 1;
                    }
                    ideps.extend(cum_prior_impls.iter().cloned());
                }
                (
                    l.uses_prior,
                    pc,
                    pb,
                    dt.layer_contracts[idx]
                        .clone()
                        .expect("Pass 1b finalized contract"),
                    l.term.clone(),
                    ideps,
                )
            };
            let need_prior_clone = uses_prior && prev_contract.is_some();
            let resolved_term = {
                let mut overlay_guard;
                let env_ref: &mut Env = if impl_deps.is_empty() && !need_prior_clone {
                    crate::abelian::insert_used_obj_proof_builtins(&mut base_env, &raw_term);
                    crate::abelian::insert_used_proof_builtins(&mut base_env, &resolved_contract);
                    register_used_synthetic_records(&mut base_env, &resolved_contract);
                    &mut base_env
                } else {
                    overlay_guard = crate::cache::EnvOverlayGuard::new(&mut base_env);
                    insert_pending_impl_paths(
                        &mut overlay_guard,
                        &impl_deps,
                        &lowered_obj_terms,
                        &done_terms,
                        &done_abstracts,
                        &mut synth_decl_cache,
                    );
                    if uses_prior && let Some(pc) = prev_contract {
                        register_used_synthetic_records(overlay_guard.env_mut(), &pc);
                        crate::abelian::insert_used_proof_builtins(overlay_guard.env_mut(), &pc);
                        if let Some(pb) = prev_body {
                            register_used_synthetic_records(overlay_guard.env_mut(), &pb);
                            crate::abelian::insert_used_proof_builtins(
                                overlay_guard.env_mut(),
                                &pb,
                            );
                            overlay_guard.insert_transparent(
                                GlobalKey::Prior(path.env_symbol()),
                                pc,
                                pb,
                            );
                        } else {
                            overlay_guard.insert_opaque(GlobalKey::Prior(path.env_symbol()), pc);
                        }
                    }
                    crate::abelian::insert_used_obj_proof_builtins(
                        overlay_guard.env_mut(),
                        &raw_term,
                    );
                    crate::abelian::insert_used_proof_builtins(
                        overlay_guard.env_mut(),
                        &resolved_contract,
                    );
                    register_used_synthetic_records(overlay_guard.env_mut(), &resolved_contract);
                    overlay_guard.env_mut()
                };
                let mut locals = Vec::new();
                let mut synth = SynthCtx {
                    env: env_ref,
                    data: &done_data,
                    structs: &done_structs,
                    impl_deps: &impl_deps,
                    slot: &path,
                    next_meta: 0,
                    subst_budget: MAX_SYNTH_SUBST_NODES,
                    strict_record_sort: false,
                };
                synth.synth_term(&mut locals, &raw_term, Some(&resolved_contract))?
            };
            register_used_synthetic_records(&mut base_env, &resolved_term);
            crate::abelian::insert_used_proof_builtins(&mut base_env, &resolved_term);

            // Ensure any globals introduced by synthesized implicit arguments are recorded in `deps`.
            let mut extra_globals = BTreeSet::new();
            collect_term_globals(&resolved_term, &mut extra_globals);
            let pt = lowered_obj_terms.get_mut(&path).unwrap();
            let layer = &mut pt.layers[idx];
            updated_alias = true;
            for g in extra_globals {
                let sp = SlotPath::from_dotted(&g);
                if slot_names.contains(&sp) {
                    let dep = if type_aliases.contains(&sp) {
                        ReadDep::Impl { depth: 0, path: sp }
                    } else {
                        ReadDep::Interface { depth: 0, path: sp }
                    };
                    if !layer.deps.contains(&dep) {
                        layer.deps.push(dep);
                    }
                }
            }
            layer.deps.sort();
            layer.deps.dedup();
            let prev_sum = *layer_prefix_nodes.last().unwrap_or(&0);
            let lc = crate::resolve::count_term_nodes_capped(
                &resolved_term,
                crate::resolve::MAX_PRIOR_ELAB_NODES,
            )
            .saturating_add(layer.deps.len());
            layer_prefix_nodes.push(prev_sum.saturating_add(lc));
            let dt = done_terms.get_mut(&path).unwrap();
            dt.layer_terms[idx] = Some(resolved_term);
            if idx + 1 == layer_count {
                dt.contract = Some(resolved_contract);
            }
            synth_decl_cache.invalidate(&path);
        }
        if updated_alias
            && acyclic_aliases.contains(&path)
            && let Some(ct) = done_terms[&path].contract.clone()
            && let Some(body) = elaborate_partial_layers(
                &path,
                &lowered_obj_terms[&path],
                &done_terms[&path],
                layer_count,
            )
        {
            crate::abelian::insert_used_proof_builtins(&mut base_env, &ct);
            crate::abelian::insert_used_proof_builtins(&mut base_env, &body);
            base_env.insert_transparent(GlobalKey::slot(path.env_symbol()), ct, body);
        }
    }

    let mut out_abstracts = BTreeMap::new();
    for (p, ct_opt) in done_abstracts {
        out_abstracts.insert(p, ct_opt.expect("Pass 1a finalized abstract"));
    }
    let mut out_terms = BTreeMap::new();
    for (p, pt) in lowered_obj_terms {
        let mut dt = done_terms.remove(&p).expect("slot present");
        let contract = dt
            .contract
            .or_else(|| dt.layer_contracts.last().cloned().flatten())
            .expect("Pass 1b finalized slot contract");
        let mut k_layers = Vec::with_capacity(pt.layers.len());
        for (i, l) in pt.layers.into_iter().enumerate() {
            k_layers.push(PendingLayer {
                source_spec: l.source_spec,
                contract: dt.layer_contracts[i]
                    .take()
                    .expect("Pass 1b finalized layer contract"),
                term: dt.layer_terms[i]
                    .take()
                    .expect("Pass 2 finalized layer term"),
                deps: l.deps,
                uses_prior: l.uses_prior,
            });
        }
        out_terms.insert(
            p,
            PendingTermSlot {
                contract,
                layers: k_layers,
                contract_replaced: pt.contract_replaced,
            },
        );
    }
    Ok((done_data, done_structs, out_terms, out_abstracts))
}

/// Best-effort single-term synthesis for Phase 5.2 (`build_trait_infos`) mode analysis.
pub(crate) fn synth_term_for_mode(
    env: &mut Env,
    data: &BTreeMap<SlotPath, ResolvedDataInfo>,
    structs: &BTreeMap<SlotPath, ResolvedStructInfo>,
    slot: &SlotPath,
    term: &ObjTerm,
) -> Option<Term> {
    crate::abelian::insert_used_obj_proof_builtins(env, term);
    let empty_impls = BTreeSet::new();
    let mut locals = Vec::new();
    let mut synth = SynthCtx {
        env,
        data,
        structs,
        impl_deps: &empty_impls,
        slot,
        next_meta: 0,
        subst_budget: MAX_SYNTH_SUBST_NODES,
        strict_record_sort: false,
    };
    synth.synth_term(&mut locals, term, None).ok()
}

fn needs_synthesis(term: &ObjTerm, data: &BTreeMap<SlotPath, RawDataInfo>) -> bool {
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        match cur {
            ObjTerm::Infer
            | ObjTerm::Auto { .. }
            | ObjTerm::RecordTy(_)
            | ObjTerm::RecordVal(_)
            | ObjTerm::Proj { .. } => return true,
            ObjTerm::Ctor {
                data: SchemaRef::Final { depth: 0, path },
                type_args,
                fields,
                ..
            } => {
                if type_args.is_empty()
                    && data.get(path).is_some_and(|info| !info.params.is_empty())
                {
                    return true;
                }
                for a in type_args {
                    stack.push(a);
                }
                for f in fields {
                    stack.push(f);
                }
            }
            _ => {
                let _ = cur.try_visit_children(&mut |_, c| {
                    stack.push(c);
                    Ok::<(), ()>(())
                });
            }
        }
    }
    false
}

pub(crate) fn elaborate_pending_layers(path: &SlotPath, layers: &[PendingLayer]) -> Term {
    let prior_key = GlobalKey::Prior(path.env_symbol());
    if layers.len() == 1 {
        return layers[0].term.clone();
    }
    let mut acc =
        crate::resolve::replace_global_with_var(&layers[layers.len() - 1].term, &prior_key, 0);
    for k in (1..layers.len() - 1).rev() {
        let body = crate::resolve::replace_global_with_var(&layers[k].term, &prior_key, 0);
        acc = Term::let_in(Usage::Many, layers[k].contract.clone(), body, acc);
    }
    Term::let_in(
        Usage::Many,
        layers[0].contract.clone(),
        layers[0].term.clone(),
        acc,
    )
}

/// Build a kernel `Env` for computing `type_resource_mode` of nominal struct fields without
/// atomic group-registration rollback when an indexed `DataDecl` references another `DataDecl`'s
/// constructor OR when a `DataDecl` references a nominal struct's `.Mk` (`R10-S2-10`, `R12-S2-08`).
/// One inductive schema item registered into a kernel `Env`.
pub type IndGroupItem = InductiveSpec;

/// Partition inductive declarations into strongly connected components (SCCs) in reverse
/// topological order (dependencies FIRST!) via iterative Tarjan's algorithm (`O(V + E)`,
/// `O(1)` Rust call stack). Follows transparent type aliases already in `env` so an indexed
/// inductive referencing `Tag.A` (directly or via an alias) always registers AFTER `Tag` (`R12-S2-08`).
pub fn partition_inductives_by_scc(items: &[IndGroupItem], env: &Env) -> Vec<Vec<usize>> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    let name_to_idx: BTreeMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(i, item)| (item.name.as_str(), i))
        .collect();
    let mut item_raw_refs: Vec<BTreeSet<String>> = Vec::with_capacity(n);
    let mut g_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut g_direct_inds: Vec<Vec<usize>> = Vec::new();
    let mut g_edges: Vec<Vec<usize>> = Vec::new();
    let mut bfs_queue: Vec<usize> = Vec::new();

    for item in items {
        let mut raw_refs = BTreeSet::new();
        for (_, pty) in item.params.iter().chain(item.indices.iter()) {
            collect_term_globals(pty, &mut raw_refs);
        }
        for ctor in &item.ctors {
            for (_, fty) in &ctor.fields {
                collect_term_globals(fty, &mut raw_refs);
            }
            for ridx in &ctor.ret_indices {
                collect_term_globals(ridx, &mut raw_refs);
            }
        }
        for name in &raw_refs {
            if !name_to_idx.contains_key(name.as_str())
                && !g_idx.contains_key(name)
                && env.get(&GlobalKey::Slot(name.clone())).is_some()
            {
                let id = g_idx.len();
                g_idx.insert(name.clone(), id);
                g_direct_inds.push(Vec::new());
                g_edges.push(Vec::new());
                bfs_queue.push(id);
            }
        }
        item_raw_refs.push(raw_refs);
    }

    // Discover the reachable subset of `env` globals ONCE (`O(|G| + |E_G|)`, `R18-HC-01`)
    // instead of running an unmemoized BFS per inductive (`O(M * K)`).
    let mut g_names: Vec<String> = vec![String::new(); g_idx.len()];
    for (name, &id) in &g_idx {
        g_names[id] = name.clone();
    }
    let mut q_head = 0usize;
    while q_head < bfs_queue.len() {
        let gid = bfs_queue[q_head];
        q_head += 1;
        let name = g_names[gid].clone();
        if let Some(def) = env.get(&GlobalKey::Slot(name)) {
            // Walk BOTH `def.ty` and `def.body` so an inductive depending on an opaque/non-alias
            // slot whose type mentions another inductive is ordered AFTER that inductive (`R14-S2-04`).
            let mut more = BTreeSet::new();
            collect_term_globals(&def.ty, &mut more);
            if let Some(body) = &def.body {
                collect_term_globals(body, &mut more);
            }
            for m in more {
                if let Some(&j) = name_to_idx.get(m.as_str()) {
                    g_direct_inds[gid].push(j);
                } else if let Some(&mid) = g_idx.get(&m) {
                    if mid != gid {
                        g_edges[gid].push(mid);
                    }
                } else if env.get(&GlobalKey::Slot(m.clone())).is_some() {
                    let mid = g_idx.len();
                    g_idx.insert(m.clone(), mid);
                    g_names.push(m);
                    g_direct_inds.push(Vec::new());
                    g_edges.push(Vec::new());
                    bfs_queue.push(mid);
                    g_edges[gid].push(mid);
                }
            }
        }
    }

    // Iterative Tarjan over reachable `env` globals to compute memoized inductive reachability
    // in reverse topological order (`O(|G| + |E_G|)`).
    let gn = g_names.len();
    let mut g_reach: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); gn];
    if gn > 0 {
        let mut g_next_idx = 0usize;
        let mut g_index: Vec<Option<usize>> = vec![None; gn];
        let mut g_lowlink: Vec<usize> = vec![0; gn];
        let mut g_on_stack: Vec<bool> = vec![false; gn];
        let mut g_tstack: Vec<usize> = Vec::new();
        let mut g_cstack: Vec<(usize, usize)> = Vec::new();
        for start in 0..gn {
            if g_index[start].is_some() {
                continue;
            }
            g_index[start] = Some(g_next_idx);
            g_lowlink[start] = g_next_idx;
            g_next_idx += 1;
            g_tstack.push(start);
            g_on_stack[start] = true;
            g_cstack.push((start, 0));
            while let Some((v, ei)) = g_cstack.last_mut() {
                let v = *v;
                if *ei < g_edges[v].len() {
                    let w = g_edges[v][*ei];
                    *ei += 1;
                    if g_index[w].is_none() {
                        g_index[w] = Some(g_next_idx);
                        g_lowlink[w] = g_next_idx;
                        g_next_idx += 1;
                        g_tstack.push(w);
                        g_on_stack[w] = true;
                        g_cstack.push((w, 0));
                    } else if g_on_stack[w] {
                        g_lowlink[v] = g_lowlink[v].min(g_index[w].unwrap());
                    }
                } else {
                    g_cstack.pop();
                    if let Some(&(parent, _)) = g_cstack.last() {
                        g_lowlink[parent] = g_lowlink[parent].min(g_lowlink[v]);
                    }
                    if g_lowlink[v] == g_index[v].unwrap() {
                        let mut comp = Vec::new();
                        while let Some(w) = g_tstack.pop() {
                            g_on_stack[w] = false;
                            comp.push(w);
                            if w == v {
                                break;
                            }
                        }
                        let mut union_inds = BTreeSet::new();
                        for &u in &comp {
                            union_inds.extend(g_direct_inds[u].iter().copied());
                            for &w in &g_edges[u] {
                                union_inds.extend(g_reach[w].iter().copied());
                            }
                        }
                        for &u in &comp {
                            g_reach[u] = union_inds.clone();
                        }
                    }
                }
            }
        }
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, raw_refs) in item_raw_refs.into_iter().enumerate() {
        let mut deps = BTreeSet::new();
        for name in raw_refs {
            if let Some(&j) = name_to_idx.get(name.as_str()) {
                if j != i {
                    deps.insert(j);
                }
            } else if let Some(&gid) = g_idx.get(&name) {
                for &j in &g_reach[gid] {
                    if j != i {
                        deps.insert(j);
                    }
                }
            }
        }
        adj[i] = deps.into_iter().collect();
    }

    let mut next_index: usize = 0;
    let mut index: Vec<Option<usize>> = vec![None; n];
    let mut lowlink: Vec<usize> = vec![0; n];
    let mut on_stack: Vec<bool> = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut call_stack: Vec<(usize, usize)> = Vec::new();
    let mut sccs: Vec<Vec<usize>> = Vec::new();

    for start in 0..n {
        if index[start].is_some() {
            continue;
        }
        index[start] = Some(next_index);
        lowlink[start] = next_index;
        next_index += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        call_stack.push((start, 0));

        while let Some((v, ei)) = call_stack.last_mut() {
            let v = *v;
            if *ei < adj[v].len() {
                let w = adj[v][*ei];
                *ei += 1;
                if index[w].is_none() {
                    index[w] = Some(next_index);
                    lowlink[w] = next_index;
                    next_index += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    call_stack.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(index[w].unwrap());
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[v]);
                }
                if lowlink[v] == index[v].unwrap() {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == v {
                            break;
                        }
                    }
                    comp.sort_unstable();
                    sccs.push(comp);
                }
            }
        }
    }
    sccs
}

/// Build a kernel `Env` for `type_resource_mode` on nominal `:struct` fields BEFORE registering
/// nominal structs' real constructors, registering `DataDecl`s in reverse-topological SCC order
/// so indexed inductives referencing `Tag.A` see `Tag`'s real constructors and an isolated failing
/// SCC can NEVER roll back unrelated inductives (`R12-S2-08`).
pub fn build_pre_mode_env(
    base_env: &Env,
    data_items: &[IndGroupItem],
    nominal_structs: &[(String, glam_kernel::ResourceMode)],
) -> Env {
    let mut pe = base_env.clone();
    // 1. Register nominal struct headers (0 params, 0 ctors, exact declared mode) first: cannot fail.
    if !nominal_structs.is_empty() {
        let struct_hdrs: Vec<_> = nominal_structs
            .iter()
            .map(|(n, m)| (n.clone(), Vec::new(), Vec::new(), *m))
            .collect();
        let _ = pe.register_inductive_group(struct_hdrs);
    }
    if data_items.is_empty() {
        return pe;
    }
    // 2. Register each `DataDecl` SCC in dependency-first topological order (`O(V + E)`).
    for scc in partition_inductives_by_scc(data_items, &pe) {
        let group: Vec<_> = scc.iter().map(|&i| data_items[i].clone()).collect();
        if pe.register_inductive_group(group).is_ok() {
            continue;
        }
        // Fallback when an SCC mentions a nominal struct's `.Mk` (not yet populated) or is malformed:
        // preserve every member's exact `ResourceMode` via empty-ctor registration without rolling back
        // earlier SCCs!
        let empty_group: Vec<IndGroupItem> = scc
            .iter()
            .map(|&i| {
                let it = &data_items[i];
                InductiveSpec::new(it.name.clone(), it.params.clone(), Vec::new(), it.mode)
                    .with_indices(it.indices.clone())
                    .with_prop(it.is_prop)
            })
            .collect();
        if pe.register_inductive_group(empty_group).is_err() {
            for &i in &scc {
                let it = &data_items[i];
                let stub =
                    InductiveSpec::new(it.name.clone(), it.params.clone(), Vec::new(), it.mode)
                        .with_indices(it.indices.clone())
                        .with_prop(it.is_prop);
                if pe.register_inductive_group(vec![stub]).is_err() {
                    let _ = pe.register_inductive_group(vec![
                        InductiveSpec::new(it.name.clone(), Vec::new(), Vec::new(), it.mode)
                            .with_prop(it.is_prop),
                    ]);
                }
            }
        }
    }
    pe
}

struct PartialTermSlot {
    contract: Option<Term>,
    layer_contracts: Vec<Option<Term>>,
    layer_terms: Vec<Option<Term>>,
}

type DataParamIndexTelescope = (Vec<(Usage, Term)>, Vec<(Usage, Term)>);

#[allow(clippy::too_many_arguments)]
fn build_synth_env<F>(
    lowered_obj_terms: &BTreeMap<SlotPath, PendingObjTermSlot>,
    done_terms: &BTreeMap<SlotPath, PartialTermSlot>,
    done_abstracts: &BTreeMap<SlotPath, Option<Term>>,
    raw_data: &BTreeMap<SlotPath, RawDataInfo>,
    raw_structs: &BTreeMap<SlotPath, RawStructInfo>,
    done_data: &BTreeMap<SlotPath, ResolvedDataInfo>,
    done_structs: &BTreeMap<SlotPath, ResolvedStructInfo>,
    data_params_ready: &BTreeMap<SlotPath, DataParamIndexTelescope>,
    type_aliases: &BTreeSet<SlotPath>,
    elaborate_partial_layers: &F,
    decl_filter: Option<&BTreeSet<SlotPath>>,
    skip_inductive_bodies: Option<&BTreeSet<SlotPath>>,
) -> Env
where
    F: Fn(&SlotPath, &PendingObjTermSlot, &PartialTermSlot, usize) -> Option<Term>,
{
    let mut env = builtin_synth_env();
    for (p, ct_opt) in done_abstracts {
        if decl_filter.is_some_and(|allowed| !allowed.contains(p)) {
            continue;
        }
        if let Some(ct) = ct_opt {
            register_used_synthetic_records(&mut env, ct);
            crate::abelian::insert_used_proof_builtins(&mut env, ct);
            env.insert_opaque(GlobalKey::slot(p.env_symbol()), ct.clone());
        }
    }
    for (p, pt) in lowered_obj_terms {
        if decl_filter.is_some_and(|allowed| !allowed.contains(p)) {
            continue;
        }
        let dt = &done_terms[p];
        let Some(ct) = &dt.contract else {
            continue;
        };
        register_used_synthetic_records(&mut env, ct);
        crate::abelian::insert_used_proof_builtins(&mut env, ct);
        if type_aliases.contains(p)
            && !pt.layers.is_empty()
            && let Some(body) = elaborate_partial_layers(p, pt, dt, pt.layers.len())
        {
            register_used_synthetic_records(&mut env, &body);
            crate::abelian::insert_used_proof_builtins(&mut env, &body);
            env.insert_transparent(GlobalKey::slot(p.env_symbol()), ct.clone(), body);
        } else {
            env.insert_opaque(GlobalKey::slot(p.env_symbol()), ct.clone());
        }
    }
    for info in done_data.values() {
        for (_, pty) in info.params.iter().chain(info.indices.iter()) {
            register_used_synthetic_records(&mut env, pty);
            crate::abelian::insert_used_proof_builtins(&mut env, pty);
        }
        for c in &info.ctors {
            for (_, fty) in &c.fields {
                register_used_synthetic_records(&mut env, fty);
                crate::abelian::insert_used_proof_builtins(&mut env, fty);
            }
            for r in &c.ret_indices {
                register_used_synthetic_records(&mut env, r);
                crate::abelian::insert_used_proof_builtins(&mut env, r);
            }
        }
    }
    for (params, indices) in data_params_ready.values() {
        for (_, pty) in params.iter().chain(indices.iter()) {
            register_used_synthetic_records(&mut env, pty);
            crate::abelian::insert_used_proof_builtins(&mut env, pty);
        }
    }
    for info in done_structs.values() {
        for (_, fty) in &info.fields {
            register_used_synthetic_records(&mut env, fty);
            crate::abelian::insert_used_proof_builtins(&mut env, fty);
        }
    }

    let has_nominal_struct = raw_structs.values().any(RawStructInfo::is_nominal);
    let data_items: Vec<IndGroupItem> = raw_data
        .iter()
        .map(|(p, raw)| {
            let skip = skip_inductive_bodies.is_some_and(|s| s.contains(p));
            if !skip && let Some(info) = done_data.get(p) {
                InductiveSpec::new(
                    p.env_symbol(),
                    info.params.clone(),
                    info.ctors.clone(),
                    info.mode,
                )
                .with_indices(info.indices.clone())
                .with_prop(info.is_prop)
            } else {
                let (ps, idxs) = data_params_ready.get(p).cloned().unwrap_or_default();
                InductiveSpec::new(p.env_symbol(), ps, Vec::new(), raw.mode)
                    .with_indices(idxs)
                    .with_prop(raw.is_prop)
            }
        })
        .collect();
    let pre_env = if has_nominal_struct {
        let nom_structs: Vec<_> = raw_structs
            .iter()
            .filter(|(_, info)| info.is_nominal())
            .map(|(p, info)| (p.env_symbol(), info.mode))
            .collect();
        Some(build_pre_mode_env(&env, &data_items, &nom_structs))
    } else {
        None
    };

    let mut group = data_items;
    for (p, raw) in raw_structs {
        if raw.is_nominal() {
            let skip = skip_inductive_bodies.is_some_and(|s| s.contains(p));
            if !skip && let Some(info) = done_structs.get(p) {
                let pe = pre_env.as_ref().expect("has_nominal_struct");
                let cfields: Vec<(Usage, Term)> = info
                    .fields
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
                group.push(InductiveSpec::new(
                    p.env_symbol(),
                    Vec::new(),
                    vec![CtorDecl::new("Mk", cfields)],
                    info.mode,
                ));
            } else {
                group.push(InductiveSpec::new(
                    p.env_symbol(),
                    Vec::new(),
                    Vec::new(),
                    raw.mode,
                ));
            }
        }
    }
    // Register inductives by topological SCC so an indexed/invalid SCC NEVER rolls back
    // earlier valid SCCs (e.g. `Tag` stays registered before `Indexed` or `Wrap`, `R13-S2-06`).
    let sccs = partition_inductives_by_scc(&group, &env);
    for scc in sccs {
        let scc_items: Vec<IndGroupItem> = scc.iter().map(|&i| group[i].clone()).collect();
        if env.register_inductive_group(scc_items).is_err() {
            // Preserve substructural `ResourceMode` joined across the failing SCC's declared modes
            // and already-known non-self field types so fallback stubs never downgrade a linear/unique
            // inductive or struct to `UNRESTRICTED` (`R15-S2-07`).
            let mut scc_mode = ResourceMode::UNRESTRICTED;
            for &i in &scc {
                let item = &group[i];
                scc_mode = scc_mode.join(item.mode);
                for c in &item.ctors {
                    for (fu, fty) in &c.fields {
                        if *fu != Usage::Zero {
                            scc_mode = scc_mode.join(type_resource_mode(&env, fty));
                        }
                    }
                }
            }
            for &i in &scc {
                let item = &group[i];
                let eff_m = if item.is_prop {
                    ResourceMode::UNRESTRICTED
                } else {
                    item.mode.join(scc_mode)
                };
                let stub =
                    InductiveSpec::new(item.name.clone(), item.params.clone(), Vec::new(), eff_m)
                        .with_indices(item.indices.clone())
                        .with_prop(item.is_prop);
                if env.register_inductive_group(vec![stub]).is_err() {
                    let _ = env.register_inductive_group(vec![
                        InductiveSpec::new(item.name.clone(), Vec::new(), Vec::new(), eff_m)
                            .with_prop(item.is_prop),
                    ]);
                }
            }
        }
    }
    env
}

/// Canonical QTT kernel environment declaring all Phase 1–4.5 runtime builtins
/// (`GlobalKey::Builtin`, structurally disjoint from user slots). Single source of truth
/// shared by `glam-obj::infer` and `glam-eval::std_eval_env()` (`H2-2.1`).
pub fn builtin_runtime_env() -> Env {
    builtin_synth_env()
}

pub(crate) fn builtin_synth_env() -> Env {
    let mut env = Env::new();
    let u64_ty = Term::u64_ty();
    let u32_ty = Term::u32_ty();
    let ty0 = Term::type_u(0);
    let any_val0 = Term::val_sort(0, ResourceMode::LINEAR_UNIQUE);
    let dir_ty = Term::builtin(BuiltinId::Dir);
    env.insert_opaque(BuiltinId::Dir, ty0.clone());
    env.insert_opaque(BuiltinId::Blob, ty0.clone());
    env.insert_opaque(BuiltinId::Cursor, Term::val_sort(0, ResourceMode::LINEAR));
    env.insert_opaque(
        BuiltinId::Obligation,
        Term::arrow(
            Usage::Zero,
            Term::prop(),
            Term::val_sort(0, ResourceMode::LINEAR),
        ),
    );
    env.insert_opaque(BuiltinId::DirEmpty, dir_ty.clone());
    env.insert_opaque(
        BuiltinId::DirInsertBlob,
        Term::arrow(
            Usage::Many,
            dir_ty.clone(),
            Term::arrow(
                Usage::Many,
                Term::StrTy,
                Term::arrow(Usage::Many, Term::BytesTy, dir_ty.clone()),
            ),
        ),
    );
    env.insert_opaque(
        BuiltinId::DirInsertLazyBlob,
        Term::arrow(
            Usage::Many,
            dir_ty.clone(),
            Term::arrow(
                Usage::Many,
                Term::StrTy,
                Term::arrow(Usage::Many, Term::lazy_ty(Term::BytesTy), dir_ty.clone()),
            ),
        ),
    );
    env.insert_opaque(
        BuiltinId::DirInsertDir,
        Term::arrow(
            Usage::Many,
            dir_ty.clone(),
            Term::arrow(
                Usage::Many,
                Term::StrTy,
                Term::arrow(Usage::Many, dir_ty.clone(), dir_ty.clone()),
            ),
        ),
    );
    // `:dir_tabulate_lazy : U64 -> (U64 -> (Str ⊗ Lazy Bytes)) -> :Dir`
    env.insert_opaque(
        BuiltinId::DirTabulateLazy,
        Term::arrow(
            Usage::Many,
            u64_ty.clone(),
            Term::arrow(
                Usage::Many,
                Term::arrow(
                    Usage::Many,
                    u64_ty.clone(),
                    Term::sigma(Usage::Many, Term::StrTy, Term::lazy_ty(Term::BytesTy)),
                ),
                dir_ty,
            ),
        ),
    );
    // `:array_tabulate : (0 T : Type 0) -> (n : U64) -> (U64 -> T) -> Array n T`
    env.insert_opaque(
        BuiltinId::ArrayTabulate,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::pi(
                Usage::Many,
                u64_ty.clone(),
                Term::arrow(
                    Usage::Many,
                    Term::arrow(Usage::Many, u64_ty.clone(), Term::Var(1)),
                    Term::array_ty(Term::Var(0), Term::Var(1)),
                ),
            ),
        ),
    );
    // `:array_get : (0 T : Type 0) -> (0 n : U64) -> Array n T -> U64 -> T`
    env.insert_opaque(
        BuiltinId::ArrayGet,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::pi(
                Usage::Zero,
                u64_ty.clone(),
                Term::arrow(
                    Usage::Many,
                    Term::array_ty(Term::Var(0), Term::Var(1)),
                    Term::arrow(Usage::Many, u64_ty.clone(), Term::Var(1)),
                ),
            ),
        ),
    );
    // `:array_set : (0 T : Type 0) -> (0 n : U64) -> (1 arr : Array n T) -> U64 -> T -> Array n T`
    env.insert_opaque(
        BuiltinId::ArraySet,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::pi(
                Usage::Zero,
                u64_ty.clone(),
                Term::arrow(
                    Usage::One,
                    Term::array_ty(Term::Var(0), Term::Var(1)),
                    Term::arrow_mode(
                        Usage::Many,
                        ResourceMode::LINEAR_UNIQUE,
                        u64_ty.clone(),
                        Term::arrow_mode(
                            Usage::Many,
                            ResourceMode::LINEAR_UNIQUE,
                            Term::Var(1),
                            Term::array_ty(Term::Var(0), Term::Var(1)),
                        ),
                    ),
                ),
            ),
        ),
    );
    // `:array_map : (0 A : Type 0) -> (0 B : Type 0) -> (0 n : U64) -> (A -> B) -> Array n A -> Array n B`
    env.insert_opaque(
        BuiltinId::ArrayMap,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::pi(
                Usage::Zero,
                ty0.clone(),
                Term::pi(
                    Usage::Zero,
                    u64_ty.clone(),
                    Term::arrow(
                        Usage::Many,
                        Term::arrow(Usage::Many, Term::Var(2), Term::Var(1)),
                        Term::arrow(
                            Usage::Many,
                            Term::array_ty(Term::Var(0), Term::Var(2)),
                            Term::array_ty(Term::Var(0), Term::Var(1)),
                        ),
                    ),
                ),
            ),
        ),
    );
    // `:array_reduce : (0 T : Type 0) -> (0 n : U64) -> T -> (T -> T -> T) -> Array n T -> T`
    env.insert_opaque(
        BuiltinId::ArrayReduce,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::pi(
                Usage::Zero,
                u64_ty.clone(),
                Term::arrow(
                    Usage::Many,
                    Term::Var(1),
                    Term::arrow(
                        Usage::Many,
                        Term::arrow(
                            Usage::Many,
                            Term::Var(1),
                            Term::arrow(Usage::Many, Term::Var(1), Term::Var(1)),
                        ),
                        Term::arrow(
                            Usage::One,
                            Term::array_ty(Term::Var(0), Term::Var(1)),
                            Term::Var(1),
                        ),
                    ),
                ),
            ),
        ),
    );
    // `:array_scan : (0 T : Type 0) -> (0 n : U64) -> T -> (T -> T -> T) -> Array n T -> (Array n T ⊗ T)`
    env.insert_opaque(
        BuiltinId::ArrayScan,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::pi(
                Usage::Zero,
                u64_ty.clone(),
                Term::arrow(
                    Usage::Many,
                    Term::Var(1),
                    Term::arrow(
                        Usage::Many,
                        Term::arrow(
                            Usage::Many,
                            Term::Var(1),
                            Term::arrow(Usage::Many, Term::Var(1), Term::Var(1)),
                        ),
                        Term::arrow(
                            Usage::One,
                            Term::array_ty(Term::Var(0), Term::Var(1)),
                            Term::sigma(
                                Usage::Many,
                                Term::array_ty(Term::Var(0), Term::Var(1)),
                                Term::Var(2),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    );
    // `:array_u32_to_bytes_le : (0 n : U64) -> Array n U32 -> Bytes`
    env.insert_opaque(
        BuiltinId::ArrayU32ToBytesLe,
        Term::pi(
            Usage::Zero,
            u64_ty.clone(),
            Term::arrow(
                Usage::One,
                Term::array_ty(Term::Var(0), u32_ty),
                Term::BytesTy,
            ),
        ),
    );
    // `:for_range : (0 S : Type 0) -> U64 -> S -> (U64 -> S -> S) -> S`
    env.insert_opaque(
        BuiltinId::ForRange,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::arrow(
                Usage::Many,
                u64_ty.clone(),
                Term::arrow(
                    Usage::Many,
                    Term::Var(0),
                    Term::arrow(
                        Usage::Many,
                        Term::arrow(
                            Usage::Many,
                            u64_ty.clone(),
                            Term::arrow(Usage::Many, Term::Var(0), Term::Var(0)),
                        ),
                        Term::Var(0),
                    ),
                ),
            ),
        ),
    );
    // `:for_range_lin : (0 S : Val(0, LIN_UNIQ)) -> U64 -> (1 init : S) -> (U64 -> (1 s : S) -> S) -> S`
    env.insert_opaque(
        BuiltinId::ForRangeLin,
        Term::pi(
            Usage::Zero,
            any_val0.clone(),
            Term::arrow(
                Usage::Many,
                u64_ty.clone(),
                Term::arrow(
                    Usage::One,
                    Term::Var(0),
                    Term::arrow_mode(
                        Usage::Many,
                        ResourceMode::LINEAR_UNIQUE,
                        Term::arrow(
                            Usage::Many,
                            u64_ty.clone(),
                            Term::arrow(Usage::One, Term::Var(0), Term::Var(0)),
                        ),
                        Term::Var(0),
                    ),
                ),
            ),
        ),
    );
    // `:iterate_until : (0 S : Type 0) -> U64 -> S -> (S -> (Bool ⊗ S)) -> S`
    env.insert_opaque(
        BuiltinId::IterateUntil,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::arrow(
                Usage::Many,
                u64_ty,
                Term::arrow(
                    Usage::Many,
                    Term::Var(0),
                    Term::arrow(
                        Usage::Many,
                        Term::arrow(
                            Usage::Many,
                            Term::Var(0),
                            Term::sigma(Usage::Many, Term::BoolTy, Term::Var(1)),
                        ),
                        Term::Var(0),
                    ),
                ),
            ),
        ),
    );
    // `:par_pair : (0 A : Type 0) -> (0 B : Type 0) -> A -> B -> (A ⊗ B)`
    env.insert_opaque(
        BuiltinId::ParPair,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::pi(
                Usage::Zero,
                ty0,
                Term::arrow(
                    Usage::Many,
                    Term::Var(1),
                    Term::arrow(
                        Usage::Many,
                        Term::Var(0),
                        Term::sigma(Usage::Many, Term::Var(1), Term::Var(1)),
                    ),
                ),
            ),
        ),
    );
    // `:par_pair_lin : (0 A : Val(0, LINEAR_UNIQUE)) -> (0 B : Val(0, LINEAR_UNIQUE)) -> (! A) -> (! B) -> (:sigma (! A) B)`
    env.insert_opaque(
        BuiltinId::ParPairLin,
        Term::pi(
            Usage::Zero,
            any_val0.clone(),
            Term::pi(
                Usage::Zero,
                any_val0,
                Term::arrow(
                    Usage::One,
                    Term::Var(1),
                    Term::arrow_mode(
                        Usage::One,
                        ResourceMode::LINEAR_UNIQUE,
                        Term::Var(0),
                        Term::sigma(Usage::One, Term::Var(1), Term::Var(1)),
                    ),
                ),
            ),
        ),
    );
    env
}

struct SynthCtx<'a> {
    env: &'a mut Env,
    data: &'a BTreeMap<SlotPath, ResolvedDataInfo>,
    structs: &'a BTreeMap<SlotPath, ResolvedStructInfo>,
    impl_deps: &'a BTreeSet<SlotPath>,
    slot: &'a SlotPath,
    next_meta: usize,
    subst_budget: usize,
    strict_record_sort: bool,
}

impl<'a> SynthCtx<'a> {
    fn subst_metas_bounded(
        &mut self,
        t: &Term,
        sols: &BTreeMap<usize, Term>,
    ) -> Result<Term, ObjError> {
        try_subst_metas(t, sols, &mut self.subst_budget).map_err(ObjError::ResourceLimitExceeded)
    }

    fn subst_top_bounded(&mut self, body: &Term, arg: &Term) -> Result<Term, ObjError> {
        try_subst_top(body, arg, &mut self.subst_budget).map_err(ObjError::ResourceLimitExceeded)
    }

    fn subst_params_bounded(&mut self, ty: &Term, args: &[Term]) -> Result<Term, ObjError> {
        try_subst_params(ty, args, &mut self.subst_budget).map_err(ObjError::ResourceLimitExceeded)
    }
    fn fresh_meta(&mut self) -> (usize, Term) {
        let id = self.next_meta;
        self.next_meta += 1;
        (id, Term::Global(GlobalKey::Meta(id as u32)))
    }

    fn err(&self, reason: impl Into<String>) -> ObjError {
        ObjError::CannotInferImplicit {
            slot: self.slot.clone(),
            reason: reason.into(),
        }
    }

    fn synth_term(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        term: &ObjTerm,
        expected: Option<&Term>,
    ) -> Result<Term, ObjError> {
        // Standalone `:_` hole guided by expected type (e.g. `(:refl ...)` or `(:flat-proof ...)`!)
        if matches!(term, ObjTerm::Infer) {
            let Some(exp) = expected else {
                return Err(self.err("standalone `:_` has no expected type"));
            };
            return self.try_auto_proof(locals, exp)?.ok_or_else(|| {
                self.err(format!("cannot synthesize `:_` for expected type {exp:?}"))
            });
        }

        // Dispatch heavy arms into `#[inline(never)]` helpers so debug stack frames stay `< 2 KiB` (`R8-S2-04`)!
        match term {
            ObjTerm::Lam { .. } => self.synth_lam_spine(locals, term, expected),
            ObjTerm::Pi { .. } => self.synth_pi_spine(locals, term),
            ObjTerm::Let { .. } => self.synth_let_spine(locals, term, expected),
            ObjTerm::LazyVal(_)
            | ObjTerm::Force(_)
            | ObjTerm::LazyTy(_)
            | ObjTerm::BorrowTy(_)
            | ObjTerm::IsFlat(_)
            | ObjTerm::FlatProof(_) => self.synth_unary_spine(locals, term, expected),
            ObjTerm::Pair { .. } => self.synth_pair(locals, term),
            ObjTerm::LetPair { pair, body } => self.synth_let_pair(locals, pair, body, expected),
            ObjTerm::If {
                cond,
                then_br,
                else_br,
            } => self.synth_if(locals, cond, then_br, else_br, expected),
            ObjTerm::PrimOp { op, args } => self.synth_primop(locals, *op, args),
            ObjTerm::RecordVal(fields) => self.synth_record_val(locals, fields, expected),
            ObjTerm::Proj { expr, field } => self.synth_proj(locals, expr, field),
            ObjTerm::Borrow { target, obs, cont } => {
                self.synth_borrow(locals, target, obs, cont, expected)
            }
            ObjTerm::TryAlt { primary, fallback } => {
                self.synth_try_alt(locals, primary, fallback, expected)
            }
            ObjTerm::Ctor {
                data,
                ctor,
                type_args,
                fields,
            } => self.synth_ctor(locals, data, ctor, type_args, fields, expected),
            ObjTerm::Match {
                scrutinee,
                motive_arity,
                ret_ty,
                arms,
            } => self.synth_match(locals, scrutinee, *motive_arity, ret_ty, arms),
            ObjTerm::Rec {
                mult,
                index_params,
                arg_ty,
                ret_ty,
                body,
            } => self.synth_rec(locals, *mult, index_params, arg_ty, ret_ty, body),
            ObjTerm::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => self.synth_sigma(locals, *fst_mult, fst_ty, snd_ty),
            ObjTerm::Eq { ty, lhs, rhs } => self.synth_eq(locals, ty, lhs, rhs),
            ObjTerm::Refl { ty, val } => self.synth_refl(locals, ty, val),
            ObjTerm::RecordTy(fields) => self.synth_record_ty(locals, fields),
            ObjTerm::ArrayTy { len, elem_ty } => self.synth_array_ty(locals, len, elem_ty),
            ObjTerm::DataTy { data, args } => self.synth_data_ty(locals, data, args),
            ObjTerm::Auto { callee, args } => self.synth_auto(locals, callee, args, expected),
            ObjTerm::App { .. } => self.synth_app_spine(locals, term, expected),
            _ => obj_term_to_kernel(term, self.slot),
        }
    }

    #[inline(never)]
    fn synth_if(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        cond: &ObjTerm,
        then_br: &ObjTerm,
        else_br: &ObjTerm,
        expected: Option<&Term>,
    ) -> Result<Term, ObjError> {
        Ok(Term::If {
            cond: Box::new(self.synth_term(locals, cond, Some(&Term::BoolTy))?),
            then_br: Box::new(self.synth_term(locals, then_br, expected)?),
            else_br: Box::new(self.synth_term(locals, else_br, expected)?),
        })
    }

    #[inline(never)]
    fn synth_try_alt(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        primary: &ObjTerm,
        fallback: &ObjTerm,
        expected: Option<&Term>,
    ) -> Result<Term, ObjError> {
        Ok(Term::try_alt(
            self.synth_term(locals, primary, expected)?,
            self.synth_term(locals, fallback, expected)?,
        ))
    }

    #[inline(never)]
    fn synth_sigma(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        fst_mult: Usage,
        fst_ty: &ObjTerm,
        snd_ty: &ObjTerm,
    ) -> Result<Term, ObjError> {
        let sf = self.synth_term(locals, fst_ty, None)?;
        locals.push((fst_mult, sf.clone()));
        let ss = self.synth_term(locals, snd_ty, None);
        locals.pop();
        Ok(Term::sigma(fst_mult, sf, ss?))
    }

    #[inline(never)]
    fn synth_eq(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        ty: &ObjTerm,
        lhs: &ObjTerm,
        rhs: &ObjTerm,
    ) -> Result<Term, ObjError> {
        let st = self.synth_term(locals, ty, None)?;
        let sl = self.synth_term(locals, lhs, Some(&st))?;
        let sr = self.synth_term(locals, rhs, Some(&st))?;
        Ok(Term::eq(st, sl, sr))
    }

    #[inline(never)]
    fn synth_refl(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        ty: &ObjTerm,
        val: &ObjTerm,
    ) -> Result<Term, ObjError> {
        let st = self.synth_term(locals, ty, None)?;
        let sv = self.synth_term(locals, val, Some(&st))?;
        Ok(Term::refl(st, sv))
    }

    fn infer_record_field_sort(
        &mut self,
        locals: &[(Usage, Term)],
        fty: &Term,
        fname: &str,
    ) -> Result<Sort, ObjError> {
        if matches!(fty, Term::Eq { .. } | Term::IsFlat(_)) {
            return Ok(Sort::Prop);
        }
        register_used_synthetic_records(self.env, fty);
        let raw_sort = match infer_with_locals(self.env, locals, fty) {
            Ok(st) => whnf(self.env, &st, WHNF_FUEL).ok().and_then(|w| match w {
                Term::Sort(s) => Some(s),
                _ => None,
            }),
            Err(e) => {
                if self.strict_record_sort {
                    return Err(ObjError::KernelCheckFailed {
                        slot: self.slot.clone(),
                        err: e,
                    });
                }
                None
            }
        };
        let refined = match raw_sort {
            Some(s) if !matches!(s, Sort::Prop | Sort::Val(0, ResourceMode::UNRESTRICTED)) => {
                whnf(self.env, fty, WHNF_FUEL)
                    .ok()
                    .filter(|w| w != fty)
                    .and_then(|w| infer_with_locals(self.env, locals, &w).ok())
                    .and_then(|st| whnf(self.env, &st, WHNF_FUEL).ok())
                    .and_then(|w| match w {
                        Term::Sort(ws) => Some(ws),
                        _ => None,
                    })
                    .unwrap_or(s)
            }
            Some(s) => s,
            None => return Ok(Sort::Val(0, ResourceMode::UNRESTRICTED)),
        };
        match refined {
            Sort::Comp(_, _) => Err(ObjError::KernelCheckFailed {
                slot: self.slot.clone(),
                err: KernelError::FirstClassFunctionForbidden(
                    format!("Record.{fname}"),
                    Box::new(fty.clone()),
                ),
            }),
            Sort::Borrow(_) => Err(ObjError::KernelCheckFailed {
                slot: self.slot.clone(),
                err: KernelError::SecondClassBorrowEscaped(
                    format!("Record.{fname}"),
                    Box::new(fty.clone()),
                ),
            }),
            first_order => Ok(first_order),
        }
    }

    #[inline(never)]
    fn synth_record_ty(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        fields: &[(String, ObjTerm)],
    ) -> Result<Term, ObjError> {
        let mut seen = BTreeSet::new();
        let mut args = Vec::with_capacity(fields.len());
        let mut spec_fields = Vec::with_capacity(fields.len());
        for (k, v) in fields {
            if !crate::path::is_valid_slot_segment(k) || !seen.insert(k.as_str()) {
                return Err(ObjError::UnknownField {
                    schema: self.slot.clone(),
                    field: format!("invalid or duplicate record field `{k}`"),
                });
            }
            let s_ty = self.synth_term(locals, v, None)?;
            let sort = self.infer_record_field_sort(locals, &s_ty, k)?;
            args.push(s_ty);
            spec_fields.push((k.clone(), sort));
        }
        let name = canonical_record_data_name(&spec_fields);
        ensure_canonical_record_registered(self.env, &name);
        Ok(Term::DataTy { name, args })
    }

    #[inline(never)]
    fn synth_array_ty(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        len: &ObjTerm,
        elem_ty: &ObjTerm,
    ) -> Result<Term, ObjError> {
        Ok(Term::array_ty(
            self.synth_term(locals, len, Some(&Term::u64_ty()))?,
            self.synth_term(locals, elem_ty, None)?,
        ))
    }

    #[inline(never)]
    fn synth_data_ty(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        data: &SchemaRef,
        args: &[ObjTerm],
    ) -> Result<Term, ObjError> {
        let SchemaRef::Final { depth: 0, path } = data else {
            return Err(ObjError::EnvelopeDecode(format!(
                "unlowered DataTy SchemaRef in Phase 5.5: {data:?}"
            )));
        };
        let mut out = Vec::with_capacity(args.len());
        for a in args {
            out.push(self.synth_term(locals, a, None)?);
        }
        Ok(Term::DataTy {
            name: path.env_symbol(),
            args: out,
        })
    }

    #[inline(never)]
    fn synth_lam_spine(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        term: &ObjTerm,
        expected: Option<&Term>,
    ) -> Result<Term, ObjError> {
        let base_len = locals.len();
        let mut frames = Vec::new();
        let mut cur = term;
        let mut cur_exp = expected.cloned();
        let res = (|| -> Result<Term, ObjError> {
            while let ObjTerm::Lam {
                mult,
                param_ty,
                body,
            } = cur
            {
                let sp = self.synth_term(locals, param_ty, None)?;
                cur_exp =
                    cur_exp
                        .as_ref()
                        .and_then(|e| match &whnf(self.env, e, WHNF_FUEL).ok()? {
                            Term::Pi { body_ty, .. } => Some((**body_ty).clone()),
                            _ => None,
                        });
                locals.push((*mult, sp.clone()));
                frames.push((*mult, sp));
                cur = body;
            }
            let mut acc = self.synth_term(locals, cur, cur_exp.as_ref())?;
            for (mult, sp) in frames.into_iter().rev() {
                acc = Term::lam(mult, sp, acc);
            }
            Ok(acc)
        })();
        locals.truncate(base_len);
        res
    }

    #[inline(never)]
    fn synth_pi_spine(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        term: &ObjTerm,
    ) -> Result<Term, ObjError> {
        let base_len = locals.len();
        let mut frames = Vec::new();
        let mut cur = term;
        let res = (|| -> Result<Term, ObjError> {
            while let ObjTerm::Pi {
                mult,
                fn_mode,
                param_ty,
                body_ty,
            } = cur
            {
                let sp = self.synth_term(locals, param_ty, None)?;
                locals.push((*mult, sp.clone()));
                frames.push((*mult, *fn_mode, sp));
                cur = body_ty;
            }
            let mut acc = self.synth_term(locals, cur, None)?;
            for (mult, fn_mode, sp) in frames.into_iter().rev() {
                acc = Term::pi_mode(mult, fn_mode, sp, acc);
            }
            Ok(acc)
        })();
        locals.truncate(base_len);
        res
    }

    #[inline(never)]
    fn synth_unary_spine(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        term: &ObjTerm,
        expected: Option<&Term>,
    ) -> Result<Term, ObjError> {
        #[derive(Clone, Copy)]
        enum Kind {
            LazyVal,
            Force,
            LazyTy,
            BorrowTy,
            IsFlat,
            FlatProof,
        }
        let mut frames = Vec::new();
        let mut cur = term;
        let mut cur_exp = expected.cloned();
        loop {
            match cur {
                ObjTerm::LazyVal(inner) => {
                    cur_exp = match cur_exp.as_ref() {
                        Some(Term::LazyTy(t)) => Some((**t).clone()),
                        Some(e) => match whnf(self.env, e, WHNF_FUEL).ok() {
                            Some(Term::LazyTy(ref t)) => Some((**t).clone()),
                            _ => None,
                        },
                        None => None,
                    };
                    frames.push(Kind::LazyVal);
                    cur = inner;
                }
                ObjTerm::Force(inner) => {
                    cur_exp = None;
                    frames.push(Kind::Force);
                    cur = inner;
                }
                ObjTerm::LazyTy(inner) => {
                    cur_exp = None;
                    frames.push(Kind::LazyTy);
                    cur = inner;
                }
                ObjTerm::BorrowTy(inner) => {
                    cur_exp = None;
                    frames.push(Kind::BorrowTy);
                    cur = inner;
                }
                ObjTerm::IsFlat(inner) => {
                    cur_exp = None;
                    frames.push(Kind::IsFlat);
                    cur = inner;
                }
                ObjTerm::FlatProof(inner) => {
                    cur_exp = None;
                    frames.push(Kind::FlatProof);
                    cur = inner;
                }
                _ => break,
            }
        }
        let mut acc = self.synth_term(locals, cur, cur_exp.as_ref())?;
        for k in frames.into_iter().rev() {
            acc = match k {
                Kind::LazyVal => Term::lazy_val(acc),
                Kind::Force => Term::force(acc),
                Kind::LazyTy => Term::lazy_ty(acc),
                Kind::BorrowTy => Term::borrow_ty(acc),
                Kind::IsFlat => Term::is_flat(acc),
                Kind::FlatProof => Term::flat_proof(acc),
            };
        }
        Ok(acc)
    }

    #[inline(never)]
    fn synth_let_spine(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        term: &ObjTerm,
        expected: Option<&Term>,
    ) -> Result<Term, ObjError> {
        let base_len = locals.len();
        let mut frames = Vec::new();
        let mut cur = term;
        let res = (|| -> Result<Term, ObjError> {
            while let ObjTerm::Let {
                mult,
                ty,
                val,
                body,
            } = cur
            {
                let st = self.synth_term(locals, ty, None)?;
                let sv = self.synth_term(locals, val, Some(&st))?;
                locals.push((*mult, st.clone()));
                frames.push((*mult, st, sv));
                cur = body;
            }
            let delta = frames.len() as isize;
            let exp_b = expected.map(|e| {
                if delta == 0 {
                    e.clone()
                } else {
                    e.shift(delta, 0)
                }
            });
            let mut acc = self.synth_term(locals, cur, exp_b.as_ref())?;
            for (mult, st, sv) in frames.into_iter().rev() {
                acc = Term::let_in(mult, st, sv, acc);
            }
            Ok(acc)
        })();
        locals.truncate(base_len);
        res
    }

    #[inline(never)]
    fn synth_pair(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        term: &ObjTerm,
    ) -> Result<Term, ObjError> {
        let ObjTerm::Pair {
            fst_mult,
            fst,
            snd,
            sigma_ty,
        } = term
        else {
            unreachable!()
        };
        let sst = self.synth_term(locals, sigma_ty, None)?;
        let (exp_fst, exp_snd_tmpl) = match whnf(self.env, &sst, WHNF_FUEL).ok().as_ref() {
            Some(Term::Sigma { fst_ty, snd_ty, .. }) => {
                (Some((**fst_ty).clone()), Some((**snd_ty).clone()))
            }
            _ => (None, None),
        };
        let sf = self.synth_term(locals, fst, exp_fst.as_ref())?;
        let exp_snd = match exp_snd_tmpl {
            Some(s) => Some(self.subst_top_bounded(&s, &sf)?),
            None => None,
        };
        let ss = self.synth_term(locals, snd, exp_snd.as_ref())?;
        Ok(Term::pair(*fst_mult, sf, ss, sst))
    }

    #[inline(never)]
    fn synth_let_pair(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        pair: &ObjTerm,
        body: &ObjTerm,
        expected: Option<&Term>,
    ) -> Result<Term, ObjError> {
        let sp = self.synth_term(locals, pair, None)?;
        let pair_ty = infer_with_locals(self.env, locals, &sp)
            .ok()
            .and_then(|t| whnf(self.env, &t, WHNF_FUEL).ok());
        if let Some(Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        }) = pair_ty.as_ref()
        {
            locals.push((*fst_mult, (**fst_ty).clone()));
            locals.push((Usage::Many, (**snd_ty).clone()));
            let exp_b = expected.map(|e| e.shift(2, 0));
            let sb = self.synth_term(locals, body, exp_b.as_ref());
            locals.pop();
            locals.pop();
            Ok(Term::let_pair(sp, sb?))
        } else {
            locals.push((Usage::Many, Term::UnitTy));
            locals.push((Usage::Many, Term::UnitTy));
            let sb = self.synth_term(locals, body, None);
            locals.pop();
            locals.pop();
            Ok(Term::let_pair(sp, sb?))
        }
    }

    #[inline(never)]
    fn synth_primop(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        op: PrimOp,
        args: &[ObjTerm],
    ) -> Result<Term, ObjError> {
        if let PrimOp::IntExact(k, aop) = op
            && args.len() == 3
        {
            let a0 = self.synth_term(locals, &args[0], Some(&Term::IntTy(k)))?;
            let a1 = self.synth_term(locals, &args[1], Some(&Term::IntTy(k)))?;
            let ok_ty = Term::eq(
                Term::BoolTy,
                Term::prim(PrimOp::IntArithOk(k, aop), vec![a0.clone(), a1.clone()]),
                Term::BoolVal(true),
            );
            let a2 = self.synth_term(locals, &args[2], Some(&ok_ty))?;
            return Ok(Term::prim(op, vec![a0, a1, a2]));
        }
        let (arg_tys, _) = op.signature();
        let mut out = Vec::with_capacity(args.len());
        for (i, a) in args.iter().enumerate() {
            out.push(self.synth_term(locals, a, arg_tys.get(i))?);
        }
        Ok(Term::prim(op, out))
    }

    #[inline(never)]
    fn synth_record_val(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        fields: &[(String, ObjTerm)],
        expected: Option<&Term>,
    ) -> Result<Term, ObjError> {
        let mut seen = BTreeSet::new();
        for (k, _) in fields {
            if !crate::path::is_valid_slot_segment(k) || !seen.insert(k.as_str()) {
                return Err(ObjError::UnknownField {
                    schema: self.slot.clone(),
                    field: format!("invalid or duplicate record field `{k}`"),
                });
            }
        }
        // When `expected` WHNFs to a canonical record `DataTy` with identical ordered field names
        // and no metas, inherit its exact canonical inductive & field types (supporting subsorted
        // fields like `(:Record (A (:Type 0 :linear)))` populated with `(:record (A :U64))`!).
        let exp_record: Option<(String, Vec<Term>)> = expected
            .and_then(|e| whnf(self.env, e, WHNF_FUEL).ok())
            .and_then(|w| match &w {
                Term::DataTy { name, args } if name.starts_with('{') => {
                    let parsed = parse_canonical_record_data_name(name)?;
                    if parsed.len() == args.len()
                        && parsed.len() == fields.len()
                        && !args.iter().any(contains_meta)
                        && parsed
                            .iter()
                            .zip(fields.iter())
                            .all(|((pk, _), (fk, _))| pk == fk)
                    {
                        Some((name.clone(), args.clone()))
                    } else {
                        None
                    }
                }
                _ => None,
            });
        if let Some((name, exp_args)) = exp_record {
            let mut s_vals = Vec::with_capacity(fields.len());
            for ((_, v), exp_ty) in fields.iter().zip(exp_args.iter()) {
                s_vals.push(self.synth_term(locals, v, Some(exp_ty))?);
            }
            ensure_canonical_record_registered(self.env, &name);
            return Ok(Term::Ctor {
                data_name: name,
                ctor_idx: 0,
                type_args: exp_args,
                fields: s_vals,
            });
        }

        let exp_by_name: BTreeMap<String, Term> = expected
            .and_then(|e| whnf(self.env, e, WHNF_FUEL).ok())
            .and_then(|w| match &w {
                Term::DataTy { name, args } if name.starts_with('{') => {
                    let parsed = parse_canonical_record_data_name(name)?;
                    if parsed.len() == args.len() {
                        Some(
                            parsed
                                .into_iter()
                                .zip(args.iter())
                                .filter(|(_, ty)| !contains_meta(ty))
                                .map(|((k, _), ty)| (k, ty.clone()))
                                .collect(),
                        )
                    } else {
                        None
                    }
                }
                _ => None,
            })
            .unwrap_or_default();

        let mut s_vals = Vec::with_capacity(fields.len());
        let mut type_args = Vec::with_capacity(fields.len());
        let mut spec_fields = Vec::with_capacity(fields.len());
        for (k, v) in fields {
            let sv = self.synth_term(locals, v, exp_by_name.get(k))?;
            let fty = infer_with_locals(self.env, locals, &sv).unwrap_or(Term::UnitTy);
            charge_term_nodes_bounded(&fty, &mut self.subst_budget)
                .map_err(ObjError::ResourceLimitExceeded)?;
            let sort = self.infer_record_field_sort(locals, &fty, k)?;
            s_vals.push(sv);
            type_args.push(fty);
            spec_fields.push((k.clone(), sort));
        }
        let name = canonical_record_data_name(&spec_fields);
        ensure_canonical_record_registered(self.env, &name);
        Ok(Term::Ctor {
            data_name: name,
            ctor_idx: 0,
            type_args,
            fields: s_vals,
        })
    }

    #[inline(never)]
    fn synth_proj(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        expr: &ObjTerm,
        field: &str,
    ) -> Result<Term, ObjError> {
        let s_expr = self.synth_term(locals, expr, None)?;
        let ety = infer_with_locals(self.env, locals, &s_expr).map_err(|err| {
            ObjError::KernelCheckFailed {
                slot: self.slot.clone(),
                err,
            }
        })?;
        let w = whnf(self.env, &ety, WHNF_FUEL).map_err(|err| ObjError::KernelCheckFailed {
            slot: self.slot.clone(),
            err,
        })?;
        let (is_borrowed, inner) = match &w {
            Term::BorrowTy(b) => (
                true,
                whnf(self.env, b, WHNF_FUEL).map_err(|err| ObjError::KernelCheckFailed {
                    slot: self.slot.clone(),
                    err,
                })?,
            ),
            _ => (false, w),
        };
        if let Term::DataTy { name, args } = &inner {
            // Canonical anonymous / non-nominal record `"{f0:s0,...}"`!
            if let Some(parsed) = parse_canonical_record_data_name(name)
                && parsed.len() == args.len()
            {
                let Some((idx, _)) = parsed.iter().enumerate().find(|(_, (k, _))| k == field)
                else {
                    return Err(ObjError::UnknownField {
                        schema: self.slot.clone(),
                        field: field.to_string(),
                    });
                };
                let fty = &args[idx];
                let ret_ty = if is_borrowed && !is_copyable_type_with_locals(self.env, locals, fty)
                {
                    Term::borrow_ty(fty.clone())
                } else {
                    fty.clone()
                };
                let m = parsed.len();
                ensure_canonical_record_registered(self.env, name);
                return Ok(Term::Match {
                    scrutinee: Box::new(s_expr),
                    motive_arity: 0,
                    ret_ty: Box::new(ret_ty),
                    arms: vec![MatchArm {
                        ctor_idx: 0,
                        field_count: m,
                        body: Term::Var(m - 1 - idx),
                    }],
                });
            }
            // Nominal `:opaque`/`:linear`/`:unique` `:struct`!
            let sp = SlotPath::from_dotted(name);
            if let Some(sinfo) = self.structs.get(&sp)
                && sinfo.is_nominal()
            {
                check_opaque_access(self.slot, &sp, sinfo.is_opaque, self.impl_deps)?;
                let Some((idx, (_, fty))) = sinfo
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (k, _))| k == field)
                else {
                    return Err(ObjError::UnknownField {
                        schema: sp,
                        field: field.to_string(),
                    });
                };
                let ret_ty = if is_borrowed && !is_copyable_type_with_locals(self.env, locals, fty)
                {
                    Term::borrow_ty(fty.clone())
                } else {
                    fty.clone()
                };
                let m = sinfo.fields.len();
                return Ok(Term::Match {
                    scrutinee: Box::new(s_expr),
                    motive_arity: 0,
                    ret_ty: Box::new(ret_ty),
                    arms: vec![MatchArm {
                        ctor_idx: 0,
                        field_count: m,
                        body: Term::Var(m - 1 - idx),
                    }],
                });
            }
        }
        Err(ObjError::KernelCheckFailed {
            slot: self.slot.clone(),
            err: KernelError::ExpectedInductive(Box::new(inner)),
        })
    }

    #[inline(never)]
    fn synth_borrow(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        target: &ObjTerm,
        obs: &ObjTerm,
        cont: &ObjTerm,
        expected: Option<&Term>,
    ) -> Result<Term, ObjError> {
        let s_target = self.synth_term(locals, target, None)?;
        let target_ty = infer_with_locals(self.env, locals, &s_target).unwrap_or(Term::UnitTy);
        let borrow_ty = match whnf(self.env, &target_ty, WHNF_FUEL) {
            Ok(b @ Term::BorrowTy(_)) => b,
            Ok(other) => Term::borrow_ty(other),
            Err(_) => Term::borrow_ty(target_ty.clone()),
        };
        locals.push((Usage::Many, borrow_ty));
        let s_obs = self.synth_term(locals, obs, None);
        let obs_ty_outer = s_obs
            .as_ref()
            .ok()
            .and_then(|o| infer_with_locals(self.env, locals, o).ok())
            .map(|t| t.shift(-1, 0))
            .unwrap_or(Term::UnitTy);
        locals.pop();
        let s_obs = s_obs?;
        locals.push((Usage::One, target_ty));
        locals.push((Usage::Many, obs_ty_outer.shift(1, 0)));
        let exp_c = expected.map(|e| e.shift(2, 0));
        let s_cont = self.synth_term(locals, cont, exp_c.as_ref());
        locals.pop();
        locals.pop();
        Ok(Term::borrow(s_target, s_obs, s_cont?))
    }

    #[inline(never)]
    fn synth_rec(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        mult: Usage,
        index_params: &[(Usage, ObjTerm)],
        arg_ty: &ObjTerm,
        ret_ty: &ObjTerm,
        body: &ObjTerm,
    ) -> Result<Term, ObjError> {
        let q = index_params.len();
        let base_n = locals.len();
        let mut s_ip = Vec::with_capacity(q);
        for (im, ity) in index_params {
            let si = self.synth_term(locals, ity, None)?;
            locals.push((*im, si.clone()));
            s_ip.push((*im, si));
        }
        let sa_res = self.synth_term(locals, arg_ty, None);
        let sa = match sa_res {
            Ok(v) => v,
            Err(e) => {
                locals.truncate(base_n);
                return Err(e);
            }
        };
        locals.push((mult, sa.clone()));
        let sr_res = self.synth_term(locals, ret_ty, None);
        locals.truncate(base_n);
        let sr = sr_res?;
        let mut fn_ty = Term::pi(mult, sa.clone(), sr.clone());
        for (im, ity) in s_ip.iter().rev() {
            fn_ty = Term::pi(*im, ity.clone(), fn_ty);
        }
        locals.push((Usage::Many, fn_ty));
        for (j, (im, ity)) in s_ip.iter().enumerate() {
            locals.push((*im, ity.shift(1, j)));
        }
        locals.push((mult, sa.shift(1, q)));
        let exp_b = sr.shift(1, q + 1);
        let sb = self.synth_term(locals, body, Some(&exp_b));
        locals.truncate(base_n);
        Ok(Term::Rec {
            mult,
            index_params: s_ip,
            arg_ty: Box::new(sa),
            ret_ty: Box::new(sr),
            body: Box::new(sb?),
        })
    }

    #[inline(never)]
    fn synth_match_scrut_info(
        &self,
        locals: &[(Usage, Term)],
        s_scrut: &Term,
    ) -> Option<(bool, InductiveDecl, Vec<Term>)> {
        let t = infer_with_locals(self.env, locals, s_scrut).ok()?;
        let w = whnf(self.env, &t, WHNF_FUEL).ok()?;
        let (is_borrowed, inner) = match &w {
            Term::BorrowTy(b) => (true, whnf(self.env, b, WHNF_FUEL).ok()?),
            _ => (false, w),
        };
        match &inner {
            Term::DataTy { name, args } => {
                let decl = self.env.get_inductive(name)?.clone();
                Some((is_borrowed, decl, args.clone()))
            }
            _ => None,
        }
    }

    #[inline(never)]
    fn synth_match(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        scrutinee: &ObjTerm,
        motive_arity: usize,
        ret_ty: &ObjTerm,
        arms: &[ObjMatchArm],
    ) -> Result<Term, ObjError> {
        let s_scrut = self.synth_term(locals, scrutinee, None)?;
        let scrut_info = self.synth_match_scrut_info(locals, &s_scrut);
        let s_ret_ty = if motive_arity == 0 {
            self.synth_term(locals, ret_ty, None)?
        } else {
            let base_n = locals.len();
            if let Some((is_borrowed, ref decl, ref all_args)) = scrut_info
                && all_args.len() == decl.params.len() + decl.indices.len()
                && motive_arity == decl.indices.len() + 1
            {
                let type_args = &all_args[..decl.params.len()];
                let q = decl.indices.len();
                for (j, (_, ity)) in decl.indices.iter().enumerate() {
                    let inst =
                        try_subst_params_under_binders(ity, type_args, j, &mut self.subst_budget)
                            .map_err(ObjError::ResourceLimitExceeded)?;
                    locals.push((Usage::Zero, inst));
                }
                let mut margs: Vec<Term> =
                    type_args.iter().map(|a| a.shift(q as isize, 0)).collect();
                for j in (0..q).rev() {
                    margs.push(Term::Var(j));
                }
                let dt = Term::DataTy {
                    name: decl.name.clone(),
                    args: margs,
                };
                locals.push((
                    Usage::Zero,
                    if is_borrowed { Term::borrow_ty(dt) } else { dt },
                ));
            } else {
                for _ in 0..motive_arity {
                    locals.push((Usage::Zero, Term::UnitTy));
                }
            }
            let r = self.synth_term(locals, ret_ty, None);
            locals.truncate(base_n);
            r?
        };
        let mut s_arms = Vec::with_capacity(arms.len());
        for arm in arms {
            let base_n = locals.len();
            let (pushed, exp_body) = if let Some((is_borrowed, ref decl, ref all_args)) = scrut_info
                && all_args.len() == decl.params.len() + decl.indices.len()
                && let Some(ctor) = decl.ctors.get(arm.ctor_idx)
                && ctor.fields.len() == arm.field_count
            {
                let type_args = &all_args[..decl.params.len()];
                for (fi, (fm, fty)) in ctor.fields.iter().enumerate() {
                    let inst =
                        try_subst_params_under_binders(fty, type_args, fi, &mut self.subst_budget)
                            .map_err(ObjError::ResourceLimitExceeded)?;
                    let (bind_u, bind_ty) = if is_borrowed && *fm != Usage::Zero {
                        if !is_copyable_type_with_locals(self.env, locals, &inst) {
                            (Usage::Many, Term::borrow_ty(inst))
                        } else {
                            (Usage::Many, inst)
                        }
                    } else {
                        (*fm, inst)
                    };
                    locals.push((bind_u, bind_ty));
                }
                let fk = arm.field_count as isize;
                let exp_b = if motive_arity == 0 {
                    s_ret_ty.shift(fk, 0)
                } else {
                    let mut mvals = Vec::with_capacity(decl.indices.len() + 1);
                    for ridx in &ctor.ret_indices {
                        mvals.push(
                            try_subst_params_under_binders(
                                ridx,
                                type_args,
                                arm.field_count,
                                &mut self.subst_budget,
                            )
                            .map_err(ObjError::ResourceLimitExceeded)?,
                        );
                    }
                    let ctor_val = Term::Ctor {
                        data_name: decl.name.clone(),
                        ctor_idx: arm.ctor_idx,
                        type_args: type_args.iter().map(|a| a.shift(fk, 0)).collect(),
                        fields: (0..arm.field_count).rev().map(Term::Var).collect(),
                    };
                    mvals.push(ctor_val);
                    let ret_sh = s_ret_ty.shift(fk, decl.indices.len() + 1);
                    self.subst_params_bounded(&ret_sh, &mvals)?
                };
                (ctor.fields.len(), Some(exp_b))
            } else {
                (0, None)
            };
            let sb = if pushed == arm.field_count {
                self.synth_term(locals, &arm.body, exp_body.as_ref())
            } else {
                for _ in 0..arm.field_count {
                    locals.push((Usage::Many, Term::UnitTy));
                }
                self.synth_term(locals, &arm.body, None)
            };
            locals.truncate(base_n);
            s_arms.push(MatchArm {
                ctor_idx: arm.ctor_idx,
                field_count: arm.field_count,
                body: sb?,
            });
        }
        Ok(Term::Match {
            scrutinee: Box::new(s_scrut),
            motive_arity,
            ret_ty: Box::new(s_ret_ty),
            arms: s_arms,
        })
    }

    #[inline(never)]
    fn synth_ctor_no_data(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        sp: &SlotPath,
        ctor_idx: usize,
        type_args: &[ObjTerm],
        fields: &[ObjTerm],
    ) -> Result<Term, ObjError> {
        let mut s_ta = Vec::with_capacity(type_args.len());
        for ta in type_args {
            s_ta.push(self.synth_term(locals, ta, None)?);
        }
        let mut s_fields = Vec::with_capacity(fields.len());
        let s_info = self.structs.get(sp);
        for (i, f) in fields.iter().enumerate() {
            let exp_f = s_info.and_then(|si| si.fields.get(i)).map(|(_, ty)| ty);
            s_fields.push(self.synth_term(locals, f, exp_f)?);
        }
        Ok(Term::Ctor {
            data_name: sp.env_symbol(),
            ctor_idx,
            type_args: s_ta,
            fields: s_fields,
        })
    }

    #[inline(never)]
    fn synth_ctor_explicit(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        data_name: &str,
        ctor_idx: usize,
        info: &ResolvedDataInfo,
        eff_ta: &[ObjTerm],
        fields: &[ObjTerm],
    ) -> Result<Term, ObjError> {
        // Synthesize any nested `(:auto ...)` / `:_` / nominal `:proj` inside explicit `type_args` (`R3-S2-09`)!
        let mut s_ta = Vec::with_capacity(eff_ta.len());
        for (i, ta) in eff_ta.iter().enumerate() {
            let exp_pta = match info.params.get(i) {
                Some((_, pty)) => Some(self.subst_params_bounded(pty, &s_ta[..i])?),
                None => None,
            };
            s_ta.push(self.synth_term(locals, ta, exp_pta.as_ref())?);
        }
        let mut s_fields = Vec::with_capacity(fields.len());
        let mut env_vals = s_ta.clone();
        let ctor: Option<&CtorDecl> = info.ctors.get(ctor_idx);
        for (i, f) in fields.iter().enumerate() {
            let exp_f = match ctor.and_then(|c| c.fields.get(i)) {
                Some((_, fty)) => Some(self.subst_params_bounded(fty, &env_vals)?),
                None => None,
            };
            let sf = self.synth_term(locals, f, exp_f.as_ref())?;
            env_vals.push(sf.clone());
            s_fields.push(sf);
        }
        Ok(Term::Ctor {
            data_name: data_name.to_string(),
            ctor_idx,
            type_args: s_ta,
            fields: s_fields,
        })
    }

    #[inline(never)]
    fn finalize_ctor_metas(
        &mut self,
        locals: &[(Usage, Term)],
        data_name: &str,
        meta_ids: &[(usize, Term)],
        pat_ta: &[Term],
        sols: &mut BTreeMap<usize, Term>,
    ) -> Result<Vec<Term>, ObjError> {
        for (id, mty) in meta_ids {
            if !sols.contains_key(id) {
                let resolved_mty = self.subst_metas_bounded(mty, sols)?;
                if let Some(pf) = self.try_auto_proof(locals, &resolved_mty)? {
                    sols.insert(*id, pf);
                } else {
                    return Err(self.err(format!(
                        "could not infer type argument for `:ctor {data_name}`"
                    )));
                }
            }
        }
        pat_ta
            .iter()
            .map(|t| self.subst_metas_bounded(t, sols))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn synth_ctor_infer(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        data_name: &str,
        ctor_idx: usize,
        info: &ResolvedDataInfo,
        eff_ta: &[ObjTerm],
        fields: &[ObjTerm],
        expected: Option<&Term>,
    ) -> Result<Term, ObjError> {
        let mut meta_ids: Vec<(usize, Term)> = Vec::new();
        let mut pat_ta: Vec<Term> = Vec::with_capacity(eff_ta.len());
        for (i, ta) in eff_ta.iter().enumerate() {
            if matches!(ta, ObjTerm::Infer) {
                let (id, m) = self.fresh_meta();
                let pty = match info.params.get(i) {
                    Some((_, t)) => self.subst_params_bounded(t, &pat_ta[..i])?,
                    None => Term::type_u(0),
                };
                meta_ids.push((id, pty));
                pat_ta.push(m);
            } else {
                pat_ta.push(self.synth_term(locals, ta, None)?);
            }
        }

        let mut sols: BTreeMap<usize, Term> = BTreeMap::new();
        if let Some(exp) = expected {
            if info.indices.is_empty() {
                let pat_ret = Term::DataTy {
                    name: data_name.to_string(),
                    args: pat_ta.clone(),
                };
                self.unify(locals, &pat_ret, exp, 0, &mut sols)?;
            } else if let Ok(Term::DataTy { ref name, ref args }) = whnf(self.env, exp, WHNF_FUEL)
                && name == data_name
                && args.len() == pat_ta.len() + info.indices.len()
            {
                for (p_arg, e_arg) in pat_ta.iter().zip(&args[..pat_ta.len()]) {
                    self.unify(locals, p_arg, e_arg, 0, &mut sols)?;
                }
            }
        }

        let mut s_fields = Vec::with_capacity(fields.len());
        let mut env_vals = pat_ta.clone();
        let ctor = info.ctors.get(ctor_idx);
        for (i, f) in fields.iter().enumerate() {
            let exp_pat = match ctor.and_then(|c| c.fields.get(i)) {
                Some((_, fty)) => {
                    let t = self.subst_params_bounded(fty, &env_vals)?;
                    Some(self.subst_metas_bounded(&t, &sols)?)
                }
                None => None,
            };
            let exp_clean = exp_pat.as_ref().filter(|t| !contains_meta(t));
            let sf = self.synth_term(locals, f, exp_clean)?;
            if let Some(ep) = &exp_pat
                && let Ok(got_ty) = infer_with_locals(self.env, locals, &sf)
            {
                self.unify(locals, ep, &got_ty, 0, &mut sols)?;
            }
            env_vals.push(sf.clone());
            s_fields.push(sf);
        }

        let final_ta =
            self.finalize_ctor_metas(locals, data_name, &meta_ids, &pat_ta, &mut sols)?;
        Ok(Term::Ctor {
            data_name: data_name.to_string(),
            ctor_idx,
            type_args: final_ta,
            fields: s_fields,
        })
    }

    #[inline(never)]
    fn synth_ctor(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        data: &SchemaRef,
        ctor: &ObjCtorRef,
        type_args: &[ObjTerm],
        fields: &[ObjTerm],
        expected: Option<&Term>,
    ) -> Result<Term, ObjError> {
        let SchemaRef::Final { depth: 0, path } = data else {
            return Err(ObjError::EnvelopeDecode(format!(
                "unlowered Ctor SchemaRef in Phase 5.5: {data:?}"
            )));
        };
        let ObjCtorRef::ByIdx(ctor_idx) = *ctor else {
            return Err(ObjError::UnknownCtor {
                data: path.clone(),
                ctor: format!("{ctor:?}"),
            });
        };
        let Some(info) = self.data.get(path) else {
            return self.synth_ctor_no_data(locals, path, ctor_idx, type_args, fields);
        };
        let data_name = path.env_symbol();
        let eff_ta: Vec<ObjTerm> = if type_args.is_empty() && !info.params.is_empty() {
            vec![ObjTerm::Infer; info.params.len()]
        } else {
            type_args.to_vec()
        };
        let has_infer = eff_ta.iter().any(|t| matches!(t, ObjTerm::Infer));
        if !has_infer {
            self.synth_ctor_explicit(locals, &data_name, ctor_idx, info, &eff_ta, fields)
        } else {
            self.synth_ctor_infer(
                locals, &data_name, ctor_idx, info, &eff_ta, fields, expected,
            )
        }
    }

    #[inline(never)]
    fn synth_app_plain(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        s_head: Term,
        raw_args: &[&ObjTerm],
    ) -> Result<Term, ObjError> {
        let mut cur_ty = infer_with_locals(self.env, locals, &s_head).ok();
        let mut out = s_head;
        for a in raw_args {
            let param_exp = match cur_ty.as_ref() {
                Some(Term::Pi { param_ty, .. }) => Some((**param_ty).clone()),
                Some(t) => match whnf(self.env, t, WHNF_FUEL).ok() {
                    Some(Term::Pi { ref param_ty, .. }) => Some((**param_ty).clone()),
                    _ => None,
                },
                None => None,
            };
            let sa = self.synth_term(locals, a, param_exp.as_ref())?;
            cur_ty = match cur_ty {
                Some(Term::Pi { ref body_ty, .. }) => Some(self.subst_top_bounded(body_ty, &sa)?),
                Some(t) => match whnf(self.env, &t, WHNF_FUEL).ok() {
                    Some(Term::Pi { ref body_ty, .. }) => {
                        Some(self.subst_top_bounded(body_ty, &sa)?)
                    }
                    _ => None,
                },
                None => None,
            };
            out = Term::app(out, sa);
        }
        Ok(out)
    }

    #[inline(never)]
    fn build_auto_eff_args(
        &mut self,
        head_ty: &Term,
        raw_args: &[&ObjTerm],
        expected: Option<&Term>,
    ) -> Result<Vec<ObjTerm>, ObjError> {
        let mut eff_args: Vec<ObjTerm> = Vec::new();
        let mut probe_ty = head_ty.clone();
        let mut exp_idx = 0usize;
        let mut inserted_implicits = 0usize;
        while exp_idx < raw_args.len() {
            let w = whnf(self.env, &probe_ty, WHNF_FUEL)
                .map_err(|e| self.err(format!("whnf failed during `:auto`: {e}")))?;
            let Term::Pi { mult, body_ty, .. } = &w else {
                return Err(self.err(format!(
                    "`:auto` callee expects fewer arguments (got {} explicit)",
                    raw_args.len()
                )));
            };
            if *mult == Usage::Zero {
                inserted_implicits += 1;
                if inserted_implicits > MAX_AUTO_IMPLICITS {
                    return Err(self.err(format!(
                        "`:auto` exceeded max implicit binder count ({MAX_AUTO_IMPLICITS})"
                    )));
                }
                let (_, dummy_meta) = self.fresh_meta();
                eff_args.push(ObjTerm::Infer);
                probe_ty = self.subst_top_bounded(body_ty, &dummy_meta)?;
            } else {
                let probe_arg = match obj_term_to_kernel(raw_args[exp_idx], self.slot) {
                    Ok(k) => k,
                    Err(_) => self.fresh_meta().1,
                };
                eff_args.push(raw_args[exp_idx].clone());
                probe_ty = self.subst_top_bounded(body_ty, &probe_arg)?;
                exp_idx += 1;
            }
        }
        // Also insert trailing `Usage::Zero` binders (e.g. proof obligations `~pf : Eq ...`)
        // unless the expected type itself expects a `Usage::Zero` `Pi`!
        let exp_wants_zero_pi = expected
            .and_then(|e| whnf(self.env, e, WHNF_FUEL).ok())
            .is_some_and(|w| {
                matches!(
                    w,
                    Term::Pi {
                        mult: Usage::Zero,
                        ..
                    }
                )
            });
        if !exp_wants_zero_pi {
            while let Ok(w) = whnf(self.env, &probe_ty, WHNF_FUEL) {
                let Term::Pi {
                    mult: Usage::Zero,
                    body_ty,
                    ..
                } = &w
                else {
                    break;
                };
                inserted_implicits += 1;
                if inserted_implicits > MAX_AUTO_IMPLICITS {
                    return Err(self.err(format!(
                        "`:auto` exceeded max trailing implicit binder count ({MAX_AUTO_IMPLICITS})"
                    )));
                }
                let (_, dummy_meta) = self.fresh_meta();
                eff_args.push(ObjTerm::Infer);
                probe_ty = self.subst_top_bounded(body_ty, &dummy_meta)?;
            }
        }
        Ok(eff_args)
    }

    #[inline(never)]
    fn finalize_app_metas(
        &mut self,
        locals: &[(Usage, Term)],
        s_head: Term,
        metas: &[(usize, Term)],
        built_args: Vec<(Option<(ObjTerm, Term)>, Term)>,
        sols: &mut BTreeMap<usize, Term>,
    ) -> Result<Term, ObjError> {
        // Re-solve proof metas (`Eq` via `def_eq` -> `Refl`, `IsFlat` -> `FlatProof`) in order!
        for (id, raw_mty) in metas {
            if !sols.contains_key(id) {
                let resolved_mty = self.subst_metas_bounded(raw_mty, sols)?;
                if contains_meta(&resolved_mty) {
                    return Err(self.err(format!(
                        "unsolved implicit argument ?{id} (dependent type still has unsolved metas: {resolved_mty:?})"
                    )));
                }
                if let Some(pf) = self.try_auto_proof(locals, &resolved_mty)? {
                    sols.insert(*id, pf);
                } else {
                    return Err(self.err(format!(
                        "could not synthesize implicit argument ?{id} of type {resolved_mty:?}"
                    )));
                }
            }
        }
        let mut out = s_head;
        for (_, a) in built_args {
            out = Term::app(out, self.subst_metas_bounded(&a, sols)?);
        }
        Ok(out)
    }

    #[inline(never)]
    fn synth_app_pass2(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        built_args: &mut [(Option<(ObjTerm, Term)>, Term)],
        sols: &mut BTreeMap<usize, Term>,
    ) -> Result<(), ObjError> {
        for (deferred, slot_arg) in built_args {
            if let Some((raw_arg, raw_pty)) = deferred.take() {
                let exp_p = self.subst_metas_bounded(&raw_pty, sols)?;
                let exp_clean = (!contains_meta(&exp_p)).then_some(&exp_p);
                let sa = self.synth_term(locals, &raw_arg, exp_clean)?;
                if let Ok(got_ty) = infer_with_locals(self.env, locals, &sa) {
                    self.unify(locals, &exp_p, &got_ty, 0, sols)?;
                }
                if let Some(pid) = parse_meta(slot_arg) {
                    sols.insert(pid, sa.clone());
                }
                *slot_arg = sa;
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn synth_app_next_pi(
        &mut self,
        cur_ty: &Term,
        sols: &BTreeMap<usize, Term>,
    ) -> Result<(Usage, Term, Term), ObjError> {
        let cur_sub = self.subst_metas_bounded(cur_ty, sols)?;
        let w = whnf(self.env, &cur_sub, WHNF_FUEL)
            .map_err(|e| self.err(format!("whnf failed in application: {e}")))?;
        let Term::Pi {
            mult,
            param_ty,
            body_ty,
            ..
        } = &w
        else {
            return Err(self.err(format!(
                "expected Pi while synthesizing implicit args, got {w:?}"
            )));
        };
        Ok((*mult, (**param_ty).clone(), (**body_ty).clone()))
    }

    #[inline(never)]
    fn synth_app_infer(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        s_head: Term,
        is_auto: bool,
        raw_args: &[&ObjTerm],
        expected: Option<&Term>,
    ) -> Result<Term, ObjError> {
        let head_ty = infer_with_locals(self.env, locals, &s_head).map_err(|e| {
            self.err(format!(
                "cannot infer callee type for implicit synthesis: {e}"
            ))
        })?;
        let eff_args = if is_auto {
            self.build_auto_eff_args(&head_ty, raw_args, expected)?
        } else {
            raw_args.iter().map(|a| (*a).clone()).collect()
        };

        let mut cur_ty = head_ty;
        let mut sols: BTreeMap<usize, Term> = BTreeMap::new();
        let mut metas: Vec<(usize, Term)> = Vec::new();
        let mut built_args: Vec<(Option<(ObjTerm, Term)>, Term)> =
            Vec::with_capacity(eff_args.len());

        for arg in &eff_args {
            let (mult, param_ty, body_ty) = self.synth_app_next_pi(&cur_ty, &sols)?;
            if matches!(arg, ObjTerm::Infer) {
                if mult != Usage::Zero {
                    return Err(
                        self.err("`:_` / `:auto` can only synthesize `0`-erased (`~`) parameters")
                    );
                }
                let (id, m) = self.fresh_meta();
                metas.push((id, param_ty));
                built_args.push((None, m.clone()));
                cur_ty = self.subst_top_bounded(&body_ty, &m)?;
            } else {
                let p_sub = self.subst_metas_bounded(&param_ty, &sols)?;
                let p_has_meta = contains_meta(&p_sub);
                let exp_arg = (!p_has_meta).then_some(&p_sub);
                match self.synth_term(locals, arg, exp_arg) {
                    Ok(sa) => {
                        if let Ok(got_ty) = infer_with_locals(self.env, locals, &sa) {
                            self.unify(locals, &p_sub, &got_ty, 0, &mut sols)?;
                        }
                        built_args.push((None, sa.clone()));
                        cur_ty = self.subst_top_bounded(&body_ty, &sa)?;
                    }
                    Err(_) if p_has_meta => {
                        let (_, placeholder) = self.fresh_meta();
                        built_args.push((Some((arg.clone(), param_ty)), placeholder.clone()));
                        cur_ty = self.subst_top_bounded(&body_ty, &placeholder)?;
                    }
                    Err(e) => return Err(e),
                }
            }
        }

        if let Some(exp) = expected {
            let ret_sub = self.subst_metas_bounded(&cur_ty, &sols)?;
            self.unify(locals, &ret_sub, exp, 0, &mut sols)?;
        }

        self.synth_app_pass2(locals, &mut built_args, &mut sols)?;
        let out = self.finalize_app_metas(locals, s_head, &metas, built_args, &mut sols)?;
        if let Some(exp) = expected {
            let final_got = self.subst_metas_bounded(&cur_ty, &sols)?;
            if !contains_meta(&final_got)
                && !contains_meta(exp)
                && !def_eq_with_locals(self.env, locals, &final_got, exp).unwrap_or(false)
                && let Some(coerced) = crate::abelian::try_coerce_via_eq_subst_budgeted(
                    self.env,
                    locals,
                    &out,
                    &final_got,
                    exp,
                    &mut self.subst_budget,
                )
            {
                crate::abelian::insert_used_proof_builtins(self.env, &coerced);
                return Ok(coerced);
            }
        }
        Ok(out)
    }

    #[inline(never)]
    fn synth_auto(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        callee: &ObjTerm,
        args: &[ObjTerm],
        expected: Option<&Term>,
    ) -> Result<Term, ObjError> {
        let s_head = self.synth_term(locals, callee, None)?;
        let raw_args: Vec<&ObjTerm> = args.iter().collect();
        self.synth_app_infer(locals, s_head, true, &raw_args, expected)
    }

    #[inline(never)]
    fn synth_app_spine(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        term: &ObjTerm,
        expected: Option<&Term>,
    ) -> Result<Term, ObjError> {
        let mut spine = Vec::new();
        let mut head = term;
        while let ObjTerm::App { fun, arg } = head {
            spine.push(arg.as_ref());
            head = fun.as_ref();
        }
        spine.reverse();

        let s_head = self.synth_term(locals, head, None)?;
        let has_infer = spine.iter().any(|a| matches!(a, ObjTerm::Infer));
        if !has_infer {
            self.synth_app_plain(locals, s_head, &spine)
        } else {
            self.synth_app_infer(locals, s_head, false, &spine, expected)
        }
    }

    fn try_auto_proof(
        &mut self,
        locals: &[(Usage, Term)],
        expected_ty: &Term,
    ) -> Result<Option<Term>, ObjError> {
        let w = whnf(self.env, expected_ty, WHNF_FUEL)
            .map_err(|e| self.err(format!("whnf failed during proof synthesis: {e}")))?;
        match &w {
            Term::Eq { ty, lhs, rhs } => {
                if def_eq_with_locals(self.env, locals, lhs, rhs).unwrap_or(false) {
                    Ok(Some(Term::refl((**ty).clone(), (**lhs).clone())))
                } else if let Some(pf) = crate::abelian::try_prove_eq_budgeted(
                    self.env,
                    locals,
                    ty,
                    lhs,
                    rhs,
                    &mut self.subst_budget,
                ) {
                    crate::abelian::insert_used_proof_builtins(self.env, &pf);
                    Ok(Some(pf))
                } else {
                    Ok(None)
                }
            }
            Term::IsFlat(inner) => {
                if is_flat_type(self.env, inner) {
                    Ok(Some(Term::flat_proof((**inner).clone())))
                } else {
                    Ok(None)
                }
            }
            _ => Ok(None),
        }
    }

    /// First-order structural unification of `pat` (containing `@meta:<id>`) against `tgt`
    /// at binder nesting `depth` relative to the metas' creation scope (step-bounded against
    /// exponential `2^N` doubling-alias DAGs, `R8-S2-05`).
    fn unify(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        pat: &Term,
        tgt: &Term,
        depth: usize,
        sols: &mut BTreeMap<usize, Term>,
    ) -> Result<(), ObjError> {
        let mut steps = 0usize;
        self.unify_rec(locals, pat, tgt, depth, 0, &mut steps, sols)
    }

    #[allow(clippy::too_many_arguments)]
    fn unify_rec(
        &mut self,
        locals: &mut Vec<(Usage, Term)>,
        pat: &Term,
        tgt: &Term,
        depth: usize,
        rec_depth: usize,
        steps: &mut usize,
        sols: &mut BTreeMap<usize, Term>,
    ) -> Result<(), ObjError> {
        if !contains_meta(pat) {
            return Ok(());
        }
        *steps += 1;
        if *steps > MAX_UNIFY_STEPS {
            return Err(self.err(format!(
                "implicit unification exceeded max step budget ({MAX_UNIFY_STEPS})"
            )));
        }
        if rec_depth >= MAX_UNIFY_DEPTH {
            return Err(self.err(format!(
                "implicit unification exceeded max recursion depth ({MAX_UNIFY_DEPTH})"
            )));
        }
        let outer_locals = &locals[..locals.len().saturating_sub(depth)];
        // Check `parse_meta(pat)` BEFORE substituting `sols` so conflicting solutions are checked!
        if let Some(id) = parse_meta(pat) {
            if let Some(unshifted) = unshift_free(tgt, depth) {
                if let Some(prev) = sols.get(&id) {
                    if !def_eq_with_locals(self.env, outer_locals, prev, &unshifted)
                        .unwrap_or(false)
                    {
                        return Err(self.err(format!(
                            "conflicting solutions for implicit ?{id}: {prev:?} vs {unshifted:?}"
                        )));
                    }
                } else if !contains_meta(&unshifted) {
                    sols.insert(id, unshifted);
                }
            }
            return Ok(());
        }

        let p_sub = try_subst_metas_at(pat, sols, depth, &mut self.subst_budget)
            .map_err(|msg| self.err(msg))?;
        let wp = whnf(self.env, &p_sub, WHNF_FUEL).unwrap_or(p_sub);
        if let Some(id) = parse_meta(&wp) {
            if let Some(unshifted) = unshift_free(tgt, depth) {
                if let Some(prev) = sols.get(&id) {
                    if !def_eq_with_locals(self.env, outer_locals, prev, &unshifted)
                        .unwrap_or(false)
                    {
                        return Err(self.err(format!(
                            "conflicting solutions for implicit ?{id}: {prev:?} vs {unshifted:?}"
                        )));
                    }
                } else if !contains_meta(&unshifted) {
                    sols.insert(id, unshifted);
                }
            }
            return Ok(());
        }
        let wt = whnf(self.env, tgt, WHNF_FUEL).unwrap_or_else(|_| tgt.clone());
        let next_rd = rec_depth + 1;

        match (&wp, &wt) {
            (Term::DataTy { name: n1, args: a1 }, Term::DataTy { name: n2, args: a2 })
                if n1 == n2 && a1.len() == a2.len() =>
            {
                for (x, y) in a1.iter().zip(a2.iter()) {
                    self.unify_rec(locals, x, y, depth, next_rd, steps, sols)?;
                }
            }
            (
                Term::ArrayTy {
                    len: l1,
                    elem_ty: e1,
                },
                Term::ArrayTy {
                    len: l2,
                    elem_ty: e2,
                },
            ) => {
                self.unify_rec(locals, l1, l2, depth, next_rd, steps, sols)?;
                self.unify_rec(locals, e1, e2, depth, next_rd, steps, sols)?;
            }
            (
                Term::Sigma {
                    fst_mult: m1,
                    fst_ty: f1,
                    snd_ty: s1,
                },
                Term::Sigma {
                    fst_mult: m2,
                    fst_ty: f2,
                    snd_ty: s2,
                },
            ) if m1 == m2 => {
                self.unify_rec(locals, f1, f2, depth, next_rd, steps, sols)?;
                locals.push((*m2, (**f2).clone()));
                let r = self.unify_rec(locals, s1, s2, depth + 1, next_rd, steps, sols);
                locals.pop();
                r?;
            }
            (
                Term::Pi {
                    mult: m1,
                    fn_mode: fm1,
                    param_ty: p1,
                    body_ty: b1,
                },
                Term::Pi {
                    mult: m2,
                    fn_mode: fm2,
                    param_ty: p2,
                    body_ty: b2,
                },
            ) if m1 == m2 && fm1 == fm2 => {
                self.unify_rec(locals, p1, p2, depth, next_rd, steps, sols)?;
                locals.push((*m2, (**p2).clone()));
                let r = self.unify_rec(locals, b1, b2, depth + 1, next_rd, steps, sols);
                locals.pop();
                r?;
            }
            (Term::LazyTy(a), Term::LazyTy(b))
            | (Term::IsFlat(a), Term::IsFlat(b))
            | (Term::BorrowTy(a), Term::BorrowTy(b)) => {
                self.unify_rec(locals, a, b, depth, next_rd, steps, sols)?;
            }
            (
                Term::Eq {
                    ty: t1,
                    lhs: l1,
                    rhs: r1,
                },
                Term::Eq {
                    ty: t2,
                    lhs: l2,
                    rhs: r2,
                },
            ) => {
                self.unify_rec(locals, t1, t2, depth, next_rd, steps, sols)?;
                self.unify_rec(locals, l1, l2, depth, next_rd, steps, sols)?;
                self.unify_rec(locals, r1, r2, depth, next_rd, steps, sols)?;
            }
            (Term::App { fun: f1, arg: a1 }, Term::App { fun: f2, arg: a2 }) => {
                self.unify_rec(locals, f1, f2, depth, next_rd, steps, sols)?;
                self.unify_rec(locals, a1, a2, depth, next_rd, steps, sols)?;
            }
            (Term::PrimOp { op: o1, args: a1 }, Term::PrimOp { op: o2, args: a2 })
                if o1 == o2 && a1.len() == a2.len() =>
            {
                for (x, y) in a1.iter().zip(a2.iter()) {
                    self.unify_rec(locals, x, y, depth, next_rd, steps, sols)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn parse_meta(t: &Term) -> Option<usize> {
    match t {
        Term::Global(GlobalKey::Meta(id)) => Some(*id as usize),
        _ => None,
    }
}

fn contains_meta(t: &Term) -> bool {
    let mut stack = vec![t];
    while let Some(cur) = stack.pop() {
        if parse_meta(cur).is_some() {
            return true;
        }
        let _ = cur.try_visit_children(&mut |_, c| {
            stack.push(c);
            Ok::<(), ()>(())
        });
    }
    false
}

/// Weighted node cost matching `glam-kernel` (`StrVal`/`BytesVal` cost `1 + len / 64`, `R12-S2-05`).
#[inline]
pub(crate) fn term_node_weight(cur: &Term) -> usize {
    match cur {
        Term::StrVal(s) => 1usize.saturating_add(s.len() / 64),
        Term::BytesVal(b) => 1usize.saturating_add(b.len() / 64),
        _ => 1,
    }
}

fn charge_term_nodes_bounded(t: &Term, budget: &mut usize) -> Result<(), String> {
    let mut stack = vec![t];
    while let Some(cur) = stack.pop() {
        let w = term_node_weight(cur);
        if w > *budget {
            return Err(format!(
                "implicit meta substitution exceeded node limit ({MAX_SYNTH_SUBST_NODES})"
            ));
        }
        *budget -= w;
        let _ = cur.try_visit_children(&mut |_, c| {
            stack.push(c);
            Ok::<(), ()>(())
        });
    }
    Ok(())
}

fn try_subst_metas(
    t: &Term,
    sols: &BTreeMap<usize, Term>,
    budget: &mut usize,
) -> Result<Term, String> {
    try_subst_metas_at(t, sols, 0, budget)
}

fn try_subst_metas_at(
    t: &Term,
    sols: &BTreeMap<usize, Term>,
    init_depth: usize,
    budget: &mut usize,
) -> Result<Term, String> {
    if sols.is_empty() {
        charge_term_nodes_bounded(t, budget)?;
        return Ok(t.clone());
    }
    // Iterative `O(1)`-stack + node-budgeted meta substitution (`R9-S2-03`).
    enum Op<'a> {
        Visit(&'a Term, usize),
        Build(&'a Term, usize),
    }
    let mut vals: Vec<Term> = Vec::new();
    let mut ops: Vec<Op<'_>> = vec![Op::Visit(t, init_depth)];
    let mut tmp: Vec<(usize, &Term)> = Vec::new();
    while let Some(op) = ops.pop() {
        match op {
            Op::Visit(cur, d) => {
                if let Some(id) = parse_meta(cur)
                    && let Some(sol) = sols.get(&id)
                {
                    charge_term_nodes_bounded(sol, budget)?;
                    vals.push(sol.shift(d as isize, 0));
                    continue;
                }
                let w = term_node_weight(cur);
                if w > *budget {
                    return Err(format!(
                        "implicit meta substitution exceeded node limit ({MAX_SYNTH_SUBST_NODES})"
                    ));
                }
                *budget -= w;
                if cur.is_leaf() {
                    vals.push(cur.clone());
                } else {
                    tmp.clear();
                    let _ = cur.try_visit_children(&mut |delta, c| {
                        tmp.push((d.saturating_add(delta), c));
                        Ok::<(), ()>(())
                    });
                    ops.push(Op::Build(cur, tmp.len()));
                    ops.extend(tmp.drain(..).rev().map(|(nd, c)| Op::Visit(c, nd)));
                }
            }
            Op::Build(cur, n) => {
                let start = vals.len() - n;
                let built = {
                    let mut it = vals.drain(start..);
                    cur.map_children(&mut |_, _| it.next().unwrap())
                };
                vals.push(built);
            }
        }
    }
    Ok(vals.pop().unwrap())
}

/// Unshift `term` out of `depth` inner binders if it does not reference any of them (`Var(0..depth)`).
fn unshift_free(term: &Term, depth: usize) -> Option<Term> {
    if depth == 0 {
        return Some(term.clone());
    }
    let mut stack = vec![(term, 0usize)];
    while let Some((cur, cutoff)) = stack.pop() {
        match cur {
            Term::Var(i) if *i >= cutoff && *i < cutoff + depth => return None,
            _ => {
                let _ = cur.try_visit_children(&mut |b, c| {
                    stack.push((c, cutoff + b));
                    Ok::<(), ()>(())
                });
            }
        }
    }
    Some(term.shift(-(depth as isize), 0))
}

/// Count weighted nodes in `term` (bounded by `limit`) and occurrences of `Var(0..target_k)` (`R10-S2-04`, `R12-S2-05`).
pub(crate) fn count_term_nodes_and_vars(
    term: &Term,
    target_k: usize,
    limit: usize,
) -> Result<(usize, Vec<usize>), String> {
    let mut nodes = 0usize;
    let mut hits = vec![0usize; target_k];
    let mut stack = vec![(term, 0usize)];
    while let Some((cur, d)) = stack.pop() {
        nodes = nodes.saturating_add(term_node_weight(cur));
        if nodes > limit {
            return Err(format!(
                "Phase 5.5 substitution exceeded node budget ({MAX_SYNTH_SUBST_NODES})"
            ));
        }
        if target_k > 0
            && let Term::Var(i) = cur
            && *i >= d
            && *i < d + target_k
        {
            hits[target_k - 1 - (*i - d)] += 1;
        }
        let _ = cur.try_visit_children(&mut |delta, c| {
            stack.push((c, d.saturating_add(delta)));
            Ok::<(), ()>(())
        });
    }
    Ok((nodes, hits))
}

fn try_subst_top(body: &Term, arg: &Term, budget: &mut usize) -> Result<Term, String> {
    let (bn, hits) = count_term_nodes_and_vars(body, 1, *budget)?;
    let out_nodes = if hits[0] > 0 {
        let (an, _) = count_term_nodes_and_vars(arg, 0, *budget)?;
        bn.saturating_add(hits[0].saturating_mul(an))
    } else {
        bn
    };
    if out_nodes > *budget {
        return Err(format!(
            "Phase 5.5 subst_top exceeded node budget ({MAX_SYNTH_SUBST_NODES})"
        ));
    }
    *budget -= out_nodes;
    Ok(body.subst_top(arg))
}

pub fn try_subst_params_under_binders(
    ty: &Term,
    args: &[Term],
    extra_binders: usize,
    budget: &mut usize,
) -> Result<Term, String> {
    if args.is_empty() {
        charge_term_nodes_bounded(ty, budget)?;
        return Ok(ty.clone());
    }
    if extra_binders == 0 {
        return try_subst_params(ty, args, budget);
    }
    let mut vals = Vec::with_capacity(args.len() + extra_binders);
    for a in args {
        vals.push(a.shift(extra_binders as isize, 0));
    }
    for j in (0..extra_binders).rev() {
        vals.push(Term::Var(j));
    }
    try_subst_params(ty, &vals, budget)
}

pub fn try_subst_params(ty: &Term, args: &[Term], budget: &mut usize) -> Result<Term, String> {
    if args.is_empty() {
        charge_term_nodes_bounded(ty, budget)?;
        return Ok(ty.clone());
    }
    let (tn, hits) = count_term_nodes_and_vars(ty, args.len(), *budget)?;
    let mut out_nodes = tn;
    for (arg, &h) in args.iter().zip(&hits) {
        if h > 0 {
            let (an, _) = count_term_nodes_and_vars(arg, 0, *budget)?;
            out_nodes = out_nodes.saturating_add(h.saturating_mul(an));
            if out_nodes > *budget {
                return Err(format!(
                    "Phase 5.5 subst_params exceeded node budget ({MAX_SYNTH_SUBST_NODES})"
                ));
            }
        }
    }
    if out_nodes > *budget {
        return Err(format!(
            "Phase 5.5 subst_params exceeded node budget ({MAX_SYNTH_SUBST_NODES})"
        ));
    }
    *budget -= out_nodes;
    Ok(subst_params(ty, args))
}

/// Simultaneous parameter substitution (`args[0]` = outermost `Var(k - 1)`,
/// `args[k - 1]` = innermost `Var(0)`) preventing De Bruijn capture across multi-param types (AUD-046).
fn subst_params(ty: &Term, args: &[Term]) -> Term {
    fn go(t: &Term, args: &[Term], cutoff: usize) -> Term {
        if matches!(t, Term::Let { .. }) {
            let mut frames = Vec::new();
            let mut cur = t;
            let mut c = cutoff;
            while let Term::Let {
                mult,
                ty,
                val,
                body,
            } = cur
            {
                frames.push((*mult, go(ty, args, c), go(val, args, c)));
                c += 1;
                cur = body;
            }
            let mut acc = go(cur, args, c);
            for (mult, ty, val) in frames.into_iter().rev() {
                acc = Term::let_in(mult, ty, val, acc);
            }
            return acc;
        }
        let k = args.len();
        match t {
            Term::Var(i) => {
                if *i < cutoff {
                    Term::Var(*i)
                } else if *i < cutoff + k {
                    let arg_idx = k - 1 - (*i - cutoff);
                    args[arg_idx].shift(cutoff as isize, 0)
                } else {
                    Term::Var(*i - k)
                }
            }
            _ => t.map_children(&mut |b, c| go(c, args, cutoff + b)),
        }
    }
    if args.is_empty() {
        ty.clone()
    } else {
        go(ty, args, 0)
    }
}

pub(crate) fn collect_term_globals(term: &Term, out: &mut BTreeSet<String>) {
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        match cur {
            Term::Global(GlobalKey::Slot(n)) => {
                out.insert(n.clone());
            }
            Term::Global(
                GlobalKey::Prior(_)
                | GlobalKey::Meta(_)
                | GlobalKey::Builtin(_)
                | GlobalKey::Layer { .. },
            ) => {}
            Term::DataTy { name, args } => {
                out.insert(name.clone());
                for a in args {
                    stack.push(a);
                }
            }
            Term::Ctor {
                data_name,
                type_args,
                fields,
                ..
            } => {
                out.insert(data_name.clone());
                for a in type_args {
                    stack.push(a);
                }
                for f in fields {
                    stack.push(f);
                }
            }
            _ => {
                let _ = cur.try_visit_children(&mut |_, c| {
                    stack.push(c);
                    Ok::<(), ()>(())
                });
            }
        }
    }
}
