//! High-level `GlamDb` operations: `$GLAM_HOME` resolution, `SpecNode` CAS persistence,
//! incremental checking/verification/mutation backed by `cache.sqlite`, semantic diffs,
//! pure artifact extraction, and 3-tier multi-agent OCC landing (`land_draft`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// Deterministic test-only rendezvous points inside `GlamDb::land_draft` (`Phase C2`).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OccHookPoint {
    FastForward,
    Tier1,
    Tier2,
}

#[cfg(test)]
type OccHookFn = Box<dyn Fn(OccHookPoint, usize)>;

#[cfg(test)]
thread_local! {
    static TEST_OCC_HOOK: std::cell::RefCell<Option<OccHookFn>> =
        std::cell::RefCell::new(None);
}

#[cfg(test)]
pub(crate) fn with_occ_hook<R>(
    hook: impl Fn(OccHookPoint, usize) + 'static,
    f: impl FnOnce() -> R,
) -> R {
    struct Reset(Option<OccHookFn>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_OCC_HOOK.with(|c| *c.borrow_mut() = self.0.take());
        }
    }
    let prev = TEST_OCC_HOOK.with(|c| c.borrow_mut().replace(Box::new(hook)));
    let _g = Reset(prev);
    f()
}

#[cfg(test)]
fn fire_occ_hook(pt: OccHookPoint, attempt: usize) {
    TEST_OCC_HOOK.with(|c| {
        if let Some(ref h) = *c.borrow() {
            h(pt, attempt);
        }
    });
}

use glam_eval::{Artifact, EvalConfig, EvalError, ObjectEvaluator, Value, std_eval_env};
use glam_hash::{
    ArtifactHash, CasEnvelope, ContentHash, Digest, FactHash, GoalHash, HashAlg, NodeKind, SpecHash,
};
use glam_kernel::{Env, GlobalKey, Term};
use glam_obj::{
    CheckCache, CheckReport, ClauseKind, MutantExpect, ObjTerm, ParentEdge, ReadDep,
    ResolvedObject, ResolvedSlot, SchemaRef, SlotBody, SlotClause, SlotPath, SlotRef, SpecDelta,
    SpecNode, SpecStore, blast_radius, check_object, eval_cone, parse_mutant_sexpr, resolve_object,
};
use glam_verify::{
    BuiltInSymbolicSolver, FnLogAddBug, LawMutant, LeanExportPackage, MutantOutcome, MutationCache,
    MutationReport, Pred, SolverBackend, VCSet, VerificationCondition, VerifyCache, VerifyFailure,
    VerifyOutcome, VerifyReport, build_fn_log_add, build_lean_export_package, is_vc_data_type,
    package_pcc_dir, parse_vc_spec, run_law_mutations, vc_set_from_value_with_obj, verify_vc_set,
    verify_vc_set_detailed,
};

use crate::backend::{CasSwapOutcome, SqliteBackend, StorageBackend, now_unix_s, to_verify_cert};
use crate::bundle::{
    CHECKER_VERSION, ExportSummary, ImportSummary, ProofImportMode,
    decode_and_import_bundle_with_refs, encode_bundle, validate_ref_target,
};
use crate::codec::{
    WitnessPayload, format_term_brief, pack_commit_envelope, pack_witness_envelope,
    unpack_commit_envelope,
};
use crate::error::DbError;
use crate::types::{
    CacheStats, CommitNode, DiscoveryRecord, FootprintSummary, RefEntry, RefKind, RemoteEntry,
    RemoteRefEntry, SemanticChangeKind, SemanticDiffEntry, StoredProofCert, VerificationStatus,
};

/// Resolve `$GLAM_HOME` directory: CLI `--home` > `$GLAM_HOME` env > `~/.glam`.
pub fn resolve_home_dir(cli_override: Option<&Path>) -> PathBuf {
    if let Some(p) = cli_override {
        return p.to_path_buf();
    }
    if let Ok(env_home) = std::env::var("GLAM_HOME")
        && !env_home.trim().is_empty()
    {
        return PathBuf::from(env_home);
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join(".glam");
    }
    PathBuf::from(".glam")
}

/// Hard step budget for untrusted `META.doc.*` / `META.view.*` evaluation.
pub const VIEW_EVAL_MAX_STEPS: usize = 200_000;

/// Maximum UTF-8 byte length stored per string field (`doc_summary`, `doc_tags`, `contract_repr`)
/// in `discovery_index` (`R20-HC-01`: prevents `StrConcat` doubling RAM/disk amplification).
const MAX_DISCOVERY_FIELD_BYTES: usize = 512;

/// Hard cap on total `discovery_index` rows inserted during a single bulk `import_bundle`
/// (`R20-HC-01`: bounds `O(R * M)` cache writes across up to `MAX_BUNDLE_REF_HINTS = 10_000` refs).
const MAX_IMPORT_DISCOVERY_ROWS: usize = 20_000;
/// Cap distinct specs resolved/evaluated for `discovery_index` in a single bulk import (`R1V-S5-02`).
const MAX_IMPORT_DISCOVERY_SPECS: usize = 64;
/// Cap total discovery eval calls across ALL specs in a single bulk import (`R1V-S5-02`).
const MAX_IMPORT_DISCOVERY_EVAL_CALLS: usize = MAX_DISCOVERY_EVAL_CALLS * 2;

/// Hard cap on `ObjectEvaluator::eval_slot` calls per commit while building `discovery_index`
/// (`R20-HC-01`: bounds CPU when a commit declares many expensive `*.META.doc.*` slots).
const MAX_DISCOVERY_EVAL_CALLS: usize = 128;

/// Hard step budget per individual `META.doc.*` evaluation inside `build_discovery_records`.
const DISCOVERY_EVAL_MAX_STEPS: usize = 50_000;

/// Hard step budget for `META.proof.*` / law-mutation evaluator invocations (`H2`).
pub const PROOF_EVAL_MAX_STEPS: usize = 2_000_000;

/// Standard QTT kernel environment including Phase 1 erased runtime primitives.
pub fn default_kernel_env() -> Env {
    std_eval_env()
}

/// Evaluate a single slot in `obj` using a single-threaded bounded `ObjectEvaluator`.
pub fn eval_slot_bounded(
    obj: &ResolvedObject,
    path: &SlotPath,
    max_steps: usize,
) -> Result<Value, EvalError> {
    let ev = ObjectEvaluator::new(
        obj.clone(),
        EvalConfig {
            max_steps,
            threads: 1,
            par_threshold: usize::MAX,
        },
    );
    ev.eval_slot(path)
}

/// Evaluate a string-valued slot live (with a bounded step budget), returning `None` if absent or non-`Str`.
pub fn eval_str_slot(obj: &ResolvedObject, path: &SlotPath) -> Option<String> {
    if !obj.slots.contains_key(path) {
        return None;
    }
    eval_slot_bounded(obj, path, VIEW_EVAL_MAX_STEPS)
        .ok()
        .and_then(Value::into_str)
}

/// Evaluate a `U64`-valued slot live (with a bounded step budget).
pub fn eval_u64_slot(obj: &ResolvedObject, path: &SlotPath) -> Option<u64> {
    if !obj.slots.contains_key(path) {
        return None;
    }
    match eval_slot_bounded(obj, path, VIEW_EVAL_MAX_STEPS) {
        Ok(v) => v.as_u64(),
        _ => None,
    }
}

/// Returns true iff `path` lies in the `META.doc.*` or `META.view.*` documentation/UI sandbox
/// (either at root `META.doc.*` or attached to any slot `<slot>.META.doc.*`).
pub fn is_doc_or_view_meta(path: &SlotPath) -> bool {
    for w in path.0.windows(2) {
        if w[0] == "META" && (w[1] == "doc" || w[1] == "view") {
            return true;
        }
    }
    false
}

/// Match `<prefix>.META.<category>.<name>` (including root `META.<category>.<name>`).
pub fn match_meta_slot(path: &SlotPath, category: &str) -> Option<(Vec<String>, String)> {
    let segs = &path.0;
    for i in 0..segs.len() {
        if segs[i] == "META"
            && segs.get(i + 1).map(String::as_str) == Some(category)
            && i + 2 < segs.len()
        {
            let prefix = segs[..i].to_vec();
            let rest = segs[i + 2..].join(".");
            return Some((prefix, rest));
        }
    }
    None
}

/// Evaluate all declarative `*.META.proof.*` slots on `obj` into a unified `VCSet`
/// (alongside any matching `*.META.tactic.*` guidance hints).
/// Evaluate one specific `*.META.proof.*` slot into `vcs` (and capture any sibling `*.META.tactic.*`).
pub fn collect_single_proof_slot_vcs(
    obj: &ResolvedObject,
    ev: &Arc<ObjectEvaluator>,
    path: &SlotPath,
    vcs: &mut VCSet,
    tactics: &mut BTreeMap<String, String>,
) -> Result<(), DbError> {
    let Some(slot) = obj.slots.get(path) else {
        return Err(DbError::ProofVerificationFailed {
            goal: path.to_dotted(),
            reason: format!("proof slot '{}' not found", path.to_dotted()),
        });
    };
    if let Some((prefix, name)) = match_meta_slot(path, "proof") {
        let mut tac_segs = prefix;
        tac_segs.push("META".into());
        tac_segs.push("tactic".into());
        tac_segs.extend(name.split('.').map(String::from));
        let tac_path = SlotPath(tac_segs);
        if obj.slots.contains_key(&tac_path)
            && let Ok(v) = ev.eval_slot(&tac_path)
            && let Some(tac_s) = v.into_str()
        {
            tactics.insert(path.to_dotted(), tac_s);
        }
    }

    // Reject verification if ANY unfulfilled `:abstract` axiom lies in this proof's transitive
    // dependency cone (prevents bogus abstract axioms from proving `1 == 2`, `R2-S5-01`)!
    if !obj.unfulfilled_abstracts.is_empty() {
        let deps = slot_transitive_deps(obj, path);
        let used_abstracts: Vec<String> = obj
            .unfulfilled_abstracts
            .iter()
            .filter(|a| deps.contains(*a))
            .map(SlotPath::to_dotted)
            .collect();
        if !used_abstracts.is_empty() {
            return Err(DbError::ProofVerificationFailed {
                goal: path.to_dotted(),
                reason: format!(
                    "proof depends on unfulfilled abstract axiom(s): {}",
                    used_abstracts.join(", ")
                ),
            });
        }
    }

    match slot {
        // Only actual proposition types (`Eq`, `IsFlat`) qualify as QTT proofs — NEVER bare
        // `Term::Prop` (which is the sort of propositions, so `(:Eq :U64 1 2) : :Prop` is a
        // statement, not a proof, `R2-S5-01`)!
        ResolvedSlot::Term {
            contract: Term::Eq { .. } | Term::IsFlat(..),
            ..
        } => {
            vcs.push(VerificationCondition::new(
                format!("qtt::{}", path.to_dotted()),
                vec![],
                Pred::True,
            ));
            Ok(())
        }
        ResolvedSlot::Term {
            contract: Term::DataTy { name, .. },
            ..
        } if is_vc_data_type(name) => {
            let val = ev
                .eval_slot(path)
                .map_err(|e| DbError::ProofVerificationFailed {
                    goal: path.to_dotted(),
                    reason: format!("failed evaluating typed VC proof slot: {e}"),
                })?;
            let parsed = vc_set_from_value_with_obj(obj, &val).map_err(|e| {
                DbError::ProofVerificationFailed {
                    goal: path.to_dotted(),
                    reason: e,
                }
            })?;
            for (_, vc) in parsed.iter() {
                vcs.push(vc.clone());
            }
            Ok(())
        }
        ResolvedSlot::Term {
            contract: Term::StrTy,
            ..
        } => {
            let val = ev
                .eval_slot(path)
                .map_err(|e| DbError::ProofVerificationFailed {
                    goal: path.to_dotted(),
                    reason: format!("failed evaluating proof spec: {e}"),
                })?;
            let Some(spec_src) = val.into_str() else {
                return Err(DbError::ProofVerificationFailed {
                    goal: path.to_dotted(),
                    reason: "proof slot did not evaluate to Str".into(),
                });
            };
            let parsed =
                parse_vc_spec(&spec_src).map_err(|e| DbError::ProofVerificationFailed {
                    goal: path.to_dotted(),
                    reason: e,
                })?;
            for (_, vc) in parsed.iter() {
                vcs.push(vc.clone());
            }
            Ok(())
        }
        _ => Err(DbError::ProofVerificationFailed {
            goal: path.to_dotted(),
            reason: "META.proof.* slot must have contract VC/VCList, Str, Eq, or IsFlat".into(),
        }),
    }
}

/// Evaluate all declarative `*.META.proof.*` slots on `obj` into a unified `VCSet`
/// (alongside any matching `*.META.tactic.*` guidance hints).
pub fn collect_object_vcs(
    obj: &ResolvedObject,
) -> Result<(VCSet, BTreeMap<String, String>, usize), DbError> {
    let ev = ObjectEvaluator::new(
        obj.clone(),
        EvalConfig {
            max_steps: PROOF_EVAL_MAX_STEPS,
            threads: 1,
            par_threshold: usize::MAX,
        },
    );
    let mut vcs = VCSet::new();
    let mut tactics = BTreeMap::new();
    let mut proof_slots = 0usize;

    for path in obj.slots.keys() {
        if match_meta_slot(path, "proof").is_none() {
            continue;
        }
        proof_slots += 1;
        collect_single_proof_slot_vcs(obj, &ev, path, &mut vcs, &mut tactics)?;
    }
    Ok((vcs, tactics, proof_slots))
}

/// Policy governing transactional `land_draft`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LandPolicy {
    /// Fail immediately if `target_head != base_commit` (strict git-style CAS only).
    StrictCas,
    /// Allow Tier 1 disjoint commutation, but refuse Tier 2 re-verification.
    Tier1Only,
    /// Full 3-tier OCC: Fast-Forward -> Tier 1 Commutation -> Tier 2 Incremental Re-Verify -> Tier 3 Conflict.
    AutoRebase,
}

impl LandPolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            LandPolicy::StrictCas => "strict-cas",
            LandPolicy::Tier1Only => "tier1",
            LandPolicy::AutoRebase => "auto-rebase",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "strict-cas" => Some(LandPolicy::StrictCas),
            "tier1" => Some(LandPolicy::Tier1Only),
            "auto-rebase" => Some(LandPolicy::AutoRebase),
            _ => None,
        }
    }
}

/// Structured 3-way conflict detail returned on a Tier 3 write-write collision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConflictDetail {
    pub path: SlotPath,
    pub base_repr: String,
    pub ours_repr: String,
    pub theirs_repr: String,
}

/// Result of landing a named draft into a target ref under 3-tier OCC.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LandOutcome {
    FastForward {
        new_commit: ContentHash,
    },
    Tier1Commuted {
        new_commit: ContentHash,
        rebased_onto: ContentHash,
        reused_proofs: bool,
    },
    Tier2Reverified {
        new_commit: ContentHash,
        rebased_onto: ContentHash,
        changed_deps: Vec<SlotPath>,
        rechecked_slots: usize,
    },
    Tier2VerificationFailed {
        target_head: ContentHash,
        changed_deps: Vec<SlotPath>,
        error: String,
    },
    Tier3WriteConflict {
        target_head: ContentHash,
        conflicting_paths: Vec<SlotPath>,
        details: Vec<ConflictDetail>,
    },
    StrictCasMismatch {
        expected: ContentHash,
        actual: ContentHash,
    },
}

/// Primary handle to a `$GLAM_HOME` code database.
pub struct GlamDb {
    backend: SqliteBackend,
}

impl GlamDb {
    pub fn open(home: impl AsRef<Path>) -> Result<Self, DbError> {
        Ok(Self {
            backend: SqliteBackend::open(home)?,
        })
    }

    pub fn home_dir(&self) -> &Path {
        self.backend.home_dir()
    }

    pub fn backend(&self) -> &SqliteBackend {
        &self.backend
    }

    /// Initialize default `main/head` and `user/head` roots if they do not already exist.
    pub fn init_defaults(&self) -> Result<(), DbError> {
        self.init_defaults_for("main", "user")
    }

    /// Initialize default `<project>/head` and `<user>/head` roots if they do not already exist.
    /// Uses atomic `cas_put_envelopes_and_swap_ref(..., None, ...)` so concurrent initializers
    /// never clobber an existing ref or leave orphan CAS envelopes (`R2V-S5-03`).
    pub fn init_defaults_for(&self, project: &str, user_profile: &str) -> Result<(), DbError> {
        if self.backend.get_ref(project, "head")?.is_none() {
            let empty_spec = SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::new(["META", "doc", "summary"]),
                    ClauseKind::Default {
                        contract: Some(ObjTerm::StrTy),
                        body: SlotBody::term(
                            ObjTerm::StrVal(format!("Empty glam assembly project ({project})")),
                            vec![],
                        ),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::new(["META", "doc", "tags"]),
                    ClauseKind::Default {
                        contract: Some(ObjTerm::StrTy),
                        body: SlotBody::term(ObjTerm::StrVal("init,empty".into()), vec![]),
                    },
                ));
            let spec_env = empty_spec.to_envelope(HashAlg::Blake3_256);
            let spec_cas = spec_env.content_hash();
            let now = now_unix_s();
            let commit_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![],
                    root_spec: spec_cas,
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "system".into(),
                    message: format!("Initialize empty {project} project"),
                    timestamp_s: now,
                },
                HashAlg::Blake3_256,
            );
            let commit_h = commit_env.content_hash();
            let _ = self.backend.cas_put_envelopes_and_swap_ref(
                &[spec_env, commit_env],
                None,
                &RefEntry {
                    project: project.into(),
                    ref_name: "head".into(),
                    kind: RefKind::Head,
                    commit_hash: commit_h,
                    base_commit: None,
                    change_id: None,
                    updated_at: now,
                },
            )?;
        }

        if self.backend.get_ref(user_profile, "head")?.is_none() {
            let user_spec = SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::new(["META", "doc", "summary"]),
                    ClauseKind::Introduce {
                        contract: ObjTerm::StrTy,
                        body: SlotBody::term(
                            ObjTerm::StrVal(format!(
                                "Personal glam CLI & viewer profile '{user_profile}' (never leaks into pure extraction)"
                            )),
                            vec![],
                        ),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::new(["conf", "view", "theme"]),
                    ClauseKind::Introduce {
                        contract: ObjTerm::StrTy,
                        body: SlotBody::term(ObjTerm::StrVal("dark".into()), vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::new(["conf", "view", "asm_regs"]),
                    ClauseKind::Introduce {
                        contract: ObjTerm::StrTy,
                        body: SlotBody::term(ObjTerm::StrVal("abi".into()), vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::new(["conf", "cli", "smoke"]),
                    ClauseKind::Introduce {
                        contract: ObjTerm::StrTy,
                        body: SlotBody::term(ObjTerm::StrVal("check;verify;mutate".into()), vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::new(["conf", "cli", "inspect"]),
                    ClauseKind::Introduce {
                        contract: ObjTerm::StrTy,
                        body: SlotBody::term(ObjTerm::StrVal("view;query slots".into()), vec![]),
                    },
                ));
            let spec_env = user_spec.to_envelope(HashAlg::Blake3_256);
            let spec_cas = spec_env.content_hash();
            let now = now_unix_s();
            let commit_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![],
                    root_spec: spec_cas,
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "system".into(),
                    message: format!("Initialize default user profile '{user_profile}'"),
                    timestamp_s: now,
                },
                HashAlg::Blake3_256,
            );
            let commit_h = commit_env.content_hash();
            let _ = self.backend.cas_put_envelopes_and_swap_ref(
                &[spec_env, commit_env],
                None,
                &RefEntry {
                    project: user_profile.into(),
                    ref_name: "head".into(),
                    kind: RefKind::Head,
                    commit_hash: commit_h,
                    base_commit: None,
                    change_id: None,
                    updated_at: now,
                },
            )?;
        }
        Ok(())
    }

    // =========================================================================
    // CAS Envelope & Spec Hydration
    // =========================================================================

    /// Store one `SpecNode` whose static parents are already stored in `durable.sqlite`.
    /// Because `SpecHash == CasEnvelope::content_hash()`, the returned `ContentHash` is
    /// identical to `spec.spec_hash().as_content_hash()`.
    pub fn put_single_spec(&self, spec: &SpecNode) -> Result<ContentHash, DbError> {
        let env = spec.to_envelope(HashAlg::Blake3_256);
        self.backend.put_envelope(&env)
    }

    /// Iteratively store an entire `SpecStore` closure rooted at `root` (leaf-first, zero stack overflow).
    pub fn put_spec_tree(&self, store: &SpecStore, root: SpecHash) -> Result<ContentHash, DbError> {
        let mut visited = HashSet::new();
        let mut stack: Vec<(SpecHash, bool)> = vec![(root.clone(), false)];
        while let Some((spec_h, expanded)) = stack.pop() {
            if expanded {
                if !self.backend.has_envelope(spec_h.as_content_hash())? {
                    let node = store
                        .get(&spec_h)
                        .ok_or_else(|| DbError::UnknownSpecHash(spec_h.clone()))?;
                    let env = node.to_envelope(spec_h.alg());
                    self.backend.put_envelope(&env)?;
                }
                continue;
            }
            if self.backend.has_envelope(spec_h.as_content_hash())?
                || !visited.insert(spec_h.clone())
            {
                continue;
            }
            let node = store
                .get(&spec_h)
                .ok_or_else(|| DbError::UnknownSpecHash(spec_h.clone()))?;
            stack.push((spec_h, true));
            let mut child_hashes = Vec::new();
            collect_static_spec_refs(node, &mut child_hashes);
            for ch in child_hashes.into_iter().rev() {
                if store.get(&ch).is_some() {
                    if !visited.contains(&ch) {
                        stack.push((ch, false));
                    }
                } else {
                    match self.backend.get_envelope(ch.as_content_hash())? {
                        Some(existing) if existing.kind == NodeKind::Spec => {}
                        Some(existing) => {
                            return Err(DbError::InvalidInput(format!(
                                "spec references {} envelope {} where Spec was required",
                                existing.kind.name(),
                                ch.as_content_hash()
                            )));
                        }
                        None => return Err(DbError::UnknownSpecHash(ch)),
                    }
                }
            }
        }
        Ok(root.into_content_hash())
    }

    /// Hydrate a `glam_obj::SpecStore` from `durable.sqlite` starting at `root_cas`.
    pub fn hydrate_spec_store(
        &self,
        root_cas: &ContentHash,
    ) -> Result<(SpecStore, SpecHash), DbError> {
        let mut store = SpecStore::new();
        let root_spec = self.hydrate_spec_into(root_cas, &mut store)?;
        Ok((store, root_spec))
    }

    /// Iteratively hydrate `root_cas` and all transitive `Spec` dependencies into `store`.
    pub fn hydrate_spec_into(
        &self,
        root_cas: &ContentHash,
        store: &mut SpecStore,
    ) -> Result<SpecHash, DbError> {
        let mut visited = HashSet::new();
        let mut stack: Vec<ContentHash> = vec![root_cas.clone()];
        while let Some(cas_h) = stack.pop() {
            let sh = SpecHash::from_content_hash(cas_h.clone());
            if store.get(&sh).is_some() || !visited.insert(cas_h.clone()) {
                continue;
            }
            let env = self
                .backend
                .get_envelope(&cas_h)?
                .ok_or_else(|| DbError::UnknownCasNode(cas_h.clone()))?;
            if env.kind != NodeKind::Spec {
                return Err(DbError::UnexpectedNodeKind {
                    expected: "spec",
                    found: env.kind.name(),
                });
            }
            for r in &env.refs {
                if !visited.contains(r)
                    && store.get(&SpecHash::from_content_hash(r.clone())).is_none()
                {
                    let child_env = self
                        .backend
                        .get_envelope(r)?
                        .ok_or_else(|| DbError::UnknownCasNode(r.clone()))?;
                    if child_env.kind == NodeKind::Spec {
                        stack.push(r.clone());
                    }
                }
            }
            let spec = SpecNode::from_envelope(&env)?;
            store.insert_with_hash(sh, spec);
        }
        Ok(SpecHash::from_content_hash(root_cas.clone()))
    }

    pub fn put_commit(&self, commit: &CommitNode) -> Result<ContentHash, DbError> {
        let env = pack_commit_envelope(commit, HashAlg::Blake3_256);
        self.backend.put_envelope(&env)
    }

    pub fn get_commit(&self, commit_hash: &ContentHash) -> Result<CommitNode, DbError> {
        let env = self
            .backend
            .get_envelope(commit_hash)?
            .ok_or_else(|| DbError::UnknownCasNode(commit_hash.clone()))?;
        unpack_commit_envelope(&env)
    }

    pub fn put_envelope_verified(
        &self,
        expected: Option<&ContentHash>,
        env: &CasEnvelope,
    ) -> Result<ContentHash, DbError> {
        let actual = env.content_hash();
        if let Some(exp) = expected
            && exp != &actual
        {
            return Err(DbError::CorruptEnvelope {
                expected: exp.clone(),
                actual,
            });
        }
        self.backend.put_envelope(env)
    }

    pub fn get_envelope(&self, hash: &ContentHash) -> Result<Option<CasEnvelope>, DbError> {
        self.backend.get_envelope(hash)
    }

    /// Resolve any CAS `ContentHash` (Commit envelope or Spec envelope)
    /// into `(root_spec_cas, optional_commit_hash)`.
    pub fn resolve_cas_to_spec(
        &self,
        hash: &ContentHash,
    ) -> Result<(ContentHash, Option<ContentHash>), DbError> {
        let env = self
            .backend
            .get_envelope(hash)?
            .ok_or_else(|| DbError::UnknownCasNode(hash.clone()))?;
        match env.kind {
            NodeKind::Commit => {
                let commit = self.get_commit(hash)?;
                Ok((commit.root_spec, Some(hash.clone())))
            }
            NodeKind::Spec => Ok((hash.clone(), None)),
            other => Err(DbError::UnexpectedNodeKind {
                expected: "commit or spec",
                found: other.name(),
            }),
        }
    }

    // =========================================================================
    // Projects, Refs & Drafts
    // =========================================================================

    /// Parse `<project>/<ref>` or `<ref>` (using `default_project`), or `@<hash>` directly.
    pub fn resolve_target(
        &self,
        default_project: &str,
        spec: Option<&str>,
    ) -> Result<(String, String, ContentHash), DbError> {
        let s = spec.unwrap_or("head");
        if let Some(raw_hash) = s.strip_prefix('@') {
            let h = ContentHash::parse(raw_hash)?;
            return Ok((default_project.to_string(), format!("@{raw_hash}"), h));
        }
        let (proj, rname) = if let Some((p, r)) = s.split_once('/') {
            // Careful: drafts can look like `wip/agent-1` under `default_project` if `p` isn't a project!
            if self.backend.get_ref(p, r)?.is_some() {
                (p.to_string(), r.to_string())
            } else if self.backend.get_ref(default_project, s)?.is_some() {
                (default_project.to_string(), s.to_string())
            } else {
                (p.to_string(), r.to_string())
            }
        } else {
            (default_project.to_string(), s.to_string())
        };
        let entry = self
            .backend
            .get_ref(&proj, &rname)?
            .ok_or(DbError::UnknownRef {
                project: proj.clone(),
                ref_name: rname.clone(),
            })?;
        Ok((proj, rname, entry.commit_hash))
    }

    /// Zero-parse verification that `root_spec` and every transitively referenced parent
    /// `Spec` envelope exists in `durable.sqlite` and has `NodeKind::Spec` (`R6-S5-L2`).
    fn validate_spec_closure(&self, root_spec: &ContentHash) -> Result<(), DbError> {
        let mut visited: HashSet<ContentHash> = HashSet::new();
        let mut stack: Vec<ContentHash> = vec![root_spec.clone()];
        while let Some(sh) = stack.pop() {
            if !visited.insert(sh.clone()) {
                continue;
            }
            let env = self
                .backend
                .get_envelope(&sh)?
                .ok_or_else(|| DbError::UnknownCasNode(sh.clone()))?;
            if env.kind != NodeKind::Spec {
                return Err(DbError::UnexpectedNodeKind {
                    expected: NodeKind::Spec.name(),
                    found: env.kind.name(),
                });
            }
            for r in env.refs {
                if !visited.contains(&r) {
                    stack.push(r);
                }
            }
        }
        Ok(())
    }

    pub fn create_project(
        &self,
        name: &str,
        from_commit: Option<ContentHash>,
    ) -> Result<ContentHash, DbError> {
        if self.backend.get_ref(name, "head")?.is_some() {
            return Err(DbError::InvalidInput(format!(
                "project '{name}' already exists"
            )));
        }
        let mut pending_envs: Vec<CasEnvelope> = Vec::new();
        let commit_h = if let Some(src) = from_commit {
            // Validate `from_commit` exists, is a valid `Commit`, and has a complete transitive
            // `NodeKind::Spec` closure (`R5-S5-L3`, `R6-S5-L2`).
            let env = self
                .backend
                .get_envelope(&src)?
                .ok_or_else(|| DbError::UnknownCasNode(src.clone()))?;
            if env.kind != NodeKind::Commit {
                return Err(DbError::UnexpectedNodeKind {
                    expected: NodeKind::Commit.name(),
                    found: env.kind.name(),
                });
            }
            let c = unpack_commit_envelope(&env)?;
            self.validate_spec_closure(&c.root_spec)?;
            src
        } else {
            // `R1H-HB-08`: build initial `Spec` and `Commit` envelopes in memory and commit them
            // atomically alongside the `(name, "head")` CAS swap so colliding `create_project`
            // calls leave zero orphan envelopes in `cas_nodes`.
            let empty_spec = SpecNode::new().with_clause(SlotClause::new(
                SlotPath::new(["META", "doc", "summary"]),
                ClauseKind::Default {
                    contract: Some(ObjTerm::StrTy),
                    body: SlotBody::term(
                        ObjTerm::StrVal(format!("glam assembly project '{name}'")),
                        vec![],
                    ),
                },
            ));
            let spec_env = empty_spec.to_envelope(HashAlg::Blake3_256);
            let spec_cas = spec_env.content_hash();
            let commit_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![],
                    root_spec: spec_cas,
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "user".into(),
                    message: format!("Create project {name}"),
                    timestamp_s: now_unix_s(),
                },
                HashAlg::Blake3_256,
            );
            let ch = commit_env.content_hash();
            pending_envs.push(spec_env);
            pending_envs.push(commit_env);
            ch
        };
        // `R12-S5-L2` & `R1H-HB-08`: atomically store initial envelopes (if any) and claim
        // `(name, "head")` with `cas_put_envelopes_and_swap_ref(..., None, ...)`.
        match self.backend.cas_put_envelopes_and_swap_ref(
            &pending_envs,
            None,
            &RefEntry {
                project: name.to_string(),
                ref_name: "head".into(),
                kind: RefKind::Head,
                commit_hash: commit_h.clone(),
                base_commit: None,
                change_id: None,
                updated_at: now_unix_s(),
            },
        )? {
            CasSwapOutcome::Swapped => Ok(commit_h),
            CasSwapOutcome::Mismatch { .. } => Err(DbError::InvalidInput(format!(
                "project '{name}' already exists"
            ))),
        }
    }

    pub fn open_draft(
        &self,
        project: &str,
        draft_name: &str,
        from_ref: &str,
    ) -> Result<RefEntry, DbError> {
        let base = self
            .backend
            .get_ref(project, from_ref)?
            .ok_or_else(|| DbError::UnknownRef {
                project: project.to_string(),
                ref_name: from_ref.to_string(),
            })?;
        let full_name = if draft_name.starts_with("wip/") {
            draft_name.to_string()
        } else {
            format!("wip/{draft_name}")
        };
        let entry = RefEntry {
            project: project.to_string(),
            ref_name: full_name,
            kind: RefKind::Draft,
            commit_hash: base.commit_hash.clone(),
            base_commit: Some(base.commit_hash),
            change_id: Some(format!("chg-{draft_name}-{}", now_unix_s())),
            updated_at: now_unix_s(),
        };
        // `R1H-HB-08`: atomically claim the draft ref with `cas_swap_ref(None, ...)` so
        // concurrent/duplicate `open_draft` never silently clobbers an existing draft ref.
        match self.backend.cas_swap_ref(None, &entry)? {
            CasSwapOutcome::Swapped => Ok(entry),
            CasSwapOutcome::Mismatch { .. } => Err(DbError::InvalidInput(format!(
                "draft '{}/{}' already exists",
                project, entry.ref_name
            ))),
        }
    }

    pub fn drop_draft(&self, project: &str, draft_name: &str) -> Result<bool, DbError> {
        let full_name = if draft_name.starts_with("wip/") {
            draft_name.to_string()
        } else {
            format!("wip/{draft_name}")
        };
        self.backend.delete_ref(project, &full_name)
    }

    // =========================================================================
    // Check, Verify, Mutate, Extract, Query, Diff
    // =========================================================================

    pub fn resolve_spec(&self, root_spec_cas: &ContentHash) -> Result<ResolvedObject, DbError> {
        let (mut store, root_sh) = self.hydrate_spec_store(root_spec_cas)?;
        Ok(resolve_object(&mut store, root_sh)?)
    }

    pub fn resolve_commit(&self, commit_hash: &ContentHash) -> Result<ResolvedObject, DbError> {
        let (root_spec, _) = self.resolve_cas_to_spec(commit_hash)?;
        self.resolve_spec(&root_spec)
    }

    /// Incrementally QTT-check `root_spec_cas` using persistent `typecheck_facts` in `cache.sqlite`
    /// and refresh `discovery_index` when `ref_name` is supplied.
    pub fn check_spec(
        &self,
        root_spec_cas: &ContentHash,
        project: &str,
        ref_name: Option<&str>,
    ) -> Result<CheckReport, DbError> {
        let (mut store, root_sh) = self.hydrate_spec_store(root_spec_cas)?;
        self.check_store_spec(&mut store, root_sh, project, ref_name)
    }

    /// Incrementally QTT-check an already-hydrated `(store, root_sh)` in memory using persistent
    /// `typecheck_facts` in `cache.sqlite` without touching `durable.sqlite` (`R20-HC-05`).
    fn check_store_spec(
        &self,
        store: &mut SpecStore,
        root_sh: SpecHash,
        project: &str,
        ref_name: Option<&str>,
    ) -> Result<CheckReport, DbError> {
        let mut cache = CheckCache::new();
        let existing_facts = self.backend.load_typecheck_facts()?;
        let existing_set: HashSet<FactHash> = existing_facts.iter().copied().collect();
        for f in existing_facts {
            cache.insert_fact(f);
        }

        let env = default_kernel_env();
        let report = check_object(store, &mut cache, &env, root_sh)?;

        for f in cache.iter_facts() {
            if !existing_set.contains(f) {
                self.backend.put_typecheck_fact(*f, project)?;
            }
        }
        if !report.hit_facts.is_empty() {
            self.backend.record_typecheck_hits(&report.hit_facts)?;
        }

        if let Some(rn) = ref_name {
            let records = build_discovery_records(project, rn, &report.resolved);
            self.backend
                .replace_discovery_records(project, rn, &records)?;
        }

        Ok(report)
    }

    /// Incrementally QTT-check `commit_hash` using persistent `typecheck_facts` in `cache.sqlite`
    /// and refresh `discovery_index` when `ref_name` is supplied.
    pub fn check_commit(
        &self,
        commit_hash: &ContentHash,
        project: &str,
        ref_name: Option<&str>,
    ) -> Result<CheckReport, DbError> {
        let (root_spec, _) = self.resolve_cas_to_spec(commit_hash)?;
        self.check_spec(&root_spec, project, ref_name)
    }

    /// Extract the resolved `abi.stack_align` value from an object (defaults to 16).
    pub fn resolved_stack_align(obj: &ResolvedObject) -> u64 {
        eval_u64_slot(obj, &SlotPath::new(["abi", "stack_align"])).unwrap_or(16)
    }

    /// Strictly resolve `abi.stack_align` for Hoare verification and law mutation:
    /// defaults to `16` ONLY when `abi.stack_align` is absent from `obj.slots`, and
    /// fails closed when present-but-abstract, non-`U64`, or failing evaluation (`R4-S5-06`).
    pub fn resolved_stack_align_checked(obj: &ResolvedObject) -> Result<u64, DbError> {
        let align_path = SlotPath::new(["abi", "stack_align"]);
        if !obj.slots.contains_key(&align_path) {
            return Ok(16);
        }
        match eval_slot_bounded(obj, &align_path, VIEW_EVAL_MAX_STEPS) {
            Ok(v) => v.as_u64().ok_or_else(|| DbError::ProofVerificationFailed {
                goal: "abi.stack_align".into(),
                reason: format!("abi.stack_align must evaluate to U64, got {v}"),
            }),
            Err(e) => Err(DbError::ProofVerificationFailed {
                goal: "abi.stack_align".into(),
                reason: format!("abi.stack_align evaluation failed: {e}"),
            }),
        }
    }

    /// QTT-check (cached) and evaluate any slot on `root_spec_cas` using `glam-eval`'s staged
    /// `ObjectEvaluator` (`R1H-HC-03`: never execute unchecked/ill-typed `ErasedIr` or AutoPar!).
    pub fn eval_spec_slot_in_project(
        &self,
        root_spec_cas: &ContentHash,
        project: &str,
        path: &SlotPath,
        cfg: EvalConfig,
    ) -> Result<Value, DbError> {
        let obj = self.check_spec(root_spec_cas, project, None)?.resolved;
        let ev = ObjectEvaluator::new(obj, cfg);
        ev.eval_slot(path)
            .map_err(|e| DbError::InvalidInput(format!("eval {}: {e}", path.to_dotted())))
    }

    /// Evaluate any slot on `root_spec_cas` using `glam-eval`'s staged `ObjectEvaluator` after
    /// cached QTT type-checking (`R1H-HC-03`).
    pub fn eval_spec_slot(
        &self,
        root_spec_cas: &ContentHash,
        path: &SlotPath,
        cfg: EvalConfig,
    ) -> Result<Value, DbError> {
        self.eval_spec_slot_in_project(root_spec_cas, "eval", path, cfg)
    }

    /// Evaluate any slot on `commit_hash` using `glam-eval`'s staged `ObjectEvaluator`.
    pub fn eval_commit_slot(
        &self,
        commit_hash: &ContentHash,
        path: &SlotPath,
        cfg: EvalConfig,
    ) -> Result<Value, DbError> {
        let (root_spec, _) = self.resolve_cas_to_spec(commit_hash)?;
        self.eval_spec_slot(&root_spec, path, cfg)
    }

    /// Collect the full `VCSet` (all `*.META.proof.*` obligations plus Scenario A `fn_log_add`
    /// Hoare VCs when present), `*.META.tactic.*` hints, and `stack_align` from an already
    /// QTT-checked `ResolvedObject` (`R20-HC-05`).
    fn collect_resolved_verification_bundle(
        obj: &ResolvedObject,
        require_proof_slots: bool,
    ) -> Result<(VCSet, BTreeMap<String, String>, u64), DbError> {
        let has_fn_log_add = obj.slots.contains_key(&SlotPath::single("fn_log_add"));
        let stack_align = if has_fn_log_add {
            Self::resolved_stack_align_checked(obj)?
        } else {
            Self::resolved_stack_align(obj)
        };

        let (mut all_vcs, tactics, proof_slot_count) = collect_object_vcs(obj)?;

        // If Scenario A's `fn_log_add` is present, also include its full branch/splice Hoare VCs.
        if has_fn_log_add {
            if !stack_align.is_power_of_two() || stack_align < 16 {
                return Err(DbError::ProofVerificationFailed {
                    goal: "abi.stack_align".into(),
                    reason: format!(
                        "abi.stack_align={stack_align} violates RV64I ABI (>= 16 and power of two)"
                    ),
                });
            }
            let (frag, _pool) = build_fn_log_add(stack_align, FnLogAddBug::None);
            for (_, vc) in frag.vcs.iter() {
                all_vcs.push(vc.clone());
            }
        } else if require_proof_slots && proof_slot_count == 0 {
            return Err(DbError::ProofVerificationFailed {
                goal: "META.proof.*".into(),
                reason: "object declares no *.META.proof.* slots to verify".into(),
            });
        }
        Ok((all_vcs, tactics, stack_align))
    }

    /// Collect the resolved object, full `VCSet` (all `*.META.proof.*` obligations plus
    /// Scenario A `fn_log_add` Hoare VCs when present), `*.META.tactic.*` hints, and `stack_align`.
    pub fn collect_spec_verification_bundle(
        &self,
        root_spec_cas: &ContentHash,
        project: &str,
        require_proof_slots: bool,
    ) -> Result<(ResolvedObject, VCSet, BTreeMap<String, String>, u64), DbError> {
        let obj = self.check_spec(root_spec_cas, project, None)?.resolved;
        let (all_vcs, tactics, stack_align) =
            Self::collect_resolved_verification_bundle(&obj, require_proof_slots)?;
        Ok((obj, all_vcs, tactics, stack_align))
    }

    /// Build an independent Lean 4.37.1 verification package (`HoareVCs.lean` + `ObjectTerms.lean` +
    /// `lean-toolchain` + `README.md`) for `root_spec_cas`.
    pub fn export_spec_lean_package(
        &self,
        root_spec_cas: &ContentHash,
        project: &str,
        ref_label: &str,
    ) -> Result<LeanExportPackage, DbError> {
        let (obj, all_vcs, _tactics, _align) =
            self.collect_spec_verification_bundle(root_spec_cas, project, false)?;
        Ok(build_lean_export_package(
            &obj,
            &all_vcs,
            project,
            ref_label,
            &root_spec_cas.to_uri_string(),
        ))
    }

    /// Verify all object-declared `*.META.proof.*` obligations (and Scenario A `fn_log_add`
    /// Hoare VCs when present) on an already QTT-checked `ResolvedObject`, backed by
    /// `cache.sqlite`.
    /// - When `local_only` is `true` (used by `land_draft` Tier 2, `R1H-HB-05`), `TrustedExternally`
    ///   certs are NOT seeded into `VerifyCache` and any `external:*` backend certificate is
    ///   rejected so Tier 2 auto-landing never trusts unverified `--trust-proofs` witnesses.
    /// - When `persist_envelopes` is `true`, all `NodeKind::Witness` envelopes are persisted in
    ///   ONE atomic batch; when `false`, the envelopes are returned so the caller (`land_draft`
    ///   Tier 2) commits them atomically with the rebased commit + CAS ref swap (zero orphans!).
    fn verify_resolved_hoare_inner(
        &self,
        obj: &ResolvedObject,
        project: &str,
        local_only: bool,
        persist_envelopes: bool,
    ) -> Result<(VerifyReport, Vec<ContentHash>, Vec<CasEnvelope>, u64), DbError> {
        let (all_vcs, tactics, stack_align) =
            Self::collect_resolved_verification_bundle(obj, true)?;

        let mut verify_cache = VerifyCache::new();
        let mut cached_by_goal = BTreeMap::new();
        for c in self.backend.load_verified_proof_certs()? {
            if local_only && c.status != VerificationStatus::VerifiedLocally {
                continue;
            }
            verify_cache.insert_cert(to_verify_cert(&c));
            cached_by_goal.insert(c.goal_hash, c);
        }

        let solver = glam_solver::default_tiered_solver(Duration::from_secs(15));
        let mut report = verify_vc_set(&solver, &mut verify_cache, &all_vcs)
            .map_err(|(goal, reason)| DbError::ProofVerificationFailed { goal, reason })?;

        if local_only {
            for cert in &report.certificates {
                if cert.backend.starts_with("external:") {
                    return Err(DbError::ProofVerificationFailed {
                        goal: cert.goal_hash.digest().to_hex(),
                        reason: format!(
                            "local-only verification rejects external solver backend '{}'",
                            cert.backend
                        ),
                    });
                }
            }
        }

        let tactic_tag = if tactics.is_empty() {
            String::new()
        } else {
            // Sanitize `\r`/`\n` so multi-line `META.tactic.*` never corrupts `lrat-v1:` comments (`R2-S5-Low14`).
            let pairs: Vec<String> = tactics
                .iter()
                .map(|(k, v)| format!("{k}={}", v.replace(['\r', '\n'], " ")))
                .collect();
            format!(" [tactics: {}]", pairs.join(", "))
        };
        let append_tactic = |trace: &str| -> String {
            if tactic_tag.is_empty() || trace.contains("[tactics:") {
                return trace.to_string();
            }
            if trace.starts_with("lrat-v1:\n") {
                if trace.ends_with('\n') {
                    format!("{trace}c{tactic_tag}\n")
                } else {
                    format!("{trace}\nc{tactic_tag}\n")
                }
            } else {
                format!("{trace}{tactic_tag}")
            }
        };

        for cert in &mut report.certificates {
            cert.witness_trace = append_tactic(&cert.witness_trace);
            if cached_by_goal.contains_key(&cert.goal_hash) {
                let _ = self.backend.record_proof_cert_hit(cert.goal_hash);
            }
            let prior_external = cached_by_goal
                .get(&cert.goal_hash)
                .filter(|c| c.status == VerificationStatus::TrustedExternally);
            let (status, trust_source) = if let Some(prev) = prior_external {
                (
                    VerificationStatus::TrustedExternally,
                    prev.trust_source.clone(),
                )
            } else if cert.backend.starts_with("external:") {
                (
                    VerificationStatus::TrustedExternally,
                    Some(cert.backend.clone()),
                )
            } else {
                (VerificationStatus::VerifiedLocally, None)
            };
            self.backend.put_proof_cert(&StoredProofCert {
                goal_hash: cert.goal_hash,
                checker_ver: CHECKER_VERSION.into(),
                status,
                trust_source,
                backend: cert.backend.clone(),
                witness_trace: cert.witness_trace.clone(),
                project: project.to_string(),
            })?;
        }

        let mut witness_hashes = Vec::new();
        let mut witness_envs = Vec::new();
        for (gh, vc) in all_vcs.iter() {
            if let Some(cert) = verify_cache.get_cert(gh) {
                let wit_env = pack_witness_envelope(
                    &WitnessPayload {
                        vc: vc.clone(),
                        claimed_goal: *gh,
                        backend: cert.backend.clone(),
                        witness_trace: append_tactic(&cert.witness_trace),
                    },
                    HashAlg::Blake3_256,
                );
                witness_hashes.push(wit_env.content_hash());
                witness_envs.push(wit_env);
            }
        }
        if persist_envelopes && !witness_envs.is_empty() {
            self.backend
                .put_envelopes_and_refs_atomic(&witness_envs, &[])?;
            witness_envs.clear();
        }
        Ok((report, witness_hashes, witness_envs, stack_align))
    }

    fn verify_resolved_hoare(
        &self,
        obj: &ResolvedObject,
        project: &str,
    ) -> Result<(VerifyReport, Vec<ContentHash>, u64), DbError> {
        let (report, witness_hashes, _envs, stack_align) =
            self.verify_resolved_hoare_inner(obj, project, false, true)?;
        Ok((report, witness_hashes, stack_align))
    }

    /// Verify all object-declared `*.META.proof.*` obligations (and Scenario A `fn_log_add`
    /// Hoare VCs when present) on `root_spec_cas`, backed by `cache.sqlite`, and store
    /// `NodeKind::Witness` envelopes in `durable.sqlite`.
    pub fn verify_spec_hoare(
        &self,
        root_spec_cas: &ContentHash,
        project: &str,
    ) -> Result<(VerifyReport, Vec<ContentHash>, u64), DbError> {
        let obj = self.check_spec(root_spec_cas, project, None)?.resolved;
        self.verify_resolved_hoare(&obj, project)
    }

    /// Verify all object-declared `*.META.proof.*` obligations on `commit_hash` (or a `Spec` hash).
    pub fn verify_commit_hoare(
        &self,
        commit_hash: &ContentHash,
        project: &str,
    ) -> Result<(VerifyReport, Vec<ContentHash>, u64), DbError> {
        let (root_spec, _) = self.resolve_cas_to_spec(commit_hash)?;
        self.verify_spec_hoare(&root_spec, project)
    }

    /// Run built-in timeout-guarded law mutation testing backed by `cache.sqlite`.
    ///
    /// Scales to `O(local blast radius)` via four mechanisms:
    /// 1. Seeds every mutant from the base commit's `CheckCache` & `VerifyCache` (`O(1)` unchanged hits).
    /// 2. Scopes proof evaluation strictly to declared `(expect-qtt)` / `(expect-proof ...)` /
    ///    `(expect-vc ...)` targets, or (for unscoped deltas) ONLY proof slots whose runtime
    ///    `eval_cone_hash` actually changed.
    /// 3. Prevents accidental kills when `(expect-proof ...)` / `(expect-vc ...)` / `(expect-qtt)` is declared.
    /// 4. Computes a localized per-mutant `law_hash` from ONLY the mutant's QTT blast radius and
    ///    targeted proof `eval_cone` hashes (NEVER whole-object `root_sh`), so unrelated edits leave
    ///    unaffected mutants at 100% cache hits.
    pub fn mutate_spec_laws(
        &self,
        root_spec_cas: &ContentHash,
        project: &str,
        per_mutant_timeout: Duration,
    ) -> Result<MutationReport, DbError> {
        self.mutate_spec_laws_with_solver(
            root_spec_cas,
            project,
            per_mutant_timeout,
            glam_solver::default_tiered_solver,
        )
    }

    pub(crate) fn mutate_spec_laws_with_solver<S, F>(
        &self,
        root_spec_cas: &ContentHash,
        project: &str,
        per_mutant_timeout: Duration,
        make_solver: F,
    ) -> Result<MutationReport, DbError>
    where
        S: SolverBackend + 'static,
        F: Fn(Duration) -> S + Send + Sync + 'static,
    {
        let make_solver = Arc::new(make_solver);
        let (mut base_store, root_sh) = self.hydrate_spec_store(root_spec_cas)?;

        // 1. Seed base QTT `CheckCache` & `VerifyCache` so mutants only check/solve changed items!
        let mut base_chk = CheckCache::new();
        for f in self.backend.load_typecheck_facts()? {
            base_chk.insert_fact(f);
        }
        let base_report = check_object(
            &mut base_store,
            &mut base_chk,
            &default_kernel_env(),
            root_sh.clone(),
        )?;
        for f in base_chk.iter_facts() {
            let _ = self.backend.put_typecheck_fact(*f, project);
        }
        let obj = base_report.resolved;
        let has_fn_log_add = obj.slots.contains_key(&SlotPath::single("fn_log_add"));
        let align = if has_fn_log_add {
            Self::resolved_stack_align_checked(&obj)?
        } else {
            Self::resolved_stack_align(&obj)
        };
        let base_chk_arc = Arc::new(base_chk);

        let mut base_vcache = VerifyCache::new();
        for c in self.backend.load_verified_proof_certs()? {
            base_vcache.insert_cert(to_verify_cert(&c));
        }
        let base_vcache_arc = Arc::new(base_vcache);

        let mut mut_cache = MutationCache::new();
        let existing: HashSet<FactHash> = self
            .backend
            .load_law_mutations()?
            .into_iter()
            .map(|(h, outcome)| {
                mut_cache.insert_verdict(h, outcome);
                h
            })
            .collect();

        // Precompute all `*.META.proof.*` slot paths and their full transitive cones + hashes
        // (including raw `Term::Global` refs such as shadowed `:wrap-cycles`/`:wrap-taint`, `R7-S5-L2`)!
        let proof_paths: Vec<SlotPath> = obj
            .slots
            .keys()
            .filter(|p| match_meta_slot(p, "proof").is_some())
            .cloned()
            .collect();
        let base_cones: BTreeMap<SlotPath, BTreeSet<SlotPath>> = proof_paths
            .iter()
            .map(|p| (p.clone(), slot_transitive_deps(&obj, p)))
            .collect();
        let base_cone_hashes: Arc<BTreeMap<SlotPath, Digest>> = Arc::new(
            proof_paths
                .iter()
                .map(|p| (p.clone(), full_eval_cone_hash(&obj, p)))
                .collect(),
        );
        let proof_paths_arc = Arc::new(proof_paths);

        // Build complete reverse-dependency adjacency map across ALL slot kinds
        // (`Term`, `DataDecl`, `StructDecl`, `Abstract`), raw user-slot refs,
        // late-bound prefix inheritance (`^Proto`), and base-spec trait-bundle prefixes (`R5-S5-02`, `R6-S5-01`, `R7-S5-01`)!
        let mut rev_deps: BTreeMap<SlotPath, Vec<SlotPath>> = BTreeMap::new();
        let mut slot_refs_tmp = BTreeSet::new();
        for (sp, slot) in &obj.slots {
            slot_refs_tmp.clear();
            for dep in slot.all_deps() {
                slot_refs_tmp.insert(dep.path().clone());
            }
            collect_slot_raw_refs(slot, &mut slot_refs_tmp);
            if let Some(srefs) = obj.schema_ref_deps.get(sp) {
                slot_refs_tmp.extend(srefs.iter().cloned());
            }
            for dep_path in &slot_refs_tmp {
                rev_deps
                    .entry(dep_path.clone())
                    .or_default()
                    .push(sp.clone());
            }
        }
        let (late_bound_rev, base_trait_prefixes, late_bound_overflow) =
            collect_store_late_bound_and_trait_deps(&base_store, &obj);
        // Bind `root_sh` (committing to BOTH `root_node.parents` AND `root_node.clauses`) plus
        // `obj.mro` for ALL parent-edit mutants (both destructive & `add_parents`, `R7-S5-02`, `R8-S5-04`).
        let root_parent_digest: Digest = {
            let mut ph = glam_hash::CanonicalHasher::new(b"glam:root-parents:v2");
            let rch = root_sh.as_content_hash();
            ph.write_u8(rch.alg.id()).write_bytes(&rch.bytes);
            ph.write_usize(obj.mro.len());
            for ms in &obj.mro {
                let mch = ms.spec.as_content_hash();
                ph.write_u8(mch.alg.id()).write_bytes(&mch.bytes);
                ms.edge_map.encode(&mut ph);
            }
            ph.finish()
        };

        let ev = ObjectEvaluator::new(
            obj.clone(),
            EvalConfig {
                max_steps: VIEW_EVAL_MAX_STEPS,
                threads: 1,
                par_threshold: usize::MAX,
            },
        );
        let mut mutants: Vec<LawMutant> = Vec::new();
        let mut mutant_law_hashes: Vec<(FactHash, GoalHash)> = Vec::new();

        // 2. Collect all declarative `*.META.mutant.*` slots with localized `law_hash`!
        for path in obj.slots.keys() {
            let Some((prefix, mname)) = match_meta_slot(path, "mutant") else {
                continue;
            };
            let spec_src = match ev.eval_slot(path) {
                Ok(v) if matches!(v, Value::Str(_)) => v.into_str().unwrap(),
                Ok(other) => {
                    return Err(DbError::InvalidInput(format!(
                        "mutant '{}' must evaluate to Str, got {other}",
                        path.to_dotted()
                    )));
                }
                Err(e) => {
                    return Err(DbError::InvalidInput(format!(
                        "failed evaluating mutant '{}': {e}",
                        path.to_dotted()
                    )));
                }
            };
            let mspec = parse_mutant_sexpr(&spec_src).map_err(|e| {
                DbError::InvalidInput(format!("invalid mutant '{}': {e}", path.to_dotted()))
            })?;
            let delta = mspec.delta;
            let expect = mspec.expect;
            let delta_writes = collect_delta_writes(&delta);
            let delta_reads = collect_delta_reads(&delta);
            let qtt_cone = compute_mutant_qtt_cone(
                &obj,
                &rev_deps,
                &late_bound_rev,
                &base_trait_prefixes,
                late_bound_overflow,
                &delta,
                &delta_writes,
                &delta_reads,
            );

            let scope_proofs: Vec<SlotPath> = match &expect {
                MutantExpect::QttError => Vec::new(),
                MutantExpect::ProofSlots(ps) => {
                    for p in ps {
                        if !obj.slots.contains_key(p) {
                            return Err(DbError::InvalidInput(format!(
                                "mutant '{}' targets nonexistent proof slot '{}'",
                                path.to_dotted(),
                                p.to_dotted()
                            )));
                        }
                    }
                    ps.clone()
                }
                MutantExpect::SpecificVc { proof_slot, .. } => {
                    if !obj.slots.contains_key(proof_slot) {
                        return Err(DbError::InvalidInput(format!(
                            "mutant '{}' targets nonexistent proof slot '{}'",
                            path.to_dotted(),
                            proof_slot.to_dotted()
                        )));
                    }
                    vec![proof_slot.clone()]
                }
                MutantExpect::AutoScoped => {
                    let mut affected: Vec<SlotPath> = proof_paths_arc
                        .iter()
                        .filter(|p| {
                            base_cones
                                .get(*p)
                                .is_some_and(|c| !c.is_disjoint(&qtt_cone))
                        })
                        .cloned()
                        .collect();
                    if affected.is_empty() && !prefix.is_empty() {
                        affected = proof_paths_arc
                            .iter()
                            .filter(|p| {
                                match_meta_slot(p, "proof").is_some_and(|(pp, _)| pp == prefix)
                            })
                            .cloned()
                            .collect();
                    }
                    affected
                }
            };

            // Hydrate any external static parent specs referenced by this mutant delta BEFORE
            // hashing `local_law_hash` so COMPLETE transitive parent closure availability
            // participates in the cache key (`R6-S5-02`, `R7-S5-L1`, `R8-S5-05`).
            let mut store_clone = base_store.clone();
            let mut extra_static_parents = Vec::new();
            collect_delta_static_parents(&delta, &mut extra_static_parents);
            extra_static_parents.sort();
            extra_static_parents.dedup();
            let mut ext_parent_states: Vec<(SpecHash, bool)> =
                Vec::with_capacity(extra_static_parents.len());
            for ext_sh in extra_static_parents {
                let present = if is_spec_closure_complete(&store_clone, &ext_sh) {
                    true
                } else {
                    let mut scratch = store_clone.clone();
                    if self
                        .hydrate_spec_into(ext_sh.as_content_hash(), &mut scratch)
                        .is_ok()
                        && is_spec_closure_complete(&scratch, &ext_sh)
                    {
                        store_clone = scratch;
                        true
                    } else {
                        false
                    }
                };
                ext_parent_states.push((ext_sh, present));
            }
            let local_law_hash = compute_local_mutant_law_hash(
                &obj,
                &qtt_cone,
                &expect,
                &scope_proofs,
                &base_cone_hashes,
                has_fn_log_add,
                align,
                delta_has_parent_mut(&delta).then_some(root_parent_digest),
                &ext_parent_states,
            );
            let mutant_id = format!("meta:{}:{spec_src}", path.to_dotted());
            let chk_seed = Arc::clone(&base_chk_arc);
            let vcache_seed = Arc::clone(&base_vcache_arc);
            let cone_hashes = Arc::clone(&base_cone_hashes);
            let all_proofs = Arc::clone(&proof_paths_arc);

            let root_sh_clone = root_sh.clone();
            let make_solver_clone = Arc::clone(&make_solver);

            let lm = LawMutant::new_outcome(mname, local_law_hash, &mutant_id, move |_cancel| {
                let timeout_ms = u64::try_from(per_mutant_timeout.as_millis()).unwrap_or(u64::MAX);
                let map_verify_res =
                    |res: Result<VerifyReport, VerifyFailure>, label: &str| match res {
                        Ok(_) => MutantOutcome::Survived,
                        Err(VerifyFailure::Refuted { vc_name, reason }) => MutantOutcome::Killed {
                            reason: format!("killed by {label} {vc_name}: {reason}"),
                        },
                        Err(VerifyFailure::Inconclusive {
                            timed_out: true, ..
                        }) => MutantOutcome::TimedOut {
                            limit_ms: timeout_ms,
                        },
                        Err(VerifyFailure::Inconclusive {
                            vc_name,
                            reason,
                            timed_out: false,
                        }) => MutantOutcome::Inconclusive {
                            reason: format!("inconclusive {label} {vc_name}: {reason}"),
                        },
                    };
                let mut st = store_clone.clone();
                // Mirror `apply_delta_to_spec`: honor `remove_parents` & `replace_parents` (`R6-S5-02`)!
                let mroot = if delta.remove_parents.is_empty() && delta.replace_parents.is_none() {
                    let mut child = SpecNode::new()
                        .with_parent(ParentEdge::static_parent(root_sh_clone.clone()));
                    child.parents.extend(delta.add_parents.iter().cloned());
                    child.clauses.extend(delta.clauses.iter().cloned());
                    st.insert(child)
                } else {
                    let Some(mut modified) = st.get(&root_sh_clone).cloned() else {
                        return MutantOutcome::Survived;
                    };
                    if let Some(repl) = &delta.replace_parents {
                        modified.parents = repl.clone();
                    }
                    if !delta.remove_parents.is_empty() {
                        modified.parents.retain(|e| match e {
                            ParentEdge::Static { spec, .. } => !delta.remove_parents.contains(spec),
                            ParentEdge::LateBound { .. } => true,
                        });
                    }
                    modified.parents.extend(delta.add_parents.iter().cloned());
                    modified.clauses.extend(delta.clauses.iter().cloned());
                    st.insert(modified)
                };

                // Seed QTT check from base commit's verified facts (`O(changed slots)`)!
                let mut chk_cache = (*chk_seed).clone();
                let chk_res = check_object(&mut st, &mut chk_cache, &default_kernel_env(), mroot);

                match &expect {
                    MutantExpect::QttError => match chk_res {
                        Err(e) => MutantOutcome::Killed {
                            reason: format!("killed by expected QTT error: {e}"),
                        },
                        Ok(_) => MutantOutcome::Survived,
                    },
                    MutantExpect::ProofSlots(targets) => {
                        let Ok(rep) = chk_res else {
                            // Accidental QTT error instead of expected proof failure -> report Survived!
                            return MutantOutcome::Survived;
                        };
                        let mev = ObjectEvaluator::new(
                            rep.resolved.clone(),
                            EvalConfig {
                                max_steps: PROOF_EVAL_MAX_STEPS,
                                threads: 1,
                                par_threshold: usize::MAX,
                            },
                        );
                        let mut vcs = VCSet::new();
                        let mut tactics = BTreeMap::new();
                        for p in targets {
                            if let Err(e) = collect_single_proof_slot_vcs(
                                &rep.resolved,
                                &mev,
                                p,
                                &mut vcs,
                                &mut tactics,
                            ) {
                                return MutantOutcome::Killed {
                                    reason: format!("killed by proof slot {}: {e}", p.to_dotted()),
                                };
                            }
                        }
                        let mut vcache = (*vcache_seed).clone();
                        let solver = (make_solver_clone)(per_mutant_timeout);
                        map_verify_res(
                            verify_vc_set_detailed(&solver, &mut vcache, &vcs),
                            "scoped VC",
                        )
                    }
                    MutantExpect::SpecificVc {
                        proof_slot,
                        vc_name,
                    } => {
                        let Ok(rep) = chk_res else {
                            // Accidental QTT error instead of exact VC failure -> report Survived!
                            return MutantOutcome::Survived;
                        };
                        let mev = ObjectEvaluator::new(
                            rep.resolved.clone(),
                            EvalConfig {
                                max_steps: PROOF_EVAL_MAX_STEPS,
                                threads: 1,
                                par_threshold: usize::MAX,
                            },
                        );
                        let mut vcs = VCSet::new();
                        let mut tactics = BTreeMap::new();
                        if collect_single_proof_slot_vcs(
                            &rep.resolved,
                            &mev,
                            proof_slot,
                            &mut vcs,
                            &mut tactics,
                        )
                        .is_err()
                        {
                            return MutantOutcome::Survived;
                        }
                        let solver = (make_solver_clone)(per_mutant_timeout);
                        let mut first_timed_out = false;
                        let mut first_inconclusive: Option<String> = None;
                        for (gh, vc) in vcs.iter() {
                            if vc.name != *vc_name {
                                continue;
                            }
                            if vcache_seed.get_cert(gh).is_some() {
                                continue;
                            }
                            match solver.solve(vc) {
                                VerifyOutcome::Refuted { reason, .. } => {
                                    return MutantOutcome::Killed {
                                        reason: format!(
                                            "killed by exact target VC {}::{}: {reason}",
                                            proof_slot.to_dotted(),
                                            vc_name
                                        ),
                                    };
                                }
                                VerifyOutcome::Inconclusive {
                                    timed_out: true, ..
                                } => {
                                    first_timed_out = true;
                                }
                                VerifyOutcome::Inconclusive {
                                    reason,
                                    timed_out: false,
                                    ..
                                } => {
                                    if first_inconclusive.is_none() {
                                        first_inconclusive = Some(reason);
                                    }
                                }
                                VerifyOutcome::Valid(_) => {}
                            }
                        }
                        if first_timed_out {
                            return MutantOutcome::TimedOut {
                                limit_ms: timeout_ms,
                            };
                        }
                        if let Some(reason) = first_inconclusive {
                            return MutantOutcome::Inconclusive {
                                reason: format!(
                                    "inconclusive target VC {}::{}: {reason}",
                                    proof_slot.to_dotted(),
                                    vc_name
                                ),
                            };
                        }
                        MutantOutcome::Survived
                    }
                    MutantExpect::AutoScoped => {
                        let rep = match chk_res {
                            Ok(r) => r,
                            Err(e) => {
                                return MutantOutcome::Killed {
                                    reason: format!("killed by QTT kernel: {e}"),
                                };
                            }
                        };
                        // Evaluate ONLY proof slots whose full transitive cone hash actually changed (`R7-S5-L2`)!
                        let changed_proofs: Vec<&SlotPath> = all_proofs
                            .iter()
                            .filter(|p| {
                                cone_hashes.get(*p).copied()
                                    != Some(full_eval_cone_hash(&rep.resolved, p))
                            })
                            .collect();
                        let mev = ObjectEvaluator::new(
                            rep.resolved.clone(),
                            EvalConfig {
                                max_steps: PROOF_EVAL_MAX_STEPS,
                                threads: 1,
                                par_threshold: usize::MAX,
                            },
                        );
                        let mut vcs = VCSet::new();
                        let mut tactics = BTreeMap::new();
                        for p in changed_proofs {
                            if let Err(e) = collect_single_proof_slot_vcs(
                                &rep.resolved,
                                &mev,
                                p,
                                &mut vcs,
                                &mut tactics,
                            ) {
                                return MutantOutcome::Killed {
                                    reason: format!("killed: {e}"),
                                };
                            }
                        }
                        if has_fn_log_add {
                            let ma = match Self::resolved_stack_align_checked(&rep.resolved) {
                                Ok(v) => v,
                                Err(e) => {
                                    return MutantOutcome::Killed {
                                        reason: format!("killed by abi.stack_align invariant: {e}"),
                                    };
                                }
                            };
                            if ma != align {
                                if !ma.is_power_of_two() || ma < 16 {
                                    return MutantOutcome::Killed {
                                        reason: format!(
                                            "killed by ABI alignment invariant (align={ma})"
                                        ),
                                    };
                                }
                                let (frag, _) = build_fn_log_add(ma, FnLogAddBug::None);
                                for (_, vc) in frag.vcs.iter() {
                                    vcs.push(vc.clone());
                                }
                            }
                        }
                        let mut vcache = (*vcache_seed).clone();
                        let solver = (make_solver_clone)(per_mutant_timeout);
                        map_verify_res(verify_vc_set_detailed(&solver, &mut vcache, &vcs), "VC")
                    }
                }
            });
            mutant_law_hashes.push((lm.mutant_hash, local_law_hash));
            mutants.push(lm);
        }

        // 3. Include Scenario A built-in mutants when `fn_log_add` is present.
        let mut legacy_law_h = GoalHash::hasher();
        legacy_law_h.write_str("fn_log_add_laws").write_u64(align);
        let legacy_law_hash = GoalHash::from_digest(legacy_law_h.finish());
        if has_fn_log_add {
            for lm in [
                LawMutant::new("forget_restore_s0", legacy_law_hash, "m1_s0", move || {
                    let (frag, _) = build_fn_log_add(align, FnLogAddBug::ForgetRestoreS0);
                    let mut c = VerifyCache::new();
                    verify_vc_set(&BuiltInSymbolicSolver, &mut c, &frag.vcs)
                        .map(|_| ())
                        .map_err(|(n, r)| format!("{n}: {r}"))
                }),
                LawMutant::new(
                    "misaligned_stack_frame",
                    legacy_law_hash,
                    "m2_align",
                    move || {
                        let (frag, _) = build_fn_log_add(align, FnLogAddBug::MisalignedFrame);
                        let mut c = VerifyCache::new();
                        verify_vc_set(&BuiltInSymbolicSolver, &mut c, &frag.vcs)
                            .map(|_| ())
                            .map_err(|(n, r)| format!("{n}: {r}"))
                    },
                ),
                LawMutant::new("off_by_one_return", legacy_law_hash, "m3_ret", move || {
                    let (frag, _) = build_fn_log_add(align, FnLogAddBug::OffByOneReturn);
                    let mut c = VerifyCache::new();
                    verify_vc_set(&BuiltInSymbolicSolver, &mut c, &frag.vcs)
                        .map(|_| ())
                        .map_err(|(n, r)| format!("{n}: {r}"))
                }),
                LawMutant::new_cancellable(
                    "infinite_loop_guard",
                    legacy_law_hash,
                    "m4_loop",
                    move |cancel| {
                        let deadline = std::time::Instant::now()
                            + per_mutant_timeout
                            + Duration::from_millis(250);
                        while std::time::Instant::now() < deadline
                            && !cancel.load(std::sync::atomic::Ordering::Relaxed)
                        {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        Ok(())
                    },
                )
                .with_allow_timeout(true),
            ] {
                mutant_law_hashes.push((lm.mutant_hash, legacy_law_hash));
                mutants.push(lm);
            }
        }

        let report = run_law_mutations(mutants, &mut mut_cache, per_mutant_timeout);
        let law_by_key: HashMap<FactHash, GoalHash> = mutant_law_hashes.into_iter().collect();
        for (h, outcome) in mut_cache.iter_verdicts() {
            if !existing.contains(h) {
                let lh = law_by_key.get(h).copied().unwrap_or(legacy_law_hash);
                self.backend.put_law_mutation(*h, lh, outcome, project)?;
            }
        }
        Ok(report)
    }

    /// Run built-in timeout-guarded law mutation testing on `commit_hash` (or a `Spec` hash).
    pub fn mutate_commit_laws(
        &self,
        commit_hash: &ContentHash,
        project: &str,
        per_mutant_timeout: Duration,
    ) -> Result<MutationReport, DbError> {
        let (root_spec, _) = self.resolve_cas_to_spec(commit_hash)?;
        self.mutate_spec_laws(&root_spec, project, per_mutant_timeout)
    }

    /// Strictly **pure** reproducible extraction (never reads `<user>/head`!).
    /// Evaluates pure-`glam` `target_slot` (default `asm.result`) and/or Scenario A PCC artifacts,
    /// caching all emitted artifact blobs in `cache.sqlite` / `blobs/`.
    pub fn extract_spec_artifacts_target(
        &self,
        root_spec_cas: &ContentHash,
        project: &str,
        out_dir: &Path,
        target_slot: Option<&SlotPath>,
    ) -> Result<(ArtifactHash, Vec<PathBuf>), DbError> {
        self.extract_spec_artifacts_entry(root_spec_cas, project, out_dir, target_slot, None)
    }

    /// Extract either the full pure artifact tree (`entry_path = None`) OR a single
    /// lazy file slice (`entry_path = Some("sub/file.bin")`) without forcing sibling thunks!
    pub fn extract_spec_artifacts_entry(
        &self,
        root_spec_cas: &ContentHash,
        project: &str,
        out_dir: &Path,
        target_slot: Option<&SlotPath>,
        entry_path: Option<&str>,
    ) -> Result<(ArtifactHash, Vec<PathBuf>), DbError> {
        // Always QTT-check the spec (cached in `cache.sqlite`, zero lazy Dir thunk forcing)
        // BEFORE evaluating or writing any artifacts (`R3-S5-02`).
        let obj = self.check_spec(root_spec_cas, project, None)?.resolved;
        let mut written = Vec::new();
        let mut primary_hash: Option<ArtifactHash> = None;

        let default_out = SlotPath::new(["asm", "result"]);
        let out_slot = target_slot.unwrap_or(&default_out);
        if target_slot.is_some() && !obj.slots.contains_key(out_slot) {
            return Err(DbError::InvalidInput(format!(
                "extract target slot '{}' not defined on object",
                out_slot.to_dotted()
            )));
        }

        // 0. Verify all declarative `META.proof.*` / `fn_log_add` obligations BEFORE writing ANY
        //    files to `out_dir` — including on `--entry <rel>` lazy extraction (`R2-S5-12`, `R3-S5-02`)!
        //    Sidecar files (`proofs/obligations.{cert,smt2}`) remain emitted only on full extract.
        let has_fn_log_add =
            target_slot.is_none() && obj.slots.contains_key(&SlotPath::single("fn_log_add"));
        let (vcs, _, count) = collect_object_vcs(&obj)?;
        let pre_verified = if count > 0 || has_fn_log_add {
            let (rep, _, stack_align) = self.verify_spec_hoare(root_spec_cas, project)?;
            Some((vcs, count, rep, stack_align))
        } else {
            None
        };

        // Shared symlink- and traversal-safe destination builder for ALL extract paths
        // (`Value::Dir`, `Value::Bytes`, `fn_log_add`, AND `proofs/obligations.{cert,smt2}`, `R5-S5-03`)!
        // Normalize `out_dir` via `components().collect()` BEFORE `symlink_metadata()` so trailing
        // `/` or `/.` cannot bypass POSIX `lstat(2)` symlink detection (`R15-S5-03`).
        let norm_out: PathBuf = out_dir.components().collect();
        let safe_dest = |segs: &[&str]| -> Result<PathBuf, DbError> {
            if segs.is_empty() {
                return Err(DbError::InvalidInput("empty extract path".into()));
            }
            if norm_out.as_os_str().is_empty() {
                return Err(DbError::InvalidInput("empty output directory".into()));
            }
            if norm_out
                .symlink_metadata()
                .is_ok_and(|m| m.file_type().is_symlink())
            {
                return Err(DbError::InvalidInput(format!(
                    "refusing to traverse symlink at '{}'",
                    out_dir.display()
                )));
            }
            fs::create_dir_all(&norm_out)?;
            let canon_out = fs::canonicalize(&norm_out)?;
            let mut cur = canon_out.clone();
            for (i, s) in segs.iter().enumerate() {
                glam_eval::validate_dir_entry_name(s).map_err(DbError::InvalidInput)?;
                cur.push(s);
                if cur
                    .symlink_metadata()
                    .is_ok_and(|m| m.file_type().is_symlink())
                {
                    return Err(DbError::InvalidInput(format!(
                        "refusing to traverse symlink at '{}'",
                        cur.display()
                    )));
                }
                if i + 1 < segs.len() {
                    fs::create_dir_all(&cur)?;
                    let resolved = fs::canonicalize(&cur)?;
                    if !resolved.starts_with(&canon_out) {
                        return Err(DbError::InvalidInput(format!(
                            "extract path escapes output directory: '{}'",
                            cur.display()
                        )));
                    }
                }
            }
            Ok(cur)
        };

        // 1. Evaluate pure-glam target slot (default `asm.result`, or explicit `--target <slot>`).
        const MAX_EXTRACT_TOTAL_BYTES: usize = 512 * 1024 * 1024;
        if obj.slots.contains_key(out_slot) {
            let ev = ObjectEvaluator::new(obj.clone(), EvalConfig::default());
            let val = ev.eval_slot(out_slot).map_err(|e| {
                DbError::InvalidInput(format!("eval {} failed: {e}", out_slot.to_dotted()))
            })?;
            match &val {
                Value::Dir(dir) => {
                    if let Some(rel) = entry_path {
                        let segs: Vec<&str> = rel.split('/').filter(|s| !s.is_empty()).collect();
                        for s in &segs {
                            glam_eval::validate_dir_entry_name(s).map_err(DbError::InvalidInput)?;
                        }
                        let opened = dir.try_open_path(&segs).map_err(|e| {
                            DbError::InvalidInput(format!("lazy entry '{rel}' eval failed: {e}"))
                        })?;
                        let Some(Artifact::Blob(blob)) = opened else {
                            return Err(DbError::InvalidInput(format!(
                                "lazy entry '{rel}' not found in {}",
                                out_slot.to_dotted()
                            )));
                        };
                        if blob.len() > MAX_EXTRACT_TOTAL_BYTES {
                            return Err(DbError::LimitExceeded(format!(
                                "extracted entry '{rel}' ({} bytes) exceeds {MAX_EXTRACT_TOTAL_BYTES} byte safety cap",
                                blob.len()
                            )));
                        }
                        let bh = blob.content_hash();
                        if let Some(slice) = blob.as_contiguous_slice() {
                            self.backend.put_artifact_blob(bh, project, slice)?;
                            let dest = safe_dest(&segs)?;
                            fs::write(&dest, slice)?;
                            written.push(dest);
                        } else {
                            let bytes = blob.to_bytes();
                            self.backend.put_artifact_blob(bh, project, &bytes)?;
                            let dest = safe_dest(&segs)?;
                            fs::write(&dest, &bytes)?;
                            written.push(dest);
                        }
                        return Ok((bh, written));
                    }
                    let dir_hash = dir
                        .try_content_hash()
                        .map_err(|e| DbError::InvalidInput(format!("lazy Dir hash failed: {e}")))?;
                    primary_hash = Some(dir_hash);
                    let blobs = dir.try_collect_blobs().map_err(|e| {
                        DbError::InvalidInput(format!("lazy Dir extraction failed: {e}"))
                    })?;
                    // `R16-HC-06`: enforce cumulative materialized payload cap upfront BEFORE
                    // creating `out_dir` or writing any files (defeats DAG shared-leaf disk bombs).
                    let total_bytes = blobs.iter().try_fold(0usize, |acc, (_, b)| {
                        acc.checked_add(b.len())
                            .filter(|&n| n <= MAX_EXTRACT_TOTAL_BYTES)
                    });
                    if total_bytes.is_none() {
                        return Err(DbError::LimitExceeded(format!(
                            "extracted Dir payload exceeds {MAX_EXTRACT_TOTAL_BYTES} byte safety cap"
                        )));
                    }
                    // Deduplicate hashing & cache writes for DAG-shared `Arc` leaves (`R16-HC-06`, `R17-S3-L3`).
                    let mut leaf_hash_cache: std::collections::HashMap<
                        (u8, usize, usize),
                        ArtifactHash,
                    > = std::collections::HashMap::new();
                    let mut stored_hashes: HashSet<ArtifactHash> = HashSet::new();
                    for (segs, blob) in blobs {
                        let seg_refs: Vec<&str> = segs.iter().map(String::as_str).collect();
                        let bh = if let Some(key) = blob.shared_leaf_key() {
                            if let Some(&cached) = leaf_hash_cache.get(&key) {
                                cached
                            } else {
                                let computed = blob.content_hash();
                                leaf_hash_cache.insert(key, computed);
                                computed
                            }
                        } else {
                            blob.content_hash()
                        };
                        let dest = safe_dest(&seg_refs)?;
                        if let Some(slice) = blob.as_contiguous_slice() {
                            if stored_hashes.insert(bh) {
                                self.backend.put_artifact_blob(bh, project, slice)?;
                            }
                            fs::write(&dest, slice)?;
                        } else {
                            let bytes = blob.to_bytes();
                            if stored_hashes.insert(bh) {
                                self.backend.put_artifact_blob(bh, project, &bytes)?;
                            }
                            fs::write(&dest, &bytes)?;
                        }
                        written.push(dest);
                    }
                }
                Value::Bytes(bytes) => {
                    if let Some(rel) = entry_path {
                        return Err(DbError::InvalidInput(format!(
                            "--entry '{rel}' cannot be used because {} evaluated to Bytes (expected a Dir)",
                            out_slot.to_dotted()
                        )));
                    }
                    if bytes.len() > MAX_EXTRACT_TOTAL_BYTES {
                        return Err(DbError::LimitExceeded(format!(
                            "extracted Bytes payload ({} bytes) exceeds {MAX_EXTRACT_TOTAL_BYTES} byte safety cap",
                            bytes.len()
                        )));
                    }
                    let blob = glam_eval::BlobRope::from_arc_bytes(std::sync::Arc::clone(bytes));
                    let bh = blob.content_hash();
                    primary_hash = Some(bh);
                    self.backend.put_artifact_blob(bh, project, bytes)?;
                    let dest = safe_dest(&["out.bin"])?;
                    fs::write(&dest, bytes.as_slice())?;
                    written.push(dest);
                }
                other => {
                    return Err(DbError::InvalidInput(format!(
                        "{} evaluated to non-artifact value: {other}",
                        out_slot.to_dotted()
                    )));
                }
            }
        }

        // 2. If Scenario A's `fn_log_add` is present (and using default target), also extract verified PCC bundle.
        if has_fn_log_add {
            if let Some(rel) = entry_path {
                return Err(DbError::InvalidInput(format!(
                    "--entry '{rel}' requires a pure-glam Dir at '{}', but object only defines fn_log_add",
                    out_slot.to_dotted()
                )));
            }
            let (verify_report, stack_align) = match &pre_verified {
                Some((_, _, rep, align)) => (rep.clone(), *align),
                None => {
                    let (rep, _, align) = self.verify_spec_hoare(root_spec_cas, project)?;
                    (rep, align)
                }
            };
            let (frag, pool) = build_fn_log_add(stack_align, FnLogAddBug::None);
            let (pcc_dir, bin_hash) = package_pcc_dir(&frag, &pool, &verify_report.certificates)
                .map_err(|e| DbError::InvalidInput(format!("layout/relax failed: {e:?}")))?;
            primary_hash = Some(bin_hash);
            for rel in [
                &["bin", "fn_log_add"][..],
                &["proofs", "fn_log_add.cert"][..],
                &["proofs", "fn_log_add.smt2"][..],
            ] {
                if let Some(Artifact::Blob(blob)) = pcc_dir.open_path(rel) {
                    let bytes = blob.to_bytes();
                    self.backend
                        .put_artifact_blob(blob.content_hash(), project, &bytes)?;
                    let dest = safe_dest(rel)?;
                    fs::write(&dest, &bytes)?;
                    written.push(dest);
                }
            }
        }

        // 3. If pure-glam `META.proof.*` obligations exist, write sidecar `proofs/obligations.{cert,smt2}`
        //    reusing the upfront verified report (AUD-082, R2-S5-12)!
        if let Some(art_hash) = primary_hash
            && let Some((vcs, count, rep, _)) = pre_verified
            && count > 0
        {
            let mut cert_txt = format!("artifact_blake3={art_hash}\n");
            for c in &rep.certificates {
                // `R3V-S5-01`: match `hoare.rs::package_pcc_dir` escaping so multi-line traces and
                // whitespace in backend identifiers never break single-line sidecar framing!
                let escaped_trace = c
                    .witness_trace
                    .replace('\\', "\\\\")
                    .replace('\n', "\\n")
                    .replace('\r', "\\r");
                let escaped_backend = c
                    .backend
                    .replace('\\', "\\\\")
                    .replace(' ', "\\s")
                    .replace('\t', "\\t")
                    .replace('\n', "\\n")
                    .replace('\r', "\\r");
                cert_txt.push_str(&format!(
                    "cert goal={} backend={} trace={}\n",
                    c.goal_hash, escaped_backend, escaped_trace
                ));
            }
            let mut smt_txt = String::new();
            for (_, vc) in vcs.iter() {
                smt_txt.push_str(&vc.to_smt2_query());
                smt_txt.push('\n');
            }
            for (rel_segs, content) in [
                (&["proofs", "obligations.cert"][..], cert_txt.into_bytes()),
                (&["proofs", "obligations.smt2"][..], smt_txt.into_bytes()),
            ] {
                let blob = glam_eval::BlobRope::from_bytes(content.clone());
                self.backend
                    .put_artifact_blob(blob.content_hash(), project, &content)?;
                let dest = safe_dest(rel_segs)?;
                fs::write(&dest, &content)?;
                written.push(dest);
            }
        }

        let hash = primary_hash.ok_or_else(|| {
            DbError::InvalidInput("object defines neither asm.result nor fn_log_add".into())
        })?;
        Ok((hash, written))
    }

    /// Strictly **pure** reproducible extraction of `commit_hash` (or `Spec` hash) targeting
    /// `target_slot` (default `asm.result`).
    pub fn extract_pure_artifacts_target(
        &self,
        commit_hash: &ContentHash,
        project: &str,
        out_dir: &Path,
        target_slot: Option<&SlotPath>,
    ) -> Result<(ArtifactHash, Vec<PathBuf>), DbError> {
        let (root_spec, _) = self.resolve_cas_to_spec(commit_hash)?;
        self.extract_spec_artifacts_target(&root_spec, project, out_dir, target_slot)
    }

    /// Strictly **pure** reproducible extraction (never reads `<user>/head`!).
    /// Evaluates pure-`glam` `asm.result` (when present) and/or Scenario A PCC artifacts,
    /// caching all emitted artifact blobs in `cache.sqlite` / `blobs/`.
    pub fn extract_pure_artifacts(
        &self,
        commit_hash: &ContentHash,
        project: &str,
        out_dir: &Path,
    ) -> Result<(ArtifactHash, Vec<PathBuf>), DbError> {
        self.extract_pure_artifacts_target(commit_hash, project, out_dir, None)
    }

    // =========================================================================
    // Transactional Edits & 3-Tier Multi-Agent OCC Landing
    // =========================================================================

    /// Apply a structural `SpecDelta` onto `(project, ref_name)`, optionally verifying an
    /// explicit `expect_base` commit hash precondition atomically via SQLite CAS (no TOCTOU),
    /// recording exact `read_set` and `write_set`, checking incrementally, and advancing `(project, ref_name)`.
    pub fn commit_delta_on_ref_expect_base(
        &self,
        project: &str,
        ref_name: &str,
        expect_base: Option<&ContentHash>,
        delta: SpecDelta,
        author: &str,
        message: &str,
    ) -> Result<ContentHash, DbError> {
        let ref_entry =
            self.backend
                .get_ref(project, ref_name)?
                .ok_or_else(|| DbError::UnknownRef {
                    project: project.to_string(),
                    ref_name: ref_name.to_string(),
                })?;
        let parent_commit_h = if let Some(exp) = expect_base {
            if &ref_entry.commit_hash != exp {
                return Err(DbError::CasConflict {
                    project: project.to_string(),
                    ref_name: ref_name.to_string(),
                });
            }
            exp.clone()
        } else {
            ref_entry.commit_hash.clone()
        };
        let parent_commit = self.get_commit(&parent_commit_h)?;

        // Validate every static `SpecHash` referenced by `delta` (including `remove_parents`,
        // `replace_parents`, and nested `Extend` clauses) BEFORE persisting so a missing or
        // non-`Spec` hash can never be committed and brick future export/pull/import (`R19-S5-01`).
        let mut delta_spec_refs = Vec::new();
        collect_delta_static_spec_refs(&delta, &mut delta_spec_refs);
        let mut checked_delta_refs: HashSet<ContentHash> = HashSet::new();
        for sh in delta_spec_refs {
            let ch = sh.into_content_hash();
            if checked_delta_refs.insert(ch.clone()) {
                self.validate_spec_closure(&ch)?;
            }
        }

        // Hydrate `parent_commit.root_spec` ONCE, build `new_spec` in memory, and typecheck
        // BEFORE persisting anything to `durable.sqlite` (`R20-HC-05`: 0 orphan SpecNodes on error).
        let (mut store, parent_sh) = self.hydrate_spec_store(&parent_commit.root_spec)?;
        let parent_resolved = resolve_object(&mut store, parent_sh.clone())?;
        self.hydrate_delta_static_refs(&mut store, &delta)?;
        let new_spec = apply_delta_in_store(&store, &parent_sh, &delta)?;
        let new_root_sh = store.insert(new_spec.clone());
        let report = self.check_store_spec(&mut store, new_root_sh.clone(), project, None)?;

        // Union syntactic `collect_delta_writes` with actual resolved slot changes so `<parents>`
        // mutations and open `:data`/`:struct` schema extensions record the exact affected schema
        // and inherited slot paths (`R2-S5-03`, `R2-S5-04`)!
        let mut write_set = collect_delta_writes(&delta);
        write_set.extend(diff_resolved_slot_paths(&parent_resolved, &report.resolved));
        write_set.sort();
        write_set.dedup();

        // Compute exact static `read_set` against `parent_resolved` for all written slots + raw delta deps.
        let read_set =
            compute_edit_read_set(&parent_resolved, &report.resolved, &write_set, Some(&delta));

        let new_spec_env = new_spec.to_envelope(HashAlg::Blake3_256);
        let new_spec_cas = new_spec_env.content_hash();
        let new_commit_env = pack_commit_envelope(
            &CommitNode {
                parents: vec![parent_commit_h.clone()],
                root_spec: new_spec_cas,
                delta: Some(delta),
                read_set,
                write_set,
                witnesses: vec![],
                change_id: ref_entry.change_id.clone(),
                author: author.to_string(),
                message: message.to_string(),
                timestamp_s: now_unix_s(),
            },
            HashAlg::Blake3_256,
        );
        let new_commit_h = new_commit_env.content_hash();
        let swap = self.backend.cas_put_envelopes_and_swap_ref(
            &[new_spec_env, new_commit_env],
            Some(&parent_commit_h),
            &RefEntry {
                project: project.to_string(),
                ref_name: ref_name.to_string(),
                kind: ref_entry.kind,
                commit_hash: new_commit_h.clone(),
                base_commit: ref_entry.base_commit.clone(),
                change_id: ref_entry.change_id.clone(),
                updated_at: now_unix_s(),
            },
        )?;
        match swap {
            CasSwapOutcome::Swapped => {
                let records = build_discovery_records(project, ref_name, &report.resolved);
                let _ = self
                    .backend
                    .replace_discovery_records(project, ref_name, &records);
                Ok(new_commit_h)
            }
            CasSwapOutcome::Mismatch { .. } => Err(DbError::CasConflict {
                project: project.to_string(),
                ref_name: ref_name.to_string(),
            }),
        }
    }

    /// Apply a structural `SpecDelta` onto `(project, ref_name)`, record exact `read_set`
    /// and `write_set`, check incrementally, and atomically CAS-advance `(project, ref_name)`.
    pub fn commit_delta_on_ref(
        &self,
        project: &str,
        ref_name: &str,
        delta: SpecDelta,
        author: &str,
        message: &str,
    ) -> Result<ContentHash, DbError> {
        self.commit_delta_on_ref_expect_base(project, ref_name, None, delta, author, message)
    }

    /// Land `draft_ref` into `target_ref` using lock-free preparation + microsecond CAS:
    /// - **Fast-Forward**: `target_head == draft.base_commit`
    /// - **Tier 1 Commutation**: disjoint `write_set` AND untouched `read_set` -> replay & reuse proofs!
    /// - **Tier 2 Re-Verify**: disjoint `write_set` BUT `read_set` changed -> replay & re-verify outside lock!
    /// - **Tier 3 Conflict**: overlapping `write_set` -> structured 3-way `(base, ours, theirs)` diff!
    pub fn land_draft(
        &self,
        project: &str,
        draft_ref: &str,
        target_ref: &str,
        policy: LandPolicy,
    ) -> Result<LandOutcome, DbError> {
        let full_draft = if self.backend.get_ref(project, draft_ref)?.is_some() {
            draft_ref.to_string()
        } else {
            format!("wip/{draft_ref}")
        };
        let draft_entry =
            self.backend
                .get_ref(project, &full_draft)?
                .ok_or_else(|| DbError::UnknownRef {
                    project: project.to_string(),
                    ref_name: full_draft.clone(),
                })?;
        let draft_commit_h = draft_entry.commit_hash.clone();
        let draft_commit = self.get_commit(&draft_commit_h)?;
        let base_commit_h = draft_entry
            .base_commit
            .clone()
            .or_else(|| draft_commit.parents.first().cloned())
            .ok_or_else(|| DbError::InvalidInput("draft has no base commit".into()))?;

        // Collect all sequential deltas, RemoveTree prefixes, witnesses, & union read/write sets
        // along `base -> draft` (`R20-HB-02`: authenticate witnesses across ALL commits in chain!).
        let DraftChain {
            deltas: draft_deltas,
            writes: mut draft_writes,
            remove_trees: draft_remove_trees,
            reads: mut draft_reads,
            witnesses: mut draft_all_witnesses,
            has_parent_mut: draft_has_parent_mut,
            has_destructive_parent_mut: draft_has_destructive_parent_mut,
            has_missing_delta: draft_has_missing_delta,
        } = self.collect_draft_chain(&base_commit_h, &draft_commit_h)?;
        for wh in &draft_commit.witnesses {
            if !draft_all_witnesses.contains(wh) {
                draft_all_witnesses.push(wh.clone());
            }
        }

        // `R16-HC-01`: authenticate `draft_commit` before landing ANY tier (never trust unverified
        // imported/pulled `CommitNode`s!).
        // 1. QTT-check `draft_commit.root_spec` (O(1) cache hit for locally committed drafts;
        //    rejects ill-typed imported/pulled commits on Fast-Forward AND Tier-1!).
        let draft_report = self.check_spec(&draft_commit.root_spec, project, None)?;
        let draft_resolved = draft_report.resolved;
        let base_commit = self.get_commit(&base_commit_h)?;
        let base_resolved = self.resolve_spec(&base_commit.root_spec)?;

        // 2. Always union exact resolved diff `base -> draft` into `draft_writes` and recomputed
        //    static read footprint into `draft_reads` so forged/empty CommitNode metadata cannot
        //    suppress Tier-3 conflicts or Tier-2 re-verification (`R16-HC-01`)!
        draft_writes.extend(diff_resolved_slot_paths(&base_resolved, &draft_resolved));
        let merged_draft_delta_for_reads = merge_deltas(&draft_deltas);
        let draft_writes_vec: Vec<SlotPath> = draft_writes.iter().cloned().collect();
        let recomputed_draft_reads = compute_edit_read_set(
            &base_resolved,
            &draft_resolved,
            &draft_writes_vec,
            Some(&merged_draft_delta_for_reads),
        );
        for (p, h) in recomputed_draft_reads.interfaces {
            draft_reads.interfaces.insert(p, h);
        }
        for (p, h) in recomputed_draft_reads.impls {
            draft_reads.impls.insert(p, h);
        }
        if draft_reads.artifact_guard.is_none() {
            draft_reads.artifact_guard = recomputed_draft_reads.artifact_guard;
        }

        // `R17-S5-02` & `R20-HB-02`: authenticate witnesses across EVERY commit in `base..draft`
        // locally so unverified, missing, or non-Witness refs on intermediate OR tip commits can
        // NEVER be fast-forwarded onto `target_ref` or copied into Tier-1/2!
        let (verified_draft_witnesses, all_draft_witnesses_verified) =
            self.filter_verified_witnesses(&draft_all_witnesses)?;

        let mut verified_delta_matches_root = false;

        for _attempt in 0..16 {
            #[cfg(test)]
            let attempt = _attempt;
            let target_entry =
                self.backend
                    .get_ref(project, target_ref)?
                    .ok_or_else(|| DbError::UnknownRef {
                        project: project.to_string(),
                        ref_name: target_ref.to_string(),
                    })?;
            let target_head = target_entry.commit_hash.clone();

            // 0. Fast-Forward CAS (safe only when `draft_commit.root_spec` passed `check_spec`,
            //    all recorded witnesses are locally verified, AND any recorded deltas reproduce
            //    `draft_resolved` cleanly, `R16-HC-01`, `R17-S5-02`, `R17-S5-L2`!)
            if target_head == base_commit_h {
                if !all_draft_witnesses_verified {
                    return Err(DbError::InvalidInput(format!(
                        "cannot fast-forward draft '{full_draft}': commit contains unverified, missing, or non-witness refs"
                    )));
                }
                if !verified_delta_matches_root
                    && !draft_has_missing_delta
                    && !draft_deltas.is_empty()
                {
                    self.verify_draft_deltas_match_resolved(
                        &base_commit.root_spec,
                        &draft_deltas,
                        &draft_resolved,
                    )?;
                    verified_delta_matches_root = true;
                }
                #[cfg(test)]
                fire_occ_hook(OccHookPoint::FastForward, attempt);
                match self.backend.cas_swap_ref(
                    Some(&target_head),
                    &RefEntry {
                        project: project.to_string(),
                        ref_name: target_ref.to_string(),
                        kind: target_entry.kind,
                        commit_hash: draft_commit_h.clone(),
                        base_commit: target_entry.base_commit.clone(),
                        change_id: draft_entry.change_id.clone(),
                        updated_at: now_unix_s(),
                    },
                )? {
                    CasSwapOutcome::Swapped => {
                        let records = build_discovery_records(project, target_ref, &draft_resolved);
                        let _ = self
                            .backend
                            .replace_discovery_records(project, target_ref, &records);
                        return Ok(LandOutcome::FastForward {
                            new_commit: draft_commit_h,
                        });
                    }
                    CasSwapOutcome::Mismatch { .. } => continue,
                }
            }

            if policy == LandPolicy::StrictCas {
                return Ok(LandOutcome::StrictCasMismatch {
                    expected: base_commit_h,
                    actual: target_head,
                });
            }

            // Refuse to rebase a draft whose history contains a `delta: None` commit with a
            // modified `root_spec` (replaying an incomplete delta list would silently drop edits, `R3-S5-04`)!
            if draft_has_missing_delta {
                return Err(DbError::InvalidInput(format!(
                    "cannot rebase draft '{full_draft}' onto diverged '{target_ref}': commit in draft chain lacks recorded SpecDelta"
                )));
            }

            // `R16-HC-01`: Before replaying `draft_deltas` onto a diverged `target_head`, verify in
            // memory (zero DB writes) that replaying `draft_deltas` onto `base_commit.root_spec`
            // reproduces `draft_resolved` identically! Defeats Trojan `CommitNode`s whose `delta`
            // diverges from their reviewed `root_spec`.
            if !verified_delta_matches_root {
                self.verify_draft_deltas_match_resolved(
                    &base_commit.root_spec,
                    &draft_deltas,
                    &draft_resolved,
                )?;
                verified_delta_matches_root = true;
            }

            // Replaying destructive `remove_parents`/`replace_parents` onto a diverged `target_head`
            // would silently corrupt `target_head`'s lightweight parent wrapper (`R2-S5-03`)!
            if draft_has_destructive_parent_mut {
                let p_path = SlotPath::single("<parents>");
                return Ok(LandOutcome::Tier3WriteConflict {
                    target_head,
                    conflicting_paths: vec![p_path.clone()],
                    details: vec![ConflictDetail {
                        path: p_path,
                        base_repr: "base parent graph".into(),
                        ours_repr: "destructive remove_parents/replace_parents".into(),
                        theirs_repr: "diverged target head".into(),
                    }],
                });
            }

            // Collect intervening writes, RemoveTree prefixes, reads, and history metadata on `target_ref`.
            let InterveningChanges {
                writes: mut intervening_writes,
                remove_trees: intervening_remove_trees,
                reads: mut intervening_reads,
                reached_base,
                has_parent_mut: intervening_has_parent_mut,
            } = self.collect_intervening_changes(&base_commit_h, &target_head)?;

            let target_resolved = self.resolve_commit(&target_head)?;

            // `R16-HC-01`: also union exact resolved diff `base -> target` into `intervening_writes`
            // and recomputed read footprint into `intervening_reads` so crafted commits on `target`
            // cannot spoof empty `write_set` / `read_set`!
            intervening_writes.extend(diff_resolved_slot_paths(&base_resolved, &target_resolved));
            let intervening_writes_vec: Vec<SlotPath> =
                intervening_writes.iter().cloned().collect();
            let recomputed_intervening_reads = compute_edit_read_set(
                &base_resolved,
                &target_resolved,
                &intervening_writes_vec,
                None,
            );
            for (p, h) in recomputed_intervening_reads.interfaces {
                intervening_reads.interfaces.insert(p, h);
            }
            for (p, h) in recomputed_intervening_reads.impls {
                intervening_reads.impls.insert(p, h);
            }
            if intervening_reads.artifact_guard.is_none() {
                intervening_reads.artifact_guard = recomputed_intervening_reads.artifact_guard;
            }

            // Check Tier 3 Write-Write Conflict (exact overlap + RemoveTree ancestor/descendant overlap)!
            let mut conflict_set: BTreeSet<SlotPath> = draft_writes
                .intersection(&intervening_writes)
                .cloned()
                .collect();
            for w in &draft_writes {
                if path_under_any_prefix(w, &intervening_remove_trees) {
                    conflict_set.insert(w.clone());
                }
            }
            for w in &intervening_writes {
                if path_under_any_prefix(w, &draft_remove_trees) {
                    conflict_set.insert(w.clone());
                }
            }
            for a in &draft_remove_trees {
                for b in &intervening_remove_trees {
                    if a.0.starts_with(&b.0) || b.0.starts_with(&a.0) {
                        conflict_set.insert(if a.0.len() >= b.0.len() {
                            a.clone()
                        } else {
                            b.clone()
                        });
                    }
                }
            }
            let conflicts: Vec<SlotPath> = conflict_set.into_iter().collect();
            if !conflicts.is_empty() {
                let details = conflicts
                    .iter()
                    .map(|p| ConflictDetail {
                        path: p.clone(),
                        base_repr: describe_slot(base_resolved.slots.get(p)),
                        ours_repr: describe_slot(draft_resolved.slots.get(p)),
                        theirs_repr: describe_slot(target_resolved.slots.get(p)),
                    })
                    .collect();
                return Ok(LandOutcome::Tier3WriteConflict {
                    target_head,
                    conflicting_paths: conflicts,
                    details,
                });
            }

            // Check Semantic Read-Write Footprint (OCC) in BOTH directions + Write-Skew (`R2-S5-02`):
            //   1. `R(draft) ∩ W(target)` (draft's read dependencies changed on target)
            //   2. `W(draft) ∩ R(target)` (target's intervening reads depend on draft's writes — AUD-075)
            //   3. Write-skew: any existing downstream QTT / `*.META.proof.*` observer whose transitive
            //      dependency cone touches BOTH `W(draft)` and `W(target)` (`R2-S5-02`)!
            //   4. Parent graph mutations (`R2-S5-03`), diverged history (`!reached_base`), and
            //      `artifact_guard` on either side (`R2-S5-Low16`) always escalate out of Tier 1!
            let mut changed_deps = Vec::new();
            for (dp, expected_iface) in &draft_reads.interfaces {
                let current_iface = target_resolved
                    .slots
                    .get(dp)
                    .map(ResolvedSlot::interface_hash);
                if current_iface != Some(*expected_iface) {
                    changed_deps.push(dp.clone());
                }
            }
            for (dp, expected_impl) in &draft_reads.impls {
                let current_impl = target_resolved
                    .slots
                    .get(dp)
                    .and_then(ResolvedSlot::impl_hash);
                if current_impl != Some(*expected_impl) && !changed_deps.contains(dp) {
                    changed_deps.push(dp.clone());
                }
            }
            if draft_reads.artifact_guard.is_some()
                || intervening_reads.artifact_guard.is_some()
                || draft_deltas.iter().any(delta_uses_trait_bundles)
            {
                changed_deps.push(SlotPath::single("<artifact_guard>"));
            }
            if draft_has_parent_mut || intervening_has_parent_mut {
                changed_deps.push(SlotPath::single("<parents>"));
            }
            if !reached_base {
                changed_deps.push(SlotPath::single("<diverged_history>"));
            }
            for dp in intervening_reads
                .interfaces
                .keys()
                .chain(intervening_reads.impls.keys())
            {
                if (draft_writes.contains(dp) || path_under_any_prefix(dp, &draft_remove_trees))
                    && !changed_deps.contains(dp)
                {
                    changed_deps.push(dp.clone());
                }
            }
            // Write-skew detection (`R2-S5-02`) + unresolved user-slot introduction (`R4-S5-02`)!
            let draft_touched = |p: &SlotPath| -> bool {
                draft_writes.contains(p) || path_under_any_prefix(p, &draft_remove_trees)
            };
            let target_touched = |p: &SlotPath| -> bool {
                intervening_writes.contains(p)
                    || path_under_any_prefix(p, &intervening_remove_trees)
            };
            let mut raw_refs = BTreeSet::new();
            for (obs, slot) in &target_resolved.slots {
                if draft_touched(obs) {
                    continue;
                }
                let cone = slot_transitive_deps(&target_resolved, obs);
                let hits_draft = cone.iter().any(&draft_touched);
                let hits_target = target_touched(obs) || cone.iter().any(&target_touched);
                if hits_draft && hits_target && !changed_deps.contains(obs) {
                    changed_deps.push(obs.clone());
                }
                raw_refs.clear();
                collect_slot_raw_refs(slot, &mut raw_refs);
                if let Some(srefs) = target_resolved.schema_ref_deps.get(obs) {
                    raw_refs.extend(srefs.iter().cloned());
                }
                for r in &raw_refs {
                    if !target_resolved.slots.contains_key(r)
                        && draft_touched(r)
                        && !changed_deps.contains(r)
                    {
                        changed_deps.push(r.clone());
                    }
                }
            }
            for (obs, slot) in &draft_resolved.slots {
                if target_touched(obs) {
                    continue;
                }
                // Symmetric write-skew detection on `draft_resolved` (`R5-S5-01`):
                // catches `draft` redirecting `a -> c -> b` while `target` mutates `b`!
                let cone = slot_transitive_deps(&draft_resolved, obs);
                let hits_draft = draft_touched(obs) || cone.iter().any(&draft_touched);
                let hits_target = cone.iter().any(&target_touched);
                if hits_draft && hits_target && !changed_deps.contains(obs) {
                    changed_deps.push(obs.clone());
                }
                raw_refs.clear();
                collect_slot_raw_refs(slot, &mut raw_refs);
                if let Some(srefs) = draft_resolved.schema_ref_deps.get(obs) {
                    raw_refs.extend(srefs.iter().cloned());
                }
                for r in &raw_refs {
                    if !draft_resolved.slots.contains_key(r)
                        && target_touched(r)
                        && !changed_deps.contains(r)
                    {
                        changed_deps.push(r.clone());
                    }
                }
            }
            // Implicit `fn_log_add` <-> `abi.stack_align` coupling (even when `abi.stack_align`
            // was absent in `base`, `R4-S5-03`):
            let fn_log_add_path = SlotPath::single("fn_log_add");
            let align_path = SlotPath::new(["abi", "stack_align"]);
            if target_resolved.slots.contains_key(&fn_log_add_path)
                || draft_resolved.slots.contains_key(&fn_log_add_path)
            {
                let mut align_cone: BTreeSet<SlotPath> = BTreeSet::new();
                align_cone.insert(align_path.clone());
                align_cone.extend(slot_transitive_deps(&target_resolved, &align_path));
                align_cone.extend(slot_transitive_deps(&draft_resolved, &align_path));
                if (draft_touched(&fn_log_add_path)
                    || target_touched(&fn_log_add_path)
                    || align_cone.iter().any(&draft_touched)
                    || align_cone.iter().any(&target_touched))
                    && !changed_deps.contains(&align_path)
                {
                    changed_deps.push(align_path);
                }
            }

            // Fast fail for `Tier1Only` before hydrating `target_head`'s spec store when read-set
            // divergence is already detected (`R20-HC-05`).
            if !changed_deps.is_empty() && policy == LandPolicy::Tier1Only {
                return Ok(LandOutcome::Tier2VerificationFailed {
                    target_head,
                    changed_deps,
                    error: "read-set changed and policy is Tier1Only".into(),
                });
            }

            // Replay all draft deltas onto `target_head.root_spec` purely IN MEMORY (`SpecStore`)
            // OUTSIDE the SQLite write lock (`R19-S5-02`, `R20-HC-05`): `O(D)` hydration and ZERO
            // orphan `SpecNode`s written to `durable.sqlite` if Tier-1/Tier-2 verification fails!
            let target_commit = self.get_commit(&target_head)?;
            let (mut rebased_store, mut rebased_sh) =
                self.hydrate_spec_store(&target_commit.root_spec)?;
            let mut step_spec_nodes: Vec<SpecNode> = Vec::with_capacity(draft_deltas.len());
            let mut step_specs: Vec<ContentHash> = Vec::with_capacity(draft_deltas.len());
            for d in &draft_deltas {
                self.hydrate_delta_static_refs(&mut rebased_store, d)?;
                let new_spec = apply_delta_in_store(&rebased_store, &rebased_sh, d)?;
                rebased_sh = rebased_store.insert(new_spec.clone());
                step_specs.push(rebased_sh.as_content_hash().clone());
                step_spec_nodes.push(new_spec);
            }
            let rebased_spec = rebased_sh.as_content_hash().clone();

            // Defense-in-depth Tier 1 soundness check (`R10-S5-01`): resolve `rebased_sh`
            // in memory BEFORE committing onto `target_ref` and verify (1) resolution succeeds
            // (never committing `DiamondConflict` / `AmbiguousIntroduction` / `ForbiddenPath`),
            // (2) `firewall_digest` matches `target_resolved`, (3) every slot changed from
            // `target_resolved` to `rebased_resolved` lies strictly inside `draft_touched \ target_touched`
            // and matches `draft_resolved` structurally & in Phase-3 provenance, and (4) no
            // observer in `rebased_resolved` has write-skew across `draft_touched` & `target_touched`.
            let rebased_resolved_opt = if changed_deps.is_empty() {
                match resolve_object(&mut rebased_store, rebased_sh.clone()) {
                    Ok(rebased_resolved) => {
                        if rebased_resolved.firewall_digest != target_resolved.firewall_digest {
                            changed_deps.push(SlotPath::single("<firewall>"));
                        }
                        let rebased_diff =
                            diff_resolved_slot_paths(&target_resolved, &rebased_resolved);
                        for p in &rebased_diff {
                            let unexpected_slot = !draft_touched(p) || target_touched(p);
                            let diverged_from_draft = match (
                                draft_resolved.slots.get(p),
                                rebased_resolved.slots.get(p),
                            ) {
                                (Some(ds), Some(rs)) => slot_structurally_changed(ds, rs),
                                (None, None) => false,
                                _ => true,
                            } || draft_resolved.slot_provenance.get(p)
                                != rebased_resolved.slot_provenance.get(p);
                            if (unexpected_slot || diverged_from_draft) && !changed_deps.contains(p)
                            {
                                changed_deps.push(p.clone());
                            }
                        }
                        for w in &draft_writes {
                            let diverged_from_draft = match (
                                draft_resolved.slots.get(w),
                                rebased_resolved.slots.get(w),
                            ) {
                                (Some(ds), Some(rs)) => slot_structurally_changed(ds, rs),
                                (None, None) => false,
                                _ => true,
                            } || draft_resolved.slot_provenance.get(w)
                                != rebased_resolved.slot_provenance.get(w);
                            if diverged_from_draft && !changed_deps.contains(w) {
                                changed_deps.push(w.clone());
                            }
                        }
                        if changed_deps.is_empty() {
                            for obs in rebased_resolved.slots.keys() {
                                let cone = slot_transitive_deps(&rebased_resolved, obs);
                                let hits_draft =
                                    draft_touched(obs) || cone.iter().any(&draft_touched);
                                let hits_target =
                                    target_touched(obs) || cone.iter().any(&target_touched);
                                if hits_draft && hits_target && !changed_deps.contains(obs) {
                                    changed_deps.push(obs.clone());
                                }
                            }
                        }
                        Some(rebased_resolved)
                    }
                    Err(_) => {
                        changed_deps.push(SlotPath::single("<resolve_conflict>"));
                        None
                    }
                }
            } else {
                None
            };

            // Tier 1: Disjoint writes AND untouched symmetric read footprint -> instant sound commutation!
            if changed_deps.is_empty() {
                // `R16-HC-01` & `R20-HC-05`: defense-in-depth cached QTT check IN MEMORY before
                // persisting any rebased `SpecNode`s / `CommitNode`s to `durable.sqlite`!
                self.check_store_spec(&mut rebased_store, rebased_sh, project, None)?;
                let (rebased_commit_h, rebased_envs) = self
                    .build_rebased_specs_and_commit_envelopes(
                        &target_head,
                        &rebased_spec,
                        &step_spec_nodes,
                        &step_specs,
                        &draft_deltas,
                        &draft_reads,
                        &draft_writes.iter().cloned().collect::<Vec<_>>(),
                        &verified_draft_witnesses,
                        draft_entry.change_id.clone(),
                        &draft_commit.author,
                        &draft_commit.message,
                        "commuted",
                    );
                #[cfg(test)]
                fire_occ_hook(OccHookPoint::Tier1, attempt);
                match self.backend.cas_put_envelopes_and_swap_ref(
                    &rebased_envs,
                    Some(&target_head),
                    &RefEntry {
                        project: project.to_string(),
                        ref_name: target_ref.to_string(),
                        kind: target_entry.kind,
                        commit_hash: rebased_commit_h.clone(),
                        base_commit: target_entry.base_commit.clone(),
                        change_id: draft_entry.change_id.clone(),
                        updated_at: now_unix_s(),
                    },
                )? {
                    CasSwapOutcome::Swapped => {
                        if let Some(resolved) = rebased_resolved_opt {
                            let records = build_discovery_records(project, target_ref, &resolved);
                            let _ = self
                                .backend
                                .replace_discovery_records(project, target_ref, &records);
                        }
                        return Ok(LandOutcome::Tier1Commuted {
                            new_commit: rebased_commit_h,
                            rebased_onto: target_head,
                            reused_proofs: true,
                        });
                    }
                    CasSwapOutcome::Mismatch { .. } => continue,
                }
            }

            // Tier 2: Structurally disjoint, semantically affected!
            if policy == LandPolicy::Tier1Only {
                return Ok(LandOutcome::Tier2VerificationFailed {
                    target_head,
                    changed_deps,
                    error: "read-set changed and policy is Tier1Only".into(),
                });
            }

            // Re-check QTT types + affected Hoare/proof VCs IN MEMORY OUTSIDE the SQLite write
            // lock BEFORE persisting any rebased `SpecNode`s (`R20-HC-05`: 0 orphan SpecNodes)!
            let check_report =
                match self.check_store_spec(&mut rebased_store, rebased_sh, project, None) {
                    Ok(r) => r,
                    Err(e) => {
                        return Ok(LandOutcome::Tier2VerificationFailed {
                            target_head,
                            changed_deps,
                            error: format!("incremental QTT re-check failed: {e}"),
                        });
                    }
                };

            let merged_delta = merge_deltas(&draft_deltas);
            let mut refreshed_writes: Vec<SlotPath> = draft_writes.iter().cloned().collect();
            refreshed_writes.extend(diff_resolved_slot_paths(
                &target_resolved,
                &check_report.resolved,
            ));
            refreshed_writes.sort();
            refreshed_writes.dedup();
            let refreshed_reads = compute_edit_read_set(
                &target_resolved,
                &check_report.resolved,
                &refreshed_writes,
                Some(&merged_delta),
            );

            // Generalized Tier 2 Hoare re-verification (AUD-075, R2-S5-Low16, R20-HC-05): verify
            // in-memory `check_report.resolved` BEFORE writing rebased specs or commits!
            let mut affected_slots: BTreeSet<SlotPath> = changed_deps.iter().cloned().collect();
            affected_slots.extend(refreshed_writes.iter().cloned());
            affected_slots.extend(intervening_writes.iter().cloned());
            let mut all_remove_trees: BTreeSet<SlotPath> = draft_remove_trees.clone();
            all_remove_trees.extend(intervening_remove_trees.iter().cloned());

            let force_hoare = draft_reads.artifact_guard.is_some()
                || intervening_reads.artifact_guard.is_some()
                || !reached_base
                || draft_has_parent_mut
                || intervening_has_parent_mut;
            let align_path = SlotPath::new(["abi", "stack_align"]);
            let fn_log_add_path = SlotPath::single("fn_log_add");
            let fn_log_add_affected = check_report.resolved.slots.contains_key(&fn_log_add_path)
                && (force_hoare
                    || affected_slots.contains(&fn_log_add_path)
                    || affected_slots.contains(&align_path)
                    || path_under_any_prefix(&align_path, &all_remove_trees)
                    || slot_transitive_deps(&check_report.resolved, &fn_log_add_path)
                        .iter()
                        .any(|c| {
                            affected_slots.contains(c)
                                || path_under_any_prefix(c, &all_remove_trees)
                        })
                    || slot_transitive_deps(&check_report.resolved, &align_path)
                        .iter()
                        .any(|c| {
                            affected_slots.contains(c)
                                || path_under_any_prefix(c, &all_remove_trees)
                        }));
            let any_meta_proof_affected = check_report.resolved.slots.keys().any(|p| {
                if match_meta_slot(p, "proof").is_none() {
                    return false;
                }
                if force_hoare
                    || affected_slots.contains(p)
                    || path_under_any_prefix(p, &all_remove_trees)
                {
                    return true;
                }
                let cone = slot_transitive_deps(&check_report.resolved, p);
                cone.iter().any(|c| {
                    affected_slots.contains(c) || path_under_any_prefix(c, &all_remove_trees)
                })
            });

            let (verified_witnesses, mut tier2_envs) = if fn_log_add_affected
                || any_meta_proof_affected
            {
                // `R1H-HB-05`: Tier 2 requires locally verified witnesses (ignoring `TrustedExternally`)
                // and stages `Witness` envelopes into the same atomic CAS transaction as the rebased commit
                // so a CAS retry/conflict persists zero orphan `Witness` envelopes.
                match self.verify_resolved_hoare_inner(&check_report.resolved, project, true, false)
                {
                    Ok((_, wits, wit_envs, _)) => (wits, wit_envs),
                    Err(e) => {
                        return Ok(LandOutcome::Tier2VerificationFailed {
                            target_head,
                            changed_deps,
                            error: format!("Hoare re-verification failed: {e}"),
                        });
                    }
                }
            } else {
                (verified_draft_witnesses.clone(), Vec::new())
            };

            let (rebased_commit_h, rebased_envs) = self.build_rebased_specs_and_commit_envelopes(
                &target_head,
                &rebased_spec,
                &step_spec_nodes,
                &step_specs,
                &draft_deltas,
                &refreshed_reads,
                &refreshed_writes,
                &verified_witnesses,
                draft_entry.change_id.clone(),
                &draft_commit.author,
                &draft_commit.message,
                "tier-2 re-verified",
            );
            tier2_envs.extend(rebased_envs);

            #[cfg(test)]
            fire_occ_hook(OccHookPoint::Tier2, attempt);
            match self.backend.cas_put_envelopes_and_swap_ref(
                &tier2_envs,
                Some(&target_head),
                &RefEntry {
                    project: project.to_string(),
                    ref_name: target_ref.to_string(),
                    kind: target_entry.kind,
                    commit_hash: rebased_commit_h.clone(),
                    base_commit: target_entry.base_commit.clone(),
                    change_id: draft_entry.change_id.clone(),
                    updated_at: now_unix_s(),
                },
            )? {
                CasSwapOutcome::Swapped => {
                    let records =
                        build_discovery_records(project, target_ref, &check_report.resolved);
                    let _ = self
                        .backend
                        .replace_discovery_records(project, target_ref, &records);
                    return Ok(LandOutcome::Tier2Reverified {
                        new_commit: rebased_commit_h,
                        rebased_onto: target_head,
                        changed_deps,
                        rechecked_slots: check_report.checked_slots,
                    });
                }
                CasSwapOutcome::Mismatch { .. } => continue,
            }
        }

        Err(DbError::CasConflict {
            project: project.to_string(),
            ref_name: target_ref.to_string(),
        })
    }

    /// Retain ONLY witness hashes that exist locally as `NodeKind::Witness` envelopes whose
    /// `vc.goal_hash() == claimed_goal` AND whose exact `(backend, witness_trace)` matches a
    /// `VerifiedLocally` row in `cache.sqlite` at `CHECKER_VERSION` OR passes live local
    /// verification (`R17-S5-02`, `R18-HC-03`).
    fn filter_verified_witnesses(
        &self,
        witnesses: &[ContentHash],
    ) -> Result<(Vec<ContentHash>, bool), DbError> {
        let mut out = Vec::with_capacity(witnesses.len());
        let mut all_ok = true;
        for wh in witnesses {
            let Some(env) = self.backend.get_envelope(wh)? else {
                all_ok = false;
                continue;
            };
            if env.kind != NodeKind::Witness {
                all_ok = false;
                continue;
            }
            let Ok(wit) = crate::codec::unpack_witness_envelope(&env) else {
                all_ok = false;
                continue;
            };
            let actual_goal = wit.vc.goal_hash();
            if actual_goal != wit.claimed_goal {
                all_ok = false;
                continue;
            }
            let verified = match self.backend.get_proof_cert(actual_goal)? {
                Some(c)
                    if c.status == VerificationStatus::VerifiedLocally
                        && c.checker_ver == CHECKER_VERSION =>
                {
                    (c.backend == wit.backend && c.witness_trace == wit.witness_trace)
                        || matches!(
                            glam_verify::verify_witness_locally(&wit.vc, &wit.witness_trace),
                            glam_verify::VerifyOutcome::Valid(_)
                        )
                }
                _ => false,
            };
            if verified {
                out.push(wh.clone());
            } else {
                all_ok = false;
            }
        }
        Ok((out, all_ok))
    }

    /// Persist all rebased `SpecNode`s AND the linear chain of rebased `CommitNode`s (one per
    /// Build the rebased `SpecNode` + `CommitNode` envelopes in memory so the caller can
    /// persist them + CAS-swap the target ref in ONE single `BEGIN IMMEDIATE` transaction
    /// (`R19-S5-02`, `R20-HC-05`, `R1V-S5-08`).
    #[allow(clippy::too_many_arguments)]
    fn build_rebased_specs_and_commit_envelopes(
        &self,
        target_head: &ContentHash,
        rebased_spec: &ContentHash,
        step_spec_nodes: &[SpecNode],
        step_specs: &[ContentHash],
        draft_deltas: &[SpecDelta],
        final_reads: &FootprintSummary,
        final_writes: &[SlotPath],
        final_witnesses: &[ContentHash],
        change_id: Option<String>,
        author: &str,
        message: &str,
        tag: &str,
    ) -> (ContentHash, Vec<CasEnvelope>) {
        let ts = now_unix_s();
        if draft_deltas.is_empty() {
            let env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![target_head.clone()],
                    root_spec: rebased_spec.clone(),
                    delta: Some(SpecDelta::default()),
                    read_set: final_reads.clone(),
                    write_set: final_writes.to_vec(),
                    witnesses: final_witnesses.to_vec(),
                    change_id,
                    author: author.to_string(),
                    message: format!("{message} ({tag} onto {})", target_head.short_hex()),
                    timestamp_s: ts,
                },
                HashAlg::Blake3_256,
            );
            let h = env.content_hash();
            return (h, vec![env]);
        }
        let total = draft_deltas.len();
        let mut envelopes: Vec<CasEnvelope> = Vec::with_capacity(step_spec_nodes.len() + total);
        for snode in step_spec_nodes {
            envelopes.push(snode.to_envelope(HashAlg::Blake3_256));
        }
        let mut cur_parent = target_head.clone();
        for (idx, (step_spec, step_delta)) in step_specs.iter().zip(draft_deltas.iter()).enumerate()
        {
            let is_tip = idx + 1 == total;
            let step_msg = if is_tip {
                format!("{message} ({tag} onto {})", target_head.short_hex())
            } else {
                format!(
                    "{message} ({tag} step {}/{} onto {})",
                    idx + 1,
                    total,
                    target_head.short_hex()
                )
            };
            let env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![cur_parent],
                    root_spec: step_spec.clone(),
                    delta: Some(step_delta.clone()),
                    read_set: if is_tip {
                        final_reads.clone()
                    } else {
                        FootprintSummary::default()
                    },
                    write_set: if is_tip {
                        final_writes.to_vec()
                    } else {
                        collect_delta_writes(step_delta)
                    },
                    witnesses: if is_tip {
                        final_witnesses.to_vec()
                    } else {
                        Vec::new()
                    },
                    change_id: change_id.clone(),
                    author: author.to_string(),
                    message: step_msg,
                    timestamp_s: ts,
                },
                HashAlg::Blake3_256,
            );
            cur_parent = env.content_hash();
            envelopes.push(env);
        }
        (cur_parent, envelopes)
    }

    /// Hydrate any `ParentEdge::Static` specs referenced inside `delta` (including nested `Extend`
    /// sub-deltas) into an in-memory `SpecStore` without mutating `durable.sqlite` (`R16-HC-01`).
    fn hydrate_delta_static_refs(
        &self,
        store: &mut SpecStore,
        delta: &SpecDelta,
    ) -> Result<(), DbError> {
        let mut stack: Vec<&SpecDelta> = vec![delta];
        while let Some(d) = stack.pop() {
            for p in d
                .add_parents
                .iter()
                .chain(d.replace_parents.iter().flatten())
            {
                if let ParentEdge::Static { spec, .. } = p
                    && store.get(spec).is_none()
                {
                    self.hydrate_spec_into(spec.as_content_hash(), store)?;
                }
            }
            for c in &d.clauses {
                if let ClauseKind::Extend(sub) = &c.kind {
                    stack.push(sub);
                }
            }
        }
        Ok(())
    }

    /// Verify in memory (zero DB writes) that replaying `deltas` onto `base_spec_cas` reproduces
    /// `expected_resolved` identically (`R16-HC-01`: defeats Trojan `CommitNode`s whose recorded
    /// `delta` does not match their reviewed `root_spec`).
    fn verify_draft_deltas_match_resolved(
        &self,
        base_spec_cas: &ContentHash,
        deltas: &[SpecDelta],
        expected_resolved: &ResolvedObject,
    ) -> Result<(), DbError> {
        let (mut store, mut cur_sh) = self.hydrate_spec_store(base_spec_cas)?;
        for d in deltas {
            self.hydrate_delta_static_refs(&mut store, d)?;
            let new_spec = apply_delta_in_store(&store, &cur_sh, d)?;
            cur_sh = store.insert(new_spec);
        }
        let replayed = resolve_object(&mut store, cur_sh).map_err(|e| {
            DbError::InvalidInput(format!(
                "draft commit SpecDelta chain fails resolution when replayed on base: {e}"
            ))
        })?;
        let mismatch = replayed.firewall_digest != expected_resolved.firewall_digest
            || !diff_resolved_slot_paths(&replayed, expected_resolved).is_empty()
            || replayed.slots.len() != expected_resolved.slots.len()
            || replayed.slots.iter().any(|(p, rs)| {
                expected_resolved.slots.get(p).is_none_or(|es| {
                    slot_structurally_changed(rs, es)
                        || replayed.slot_provenance.get(p)
                            != expected_resolved.slot_provenance.get(p)
                })
            });
        if mismatch {
            return Err(DbError::InvalidInput(
                "draft commit SpecDelta chain does not match draft root_spec (tampered CommitNode)"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Bounded BFS collecting `base` and up to `limit` ancestors of `base` so merge-commit DAG
    /// traversals stop cleanly at pre-`base` ancestors without sweeping historical commits
    /// (`R1H-HB-07`, `R1H-HC-10`).
    fn collect_base_ancestors(
        &self,
        base: &ContentHash,
        limit: usize,
    ) -> Result<HashSet<ContentHash>, DbError> {
        let mut ancestors: HashSet<ContentHash> = HashSet::new();
        let mut queue = std::collections::VecDeque::new();
        ancestors.insert(base.clone());
        queue.push_back(base.clone());
        while let Some(cur) = queue.pop_front() {
            if ancestors.len() >= limit {
                break;
            }
            let c = match self.get_commit(&cur) {
                Ok(c) => c,
                // `R3V-S5-02`: shallow bundles may omit commits strictly below `base`; keep `cur`
                // recorded in `ancestors` as a stop marker instead of aborting `land_draft`!
                Err(DbError::UnknownCasNode(_)) if &cur != base => continue,
                Err(e) => return Err(e),
            };
            for p in &c.parents {
                if ancestors.len() >= limit {
                    break;
                }
                if ancestors.insert(p.clone()) {
                    queue.push_back(p.clone());
                }
            }
        }
        Ok(ancestors)
    }

    fn collect_draft_chain(
        &self,
        base: &ContentHash,
        tip: &ContentHash,
    ) -> Result<DraftChain, DbError> {
        // `R1V-S5-01` & `R1H-HC-10`: BFS ALL parents stopping at `base` (and at any pre-`base`
        // ancestor when a merge commit is encountered, bounded at 4096 commits) so multi-parent
        // merge side-branches are validated without sweeping pre-`base` history!
        let mut queue = std::collections::VecDeque::new();
        let mut visited: HashSet<ContentHash> = HashSet::new();
        let mut nodes: Vec<(ContentHash, CommitNode)> = Vec::new();
        let mut reached_base = tip == base;
        let mut has_merge_commit = false;
        let mut base_ancestors: Option<HashSet<ContentHash>> = None;

        if !reached_base {
            visited.insert(tip.clone());
            queue.push_back(tip.clone());
        }
        while let Some(cur) = queue.pop_front() {
            if base_ancestors.as_ref().is_some_and(|s| s.contains(&cur)) {
                continue;
            }
            if nodes.len() >= 4096 {
                return Err(DbError::InvalidInput(format!(
                    "draft DAG from {} to {} exceeds 4096 commit bound",
                    tip.short_hex(),
                    base.short_hex()
                )));
            }
            let c = self.get_commit(&cur)?;
            if c.parents.len() > 1 {
                has_merge_commit = true;
                if base_ancestors.is_none() {
                    base_ancestors = Some(self.collect_base_ancestors(base, 4096)?);
                }
            }
            for p in &c.parents {
                if p == base {
                    reached_base = true;
                } else if base_ancestors.as_ref().is_some_and(|s| s.contains(p)) {
                    // Pre-`base` ancestor reached via a merge side-branch: stop cleanly.
                } else if visited.insert(p.clone()) {
                    queue.push_back(p.clone());
                }
            }
            nodes.push((cur, c));
        }
        if !reached_base {
            return Err(DbError::InvalidInput(format!(
                "draft tip {} does not descend from base commit {} within 4096 commits",
                tip.short_hex(),
                base.short_hex()
            )));
        }
        // For linear chains (`!has_merge_commit`), `nodes` is `[tip, ..., child_of_base]`, so
        // reversing gives exact chronological `base -> tip` order for delta replay!
        nodes.reverse();

        let mut deltas = Vec::new();
        let mut writes = BTreeSet::new();
        let mut remove_trees = BTreeSet::new();
        let mut reads = FootprintSummary::default();
        let mut witnesses = Vec::new();
        let mut seen_witnesses: HashSet<ContentHash> = HashSet::new();
        let mut has_parent_mut = false;
        let mut has_destructive_parent_mut = false;
        let mut has_missing_delta = has_merge_commit;
        for (_, c) in nodes {
            // Accumulate every reachable commit's witnesses across ALL parents (`R20-HB-02`, `R1V-S5-01`).
            for wh in c.witnesses {
                if seen_witnesses.insert(wh.clone()) {
                    witnesses.push(wh);
                }
            }
            if let Some(d) = c.delta {
                if delta_has_parent_mut(&d) {
                    has_parent_mut = true;
                }
                if delta_has_destructive_parent_mut(&d) {
                    has_destructive_parent_mut = true;
                }
                for w in collect_delta_writes(&d) {
                    writes.insert(w);
                }
                for pfx in collect_delta_remove_trees(&d) {
                    remove_trees.insert(pfx);
                }
                if !has_merge_commit {
                    deltas.push(d);
                }
            } else if !has_missing_delta {
                let parent_spec = match c.parents.first() {
                    Some(p) => match self.get_commit(p) {
                        Ok(pc) => Some(pc.root_spec),
                        // `R3H-HB-03`: shallow cutoff parent absent from local DB -> mark missing delta!
                        Err(DbError::UnknownCasNode(_)) => None,
                        Err(e) => return Err(e),
                    },
                    None => None,
                };
                if parent_spec.as_ref() != Some(&c.root_spec) {
                    has_missing_delta = true;
                }
            }
            // Omit reads of slots written earlier in this SAME draft chain (`R2-S5-Low16`):
            // those values came from the draft itself, not from `base`/`target_head`!
            for (p, h) in c.read_set.interfaces {
                if !writes.contains(&p) {
                    reads.interfaces.entry(p).or_insert(h);
                }
            }
            for (p, h) in c.read_set.impls {
                if !writes.contains(&p) {
                    reads.impls.entry(p).or_insert(h);
                }
            }
            for w in c.write_set {
                writes.insert(w);
            }
            if c.read_set.artifact_guard.is_some() {
                reads.artifact_guard = c.read_set.artifact_guard;
            }
        }
        Ok(DraftChain {
            deltas,
            writes,
            remove_trees,
            reads,
            witnesses,
            has_parent_mut,
            has_destructive_parent_mut,
            has_missing_delta,
        })
    }

    fn collect_intervening_changes(
        &self,
        base: &ContentHash,
        target_head: &ContentHash,
    ) -> Result<InterveningChanges, DbError> {
        // `R1H-HB-07`: full-parent bounded BFS (4096 commits) with lazy `base_ancestors` pruning
        // so `remove_trees`, `has_parent_mut`, `writes`, and `reads` on merge side-branches are
        // never silently dropped while `trusted_linear_chain = false` still forces `semantic_diff`
        // and escalates out of Tier 1!
        let mut writes = BTreeSet::new();
        let mut remove_trees = BTreeSet::new();
        let mut reads = FootprintSummary::default();
        let mut has_parent_mut = false;
        let mut reached_base = target_head == base;
        let mut trusted_linear_chain = true;
        let mut queue = std::collections::VecDeque::new();
        let mut visited: HashSet<ContentHash> = HashSet::new();
        let mut base_ancestors: Option<HashSet<ContentHash>> = None;
        let mut steps = 0usize;

        if !reached_base {
            visited.insert(target_head.clone());
            queue.push_back(target_head.clone());
        }
        while let Some(cur) = queue.pop_front() {
            if base_ancestors.as_ref().is_some_and(|s| s.contains(&cur)) {
                continue;
            }
            if steps >= 4096 {
                trusted_linear_chain = false;
                break;
            }
            steps += 1;
            let c = match self.get_commit(&cur) {
                Ok(c) => c,
                // `R3H-HB-03`: shallow-imported ancestor commit strictly below `target_head`
                // degrades cleanly to `!trusted_linear_chain` (`semantic_diff` + Tier-2)!
                Err(DbError::UnknownCasNode(_)) if &cur != target_head => {
                    trusted_linear_chain = false;
                    continue;
                }
                Err(e) => return Err(e),
            };
            // Multi-parent merge commits or `delta: None` commits that modified `root_spec`
            // cannot rely solely on recorded `write_set`/`read_set`; fall back to `semantic_diff`
            // and escalate out of Tier 1 (`R4-S5-04`).
            if c.parents.len() > 1 {
                trusted_linear_chain = false;
                if base_ancestors.is_none() {
                    base_ancestors = Some(self.collect_base_ancestors(base, 4096)?);
                }
            }
            if let Some(d) = &c.delta {
                if delta_has_parent_mut(d) {
                    has_parent_mut = true;
                }
                if delta_uses_trait_bundles(d) {
                    reads.artifact_guard.get_or_insert_with(|| {
                        ArtifactHash::from_digest(
                            glam_hash::CanonicalHasher::new(b"trait_bundle_guard").finish(),
                        )
                    });
                }
                for w in collect_delta_writes(d) {
                    writes.insert(w);
                }
                for pfx in collect_delta_remove_trees(d) {
                    remove_trees.insert(pfx);
                }
            } else {
                let parent_spec = match c.parents.first() {
                    Some(p) => match self.get_commit(p) {
                        Ok(pc) => Some(pc.root_spec),
                        // `R3H-HB-03`: shallow cutoff parent absent -> fall back to `semantic_diff`!
                        Err(DbError::UnknownCasNode(_)) => None,
                        Err(e) => return Err(e),
                    },
                    None => None,
                };
                if parent_spec.as_ref() != Some(&c.root_spec) {
                    trusted_linear_chain = false;
                }
            }
            for w in &c.write_set {
                writes.insert(w.clone());
            }
            for (p, h) in &c.read_set.interfaces {
                reads.interfaces.entry(p.clone()).or_insert(*h);
            }
            for (p, h) in &c.read_set.impls {
                reads.impls.entry(p.clone()).or_insert(*h);
            }
            if c.read_set.artifact_guard.is_some() {
                reads.artifact_guard = c.read_set.artifact_guard;
            }
            for p in &c.parents {
                if p == base {
                    reached_base = true;
                } else if base_ancestors.as_ref().is_some_and(|s| s.contains(p)) {
                    // Pre-`base` ancestor reached via merge side-branch: stop cleanly.
                } else if visited.insert(p.clone()) {
                    queue.push_back(p.clone());
                }
            }
        }
        let fully_tracked = reached_base && trusted_linear_chain;
        if !fully_tracked {
            // Fallback when histories diverged, merged, or contain `delta: None` commits:
            // compute exact `semantic_diff` so write conflicts are never missed!
            for entry in self.semantic_diff(base, target_head)? {
                writes.insert(entry.path);
            }
        }
        Ok(InterveningChanges {
            writes,
            remove_trees,
            reads,
            reached_base: fully_tracked,
            has_parent_mut,
        })
    }

    // =========================================================================
    // Semantic Diff, Closure Export/Import, Remotes, Cache Stats
    // =========================================================================

    pub fn semantic_diff_specs(
        &self,
        spec_a: &ContentHash,
        spec_b: &ContentHash,
    ) -> Result<Vec<SemanticDiffEntry>, DbError> {
        let obj_a = self.resolve_spec(spec_a)?;
        let obj_b = self.resolve_spec(spec_b)?;
        let mut all_paths: BTreeSet<SlotPath> = BTreeSet::new();
        all_paths.extend(obj_a.slots.keys().cloned());
        all_paths.extend(obj_b.slots.keys().cloned());

        let mut diffs = Vec::new();
        for path in all_paths {
            let a = obj_a.slots.get(&path);
            let b = obj_b.slots.get(&path);
            let is_doc_or_view = is_doc_or_view_meta(&path);

            match (a, b) {
                (None, Some(sb)) => diffs.push(SemanticDiffEntry {
                    path,
                    kind: if is_doc_or_view {
                        SemanticChangeKind::DocOrViewOnly
                    } else {
                        SemanticChangeKind::Added
                    },
                    old_iface: None,
                    new_iface: Some(sb.interface_hash()),
                    old_impl: None,
                    new_impl: sb.impl_hash(),
                }),
                (Some(sa), None) => diffs.push(SemanticDiffEntry {
                    path,
                    kind: if is_doc_or_view {
                        SemanticChangeKind::DocOrViewOnly
                    } else {
                        SemanticChangeKind::Removed
                    },
                    old_iface: Some(sa.interface_hash()),
                    new_iface: None,
                    old_impl: sa.impl_hash(),
                    new_impl: None,
                }),
                (Some(sa), Some(sb)) => {
                    let old_if = sa.interface_hash();
                    let new_if = sb.interface_hash();
                    let old_im = sa.impl_hash();
                    let new_im = sb.impl_hash();
                    if old_if == new_if && old_im == new_im {
                        continue;
                    }
                    let kind = if is_doc_or_view {
                        SemanticChangeKind::DocOrViewOnly
                    } else if old_im.is_none() && new_im.is_some() && old_if == new_if {
                        SemanticChangeKind::AbstractFulfilled
                    } else if old_if != new_if {
                        SemanticChangeKind::InterfaceOrContractChanged
                    } else {
                        SemanticChangeKind::ImplementationOnly
                    };
                    diffs.push(SemanticDiffEntry {
                        path,
                        kind,
                        old_iface: Some(old_if),
                        new_iface: Some(new_if),
                        old_impl: old_im,
                        new_impl: new_im,
                    });
                }
                (None, None) => {}
            }
        }
        Ok(diffs)
    }

    pub fn semantic_diff(
        &self,
        commit_a: &ContentHash,
        commit_b: &ContentHash,
    ) -> Result<Vec<SemanticDiffEntry>, DbError> {
        let (sa, _) = self.resolve_cas_to_spec(commit_a)?;
        let (sb, _) = self.resolve_cas_to_spec(commit_b)?;
        self.semantic_diff_specs(&sa, &sb)
    }

    /// Zero-parse topological leaf-first traversal over `CasEnvelope::refs`.
    pub fn collect_closure_topo(
        &self,
        roots: &[ContentHash],
        include_witnesses: bool,
    ) -> Result<Vec<CasEnvelope>, DbError> {
        self.collect_closure_topo_bounded(roots, include_witnesses, usize::MAX, usize::MAX)
    }

    /// Bounded zero-parse topological traversal aborting early before OOM if `max_envelopes` or
    /// `max_bytes` is exceeded (`R2-S5-08`).
    pub fn collect_closure_topo_bounded(
        &self,
        roots: &[ContentHash],
        include_witnesses: bool,
        max_envelopes: usize,
        max_bytes: usize,
    ) -> Result<Vec<CasEnvelope>, DbError> {
        let mut visited = HashSet::new();
        let mut out = Vec::new();
        let mut approx_bytes = 0usize;
        for root in roots {
            let mut stack: Vec<(ContentHash, Option<CasEnvelope>)> = vec![(root.clone(), None)];
            while let Some((hash, ready_env)) = stack.pop() {
                if let Some(env) = ready_env {
                    out.push(env);
                    continue;
                }
                if !visited.insert(hash.clone()) {
                    continue;
                }
                let env = self
                    .backend
                    .get_envelope(&hash)?
                    .ok_or_else(|| DbError::UnknownCasNode(hash.clone()))?;
                if env.kind == NodeKind::Witness && !include_witnesses {
                    continue;
                }
                if out.len().saturating_add(stack.len()).saturating_add(1) > max_envelopes
                    && visited.len() > max_envelopes
                {
                    return Err(DbError::LimitExceeded(format!(
                        "CAS closure exceeds {max_envelopes} envelope limit"
                    )));
                }
                let env_est = env.body.len().saturating_add(env.refs.len() * 36 + 64);
                approx_bytes = approx_bytes.saturating_add(env_est);
                if approx_bytes > max_bytes {
                    return Err(DbError::LimitExceeded(format!(
                        "CAS closure exceeds {max_bytes} byte limit"
                    )));
                }
                let children: Vec<ContentHash> =
                    if !include_witnesses && env.kind == NodeKind::Commit {
                        // Skip `commit.witnesses` refs when `include_witnesses == false` so
                        // witness-stripped commits re-export cleanly without `UnknownCasNode` (`R17-S5-02`)!
                        let commit = unpack_commit_envelope(&env)?;
                        if commit.witnesses.is_empty() {
                            env.refs.clone()
                        } else {
                            let wit_set: HashSet<&ContentHash> = commit.witnesses.iter().collect();
                            env.refs
                                .iter()
                                .filter(|r| !wit_set.contains(r))
                                .cloned()
                                .collect()
                        }
                    } else {
                        env.refs.clone()
                    };
                stack.push((hash, Some(env)));
                for child in children.into_iter().rev() {
                    if !visited.contains(&child) {
                        stack.push((child, None));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Refresh `discovery_index` rows for `(project, ref_name)` from `commit_hash` (`R2-S5-11`).
    pub fn refresh_discovery_for_ref(
        &self,
        project: &str,
        ref_name: &str,
        commit_hash: &ContentHash,
    ) -> Result<(), DbError> {
        if let Ok(resolved) = self.resolve_commit(commit_hash) {
            let records = build_discovery_records(project, ref_name, &resolved);
            let _ = self
                .backend
                .replace_discovery_records(project, ref_name, &records);
        }
        Ok(())
    }

    /// Export a commit or spec closure (plus optional verified witnesses) into `glam-bundle-v1` bytes.
    pub fn export_bundle(
        &self,
        project: &str,
        ref_name: &str,
        root_hash: &ContentHash,
        with_proofs: bool,
    ) -> Result<(Vec<u8>, ExportSummary), DbError> {
        let mut roots = vec![root_hash.clone()];
        if with_proofs {
            let (root_spec, _) = self.resolve_cas_to_spec(root_hash)?;
            let (_, witness_hashes, _) = self.verify_spec_hoare(&root_spec, project)?;
            roots.extend(witness_hashes);
        }
        let envelopes = self.collect_closure_topo(&roots, with_proofs)?;
        let witness_count = envelopes
            .iter()
            .filter(|e| e.kind == NodeKind::Witness)
            .count();
        // Only emit a `0x02` ref hint when `root_hash` is an actual `NodeKind::Commit` and
        // `(project, ref_name)` is a valid ref target (`R2-S5-Low15`).
        let root_is_commit = self
            .backend
            .get_envelope(root_hash)?
            .is_some_and(|e| e.kind == NodeKind::Commit);
        let hints = if root_is_commit && validate_ref_target(project, ref_name).is_ok() {
            vec![(project.to_string(), ref_name.to_string(), root_hash.clone())]
        } else {
            vec![]
        };
        let bytes = encode_bundle(&envelopes, &hints);
        let summary = ExportSummary {
            envelopes: envelopes.len(),
            witnesses: witness_count,
            bytes: bytes.len(),
            root_hash: root_hash.clone(),
        };
        Ok((bytes, summary))
    }

    /// Import a `glam-bundle-v1` archive (verifies all proofs eagerly by default!).
    /// Validates ref targets, protects `user` from untrusted bundle ref hints (AUD-074),
    /// binds `--as` atomically in Phase 1 (`R2-S5-06`), and refreshes `discovery_index` (AUD-081).
    pub fn import_bundle(
        &self,
        bytes: &[u8],
        project_override: Option<(&str, &str)>,
        mode: &ProofImportMode,
    ) -> Result<ImportSummary, DbError> {
        self.import_bundle_with_protected_users(bytes, project_override, &["user"], mode)
    }

    /// Import a `glam-bundle-v1` archive protecting `"user"` plus any custom `-u` profile names
    /// from untrusted `0x02` ref hints, validating `--as` and Commit bodies atomically in Phase 1 (`R2-S5-06`).
    pub fn import_bundle_with_protected_users(
        &self,
        bytes: &[u8],
        project_override: Option<(&str, &str)>,
        protected_users: &[&str],
        mode: &ProofImportMode,
    ) -> Result<ImportSummary, DbError> {
        let project_hint = project_override.map(|(p, _)| p).unwrap_or("imported");
        let summary = decode_and_import_bundle_with_refs(
            &self.backend,
            bytes,
            project_hint,
            project_override,
            protected_users,
            mode,
            true,
            now_unix_s(),
        )?;

        // Deduplicate `(project, ref_name)` (last-write-wins) so duplicate RefHints in an imported
        // bundle cannot trigger repeated full object hydration/resolution (`R16-HC-07`).
        let mut refs_to_refresh: std::collections::BTreeMap<(String, String), ContentHash> =
            std::collections::BTreeMap::new();
        if let Some((proj, ref_name)) = project_override {
            let commit_h = summary
                .ref_hints
                .first()
                .map(|(_, _, h)| h.clone())
                .or_else(|| summary.last_commit.clone())
                .ok_or_else(|| {
                    DbError::InvalidBundle(format!(
                        "bundle contains no commit envelope to bind to '{proj}/{ref_name}'"
                    ))
                })?;
            refs_to_refresh.insert((proj.to_string(), ref_name.to_string()), commit_h);
        } else {
            for (proj, ref_name, commit_h) in &summary.ref_hints {
                refs_to_refresh.insert((proj.clone(), ref_name.clone()), commit_h.clone());
            }
        }

        // Memoize `get_commit` by `commit_h` (`R19-S5-04`) AND `resolve_spec` +
        // `build_discovery_records_budgeted` by `root_spec` (`R1V-S5-02`), share ONE cumulative
        // eval-call budget + unique-spec cap across the whole import, cap total rows at
        // `MAX_IMPORT_DISCOVERY_ROWS`, and persist in ONE SQLite transaction (`R20-HC-01`).
        let mut commit_to_spec: HashMap<ContentHash, Option<ContentHash>> = HashMap::new();
        let mut records_by_spec: HashMap<ContentHash, Vec<DiscoveryRecord>> = HashMap::new();
        let mut batch_plan: Vec<(&str, &str, Option<ContentHash>, usize)> = Vec::new();
        let mut total_rows = 0usize;
        let mut total_eval_calls = 0usize;
        for ((proj, ref_name), commit_h) in &refs_to_refresh {
            if total_rows >= MAX_IMPORT_DISCOVERY_ROWS {
                // Still clear any stale rows for overwritten refs without adding new rows.
                batch_plan.push((proj.as_str(), ref_name.as_str(), None, 0));
                continue;
            }
            let spec_opt = commit_to_spec
                .entry(commit_h.clone())
                .or_insert_with(|| self.get_commit(commit_h).ok().map(|c| c.root_spec))
                .clone();
            let Some(spec_h) = spec_opt else {
                batch_plan.push((proj.as_str(), ref_name.as_str(), None, 0));
                continue;
            };
            if !records_by_spec.contains_key(&spec_h) {
                if records_by_spec.len() >= MAX_IMPORT_DISCOVERY_SPECS {
                    batch_plan.push((proj.as_str(), ref_name.as_str(), None, 0));
                    continue;
                }
                let recs = self
                    .resolve_spec(&spec_h)
                    .ok()
                    .map(|resolved| {
                        build_discovery_records_budgeted(
                            "",
                            "",
                            &resolved,
                            &mut total_eval_calls,
                            MAX_IMPORT_DISCOVERY_EVAL_CALLS,
                        )
                    })
                    .unwrap_or_default();
                records_by_spec.insert(spec_h.clone(), recs);
            }
            let recs = &records_by_spec[&spec_h];
            let take = recs.len().min(MAX_IMPORT_DISCOVERY_ROWS - total_rows);
            total_rows += take;
            batch_plan.push((proj.as_str(), ref_name.as_str(), Some(spec_h), take));
        }
        if !batch_plan.is_empty() {
            let batches: Vec<(&str, &str, &[DiscoveryRecord])> = batch_plan
                .iter()
                .map(|(p, r, sh_opt, take)| {
                    let slice: &[DiscoveryRecord] = match sh_opt {
                        Some(sh) => &records_by_spec[sh][..*take],
                        None => &[],
                    };
                    (*p, *r, slice)
                })
                .collect();
            let _ = self.backend.replace_discovery_records_batch(&batches);
        }
        Ok(summary)
    }

    pub fn list_projects(&self) -> Result<Vec<String>, DbError> {
        self.backend.list_projects()
    }

    pub fn list_refs(&self, project: Option<&str>) -> Result<Vec<RefEntry>, DbError> {
        self.backend.list_refs(project)
    }

    pub fn get_ref(&self, project: &str, ref_name: &str) -> Result<Option<RefEntry>, DbError> {
        self.backend.get_ref(project, ref_name)
    }

    pub fn upsert_ref(&self, entry: &RefEntry) -> Result<(), DbError> {
        self.backend.upsert_ref(entry)
    }

    pub fn search_discovery(
        &self,
        query: &str,
        project: Option<&str>,
    ) -> Result<Vec<DiscoveryRecord>, DbError> {
        self.backend.search_discovery(query, project)
    }

    pub fn cache_stats(&self) -> Result<CacheStats, DbError> {
        self.backend.cache_stats()
    }

    pub fn clear_cache(&self, category: Option<&str>, keep_proofs: bool) -> Result<u64, DbError> {
        self.backend.clear_cache(category, keep_proofs)
    }

    pub fn upsert_remote(&self, name: &str, url: &str) -> Result<(), DbError> {
        self.backend.upsert_remote(name, url)
    }

    pub fn list_remotes(&self) -> Result<Vec<RemoteEntry>, DbError> {
        self.backend.list_remotes()
    }

    pub fn get_remote(&self, name: &str) -> Result<Option<RemoteEntry>, DbError> {
        self.backend.get_remote(name)
    }

    pub fn upsert_remote_ref(&self, entry: &RemoteRefEntry) -> Result<(), DbError> {
        self.backend.upsert_remote_ref(entry)
    }

    pub fn list_remote_refs(&self, remote: Option<&str>) -> Result<Vec<RemoteRefEntry>, DbError> {
        self.backend.list_remote_refs(remote)
    }

    pub fn list_all_proof_certs(&self) -> Result<Vec<StoredProofCert>, DbError> {
        self.backend.list_all_proof_certs()
    }
}

struct InterveningChanges {
    writes: BTreeSet<SlotPath>,
    remove_trees: BTreeSet<SlotPath>,
    reads: FootprintSummary,
    reached_base: bool,
    has_parent_mut: bool,
}

struct DraftChain {
    deltas: Vec<SpecDelta>,
    writes: BTreeSet<SlotPath>,
    remove_trees: BTreeSet<SlotPath>,
    reads: FootprintSummary,
    witnesses: Vec<ContentHash>,
    has_parent_mut: bool,
    has_destructive_parent_mut: bool,
    has_missing_delta: bool,
}

/// Apply `delta` onto `base_sh` purely in memory inside `store` without mutating `durable.sqlite`
/// (`R20-HC-05`: unified across `commit_delta_on_ref_expect_base`, `land_draft`, and
/// `verify_draft_deltas_match_resolved`).
fn apply_delta_in_store(
    store: &SpecStore,
    base_sh: &SpecHash,
    delta: &SpecDelta,
) -> Result<SpecNode, DbError> {
    if delta.remove_parents.is_empty() && delta.replace_parents.is_none() {
        let mut child = SpecNode::new().with_parent(ParentEdge::static_parent(base_sh.clone()));
        child.parents.extend(delta.add_parents.iter().cloned());
        child.clauses.extend(delta.clauses.iter().cloned());
        Ok(child)
    } else {
        let mut modified = store
            .get(base_sh)
            .ok_or_else(|| DbError::UnknownSpecHash(base_sh.clone()))?
            .clone();
        if let Some(repl) = &delta.replace_parents {
            modified.parents = repl.clone();
        }
        if !delta.remove_parents.is_empty() {
            modified.parents.retain(|e| match e {
                ParentEdge::Static { spec, .. } => !delta.remove_parents.contains(spec),
                ParentEdge::LateBound { .. } => true,
            });
        }
        modified.parents.extend(delta.add_parents.iter().cloned());
        modified.clauses.extend(delta.clauses.iter().cloned());
        Ok(modified)
    }
}

fn delta_has_parent_mut(delta: &SpecDelta) -> bool {
    if !delta.add_parents.is_empty()
        || !delta.remove_parents.is_empty()
        || delta.replace_parents.is_some()
    {
        return true;
    }
    delta
        .clauses
        .iter()
        .any(|c| matches!(&c.kind, ClauseKind::Extend(sub) if delta_has_parent_mut(sub)))
}

fn delta_has_destructive_parent_mut(delta: &SpecDelta) -> bool {
    if !delta.remove_parents.is_empty() || delta.replace_parents.is_some() {
        return true;
    }
    delta.clauses.iter().any(
        |c| matches!(&c.kind, ClauseKind::Extend(sub) if delta_has_destructive_parent_mut(sub)),
    )
}

/// Returns true iff `root` contains any second-class trait bundle construct
/// (`UsingPi`, `UsingLam`, `Bundle`, `BundleVar`), which is erased during Phase 5 (`R4-S5-01`).
fn term_uses_trait_bundle(root: &ObjTerm) -> bool {
    let mut stack = vec![root];
    while let Some(t) = stack.pop() {
        if matches!(
            t,
            ObjTerm::UsingPi { .. }
                | ObjTerm::UsingLam { .. }
                | ObjTerm::Bundle { .. }
                | ObjTerm::BundleVar { .. }
        ) {
            return true;
        }
        let _ = t.try_visit_children(&mut |_, child| -> Result<(), ()> {
            stack.push(child);
            Ok(())
        });
    }
    false
}

fn body_uses_trait_bundle(body: &SlotBody) -> bool {
    match body {
        SlotBody::Term { term, deps: _ } => term_uses_trait_bundle(term),
        SlotBody::DataSchema {
            params,
            indices,
            is_prop: _,
            is_opaque: _,
            mode: _,
            deps: _,
        } => params
            .iter()
            .chain(indices.iter())
            .any(|(_, ty)| term_uses_trait_bundle(ty)),
        SlotBody::CtorField {
            fields,
            ret_indices,
            deps: _,
        } => {
            fields.iter().any(|(_, ty)| term_uses_trait_bundle(ty))
                || ret_indices.iter().any(term_uses_trait_bundle)
        }
        SlotBody::StructField { field_ty, deps: _ } => term_uses_trait_bundle(field_ty),
        SlotBody::StructSchema {
            is_opaque: _,
            mode: _,
        } => false,
    }
}

fn delta_uses_trait_bundles(delta: &SpecDelta) -> bool {
    delta.clauses.iter().any(|c| match &c.kind {
        ClauseKind::Abstract { contract, .. } => term_uses_trait_bundle(contract),
        ClauseKind::Default { contract, body } => {
            contract.as_ref().is_some_and(term_uses_trait_bundle) || body_uses_trait_bundle(body)
        }
        ClauseKind::Introduce { contract, body } | ClauseKind::Replace { contract, body } => {
            term_uses_trait_bundle(contract) || body_uses_trait_bundle(body)
        }
        ClauseKind::Override { contract, body, .. } => {
            contract.as_ref().is_some_and(term_uses_trait_bundle) || body_uses_trait_bundle(body)
        }
        ClauseKind::Extend(sub) => delta_uses_trait_bundles(sub),
        ClauseKind::Remove | ClauseKind::RemoveTree => false,
    })
}

/// Collect EVERY raw user-slot symbol referenced by `slot` (skipping disjoint `:`-prefixed
/// runtime builtins, WITHOUT filtering out symbols absent from `obj.slots`, so newly introduced
/// user slots are caught by OCC write-skew detection, `R4-S5-02`, `R2V-S5-02`).
fn collect_slot_raw_refs(slot: &ResolvedSlot, out: &mut BTreeSet<SlotPath>) {
    for dep in slot.all_deps() {
        out.insert(dep.path().clone());
    }
    match slot {
        ResolvedSlot::DataDecl {
            params,
            indices,
            ctors,
            is_prop: _,
            is_opaque: _,
            mode: _,
            impl_deps,
            interface_hash: _,
            impl_hash: _,
        } => {
            out.extend(impl_deps.iter().cloned());
            for (_, pty) in params.iter().chain(indices.iter()) {
                collect_term_slot_refs(pty, out);
            }
            for ctor in ctors {
                for (_, fty) in &ctor.fields {
                    collect_term_slot_refs(fty, out);
                }
                for ridx in &ctor.ret_indices {
                    collect_term_slot_refs(ridx, out);
                }
            }
        }
        ResolvedSlot::StructDecl {
            fields,
            is_opaque: _,
            mode: _,
            impl_deps,
            interface_hash: _,
            impl_hash: _,
        } => {
            out.extend(impl_deps.iter().cloned());
            for (_, fty) in fields {
                collect_term_slot_refs(fty, out);
            }
        }
        ResolvedSlot::Abstract {
            contract,
            impl_deps,
            interface_hash: _,
        } => {
            out.extend(impl_deps.iter().cloned());
            collect_term_slot_refs(contract, out);
        }
        ResolvedSlot::Term {
            contract,
            layers,
            interface_hash: _,
            impl_hash: _,
            contract_replaced: _,
        } => {
            collect_term_slot_refs(contract, out);
            for layer in layers {
                collect_term_slot_refs(&layer.term, out);
            }
        }
    }
}

/// Structural (non-transitive) equality check on a `ResolvedSlot`'s own definition, ignoring
/// transitive `InterfaceHash`/`ImplHash` cascades from `(:unfold ...)` dependencies while
/// faithfully tracking every schema/layer/index/prop field (`R2-S5-02`, `R10-S5-04`, `R2V-S5-01`).
fn slot_structurally_changed(old: &ResolvedSlot, new: &ResolvedSlot) -> bool {
    match (old, new) {
        (
            ResolvedSlot::Abstract {
                contract: c1,
                impl_deps: d1,
                interface_hash: _,
            },
            ResolvedSlot::Abstract {
                contract: c2,
                impl_deps: d2,
                interface_hash: _,
            },
        ) => c1 != c2 || d1 != d2,
        (
            ResolvedSlot::Term {
                contract: c1,
                layers: l1,
                contract_replaced: cr1,
                interface_hash: _,
                impl_hash: _,
            },
            ResolvedSlot::Term {
                contract: c2,
                layers: l2,
                contract_replaced: cr2,
                interface_hash: _,
                impl_hash: _,
            },
        ) => {
            c1 != c2
                || cr1 != cr2
                || l1.len() != l2.len()
                || l1.iter().zip(l2.iter()).any(|(a, b)| {
                    a.term != b.term
                        || a.contract != b.contract
                        || a.uses_prior != b.uses_prior
                        || a.prior_mult != b.prior_mult
                        || a.deps != b.deps
                })
        }
        (
            ResolvedSlot::DataDecl {
                params: p1,
                indices: idx1,
                ctors: c1,
                is_prop: ip1,
                is_opaque: o1,
                mode: m1,
                impl_deps: d1,
                interface_hash: _,
                impl_hash: _,
            },
            ResolvedSlot::DataDecl {
                params: p2,
                indices: idx2,
                ctors: c2,
                is_prop: ip2,
                is_opaque: o2,
                mode: m2,
                impl_deps: d2,
                interface_hash: _,
                impl_hash: _,
            },
        ) => p1 != p2 || idx1 != idx2 || c1 != c2 || ip1 != ip2 || o1 != o2 || m1 != m2 || d1 != d2,
        (
            ResolvedSlot::StructDecl {
                fields: f1,
                is_opaque: o1,
                mode: m1,
                impl_deps: d1,
                interface_hash: _,
                impl_hash: _,
            },
            ResolvedSlot::StructDecl {
                fields: f2,
                is_opaque: o2,
                mode: m2,
                impl_deps: d2,
                interface_hash: _,
                impl_hash: _,
            },
        ) => f1 != f2 || o1 != o2 || m1 != m2 || d1 != d2,
        (
            ResolvedSlot::Abstract { .. }
            | ResolvedSlot::Term { .. }
            | ResolvedSlot::DataDecl { .. }
            | ResolvedSlot::StructDecl { .. },
            ResolvedSlot::Abstract { .. }
            | ResolvedSlot::Term { .. }
            | ResolvedSlot::DataDecl { .. }
            | ResolvedSlot::StructDecl { .. },
        ) => true,
    }
}

/// Fast in-memory diff of every `SlotPath` added, removed, structurally modified, or having
/// changed Phase-3 provenance (`Default` vs `Introduce`, `Removed` vs absent, contracted vs
/// uncontracted `Default`) between two resolved objects (`R2-S5-03`, `R2-S5-04`, `R9-S5-03`).
fn diff_resolved_slot_paths(old: &ResolvedObject, new: &ResolvedObject) -> Vec<SlotPath> {
    let mut changed: BTreeSet<SlotPath> = BTreeSet::new();
    for (p, new_slot) in &new.slots {
        match old.slots.get(p) {
            None => {
                changed.insert(p.clone());
            }
            Some(old_slot) => {
                if slot_structurally_changed(old_slot, new_slot)
                    || old.slot_provenance.get(p) != new.slot_provenance.get(p)
                    || old.schema_ref_deps.get(p) != new.schema_ref_deps.get(p)
                {
                    changed.insert(p.clone());
                }
            }
        }
    }
    for p in old.slots.keys() {
        if !new.slots.contains_key(p) {
            changed.insert(p.clone());
        }
    }
    for (p, new_prov) in &new.slot_provenance {
        if old.slot_provenance.get(p) != Some(new_prov) {
            changed.insert(p.clone());
        }
    }
    for p in old.slot_provenance.keys() {
        if !new.slot_provenance.contains_key(p) {
            changed.insert(p.clone());
        }
    }
    changed.into_iter().collect()
}

/// Iteratively collect every slot path referenced via `Global`, `DataTy`, or `Ctor` inside `root`
/// (captures transitive schema edges across `DataDecl`/`StructDecl`/`Abstract`, `R3-S5-01`).
fn collect_term_slot_refs(root: &Term, out: &mut BTreeSet<SlotPath>) {
    let mut stack = vec![root];
    while let Some(t) = stack.pop() {
        match t {
            Term::Global(GlobalKey::Slot(name)) => {
                out.insert(SlotPath::from_dotted(name));
            }
            Term::DataTy { name, .. }
            | Term::Ctor {
                data_name: name, ..
            } => {
                out.insert(SlotPath::from_dotted(name));
            }
            _ => {}
        }
        let _ = t.try_visit_children(&mut |_, child| -> Result<(), ()> {
            stack.push(child);
            Ok(())
        });
    }
}

/// Complete transitive dependency cone of `root` in `obj` covering static QTT `all_deps()`,
/// `eval_cone`, AND direct term-level type/schema edges across `DataDecl`/`StructDecl`/`Abstract`
/// (`R2-S5-01`, `R2-S5-02`, `R3-S5-01`).
fn slot_transitive_deps(obj: &ResolvedObject, root: &SlotPath) -> BTreeSet<SlotPath> {
    let mut visited: BTreeSet<SlotPath> = eval_cone(obj, root).into_iter().collect();
    let mut stack: Vec<SlotPath> = vec![root.clone()];
    stack.extend(visited.iter().cloned());
    let mut term_refs: BTreeSet<SlotPath> = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if let Some(slot) = obj.slots.get(&cur) {
            term_refs.clear();
            collect_slot_raw_refs(slot, &mut term_refs);
            for dp in &term_refs {
                if obj.slots.contains_key(dp) && visited.insert(dp.clone()) {
                    stack.push(dp.clone());
                }
            }
            if let Some(srefs) = obj.schema_ref_deps.get(&cur) {
                for dp in srefs {
                    if obj.slots.contains_key(dp) && visited.insert(dp.clone()) {
                        stack.push(dp.clone());
                    }
                }
            }
        }
    }
    visited
}

pub fn collect_static_spec_refs(spec: &SpecNode, out: &mut Vec<SpecHash>) {
    out.extend(glam_obj::collect_spec_refs(spec));
}

pub fn collect_delta_static_spec_refs(delta: &SpecDelta, out: &mut Vec<SpecHash>) {
    out.extend(glam_obj::collect_delta_refs(delta));
}

/// Collect exact leaf write paths touched by a `SpecDelta` (recursing cleanly through `Extend`
/// so two agents extending disjoint sub-slots of the same nested object do NOT collide!).
pub fn collect_delta_writes(delta: &SpecDelta) -> Vec<SlotPath> {
    let mut out = Vec::new();
    if !delta.add_parents.is_empty()
        || !delta.remove_parents.is_empty()
        || delta.replace_parents.is_some()
    {
        out.push(SlotPath::single("<parents>"));
    }
    collect_clause_writes(&SlotPath(vec![]), &delta.clauses, &mut out);
    out.sort();
    out.dedup();
    out
}

fn collect_clause_writes(prefix: &SlotPath, clauses: &[SlotClause], out: &mut Vec<SlotPath>) {
    for c in clauses {
        let full = if prefix.is_empty() {
            c.path.clone()
        } else {
            prefix.join(&c.path)
        };
        if let ClauseKind::Extend(sub) = &c.kind {
            if !sub.add_parents.is_empty()
                || !sub.remove_parents.is_empty()
                || sub.replace_parents.is_some()
            {
                out.push(full.join(&SlotPath::single("<parents>")));
            }
            collect_clause_writes(&full, &sub.clauses, out);
        } else {
            out.push(full);
        }
    }
}

/// Collect every user `SlotPath` referenced via `ReadDep` OR raw term global/data/ctor
/// references (skipping disjoint `:`-prefixed runtime builtins) inside a `SpecDelta`'s clauses.
pub(crate) fn collect_delta_reads(delta: &SpecDelta) -> Vec<SlotPath> {
    let mut out = Vec::new();
    collect_clause_reads(&SlotPath(vec![]), &delta.clauses, &mut out);
    out.sort();
    out.dedup();
    out
}

fn push_resolved_deps(prefix: &SlotPath, deps: &[ReadDep], out: &mut Vec<SlotPath>) {
    for d in deps {
        match SlotPath::resolve_relative(prefix, d.depth(), d.path()) {
            Ok(p) => out.push(p),
            Err((_, rel)) => out.push(rel),
        }
    }
}

fn push_term_reads(prefix: &SlotPath, root: &ObjTerm, out: &mut Vec<SlotPath>) {
    let push_rel =
        |depth: usize, path: &SlotPath, out: &mut Vec<SlotPath>| match SlotPath::resolve_relative(
            prefix, depth, path,
        ) {
            Ok(p) => out.push(p),
            Err((_, rel)) => out.push(rel),
        };
    let push_schema = |schema: &SchemaRef, out: &mut Vec<SlotPath>| match schema {
        SchemaRef::Final { depth, path } => push_rel(*depth, path, out),
        SchemaRef::RootAnchored(path) => out.push(path.clone()),
    };
    let mut stack = vec![root];
    while let Some(t) = stack.pop() {
        // `R1H-HA-04`: exhaustive match (no `_ => {}`) so every future `ObjTerm` variant carrying
        // `SlotRef` or `SchemaRef` is enforced at compile time!
        match t {
            ObjTerm::Slot(SlotRef::Final { depth, path } | SlotRef::Prior { depth, path }) => {
                push_rel(*depth, path, out);
            }
            ObjTerm::Slot(SlotRef::RootAnchored { path, .. }) => out.push(path.clone()),
            ObjTerm::DataTy { data, .. }
            | ObjTerm::Ctor { data, .. }
            | ObjTerm::MatchData { data, .. } => push_schema(data, out),
            ObjTerm::NewStruct { schema, .. }
            | ObjTerm::WithStruct { schema, .. }
            | ObjTerm::FocusField { schema, .. } => push_schema(schema, out),
            ObjTerm::ZoomStruct { outer, sub, .. } => {
                push_schema(outer, out);
                push_schema(sub, out);
            }
            ObjTerm::SplitState {
                outer, left, right, ..
            } => {
                push_schema(outer, out);
                push_schema(left, out);
                push_schema(right, out);
            }
            ObjTerm::UsingPi { trait_ref, .. }
            | ObjTerm::UsingLam { trait_ref, .. }
            | ObjTerm::BundleVar { trait_ref, .. } => push_schema(trait_ref, out),
            ObjTerm::Bundle {
                trait_ref,
                inst_ref,
                ..
            } => {
                push_schema(trait_ref, out);
                push_schema(inst_ref, out);
            }
            ObjTerm::Sort(_)
            | ObjTerm::Var(_)
            | ObjTerm::Builtin(_)
            | ObjTerm::Pi { .. }
            | ObjTerm::Lam { .. }
            | ObjTerm::App { .. }
            | ObjTerm::Let { .. }
            | ObjTerm::Sigma { .. }
            | ObjTerm::Pair { .. }
            | ObjTerm::LetPair { .. }
            | ObjTerm::UnitTy
            | ObjTerm::UnitVal
            | ObjTerm::BoolTy
            | ObjTerm::BoolVal(_)
            | ObjTerm::If { .. }
            | ObjTerm::IntTy(_)
            | ObjTerm::IntVal(_, _)
            | ObjTerm::StrTy
            | ObjTerm::StrVal(_)
            | ObjTerm::BytesTy
            | ObjTerm::BytesVal(_)
            | ObjTerm::PrimOp { .. }
            | ObjTerm::RecordTy(_)
            | ObjTerm::RecordVal(_)
            | ObjTerm::Proj { .. }
            | ObjTerm::ArrayTy { .. }
            | ObjTerm::LazyTy(_)
            | ObjTerm::LazyVal(_)
            | ObjTerm::Force(_)
            | ObjTerm::IsFlat(_)
            | ObjTerm::FlatProof(_)
            | ObjTerm::Match { .. }
            | ObjTerm::Rec { .. }
            | ObjTerm::Eq { .. }
            | ObjTerm::Refl { .. }
            | ObjTerm::BorrowTy(_)
            | ObjTerm::Borrow { .. }
            | ObjTerm::TryAlt { .. }
            | ObjTerm::Infer
            | ObjTerm::Auto { .. } => {}
        }
        let _ = t.try_visit_children(&mut |_, child| -> Result<(), ()> {
            stack.push(child);
            Ok(())
        });
    }
}

fn collect_body_reads(prefix: &SlotPath, body: &SlotBody, out: &mut Vec<SlotPath>) {
    match body {
        SlotBody::Term { term, deps } => {
            push_resolved_deps(prefix, deps, out);
            push_term_reads(prefix, term, out);
        }
        SlotBody::DataSchema {
            params,
            indices,
            deps,
            ..
        } => {
            push_resolved_deps(prefix, deps, out);
            for (_, ty) in params.iter().chain(indices.iter()) {
                push_term_reads(prefix, ty, out);
            }
        }
        SlotBody::CtorField {
            fields,
            ret_indices,
            deps,
        } => {
            push_resolved_deps(prefix, deps, out);
            for (_, ty) in fields {
                push_term_reads(prefix, ty, out);
            }
            for r in ret_indices {
                push_term_reads(prefix, r, out);
            }
        }
        SlotBody::StructField { field_ty, deps } => {
            push_resolved_deps(prefix, deps, out);
            push_term_reads(prefix, field_ty, out);
        }
        SlotBody::StructSchema { .. } => {}
    }
}

fn collect_clause_reads(prefix: &SlotPath, clauses: &[SlotClause], out: &mut Vec<SlotPath>) {
    for c in clauses {
        match &c.kind {
            ClauseKind::Abstract { contract, deps } => {
                push_resolved_deps(prefix, deps, out);
                push_term_reads(prefix, contract, out);
            }
            ClauseKind::Default { contract, body }
            | ClauseKind::Override { contract, body, .. } => {
                if let Some(ct) = contract {
                    push_term_reads(prefix, ct, out);
                }
                collect_body_reads(prefix, body, out);
            }
            ClauseKind::Introduce { contract, body } | ClauseKind::Replace { contract, body } => {
                push_term_reads(prefix, contract, out);
                collect_body_reads(prefix, body, out);
            }
            ClauseKind::Extend(sub) => {
                let next_prefix = if prefix.is_empty() {
                    c.path.clone()
                } else {
                    prefix.join(&c.path)
                };
                collect_clause_reads(&next_prefix, &sub.clauses, out);
            }
            ClauseKind::Remove | ClauseKind::RemoveTree => {}
        }
    }
}

fn merge_deltas(deltas: &[SpecDelta]) -> SpecDelta {
    let mut merged = SpecDelta::default();
    for d in deltas {
        merged.add_parents.extend(d.add_parents.iter().cloned());
        merged
            .remove_parents
            .extend(d.remove_parents.iter().cloned());
        if let Some(rp) = &d.replace_parents {
            merged.replace_parents = Some(rp.clone());
        }
        merged.clauses.extend(d.clauses.iter().cloned());
    }
    merged
}

fn collect_delta_remove_trees(delta: &SpecDelta) -> Vec<SlotPath> {
    let mut out = Vec::new();
    collect_clause_remove_trees(&SlotPath(vec![]), &delta.clauses, &mut out);
    out.sort();
    out.dedup();
    out
}

fn collect_clause_remove_trees(prefix: &SlotPath, clauses: &[SlotClause], out: &mut Vec<SlotPath>) {
    for c in clauses {
        let full = if prefix.is_empty() {
            c.path.clone()
        } else {
            prefix.join(&c.path)
        };
        match &c.kind {
            ClauseKind::RemoveTree => out.push(full),
            ClauseKind::Extend(sub) => collect_clause_remove_trees(&full, &sub.clauses, out),
            _ => {}
        }
    }
}

fn path_under_any_prefix(path: &SlotPath, prefixes: &BTreeSet<SlotPath>) -> bool {
    prefixes.iter().any(|pfx| path.0.starts_with(&pfx.0))
}

fn compute_edit_read_set(
    parent_resolved: &ResolvedObject,
    new_resolved: &ResolvedObject,
    write_set: &[SlotPath],
    delta: Option<&SpecDelta>,
) -> FootprintSummary {
    let mut fp = FootprintSummary::default();
    let write_lookup: BTreeSet<&SlotPath> = write_set.iter().collect();
    for wp in write_set {
        if let Some(slot) = new_resolved.slots.get(wp) {
            for dep in slot.all_deps() {
                match dep {
                    ReadDep::Interface { path: dp, .. }
                    | ReadDep::PriorInterface { path: dp, .. } => {
                        if let Some(target) = parent_resolved.slots.get(dp) {
                            fp.interfaces.insert(dp.clone(), target.interface_hash());
                        }
                    }
                    ReadDep::Impl { path: dp, .. } | ReadDep::PriorImpl { path: dp, .. } => {
                        if let Some(target) = parent_resolved.slots.get(dp) {
                            fp.interfaces.insert(dp.clone(), target.interface_hash());
                            if let Some(ih) = target.impl_hash() {
                                fp.impls.insert(dp.clone(), ih);
                            }
                        }
                    }
                    ReadDep::RootAnchored { .. } => {}
                }
            }
            // For declarative proof slots, `fn_log_add`, and type schemas (`DataDecl`/`StructDecl`/
            // `Abstract`), record the full transitive dependency cone against `parent_resolved` so
            // concurrent edits to any transitive type/proof/alignment dependency escalate to Tier 2
            // (`R3-S5-01`, `R3-S5-03`).
            let record_transitive = match_meta_slot(wp, "proof").is_some()
                || wp == &SlotPath::single("fn_log_add")
                || matches!(
                    slot,
                    ResolvedSlot::DataDecl { .. }
                        | ResolvedSlot::StructDecl { .. }
                        | ResolvedSlot::Abstract { .. }
                );
            if record_transitive {
                for dp in slot_transitive_deps(new_resolved, wp) {
                    if !write_lookup.contains(&dp)
                        && let Some(target) = parent_resolved.slots.get(&dp)
                    {
                        fp.interfaces.insert(dp.clone(), target.interface_hash());
                        if let Some(ih) = target.impl_hash() {
                            fp.impls.insert(dp, ih);
                        }
                    }
                }
            }
            if wp == &SlotPath::single("fn_log_add") {
                let align_path = SlotPath::new(["abi", "stack_align"]);
                for dp in slot_transitive_deps(new_resolved, &align_path) {
                    if !write_lookup.contains(&dp)
                        && let Some(target) = parent_resolved.slots.get(&dp)
                    {
                        fp.interfaces.insert(dp.clone(), target.interface_hash());
                        if let Some(ih) = target.impl_hash() {
                            fp.impls.insert(dp, ih);
                        }
                    }
                }
            }
        }
    }
    // Also merge raw delta `ReadDep`s (and for schema targets, their full transitive cones!)
    // so `Abstract`, `DataDecl`, `StructDecl`, `CtorField`, and `StructField` referencing type
    // aliases or intermediate schemas never miss transitive mutations (`R2-S5-04`, `R3-S5-01`).
    if let Some(d) = delta {
        if delta_uses_trait_bundles(d) {
            let mut h = glam_hash::CanonicalHasher::new(b"trait_bundle_guard");
            h.write_usize(write_set.len());
            for wp in write_set {
                wp.encode(&mut h);
            }
            fp.artifact_guard = Some(ArtifactHash::from_digest(h.finish()));
        }
        for dp in collect_delta_reads(d) {
            if !write_lookup.contains(&dp)
                && let Some(target) = parent_resolved.slots.get(&dp)
            {
                fp.interfaces.insert(dp.clone(), target.interface_hash());
                if let Some(ih) = target.impl_hash() {
                    fp.impls.insert(dp.clone(), ih);
                }
                if matches!(
                    target,
                    ResolvedSlot::DataDecl { .. }
                        | ResolvedSlot::StructDecl { .. }
                        | ResolvedSlot::Abstract { .. }
                ) {
                    for tdp in slot_transitive_deps(parent_resolved, &dp) {
                        if !write_lookup.contains(&tdp)
                            && let Some(t_target) = parent_resolved.slots.get(&tdp)
                        {
                            fp.interfaces.insert(tdp.clone(), t_target.interface_hash());
                            if let Some(ih) = t_target.impl_hash() {
                                fp.impls.insert(tdp, ih);
                            }
                        }
                    }
                }
            }
        }
    }
    fp
}

fn describe_slot(slot: Option<&ResolvedSlot>) -> String {
    match slot {
        None => "<absent>".into(),
        Some(ResolvedSlot::Abstract { contract, .. }) => {
            format!("abstract : {}", format_term_brief(contract))
        }
        Some(ResolvedSlot::Term {
            contract, layers, ..
        }) => {
            let body = layers
                .last()
                .map(|l| format_term_brief(&l.term))
                .unwrap_or_default();
            format!("{body} : {}", format_term_brief(contract))
        }
        Some(ResolvedSlot::DataDecl { ctors, .. }) => {
            format!("data({} ctors)", ctors.len())
        }
        Some(ResolvedSlot::StructDecl { fields, .. }) => {
            format!("struct({} fields)", fields.len())
        }
    }
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

fn build_discovery_records(
    project: &str,
    ref_name: &str,
    obj: &ResolvedObject,
) -> Vec<DiscoveryRecord> {
    let mut eval_calls = 0usize;
    build_discovery_records_budgeted(
        project,
        ref_name,
        obj,
        &mut eval_calls,
        MAX_DISCOVERY_EVAL_CALLS,
    )
}

fn build_discovery_records_budgeted(
    project: &str,
    ref_name: &str,
    obj: &ResolvedObject,
    eval_calls: &mut usize,
    eval_call_limit: usize,
) -> Vec<DiscoveryRecord> {
    let ev = ObjectEvaluator::new(
        obj.clone(),
        EvalConfig {
            max_steps: DISCOVERY_EVAL_MAX_STEPS,
            threads: 1,
            par_threshold: usize::MAX,
        },
    );
    let mut eval_s = |p: &SlotPath| -> Option<String> {
        if *eval_calls >= eval_call_limit || !obj.slots.contains_key(p) {
            return None;
        }
        *eval_calls += 1;
        ev.eval_slot(p)
            .ok()
            .and_then(Value::into_str)
            .map(|s| truncate_utf8_bytes(&s, MAX_DISCOVERY_FIELD_BYTES))
    };

    let root_summary_path = SlotPath::new(["META", "doc", "summary"]);
    let doc_summary = eval_s(&root_summary_path).unwrap_or_default();
    let doc_tags = eval_s(&SlotPath::new(["META", "doc", "tags"])).unwrap_or_default();

    let mut records = Vec::with_capacity(obj.slots.len());
    for (path, slot) in &obj.slots {
        let mut attached_doc = path.0.clone();
        attached_doc.extend(["META".into(), "doc".into(), "summary".into()]);
        let slot_summary = eval_s(&SlotPath(attached_doc)).unwrap_or_else(|| {
            if path == &root_summary_path {
                doc_summary.clone()
            } else if is_doc_or_view_meta(path) {
                eval_s(path).unwrap_or_default()
            } else {
                String::new()
            }
        });
        let contract_repr = truncate_utf8_bytes(
            &match slot {
                ResolvedSlot::Abstract { contract, .. } => {
                    format!("abstract : {}", format_term_brief(contract))
                }
                ResolvedSlot::Term { contract, .. } => format_term_brief(contract),
                ResolvedSlot::DataDecl { ctors, .. } => {
                    format!("data({} ctors)", ctors.len())
                }
                ResolvedSlot::StructDecl { fields, .. } => {
                    format!("struct({} fields)", fields.len())
                }
            },
            MAX_DISCOVERY_FIELD_BYTES,
        );
        records.push(DiscoveryRecord {
            project: project.to_string(),
            ref_name: ref_name.to_string(),
            slot_path: path.to_dotted(),
            doc_summary: slot_summary,
            doc_tags: doc_tags.clone(),
            contract_repr,
            impl_hash: slot.impl_hash(),
        });
    }
    records
}

/// Compute a localized `GoalHash` for one declarative mutant from ONLY:
/// - its mutated slot(s) + immediate QTT `blast_radius`,
/// - any slots referenced directly by the mutant delta (and their runtime `eval_cone`s),
/// - its `MutantExpect` target specification, and
/// - the `eval_cone_hash` of ONLY its targeted/affected `*.META.proof.*` slots.
///
/// Explicitly excludes whole-object `root_sh` so unrelated edits never bust mutant caches!
/// Collect all `ParentEdge::Static` `SpecHash`es referenced anywhere in `delta` (including
/// nested `ClauseKind::Extend` blocks) so `mutate_spec_laws` hydrates them from `durable.sqlite` (`R6-S5-02`).
fn collect_delta_static_parents(delta: &SpecDelta, out: &mut Vec<SpecHash>) {
    for pe in &delta.add_parents {
        if let ParentEdge::Static { spec, .. } = pe {
            out.push(spec.clone());
        }
    }
    if let Some(repl) = &delta.replace_parents {
        for pe in repl {
            if let ParentEdge::Static { spec, .. } = pe {
                out.push(spec.clone());
            }
        }
    }
    for c in &delta.clauses {
        if let ClauseKind::Extend(sub) = &c.kind {
            collect_delta_static_parents(sub, out);
        }
    }
}

/// Content hash of every slot in `slot_transitive_deps(obj, root)`, including raw `Term::Global`
/// references such as shadowed `:wrap-cycles`/`:wrap-taint` (`R7-S5-L2`).
fn full_eval_cone_hash(obj: &ResolvedObject, root: &SlotPath) -> Digest {
    let cone = slot_transitive_deps(obj, root);
    let mut h = glam_hash::CanonicalHasher::new(b"glam:full-eval-cone:v1");
    h.write_usize(cone.len());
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

/// Return `true` iff `root` AND every transitive `ParentEdge::Static` spec it references
/// are hydrated in `store` (`R8-S5-05`).
fn is_spec_closure_complete(store: &SpecStore, root: &SpecHash) -> bool {
    let mut visited: HashSet<SpecHash> = HashSet::new();
    let mut stack = vec![root.clone()];
    while let Some(sh) = stack.pop() {
        if !visited.insert(sh.clone()) {
            continue;
        }
        let Some(node) = store.get(&sh) else {
            return false;
        };
        let mut refs = Vec::new();
        collect_static_spec_refs(node, &mut refs);
        for r in refs {
            if !visited.contains(&r) {
                stack.push(r);
            }
        }
    }
    true
}

/// Scan all hydrated `SpecNode`s reachable from `obj.mro` for:
/// 1. `ParentEdge::LateBound` edges (`target_prefix -> {(inheriting_prefix, composed_edge_map)...}`), and
/// 2. Second-class trait/instance prefixes referenced by `@using:`/`@bundle:`/`@bundle-var:` sentinels,
///
/// preserving `EdgeMap` remaps across nested late-bound & trait projections (`R6-S5-01`, `R7-S5-01`,
/// `R8-S5-01`). Returns `(late_rev, trait_pfxs, conservative_full_cone)`.
type LateBoundRevMap = BTreeMap<SlotPath, BTreeSet<(SlotPath, glam_obj::EdgeMap)>>;

fn collect_store_late_bound_and_trait_deps(
    store: &SpecStore,
    obj: &ResolvedObject,
) -> (LateBoundRevMap, BTreeSet<SlotPath>, bool) {
    use glam_obj::{EdgeMap, PathMap};

    fn project_dir_via_em(
        path: &SlotPath,
        from: &SlotPath,
        em: &EdgeMap,
        use_refs: bool,
    ) -> Option<SlotPath> {
        if !path.starts_with(from) {
            return None;
        }
        let rel = SlotPath(path.0[from.0.len()..].to_vec());
        let pm = if use_refs { em.refs() } else { em.defs() };
        pm.apply_dir_prefix(&rel).ok()
    }

    fn collect_term_trait_pfxs(
        term: &ObjTerm,
        raw_prefix: &SlotPath,
        edge_map: &EdgeMap,
        out: &mut BTreeSet<SlotPath>,
    ) {
        let push_schema = |sr: &SchemaRef, out: &mut BTreeSet<SlotPath>| {
            if let SchemaRef::Final { depth, path } = sr
                && let Ok(abs) = SlotPath::resolve_relative(raw_prefix, *depth, path)
                && let Ok(mapped) = edge_map.refs().apply_dir_prefix(&abs)
            {
                out.insert(mapped);
            }
        };
        let mut stack = vec![term];
        while let Some(cur) = stack.pop() {
            match cur {
                ObjTerm::UsingPi { trait_ref, .. }
                | ObjTerm::UsingLam { trait_ref, .. }
                | ObjTerm::BundleVar { trait_ref, .. } => push_schema(trait_ref, out),
                ObjTerm::Bundle {
                    trait_ref,
                    inst_ref,
                    ..
                } => {
                    push_schema(trait_ref, out);
                    push_schema(inst_ref, out);
                }
                _ => {}
            }
            let _ = cur.try_visit_children(&mut |_, child| -> Result<(), ()> {
                stack.push(child);
                Ok(())
            });
        }
    }

    fn scan_clauses(
        clauses: &[SlotClause],
        raw_prefix: &SlotPath,
        edge_map: &EdgeMap,
        late_rev: &mut BTreeMap<SlotPath, BTreeSet<(SlotPath, EdgeMap)>>,
        trait_pfxs: &mut BTreeSet<SlotPath>,
        extra_static: &mut Vec<(SpecHash, EdgeMap)>,
        overflow: &mut bool,
    ) {
        for c in clauses {
            let full = if raw_prefix.is_empty() {
                c.path.clone()
            } else {
                raw_prefix.join(&c.path)
            };
            match &c.kind {
                ClauseKind::Extend(sub) => {
                    let inh_mapped = edge_map
                        .defs()
                        .apply_dir_prefix(&full)
                        .unwrap_or_else(|_| full.clone());
                    let all_edges = sub
                        .add_parents
                        .iter()
                        .chain(sub.replace_parents.iter().flatten());
                    for pe in all_edges {
                        match pe {
                            ParentEdge::LateBound {
                                depth,
                                target_slot,
                                edge_map: lb_em,
                            } => {
                                if let Ok(abs) =
                                    SlotPath::resolve_relative(&full, *depth, target_slot)
                                    && let Ok(tgt_mapped) = edge_map.refs().apply_dir_prefix(&abs)
                                {
                                    // Preserve full `edge_map ∘ mount(full) ∘ lb_em` mapping (`R8-S5-01`)!
                                    match edge_map
                                        .try_compose(&EdgeMap::mount(full.0.clone()))
                                        .and_then(|m1| m1.try_compose(lb_em))
                                    {
                                        Ok(eff_em) => {
                                            late_rev
                                                .entry(tgt_mapped)
                                                .or_default()
                                                .insert((inh_mapped.clone(), eff_em));
                                        }
                                        Err(_) => {
                                            *overflow = true;
                                        }
                                    }
                                }
                            }
                            ParentEdge::Static {
                                spec,
                                edge_map: sub_em,
                            } => {
                                match edge_map
                                    .try_compose(&EdgeMap::mount(full.0.clone()))
                                    .and_then(|m1| m1.try_compose(sub_em))
                                {
                                    Ok(composed) => extra_static.push((spec.clone(), composed)),
                                    Err(_) => *overflow = true,
                                }
                            }
                        }
                    }
                    scan_clauses(
                        &sub.clauses,
                        &full,
                        edge_map,
                        late_rev,
                        trait_pfxs,
                        extra_static,
                        overflow,
                    );
                }
                ClauseKind::Abstract { contract, .. } => {
                    collect_term_trait_pfxs(contract, raw_prefix, edge_map, trait_pfxs);
                }
                ClauseKind::Default { contract, body }
                | ClauseKind::Override { contract, body, .. } => {
                    if let Some(ct) = contract {
                        collect_term_trait_pfxs(ct, raw_prefix, edge_map, trait_pfxs);
                    }
                    scan_body(body, raw_prefix, edge_map, trait_pfxs);
                }
                ClauseKind::Introduce { contract, body }
                | ClauseKind::Replace { contract, body } => {
                    collect_term_trait_pfxs(contract, raw_prefix, edge_map, trait_pfxs);
                    scan_body(body, raw_prefix, edge_map, trait_pfxs);
                }
                ClauseKind::Remove | ClauseKind::RemoveTree => {}
            }
        }
    }

    fn scan_body(
        body: &SlotBody,
        raw_prefix: &SlotPath,
        edge_map: &EdgeMap,
        trait_pfxs: &mut BTreeSet<SlotPath>,
    ) {
        match body {
            SlotBody::Term { term, deps: _ } => {
                collect_term_trait_pfxs(term, raw_prefix, edge_map, trait_pfxs);
            }
            SlotBody::DataSchema {
                params,
                indices,
                is_prop: _,
                is_opaque: _,
                mode: _,
                deps: _,
            } => {
                for (_, ty) in params.iter().chain(indices.iter()) {
                    collect_term_trait_pfxs(ty, raw_prefix, edge_map, trait_pfxs);
                }
            }
            SlotBody::CtorField {
                fields,
                ret_indices,
                deps: _,
            } => {
                for (_, ty) in fields {
                    collect_term_trait_pfxs(ty, raw_prefix, edge_map, trait_pfxs);
                }
                for ridx in ret_indices {
                    collect_term_trait_pfxs(ridx, raw_prefix, edge_map, trait_pfxs);
                }
            }
            SlotBody::StructField { field_ty, deps: _ } => {
                collect_term_trait_pfxs(field_ty, raw_prefix, edge_map, trait_pfxs);
            }
            SlotBody::StructSchema {
                is_opaque: _,
                mode: _,
            } => {}
        }
    }

    let mut late_rev: BTreeMap<SlotPath, BTreeSet<(SlotPath, EdgeMap)>> = BTreeMap::new();
    let mut trait_pfxs: BTreeSet<SlotPath> = BTreeSet::new();
    let mut overflow = false;
    let mut work: Vec<(SpecHash, EdgeMap)> = obj
        .mro
        .iter()
        .map(|ms| (ms.spec.clone(), ms.edge_map.clone()))
        .collect();
    let mut seen: HashSet<(SpecHash, EdgeMap)> = HashSet::new();
    while let Some((sh, em)) = work.pop() {
        if !seen.insert((sh.clone(), em.clone())) {
            continue;
        }
        if let Some(node) = store.get(&sh) {
            for pe in &node.parents {
                if let ParentEdge::Static { spec, edge_map } = pe {
                    match em.try_compose(edge_map) {
                        Ok(composed) => work.push((spec.clone(), composed)),
                        Err(_) => overflow = true,
                    }
                }
            }
            let mut extra = Vec::new();
            scan_clauses(
                &node.clauses,
                &SlotPath(Vec::new()),
                &em,
                &mut late_rev,
                &mut trait_pfxs,
                &mut extra,
                &mut overflow,
            );
            work.extend(extra);
        }
    }

    // Project nested late-bound edges (`Proto.A -> Proto.B`) & trait prefixes (`Proto.Tr`)
    // through EVERY outer late-bound edge's exact `EdgeMap` (`R7-S5-01`, `R8-S5-01`).
    const MAX_PROJECTED_ENTRIES: usize = 8_192;
    let mut total_edges: usize = late_rev.values().map(BTreeSet::len).sum();
    let mut converged = false;
    for _ in 0..32 {
        let mut changed = false;
        let edges_snap: Vec<(SlotPath, Vec<(SlotPath, EdgeMap)>)> = late_rev
            .iter()
            .map(|(k, v)| (k.clone(), v.iter().cloned().collect()))
            .collect();
        let traits_snap: Vec<SlotPath> = trait_pfxs.iter().cloned().collect();
        for (outer_tgt, outer_inhs) in &edges_snap {
            for tp in &traits_snap {
                if tp.starts_with(outer_tgt) {
                    for (_, outer_em) in outer_inhs {
                        for use_refs in [false, true] {
                            if let Some(proj_tp) =
                                project_dir_via_em(tp, outer_tgt, outer_em, use_refs)
                            {
                                if trait_pfxs.len() >= MAX_PROJECTED_ENTRIES {
                                    overflow = true;
                                } else if trait_pfxs.insert(proj_tp) {
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
            let strip_outer = EdgeMap::unified(PathMap::strip_prefix(outer_tgt.0.clone()));
            for (inner_tgt, inner_inhs) in &edges_snap {
                for (inner_inh, inner_em) in inner_inhs {
                    if !inner_inh.starts_with(outer_tgt) || inner_inh == outer_tgt {
                        continue;
                    }
                    for (_, outer_em) in outer_inhs {
                        if total_edges >= MAX_PROJECTED_ENTRIES {
                            overflow = true;
                            break;
                        }
                        if let Some(proj_inh) =
                            project_dir_via_em(inner_inh, outer_tgt, outer_em, false)
                        {
                            let proj_tgt = project_dir_via_em(inner_tgt, outer_tgt, outer_em, true)
                                .unwrap_or_else(|| inner_tgt.clone());
                            match outer_em
                                .try_compose(&strip_outer)
                                .and_then(|m1| m1.try_compose(inner_em))
                            {
                                Ok(proj_em) => {
                                    if late_rev
                                        .entry(proj_tgt)
                                        .or_default()
                                        .insert((proj_inh, proj_em))
                                    {
                                        total_edges += 1;
                                        changed = true;
                                    }
                                }
                                Err(_) => overflow = true,
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            converged = true;
            break;
        }
        if overflow {
            break;
        }
    }
    // `R12-S5-L1`: fail closed (`overflow = true`) if 32-iteration fixed point did not converge!
    if !converged {
        overflow = true;
    }

    (late_rev, trait_pfxs, overflow)
}

/// Compute the complete localized QTT / evaluation blast-radius cone of a mutant `delta`
/// covering `RemoveTree` subtrees, open `:data`/`:struct` child mutations, `DataDecl`/`StructDecl`/
/// `Abstract` reverse dependents, composed/multi-hop/remapped late-bound inheritance,
/// base-spec trait-bundle members, transitive schema `delta_reads`, and parent
/// mutations (`R5-S5-02`, `R6-S5-01`, `R7-S5-01`, `R8-S5-01`, `R8-S5-02`).
#[allow(clippy::too_many_arguments)]
fn compute_mutant_qtt_cone(
    obj: &ResolvedObject,
    rev_deps: &BTreeMap<SlotPath, Vec<SlotPath>>,
    late_bound_rev: &LateBoundRevMap,
    base_trait_prefixes: &BTreeSet<SlotPath>,
    late_bound_overflow: bool,
    delta: &SpecDelta,
    delta_writes: &[SlotPath],
    delta_reads: &[SlotPath],
) -> BTreeSet<SlotPath> {
    let overlaps_base_trait = |p: &SlotPath| -> bool {
        base_trait_prefixes
            .iter()
            .any(|tp| p.starts_with(tp) || tp.starts_with(p))
    };
    let mut seeds: BTreeSet<SlotPath> = delta_writes.iter().cloned().collect();
    let remove_trees: BTreeSet<SlotPath> = collect_delta_remove_trees(delta).into_iter().collect();
    let touches_base_trait = !base_trait_prefixes.is_empty()
        && (delta_writes.iter().any(overlaps_base_trait)
            || remove_trees.iter().any(overlaps_base_trait));
    if late_bound_overflow
        || delta_has_parent_mut(delta)
        || delta_uses_trait_bundles(delta)
        || touches_base_trait
    {
        seeds.extend(obj.slots.keys().chain(obj.slot_provenance.keys()).cloned());
    } else {
        // Expand `RemoveTree` prefixes to every existing AND provenance-tracked (e.g.
        // already-`Removed` or orphan) slot beneath them (`R11-S5-03`).
        if !remove_trees.is_empty() {
            for sp in obj.slots.keys().chain(obj.slot_provenance.keys()) {
                if path_under_any_prefix(sp, &remove_trees) {
                    seeds.insert(sp.clone());
                }
            }
        }
        // Map open `:data`/`:struct` child mutations (`D.Extra`, `S.f`) to their owning parent schema.
        for w in delta_writes {
            let mut cur = w.parent();
            while let Some(par) = cur {
                if matches!(
                    obj.slots.get(&par),
                    Some(ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. })
                ) {
                    seeds.insert(par.clone());
                }
                cur = par.parent();
            }
        }
    }

    let strip_leaf_marker = |v: &[String]| -> SlotPath {
        if v.last().is_some_and(String::is_empty) {
            SlotPath(v[..v.len() - 1].to_vec())
        } else {
            SlotPath(v.to_vec())
        }
    };

    // Inverse late-bound map (`inheritor_prefix -> [(target_prefix, edge_map)]`) so when a
    // mutant affects a diamond inheritor `Child.x`, ALL sibling/ancestor `LateBound` parent
    // slots (`P1.x`, remapped `P1.a`, `Base.x`) that can collide in Phase 3 enter `qtt_cone`
    // WITHOUT pulling in unrelated slots under `Base` (`R10-S5-03`)!
    let mut late_bound_parents: BTreeMap<SlotPath, Vec<(SlotPath, glam_obj::EdgeMap)>> =
        BTreeMap::new();
    for (tgt_pfx, inh_entries) in late_bound_rev {
        for (inh, em) in inh_entries {
            late_bound_parents
                .entry(inh.clone())
                .or_default()
                .push((tgt_pfx.clone(), em.clone()));
        }
    }

    let mut qtt_cone: BTreeSet<SlotPath> = BTreeSet::new();
    let mut worklist: Vec<SlotPath> = seeds.into_iter().collect();
    let mut reached_base_trait = touches_base_trait;
    while let Some(cur) = worklist.pop() {
        if !qtt_cone.insert(cur.clone()) {
            continue;
        }
        if !reached_base_trait && !base_trait_prefixes.is_empty() && overlaps_base_trait(&cur) {
            reached_base_trait = true;
            for sp in obj.slots.keys().chain(obj.slot_provenance.keys()) {
                if !qtt_cone.contains(sp) {
                    worklist.push(sp.clone());
                }
            }
        }
        // Climb from any reached child slot (including `LateBound`-propagated ctor/field paths
        // like `Child.Sub.B`) to its owning nested `:data`/`:struct` schema (`R11-S5-01`).
        let mut parent_opt = cur.parent();
        while let Some(par) = parent_opt {
            if matches!(
                obj.slots.get(&par),
                Some(ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. })
            ) && !qtt_cone.contains(&par)
            {
                worklist.push(par.clone());
            }
            parent_opt = par.parent();
        }
        // Dual descent: when a mutant introduces/touches a schema header `D`/`S` (directly or via
        // `LateBound`), pull in any pre-existing orphan `:ctor`/`:field` children under `cur` AND
        // their transitive type dependencies (`R12-S5-01`)!
        if !obj.orphan_schema_deps.is_empty() {
            for (orphan_path, orphan_deps) in &obj.orphan_schema_deps {
                if orphan_path == &cur || orphan_path.parent().as_ref() == Some(&cur) {
                    if !qtt_cone.contains(orphan_path) {
                        worklist.push(orphan_path.clone());
                    }
                    for dep in orphan_deps {
                        if !qtt_cone.contains(dep) {
                            worklist.push(dep.clone());
                        }
                    }
                }
            }
        }
        let (if_deps, im_deps) = blast_radius(obj, &cur);
        for d in if_deps.into_iter().chain(im_deps) {
            if !qtt_cone.contains(&d) {
                worklist.push(d);
            }
        }
        if let Some(revs) = rev_deps.get(&cur) {
            for d in revs {
                if !qtt_cone.contains(d) {
                    worklist.push(d.clone());
                }
            }
        }
        // Propagate forward across late-bound inheritance through each edge's exact `EdgeMap` on
        // BOTH prefixes (supporting 0-live-slot remapped hops `ProtoA -> ProtoB(remap x->y) -> Child`)
        // AND live slots (`R6-S5-01`, `R7-S5-01`, `R8-S5-01`).
        for (tgt_pfx, inh_entries) in late_bound_rev {
            if cur.starts_with(tgt_pfx) || tgt_pfx.starts_with(&cur) {
                let rem = if cur.starts_with(tgt_pfx) {
                    Some(SlotPath(cur.0[tgt_pfx.0.len()..].to_vec()))
                } else {
                    None
                };
                for (inh, em) in inh_entries {
                    let whole_prefix = rem.as_ref().is_none_or(SlotPath::is_empty);
                    let inh_is_schema = matches!(
                        obj.slots.get(inh),
                        Some(ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. })
                    );
                    if (whole_prefix || inh_is_schema) && !qtt_cone.contains(inh) {
                        worklist.push(inh.clone());
                    }
                    let mut dest_prefixes: Vec<SlotPath> = if whole_prefix {
                        vec![inh.clone()]
                    } else {
                        Vec::new()
                    };
                    for pm in [em.defs(), em.refs()] {
                        if let Some(rel) = &rem {
                            if !rel.is_empty() {
                                if let Ok(p) = pm.apply_leaf(rel)
                                    && !qtt_cone.contains(&p)
                                {
                                    worklist.push(p);
                                }
                                if let Ok(p) = pm.apply_dir_prefix(rel) {
                                    if !qtt_cone.contains(&p) {
                                        worklist.push(p.clone());
                                    }
                                    dest_prefixes.push(p);
                                }
                            }
                            // Any descendant rule in `pm` whose LHS sits under `rel` (or any rule when `rel` is empty):
                            for (lhs, rhs_opt) in &pm.rules {
                                let Some(rhs) = rhs_opt else {
                                    continue;
                                };
                                let lhs_sp = strip_leaf_marker(lhs);
                                if rel.is_empty() || lhs_sp.starts_with(rel) {
                                    let rhs_sp = strip_leaf_marker(rhs);
                                    if !qtt_cone.contains(&rhs_sp) {
                                        worklist.push(rhs_sp.clone());
                                    }
                                    dest_prefixes.push(rhs_sp);
                                }
                            }
                        } else {
                            // `tgt_pfx` is strictly under `cur` (e.g. `RemoveTree` on an ancestor of `tgt_pfx`):
                            for rhs in pm.rules.values().flatten() {
                                let rhs_sp = strip_leaf_marker(rhs);
                                if !qtt_cone.contains(&rhs_sp) {
                                    worklist.push(rhs_sp.clone());
                                }
                                dest_prefixes.push(rhs_sp);
                            }
                        }
                    }
                    for sp in obj.slots.keys().chain(obj.slot_provenance.keys()) {
                        if dest_prefixes.iter().any(|dp| sp.starts_with(dp))
                            && !qtt_cone.contains(sp)
                        {
                            worklist.push(sp.clone());
                        }
                    }
                }
            }
        }
        // Propagate backward from affected diamond/multi-parent `LateBound` inheritors to sibling
        // and ancestor `LateBound` parent slots (`R10-S5-03`)!
        for (inh, parents) in &late_bound_parents {
            if cur.starts_with(inh) && cur.0.len() > inh.0.len() {
                let rel_inh = SlotPath(cur.0[inh.0.len()..].to_vec());
                for (sib_tgt, sib_em) in parents {
                    let cand = sib_tgt.join(&rel_inh);
                    if !qtt_cone.contains(&cand) {
                        worklist.push(cand);
                    }
                    // Invert explicit `EdgeMap` rewrite rules (e.g. `P1.a -> Child.x`).
                    for pm in [sib_em.defs(), sib_em.refs()] {
                        for (lhs, rhs_opt) in &pm.rules {
                            let Some(rhs) = rhs_opt else {
                                continue;
                            };
                            let lhs_sp = strip_leaf_marker(lhs);
                            let rhs_sp = strip_leaf_marker(rhs);
                            if cur.starts_with(&rhs_sp) {
                                let suffix = SlotPath(cur.0[rhs_sp.0.len()..].to_vec());
                                let pre = sib_tgt.join(&lhs_sp).join(&suffix);
                                if !qtt_cone.contains(&pre) {
                                    worklist.push(pre);
                                }
                            } else if rhs_sp.starts_with(&cur) {
                                let pre = sib_tgt.join(&lhs_sp);
                                if !qtt_cone.contains(&pre) {
                                    worklist.push(pre);
                                }
                            }
                        }
                    }
                    // Check live & provenance-tracked slots under `sib_tgt` whose mapped image overlaps `cur`.
                    for sp in obj.slots.keys().chain(obj.slot_provenance.keys()) {
                        if !sp.starts_with(sib_tgt) || qtt_cone.contains(sp) {
                            continue;
                        }
                        let src_rel = SlotPath(sp.0[sib_tgt.0.len()..].to_vec());
                        let hits_cur = [sib_em.defs(), sib_em.refs()].into_iter().any(|pm| {
                            pm.apply_leaf(&src_rel).is_ok_and(|p| {
                                p == cur || p.starts_with(&cur) || cur.starts_with(&p)
                            }) || pm.apply_dir_prefix(&src_rel).is_ok_and(|p| {
                                p == cur || p.starts_with(&cur) || cur.starts_with(&p)
                            })
                        });
                        if hits_cur {
                            worklist.push(sp.clone());
                        }
                    }
                }
            } else if (inh.starts_with(&cur) && cur.0.len() < inh.0.len())
                || (cur == *inh
                    && (remove_trees.contains(&cur)
                        || matches!(
                            obj.slots.get(&cur),
                            Some(ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. })
                        )))
            {
                for (sib_tgt, _) in parents {
                    if !qtt_cone.contains(sib_tgt) {
                        worklist.push(sib_tgt.clone());
                    }
                    for sp in obj.slots.keys().chain(obj.slot_provenance.keys()) {
                        if sp.starts_with(sib_tgt) && !qtt_cone.contains(sp) {
                            worklist.push(sp.clone());
                        }
                    }
                }
            }
        }
    }
    // Expand forward/contract transitive dependencies of:
    //  1) `delta_reads` AND their forward `LateBound` inheritor dispatches (`Proto.helper -> Sub.helper`,
    //     without pulling `rev_deps` of `delta_reads`, `R6-S5-01`, `R8-S5-02`, `R11-S5-02`),
    //  2) `delta_writes` (contract deps of written `Term`s, plus full deps of written
    //     `Abstract`/`DataDecl`/`StructDecl`s, `R9-S5-02`), and
    //  3) any `Abstract`/`DataDecl`/`StructDecl` or `Term` contract already in `qtt_cone`
    //     (whose hashes are syntactic over alias names rather than unfolding transparent
    //     `:alias` bodies, `R9-S5-02`, `R10-S5-03`).
    let mut expanded_reads: BTreeSet<SlotPath> = BTreeSet::new();
    let mut read_wl: Vec<SlotPath> = delta_reads.to_vec();
    while let Some(rp) = read_wl.pop() {
        if !expanded_reads.insert(rp.clone()) {
            continue;
        }
        for (tgt_pfx, inh_entries) in late_bound_rev {
            if rp.starts_with(tgt_pfx) {
                let rel = SlotPath(rp.0[tgt_pfx.0.len()..].to_vec());
                for (_, em) in inh_entries {
                    for pm in [em.defs(), em.refs()] {
                        if !rel.is_empty() {
                            if let Ok(p) = pm.apply_leaf(&rel)
                                && !expanded_reads.contains(&p)
                            {
                                read_wl.push(p);
                            }
                            if let Ok(p) = pm.apply_dir_prefix(&rel)
                                && !expanded_reads.contains(&p)
                            {
                                read_wl.push(p);
                            }
                        }
                        for (lhs, rhs_opt) in &pm.rules {
                            let Some(rhs) = rhs_opt else {
                                continue;
                            };
                            let lhs_sp = strip_leaf_marker(lhs);
                            if rel.is_empty() || lhs_sp.starts_with(&rel) {
                                let rhs_sp = strip_leaf_marker(rhs);
                                if !expanded_reads.contains(&rhs_sp) {
                                    read_wl.push(rhs_sp);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let mut forward_extra: BTreeSet<SlotPath> = BTreeSet::new();
    for rp in &expanded_reads {
        forward_extra.insert(rp.clone());
        forward_extra.extend(slot_transitive_deps(obj, rp));
    }
    for sp in qtt_cone.iter().chain(delta_writes.iter()) {
        match obj.slots.get(sp) {
            Some(ResolvedSlot::Term { contract, .. }) => {
                let mut ct_refs = BTreeSet::new();
                collect_term_slot_refs(contract, &mut ct_refs);
                for cref in ct_refs {
                    if obj.slots.contains_key(&cref) {
                        forward_extra.extend(slot_transitive_deps(obj, &cref));
                    }
                }
            }
            Some(
                ResolvedSlot::Abstract { .. }
                | ResolvedSlot::DataDecl { .. }
                | ResolvedSlot::StructDecl { .. },
            ) => {
                forward_extra.extend(slot_transitive_deps(obj, sp));
            }
            None => {}
        }
    }
    qtt_cone.extend(forward_extra);
    qtt_cone
}

#[allow(clippy::too_many_arguments)]
fn compute_local_mutant_law_hash(
    obj: &ResolvedObject,
    qtt_cone: &BTreeSet<SlotPath>,
    expect: &MutantExpect,
    scope_proofs: &[SlotPath],
    base_cone_hashes: &BTreeMap<SlotPath, Digest>,
    has_fn_log_add: bool,
    align: u64,
    root_parent_digest: Option<Digest>,
    ext_parent_states: &[(SpecHash, bool)],
) -> GoalHash {
    let mut h = GoalHash::hasher();
    h.write_str("scoped_mutant_law_v12");

    // 0. Bind active non-identity `EdgeMap` firewalls/remaps & surviving guards (`R9-S5-01`, `R10-S5-02`).
    h.write_digest(obj.firewall_digest);

    // 1. Expectation tag & targets
    match expect {
        MutantExpect::AutoScoped => {
            h.write_u8(0);
        }
        MutantExpect::QttError => {
            h.write_u8(1);
        }
        MutantExpect::ProofSlots(ps) => {
            h.write_u8(2).write_usize(ps.len());
            for p in ps {
                h.write_path(&p.0);
            }
        }
        MutantExpect::SpecificVc {
            proof_slot,
            vc_name,
        } => {
            h.write_u8(3).write_path(&proof_slot.0).write_str(vc_name);
        }
    }

    let write_prov = |h: &mut glam_hash::CanonicalHasher, p: Option<&Digest>| {
        if let Some(d) = p {
            h.write_u8(1).write_digest(*d);
        } else {
            h.write_u8(0);
        }
    };

    // 2. Local QTT footprint + Phase-3 slot provenance digest + `impl_deps` on
    //    `Abstract`/`DataDecl`/`StructDecl` (`R5-S5-02`, `R6-S5-01`, `R7-S5-01`, `R8-S5-03`, `R10-S5-03`, `R10-S5-04`).
    h.write_usize(qtt_cone.len());
    for sp in qtt_cone {
        h.write_path(&sp.0);
        write_prov(&mut h, obj.slot_provenance.get(sp));
        if let Some(srefs) = obj.schema_ref_deps.get(sp) {
            h.write_usize(srefs.len());
            for dep in srefs {
                h.write_path(&dep.0);
            }
        } else {
            h.write_usize(0);
        }
        if let Some(slot) = obj.slots.get(sp) {
            h.write_u8(1).write_digest(slot.interface_hash().digest());
            if let Some(ih) = slot.impl_hash() {
                h.write_u8(1).write_digest(ih.digest());
            } else {
                h.write_u8(0);
            }
            match slot {
                ResolvedSlot::Abstract { impl_deps, .. } => {
                    h.write_u8(1).write_usize(impl_deps.len());
                    for dep in impl_deps {
                        h.write_path(&dep.0);
                    }
                }
                ResolvedSlot::DataDecl {
                    ctors, impl_deps, ..
                } => {
                    h.write_u8(2).write_usize(impl_deps.len());
                    for dep in impl_deps {
                        h.write_path(&dep.0);
                    }
                    h.write_usize(ctors.len());
                    for c in ctors {
                        let cp = sp.join(&SlotPath::single(&c.name));
                        h.write_str(&c.name);
                        write_prov(&mut h, obj.slot_provenance.get(&cp));
                    }
                }
                ResolvedSlot::StructDecl {
                    fields, impl_deps, ..
                } => {
                    h.write_u8(3).write_usize(impl_deps.len());
                    for dep in impl_deps {
                        h.write_path(&dep.0);
                    }
                    h.write_usize(fields.len());
                    for (fname, _) in fields {
                        let fp = sp.join(&SlotPath::single(fname));
                        h.write_str(fname);
                        write_prov(&mut h, obj.slot_provenance.get(&fp));
                    }
                }
                ResolvedSlot::Term { .. } => {
                    h.write_u8(4);
                }
            }
        } else {
            h.write_u8(0);
        }
    }

    // 3. Targeted/affected proof evaluation cones ONLY (including non-`*.META.proof.*`
    //    custom targets of `(:expect-proof ...)` / `(:expect-vc ...)`, `R11-S5-04`)!
    h.write_usize(scope_proofs.len());
    for p in scope_proofs {
        h.write_path(&p.0);
        let cone_h = base_cone_hashes.get(p).copied().or_else(|| {
            obj.slots
                .contains_key(p)
                .then(|| full_eval_cone_hash(obj, p))
        });
        if let Some(ch) = cone_h {
            h.write_u8(1).write_digest(ch);
        } else {
            h.write_u8(0);
        }
    }

    // 4. Hash full `abi.stack_align` transitive cone whenever `fn_log_add` is present and
    //    any slot in `abi.stack_align`'s transitive cone is touched (`R6-S5-01`, `R7-S5-L2`).
    let align_path = SlotPath::new(["abi", "stack_align"]);
    let align_affected = has_fn_log_add
        && (qtt_cone.contains(&align_path)
            || !slot_transitive_deps(obj, &align_path).is_disjoint(qtt_cone));
    if align_affected {
        h.write_u8(1)
            .write_u64(align)
            .write_digest(full_eval_cone_hash(obj, &align_path));
    } else {
        h.write_u8(0);
    }

    // 5. Bind `root_sh` + `obj.mro` for destructive parent-edit mutants (`R6-S5-02`, `R7-S5-02`).
    if let Some(pd) = root_parent_digest {
        h.write_u8(1).write_digest(pd);
    } else {
        h.write_u8(0);
    }

    // 6. Bind external static parent hydration availability in `durable.sqlite` (`R7-S5-L1`).
    h.write_usize(ext_parent_states.len());
    for (sh, present) in ext_parent_states {
        let ch = sh.as_content_hash();
        h.write_u8(ch.alg.id())
            .write_bytes(&ch.bytes)
            .write_bool(*present);
    }
    GoalHash::from_digest(h.finish())
}
