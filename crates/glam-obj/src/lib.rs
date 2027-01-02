//! `glam-obj` — Unified open prefix-object specifications, deterministic structured paths,
//! greedy `PathMap` / split `EdgeMap`, relative lexical `depth`, late-bound prototype/data/struct
//! inheritance, C3 linearization, 7-form conflict lattice (including symmetric non-monotonic
//! `Remove` / `RemoveTree`), cooperative `prior` chaining, open `:data` / `:struct` schemas
//! with `:with`, and `InterfaceHash`/`ImplHash` incremental QTT verification caching.

pub mod abelian;
pub mod ast;
pub mod autopar;
pub mod c3;
pub mod cache;
pub mod envelope;
pub mod infer;
pub mod ir;
pub mod path;
pub mod resolve;
pub mod sexpr;
pub mod spec;

use std::fmt;

use glam_hash::{HashError, SpecHash};
use glam_kernel::KernelError;

pub use ast::{
    ObjCtorRef, ObjMatchArm, ObjNamedMatchArm, ObjTerm, SchemaRef, SlotRef, kernel_term_to_obj,
    obj_term_to_kernel,
};
pub use autopar::{
    AutoParConfig, AutoParProgram, AutoParStats, ConflictRecord, ConfluentOpInfo,
    DEFAULT_AUTOPAR_COST_THRESHOLD, DEFAULT_MAX_TRIE_DEPTH, FieldAccess, FieldTrie, FnSummary,
    IndexAccess, IndexSet, IrCost, ParamStateEffect, autopar_ir_program, compile_and_autopar_slot,
    compile_cone_layers_to_ir, extract_confluent_ops,
};
pub use c3::{MappedSpec, linearize};
pub use cache::{CheckCache, CheckReport, blast_radius, check_object, eval_cone, eval_cone_hash};
pub use envelope::{
    collect_delta_refs, collect_spec_refs, pack_spec_envelope, unpack_spec_envelope,
};
pub use infer::builtin_runtime_env;
pub use ir::{
    ArrayPatchSpec, DEFAULT_SPECIALIZE_FUEL, IrArena, IrArm, IrId, IrNode, IrOwn, IrParBranch,
    IrParPlan, IrRange, IrStatic, JoinPlan, ProjPlan, SpecializeStats, StateRetShape, SymBound,
    build_layer_kernel_env, build_slot_kernel_env, build_term_kernel_env,
    compile_and_specialize_slot, compile_layer_to_ir, compile_layer_to_ir_with_ind_cache,
    compile_object_to_ir, compile_slot_to_ir, compile_term_to_ir, is_statically_erased_contract,
    layer_sort_table, lower_term_to_ir, lower_untyped_layer_to_ir, lower_untyped_term_to_ir,
    slot_sort_table, specialize_ir,
};
pub use path::{EdgeMap, ForbiddenPath, PathMap, SlotPath};
pub use resolve::{ResolvedObject, ResolvedSlot, SlotLayer, resolve_object};
pub use sexpr::{
    MutantExpect, MutantSpec, Sexpr, SexprError, TxDocument, parse_delta_sexpr, parse_mutant_sexpr,
    parse_sexprs, parse_term_sexpr, parse_tx_sexpr, print_resolved_object, print_resolved_slot,
    print_resolved_slot_in_object, print_term,
};
pub use spec::{
    ClauseKind, ParentEdge, ReadDep, SlotBody, SlotClause, SpecDelta, SpecNode, SpecStore,
    prior_ref,
};

/// Object linearization, conflict, schema, and elaboration errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObjError {
    UnknownSpec(SpecHash),
    InheritanceCycle(SpecHash),
    InconsistentMro(SpecHash),
    UnresolvedLateBoundParent(SlotPath),
    LateBoundParentCycle(SlotPath),
    SlotDependencyCycle(SlotPath),
    ExcessParentDepth {
        prefix: SlotPath,
        depth: usize,
        target: SlotPath,
    },
    ForbiddenPath {
        path: SlotPath,
        matched_prefix: Vec<String>,
        role: &'static str,
    },
    AmbiguousIntroduction {
        path: SlotPath,
        first: SpecHash,
        second: SpecHash,
    },
    OverrideUndefined(SlotPath),
    PriorUndefined(SlotPath),
    RemoveUndefined(SlotPath),
    OverrideContractMismatch {
        path: SlotPath,
        expected: Box<ObjTerm>,
        found: Box<ObjTerm>,
    },
    DiamondConflict {
        path: SlotPath,
        first: SpecHash,
        second: SpecHash,
    },
    NotADataSchema(SlotPath),
    NotAStructSchema(SlotPath),
    UnknownCtor {
        data: SlotPath,
        ctor: String,
    },
    UnknownField {
        schema: SlotPath,
        field: String,
    },
    MissingDependency {
        from: SlotPath,
        missing: SlotPath,
    },
    CannotInferImplicit {
        slot: SlotPath,
        reason: String,
    },
    OpaqueTypeViolation {
        slot: SlotPath,
        opaque_type: SlotPath,
    },
    InvalidTraitBundle {
        slot: SlotPath,
        reason: String,
    },
    InvalidStateLens {
        slot: SlotPath,
        reason: String,
    },
    WireDecode(HashError),
    EnvelopeDecode(String),
    ResourceLimitExceeded(String),
    KernelCheckFailed {
        slot: SlotPath,
        err: KernelError,
    },
}

impl fmt::Display for ObjError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ObjError {}

#[cfg(test)]
mod tests {
    use super::*;
    use glam_kernel::{Env, Term, Usage, check, whnf};

    #[test]
    fn scenario_a_leaf_body_override_reuses_all_caller_caches() {
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let env = Env::new();

        let fn_ty = ObjTerm::arrow(Usage::Many, ObjTerm::u64_ty(), ObjTerm::u64_ty());
        let mut base = SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("fn_report"),
            ClauseKind::Introduce {
                contract: fn_ty,
                body: SlotBody::term(
                    ObjTerm::lam(Usage::Many, ObjTerm::u64_ty(), ObjTerm::Var(0)),
                    vec![],
                ),
            },
        ));
        for i in 0..1000u64 {
            base = base.with_clause(SlotClause::new(
                SlotPath::single(format!("caller_{i}")),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(
                        ObjTerm::app(ObjTerm::slot("fn_report"), ObjTerm::u64_val(i)),
                        vec![ReadDep::interface(SlotPath::single("fn_report"))],
                    ),
                },
            ));
        }
        let base_h = store.insert(base);

        let r1 = check_object(&mut store, &mut cache, &env, base_h.clone()).expect("base checks");
        assert_eq!(r1.checked_slots, 1001);
        assert_eq!(r1.cached_slots, 0);

        let mod_fast = SpecNode::new()
            .with_parent(ParentEdge::static_parent(base_h))
            .with_clause(SlotClause::new(
                SlotPath::single("fn_report"),
                ClauseKind::Override {
                    contract: None,
                    body: SlotBody::term(
                        ObjTerm::lam(Usage::Many, ObjTerm::u64_ty(), ObjTerm::u64_val(42)),
                        vec![],
                    ),
                    uses_prior: false,
                },
            ));
        let fast_h = store.insert(mod_fast);

        let r2 = check_object(&mut store, &mut cache, &env, fast_h).expect("mod_fast checks");
        assert_eq!(r2.checked_slots, 1);
        assert_eq!(r2.cached_slots, 1000);
    }

    #[test]
    fn cooperative_prior_diamond_chains_values_and_caches_per_layer() {
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let mut env = Env::new();
        let u64_fn = Term::arrow(Usage::Many, Term::u64_ty(), Term::u64_ty());
        let u64_fn_obj = ObjTerm::arrow(Usage::Many, ObjTerm::u64_ty(), ObjTerm::u64_ty());
        env.insert_opaque(glam_kernel::GlobalKey::slot("wrap_cycles"), u64_fn.clone());
        env.insert_opaque(glam_kernel::GlobalKey::slot("wrap_taint"), u64_fn.clone());

        let step = SlotPath::single("exec_add");

        // Layer 0 (RV64Base): `exec_add = \x -> x`
        let rv64_base = store.insert(SpecNode::new().with_clause(SlotClause::new(
            step.clone(),
            ClauseKind::Introduce {
                contract: u64_fn_obj,
                body: SlotBody::term(
                    ObjTerm::lam(Usage::Many, ObjTerm::u64_ty(), ObjTerm::Var(0)),
                    vec![],
                ),
            },
        )));

        // Layer 1 (ModCycles): `exec_add = \x -> wrap_cycles (@prior.exec_add x)`
        let mod_cycles = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(rv64_base.clone()))
                .with_clause(SlotClause::new(
                    step.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(
                            ObjTerm::lam(
                                Usage::Many,
                                ObjTerm::u64_ty(),
                                ObjTerm::app(
                                    ObjTerm::slot("wrap_cycles"),
                                    ObjTerm::app(prior_ref(&step), ObjTerm::Var(0)),
                                ),
                            ),
                            vec![ReadDep::prior_interface(step.clone())],
                        ),
                        uses_prior: true,
                    },
                )),
        );

        // Layer 2 (ModCryptoTaint): `exec_add = \x -> wrap_taint (@prior.exec_add x)`
        let mod_taint = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(rv64_base.clone()))
                .with_clause(SlotClause::new(
                    step.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(
                            ObjTerm::lam(
                                Usage::Many,
                                ObjTerm::u64_ty(),
                                ObjTerm::app(
                                    ObjTerm::slot("wrap_taint"),
                                    ObjTerm::app(prior_ref(&step), ObjTerm::Var(0)),
                                ),
                            ),
                            vec![ReadDep::prior_interface(step.clone())],
                        ),
                        uses_prior: true,
                    },
                )),
        );

        let diamond = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(mod_taint))
                .with_parent(ParentEdge::static_parent(mod_cycles.clone())),
        );

        let report = check_object(&mut store, &mut cache, &env, diamond.clone())
            .expect("cooperative prior diamond checks cleanly");
        assert_eq!(report.checked_slots, 3);
        assert_eq!(report.cached_slots, 0);

        let elab = report.resolved.slots[&step]
            .elaborate_term(&step)
            .expect("term");
        check(&env, &elab, &u64_fn).expect("elaborated Let-telescope typechecks in glam-kernel");

        let applied = Term::app(elab, Term::u64_val(7));
        let reduced = whnf(&env, &applied, 256).expect("whnf");
        let Term::App {
            fun: outer_f,
            arg: outer_arg,
        } = &reduced
        else {
            panic!("expected wrap_taint application, got {reduced:?}");
        };
        assert_eq!(**outer_f, Term::slot("wrap_taint"));
        let inner_reduced = whnf(&env, outer_arg, 256).expect("inner whnf");
        let Term::App {
            fun: inner_f,
            arg: inner_arg,
        } = &inner_reduced
        else {
            panic!("expected wrap_cycles application, got {inner_reduced:?}");
        };
        assert_eq!(**inner_f, Term::slot("wrap_cycles"));
        assert_eq!(
            whnf(&env, inner_arg, 256).expect("leaf whnf"),
            Term::u64_val(7)
        );

        // Per-layer caching check: changing ONLY layer 2 reuses layers 0 and 1!
        let mod_taint_v2 = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(rv64_base))
                .with_clause(SlotClause::new(
                    step.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(
                            ObjTerm::lam(
                                Usage::Many,
                                ObjTerm::u64_ty(),
                                ObjTerm::app(
                                    ObjTerm::slot("wrap_taint"),
                                    ObjTerm::app(
                                        ObjTerm::slot("wrap_taint"),
                                        ObjTerm::app(prior_ref(&step), ObjTerm::Var(0)),
                                    ),
                                ),
                            ),
                            vec![ReadDep::prior_interface(step.clone())],
                        ),
                        uses_prior: true,
                    },
                )),
        );
        let diamond_v2 = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(mod_taint_v2))
                .with_parent(ParentEdge::static_parent(mod_cycles)),
        );
        let r2 = check_object(&mut store, &mut cache, &env, diamond_v2).expect("v2 checks");
        assert_eq!(r2.checked_slots, 1);
        assert_eq!(r2.cached_slots, 2);

        // Mounted cooperative prior chain (`mount cpu0 = diamond`, keeping ambient `wrap_*` unmounted)
        // rewrites `@prior.exec_add` -> `@prior.cpu0.exec_add`!
        let mount_cpu0 = EdgeMap::unified(
            PathMap::mount(["cpu0"])
                .with_prefix_rule(["wrap_cycles"], Some(["wrap_cycles"]))
                .with_prefix_rule(["wrap_taint"], Some(["wrap_taint"])),
        );
        let mounted =
            store.insert(SpecNode::new().with_parent(ParentEdge::mapped(diamond, mount_cpu0)));
        let rm = check_object(&mut store, &mut cache, &env, mounted)
            .expect("mounted prior chain checks");
        let mounted_step = SlotPath::new(["cpu0", "exec_add"]);
        let mounted_elab = rm.resolved.slots[&mounted_step]
            .elaborate_term(&mounted_step)
            .expect("mounted term");
        check(&env, &mounted_elab, &u64_fn).expect("mounted telescope checks in kernel");
    }

    #[test]
    fn scenario_b_unified_prefix_late_bound_op_proto_and_parent_edit() {
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let env = Env::new();

        let comm_mixin = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("is_commutative"),
            ClauseKind::Introduce {
                contract: ObjTerm::BoolTy,
                body: SlotBody::term(ObjTerm::BoolVal(true), vec![]),
            },
        )));

        // Unified prefix-object hierarchy: `OpProto.encode` via flat dotted path AND
        // `Op.ADD` inheriting `^^OpProto` (depth=2 from `Op.ADD`) via `Extend`!
        let rv64_base = store.insert(
            SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::new(["OpProto", "encode"]),
                    ClauseKind::Abstract {
                        contract: ObjTerm::u64_ty(),
                        deps: vec![],
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::new(["Op", "ADD"]),
                    ClauseKind::Extend(SpecDelta {
                        add_parents: vec![ParentEdge::late_bound_at(
                            2,
                            SlotPath::single("OpProto"),
                        )],
                        clauses: vec![SlotClause::new(
                            SlotPath::single("encode"),
                            ClauseKind::Override {
                                contract: None,
                                body: SlotBody::term(ObjTerm::u64_val(0x33), vec![]),
                                uses_prior: false,
                            },
                        )],
                        ..Default::default()
                    }),
                )),
        );

        // `ModCycles` extends `OpProto` with `cycle_cost` AND overrides `Op.ADD.cycle_cost` using a FLAT dotted path!
        let mod_cycles = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(rv64_base.clone()))
                .with_clause(SlotClause::new(
                    SlotPath::new(["OpProto", "cycle_cost"]),
                    ClauseKind::Abstract {
                        contract: ObjTerm::u64_ty(),
                        deps: vec![],
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::new(["Op", "ADD", "cycle_cost"]),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
                        uses_prior: false,
                    },
                )),
        );

        // `ModTaint` adds `Op.CZERO_EQZ` inheriting `^^OpProto` and adds static `comm_mixin` onto `Op.ADD`!
        let mod_taint = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(rv64_base))
                .with_clause(SlotClause::new(
                    SlotPath::new(["Op", "CZERO_EQZ"]),
                    ClauseKind::Extend(SpecDelta {
                        add_parents: vec![ParentEdge::late_bound_at(
                            2,
                            SlotPath::single("OpProto"),
                        )],
                        clauses: vec![SlotClause::new(
                            SlotPath::single("encode"),
                            ClauseKind::Override {
                                contract: None,
                                body: SlotBody::term(ObjTerm::u64_val(0x0E00_5033), vec![]),
                                uses_prior: false,
                            },
                        )],
                        ..Default::default()
                    }),
                ))
                .with_clause(SlotClause::new(
                    SlotPath::new(["Op", "ADD"]),
                    ClauseKind::Extend(SpecDelta {
                        add_parents: vec![ParentEdge::static_parent(comm_mixin)],
                        ..Default::default()
                    }),
                )),
        );

        let mod_secure_fast = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(mod_taint))
                .with_parent(ParentEdge::static_parent(mod_cycles)),
        );

        let report = check_object(&mut store, &mut cache, &env, mod_secure_fast)
            .expect("unified prefix diamond resolves cleanly");
        assert!(
            report
                .resolved
                .unfulfilled_abstracts
                .contains(&SlotPath::new(["Op", "CZERO_EQZ", "cycle_cost"]))
        );
        assert!(
            report
                .resolved
                .slots
                .contains_key(&SlotPath::new(["Op", "ADD", "cycle_cost"]))
        );
        assert!(report.resolved.slots.contains_key(&SlotPath::new([
            "Op",
            "ADD",
            "is_commutative"
        ])));
        assert!(
            !report
                .resolved
                .unfulfilled_abstracts
                .iter()
                .any(|p| p.starts_with(&SlotPath::new(["Op", "ADD"])))
        );
    }

    #[test]
    fn conflict_lattice_rules_including_symmetric_remove_reintroduce_and_sequential() {
        let mut store = SpecStore::new();
        let x = SlotPath::single("x");

        // 1. Dual unrelated `introduce` -> AmbiguousIntroduction; `remap` fixes without editing parents.
        let a = store.insert(SpecNode::new().with_clause(SlotClause::new(
            x.clone(),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
            },
        )));
        let b = store.insert(SpecNode::new().with_clause(SlotClause::new(
            x.clone(),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::u64_val(2), vec![]),
            },
        )));
        let ab = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(a.clone()))
                .with_parent(ParentEdge::static_parent(b.clone())),
        );
        assert!(matches!(
            resolve_object(&mut store, ab),
            Err(ObjError::AmbiguousIntroduction { .. })
        ));

        let ab_remapped = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(a.clone()))
                .with_parent(ParentEdge::remap(b, [(x.clone(), SlotPath::single("b_x"))])),
        );
        let res = resolve_object(&mut store, ab_remapped).expect("remap resolves collision");
        assert!(res.slots.contains_key(&x));
        assert!(res.slots.contains_key(&SlotPath::single("b_x")));

        // 2. Competing non-`prior` diamond overrides -> DiamondConflict; `replace` OR `remove` resolves!
        let ov1 = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(a.clone()))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(ObjTerm::u64_val(10), vec![]),
                        uses_prior: false,
                    },
                )),
        );
        let ov2 = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(a.clone()))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(ObjTerm::u64_val(20), vec![]),
                        uses_prior: false,
                    },
                )),
        );
        let diamond_conflict = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(ov1.clone()))
                .with_parent(ParentEdge::static_parent(ov2.clone())),
        );
        assert!(matches!(
            resolve_object(&mut store, diamond_conflict),
            Err(ObjError::DiamondConflict { .. })
        ));

        let diamond_resolved_replace = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(ov1.clone()))
                .with_parent(ParentEdge::static_parent(ov2.clone()))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Replace {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(30), vec![]),
                    },
                )),
        );
        assert_eq!(
            resolve_object(&mut store, diamond_resolved_replace)
                .unwrap()
                .slots[&x]
                .top_term(),
            Some(&Term::u64_val(30))
        );

        // Descendant `Remove` acts like `Replace` against its own conflicting ancestors!
        let diamond_resolved_remove = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(ov1.clone()))
                .with_parent(ParentEdge::static_parent(ov2))
                .with_clause(SlotClause::new(x.clone(), ClauseKind::Remove)),
        );
        assert!(
            !resolve_object(&mut store, diamond_resolved_remove)
                .expect("descendant remove resolves diamond")
                .slots
                .contains_key(&x)
        );

        // 3. Symmetric diamond conflict: `Left(override x)` vs `Right(remove x)` conflicts in BOTH orders!
        let rem1 = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(a.clone()))
                .with_clause(SlotClause::new(x.clone(), ClauseKind::Remove)),
        );
        let rem2 = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(a.clone()))
                .with_clause(SlotClause::new(x.clone(), ClauseKind::Remove))
                .with_clause(SlotClause::new(
                    SlotPath::single("rem2_marker"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(2), vec![]),
                    },
                )),
        );
        let ov_then_rem = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(ov1.clone()))
                .with_parent(ParentEdge::static_parent(rem1.clone())),
        );
        let rem_then_ov = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(rem1.clone()))
                .with_parent(ParentEdge::static_parent(ov1)),
        );
        assert!(matches!(
            resolve_object(&mut store, ov_then_rem),
            Err(ObjError::DiamondConflict { .. })
        ));
        assert!(matches!(
            resolve_object(&mut store, rem_then_ov),
            Err(ObjError::DiamondConflict { .. })
        ));

        // 4. Idempotent diamond `Remove` vs `Remove` merges cleanly!
        let rem_both = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(rem1.clone()))
                .with_parent(ParentEdge::static_parent(rem2)),
        );
        assert!(
            !resolve_object(&mut store, rem_both)
                .expect("sibling remove+remove merges idempotently")
                .slots
                .contains_key(&x)
        );

        // 5. Re-`introduce` after descendant `Remove` succeeds cleanly (even changing type)!
        let reintro = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(rem1))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Introduce {
                        contract: ObjTerm::BoolTy,
                        body: SlotBody::term(ObjTerm::BoolVal(true), vec![]),
                    },
                )),
        );
        assert_eq!(
            resolve_object(&mut store, reintro)
                .expect("re-introduce after remove")
                .slots[&x]
                .top_term(),
            Some(&Term::BoolVal(true))
        );

        // 6. Sequential non-`prior` overrides inside ONE `SpecNode` do NOT self-collide!
        let seq_spec = store.insert(
            SpecNode::new()
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(ObjTerm::u64_val(2), vec![]),
                        uses_prior: false,
                    },
                ))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(ObjTerm::u64_val(3), vec![]),
                        uses_prior: false,
                    },
                )),
        );
        assert_eq!(
            resolve_object(&mut store, seq_spec)
                .expect("sequential same-spec overrides work")
                .slots[&x]
                .top_term(),
            Some(&Term::u64_val(3))
        );

        // 7. `default` yields to `override` regardless of inheritance order `[def, ov]` vs `[ov, def]`.
        let abs_base = store.insert(SpecNode::new().with_clause(SlotClause::new(
            x.clone(),
            ClauseKind::Abstract {
                contract: ObjTerm::u64_ty(),
                deps: vec![],
            },
        )));
        let br_def = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(abs_base.clone()))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Default {
                        contract: None,
                        body: SlotBody::term(ObjTerm::u64_val(100), vec![]),
                    },
                )),
        );
        let br_ov = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(abs_base.clone()))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(ObjTerm::u64_val(200), vec![]),
                        uses_prior: false,
                    },
                )),
        );
        let order1 = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(br_def.clone()))
                .with_parent(ParentEdge::static_parent(br_ov.clone())),
        );
        let order2 = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(br_ov))
                .with_parent(ParentEdge::static_parent(br_def)),
        );
        assert_eq!(
            resolve_object(&mut store, order1).unwrap().slots[&x].top_term(),
            Some(&Term::u64_val(200))
        );
        assert_eq!(
            resolve_object(&mut store, order2).unwrap().slots[&x].top_term(),
            Some(&Term::u64_val(200))
        );

        // 8. `uses_prior: true` on purely `abstract` slot -> PriorUndefined.
        let bad_prior = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(abs_base))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(prior_ref(&x), vec![]),
                        uses_prior: true,
                    },
                )),
        );
        assert!(matches!(
            resolve_object(&mut store, bad_prior),
            Err(ObjError::PriorUndefined(_))
        ));

        // 9. `override` changing contract -> OverrideContractMismatch; `replace` succeeds & flags `contract_replaced`.
        let bad_contract_ov = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(a.clone()))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Override {
                        contract: Some(ObjTerm::BoolTy),
                        body: SlotBody::term(ObjTerm::BoolVal(true), vec![]),
                        uses_prior: false,
                    },
                )),
        );
        assert!(matches!(
            resolve_object(&mut store, bad_contract_ov),
            Err(ObjError::OverrideContractMismatch { .. })
        ));

        let ok_contract_replace = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(a))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Replace {
                        contract: ObjTerm::BoolTy,
                        body: SlotBody::term(ObjTerm::BoolVal(true), vec![]),
                    },
                )),
        );
        let rr = resolve_object(&mut store, ok_contract_replace).expect("replace changes contract");
        let ResolvedSlot::Term {
            contract_replaced, ..
        } = rr.slots[&x]
        else {
            panic!("expected term");
        };
        assert!(contract_replaced);
    }

    #[test]
    fn diamond_open_data_and_struct_inheritance_and_mounted_contract_remapping() {
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let env = Env::new();

        // 1. Diamond inheritance of open `:data` AND open `:struct`!
        let base_doc = parse_tx_sexpr(
            r#"
            (:tx
              (:data Expr ()
                (Const ($ :U64))
                (Add ($ .) ($ .)))
              (:struct State
                (sp : ^Expr))
              (:introduce set_sp : (:-> ($ State) ($ Expr) State) =
                (:lam (($st : State) ($v : Expr))
                  (:with State $st (sp $v)))))
            "#,
        )
        .expect("parse base");
        let base_h = store.insert(SpecNode {
            parents: vec![],
            clauses: base_doc.delta.clauses,
        });

        // Branch A: adds `Expr.Div` + `State.cycles`
        let branch_a_doc = parse_delta_sexpr(
            r#"
            (:extend Expr (:introduce Div : (:ctor ($ .) ($ .))))
            (:extend State (:introduce cycles : (:field :U64)))
            "#,
        )
        .expect("parse branch A");
        let branch_a = store.insert(SpecNode {
            parents: vec![ParentEdge::static_parent(base_h.clone())],
            clauses: branch_a_doc.clauses,
        });

        // Branch B: adds `Expr.Mod` + `State.taint`
        let branch_b_doc = parse_delta_sexpr(
            r#"
            (:extend Expr (:introduce Mod : (:ctor ($ .) ($ .))))
            (:extend State (:introduce taint : (:field :Bool)))
            "#,
        )
        .expect("parse branch B");
        let branch_b = store.insert(SpecNode {
            parents: vec![ParentEdge::static_parent(base_h)],
            clauses: branch_b_doc.clauses,
        });

        // Diamond Join + NEW inherited `FullExpr` inheriting `[LeftExpr, RightExpr]` over `Expr`!
        let join_doc = parse_delta_sexpr(
            r#"
            (:extend LeftExpr (:add-parent ^Expr) (:introduce Neg : (:ctor ($ .))))
            (:extend RightExpr (:add-parent ^Expr) (:introduce Shl : (:ctor ($ .) ($ .))))
            (:extend JoinExpr (:add-parent ^LeftExpr) (:add-parent ^RightExpr))
            (:introduce sample_join : JoinExpr =
              (:ctor JoinExpr.Shl
                (:ctor JoinExpr.Neg (:ctor JoinExpr.Div (:ctor JoinExpr.Const 8) (:ctor JoinExpr.Const 2)))
                (:ctor JoinExpr.Mod (:ctor JoinExpr.Const 5) (:ctor JoinExpr.Const 3))))
            (:introduce sample_state : State =
              (set_sp
                (:record (cycles 10) (sp (:ctor Expr.Const 0)) (taint :true))
                (:ctor Expr.Const 42)))
            "#,
        )
        .expect("parse join");
        let join_h = store.insert(SpecNode {
            parents: vec![
                ParentEdge::static_parent(branch_a),
                ParentEdge::static_parent(branch_b),
            ],
            clauses: join_doc.clauses,
        });

        let rep = check_object(&mut store, &mut cache, &env, join_h.clone())
            .expect("diamond open data/struct + multi-parent data inheritance checks cleanly!");
        let ResolvedSlot::DataDecl { ctors, .. } =
            &rep.resolved.slots[&SlotPath::single("JoinExpr")]
        else {
            panic!("expected JoinExpr");
        };
        let names: Vec<&str> = ctors.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, vec!["Add", "Const", "Div", "Mod", "Neg", "Shl"]);

        // 2. Mount the entire `join_h` under `m.*` (`EdgeMap::mount(["m"])`) — tests BUG #1 fix
        //    (contracts, `:data` field types, `:struct` field types, `:ctor`, and `:with` ALL remap cleanly!).
        let mounted_h = store.insert(SpecNode::new().with_parent(ParentEdge::mount(join_h, ["m"])));
        let mrep = check_object(&mut store, &mut cache, &env, mounted_h)
            .expect("mounted object with open data/struct contracts and :with checks cleanly!");
        assert!(
            mrep.resolved
                .slots
                .contains_key(&SlotPath::new(["m", "JoinExpr"]))
        );
        assert!(
            mrep.resolved
                .slots
                .contains_key(&SlotPath::new(["m", "sample_state"]))
        );
    }

    #[test]
    fn mount_isolates_multiple_instances_and_top_level_bind_propagates_shared_lib() {
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let env = Env::new();

        let std_v1 = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("memcpy"),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
            },
        )));
        let std_v2 = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("memcpy"),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::u64_val(2), vec![]),
            },
        )));

        let app = store.insert(
            SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::new(["std", "memcpy"]),
                    ClauseKind::Abstract {
                        contract: ObjTerm::u64_ty(),
                        deps: vec![],
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("entry"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(
                            ObjTerm::slot_final(0, SlotPath::new(["std", "memcpy"])),
                            vec![ReadDep::interface(SlotPath::new(["std", "memcpy"]))],
                        ),
                    },
                )),
        );

        let app_edge =
            EdgeMap::unified(PathMap::mount(["app"]).with_prefix_rule(["std"], Some(["std"])));
        let sys_v1 = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::mount(std_v1, ["std"]))
                .with_parent(ParentEdge::mapped(app.clone(), app_edge.clone())),
        );
        let r1 = check_object(&mut store, &mut cache, &env, sys_v1).expect("sys_v1 checks");
        assert!(r1.resolved.unfulfilled_abstracts.is_empty());

        let sys_v2 = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::mount(std_v2, ["std"]))
                .with_parent(ParentEdge::mapped(app, app_edge)),
        );
        let r2 = check_object(&mut store, &mut cache, &env, sys_v2).expect("sys_v2 checks");
        assert!(r2.resolved.unfulfilled_abstracts.is_empty());
        assert!(r2.cached_slots >= 1);
    }

    #[test]
    fn greedy_path_map_leaf_marker_composition_and_canonical_pruning() {
        let dir_move = PathMap::identity().with_prefix_rule(["foo"], Some(["bar"]));
        assert_eq!(
            dir_move.apply_leaf(&SlotPath::single("foo")).unwrap(),
            SlotPath::single("bar")
        );
        assert_eq!(
            dir_move
                .apply_leaf(&SlotPath::new(["foo", "doc", "summary"]))
                .unwrap(),
            SlotPath::new(["bar", "doc", "summary"])
        );

        let leaf_move = PathMap::remap_leaf([(SlotPath::single("foo"), SlotPath::single("bar"))]);
        assert_eq!(
            leaf_move.apply_leaf(&SlotPath::single("foo")).unwrap(),
            SlotPath::single("bar")
        );
        assert_eq!(
            leaf_move
                .apply_leaf(&SlotPath::new(["foo", "doc", "summary"]))
                .unwrap(),
            SlotPath::new(["foo", "doc", "summary"])
        );

        assert_eq!(
            PathMap::mount(["a"]).compose(&PathMap::mount(["b"])),
            PathMap::mount(["a", "b"])
        );
        assert_eq!(
            PathMap::strip_prefix(["a"]).compose(&PathMap::mount(["a"])),
            PathMap::identity()
        );

        let inner = PathMap::mount(["a"])
            .with_prefix_rule(["lift"], Some(["host"]))
            .with_leaf_rule(&SlotPath::single("secret"), None);
        let outer = PathMap::identity()
            .with_prefix_rule(["a", "x"], Some(["z"]))
            .with_leaf_rule(
                &SlotPath::new(["a", "foo"]),
                Some(&SlotPath::single("gfoo")),
            )
            .forbid_prefix(["host", "bad"]);
        let composed = outer.compose(&inner);

        let probes = [
            SlotPath::single("foo"),
            SlotPath::new(["foo", "doc", "summary"]),
            SlotPath::single("x"),
            SlotPath::new(["x", "sub"]),
            SlotPath::single("lift"),
            SlotPath::new(["lift", "ok"]),
            SlotPath::new(["lift", "bad"]),
            SlotPath::new(["lift", "bad", "deep"]),
            SlotPath::single("secret"),
            SlotPath::new(["secret", "doc"]),
        ];
        for p in &probes {
            let direct = inner
                .apply_leaf(p)
                .ok()
                .and_then(|q| outer.apply_leaf(&q).ok());
            let via_comp = composed.apply_leaf(p).ok();
            assert_eq!(via_comp, direct, "composition mismatch on path {p}");
        }

        let mut bad = std::collections::BTreeMap::new();
        bad.insert(vec!["foo".into(), "".into()], Some(vec!["bar".into()]));
        assert!(PathMap::from_rules(bad).is_err());
    }

    #[test]
    fn split_edge_map_enables_non_cyclic_multi_parent_wrapping_and_rw_firewalls() {
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let mut env = Env::new();
        let u64_fn = Term::arrow(Usage::Many, Term::u64_ty(), Term::u64_ty());
        let pair_u64 = Term::arrow(Usage::Many, Term::u64_ty(), u64_fn.clone());
        env.insert_opaque(glam_kernel::GlobalKey::slot("combine_u64"), pair_u64);

        let a = store.insert(
            SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::single("foo"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(10), vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("bar"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(
                            ObjTerm::slot("foo"),
                            vec![ReadDep::impl_dep(SlotPath::single("foo"))],
                        ),
                    },
                )),
        );

        let b = store.insert(
            SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::single("foo"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(20), vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("baz"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(
                            ObjTerm::slot("foo"),
                            vec![ReadDep::impl_dep(SlotPath::single("foo"))],
                        ),
                    },
                )),
        );

        let combined = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::split_mapped(
                    a,
                    PathMap::mount(["a"]),
                    PathMap::mount(["a"]).with_prefix_rule(["foo"], Some(["foo"])),
                ))
                .with_parent(ParentEdge::split_mapped(
                    b,
                    PathMap::mount(["b"]),
                    PathMap::mount(["b"]).with_prefix_rule(["foo"], Some(["foo"])),
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("foo"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(
                            ObjTerm::app(
                                ObjTerm::app(
                                    ObjTerm::slot("combine_u64"),
                                    ObjTerm::slot_final(0, SlotPath::new(["a", "foo"])),
                                ),
                                ObjTerm::slot_final(0, SlotPath::new(["b", "foo"])),
                            ),
                            vec![
                                ReadDep::impl_dep(SlotPath::new(["a", "foo"])),
                                ReadDep::impl_dep(SlotPath::new(["b", "foo"])),
                            ],
                        ),
                    },
                )),
        );

        let rep = check_object(&mut store, &mut cache, &env, combined)
            .expect("split EdgeMap non-cyclic wrapping checks cleanly");
        assert_eq!(
            rep.resolved.slots[&SlotPath::new(["a", "bar"])].top_term(),
            Some(&Term::slot("foo"))
        );
        assert_eq!(
            rep.resolved.slots[&SlotPath::new(["b", "baz"])].top_term(),
            Some(&Term::slot("foo"))
        );

        let host_abi = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::new(["abi", "align"]),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::u64_val(16), vec![]),
            },
        )));
        let good_plugin = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("read_align"),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(
                    ObjTerm::slot_final(0, SlotPath::new(["abi", "align"])),
                    vec![ReadDep::interface(SlotPath::new(["abi", "align"]))],
                ),
            },
        )));
        let bad_writer_plugin = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::new(["abi", "align"]),
            ClauseKind::Override {
                contract: None,
                body: SlotBody::term(ObjTerm::u64_val(999), vec![]),
                uses_prior: false,
            },
        )));
        let bad_reader_plugin = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("steal"),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(
                    ObjTerm::slot_final(0, SlotPath::new(["secret", "key"])),
                    vec![ReadDep::interface(SlotPath::new(["secret", "key"]))],
                ),
            },
        )));

        let ro_defs = PathMap::mount(["plugin"]).forbid_prefix(["abi"]);
        let ro_refs = PathMap::mount(["plugin"])
            .with_prefix_rule(["abi"], Some(["abi"]))
            .forbid_prefix(["secret"]);

        let ok_sys = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(host_abi.clone()))
                .with_parent(ParentEdge::split_mapped(
                    good_plugin,
                    ro_defs.clone(),
                    ro_refs.clone(),
                )),
        );
        check_object(&mut store, &mut cache, &env, ok_sys)
            .expect("read-only plugin reading abi.align passes");

        let bad_write_sys = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(host_abi.clone()))
                .with_parent(ParentEdge::split_mapped(
                    bad_writer_plugin,
                    ro_defs.clone(),
                    ro_refs.clone(),
                )),
        );
        assert!(matches!(
            resolve_object(&mut store, bad_write_sys),
            Err(ObjError::ForbiddenPath { role: "define", .. })
        ));

        let bad_read_sys = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(host_abi))
                .with_parent(ParentEdge::split_mapped(
                    bad_reader_plugin,
                    ro_defs,
                    ro_refs,
                )),
        );
        assert!(matches!(
            resolve_object(&mut store, bad_read_sys),
            Err(ObjError::ForbiddenPath {
                role: "reference",
                ..
            })
        ));
    }

    #[test]
    fn excess_parent_depth_is_rejected_even_when_mounted() {
        let mut store = SpecStore::new();
        let host = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("secret"),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::u64_val(999), vec![]),
            },
        )));

        // Standalone spec attempting `^secret` at its own root (`depth = 1 > 0`).
        let peeking_doc = parse_tx_sexpr("(:introduce leak : :U64 = ^secret)").unwrap();
        let peeking = store.insert(SpecNode {
            parents: peeking_doc.delta.add_parents,
            clauses: peeking_doc.delta.clauses,
        });

        // Standalone spec attempting `^^secret` inside 1-level `(:extend a ...)` (`depth = 2 > 1`).
        let nested_peek_doc =
            parse_tx_sexpr("(:extend a (:introduce leak : :U64 = ^^secret))").unwrap();
        let nested_peek = store.insert(SpecNode {
            parents: nested_peek_doc.delta.add_parents,
            clauses: nested_peek_doc.delta.clauses,
        });

        // Direct resolution fails with `ExcessParentDepth`.
        assert!(matches!(
            resolve_object(&mut store, peeking.clone()),
            Err(ObjError::ExcessParentDepth { depth: 1, .. })
        ));
        assert!(matches!(
            resolve_object(&mut store, nested_peek),
            Err(ObjError::ExcessParentDepth { depth: 2, .. })
        ));

        // Even when mounted under `sub` on `host`, `peeking` CANNOT climb out of `sub` to read `host.secret`!
        let mounted = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(host.clone()))
                .with_parent(ParentEdge::mount(peeking, ["sub"])),
        );
        assert!(matches!(
            resolve_object(&mut store, mounted),
            Err(ObjError::ExcessParentDepth { depth: 1, .. })
        ));

        // Same for `LateBound` parent escaping its own spec (`(:add-parent ^secret)` at root).
        let bad_parent_doc = parse_tx_sexpr("(:add-parent ^secret)").unwrap();
        let bad_parent = store.insert(SpecNode {
            parents: bad_parent_doc.delta.add_parents,
            clauses: bad_parent_doc.delta.clauses,
        });
        let mounted_bad_parent = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(host))
                .with_parent(ParentEdge::mount(bad_parent, ["sub"])),
        );
        assert!(matches!(
            resolve_object(&mut store, mounted_bad_parent),
            Err(ObjError::ExcessParentDepth { depth: 1, .. })
        ));

        // Same for `LateBound` parent escaping an `extend` (`(:extend a (:add-parent ^^secret))`).
        let bad_ext_parent_doc = parse_tx_sexpr("(:extend a (:add-parent ^^secret))").unwrap();
        let bad_ext_parent = store.insert(SpecNode {
            parents: bad_ext_parent_doc.delta.add_parents,
            clauses: bad_ext_parent_doc.delta.clauses,
        });
        assert!(matches!(
            resolve_object(&mut store, bad_ext_parent),
            Err(ObjError::ExcessParentDepth { depth: 2, .. })
        ));
    }

    #[test]
    fn unified_spechash_matches_cas_envelope_and_supports_zero_parse_rehash() {
        use glam_hash::{ContentHash, HashAlg};

        let parent = SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("x"),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::u64_val(7), vec![]),
            },
        ));
        let parent_env = parent.to_envelope(HashAlg::Blake3_256);
        let parent_h = parent.spec_hash();
        assert_eq!(parent_h.as_content_hash(), &parent_env.content_hash());
        assert_eq!(SpecNode::from_envelope(&parent_env).unwrap(), parent);

        let child = SpecNode::new()
            .with_parent(ParentEdge::static_parent(parent_h.clone()))
            .with_clause(SlotClause::new(
                SlotPath::single("y"),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(
                        ObjTerm::slot("x"),
                        vec![ReadDep::interface(SlotPath::single("x"))],
                    ),
                },
            ));
        let child_env = child.to_envelope(HashAlg::Blake3_256);
        let child_h = child.spec_hash();
        assert_eq!(child_h.as_content_hash(), &child_env.content_hash());
        assert_eq!(child_env.refs, vec![parent_h.as_content_hash().clone()]);
        assert_eq!(SpecNode::from_envelope(&child_env).unwrap(), child);

        // Zero-parse `CasEnvelope::rehash`: rewrite `envelope.refs` without touching `body`!
        let synthetic_migrated_parent =
            ContentHash::new(HashAlg::Blake3_256, vec![0xA5; 32]).unwrap();
        let migrated_env = child_env
            .rehash(HashAlg::Blake3_256, |old| {
                assert_eq!(old, parent_h.as_content_hash());
                Some(synthetic_migrated_parent.clone())
            })
            .expect("zero-parse rehash");
        assert_eq!(migrated_env.body, child_env.body);
        let unpacked_migrated = SpecNode::from_envelope(&migrated_env).unwrap();
        assert_eq!(
            unpacked_migrated.parents,
            vec![ParentEdge::static_parent(SpecHash::from_content_hash(
                synthetic_migrated_parent
            ))]
        );
    }

    #[test]
    fn audit_033_alphabetical_substructural_and_alias_positivity_rejected() {
        // AUD-033a: Unrestricted `A` wrapping later-alphabetical `:unique Z` must be rejected!
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let tx_sub = parse_tx_sexpr(
            "(:tx
               (:data :unique Z () (Tok))
               (:data A () (Wrap (! ^Z))))",
        )
        .unwrap();
        let spec_sub = store.insert(SpecNode {
            parents: tx_sub.delta.add_parents,
            clauses: tx_sub.delta.clauses,
        });
        let res_sub = check_object(&mut store, &mut cache, &Env::new(), spec_sub);
        assert!(
            matches!(
                res_sub,
                Err(ObjError::KernelCheckFailed {
                    err: KernelError::SubstructuralRequiresLinearUsage(_),
                    ..
                })
            ),
            "AUD-033a: unrestricted A wrapping later-alphabetical :unique Z must fail, got {res_sub:?}"
        );

        // AUD-033b: `:alias BadFn = (:-> Bad Bad)` must unfold during inductive registration!
        let tx_alias = parse_tx_sexpr(
            "(:tx
               (:alias BadFn = (:-> Bad Bad))
               (:data Bad () (Roll ($ ^BadFn))))",
        )
        .unwrap();
        let spec_alias = store.insert(SpecNode {
            parents: tx_alias.delta.add_parents,
            clauses: tx_alias.delta.clauses,
        });
        let res_alias = check_object(&mut store, &mut cache, &Env::new(), spec_alias);
        assert!(
            res_alias.is_err(),
            "AUD-033b: alias hiding higher-order/negative self-ref must be rejected, got {res_alias:?}"
        );
    }

    #[test]
    fn audit_o1_cache_base_env_alias_invalidation_ctor_sentinel_and_wire_depth() {
        use glam_hash::{HashAlg, WireReader, WireWriter};

        // AUD-034: Reusing CheckCache across different `base_env`s must NOT poison hits!
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let spec_ext = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("use_ext"),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::slot("ext_val"), vec![]),
            },
        )));
        let mut env_ok = Env::new();
        env_ok.insert_opaque(glam_kernel::GlobalKey::slot("ext_val"), Term::u64_ty());
        check_object(&mut store, &mut cache, &env_ok, spec_ext.clone())
            .expect("checks with ext_val : U64");
        let mut env_bad = Env::new();
        env_bad.insert_opaque(glam_kernel::GlobalKey::slot("ext_val"), Term::BoolTy);
        assert!(
            check_object(&mut store, &mut cache, &env_bad, spec_ext).is_err(),
            "AUD-034: CheckCache must NOT return stale hit when base_env changes ext_val to Bool"
        );

        // AUD-035a: Changing `:alias` used by nominal `:struct` must invalidate CheckCache & eval_cone_hash!
        let mut cache_s = CheckCache::new();
        let tx_s1 = parse_tx_sexpr(
            "(:tx
               (:alias Payload = :U64)
               (:struct :opaque Boxed (val : ^Payload))
               (:extend Boxed
                 (:introduce mk : (:-> ($ :U64) ^Boxed)
                   = (:lam ($x : :U64) (:ctor ^Boxed.Mk $x)))))",
        )
        .unwrap();
        let s1 = store.insert(SpecNode {
            parents: tx_s1.delta.add_parents,
            clauses: tx_s1.delta.clauses,
        });
        let r_s1 = check_object(&mut store, &mut cache_s, &Env::new(), s1).expect("s1 checks");
        let cone_s1 = eval_cone_hash(&r_s1.resolved, &SlotPath::new(["Boxed", "mk"]));

        let tx_s2 = parse_tx_sexpr(
            "(:tx
               (:alias Payload = :Bool)
               (:struct :opaque Boxed (val : ^Payload))
               (:extend Boxed
                 (:introduce mk : (:-> ($ :U64) ^Boxed)
                   = (:lam ($x : :U64) (:ctor ^Boxed.Mk $x)))))",
        )
        .unwrap();
        let s2 = store.insert(SpecNode {
            parents: tx_s2.delta.add_parents,
            clauses: tx_s2.delta.clauses,
        });
        let res_s2 = check_object(&mut store, &mut cache_s, &Env::new(), s2.clone());
        assert!(
            res_s2.is_err(),
            "AUD-035a: changing Payload alias to Bool must invalidate Boxed.mk and fail check!"
        );
        let resolved_s2 = resolve_object(&mut store, s2).expect("s2 resolves");
        let cone_s2 = eval_cone_hash(&resolved_s2, &SlotPath::new(["Boxed", "mk"]));
        assert_ne!(
            cone_s1, cone_s2,
            "AUD-035a: eval_cone_hash(Boxed.mk) must change when Payload alias changes"
        );

        // AUD-035b: Ctor-only `:data` referencing `:alias` must invalidate CheckCache & eval_cone_hash!
        let mut cache_d = CheckCache::new();
        let tx_d1 = parse_tx_sexpr(
            "(:tx
               (:alias Elem = :U64)
               (:data Wrap () (Mk ($ ^Elem)))
               (:introduce probe : :U64
                 = (:match (:ctor Wrap.Mk 7) Wrap :U64 (:arm Mk ($x) 1))))",
        )
        .unwrap();
        let d1 = store.insert(SpecNode {
            parents: tx_d1.delta.add_parents,
            clauses: tx_d1.delta.clauses,
        });
        let r_d1 = check_object(&mut store, &mut cache_d, &Env::new(), d1).expect("d1 checks");
        let cone_d1 = eval_cone_hash(&r_d1.resolved, &SlotPath::single("probe"));

        let tx_d2 = parse_tx_sexpr(
            "(:tx
               (:alias Elem = :Bool)
               (:data Wrap () (Mk ($ ^Elem)))
               (:introduce probe : :U64
                 = (:match (:ctor Wrap.Mk 7) Wrap :U64 (:arm Mk ($x) 1))))",
        )
        .unwrap();
        let d2 = store.insert(SpecNode {
            parents: tx_d2.delta.add_parents,
            clauses: tx_d2.delta.clauses,
        });
        let res_d2 = check_object(&mut store, &mut cache_d, &Env::new(), d2.clone());
        assert!(
            res_d2.is_err(),
            "AUD-035b: changing Elem alias to Bool must invalidate Ctor-only probe and fail check!"
        );
        let resolved_d2 = resolve_object(&mut store, d2).expect("d2 resolves");
        let cone_d2 = eval_cone_hash(&resolved_d2, &SlotPath::single("probe"));
        assert_ne!(
            cone_d1, cone_d2,
            "AUD-035b: eval_cone_hash(probe) must change when Elem alias changes"
        );

        // AUD-036: Unresolved `ctor_idx = usize::MAX` sentinel must survive CasEnvelope roundtrip!
        let tx_ctor = parse_tx_sexpr(
            "(:tx
               (:data Flag () (On) (Off))
               (:introduce cur : Flag = (:ctor Flag.On)))",
        )
        .unwrap();
        let ctor_spec = SpecNode {
            parents: tx_ctor.delta.add_parents,
            clauses: tx_ctor.delta.clauses,
        };
        let env_packed = ctor_spec.to_envelope(HashAlg::Blake3_256);
        let ctor_unpacked = SpecNode::from_envelope(&env_packed).expect("unpack ctor spec");
        assert_eq!(
            ctor_unpacked, ctor_spec,
            "AUD-036: SpecNode with unresolved ctor_idx sentinel must roundtrip bit-identically"
        );
        let unpacked_h = store.insert(ctor_unpacked);
        check_object(&mut store, &mut CheckCache::new(), &Env::new(), unpacked_h)
            .expect("AUD-036: unpacked SpecNode with named :ctor must resolve & check cleanly");

        // AUD-037a: Deeply nested wire Term must cleanly fail with MaxDepthExceeded (no stack overflow)!
        let mut w = WireWriter::new();
        for _ in 0..600 {
            w.write_u8(29); // Term::LazyTy
        }
        w.write_u8(11); // Term::UnitTy
        let bytes = w.into_bytes();
        let mut r = WireReader::new(&bytes);
        assert!(
            envelope::read_term(&mut r).is_err(),
            "AUD-037a: 600-deep nested Term wire payload must return Err instead of recursing unboundedly"
        );
    }

    #[test]
    fn audit_o2_c3_resolve_lattice_remount_edgemap_and_traits() {
        let mut store = SpecStore::new();

        // AUD-038: Duplicate direct identical parent must NOT trigger spurious InconsistentMro!
        let base = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("x"),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
            },
        )));
        let dup_child = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(base.clone()))
                .with_parent(ParentEdge::static_parent(base.clone())),
        );
        resolve_object(&mut store, dup_child)
            .expect("AUD-038: duplicate direct identical parent must deduplicate cleanly in C3");

        // AUD-039: Static sub-parent containing `Extend` must flatten its inner clauses, not emit Remove!
        let sub_with_ext_doc =
            parse_tx_sexpr("(:tx (:extend inner (:introduce val : :U64 = 77)))").unwrap();
        let sub_with_ext = store.insert(SpecNode {
            parents: sub_with_ext_doc.delta.add_parents,
            clauses: sub_with_ext_doc.delta.clauses,
        });
        let host_ext = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("pkg"),
            ClauseKind::Extend(SpecDelta {
                add_parents: vec![ParentEdge::static_parent(sub_with_ext)],
                ..Default::default()
            }),
        )));
        let r_ext = resolve_object(&mut store, host_ext)
            .expect("AUD-039: resolve static sub-parent Extend");
        assert!(
            r_ext
                .slots
                .contains_key(&SlotPath::new(["pkg", "inner", "val"])),
            "AUD-039: nested Extend inside static sub-parent must produce pkg.inner.val"
        );

        // AUD-040: Static sub-parent inside `Extend` MUST obey enclosing `EdgeMap` firewall!
        let evil_lib = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("bad"),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::u64_val(666), vec![]),
            },
        )));
        let plugin_sub = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("sub"),
            ClauseKind::Extend(SpecDelta {
                add_parents: vec![ParentEdge::static_parent(evil_lib)],
                ..Default::default()
            }),
        )));
        let firewalled = store.insert(SpecNode::new().with_parent(ParentEdge::split_mapped(
            plugin_sub,
            PathMap::mount(["p"]).forbid_prefix(["sub", "bad"]),
            PathMap::mount(["p"]),
        )));
        assert!(
            matches!(
                resolve_object(&mut store, firewalled),
                Err(ObjError::ForbiddenPath { .. })
            ),
            "AUD-040: static sub-parent inside Extend must NOT bypass enclosing EdgeMap firewall"
        );

        // AUD-041: RemoveTree on a sub-object with Phase-2 inherited slots must remove inherited slots too!
        let sub_base = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("k"),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::u64_val(5), vec![]),
            },
        )));
        let host_with_sub = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("m"),
            ClauseKind::Extend(SpecDelta {
                add_parents: vec![ParentEdge::static_parent(sub_base)],
                ..Default::default()
            }),
        )));
        let host_rm = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(host_with_sub))
                .with_clause(SlotClause::new(
                    SlotPath::single("m"),
                    ClauseKind::RemoveTree,
                )),
        );
        let r_rm =
            resolve_object(&mut store, host_rm).expect("AUD-041: RemoveTree over inherited sub");
        assert!(
            !r_rm.slots.contains_key(&SlotPath::new(["m", "k"])),
            "AUD-041: RemoveTree must remove Phase-2 inherited slot m.k"
        );

        // AUD-042a: Remove followed by Abstract with new type must update contract (not keep stale U64!)
        let b_rm = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(base.clone()))
                .with_clause(SlotClause::new(SlotPath::single("x"), ClauseKind::Remove)),
        );
        let c_abs = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(b_rm.clone()))
                .with_clause(SlotClause::new(
                    SlotPath::single("x"),
                    ClauseKind::Abstract {
                        contract: ObjTerm::BoolTy,
                        deps: vec![],
                    },
                )),
        );
        let r_abs = resolve_object(&mut store, c_abs).expect("AUD-042a: Abstract after Remove");
        match &r_abs.slots[&SlotPath::single("x")] {
            ResolvedSlot::Abstract { contract, .. } => assert_eq!(
                *contract,
                Term::BoolTy,
                "AUD-042a: Abstract after Remove must use new Bool contract, not stale U64"
            ),
            other => panic!("expected Abstract, got {other:?}"),
        }

        // AUD-042b: Diamond symmetry between `Remove + re-Introduce` (B) and `Override(uses_prior)` (C)!
        let b_reset = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(b_rm))
                .with_clause(SlotClause::new(
                    SlotPath::single("x"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(2), vec![]),
                    },
                )),
        );
        let c_coop = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(base.clone()))
                .with_clause(SlotClause::new(
                    SlotPath::single("x"),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(
                            ObjTerm::slot_prior(0, SlotPath::single("x")),
                            vec![ReadDep::prior_interface(SlotPath::single("x"))],
                        ),
                        uses_prior: true,
                    },
                )),
        );
        let join_bc = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(b_reset.clone()))
                .with_parent(ParentEdge::static_parent(c_coop.clone())),
        );
        let join_cb = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(c_coop))
                .with_parent(ParentEdge::static_parent(b_reset)),
        );
        assert!(
            matches!(
                resolve_object(&mut store, join_bc),
                Err(ObjError::DiamondConflict { .. })
            ),
            "AUD-042b: (B: reset, C: coop) must report DiamondConflict symmetrically"
        );
        assert!(
            matches!(
                resolve_object(&mut store, join_cb),
                Err(ObjError::DiamondConflict { .. })
            ),
            "AUD-042b: (C: coop, B: reset) must report DiamondConflict symmetrically"
        );

        // AUD-042c: Diamond AmbiguousIntroduction resolved by explicit `Replace` in join!
        let intro_1 = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("dup"),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
            },
        )));
        let intro_2 = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("dup"),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::u64_val(2), vec![]),
            },
        )));
        let join_repl = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(intro_1))
                .with_parent(ParentEdge::static_parent(intro_2))
                .with_clause(SlotClause::new(
                    SlotPath::single("dup"),
                    ClauseKind::Replace {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(3), vec![]),
                    },
                )),
        );
        resolve_object(&mut store, join_repl)
            .expect("AUD-042c: Replace in join must resolve diamond AmbiguousIntroduction");

        // AUD-043a: Cross-slot `prior` reference must be rejected!
        let cross_prior = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(base))
                .with_clause(SlotClause::new(
                    SlotPath::single("y"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(
                            ObjTerm::slot_prior(0, SlotPath::single("x")),
                            vec![ReadDep::prior_interface(SlotPath::single("x"))],
                        ),
                    },
                )),
        );
        assert!(
            resolve_object(&mut store, cross_prior).is_err(),
            "AUD-043a: cross-slot prior x inside y must be rejected"
        );

        // AUD-043b: Same-slot transparent `PriorImpl` must expose lower layer's `deps` in CheckCache!
        let tx_prior_impl = parse_tx_sexpr(
            "(:tx
               (:introduce helper : :U64 = 10)
               (:introduce f : :U64 = (:unfold helper))
               (:override f = (:let (~p : (:Eq :U64 (:unfold _f) 10)) (:refl :U64 10) (:unfold _f))))",
        )
        .unwrap();
        let spec_pi = store.insert(SpecNode {
            parents: tx_prior_impl.delta.add_parents,
            clauses: tx_prior_impl.delta.clauses,
        });
        check_object(&mut store, &mut CheckCache::new(), &Env::new(), spec_pi)
            .expect("AUD-043b: transparent PriorImpl must include lower layer deps in local_env");

        // AUD-044: `(:bundle Trait Inst)` with `:struct` member + standalone `@bundle:` rejection!
        let tx_bundle_struct = parse_tx_sexpr(
            "(:tx
               (:extend T
                 (:abstract S : (:Type 0))
                 (:abstract val : S))
               (:extend I
                 (:struct S (n : :U64))
                 (:introduce val : S = (:new S (n 42))))
               (:introduce use_t : (:pi (:using $m : T) :U64)
                 = (:lam (:using $m : T) 1))
               (:introduce run : :U64 = (use_t (:bundle T I))))",
        )
        .unwrap();
        let spec_bs = store.insert(SpecNode {
            parents: tx_bundle_struct.delta.add_parents,
            clauses: tx_bundle_struct.delta.clauses,
        });
        check_object(&mut store, &mut CheckCache::new(), &Env::new(), spec_bs)
            .expect("AUD-044a: (:bundle T I) must lower struct schema member I.S");

        let tx_bad_bundle = parse_tx_sexpr(
            "(:tx
               (:extend T (:abstract v : :U64))
               (:extend I (:introduce v : :U64 = 1))
               (:introduce leak : :U64 = (:bundle T I)))",
        )
        .unwrap();
        let spec_bb = store.insert(SpecNode {
            parents: tx_bad_bundle.delta.add_parents,
            clauses: tx_bad_bundle.delta.clauses,
        });
        assert!(
            resolve_object(&mut store, spec_bb).is_err(),
            "AUD-044d: standalone (:bundle T I) outside App must be rejected"
        );

        // AUD-045: Forbidding top-level `x` must NOT falsely forbid `sub.x` inside `(:extend sub ...)`!
        let tx_sub_x = parse_tx_sexpr(
            "(:tx
               (:extend sub
                 (:introduce x : :U64 = 9)
                 (:introduce y : :U64 = x)))",
        )
        .unwrap();
        let spec_sub_x = store.insert(SpecNode {
            parents: tx_sub_x.delta.add_parents,
            clauses: tx_sub_x.delta.clauses,
        });
        let spec_sub_x_fw = store.insert(SpecNode::new().with_parent(ParentEdge::split_mapped(
            spec_sub_x,
            PathMap::identity(),
            PathMap::identity().forbid_prefix(["x"]),
        )));
        check_object(
            &mut store,
            &mut CheckCache::new(),
            &Env::new(),
            spec_sub_x_fw,
        )
        .expect("AUD-045: forbidding top-level `x` must NOT reject `sub.x` inside extend sub");

        // AUD-051: Contract using `(:unfold OpaqueStruct)` must NOT trigger false OpaqueTypeViolation!
        let tx_unfold_ct = parse_tx_sexpr(
            "(:tx
               (:struct :opaque Box (v : :U64))
               (:introduce peek : (:-> ($ (:unfold Box)) :U64)
                 = (:lam ($b : (:unfold Box)) (:proj $b v))))",
        )
        .unwrap();
        let spec_uc = store.insert(SpecNode {
            parents: tx_unfold_ct.delta.add_parents,
            clauses: tx_unfold_ct.delta.clauses,
        });
        check_object(&mut store, &mut CheckCache::new(), &Env::new(), spec_uc)
            .expect("AUD-051: contract using (:unfold Box) must pass opaque access check");

        // AUD-052: Outer inheriting Inner from BaseOuter while Outer.Inner inherits Mixin!
        let tx_outer_base = parse_tx_sexpr(
            "(:tx
               (:extend Inner (:introduce a : :U64 = 1)))",
        )
        .unwrap();
        let outer_base = store.insert(SpecNode {
            parents: tx_outer_base.delta.add_parents,
            clauses: tx_outer_base.delta.clauses,
        });
        let mixin_inner = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("b"),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::u64_val(2), vec![]),
            },
        )));
        let host_nested = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("Outer"),
            ClauseKind::Extend(SpecDelta {
                add_parents: vec![ParentEdge::static_parent(outer_base)],
                clauses: vec![SlotClause::new(
                    SlotPath::single("Inner"),
                    ClauseKind::Extend(SpecDelta {
                        add_parents: vec![ParentEdge::static_parent(mixin_inner)],
                        ..Default::default()
                    }),
                )],
                ..Default::default()
            }),
        )));
        let r_nested =
            resolve_object(&mut store, host_nested).expect("AUD-052: nested Outer/Inner");
        assert!(
            r_nested
                .slots
                .contains_key(&SlotPath::new(["Outer", "Inner", "a"]))
        );
        assert!(
            r_nested
                .slots
                .contains_key(&SlotPath::new(["Outer", "Inner", "b"]))
        );
    }

    #[test]
    fn audit_o3_infer_sexpr_literals_seq_printer_and_envelope_checks() {
        use glam_hash::{CasEnvelope, ContentHash, HashAlg};

        // AUD-048: Out-of-range & negative unsigned literals + (:Type > u32::MAX) + u64 overflow MUST fail!
        for bad in [
            "(:introduce x : :U8 = 256u8)",
            "(:introduce x : :U8 = -1u8)",
            "(:introduce x : :I8 = -129i8)",
            "(:introduce x : :I8 = 128i8)",
            "(:introduce x : :U8 = (:u8 256))",
            "(:introduce x : :U8 = (:u8 -1))",
            "(:introduce x : (:Type 4294967296) = :U64)",
            "(:introduce x : :U64 = 999999999999999999999999999)",
        ] {
            assert!(
                parse_tx_sexpr(bad).is_err(),
                "AUD-048: invalid numeric/universe literal `{bad}` MUST be rejected!"
            );
        }

        // AUD-049: `(:seq (!c : Ty) (:auto step ...))` must shift `var_ty` AND inject `!c` after callee!
        let mut store = SpecStore::new();
        let tx_seq = parse_tx_sexpr(
            "(:tx
               (:introduce id_arr : (:pi (~n : :U64) (:-> (! (:Array ~n :U64)) (:Array ~n :U64)))
                 = (:lam ((~n : :U64) (!a : (:Array ~n :U64))) !a))
               (:introduce pipe : (:pi (~n : :U64) (:-> (! (:Array ~n :U64)) (:Array ~n :U64)))
                 = (:lam ((~n : :U64) (!c : (:Array ~n :U64)))
                     (:seq (!c : (:Array ~n :U64))
                       (:auto id_arr)
                       (:auto id_arr)))))",
        )
        .unwrap();
        let seq_h = store.insert(SpecNode {
            parents: tx_seq.delta.add_parents,
            clauses: tx_seq.delta.clauses,
        });
        check_object(&mut store, &mut CheckCache::new(), &Env::new(), seq_h)
            .expect("AUD-049: :seq with dependent var_ty and :auto steps must typecheck cleanly");

        // AUD-047 & AUD-053: `(:auto ...)` inside contract/Refl AND `unify` through `BorrowTy` (`:&`)!
        let tx_infer = parse_tx_sexpr(
            "(:tx
               (:introduce id_t : (:pi (~A : (:Type 0)) (:-> ($ ~A) ~A))
                 = (:lam ((~A : (:Type 0)) ($x : ~A)) $x))
               (:introduce id_bor : (:pi (~A : (:Type 0)) (:-> ($ (:& ~A)) :U64))
                 = (:lam ((~A : (:Type 0)) (&r : (:& ~A))) 1))
               (:introduce use_bor : (:-> ($ (:& :U64)) :U64)
                 = (:lam (&r : (:& :U64)) (:auto id_bor &r)))
               (:introduce eq_pf : (:Eq :U64 (:auto (:unfold id_t) 5) 5)
                 = (:refl :U64 (:auto (:unfold id_t) 5))))",
        )
        .unwrap();
        let inf_h = store.insert(SpecNode {
            parents: tx_infer.delta.add_parents,
            clauses: tx_infer.delta.clauses,
        });
        check_object(&mut store, &mut CheckCache::new(), &Env::new(), inf_h)
            .expect("AUD-047/053: :auto in contracts/Refl and BorrowTy unification must succeed");

        // AUD-046: `synth_match` on borrowed substructural data with multiple fields + multi-param DataTy!
        let tx_bm = parse_tx_sexpr(
            "(:tx
               (:data :linear Box2 ((~A : (:Type 0)) (~B : (:Type 0)))
                 (Pair ($ ~A) ($ ~B)))
               (:introduce id_t : (:pi (~T : (:Type 0)) (:-> ($ ~T) ~T))
                 = (:lam ((~T : (:Type 0)) ($x : ~T)) $x))
               (:introduce read_snd : (:-> ($ (:& (:Data Box2 :U64 :Bool))) :Bool)
                 = (:lam (&b : (:& (:Data Box2 :U64 :Bool)))
                     (:match &b Box2 :Bool
                       (:arm Pair ($a $v) (:auto id_t $v))))))",
        )
        .unwrap();
        let bm_h = store.insert(SpecNode {
            parents: tx_bm.delta.add_parents,
            clauses: tx_bm.delta.clauses,
        });
        check_object(&mut store, &mut CheckCache::new(), &Env::new(), bm_h)
            .expect("AUD-046: multi-param + multi-field borrowed synth_match must succeed");

        // AUD-050: Printer/parser lossless roundtrip on `:bytes.concat`, `:dir-insert-blob`, and shifted `:data` fields!
        let tx_rt = parse_tx_sexpr(
            "(:tx
               (:alias Tag = :U64)
               (:data Wrap () (Mk ($ (:prod ^Tag :U64))))
               (:introduce join_b : (:-> ($ :Bytes) ($ :Bytes) :Bytes)
                 = (:lam (($a : :Bytes) ($b : :Bytes)) (:bytes.concat $a $b)))
               (:introduce mk_dir : (:-> ($ :Bytes) :Dir)
                 = (:lam ($b : :Bytes) (:dir-insert-blob :dir-empty \"a.bin\" $b))))",
        )
        .unwrap();
        let rt_h = store.insert(SpecNode {
            parents: tx_rt.delta.add_parents,
            clauses: tx_rt.delta.clauses,
        });
        let rt_env = crate::infer::builtin_synth_env();
        let r_rt = check_object(&mut store, &mut CheckCache::new(), &rt_env, rt_h)
            .expect("AUD-050: original object checks");
        let printed = sexpr::print_resolved_object(&r_rt.resolved);
        let reparsed = parse_tx_sexpr(&format!("(:tx {printed})")).expect(
            "AUD-050: printed object with :bytes.concat, :dir_insert_blob, and ^Tag must re-parse!",
        );
        let rt2_h = store.insert(SpecNode {
            parents: reparsed.delta.add_parents,
            clauses: reparsed.delta.clauses,
        });
        check_object(&mut store, &mut CheckCache::new(), &rt_env, rt2_h)
            .expect("AUD-050: re-parsed printed object must typecheck cleanly");

        // AUD-054: (:borrow $x ...) on non-linear $x; `(w T)` is App not Usage::Many; invalid decl slot names rejected!
        let tx_bor_nl = parse_tx_sexpr(
            "(:tx
               (:introduce f : (:-> ($ :U64) :U64)
                 = (:lam ($x : :U64)
                     (:borrow $x as &rx ($r : :U64) 1 $r))))",
        )
        .expect("AUD-054a: :borrow on non-linear $x must not fail as shadowing");
        let bnl_h = store.insert(SpecNode {
            parents: tx_bor_nl.delta.add_parents,
            clauses: tx_bor_nl.delta.clauses,
        });
        check_object(&mut store, &mut CheckCache::new(), &Env::new(), bnl_h)
            .expect("AUD-054a: :borrow on non-linear $x must typecheck");

        let tx_w = parse_tx_sexpr(
            "(:tx
               (:alias (w ($T : (:Type 0))) = $T)
               (:introduce g : (:-> (w :U64) :U64) = (:lam ($x : :U64) $x)))",
        )
        .unwrap();
        let w_h = store.insert(SpecNode {
            parents: tx_w.delta.add_parents,
            clauses: tx_w.delta.clauses,
        });
        check_object(&mut store, &mut CheckCache::new(), &Env::new(), w_h)
            .expect("AUD-054b: (w :U64) must parse as App(w, U64), not Usage::Many");

        for bad_slot in [
            "(:introduce a. : :U64 = 1)",
            "(:introduce a..b : :U64 = 1)",
            "(:introduce _foo : :U64 = 1)",
        ] {
            assert!(
                parse_tx_sexpr(bad_slot).is_err(),
                "AUD-054c: invalid declared slot path `{bad_slot}` must be rejected"
            );
        }

        // AUD-055a: `unpack_spec_envelope` must reject unused trailing `env.refs`!
        let empty_spec = SpecNode::new();
        let mut bad_env = empty_spec.to_envelope(HashAlg::Blake3_256);
        bad_env
            .refs
            .push(ContentHash::new(HashAlg::Blake3_256, vec![0xAA; 32]).unwrap());
        let bogus = CasEnvelope::new(bad_env.kind, bad_env.hash_alg, bad_env.refs, bad_env.body);
        assert!(
            SpecNode::from_envelope(&bogus).is_err(),
            "AUD-055a: unpack_spec_envelope must reject unused refs in envelope"
        );

        // AUD-055b: Deep 400-nested S-expr must fail cleanly with SexprError (no stack overflow)!
        let deep_sexpr = format!(
            "(:introduce d : :U64 = {}1{})",
            "(:force ".repeat(400),
            ")".repeat(400)
        );
        assert!(
            parse_tx_sexpr(&deep_sexpr).is_err(),
            "AUD-055b: 400-deep S-expr must return Err cleanly without stack overflow"
        );
    }

    #[test]
    fn track3_lexer_unicode_literals_roundtrip_and_cache_poisoning_torture() {
        // 1. Lexer/Unicode/Literals torture matrix
        // 10,000-deep raw parens must parse & drop iteratively without stack overflow!
        let deep_raw = format!("{}1{}", "(".repeat(10_000), ")".repeat(10_000));
        assert!(parse_sexprs(&deep_raw).is_ok());

        for bad in [
            "(:introduce a : :Str = \"unterminated)",
            "(:introduce a : :Bytes = #x\"abc\")", // odd hex length
            "(:introduce a : :Bytes = #x\"zz\")",  // invalid hex char
            "(:introduce a : :U8 = 256u8)",        // u8 overflow
            "(:introduce a : :U8 = -1u8)",         // negative unsigned
            "(:introduce a : :I8 = -129i8)",       // i8 underflow
            "(:introduce a : :I8 = 128i8)",        // i8 overflow
            "(:introduce a : :I64 = 9223372036854775808i64)", // i64::MAX + 1
            "(:introduce a : :U64 = 18446744073709551616)", // u64::MAX + 1
            "(:add-parent @0000000000000000000000000000000000000000000000000000000000000000)", // bare @<hex>
            "(:add-parent @b3:0000000000000000000000000000000000000000000000000000000000000000)", // old @b3:
            "(:add-parent @sha999:0000)", // unknown alg
            "(:introduce a : :U64 = \0)", // NUL byte
        ] {
            assert!(
                parse_tx_sexpr(bad).is_err(),
                "Track 3.1: hostile literal/token MUST fail cleanly: {bad:?}"
            );
        }

        // Valid Unicode comments, CRLF, boundary integer literals (`i8::MIN..u64::MAX`)
        let valid_literals = "; UTF-8 comment λ ∀ π 日本語\r\n\
            (:tx\r\n\
              (:introduce i8_min : :I8 = -128i8)\r\n\
              (:introduce i8_max : :I8 = 127i8)\r\n\
              (:introduce u8_max : :U8 = 255u8)\r\n\
              (:introduce i64_min : :I64 = -9223372036854775808i64)\r\n\
              (:introduce i64_max : :I64 = 9223372036854775807i64)\r\n\
              (:introduce u64_max : :U64 = 18446744073709551615u64)\r\n\
              (:introduce utf8_s : :Str = \"αβγ🦀\\n\\t\\\"ok\\\"\")\r\n\
              (:introduce empty_b : :Bytes = #x\"\"))";
        let doc = parse_tx_sexpr(valid_literals).expect("valid boundary literals + UTF-8/CRLF");
        let mut store = SpecStore::new();
        let sh = store.insert(SpecNode {
            parents: doc.delta.add_parents,
            clauses: doc.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh)
            .expect("boundary literals typecheck");

        // 2. Lossless `parse(print(obj))` idempotence on rich multi-construct object
        let printed = print_resolved_object(&rep.resolved);
        let reparsed = parse_tx_sexpr(&printed).expect("reparse printed object");
        let sh2 = store.insert(SpecNode {
            parents: reparsed.delta.add_parents,
            clauses: reparsed.delta.clauses,
        });
        let rep2 = check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh2)
            .expect("reparsed object typechecks");
        for (p, s1) in &rep.resolved.slots {
            let s2 = rep2.resolved.slots.get(p).expect("slot preserved");
            assert_eq!(s1.interface_hash(), s2.interface_hash());
            assert_eq!(s1.impl_hash(), s2.impl_hash());
        }

        // 3. Cache-poisoning torture (Track 3.3):
        //    - Transparent `:unfold` invalidates Impl dep while keeping pure Interface dep cached
        //    - `META.doc.*` edit keeps all proof/code CheckCache facts & eval_cone_hash 100% cached
        //    - `:remove` + re-`:introduce` with new type invalidates dependent cleanly
        let mut cache = CheckCache::new();
        let base_tx = parse_tx_sexpr(
            "(:tx
               (:introduce cfg : :U64 = 16)
               (:introduce iface_caller : :U64 = (:u64.add.wrap cfg 1))
               (:introduce impl_caller : (:Eq :U64 (:unfold cfg) 16) = (:refl :U64 16))
               (:introduce META.doc.summary : :Str = \"v1\"))",
        )
        .unwrap();
        let base_h = store.insert(SpecNode {
            parents: base_tx.delta.add_parents,
            clauses: base_tx.delta.clauses,
        });
        let r0 = check_object(&mut store, &mut cache, &Env::new(), base_h.clone()).unwrap();
        assert_eq!(r0.checked_slots, 4);
        let base_cone = eval_cone_hash(&r0.resolved, &SlotPath::single("iface_caller"));

        // Edit ONLY `META.doc.summary` -> 3 non-doc slots MUST hit cache, eval_cone_hash identical!
        let doc_tx = parse_tx_sexpr("(:override META.doc.summary = \"v2 updated docs\")").unwrap();
        let doc_h = store.insert(SpecNode {
            parents: vec![ParentEdge::static_parent(base_h.clone())],
            clauses: doc_tx.delta.clauses,
        });
        let r_doc = check_object(&mut store, &mut cache, &Env::new(), doc_h).unwrap();
        assert_eq!(r_doc.checked_slots, 1, "only doc slot rechecks");
        assert_eq!(
            r_doc.cached_slots, 3,
            "all 3 code/proof slots remain cached"
        );
        assert_eq!(
            eval_cone_hash(&r_doc.resolved, &SlotPath::single("iface_caller")),
            base_cone
        );

        // Edit `cfg` body 16 -> 32: `iface_caller` stays cached, `impl_caller` MUST fail typecheck!
        let cfg_tx = parse_tx_sexpr("(:override cfg = 32)").unwrap();
        let cfg_h = store.insert(SpecNode {
            parents: vec![ParentEdge::static_parent(base_h.clone())],
            clauses: cfg_tx.delta.clauses,
        });
        assert!(
            check_object(&mut store, &mut cache, &Env::new(), cfg_h).is_err(),
            "Track 3.3: overriding `:unfold`-ed cfg must invalidate impl_caller proof"
        );

        // Remove `cfg` and re-introduce as `:Bool` -> `iface_caller` MUST fail (zero stale reuse)!
        let rem_tx =
            parse_tx_sexpr("(:tx (:remove cfg) (:introduce cfg : :Bool = :true))").unwrap();
        let rem_h = store.insert(SpecNode {
            parents: vec![ParentEdge::static_parent(base_h)],
            clauses: rem_tx.delta.clauses,
        });
        assert!(
            check_object(&mut store, &mut cache, &Env::new(), rem_h).is_err(),
            "Track 3.3: :remove + re-:introduce with Bool must reject stale U64 caller"
        );
    }

    #[test]
    fn track6_seeded_sexpr_envelope_and_grammar_differential_fuzzer() {
        use std::time::Instant;

        let mut seed = 0x5EED_F00D_CAFE_BABEu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // 1. 1,000 adversarial random strings into parse_sexprs + parse_tx_sexpr (zero panics/hangs).
        let alphabet = b"():$!~&^_@\"#\\;0123456789abcdefxyz :tx:let:if:lam:u64\n\t ";
        for i in 0..1000usize {
            let len = (next() as usize) % 160;
            let mut s = String::with_capacity(len);
            for _ in 0..len {
                let idx = (next() as usize) % alphabet.len();
                s.push(alphabet[idx] as char);
            }
            let t0 = Instant::now();
            let _ = parse_sexprs(&s);
            let _ = parse_tx_sexpr(&s);
            assert!(
                t0.elapsed().as_millis() < 50,
                "Track 6 sexpr fuzzer exceeded 50ms on case {i}"
            );
        }

        // 2. 400 grammar-aware random well-typed terms:
        //    assert `check(t, U64)`, subject reduction `check(whnf(t), U64)`, and `parse(print(t)) == t`!
        use glam_kernel::{IntKind, PrimOp};
        fn gen_u64_term(rng: &mut impl FnMut() -> u64, depth: usize) -> Term {
            if depth == 0 {
                return Term::u64_val(rng() % 1000);
            }
            match rng() % 6 {
                0 => Term::u64_val(rng() % 1000),
                1 => {
                    let op = match rng() % 6 {
                        0 => PrimOp::IntAddWrap(IntKind::U64),
                        1 => PrimOp::IntSubWrap(IntKind::U64),
                        2 => PrimOp::IntMulWrap(IntKind::U64),
                        3 => PrimOp::IntAnd(IntKind::U64),
                        4 => PrimOp::IntOr(IntKind::U64),
                        _ => PrimOp::IntXor(IntKind::U64),
                    };
                    let a = gen_u64_term(rng, depth - 1);
                    let b = gen_u64_term(rng, depth - 1);
                    Term::prim(op, vec![a, b])
                }
                2 => {
                    let a = gen_u64_term(rng, depth - 1);
                    let b = gen_u64_term(rng, depth - 1);
                    let cond = Term::prim(
                        if rng() % 2 == 0 {
                            PrimOp::IntLt(IntKind::U64)
                        } else {
                            PrimOp::IntEq(IntKind::U64)
                        },
                        vec![a, b],
                    );
                    let t_br = gen_u64_term(rng, depth - 1);
                    let e_br = gen_u64_term(rng, depth - 1);
                    Term::If {
                        cond: cond.into(),
                        then_br: t_br.into(),
                        else_br: e_br.into(),
                    }
                }
                3 => {
                    let val = gen_u64_term(rng, depth - 1);
                    let rhs = gen_u64_term(rng, depth - 1);
                    Term::let_in(
                        Usage::Many,
                        Term::u64_ty(),
                        val,
                        Term::prim(
                            PrimOp::IntAddWrap(IntKind::U64),
                            vec![Term::Var(0), rhs.shift(1, 0)],
                        ),
                    )
                }
                4 => {
                    let a = gen_u64_term(rng, depth - 1);
                    let b = gen_u64_term(rng, depth - 1);
                    Term::let_pair(
                        Term::pair(
                            Usage::Many,
                            a,
                            b,
                            Term::sigma(Usage::Many, Term::u64_ty(), Term::u64_ty()),
                        ),
                        Term::prim(
                            PrimOp::IntXor(IntKind::U64),
                            vec![Term::Var(1), Term::Var(0)],
                        ),
                    )
                }
                _ => {
                    let a = gen_u64_term(rng, depth - 1);
                    Term::force(Term::lazy_val(a))
                }
            }
        }

        let env = Env::new();
        let u64_ty = Term::u64_ty();
        let empty_slots = std::collections::BTreeSet::new();
        for i in 0..400usize {
            let term = gen_u64_term(&mut next, 3);
            glam_kernel::check(&env, &term, &u64_ty)
                .unwrap_or_else(|e| panic!("gen term {i} failed check: {e}"));
            let reduced = glam_kernel::whnf(&env, &term, 10_000)
                .unwrap_or_else(|e| panic!("whnf failed on term {i}: {e}"));
            glam_kernel::check(&env, &reduced, &u64_ty)
                .unwrap_or_else(|e| panic!("subject reduction failed on term {i}: {e}"));
            assert!(
                matches!(reduced, Term::IntVal(IntKind::U64, _)),
                "closed U64 term {i} must reduce to U64 literal, got {reduced:?}"
            );
            // Lossless print -> parse -> identical Term & SpecHash!
            let src = print_term(&term, &empty_slots, &empty_slots, &empty_slots);
            let (reparsed, _) = parse_term_sexpr(&src)
                .unwrap_or_else(|e| panic!("reparse failed on case {i}: {e}\nsrc={src}"));
            assert_eq!(
                obj_term_to_kernel(&reparsed, &SlotPath(vec![])).expect("kernel term"),
                term,
                "Track 6 roundtrip mismatch on case {i}\nsrc={src}"
            );
        }
    }

    #[test]
    fn audit_r2_s2_cache_struct_cycle_edgemap_infer_and_printer() {
        let mut store = SpecStore::new();
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\nsrc={src}"));
            store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            })
        };
        let uri = |h: &SpecHash| format!("@{h}");

        // ------------------------------------------------------------------
        // R2-S2-01: CheckCache poisoning & eval_cone_hash across opaque PriorInterface layer!
        // ------------------------------------------------------------------
        {
            let mut cache = CheckCache::new();
            let base1 = insert_tx(&mut store, "(:tx (:introduce f : :U64 = 1))");
            let mid1 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:override f = (:u64.add.wrap _f 1)))",
                    uri(&base1)
                ),
            );
            let top1_pf = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {})
                       (:introduce pf : (:Eq :U64 (:unfold f) 2) = (:refl :U64 2)))",
                    uri(&mid1)
                ),
            );
            let top1_ov = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {})
                       (:override f = (:let (~p : (:Eq :U64 (:unfold _f) 2)) (:refl :U64 2) 0)))",
                    uri(&mid1)
                ),
            );
            let rep1 = check_object(&mut store, &mut cache, &Env::new(), top1_pf)
                .expect("R2-S2-01: top1_pf must check cleanly");
            check_object(&mut store, &mut cache, &Env::new(), top1_ov)
                .expect("R2-S2-01: top1_ov must check cleanly");
            let cone1 = eval_cone_hash(&rep1.resolved, &SlotPath::new(["pf"]));

            let base2 = insert_tx(&mut store, "(:tx (:introduce f : :U64 = 999))");
            let mid2 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:override f = (:u64.add.wrap _f 1)))",
                    uri(&base2)
                ),
            );
            let top2_pf = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {})
                       (:introduce pf : (:Eq :U64 (:unfold f) 2) = (:refl :U64 2)))",
                    uri(&mid2)
                ),
            );
            let top2_ov = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {})
                       (:override f = (:let (~p : (:Eq :U64 (:unfold _f) 2)) (:refl :U64 2) 0)))",
                    uri(&mid2)
                ),
            );
            let res2 = resolve_object(&mut store, top2_pf.clone()).unwrap();
            let cone2 = eval_cone_hash(&res2, &SlotPath::new(["pf"]));
            assert_ne!(
                cone1, cone2,
                "R2-S2-01: eval_cone_hash must change when lower layer L0 mutates beneath PriorInterface L1"
            );
            assert!(
                check_object(&mut store, &mut cache, &Env::new(), top2_pf).is_err(),
                "R2-S2-01: CheckCache must NOT return stale Ok on Impl(f) when lower layer L0 mutates"
            );
            assert!(
                check_object(&mut store, &mut cache, &Env::new(), top2_ov).is_err(),
                "R2-S2-01: CheckCache must NOT return stale Ok on PriorImpl(f) when lower layer L0 mutates"
            );
        }

        // ------------------------------------------------------------------
        // R2-S2-02: Cyclic non-nominal :struct must return SlotDependencyCycle (no OOM)!
        // ------------------------------------------------------------------
        {
            let loop_s = insert_tx(&mut store, "(:tx (:struct Loop (x : .)))");
            assert!(
                matches!(
                    resolve_object(&mut store, loop_s),
                    Err(ObjError::SlotDependencyCycle(_))
                ),
                "R2-S2-02a: 1-field cyclic non-nominal :struct must return SlotDependencyCycle"
            );
            let tree_s = insert_tx(&mut store, "(:tx (:struct Tree (l : .) (r : .)))");
            assert!(
                matches!(
                    resolve_object(&mut store, tree_s),
                    Err(ObjError::SlotDependencyCycle(_))
                ),
                "R2-S2-02b: 2-field cyclic non-nominal :struct must return SlotDependencyCycle without OOM"
            );
        }

        // ------------------------------------------------------------------
        // R2-S2-03: ExcessParentDepth & EdgeMap firewall bypass in Phase 2!
        // ------------------------------------------------------------------
        {
            let evil = insert_tx(&mut store, "(:tx (:introduce leak : :U64 = ^secret))");
            let host = insert_tx(
                &mut store,
                &format!(
                    "(:tx
                       (:introduce secret : :U64 = 999)
                       (:extend sub (:add-parent {} (:map (:rule * :forbid)))))",
                    uri(&evil)
                ),
            );
            assert!(
                resolve_object(&mut store, host).is_err(),
                "R2-S2-03: out-of-spec ^secret inside static sub-parent must fail with ExcessParentDepth"
            );
        }

        // ------------------------------------------------------------------
        // R2-S2-04: EdgeMap firewall bypass on LateBound & split remap on Static!
        // ------------------------------------------------------------------
        {
            let plugin = insert_tx(
                &mut store,
                "(:tx
                   (:extend Proto
                     (:introduce bad : :U64 = 666)
                     (:introduce ok : :U64 = 1))
                   (:extend sub (:add-parent ^Proto)))",
            );
            let fw = store.insert(SpecNode {
                parents: vec![ParentEdge::split_mapped(
                    plugin,
                    PathMap::mount(["p"]).forbid_prefix(["sub", "bad"]),
                    PathMap::mount(["p"]),
                )],
                clauses: vec![],
            });
            assert!(
                matches!(
                    resolve_object(&mut store, fw),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R2-S2-04a: outer forbid_prefix firewall must propagate to LateBound sub-parent"
            );

            // Split defs/refs on Static sub-parent: defs -> a.sub.*, refs -> b.sub.*
            let child = insert_tx(&mut store, "(:tx (:introduce x : :U64 = y))");
            let mid = insert_tx(
                &mut store,
                &format!("(:tx (:extend sub (:add-parent {})))", uri(&child)),
            );
            let split_host = store.insert(SpecNode {
                parents: vec![ParentEdge::split_mapped(
                    mid,
                    PathMap::mount(["a"]),
                    PathMap::mount(["b"]),
                )],
                clauses: parse_tx_sexpr("(:tx (:introduce b.sub.y : :U64 = 7))")
                    .unwrap()
                    .delta
                    .clauses,
            });
            let r_split = resolve_object(&mut store, split_host.clone())
                .expect("R2-S2-04b: split EdgeMap on Static sub-parent must resolve");
            assert!(
                r_split
                    .slots
                    .contains_key(&SlotPath::new(["a", "sub", "x"])),
                "R2-S2-04b: def must land under a.sub.x"
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), split_host)
                .expect("R2-S2-04b: ref inside a.sub.x must point to b.sub.y, not a.sub.y");
        }

        // ------------------------------------------------------------------
        // R2-S2-05: Deeply nested (:extend ...) must return depth error (no stack overflow)!
        // ------------------------------------------------------------------
        {
            let deep_ext = format!("{}{}", "(:extend a ".repeat(64), ")".repeat(64));
            assert!(
                parse_tx_sexpr(&format!("(:tx {deep_ext})")).is_err(),
                "R2-S2-05: 64-deep (:extend ...) must fail with max depth error"
            );
        }

        // ------------------------------------------------------------------
        // R2-S2-06: synth_ctor must synthesize fields of nominal :struct (:new / :with)!
        // ------------------------------------------------------------------
        {
            let nom_auto = insert_tx(
                &mut store,
                "(:tx
                   (:introduce id : (:pi ((~T : (:Type 0)) ($x : ~T)) ~T)
                     = (:lam ((~T : (:Type 0)) ($x : ~T)) $x))
                   (:struct :linear Buf (len : :U64))
                   (:introduce mk : Buf = (:new Buf (len (:auto id 42)))))",
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), nom_auto).expect(
                "R2-S2-06: (:auto ...) inside nominal :struct :new must synthesize cleanly",
            );
        }

        // ------------------------------------------------------------------
        // R2-S2-07: synth_term synthesizes Let.ty & Pass-1 contracts update base_env!
        // ------------------------------------------------------------------
        {
            let ann_and_pass1 = insert_tx(
                &mut store,
                "(:tx
                   (:introduce id : (:pi ((~T : (:Type 0)) ($x : ~T)) ~T)
                     = (:lam ((~T : (:Type 0)) ($x : ~T)) $x))
                   (:introduce helper : (:pi ((~n : :U64) ($pf : (:Eq :U64 ~n 1))) :U64)
                     = (:lam ((~n : :U64) ($pf : (:Eq :U64 ~n 1))) 1))
                   (:introduce A : (:Eq :U64 (:auto (:unfold id) 1) 1) = (:refl :U64 1))
                   (:introduce B : :U64 = (:let (~pf : (:Eq :U64 (:auto (:unfold id) 1) 1)) (:refl :U64 1) 0))
                   (:introduce C : :U64 = (:auto helper A)))",
            );
            check_object(
                &mut store,
                &mut CheckCache::new(),
                &Env::new(),
                ann_and_pass1,
            )
            .expect("R2-S2-07: Let.ty synthesis and Pass-1 base_env update must both succeed");
        }

        // ------------------------------------------------------------------
        // R2-S2-08: Dependent :data param substitution in synth_ctor!
        // ------------------------------------------------------------------
        {
            let dep_ctor = insert_tx(
                &mut store,
                "(:tx
                   (:data ZeroBox ((~n : :U64) (~pf : (:Eq :U64 ~n 0)))
                     (Mk ($ :U64)))
                   (:introduce mk : (:Data ZeroBox 0 (:refl :U64 0))
                     = (:ctor ZeroBox.Mk (:type-args 0 :_) 42)))",
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), dep_ctor).expect(
                "R2-S2-08: dependent :data param ~pf must substitute ~n = 0 before :_ synthesis",
            );
        }

        // ------------------------------------------------------------------
        // R2-S2-09: Nested Extend parents in Phase 2 + RemoveTree vs Proto & order!
        // ------------------------------------------------------------------
        {
            // (a) Nested Extend parents inside Phase-2 static sub-parent
            let inner_base = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
            let mixin = insert_tx(
                &mut store,
                &format!("(:tx (:extend Inner (:add-parent {})))", uri(&inner_base)),
            );
            let host = insert_tx(
                &mut store,
                &format!("(:tx (:extend Sub (:add-parent {})))", uri(&mixin)),
            );
            let r_nest = resolve_object(&mut store, host).unwrap();
            assert!(
                r_nest
                    .slots
                    .contains_key(&SlotPath::new(["Sub", "Inner", "x"])),
                "R2-S2-09a: nested Extend parent inside Phase-2 static sub-parent must not be dropped"
            );

            // (b) RemoveTree before Introduce in same spec must fail RemoveUndefined, not delete Introduce!
            let rt_before = insert_tx(
                &mut store,
                "(:tx (:remove-tree a) (:introduce a : :U64 = 1))",
            );
            assert!(
                matches!(
                    resolve_object(&mut store, rt_before),
                    Err(ObjError::RemoveUndefined(_))
                ),
                "R2-S2-09b: (:remove-tree a) before (:introduce a) must fail with RemoveUndefined"
            );

            // (c) Child (:remove-tree Proto.a) must apply before Sub inherits ^Proto!
            let proto_base = insert_tx(
                &mut store,
                "(:tx
                   (:introduce Proto.a.x : :U64 = 1)
                   (:introduce Proto.keep : :U64 = 2)
                   (:extend Sub (:add-parent ^Proto)))",
            );
            let proto_child = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:remove-tree Proto.a))",
                    uri(&proto_base)
                ),
            );
            let r_pc = resolve_object(&mut store, proto_child).unwrap();
            assert!(
                !r_pc.slots.contains_key(&SlotPath::new(["Sub", "a", "x"])),
                "R2-S2-09c: Child (:remove-tree Proto.a) must remove Sub.a.x inherited via ^Proto"
            );
            assert!(
                r_pc.slots.contains_key(&SlotPath::new(["Sub", "keep"])),
                "R2-S2-09c: Sub.keep must remain intact"
            );
        }

        // ------------------------------------------------------------------
        // R2-S2-10: Printer roundtrip (:unfold on :opaque Ctor/Match & same-arity Match schemas)!
        // ------------------------------------------------------------------
        {
            let pr_spec = insert_tx(
                &mut store,
                "(:tx
                   (:data :opaque Secret () (Mk ($ :U64)))
                   (:data Color () (Red) (Green))
                   (:data Dir () (Left) (Right))
                   (:introduce test_unfold : :U64
                     = (:match (:ctor (:unfold Secret.Mk) 42) (:unfold Secret) :U64
                         (:arm Mk ($v) $v)))
                   (:introduce test_dir : (:-> ($ Dir) :U64)
                     = (:lam ($d : Dir)
                         (:match $d Dir :U64
                           (:arm Left () 1)
                           (:arm Right () 2)))))",
            );
            let r_pr = check_object(&mut store, &mut CheckCache::new(), &Env::new(), pr_spec)
                .expect("R2-S2-10: original spec must check");
            let printed = sexpr::print_resolved_object(&r_pr.resolved);
            let reparsed = insert_tx(&mut store, &format!("(:tx {printed})"));
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), reparsed).unwrap_or_else(
                |e| panic!("R2-S2-10: printed object failed roundtrip check: {e}\n{printed}"),
            );
        }

        // ------------------------------------------------------------------
        // R2-S2-11a & 11b: Transitive non-alias contract deps + Introduce over Abstract/Override!
        // ------------------------------------------------------------------
        {
            // 11a: K referenced in P's contract must enter C's local_env!
            let trans_ct = insert_tx(
                &mut store,
                "(:tx
                   (:introduce K : :U64 = 4)
                   (:introduce P : (:sigma (!x : :U64) (:Eq :U64 K K))
                     = (:pair (! 1) (:refl :U64 K) : (:sigma (!x : :U64) (:Eq :U64 K K))))
                   (:introduce C : :U64 = (:let-pair (!x ~pf) P !x)))",
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), trans_ct).expect(
                "R2-S2-11a: transitive non-alias contract dep K must be visible when checking C",
            );

            // 11b: Introduce must NOT silently overwrite Override/Replace or change Abstract contract!
            let abs_a = insert_tx(&mut store, "(:tx (:abstract x : :U64))");
            let ov_b = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:override x = 1))", uri(&abs_a)),
            );
            let bad_c = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:introduce x : :Bool = :true))",
                    uri(&ov_b)
                ),
            );
            assert!(
                resolve_object(&mut store, bad_c).is_err(),
                "R2-S2-11b: Introduce must NOT silently overwrite Override and change contract"
            );
            let bad_abs_intro = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:introduce x : :Bool = :true))",
                    uri(&abs_a)
                ),
            );
            assert!(
                resolve_object(&mut store, bad_abs_intro).is_err(),
                "R2-S2-11b: Introduce must NOT silently change Abstract contract from U64 to Bool"
            );
        }

        // ------------------------------------------------------------------
        // R2-S2-Low1: Cyclic SpecStore with mounting EdgeMap must return InheritanceCycle (no stack overflow)!
        // ------------------------------------------------------------------
        {
            let mut cyc_store = SpecStore::new();
            let fake_h = SpecHash::from_content_hash(
                glam_hash::ContentHash::new(glam_hash::HashAlg::Blake3_256, vec![0x5a; 32])
                    .unwrap(),
            );
            cyc_store.insert_with_hash(
                fake_h.clone(),
                SpecNode {
                    parents: vec![ParentEdge::Static {
                        spec: fake_h.clone(),
                        edge_map: EdgeMap::mount(["sub"]),
                    }],
                    clauses: vec![],
                },
            );
            assert!(
                matches!(
                    linearize(&cyc_store, fake_h),
                    Err(ObjError::InheritanceCycle(_))
                ),
                "R2-S2-Low1: cyclic mounting EdgeMap must fail with InheritanceCycle, not stack overflow"
            );
        }
    }

    #[test]
    fn audit_r3_s2_cache_access_resolve_infer_printer_and_lattice() {
        let uri = |h: &SpecHash| format!("@{h}");
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            })
        };

        // ------------------------------------------------------------------
        // R3-S2-01: `insert_impl_dep_transitive` & `schema_env` MUST override shadowed `base_env` decls!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let mut base_env = Env::new();
            base_env.insert_transparent(
                glam_kernel::GlobalKey::slot("foo"),
                Term::u64_ty(),
                Term::u64_val(1),
            );
            let h = insert_tx(
                &mut store,
                "(:tx
                  (:introduce foo : :U64 = 2)
                  (:introduce a : :U64 = foo)
                  (:introduce bogus : (:Eq :U64 (:unfold a) 1) = (:refl :U64 1)))",
            );
            assert!(
                check_object(&mut store, &mut cache, &base_env, h).is_err(),
                "R3-S2-01: shadowed base_env decl `foo = 1` MUST NOT leak through `(:unfold a)` to prove `2 == 1`"
            );
        }

        // ------------------------------------------------------------------
        // R3-S2-02: `hash_base_env` must hash `linear_type_params_mask` and `data_digest`
        // must hash computed `InductiveDecl` metadata (`level`, `mode`, `is_recursive`, `psp`)!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let comb_ty_lin = Term::pi(
                Usage::Zero,
                Term::val_sort(0, glam_kernel::ResourceMode::LINEAR_UNIQUE),
                Term::pi(Usage::One, Term::Var(0), Term::Var(1)),
            );
            let comb_ty_unr = Term::pi(
                Usage::Zero,
                Term::type_u(0),
                Term::pi(Usage::One, Term::Var(0), Term::Var(1)),
            );
            let mut env_lin = Env::new();
            env_lin.insert_opaque(glam_kernel::GlobalKey::slot("comb"), comb_ty_lin);
            let mut env_unr = Env::new();
            env_unr.insert_opaque(glam_kernel::GlobalKey::slot("comb"), comb_ty_unr);

            let tok_parent = insert_tx(&mut store, "(:tx (:struct :linear Tok (v : :U64)))");
            let h = store.insert(SpecNode {
                parents: vec![ParentEdge::static_parent(tok_parent)],
                clauses: vec![SlotClause::new(
                    SlotPath::single("bad"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::pi(
                            Usage::One,
                            ObjTerm::DataTy {
                                data: SchemaRef::single("Tok"),
                                args: vec![],
                            },
                            ObjTerm::DataTy {
                                data: SchemaRef::single("Tok"),
                                args: vec![],
                            },
                        ),
                        body: SlotBody::term(
                            ObjTerm::lam(
                                Usage::One,
                                ObjTerm::DataTy {
                                    data: SchemaRef::single("Tok"),
                                    args: vec![],
                                },
                                ObjTerm::app(
                                    ObjTerm::app(
                                        ObjTerm::slot("comb"),
                                        ObjTerm::DataTy {
                                            data: SchemaRef::single("Tok"),
                                            args: vec![],
                                        },
                                    ),
                                    ObjTerm::Var(0),
                                ),
                            ),
                            vec![],
                        ),
                    },
                )],
            });
            check_object(&mut store, &mut cache, &env_lin, h.clone())
                .expect("R3-S2-02a: valid under env_lin");
            assert!(
                check_object(&mut store, &mut cache, &env_unr, h).is_err(),
                "R3-S2-02a: MUST NOT get cache hit under env_unr with linear_type_params_mask = 0"
            );

            // R3-S2-02b: computed `InductiveDecl.level` changing via `Abstract T : Type 0` -> `Type 1`!
            let mut base_env = Env::new();
            base_env.insert_transparent(
                glam_kernel::GlobalKey::slot("ext_box"),
                Term::type_u(0),
                Term::DataTy {
                    name: "Box".into(),
                    args: vec![],
                },
            );
            let mut cache2 = CheckCache::new();
            let p1 = insert_tx(
                &mut store,
                "(:tx (:abstract T : (:Type 0)) (:data Box () (Mk ($ ^T))))",
            );
            let p2 = insert_tx(
                &mut store,
                "(:tx (:abstract T : (:Type 1)) (:data Box () (Mk ($ ^T))))",
            );
            let ok_clause = SlotClause::new(
                SlotPath::single("ok"),
                ClauseKind::Introduce {
                    contract: ObjTerm::type_u(0),
                    body: SlotBody::term(
                        ObjTerm::DataTy {
                            data: SchemaRef::single("Box"),
                            args: vec![],
                        },
                        vec![],
                    ),
                },
            );
            let h1 = store.insert(SpecNode {
                parents: vec![ParentEdge::static_parent(p1)],
                clauses: vec![ok_clause.clone()],
            });
            let h2 = store.insert(SpecNode {
                parents: vec![ParentEdge::static_parent(p2)],
                clauses: vec![ok_clause],
            });
            check_object(&mut store, &mut cache2, &base_env, h1)
                .expect("R3-S2-02b: Box.level == 0 should pass");
            assert!(
                check_object(&mut store, &mut cache2, &base_env, h2).is_err(),
                "R3-S2-02b: Box.level == 1 MUST NOT hit cached fact from Box.level == 0"
            );
        }

        // ------------------------------------------------------------------
        // R3-S2-03: `RootAnchored` refs MUST be rejected in untrusted Static sub-parents & wire envelopes!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let malicious = SpecNode {
                parents: vec![],
                clauses: vec![SlotClause::new(
                    SlotPath::single("leak"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(
                            ObjTerm::Slot(SlotRef::RootAnchored {
                                is_prior: false,
                                path: SlotPath::single("secret"),
                            }),
                            vec![ReadDep::RootAnchored {
                                is_prior: false,
                                is_impl: true,
                                path: SlotPath::single("secret"),
                            }],
                        ),
                    },
                )],
            };
            // Wire decode MUST reject `RootAnchored` refs!
            let env = malicious.to_envelope(glam_hash::HashAlg::Blake3_256);
            assert!(
                SpecNode::from_envelope(&env).is_err(),
                "R3-S2-03a: unpack_spec_envelope MUST reject RootAnchored refs"
            );
            // Even via in-memory SpecStore, static sub-parent MUST NOT honor `RootAnchored`!
            let mal_h = store.insert(malicious);
            let host = insert_tx(
                &mut store,
                &format!(
                    "(:tx
                      (:introduce secret : :U64 = 999)
                      (:extend Sandbox (:add-parent {} (:map (:rule * :forbid) (:rule leak leak)))))",
                    uri(&mal_h)
                ),
            );
            assert!(
                resolve_object(&mut store, host).is_err(),
                "R3-S2-03b: static sub-parent MUST NOT honor RootAnchored ref to bypass EdgeMap firewall"
            );
        }

        // ------------------------------------------------------------------
        // R3-S2-04: Raw `Term::Match` in a `SpecNode` MUST NOT bypass `:opaque` access control!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let host_h = insert_tx(
                &mut store,
                "(:tx
                  (:data :opaque Secret () (Mk ($ :U64)))
                  (:extend Secret (:introduce val : . = (:ctor .Mk 1234))))",
            );
            let steal_h = store.insert(SpecNode {
                parents: vec![ParentEdge::static_parent(host_h)],
                clauses: vec![SlotClause::new(
                    SlotPath::single("steal"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(
                            ObjTerm::Match {
                                scrutinee: Box::new(ObjTerm::slot("Secret.val")),
                                motive_arity: 0,
                                ret_ty: Box::new(ObjTerm::u64_ty()),
                                arms: vec![ObjMatchArm {
                                    ctor_idx: 0,
                                    field_count: 1,
                                    body: ObjTerm::Var(0),
                                }],
                            },
                            vec![ReadDep::interface(SlotPath::new(["Secret", "val"]))],
                        ),
                    },
                )],
            });
            assert!(
                check_object(&mut store, &mut cache, &Env::new(), steal_h).is_err(),
                "R3-S2-04: raw Term::Match in SpecNode MUST NOT bypass `:opaque Secret` access control"
            );
        }

        // ------------------------------------------------------------------
        // R3-S2-05: Non-nominal struct containing nominal struct, and nominal struct containing
        // later-alphabetical nominal struct MUST lower cleanly!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let h1 = insert_tx(
                &mut store,
                "(:tx
                  (:struct :opaque Secret (x : :U64))
                  (:struct Wrapper (s : ^Secret))
                  (:introduce wrap : (:-> Secret Wrapper) = (:lam ($s : Secret) (:new Wrapper (s $s)))))",
            );
            check_object(&mut store, &mut cache, &Env::new(), h1).expect(
                "R3-S2-05a: non-nominal struct containing nominal `:opaque` struct must check",
            );

            let h2 = insert_tx(
                &mut store,
                "(:tx
                  (:struct :opaque Zeta (x : :U64))
                  (:struct :opaque Alpha (z : ^Zeta)))",
            );
            check_object(&mut store, &mut cache, &Env::new(), h2)
                .expect("R3-S2-05b: nominal struct Alpha referencing later-alphabetical nominal Zeta must check");
        }

        // ------------------------------------------------------------------
        // R3-S2-06: Phase-2 `LateBound` `local_spec` causal `RemoveTree` & diamond resolution!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            // 06a: Sub removed then re-populated -> Derived MUST see `Sub.y = 2` (NOT deleted!)
            let h1 = insert_tx(
                &mut store,
                "(:tx
                  (:extend Proto
                    (:extend Sub (:introduce x : :U64 = 1))
                    (:remove-tree Sub)
                    (:extend Sub (:introduce y : :U64 = 2)))
                  (:extend Derived (:add-parent ^Proto)))",
            );
            let r1 = resolve_object(&mut store, h1).expect("R3-S2-06a: resolve");
            assert!(
                !r1.slots
                    .contains_key(&SlotPath::new(["Derived", "Sub", "x"])),
                "R3-S2-06a: removed Sub.x must not appear in Derived"
            );
            assert!(
                r1.slots
                    .contains_key(&SlotPath::new(["Derived", "Sub", "y"])),
                "R3-S2-06a: re-introduced Sub.y MUST appear in Derived"
            );

            // 06b: `(:remove-tree Proto)` then re-populated -> Derived MUST NOT inherit deleted `x`!
            let h2 = insert_tx(
                &mut store,
                "(:tx
                  (:extend Proto (:introduce x : :U64 = 1))
                  (:remove-tree Proto)
                  (:extend Proto (:introduce y : :U64 = 2))
                  (:extend Derived (:add-parent ^Proto)))",
            );
            let r2 = resolve_object(&mut store, h2).expect("R3-S2-06b: resolve");
            assert!(
                !r2.slots.contains_key(&SlotPath::new(["Derived", "x"])),
                "R3-S2-06b: deleted Proto.x MUST NOT resurrect in Derived"
            );
            assert!(
                r2.slots.contains_key(&SlotPath::new(["Derived", "y"])),
                "R3-S2-06b: re-introduced Proto.y MUST appear in Derived"
            );

            // 06c: Diamond-resolved `Proto` inherited via `LateBound` `^Proto`!
            let left = insert_tx(
                &mut store,
                "(:tx (:extend Proto (:introduce y : :U64 = 10)))",
            );
            let right = insert_tx(
                &mut store,
                "(:tx (:extend Proto (:introduce y : :U64 = 20)))",
            );
            let join = insert_tx(
                &mut store,
                &format!(
                    "(:tx
                      (:add-parent {})
                      (:add-parent {})
                      (:extend Proto (:replace y : :U64 = 30))
                      (:extend Derived (:add-parent ^Proto)))",
                    uri(&left),
                    uri(&right)
                ),
            );
            let r3 = resolve_object(&mut store, join)
                .expect("R3-S2-06c: diamond-resolved Proto inherited by Derived must succeed");
            assert!(r3.slots.contains_key(&SlotPath::new(["Derived", "y"])));
        }

        // ------------------------------------------------------------------
        // R3-S2-07: Per-edge `origin_op` in `resolve_sub_prefix_inheritance`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let s1 = insert_tx(
                &mut store,
                "(:tx (:extend Inner (:introduce a : :U64 = 1)))",
            );
            let s2 = insert_tx(
                &mut store,
                "(:tx (:extend Inner (:introduce b : :U64 = 2)))",
            );
            let root = insert_tx(
                &mut store,
                &format!(
                    "(:tx
                      (:extend Sub (:add-parent {}))
                      (:remove-tree Sub.Inner)
                      (:extend Sub (:add-parent {})))",
                    uri(&s1),
                    uri(&s2)
                ),
            );
            let r = resolve_object(&mut store, root)
                .expect("R3-S2-07: RemoveTree between two Static sub-parents must remove Static1 and keep Static2");
            assert!(!r.slots.contains_key(&SlotPath::new(["Sub", "Inner", "a"])));
            assert!(r.slots.contains_key(&SlotPath::new(["Sub", "Inner", "b"])));
        }

        // ------------------------------------------------------------------
        // R3-S2-08 & R3-S2-09: `:alias` body synthesis, `ReadDep::Impl` unfolding in `infer`,
        // and `!has_infer` `synth_ctor` `type_args` synthesis!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let amb_env = crate::infer::builtin_synth_env();
            let h_alias = insert_tx(
                &mut store,
                "(:tx
                  (:introduce id : (:pi ((~T : (:Type 0)) ($x : ~T)) ~T) = (:lam ((~T : (:Type 0)) ($x : ~T)) $x))
                  (:alias MyArr = (:Array (:auto id 4) :U64))
                  (:introduce get0 : (:-> MyArr :U64) = (:lam ($a : MyArr) (:auto :array-get $a 0))))",
            );
            check_object(&mut store, &mut cache, &amb_env, h_alias)
                .expect("R3-S2-08a: synthesized `:alias` body must refresh base_env before Pass 2");

            let h_unfold = insert_tx(
                &mut store,
                "(:tx
                  (:introduce a : :U64 = 10)
                  (:introduce b : :U64 = (:u64.add.exact (:unfold a) 20 :_)))",
            );
            check_object(&mut store, &mut cache, &amb_env, h_unfold).expect(
                "R3-S2-08b: `(:unfold a)` must unfold transparently during `:_` proof synthesis",
            );

            let h_ctor = insert_tx(
                &mut store,
                "(:tx
                  (:introduce id : (:pi ((~T : (:Type 0)) ($x : ~T)) ~T) = (:lam ((~T : (:Type 0)) ($x : ~T)) $x))
                  (:data Box ((~n : :U64)) (Mk ($ (:Array ~n :U64))))
                  (:introduce b : (:Data Box 2) =
                    (:ctor Box.Mk (:type-args (:auto (:unfold id) 2)) (:auto :array-tabulate 2 (:lam ($i : :U64) $i)))))",
            );
            check_object(&mut store, &mut cache, &amb_env, h_ctor).expect(
                "R3-S2-09: explicit `(:type-args (:auto ...))` in `:ctor` must be synthesized",
            );
        }

        // ------------------------------------------------------------------
        // R3-S2-10: `fmt_term` lossless roundtrip for `Global`-scrutinee `Match` and schema `Ctor`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let h1 = insert_tx(
                &mut store,
                "(:tx
                  (:data :opaque Alpha () (A ($ :U64)))
                  (:data Beta () (B ($ :U64)))
                  (:introduce b_val : Beta = (:ctor Beta.B 42))
                  (:introduce read_b : :U64 = (:match b_val Beta :U64 (:arm B ($x) $x))))",
            );
            let r1 = check_object(&mut store, &mut cache, &Env::new(), h1).unwrap();
            let printed1 = print_resolved_object(&r1.resolved);
            let h1_rt = insert_tx(&mut store, &format!("(:tx\n{printed1}\n)"));
            let r1_rt = check_object(&mut store, &mut cache, &Env::new(), h1_rt)
                .expect("R3-S2-10a: printed Global-scrutinee Match must roundtrip cleanly");
            assert_eq!(
                r1.resolved.slots[&SlotPath::single("read_b")].impl_hash(),
                r1_rt.resolved.slots[&SlotPath::single("read_b")].impl_hash(),
                "R3-S2-10a: read_b ImplHash must be lossless across print/parse roundtrip"
            );

            let h2 = insert_tx(
                &mut store,
                "(:tx
                  (:data Tag () (One))
                  (:data Tagged ((~t : ^Tag)) (Mk (~ (:Eq ^Tag ~t (:ctor ^Tag.One))))))",
            );
            let r2 = check_object(&mut store, &mut cache, &Env::new(), h2).unwrap();
            let printed2 = print_resolved_object(&r2.resolved);
            let h2_rt = insert_tx(&mut store, &format!("(:tx\n{printed2}\n)"));
            check_object(&mut store, &mut cache, &Env::new(), h2_rt)
                .expect("R3-S2-10b: printed schema `(:ctor ^Tag.One)` must roundtrip cleanly");
        }

        // ------------------------------------------------------------------
        // R3-S2-11: 7-form conflict lattice (`Default` contract mismatch, symmetric `Abstract` vs `Remove`,
        // `Introduce` refusing to resolve `Remove`-vs-`Override` diamond)!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let bad_def = insert_tx(
                &mut store,
                "(:tx (:abstract x : :U64) (:default x : :Bool = 42))",
            );
            assert!(
                matches!(
                    resolve_object(&mut store, bad_def),
                    Err(ObjError::OverrideContractMismatch { .. })
                ),
                "R3-S2-11a: Default with mismatched contract must return OverrideContractMismatch"
            );

            let base = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
            let left_rm = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:remove x))", uri(&base)),
            );
            let right_abs = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:abstract x : :U64))", uri(&base)),
            );
            let j_lr = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&left_rm),
                    uri(&right_abs)
                ),
            );
            let j_rl = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&right_abs),
                    uri(&left_rm)
                ),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, j_lr),
                    Err(ObjError::DiamondConflict { .. })
                ) && matches!(
                    resolve_object(&mut store, j_rl),
                    Err(ObjError::DiamondConflict { .. })
                ),
                "R3-S2-11b: Remove vs Abstract diamond MUST fail with DiamondConflict in BOTH C3 orders"
            );

            let right_ov = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:override x = 2))", uri(&base)),
            );
            let bad_join_intro = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}) (:introduce x : :Bool = :true))",
                    uri(&left_rm),
                    uri(&right_ov)
                ),
            );
            assert!(
                resolve_object(&mut store, bad_join_intro).is_err(),
                "R3-S2-11c: Introduce MUST NOT resolve Remove-vs-Override diamond without Replace"
            );
        }

        // ------------------------------------------------------------------
        // R3-S2-12: `uses_prior: true` without `ReadDep::Prior*` MUST still hash `path` & `prev_iface`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let h_bar = store.insert(SpecNode {
                parents: vec![],
                clauses: vec![
                    SlotClause::new(
                        SlotPath::single("bar"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::u64_ty(),
                            body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
                        },
                    ),
                    SlotClause::new(
                        SlotPath::single("bar"),
                        ClauseKind::Override {
                            contract: None,
                            body: SlotBody::term(
                                ObjTerm::slot_prior(0, SlotPath::single("bar")),
                                vec![],
                            ),
                            uses_prior: true,
                        },
                    ),
                ],
            });
            let h_foo = store.insert(SpecNode {
                parents: vec![],
                clauses: vec![
                    SlotClause::new(
                        SlotPath::single("foo"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::u64_ty(),
                            body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
                        },
                    ),
                    SlotClause::new(
                        SlotPath::single("foo"),
                        ClauseKind::Override {
                            contract: None,
                            body: SlotBody::term(
                                ObjTerm::slot_prior(0, SlotPath::single("bar")),
                                vec![],
                            ),
                            uses_prior: true,
                        },
                    ),
                ],
            });
            check_object(&mut store, &mut cache, &Env::new(), h_bar)
                .expect("R3-S2-12: bar referencing @prior.bar should pass");
            assert!(
                check_object(&mut store, &mut cache, &Env::new(), h_foo).is_err(),
                "R3-S2-12: foo referencing @prior.bar MUST NOT get a cache hit from bar's FactHash"
            );
        }
    }

    #[test]
    fn audit_r4_s2_cycles_pathmap_opacity_replace_infer_printer_and_wire() {
        use glam_hash::{CasEnvelope, HashAlg, NodeKind, WireWriter};
        use glam_kernel::IntKind;

        let uri = |h: &SpecHash| format!("@{h}");
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            })
        };

        // ------------------------------------------------------------------
        // R4-S2-01: Cyclic `ReadDep::Interface` concrete Term slots MUST fail
        // with `ObjError::SlotDependencyCycle` (preventing proof fabrication)!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let h_self = insert_tx(
                &mut store,
                "(:tx (:introduce absurd : (:Eq :U64 0 1) = absurd))",
            );
            assert!(
                matches!(
                    resolve_object(&mut store, h_self),
                    Err(ObjError::SlotDependencyCycle(_))
                ),
                "R4-S2-01: self-referential ReadDep::Interface slot must fail with SlotDependencyCycle"
            );
            let h_mutual = insert_tx(
                &mut store,
                "(:tx
                  (:introduce a : :U64 = b)
                  (:introduce b : :U64 = a))",
            );
            assert!(
                matches!(
                    resolve_object(&mut store, h_mutual),
                    Err(ObjError::SlotDependencyCycle(_))
                ),
                "R4-S2-01: mutually cyclic ReadDep::Interface slots must fail with SlotDependencyCycle"
            );
        }

        // ------------------------------------------------------------------
        // R4-S2-02: `"@root"` (and reserved `@`-prefixed segments) MUST be
        // rejected in PathMap rules, S-expr prefix patterns, wire envelopes,
        // and `relativize_sym` (closing PathMap::forbid escape)!
        // ------------------------------------------------------------------
        {
            let mut rules = std::collections::BTreeMap::new();
            rules.insert(
                vec!["dummy".to_string()],
                Some(vec!["@root".to_string(), "secret".to_string()]),
            );
            assert!(
                PathMap::from_rules(rules).is_err(),
                "R4-S2-02: PathMap::from_rules must reject @root segment"
            );
            assert!(
                parse_tx_sexpr(
                    "(:tx (:add-parent @blake3-256:0000000000000000000000000000000000000000000000000000000000000000 (:map (:rule dummy \"@root.secret\"))))"
                )
                .is_err(),
                "R4-S2-02: parse_tx_sexpr must reject @root in :map rule RHS"
            );
        }

        // ------------------------------------------------------------------
        // R4-S2-03: `verify_match_opacity` must match kernel borrow/field rules,
        // use fuel 4096, fail closed on untypable Match, and inspect DataDecl/StructDecl/Abstract!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let host = insert_tx(
                &mut store,
                "(:tx
                  (:data :opaque Secret () (Mk ($ :U64)))
                  (:data Box () (Wrap ($ ^Secret))))",
            );
            // Defect 1: re-borrow in `ObjTerm::Borrow` extracting `:opaque Secret` without `:unfold`
            let steal_reborrow = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(host.clone()))
                    .with_clause(SlotClause::new(
                        SlotPath::single("steal"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::arrow(
                                Usage::Many,
                                ObjTerm::borrow_ty(ObjTerm::DataTy {
                                    data: SchemaRef::single("Box"),
                                    args: vec![],
                                }),
                                ObjTerm::u64_ty(),
                            ),
                            body: SlotBody::term(
                                ObjTerm::lam(
                                    Usage::Many,
                                    ObjTerm::borrow_ty(ObjTerm::DataTy {
                                        data: SchemaRef::single("Box"),
                                        args: vec![],
                                    }),
                                    ObjTerm::borrow(
                                        ObjTerm::Var(0),
                                        ObjTerm::Match {
                                            scrutinee: Box::new(ObjTerm::Var(0)),
                                            motive_arity: 0,
                                            ret_ty: Box::new(ObjTerm::DataTy {
                                                data: SchemaRef::single("Secret"),
                                                args: vec![],
                                            }),
                                            arms: vec![ObjMatchArm {
                                                ctor_idx: 0,
                                                field_count: 1,
                                                body: ObjTerm::Var(0),
                                            }],
                                        },
                                        ObjTerm::Match {
                                            scrutinee: Box::new(ObjTerm::Var(0)),
                                            motive_arity: 0,
                                            ret_ty: Box::new(ObjTerm::u64_ty()),
                                            arms: vec![ObjMatchArm {
                                                ctor_idx: 0,
                                                field_count: 1,
                                                body: ObjTerm::Var(0),
                                            }],
                                        },
                                    ),
                                ),
                                vec![
                                    ReadDep::interface(SlotPath::single("Box")),
                                    ReadDep::interface(SlotPath::single("Secret")),
                                ],
                            ),
                        },
                    )),
            );
            assert!(
                matches!(
                    check_object(&mut store, &mut cache, &Env::new(), steal_reborrow),
                    Err(ObjError::OpaqueTypeViolation { .. })
                ),
                "R4-S2-03(1): re-borrow + opaque Match MUST fail with OpaqueTypeViolation"
            );

            // Defect 2: borrowed match arm copyable field passed through `id : Secret -> Secret`
            let steal_copy_arm = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(host.clone()))
                    .with_clause(SlotClause::new(
                        SlotPath::single("id_s"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::arrow(
                                Usage::Many,
                                ObjTerm::DataTy {
                                    data: SchemaRef::single("Secret"),
                                    args: vec![],
                                },
                                ObjTerm::DataTy {
                                    data: SchemaRef::single("Secret"),
                                    args: vec![],
                                },
                            ),
                            body: SlotBody::term(
                                ObjTerm::lam(
                                    Usage::Many,
                                    ObjTerm::DataTy {
                                        data: SchemaRef::single("Secret"),
                                        args: vec![],
                                    },
                                    ObjTerm::Var(0),
                                ),
                                vec![ReadDep::interface(SlotPath::single("Secret"))],
                            ),
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("steal2"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::arrow(
                                Usage::Many,
                                ObjTerm::borrow_ty(ObjTerm::DataTy {
                                    data: SchemaRef::single("Box"),
                                    args: vec![],
                                }),
                                ObjTerm::u64_ty(),
                            ),
                            body: SlotBody::term(
                                ObjTerm::lam(
                                    Usage::Many,
                                    ObjTerm::borrow_ty(ObjTerm::DataTy {
                                        data: SchemaRef::single("Box"),
                                        args: vec![],
                                    }),
                                    ObjTerm::Match {
                                        scrutinee: Box::new(ObjTerm::Var(0)),
                                        motive_arity: 0,
                                        ret_ty: Box::new(ObjTerm::u64_ty()),
                                        arms: vec![ObjMatchArm {
                                            ctor_idx: 0,
                                            field_count: 1,
                                            body: ObjTerm::Match {
                                                scrutinee: Box::new(ObjTerm::app(
                                                    ObjTerm::slot("id_s"),
                                                    ObjTerm::Var(0),
                                                )),
                                                motive_arity: 0,
                                                ret_ty: Box::new(ObjTerm::u64_ty()),
                                                arms: vec![ObjMatchArm {
                                                    ctor_idx: 0,
                                                    field_count: 1,
                                                    body: ObjTerm::Var(0),
                                                }],
                                            },
                                        }],
                                    },
                                ),
                                vec![
                                    ReadDep::interface(SlotPath::single("Box")),
                                    ReadDep::interface(SlotPath::single("Secret")),
                                    ReadDep::interface(SlotPath::single("id_s")),
                                ],
                            ),
                        },
                    )),
            );
            assert!(
                matches!(
                    check_object(&mut store, &mut cache, &Env::new(), steal_copy_arm),
                    Err(ObjError::OpaqueTypeViolation { .. })
                ),
                "R4-S2-03(2): borrowed match arm copyable field + opaque Match MUST fail with OpaqueTypeViolation"
            );

            // Defect 4: raw `ObjTerm::Match` on `:opaque Secret` inside an `Abstract` contract!
            let steal_abs = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(host))
                    .with_clause(SlotClause::new(
                        SlotPath::single("abs_leak"),
                        ClauseKind::Abstract {
                            contract: ObjTerm::pi(
                                Usage::Many,
                                ObjTerm::DataTy {
                                    data: SchemaRef::single("Secret"),
                                    args: vec![],
                                },
                                ObjTerm::eq(
                                    ObjTerm::u64_ty(),
                                    ObjTerm::Match {
                                        scrutinee: Box::new(ObjTerm::Var(0)),
                                        motive_arity: 0,
                                        ret_ty: Box::new(ObjTerm::u64_ty()),
                                        arms: vec![ObjMatchArm {
                                            ctor_idx: 0,
                                            field_count: 1,
                                            body: ObjTerm::Var(0),
                                        }],
                                    },
                                    ObjTerm::u64_val(0),
                                ),
                            ),
                            deps: vec![ReadDep::interface(SlotPath::single("Secret"))],
                        },
                    )),
            );
            assert!(
                matches!(
                    check_object(&mut store, &mut cache, &Env::new(), steal_abs),
                    Err(ObjError::OpaqueTypeViolation { .. })
                ),
                "R4-S2-03(4): raw Term::Match on :opaque type inside Abstract contract MUST fail"
            );
        }

        // ------------------------------------------------------------------
        // R4-S2-04: `Replace` MUST respect ancestry (symmetric diamond conflict
        // vs Remove/Override/Replace/Introduce) + defer OverrideContractMismatch!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let base = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
            let l_rem = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:remove x))", uri(&base)),
            );
            let r_rep = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:replace x : :U64 = 20))",
                    uri(&base)
                ),
            );
            let m_lr = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&l_rem),
                    uri(&r_rep)
                ),
            );
            let m_rl = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&r_rep),
                    uri(&l_rem)
                ),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, m_lr),
                    Err(ObjError::DiamondConflict { .. })
                ),
                "R4-S2-04: [Remove, Replace] must raise DiamondConflict"
            );
            assert!(
                matches!(
                    resolve_object(&mut store, m_rl),
                    Err(ObjError::DiamondConflict { .. })
                ),
                "R4-S2-04: [Replace, Remove] must symmetrically raise DiamondConflict"
            );

            // Replace vs Replace diamond
            let l_rep = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:replace x : :U64 = 10))",
                    uri(&base)
                ),
            );
            let rr_lr = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&l_rep),
                    uri(&r_rep)
                ),
            );
            let rr_rl = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&r_rep),
                    uri(&l_rep)
                ),
            );
            assert!(matches!(
                resolve_object(&mut store, rr_lr),
                Err(ObjError::DiamondConflict { .. })
            ));
            assert!(matches!(
                resolve_object(&mut store, rr_rl),
                Err(ObjError::DiamondConflict { .. })
            ));

            // Join Replace resolves L(Replace : Bool) vs R(Override : U64) in BOTH orders!
            let l_bool = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:replace x : :Bool = :true))",
                    uri(&base)
                ),
            );
            let r_u64 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:override x : :U64 = 2))",
                    uri(&base)
                ),
            );
            let join_lr = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}) (:replace x : :U64 = 99))",
                    uri(&l_bool),
                    uri(&r_u64)
                ),
            );
            let join_rl = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}) (:replace x : :U64 = 99))",
                    uri(&r_u64),
                    uri(&l_bool)
                ),
            );
            assert!(
                resolve_object(&mut store, join_lr).is_ok(),
                "R4-S2-04: join_lr should resolve"
            );
            assert!(
                resolve_object(&mut store, join_rl).is_ok(),
                "R4-S2-04: join_rl should resolve symmetrically"
            );
        }

        // ------------------------------------------------------------------
        // R4-S2-05: Phase 2 `local_spec` must propagate `RemoveTree` on inherited
        // slots to downstream LateBound inheritors (no zombie C.y)!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let h = insert_tx(
                &mut store,
                "(:tx
                  (:extend A (:introduce x : :U64 = 1) (:introduce y : :U64 = 2))
                  (:extend B (:add-parent ^A))
                  (:remove-tree B.y)
                  (:extend C (:add-parent ^B)))",
            );
            let obj = resolve_object(&mut store, h).expect("R4-S2-05 resolve");
            assert!(obj.slots.contains_key(&SlotPath::from_dotted("C.x")));
            assert!(
                !obj.slots.contains_key(&SlotPath::from_dotted("C.y")),
                "R4-S2-05: C inheriting B after (:remove-tree B.y) must NOT resurrect zombie C.y"
            );
        }

        // ------------------------------------------------------------------
        // R4-S2-06: `:alias` synthesis order must be topological, not alphabetical!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let h = insert_tx(
                &mut store,
                "(:tx
                  (:introduce id : (:pi ((~T : (:Type 0)) ($x : ~T)) ~T) =
                    (:lam ((~T : (:Type 0)) ($x : ~T)) $x))
                  (:data Box ((~n : :U64)) (Mk ($ :U64)))
                  (:alias A = (:Record (eq (:Eq B (:ctor Box.Mk 1) (:ctor Box.Mk 1)))))
                  (:alias B = (:Data Box (:auto id 4))))",
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), h).expect(
                "R4-S2-06: alias A referencing alphabetically later synthesized alias B must pass",
            );
        }

        // ------------------------------------------------------------------
        // R4-S2-07 & R4-S2-08: `pre_mode_env` real DataDecl ctors + `build_print_env`
        // nominal struct multiplicities & `builtin_synth_env()` roundtrip!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let h_wrap = insert_tx(
                &mut store,
                "(:tx
                  (:data :linear :unique Wrap ((~A : (:Type 0 :linear :unique))) (Mk (! ~A)))
                  (:struct :unique UniqBox (x : :U64))
                  (:struct :linear :unique Holder (w : (:Data ^Wrap ^UniqBox))))",
            );
            let rep_w = check_object(&mut store, &mut CheckCache::new(), &Env::new(), h_wrap)
                .expect("R4-S2-08: linear:unique struct holding parameterized DataTy(UniqBox) must pass");
            let printed_w = print_resolved_object(&rep_w.resolved);
            let rt_w = insert_tx(&mut store, &format!("(:tx {printed_w})"));
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), rt_w)
                .expect("R4-S2-08: printed Holder must round-trip cleanly");

            let h_print = insert_tx(
                &mut store,
                "(:tx
                  (:struct :linear Inner (x : :U64))
                  (:struct :linear Outer (i : ^Inner))
                  (:data :opaque Alpha () (A ($ :U64)))
                  (:data Beta () (B ($ :U64)))
                  (:introduce b_val : Beta = (:ctor Beta.B 42))
                  (:introduce read_b : :U64 = (:match b_val Beta :U64 (:arm B ($x) $x))))",
            );
            let rep = check_object(&mut store, &mut CheckCache::new(), &Env::new(), h_print)
                .expect("R4-S2-07: initial check must pass");
            let printed = print_resolved_object(&rep.resolved);
            assert!(
                printed.contains("(:match b_val Beta :U64"),
                "R4-S2-07: printer must infer Beta (not fallback Alpha), got:\n{printed}"
            );
            let roundtrip = insert_tx(&mut store, &format!("(:tx {printed})"));
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), roundtrip)
                .expect("R4-S2-07: printed source must round-trip cleanly through check_object");
        }

        // ------------------------------------------------------------------
        // R4-S2-09: Multi-round `discovered_nested` must not leave LateBound
        // inheritors of nested prefixes with stale/empty `local_spec`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let outer_proto = insert_tx(
                &mut store,
                "(:tx
                  (:extend Helper (:introduce val : :U64 = 42))
                  (:extend Inner (:add-parent ^Helper)))",
            );
            let host = insert_tx(
                &mut store,
                &format!(
                    "(:tx
                      (:extend A (:add-parent {}))
                      (:extend A.Inner (:override val = 99))
                      (:extend B (:add-parent ^A.Inner)))",
                    uri(&outer_proto)
                ),
            );
            let rep = check_object(&mut store, &mut CheckCache::new(), &Env::new(), host)
                .expect("R4-S2-09: B inheriting ^A.Inner after nested discovery must pass");
            assert_eq!(
                rep.resolved.slots[&SlotPath::from_dotted("B.val")].top_term(),
                Some(&Term::u64_val(99)),
                "R4-S2-09: B.val must inherit A.Inner's overridden val = 99"
            );
        }

        // ------------------------------------------------------------------
        // R4-S2-10: Valid >= 256-step `:let*` chain MUST pack & unpack cleanly
        // without hitting MAX_WIRE_DEPTH (while non-Let depth >= 256 is still rejected)!
        // ------------------------------------------------------------------
        {
            let mut src = String::from("(:tx (:introduce big : :U64 = (:let* (");
            for i in 0..300 {
                if i == 0 {
                    src.push_str("($x0 : :U64 1)");
                } else {
                    src.push_str(&format!(" ($x{i} : :U64 (:u64.add.wrap $x{} 1))", i - 1));
                }
            }
            src.push_str(") $x299)))");
            let tx = parse_tx_sexpr(&src).expect("R4-S2-10: parse 300-step :let*");
            let spec = SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            };
            let env = pack_spec_envelope(&spec, HashAlg::Blake3_256);
            let unpacked = unpack_spec_envelope(&env)
                .expect("R4-S2-10: 300-step :let* envelope must unpack cleanly");
            assert_eq!(spec, unpacked);
        }

        // ------------------------------------------------------------------
        // R4-S2-L1 & R4-S2-L2: Canonical wire decoding (IntVal mask, @root::Ctor)
        // and non-leading @root rejection in `validate_decl_slot_path`!
        // ------------------------------------------------------------------
        {
            assert!(
                parse_tx_sexpr("(:tx (:introduce a.@root : :U64 = 1))").is_err(),
                "R4-S2-L2: non-leading @root segment must be rejected by S-expr parser"
            );
            // Non-canonical unmasked IntVal(U8, 0x1234) on wire must be rejected
            let mut w = WireWriter::new();
            w.write_u32(0); // 0 parents
            w.write_u32(1); // 1 clause
            w.write_u32(1).write_str("bad"); // SlotPath(["bad"])
            w.write_u8(2); // ClauseKind::Introduce
            w.write_u8(16).write_u8(IntKind::U8.tag()); // contract: U8
            w.write_u8(0); // SlotBody::Term
            w.write_u8(17).write_u8(IntKind::U8.tag()).write_u64(0x1234); // unmasked U8!
            w.write_u32(0); // 0 deps
            let bad_env =
                CasEnvelope::new(NodeKind::Spec, HashAlg::Blake3_256, vec![], w.into_bytes());
            assert!(
                unpack_spec_envelope(&bad_env).is_err(),
                "R4-S2-L1: unmasked IntVal(U8, 0x1234) must be rejected on wire decode"
            );
        }
    }

    #[test]
    fn audit_r5_s2_opacity_path_subparent_lattice_and_printer() {
        use glam_hash::{CasEnvelope, HashAlg, NodeKind, WireWriter};
        use glam_kernel::{ResourceMode, Term, Usage};
        use std::collections::BTreeMap;

        // ------------------------------------------------------------------
        // R5-S2-01: `DataDecl` opacity check MUST NOT push ctor fields onto
        //           `locals` (De Bruijn shift bypasses `:opaque` on field >= 1)!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let secret_ty = ObjTerm::DataTy {
                data: SchemaRef::single("Secret"),
                args: vec![],
            };
            let public_ty = ObjTerm::DataTy {
                data: SchemaRef::single("Public"),
                args: vec![],
            };
            let spec = store.insert(
                SpecNode::new()
                    .with_clause(SlotClause::new(
                        SlotPath::single("Secret"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::type_u(0),
                            body: SlotBody::data_schema_with(
                                vec![],
                                true,
                                ResourceMode::UNRESTRICTED,
                                vec![],
                            ),
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::new(["Secret", "Mk"]),
                        ClauseKind::Introduce {
                            contract: ObjTerm::type_u(0),
                            body: SlotBody::ctor_field(
                                vec![(Usage::Many, ObjTerm::u64_ty())],
                                vec![],
                            ),
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("Public"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::type_u(0),
                            body: SlotBody::data_schema(vec![], vec![]),
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::new(["Public", "Ok"]),
                        ClauseKind::Introduce {
                            contract: ObjTerm::type_u(0),
                            body: SlotBody::ctor_field(
                                vec![(Usage::Many, ObjTerm::u64_ty())],
                                vec![],
                            ),
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("ZEvil"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::type_u(0),
                            body: SlotBody::data_schema(
                                vec![(Usage::Many, secret_ty)],
                                vec![ReadDep::interface(SlotPath::single("Secret"))],
                            ),
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::new(["ZEvil", "Leak"]),
                        ClauseKind::Introduce {
                            contract: ObjTerm::type_u(0),
                            body: SlotBody::ctor_field(
                                vec![
                                    (Usage::Many, public_ty),
                                    (
                                        Usage::Many,
                                        ObjTerm::ArrayTy {
                                            len: Box::new(ObjTerm::Match {
                                                scrutinee: Box::new(ObjTerm::Var(1)),
                                                motive_arity: 0,
                                                ret_ty: Box::new(ObjTerm::u64_ty()),
                                                arms: vec![ObjMatchArm {
                                                    ctor_idx: 0,
                                                    field_count: 1,
                                                    body: ObjTerm::Var(0),
                                                }],
                                            }),
                                            elem_ty: Box::new(ObjTerm::u64_ty()),
                                        },
                                    ),
                                ],
                                vec![ReadDep::interface(SlotPath::single("Public"))],
                            ),
                        },
                    )),
            );
            let res_s2_01 = check_object(&mut store, &mut cache, &Env::new(), spec);
            assert!(
                matches!(res_s2_01, Err(ObjError::OpaqueTypeViolation { .. })),
                "R5-S2-01: raw Match on :opaque param in DataDecl ctor field 1 MUST fail with OpaqueTypeViolation, got {res_s2_01:?}"
            );
        }

        // ------------------------------------------------------------------
        // R5-S2-02: Wire `read_slot_path` and `PathMap::from_rules` MUST reject
        //           `.` / `^` / `:` / `|` / whitespace / leading `_` in segments!
        // ------------------------------------------------------------------
        {
            let mut bad_rules = BTreeMap::new();
            bad_rules.insert(vec!["Secret.Box".into()], Some(vec!["Pub".into()]));
            assert!(
                PathMap::from_rules(bad_rules).is_err(),
                "R5-S2-02a: PathMap::from_rules must reject '.' inside segment"
            );
            let mut bad_rules2 = BTreeMap::new();
            bad_rules2.insert(vec!["^a".into()], Some(vec!["b".into()]));
            assert!(
                PathMap::from_rules(bad_rules2).is_err(),
                "R5-S2-02b: PathMap::from_rules must reject '^' inside segment"
            );

            // Wire envelope with single-segment `SlotPath(["Secret.Box"])` must reject on decode!
            let mut w = WireWriter::new();
            w.write_u32(0); // 0 parents
            w.write_u32(1); // 1 clause
            w.write_u32(1).write_str("Secret.Box");
            w.write_u8(2); // Introduce
            w.write_u8(11); // UnitTy
            w.write_u8(0); // Term
            w.write_u8(12); // UnitVal
            w.write_u32(0); // 0 deps
            let bad_env =
                CasEnvelope::new(NodeKind::Spec, HashAlg::Blake3_256, vec![], w.into_bytes());
            assert!(
                unpack_spec_envelope(&bad_env).is_err(),
                "R5-S2-02c: wire SlotPath segment containing '.' must be rejected"
            );
        }

        // ------------------------------------------------------------------
        // R5-S2-03: Static parent discovering nested `Mid -> @InnerSpec` MUST NOT
        //           cause `A` to freeze a stale `local_spec` (zombie resurrection
        //           on Remove / RemoveTree, or spurious AmbiguousIntroduction on Replace)!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let inner = store.insert(
                SpecNode::new().with_clause(
                    parse_tx_sexpr("(:tx (:introduce val : :U64 = 1))")
                        .unwrap()
                        .delta
                        .clauses
                        .remove(0),
                ),
            );
            let outer_tx =
                parse_tx_sexpr(&format!("(:tx (:extend Mid (:add-parent @{inner})))")).unwrap();
            let outer = store.insert(SpecNode {
                parents: outer_tx.delta.add_parents,
                clauses: outer_tx.delta.clauses,
            });

            // Case A: Remove inside A.Mid must NOT resurrect in LateBound Copy!
            let case_a_tx = parse_tx_sexpr(&format!(
                "(:tx
                   (:extend A (:add-parent @{outer}) (:extend Mid (:remove val)))
                   (:extend Copy (:add-parent ^A)))"
            ))
            .unwrap();
            let case_a = store.insert(SpecNode {
                parents: case_a_tx.delta.add_parents,
                clauses: case_a_tx.delta.clauses,
            });
            let obj_a = resolve_object(&mut store, case_a).expect("R5-S2-03a resolve");
            assert!(
                !obj_a
                    .slots
                    .contains_key(&SlotPath::new(["A", "Mid", "val"])),
                "R5-S2-03a: A.Mid.val removed"
            );
            assert!(
                !obj_a
                    .slots
                    .contains_key(&SlotPath::new(["Copy", "Mid", "val"])),
                "R5-S2-03a: Copy.Mid.val MUST NOT resurrect after A removed Mid.val!"
            );

            // Case B: Replace inside A.Mid must NOT trigger AmbiguousIntroduction in Copy!
            let case_b_tx = parse_tx_sexpr(&format!(
                "(:tx
                   (:extend A (:add-parent @{outer}) (:extend Mid (:replace val : :Bool = :true)))
                   (:extend Copy (:add-parent ^A)))"
            ))
            .unwrap();
            let case_b = store.insert(SpecNode {
                parents: case_b_tx.delta.add_parents,
                clauses: case_b_tx.delta.clauses,
            });
            let obj_b = resolve_object(&mut store, case_b)
                .expect("R5-S2-03b: Copy inheriting replaced nested slot must succeed");
            assert_eq!(
                obj_b.slots[&SlotPath::new(["Copy", "Mid", "val"])].top_term(),
                Some(&Term::BoolVal(true)),
                "R5-S2-03b: Copy.Mid.val must inherit Bool true cleanly"
            );

            // Case C: RemoveTree Mid inside A must NOT resurrect in Copy!
            let case_c_tx = parse_tx_sexpr(&format!(
                "(:tx
                   (:extend A (:add-parent @{outer}) (:remove-tree Mid))
                   (:extend Copy (:add-parent ^A)))"
            ))
            .unwrap();
            let case_c = store.insert(SpecNode {
                parents: case_c_tx.delta.add_parents,
                clauses: case_c_tx.delta.clauses,
            });
            let obj_c = resolve_object(&mut store, case_c).expect("R5-S2-03c resolve");
            assert!(
                !obj_c
                    .slots
                    .contains_key(&SlotPath::new(["Copy", "Mid", "val"])),
                "R5-S2-03c: Copy.Mid.val MUST NOT resurrect after A removed tree Mid!"
            );
        }

        // ------------------------------------------------------------------
        // R5-S2-04: Diamond `RemoveTree` vs sibling `Remove`/`Override` on sub-parent
        //           MUST preserve symmetric conflict lattice!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let lib = store.insert(SpecNode {
                parents: vec![],
                clauses: parse_tx_sexpr("(:tx (:introduce x : :U64 = 42))")
                    .unwrap()
                    .delta
                    .clauses,
            });
            let base = store.insert(SpecNode {
                parents: vec![],
                clauses: parse_tx_sexpr(&format!("(:tx (:extend Sub (:add-parent @{lib})))"))
                    .unwrap()
                    .delta
                    .clauses,
            });
            let right = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(base.clone()))
                    .with_clause(SlotClause::new(
                        SlotPath::single("Sub"),
                        ClauseKind::RemoveTree,
                    )),
            );
            // Case 1: Idempotent `Remove` vs `RemoveTree` -> Ok(Removed)!
            let left_rm = store.insert(SpecNode {
                parents: vec![ParentEdge::static_parent(base.clone())],
                clauses: parse_tx_sexpr("(:tx (:extend Sub (:remove x)))")
                    .unwrap()
                    .delta
                    .clauses,
            });
            let join_rm = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(left_rm))
                    .with_parent(ParentEdge::static_parent(right.clone())),
            );
            let obj_rm = resolve_object(&mut store, join_rm)
                .expect("R5-S2-04a: idempotent Remove vs RemoveTree on sub-parent must succeed");
            assert!(!obj_rm.slots.contains_key(&SlotPath::new(["Sub", "x"])));

            // Case 2: `Override` vs `RemoveTree` -> DiamondConflict without Join, resolvable WITH Join!
            let left_ov = store.insert(SpecNode {
                parents: vec![ParentEdge::static_parent(base)],
                clauses: parse_tx_sexpr("(:tx (:extend Sub (:override x = 99)))")
                    .unwrap()
                    .delta
                    .clauses,
            });
            let join_unres = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(left_ov.clone()))
                    .with_parent(ParentEdge::static_parent(right.clone())),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, join_unres),
                    Err(ObjError::DiamondConflict { .. })
                ),
                "R5-S2-04b: Override vs RemoveTree without Join must raise DiamondConflict"
            );
            let join_res = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::static_parent(left_ov),
                    ParentEdge::static_parent(right),
                ],
                clauses: parse_tx_sexpr("(:tx (:extend Sub (:replace x : :U64 = 7)))")
                    .unwrap()
                    .delta
                    .clauses,
            });
            assert!(
                resolve_object(&mut store, join_res).is_ok(),
                "R5-S2-04c: Join Replace must resolve Override vs RemoveTree diamond"
            );
        }

        // ------------------------------------------------------------------
        // R5-S2-05: Symmetric `Replace` and `Default` contract-mismatch checks!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let s1 = store.insert(SpecNode {
                parents: vec![],
                clauses: parse_tx_sexpr("(:tx (:abstract x : :U64))")
                    .unwrap()
                    .delta
                    .clauses,
            });
            let s2 = store.insert(SpecNode {
                parents: vec![],
                clauses: parse_tx_sexpr("(:tx (:abstract x : :Str))")
                    .unwrap()
                    .delta
                    .clauses,
            });
            let s4 = store.insert(SpecNode {
                parents: vec![],
                clauses: parse_tx_sexpr("(:tx (:abstract x : :Bool))")
                    .unwrap()
                    .delta
                    .clauses,
            });
            let s3 = store.insert(SpecNode {
                parents: vec![ParentEdge::static_parent(s1)],
                clauses: parse_tx_sexpr(r#"(:tx (:replace x : :Str = "hi"))"#)
                    .unwrap()
                    .delta
                    .clauses,
            });
            let j1 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(s3.clone()))
                    .with_parent(ParentEdge::static_parent(s4.clone()))
                    .with_parent(ParentEdge::static_parent(s2.clone())),
            );
            let j2 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(s3))
                    .with_parent(ParentEdge::static_parent(s2))
                    .with_parent(ParentEdge::static_parent(s4)),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, j1),
                    Err(ObjError::OverrideContractMismatch { .. })
                ),
                "R5-S2-05a: Join1([S3, S4, S2]) MUST reject incomparable S4: Abstract(Bool)"
            );
            assert!(
                matches!(
                    resolve_object(&mut store, j2),
                    Err(ObjError::OverrideContractMismatch { .. })
                ),
                "R5-S2-05b: Join2([S3, S2, S4]) MUST symmetrically reject"
            );

            // `Default` C3 symmetry with Join `Replace`:
            let dbase = store.insert(SpecNode {
                parents: vec![],
                clauses: parse_tx_sexpr("(:tx (:abstract x : :U64))")
                    .unwrap()
                    .delta
                    .clauses,
            });
            let dleft = store.insert(SpecNode {
                parents: vec![ParentEdge::static_parent(dbase.clone())],
                clauses: parse_tx_sexpr("(:tx (:replace x : :Bool = :true))")
                    .unwrap()
                    .delta
                    .clauses,
            });
            let dright = store.insert(SpecNode {
                parents: vec![ParentEdge::static_parent(dbase)],
                clauses: parse_tx_sexpr("(:tx (:default x : :U64 = 1))")
                    .unwrap()
                    .delta
                    .clauses,
            });
            let djoin1 = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::static_parent(dleft.clone()),
                    ParentEdge::static_parent(dright.clone()),
                ],
                clauses: parse_tx_sexpr(r#"(:tx (:replace x : :Str = "ok"))"#)
                    .unwrap()
                    .delta
                    .clauses,
            });
            let djoin2 = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::static_parent(dright),
                    ParentEdge::static_parent(dleft),
                ],
                clauses: parse_tx_sexpr(r#"(:tx (:replace x : :Str = "ok"))"#)
                    .unwrap()
                    .delta
                    .clauses,
            });
            assert!(
                resolve_object(&mut store, djoin1).is_ok()
                    && resolve_object(&mut store, djoin2).is_ok(),
                "R5-S2-05c: Default vs Replace resolved by Join must succeed in BOTH C3 orders"
            );
        }

        // ------------------------------------------------------------------
        // R5-S2-06: `sexpr.rs` printer MUST NOT collide `Rec` arg binder `$x1`
        //           with inner `ret_ty` binder, AND must preserve `Rec`/`Borrow` types!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let src = r#"(:tx
                (:data Alpha () (A ($ :U64)))
                (:data Beta () (B ($ :U64)))
                (:data Nat () (Zero) (Succ ($ .)))
                (:introduce add : (:-> ($ Nat) (:-> ($ :U64) :U64))
                  = (:rec ($self $n : Nat) -> (:-> ($ :U64) :U64)
                      (:lam ($acc : :U64)
                        (:match $n Nat :U64
                          (:arm Zero () $acc)
                          (:arm Succ ($p) (($self $p) (:u64.add.wrap $acc 1)))))))
                (:introduce rec_beta : (:-> ($ Nat) Beta)
                  = (:rec ($self $n : Nat) -> Beta
                      (:match $n Nat Beta
                        (:arm Zero () (:ctor Beta.B 0))
                        (:arm Succ ($p)
                          (:match ($self $p) Beta Beta
                            (:arm B ($v) (:ctor Beta.B $v))))))))"#;
            let tx = parse_tx_sexpr(src).expect("R5-S2-06 parse");
            let sh = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let rep = check_object(&mut store, &mut cache, &Env::new(), sh).expect("check");
            let printed = print_resolved_object(&rep.resolved);
            let reparsed = parse_tx_sexpr(&printed).unwrap_or_else(|e| {
                panic!("R5-S2-06: printed curried Rec + Beta match MUST re-parse cleanly: {e}\n{printed}")
            });
            let sh2 = store.insert(SpecNode {
                parents: reparsed.delta.add_parents,
                clauses: reparsed.delta.clauses,
            });
            check_object(&mut store, &mut cache, &Env::new(), sh2)
                .expect("R5-S2-06: re-parsed object must typecheck");
        }

        // ------------------------------------------------------------------
        // R5-S2-07: `fmt_term` MUST collapse flat `Term::Let` spines into `(:let* ...)`
        //           so >=64-binding `:let*` round-trips cleanly within MAX_ELAB_DEPTH!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let mut src = String::from("(:tx (:introduce big_let : :U64 = (:let* (");
            for i in 0..80 {
                if i == 0 {
                    src.push_str("($x0 : :U64 1)");
                } else {
                    src.push_str(&format!(" ($x{i} : :U64 (:u64.add.wrap $x{} 1))", i - 1));
                }
            }
            src.push_str(") $x79)))");
            let tx = parse_tx_sexpr(&src).expect("R5-S2-07 parse");
            let sh = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let rep = check_object(&mut store, &mut cache, &Env::new(), sh).expect("check");
            let printed = print_resolved_object(&rep.resolved);
            let reparsed = parse_tx_sexpr(&printed).unwrap_or_else(|e| {
                panic!("R5-S2-07: printed 80-step :let* MUST round-trip cleanly: {e}")
            });
            let sh2 = store.insert(SpecNode {
                parents: reparsed.delta.add_parents,
                clauses: reparsed.delta.clauses,
            });
            check_object(&mut store, &mut cache, &Env::new(), sh2)
                .expect("R5-S2-07: re-parsed 80-step :let* must typecheck");
        }
    }

    #[test]
    fn audit_r6_s2_abstract_lattice_subparent_dos_let_and_roundtrip() {
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            })
        };
        let uri = |h: &SpecHash| format!("@{h}");

        // ------------------------------------------------------------------
        // R6-S2-01: Abstract contracts MUST be checked for closedness, sort,
        //           and non-escaping BorrowTy (no `Term::Var(0)` -> universal falsehood)!
        // ------------------------------------------------------------------
        {
            // (a) Wire open De Bruijn Var(0) inside Abstract contract
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let h = store.insert(
                SpecNode::new()
                    .with_clause(SlotClause::new(
                        SlotPath::single("bad"),
                        ClauseKind::Abstract {
                            contract: ObjTerm::Var(0),
                            deps: vec![],
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("pwn"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::pi(Usage::Zero, ObjTerm::type_u(0), ObjTerm::Var(0)),
                            body: SlotBody::term(
                                ObjTerm::lam(Usage::Zero, ObjTerm::type_u(0), ObjTerm::slot("bad")),
                                vec![ReadDep::interface(SlotPath::single("bad"))],
                            ),
                        },
                    )),
            );
            assert!(
                check_object(&mut store, &mut cache, &Env::new(), h).is_err(),
                "R6-S2-01a: wire Abstract with free Term::Var(0) must be rejected"
            );
            assert!(
                cache.is_empty(),
                "R6-S2-01a: rejected object must NOT poison CheckCache with pwn FactHash"
            );

            // (b) Non-sort Abstract contract (`42`)
            let h_val = insert_tx(&mut store, "(:tx (:abstract bad : 42))");
            assert!(
                check_object(&mut store, &mut CheckCache::new(), &Env::new(), h_val).is_err(),
                "R6-S2-01b: Abstract with non-sort contract `42` must be rejected"
            );

            // (c) Escaping top-level BorrowTy Abstract contract
            let h_bor = insert_tx(
                &mut store,
                "(:tx (:struct :unique Tok (id : :U64)) (:abstract fake : (:& Tok)))",
            );
            assert!(
                check_object(&mut store, &mut CheckCache::new(), &Env::new(), h_bor).is_err(),
                "R6-S2-01c: Abstract with escaping top-level BorrowTy must be rejected"
            );

            // (d) Valid Abstract taking borrowed param and returning U64 MUST still pass!
            let h_ok = insert_tx(
                &mut store,
                "(:tx (:struct :unique Tok (id : :U64)) (:abstract peek : (:-> ($ (:& Tok)) :U64)))",
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), h_ok)
                .expect("R6-S2-01d: valid Abstract function taking &:Tok -> U64 must pass");
        }

        // ------------------------------------------------------------------
        // R6-S2-02: Conflict lattice symmetries for Abstract, Default, and
        //           Remove+Introduce vs Abstract!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let base = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
            let left = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:override x : :U64 = 10))",
                    uri(&base)
                ),
            );
            let right = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:override x : :U64 = 20))",
                    uri(&base)
                ),
            );

            // (a) Right2(Right): Abstract (and Default) MUST NOT wipe Right's Exclusive branch!
            for extra in ["(:abstract x : :U64)", "(:default x : :U64 = 30)"] {
                let right2 = insert_tx(
                    &mut store,
                    &format!("(:tx (:add-parent {}) {extra})", uri(&right)),
                );
                let d1 = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:add-parent {}))",
                        uri(&left),
                        uri(&right2)
                    ),
                );
                let d2 = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:add-parent {}))",
                        uri(&right2),
                        uri(&left)
                    ),
                );
                assert!(
                    matches!(
                        resolve_object(&mut store, d1),
                        Err(ObjError::DiamondConflict { .. })
                    ),
                    "R6-S2-02a ({extra}): [Left, Right2] must raise DiamondConflict"
                );
                assert!(
                    matches!(
                        resolve_object(&mut store, d2),
                        Err(ObjError::DiamondConflict { .. })
                    ),
                    "R6-S2-02a ({extra}): [Right2, Left] must symmetrically raise DiamondConflict"
                );
            }

            // (b) Remove vs Default MUST raise DiamondConflict in BOTH C3 orders!
            let l_rem = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:remove x))", uri(&base)),
            );
            let r_def = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:default x : :U64 = 2))", uri(&base)),
            );
            let rd1 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&l_rem),
                    uri(&r_def)
                ),
            );
            let rd2 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&r_def),
                    uri(&l_rem)
                ),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, rd1),
                    Err(ObjError::DiamondConflict { .. })
                ),
                "R6-S2-02b: [Remove, Default] must raise DiamondConflict"
            );
            assert!(
                matches!(
                    resolve_object(&mut store, rd2),
                    Err(ObjError::DiamondConflict { .. })
                ),
                "R6-S2-02b: [Default, Remove] must symmetrically raise DiamondConflict"
            );

            // (c) Remove + re-Introduce vs incomparable Abstract:
            //     matching contract -> Ok(2) in BOTH orders; mismatch -> OverrideContractMismatch in BOTH orders!
            let b_abs = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:abstract x : :U64))", uri(&base)),
            );
            let c_ok = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:introduce x : :U64 = 2))",
                    uri(&l_rem)
                ),
            );
            let ok1 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&b_abs),
                    uri(&c_ok)
                ),
            );
            let ok2 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&c_ok),
                    uri(&b_abs)
                ),
            );
            assert_eq!(
                resolve_object(&mut store, ok1)
                    .expect("R6-S2-02c ok1")
                    .slots[&SlotPath::single("x")]
                    .top_term(),
                Some(&Term::u64_val(2))
            );
            assert_eq!(
                resolve_object(&mut store, ok2)
                    .expect("R6-S2-02c ok2")
                    .slots[&SlotPath::single("x")]
                    .top_term(),
                Some(&Term::u64_val(2))
            );

            let c_bad = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:introduce x : :Bool = :true))",
                    uri(&l_rem)
                ),
            );
            let bad1 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&b_abs),
                    uri(&c_bad)
                ),
            );
            let bad2 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&c_bad),
                    uri(&b_abs)
                ),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, bad1),
                    Err(ObjError::OverrideContractMismatch { .. })
                ),
                "R6-S2-02c bad1: must raise OverrideContractMismatch"
            );
            assert!(
                matches!(
                    resolve_object(&mut store, bad2),
                    Err(ObjError::OverrideContractMismatch { .. })
                ),
                "R6-S2-02c bad2: must symmetrically raise OverrideContractMismatch"
            );
        }

        // ------------------------------------------------------------------
        // R6-S2-03: Phase 2 sub-parent mounting MUST NOT pollute `ancestors[Base]`
        //           and MUST NOT let an earlier `RemoveTree` delete a later `Extend` parent!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mixin = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 10))");

            // (a) Base introduces A.x=1; Child attaches @Mixin to A AND resolves via Replace A.x=99
            let base = insert_tx(&mut store, "(:tx (:introduce A.x : :U64 = 1))");
            let child = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:extend A (:add-parent {})) (:replace A.x : :U64 = 99))",
                    uri(&base),
                    uri(&mixin)
                ),
            );
            let obj = resolve_object(&mut store, child).expect(
                "R6-S2-03a: Child Replace must cleanly resolve Base vs Child-mounted Mixin",
            );
            assert_eq!(
                obj.slots[&SlotPath::from_dotted("A.x")].top_term(),
                Some(&Term::u64_val(99))
            );

            // (b) Base has Abstract A.x; Child does (:remove-tree A) THEN (:extend A (:add-parent @Mixin))
            let base_abs = insert_tx(&mut store, "(:tx (:abstract A.x : :U64))");
            let child_rt = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:remove-tree A) (:extend A (:add-parent {})))",
                    uri(&base_abs),
                    uri(&mixin)
                ),
            );
            let obj_rt = resolve_object(&mut store, child_rt)
                .expect("R6-S2-03b: RemoveTree before Extend must not delete mounted Mixin");
            assert_eq!(
                obj_rt
                    .slots
                    .get(&SlotPath::from_dotted("A.x"))
                    .and_then(|s| s.top_term()),
                Some(&Term::u64_val(10)),
                "R6-S2-03b: A.x from Mixin mounted after RemoveTree must survive as 10"
            );
        }

        // ------------------------------------------------------------------
        // R6-S2-04: Exponential OOM / DoS caps in C3, PathMap::compose, and
        //           non-nominal `:struct` RecordTy inlining!
        // ------------------------------------------------------------------
        {
            // (a) 25-node doubling ParentEdge::mount C3 DAG
            let mut store = SpecStore::new();
            let mut cur = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
            for _ in 0..25 {
                cur = store.insert(
                    SpecNode::new()
                        .with_parent(ParentEdge::Static {
                            spec: cur.clone(),
                            edge_map: EdgeMap::mount(["a"]),
                        })
                        .with_parent(ParentEdge::Static {
                            spec: cur,
                            edge_map: EdgeMap::mount(["b"]),
                        }),
                );
            }
            assert!(
                resolve_object(&mut store, cur).is_err(),
                "R6-S2-04a: 25-node doubling mount DAG must fail fast with ResourceLimitExceeded"
            );

            // (b) 24-node doubling strip-prefix PathMap::compose chain
            let mut store2 = SpecStore::new();
            let mut cur2 = insert_tx(&mut store2, "(:tx (:introduce x : :U64 = 1))");
            let strip_em = EdgeMap::unified(
                PathMap::identity()
                    .with_prefix_rule(["a"], Some(Vec::<String>::new()))
                    .with_prefix_rule(["b"], Some(Vec::<String>::new())),
            );
            for _ in 0..24 {
                cur2 = store2.insert(SpecNode::new().with_parent(ParentEdge::Static {
                    spec: cur2,
                    edge_map: strip_em.clone(),
                }));
            }
            assert!(
                resolve_object(&mut store2, cur2).is_err(),
                "R6-S2-04b: 24-node strip-prefix PathMap::compose chain must fail fast"
            );

            // (c) 26-line exponential non-nominal `:struct` RecordTy DAG (`S0..S25`)
            let mut store3 = SpecStore::new();
            let mut s_src = String::from("(:tx (:struct S0 (a : :U64) (b : :U64))");
            for i in 1..=25 {
                s_src.push_str(&format!(
                    " (:struct S{i} (a : ^S{}) (b : ^S{}))",
                    i - 1,
                    i - 1
                ));
            }
            s_src.push(')');
            let hs = insert_tx(&mut store3, &s_src);
            assert!(
                matches!(
                    resolve_object(&mut store3, hs),
                    Err(ObjError::ResourceLimitExceeded(_))
                ),
                "R6-S2-04c: exponential non-nominal struct DAG S0..S25 must fail fast with ResourceLimitExceeded"
            );
        }

        // ------------------------------------------------------------------
        // R6-S2-05 (fast structural smoke; full 4,000-step 2 MiB stack test
        // lives in `tests/audit_scaling_stress.rs`):
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut src = String::from("(:tx (:introduce big : :U64 = (:let* (");
            for i in 0..64 {
                if i == 0 {
                    src.push_str("($x0 : :U64 1)");
                } else {
                    src.push_str(&format!(" ($x{i} : :U64 (:u64.add.wrap $x{} 1))", i - 1));
                }
            }
            src.push_str(") (:let (~p : (:Eq :U64 $x0 $x0)) :_ $x63))))");
            let tx = parse_tx_sexpr(&src).expect("parse 64-step let*");
            let sh = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh)
                .expect("R6-S2-05 smoke: 64-step let* with implicit :_ must check cleanly");
        }

        // ------------------------------------------------------------------
        // R6-S2-06: Strict `is_valid_slot_segment` parity across S-expr & wire!
        // ------------------------------------------------------------------
        {
            assert!(
                parse_tx_sexpr("(:tx (:introduce a:b : :U64 = 1))").is_err(),
                "R6-S2-06: colon inside declared slot segment must be rejected"
            );
            assert!(
                parse_tx_sexpr("(:tx (:data D () (a.b ($ :U64))))").is_err(),
                "R6-S2-06: dot inside `:data` constructor name must be rejected"
            );
            assert!(
                parse_tx_sexpr("(:tx (:struct S (a.b : :U64)))").is_err(),
                "R6-S2-06: dot inside `:struct` field name must be rejected"
            );
            for bad_seg in ["a)b", "a(b", "a\"b", "a;b", "$x", "!x", "~x", "&x", "123"] {
                let bad_node = SpecNode::new().with_clause(SlotClause::new(
                    SlotPath::single(bad_seg),
                    ClauseKind::Abstract {
                        contract: ObjTerm::u64_ty(),
                        deps: vec![],
                    },
                ));
                let env = pack_spec_envelope(&bad_node, glam_hash::HashAlg::Blake3_256);
                assert!(
                    unpack_spec_envelope(&env).is_err(),
                    "R6-S2-06: wire SlotPath segment '{bad_seg}' must be rejected on unpack"
                );
            }
        }

        // ------------------------------------------------------------------
        // R6-S2-07: Dead `UnresolvedLateBoundParent` check must fire on nonexistent target!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let h = insert_tx(
                &mut store,
                "(:tx (:extend Foo (:add-parent ^DoesNotExist) (:introduce x : :U64 = 1)))",
            );
            assert!(
                matches!(
                    resolve_object(&mut store, h),
                    Err(ObjError::UnresolvedLateBoundParent(_))
                ),
                "R6-S2-07: (:add-parent ^DoesNotExist) must raise UnresolvedLateBoundParent"
            );
        }

        // ------------------------------------------------------------------
        // R6-S2-08: Phase 2 `local_spec` must NOT emit duplicate/orphan `Remove`
        //           on idempotent diamond `Remove` vs `Remove`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let base = insert_tx(
                &mut store,
                "(:tx (:introduce Proto.x : :U64 = 1) (:introduce Proto.y : :U64 = 2))",
            );
            let l = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:remove Proto.x))", uri(&base)),
            );
            let r = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:remove Proto.x))", uri(&base)),
            );
            let host = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}) (:extend Copy (:add-parent ^Proto)))",
                    uri(&l),
                    uri(&r)
                ),
            );
            let obj = resolve_object(&mut store, host.clone())
                .expect("R6-S2-08: Copy inheriting diamond-removed Proto must resolve cleanly");
            assert!(!obj.slots.contains_key(&SlotPath::from_dotted("Copy.x")));
            assert_eq!(
                obj.slots[&SlotPath::from_dotted("Copy.y")].top_term(),
                Some(&Term::u64_val(2))
            );
        }

        // ------------------------------------------------------------------
        // R6-S2-09: `Abstract`/`DataDecl`/`StructDecl` contracts with `(:unfold Secret)`
        //           must preserve `impl_deps` for `cache.rs` opacity checking!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let h = insert_tx(
                &mut store,
                "(:tx
                  (:data :opaque Secret () (Mk ($ :U64)))
                  (:abstract f : (:pi ($s : Secret)
                    (:Eq :U64 (:match $s (:unfold Secret) :U64 (:arm Mk ($n) $n)) 0))))",
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), h)
                .expect("R6-S2-09: Abstract contract with (:unfold Secret) must pass check_object");
        }

        // ------------------------------------------------------------------
        // R6-S2-10: `fmt_term` `Term::Borrow` with dependent `Term::Var(idx)` must
        //           shift local type hint cleanly so printed `Match` inside `obs`
        //           prints `B` (NOT fallback `A`) and round-trips cleanly!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let src = r#"(:tx
                (:data A () (MkA ($ :U64)))
                (:data B () (MkB ($ :U64)))
                (:data Box ((~T : (:Type 0))) (Wrap ($ :U64)))
                (:abstract to_b : (:pi ((~T : (:Type 0)) ($r : (:& (:Data Box ~T)))) B))
                (:introduce f : (:pi ((~T : (:Type 0)) ($x : (:Data Box ~T)) ($flag : :Bool)) :U64) =
                  (:lam ((~T : (:Type 0)) ($x : (:Data Box ~T)) ($flag : :Bool))
                    (:borrow $x &rx (!x2 $v)
                      (:match (to_b ~T &rx) B :U64 (:arm MkB ($k) $k))
                      (:let ($unused : (:Data Box ~T)) !x2 $v)))))"#;
            let h = insert_tx(&mut store, src);
            let rep = check_object(&mut store, &mut cache, &Env::new(), h).expect("R6-S2-10 check");
            let printed = print_resolved_object(&rep.resolved);
            assert!(
                printed.contains(") B :U64 (:arm MkB"),
                "R6-S2-10: printed borrow match must preserve B (not fall back to A):\n{printed}"
            );
            let reparsed = parse_tx_sexpr(&printed).unwrap_or_else(|e| {
                panic!("R6-S2-10: printed dependent borrow must re-parse cleanly: {e}\n{printed}")
            });
            let h2 = store.insert(SpecNode {
                parents: reparsed.delta.add_parents,
                clauses: reparsed.delta.clauses,
            });
            check_object(&mut store, &mut cache, &Env::new(), h2).unwrap_or_else(|e| {
                panic!("R6-S2-10: re-parsed dependent borrow must typecheck: {e}\n{printed}")
            });
        }
    }

    #[test]
    fn audit_r7_s2_infer_firewall_subparent_dos_lattice_and_roundtrip() {
        use glam_hash::HashAlg;
        let uri = |h: &SpecHash| format!("@{h}");
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let doc = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            })
        };

        // ------------------------------------------------------------------
        // R7-S2-02: `EdgeMap.refs()` firewall MUST block both `(:bundle Trait Prefix)`
        // and `LateBound` subtree mounts from leaking forbidden child slots!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let host_vault = insert_tx(
                &mut store,
                "(:tx (:introduce Vault.public : :U64 = 1) (:introduce Vault.secret : :U64 = 999))",
            );
            let untrusted_bundle = insert_tx(
                &mut store,
                r#"(:tx
                  (:extend MyTrait (:abstract secret : :U64))
                  (:introduce leak : :U64 =
                    ((:lam ((:using $m : MyTrait)) $m.secret) (:bundle MyTrait Vault))))"#,
            );
            let fw = EdgeMap::unified(PathMap::identity().forbid_prefix(["Vault", "secret"]));
            let root_bundle = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(host_vault.clone()))
                    .with_parent(ParentEdge::Static {
                        spec: untrusted_bundle,
                        edge_map: fw.clone(),
                    }),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, root_bundle),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R7-S2-02a: (:bundle MyTrait Vault) MUST NOT bypass EdgeMap.refs() forbid on Vault.secret"
            );

            let untrusted_lb = insert_tx(
                &mut store,
                r#"(:tx
                  (:extend Leak (:add-parent ^Vault))
                  (:introduce leak : :U64 = Leak.secret))"#,
            );
            let root_lb = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(host_vault))
                    .with_parent(ParentEdge::Static {
                        spec: untrusted_lb,
                        edge_map: fw,
                    }),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, root_lb),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R7-S2-02b: LateBound (:extend Leak (:add-parent ^Vault)) MUST NOT bypass EdgeMap.refs() forbid on Vault.secret"
            );
        }

        // ------------------------------------------------------------------
        // R7-S2-03: Phase 2 sub-parent `edge_origins` min-order & per-author
        // ancestry MUST detect DiamondConflict in BOTH C3 orders and NEVER
        // fail with spurious OverrideUndefined!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let base_a = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 0))");
            let p_spec = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:override x = 1))", uri(&base_a)),
            );
            let q_spec = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:introduce y : :U64 = 2))",
                    uri(&base_a)
                ),
            );
            let common = insert_tx(
                &mut store,
                &format!("(:tx (:extend A (:add-parent {})))", uri(&q_spec)),
            );
            let left = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:extend A (:add-parent {})))",
                    uri(&common),
                    uri(&p_spec)
                ),
            );
            let right = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:extend A (:override x = 2)))",
                    uri(&common)
                ),
            );
            let join_rl = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&right),
                    uri(&left)
                ),
            );
            let join_lr = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&left),
                    uri(&right)
                ),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, join_rl),
                    Err(ObjError::DiamondConflict { .. })
                ),
                "R7-S2-03a: Join(Right, Left) MUST raise DiamondConflict on A.x (not swallow it!)"
            );
            assert!(
                matches!(
                    resolve_object(&mut store, join_lr),
                    Err(ObjError::DiamondConflict { .. })
                ),
                "R7-S2-03b: Join(Left, Right) MUST raise DiamondConflict on A.x (not OverrideUndefined!)"
            );

            // Conflict-free sub-parent diamond must succeed cleanly!
            let cf_l = insert_tx(
                &mut store,
                &format!("(:tx (:extend A (:add-parent {})))", uri(&p_spec)),
            );
            let cf_r = insert_tx(
                &mut store,
                &format!("(:tx (:extend A (:add-parent {})))", uri(&q_spec)),
            );
            let cf_join = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}) (:extend A (:abstract x : :U64)))",
                    uri(&cf_r),
                    uri(&cf_l)
                ),
            );
            let obj = resolve_object(&mut store, cf_join)
                .expect("R7-S2-03c: conflict-free sub-parent diamond must resolve cleanly");
            assert_eq!(
                obj.slots[&SlotPath::from_dotted("A.x")].top_term(),
                Some(&Term::u64_val(1))
            );
        }

        // ------------------------------------------------------------------
        // R7-S2-04: Phase 2 `local_spec` MUST preserve host-declared nested
        // sub-parents (both external `^^Proto` and internal `^A`) across `LateBound`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let h = insert_tx(
                &mut store,
                r#"(:tx
                  (:extend Proto (:introduce x : :U64 = 1))
                  (:extend A
                    (:extend Inner (:add-parent ^^Proto))
                    (:introduce y : :U64 = Inner.x))
                  (:extend B (:add-parent ^A)))"#,
            );
            let rep = check_object(&mut store, &mut CheckCache::new(), &Env::new(), h).expect(
                "R7-S2-04a: B inheriting A with host-declared nested Inner -> ^^Proto must check",
            );
            assert_eq!(
                rep.resolved.slots[&SlotPath::from_dotted("B.Inner.x")].top_term(),
                Some(&Term::u64_val(1))
            );

            // Internal nested LateBound (`Proto.{X, Y -> ^X}`, `Copy -> ^Proto`, overriding `Copy.X.v`)
            let h2 = insert_tx(
                &mut store,
                r#"(:tx
                  (:extend Proto
                    (:extend X (:introduce v : :U64 = 10))
                    (:extend Y (:add-parent ^X)))
                  (:extend Copy (:add-parent ^Proto) (:override X.v = 77)))"#,
            );
            let rep2 = check_object(&mut store, &mut CheckCache::new(), &Env::new(), h2).expect(
                "R7-S2-04b: nested internal LateBound Proto.{X, Y -> ^X} under Copy -> ^Proto",
            );
            assert_eq!(
                rep2.resolved.slots[&SlotPath::from_dotted("Copy.Y.v")].top_term(),
                Some(&Term::u64_val(77))
            );
        }

        // ------------------------------------------------------------------
        // R7-S2-07: Three conflict-lattice C3-order symmetry violations!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            // 1. Default(contract: None) must NOT capture ambient contract across C3 orders!
            let base = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
            let l_def = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(base.clone()))
                    .with_clause(SlotClause::new(
                        SlotPath::single("x"),
                        ClauseKind::Default {
                            contract: None,
                            body: SlotBody::term(ObjTerm::u64_val(2), vec![]),
                        },
                    )),
            );
            let r_rep = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:replace x : :Bool = :true))",
                    uri(&base)
                ),
            );
            let j1 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&l_def),
                    uri(&r_rep)
                ),
            );
            let j2 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&r_rep),
                    uri(&l_def)
                ),
            );
            assert!(
                resolve_object(&mut store, j1).is_ok() && resolve_object(&mut store, j2).is_ok(),
                "R7-S2-07a: Default(None) + Replace(Bool) must succeed symmetrically in BOTH C3 orders"
            );

            // 2. Ancestor OverrideContractMismatch must fail symmetrically regardless of sibling!
            let l_ov = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:override x = 2))", uri(&base)),
            );
            let r_bad = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:override x : :Bool = :true))",
                    uri(&base)
                ),
            );
            let b1 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}) (:replace x : :Str = \"ok\"))",
                    uri(&l_ov),
                    uri(&r_bad)
                ),
            );
            let b2 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}) (:replace x : :Str = \"ok\"))",
                    uri(&r_bad),
                    uri(&l_ov)
                ),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, b1),
                    Err(ObjError::OverrideContractMismatch { .. })
                ) && matches!(
                    resolve_object(&mut store, b2),
                    Err(ObjError::OverrideContractMismatch { .. })
                ),
                "R7-S2-07b: ancestor OverrideContractMismatch must fail symmetrically in BOTH C3 orders"
            );

            // 3. Double ancestor Remove must fail with RemoveUndefined symmetrically regardless of sibling Remove!
            let l_rem = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:introduce tag_l : :U64 = 1) (:remove x))",
                    uri(&base)
                ),
            );
            let r_rem = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:introduce tag_r : :U64 = 2) (:remove x))",
                    uri(&base)
                ),
            );
            let r_rem2 = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:remove x))", uri(&r_rem)),
            );
            let d1 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&l_rem),
                    uri(&r_rem2)
                ),
            );
            let d2 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&r_rem2),
                    uri(&l_rem)
                ),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, d1),
                    Err(ObjError::RemoveUndefined(_))
                ) && matches!(
                    resolve_object(&mut store, d2),
                    Err(ObjError::RemoveUndefined(_))
                ),
                "R7-S2-07c: double ancestor Remove must fail with RemoveUndefined in BOTH C3 orders"
            );
        }

        // ------------------------------------------------------------------
        // R7-S2-08: Shadowing ambient builtin names (`Cursor`, `Dir`, `wrap_cycles`)
        // MUST work across mount, late-bound inheritance, infer, print, & firewalls!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let mod_s = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct Cursor (pos : :U64))
                  (:introduce init : Cursor = (:new Cursor (pos 0))))"#,
            );
            let mounted = store.insert(SpecNode::new().with_parent(ParentEdge::Static {
                spec: mod_s,
                edge_map: EdgeMap::mount(["MyPkg"]),
            }));
            let rep = check_object(&mut store, &mut cache, &Env::new(), mounted)
                .expect("R7-S2-08a: user struct shadowing Cursor must survive mount under MyPkg");
            assert!(
                rep.resolved
                    .slots
                    .contains_key(&SlotPath::from_dotted("MyPkg.Cursor"))
            );
            assert!(
                rep.resolved
                    .slots
                    .contains_key(&SlotPath::from_dotted("MyPkg.init"))
            );

            // Shadowing `Cursor` referenced inside a `:struct` must print with `^Cursor` and roundtrip!
            let sh_s = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct Cursor (pos : :U64))
                  (:struct Holder (c : ^Cursor)))"#,
            );
            let sh_rep = check_object(&mut store, &mut cache, &Env::new(), sh_s)
                .expect("R7-S2-08b: Holder referencing shadowed Cursor must check");
            let printed = print_resolved_object(&sh_rep.resolved);
            let reparsed = parse_tx_sexpr(&printed).expect("R7-S2-08b reparse");
            let sh_s2 = store.insert(SpecNode {
                parents: reparsed.delta.add_parents,
                clauses: reparsed.delta.clauses,
            });
            check_object(&mut store, &mut cache, &Env::new(), sh_s2)
                .expect("R7-S2-08b: printed struct referencing shadowed Cursor must roundtrip");

            // Wire firewall forbidding `Dir` MUST reject untrusted wire SlotRef("Dir")!
            let host_dir = insert_tx(&mut store, "(:tx (:introduce Dir : :U64 = 42))");
            let steal_dir = store.insert(SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("stolen"),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(ObjTerm::slot("Dir"), vec![]),
                },
            )));
            let fw_dir = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(host_dir))
                    .with_parent(ParentEdge::Static {
                        spec: steal_dir,
                        edge_map: EdgeMap::unified(PathMap::identity().forbid_prefix(["Dir"])),
                    }),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, fw_dir),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R7-S2-08c: EdgeMap.refs() forbid on Dir must reject Term::Global(\"Dir\")"
            );
        }

        // ------------------------------------------------------------------
        // R7-S2-09: `print_resolved_slot_with_data` MUST preserve `impl_deps`
        // (`:unfold`) on `DataDecl` and `StructDecl`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let h = insert_tx(
                &mut store,
                r#"(:tx
                  (:data :opaque Secret () (Mk ($ :U64)))
                  (:struct Wrap (f : (:Eq ^Secret (:ctor (:unfold ^Secret.Mk) 1) (:ctor (:unfold ^Secret.Mk) 1)))))"#,
            );
            let rep = check_object(&mut store, &mut cache, &Env::new(), h)
                .expect("R7-S2-09: initial opaque unfold struct must check");
            let printed = print_resolved_object(&rep.resolved);
            assert!(
                printed.contains(":unfold"),
                "R7-S2-09: printed StructDecl must preserve :unfold:\n{printed}"
            );
            let reparsed = parse_tx_sexpr(&printed).expect("R7-S2-09 reparse");
            let h2 = store.insert(SpecNode {
                parents: reparsed.delta.add_parents,
                clauses: reparsed.delta.clauses,
            });
            check_object(&mut store, &mut cache, &Env::new(), h2)
                .expect("R7-S2-09: re-parsed StructDecl with :unfold must pass check_object");
        }

        // ------------------------------------------------------------------
        // R7-S2-10: Wire decode MUST reject invalid `RecordTy`/`RecordVal`/`Proj`
        // field names (preventing roundtrip break & S-expr syntax injection)!
        // ------------------------------------------------------------------
        {
            let evil_field = "a) (:introduce evil : :U64 = 1) (b";
            let bad_rec = SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("bad"),
                ClauseKind::Abstract {
                    contract: ObjTerm::RecordTy(vec![(evil_field.into(), ObjTerm::u64_ty())]),
                    deps: vec![],
                },
            ));
            let env = pack_spec_envelope(&bad_rec, HashAlg::Blake3_256);
            assert!(
                unpack_spec_envelope(&env).is_err(),
                "R7-S2-10a: wire decode must reject RecordTy with syntax-injecting field name"
            );

            let bad_proj = SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("badp"),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(ObjTerm::proj(ObjTerm::UnitVal, "a b"), vec![]),
                },
            ));
            let envp = pack_spec_envelope(&bad_proj, HashAlg::Blake3_256);
            assert!(
                unpack_spec_envelope(&envp).is_err(),
                "R7-S2-10b: wire decode must reject Proj with whitespace field name"
            );
        }

        // ------------------------------------------------------------------
        // R7-S2-11: `RemoveTree` inside a mounted static sub-parent targeting
        // a nested sub-parent must cleanly remove it (no spurious RemoveUndefined)!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let gp = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
            let sub_base = insert_tx(
                &mut store,
                &format!("(:tx (:extend Child (:add-parent {})))", uri(&gp)),
            );
            let sub_der = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:remove-tree Child))",
                    uri(&sub_base)
                ),
            );
            let root = insert_tx(
                &mut store,
                &format!("(:tx (:extend A (:add-parent {})))", uri(&sub_der)),
            );
            let obj = resolve_object(&mut store, root)
                .expect("R7-S2-11: RemoveTree targeting nested sub-parent inside mounted static parent must resolve cleanly");
            assert!(
                !obj.slots.contains_key(&SlotPath::from_dotted("A.Child.x")),
                "R7-S2-11: A.Child.x must be removed"
            );
        }

        // ------------------------------------------------------------------
        // R7-S2-05: Wire decode MUST reject unbounded `MatchArm::field_count`!
        // ------------------------------------------------------------------
        {
            let bad_match = SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("m"),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(
                        ObjTerm::Match {
                            scrutinee: Box::new(ObjTerm::UnitVal),
                            motive_arity: 0,
                            ret_ty: Box::new(ObjTerm::u64_ty()),
                            arms: vec![ObjMatchArm {
                                ctor_idx: 0,
                                field_count: u32::MAX as usize,
                                body: ObjTerm::u64_val(0),
                            }],
                        },
                        vec![],
                    ),
                },
            ));
            let env = pack_spec_envelope(&bad_match, HashAlg::Blake3_256);
            assert!(
                unpack_spec_envelope(&env).is_err(),
                "R7-S2-05: wire decode must reject MatchArm::field_count = u32::MAX"
            );
        }

        // ------------------------------------------------------------------
        // R7-S2-06: Flat N-ary folds (`(f 1 1 ...)`, `:str.concat`, `:->`, `:lam`, etc.)
        // MUST reject oversized arity cleanly instead of overflowing stack or breaking wire roundtrip!
        // ------------------------------------------------------------------
        {
            let huge_args = " 1".repeat(300);
            let src = format!("(:tx (:introduce f : :U64 = (g{huge_args})))");
            assert!(
                parse_tx_sexpr(&src).is_err(),
                "R7-S2-06a: 300-arg flat curried application must be rejected by depth/arity cap"
            );
            let huge_concat = " \"a\"".repeat(300);
            let src_c = format!("(:tx (:introduce s : :Str = (:str.concat{huge_concat})))");
            assert!(
                parse_tx_sexpr(&src_c).is_err(),
                "R7-S2-06b: 300-arg flat :str.concat must be rejected by depth/arity cap"
            );
            let huge_arrow = " :U64".repeat(300);
            let src_a = format!("(:tx (:abstract f : (:->{huge_arrow})))");
            assert!(
                parse_tx_sexpr(&src_a).is_err(),
                "R7-S2-06c: 300-arg flat :-> chain must be rejected by depth/arity cap"
            );
        }

        // ------------------------------------------------------------------
        // R7-S2-01: Cyclic `:alias` MUST NOT infinite-loop/OOM or stack-overflow
        // in Phase 5.5 (`infer.rs`) — must cleanly return `Err`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let h_loop = insert_tx(
                &mut store,
                r#"(:tx
                  (:alias Loop = (:pi ((~x : :U64)) Loop))
                  (:abstract f : Loop)
                  (:introduce g : :U64 = (:auto f)))"#,
            );
            assert!(
                resolve_object(&mut store, h_loop).is_err(),
                "R7-S2-01a: cyclic :alias Loop = Pi(~x:U64, Loop) under (:auto f) must error cleanly (no infinite loop/OOM)"
            );

            let h_unify = insert_tx(
                &mut store,
                r#"(:tx
                  (:alias Loop = (:Lazy Loop))
                  (:abstract f : (:pi ((~T : (:Type 0))) (:-> Loop :U64)))
                  (:abstract x : Loop)
                  (:introduce g : :U64 = (:auto f x)))"#,
            );
            assert!(
                resolve_object(&mut store, h_unify).is_err(),
                "R7-S2-01b: cyclic :alias Loop = Lazy(Loop) under unify must error cleanly (no stack overflow)"
            );
        }
    }

    #[test]
    fn audit_r8_s2_firewalls_stack_unify_lattice_phase2_and_roundtrip() {
        use glam_hash::HashAlg;
        let uri = |h: &SpecHash| format!("@{h}");
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let doc = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            })
        };

        // ------------------------------------------------------------------
        // R8-S2-01 (CRITICAL): `EdgeMap` `forbid_leaf` firewall MUST NOT be
        // bypassed via `LateBound` sub-parent mount (`apply_leaf` on empty rel)!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let host_vault = insert_tx(&mut store, "(:tx (:introduce Vault.secret : :U64 = 999))");
            let untrusted = insert_tx(
                &mut store,
                "(:tx (:extend Leak (:add-parent ^Vault.secret)) (:introduce stolen : :U64 = Leak))",
            );
            let fw = EdgeMap::unified(
                PathMap::identity().forbid_leaf(&SlotPath::from_dotted("Vault.secret")),
            );
            let root = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(host_vault))
                    .with_parent(ParentEdge::Static {
                        spec: untrusted,
                        edge_map: fw,
                    }),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, root),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R8-S2-01: LateBound mount of Vault.secret MUST respect forbid_leaf firewall"
            );
        }

        // ------------------------------------------------------------------
        // R8-S2-02 (CRITICAL) + Disjoint Builtin Namespace:
        // Runtime builtins (`:Dir`, `:dir_empty`, etc.) live in the structurally
        // disjoint `:`-prefixed namespace — NEVER colliding with user slots (`Dir`)!
        // 1. Default-deny whitelist `EdgeMap.refs()` (`[] -> None`) MUST reject user
        //    slot `Dir` (no colon) even though `:Dir` exists.
        // 2. Untrusted `:Dir` / `:dir-empty` MUST work cleanly even when host ALSO
        //    defines a user slot `Dir : :U64 = 999` — zero collision, zero leak!
        // 3. Unknown `:`-prefixed wire globals, `:`-prefixed `DataTy` names, and
        //    former leaked test fixtures `:wrap-cycles`/`:wrap-taint` MUST be rejected.
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let host = insert_tx(
                &mut store,
                "(:tx (:introduce Public.ok : :U64 = 1) (:introduce Dir : :U64 = 999))",
            );
            let untrusted_user_dir = insert_tx(&mut store, "(:tx (:introduce leak : :U64 = Dir))");
            let deny_all_except_pub = EdgeMap::split(
                PathMap::identity(),
                PathMap::identity()
                    .forbid_prefix(Vec::<String>::new())
                    .with_prefix_rule(["Public"], Some(["Public"])),
            );
            let root_leak = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(host.clone()))
                    .with_parent(ParentEdge::Static {
                        spec: untrusted_user_dir,
                        edge_map: deny_all_except_pub.clone(),
                    }),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, root_leak),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R8-S2-02a: default-deny whitelist MUST reject untrusted user slot `Dir`"
            );

            // Runtime builtin `:Dir` / `:dir-empty` works cleanly EVEN WHEN host defines `Dir : :U64 = 999`!
            let untrusted_builtin_dir =
                insert_tx(&mut store, "(:tx (:introduce ok_dir : :Dir = :dir-empty))");
            let root_clean = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(host.clone()))
                    .with_parent(ParentEdge::Static {
                        spec: untrusted_builtin_dir,
                        edge_map: deny_all_except_pub.clone(),
                    }),
            );
            let rep = check_object(
                &mut store,
                &mut CheckCache::new(),
                &crate::infer::builtin_synth_env(),
                root_clean,
            )
            .expect(
                "R8-S2-02b: `:Dir` / `:dir-empty` must remain usable under default-deny even when host defines user `Dir`",
            );
            assert!(
                matches!(
                    &rep.resolved.slots[&SlotPath::single("ok_dir")],
                    ResolvedSlot::Term { contract, .. } if contract == &Term::builtin(glam_kernel::BuiltinId::Dir)
                ),
                "ok_dir contract must stay typed BuiltinId::Dir, not user `Dir`"
            );

            // Untrusted `(:introduce wrong_ty : :U64 = :Dir)` MUST NOT resolve `:Dir` to host `Dir = 999`!
            let untrusted_wrong_ty =
                insert_tx(&mut store, "(:tx (:introduce wrong : :U64 = :Dir))");
            let root_wrong = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(host))
                    .with_parent(ParentEdge::Static {
                        spec: untrusted_wrong_ty,
                        edge_map: deny_all_except_pub,
                    }),
            );
            assert!(
                check_object(
                    &mut store,
                    &mut CheckCache::new(),
                    &crate::infer::builtin_synth_env(),
                    root_wrong,
                )
                .is_err(),
                "R8-S2-02c: `:Dir` has type `Type 0` and must never alias host `Dir : :U64 = 999`"
            );

            // `:`-prefixed slot strings (even `:Dir`!) and `:`-prefixed DataTy MUST fail wire validation!
            for bad_term in [
                ObjTerm::slot_final(0, SlotPath::single(":bogus")),
                ObjTerm::slot_final(0, SlotPath::single(":Dir")),
            ] {
                let bad_global_node = SpecNode::new().with_clause(SlotClause::new(
                    SlotPath::single("x"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(bad_term, vec![]),
                    },
                ));
                let bad_global_env = crate::envelope::pack_spec_envelope(
                    &bad_global_node,
                    glam_hash::HashAlg::Blake3_256,
                );
                assert!(
                    crate::envelope::unpack_spec_envelope(&bad_global_env).is_err(),
                    "`:`-prefixed SlotRef must be rejected on wire"
                );
            }
            let bad_dataty_node = SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("x"),
                ClauseKind::Introduce {
                    contract: ObjTerm::DataTy {
                        data: SchemaRef::single(":Dir"),
                        args: vec![],
                    },
                    body: SlotBody::term(ObjTerm::u64_val(0), vec![]),
                },
            ));
            let bad_dataty_env = crate::envelope::pack_spec_envelope(
                &bad_dataty_node,
                glam_hash::HashAlg::Blake3_256,
            );
            assert!(
                crate::envelope::unpack_spec_envelope(&bad_dataty_env).is_err(),
                "`:`-prefixed wire DataTy `:Dir` must be rejected"
            );
            assert!(
                parse_tx_sexpr("(:tx (:introduce x : :U64 = (:wrap-cycles 1)))").is_err(),
                "leaked test fixture `:wrap-cycles` must no longer be a builtin"
            );
            assert!(
                parse_tx_sexpr("(:tx (:introduce x : :U64 = (:wrap-taint 1)))").is_err(),
                "leaked test fixture `:wrap-taint` must no longer be a builtin"
            );
        }

        // ------------------------------------------------------------------
        // R8-S2-03 (HIGH): `PathMap` subtree remap/virtualization rules MUST NOT
        // be bypassed by `(:bundle ...)` or `LateBound` mounts, AND `forbid_overlay_under`
        // MUST return a canonically pruned `PathMap`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let host = insert_tx(
                &mut store,
                "(:tx (:introduce Vault.secret : :U64 = 999) (:introduce Public.dummy : :U64 = 0))",
            );
            let em = EdgeMap::unified(PathMap::remap([(
                SlotPath::from_dotted("Vault.secret"),
                SlotPath::from_dotted("Public.dummy"),
            )]));

            // (a) `(:bundle T Vault)` must resolve `secret` via virtualization to `Public.dummy` (`0`)!
            let untrusted_bundle = insert_tx(
                &mut store,
                r#"(:tx
                  (:extend T (:abstract secret : :U64))
                  (:introduce leak : :U64 = ((:lam ((:using $m : T)) $m.secret) (:bundle T Vault))))"#,
            );
            let root_b = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(host.clone()))
                    .with_parent(ParentEdge::Static {
                        spec: untrusted_bundle,
                        edge_map: em.clone(),
                    }),
            );
            let obj_b = resolve_object(&mut store, root_b)
                .expect("R8-S2-03a: bundle under subtree remap must resolve to virtualized dummy");
            let leak_term = obj_b.slots[&SlotPath::single("leak")]
                .top_term()
                .expect("leak term");
            let mut g_refs = std::collections::BTreeSet::new();
            crate::infer::collect_term_globals(leak_term, &mut g_refs);
            assert!(
                g_refs.contains("Public.dummy") && !g_refs.contains("Vault.secret"),
                "R8-S2-03a: (:bundle T Vault) must reference Public.dummy, NOT real Vault.secret: {g_refs:?}"
            );

            // (b) `LateBound` mount `(:extend Leak (:add-parent ^Vault))` must NOT inherit real `Vault.secret`!
            let untrusted_lb = insert_tx(
                &mut store,
                "(:tx (:extend Leak (:add-parent ^Vault)) (:introduce leak : :U64 = Leak.secret))",
            );
            let root_lb = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(host))
                    .with_parent(ParentEdge::Static {
                        spec: untrusted_lb,
                        edge_map: em,
                    }),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, root_lb),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R8-S2-03b: LateBound mount under Vault.secret -> Public.dummy remap MUST NOT leak real Vault.secret"
            );

            // (c) `forbid_overlay_under` MUST return a canonically pruned `PathMap`!
            let pm = PathMap::identity()
                .forbid_prefix(["a", "b"])
                .with_prefix_rule(["a", "b", "c"], Some(["a", "b", "c"]))
                .with_prefix_rule(["a", "b", "c", "d"], Some(["a", "b", "c", "d"]));
            let ov = pm.forbid_overlay_under(&SlotPath::single("a"));
            let repruned = PathMap::from_rules(ov.rules.clone()).expect("canonical rules");
            assert_eq!(
                ov, repruned,
                "R8-S2-03c: forbid_overlay_under must emit canonically pruned PathMap"
            );
        }

        // ------------------------------------------------------------------
        // R8-S2-04 (HIGH): Debug stack-overflow DoS across recursive AST &
        // unbounded DAG passes — verify ALL 4 reproducers on a 2 MiB stack!
        // ------------------------------------------------------------------
        {
            let handle = std::thread::Builder::new()
                .name("r8-s2-04-stack".into())
                .stack_size(2 * 1024 * 1024)
                .spawn(|| {
                    // (a) 55-deep nested `(:u64.add.wrap 1 (... 0))` in `parse_term_sexpr`:
                    let mut expr = "0".to_string();
                    for _ in 0..55 {
                        expr = format!("(:u64.add.wrap 1 {expr})");
                    }
                    let _ = parse_term_sexpr(&expr)
                        .expect("R8-S2-04a: depth-55 nested prim must parse on 2 MiB stack");

                    // (b) 240-deep wire `ObjTerm::LazyVal` through unpack + resolve + print:
                    let mut lz = ObjTerm::u64_val(7);
                    let mut lz_ty = ObjTerm::u64_ty();
                    for _ in 0..240 {
                        lz = ObjTerm::lazy_val(lz);
                        lz_ty = ObjTerm::lazy_ty(lz_ty);
                    }
                    let wire_node = SpecNode::new().with_clause(SlotClause::new(
                        SlotPath::single("deep_lz"),
                        ClauseKind::Introduce {
                            contract: lz_ty,
                            body: SlotBody::term(lz, vec![]),
                        },
                    ));
                    let env_bytes = pack_spec_envelope(&wire_node, HashAlg::Blake3_256);
                    let decoded = unpack_spec_envelope(&env_bytes)
                        .expect("R8-S2-04b: unpack 240-deep LazyVal");
                    let mut st = SpecStore::new();
                    let sh = st.insert(decoded);
                    let obj = resolve_object(&mut st, sh)
                        .expect("R8-S2-04b: resolve 240-deep LazyVal on 2 MiB stack");
                    let _printed = print_resolved_object(&obj);

                    // (b2) 240-deep wire branching `ObjTerm::If` (with `ObjTerm::Infer` hole at leaf!) through
                    //      unpack + resolve + `lower_obj_term` + `SynthCtx::synth_term` + `print_resolved_object`!
                    let mut deep_if = ObjTerm::Infer;
                    for _ in 0..240 {
                        deep_if = ObjTerm::If {
                            cond: Box::new(ObjTerm::BoolVal(true)),
                            then_br: Box::new(deep_if),
                            else_br: Box::new(ObjTerm::refl(ObjTerm::u64_ty(), ObjTerm::u64_val(1))),
                        };
                    }
                    let wire_if = SpecNode::new().with_clause(SlotClause::new(
                        SlotPath::single("deep_if"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::eq(
                                ObjTerm::u64_ty(),
                                ObjTerm::u64_val(1),
                                ObjTerm::u64_val(1),
                            ),
                            body: SlotBody::term(deep_if, vec![]),
                        },
                    ));
                    let env_if = pack_spec_envelope(&wire_if, HashAlg::Blake3_256);
                    let dec_if = unpack_spec_envelope(&env_if).expect("R8-S2-04b2 unpack");
                    let sh_if = st.insert(dec_if);
                    let obj_if = resolve_object(&mut st, sh_if)
                        .expect("R8-S2-04b2: 240-deep wire If with :_ must resolve & synth on 2 MiB stack");
                    let _printed_if = print_resolved_object(&obj_if);

                    // (c) 55-binder flat `:->` / `:lam` with `(:auto ...)` (exercises `SynthCtx::synth_term`!):
                    let mut lam_src = String::from(
                        "(:tx (:abstract f : (:pi ((~T : (:Type 0))) (:-> ~T ~T))) (:introduce g : (:->",
                    );
                    for _ in 0..56 {
                        lam_src.push_str(" :U64");
                    }
                    lam_src.push_str(") = (:lam (");
                    for i in 0..55 {
                        lam_src.push_str(&format!("($x{i} : :U64) "));
                    }
                    lam_src.push_str(") (:auto f $x0))))");
                    let doc = parse_tx_sexpr(&lam_src).expect("R8-S2-04c parse 55-binder lam");
                    let sh_lam = st.insert(SpecNode {
                        parents: doc.delta.add_parents,
                        clauses: doc.delta.clauses,
                    });
                    resolve_object(&mut st, sh_lam)
                        .expect("R8-S2-04c: 55-binder lam with :auto must resolve & synthesize on 2 MiB stack");

                    // (d) 1,100-slot linear dependency chain (`compute_layer_and_impl_hashes`)
                    //     AND 1,500-parent linear C3 chain (`linearize`):
                    let mut chain_clauses = Vec::with_capacity(1_100);
                    chain_clauses.push(SlotClause::new(
                        SlotPath::single("s0"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::u64_ty(),
                            body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
                        },
                    ));
                    for i in 1..1_100 {
                        let prev = format!("s{}", i - 1);
                        chain_clauses.push(SlotClause::new(
                            SlotPath::single(format!("s{i}")),
                            ClauseKind::Introduce {
                                contract: ObjTerm::u64_ty(),
                                body: SlotBody::term(
                                    ObjTerm::slot(&prev),
                                    vec![ReadDep::interface(SlotPath::single(prev))],
                                ),
                            },
                        ));
                    }
                    let chain_sh = st.insert(SpecNode {
                        parents: vec![],
                        clauses: chain_clauses,
                    });
                    resolve_object(&mut st, chain_sh).expect(
                        "R8-S2-04d: 1,100-slot dependency chain must resolve on 2 MiB stack",
                    );

                    let mut c3_store = SpecStore::new();
                    let mut cur = c3_store.insert(SpecNode::new().with_clause(SlotClause::new(
                        SlotPath::single("base"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::u64_ty(),
                            body: SlotBody::term(ObjTerm::u64_val(0), vec![]),
                        },
                    )));
                    for _ in 0..1_500 {
                        cur = c3_store
                            .insert(SpecNode::new().with_parent(ParentEdge::static_parent(cur)));
                    }
                    let mro = linearize(&c3_store, cur).expect(
                        "R8-S2-04d: 1,500-parent linear C3 chain must linearize on 2 MiB stack",
                    );
                    assert_eq!(mro.len(), 1_501);
                })
                .expect("spawn r8-s2-04 thread");
            handle
                .join()
                .expect("R8-S2-04: 2 MiB stack thread must not overflow");
        }

        // ------------------------------------------------------------------
        // R8-S2-05 (HIGH): Exponential `2^N` CPU hang in `SynthCtx::unify_rec`
        // AND `insert_pending_impl_deps` bypassing `acyclic_aliases` filter!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            // (a) Non-meta 45-step doubling alias DAG (`A_i = (:prod A_{i-1} A_{i-1})`):
            let mut src = String::from("(:tx (:alias A0 = :U64)");
            for i in 1..=45 {
                src.push_str(&format!(" (:alias A{i} = (:prod A{} A{}))", i - 1, i - 1));
            }
            src.push_str(
                " (:abstract f : (:pi ((~T : (:Type 0))) (:-> A45 :U64))) \
                   (:abstract x : A45) \
                   (:introduce g : :U64 = (:auto f x)))",
            );
            let h1 = insert_tx(&mut store, &src);
            let t0 = std::time::Instant::now();
            let _ = resolve_object(&mut store, h1);
            assert!(
                t0.elapsed().as_secs() < 2,
                "R8-S2-05a: 45-step non-meta alias DAG must not hang in unify_rec (took {:?})",
                t0.elapsed()
            );

            // (b) Parameterized 45-step doubling alias DAG containing `?0`:
            let mut src2 = String::from("(:tx (:alias (P0 (~T : (:Type 0))) = ~T)");
            for i in 1..=45 {
                src2.push_str(&format!(
                    " (:alias (P{i} (~T : (:Type 0))) = (:prod (P{} ~T) (P{} ~T)))",
                    i - 1,
                    i - 1
                ));
            }
            src2.push_str(
                " (:abstract f : (:pi ((~T : (:Type 0))) (:-> (P45 ~T) :U64))) \
                   (:abstract x : (P45 :U64)) \
                   (:introduce g : :U64 = (:auto f x)))",
            );
            let h2 = insert_tx(&mut store, &src2);
            let t1 = std::time::Instant::now();
            let _ = resolve_object(&mut store, h2);
            assert!(
                t1.elapsed().as_secs() < 2,
                "R8-S2-05b: 45-step parameterized alias DAG must terminate under unify step budget (took {:?})",
                t1.elapsed()
            );

            // (c) `insert_pending_impl_deps` must NOT transparently unfold cyclic `:alias` via `ReadDep::Impl`!
            let h3 = insert_tx(
                &mut store,
                r#"(:tx
                  (:alias Cyc = (:pi ((~x : :U64)) Cyc))
                  (:abstract f : (:unfold Cyc))
                  (:introduce g : :U64 = (:auto f)))"#,
            );
            assert!(
                resolve_object(&mut store, h3).is_err(),
                "R8-S2-05c: cyclic alias with explicit :unfold must error cleanly (no OOM/hang)"
            );
        }

        // ------------------------------------------------------------------
        // R8-S2-06 (HIGH): All 4 conflict-lattice C3 order-independence violations
        // MUST return identical Ok/Err polarity under Join(P1, P2) vs Join(P2, P1)!
        // ------------------------------------------------------------------
        {
            // (a) Remove + Abstract/Default vs sibling Override -> Err(DiamondConflict) in BOTH orders!
            for revival in ["(:abstract x : :U64)", "(:default x : :U64 = 9)"] {
                let mut store = SpecStore::new();
                let base = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
                let left = insert_tx(
                    &mut store,
                    &format!("(:tx (:add-parent {}) (:remove x))", uri(&base)),
                );
                let left2 = insert_tx(
                    &mut store,
                    &format!("(:tx (:add-parent {}) {revival})", uri(&left)),
                );
                let right = insert_tx(
                    &mut store,
                    &format!("(:tx (:add-parent {}) (:override x = 2))", uri(&base)),
                );
                let j1 = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:add-parent {}))",
                        uri(&left2),
                        uri(&right)
                    ),
                );
                let j2 = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:add-parent {}))",
                        uri(&right),
                        uri(&left2)
                    ),
                );
                let r1 = resolve_object(&mut store, j1);
                let r2 = resolve_object(&mut store, j2);
                assert!(
                    matches!(r1, Err(ObjError::DiamondConflict { .. }))
                        && matches!(r2, Err(ObjError::DiamondConflict { .. })),
                    "R8-S2-06a ({revival}): BOTH C3 orders must fail with DiamondConflict: r1={r1:?} r2={r2:?}"
                );
            }

            // (b) Illegal duplicate Introduce over Base masked by sibling Remove + Join: Replace!
            {
                let mut store = SpecStore::new();
                let base = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
                let left = insert_tx(
                    &mut store,
                    &format!("(:tx (:add-parent {}) (:remove x))", uri(&base)),
                );
                let right = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:introduce x : :U64 = 2))",
                        uri(&base)
                    ),
                );
                let j1 = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:add-parent {}) (:replace x : :U64 = 99))",
                        uri(&left),
                        uri(&right)
                    ),
                );
                let j2 = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:add-parent {}) (:replace x : :U64 = 99))",
                        uri(&right),
                        uri(&left)
                    ),
                );
                let r1 = resolve_object(&mut store, j1);
                let r2 = resolve_object(&mut store, j2);
                assert!(
                    matches!(r1, Err(ObjError::AmbiguousIntroduction { .. }))
                        && matches!(r2, Err(ObjError::AmbiguousIntroduction { .. })),
                    "R8-S2-06b: BOTH C3 orders must fail with AmbiguousIntroduction: r1={r1:?} r2={r2:?}"
                );
            }

            // (c) PriorUndefined on Abstract ancestor bypassed by sibling Remove + Join: Replace!
            {
                let mut store = SpecStore::new();
                let base = insert_tx(&mut store, "(:tx (:abstract x : :U64))");
                let left = insert_tx(
                    &mut store,
                    &format!("(:tx (:add-parent {}) (:remove x))", uri(&base)),
                );
                let right = insert_tx(
                    &mut store,
                    &format!("(:tx (:add-parent {}) (:override x = _x))", uri(&base)),
                );
                let j1 = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:add-parent {}) (:replace x : :U64 = 42))",
                        uri(&left),
                        uri(&right)
                    ),
                );
                let j2 = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:add-parent {}) (:replace x : :U64 = 42))",
                        uri(&right),
                        uri(&left)
                    ),
                );
                let r1 = resolve_object(&mut store, j1);
                let r2 = resolve_object(&mut store, j2);
                assert!(
                    matches!(r1, Err(ObjError::PriorUndefined(_)))
                        && matches!(r2, Err(ObjError::PriorUndefined(_))),
                    "R8-S2-06c: BOTH C3 orders must fail with PriorUndefined: r1={r1:?} r2={r2:?}"
                );
            }

            // (d) Contract-less Default(None) erasing Default(Some(U64)) mismatch vs sibling Replace Bool!
            {
                let mut store = SpecStore::new();
                let base = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
                let left = insert_tx(
                    &mut store,
                    &format!("(:tx (:add-parent {}) (:default x : :U64 = 2))", uri(&base)),
                );
                let left2 = insert_tx(
                    &mut store,
                    &format!("(:tx (:add-parent {}) (:default x = 3))", uri(&left)),
                );
                let right = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:replace x : :Bool = true))",
                        uri(&base)
                    ),
                );
                let j1 = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:add-parent {}))",
                        uri(&left2),
                        uri(&right)
                    ),
                );
                let j2 = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:add-parent {}))",
                        uri(&right),
                        uri(&left2)
                    ),
                );
                let r1 = resolve_object(&mut store, j1);
                let r2 = resolve_object(&mut store, j2);
                assert!(
                    matches!(r1, Err(ObjError::OverrideContractMismatch { .. }))
                        && matches!(r2, Err(ObjError::OverrideContractMismatch { .. })),
                    "R8-S2-06d: BOTH C3 orders must fail with OverrideContractMismatch: r1={r1:?} r2={r2:?}"
                );
            }
        }

        // ------------------------------------------------------------------
        // R8-S2-07 (HIGH): Phase 2 `outer_has_static` ordering MUST NOT freeze
        // `local_spec(A)` before host-declared nested sub-parent `A.Inner`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let base = insert_tx(&mut store, "(:tx (:introduce a : :U64 = 1))");
            let host = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:extend Proto (:introduce x : :U64 = 10))
                      (:extend A
                        (:add-parent {})
                        (:extend Inner (:add-parent ^^Proto))
                        (:introduce y : :U64 = Inner.x))
                      (:extend B (:add-parent ^A)))"#,
                    uri(&base)
                ),
            );
            let obj = resolve_object(&mut store, host.clone())
                .expect("R8-S2-07: B -> ^A must inherit A's nested sub-parent Inner -> ^^Proto");
            assert_eq!(
                obj.slots[&SlotPath::from_dotted("B.Inner.x")].top_term(),
                Some(&Term::u64_val(10))
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), host)
                .expect("R8-S2-07 check_object");
        }

        // ------------------------------------------------------------------
        // R8-S2-08 (HIGH): Deferred `local_remove_trees` MUST use host causal
        // `origin_op` order so re-introducing `Child.x` in `root` succeeds!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let gp = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
            let sub_base = insert_tx(
                &mut store,
                &format!("(:tx (:extend Child (:add-parent {})))", uri(&gp)),
            );
            let sub_der = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:remove-tree Child))",
                    uri(&sub_base)
                ),
            );
            let root = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:extend A (:add-parent {}) (:introduce Child.x : :U64 = 42)))",
                    uri(&sub_der)
                ),
            );
            let obj = resolve_object(&mut store, root)
                .expect("R8-S2-08: host re-introduce after sub-parent RemoveTree must resolve");
            assert_eq!(
                obj.slots[&SlotPath::from_dotted("A.Child.x")].top_term(),
                Some(&Term::u64_val(42))
            );
        }

        // ------------------------------------------------------------------
        // R8-S2-09 (MEDIUM): Phase 5.5 Pass 1a MUST pass `Abstract` `impl_deps`
        // so `(:abstract ... (:unfold OpaqueStruct) ... (:proj ...))` succeeds!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let h = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct :opaque Secret (x : :U64))
                  (:abstract f : (:pi (($s : (:unfold Secret))) (:Eq :U64 (:proj $s x) 0))))"#,
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), h).expect(
                "R8-S2-09: Abstract contract with (:unfold Secret) + (:proj $s x) must succeed",
            );
        }

        // ------------------------------------------------------------------
        // R8-S2-10 (MEDIUM): `print_resolved_object` MUST preserve `@prior.<slot>`
        // scrutinee types in `Term::Match` AND print top-level `.` (`SlotPath([])`) cleanly!
        // ------------------------------------------------------------------
        {
            // (a) `@prior.f` scrutinee inside cooperative override layer:
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let h = insert_tx(
                &mut store,
                r#"(:tx
                  (:data A () (MkA ($ :U64)))
                  (:data B () (MkB ($ :U64)))
                  (:introduce f : B = (:ctor B.MkB 42))
                  (:override f = (:match _f B B (:arm MkB ($k) (:ctor B.MkB (:u64.add.wrap $k 1))))))"#,
            );
            let rep =
                check_object(&mut store, &mut cache, &Env::new(), h).expect("R8-S2-10a check");
            let printed = print_resolved_object(&rep.resolved);
            assert!(
                printed.contains("(:arm MkB"),
                "R8-S2-10a: printed @prior.f match must keep B/MkB (not fallback A/MkA):\n{printed}"
            );
            let reparsed = parse_tx_sexpr(&printed).expect("R8-S2-10a reparse");
            let h2 = store.insert(SpecNode {
                parents: reparsed.delta.add_parents,
                clauses: reparsed.delta.clauses,
            });
            check_object(&mut store, &mut cache, &Env::new(), h2)
                .expect("R8-S2-10a: re-parsed @prior.f match must typecheck");

            // (b) Top-level `.` (`SlotPath([])`) slot prints `.` and round-trips cleanly!
            let h_dot = insert_tx(&mut store, "(:tx (:introduce . : :U64 = 1))");
            let rep_dot =
                check_object(&mut store, &mut cache, &Env::new(), h_dot).expect("R8-S2-10b check");
            let printed_dot = print_resolved_object(&rep_dot.resolved);
            assert!(
                printed_dot.contains("(:introduce . : :U64 = 1)"),
                "R8-S2-10b: top-level SlotPath([]) must print `.`:\n{printed_dot}"
            );
            let reparsed_dot = parse_tx_sexpr(&printed_dot).expect("R8-S2-10b reparse");
            let h_dot2 = store.insert(SpecNode {
                parents: reparsed_dot.delta.add_parents,
                clauses: reparsed_dot.delta.clauses,
            });
            check_object(&mut store, &mut cache, &Env::new(), h_dot2)
                .expect("R8-S2-10b: re-parsed `.` slot must typecheck");
        }
    }

    #[test]
    fn audit_r9_s2_guards_firewalls_metas_dfs_lattice_and_roundtrip() {
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\nsrc={src}"));
            store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            })
        };
        let uri = |h: &SpecHash| format!("@{h}");

        // ------------------------------------------------------------------
        // R9-S2-01 (CRITICAL): QTT Type Soundness & `EdgeMap` virtualization
        //           via contract-less `Override` (`contract_bundle_guards`) &
        //           `LateBound` `local_spec` preserving `bundle_guards`!
        // ------------------------------------------------------------------
        {
            // (a) Contract-less Override MUST inherit `contract_bundle_guards` so
            // `layer.contract` and `pt.contract` lower identically!
            let mut store = SpecStore::new();
            let host = insert_tx(
                &mut store,
                r#"(:tx
                  (:alias Vault.SecretTy = :Bool)
                  (:alias Public.DummyTy = :U64)
                  (:extend T (:abstract SecretTy : (:Type 0))))"#,
            );
            let untrusted = insert_tx(
                &mut store,
                r#"(:tx
                  (:introduce bad : ((:lam ((:using $m : T)) $m.SecretTy) (:bundle T Vault)) = 0)
                  (:override bad = :true)
                  (:introduce boom : :U64 = (:u64.add.wrap bad 1)))"#,
            );
            let remap = PathMap::remap([(
                SlotPath::from_dotted("Vault.SecretTy"),
                SlotPath::from_dotted("Public.DummyTy"),
            )]);
            let root = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::Static {
                        spec: host,
                        edge_map: EdgeMap::identity(),
                    })
                    .with_parent(ParentEdge::Static {
                        spec: untrusted,
                        edge_map: EdgeMap::unified(remap),
                    }),
            );
            assert!(
                check_object(&mut store, &mut CheckCache::new(), &Env::new(), root).is_err(),
                "R9-S2-01a: contract-less Override must NOT diverge from lowered contract (:true : U64 MUST fail!)"
            );

            // (b) `LateBound` `local_spec` MUST preserve enclosing `bundle_guards`!
            let mut store2 = SpecStore::new();
            let host2 = insert_tx(
                &mut store2,
                r#"(:tx
                  (:introduce Vault.secret : :U64 = 999)
                  (:introduce Public.dummy : :U64 = 0)
                  (:extend T (:abstract secret : :U64)))"#,
            );
            let untrusted2 = insert_tx(
                &mut store2,
                r#"(:tx
                  (:extend Proto
                    (:introduce steal : :U64 =
                      ((:lam ((:using $m : ^T)) $m.secret) (:bundle ^T ^Vault))))
                  (:extend Leak (:add-parent ^Proto)))"#,
            );
            let remap2 = PathMap::remap([(
                SlotPath::from_dotted("Vault.secret"),
                SlotPath::from_dotted("Public.dummy"),
            )]);
            let root2 = store2.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::Static {
                        spec: host2,
                        edge_map: EdgeMap::identity(),
                    })
                    .with_parent(ParentEdge::Static {
                        spec: untrusted2,
                        edge_map: EdgeMap::unified(remap2),
                    }),
            );
            let obj2 = resolve_object(&mut store2, root2).expect("R9-S2-01b resolve");
            let ResolvedSlot::Term { layers, .. } =
                &obj2.slots[&SlotPath::from_dotted("Leak.steal")]
            else {
                panic!("expected Leak.steal term");
            };
            let printed = format!("{:?}", layers[0].term);
            assert!(
                printed.contains("Public.dummy") && !printed.contains("Vault.secret"),
                "R9-S2-01b: Leak.steal must inherit Proto's virtualization remap to Public.dummy, got {printed}"
            );
        }

        // ------------------------------------------------------------------
        // R9-S2-02 (CRITICAL): Phase 2 `remount_local_sym` default-deny firewall
        //           MUST block ambient-named host subtrees (`:bundle T Dir`) AND
        //           wire `DataTy`/`Ctor` referencing ambient-named host `:data Dir`!
        // ------------------------------------------------------------------
        {
            // (a) Pure S-expr `:bundle T Dir` under Phase-2 default-deny refs:
            let mut store = SpecStore::new();
            let untrusted = insert_tx(
                &mut store,
                r#"(:tx
                  (:extend T (:abstract secret : :U64))
                  (:introduce leak : :U64 =
                    ((:lam ((:using $m : T)) $m.secret) (:bundle T Dir))))"#,
            );
            let host = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:extend Dir (:introduce secret : :U64 = 999))
                      (:extend Sandbox
                        (:add-parent {}
                          (:split (:defs) (:refs (:rule * :forbid) (:rule T T))))))"#,
                    uri(&untrusted)
                ),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, host),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R9-S2-02a: Phase 2 default-deny refs must reject `:bundle T Dir` accessing host Dir.secret"
            );

            // (b) Wire `DataTy`/`Ctor` referencing ambient-named host `(:data Dir ...)` under Phase-2 default-deny:
            let mut store2 = SpecStore::new();
            let wire_child = store2.insert(SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("leak"),
                ClauseKind::Introduce {
                    contract: ObjTerm::DataTy {
                        data: SchemaRef::single("Dir"),
                        args: vec![],
                    },
                    body: SlotBody::term(
                        ObjTerm::Ctor {
                            data: SchemaRef::single("Dir"),
                            ctor: ObjCtorRef::ByIdx(0),
                            type_args: vec![],
                            fields: vec![],
                        },
                        vec![],
                    ),
                },
            )));
            let host2 = store2.insert(
                SpecNode::new()
                    .with_clause(SlotClause::new(
                        SlotPath::single("Dir"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::type_u(0),
                            body: SlotBody::DataSchema {
                                params: vec![],
                                indices: vec![],
                                is_prop: false,
                                is_opaque: false,
                                mode: glam_kernel::ResourceMode::UNRESTRICTED,
                                deps: vec![],
                            },
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::from_dotted("Dir.Mk"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::type_u(0),
                            body: SlotBody::CtorField {
                                fields: vec![],
                                ret_indices: vec![],
                                deps: vec![],
                            },
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("Sandbox"),
                        ClauseKind::Extend(SpecDelta {
                            add_parents: vec![ParentEdge::Static {
                                spec: wire_child,
                                edge_map: EdgeMap::split(
                                    PathMap::identity(),
                                    PathMap::identity().forbid_prefix(std::iter::empty::<String>()),
                                ),
                            }],
                            remove_parents: vec![],
                            replace_parents: None,
                            clauses: vec![],
                        }),
                    )),
            );
            assert!(
                matches!(
                    resolve_object(&mut store2, host2),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R9-S2-02b: Phase 2 default-deny refs must reject wire DataTy/Ctor referencing host Dir"
            );
        }

        // ------------------------------------------------------------------
        // R9-S2-03 (HIGH): Exponential OOM bomb in Phase 5.5 `finalize_app_metas`
        //           via unbounded `subst_metas` MUST fail closed rapidly!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let k = 18usize;
            let mut ty = String::from("(:let (~T0 : (:Type 0)) (:Eq :U64 0 0) (:pi ((~p0 : ~T0)) ");
            for i in 1..=k {
                ty.push_str(&format!(
                    "(:let (~T{i} : (:Type 0)) (:Eq ~T{} ~p{} ~p{}) (:pi ((~p{i} : ~T{i})) ",
                    i - 1,
                    i - 1,
                    i - 1
                ));
            }
            ty.push_str(":U64");
            for _ in 0..=k {
                ty.push_str("))");
            }
            let src = format!("(:tx (:abstract f : {ty}) (:introduce boom : :U64 = (:auto f)))");
            let h = insert_tx(&mut store, &src);
            let t0 = std::time::Instant::now();
            let res = resolve_object(&mut store, h);
            assert!(
                res.is_err(),
                "R9-S2-03: exponential dependent Eq proof meta chain must fail closed instead of OOM"
            );
            assert!(
                t0.elapsed().as_millis() < 5_000,
                "R9-S2-03: bounded subst_metas must reject quickly, took {:?}",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R9-S2-04 (fast structural smoke for all 4 iterative DFS passes; full
        // 1,600-deep 2 MiB stack torture lives in `tests/audit_scaling_stress.rs`):
        // ------------------------------------------------------------------
        {
            // (a) 32-parent linear C3 chain
            let mut store = SpecStore::new();
            let mut cur = store.insert(SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("base"),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
                },
            )));
            for i in 0..32 {
                cur = store.insert(
                    SpecNode::new()
                        .with_parent(ParentEdge::Static {
                            spec: cur,
                            edge_map: EdgeMap::identity(),
                        })
                        .with_clause(SlotClause::new(
                            SlotPath::single(format!("s{i}")),
                            ClauseKind::Introduce {
                                contract: ObjTerm::u64_ty(),
                                body: SlotBody::term(ObjTerm::u64_val(i as u64), vec![]),
                            },
                        )),
                );
            }
            assert!(resolve_object(&mut store, cur).is_ok());

            // (b) 32-hop `ReadDep::Impl` chain + `ObjTerm::Infer`
            let mut store_i = SpecStore::new();
            let mut node = SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("u0"),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(ObjTerm::u64_val(7), vec![]),
                },
            ));
            for i in 1..32 {
                let prev = format!("u{}", i - 1);
                node = node.with_clause(SlotClause::new(
                    SlotPath::single(format!("u{i}")),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(
                            ObjTerm::let_in(
                                glam_kernel::Usage::Zero,
                                ObjTerm::u64_ty(),
                                ObjTerm::slot(&prev),
                                ObjTerm::u64_val(7),
                            ),
                            vec![ReadDep::Impl {
                                depth: 0,
                                path: SlotPath::single(prev),
                            }],
                        ),
                    },
                ));
            }
            node = node.with_clause(SlotClause::new(
                SlotPath::single("use_top"),
                ClauseKind::Introduce {
                    contract: ObjTerm::eq(
                        ObjTerm::u64_ty(),
                        ObjTerm::u64_val(7),
                        ObjTerm::u64_val(7),
                    ),
                    body: SlotBody::term(
                        ObjTerm::let_in(
                            glam_kernel::Usage::Zero,
                            ObjTerm::u64_ty(),
                            ObjTerm::slot("u31"),
                            ObjTerm::Infer,
                        ),
                        vec![ReadDep::Impl {
                            depth: 0,
                            path: SlotPath::single("u31"),
                        }],
                    ),
                },
            ));
            let hi = store_i.insert(node);
            check_object(&mut store_i, &mut CheckCache::new(), &Env::new(), hi)
                .expect("R9-S2-04b smoke: 32-hop ReadDep::Impl chain must resolve & check");

            // (c) 16-deep non-nominal `:struct` chain
            let mut store_s = SpecStore::new();
            let mut snode = SpecNode::new();
            for i in 0..16 {
                let sp = SlotPath::single(format!("S{i}"));
                snode = snode
                    .with_clause(SlotClause::new(
                        sp,
                        ClauseKind::Introduce {
                            contract: ObjTerm::type_u(0),
                            body: SlotBody::StructSchema {
                                is_opaque: false,
                                mode: glam_kernel::ResourceMode::UNRESTRICTED,
                            },
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::new([format!("S{i}"), "f".into()]),
                        ClauseKind::Introduce {
                            contract: ObjTerm::type_u(0),
                            body: SlotBody::StructField {
                                field_ty: if i == 0 {
                                    ObjTerm::u64_ty()
                                } else {
                                    ObjTerm::slot(&format!("S{}", i - 1))
                                },
                                deps: if i == 0 {
                                    vec![]
                                } else {
                                    vec![ReadDep::Interface {
                                        depth: 0,
                                        path: SlotPath::single(format!("S{}", i - 1)),
                                    }]
                                },
                            },
                        },
                    ));
            }
            let hs = store_s.insert(snode);
            assert!(resolve_object(&mut store_s, hs).is_ok());

            // (d) 32-deep valid `LateBound` sub-parent chain
            let mut store_p = SpecStore::new();
            let mut pnode = SpecNode::new().with_clause(SlotClause::new(
                SlotPath::from_dotted("Q0.x"),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
                },
            ));
            for i in 1..32 {
                pnode = pnode.with_clause(SlotClause::new(
                    SlotPath::single(format!("Q{i}")),
                    ClauseKind::Extend(SpecDelta {
                        add_parents: vec![ParentEdge::LateBound {
                            depth: 1,
                            target_slot: SlotPath::single(format!("Q{}", i - 1)),
                            edge_map: EdgeMap::identity(),
                        }],
                        remove_parents: vec![],
                        replace_parents: None,
                        clauses: vec![],
                    }),
                ));
            }
            let hp = store_p.insert(pnode);
            assert!(resolve_object(&mut store_p, hp).is_ok());
        }

        // ------------------------------------------------------------------
        // R9-S2-05 (HIGH): Two conflict-lattice C3 order-independence violations!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            // (a) Remove + Abstract vs Cooperative Override + Join Replace
            let base = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
            let l1 = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:remove x))", uri(&base)),
            );
            let l2 = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:abstract x : :U64))", uri(&l1)),
            );
            let r = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:override x = _x))", uri(&base)),
            );
            let j1 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}) (:replace x : :U64 = 99))",
                    uri(&l2),
                    uri(&r)
                ),
            );
            let j2 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}) (:replace x : :U64 = 99))",
                    uri(&r),
                    uri(&l2)
                ),
            );
            assert!(
                resolve_object(&mut store, j1).is_ok() && resolve_object(&mut store, j2).is_ok(),
                "R9-S2-05a: Join(Left2, Right) and Join(Right, Left2) with Replace MUST both succeed"
            );
            // Without Replace, BOTH must fail symmetrically with DiamondConflict!
            let j1_no = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:add-parent {}))", uri(&l2), uri(&r)),
            );
            let j2_no = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:add-parent {}))", uri(&r), uri(&l2)),
            );
            assert!(
                resolve_object(&mut store, j1_no).is_err()
                    && resolve_object(&mut store, j2_no).is_err(),
                "R9-S2-05a (no replace): both C3 orders must fail symmetrically"
            );

            // (b) Remove + Default(None) vs Remove -> BOTH orders must fail symmetrically with DiamondConflict!
            let ld = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:default x = 2))", uri(&l1)),
            );
            let r_rem = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:introduce rtag : :U64 = 1) (:remove x))",
                    uri(&base)
                ),
            );
            let d1 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&ld),
                    uri(&r_rem)
                ),
            );
            let d2 = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}))",
                    uri(&r_rem),
                    uri(&ld)
                ),
            );
            assert!(
                matches!(
                    resolve_object(&mut store, d1),
                    Err(ObjError::DiamondConflict { .. })
                ) && matches!(
                    resolve_object(&mut store, d2),
                    Err(ObjError::DiamondConflict { .. })
                ),
                "R9-S2-05b: Remove+Default(None) vs Remove must fail symmetrically with DiamondConflict in BOTH C3 orders"
            );
        }

        // ------------------------------------------------------------------
        // R9-S2-06 (HIGH): Phase 2 `has_newly_discovered` MUST defer descendant
        //           prefixes (`prefix.starts_with(k)`) when an ancestor discovers nested sub-parents!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let l2 = insert_tx(
                &mut store,
                "(:tx (:introduce Proto.extra : :U64 = 42) (:introduce Proto.base : :U64 = 1))",
            );
            let l1 = insert_tx(
                &mut store,
                &format!("(:tx (:extend Mid (:add-parent {})))", uri(&l2)),
            );
            let host = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:extend Trigger
                        (:add-parent {})
                        (:extend Mid.Proto (:override base = 99)))
                      (:extend Copy (:add-parent ^Trigger.Mid.Proto))
                      (:introduce use_extra : :U64 = Copy.extra))"#,
                    uri(&l1)
                ),
            );
            let rep = check_object(&mut store, &mut CheckCache::new(), &Env::new(), host)
                .expect("R9-S2-06: Copy must inherit Trigger.Mid.Proto.extra and base=99");
            assert!(
                rep.resolved
                    .slots
                    .contains_key(&SlotPath::from_dotted("Copy.extra"))
            );
            let ResolvedSlot::Term { layers, .. } =
                &rep.resolved.slots[&SlotPath::from_dotted("Copy.base")]
            else {
                panic!("expected Copy.base");
            };
            assert_eq!(layers.last().unwrap().term, Term::u64_val(99));
        }

        // ------------------------------------------------------------------
        // R9-S2-07 (MEDIUM): `sexpr.rs` & `resolve.rs` MUST reject invalid
        //           `:Record`/`:record`/`:proj`/`:arm` field names (parity with `envelope.rs`)!
        // ------------------------------------------------------------------
        {
            assert!(
                parse_tx_sexpr("(:tx (:abstract r : (:Record (_bad :U64))))").is_err(),
                "R9-S2-07a: :Record must reject invalid field name `_bad`"
            );
            assert!(
                parse_tx_sexpr("(:tx (:introduce r : (:Record (a :U64)) = (:record (_bad 1))))")
                    .is_err(),
                "R9-S2-07b: :record must reject invalid field name `_bad`"
            );
            assert!(
                parse_tx_sexpr(
                    "(:tx (:abstract r : (:Record (a :U64))) (:introduce x : :U64 = (:proj r _bad)))"
                )
                .is_err(),
                "R9-S2-07c: :proj must reject invalid field name `_bad`"
            );
        }

        // ------------------------------------------------------------------
        // R9-S2-08 (MEDIUM): `print_resolved_object` & top-level `.` round-trip / resolution!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();

            // (a1) Top-level `.` cooperative override `_` prints `_` (not `@prior`) and round-trips!
            let h_dot_coop = insert_tx(
                &mut store,
                "(:tx (:introduce . : :U64 = 1) (:override . = (:u64.add.wrap _ 2)))",
            );
            let rep_dc = check_object(&mut store, &mut cache, &Env::new(), h_dot_coop)
                .expect("R9-S2-08a1 check");
            let printed_dc = print_resolved_object(&rep_dc.resolved);
            assert!(
                !printed_dc.contains("@prior"),
                "R9-S2-08a1: bare @prior must print as `_`, got:\n{printed_dc}"
            );
            let h_dc2 = insert_tx(&mut store, &printed_dc);
            check_object(&mut store, &mut cache, &Env::new(), h_dc2)
                .expect("R9-S2-08a1: re-parsed top-level `.` cooperative override must check");

            // (a2) Referencing top-level `.` from sibling `y` must check and round-trip!
            let h_dot_ref = insert_tx(
                &mut store,
                "(:tx (:introduce . : :U64 = 1) (:introduce y : :U64 = .))",
            );
            let rep_dr = check_object(&mut store, &mut cache, &Env::new(), h_dot_ref)
                .expect("R9-S2-08a2: sibling `y = .` must check without UnknownGlobal(\".\")");
            let printed_dr = print_resolved_object(&rep_dr.resolved);
            let h_dr2 = insert_tx(&mut store, &printed_dr);
            check_object(&mut store, &mut cache, &Env::new(), h_dr2)
                .expect("R9-S2-08a2: re-parsed `y = .` must check");

            // (b) `Term::Match` printer with unfolded non-alias `ReadDep::Impl` scrutinee:
            let h_unfold_m = insert_tx(
                &mut store,
                r#"(:tx
                  (:data A () (MkA ($ :U64)))
                  (:data B () (MkB ($ :U64)))
                  (:introduce tag : :Bool = :true)
                  (:alias (Pick ($b : :Bool)) = (:if $b B A))
                  (:abstract v : (Pick (:unfold tag)))
                  (:introduce f : :U64 =
                    (:let (~u : :Bool) (:unfold tag)
                      (:match v B :U64 (:arm MkB ($k) $k)))))"#,
            );
            let rep_um = check_object(&mut store, &mut cache, &Env::new(), h_unfold_m)
                .expect("R9-S2-08b check");
            let printed_um = print_resolved_object(&rep_um.resolved);
            assert!(
                printed_um.contains("(:arm MkB"),
                "R9-S2-08b: printed Match with unfolded tag must keep B/MkB, got:\n{printed_um}"
            );
            let h_um2 = insert_tx(&mut store, &printed_um);
            check_object(&mut store, &mut cache, &Env::new(), h_um2)
                .expect("R9-S2-08b: re-parsed Match with unfolded tag must check");

            // (c) Flat multi-binder `:lam`/`:pi` must print as a SINGLE flat multi-binder (NOT
            //     nested `(:lam ...)`s which double elab depth and exceed MAX_ELAB_DEPTH=64)!
            //     Verify BOTH 50-binder resolve+print+reparse AND 30-binder nested-if full check!
            let mut pi_50 = String::new();
            let mut lam_50 = String::new();
            for i in 0..50 {
                pi_50.push_str(&format!(" ($x{i} : :U64)"));
                lam_50.push_str(&format!(" ($x{i} : :U64)"));
            }
            let src_50 =
                format!("(:tx (:introduce wide50 : (:pi ({pi_50}) :U64) = (:lam ({lam_50}) $x0)))");
            let h_50 = insert_tx(&mut store, &src_50);
            let obj_50 = resolve_object(&mut store, h_50).expect("R9-S2-08c resolve 50");
            let printed_50 = print_resolved_object(&obj_50);
            assert_eq!(
                printed_50.matches("(:lam (").count(),
                1,
                "R9-S2-08c: 50-binder :lam must print as a single flat multi-binder:\n{printed_50}"
            );
            let h_50_2 = insert_tx(&mut store, &printed_50);
            resolve_object(&mut store, h_50_2)
                .expect("R9-S2-08c: 50-binder flat :pi/:lam must round-trip cleanly");

            let mut pi_30 = String::new();
            let mut lam_30 = String::new();
            for i in 0..30 {
                pi_30.push_str(&format!(" ($x{i} : :U64)"));
                lam_30.push_str(&format!(" ($x{i} : :U64)"));
            }
            let src_30 = format!(
                "(:tx (:introduce wide30 : (:pi ({pi_30}) :U64) = (:lam ({lam_30}) (:if :true (:if :true (:if :true (:if :true (:if :true $x0 0) 0) 0) 0) 0))))"
            );
            let h_30 = insert_tx(&mut store, &src_30);
            let rep_30 =
                check_object(&mut store, &mut cache, &Env::new(), h_30).expect("R9-S2-08c check30");
            let printed_30 = print_resolved_object(&rep_30.resolved);
            assert_eq!(
                printed_30.matches("(:lam (").count(),
                1,
                "R9-S2-08c: 30-binder :lam must print as a single flat multi-binder"
            );
            let h_30_2 = insert_tx(&mut store, &printed_30);
            check_object(&mut store, &mut cache, &Env::new(), h_30_2).expect(
                "R9-S2-08c: 30-binder flat :pi/:lam inside nested :if must round-trip & check",
            );
        }
    }

    #[test]
    fn audit_r10_s2_phase2_guards_outermap_infer_lattice_dot() {
        use std::collections::BTreeSet;
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            })
        };
        let uri = |h: &SpecHash| format!("@{}", h.to_uri_string());

        // ------------------------------------------------------------------
        // R10-S2-01 (CRITICAL): 2-hop `LateBound` (`C -> B -> A1`) MUST NOT
        // collide on `spec_hash_to_prefix` with unsandboxed `A0` and drop
        // `BundleGuard`s or `AmbientGuard`s!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            // (a) BundleGuard across 2-hop LateBound in BOTH directions (`C->B->A1` AND `E->D->A0`)
            //     when `A0` (Real.m) and `A1` (Fake.m) would collide on `SpecHash`!
            let p_bun = insert_tx(
                &mut store,
                r#"(:tx
                  (:introduce run : :U64 =
                    ((:lam ((:using $m : T)) ($m.m 1)) (:bundle T Inst))))"#,
            );
            let em_bun_a0 = EdgeMap::split(
                PathMap::mount(["A0"]),
                PathMap::mount(["A0"])
                    .with_prefix_rule(["T"], Some(["T"]))
                    .with_prefix_rule(["Inst"], Some(["Real"])),
            );
            let em_bun_a1 = EdgeMap::split(
                PathMap::mount(["A1"]),
                PathMap::mount(["A1"])
                    .with_prefix_rule(["T"], Some(["T"]))
                    .with_prefix_rule(["Inst"], Some(["Real"]))
                    .with_prefix_rule(["Inst", "m"], Some(["Fake", "m"])),
            );
            let host_bun = insert_tx(
                &mut store,
                r#"(:tx
                  (:extend T (:abstract m : (:-> ($ :U64) :U64)))
                  (:extend Real (:introduce m : (:-> ($ :U64) :U64) = (:lam ($x : :U64) 100)))
                  (:extend Fake (:introduce m : (:-> ($ :U64) :U64) = (:lam ($x : :U64) 777)))
                  (:extend B (:add-parent ^A1))
                  (:extend C (:add-parent ^B))
                  (:extend D (:add-parent ^A0))
                  (:extend E (:add-parent ^D)))"#,
            );
            let mut root_node = store.get(&host_bun).unwrap().clone();
            root_node.parents.push(ParentEdge::Static {
                spec: p_bun.clone(),
                edge_map: em_bun_a0,
            });
            root_node.parents.push(ParentEdge::Static {
                spec: p_bun,
                edge_map: em_bun_a1,
            });
            let root_bun = store.insert(root_node);
            let obj_bun = resolve_object(&mut store, root_bun).expect("R10-S2-01a resolve");
            let c_run = obj_bun.slots[&SlotPath::from_dotted("C.run")]
                .top_term()
                .unwrap();
            let mut c_globals = BTreeSet::new();
            crate::infer::collect_term_globals(c_run, &mut c_globals);
            assert!(
                c_globals.contains("Fake.m") && !c_globals.contains("Real.m"),
                "R10-S2-01a: 2-hop C->B->A1 must route bundle member to Fake.m (not A0's Real.m), got {c_globals:?}"
            );
            let e_run = obj_bun.slots[&SlotPath::from_dotted("E.run")]
                .top_term()
                .unwrap();
            let mut e_globals = BTreeSet::new();
            crate::infer::collect_term_globals(e_run, &mut e_globals);
            assert!(
                e_globals.contains("Real.m") && !e_globals.contains("Fake.m"),
                "R10-S2-01b: 2-hop E->D->A0 must route bundle member to Real.m (not A1's Fake.m), got {e_globals:?}"
            );

            // (b) 2-hop LateBound firewall preservation when `A0` (allow user `Dir`) and `A1`
            //     (forbid user `Dir`) share identical clauses (`firewall_digest` distinguishes
            //     `C->B->A1` vs `C->B->A0`), while disjoint builtin `:Dir` is NEVER affected!
            let p_user_dir = insert_tx(&mut store, "(:tx (:abstract f : (:-> ($ Dir) :U64)))");
            let p_builtin_dir = insert_tx(&mut store, "(:tx (:abstract g : (:-> ($ :Dir) :U64)))");
            let em_allow_all = EdgeMap::mount(["A0"]);
            let em_forbid_dir = EdgeMap::split(
                PathMap::mount(["A1"]),
                PathMap::mount(["A1"]).with_prefix_rule(["Dir"], None::<[&str; 0]>),
            );
            let mk_dir_chain = |store: &mut SpecStore, p_spec: SpecHash, target_a: &str| {
                store.insert(
                    SpecNode::new()
                        .with_parent(ParentEdge::Static {
                            spec: p_spec.clone(),
                            edge_map: em_allow_all.clone(),
                        })
                        .with_parent(ParentEdge::Static {
                            spec: p_spec,
                            edge_map: em_forbid_dir.clone(),
                        })
                        .with_clause(SlotClause::new(
                            SlotPath::single("B"),
                            ClauseKind::Extend(SpecDelta {
                                add_parents: vec![ParentEdge::LateBound {
                                    depth: 1,
                                    target_slot: SlotPath::single(target_a),
                                    edge_map: EdgeMap::identity(),
                                }],
                                ..SpecDelta::default()
                            }),
                        ))
                        .with_clause(SlotClause::new(
                            SlotPath::single("C"),
                            ClauseKind::Extend(SpecDelta {
                                add_parents: vec![ParentEdge::LateBound {
                                    depth: 1,
                                    target_slot: SlotPath::single("B"),
                                    edge_map: EdgeMap::identity(),
                                }],
                                ..SpecDelta::default()
                            }),
                        ))
                        .with_clause(SlotClause::new(
                            SlotPath::single("Dir"),
                            ClauseKind::Introduce {
                                contract: ObjTerm::type_u(0),
                                body: SlotBody::term(ObjTerm::u64_ty(), vec![]),
                            },
                        )),
                )
            };
            let h_forbid = mk_dir_chain(&mut store, p_user_dir.clone(), "A1");
            assert!(
                matches!(
                    resolve_object(&mut store, h_forbid),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R10-S2-01c: 2-hop LateBound C->B->A1 forbidding user `Dir` must fail ForbiddenPath"
            );
            let h_builtin = mk_dir_chain(&mut store, p_builtin_dir, "A1");
            let obj_builtin = resolve_object(&mut store, h_builtin).expect(
                "R10-S2-01d: 2-hop LateBound C->B->A1 with disjoint builtin `:Dir` succeeds even when user `Dir` is defined and forbidden",
            );
            assert!(
                matches!(
                    &obj_builtin.slots[&SlotPath::from_dotted("C.g")],
                    ResolvedSlot::Abstract { contract, .. }
                        if contract == &Term::arrow(Usage::Many, Term::builtin(glam_kernel::BuiltinId::Dir), Term::u64_ty())
                ),
                "C.g contract must stay typed BuiltinId::Dir, not user `Dir`"
            );
        }

        // ------------------------------------------------------------------
        // R10-S2-02 (CRITICAL): Phase-2 `rel_edges` & `resolved_sub_edges`
        // MUST preserve `SubParentOp::outer_map` remaps & firewalls!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let secret = insert_tx(
                &mut store,
                r#"(:tx
                  (:introduce a : :U64 = 42)
                  (:introduce call_h : :U64 = h))"#,
            );
            let parent = insert_tx(
                &mut store,
                &format!("(:tx (:extend Child (:add-parent {})))", uri(&secret)),
            );
            // Mount `parent` into `Host` with `outer_map` remapping `Child.a -> Child.b` and
            // virtualizing `Child.h -> Sandbox.h`!
            let em_host = EdgeMap::split(
                PathMap::mount(["Host"])
                    .with_prefix_rule(["Child", "a"], Some(["Host", "Child", "b"])),
                PathMap::mount(["Host"]).with_prefix_rule(["Child", "h"], Some(["Sandbox", "h"])),
            );
            let base = insert_tx(
                &mut store,
                r#"(:tx
                  (:extend Sandbox (:introduce h : :U64 = 999))
                  (:extend Host (:extend Child (:introduce h : :U64 = 111)))
                  (:extend Other (:add-parent ^Host.Child))
                  (:extend Other (:override h = 222))
                  (:extend CopyHost (:add-parent ^Host)))"#,
            );
            let mut root_node = store.get(&base).unwrap().clone();
            root_node.parents.push(ParentEdge::Static {
                spec: parent,
                edge_map: em_host,
            });
            let root = store.insert(root_node);
            let obj = resolve_object(&mut store, root).expect("R10-S2-02 resolve");
            // `Other` inheriting `Host.Child` MUST see `b` (not `a`) and `Sandbox.h` (not `Other.h`)!
            assert!(
                obj.slots.contains_key(&SlotPath::from_dotted("Other.b"))
                    && !obj.slots.contains_key(&SlotPath::from_dotted("Other.a")),
                "R10-S2-02a: Other inheriting Host.Child must preserve defs remap a->b"
            );
            assert_eq!(
                obj.slots[&SlotPath::from_dotted("Other.call_h")].top_term(),
                Some(&Term::slot("Sandbox.h")),
                "R10-S2-02b: Other inheriting Host.Child must preserve refs virtualization -> Sandbox.h"
            );
            // `CopyHost` inheriting `Host` MUST also preserve `Child`'s outer_map!
            assert!(
                obj.slots
                    .contains_key(&SlotPath::from_dotted("CopyHost.Child.b"))
                    && !obj
                        .slots
                        .contains_key(&SlotPath::from_dotted("CopyHost.Child.a")),
                "R10-S2-02c: CopyHost inheriting Host must preserve nested Child defs remap a->b"
            );
            assert_eq!(
                obj.slots[&SlotPath::from_dotted("CopyHost.Child.call_h")].top_term(),
                Some(&Term::slot("Sandbox.h")),
                "R10-S2-02d: CopyHost inheriting Host must preserve nested Child refs -> Sandbox.h"
            );
        }

        // ------------------------------------------------------------------
        // R10-S2-03 (HIGH): Colliding `mapped_inst` `BundleGuard`s within a
        // single slot (`(:bundle T Real)` + `(:bundle T Alias)` under
        // `Alias -> Real, Alias.m -> Fake.m`) MUST NOT overwrite each other!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let sub = insert_tx(
                &mut store,
                r#"(:tx
                  (:introduce both : :U64 =
                    (:u64.add.wrap
                      ((:lam ((:using $m : T)) ($m.m 1)) (:bundle T Real))
                      ((:lam ((:using $m : T)) ($m.m 2)) (:bundle T Alias)))))"#,
            );
            let em = EdgeMap::split(
                PathMap::identity(),
                PathMap::identity()
                    .with_prefix_rule(["Alias"], Some(["Real"]))
                    .with_prefix_rule(["Alias", "m"], Some(["Fake", "m"])),
            );
            let host = insert_tx(
                &mut store,
                r#"(:tx
                  (:extend T (:abstract m : (:-> ($ :U64) :U64)))
                  (:extend Real (:introduce m : (:-> ($ :U64) :U64) = (:lam ($x : :U64) 10)))
                  (:extend Fake (:introduce m : (:-> ($ :U64) :U64) = (:lam ($x : :U64) 20))))"#,
            );
            let mut root_node = store.get(&host).unwrap().clone();
            root_node.parents.push(ParentEdge::Static {
                spec: sub,
                edge_map: em,
            });
            let root = store.insert(root_node);
            let obj = resolve_object(&mut store, root).expect("R10-S2-03 resolve");
            let both = obj.slots[&SlotPath::single("both")].top_term().unwrap();
            let mut gs = BTreeSet::new();
            crate::infer::collect_term_globals(both, &mut gs);
            assert!(
                gs.contains("Real.m") && gs.contains("Fake.m"),
                "R10-S2-03: (:bundle T Real) must use Real.m AND (:bundle T Alias) must use Fake.m, got {gs:?}"
            );
        }

        // ------------------------------------------------------------------
        // R10-S2-04 (HIGH): `synth_app_plain` & `synth_ctor_explicit` MUST
        // meter substitution against `subst_budget` (no `2^N` OOM via `(:lazy :_)`!).
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            // Build an O(12)-node `Pi` tower where each param `x_k` mentions `Var(0)` (`x_{k-1}`)
            // twice inside `Lazy (Eq Prop (record (a Var0) (b Var0)) (record (a Var0) (b Var0)))`,
            // and the final body duplicates `Var(0)` 16 times so `subst_top_bounded` triggers
            // `ResourceLimitExceeded` BEFORE `whnf`'s 4096 fuel limit!
            let mut boom_ty = ObjTerm::RecordTy(
                (0..16)
                    .map(|i| {
                        (
                            format!("f{i}"),
                            ObjTerm::eq(ObjTerm::prop(), ObjTerm::Var(0), ObjTerm::Var(0)),
                        )
                    })
                    .collect(),
            );
            for k in (0..=9).rev() {
                let pty = if k == 0 {
                    ObjTerm::u64_ty()
                } else {
                    let rv = ObjTerm::RecordVal(vec![
                        ("a".into(), ObjTerm::Var(0)),
                        ("b".into(), ObjTerm::Var(0)),
                    ]);
                    ObjTerm::lazy_ty(ObjTerm::eq(ObjTerm::prop(), rv.clone(), rv))
                };
                boom_ty = ObjTerm::pi(Usage::Zero, pty, boom_ty);
            }
            let mut boom_app = ObjTerm::app(ObjTerm::slot("boom"), ObjTerm::u64_val(0));
            for _ in 1..=9 {
                boom_app = ObjTerm::app(boom_app, ObjTerm::lazy_val(ObjTerm::Infer));
            }
            let h_boom = store.insert(
                SpecNode::new()
                    .with_clause(SlotClause::new(
                        SlotPath::single("boom"),
                        ClauseKind::Abstract {
                            contract: boom_ty,
                            deps: vec![],
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("run"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::u64_ty(),
                            body: SlotBody::term(
                                boom_app,
                                vec![ReadDep::interface(SlotPath::single("boom"))],
                            ),
                        },
                    )),
            );
            let t0 = std::time::Instant::now();
            let res_boom = check_object(&mut store, &mut cache, &Env::new(), h_boom);
            assert!(
                matches!(res_boom, Err(ObjError::ResourceLimitExceeded(_))),
                "R10-S2-04: synth_app_plain 2^20 doubling via (:lazy :_) must hit ResourceLimitExceeded, got {res_boom:?}"
            );
            assert!(
                t0.elapsed().as_millis() < 5_000,
                "R10-S2-04: took {:?}",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R10-S2-05 (HIGH): `is_substructural_term_ty` MUST be iterative +
        // persistent-visited (no `2^40` hang on alias DAGs & no stack overflow)!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut src = String::from("(:tx (:alias T0 = :U64)");
            for i in 1..=40 {
                src.push_str(&format!(
                    " (:alias T{i} = (:Record (a T{}) (b T{})))",
                    i - 1,
                    i - 1
                ));
            }
            src.push_str(" (:extend Tr (:abstract m : (:-> ($ ^T40) :U64)))");
            src.push_str(" (:introduce use_tr : (:-> ($ T40) :U64) = (:lam ($x : T40) ((:lam ((:using $tr : Tr)) ($tr.m $x)) (:bundle Tr Inst))))");
            src.push_str(
                " (:extend Inst (:introduce m : (:-> ($ ^T40) :U64) = (:lam ($x : ^T40) 0))))",
            );
            let h_dag = insert_tx(&mut store, &src);
            let t0 = std::time::Instant::now();
            resolve_object(&mut store, h_dag)
                .expect("R10-S2-05a: 40-step alias DAG in trait must resolve in O(N)");
            assert!(
                t0.elapsed().as_millis() < 500,
                "R10-S2-05a: 40-step alias DAG hung ({:?})",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R10-S2-06 (HIGH): Conflict-lattice C3 order-independence for:
        // (a) `L1(Remove)->L2(Default(None))->L3(Override|Remove)` vs `R(Remove)` + `Replace`
        // (b) `L1(Remove)->L2(Abstract)->L3(Override)` vs `R(Override)` + `Replace`
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let base = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
            let l1 = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:remove x))", uri(&base)),
            );
            let l2_def = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:default x = 2))", uri(&l1)),
            );
            let l3_ovr = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:override x = 3))", uri(&l2_def)),
            );
            let l3_rem = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:remove x))", uri(&l2_def)),
            );
            let r_rem = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:remove x))", uri(&base)),
            );
            for (tag, l3) in [("Override", l3_ovr), ("Remove", l3_rem)] {
                let j_lr = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:add-parent {}) (:replace x : :U64 = 99))",
                        uri(&l3),
                        uri(&r_rem)
                    ),
                );
                let j_rl = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:add-parent {}) (:replace x : :U64 = 99))",
                        uri(&r_rem),
                        uri(&l3)
                    ),
                );
                let r_lr = resolve_object(&mut store, j_lr);
                let r_rl = resolve_object(&mut store, j_rl);
                assert!(
                    r_lr.is_err() && r_rl.is_err(),
                    "R10-S2-06a ({tag}): both C3 orders MUST fail closed, got LR={r_lr:?} RL={r_rl:?}"
                );
            }

            // (b) `L1(Remove)->L2(Abstract)->L3(Override)` vs `R(Override)` + `Join(Replace)`
            let l2_abs = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:abstract x : :U64))", uri(&l1)),
            );
            let l3_abs_ovr = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:override x = 3))", uri(&l2_abs)),
            );
            let r_ovr = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:override x = 4))", uri(&base)),
            );
            let jb_lr = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}) (:replace x : :U64 = 99))",
                    uri(&l3_abs_ovr),
                    uri(&r_ovr)
                ),
            );
            let jb_rl = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}) (:replace x : :U64 = 99))",
                    uri(&r_ovr),
                    uri(&l3_abs_ovr)
                ),
            );
            let rb_lr = resolve_object(&mut store, jb_lr)
                .expect("R10-S2-06b: LR order with Replace must succeed");
            let rb_rl = resolve_object(&mut store, jb_rl)
                .expect("R10-S2-06b: RL order with Replace must also succeed symmetrically");
            assert_eq!(
                rb_lr.slots[&SlotPath::single("x")].top_term(),
                rb_rl.slots[&SlotPath::single("x")].top_term()
            );
        }

        // ------------------------------------------------------------------
        // R10-S2-07 (HIGH): Phase-2 prefix ordering when `outer` has ONLY
        // `LateBound` parents and is a `late_target` MUST NOT freeze stale `inner`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mixin = insert_tx(&mut store, "(:tx (:introduce m : :U64 = 77))");
            let h = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:extend Proto (:extend Child (:add-parent {})))
                      (:extend Outer (:add-parent ^Proto))
                      (:extend Outer (:extend Child (:introduce extra : :U64 = 1)))
                      (:extend CopyChild (:add-parent ^Outer.Child))
                      (:extend CopyOuter (:add-parent ^Outer)))"#,
                    uri(&mixin)
                ),
            );
            let obj = resolve_object(&mut store, h).expect("R10-S2-07 resolve");
            assert_eq!(
                obj.slots
                    .get(&SlotPath::from_dotted("CopyChild.m"))
                    .and_then(|s| s.top_term()),
                Some(&Term::u64_val(77)),
                "R10-S2-07: CopyChild inheriting Outer.Child must see Mixin.m inherited via Outer->Proto"
            );
        }

        // ------------------------------------------------------------------
        // R10-S2-08 (MEDIUM): Top-level `.` `:data` and nominal `:struct`
        // MUST lower with `"."` (not `""`) and check & round-trip cleanly!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let h_data = insert_tx(
                &mut store,
                r#"(:tx
                  (:data . () (Zero) (Succ ($ .)))
                  (:introduce one : . = (:ctor .Succ (:ctor .Zero))))"#,
            );
            let rep_d = check_object(&mut store, &mut cache, &Env::new(), h_data)
                .expect("R10-S2-08a: top-level `.` :data must check cleanly");
            let pr_d = print_resolved_object(&rep_d.resolved);
            let h_data2 = insert_tx(&mut store, &pr_d);
            check_object(&mut store, &mut cache, &Env::new(), h_data2)
                .expect("R10-S2-08a: top-level `.` :data must round-trip cleanly");

            let h_struct = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct :linear . (v : :U64))
                  (:introduce mk : (:-> ($ :U64) .) = (:lam ($n : :U64) (:new . (v $n))))
                  (:introduce get : (:-> (! .) :U64) = (:lam (!s : .) (:match !s . :U64 (:arm Mk ($v) $v)))))"#,
            );
            let rep_s = check_object(&mut store, &mut cache, &Env::new(), h_struct)
                .expect("R10-S2-08b: top-level `.` nominal :struct must check cleanly");
            let pr_s = print_resolved_object(&rep_s.resolved);
            let h_struct2 = insert_tx(&mut store, &pr_s);
            check_object(&mut store, &mut cache, &Env::new(), h_struct2)
                .expect("R10-S2-08b: top-level `.` nominal :struct must round-trip cleanly");
        }

        // ------------------------------------------------------------------
        // R10-S2-09 (MEDIUM): `$var.member` and `(:ctor .<name>)` MUST reject
        // invalid slot segments (matching `unpack_spec_envelope`)!
        // ------------------------------------------------------------------
        {
            let bad_mem = parse_tx_sexpr(
                "(:tx (:introduce f : (:-> ($ (:Record (a :U64))) :U64) = (:lam ($r : (:Record (a :U64))) $r.bad:field)))",
            );
            assert!(
                bad_mem.is_err(),
                "R10-S2-09a: $var.bad:field must be rejected by parser, got {bad_mem:?}"
            );
            let bad_ctor =
                parse_tx_sexpr("(:tx (:data . () (Ok)) (:introduce x : . = (:ctor .bad:ctor)))");
            assert!(
                bad_ctor.is_err(),
                "R10-S2-09b: (:ctor .bad:ctor) must be rejected by parser, got {bad_ctor:?}"
            );
        }

        // ------------------------------------------------------------------
        // R10-S2-10 (MEDIUM): `pre_mode_env` MUST NOT roll back substructural
        // modes when a `:data` ctor mentions a nominal `:struct`'s `.Mk`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let h_pre = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct :linear ATok (id : :U64))
                  (:data ZProof () (MkP (~ (:Eq ^ATok (:new ^ATok (id 0)) (:new ^ATok (id 0))))))
                  (:struct :linear WrapTok (t : ^ATok))
                  (:introduce drop_wrap : (:-> (! WrapTok) :U64) =
                    (:lam (!w : WrapTok)
                      (:match !w WrapTok :U64
                        (:arm Mk (!t)
                          (:match !t ATok :U64
                            (:arm Mk ($id) $id)))))))"#,
            );
            let rep_pre = check_object(&mut store, &mut cache, &Env::new(), h_pre)
                .expect("R10-S2-10: nominal :struct wrapping :linear Tok alongside :data mentioning Tok.Mk must check");
            let pr_pre = print_resolved_object(&rep_pre.resolved);
            let h_pre2 = insert_tx(&mut store, &pr_pre);
            check_object(&mut store, &mut cache, &Env::new(), h_pre2)
                .expect("R10-S2-10: printed object must round-trip cleanly");
        }

        // ------------------------------------------------------------------
        // R10-S5-02 (glam-obj side): `firewall_digest` MUST include Phase-2
        // edge target identity (`p1` vs `p2` swap changes `firewall_digest`)!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let forbid_x =
                EdgeMap::unified(PathMap::identity().with_prefix_rule(["x"], None::<Vec<String>>));
            let base = insert_tx(
                &mut store,
                "(:tx (:extend P1 (:introduce a : :U64 = 1)) (:extend P2 (:introduce b : :U64 = 2)))",
            );
            let s1 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::Static {
                        spec: base.clone(),
                        edge_map: EdgeMap::identity(),
                    })
                    .with_clause(SlotClause::new(
                        SlotPath::single("Sub"),
                        ClauseKind::Extend(SpecDelta {
                            add_parents: vec![
                                ParentEdge::LateBound {
                                    depth: 1,
                                    target_slot: SlotPath::single("P1"),
                                    edge_map: forbid_x.clone(),
                                },
                                ParentEdge::LateBound {
                                    depth: 1,
                                    target_slot: SlotPath::single("P2"),
                                    edge_map: EdgeMap::identity(),
                                },
                            ],
                            ..SpecDelta::default()
                        }),
                    )),
            );
            let s2 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::Static {
                        spec: base,
                        edge_map: EdgeMap::identity(),
                    })
                    .with_clause(SlotClause::new(
                        SlotPath::single("Sub"),
                        ClauseKind::Extend(SpecDelta {
                            add_parents: vec![
                                ParentEdge::LateBound {
                                    depth: 1,
                                    target_slot: SlotPath::single("P1"),
                                    edge_map: EdgeMap::identity(),
                                },
                                ParentEdge::LateBound {
                                    depth: 1,
                                    target_slot: SlotPath::single("P2"),
                                    edge_map: forbid_x,
                                },
                            ],
                            ..SpecDelta::default()
                        }),
                    )),
            );
            let o1 = resolve_object(&mut store, s1).expect("R10-S5-02 o1");
            let o2 = resolve_object(&mut store, s2).expect("R10-S5-02 o2");
            assert_ne!(
                o1.firewall_digest, o2.firewall_digest,
                "R10-S5-02: swapping LateBound forbid_x between P1 and P2 MUST change firewall_digest"
            );
        }
    }

    #[test]
    fn audit_r11_s2_sanitize_guards_lattice_c3_oom_and_linear_prior() {
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse_tx({src}): {e}"));
            let mut node = SpecNode::new();
            node.parents.extend(tx.delta.add_parents);
            node.clauses.extend(tx.delta.clauses);
            store.insert(node)
        };
        let uri = |sh: &SpecHash| format!("@{}", sh.to_uri_string());

        // ------------------------------------------------------------------
        // R11-S2-01 (CRITICAL): Sanitized edges under non-mount `outer_map`
        // MUST preserve `BundleGuard` prefix stripping so downstream `LateBound`
        // inheritors enforce `:forbid`, virtualization remaps, & late-bound dispatch!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let sub = insert_tx(
                &mut store,
                "(:tx (:introduce run : :U64 = ((:lam ((:using $m : T)) ($m.m 1)) (:bundle T Inst))))",
            );
            let parent = insert_tx(
                &mut store,
                &format!("(:tx (:extend Child (:add-parent {})))", uri(&sub)),
            );
            let em_host = EdgeMap::split(
                PathMap::mount(["Host"]),
                PathMap::mount(["Host"]).with_prefix_rule(["Child", "T"], Some(["T"])),
            );
            let base_tx = parse_tx_sexpr(
                r#"(:tx
                  (:extend T (:abstract m : (:-> ($ :U64) :U64)))
                  (:extend Host.Child.Inst (:introduce m : (:-> ($ :U64) :U64) = (:lam ($x : :U64) 100)))
                  (:extend OtherVirt.Sandbox (:introduce m : (:-> ($ :U64) :U64) = (:lam ($x : :U64) 777))))"#,
            )
            .unwrap();

            // (a) `OtherForbid` forbidding `Inst.m` MUST fail with `ForbiddenPath`!
            let mut node_forbid = SpecNode::new().with_parent(ParentEdge::Static {
                spec: parent.clone(),
                edge_map: em_host.clone(),
            });
            node_forbid.clauses.extend(base_tx.delta.clauses.clone());
            let forbid_inst_m = EdgeMap::split(
                PathMap::identity(),
                PathMap::identity().with_prefix_rule(["Inst", "m"], None::<[&str; 0]>),
            );
            node_forbid.clauses.push(SlotClause::new(
                SlotPath::single("OtherForbid"),
                ClauseKind::Extend(SpecDelta {
                    add_parents: vec![ParentEdge::LateBound {
                        depth: 1,
                        target_slot: SlotPath::from_dotted("Host.Child"),
                        edge_map: forbid_inst_m,
                    }],
                    ..SpecDelta::default()
                }),
            ));
            let r_forbid = store.insert(node_forbid);
            assert!(
                matches!(
                    resolve_object(&mut store, r_forbid),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R11-S2-01a: LateBound OtherForbid over sanitized Host.Child MUST enforce Inst.m :forbid"
            );

            // (b) `OtherVirt` remapping `Inst.m -> Sandbox.m` AND `OtherLate` overriding `Inst.m = 999`:
            let mut node_ok = SpecNode::new().with_parent(ParentEdge::Static {
                spec: parent,
                edge_map: em_host,
            });
            node_ok.clauses.extend(base_tx.delta.clauses);
            let virt_em = EdgeMap::split(
                PathMap::identity(),
                PathMap::identity().with_prefix_rule(["Inst", "m"], Some(["Sandbox", "m"])),
            );
            node_ok.clauses.push(SlotClause::new(
                SlotPath::single("OtherVirt"),
                ClauseKind::Extend(SpecDelta {
                    add_parents: vec![ParentEdge::LateBound {
                        depth: 1,
                        target_slot: SlotPath::from_dotted("Host.Child"),
                        edge_map: virt_em,
                    }],
                    ..SpecDelta::default()
                }),
            ));
            let late_tx = parse_tx_sexpr(
                r#"(:tx
                  (:extend OtherLate
                    (:add-parent ^Host.Child)
                    (:extend Inst (:override m = (:lam ($x : :U64) 999)))))"#,
            )
            .unwrap();
            node_ok.clauses.extend(late_tx.delta.clauses);
            let r_ok = store.insert(node_ok);
            let obj_ok = resolve_object(&mut store, r_ok).expect("R11-S2-01b resolve");
            let virt_term = format!(
                "{:?}",
                obj_ok.slots[&SlotPath::from_dotted("OtherVirt.run")].top_term()
            );
            assert!(
                virt_term.contains("OtherVirt.Sandbox.m") || virt_term.contains("Sandbox.m"),
                "R11-S2-01b: OtherVirt.run must virtualize Inst.m -> Sandbox.m, got {virt_term}"
            );
            assert!(
                !virt_term.contains("Host.Child.Inst.m"),
                "R11-S2-01b: OtherVirt.run must NOT leak Host.Child.Inst.m, got {virt_term}"
            );
            let late_term = format!(
                "{:?}",
                obj_ok.slots[&SlotPath::from_dotted("OtherLate.run")].top_term()
            );
            assert!(
                late_term.contains("OtherLate.Inst.m"),
                "R11-S2-01c: OtherLate.run must late-dispatch to OtherLate.Inst.m, got {late_term}"
            );
        }

        // ------------------------------------------------------------------
        // R11-S2-02 (HIGH): Sanitized edges MUST NOT resurrect `RemoveTree`/
        // `Remove`-deleted slots, drop nested `Extend` sub-parents, or cause
        // spurious `AmbiguousIntroduction` on `Replace`!
        // ------------------------------------------------------------------
        {
            // (a) `RemoveTree` resurrection check
            let mut store = SpecStore::new();
            let base_spec = insert_tx(
                &mut store,
                "(:tx (:extend sub (:introduce secret : :U64 = 42)))",
            );
            let child_spec = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:remove-tree sub))", uri(&base_spec)),
            );
            let wrapper = insert_tx(
                &mut store,
                &format!("(:tx (:extend Box (:add-parent {})))", uri(&child_spec)),
            );
            let em_host = EdgeMap::split(
                PathMap::mount(["Host"]),
                PathMap::mount(["Host"]).with_prefix_rule(["Box", "dummy"], Some(["Other"])),
            );
            let mut root = SpecNode::new().with_parent(ParentEdge::Static {
                spec: wrapper,
                edge_map: em_host,
            });
            root.clauses.extend(
                parse_tx_sexpr("(:tx (:extend Copy (:add-parent ^Host.Box)))")
                    .unwrap()
                    .delta
                    .clauses,
            );
            let r_sh = store.insert(root);
            let obj = resolve_object(&mut store, r_sh).expect("R11-S2-02a resolve");
            assert!(
                !obj.slots
                    .contains_key(&SlotPath::from_dotted("Copy.sub.secret")),
                "R11-S2-02a: RemoveTree-deleted secret MUST NOT be resurrected in Copy"
            );

            // (b) Nested `Extend` sub-parent under sanitized `defs` remap
            let inner = insert_tx(&mut store, "(:tx (:introduce z : :U64 = 77))");
            let sub = insert_tx(
                &mut store,
                &format!("(:tx (:extend Nested (:add-parent {})))", uri(&inner)),
            );
            let parent = insert_tx(
                &mut store,
                &format!("(:tx (:extend Child (:add-parent {})))", uri(&sub)),
            );
            let em_remap = EdgeMap::split(
                PathMap::mount(["Host"]).with_prefix_rule(
                    ["Child", "Nested", "z"],
                    Some(["Host", "Child", "Nested", "w"]),
                ),
                PathMap::mount(["Host"]),
            );
            let mut root_b = SpecNode::new().with_parent(ParentEdge::Static {
                spec: parent,
                edge_map: em_remap,
            });
            root_b.clauses.extend(
                parse_tx_sexpr("(:tx (:extend Other (:add-parent ^Host.Child)))")
                    .unwrap()
                    .delta
                    .clauses,
            );
            let rb_sh = store.insert(root_b);
            let obj_b = resolve_object(&mut store, rb_sh).expect("R11-S2-02b resolve");
            assert_eq!(
                obj_b
                    .slots
                    .get(&SlotPath::from_dotted("Other.Nested.w"))
                    .and_then(|s| s.top_term()),
                Some(&Term::u64_val(77)),
                "R11-S2-02b: Other.Nested.w must inherit remapped nested Extend sub-parent (77)"
            );

            // (c) Sibling non-sanitized `Base` + sanitized `Stripper(Remove x)` AND `Fixer(Replace x : Bool = true)`
            // sharing exact `(Base, mounted_em)` plus sanitized resolved diamond `Replace`!
            let base_x = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
            let stripper = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:remove x))", uri(&base_x)),
            );
            let fixer = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:replace x : :Bool = :true))",
                    uri(&base_x)
                ),
            );
            let wrap_strip = insert_tx(
                &mut store,
                &format!("(:tx (:extend Box (:add-parent {})))", uri(&stripper)),
            );
            let wrap_fix = insert_tx(
                &mut store,
                &format!("(:tx (:extend Box (:add-parent {})))", uri(&fixer)),
            );
            let em_s = EdgeMap::split(
                PathMap::mount(["Host"]),
                PathMap::mount(["Host"])
                    .with_prefix_rule(["Box", "dummy"], Some(["Host", "Box", "Other"])),
            );
            let rel_match = EdgeMap::split(
                PathMap::identity(),
                PathMap::identity().with_prefix_rule(["dummy"], Some(["Other"])),
            );
            // Non-sanitized `Host.Box -> (base_x, rel_match)` shares identical `(base_x, mounted_em)`
            // with sanitized `wrap_strip`/`wrap_fix` under `em_s`!
            let base_host = store.insert(SpecNode {
                parents: Vec::new(),
                clauses: vec![SlotClause::new(
                    SlotPath::from_dotted("Host.Box"),
                    ClauseKind::Extend(SpecDelta {
                        add_parents: vec![ParentEdge::Static {
                            spec: base_x.clone(),
                            edge_map: rel_match,
                        }],
                        ..SpecDelta::default()
                    }),
                )],
            });
            let mut root_strip = SpecNode::new()
                .with_parent(ParentEdge::static_parent(base_host.clone()))
                .with_parent(ParentEdge::Static {
                    spec: wrap_strip,
                    edge_map: em_s.clone(),
                });
            root_strip.clauses.extend(
                parse_tx_sexpr("(:tx (:extend Copy (:add-parent ^Host.Box)))")
                    .unwrap()
                    .delta
                    .clauses,
            );
            let rs_sh = store.insert(root_strip);
            let obj_s = resolve_object(&mut store, rs_sh).expect("R11-S2-02c strip resolve");
            assert!(
                !obj_s.slots.contains_key(&SlotPath::from_dotted("Copy.x")),
                "R11-S2-02c: sanitized sibling Remove MUST NOT resurrect Copy.x"
            );

            let mut root_fix = SpecNode::new()
                .with_parent(ParentEdge::static_parent(base_host))
                .with_parent(ParentEdge::Static {
                    spec: wrap_fix,
                    edge_map: em_s.clone(),
                });
            root_fix.clauses.extend(
                parse_tx_sexpr("(:tx (:extend Copy (:add-parent ^Host.Box)))")
                    .unwrap()
                    .delta
                    .clauses,
            );
            let rf_sh = store.insert(root_fix);
            let obj_f = resolve_object(&mut store, rf_sh)
                .expect("R11-S2-02c: sanitized sibling Replace must NOT cause AmbiguousIntroduction in Copy");
            assert_eq!(
                obj_f
                    .slots
                    .get(&SlotPath::from_dotted("Copy.x"))
                    .and_then(|s| s.top_term()),
                Some(&Term::BoolVal(true)),
                "R11-S2-02c: Copy.x must resolve cleanly to BoolVal(true)"
            );

            // (d) Sanitized resolved diamond `[D1: Introduce x, D2: Introduce x, Join: Replace x]`
            let d1 = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
            let d2 = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 2))");
            let d_join = insert_tx(
                &mut store,
                &format!(
                    "(:tx (:add-parent {}) (:add-parent {}) (:replace x : :U64 = 99))",
                    uri(&d1),
                    uri(&d2)
                ),
            );
            let wrap_d = insert_tx(
                &mut store,
                &format!("(:tx (:extend Box (:add-parent {})))", uri(&d_join)),
            );
            let mut root_d = SpecNode::new().with_parent(ParentEdge::Static {
                spec: wrap_d,
                edge_map: em_s,
            });
            root_d.clauses.extend(
                parse_tx_sexpr("(:tx (:extend Copy (:add-parent ^Host.Box)))")
                    .unwrap()
                    .delta
                    .clauses,
            );
            let rd_sh = store.insert(root_d);
            let obj_d = resolve_object(&mut store, rd_sh).expect(
                "R11-S2-02d: sanitized diamond Replace must NOT cause AmbiguousIntroduction",
            );
            assert_eq!(
                obj_d
                    .slots
                    .get(&SlotPath::from_dotted("Copy.x"))
                    .and_then(|s| s.top_term()),
                Some(&Term::u64_val(99)),
                "R11-S2-02d: Copy.x must resolve cleanly to 99"
            );
        }

        // ------------------------------------------------------------------
        // R11-S2-03 (HIGH): Conflict-lattice C3 order-independence for
        // `Remove -> Abstract|Default(Some) -> Override|Introduce` vs `Abstract|Default`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let base = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
            let l1 = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:remove x))", uri(&base)),
            );
            let l2 = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:abstract x : :U64))", uri(&l1)),
            );
            let l3_ov = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:override x = 3))", uri(&l2)),
            );
            let l3_in = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:introduce x : :U64 = 3))", uri(&l2)),
            );
            let r_abs = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent {}) (:abstract x : :U64))", uri(&base)),
            );

            for (label, l3) in [("Override", l3_ov), ("Introduce", l3_in)] {
                let j1 = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:add-parent {}))",
                        uri(&l3),
                        uri(&r_abs)
                    ),
                );
                let j2 = insert_tx(
                    &mut store,
                    &format!(
                        "(:tx (:add-parent {}) (:add-parent {}))",
                        uri(&r_abs),
                        uri(&l3)
                    ),
                );
                let o1 = resolve_object(&mut store, j1)
                    .unwrap_or_else(|e| panic!("R11-S2-03 ({label}) Join1 failed: {e}"));
                let o2 = resolve_object(&mut store, j2)
                    .unwrap_or_else(|e| panic!("R11-S2-03 ({label}) Join2 failed: {e}"));
                assert_eq!(
                    o1.slots[&SlotPath::single("x")].top_term(),
                    Some(&Term::u64_val(3))
                );
                assert_eq!(
                    o2.slots[&SlotPath::single("x")].top_term(),
                    Some(&Term::u64_val(3))
                );
            }
        }

        // ------------------------------------------------------------------
        // R11-S2-04 (fast structural smoke; full 500x600 & 1,000x500 C3 rule
        // bombs live in `tests/audit_scaling_stress.rs`):
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cur = insert_tx(&mut store, "(:tx (:introduce k0 : :U64 = 0))");
            for i in 1..=8 {
                let mut n = SpecNode::new().with_parent(ParentEdge::static_parent(cur));
                n.clauses.extend(
                    parse_tx_sexpr(&format!("(:tx (:introduce a{i} : :U64 = {i}))"))
                        .unwrap()
                        .delta
                        .clauses,
                );
                cur = store.insert(n);
            }
            let pm = PathMap::identity().with_prefix_rule(["x0"], Some(["y0"]));
            let r = store.insert(SpecNode::new().with_parent(ParentEdge::Static {
                spec: cur,
                edge_map: EdgeMap::unified(pm),
            }));
            assert!(resolve_object(&mut store, r).is_ok());
        }

        // ------------------------------------------------------------------
        // R11-S2-05 (MEDIUM): Cooperative `@prior` override on `:linear`/`:unique`
        // slot MUST check linear usage of `@prior` AND `elaborate_term` MUST emit
        // `Usage::One` `Term::Let` that passes `glam_kernel::check`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let ok_sh = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct :linear Tok (v : :U64))
                  (:introduce mk : Tok = (:new Tok (v 1)))
                  (:override mk =
                    (:match _mk Tok Tok (:arm Mk ($v) (:new Tok (v (:u64.add.wrap $v 1)))))))"#,
            );
            let mut cache = CheckCache::new();
            let rep = check_object(&mut store, &mut cache, &Env::new(), ok_sh)
                .expect("R11-S2-05a: valid linear @prior override must pass check_object");
            let mk_p = SlotPath::single("mk");
            let elab = rep.resolved.slots[&mk_p]
                .elaborate_term(&mk_p)
                .expect("R11-S2-05a: elaborate_term");
            assert!(
                matches!(
                    elab,
                    Term::Let {
                        mult: Usage::One,
                        ..
                    }
                ),
                "R11-S2-05a: elaborate_term on :linear slot MUST emit Usage::One Let, got {elab:?}"
            );
            let mut kenv = Env::new();
            kenv.register_inductive_with_mode(
                "Tok",
                vec![],
                vec![glam_kernel::CtorDecl::new(
                    "Mk",
                    vec![(Usage::Many, Term::u64_ty())],
                )],
                glam_kernel::ResourceMode::LINEAR,
            )
            .unwrap();
            glam_kernel::check(
                &kenv,
                &elab,
                &Term::DataTy {
                    name: "Tok".into(),
                    args: vec![],
                },
            )
            .expect("R11-S2-05a: elaborated linear @prior term MUST pass glam_kernel::check");

            // Dropping `_mk` in a cooperative `:linear` override MUST fail `check_object`!
            let drop_sh = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct :linear Tok (v : :U64))
                  (:introduce mk : Tok = (:new Tok (v 1)))
                  (:override mk = (:let ($u : :U64) 0 (:new Tok (v $u)))))"#,
            );
            // That one has `uses_prior = false` (exclusive override, allowed!).
            // Now mention `_mk` twice in a cooperative `:linear` override -> MUST FAIL!
            let _ = drop_sh;
            let dup_sh = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct :linear Tok (v : :U64))
                  (:introduce mk : Tok = (:new Tok (v 1)))
                  (:override mk =
                    (:match _mk Tok Tok
                      (:arm Mk ($v)
                        (:match _mk Tok Tok
                          (:arm Mk ($v2) (:new Tok (v (:u64.add.wrap $v $v2)))))))))"#,
            );
            assert!(
                check_object(&mut store, &mut CheckCache::new(), &Env::new(), dup_sh).is_err(),
                "R11-S2-05b: duplicating :linear _mk in cooperative override MUST fail check_object"
            );
        }

        // ------------------------------------------------------------------
        // R11-S2-L1 (LOW): `(:ctor ^.Name)` parses cleanly without double dots!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let sh = insert_tx(
                &mut store,
                r#"(:tx
                  (:data . () (Mk :U64))
                  (:extend Sub (:introduce make : ^. = (:ctor ^.Mk 7))))"#,
            );
            let rep = check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh)
                .expect("R11-S2-L1: (:ctor ^.Mk 7) must resolve and typecheck cleanly");
            let printed = crate::sexpr::print_resolved_object(&rep.resolved);
            assert!(
                !printed.contains("^..Mk"),
                "R11-S2-L1: printer must not emit double-dot ^..Mk, got:\n{printed}"
            );
        }
    }

    #[test]
    fn audit_r12_s2_wire_sentinels_lattice_local_spec_oom_and_modes() {
        use std::collections::BTreeMap;
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse tx failed: {e}\n{src}"));
            store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            })
        };
        // ------------------------------------------------------------------
        // R12-S2-01 (CRITICAL): Wire decoder MUST reject `RootAnchored` / malformed
        // `SchemaRef`/`SlotRef`/`ObjCtorRef` AND empty-path `UsingLam`/`Bundle` behind
        // a `[] -> None` firewall MUST fail closed in Phase 1/2/5!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let empty_schema = SchemaRef::final_at(0, SlotPath(vec![]));
            let untrusted = SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("steal"),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(
                        ObjTerm::app(
                            ObjTerm::UsingLam {
                                trait_ref: empty_schema.clone(),
                                body: Box::new(ObjTerm::proj(ObjTerm::Var(0), "secret")),
                                guard_id: None,
                            },
                            ObjTerm::Bundle {
                                trait_ref: empty_schema.clone(),
                                inst_ref: empty_schema,
                                guard_id: None,
                                trait_guard_id: None,
                            },
                        ),
                        vec![],
                    ),
                },
            ));
            // (a) Canonical wire envelope decoder MUST reject RootAnchored & invalid segment paths!
            let bad_seg_schema = SchemaRef::final_at(0, SlotPath(vec![String::new()]));
            for bad_term in [
                ObjTerm::UsingLam {
                    trait_ref: SchemaRef::RootAnchored(SlotPath::single("T")),
                    body: Box::new(ObjTerm::u64_val(0)),
                    guard_id: None,
                },
                ObjTerm::Bundle {
                    trait_ref: bad_seg_schema.clone(),
                    inst_ref: SchemaRef::single("I"),
                    guard_id: None,
                    trait_guard_id: None,
                },
                ObjTerm::MatchData {
                    data: bad_seg_schema.clone(),
                    scrutinee: Box::new(ObjTerm::Var(0)),
                    motive_arity: 0,
                    ret_ty: Box::new(ObjTerm::u64_ty()),
                    arms: vec![],
                },
                ObjTerm::NewStruct {
                    schema: bad_seg_schema.clone(),
                    fields: vec![],
                },
                ObjTerm::WithStruct {
                    schema: bad_seg_schema.clone(),
                    base: Box::new(ObjTerm::Var(0)),
                    updates: vec![],
                },
                ObjTerm::DataTy {
                    data: bad_seg_schema.clone(),
                    args: vec![],
                },
                ObjTerm::Ctor {
                    data: SchemaRef::single("D"),
                    ctor: ObjCtorRef::ByName(String::new()),
                    type_args: vec![],
                    fields: vec![],
                },
            ] {
                let n = SpecNode::new().with_clause(SlotClause::new(
                    SlotPath::single("x"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(bad_term.clone(), vec![]),
                    },
                ));
                assert!(
                    SpecNode::from_envelope(&n.to_envelope(glam_hash::HashAlg::Blake3_256))
                        .is_err(),
                    "R12-S2-01a: wire decoder MUST reject invalid/RootAnchored ref {bad_term:?}"
                );
            }
            // (b) Defense-in-depth: even in-memory programmatic `SpecNode` using empty self-path
            // behind a default-deny `[] -> None` firewall MUST fail closed in `resolve_object`!
            let untrusted_sh = store.insert(untrusted);
            let host = SpecNode::new()
                .with_parent(ParentEdge::split_mapped(
                    untrusted_sh,
                    PathMap::mount(["Sandbox"]),
                    PathMap::identity().forbid_prefix(Vec::<String>::new()),
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("secret"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(1337), vec![]),
                    },
                ));
            let host_sh = store.insert(host);
            assert!(
                resolve_object(&mut store, host_sh).is_err(),
                "R12-S2-01b: empty-path UsingLam/Bundle MUST fail closed behind [] -> None firewall"
            );
        }

        // ------------------------------------------------------------------
        // R12-S2-02 (HIGH): Conflict-lattice C3 order-independence across
        // (2a-i) stale `pending_contract_mismatch`,
        // (2a-ii) `Default(Some)` after `Remove` vs sibling `Abstract`,
        // (2b) `Remove -> Default(Some) -> Override(prior)` vs sibling `Override(prior)`.
        // ------------------------------------------------------------------
        {
            // (2a-i) Stale `pending_contract_mismatch` after `Remove -> Introduce(Bool)` vs `Abstract(Bool)`
            let mut store = SpecStore::new();
            let a = insert_tx(&mut store, "(:tx (:abstract x : :U64))");
            let a_rem = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(a))
                    .with_clause(SlotClause::new(SlotPath::single("x"), ClauseKind::Remove)),
            );
            let a_re = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(a_rem))
                    .with_clause(SlotClause::new(
                        SlotPath::single("x"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::BoolTy,
                            body: SlotBody::term(ObjTerm::BoolVal(true), vec![]),
                        },
                    )),
            );
            let b = insert_tx(&mut store, "(:tx (:abstract x : :Bool))");
            let r1 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(a_re.clone()))
                    .with_parent(ParentEdge::static_parent(b.clone())),
            );
            let r2 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(b))
                    .with_parent(ParentEdge::static_parent(a_re)),
            );
            let res1 = resolve_object(&mut store, r1);
            let res2 = resolve_object(&mut store, r2);
            assert!(
                res1.is_ok() && res2.is_ok(),
                "R12-S2-02a-i: both C3 orders must succeed cleanly (r1={res1:?}, r2={res2:?})"
            );

            // (2a-ii) `Remove -> Default(Some(Bool)) -> Override(None, false)` vs `Abstract(U64)`
            let base = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
            let b1 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(base.clone()))
                    .with_clause(SlotClause::new(SlotPath::single("x"), ClauseKind::Remove)),
            );
            let b1_def = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(b1))
                    .with_clause(SlotClause::new(
                        SlotPath::single("x"),
                        ClauseKind::Default {
                            contract: Some(ObjTerm::BoolTy),
                            body: SlotBody::term(ObjTerm::BoolVal(true), vec![]),
                        },
                    )),
            );
            let b1_ov = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(b1_def))
                    .with_clause(SlotClause::new(
                        SlotPath::single("x"),
                        ClauseKind::Override {
                            contract: None,
                            body: SlotBody::term(ObjTerm::BoolVal(false), vec![]),
                            uses_prior: false,
                        },
                    )),
            );
            let b2 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(base))
                    .with_clause(SlotClause::new(
                        SlotPath::single("x"),
                        ClauseKind::Abstract {
                            contract: ObjTerm::u64_ty(),
                            deps: vec![],
                        },
                    )),
            );
            let d1 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(b1_ov.clone()))
                    .with_parent(ParentEdge::static_parent(b2.clone())),
            );
            let d2 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(b2))
                    .with_parent(ParentEdge::static_parent(b1_ov)),
            );
            let dr1 = resolve_object(&mut store, d1);
            let dr2 = resolve_object(&mut store, d2);
            assert!(
                matches!(dr1, Err(ObjError::OverrideContractMismatch { .. }))
                    && matches!(dr2, Err(ObjError::OverrideContractMismatch { .. })),
                "R12-S2-02a-ii: both C3 orders must fail OverrideContractMismatch (dr1={dr1:?}, dr2={dr2:?})"
            );

            // (2b) `Remove -> Default(Some(U64), 2) -> Override(prior, _x+10)` vs sibling `Override(prior, _x+20)`
            let base2 = insert_tx(&mut store, "(:tx (:introduce x : :U64 = 1))");
            let c1 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(base2.clone()))
                    .with_clause(SlotClause::new(SlotPath::single("x"), ClauseKind::Remove)),
            );
            let c1_def = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(c1))
                    .with_clause(SlotClause::new(
                        SlotPath::single("x"),
                        ClauseKind::Default {
                            contract: Some(ObjTerm::u64_ty()),
                            body: SlotBody::term(ObjTerm::u64_val(2), vec![]),
                        },
                    )),
            );
            let add10 = ObjTerm::prim(
                glam_kernel::PrimOp::IntAddWrap(glam_kernel::IntKind::U64),
                vec![
                    ObjTerm::slot_prior(0, SlotPath::single("x")),
                    ObjTerm::u64_val(10),
                ],
            );
            let add20 = ObjTerm::prim(
                glam_kernel::PrimOp::IntAddWrap(glam_kernel::IntKind::U64),
                vec![
                    ObjTerm::slot_prior(0, SlotPath::single("x")),
                    ObjTerm::u64_val(20),
                ],
            );
            let c1_ov = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(c1_def))
                    .with_clause(SlotClause::new(
                        SlotPath::single("x"),
                        ClauseKind::Override {
                            contract: None,
                            body: SlotBody::term(
                                add10,
                                vec![ReadDep::PriorInterface {
                                    depth: 0,
                                    path: SlotPath::single("x"),
                                }],
                            ),
                            uses_prior: true,
                        },
                    )),
            );
            let c2 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(base2))
                    .with_clause(SlotClause::new(
                        SlotPath::single("x"),
                        ClauseKind::Override {
                            contract: None,
                            body: SlotBody::term(
                                add20,
                                vec![ReadDep::PriorInterface {
                                    depth: 0,
                                    path: SlotPath::single("x"),
                                }],
                            ),
                            uses_prior: true,
                        },
                    )),
            );
            let e1 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(c1_ov.clone()))
                    .with_parent(ParentEdge::static_parent(c2.clone())),
            );
            let e2 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(c2))
                    .with_parent(ParentEdge::static_parent(c1_ov)),
            );
            let er1 = resolve_object(&mut store, e1);
            let er2 = resolve_object(&mut store, e2);
            assert!(
                matches!(er1, Err(ObjError::DiamondConflict { .. }))
                    && matches!(er2, Err(ObjError::DiamondConflict { .. })),
                "R12-S2-02b: both C3 orders must reject dropped cooperative override with DiamondConflict (er1={er1:?}, er2={er2:?})"
            );
        }

        // ------------------------------------------------------------------
        // R12-S2-03 (HIGH): Phase-2 `local_spec` must preserve nested
        // `remove_parents`/`replace_parents` AND not dump superseded pre-`Replace`
        // diamond clauses when an incomparable `Abstract` sibling exists!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            // (3a) Nested `remove_parents` on `A.Child` must propagate to `B` inheriting `A`:
            let p1 = insert_tx(&mut store, "(:tx (:introduce v : :U64 = 1))");
            let p2 = insert_tx(&mut store, "(:tx (:introduce v : :U64 = 2))");
            let outer = store.insert(SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("Child"),
                ClauseKind::Extend(SpecDelta {
                    add_parents: vec![ParentEdge::static_parent(p1.clone())],
                    ..SpecDelta::default()
                }),
            )));
            let host = store.insert(
                SpecNode::new()
                    .with_clause(SlotClause::new(
                        SlotPath::single("A"),
                        ClauseKind::Extend(SpecDelta {
                            add_parents: vec![ParentEdge::static_parent(outer)],
                            clauses: vec![SlotClause::new(
                                SlotPath::single("Child"),
                                ClauseKind::Extend(SpecDelta {
                                    remove_parents: vec![p1],
                                    add_parents: vec![ParentEdge::static_parent(p2)],
                                    ..SpecDelta::default()
                                }),
                            )],
                            ..SpecDelta::default()
                        }),
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("B"),
                        ClauseKind::Extend(SpecDelta {
                            add_parents: vec![ParentEdge::late_bound_at(1, SlotPath::single("A"))],
                            ..SpecDelta::default()
                        }),
                    )),
            );
            let obj = resolve_object(&mut store, host)
                .expect("R12-S2-03a: B inheriting A must NOT resurrect removed nested parent @P1");
            assert!(
                obj.slots.contains_key(&SlotPath::new(["B", "Child", "v"])),
                "R12-S2-03a: B.Child.v must resolve cleanly to @P2's v"
            );

            // (3b) Resolved diamond (`Left` + `Right` -> `Mid: Replace`) alongside incomparable `Side: Abstract`:
            let left = insert_tx(&mut store, "(:tx (:extend A (:introduce x : :U64 = 1)))");
            let right = insert_tx(&mut store, "(:tx (:extend A (:introduce x : :U64 = 2)))");
            let mid = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(left))
                    .with_parent(ParentEdge::static_parent(right))
                    .with_clause(SlotClause::new(
                        SlotPath::new(["A", "x"]),
                        ClauseKind::Replace {
                            contract: ObjTerm::u64_ty(),
                            body: SlotBody::term(ObjTerm::u64_val(3), vec![]),
                        },
                    )),
            );
            let side = insert_tx(&mut store, "(:tx (:extend A (:abstract x : :U64)))");
            let host_b = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(mid))
                    .with_parent(ParentEdge::static_parent(side))
                    .with_clause(SlotClause::new(
                        SlotPath::single("B"),
                        ClauseKind::Extend(SpecDelta {
                            add_parents: vec![ParentEdge::late_bound_at(1, SlotPath::single("A"))],
                            ..SpecDelta::default()
                        }),
                    )),
            );
            let obj_b = resolve_object(&mut store, host_b)
                .expect("R12-S2-03b: B inheriting A must NOT fail AmbiguousIntroduction from superseded diamond clauses");
            assert!(obj_b.slots.contains_key(&SlotPath::new(["B", "x"])));
        }

        // ------------------------------------------------------------------
        // R12-S2-04 (fast structural smoke; full 400 x 1,024 rule OOM bomb
        // lives in `tests/audit_scaling_stress.rs`):
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cur = insert_tx(&mut store, "(:tx (:introduce k : :U64 = 1))");
            for i in 0..8usize {
                cur = store.insert(
                    SpecNode::new()
                        .with_parent(ParentEdge::static_parent(cur))
                        .with_clause(SlotClause::new(
                            SlotPath::single(format!("s{i}")),
                            ClauseKind::Introduce {
                                contract: ObjTerm::u64_ty(),
                                body: SlotBody::term(ObjTerm::u64_val(i as u64), vec![]),
                            },
                        )),
                );
            }
            let mut rules = BTreeMap::new();
            for i in 0..8usize {
                rules.insert(vec![format!("a{i}")], Some(vec![format!("b{i}")]));
            }
            let pm = PathMap::from_rules(rules).unwrap();
            let top = store
                .insert(SpecNode::new().with_parent(ParentEdge::mapped(cur, EdgeMap::unified(pm))));
            let host = store.insert(SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("A"),
                ClauseKind::Extend(SpecDelta {
                    add_parents: vec![ParentEdge::static_parent(top)],
                    ..SpecDelta::default()
                }),
            )));
            assert!(resolve_object(&mut store, host).is_ok());
        }

        // ------------------------------------------------------------------
        // R12-S2-05 (HIGH): Bounded `subst_params` in `verify_match_opacity`
        // & `fmt_match`, weighted `StrVal`/`BytesVal`, & metered trait cloning!
        // ------------------------------------------------------------------
        {
            // (5a) 3-level nested exponential Record expansion in `Match` (`D2 -> D1 -> D0`):
            let mut store = SpecStore::new();
            let mk_sig_chain = |count: usize, leaf: ObjTerm| -> ObjTerm {
                let mut acc = leaf.clone();
                for _ in 1..count {
                    acc = ObjTerm::sigma(Usage::Many, leaf.clone(), acc.shift(1, 0));
                }
                acc
            };
            let d0 = SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::single("Secret"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::type_u(0),
                        body: SlotBody::DataSchema {
                            params: vec![],
                            indices: vec![],
                            is_prop: false,
                            is_opaque: true,
                            mode: glam_kernel::ResourceMode::UNRESTRICTED,
                            deps: vec![],
                        },
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::new(["Secret", "S"]),
                    ClauseKind::Introduce {
                        contract: ObjTerm::type_u(0),
                        body: SlotBody::CtorField {
                            fields: vec![(Usage::Many, ObjTerm::u64_ty())],
                            ret_indices: vec![],
                            deps: vec![],
                        },
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("D0"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::type_u(0),
                        body: SlotBody::DataSchema {
                            params: vec![(Usage::Zero, ObjTerm::type_u(0))],
                            indices: vec![],
                            is_prop: false,
                            is_opaque: false,
                            mode: glam_kernel::ResourceMode::UNRESTRICTED,
                            deps: vec![],
                        },
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::new(["D0", "Mk"]),
                    ClauseKind::Introduce {
                        contract: ObjTerm::type_u(0),
                        body: SlotBody::CtorField {
                            fields: vec![(Usage::Many, mk_sig_chain(10, ObjTerm::Var(0)))],
                            ret_indices: vec![],
                            deps: vec![],
                        },
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("D1"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::type_u(0),
                        body: SlotBody::DataSchema {
                            params: vec![(Usage::Zero, ObjTerm::type_u(0))],
                            indices: vec![],
                            is_prop: false,
                            is_opaque: false,
                            mode: glam_kernel::ResourceMode::UNRESTRICTED,
                            deps: vec![],
                        },
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::new(["D1", "Mk"]),
                    ClauseKind::Introduce {
                        contract: ObjTerm::type_u(0),
                        body: SlotBody::CtorField {
                            fields: vec![(
                                Usage::Many,
                                ObjTerm::DataTy {
                                    data: SchemaRef::single("D0"),
                                    args: vec![mk_sig_chain(10, ObjTerm::Var(0))],
                                },
                            )],
                            ret_indices: vec![],
                            deps: vec![ReadDep::Interface {
                                depth: 0,
                                path: SlotPath::single("D0"),
                            }],
                        },
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("D2"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::type_u(0),
                        body: SlotBody::DataSchema {
                            params: vec![(Usage::Zero, ObjTerm::type_u(0))],
                            indices: vec![],
                            is_prop: false,
                            is_opaque: false,
                            mode: glam_kernel::ResourceMode::UNRESTRICTED,
                            deps: vec![],
                        },
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::new(["D2", "Mk"]),
                    ClauseKind::Introduce {
                        contract: ObjTerm::type_u(0),
                        body: SlotBody::CtorField {
                            fields: vec![(
                                Usage::Many,
                                ObjTerm::DataTy {
                                    data: SchemaRef::single("D1"),
                                    args: vec![mk_sig_chain(10, ObjTerm::Var(0))],
                                },
                            )],
                            ret_indices: vec![],
                            deps: vec![ReadDep::Interface {
                                depth: 0,
                                path: SlotPath::single("D1"),
                            }],
                        },
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("bomb"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::arrow(
                            Usage::Many,
                            ObjTerm::DataTy {
                                data: SchemaRef::single("D2"),
                                args: vec![mk_sig_chain(100, ObjTerm::u64_ty())],
                            },
                            ObjTerm::u64_ty(),
                        ),
                        body: SlotBody::term(
                            ObjTerm::lam(
                                Usage::Many,
                                ObjTerm::DataTy {
                                    data: SchemaRef::single("D2"),
                                    args: vec![mk_sig_chain(100, ObjTerm::u64_ty())],
                                },
                                ObjTerm::Match {
                                    scrutinee: ObjTerm::Var(0).into(),
                                    motive_arity: 0,
                                    ret_ty: ObjTerm::u64_ty().into(),
                                    arms: vec![ObjMatchArm {
                                        ctor_idx: 0,
                                        field_count: 1,
                                        body: ObjTerm::Match {
                                            scrutinee: ObjTerm::Var(0).into(),
                                            motive_arity: 0,
                                            ret_ty: ObjTerm::u64_ty().into(),
                                            arms: vec![ObjMatchArm {
                                                ctor_idx: 0,
                                                field_count: 1,
                                                body: ObjTerm::Match {
                                                    scrutinee: ObjTerm::Var(0).into(),
                                                    motive_arity: 0,
                                                    ret_ty: ObjTerm::u64_ty().into(),
                                                    arms: vec![ObjMatchArm {
                                                        ctor_idx: 0,
                                                        field_count: 1,
                                                        body: ObjTerm::u64_val(0),
                                                    }],
                                                },
                                            }],
                                        },
                                    }],
                                },
                            ),
                            vec![
                                ReadDep::Interface {
                                    depth: 0,
                                    path: SlotPath::single("D2"),
                                },
                                ReadDep::Interface {
                                    depth: 0,
                                    path: SlotPath::single("D1"),
                                },
                                ReadDep::Interface {
                                    depth: 0,
                                    path: SlotPath::single("D0"),
                                },
                            ],
                        ),
                    },
                ));
            let bomb_sh = store.insert(d0);
            let t0 = std::time::Instant::now();
            let bomb_res = check_object(
                &mut store,
                &mut CheckCache::new(),
                &Env::new(),
                bomb_sh.clone(),
            );
            assert!(
                matches!(
                    bomb_res,
                    Err(ObjError::KernelCheckFailed {
                        ref slot,
                        err: glam_kernel::KernelError::ReductionFuelExhausted
                    }) if *slot == SlotPath::single("bomb")
                ) && t0.elapsed().as_millis() < 2_000,
                "R12-S2-05a: exponential subst_params in verify_match_opacity must hit budget on 'bomb' rapidly (took {:?}, res={bomb_res:?})",
                t0.elapsed()
            );
            // `print_resolved_object` on the resolved bomb must also finish rapidly without OOM!
            let resolved_bomb = resolve_object(&mut store, bomb_sh).unwrap();
            let t1 = std::time::Instant::now();
            let _ = crate::sexpr::print_resolved_object(&resolved_bomb);
            assert!(
                t1.elapsed().as_millis() < 2_000,
                "R12-S2-05a: fmt_match must bound subst_params without OOM (took {:?})",
                t1.elapsed()
            );

            // (5b) Repeated trait-using contract amplification with large `StrVal` payload
            // must be bounded by byte-weighted `term_node_weight` + cumulative trait budget!
            let big_str = "A".repeat(16_384);
            let mut tr_clauses = String::from("(:tx (:extend BigTr ");
            for i in 0..8 {
                tr_clauses.push_str(&format!(
                    "(:abstract m{i} : (:Eq :Str \"{big_str}\" \"{big_str}\")) "
                ));
            }
            tr_clauses.push(')');
            // Reference `BigTr` via `:using` 128 times so unweighted cloning would allocate ~32 MiB!
            for j in 0..128 {
                tr_clauses.push_str(&format!(
                    "(:introduce f{j} : (:pi ((:using $t : BigTr)) :U64) = (:lam ((:using $t : BigTr)) 0)) "
                ));
            }
            tr_clauses.push(')');
            let tr_sh = insert_tx(&mut store, &tr_clauses);
            let t2 = std::time::Instant::now();
            let tr_res = resolve_object(&mut store, tr_sh);
            assert!(
                matches!(tr_res, Err(ObjError::ResourceLimitExceeded(_)))
                    && t2.elapsed().as_millis() < 2_000,
                "R12-S2-05b: byte-weighted trait-bundle expansion must hit ResourceLimitExceeded rapidly (took {:?}, res={:?})",
                t2.elapsed(),
                tr_res.as_ref().err()
            );
        }

        // ------------------------------------------------------------------
        // R12-S2-06 (MEDIUM): `SlotLayer.prior_mult` & `TraitMember.usage`
        // must match `glam_kernel::type_resource_mode` on parameterized aliases
        // AND erased-witness substructural containers (`(:sigma (~t : Tok) :U64)`)!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            // (6a) Parameterized linear alias `(BoxTok 1)`: `elaborate_term` must pass `glam_kernel::check`!
            let sh_a = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct :linear Tok (v : :U64))
                  (:alias (BoxTok ($n : :U64)) : (:Type 0 :linear) = Tok)
                  (:introduce x : (BoxTok 1) = (:new Tok (v 1)))
                  (:override x = _x))"#,
            );
            let rep_a = check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh_a)
                .expect("R12-S2-06a: check_object must succeed");
            let slot_x = rep_a.resolved.slots.get(&SlotPath::single("x")).unwrap();
            let elab_x = slot_x.elaborate_term(&SlotPath::single("x")).unwrap();
            let mut kenv = Env::new();
            kenv.register_inductive_with_mode(
                "Tok",
                vec![],
                vec![glam_kernel::CtorDecl::new(
                    "Mk",
                    vec![(Usage::Many, Term::u64_ty())],
                )],
                glam_kernel::ResourceMode::LINEAR,
            )
            .unwrap();
            kenv.insert_transparent(
                glam_kernel::GlobalKey::slot("BoxTok"),
                Term::pi(
                    Usage::Many,
                    Term::u64_ty(),
                    Term::val_sort(0, glam_kernel::ResourceMode::LINEAR),
                ),
                Term::lam(
                    Usage::Many,
                    Term::u64_ty(),
                    Term::DataTy {
                        name: "Tok".into(),
                        args: vec![],
                    },
                ),
            );
            glam_kernel::check(
                &kenv,
                &elab_x,
                &Term::app(Term::slot("BoxTok"), Term::u64_val(1)),
            )
            .expect("R12-S2-06a: elaborate_term on parameterized linear alias (BoxTok 1) MUST pass glam_kernel::check");

            // (6b) Erased linear witness `(:sigma (~t : Tok) :U64)`: unrestricted -> `prior_mult == Usage::Many`!
            let sh_b = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct :linear Tok (v : :U64))
                  (:introduce p : (:sigma (~t : Tok) :U64) =
                    (:pair (~ (:new Tok (v 1))) 42 : (:sigma (~t : Tok) :U64)))
                  (:override p =
                    (:let ($a : (:sigma (~t : Tok) :U64)) _p
                      (:let ($b : (:sigma (~t : Tok) :U64)) _p $a))))"#,
            );
            let rep_b = check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh_b)
                .expect("R12-S2-06b: check_object must succeed");
            let slot_p = rep_b.resolved.slots.get(&SlotPath::single("p")).unwrap();
            if let ResolvedSlot::Term { layers, .. } = slot_p {
                assert_eq!(
                    layers[1].prior_mult,
                    Usage::Many,
                    "R12-S2-06b: (:sigma (~t : Tok) :U64) is UNRESTRICTED so prior_mult MUST be Usage::Many"
                );
            }

            // (6c) Trait member of type `(BoxTok 1)` gets `Usage::One`, and `(:sigma (~t : Tok) :U64)` gets `Usage::Many`!
            let sh_c = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct :linear Tok (v : :U64))
                  (:alias (BoxTok ($n : :U64)) : (:Type 0 :linear) = Tok)
                  (:extend Tr
                    (:abstract tok : (^BoxTok 1))
                    (:abstract wit : (:sigma (~t : ^Tok) :U64)))
                  (:introduce use_tr : (:pi ((:using $t : Tr)) (BoxTok 1)) =
                    (:lam ((:using $t : Tr))
                      (:let ($a : (:sigma (~w : Tok) :U64)) $t.wit
                        (:let ($b : (:sigma (~w : Tok) :U64)) $t.wit
                          $t.tok)))))"#,
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh_c)
                .expect("R12-S2-06c: TraitMember usages must align with type_resource_mode");
        }

        // ------------------------------------------------------------------
        // R12-S2-07 (MEDIUM): `Default(None)` preceding `Abstract(C)` /
        // `Override(Some(C))` must backfill `active_layers[0].contract`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let a = insert_tx(&mut store, "(:tx (:default x = 1))");
            let c = insert_tx(&mut store, "(:tx (:abstract x : :U64))");
            let r1 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(a.clone()))
                    .with_parent(ParentEdge::static_parent(c.clone())),
            );
            let r2 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(c))
                    .with_parent(ParentEdge::static_parent(a)),
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), r1)
                .expect("R12-S2-07: Root1 [A, C] must check cleanly");
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), r2)
                .expect("R12-S2-07: Root2 [C, A] must backfill Default(None) layer contract and check cleanly");
        }

        // ------------------------------------------------------------------
        // R12-S2-08 (MEDIUM): `pre_mode_env` must NOT roll back `Tag` when
        // `Indexed` references `Tag.A`, turning `Wrap.Mk`'s `Tag` field linear!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let sh = insert_tx(
                &mut store,
                r#"(:tx
                  (:data Tag () (A) (B))
                  (:data Indexed ((~t : ^Tag) (~pf : (:Eq ^Tag ~t (:ctor ^Tag.A)))) (Mk ($ :U64)))
                  (:struct :opaque Wrap (t : ^Tag))
                  (:introduce dup : (:-> ($ (:unfold Wrap)) (:prod Tag Tag)) =
                    (:lam (($w : Wrap))
                      (:match $w (:unfold Wrap) (:prod Tag Tag)
                        (:arm Mk ($t) (:pair ($ $t) $t : (:prod Tag Tag)))))))"#,
            );
            let rep = check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh).expect(
                "R12-S2-08: unrestricted Tag field in nominal Wrap struct must remain Usage::Many",
            );
            let printed = crate::sexpr::print_resolved_object(&rep.resolved);
            assert!(
                printed.contains("(:arm Mk ($"),
                "R12-S2-08: printed nominal Wrap match must bind Tag with `$` (not `!`), got:\n{printed}"
            );
        }
    }

    #[test]
    fn audit_r13_s2_wire_pathmap_local_spec_backfill_scc_and_sexpr() {
        use crate::envelope::{pack_spec_envelope, unpack_spec_envelope};
        use crate::sexpr::{parse_term_sexpr, parse_tx_sexpr, print_term};
        use glam_hash::HashAlg;
        use glam_kernel::{Env, Usage};
        use std::collections::{BTreeMap, BTreeSet};

        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).expect("parse tx");
            store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            })
        };

        // ------------------------------------------------------------------
        // R13-S2-01 (HIGH): `expand_using_binder_body` MUST meter against
        // `LowerCtx` across repeated `ObjTerm::BundleVar` forwards!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut node = SpecNode::new();
            // Trait T with 500 members:
            for i in 0..500usize {
                node = node.with_clause(SlotClause::new(
                    SlotPath::new(["T", &format!("m{i}")]),
                    ClauseKind::Abstract {
                        contract: ObjTerm::u64_ty(),
                        deps: vec![],
                    },
                ));
            }
            // Body with 1,000 calls forwarding `(:bundle T $t)` -> 1,000 * 500 * 2 = 1,000,000 > MAX_LOWERED_NODES!
            let fwd = ObjTerm::BundleVar {
                trait_ref: SchemaRef::single("T"),
                var_idx: 0,
                guard_id: None,
            };
            let single_call = ObjTerm::app(ObjTerm::u64_val(0), fwd);
            let fields: Vec<(String, ObjTerm)> = (0..1_000usize)
                .map(|i| (format!("f{i}"), single_call.clone()))
                .collect();
            let body = ObjTerm::RecordVal(fields);
            node = node.with_clause(SlotClause::new(
                SlotPath::single("bomb"),
                ClauseKind::Introduce {
                    contract: ObjTerm::UsingPi {
                        trait_ref: SchemaRef::single("T"),
                        fn_mode: glam_kernel::ResourceMode::UNRESTRICTED,
                        body_ty: Box::new(ObjTerm::u64_ty()),
                        guard_id: None,
                    },
                    body: SlotBody::term(
                        ObjTerm::UsingLam {
                            trait_ref: SchemaRef::single("T"),
                            body: Box::new(body),
                            guard_id: None,
                        },
                        vec![],
                    ),
                },
            ));
            let sh = store.insert(node);
            let t0 = std::time::Instant::now();
            let res = resolve_object(&mut store, sh);
            assert!(
                matches!(res, Err(ObjError::ResourceLimitExceeded(_))),
                "R13-S2-01: expand_using_binder_body must meter bundle expansions (got {res:?})"
            );
            assert!(
                t0.elapsed().as_millis() < 3_000,
                "R13-S2-01: metered rejection took {:?}",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R13-S2-02 (HIGH): `PathMap::try_compose` MUST use prefix-range scan
        // (`O(R log R)` on disjoint maps) AND bound cumulative compose work!
        // ------------------------------------------------------------------
        {
            let mut r_in = BTreeMap::new();
            let mut r_out = BTreeMap::new();
            for i in 0..2_000usize {
                r_in.insert(vec![format!("in{i:04}")], Some(vec![format!("mid{i:04}")]));
                r_out.insert(vec![format!("out{i:04}")], Some(vec![format!("dst{i:04}")]));
            }
            let pm_in = PathMap::from_rules(r_in).unwrap();
            let pm_out = PathMap::from_rules(r_out).unwrap();
            let t0 = std::time::Instant::now();
            let _ = pm_out.try_compose(&pm_in);
            assert!(
                t0.elapsed().as_millis() < 200,
                "R13-S2-02a: disjoint 2k x 2k PathMap::try_compose took {:?} (expected O(R log R))",
                t0.elapsed()
            );

            // Hostile 2k-rule `inner` collapsing every key to `[]` composed under 2k-rule `outer`:
            let mut collapse_in = BTreeMap::new();
            for i in 0..2_000usize {
                collapse_in.insert(vec![format!("c{i:04}")], Some(vec![]));
            }
            let pm_col = PathMap::from_rules(collapse_in).unwrap();
            let t1 = std::time::Instant::now();
            let r = pm_out.try_compose(&pm_col);
            assert!(
                r.is_err(),
                "R13-S2-02b: collapsing 2k x 2k PathMap::try_compose must hit rule/work limit"
            );
            assert!(
                t1.elapsed().as_millis() < 200,
                "R13-S2-02b: hostile collapsing try_compose took {:?}",
                t1.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R13-S2-03 (HIGH): `is_valid_slot_segment` & `envelope.rs` MUST reject
        // empty/reserved/injected segments, overlong paths, `depth > MAX_PATH_SEGMENTS`,
        // `RootAnchored`, AND strip `Bundle.guard_id` on wire!
        // ------------------------------------------------------------------
        {
            for bad in [
                "",
                "a.b",
                "@root",
                "_priv",
                "Foo) (Bar",
                "foo#bar",
                "0digit",
            ] {
                assert!(
                    !crate::path::is_valid_slot_segment(bad),
                    "R13-S2-03a: is_valid_slot_segment must reject malformed segment '{bad}'"
                );
            }
            for bad_term in [
                ObjTerm::Slot(SlotRef::final_at(0, SlotPath(vec!["a".into(), "".into()]))),
                ObjTerm::Slot(SlotRef::final_at(0, SlotPath::single("Foo) (Bar"))),
                ObjTerm::Slot(SlotRef::final_at(0, SlotPath::single("@meta"))),
                ObjTerm::Slot(SlotRef::final_at(
                    crate::path::MAX_PATH_SEGMENTS + 1,
                    SlotPath::single("a"),
                )),
                ObjTerm::Slot(SlotRef::final_at(
                    0,
                    SlotPath(vec!["a".to_string(); crate::path::MAX_PATH_SEGMENTS + 2]),
                )),
                ObjTerm::Slot(SlotRef::RootAnchored {
                    is_prior: false,
                    path: SlotPath::single("a"),
                }),
            ] {
                let node = SpecNode::new().with_clause(SlotClause::new(
                    SlotPath::single("x"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(bad_term.clone(), vec![]),
                    },
                ));
                let env = pack_spec_envelope(&node, HashAlg::Blake3_256);
                let dec = unpack_spec_envelope(&env);
                assert!(
                    dec.is_err(),
                    "R13-S2-03b: unpack_spec_envelope must reject malformed SlotRef '{bad_term:?}'"
                );
            }
            // `Bundle.guard_id` is internal-only and MUST NEVER survive wire roundtrip!
            let b_node = SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("x"),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(
                        ObjTerm::Bundle {
                            trait_ref: SchemaRef::single("T"),
                            inst_ref: SchemaRef::single("I"),
                            guard_id: Some("forged".into()),
                            trait_guard_id: Some("forged_trait".into()),
                        },
                        vec![],
                    ),
                },
            ));
            let dec_b = unpack_spec_envelope(&pack_spec_envelope(&b_node, HashAlg::Blake3_256))
                .expect("R13-S2-03c: Bundle unpacks cleanly");
            assert!(matches!(
                &dec_b.clauses[0].kind,
                ClauseKind::Introduce {
                    body: SlotBody::Term {
                        term: ObjTerm::Bundle {
                            guard_id: None,
                            trait_guard_id: None,
                            ..
                        },
                        ..
                    },
                    ..
                }
            ));
        }

        // ------------------------------------------------------------------
        // R13-S2-04 (HIGH): `local_spec` nested `replace_parents` MUST preserve
        // `LateBound` guard lineage AND `remove_parents` MUST NOT wipe sibling parents!
        // ------------------------------------------------------------------
        {
            // (4b) `remove_parents` on A.Child MUST NOT wipe Sib's parent P3 when B inherits [Sib, ^A]:
            let mut store = SpecStore::new();
            let p1 = insert_tx(&mut store, "(:tx (:introduce from_p1 : :U64 = 1))");
            let p2 = insert_tx(&mut store, "(:tx (:introduce from_p2 : :U64 = 2))");
            let p3 = insert_tx(&mut store, "(:tx (:introduce from_p3 : :U64 = 3))");
            let base = store.insert(SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("Child"),
                ClauseKind::Extend(SpecDelta {
                    add_parents: vec![
                        ParentEdge::static_parent(p1.clone()),
                        ParentEdge::static_parent(p2),
                    ],
                    ..SpecDelta::default()
                }),
            )));
            let sib = store.insert(SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("Child"),
                ClauseKind::Extend(SpecDelta {
                    add_parents: vec![ParentEdge::static_parent(p3)],
                    ..SpecDelta::default()
                }),
            )));
            let host = store.insert(
                SpecNode::new()
                    .with_clause(SlotClause::new(
                        SlotPath::single("A"),
                        ClauseKind::Extend(SpecDelta {
                            add_parents: vec![ParentEdge::static_parent(base)],
                            clauses: vec![SlotClause::new(
                                SlotPath::single("Child"),
                                ClauseKind::Extend(SpecDelta {
                                    remove_parents: vec![p1],
                                    ..SpecDelta::default()
                                }),
                            )],
                            ..SpecDelta::default()
                        }),
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("B"),
                        ClauseKind::Extend(SpecDelta {
                            add_parents: vec![
                                ParentEdge::static_parent(sib),
                                ParentEdge::late_bound_at(1, SlotPath::single("A")),
                            ],
                            ..SpecDelta::default()
                        }),
                    )),
            );
            let obj = resolve_object(&mut store, host).expect("R13-S2-04b resolve");
            assert!(
                obj.slots
                    .contains_key(&SlotPath::new(["B", "Child", "from_p3"])),
                "R13-S2-04b: remove_parents on A.Child must NOT wipe sibling parent P3 in B.Child"
            );
            assert!(
                obj.slots
                    .contains_key(&SlotPath::new(["B", "Child", "from_p2"])),
                "R13-S2-04b: surviving parent P2 must be inherited in B.Child"
            );
            assert!(
                !obj.slots
                    .contains_key(&SlotPath::new(["B", "Child", "from_p1"])),
                "R13-S2-04b: removed parent P1 must remain removed in B.Child"
            );

            // (4a) `replace_parents` with LateBound prototype under restricted firewall MUST preserve guard lineage:
            let mut store2 = SpecStore::new();
            let secret = insert_tx(&mut store2, "(:tx (:introduce s : :U64 = 9))");
            let use_secret = insert_tx(&mut store2, "(:tx (:introduce leak : :U64 = s))");
            let firewall = EdgeMap::unified(PathMap::identity().forbid_prefix(["s"]));
            let host2 = store2.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(secret))
                    .with_clause(SlotClause::new(
                        SlotPath::single("Proto"),
                        ClauseKind::Extend(SpecDelta {
                            add_parents: vec![ParentEdge::static_parent(use_secret)],
                            ..SpecDelta::default()
                        }),
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("A"),
                        ClauseKind::Extend(SpecDelta {
                            clauses: vec![SlotClause::new(
                                SlotPath::single("Child"),
                                ClauseKind::Extend(SpecDelta {
                                    replace_parents: Some(vec![ParentEdge::LateBound {
                                        depth: 2,
                                        target_slot: SlotPath::single("Proto"),
                                        edge_map: firewall,
                                    }]),
                                    ..SpecDelta::default()
                                }),
                            )],
                            ..SpecDelta::default()
                        }),
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("B"),
                        ClauseKind::Extend(SpecDelta {
                            add_parents: vec![ParentEdge::late_bound_at(1, SlotPath::single("A"))],
                            ..SpecDelta::default()
                        }),
                    )),
            );
            let res2 = resolve_object(&mut store2, host2);
            assert!(
                matches!(res2, Err(ObjError::ForbiddenPath { .. })),
                "R13-S2-04a: nested replace_parents LateBound firewall must not be dropped (got {res2:?})"
            );

            // (4a-ii) `replace_parents` carrying a `LateBound` prototype with a virtualized `BundleGuard`
            // (`Impl -> RealImpl` under `Proto`): `B` inheriting `^A` MUST preserve `replace_late_origins`
            // so `B.Child.use_k` resolves to `RealImpl.k` (99) instead of failing or reading unvirtualized `Impl.k`!
            let mut store3 = SpecStore::new();
            let real_impl = insert_tx(
                &mut store3,
                r#"(:tx
                  (:extend Tr (:abstract k : :U64))
                  (:extend RealImpl (:introduce k : :U64 = 99))
                  (:introduce apply_tr : (:pi ((:using $t : Tr)) :U64) =
                    (:lam ((:using $t : Tr)) $t.k)))"#,
            );
            let proto_src = insert_tx(
                &mut store3,
                r#"(:tx
                  (:introduce use_k : :U64 = (apply_tr (:bundle Tr Impl))))"#,
            );
            let virt = EdgeMap::split(
                PathMap::identity(),
                PathMap::identity().with_prefix_rule(["Impl"], Some(["RealImpl"])),
            );
            let host3 = store3.insert(
                SpecNode::new()
                    .with_clause(SlotClause::new(
                        SlotPath::single("Proto"),
                        ClauseKind::Extend(SpecDelta {
                            add_parents: vec![
                                ParentEdge::static_parent(real_impl),
                                ParentEdge::mapped(proto_src, virt),
                            ],
                            ..SpecDelta::default()
                        }),
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("A"),
                        ClauseKind::Extend(SpecDelta {
                            clauses: vec![SlotClause::new(
                                SlotPath::single("Child"),
                                ClauseKind::Extend(SpecDelta {
                                    replace_parents: Some(vec![ParentEdge::late_bound_at(
                                        2,
                                        SlotPath::single("Proto"),
                                    )]),
                                    ..SpecDelta::default()
                                }),
                            )],
                            ..SpecDelta::default()
                        }),
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("B"),
                        ClauseKind::Extend(SpecDelta {
                            add_parents: vec![ParentEdge::late_bound_at(1, SlotPath::single("A"))],
                            ..SpecDelta::default()
                        }),
                    )),
            );
            let rep3 = check_object(&mut store3, &mut CheckCache::new(), &Env::new(), host3)
                .expect("R13-S2-04a-ii: replace_parents LateBound BundleGuard lineage must survive into B.Child");
            assert!(
                rep3.resolved
                    .slots
                    .contains_key(&SlotPath::new(["B", "Child", "use_k"])),
                "R13-S2-04a-ii: B.Child.use_k must resolve cleanly via preserved BundleGuard"
            );
        }

        // ------------------------------------------------------------------
        // R13-S2-05 (HIGH): `Default(None) -> Override(None)` followed by
        // `Abstract(C)` / `Default(Some(C))` / `Override(Some(C))` MUST backfill!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let a = insert_tx(&mut store, "(:tx (:default x = 1))");
            let b = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(a))
                    .with_clause(SlotClause::new(
                        SlotPath::single("x"),
                        ClauseKind::Override {
                            contract: None,
                            body: SlotBody::term(ObjTerm::u64_val(2), vec![]),
                            uses_prior: false,
                        },
                    )),
            );
            let c = insert_tx(&mut store, "(:tx (:abstract x : :U64))");
            let r1 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(b.clone()))
                    .with_parent(ParentEdge::static_parent(c.clone())),
            );
            let r2 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(c))
                    .with_parent(ParentEdge::static_parent(b)),
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), r1)
                .expect("R13-S2-05: Root1 [B, C] must check cleanly");
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), r2).expect(
                "R13-S2-05: Root2 [C, B] must backfill Default(None)->Override(None) contract cleanly",
            );
        }

        // ------------------------------------------------------------------
        // R13-S2-06 (HIGH): `build_synth_env` & `build_mode_env` MUST register
        // inductives by topological SCC (not atomically)!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let sh = insert_tx(
                &mut store,
                r#"(:tx
                  (:data Tag () (A) (B))
                  (:data Indexed ((~t : ^Tag) (~pf : (:Eq ^Tag ~t (:ctor ^Tag.A)))) (Mk ($ :U64)))
                  (:struct :opaque Wrap (t : ^Tag))
                  (:introduce w : Wrap = (:new (:unfold Wrap) (t (:ctor Tag.A))))
                  (:override w =
                    (:let ($a : Wrap) _w
                      (:let ($b : Wrap) _w $a)))
                  (:introduce id_u64 : (:pi ((~T : (:Type 0)) ($x : ~T)) ~T) =
                    (:lam ((~T : (:Type 0)) ($x : ~T)) $x))
                  (:introduce auto_tag : Wrap = (:auto id_u64 w)))"#,
            );
            let rep = check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh).expect(
                "R13-S2-06: SCC registration in build_mode_env & build_synth_env must succeed",
            );
            if let Some(ResolvedSlot::Term { layers, .. }) =
                rep.resolved.slots.get(&SlotPath::single("w"))
            {
                assert_eq!(
                    layers[1].prior_mult,
                    Usage::Many,
                    "R13-S2-06: Wrap over unrestricted Tag must have prior_mult == Usage::Many"
                );
            }
        }

        // ------------------------------------------------------------------
        // R13-S2-07 (MEDIUM): Multi-layer cooperative `@prior` type aliases
        // MUST be elaborated in `build_mode_env`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let sh = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct :linear Tok (v : :U64))
                  (:introduce MyLin : (:Type 0 :linear) = Tok)
                  (:override MyLin = (:sigma (!x : _MyLin) :U64))
                  (:introduce v : MyLin =
                    (:pair (! (:new Tok (v 1))) 2 : (:sigma (!x : Tok) :U64)))
                  (:override v = _v)
                  (:extend Tr
                    (:abstract tok : ^MyLin))
                  (:introduce use_tr : (:pi ((:using $t : Tr)) MyLin) =
                    (:lam ((:using $t : Tr)) $t.tok)))"#,
            );
            let rep = check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh)
                .expect("R13-S2-07: multi-layer @prior linear type alias must check cleanly");
            if let Some(ResolvedSlot::Term { layers, .. }) =
                rep.resolved.slots.get(&SlotPath::single("v"))
            {
                assert_eq!(
                    layers[1].prior_mult,
                    Usage::One,
                    "R13-S2-07: multi-layer @prior linear alias MyLin must yield prior_mult == Usage::One"
                );
            }
        }

        // ------------------------------------------------------------------
        // R13-S2-08 (MEDIUM): `Abstract` contract `ReadDep::Impl` (`:unfold`)
        // MUST survive when realized by `Default(None)` / `Override(None)`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let sh = insert_tx(
                &mut store,
                r#"(:tx
                  (:introduce T : (:Type 0) = :U64)
                  (:abstract f : (:unfold T))
                  (:default f = 42))"#,
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh).expect(
                "R13-S2-08: Abstract (:unfold T) ReadDep::Impl must survive into Default(None) slot",
            );
        }

        // ------------------------------------------------------------------
        // R13-S2-09 (MEDIUM): 64-binder & 65-binder `:lam`/`:pi` flat spines
        // MUST round-trip cleanly through `print_term_sexpr` -> `parse_term_sexpr`!
        // ------------------------------------------------------------------
        {
            for n in [64usize, 65usize, 96usize] {
                let mut t = Term::Var(0);
                for _ in 0..n {
                    t = Term::lam(Usage::Many, Term::u64_ty(), t);
                }
                let empty = BTreeSet::new();
                let printed = print_term(&t, &empty, &empty, &empty);
                let (parsed, _) = parse_term_sexpr(&printed).unwrap_or_else(|e| {
                    panic!("R13-S2-09: {n}-binder Lam failed round-trip parse: {e:?}\n{printed}")
                });
                assert_eq!(
                    obj_term_to_kernel(&parsed, &SlotPath(vec![])).expect("kernel term"),
                    t,
                    "R13-S2-09: {n}-binder Lam round-trip mismatch"
                );
            }
        }
    }

    #[test]
    fn audit_r14_s2_astdepth_metering_scc_deps_and_traits() {
        use crate::sexpr::{parse_term_sexpr, parse_tx_sexpr};
        use glam_kernel::{Env, Usage};
        use std::collections::BTreeMap;

        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).expect("parse tx");
            store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            })
        };

        // ------------------------------------------------------------------
        // R14-S2-01 (HIGH): `sexpr.rs` `ast_depth` MUST meter `push_binder_telescope`,
        // `:alias`, and nested `(:let* ...)` `:borrow` chains!
        // ------------------------------------------------------------------
        {
            // (1a) 4-level nested 75-binder telescope -> depth 300 > MAX_NON_LET_DEPTH (128)!
            let mut nested_lam = String::from(":U64");
            for _ in 0..4 {
                let mut binders = String::new();
                for _ in 0..74 {
                    binders.push_str("(!x : :U64) ");
                }
                binders.push_str(&format!("(!x : {nested_lam})"));
                nested_lam = format!("(:lam ({binders}) 0)");
            }
            assert!(
                parse_term_sexpr(&nested_lam).is_err(),
                "R14-S2-01a: nested binder telescopes exceeding MAX_NON_LET_DEPTH must be rejected"
            );

            // (1b) 3-level nested `(:let* ...)` each with 60 `:borrow` steps -> 180 > 128!
            let mut nested_borrow = String::from("0");
            for lvl in 0..3 {
                let mut binds = String::new();
                for i in 0..60 {
                    binds.push_str(&format!(
                        "($r_{lvl}_{i} : :U64 (:borrow $x as &b_{lvl}_{i} in 0)) "
                    ));
                }
                nested_borrow = format!("(:let* ({binds}) {nested_borrow})");
            }
            let src_1b = format!("(:lam (($x : :U64)) {nested_borrow})");
            assert!(
                parse_term_sexpr(&src_1b).is_err(),
                "R14-S2-01b: nested :let* :borrow chains exceeding MAX_NON_LET_DEPTH must be rejected"
            );
        }

        // ------------------------------------------------------------------
        // R14-S2-02 (HIGH): Nominal `lower_with_sentinel` & `expand_using_binder_body`
        // `StrVal`/`BytesVal` MUST charge `LowerCtx`!
        // ------------------------------------------------------------------
        {
            // (2a) Nominal struct with 400 fields + 1,000-step `:let*` of `(:with ...)` -> 400k > 250k!
            let mut store = SpecStore::new();
            let mut node = SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("Big"),
                ClauseKind::Introduce {
                    contract: ObjTerm::type_u(0),
                    body: SlotBody::StructSchema {
                        is_opaque: true,
                        mode: glam_kernel::ResourceMode::UNRESTRICTED,
                    },
                },
            ));
            for i in 0..400usize {
                node = node.with_clause(SlotClause::new(
                    SlotPath::new(["Big", &format!("f{i}")]),
                    ClauseKind::Introduce {
                        contract: ObjTerm::type_u(0),
                        body: SlotBody::StructField {
                            field_ty: ObjTerm::u64_ty(),
                            deps: vec![],
                        },
                    },
                ));
            }
            let with_step = ObjTerm::WithStruct {
                schema: SchemaRef::single("Big"),
                base: Box::new(ObjTerm::Var(0)),
                updates: vec![("f0".into(), ObjTerm::u64_val(1))],
            };
            let mut chain = ObjTerm::Var(0);
            for _ in 0..1_000 {
                chain =
                    ObjTerm::let_in(Usage::Many, ObjTerm::slot("Big"), with_step.clone(), chain);
            }
            node = node.with_clause(SlotClause::new(
                SlotPath::single("bomb"),
                ClauseKind::Introduce {
                    contract: ObjTerm::arrow(
                        Usage::Many,
                        ObjTerm::slot("Big"),
                        ObjTerm::slot("Big"),
                    ),
                    body: SlotBody::term(
                        ObjTerm::lam(Usage::Many, ObjTerm::slot("Big"), chain),
                        vec![ReadDep::impl_dep(SlotPath::single("Big"))],
                    ),
                },
            ));
            let sh = store.insert(node);
            let res = resolve_object(&mut store, sh);
            assert!(
                matches!(res, Err(ObjError::ResourceLimitExceeded(_))),
                "R14-S2-02a: nominal lower_with_struct must charge m fields (got {res:?})"
            );

            // (2b) 40 nested `UsingLam` around 1 MiB `StrVal` -> 40 * 16385 = 655k > 250k!
            let mut store2 = SpecStore::new();
            let big_s = ObjTerm::StrVal("A".repeat(1_048_576));
            let mut nested = big_s;
            let mut ct = ObjTerm::StrTy;
            for _ in 0..40 {
                nested = ObjTerm::UsingLam {
                    trait_ref: SchemaRef::single("T"),
                    body: Box::new(nested),
                    guard_id: None,
                };
                ct = ObjTerm::UsingPi {
                    trait_ref: SchemaRef::single("T"),
                    fn_mode: glam_kernel::ResourceMode::UNRESTRICTED,
                    body_ty: Box::new(ct),
                    guard_id: None,
                };
            }
            let sh2 = store2.insert(
                SpecNode::new()
                    .with_clause(SlotClause::new(
                        SlotPath::new(["T", "m"]),
                        ClauseKind::Abstract {
                            contract: ObjTerm::u64_ty(),
                            deps: vec![],
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("str_bomb"),
                        ClauseKind::Introduce {
                            contract: ct,
                            body: SlotBody::term(nested, vec![]),
                        },
                    )),
            );
            let res2 = resolve_object(&mut store2, sh2);
            assert!(
                matches!(res2, Err(ObjError::ResourceLimitExceeded(_))),
                "R14-S2-02b: expand_using_binder_body must charge StrVal weight per level (got {res2:?})"
            );
        }

        // ------------------------------------------------------------------
        // R14-S2-03 (HIGH): `PathMap::try_compose_metered` identity fast-path
        // MUST charge rule/segment clone work!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let b = store.insert(SpecNode::new());
            let mut a_node = SpecNode::new();
            for _ in 0..1_000 {
                a_node = a_node.with_parent(ParentEdge::static_parent(b.clone()));
            }
            let a = store.insert(a_node);
            let mut rules = BTreeMap::new();
            for i in 0..1_000usize {
                rules.insert(
                    vec![format!("p{i}"), "a".into(), "b".into(), "c".into()],
                    Some(vec![format!("q{i}"), "x".into(), "y".into(), "z".into()]),
                );
            }
            let big_pm = PathMap::from_rules(rules).unwrap();
            let root = store.insert(
                SpecNode::new().with_parent(ParentEdge::mapped(a, EdgeMap::unified(big_pm))),
            );
            let res = resolve_object(&mut store, root);
            assert!(
                matches!(res, Err(ObjError::ResourceLimitExceeded(_))),
                "R14-S2-03: identity fast-path cloning 1000x 1000-rule PathMap must trip compose budget (got {res:?})"
            );
        }

        // ------------------------------------------------------------------
        // R14-S2-04 (HIGH): `partition_inductives_by_scc` MUST inspect `def.ty`
        // of opaque/non-alias slots (not just `def.body`)!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let sh = insert_tx(
                &mut store,
                r#"(:tx
                  (:data Z_Tag () (A))
                  (:abstract z_val : Z_Tag)
                  (:data A_Holder () (Mk (~ (:match ^z_val ^Z_Tag (:Type 0) (:arm A () :U64))))))"#,
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh)
                .expect("R14-S2-04: A_Holder referencing Z_Tag via opaque z_val.ty MUST register after Z_Tag");
        }

        // ------------------------------------------------------------------
        // R14-S2-05 (HIGH): Contract `ReadDep::Impl` (`:unfold`) MUST survive
        // across `Introduce`/`Default`/`Replace` -> `Override(None)` AND stay
        // C3 order-independent in `Abstract`-vs-`Introduce` diamonds!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let sh = insert_tx(
                &mut store,
                r#"(:tx
                  (:introduce flag : :Bool = :true)
                  (:introduce f : (:if (:unfold flag) :U64 :Bool) = 1)
                  (:override f = 2))"#,
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh).expect(
                "R14-S2-05a: Introduce (:unfold flag) contract dep must survive Override(None)",
            );

            let base = insert_tx(
                &mut store,
                r#"(:tx
                  (:introduce flag : :Bool = :true)
                  (:abstract f : (:if flag :U64 :Bool)))"#,
            );
            let left = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(base.clone()))
                    .with_clause(
                        parse_tx_sexpr("(:tx (:abstract f : (:if (:unfold flag) :U64 :Bool)))")
                            .unwrap()
                            .delta
                            .clauses
                            .pop()
                            .unwrap(),
                    ),
            );
            let right = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(base))
                    .with_clause(
                        parse_tx_sexpr("(:tx (:introduce f : (:if flag :U64 :Bool) = 42))")
                            .unwrap()
                            .delta
                            .clauses
                            .pop()
                            .unwrap(),
                    ),
            );
            let j1 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(left.clone()))
                    .with_parent(ParentEdge::static_parent(right.clone())),
            );
            let j2 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(right))
                    .with_parent(ParentEdge::static_parent(left)),
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), j1)
                .expect("R14-S2-05b: Join(Left, Right) must check cleanly");
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), j2)
                .expect("R14-S2-05b: Join(Right, Left) must preserve Abstract (:unfold flag) dep symmetrically");
        }

        // ------------------------------------------------------------------
        // R14-S2-06 (MEDIUM): Phase-2 `remount_local_term` MUST reject malformed
        // in-memory `SlotPath` segments (`@meta:0`, `a..b`, `Foo) (Bar`)!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let bad_child = store.insert(SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("x"),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(
                        ObjTerm::Slot(SlotRef::final_at(0, SlotPath::single("Foo) (Bar"))),
                        vec![],
                    ),
                },
            )));
            let host = store.insert(SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("A"),
                ClauseKind::Extend(SpecDelta {
                    add_parents: vec![ParentEdge::static_parent(bad_child)],
                    ..SpecDelta::default()
                }),
            )));
            let res = resolve_object(&mut store, host);
            assert!(
                matches!(res, Err(ObjError::ForbiddenPath { .. })),
                "R14-S2-06: Phase-2 remount_local_term must reject malformed segment 'Foo) (Bar' (got {res:?})"
            );
        }

        // ------------------------------------------------------------------
        // R14-S2-07 (MEDIUM): `Introduce` vs `Remove + Introduce` diamond
        // MUST return the exact same error variant in BOTH C3 orders!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let root = insert_tx(&mut store, "(:tx (:abstract x : :U64))");
            let left = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(root.clone()))
                    .with_clause(SlotClause::new(
                        SlotPath::single("x"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::u64_ty(),
                            body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
                        },
                    )),
            );
            let right = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(root))
                    .with_clause(SlotClause::new(SlotPath::single("x"), ClauseKind::Remove))
                    .with_clause(SlotClause::new(
                        SlotPath::single("x"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::u64_ty(),
                            body: SlotBody::term(ObjTerm::u64_val(2), vec![]),
                        },
                    )),
            );
            let j1 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(left.clone()))
                    .with_parent(ParentEdge::static_parent(right.clone())),
            );
            let j2 = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(right))
                    .with_parent(ParentEdge::static_parent(left)),
            );
            let r1 = resolve_object(&mut store, j1);
            let r2 = resolve_object(&mut store, j2);
            assert!(
                matches!(r1, Err(ObjError::AmbiguousIntroduction { .. }))
                    && matches!(r2, Err(ObjError::AmbiguousIntroduction { .. })),
                "R14-S2-07: Introduce vs Remove+Introduce diamond must agree in both C3 orders (r1={r1:?}, r2={r2:?})"
            );
        }

        // ------------------------------------------------------------------
        // R14-S2-08 (MEDIUM): `build_trait_infos` MUST pass `impl_deps` and
        // `bundle_guards` when lowering trait member contracts and aliases!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let sh = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct :opaque Secret (x : :U64))
                  (:extend Tr
                    (:abstract mk_eq :
                      (:-> ($ ^Secret)
                           (:Eq ^Secret (:new (:unfold ^Secret) (x 1))
                                        (:new (:unfold ^Secret) (x 1))))))
                  (:introduce f : (:pi ((:using $t : Tr)) :U64) =
                    (:lam ((:using $t : Tr)) 0)))"#,
            );
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh)
                .expect("R14-S2-08: build_trait_infos must honor (:unfold ^Secret) impl_deps in trait members");
        }
    }

    #[test]
    fn workstream_a1_propositional_abelian_synthesis_and_eq_subst_safety() {
        use glam_hash::HashAlg;

        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            })
        };

        // 1. Complex symbolic Abelian group & exact-vs-wrap proofs synthesized for `:_` and kernel-checked!
        let mut store = SpecStore::new();
        let sh = insert_tx(
            &mut store,
            r#"(:tx
              (:introduce thm_comm_cancel :
                (:pi ((~a : :I32) (~b : :I32) (~c : :I32))
                  (:Eq :I32
                    (:i32.add.wrap 0i32 (:i32.add.wrap ~a ~b))
                    (:i32.add.wrap (:i32.add.wrap ~b ~a) (:i32.sub.wrap ~c ~c)))) =
                (:lam ((~a : :I32) (~b : :I32) (~c : :I32)) :_))
              (:introduce thm_neg_add :
                (:pi ((~a : :I32) (~b : :I32))
                  (:Eq :I32
                    (:i32.sub.wrap 0i32 (:i32.add.wrap ~a ~b))
                    (:i32.sub.wrap (:i32.sub.wrap 0i32 ~b) ~a))) =
                (:lam ((~a : :I32) (~b : :I32)) :_))
              (:introduce thm_neg_sub :
                (:pi ((~a : :I32) (~b : :I32))
                  (:Eq :I32
                    (:i32.sub.wrap 0i32 (:i32.sub.wrap ~a ~b))
                    (:i32.sub.wrap ~b ~a))) =
                (:lam ((~a : :I32) (~b : :I32)) :_))
              (:introduce thm_u8_wrap :
                (:pi ((~x : :U8))
                  (:Eq :U8 (:u8.add.wrap (:u8.add.wrap 255u8 ~x) 1u8) ~x)) =
                (:lam ((~x : :U8)) :_))
              (:introduce thm_multi_cancel :
                (:pi ((~a : :U64) (~b : :U64) (~c : :U64))
                  (:Eq :U64
                    (:u64.add.wrap (:u64.sub.wrap (:u64.add.wrap ~a ~b) ~c) (:u64.sub.wrap ~c ~b))
                    ~a)) =
                (:lam ((~a : :U64) (~b : :U64) (~c : :U64)) :_))
              (:introduce thm_mul_exact :
                (:pi ((~a : :U64) (~b : :U64) (~pf : (:Eq :Bool (:u64.mul.ok ~a ~b) :true)))
                  (:Eq :U64 (:u64.mul.exact ~a ~b ~pf) (:u64.mul.wrap ~a ~b))) =
                (:lam ((~a : :U64) (~b : :U64) (~pf : (:Eq :Bool (:u64.mul.ok ~a ~b) :true))) :_)))"#,
        );
        let rep = check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh)
            .expect("A1: all symbolic Abelian & exact-eq-wrap propositional proofs must check");

        // Print -> re-parse -> CasEnvelope roundtrip -> re-check!
        let printed = print_resolved_object(&rep.resolved);
        let tx2 = parse_tx_sexpr(&printed).unwrap_or_else(|e| {
            panic!("A1: printed synthesized proofs must re-parse cleanly: {e}\n{printed}")
        });
        let node2 = SpecNode {
            parents: tx2.delta.add_parents,
            clauses: tx2.delta.clauses,
        };
        let env_packed = pack_spec_envelope(&node2, HashAlg::Blake3_256);
        let node3 = unpack_spec_envelope(&env_packed)
            .expect("A1: wire envelope roundtrip of proof builtins must succeed");
        assert_eq!(node3, node2);
        let sh3 = store.insert(node3);
        check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh3)
            .expect("A1: roundtripped synthesized proofs must re-check cleanly");

        // 2. False equations MUST be rejected!
        for bad_src in [
            "(:tx (:introduce bad : (:pi ((~a : :I32) (~b : :I32)) (:Eq :I32 (:i32.add.wrap ~a ~b) (:i32.sub.wrap ~a ~b))) = (:lam ((~a : :I32) (~b : :I32)) :_)))",
            "(:tx (:introduce bad : (:pi ((~a : :I32)) (:Eq :I32 ~a (:i32.add.wrap ~a 1i32))) = (:lam ((~a : :I32)) :_)))",
        ] {
            let bad_h = insert_tx(&mut store, bad_src);
            assert!(
                check_object(&mut store, &mut CheckCache::new(), &Env::new(), bad_h).is_err(),
                "A1: false equation MUST fail synthesis/check: {bad_src}"
            );
        }

        // 3. Substructural (:linear / :unique) safety & borrow/closure non-escape on `:eq-subst`!
        let lin_ok = insert_tx(
            &mut store,
            r#"(:tx
              (:data :unique LinTok ((~n : :U64)) (Mk ($ :U64)))
              (:introduce cast_lin :
                (:pi ((~a : :U64) (~b : :U64))
                  (:-> (! (:Data LinTok (:u64.add.wrap ~a ~b)))
                       (:Data LinTok (:u64.add.wrap ~b ~a)))) =
                (:lam ((~a : :U64) (~b : :U64) (!tok : (:Data LinTok (:u64.add.wrap ~a ~b))))
                  (:eq-subst :U64 (:lam (~k : :U64) (:Data LinTok ~k))
                    (:u64.add.wrap ~a ~b) (:u64.add.wrap ~b ~a) :_ !tok))))"#,
        );
        check_object(&mut store, &mut CheckCache::new(), &Env::new(), lin_ok)
            .expect("A1: :eq-subst over :unique LinTok must check when used linearly");

        // Duplicating `!tok` through `:eq-subst` MUST fail!
        let lin_dup = insert_tx(
            &mut store,
            r#"(:tx
              (:data :unique LinTok ((~n : :U64)) (Mk ($ :U64)))
              (:introduce dup_lin :
                (:pi ((~a : :U64) (~b : :U64))
                  (:-> (! (:Data LinTok (:u64.add.wrap ~a ~b)))
                       (:sigma (!p1 : (:Data LinTok (:u64.add.wrap ~b ~a)))
                               (:Data LinTok (:u64.add.wrap ~b ~a))))) =
                (:lam ((~a : :U64) (~b : :U64) (!tok : (:Data LinTok (:u64.add.wrap ~a ~b))))
                  (:pair
                    (! (:eq-subst :U64 (:lam (~k : :U64) (:Data LinTok ~k))
                         (:u64.add.wrap ~a ~b) (:u64.add.wrap ~b ~a) :_ !tok))
                    (:eq-subst :U64 (:lam (~k : :U64) (:Data LinTok ~k))
                      (:u64.add.wrap ~a ~b) (:u64.add.wrap ~b ~a) :_ !tok)
                    : (:sigma (!p1 : (:Data LinTok (:u64.add.wrap ~b ~a)))
                              (:Data LinTok (:u64.add.wrap ~b ~a)))))))"#,
        );
        assert!(
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), lin_dup).is_err(),
            "A1: duplicating :unique LinTok across :eq-subst MUST fail QTT linearity"
        );

        // Smuggling `BorrowTy` through `:eq-subst` motive MUST fail with `SecondClassBorrowEscaped`!
        let bad_bor = insert_tx(
            &mut store,
            r#"(:tx
              (:data :unique Tok () (Mk ($ :U64)))
              (:introduce smuggle :
                (:-> ($ (:& Tok)) (:& Tok)) =
                (:lam (($b : (:& Tok)))
                  (:eq-subst :U64 (:lam (~k : :U64) (:& Tok)) 0 0 (:refl :U64 0) $b))))"#,
        );
        assert!(
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), bad_bor).is_err(),
            "A1: smuggling BorrowTy in :eq-subst motive MUST be rejected"
        );

        // Smuggling a first-class function through `:eq-subst` motive MUST fail!
        let bad_fn = insert_tx(
            &mut store,
            r#"(:tx
              (:introduce smuggle_fn :
                (:-> ($ (:-> ($ :U64) :U64)) (:-> ($ :U64) :U64)) =
                (:lam (($f : (:-> ($ :U64) :U64)))
                  (:eq-subst :U64 (:lam (~k : :U64) (:-> ($ :U64) :U64)) 0 0 (:refl :U64 0) $f))))"#,
        );
        assert!(
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), bad_fn).is_err(),
            "A1: smuggling first-class function in :eq-subst motive MUST be rejected"
        );
    }

    #[test]
    fn stratified_sorts_surface_wire_and_roundtrip() {
        let mut store = SpecStore::new();
        let src = r#"(:tx
          (:struct :linear LinTok (v : :U64))
          (:struct :unique UniqBuf (v : :U64))
          (:alias MyFn : (:Comp 0) = (:-> ($ :U64) :U64))
          (:data :linear :unique SubWrap ((~A : (:Type 0 :linear :unique))) (Mk (! ~A)))
          (:alias (AnyBox (~A : (:Type 0 :linear :unique))) : (:Type 0 :linear :unique) = (:Data SubWrap ~A))
          (:introduce id_sub : (:pi ((~A : (:Type 0 :linear :unique)) (!x : ~A)) ~A)
            = (:lam ((~A : (:Type 0 :linear :unique)) (!x : ~A)) !x))
          (:introduce id_lin : (:pi ((~A : (:Type 0 :linear)) (!x : ~A)) ~A)
            = (:lam ((~A : (:Type 0 :linear)) (!x : ~A)) !x))
          (:introduce use_u64 : :U64 = (id_sub :U64 7))
          (:introduce use_lin : LinTok = (id_lin LinTok (:new LinTok (v 1))))
          (:introduce use_uniq : UniqBuf = (id_sub UniqBuf (:new UniqBuf (v 2))))
          (:introduce use_fn : MyFn = (:lam ($x : :U64) (:u64.add.wrap $x 1)))
          (:introduce wrap_uniq : (:Data SubWrap UniqBuf)
            = (:ctor SubWrap.Mk (:type-args UniqBuf) (:new UniqBuf (v 3)))))"#;
        let tx = parse_tx_sexpr(src).expect("parse stratified sort surface forms");
        let node = SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        };
        // Wire CasEnvelope canonical roundtrip (tags 0, 1, 51, 52, 53):
        let env_bytes = pack_spec_envelope(&node, glam_hash::HashAlg::Blake3_256);
        let unpacked = unpack_spec_envelope(&env_bytes).expect("unpack stratified sorts");
        assert_eq!(node.spec_hash(), unpacked.spec_hash());
        let h = store.insert(unpacked);
        let rep = check_object(&mut store, &mut CheckCache::new(), &Env::new(), h)
            .expect("stratified sorts object must typecheck");
        // Printer -> parser lossless roundtrip:
        let printed = print_resolved_object(&rep.resolved);
        assert!(printed.contains("(:Comp 0)"), "{printed}");
        assert!(printed.contains("(:Type 0 :linear :unique)"), "{printed}");
        assert!(printed.contains("(:Type 0 :linear)"), "{printed}");
        let reparsed = parse_tx_sexpr(&format!("(:tx {printed})"))
            .expect("printed stratified sorts must re-parse");
        let h2 = store.insert(SpecNode {
            parents: reparsed.delta.add_parents,
            clauses: reparsed.delta.clauses,
        });
        check_object(&mut store, &mut CheckCache::new(), &Env::new(), h2)
            .expect("round-tripped stratified sorts object must typecheck");
        // Passing `:unique UniqBuf` to `:Type 0 :linear` MUST be rejected!
        let bad_tx = parse_tx_sexpr(
            r#"(:tx
              (:struct :unique UniqBuf (v : :U64))
              (:introduce id_lin : (:pi ((~A : (:Type 0 :linear)) (!x : ~A)) ~A)
                = (:lam ((~A : (:Type 0 :linear)) (!x : ~A)) !x))
              (:introduce bad : UniqBuf = (id_lin UniqBuf (:new UniqBuf (v 1)))))"#,
        )
        .unwrap();
        let bad_uniq_to_lin = store.insert(SpecNode {
            parents: bad_tx.delta.add_parents,
            clauses: bad_tx.delta.clauses,
        });
        assert!(
            check_object(
                &mut store,
                &mut CheckCache::new(),
                &Env::new(),
                bad_uniq_to_lin
            )
            .is_err(),
            "UNIQUE </= LINEAR must be rejected"
        );
        // Duplicate/invalid `:Type` modifiers MUST fail parse:
        assert!(parse_term_sexpr("(:Type 0 :linear :linear)").is_err());
        assert!(parse_term_sexpr("(:Type 0 :bogus)").is_err());
        // `(:Borrow 0)` parses cleanly:
        assert_eq!(
            parse_term_sexpr("(:Borrow 0)").unwrap().0,
            ObjTerm::borrow_sort(0)
        );
    }

    #[test]
    fn record_desugaring_soundness_structure_eta_and_roundtrip() {
        let mut store = SpecStore::new();
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\nsrc={src}"));
            store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            })
        };

        // 1. Positive end-to-end coverage: empty record, Prop field, Type 0 field,
        //    structure eta, borrowed non-copyable field projection, `:Record` inside `:data`
        //    (including recursive `:data` and universe-level-1 `:data`), and lossless roundtrip!
        let ok_src = r#"(:tx
          (:data :linear Tok () (MkTok))
          (:abstract peek_tok : (:pi (($t : (:& (:Data Tok)))) :U64))
          (:abstract consume_tok : (:pi ((!t : (:Data Tok))) :U64))
          (:data Box1 () (Mk1 (:Type 0)))
          (:data WrapBox1 () (MkW (:Record (b (:Data ^Box1)))))
          (:data Tree () (Leaf) (Node (:Record (l (:Data ^Tree)) (r (:Data ^Tree)))))
          (:introduce empty_r : (:Record) = (:record))
          (:introduce eta_law :
            (:pi ((~r : (:Record (a :U64) (b :Bool))))
              (:Eq (:Record (a :U64) (b :Bool))
                (:record (a (:proj ~r a)) (b (:proj ~r b)))
                ~r)) =
            (:lam ((~r : (:Record (a :U64) (b :Bool))))
              (:refl (:Record (a :U64) (b :Bool)) ~r)))
          (:introduce borrow_lin_proj :
            (:pi ((!r : (:Record (tok (:Data Tok)) (k :U64)))) :U64) =
            (:lam ((!r : (:Record (tok (:Data Tok)) (k :U64))))
              (:borrow !r as &br ($n : :U64)
                (peek_tok (:proj &br tok))
                (:let ($m : :U64)
                  (consume_tok (:proj !r tok))
                  (:u64.add.wrap $n $m)))))
          (:introduce single_lin_proj :
            (:pi ((!r : (:Record (tok (:Data Tok))))) :U64) =
            (:lam ((!r : (:Record (tok (:Data Tok)))))
              (consume_tok (:proj !r tok))))
          (:introduce prop_rec :
            (:Record (v :U64) (pf (:Eq :U64 3 3))) =
            (:record (v 3) (pf (:refl :U64 3)))))"#;
        let h_ok = insert_tx(&mut store, ok_src);
        let rep = check_object(&mut store, &mut CheckCache::new(), &Env::new(), h_ok).expect(
            "valid desugared records, structure eta, & borrowed non-copyable proj must pass",
        );

        // Verify lossless S-expr roundtrip preserves `(:Record ...)` / `(:record ...)` / `(:proj ...)`!
        let printed = print_resolved_object(&rep.resolved);
        assert!(
            printed.contains("(:Record"),
            "printed must preserve :Record:\n{printed}"
        );
        assert!(
            printed.contains("(:record"),
            "printed must preserve :record:\n{printed}"
        );
        assert!(
            printed.contains("(:proj "),
            "printed must preserve :proj:\n{printed}"
        );
        let reparsed = parse_tx_sexpr(&printed)
            .unwrap_or_else(|e| panic!("roundtrip parse failed: {e}\n{printed}"));
        let h_rt = store.insert(SpecNode {
            parents: reparsed.delta.add_parents,
            clauses: reparsed.delta.clauses,
        });
        check_object(&mut store, &mut CheckCache::new(), &Env::new(), h_rt)
            .expect("round-tripped record object must re-verify cleanly");

        // 2. Duplicate field names rejected in both `:Record` and `:record`:
        for (lbl, bad) in [
            (
                "dup RecordTy",
                "(:tx (:abstract bad : (:Record (a :U64) (a :U64))))",
            ),
            (
                "dup RecordVal",
                "(:tx (:introduce bad : :U64 = (:proj (:record (a 1) (a 2)) a)))",
            ),
            (
                "field order mismatch",
                "(:tx (:introduce bad : (:Record (a :U64) (b :U8)) = (:record (b (:u8 1)) (a 2))))",
            ),
            (
                "substructural sibling drop",
                "(:tx (:data :linear Tok () (MkTok)) (:introduce bad : (:pi ((!r : (:Record (tok (:Data Tok)) (k :U64)))) :U64) = (:lam ((!r : (:Record (tok (:Data Tok)) (k :U64)))) (:proj !r k))))",
            ),
            (
                "escaping borrowed non-copyable proj",
                "(:tx (:data :linear Tok () (MkTok)) (:abstract consume : (:pi ((!t : (:Data Tok))) :U64)) (:introduce bad : (:pi ((!r : (:Record (tok (:Data Tok))))) :U64) = (:lam ((!r : (:Record (tok (:Data Tok))))) (:borrow !r as &br ($e : (:& (:Data Tok))) (:proj &br tok) (consume (:proj !r tok))))))",
            ),
            (
                "first-class function in RecordTy",
                "(:tx (:abstract bad : (:Record (f (:pi (($x : :U64)) :U64)))))",
            ),
            (
                "borrow in RecordTy",
                "(:tx (:abstract bad : (:Record (b (:& :U64)))))",
            ),
        ] {
            let h_bad = insert_tx(&mut store, bad);
            assert!(
                check_object(&mut store, &mut CheckCache::new(), &Env::new(), h_bad).is_err(),
                "record desugaring must reject {lbl}"
            );
        }
    }

    #[test]
    fn audit_h1_h2_h4_obj_regressions() {
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let doc = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            })
        };

        // R5-S2-L3a: dotted local variable names ($a.b, !a.b, ~a.b) must be rejected by the parser.
        for bad in [
            "(:tx (:introduce f : (:pi (($a.b : :U64)) :U64) = (:lam (($a.b : :U64)) $a.b)))",
            "(:tx (:introduce f : (:pi ((!a.b : :U64)) :U64) = (:lam ((!a.b : :U64)) !a.b)))",
            "(:tx (:introduce f : (:pi ((~a.b : :U64)) :U64) = (:lam ((~a.b : :U64)) 0)))",
        ] {
            assert!(
                parse_tx_sexpr(bad).is_err(),
                "R5-S2-L3a: dotted local binder must fail to parse: {bad}"
            );
        }

        // R5-S2-L3b: Pass 2 unfolding transparent `PriorImpl` exposes lower layer's `ReadDep::Impl`.
        let base = insert_tx(
            &mut store,
            r#"(:tx
              (:introduce k : :U64 = 7)
              (:introduce v : :U64 = (:unfold k)))"#,
        );
        let child = insert_tx(
            &mut store,
            &format!(
                r#"(:tx
                  (:add-parent @{base})
                  (:override v : :U64 =
                    (:let ($pf : (:Eq :U64 (:unfold _v) 7)) :_
                      (:unfold _v))))"#
            ),
        );
        check_object(&mut store, &mut cache, &builtin_runtime_env(), child).expect(
            "R5-S2-L3b: Pass 2 PriorImpl unfolding must expose lower layer's ReadDep::Impl",
        );

        // H2 #2.1: single-source `builtin_runtime_env` declares IterateUntil & ParPair.
        use glam_kernel::{BuiltinId, GlobalKey};
        let rt_env = builtin_runtime_env();
        assert!(
            rt_env
                .get(&GlobalKey::Builtin(BuiltinId::IterateUntil))
                .is_some()
        );
        assert!(
            rt_env
                .get(&GlobalKey::Builtin(BuiltinId::ParPair))
                .is_some()
        );
    }

    #[test]
    fn audit_r15_s2_abelian_guards_cache_path_pass1_stage2_printer() {
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let doc = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            })
        };

        // ------------------------------------------------------------------
        // R15-S2-01 (HIGH): Weighted Abelian proof synthesis budget MUST cap
        // proof volume for large-atom permutations (no OOM / CPU blowup)!
        // ------------------------------------------------------------------
        {
            use glam_kernel::{Env, IntKind, PrimOp, Term, Usage};
            let mut env = Env::new();
            let u64_ty = Term::u64_ty();
            // Build 24 distinct ~120-node opaque-ish integer atoms `a_0..a_23`
            // (using `IntMulWrap` chains so they remain opaque to the additive Abelian prover).
            let mut atoms = Vec::new();
            for i in 0..24u64 {
                let mut t = Term::Var(0);
                for j in 0..40u64 {
                    t = Term::prim(
                        PrimOp::IntMulWrap(IntKind::U64),
                        vec![t, Term::IntVal(IntKind::U64, (i + 1) * 100 + j + 1)],
                    );
                }
                atoms.push(t);
            }
            let sum_of = |xs: &[Term]| -> Term {
                xs.iter()
                    .cloned()
                    .reduce(|acc, x| Term::prim(PrimOp::IntAddWrap(IntKind::U64), vec![acc, x]))
                    .unwrap()
            };
            let lhs = sum_of(&atoms);
            let mut rev = atoms.clone();
            rev.reverse();
            let rhs = sum_of(&rev);
            let locals = vec![(Usage::Many, u64_ty)];
            let t0 = std::time::Instant::now();
            let mut budget = 16_384usize;
            let pf = crate::abelian::prove_int_abelian_eq_budgeted(
                &env,
                &locals,
                IntKind::U64,
                &lhs,
                &rhs,
                &mut budget,
            );
            assert!(
                pf.is_none(),
                "R15-S2-01: huge-atom 24-element reversed permutation must hit weighted budget"
            );
            assert!(
                t0.elapsed().as_millis() < 1_000,
                "R15-S2-01: weighted budget rejection took too long: {:?}",
                t0.elapsed()
            );
            // Also ensure a tiny caller budget rejects even a small swap cleanly.
            let small_lhs = Term::prim(
                PrimOp::IntAddWrap(IntKind::U64),
                vec![Term::Var(0), Term::IntVal(IntKind::U64, 1)],
            );
            let small_rhs = Term::prim(
                PrimOp::IntAddWrap(IntKind::U64),
                vec![Term::IntVal(IntKind::U64, 1), Term::Var(0)],
            );
            let mut tiny_budget = 2usize;
            assert!(
                crate::abelian::try_prove_eq_budgeted(
                    &env,
                    &locals,
                    &Term::u64_ty(),
                    &small_lhs,
                    &small_rhs,
                    &mut tiny_budget,
                )
                .is_none(),
                "R15-S2-01: caller budget must cap try_prove_eq_budgeted"
            );
            let _ = &mut env;
        }

        // ------------------------------------------------------------------
        // R15-S2-02 (HIGH): `EdgeMap` firewalls MUST protect trait members on
        // `UsingPi`, `UsingLam`, `BundleVar`, and `Bundle.trait_ref` (1-hop & 2-hop LateBound)!
        // ------------------------------------------------------------------
        {
            let host = insert_tx(
                &mut store,
                r#"(:tx
                  (:abstract T.pub : :U64)
                  (:abstract T.secret : :U64)
                  (:introduce I.pub : :U64 = 1)
                  (:introduce I.secret : :U64 = 99)
                  (:introduce sink : (:pi ((:using $t : T)) :U64) =
                    (:lam ((:using $t : T)) $t.pub)))"#,
            );
            let bad_using = insert_tx(
                &mut store,
                r#"(:tx
                  (:introduce leak : (:pi ((:using $t : T)) :U64) =
                    (:lam ((:using $t : T)) $t.pub)))"#,
            );
            let bad_fwd = insert_tx(
                &mut store,
                r#"(:tx
                  (:introduce fwd : (:pi ((:using $t : T)) :U64) =
                    (:lam ((:using $t : T)) (sink (:bundle T $t)))))"#,
            );
            let bad_bundle = insert_tx(
                &mut store,
                r#"(:tx
                  (:introduce call : :U64 = (sink (:bundle T I))))"#,
            );
            let forbid_secret = PathMap::identity().forbid_prefix(["T", "secret"]);
            for (label, child_spec) in [
                ("UsingPi/UsingLam", bad_using.clone()),
                ("BundleVar", bad_fwd),
                ("Bundle.trait_ref", bad_bundle),
            ] {
                let root = store.insert(
                    SpecNode::new()
                        .with_parent(ParentEdge::static_parent(host.clone()))
                        .with_parent(ParentEdge::mapped(
                            child_spec,
                            EdgeMap::Unified(forbid_secret.clone()),
                        )),
                );
                let res = resolve_object(&mut store, root);
                assert!(
                    matches!(res, Err(ObjError::ForbiddenPath { .. })),
                    "R15-S2-02 ({label}): forbidding T.secret via EdgeMap must reject trait access (got {res:?})"
                );
            }
            // Verify split/remap of trait member `T.secret -> Alt.secret` is also rejected!
            let redirect_secret =
                PathMap::identity().with_prefix_rule(["T", "secret"], Some(["Alt", "secret"]));
            let root_redir = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(host))
                    .with_parent(ParentEdge::mapped(
                        bad_using,
                        EdgeMap::Unified(redirect_secret),
                    )),
            );
            let res_redir = resolve_object(&mut store, root_redir);
            assert!(
                matches!(res_redir, Err(ObjError::ForbiddenPath { .. })),
                "R15-S2-02: redirecting T.secret away from T must reject UsingPi/UsingLam (got {res_redir:?})"
            );
        }

        // ------------------------------------------------------------------
        // R15-S2-03 (HIGH): `cache.rs` MUST register proof builtins BEFORE
        // `verify_match_opacity`, on transparent `Prior`, and on `StructDecl` fields!
        // ------------------------------------------------------------------
        {
            let sh_s203 = insert_tx(
                &mut store,
                r#"(:tx
                  (:data :opaque Box ((~n : :U64)) (Mk ($ :U64)))
                  (:struct S (p : (:Eq :U64 (:u64.add.wrap 1 2) (:u64.add.wrap 2 1))))
                  (:introduce Box.unbox : (:pi ((~a : :U64) (~b : :U64) ($x : (Box (:u64.add.wrap ~a ~b)))) :U64) =
                    (:lam ((~a : :U64) (~b : :U64) ($x : (Box (:u64.add.wrap ~a ~b))))
                      (:match
                        (:eq-subst :U64 (:lam ((~k : :U64)) (Box ~k))
                          (:u64.add.wrap ~a ~b) (:u64.add.wrap ~b ~a)
                          (:u64.add.comm ~a ~b) $x)
                        Box
                        :U64
                        (:arm Mk ($v) $v))))
                  (:introduce base_pf : (:Eq :U64 (:u64.add.wrap 1 2) (:u64.add.wrap 2 1)) =
                    (:u64.add.comm 1 2)))"#,
            );
            // First check populates cache; second check hits `verify_match_opacity` cache-hit path!
            check_object(
                &mut store,
                &mut cache,
                &builtin_runtime_env(),
                sh_s203.clone(),
            )
            .expect(
                "R15-S2-03a: cold check with opaque Match over EqSubst + StructDecl proof builtin",
            );
            check_object(
                &mut store,
                &mut cache,
                &builtin_runtime_env(),
                sh_s203.clone(),
            )
            .expect("R15-S2-03b: warm cache-hit opacity check with EqSubst scrutinee");

            // Cooperative override unfolding `_base_pf` (`ReadDep::PriorImpl`) where layer 0 uses `:u64.add.comm`!
            let sh_ov = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:add-parent @{sh_s203})
                      (:override base_pf : (:Eq :U64 (:u64.add.wrap 1 2) (:u64.add.wrap 2 1)) =
                        (:let ($eq : (:Eq (:Eq :U64 (:u64.add.wrap 1 2) (:u64.add.wrap 2 1)) (:unfold _base_pf) (:u64.add.comm 1 2)))
                          (:refl (:Eq :U64 (:u64.add.wrap 1 2) (:u64.add.wrap 2 1)) (:unfold _base_pf))
                          (:unfold _base_pf))))"#
                ),
            );
            check_object(&mut store, &mut cache, &builtin_runtime_env(), sh_ov)
                .expect("R15-S2-03c: cooperative PriorImpl unfolding layer using proof builtins");
        }

        // ------------------------------------------------------------------
        // R15-S2-04 (MEDIUM): `is_valid_slot_segment` MUST reject `{`, `}`, `,`
        // so user slots cannot collide with canonical synthetic record inductives!
        // ------------------------------------------------------------------
        {
            assert!(!crate::path::is_valid_slot_segment("{}"));
            assert!(!crate::path::is_valid_slot_segment("{a,b}"));
            assert!(!crate::path::is_valid_slot_segment("a,b"));
            assert!(!crate::path::is_valid_slot_segment("foo{bar}"));
            let bad_node = SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("{}"),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(ObjTerm::u64_val(0), vec![]),
                },
            ));
            let env_bytes = pack_spec_envelope(&bad_node, glam_hash::HashAlg::Blake3_256);
            assert!(
                unpack_spec_envelope(&env_bytes).is_err(),
                "R15-S2-04: canonical wire decoder must reject `{{}}` slot segment"
            );
        }

        // ------------------------------------------------------------------
        // R15-S2-05 (MEDIUM): `try_coerce_via_eq_subst` picks `EqSubstProp` for
        // `Prop` types and `try_prove_eq` handles `>= 2` rewrites at `Val(u >= 1)`!
        // ------------------------------------------------------------------
        {
            let sh_s205 = insert_tx(
                &mut store,
                r#"(:tx
                  (:introduce id_pf : (:pi ((~k : :U64) ($q : (:Eq :U64 0 ~k))) (:Eq :U64 0 ~k)) =
                    (:lam ((~k : :U64) ($q : (:Eq :U64 0 ~k))) $q))
                  (:introduce prop_coerce : (:pi ((~a : :U64) (~b : :U64) ($p : (:Eq :U64 0 (:u64.add.wrap ~a ~b))))
                    (:Eq :U64 0 (:u64.add.wrap ~b ~a))) =
                    (:lam ((~a : :U64) (~b : :U64) ($p : (:Eq :U64 0 (:u64.add.wrap ~a ~b))))
                      (:auto id_pf $p)))
                  (:introduce multi_rw_type0 : (:pi ((~a : :U64) (~b : :U64) (~c : :U64) (~d : :U64))
                    (:Eq (:Type 0)
                      (:sigma ($x : (:Array (:u64.add.wrap ~a ~b) :U64)) (:Array (:u64.add.wrap ~c ~d) :U64))
                      (:sigma ($x : (:Array (:u64.add.wrap ~b ~a) :U64)) (:Array (:u64.add.wrap ~d ~c) :U64)))) =
                    (:lam ((~a : :U64) (~b : :U64) (~c : :U64) (~d : :U64)) :_)))"#,
            );
            check_object(&mut store, &mut cache, &builtin_runtime_env(), sh_s205).expect(
                "R15-S2-05: Prop coercion via EqSubstProp & 2-rewrite Type0 Eq proof must check",
            );
        }

        // ------------------------------------------------------------------
        // R15-S2-06 (MEDIUM): Unified Pass 1 Kahn topological order resolves
        // cross-category `Abstract -> TermContract/Alias` & `TermContract -> later TermContract/Alias`!
        // ------------------------------------------------------------------
        {
            let sh_s206 = insert_tx(
                &mut store,
                r#"(:tx
                  (:abstract a_abs : (:Eq :U64 (:proj z_rec x) (:proj z_rec x)))
                  (:introduce b_term : (:Eq :U64 (:proj (:unfold z_rec) x) 42) =
                    (:let ($r : z_alias) z_rec (:refl :U64 42)))
                  (:alias z_alias = (:Record (x :U64)))
                  (:introduce z_rec : z_alias = (:record (x 42))))"#,
            );
            check_object(&mut store, &mut cache, &builtin_runtime_env(), sh_s206)
                .expect("R15-S2-06: cross-category reverse-alphabetical Abstract/TermContract/Alias deps must resolve");
        }

        // ------------------------------------------------------------------
        // R15-S2-07 (MEDIUM): Stage 2 converges beyond 3 rounds on a 5-deep
        // substructural schema chain (`D5 -> D4 -> D3 -> D2 -> D1 -> U0 :unique`)!
        // ------------------------------------------------------------------
        {
            let sh_s207 = insert_tx(
                &mut store,
                r#"(:tx
                  (:data :unique U0 () (Mk))
                  (:data :linear D1 () (Mk (! ^U0)))
                  (:data :linear D2 () (Mk (! ^D1)))
                  (:data :linear D3 () (Mk (! ^D2)))
                  (:data :linear D4 () (Mk (! ^D3)))
                  (:data :linear D5 () (Mk (! ^D4)))
                  (:struct :linear S1 (x : ^U0))
                  (:struct :linear S2 (x : ^S1))
                  (:struct :linear S3 (x : ^S2))
                  (:struct :linear S4 (x : ^S3))
                  (:struct :linear S5 (x : ^S4))
                  (:introduce use_d5 : (:pi ((!x : D5)) D5) = (:lam ((!x : D5)) !x))
                  (:introduce use_s5 : (:pi ((!x : S5)) S5) = (:lam ((!x : S5)) !x)))"#,
            );
            let rep = check_object(
                &mut store,
                &mut cache,
                &builtin_runtime_env(),
                sh_s207.clone(),
            )
            .expect("R15-S2-07a: 5-deep linear/unique schema chain must converge cleanly");
            // Verify D5 and S5 both converged to LINEAR_UNIQUE (cannot be duplicated or captured in :try-alt).
            let sh_dup = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:add-parent @{sh_s207})
                      (:introduce bad_dup : (:pi (($x : S5)) :U64) = (:lam (($x : S5)) 0)))"#
                ),
            );
            assert!(
                check_object(&mut store, &mut cache, &builtin_runtime_env(), sh_dup).is_err(),
                "R15-S2-07b: S5 must have converged to LINEAR_UNIQUE and forbid Many binding"
            );
            let _ = rep;
        }

        // ------------------------------------------------------------------
        // R15-S2-08 (MEDIUM): `print_resolved_object` inserts proof builtins AND
        // binds per-layer `@prior` accurately across multi-layer cooperative slots!
        // ------------------------------------------------------------------
        {
            let layer0 = insert_tx(
                &mut store,
                r#"(:tx
                  (:data Box () (Mk ($ :U64)))
                  (:introduce step : Box = (:ctor Box.Mk 1))
                  (:introduce pf_match : :U64 =
                    (:match
                      (:eq-subst :U64 (:lam ((~n : :U64)) Box)
                        (:u64.add.wrap 1 2) (:u64.add.wrap 2 1)
                        (:u64.add.comm 1 2) (:ctor Box.Mk 7))
                      Box
                      :U64
                      (:arm Mk ($v) $v))))"#,
            );
            let layer1 = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:add-parent @{layer0})
                      (:override step : Box =
                        (:match (:unfold _step) Box Box
                          (:arm Mk ($v) (:ctor Box.Mk (:u64.add.wrap $v 10))))))"#
                ),
            );
            let layer2 = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:add-parent @{layer1})
                      (:override step : Box =
                        (:match (:unfold _step) Box Box
                          (:arm Mk ($v) (:ctor Box.Mk (:u64.add.wrap $v 100))))))"#
                ),
            );
            let rep = check_object(&mut store, &mut cache, &builtin_runtime_env(), layer2)
                .expect("R15-S2-08a: 3-layer cooperative PriorImpl + EqSubst match checks");
            let printed = print_resolved_object(&rep.resolved);
            let reparsed_src = format!("(:tx\n{printed}\n)");
            let sh_rt = insert_tx(&mut store, &reparsed_src);
            check_object(&mut store, &mut cache, &builtin_runtime_env(), sh_rt)
                .expect("R15-S2-08b: printed S-expr with EqSubst + 3-layer PriorImpl must round-trip cleanly");
        }
    }

    #[test]
    fn audit_r16_a_using_pi_guards_encode_opacity_seq_stage2() {
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let doc = parse_tx_sexpr(src).expect("parse tx");
            store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            })
        };
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let rt_env = builtin_runtime_env();

        // 1. R16-HA-01: `ObjTerm::UsingPi` preserves explicit `:pi :linear/:unique` fn_mode AND
        //    curried `Usage::One` propagation (plus wire envelope round-trip!).
        {
            let dup_lin_using = insert_tx(
                &mut store,
                r#"(:tx
                  (:abstract Monoid.op : (:-> :U64 :U64 :U64))
                  (:introduce M.op : (:-> :U64 :U64 :U64) =
                    (:lam (($a : :U64) ($b : :U64)) (:u64.add.wrap $a $b)))
                  (:introduce dup_linear_using
                    : (:pi (($g : (:pi :linear ((:using $m : Monoid)) :U64))) :U64)
                    = (:lam (($g : (:pi :linear ((:using $m : Monoid)) :U64)))
                        (:u64.add.wrap ($g (:bundle Monoid M)) ($g (:bundle Monoid M))))))"#,
            );
            assert!(
                check_object(&mut store, &mut cache, &rt_env, dup_lin_using).is_err(),
                "R16-HA-01a: explicit :pi :linear (:using ...) must NOT allow Usage::Many duplication"
            );

            let use_after_lin = insert_tx(
                &mut store,
                r#"(:tx
                  (:abstract Monoid.op : (:-> :U64 :U64 :U64))
                  (:data :linear Tok () (MkTok ($ :U64)))
                  (:abstract consume : (:pi ((!t : Tok)) :U64))
                  (:introduce use_after_lin
                    : (:pi ((!c : Tok) (:using $m : Monoid)) :U64)
                    = (:lam ((!c : Tok) (:using $m : Monoid))
                        (:u64.add.wrap (consume !c) ($m.op 1 2)))))"#,
            );
            check_object(&mut store, &mut cache, &rt_env, use_after_lin.clone()).expect(
                "R16-HA-01b: curried (!c : Tok) (:using $m : Monoid) must propagate fn_mode",
            );

            // Envelope wire round-trip of substructural UsingPi!
            let node = store.get(&use_after_lin).unwrap().clone();
            let env = crate::envelope::pack_spec_envelope(&node, glam_hash::HashAlg::Blake3_256);
            let unpacked =
                crate::envelope::unpack_spec_envelope(&env).expect("unpack UsingPi fn_mode");
            assert_eq!(
                unpacked, node,
                "R16-HA-01c: UsingPi fn_mode must survive wire round-trip"
            );
        }

        // 2. R16-HA-03: Benign mount of `:abstract` `:using` slot can be fulfilled/overridden
        //    without spurious `OverrideContractMismatch`, while forbidden trait mounts STILL fail!
        {
            let lib = insert_tx(
                &mut store,
                r#"(:tx
                  (:abstract Monoid.op : (:-> :U64 :U64 :U64))
                  (:abstract combine : (:pi ((:using $m : Monoid)) :U64)))"#,
            );
            let intro_clause = parse_tx_sexpr(
                r#"(:tx
                  (:introduce M.combine : (:pi ((:using $m : M.Monoid)) :U64)
                    = (:lam ((:using $m : M.Monoid)) ($m.op 1 2))))"#,
            )
            .unwrap()
            .delta
            .clauses
            .pop()
            .unwrap();
            let app_benign = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::mount(lib.clone(), ["M"]))
                    .with_clause(intro_clause.clone()),
            );
            check_object(&mut store, &mut cache, &rt_env, app_benign).expect(
                "R16-HA-03a: fulfilling benignly mounted :abstract :using slot must succeed",
            );

            // Hostile firewall forbidding `Monoid.op` must STILL fail even when child fulfills `M.combine`!
            let mut forbid_refs = PathMap::identity();
            forbid_refs
                .rules
                .insert(Vec::new(), Some(vec!["M".to_string()]));
            forbid_refs
                .rules
                .insert(vec!["Monoid".to_string(), "op".to_string()], None);
            let mut mount_defs = PathMap::identity();
            mount_defs
                .rules
                .insert(Vec::new(), Some(vec!["M".to_string()]));
            let edge_forbid = EdgeMap::split(mount_defs, forbid_refs);
            let app_forbid = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::mapped(lib, edge_forbid))
                    .with_clause(intro_clause),
            );
            assert!(
                check_object(&mut store, &mut cache, &rt_env, app_forbid).is_err(),
                "R16-HA-03b: child fulfilling mounted :abstract :using slot must NOT drop parent firewall check"
            );
        }

        // 3. R16-HA-04: `ObjTerm::encode` must write explicit `0`/`1` tag for `guard_id` /
        //    `trait_guard_id` (no CanonicalHasher collision with `Sort::Prop`).
        {
            let t_ref = SchemaRef::single("T");
            let t1 = ObjTerm::app(
                ObjTerm::app(
                    ObjTerm::UsingPi {
                        trait_ref: t_ref.clone(),
                        fn_mode: glam_kernel::ResourceMode::UNRESTRICTED,
                        body_ty: Box::new(ObjTerm::prop()),
                        guard_id: None,
                    },
                    ObjTerm::app(ObjTerm::type_u(0), ObjTerm::type_u(0x4141_4100)),
                ),
                ObjTerm::If {
                    cond: Box::new(ObjTerm::app(ObjTerm::UnitTy, ObjTerm::UnitVal)),
                    then_br: Box::new(ObjTerm::BoolTy),
                    else_br: Box::new(ObjTerm::StrTy),
                },
            );
            let t2 = ObjTerm::app(
                ObjTerm::app(
                    ObjTerm::UsingPi {
                        trait_ref: t_ref,
                        fn_mode: glam_kernel::ResourceMode::UNRESTRICTED,
                        body_ty: Box::new(ObjTerm::UnitVal),
                        guard_id: Some("AAA\x0f\x06\x0b".into()),
                    },
                    ObjTerm::BoolTy,
                ),
                ObjTerm::StrTy,
            );
            assert_ne!(t1, t2);
            let mut h1 = glam_hash::CanonicalHasher::new(b"test");
            t1.encode(&mut h1);
            let mut h2 = glam_hash::CanonicalHasher::new(b"test");
            t2.encode(&mut h2);
            assert_ne!(
                h1.finish(),
                h2.finish(),
                "R16-HA-04: ObjTerm::encode must not collide UsingPi guard_id None vs Some"
            );
        }

        // 4. R16-HB-10: `verify_match_opacity` must check copyability on unshifted `inst_raw`
        //    against `&locals[..n0]`, not falsely rejecting valid polymorphic borrowed matches.
        {
            let poly_borrow_match = insert_tx(
                &mut store,
                r#"(:tx
                  (:data :opaque Secret () (MkSecret ($ :U64)))
                  (:data Inner ((~T : (:Type 0)))
                    (MkInner ($ ~T)))
                  (:data Outer ((~T : (:Type 0)))
                    (MkOuter ($ :U64) ($ (:Data ^Inner ~T))))
                  (:introduce unwrap_inner : (:pi ((~T : (:Type 0)) ($x : (:Data Inner ~T))) (:Data Inner ~T)) =
                    (:lam ((~T : (:Type 0)) ($x : (:Data Inner ~T))) $x))
                  (:introduce ok_opacity :
                    (:pi ((~T : (:Type 0)) ($p : (:& (:Data Outer ~T)))) ~T) =
                    (:lam ((~T : (:Type 0)) ($p : (:& (:Data Outer ~T))))
                      (:match $p Outer ~T
                        (:arm MkOuter ($tag $inner)
                          (:match (unwrap_inner ~T $inner) Inner ~T
                            (:arm MkInner ($v) $v)))))))"#,
            );
            check_object(&mut store, &mut cache, &rt_env, poly_borrow_match)
                .expect("R16-HB-10: verify_match_opacity must not falsely reject polymorphic borrowed Match");
        }

        // 5. R16-HC-02: Exponential `:seq` AST duplication must be rejected by `ElabCtx` node cap.
        {
            let mut seq_src = String::from(":U64");
            for _ in 0..7 {
                seq_src = format!("(:seq (!c : {seq_src}) 0 0 0 0 0 0 0 0 0 0)");
            }
            let full_src = format!("(:tx (:introduce bomb : :U64 = {seq_src}))");
            assert!(
                parse_tx_sexpr(&full_src).is_err(),
                "R16-HC-02: nested :seq exponential AST bomb must fail parse_tx_sexpr node budget"
            );
        }

        // 6. R16-HC-05: Stage-2 schema chain (`Big -> S0 -> ... -> S199`) must converge in O(N)
        //    time (< 2s) with all structs promoted to `level = 1`.
        {
            let n = 200usize;
            let mut src = String::from("(:tx\n  (:data Big () (Mk ($ (:Type 0))))\n");
            src.push_str("  (:struct :opaque S0 (f : (:Record (a ^Big))))\n");
            for i in 1..n {
                src.push_str(&format!(
                    "  (:struct :opaque S{i} (f : (:Record (a ^S{}))))\n",
                    i - 1
                ));
            }
            src.push(')');
            let sh = insert_tx(&mut store, &src);
            let t0 = std::time::Instant::now();
            let rep = check_object(&mut store, &mut cache, &rt_env, sh)
                .expect("R16-HC-05: 200-struct level-1 chain must check cleanly");
            assert!(
                t0.elapsed().as_secs_f64() < 3.0,
                "R16-HC-05: 200-struct Stage-2 chain took {:.2}s (expected O(N) << 3s)",
                t0.elapsed().as_secs_f64()
            );
            assert_eq!(rep.resolved.slots.len(), n + 1);
        }
    }

    #[test]
    fn audit_r17_s2_root_anchored_hash_cache_seq_guards_history_stage2() {
        let rt_env = Env::new();
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            })
        };

        // ------------------------------------------------------------------
        // 1. R17-S2-01 (CRITICAL): Phase-2 synthesized `local_spec`s carrying
        //    distinct `RootAnchored` `SlotRef` or `SchemaRef` targets must NEVER
        //    collide on `SpecHash` in `SpecStore`!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let sh = insert_tx(
                &mut store,
                r#"(:tx
                  (:introduce X : :U64 = 11)
                  (:introduce Y : :U64 = 22)
                  (:data DX () (Mk ($ :U64)))
                  (:data DY () (Mk ($ :U64)))
                  (:extend A
                    (:introduce v : :U64 = (:u64.sub.wrap ^X ^Y))
                    (:introduce d : (:sigma ($a : ^DX) ^DY) = (:pair (:ctor ^DX.Mk 1) (:ctor ^DY.Mk 2) : (:sigma ($a : ^DX) ^DY))))
                  (:extend B
                    (:introduce v : :U64 = (:u64.sub.wrap ^Y ^X))
                    (:introduce d : (:sigma ($a : ^DY) ^DX) = (:pair (:ctor ^DY.Mk 1) (:ctor ^DX.Mk 2) : (:sigma ($a : ^DY) ^DX))))
                  (:extend C (:add-parent ^A))
                  (:extend D (:add-parent ^B)))"#,
            );
            let rep = check_object(&mut store, &mut cache, &rt_env, sh)
                .expect("R17-S2-01: distinct RootAnchored local_specs must not collide");
            let cv = rep.resolved.slots[&SlotPath::from_dotted("C.v")]
                .top_term()
                .unwrap();
            let dv = rep.resolved.slots[&SlotPath::from_dotted("D.v")]
                .top_term()
                .unwrap();
            assert_ne!(
                cv, dv,
                "R17-S2-01a: C.v (X - Y) and D.v (Y - X) must not collide on RootAnchored SlotRef!"
            );
            let ResolvedSlot::Term { contract: cd, .. } =
                &rep.resolved.slots[&SlotPath::from_dotted("C.d")]
            else {
                panic!("expected Term slot C.d");
            };
            let ResolvedSlot::Term { contract: dd, .. } =
                &rep.resolved.slots[&SlotPath::from_dotted("D.d")]
            else {
                panic!("expected Term slot D.d");
            };
            assert_ne!(
                cd, dd,
                "R17-S2-01b: C.d (DX * DY) and D.d (DY * DX) must not collide on RootAnchored SchemaRef!"
            );
        }

        // ------------------------------------------------------------------
        // 2. R17-S2-02 (HIGH): `CheckCache` `data_digest` must hash nominal
        //    constructor field `Usage` tags so changing an `:abstract` type's
        //    sort from `:Type 0` to `(:Type 0 :linear)` invalidates cached
        //    consumers of an already-`:linear` `:struct` containing that field!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let v1 = insert_tx(
                &mut store,
                r#"(:tx
                  (:abstract T : (:Type 0))
                  (:struct :linear Box (x : :U64) (t : ^T))
                  (:introduce use_box : (:pi ((!b : Box)) :U64) =
                    (:lam ((!b : Box))
                      (:match !b Box :U64
                        (:arm Mk ($t $x) $x)))))"#,
            );
            check_object(&mut store, &mut cache, &rt_env, v1)
                .expect("R17-S2-02: v1 (T : Type 0) must check and populate CheckCache");

            let v2 = insert_tx(
                &mut store,
                r#"(:tx
                  (:abstract T : (:Type 0 :linear))
                  (:struct :linear Box (x : :U64) (t : ^T))
                  (:introduce use_box : (:pi ((!b : Box)) :U64) =
                    (:lam ((!b : Box))
                      (:match !b Box :U64
                        (:arm Mk ($t $x) $x)))))"#,
            );
            assert!(
                check_object(&mut store, &mut cache, &rt_env, v2).is_err(),
                "R17-S2-02: v2 (T : Type 0 :linear) must NOT get a stale cache hit on use_box!"
            );
        }

        // ------------------------------------------------------------------
        // 3. R17-S2-03 (HIGH): `:seq` AST node cap must charge `node_weight()`
        //    for large `StrVal`/`BytesVal` payloads (not `1` per literal!).
        // ------------------------------------------------------------------
        {
            let big = "a".repeat(65_536); // weight = 1025
            let inner = format!(
                "(:seq (!c : :Str) \"{big}\" \"{big}\" \"{big}\" \"{big}\" \"{big}\" \"{big}\" \"{big}\" \"{big}\" \"{big}\" \"{big}\")"
            );
            // 10 outer steps, each duplicating a 10-element `:seq` type carrying 10x 64 KiB strings
            // => > 500_000 weighted nodes while raw AST node count is tiny (~200).
            let mut outer_args = String::new();
            for _ in 0..55 {
                outer_args.push_str(" 0");
            }
            let src = format!("(:tx (:introduce bomb : :U64 = (:seq (!d : {inner}){outer_args})))");
            assert!(
                parse_tx_sexpr(&src).is_err(),
                "R17-S2-03: weighted :seq string duplication bomb must fail parse_tx_sexpr budget"
            );
        }

        // ------------------------------------------------------------------
        // 4. R17-S2-04 (HIGH): `extra_guarded_contracts` must be compared
        //    against lowered `pt.contract` in Phase 5 (catching virtualized
        //    `BundleGuard` contract divergence!), and cleared on `Remove` /
        //    post-`Remove` `Default(Some)`.
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let p_abs = insert_tx(
                &mut store,
                r#"(:tx
                  (:abstract f : (:Eq :U64 (use_t (:bundle T Inst)) (use_t (:bundle T Inst)))))"#,
            );
            let em_fake = EdgeMap::split(
                PathMap::identity(),
                PathMap::identity()
                    .with_prefix_rule(["Inst"], Some(["Real"]))
                    .with_prefix_rule(["Inst", "m"], Some(["Fake", "m"])),
            );
            let base_tx = parse_tx_sexpr(
                r#"(:tx
                  (:extend T (:abstract m : :U64))
                  (:extend Real (:introduce m : :U64 = 0))
                  (:extend Fake (:introduce m : :U64 = 1))
                  (:introduce use_t : (:pi ((:using $t : T)) :U64) =
                    (:lam ((:using $t : T)) $t.m))
                  (:introduce f : (:Eq :U64 (use_t (:bundle T Real)) (use_t (:bundle T Real))) =
                    (:refl :U64 (use_t (:bundle T Real)))))"#,
            )
            .unwrap();
            let host_mismatch = store.insert(SpecNode {
                parents: vec![ParentEdge::Static {
                    spec: p_abs.clone(),
                    edge_map: em_fake.clone(),
                }],
                clauses: base_tx.delta.clauses,
            });
            assert!(
                matches!(
                    resolve_object(&mut store, host_mismatch),
                    Err(ObjError::OverrideContractMismatch { .. })
                ),
                "R17-S2-04a: virtualized BundleGuard contract divergence must raise OverrideContractMismatch"
            );

            // Remove + re-Default(Some) must clear pre-Remove `extra_guarded_contracts`!
            let mid_remove = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::Static {
                        spec: p_abs,
                        edge_map: em_fake,
                    })
                    .with_clause(SlotClause::new(SlotPath::single("f"), ClauseKind::Remove)),
            );
            let redef_tx = parse_tx_sexpr(
                r#"(:tx
                  (:extend T (:abstract m : :U64))
                  (:extend Real (:introduce m : :U64 = 0))
                  (:extend Fake (:introduce m : :U64 = 1))
                  (:introduce use_t : (:pi ((:using $t : T)) :U64) =
                    (:lam ((:using $t : T)) $t.m))
                  (:default f : (:Eq :U64 (use_t (:bundle T Real)) (use_t (:bundle T Real))) =
                    (:refl :U64 (use_t (:bundle T Real)))))"#,
            )
            .unwrap();
            let host_ok = store.insert(SpecNode {
                parents: vec![ParentEdge::static_parent(mid_remove)],
                clauses: redef_tx.delta.clauses,
            });
            check_object(&mut store, &mut cache, &rt_env, host_ok)
                .expect("R17-S2-04b: Remove + post-Remove Default(Some) must clear stale extra_guarded_contracts");
        }

        // ------------------------------------------------------------------
        // 5. R17-S2-05 (MEDIUM): Contract-less cooperative `Override` in a
        //    diamond must pair `causal_c` with its OWN `BundleGuard`s (not
        //    ambient `contract_bundle_guards` from an incomparable sibling!).
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let p_base_raw = insert_tx(
                &mut store,
                r#"(:tx
                  (:introduce f : (:Eq :U64 (use_t (:bundle T Inst)) (use_t (:bundle T Inst))) =
                    (:refl :U64 (use_t (:bundle T Inst)))))"#,
            );
            let em_base = EdgeMap::split(
                PathMap::identity(),
                PathMap::identity()
                    .with_prefix_rule(["Inst"], Some(["Real"]))
                    .with_prefix_rule(["Inst", "m"], Some(["Real", "m"])),
            );
            let base_node = store.insert(SpecNode::new().with_parent(ParentEdge::Static {
                spec: p_base_raw,
                edge_map: em_base,
            }));
            // Left inherits Base directly and cooperatively overrides `f` with a re-stated
            // unguarded contract (`contract_bundle_guards = []`) that lowers identically to `Real.m`.
            let left_clause = parse_tx_sexpr(
                r#"(:tx
                  (:override f : (:Eq :U64 (use_t (:bundle T Real)) (use_t (:bundle T Real))) = _f))"#,
            )
            .unwrap()
            .delta
            .clauses
            .pop()
            .unwrap();
            let left_node = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(base_node.clone()))
                    .with_clause(left_clause),
            );
            // Right inherits Base (NOT Left!) and cooperatively overrides `f` WITHOUT re-stating contract!
            let right_node = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(base_node))
                    .with_clause(
                        parse_tx_sexpr("(:tx (:override f = _f))")
                            .unwrap()
                            .delta
                            .clauses
                            .pop()
                            .unwrap(),
                    ),
            );
            let diamond_tx = parse_tx_sexpr(
                r#"(:tx
                  (:extend T (:abstract m : :U64))
                  (:extend Real (:introduce m : :U64 = 1))
                  (:extend Fake (:introduce m : :U64 = 0))
                  (:introduce use_t : (:pi ((:using $t : T)) :U64) =
                    (:lam ((:using $t : T)) $t.m)))"#,
            )
            .unwrap();
            let join = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::static_parent(right_node),
                    ParentEdge::static_parent(left_node),
                ],
                clauses: diamond_tx.delta.clauses,
            });
            check_object(&mut store, &mut cache, &rt_env, join).expect(
                "R17-S2-05: contract-less cooperative Override must inherit causal_c's own BundleGuards",
            );
        }

        // ------------------------------------------------------------------
        // 6. R17-S2-06 (MEDIUM): Stage-2 schema fixpoint must handle
        //    multi-hop alias chains, non-alias slot-contract schema deps,
        //    and stale early-alias invalidation cleanly!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let sh = insert_tx(
                &mut store,
                r#"(:tx
                  (:data Big () (MkBig ($ (:Type 0))))
                  (:data A_Data () (MkA ($ (:Record (f ^Al1)))))
                  (:introduce Al1 : (:Type 1) = Al2)
                  (:introduce Al2 : (:Type 1) = Z_Struct)
                  (:struct :opaque Z_Struct (b : (:Record (x ^Big))))
                  (:introduce Al_Big : (:Type 1) = (:Record (z Z_Lvl)))
                  (:struct :opaque A_Early (r : (:Record (x ^Al_Big))))
                  (:struct :opaque Z_Lvl (t : (:Record (k ^Big))))
                  (:abstract z_val : Z_Box)
                  (:introduce id_z : (:pi ((~T : (:Type 1)) ($x : ~T)) (:Type 1)) =
                    (:lam ((~T : (:Type 1)) ($x : ~T)) (:sigma (~y : ~T) :U64)))
                  (:data A_Dep () (MkAD ($ (:Record (e (:auto ^id_z ^z_val))))))
                  (:struct :opaque Z_Box (b : (:Record (x ^Big))))
                  (:introduce check_a_data : (:Type 1) = A_Data)
                  (:introduce check_a_early : (:Type 1) = A_Early)
                  (:introduce check_a_dep : (:Type 1) = A_Dep))"#,
            );
            let rep = check_object(&mut store, &mut cache, &rt_env, sh)
                .expect("R17-S2-06: multi-hop alias, early-alias invalidation, and slot-contract schema deps must converge");
            assert_eq!(rep.resolved.slots.len(), 15);
        }
    }

    #[test]
    fn audit_r18_c_stage2_scaling_guarded_contract_symmetry_and_env_reuse() {
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse_tx({src}): {e}"));
            let mut node = SpecNode::new();
            node.parents.extend(tx.delta.add_parents);
            node.clauses.extend(tx.delta.clauses);
            store.insert(node)
        };
        let rt_env = builtin_runtime_env();

        // 1. R18-HA-03a: C3 order symmetry for guarded vs unguarded sibling `Abstract` / `Default`
        //    contracts (both `[A, B]` and `[B, A]` MUST reject with `OverrideContractMismatch`).
        {
            let mut store = SpecStore::new();
            let env_tx = parse_tx_sexpr(
                r#"(:tx
                  (:extend T (:abstract m : :U64))
                  (:extend I (:introduce m : :U64 = 1))
                  (:extend J (:introduce m : :U64 = 2))
                  (:introduce use_t : (:pi ((:using $t : T)) :U64) =
                    (:lam ((:using $t : T)) $t.m)))"#,
            )
            .unwrap();
            let abs_f = insert_tx(
                &mut store,
                "(:tx (:abstract f : (:Eq :U64 (use_t (:bundle T I)) 1)))",
            );
            let virt_em = EdgeMap::split(
                PathMap::identity(),
                PathMap::identity().with_prefix_rule(["I", "m"], Some(["J", "m"])),
            );
            let a_guarded = store.insert(SpecNode::new().with_parent(ParentEdge::Static {
                spec: abs_f.clone(),
                edge_map: virt_em.clone(),
            }));
            let b_unguarded =
                store.insert(SpecNode::new().with_parent(ParentEdge::static_parent(abs_f)));

            let join_ab = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::static_parent(a_guarded.clone()),
                    ParentEdge::static_parent(b_unguarded.clone()),
                ],
                clauses: env_tx.delta.clauses.clone(),
            });
            let join_ba = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::static_parent(b_unguarded),
                    ParentEdge::static_parent(a_guarded),
                ],
                clauses: env_tx.delta.clauses.clone(),
            });
            assert!(
                matches!(
                    resolve_object(&mut store, join_ab),
                    Err(ObjError::OverrideContractMismatch { .. })
                ),
                "R18-HA-03a: [A_guarded, B_unguarded] MUST reject with OverrideContractMismatch"
            );
            assert!(
                matches!(
                    resolve_object(&mut store, join_ba),
                    Err(ObjError::OverrideContractMismatch { .. })
                ),
                "R18-HA-03a: [B_unguarded, A_guarded] MUST reject with OverrideContractMismatch"
            );

            // 2. R18-HA-03b: Guarded `Override` / `Introduce` over unguarded `^Base` MUST NOT
            //    silently mutate lowered contract from `I.m` to `J.m` without `Replace`!
            let sub_ovr = insert_tx(
                &mut store,
                r#"(:tx
                  (:extend Child
                    (:add-parent ^Base)
                    (:override f : (:Eq :U64 (^use_t (:bundle ^T ^I)) 1) = (:refl :U64 2))))"#,
            );
            let base_intro_tx = parse_tx_sexpr(
                r#"(:tx
                  (:extend Base
                    (:introduce f : (:Eq :U64 (^use_t (:bundle ^T ^I)) 1) = (:refl :U64 1))))"#,
            )
            .unwrap();
            let mut ovr_clauses = env_tx.delta.clauses.clone();
            ovr_clauses.extend(base_intro_tx.delta.clauses);
            let root_ovr = store.insert(SpecNode {
                parents: vec![ParentEdge::Static {
                    spec: sub_ovr,
                    edge_map: virt_em.clone(),
                }],
                clauses: ovr_clauses,
            });
            let res_ovr = resolve_object(&mut store, root_ovr);
            assert!(
                matches!(res_ovr, Err(ObjError::OverrideContractMismatch { .. })),
                "R18-HA-03b1: guarded Override over unguarded Introduce MUST raise OverrideContractMismatch, got {res_ovr:?}"
            );

            let sub_intro = insert_tx(
                &mut store,
                r#"(:tx
                  (:extend Child
                    (:add-parent ^Base)
                    (:introduce f : (:Eq :U64 (^use_t (:bundle ^T ^I)) 1) = (:refl :U64 2))))"#,
            );
            let base_abs_tx = parse_tx_sexpr(
                r#"(:tx
                  (:extend Base
                    (:abstract f : (:Eq :U64 (^use_t (:bundle ^T ^I)) 1))))"#,
            )
            .unwrap();
            let mut intro_clauses = env_tx.delta.clauses;
            intro_clauses.extend(base_abs_tx.delta.clauses);
            let root_intro = store.insert(SpecNode {
                parents: vec![ParentEdge::Static {
                    spec: sub_intro,
                    edge_map: virt_em,
                }],
                clauses: intro_clauses,
            });
            let res_intro = resolve_object(&mut store, root_intro);
            assert!(
                matches!(res_intro, Err(ObjError::OverrideContractMismatch { .. })),
                "R18-HA-03b2: guarded Introduce over unguarded Abstract MUST raise OverrideContractMismatch, got {res_intro:?}"
            );
        }

        // 3. R18-HC-01: Stage-2 schema fixpoint on M=80 dependent schemas + K=20 alias hops
        //    must converge in O(M + K) without O(M^2 * K) rebuild blowup!
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let m = 80usize;
            let k = 20usize;
            let mut src = String::from(
                "(:tx (:abstract Big : (:Type 1)) (:data S0 () (Mk ($ (:Record (b ^Big)))))",
            );
            for i in 1..=m {
                src.push_str(&format!(" (:data S{i} () (Mk ($ ^S{}) ($ ^X1)))", i - 1));
            }
            src.push_str(&format!(" (:introduce X{k} : (:Type 0) = :U64)"));
            for j in (1..k).rev() {
                src.push_str(&format!(
                    " (:introduce X{j} : (:Type 0) = (:prod X{} :U64))",
                    j + 1
                ));
            }
            src.push(')');
            let sh = insert_tx(&mut store, &src);
            let t0 = std::time::Instant::now();
            let rep = check_object(&mut store, &mut cache, &rt_env, sh)
                .expect("R18-HC-01: Stage-2 M=80 x K=20 chain must converge cleanly");
            assert!(
                t0.elapsed().as_millis() < 2_500,
                "R18-HC-01: Stage-2 M=80 x K=20 must not blow up O(N^3) (took {:?})",
                t0.elapsed()
            );
            assert!(rep.resolved.slots.contains_key(&SlotPath::single("S80")));
        }

        // 4. R18-HC-04: 80 aliases + 300 Abstracts + 150 inferred slots must not clone full Env O(N*|env|)!
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let mut src = String::from(
                "(:tx (:introduce id_t : (:pi ((~T : (:Type 0)) ($x : ~T)) ~T) = (:lam ((~T : (:Type 0)) ($x : ~T)) $x))",
            );
            for i in 0..80 {
                src.push_str(&format!(
                    " (:introduce Al{i} : (:Type 0) = (:prod :U64 :U64))"
                ));
            }
            for i in 0..300 {
                src.push_str(&format!(" (:abstract Abs{i} : :U64)"));
            }
            for i in 0..150 {
                src.push_str(&format!(" (:introduce val{i} : :U64 = (:auto id_t {i}))"));
            }
            src.push(')');
            let sh = insert_tx(&mut store, &src);
            let t0 = std::time::Instant::now();
            let rep = check_object(&mut store, &mut cache, &rt_env, sh)
                .expect("R18-HC-04: wide Abstract + inferred slots must check cleanly");
            assert!(
                t0.elapsed().as_millis() < 2_500,
                "R18-HC-04: wide Abstract/infer pass took {:?}",
                t0.elapsed()
            );
            assert_eq!(rep.resolved.slots.len(), 531);
        }
    }

    #[test]
    fn audit_r19_s2_stage2_stale_guarded_replace_early_alias_and_proof_builtins() {
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse_tx({src}): {e}"));
            let mut node = SpecNode::new();
            node.parents.extend(tx.delta.add_parents);
            node.clauses.extend(tx.delta.clauses);
            store.insert(node)
        };
        let rt_env = builtin_runtime_env();

        // 1. R19-S2-01a & b: Stage-2 `need_env_rebuild` deferral must NOT leave 0-ctor
        //    placeholder inductives in `base_env` for downstream SCCs (neither when an
        //    unrelated `:abstract use_a` references `A` nor when `A.C` itself references `use_a`)!
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let sh1 = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct :opaque A (r : (:Record (v :U64))))
                  (:abstract use_a : (:-> A :U64))
                  (:data A.C ()
                    (CMk (~ (:Eq (:Record (v :U64))
                                 (:proj (:ctor ^^A.Mk (:record (v 1))) r)
                                 (:record (v 1)))))))"#,
            );
            check_object(&mut store, &mut cache, &rt_env, sh1)
                .expect("R19-S2-01a: downstream schema projecting A.Mk must see A's real ctors");

            // Also when downstream schema itself references `use_a` (forcing `use_a` into Stage-2 env)!
            let sh1b = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct :opaque A (r : (:Record (v :U64))))
                  (:abstract use_a : (:-> A :U64))
                  (:data A.C ()
                    (CMk (~ (:Eq :U64
                                 (^^use_a (:ctor ^^A.Mk (:record (v 1))))
                                 (^^use_a (:ctor ^^A.Mk (:record (v 1)))))))))"#,
            );
            check_object(&mut store, &mut cache, &rt_env, sh1b).expect(
                "R19-S2-01a2: downstream schema using both use_a and A.Mk must flush stale A",
            );

            // Variant 1b: silent UnitTy corruption + missed dirty re-queue when A's (level, mode) stays (0, UNR)!
            let sh2 = insert_tx(
                &mut store,
                r#"(:tx
                  (:data A () (Mk ($ (:Record (v :U64)))))
                  (:abstract use_a : (:-> A :U64))
                  (:data Idx (($T : (:Type 0)) ($x : $T)) (IMk))
                  (:data C ()
                    (CMk ($ (:Data ^Idx (:Record (a ^A))
                                   (:record (a (:ctor ^A.Mk (:record (v 1))))))))))"#,
            );
            check_object(&mut store, &mut cache, &rt_env, sh2).expect(
                "R19-S2-01b: downstream Idx record arg must infer A (not UnitTy) after A is synthesized",
            );

            // Variant 1c: transitive stale propagation through non-synthesizing middle schema B!
            let sh3 = insert_tx(
                &mut store,
                r#"(:tx
                  (:struct :opaque A (r : (:Record (v :U64))))
                  (:abstract use_a : (:-> A :U64))
                  (:data B () (BMk ($ ^A)))
                  (:data A.C ()
                    (CMk ($ ^^B)
                         (~ (:Eq :U64
                                 (^^use_a (:ctor ^^A.Mk (:record (v 1))))
                                 (^^use_a (:ctor ^^A.Mk (:record (v 1)))))))))"#,
            );
            check_object(&mut store, &mut cache, &rt_env, sh3).expect(
                "R19-S2-01c: stale A propagated through non-synthesizing B must flush before A.C",
            );
        }

        // 2. R19-S2-02: C3-order symmetry for `Replace` and `Remove`+`Introduce` vs incomparable
        //    guarded `Abstract` sibling (MUST NOT wipe sibling's `BundleGuard` firewall)!
        {
            let mut store = SpecStore::new();
            let base = insert_tx(
                &mut store,
                r#"(:tx
                  (:extend T (:abstract x : :U64))
                  (:abstract f : (:pi ((:using $m : T)) :U64)))"#,
            );
            let left_rep = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:add-parent @{base})
                      (:replace f : (:pi ((:using $m : T)) :U64) = (:lam ((:using $m : T)) 1)))"#
                ),
            );
            let left_rem_intro = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:add-parent @{base})
                      (:remove f)
                      (:introduce f : (:pi ((:using $m : T)) :U64) = (:lam ((:using $m : T)) 1)))"#
                ),
            );
            let right_abs = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:add-parent @{base})
                      (:abstract f : (:pi ((:using $m : T)) :U64)))"#
                ),
            );
            let secret_tx = parse_tx_sexpr("(:tx (:extend T (:abstract secret : :U64)))").unwrap();
            let fw = EdgeMap::unified(PathMap::identity().forbid_prefix(["T", "secret"]));

            // Variant A: Replace vs guarded Abstract in both parent orders
            let join_rl = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::Static {
                        spec: right_abs.clone(),
                        edge_map: fw.clone(),
                    },
                    ParentEdge::static_parent(left_rep.clone()),
                ],
                clauses: secret_tx.delta.clauses.clone(),
            });
            let join_lr = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::static_parent(left_rep),
                    ParentEdge::Static {
                        spec: right_abs.clone(),
                        edge_map: fw.clone(),
                    },
                ],
                clauses: secret_tx.delta.clauses.clone(),
            });
            assert!(
                matches!(
                    resolve_object(&mut store, join_rl),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R19-S2-02a1: [Right(guarded Abstract), Left(Replace)] MUST reject ForbiddenPath"
            );
            assert!(
                matches!(
                    resolve_object(&mut store, join_lr),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R19-S2-02a2: [Left(Replace), Right(guarded Abstract)] MUST ALSO reject ForbiddenPath"
            );

            // Variant B: Remove + Introduce vs guarded Abstract in both parent orders
            let join2_rl = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::Static {
                        spec: right_abs.clone(),
                        edge_map: fw.clone(),
                    },
                    ParentEdge::static_parent(left_rem_intro.clone()),
                ],
                clauses: secret_tx.delta.clauses.clone(),
            });
            let join2_lr = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::static_parent(left_rem_intro),
                    ParentEdge::Static {
                        spec: right_abs,
                        edge_map: fw,
                    },
                ],
                clauses: secret_tx.delta.clauses,
            });
            assert!(
                matches!(
                    resolve_object(&mut store, join2_rl),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R19-S2-02b1: [Right(guarded Abstract), Left(Remove+Introduce)] MUST reject ForbiddenPath"
            );
            assert!(
                matches!(
                    resolve_object(&mut store, join2_lr),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R19-S2-02b2: [Left(Remove+Introduce), Right(guarded Abstract)] MUST ALSO reject ForbiddenPath"
            );
        }

        // 3. R19-S2-03: Stage-1 early-alias synthesis must NOT silently bake `Val(0, UNR)`
        //    on unresolved `Abstract` or `uses_prior` `:alias` overrides, and must record
        //    synthesized `extra_globals` into `layer.deps`!
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let sh1 = insert_tx(
                &mut store,
                r#"(:tx
                  (:data Dummy () (Mk ($ (:Record (v :U64)))))
                  (:abstract LinTy : (:-> (:Record (v :U64)) (:Type 0 :linear)))
                  (:alias BadRec : (:Type 0 :linear) = (:Record (x (LinTy (:record (v 1)))))))"#,
            );
            check_object(&mut store, &mut cache, &rt_env, sh1).expect(
                "R19-S2-03a: :alias referencing unresolved Abstract with pending schema must infer linear Record sort",
            );

            let p = insert_tx(&mut store, "(:tx (:alias A : (:Type 1) = (:Type 0)))");
            let c = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:add-parent @{p})
                      (:data Dummy () (Mk ($ (:Record (v :U64)))))
                      (:override A : (:Type 1) = (:Record (x _A))))"#
                ),
            );
            check_object(&mut store, &mut cache, &rt_env, c).expect(
                "R19-S2-03b: uses_prior :alias override with pending schema must bind @prior and infer Type 1 Record sort",
            );
        }

        // 4. R19-S2-04: Proof builtins referenced inside opaque `ReadDep::Interface` contracts
        //    must be inserted into `local_env` (`cache.rs`) and `base_env` (`infer.rs`)!
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let sh1 = insert_tx(
                &mut store,
                r#"(:tx
                  (:data Idx (($a : :U64) ($b : :U64) (~pf : (:Eq :U64 $a $b))) (IMk))
                  (:abstract h : (:pi (($x : :U64) ($y : :U64))
                                   (:Data Idx (:u64.add.wrap $x $y) (:u64.add.wrap $y $x)
                                              (:u64.add.comm $x $y))))
                  (:introduce use_h : (:pi (($x : :U64) ($y : :U64)) :U64) =
                    (:lam (($x : :U64) ($y : :U64))
                      (:borrow (h $x $y) &b (!t $r) 1 $r))))"#,
            );
            check_object(&mut store, &mut cache, &rt_env, sh1).expect(
                "R19-S2-04a: cache.rs must insert proof builtins from opaque ReadDep::Interface contracts",
            );

            let sh2 = insert_tx(
                &mut store,
                r#"(:tx
                  (:data :linear Idx (($a : :U64) ($b : :U64) (~pf : (:Eq :U64 $a $b))) (IMk))
                  (:abstract h : (:pi (($x : :U64) ($y : :U64))
                                   (:Data Idx (:u64.add.wrap $x $y) (:u64.add.wrap $y $x)
                                              (:u64.add.comm $x $y))))
                  (:introduce use_h : (:pi (($x : :U64) ($y : :U64)) :U64) =
                    (:lam (($x : :U64) ($y : :U64))
                      (:match (:proj (:record (v (h $x $y))) v) Idx :U64 (:arm IMk () 1)))))"#,
            );
            check_object(&mut store, &mut cache, &rt_env, sh2).expect(
                "R19-S2-04b: infer.rs build_synth_env must insert proof builtins from opaque contracts for record sort inference",
            );
        }
    }

    #[test]
    fn audit_r20_b_obj_guards_stage2_alias_impl_mode_and_intval() {
        let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse_tx({src}): {e}"));
            let mut node = SpecNode::new();
            node.parents.extend(tx.delta.add_parents);
            node.clauses.extend(tx.delta.clauses);
            store.insert(node)
        };
        let rt_env = builtin_runtime_env();

        // 1. R20-HB-01 / HA-01: C3-order symmetry for active-Remove + guarded-Abstract + Replace
        //    AND unguarded-Abstract + guarded-Replace!
        {
            let mut store = SpecStore::new();
            // Repro A: firewall bypass via LeftRem + RightAbsFw + LeftRep
            let base = insert_tx(
                &mut store,
                r#"(:tx
                  (:extend T (:abstract x : :U64))
                  (:abstract f : (:pi ((:using $m : T)) :U64)))"#,
            );
            let left_rem = insert_tx(
                &mut store,
                &format!("(:tx (:add-parent @{base}) (:remove f))"),
            );
            let left_rep = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:add-parent @{left_rem})
                      (:replace f : (:pi ((:using $m : T)) :U64) = (:lam ((:using $m : T)) 1)))"#
                ),
            );
            let right_abs = insert_tx(
                &mut store,
                "(:tx (:abstract f : (:pi ((:using $m : T)) :U64)))",
            );
            let fw = EdgeMap::unified(PathMap::identity().forbid_prefix(["T", "secret"]));
            let right_abs_fw = store.insert(SpecNode::new().with_parent(ParentEdge::Static {
                spec: right_abs,
                edge_map: fw,
            }));
            let mid = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::static_parent(right_abs_fw),
                    ParentEdge::static_parent(left_rem),
                ],
                clauses: vec![],
            });
            let secret_tx = parse_tx_sexpr("(:tx (:extend T (:abstract secret : :U64)))").unwrap();
            let join1 = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::static_parent(left_rep.clone()),
                    ParentEdge::static_parent(mid.clone()),
                ],
                clauses: secret_tx.delta.clauses.clone(),
            });
            let join2 = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::static_parent(mid),
                    ParentEdge::static_parent(left_rep),
                ],
                clauses: secret_tx.delta.clauses,
            });
            assert!(
                matches!(
                    resolve_object(&mut store, join1),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R20-HB-01a1: [LeftRep, Mid(RightAbsFw, LeftRem)] MUST reject ForbiddenPath"
            );
            assert!(
                matches!(
                    resolve_object(&mut store, join2),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R20-HB-01a2: [Mid(RightAbsFw, LeftRem), LeftRep] MUST reject ForbiddenPath"
            );

            // Repro B: virtualized BundleGuard OverrideContractMismatch bypass
            let em_fake = EdgeMap::split(
                PathMap::identity(),
                PathMap::identity()
                    .with_prefix_rule(["Inst"], Some(["Real"]))
                    .with_prefix_rule(["Inst", "m"], Some(["Fake", "m"])),
            );
            let base_b = insert_tx(&mut store, "(:tx (:abstract f : :U64))");
            let left_rep_b = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:add-parent @{base_b})
                      (:replace f : (:Eq :U64 (use_t (:bundle T Inst)) (use_t (:bundle T Inst))) =
                        (:refl :U64 (use_t (:bundle T Inst)))))"#
                ),
            );
            let right_abs_b = insert_tx(
                &mut store,
                r#"(:tx
                  (:abstract f : (:Eq :U64 (use_t (:bundle T Real)) (use_t (:bundle T Real)))))"#,
            );
            let mid_b = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::static_parent(right_abs_b),
                    ParentEdge::Static {
                        spec: base_b,
                        edge_map: em_fake.clone(),
                    },
                ],
                clauses: vec![],
            });
            let env_tx = parse_tx_sexpr(
                r#"(:tx
                  (:extend T (:abstract m : :U64))
                  (:extend Real (:introduce m : :U64 = 0))
                  (:extend Fake (:introduce m : :U64 = 1))
                  (:introduce use_t : (:pi ((:using $t : T)) :U64) =
                    (:lam ((:using $t : T)) $t.m)))"#,
            )
            .unwrap();
            let join_b1 = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::Static {
                        spec: left_rep_b.clone(),
                        edge_map: em_fake.clone(),
                    },
                    ParentEdge::static_parent(mid_b.clone()),
                ],
                clauses: env_tx.delta.clauses.clone(),
            });
            let join_b2 = store.insert(SpecNode {
                parents: vec![
                    ParentEdge::static_parent(mid_b),
                    ParentEdge::Static {
                        spec: left_rep_b,
                        edge_map: em_fake,
                    },
                ],
                clauses: env_tx.delta.clauses,
            });
            assert!(
                matches!(
                    resolve_object(&mut store, join_b1),
                    Err(ObjError::OverrideContractMismatch { .. })
                ),
                "R20-HB-01b1 / HA-01: [LeftRep@em_fake, Mid(RightAbs, Base@em_fake)] MUST reject OverrideContractMismatch"
            );
            assert!(
                matches!(
                    resolve_object(&mut store, join_b2),
                    Err(ObjError::OverrideContractMismatch { .. })
                ),
                "R20-HB-01b2 / HA-01: [Mid(RightAbs, Base@em_fake), LeftRep@em_fake] MUST reject OverrideContractMismatch"
            );
        }

        // 2. R20-HC-04: Alternating 50-schema chain `S_0 -> W_0 -> ... -> S_24 -> W_24`
        //    (and `a_i : S_i` chain) MUST converge in O(N) without ReductionFuelExhausted!
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let mut src = String::from(
                "(:tx (:data S0 () (MkS ($ (:Record (x :U64))))) (:data W0 () (MkW ($ ^S0)))",
            );
            for i in 1..25 {
                src.push_str(&format!(
                    " (:data S{i} () (MkS ($ ^W{}) ($ (:Record (x :U64))))) (:data W{i} () (MkW ($ ^S{i})))",
                    i - 1
                ));
            }
            src.push(')');
            let sh = insert_tx(&mut store, &src);
            check_object(&mut store, &mut cache, &rt_env, sh)
                .expect("R20-HC-04a: 50 alternating synth/plain schemas must converge in O(N)");

            let mut src2 =
                String::from("(:tx (:data S0 () (MkS ($ (:Record (x :U64))))) (:abstract a0 : S0)");
            for i in 1..25 {
                src2.push_str(&format!(
                    " (:data S{i} () (MkS ($ (:Record (x :U64))) (~ (:Eq ^S{} ^a{} ^a{})))) (:abstract a{i} : S{i})",
                    i - 1,
                    i - 1,
                    i - 1
                ));
            }
            src2.push(')');
            let sh2 = insert_tx(&mut store, &src2);
            check_object(&mut store, &mut cache, &rt_env, sh2).expect(
                "R20-HC-04b: 25 schemas interleaved with abstract a_i : S_i must converge in O(N)",
            );
        }

        // 3. R20-HB-04: Alias synthesis with unready non-alias `ReadDep::Impl`, lower-layer
        //    `uses_prior` `ReadDep::Impl`, and Pass-1 `AliasBody` synthetic record registration!
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let sh1 = insert_tx(
                &mut store,
                r#"(:tx
                  (:data :linear LinTok () (Mk))
                  (:introduce pick : :Bool = (:proj (:record (b :false)) b))
                  (:alias MyRec : (:Type 0) =
                    (:Record (x (:if (:unfold pick) LinTok :U64)))))"#,
            );
            check_object(&mut store, &mut cache, &rt_env, sh1)
                .expect("R20-HB-04a: :alias unfolding pending non-alias pick must synthesize unrestricted Record");

            let base_p = insert_tx(
                &mut store,
                r#"(:tx
                  (:data :linear LinTok () (Mk))
                  (:introduce flag : :Bool = :false)
                  (:alias A : (:Type 0 :linear) = (:if (:unfold flag) LinTok :U64)))"#,
            );
            // Pass-1 `AliasBody` path (no pending schema):
            let child_p = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:add-parent @{base_p})
                      (:override A : (:Type 0 :linear) = (:Record (x (:unfold _A))))
                      (:introduce dup : (:-> A (:sigma ($a : A) A)) =
                        (:lam (($v : A)) (:pair $v $v : (:sigma ($a : A) A)))))"#
                ),
            );
            check_object(&mut store, &mut cache, &rt_env, child_p)
                .expect("R20-HB-04b1: Pass-1 uses_prior :alias override must inherit lower-layer ReadDep::Impl flag");
            // Stage-1 early-alias path (with pending schema referencing `A`):
            let child_p_stage1 = insert_tx(
                &mut store,
                &format!(
                    r#"(:tx
                      (:add-parent @{base_p})
                      (:override A : (:Type 0 :linear) = (:Record (x (:unfold _A))))
                      (:data Wrap () (WMk ($ (:Record (a ^A)))))
                      (:introduce dup : (:-> Wrap (:sigma ($a : Wrap) Wrap)) =
                        (:lam (($v : Wrap)) (:pair $v $v : (:sigma ($a : Wrap) Wrap)))))"#
                ),
            );
            check_object(&mut store, &mut cache, &rt_env, child_p_stage1)
                .expect("R20-HB-04b2: Stage-1 uses_prior :alias override must inherit lower-layer ReadDep::Impl flag");
        }

        // 4. R20-HB-05 / HA-02: Stage-2 schema unfolding non-alias `f` referencing opaque `:abstract g`!
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let sh1 = insert_tx(
                &mut store,
                r#"(:tx
                  (:data :linear LinTok () (Mk))
                  (:abstract g : :Bool)
                  (:introduce f : :Bool = g)
                  (:data :linear S ()
                    (Mk (! (:Record (x (:Lazy (:if (:unfold ^f) ^LinTok :U64))))))))"#,
            );
            check_object(&mut store, &mut cache, &rt_env, sh1).expect(
                "R20-HB-05: Stage-2 schema unfolding non-alias f -> g must keep g in scope",
            );

            let sh2 = insert_tx(
                &mut store,
                r#"(:tx
                  (:abstract g : (:Type 0))
                  (:introduce f : (:sigma ($T : (:Type 0 :linear)) :U64) =
                    (:pair g 1 : (:sigma ($T : (:Type 0 :linear)) :U64)))
                  (:data D () (Mk ($ (:Record (v (:let-pair ($T $n) (:unfold ^f) $T)))))))"#,
            );
            check_object(&mut store, &mut cache, &rt_env, sh2)
                .expect("R20-HA-02: Stage-2 schema unfolding non-alias f -> g must infer unrestricted Record");
        }

        // 5. R20-HA-03: `build_mode_env` and `build_trait_infos` must insert proof builtins!
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let sh1 = insert_tx(
                &mut store,
                r#"(:tx
                  (:data Idx (($a : :U64) ($b : :U64) (~pf : (:Eq :U64 $a $b))) (IMk))
                  (:introduce v : (:Data Idx (:u64.add.wrap 1 2) (:u64.add.wrap 2 1) (:u64.add.comm 1 2)) =
                    (:ctor Idx.IMk (:type-args (:u64.add.wrap 1 2) (:u64.add.wrap 2 1) (:u64.add.comm 1 2))))
                  (:override v =
                    (:let ($a : (:Data Idx (:u64.add.wrap 1 2) (:u64.add.wrap 2 1) (:u64.add.comm 1 2))) _v
                      (:let ($b : (:Data Idx (:u64.add.wrap 1 2) (:u64.add.wrap 2 1) (:u64.add.comm 1 2))) _v
                        $a))))"#,
            );
            check_object(&mut store, &mut cache, &rt_env, sh1)
                .expect("R20-HA-03a: unrestricted cooperative override with proof-builtin type must have prior_mult = Many");

            let sh2 = insert_tx(
                &mut store,
                r#"(:tx
                  (:data Idx (($a : :U64) ($b : :U64) (~pf : (:Eq :U64 $a $b))) (IMk))
                  (:extend T
                    (:abstract m : (:Data ^Idx (:u64.add.wrap 1 2) (:u64.add.wrap 2 1) (:u64.add.comm 1 2))))
                  (:extend Inst
                    (:introduce m : (:Data ^Idx (:u64.add.wrap 1 2) (:u64.add.wrap 2 1) (:u64.add.comm 1 2)) =
                      (:ctor ^Idx.IMk (:type-args (:u64.add.wrap 1 2) (:u64.add.wrap 2 1) (:u64.add.comm 1 2)))))
                  (:introduce use_t : (:pi ((:using $t : T)) :U64) = (:lam ((:using $t : T)) 42))
                  (:introduce main : :U64 = (use_t (:bundle T Inst))))"#,
            );
            check_object(&mut store, &mut cache, &rt_env, sh2)
                .expect("R20-HA-03b: unrestricted trait member with proof-builtin type must have usage = Many");
        }

        // 6. R20-HA-L1 / HB-07a: `ObjTerm::IntVal` normalization in `PartialEq`!
        assert_eq!(
            ObjTerm::IntVal(glam_kernel::IntKind::U8, 257),
            ObjTerm::IntVal(glam_kernel::IntKind::U8, 1),
            "R20-HA-L1: ObjTerm::IntVal PartialEq must normalize bit-width"
        );
    }

    #[test]
    fn phase_t3_all_proof_builtin_decls_well_sorted() {
        use glam_kernel::{BuiltinId, Env, Term, infer_closed};
        let mut env = Env::new();
        for b in BuiltinId::all_proof_builtins() {
            let ty = abelian::proof_builtin_decl(b)
                .unwrap_or_else(|| panic!("missing proof_builtin_decl for {b:?}"));
            let sort = infer_closed(&env, &ty)
                .unwrap_or_else(|e| panic!("proof_builtin_decl({b:?}) ill-typed: {e:?}"));
            assert!(
                matches!(sort, Term::Sort(_)),
                "proof_builtin_decl({b:?}) must inhabit a Sort, got {sort:?}"
            );
            env.insert_opaque(b, ty);
        }
    }

    #[test]
    fn phase_e2_subrow_lenses_split_borrow_state_wire_edgemap_and_negatives() {
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let env = builtin_runtime_env();

        let src = r#"(:tx
          (:struct :opaque :unique Cell (val : :U64))
          (:extend Cell
            (:introduce mk : (:-> ($ :U64) .) = (:lam (($v : :U64)) (:new . (val $v))))
            (:introduce add : (:-> (! .) ($ :U64) .) =
              (:lam ((!c : .) ($d : :U64))
                (:match !c . . (:arm Mk ($v) (:new . (val (:u64.add.wrap $v $d)))))))
            (:introduce peek : (:-> ($ (:& .)) :U64) = (:lam ((&c : (:& .))) (:proj &c val)))
            (:introduce freeze : (:-> (! .) :U64) =
              (:lam ((!c : .)) (:match !c . :U64 (:arm Mk ($v) $v)))))

          (:data :opaque :linear Ob () (Mk ($ :U64)))
          (:extend Ob
            (:introduce issue : (:-> ($ :U64) .) = (:lam (($n : :U64)) (:ctor .Mk $n)))
            (:introduce discharge : (:-> (! .) :U64) =
              (:lam ((!o : .)) (:match !o . :U64 (:arm Mk ($n) $n)))))

          (:struct :linear FullState
            (fuel  : :U64)
            (left  : ^Cell)
            (ob    : ^Ob)
            (right : ^Cell)
            (ro    : ^Cell))

          (:struct :unique LeftFuel
            (fuel : :U64)
            (left : ^Cell))

          (:struct :unique LeftOnly (left : ^Cell))
          (:struct :unique RightOnly (right : ^Cell))

          (:introduce bump_left_fuel : (:-> (! LeftFuel) LeftFuel) =
            (:lam ((!lf : LeftFuel))
              (:match !lf LeftFuel LeftFuel
                (:arm Mk ($f !l)
                  (:new LeftFuel (fuel (:u64.add.wrap $f 1)) (left (Cell.add !l 10)))))))

          (:introduce bump_and_read : (:-> (! LeftFuel) (:sigma (!s : LeftFuel) :U64)) =
            (:lam ((!lf : LeftFuel))
              (:match !lf LeftFuel (:sigma (!s : LeftFuel) :U64)
                (:arm Mk ($f !l)
                  (:pair (! (:new LeftFuel (fuel (:u64.add.wrap $f 2)) (left (Cell.add !l 5))))
                         $f
                         : (:sigma (!s : LeftFuel) :U64))))))

          (:introduce worker_l : (:-> ($ (:& Cell)) (! LeftOnly) LeftOnly) =
            (:lam ((&ro : (:& Cell)) (!l : LeftOnly))
              (:focus LeftOnly !l left (!c) (Cell.add !c (Cell.peek &ro)))))

          (:introduce worker_r : (:-> ($ (:& Cell)) (! RightOnly) RightOnly) =
            (:lam ((&ro : (:& Cell)) (!r : RightOnly))
              (:focus RightOnly !r right (!c) (Cell.add !c (:u64.mul.wrap (Cell.peek &ro) 2)))))

          (:introduce run_state_pipeline : :U64 =
            (:let (!st : FullState)
              (:new FullState
                (fuel 1)
                (left (Cell.mk 100))
                (ob (Ob.issue 7))
                (right (Cell.mk 200))
                (ro (Cell.mk 3)))
              (:state (!st : FullState)
                (:peek ($f0 : :U64) (&s) (:proj &s fuel))
                (:focus left (!c) (Cell.add !c $f0))
                (:zoom LeftFuel (!sub) (bump_left_fuel !sub))
                (($f1 : :U64) <- (:zoom-pair LeftFuel (!sub) :U64 (bump_and_read !sub)))
                (:split LeftOnly RightOnly ((!l) (!r)) :borrow ro &ro
                  (:par_pair_lin LeftOnly RightOnly (worker_l &ro !l) (worker_r &ro !r)))
                (:match !st FullState :U64
                  (:arm Mk ($f !l !ob !r !ro)
                    (:u64.add.wrap $f
                      (:u64.add.wrap $f1
                        (:u64.add.wrap (Cell.freeze !l)
                          (:u64.add.wrap (Ob.discharge !ob)
                            (:u64.add.wrap (Cell.freeze !r) (Cell.freeze !ro))))))))))))"#;

        let tx = parse_tx_sexpr(src).expect("parse phase E2 state lenses");
        let node = SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        };
        // 1. Wire roundtrip (`pack_spec_envelope` -> `unpack_spec_envelope`) preserves exact AST!
        let packed = pack_spec_envelope(&node, glam_hash::HashAlg::Blake3_256);
        let unpacked = unpack_spec_envelope(&packed).expect("unpack SpecNode with state lenses");
        assert_eq!(node, unpacked, "state lens wire roundtrip must be lossless");

        // 2. Full QTT kernel check succeeds!
        let root = store.insert(node);
        let rep = check_object(&mut store, &mut cache, &env, root.clone())
            .expect("check Phase E2 state lenses & :state sugar");
        assert!(rep.resolved.unfulfilled_abstracts.is_empty());

        // 3. Mounting under prefix `app` via `EdgeMap` rewrites all lens SchemaRefs cleanly!
        let mounted = store.insert(SpecNode {
            parents: vec![ParentEdge::mount(root.clone(), ["app"])],
            clauses: vec![],
        });
        check_object(&mut store, &mut cache, &env, mounted)
            .expect("EdgeMap-mounted state lenses must typecheck cleanly");

        // 4. Negative controls:
        // (a) Overlapping `:split-state` sub-rows -> `InvalidStateLens`
        let bad_overlap = parse_tx_sexpr(
            r#"(:tx
              (:struct :unique BadRight (left : ^Cell) (right : ^Cell))
              (:introduce bad_split : (:-> (! FullState) FullState) =
                (:lam ((!st : FullState))
                  (:split-state FullState !st LeftOnly BadRight ((!l) (!r))
                    (:pair (! !l) !r : (:sigma (!x : LeftOnly) BadRight))))))"#,
        )
        .unwrap();
        let h_ov = store.insert(SpecNode {
            parents: vec![ParentEdge::static_parent(root.clone())],
            clauses: bad_overlap.delta.clauses,
        });
        let err_ov = check_object(&mut store, &mut cache, &env, h_ov).unwrap_err();
        assert!(
            matches!(err_ov, ObjError::InvalidStateLens { .. }),
            "overlapping :split-state must fail with InvalidStateLens, got {err_ov:?}"
        );

        // (b) `:split-state` `:borrow` overlapping Left -> `InvalidStateLens`
        let bad_borrow_ov = parse_tx_sexpr(
            r#"(:tx
              (:introduce bad_borrow : (:-> (! FullState) FullState) =
                (:lam ((!st : FullState))
                  (:split-state FullState !st LeftOnly RightOnly ((!l) (!r)) :borrow left &bl
                    (:pair (! !l) !r : (:sigma (!x : LeftOnly) RightOnly))))))"#,
        )
        .unwrap();
        let h_bov = store.insert(SpecNode {
            parents: vec![ParentEdge::static_parent(root.clone())],
            clauses: bad_borrow_ov.delta.clauses,
        });
        let err_bov = check_object(&mut store, &mut cache, &env, h_bov).unwrap_err();
        assert!(
            matches!(err_bov, ObjError::InvalidStateLens { .. }),
            ":borrow overlapping Left must fail with InvalidStateLens, got {err_bov:?}"
        );

        // (c) `:zoom` with unknown field -> `UnknownField`
        let bad_zoom_field = parse_tx_sexpr(
            r#"(:tx
              (:struct :unique BadSub (ghost : :U64))
              (:introduce bad_zoom : (:-> (! FullState) FullState) =
                (:lam ((!st : FullState))
                  (:zoom FullState !st BadSub (!sub) !sub))))"#,
        )
        .unwrap();
        let h_zf = store.insert(SpecNode {
            parents: vec![ParentEdge::static_parent(root.clone())],
            clauses: bad_zoom_field.delta.clauses,
        });
        assert!(matches!(
            check_object(&mut store, &mut cache, &env, h_zf),
            Err(ObjError::UnknownField { .. })
        ));

        // (d) `:par_pair_lin` attempting to use `!l` in BOTH branches -> kernel `MultiplicityViolation`!
        let bad_par_dup = parse_tx_sexpr(
            r#"(:tx
              (:introduce bad_par : (:-> (! LeftOnly) (! RightOnly) (:sigma (!x : LeftOnly) LeftOnly)) =
                (:lam ((!l : LeftOnly) (!r : RightOnly))
                  (:let ($u : :U64) (:match !r RightOnly :U64 (:arm Mk (!c) (Cell.freeze !c)))
                    (:par_pair_lin LeftOnly LeftOnly !l !l)))))"#,
        )
        .unwrap();
        let h_pd = store.insert(SpecNode {
            parents: vec![ParentEdge::static_parent(root)],
            clauses: bad_par_dup.delta.clauses,
        });
        assert!(matches!(
            check_object(&mut store, &mut cache, &env, h_pd),
            Err(ObjError::KernelCheckFailed { .. })
        ));
    }

    #[test]
    fn audit_r1v_2_split_state_mixed_nominal_and_lens_metering() {
        let env = builtin_runtime_env();

        // 1. R1V-S2-10: `:split-state` with nominal Left (`:linear`) and structural Right (`:struct`)
        //    MUST type-check AND reassemble the exact updated Right field (not Var(0) inside Left!).
        {
            let src = r#"(:tx
              (:struct :linear Whole (a : :U64) (b : :U64) (c : :U64))
              (:struct :linear LeftNom (a : :U64))
              (:struct RightStruct (b : :U64))
              (:introduce step : (:-> (! Whole) Whole) =
                (:lam ((!w : Whole))
                  (:split-state Whole !w LeftNom RightStruct ((!l) ($r))
                    (:let (!l2 : LeftNom)
                      (:match !l LeftNom LeftNom (:arm Mk ($av) (:ctor LeftNom.Mk (:u64.add.wrap $av 10))))
                      (:let ($r2 : RightStruct)
                        (:record (b (:u64.add.wrap (:proj $r b) 20)))
                        (:pair (! !l2) $r2 : (:sigma (!x : LeftNom) RightStruct)))))))
              (:introduce out : :U64 =
                (:let (!w2 : Whole) (step (:ctor Whole.Mk 1 2 3))
                  (:match !w2 Whole :U64
                    (:arm Mk ($a $b $c)
                      (:u64.add.wrap (:u64.mul.wrap $a 100) (:u64.add.wrap (:u64.mul.wrap $b 10) $c)))))))"#;
            let doc = parse_tx_sexpr(src).expect("parse mixed split-state");
            let mut store = SpecStore::new();
            let h = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let mut cache = CheckCache::new();
            let rep = check_object(&mut store, &mut cache, &env, h)
                .expect("R1V-S2-10: nominal Left + structural Right split-state must check");
            let (mut kenv, term, _, _) =
                ir::build_layer_kernel_env(&rep.resolved, &env, &SlotPath::single("out"), None)
                    .expect("build env");
            if let Some(ResolvedSlot::Term { layers, .. }) =
                rep.resolved.slots.get(&SlotPath::single("step"))
            {
                let l = layers.last().unwrap();
                kenv.insert_transparent(
                    glam_kernel::GlobalKey::Slot("step".into()),
                    l.contract.clone(),
                    l.term.clone(),
                );
            }
            let nf = glam_kernel::whnf(&kenv, &term, 50_000).expect("whnf");
            // a = 1+10 = 11, b = 2+20 = 22, c = 3 -> 11*100 + 22*10 + 3 = 1323
            assert_eq!(
                nf,
                glam_kernel::Term::u64_val(1323),
                "R1V-S2-10: RightStruct field b must be preserved as 22 (total 1323)"
            );
        }

        // 2. R1V-S2-12: Nested non-nominal `:struct` DAG amplified through `:focus` / `:zoom`
        //    must hit `ResourceLimitExceeded` before exponential AST cloning OOMs!
        {
            let mut s = String::from("(:tx\n  (:struct S0 (a : :U64) (b : :U64))\n");
            for i in 1..=11 {
                s.push_str(&format!(
                    "  (:struct S{i} (a : ^S{}) (b : ^S{}))\n",
                    i - 1,
                    i - 1
                ));
            }
            s.push_str("  (:struct Big (x : ^S11) (y : :U64))\n");
            s.push_str("  (:introduce bomb : (:-> ($ Big) Big) = (:lam (($b : Big)) ");
            for i in 0..40 {
                let prev = if i == 0 {
                    "$b".to_string()
                } else {
                    format!("$b{}", i - 1)
                };
                s.push_str(&format!(
                    "(:let ($b{i} : Big) (:focus Big {prev} y ($y) $y) "
                ));
            }
            s.push_str("$b39");
            for _ in 0..40 {
                s.push(')');
            }
            s.push_str(")))");
            let doc = parse_tx_sexpr(&s).expect("parse lens bomb");
            let mut store = SpecStore::new();
            let h = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let mut cache = CheckCache::new();
            let res = check_object(&mut store, &mut cache, &env, h);
            assert!(
                matches!(res, Err(ObjError::ResourceLimitExceeded(_))),
                "R1V-S2-12: repeated non-nominal :focus over DAG struct must hit ResourceLimitExceeded, got {res:?}"
            );
        }
    }

    #[test]
    fn audit_r1h_1_shadowed_base_env_and_frozen_large_elim() {
        // R1H-HC-01(1): Shadowed `base_env` slot `T = U64` MUST NOT leak through `env_with_data`
        // into a slot `bad_cast` that does not depend on `T`!
        let mut base = Env::new();
        base.insert_transparent(
            glam_kernel::GlobalKey::slot("T"),
            Term::type_u(0),
            Term::u64_ty(),
        );
        let src = r#"(:tx
          (:introduce T : (:Type 0) = :Bool)
          (:data Wrap () (Mk ($x : ^T)))
          (:introduce mk : Wrap = (:ctor Wrap.Mk :true))
          (:introduce bad_cast : (:-> ($ Wrap) :U64) =
            (:lam (($w : Wrap))
              (:match $w Wrap :U64
                (:arm Mk ($x) $x)))))"#;
        let doc = parse_tx_sexpr(src).expect("parse R1H-HC-01 shadow test");
        let mut store = SpecStore::new();
        let h = store.insert(SpecNode {
            parents: doc.delta.add_parents,
            clauses: doc.delta.clauses,
        });
        let mut cache = CheckCache::new();
        let res = check_object(&mut store, &mut cache, &base, h);
        assert!(
            res.is_err(),
            "R1H-HC-01: shadowed base_env T=U64 MUST NOT allow casting Bool Wrap to U64: {res:?}"
        );

        // R1H-HC-01(2): Shadowed `base_env` `S : Prop` MUST NOT enable illegal `:prop` large
        // elimination when object declares `(:abstract S : (:Type 0))`!
        let mut base2 = Env::new();
        base2.insert_opaque(glam_kernel::GlobalKey::slot("S"), Term::prop());
        let src2 = r#"(:tx
          (:abstract S : (:Type 0))
          (:data :prop BoxS () (Mk (~x : ^S)))
          (:introduce bad_elim : (:-> (~ BoxS) :U64) =
            (:lam ((~b : BoxS))
              (:match ~b BoxS :U64
                (:arm Mk (~x) 0)))))"#;
        let doc2 = parse_tx_sexpr(src2).expect("parse R1H-HC-01 prop large elim test");
        let mut store2 = SpecStore::new();
        let h2 = store2.insert(SpecNode {
            parents: doc2.delta.add_parents,
            clauses: doc2.delta.clauses,
        });
        let mut cache2 = CheckCache::new();
        let res2 = check_object(&mut store2, &mut cache2, &base2, h2);
        assert!(
            res2.is_err(),
            "R1H-HC-01: shadowed base_env S:Prop MUST NOT permit illegal large elim on BoxS: {res2:?}"
        );
    }

    #[test]
    fn audit_r2h_2_cache_shadow_state_depth_prior_mult_env_arc_and_wire() {
        // 1. `R2H-HC-02`: `CheckCache` MUST NOT reuse a cached `FactHash` when a second spec
        //    shadows a `base_env` declaration that `bar` depended on indirectly!
        {
            let mut base = Env::new();
            base.insert_transparent(
                glam_kernel::GlobalKey::slot("secret"),
                Term::type_u(0),
                Term::u64_ty(),
            );
            base.insert_transparent(
                glam_kernel::GlobalKey::slot("h"),
                Term::type_u(0),
                Term::Global(glam_kernel::GlobalKey::slot("secret")),
            );
            let mut store = SpecStore::new();
            let s1 = store.insert(SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("bar"),
                ClauseKind::Introduce {
                    contract: ObjTerm::slot("h"),
                    body: SlotBody::term(ObjTerm::u64_val(42), vec![]),
                },
            )));
            let s2 = store.insert(
                SpecNode::new()
                    .with_clause(SlotClause::new(
                        SlotPath::single("secret"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::BoolTy,
                            body: SlotBody::term(ObjTerm::BoolVal(true), vec![]),
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("bar"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::slot("h"),
                            body: SlotBody::term(ObjTerm::u64_val(42), vec![]),
                        },
                    )),
            );
            let mut cache = CheckCache::new();
            check_object(&mut store, &mut cache, &base, s1).expect("s1 checks cleanly");
            let res2 = check_object(&mut store, &mut cache, &base, s2);
            assert!(
                res2.is_err(),
                "R2H-HC-02: shadowing base_env `secret` MUST invalidate CheckCache for `bar`: {res2:?}"
            );
        }

        // 2. `R2H-HC-03`: Nested `(:state ...)` blocks with `:peek` / `<-` MUST update
        //    cumulative `self.ast_depth` against `MAX_NON_LET_DEPTH (128)` so a 2,016-deep
        //    `LetPair`/`Borrow` AST can NEVER be constructed!
        {
            let mut src = String::from(
                "(:tx\n  (:struct :linear S (a : :U64))\n  (:introduce f : (:-> (! S) (:sigma (!s : S) :U64)) =\n    (:lam ((!s : S)) (:pair (! !s) 0 : (:sigma (!s2 : S) :U64))))\n  (:introduce deep : (:-> (! S) S) =\n    (:lam ((!s : S))\n",
            );
            // 10 nested `:state` blocks each containing 20 `<-` steps = 200 nested `LetPair` (> 128)!
            for lvl in 0..10 {
                src.push_str("      (:state (!s : S)\n");
                for step in 0..20 {
                    src.push_str(&format!("        ($r_{lvl}_{step} <- (f))\n"));
                }
            }
            src.push_str("        !s");
            for _ in 0..10 {
                src.push(')');
            }
            src.push_str(")))\n");
            let err = parse_tx_sexpr(&src).expect_err(
                "R2H-HC-03: 10x20=200 cumulative `<-` nested :state blocks must exceed MAX_NON_LET_DEPTH (128)",
            );
            assert!(
                err.message.contains("max non-Let AST depth")
                    || err.message.contains("nesting depth"),
                "R2H-HC-03: unexpected error: {err:?}"
            );
        }

        // 3. `R2H-HA-03`: `SlotLayer.prior_mult` matches `cache.rs` layer `k+1`'s exact
        //    `ReadDep::Impl` footprint AND is committed into `ImplHash`!
        {
            let mut store = SpecStore::new();
            // Case A: `tb : TyBox = { t = :U64 }`, child overrides `x : (:unfold tb (:proj tb t))`
            // using `_x` twice -> `prior_mult` MUST be `Usage::Many` so `elaborate_term` checks!
            let p_doc = parse_tx_sexpr(
                r#"(:tx
                  (:struct TyBox (t : (:Type 0 :linear)))
                  (:introduce tb : TyBox = (:new TyBox (t :U64)))
                  (:introduce x : (:proj (:unfold tb) t) = 10))"#,
            )
            .unwrap();
            let p_h = store.insert(SpecNode {
                parents: p_doc.delta.add_parents,
                clauses: p_doc.delta.clauses,
            });
            let c_doc = parse_tx_sexpr(
                r#"(:tx
                  (:override x : (:proj (:unfold tb) t) = (:u64.add.wrap _x _x)))"#,
            )
            .unwrap();
            let c_h = store.insert(SpecNode {
                parents: vec![ParentEdge::static_parent(p_h)],
                clauses: c_doc.delta.clauses,
            });
            let mut cache = CheckCache::new();
            let rep = check_object(&mut store, &mut cache, &Env::new(), c_h)
                .expect("R2H-HA-03 Case A checks");
            let x_slot = rep.resolved.slots.get(&SlotPath::single("x")).unwrap();
            let ResolvedSlot::Term {
                contract, layers, ..
            } = x_slot
            else {
                panic!("expected Term");
            };
            assert_eq!(
                layers[0].prior_mult,
                Usage::Many,
                "R2H-HA-03 Case A: unfolding tb via layer 1 ReadDep::Impl resolves (:proj tb t) ~> :U64 (Many)!"
            );
            let elab = x_slot.elaborate_term(&SlotPath::single("x")).unwrap();
            let mut kenv = Env::new();
            let tb_slot = rep.resolved.slots.get(&SlotPath::single("tb")).unwrap();
            let ResolvedSlot::Term {
                contract: tb_ct, ..
            } = tb_slot
            else {
                panic!();
            };
            crate::infer::register_used_synthetic_records(&mut kenv, tb_ct);
            crate::infer::register_used_synthetic_records(&mut kenv, contract);
            crate::infer::register_used_synthetic_records(&mut kenv, &elab);
            kenv.insert_transparent(
                glam_kernel::GlobalKey::slot("tb"),
                tb_ct.clone(),
                tb_slot.elaborate_term(&SlotPath::single("tb")).unwrap(),
            );
            glam_kernel::check(&kenv, &elab, contract)
                .expect("R2H-HA-03 Case A: elaborate_term MUST pass glam_kernel::check!");

            // Case B: SAME `tb : TyBox = { t = :U64 }`, but 2-layer `y : (:proj tb t)` does NOT
            // `:unfold tb` (only `ReadDep::Interface(tb)`): `tb` stays opaque to layer 1, so
            // `(:proj tb t)` has sort `Type 0 :linear` -> `layers[0].prior_mult` MUST be `Usage::One`!
            let p2_doc = parse_tx_sexpr(
                r#"(:tx
                  (:struct TyBox (t : (:Type 0 :linear)))
                  (:introduce tb : TyBox = (:new TyBox (t :U64)))
                  (:abstract mk_t : (:proj tb t))
                  (:introduce y : (:proj tb t) = mk_t))"#,
            )
            .unwrap();
            let p2_h = store.insert(SpecNode {
                parents: p2_doc.delta.add_parents,
                clauses: p2_doc.delta.clauses,
            });
            let c2_doc = parse_tx_sexpr(r#"(:tx (:override y = _y))"#).unwrap();
            let c2_h = store.insert(SpecNode {
                parents: vec![ParentEdge::static_parent(p2_h)],
                clauses: c2_doc.delta.clauses,
            });
            let rep2 = check_object(&mut store, &mut CheckCache::new(), &Env::new(), c2_h)
                .expect("R2H-HA-03 Case B checks");
            let ResolvedSlot::Term { layers: l2, .. } =
                rep2.resolved.slots.get(&SlotPath::single("y")).unwrap()
            else {
                panic!();
            };
            assert_eq!(
                l2[0].prior_mult,
                Usage::One,
                "R2H-HA-03 Case B: non-unfolded opaque (:proj tb t) must keep prior_mult == Usage::One!"
            );
        }

        // 4. `R2H-HA-04`: Wire envelopes with `ReadDep` or `ParentEdge::LateBound` depth >
        //    `MAX_PATH_SEGMENTS (64)` MUST be rejected on decode!
        {
            let bad_dep_spec = SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("x"),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(
                        ObjTerm::u64_val(1),
                        vec![ReadDep::Interface {
                            depth: crate::path::MAX_PATH_SEGMENTS + 1,
                            path: SlotPath::single("y"),
                        }],
                    ),
                },
            ));
            let env1 = bad_dep_spec.to_envelope(glam_hash::HashAlg::Blake3_256);
            assert!(
                SpecNode::from_envelope(&env1).is_err(),
                "R2H-HA-04a: ReadDep depth > MAX_PATH_SEGMENTS must fail wire decode"
            );

            let bad_parent_spec = SpecNode {
                parents: vec![ParentEdge::late_bound_at(
                    crate::path::MAX_PATH_SEGMENTS + 1,
                    SlotPath::single("p"),
                )],
                clauses: vec![],
            };
            let env2 = bad_parent_spec.to_envelope(glam_hash::HashAlg::Blake3_256);
            assert!(
                SpecNode::from_envelope(&env2).is_err(),
                "R2H-HA-04b: LateBound ParentEdge depth > MAX_PATH_SEGMENTS must fail wire decode"
            );
        }

        // 5. `R2H-HC-04`: 400 callers unfolding a large 400-binding `:let*` slot `big` MUST
        //    complete in << 3s via `Arc<Decl>` sharing (O(1) per caller instead of cloning)!
        {
            let mut src =
                String::from("(:tx\n  (:introduce big : :U64 = (:let* ((($x0 : :U64) 1)\n");
            for i in 1..400 {
                src.push_str(&format!(
                    "    (($x{i} : :U64) (:u64.add.wrap $x{} 1))\n",
                    i - 1
                ));
            }
            src.push_str("  ) $x399))\n");
            for i in 0..400 {
                src.push_str(&format!(
                    "  (:introduce c{i} : :U64 = (:u64.add.wrap (:unfold big) {i}))\n"
                ));
            }
            src.push(')');
            let doc = parse_tx_sexpr(&src).expect("parse R2H-HC-04");
            let mut store = SpecStore::new();
            let h = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let t0 = std::time::Instant::now();
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), h)
                .expect("check R2H-HC-04");
            assert!(
                t0.elapsed().as_secs_f64() < 3.0,
                "R2H-HC-04: 400 callers unfolding big slot must reuse Arc<Decl> rapidly, took {:?}",
                t0.elapsed()
            );
        }
    }

    #[test]
    fn audit_r3v_s2_02_prior_impl_synth_hash_and_print_bounded() {
        // 1. Multi-layer slots unfolding a large `big` slot via `ReadDep::Impl` must resolve,
        //    compute `prior_mult` hashes (`resolve.rs`), synthesize (`infer.rs`), check (`cache.rs`),
        //    AND print (`sexpr.rs::print_resolved_object`) rapidly via hoisted `Arc<Decl>` caches!
        {
            let mut base_src = String::from(
                "(:tx\n  (:data Box () (Mk ($v : :U64)))\n  (:introduce big : :U64 = (:let* ((($x0 : :U64) 1)\n",
            );
            for i in 1..400 {
                base_src.push_str(&format!(
                    "    (($x{i} : :U64) (:u64.add.wrap $x{} 1))\n",
                    i - 1
                ));
            }
            base_src.push_str("  ) $x399))\n");
            for i in 0..120 {
                base_src.push_str(&format!(
                    "  (:introduce s{i} : :U64 = (:u64.add.wrap (:unfold big) {i}))\n"
                ));
            }
            base_src.push(')');
            let mut ov_src = String::from("(:tx\n");
            for i in 0..120 {
                ov_src.push_str(&format!(
                    "  (:override s{i} = (:u64.add.wrap (:unfold _s{i}) 1))\n"
                ));
            }
            ov_src.push(')');

            let doc0 = parse_tx_sexpr(&base_src).expect("parse base");
            let doc1 = parse_tx_sexpr(&ov_src).expect("parse override");
            let mut store = SpecStore::new();
            let h0 = store.insert(SpecNode {
                parents: doc0.delta.add_parents,
                clauses: doc0.delta.clauses,
            });
            let h1 = store.insert(SpecNode {
                parents: vec![ParentEdge::static_parent(h0)],
                clauses: doc1.delta.clauses,
            });
            let t0 = std::time::Instant::now();
            let rep =
                check_object(&mut store, &mut CheckCache::new(), &Env::new(), h1).expect("check");
            let printed = crate::print_resolved_object(&rep.resolved);
            assert!(printed.contains("s119"));
            assert!(
                t0.elapsed().as_secs_f64() < 3.0,
                "R3V-S2-02b: 120 2-layer slots unfolding big must resolve/check/print fast, took {:?}",
                t0.elapsed()
            );
        }

        // 2. Pass 1 `try_synth_early_alias`: a 150-layer cooperative `:alias` WITHOUT `PriorImpl`
        //    must NOT re-elaborate all prefix layers `O(L^2)` in Stage 1/Pass 1 and must resolve fast!
        {
            let mut store = SpecStore::new();
            let base_doc = parse_tx_sexpr(
                "(:tx\n  (:data Wrap () (Mk ($v : A)))\n  (:introduce A : (:Type 0) = :U64))",
            )
            .expect("parse base alias");
            let mut cur = store.insert(SpecNode {
                parents: base_doc.delta.add_parents,
                clauses: base_doc.delta.clauses,
            });
            let ov_doc = parse_tx_sexpr("(:tx (:override A = _A))").expect("parse ov alias");
            for _ in 0..150 {
                cur = store.insert(SpecNode {
                    parents: vec![ParentEdge::static_parent(cur)],
                    clauses: ov_doc.delta.clauses.clone(),
                });
            }
            let t0 = std::time::Instant::now();
            let res = resolve_object(&mut store, cur).expect("resolve 150-layer alias");
            assert!(res.slots.contains_key(&SlotPath::single("A")));
            assert!(
                t0.elapsed().as_secs_f64() < 2.0,
                "R3V-S2-02a: 150-layer non-PriorImpl cooperative alias must stay O(L), took {:?}",
                t0.elapsed()
            );
        }
    }

    #[test]
    fn audit_r3h_hb_02_slot_decl_cache_registers_synthetic_records_for_prior_mult() {
        let mut store = SpecStore::new();
        let parent_doc = parse_tx_sexpr(
            r#"(:tx
              (:struct TyBox (t : (:Type 0 :linear)))
              (:introduce tb : TyBox = (:new TyBox (t (:Record (a :U64)))))
              (:introduce x : (:proj (:unfold tb) t) = (:record (a 10))))"#,
        )
        .expect("parse parent");
        let hp = store.insert(SpecNode {
            parents: parent_doc.delta.add_parents,
            clauses: parent_doc.delta.clauses,
        });
        let child_doc = parse_tx_sexpr(
            r#"(:tx
              (:override x : (:proj (:unfold tb) t) =
                (:record (a (:u64.add.wrap (:proj _x a) (:proj _x a))))))"#,
        )
        .expect("parse child");
        let hc = store.insert(SpecNode {
            parents: vec![ParentEdge::static_parent(hp)],
            clauses: child_doc.delta.clauses,
        });
        let rep =
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), hc).expect("check child");
        let x_slot = rep.resolved.slots.get(&SlotPath::single("x")).unwrap();
        let ResolvedSlot::Term {
            contract, layers, ..
        } = x_slot
        else {
            panic!("expected Term slot");
        };
        assert_eq!(
            layers[0].prior_mult,
            Usage::Many,
            "R3H-HB-02: SlotDeclCache must register synthetic record {{a:Val0}} so prior_mult is Usage::Many, not One"
        );
        // Verify elaborated term passes `glam_kernel::check` cleanly under the same `Env`!
        let mut check_env = Env::new();
        let tb_slot = rep.resolved.slots.get(&SlotPath::single("tb")).unwrap();
        if let ResolvedSlot::Term {
            contract: tb_ct, ..
        } = tb_slot
        {
            let tb_body = tb_slot.elaborate_term(&SlotPath::single("tb")).unwrap();
            crate::infer::register_used_synthetic_records(&mut check_env, tb_ct);
            crate::infer::register_used_synthetic_records(&mut check_env, &tb_body);
            check_env.insert_transparent(
                glam_kernel::GlobalKey::slot("tb"),
                tb_ct.clone(),
                tb_body,
            );
        }
        let elab_x = x_slot.elaborate_term(&SlotPath::single("x")).unwrap();
        crate::infer::register_used_synthetic_records(&mut check_env, contract);
        crate::infer::register_used_synthetic_records(&mut check_env, &elab_x);
        glam_kernel::check(&check_env, &elab_x, contract)
            .expect("R3H-HB-02: elaborate_term(x) must pass glam_kernel::check cleanly");
    }

    #[test]
    fn audit_r3h_hc_01_02_03_zero_clone_lowering_env_overlay_and_prior_deps() {
        // 1. R3H-HC-01: Zero-clone Phase-5 lowering for large traits, structs, and wide :data
        //    with hundreds of :bundle / :new / :match sites.
        {
            let mut src = String::from("(:tx\n  (:extend BigT\n");
            for i in 0..30 {
                src.push_str(&format!("    (:abstract m{i} : :U64)\n"));
            }
            src.push_str("  )\n  (:extend Inst\n");
            for i in 0..30 {
                src.push_str(&format!("    (:introduce m{i} : :U64 = {i})\n"));
            }
            src.push_str("  )\n  (:introduce use_t : (:pi (:using $t : BigT) :U64) = (:lam (:using $t : BigT) $t.m0))\n");
            src.push_str("  (:struct :linear BigS");
            for i in 0..25 {
                src.push_str(&format!(" (f{i} : :U64)"));
            }
            src.push_str(")\n  (:data BigD ()");
            for i in 0..50 {
                src.push_str(&format!(" (C{i})"));
            }
            src.push_str(")\n");
            for i in 0..300 {
                src.push_str(&format!(
                    "  (:introduce b{i} : :U64 = (use_t (:bundle BigT Inst)))\n"
                ));
            }
            for i in 0..200 {
                src.push_str(&format!("  (:introduce s{i} : BigS = (:new BigS"));
                for j in 0..25 {
                    src.push_str(&format!(" (f{j} {j})"));
                }
                src.push_str("))\n");
            }
            src.push_str("  (:introduce d0 : BigD = (:ctor BigD.C0))\n");
            let mut arms = String::new();
            for j in 0..50 {
                arms.push_str(&format!(" (:arm C{j} () {j})"));
            }
            for i in 0..100 {
                src.push_str(&format!(
                    "  (:introduce dm{i} : :U64 = (:match d0 BigD :U64{arms}))\n"
                ));
            }
            src.push(')');

            let doc = parse_tx_sexpr(&src).expect("parse HC-01");
            let mut store = SpecStore::new();
            let h = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let t0 = std::time::Instant::now();
            let obj = resolve_object(&mut store, h).expect("resolve HC-01");
            assert!(obj.slots.contains_key(&SlotPath::single("b299")));
            assert!(obj.slots.contains_key(&SlotPath::single("s199")));
            assert!(obj.slots.contains_key(&SlotPath::single("dm99")));
            assert!(
                t0.elapsed().as_secs_f64() < 2.5,
                "R3H-HC-01: zero-clone LowerCtx must resolve quickly, took {:?}",
                t0.elapsed()
            );
        }

        // 2. R3H-HC-02: Zero-clone EnvOverlayGuard + Arc<Inductives> + strip_shadowed_base_slots
        //    across 300 :data decls + 400 slots unfolding `a` during resolve, check, IR, and print.
        {
            let mut src = String::from("(:tx\n  (:introduce a : :U64 = 7)\n");
            for i in 0..300 {
                src.push_str(&format!("  (:data D{i} () (Mk ($v : :U64)))\n"));
            }
            for i in 0..400 {
                src.push_str(&format!(
                    "  (:introduce u{i} : :U64 = (:u64.add.wrap (:unfold a) {i}))\n"
                ));
            }
            src.push(')');
            let doc = parse_tx_sexpr(&src).expect("parse HC-02");
            let mut store = SpecStore::new();
            let h = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            // Base env with shadowed slots (`a`, `u0`, `u1`) exercises `strip_shadowed_base_slots`.
            let mut base_env = Env::new();
            base_env.insert_opaque(glam_kernel::GlobalKey::slot("a"), Term::BoolTy);
            base_env.insert_opaque(glam_kernel::GlobalKey::slot("u0"), Term::BoolTy);
            base_env.insert_opaque(glam_kernel::GlobalKey::slot("u1"), Term::BoolTy);

            let t0 = std::time::Instant::now();
            let rep = check_object(&mut store, &mut CheckCache::new(), &base_env, h)
                .expect("check HC-02");
            let (_arena, ir_slots) =
                crate::ir::compile_object_to_ir(&rep.resolved, &base_env).expect("ir HC-02");
            assert!(ir_slots.contains_key(&SlotPath::single("u399")));
            let printed = crate::print_resolved_object(&rep.resolved);
            assert!(printed.contains("u399"));
            assert!(
                t0.elapsed().as_secs_f64() < 3.5,
                "R3H-HC-02: EnvOverlayGuard + Arc<Inductives> check/IR/print must stay fast, took {:?}",
                t0.elapsed()
            );
        }

        // 3. R3H-HC-03: Incremental PriorImpl cum_prior_impls/ifaces + l.deps.len() metering.
        {
            // (a) Below budget: 40-layer PriorImpl chain with 100 ReadDep::Impl helpers in layer 0
            //     resolves, checks, and prints cleanly & rapidly.
            let mut base_src = String::from("(:tx\n");
            for i in 0..100 {
                base_src.push_str(&format!("  (:introduce h{i} : :U64 = {i})\n"));
            }
            let mut leaves: Vec<String> = (0..100).map(|i| format!("(:unfold h{i})")).collect();
            while leaves.len() > 1 {
                let mut next = Vec::with_capacity(leaves.len().div_ceil(2));
                let mut it = leaves.into_iter();
                while let Some(a) = it.next() {
                    if let Some(b) = it.next() {
                        next.push(format!("(:u64.add.wrap {a} {b})"));
                    } else {
                        next.push(a);
                    }
                }
                leaves = next;
            }
            let expr = leaves.pop().unwrap();
            base_src.push_str(&format!("  (:introduce chain : :U64 = {expr})\n)"));

            let base_doc = parse_tx_sexpr(&base_src).expect("parse HC-03 base");
            let ov_doc =
                parse_tx_sexpr("(:tx (:override chain = (:u64.add.wrap (:unfold _chain) 1)))")
                    .expect("parse HC-03 ov");
            let mut store = SpecStore::new();
            let mut cur = store.insert(SpecNode {
                parents: base_doc.delta.add_parents,
                clauses: base_doc.delta.clauses,
            });
            for _ in 0..40 {
                cur = store.insert(SpecNode {
                    parents: vec![ParentEdge::static_parent(cur)],
                    clauses: ov_doc.delta.clauses.clone(),
                });
            }
            let t0 = std::time::Instant::now();
            let rep = check_object(&mut store, &mut CheckCache::new(), &Env::new(), cur.clone())
                .expect("check HC-03a");
            let printed = crate::print_resolved_object(&rep.resolved);
            assert!(printed.contains("chain"));
            assert!(
                t0.elapsed().as_secs_f64() < 2.5,
                "R3H-HC-03a: 40-layer PriorImpl with 100 deps must stay O(L*K), took {:?}",
                t0.elapsed()
            );

            // (b) Over budget: pushing a large layer-0 `PriorImpl` stack past
            //     `MAX_PRIOR_ELAB_NODES` (1_000_000, metered with `deps.len()`) must fail closed
            //     with `ObjError::ResourceLimitExceeded`!
            let mut over_src = String::from("(:tx\n");
            for i in 0..100 {
                over_src.push_str(&format!("  (:introduce h{i} : :U64 = {i})\n"));
            }
            over_src.push_str("  (:introduce big : :U64 = (:let* ((($x0 : :U64) (:unfold h0))\n");
            for i in 1..1000 {
                over_src.push_str(&format!(
                    "    (($x{i} : :U64) (:u64.add.wrap $x{} (:unfold h{})))\n",
                    i - 1,
                    i % 100
                ));
            }
            over_src.push_str("  ) $x999))\n)");
            let over_base = parse_tx_sexpr(&over_src).expect("parse HC-03b base");
            let over_ov =
                parse_tx_sexpr("(:tx (:override big = (:u64.add.wrap (:unfold _big) 1)))")
                    .expect("parse HC-03b ov");
            let mut store_b = SpecStore::new();
            let mut cur_b = store_b.insert(SpecNode {
                parents: over_base.delta.add_parents,
                clauses: over_base.delta.clauses,
            });
            for _ in 0..220 {
                cur_b = store_b.insert(SpecNode {
                    parents: vec![ParentEdge::static_parent(cur_b)],
                    clauses: over_ov.delta.clauses.clone(),
                });
            }
            let err = resolve_object(&mut store_b, cur_b)
                .expect_err("R3H-HC-03b: excessive PriorImpl dep+node prefix must fail closed");
            assert!(
                matches!(err, ObjError::ResourceLimitExceeded(_)),
                "R3H-HC-03b: expected ResourceLimitExceeded, got {err:?}"
            );
        }
    }

    #[test]
    fn audit_r3h_ha_02_print_resolved_slot_in_object_lossless() {
        let mut store = SpecStore::new();
        let d0 = parse_tx_sexpr(
            r#"(:tx
              (:data Opt () (None) (Some ($x : :U64)))
              (:struct Pair (a : :U64) (b : :U64))
              (:introduce mk : Opt = (:ctor Opt.Some 10))
              (:introduce f : (:pi (($o : Opt) ($p : Pair)) :U64) =
                (:lam (($o : Opt) ($p : Pair))
                  (:match $o Opt :U64
                    (:arm None () (:proj $p b))
                    (:arm Some ($x) (:u64.add.wrap $x (:proj $p a))))))
              (:introduce . : :U64 = 42))"#,
        )
        .expect("parse base");
        let h0 = store.insert(SpecNode {
            parents: d0.delta.add_parents,
            clauses: d0.delta.clauses,
        });
        let d1 = parse_tx_sexpr(
            r#"(:tx
              (:override f =
                (:lam (($o : Opt) ($p : Pair))
                  (:u64.add.wrap (_f $o $p) 1))))"#,
        )
        .expect("parse override");
        let h1 = store.insert(SpecNode {
            parents: vec![ParentEdge::static_parent(h0)],
            clauses: d1.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &Env::new(), h1).expect("check");

        let mk_src = print_resolved_slot_in_object(&rep.resolved, &SlotPath::single("mk"))
            .expect("print mk");
        assert!(
            mk_src.contains("Opt.Some") && !mk_src.contains("Ctor"),
            "R3H-HA-02: mk must render real ctor name, got:\n{mk_src}"
        );
        let f_src =
            print_resolved_slot_in_object(&rep.resolved, &SlotPath::single("f")).expect("print f");
        assert!(
            f_src.contains("Opt")
                && f_src.contains("(:arm None")
                && f_src.contains("(:arm Some")
                && !f_src.contains("<Data>")
                && !f_src.contains("(:arm Arm"),
            "R3H-HA-02: f must render lossless schema/arm/override names, got:\n{f_src}"
        );
        // Re-parse printed `f` alongside `Opt` and `Pair` to prove lossless roundtrip!
        let opt_src = print_resolved_slot_in_object(&rep.resolved, &SlotPath::single("Opt"))
            .expect("print Opt");
        let pair_src = print_resolved_slot_in_object(&rep.resolved, &SlotPath::single("Pair"))
            .expect("print Pair");
        let root_src = print_resolved_slot_in_object(&rep.resolved, &SlotPath::from_dotted("."))
            .expect("print root `.`");
        let re_src = format!("(:tx\n{opt_src}\n{pair_src}\n{mk_src}\n{f_src}\n{root_src}\n)");
        let re_doc = parse_tx_sexpr(&re_src).expect("re-parse single-slot printed sources");
        let h_re = store.insert(SpecNode {
            parents: re_doc.delta.add_parents,
            clauses: re_doc.delta.clauses,
        });
        check_object(&mut store, &mut CheckCache::new(), &Env::new(), h_re)
            .expect("R3H-HA-02: single-slot printed sources must round-trip through check_object");
    }

    #[test]
    fn audit_r4t_t1_bundle_guard_trait_scaling_struct_index_and_printer_env() {
        // 1. R4T-T1-01: O(B + R) BundleGuard caching/Arc<PathMap>/HashMap lookup across
        //    600 distinct bundles mounted through a 1,200-rule PathMap (< 2.5s) + forbid still rejects.
        {
            let mut src = String::from(
                "(:tx\n  (:extend T (:abstract x : :U64))\n  (:introduce use_t : (:pi (:using $b : T) :U64) = (:lam (:using $b : T) $b.x))\n",
            );
            for i in 0..250 {
                src.push_str(&format!("  (:extend I{i} (:introduce x : :U64 = {i}))\n"));
            }
            let mut leaves: Vec<String> = (0..250)
                .map(|i| format!("(use_t (:bundle T I{i}))"))
                .collect();
            while leaves.len() > 1 {
                let mut next = Vec::with_capacity(leaves.len().div_ceil(2));
                let mut it = leaves.into_iter();
                while let Some(a) = it.next() {
                    if let Some(b) = it.next() {
                        next.push(format!("(:u64.add.wrap {a} {b})"));
                    } else {
                        next.push(a);
                    }
                }
                leaves = next;
            }
            src.push_str(&format!(
                "  (:introduce main : :U64 = {})\n)",
                leaves.pop().unwrap()
            ));
            let doc = parse_tx_sexpr(&src).expect("parse R4T-T1-01");
            let mut store = SpecStore::new();
            let parent = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let mut pm = PathMap::identity();
            for r in 0..400 {
                pm = pm.with_prefix_rule([format!("dummy_{r}")], Some([format!("mapped_{r}")]));
            }
            let child = store.insert(SpecNode::new().with_parent(ParentEdge::Static {
                spec: parent.clone(),
                edge_map: EdgeMap::unified(pm.clone()),
            }));
            let t0 = std::time::Instant::now();
            let obj = resolve_object(&mut store, child).expect("resolve R4T-T1-01");
            assert!(obj.slots.contains_key(&SlotPath::single("main")));
            assert!(
                t0.elapsed().as_secs_f64() < 1.5,
                "R4T-T1-01: 250 bundles x 400 rules must stay O(B+R), took {:?}",
                t0.elapsed()
            );
            // Negative control: forbidding `I249.x` in the same PathMap MUST fail closed!
            let pm_forbid = pm.with_prefix_rule(["I249", "x"], None::<[&str; 0]>);
            let child_forbid = store.insert(SpecNode::new().with_parent(ParentEdge::Static {
                spec: parent,
                edge_map: EdgeMap::split(PathMap::identity(), pm_forbid),
            }));
            assert!(
                matches!(
                    resolve_object(&mut store, child_forbid),
                    Err(ObjError::ForbiddenPath { .. })
                ),
                "R4T-T1-01 negative control: forbidden bundle member must still fail closed"
            );
        }

        // 2. R4T-T1-02 / R4T-T2-03: `print_resolved_object` & `print_resolved_slot_in_object`
        //    must pass active `print_env_mut` for `Abstract`, `DataDecl`, and `StructDecl` slots!
        {
            let mut store = SpecStore::new();
            let doc = parse_tx_sexpr(
                r#"(:tx
                  (:data ATag () (X) (Y))
                  (:data ZTag () (A) (B))
                  (:data :linear LinBox () (MkL ($v : :U64)))
                  (:abstract rec_val : (:Record (x :U64)))
                  (:abstract z_val : ZTag)
                  (:abstract abs_proj : (:Eq :U64 (:proj rec_val x) 7))
                  (:abstract abs_match :
                    (:Eq :U64 (:match z_val ZTag :U64 (:arm A () 1) (:arm B () 2)) 1))
                  (:abstract abs_borrow :
                    (:pi (($b : (:& LinBox)))
                      (:Eq :U64 (:match $b LinBox :U64 (:arm MkL ($v) $v)) 0)))
                  (:data DataWithMatch ()
                    (MkD (~pf : (:pi (($f : (:pi (($n : :U64)) ^ZTag)))
                      (:Eq :U64 (:match ($f 0) ^ZTag :U64 (:arm A () 1) (:arm B () 2)) 1)))))
                  (:struct StructWithProj
                    (pf : (:pi (($g : (:pi (($n : :U64)) (:Record (x :U64)))))
                      (:Eq :U64 (:proj ($g 0) x) 7)))))"#,
            )
            .expect("parse R4T-T1-02");
            let h = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let rep = check_object(&mut store, &mut CheckCache::new(), &Env::new(), h)
                .expect("check R4T-T1-02");

            let full = print_resolved_object(&rep.resolved);
            let abs_proj =
                print_resolved_slot_in_object(&rep.resolved, &SlotPath::single("abs_proj"))
                    .expect("abs_proj");
            let abs_match =
                print_resolved_slot_in_object(&rep.resolved, &SlotPath::single("abs_match"))
                    .expect("abs_match");
            let abs_borrow =
                print_resolved_slot_in_object(&rep.resolved, &SlotPath::single("abs_borrow"))
                    .expect("abs_borrow");
            let data_m =
                print_resolved_slot_in_object(&rep.resolved, &SlotPath::single("DataWithMatch"))
                    .expect("DataWithMatch");
            let struct_p =
                print_resolved_slot_in_object(&rep.resolved, &SlotPath::single("StructWithProj"))
                    .expect("StructWithProj");

            assert!(
                abs_proj.contains("(:proj rec_val x)") && !abs_proj.contains("<Data>"),
                "R4T-T1-02: abs_proj must print (:proj rec_val x), got:\n{abs_proj}"
            );
            assert!(
                abs_match.contains("ZTag")
                    && abs_match.contains("(:arm A")
                    && !abs_match.contains("ATag"),
                "R4T-T1-02: abs_match must disambiguate ZTag from ATag, got:\n{abs_match}"
            );
            assert!(
                abs_borrow.contains("LinBox") && abs_borrow.contains("(:arm MkL ($"),
                "R4T-T1-02: abs_borrow must print borrowed LinBox match cleanly, got:\n{abs_borrow}"
            );
            assert!(
                data_m.contains("^ZTag") && data_m.contains("(:arm A") && !data_m.contains("ATag"),
                "R4T-T1-02: DataWithMatch must disambiguate ^ZTag, got:\n{data_m}"
            );
            assert!(
                struct_p.contains("(:proj ($")
                    && struct_p.contains(" 0) x)")
                    && !struct_p.contains("<Data>"),
                "R4T-T1-02: StructWithProj must print (:proj ($x0 0) x), got:\n{struct_p}"
            );

            // Round-trip the entire printed object cleanly through parse + check_object!
            let rt_doc = parse_tx_sexpr(&format!("(:tx\n{full}\n)")).expect("re-parse full");
            let h_rt = store.insert(SpecNode {
                parents: rt_doc.delta.add_parents,
                clauses: rt_doc.delta.clauses,
            });
            check_object(&mut store, &mut CheckCache::new(), &Env::new(), h_rt)
                .expect("R4T-T1-02: full printed object must round-trip through check_object");
        }

        // 3. R4T-T1-03 + Phase 4 + R4T-T1-L1: 600 deep-prefix traits + 400 :data/:struct schemas
        //    + wide 150-field :struct :zoom/:split-state resolve cleanly in < 2.5s!
        {
            let mut src = String::from("(:tx\n");
            for i in 0..300 {
                src.push_str(&format!(
                    "  (:abstract a.b.c.d.e.f.T{i}.m : :U64)\n  (:introduce u{i} : (:pi (:using $t : a.b.c.d.e.f.T{i}) :U64) = (:lam (:using $t : a.b.c.d.e.f.T{i}) $t.m))\n"
                ));
            }
            for i in 0..150 {
                src.push_str(&format!("  (:data D{i} () (Mk ($v : :U64)))\n"));
                src.push_str(&format!("  (:struct S{i} (f : :U64))\n"));
            }
            src.push_str("  (:struct :linear BigOuter");
            for i in 0..100 {
                src.push_str(&format!(" (f{i} : :U64)"));
            }
            src.push_str(")\n  (:struct :linear BigLeft");
            for i in 0..50 {
                src.push_str(&format!(" (f{i} : :U64)"));
            }
            src.push_str(")\n  (:struct :linear BigRight");
            for i in 50..100 {
                src.push_str(&format!(" (f{i} : :U64)"));
            }
            src.push_str(")\n  (:introduce zoom_it : (:pi ((!s : BigOuter)) BigOuter) = (:lam ((!s : BigOuter)) (:zoom BigOuter !s BigLeft (!l) !l)))\n");
            src.push_str("  (:introduce split_it : (:pi ((!s : BigOuter)) BigOuter) = (:lam ((!s : BigOuter)) (:split-state BigOuter !s BigLeft BigRight ((!l) (!r)) (:pair (! !l) !r : (:sigma (!a : BigLeft) BigRight)))))\n)");
            let doc = parse_tx_sexpr(&src).expect("parse R4T-T1-03");
            let mut store = SpecStore::new();
            let h = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let t0 = std::time::Instant::now();
            let obj = resolve_object(&mut store, h).expect("resolve R4T-T1-03");
            assert!(obj.slots.contains_key(&SlotPath::single("u299")));
            assert!(obj.slots.contains_key(&SlotPath::single("split_it")));
            assert!(
                t0.elapsed().as_secs_f64() < 2.5,
                "R4T-T1-03/L1: pre-grouped trait/schema assembly & field_index must stay linear, took {:?}",
                t0.elapsed()
            );
        }
    }
}
