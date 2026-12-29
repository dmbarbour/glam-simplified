//! `glam-obj` — Unified open-object specifications, deterministic structured paths,
//! `PathMap` (`mount`/`remap`), late-bound `inherit self.*`, C3 linearization,
//! 6-form conflict lattice with cooperative `base` layer chaining and `SpecDelta`
//! parent edits, and `InterfaceHash`/`ImplHash` incremental QTT verification caching.

pub mod c3;
pub mod cache;
pub mod path;
pub mod resolve;
pub mod sexpr;
pub mod spec;

use std::fmt;

use glam_hash::SpecHash;
use glam_kernel::{KernelError, Term};

pub use c3::{MappedSpec, linearize};
pub use cache::{CheckCache, CheckReport, blast_radius, check_object, eval_cone, eval_cone_hash};
pub use path::{EdgeMap, ForbiddenPath, PathMap, SlotPath};
pub use resolve::{ResolvedObject, ResolvedSlot, SlotLayer, resolve_object};
pub use sexpr::{
    MutantExpect, MutantSpec, Sexpr, SexprError, TxDocument, parse_delta_sexpr, parse_mutant_sexpr,
    parse_sexprs, parse_term_sexpr, parse_tx_sexpr, print_resolved_object, print_resolved_slot,
    print_term,
};
pub use spec::{
    ClauseKind, ParentEdge, ReadDep, SlotBody, SlotClause, SpecDelta, SpecNode, SpecStore, base_ref,
};

/// Object linearization, conflict, and elaboration errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObjError {
    UnknownSpec(SpecHash),
    InheritanceCycle(SpecHash),
    InconsistentMro(SpecHash),
    UnresolvedLateBoundParent(SlotPath),
    LateBoundParentCycle(SlotPath),
    SlotDependencyCycle(SlotPath),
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
    BaseUndefined(SlotPath),
    OverrideContractMismatch {
        path: SlotPath,
        expected: Box<Term>,
        found: Box<Term>,
    },
    ExtendNonObject(SlotPath),
    DiamondOverrideConflict {
        path: SlotPath,
        first: SpecHash,
        second: SpecHash,
    },
    MissingDependency {
        from: SlotPath,
        missing: SlotPath,
    },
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

        let fn_ty = Term::arrow(Usage::Many, Term::u64_ty(), Term::u64_ty());
        let mut base = SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("fn_report"),
            ClauseKind::Introduce {
                contract: fn_ty,
                body: SlotBody::term(Term::lam(Usage::Many, Term::u64_ty(), Term::Var(0)), vec![]),
            },
        ));
        for i in 0..1000u64 {
            base = base.with_clause(SlotClause::new(
                SlotPath::single(format!("caller_{i}")),
                ClauseKind::Introduce {
                    contract: Term::u64_ty(),
                    body: SlotBody::term(
                        Term::app(Term::Global("fn_report".into()), Term::u64_val(i)),
                        vec![ReadDep::Interface(SlotPath::single("fn_report"))],
                    ),
                },
            ));
        }
        let base_h = store.insert(base);

        let r1 = check_object(&mut store, &mut cache, &env, base_h).expect("base checks");
        assert_eq!(r1.checked_slots, 1001);
        assert_eq!(r1.cached_slots, 0);

        let mod_fast = SpecNode::new()
            .with_parent(ParentEdge::static_parent(base_h))
            .with_clause(SlotClause::new(
                SlotPath::single("fn_report"),
                ClauseKind::Override {
                    contract: None,
                    body: SlotBody::term(
                        Term::lam(Usage::Many, Term::u64_ty(), Term::u64_val(42)),
                        vec![],
                    ),
                    uses_base: false,
                },
            ));
        let fast_h = store.insert(mod_fast);

        let r2 = check_object(&mut store, &mut cache, &env, fast_h).expect("mod_fast checks");
        assert_eq!(r2.checked_slots, 1);
        assert_eq!(r2.cached_slots, 1000);
    }

    #[test]
    fn cooperative_base_diamond_chains_values_and_caches_per_layer() {
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let mut env = Env::new();
        let u64_fn = Term::arrow(Usage::Many, Term::u64_ty(), Term::u64_ty());
        env.insert_opaque("wrap_cycles", u64_fn.clone());
        env.insert_opaque("wrap_taint", u64_fn.clone());

        let step = SlotPath::single("exec_add");

        // Layer 0 (RV64Base): `exec_add = \x -> x`
        let rv64_base = store.insert(SpecNode::new().with_clause(SlotClause::new(
            step.clone(),
            ClauseKind::Introduce {
                contract: u64_fn.clone(),
                body: SlotBody::term(Term::lam(Usage::Many, Term::u64_ty(), Term::Var(0)), vec![]),
            },
        )));

        // Layer 1 (ModCycles): `exec_add = \x -> wrap_cycles (@base.exec_add x)`
        let mod_cycles = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(rv64_base))
                .with_clause(SlotClause::new(
                    step.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(
                            Term::lam(
                                Usage::Many,
                                Term::u64_ty(),
                                Term::app(
                                    Term::Global("wrap_cycles".into()),
                                    Term::app(base_ref(&step), Term::Var(0)),
                                ),
                            ),
                            vec![ReadDep::BaseInterface(step.clone())],
                        ),
                        uses_base: true,
                    },
                )),
        );

        // Layer 2 (ModCryptoTaint): `exec_add = \x -> wrap_taint (@base.exec_add x)`
        let mod_taint = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(rv64_base))
                .with_clause(SlotClause::new(
                    step.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(
                            Term::lam(
                                Usage::Many,
                                Term::u64_ty(),
                                Term::app(
                                    Term::Global("wrap_taint".into()),
                                    Term::app(base_ref(&step), Term::Var(0)),
                                ),
                            ),
                            vec![ReadDep::BaseInterface(step.clone())],
                        ),
                        uses_base: true,
                    },
                )),
        );

        // Diamond `[ModCryptoTaint, ModCycles]` -> C3 order `[D, ModCryptoTaint, ModCycles, RV64Base]`.
        let diamond = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(mod_taint))
                .with_parent(ParentEdge::static_parent(mod_cycles)),
        );

        let report = check_object(&mut store, &mut cache, &env, diamond)
            .expect("cooperative base diamond checks cleanly");
        assert_eq!(report.checked_slots, 3);
        assert_eq!(report.cached_slots, 0);

        // Verify the elaborated telescope typechecks AND reduces in exact C3 order:
        // `exec_add 7` == `wrap_taint (wrap_cycles 7)`!
        let elab = report.resolved.slots[&step]
            .elaborate_term(&step)
            .expect("term");
        check(&env, &elab, &u64_fn).expect("elaborated Let-telescope typechecks in glam-kernel");

        // Reduce `elab 7` with transparent `wrap_cycles` / `wrap_taint` markers to prove exact order!
        let applied = Term::app(elab, Term::u64_val(7));
        let reduced = whnf(&env, &applied, 256).expect("whnf");
        // Since `wrap_taint` is opaque, WHNF gives `wrap_taint (let b0 = \x->x in let b1 = ... in b1 7)`;
        // verify the outer head is `wrap_taint` and inner argument reduces to `wrap_cycles 7`!
        let Term::App {
            fun: outer_f,
            arg: outer_arg,
        } = reduced
        else {
            panic!("expected wrap_taint application, got {reduced:?}");
        };
        assert_eq!(*outer_f, Term::Global("wrap_taint".into()));
        let inner_reduced = whnf(&env, &outer_arg, 256).expect("inner whnf");
        let Term::App {
            fun: inner_f,
            arg: inner_arg,
        } = inner_reduced
        else {
            panic!("expected wrap_cycles application, got {inner_reduced:?}");
        };
        assert_eq!(*inner_f, Term::Global("wrap_cycles".into()));
        assert_eq!(
            whnf(&env, &inner_arg, 256).expect("leaf whnf"),
            Term::u64_val(7)
        );

        // Per-layer caching check: changing ONLY layer 2 (`ModCryptoTaint` v2) reuses layers 0 and 1!
        let mod_taint_v2 = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(rv64_base))
                .with_clause(SlotClause::new(
                    step.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(
                            Term::lam(
                                Usage::Many,
                                Term::u64_ty(),
                                Term::app(
                                    Term::Global("wrap_taint".into()),
                                    Term::app(
                                        Term::Global("wrap_taint".into()),
                                        Term::app(base_ref(&step), Term::Var(0)),
                                    ),
                                ),
                            ),
                            vec![ReadDep::BaseInterface(step.clone())],
                        ),
                        uses_base: true,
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

        // Mounted cooperative base chain (`mount cpu0 = diamond`) rewrites `@base.exec_add` -> `@base.cpu0.exec_add`!
        let mounted =
            store.insert(SpecNode::new().with_parent(ParentEdge::mount(diamond, ["cpu0"])));
        let rm =
            check_object(&mut store, &mut cache, &env, mounted).expect("mounted base chain checks");
        let mounted_step = SlotPath::new(["cpu0", "exec_add"]);
        let mounted_elab = rm.resolved.slots[&mounted_step]
            .elaborate_term(&mounted_step)
            .expect("mounted term");
        check(&env, &mounted_elab, &u64_fn).expect("mounted telescope checks in kernel");
    }

    #[test]
    fn scenario_b_diamond_late_bound_op_proto_and_spec_delta_parent_edit() {
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let env = Env::new();

        let comm_mixin = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("is_commutative"),
            ClauseKind::Introduce {
                contract: Term::BoolTy,
                body: SlotBody::term(Term::BoolVal(true), vec![]),
            },
        )));

        let op_proto = SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("encode"),
            ClauseKind::Abstract {
                contract: Term::u64_ty(),
            },
        ));
        let op_add = SpecNode::new()
            .with_parent(ParentEdge::late_bound(SlotPath::single("OpProto")))
            .with_clause(SlotClause::new(
                SlotPath::single("encode"),
                ClauseKind::Override {
                    contract: None,
                    body: SlotBody::term(Term::u64_val(0x33), vec![]),
                    uses_base: false,
                },
            ));
        let rv64_base = store.insert(
            SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::single("OpProto"),
                    ClauseKind::Introduce {
                        contract: Term::Type(0),
                        body: SlotBody::NestedSpec(op_proto),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("Op_ADD"),
                    ClauseKind::Introduce {
                        contract: Term::Type(0),
                        body: SlotBody::NestedSpec(op_add),
                    },
                )),
        );

        let mod_cycles = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(rv64_base))
                .with_clause(SlotClause::new(
                    SlotPath::single("OpProto"),
                    ClauseKind::Extend(SpecDelta {
                        clauses: vec![SlotClause::new(
                            SlotPath::single("cycle_cost"),
                            ClauseKind::Abstract {
                                contract: Term::u64_ty(),
                            },
                        )],
                        ..Default::default()
                    }),
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("Op_ADD"),
                    ClauseKind::Extend(SpecDelta {
                        clauses: vec![SlotClause::new(
                            SlotPath::single("cycle_cost"),
                            ClauseKind::Override {
                                contract: None,
                                body: SlotBody::term(Term::u64_val(1), vec![]),
                                uses_base: false,
                            },
                        )],
                        ..Default::default()
                    }),
                )),
        );

        let op_czero = SpecNode::new()
            .with_parent(ParentEdge::late_bound(SlotPath::single("OpProto")))
            .with_clause(SlotClause::new(
                SlotPath::single("encode"),
                ClauseKind::Override {
                    contract: None,
                    body: SlotBody::term(Term::u64_val(0x0E00_5033), vec![]),
                    uses_base: false,
                },
            ));
        let mod_taint = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(rv64_base))
                .with_clause(SlotClause::new(
                    SlotPath::single("Op_CZERO_EQZ"),
                    ClauseKind::Introduce {
                        contract: Term::Type(0),
                        body: SlotBody::NestedSpec(op_czero),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("Op_ADD"),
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
            .expect("diamond resolves cleanly");
        assert!(
            report
                .resolved
                .unfulfilled_abstracts
                .contains(&SlotPath::new(["Op_CZERO_EQZ", "cycle_cost"]))
        );
        let ResolvedSlot::NestedObject {
            object: add_obj, ..
        } = &report.resolved.slots[&SlotPath::single("Op_ADD")]
        else {
            panic!("expected nested object Op_ADD");
        };
        assert!(add_obj.slots.contains_key(&SlotPath::single("cycle_cost")));
        assert!(
            add_obj
                .slots
                .contains_key(&SlotPath::single("is_commutative"))
        );
        assert!(add_obj.unfulfilled_abstracts.is_empty());
    }

    #[test]
    fn conflict_lattice_rules_ambiguity_diamond_default_base_and_contract_replace() {
        let mut store = SpecStore::new();
        let x = SlotPath::single("x");

        // 1. Dual unrelated `introduce` -> AmbiguousIntroduction; `remap` fixes without editing parents.
        let a = store.insert(SpecNode::new().with_clause(SlotClause::new(
            x.clone(),
            ClauseKind::Introduce {
                contract: Term::u64_ty(),
                body: SlotBody::term(Term::u64_val(1), vec![]),
            },
        )));
        let b = store.insert(SpecNode::new().with_clause(SlotClause::new(
            x.clone(),
            ClauseKind::Introduce {
                contract: Term::u64_ty(),
                body: SlotBody::term(Term::u64_val(2), vec![]),
            },
        )));
        let ab = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(a))
                .with_parent(ParentEdge::static_parent(b)),
        );
        assert!(matches!(
            resolve_object(&mut store, ab),
            Err(ObjError::AmbiguousIntroduction { .. })
        ));

        let ab_remapped = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(a))
                .with_parent(ParentEdge::remap(b, [(x.clone(), SlotPath::single("b_x"))])),
        );
        let res = resolve_object(&mut store, ab_remapped).expect("remap resolves collision");
        assert!(res.slots.contains_key(&x));
        assert!(res.slots.contains_key(&SlotPath::single("b_x")));

        // 2. Competing non-`base` diamond overrides -> DiamondOverrideConflict; `replace` resolves.
        let ov1 = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(a))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(Term::u64_val(10), vec![]),
                        uses_base: false,
                    },
                )),
        );
        let ov2 = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(a))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(Term::u64_val(20), vec![]),
                        uses_base: false,
                    },
                )),
        );
        let diamond_conflict = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(ov1))
                .with_parent(ParentEdge::static_parent(ov2)),
        );
        assert!(matches!(
            resolve_object(&mut store, diamond_conflict),
            Err(ObjError::DiamondOverrideConflict { .. })
        ));

        let diamond_resolved = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(ov1))
                .with_parent(ParentEdge::static_parent(ov2))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Replace {
                        contract: Term::u64_ty(),
                        body: SlotBody::term(Term::u64_val(30), vec![]),
                    },
                )),
        );
        let r = resolve_object(&mut store, diamond_resolved).expect("replace resolves diamond");
        assert_eq!(r.slots[&x].top_term(), Some(&Term::u64_val(30)));

        // 3. `default` yields to `override` regardless of inheritance order `[def, ov]` vs `[ov, def]`.
        let abs_base = store.insert(SpecNode::new().with_clause(SlotClause::new(
            x.clone(),
            ClauseKind::Abstract {
                contract: Term::u64_ty(),
            },
        )));
        let br_def = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(abs_base))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Default {
                        contract: None,
                        body: SlotBody::term(Term::u64_val(100), vec![]),
                    },
                )),
        );
        let br_ov = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(abs_base))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(Term::u64_val(200), vec![]),
                        uses_base: false,
                    },
                )),
        );
        let order1 = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(br_def))
                .with_parent(ParentEdge::static_parent(br_ov)),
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

        // 4. `uses_base: true` on purely `abstract` slot -> BaseUndefined.
        let bad_base = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(abs_base))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(base_ref(&x), vec![]),
                        uses_base: true,
                    },
                )),
        );
        assert!(matches!(
            resolve_object(&mut store, bad_base),
            Err(ObjError::BaseUndefined(_))
        ));

        // 5. `override` changing contract -> OverrideContractMismatch; `replace` succeeds & flags `contract_replaced`.
        let bad_contract_ov = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(a))
                .with_clause(SlotClause::new(
                    x.clone(),
                    ClauseKind::Override {
                        contract: Some(Term::BoolTy),
                        body: SlotBody::term(Term::BoolVal(true), vec![]),
                        uses_base: false,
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
                        contract: Term::BoolTy,
                        body: SlotBody::term(Term::BoolVal(true), vec![]),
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
    fn mount_isolates_multiple_instances_and_top_level_bind_propagates_shared_lib() {
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let env = Env::new();

        let std_v1 = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("memcpy"),
            ClauseKind::Introduce {
                contract: Term::u64_ty(),
                body: SlotBody::term(Term::u64_val(1), vec![]),
            },
        )));
        let std_v2 = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("memcpy"),
            ClauseKind::Introduce {
                contract: Term::u64_ty(),
                body: SlotBody::term(Term::u64_val(2), vec![]),
            },
        )));

        let app = store.insert(
            SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::new(["std", "memcpy"]),
                    ClauseKind::Abstract {
                        contract: Term::u64_ty(),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("entry"),
                    ClauseKind::Introduce {
                        contract: Term::u64_ty(),
                        body: SlotBody::term(
                            Term::Global("std.memcpy".into()),
                            vec![ReadDep::Interface(SlotPath::new(["std", "memcpy"]))],
                        ),
                    },
                )),
        );

        let app_edge =
            EdgeMap::unified(PathMap::mount(["app"]).with_prefix_rule(["std"], Some(["std"])));
        let sys_v1 = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::mount(std_v1, ["std"]))
                .with_parent(ParentEdge::mapped(app, app_edge.clone())),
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
        // 1. Directory move moves BOTH `foo` AND `foo.doc.summary`;
        //    leaf-exact move moves ONLY `foo` leaving `foo.doc.summary` intact!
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

        // 2. Canonical algebraic identities for C3 diamond deduplication:
        assert_eq!(
            PathMap::mount(["a"]).compose(&PathMap::mount(["b"])),
            PathMap::mount(["a", "b"])
        );
        assert_eq!(
            PathMap::strip_prefix(["a"]).compose(&PathMap::mount(["a"])),
            PathMap::identity()
        );

        // 3. Exhaustive composition soundness check: `(outer ∘ inner)(p) == outer(inner(p))`
        //    across mounts, selective lifts, leaf-exact overrides, strips, and `None` forbids!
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

        // 4. Well-formedness check rejects stripping `""` from a leaf rule.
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
        env.insert_opaque("combine_u64", pair_u64);

        // Parent A: `foo = 10`, `bar = foo` (reads `foo` via self)
        let a = store.insert(
            SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::single("foo"),
                    ClauseKind::Introduce {
                        contract: Term::u64_ty(),
                        body: SlotBody::term(Term::u64_val(10), vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("bar"),
                    ClauseKind::Introduce {
                        contract: Term::u64_ty(),
                        body: SlotBody::term(
                            Term::Global("foo".into()),
                            vec![ReadDep::Impl(SlotPath::single("foo"))],
                        ),
                    },
                )),
        );

        // Parent B: `foo = 20`, `baz = foo` (reads `foo` via self)
        let b = store.insert(
            SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::single("foo"),
                    ClauseKind::Introduce {
                        contract: Term::u64_ty(),
                        body: SlotBody::term(Term::u64_val(20), vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("baz"),
                    ClauseKind::Introduce {
                        contract: Term::u64_ty(),
                        body: SlotBody::term(
                            Term::Global("foo".into()),
                            vec![ReadDep::Impl(SlotPath::single("foo"))],
                        ),
                    },
                )),
        );

        // Host mounts A -> `a.*` & B -> `b.*` for definitions, while redirecting BOTH A and B's
        // internal references to `foo` -> host `foo` (combining `a.foo` and `b.foo` with ZERO cycle!).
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
                        contract: Term::u64_ty(),
                        body: SlotBody::term(
                            Term::app(
                                Term::app(
                                    Term::Global("combine_u64".into()),
                                    Term::Global("a.foo".into()),
                                ),
                                Term::Global("b.foo".into()),
                            ),
                            vec![
                                ReadDep::Impl(SlotPath::new(["a", "foo"])),
                                ReadDep::Impl(SlotPath::new(["b", "foo"])),
                            ],
                        ),
                    },
                )),
        );

        let rep = check_object(&mut store, &mut cache, &env, combined)
            .expect("split EdgeMap non-cyclic wrapping checks cleanly");
        assert_eq!(
            rep.resolved.slots[&SlotPath::new(["a", "bar"])].top_term(),
            Some(&Term::Global("foo".into()))
        );
        assert_eq!(
            rep.resolved.slots[&SlotPath::new(["b", "baz"])].top_term(),
            Some(&Term::Global("foo".into()))
        );

        // Asymmetric Read-Only Firewall: plugin allowed to READ `abi.align` (`refs`),
        // FORBIDDEN from DEFINING/OVERRIDING `abi.*` (`defs: ["abi"] -> None`)!
        let host_abi = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::new(["abi", "align"]),
            ClauseKind::Introduce {
                contract: Term::u64_ty(),
                body: SlotBody::term(Term::u64_val(16), vec![]),
            },
        )));
        let good_plugin = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("read_align"),
            ClauseKind::Introduce {
                contract: Term::u64_ty(),
                body: SlotBody::term(
                    Term::Global("abi.align".into()),
                    vec![ReadDep::Interface(SlotPath::new(["abi", "align"]))],
                ),
            },
        )));
        let bad_writer_plugin = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::new(["abi", "align"]),
            ClauseKind::Override {
                contract: None,
                body: SlotBody::term(Term::u64_val(999), vec![]),
                uses_base: false,
            },
        )));
        let bad_reader_plugin = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("steal"),
            ClauseKind::Introduce {
                contract: Term::u64_ty(),
                body: SlotBody::term(
                    Term::Global("secret.key".into()),
                    vec![ReadDep::Interface(SlotPath::new(["secret", "key"]))],
                ),
            },
        )));

        let ro_defs = PathMap::mount(["plugin"]).forbid_prefix(["abi"]);
        let ro_refs = PathMap::mount(["plugin"])
            .with_prefix_rule(["abi"], Some(["abi"]))
            .forbid_prefix(["secret"]);

        // Good plugin reads `abi.align` -> PASSES!
        let ok_sys = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(host_abi))
                .with_parent(ParentEdge::split_mapped(
                    good_plugin,
                    ro_defs.clone(),
                    ro_refs.clone(),
                )),
        );
        check_object(&mut store, &mut cache, &env, ok_sys)
            .expect("read-only plugin reading abi.align passes");

        // Bad plugin attempting to define/override `abi.align` -> ForbiddenPath ("define")!
        let bad_write_sys = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(host_abi))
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

        // Bad plugin attempting to read `secret.key` -> ForbiddenPath ("reference")!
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
}
