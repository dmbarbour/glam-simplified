//! Full-scale deep-stack, C3 rule-budget, and graph-DFS scaling stress tests for `glam-obj`
//! (re-tiered out of fast unit tests into cone-gated `--profile stress`; small-scale structural
//! samples remain in `crates/glam-obj/src/lib.rs`).

use std::collections::BTreeMap;

use glam_hash::SpecHash;
use glam_kernel::Env;
use glam_obj::{
    CheckCache, ClauseKind, EdgeMap, ObjError, ObjTerm, ParentEdge, PathMap, ReadDep, SlotBody,
    SlotClause, SlotPath, SpecDelta, SpecNode, SpecStore, c3, check_object, parse_tx_sexpr,
    resolve_object,
};

#[test]
fn stress_test_audit_obj_deep_stack_and_scaling() {
    let insert_tx = |store: &mut SpecStore, src: &str| -> SpecHash {
        let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\nsrc={src}"));
        store.insert(SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        })
    };

    // ------------------------------------------------------------------
    // R6-S2-05: 4,000-step `:let*` chain with `:_` implicit synthesis on
    // a 2 MiB thread stack must succeed without stack overflow!
    // ------------------------------------------------------------------
    {
        let h = std::thread::Builder::new()
            .name("r6-s2-05-let-4000".into())
            .stack_size(2 * 1024 * 1024)
            .spawn(|| {
                let mut store = SpecStore::new();
                let mut src = String::from("(:tx (:introduce big : :U64 = (:let* (");
                for i in 0..4000 {
                    if i == 0 {
                        src.push_str("($x0 : :U64 1)");
                    } else {
                        src.push_str(&format!(" ($x{i} : :U64 (:u64.add.wrap $x{} 1))", i - 1));
                    }
                }
                src.push_str(") (:let (~p : (:Eq :U64 $x0 $x0)) :_ $x3999))))");
                let tx = parse_tx_sexpr(&src).expect("parse 4000-step let*");
                let sh = store.insert(SpecNode {
                    parents: tx.delta.add_parents,
                    clauses: tx.delta.clauses,
                });
                check_object(&mut store, &mut CheckCache::new(), &Env::new(), sh)
                    .expect("R6-S2-05: 4000-step let* with implicit :_ must check on 2 MiB stack");
            })
            .expect("spawn");
        h.join().expect("R6-S2-05 thread must not overflow stack");
    }

    // ------------------------------------------------------------------
    // R9-S2-04: All 4 graph DFS passes (`collect_mapped_ancestors`,
    // `lower_non_nominal_dfs`, `insert_impl_dep_transitive`/`add_impl`,
    // `dfs_prefix`) MUST be iterative and survive 1,600-deep chains on 2 MiB stack!
    // ------------------------------------------------------------------
    {
        let handle = std::thread::Builder::new()
            .stack_size(2 * 1024 * 1024)
            .spawn(move || {
                // (a) 1,600-parent linear C3 chain through `resolve_object`
                let mut store = SpecStore::new();
                let mut cur = store.insert(SpecNode::new().with_clause(SlotClause::new(
                    SlotPath::single("base"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
                    },
                )));
                for i in 0..1_600 {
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

                // (b) 700-deep `ReadDep::Impl` chain through Phase 5.5 + `check_object`
                let mut store_i = SpecStore::new();
                let mut node = SpecNode::new().with_clause(SlotClause::new(
                    SlotPath::single("u0"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(7), vec![]),
                    },
                ));
                for i in 1..700 {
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
                                ObjTerm::slot("u699"),
                                ObjTerm::Infer,
                            ),
                            vec![ReadDep::Impl {
                                depth: 0,
                                path: SlotPath::single("u699"),
                            }],
                        ),
                    },
                ));
                let hi = store_i.insert(node);
                check_object(&mut store_i, &mut CheckCache::new(), &Env::new(), hi).expect(
                    "R9-S2-04b: 700-deep ReadDep::Impl chain must resolve & check on 2 MiB stack",
                );

                // (c) 1,600-deep non-nominal `:struct` chain (`lower_non_nominal_dfs`)
                let mut store_s = SpecStore::new();
                let mut snode = SpecNode::new();
                for i in 0..1_600 {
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
                let _ = resolve_object(&mut store_s, hs);

                // (d) 1,600-deep `LateBound` sub-parent chain (`dfs_prefix`) + 200-deep valid chain
                let mut store_p = SpecStore::new();
                let mut pnode = SpecNode::new().with_clause(SlotClause::new(
                    SlotPath::from_dotted("P0.x"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
                    },
                ));
                for i in 1..1_600 {
                    pnode = pnode.with_clause(SlotClause::new(
                        SlotPath::single(format!("P{i}")),
                        ClauseKind::Extend(SpecDelta {
                            add_parents: vec![ParentEdge::LateBound {
                                depth: 1,
                                target_slot: SlotPath::single(format!("P{}", i - 1)),
                                edge_map: EdgeMap::identity(),
                            }],
                            remove_parents: vec![],
                            replace_parents: None,
                            clauses: vec![],
                        }),
                    ));
                }
                let hp = store_p.insert(pnode);
                assert!(matches!(
                    resolve_object(&mut store_p, hp),
                    Err(ObjError::ResourceLimitExceeded(_))
                ));
                let mut pnode2 = SpecNode::new().with_clause(SlotClause::new(
                    SlotPath::from_dotted("Q0.x"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
                    },
                ));
                for i in 1..200 {
                    pnode2 = pnode2.with_clause(SlotClause::new(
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
                let hp2 = store_p.insert(pnode2);
                assert!(resolve_object(&mut store_p, hp2).is_ok());
            })
            .unwrap();
        handle
            .join()
            .expect("R9-S2-04: all 4 graph DFS passes must be iterative on 2 MiB stack");
    }

    // ------------------------------------------------------------------
    // R11-S2-04 & R12-S2-04: Multiplicative EdgeMap C3 & Phase-2 rule OOM bombs
    // ------------------------------------------------------------------
    {
        let mut store = SpecStore::new();
        let mut cur = insert_tx(&mut store, "(:tx (:introduce k0 : :U64 = 0))");
        for i in 1..=500 {
            let mut n = SpecNode::new().with_parent(ParentEdge::static_parent(cur));
            if i == 500 {
                n.clauses.extend(
                    parse_tx_sexpr("(:tx (:introduce ktop : :U64 = 1))")
                        .unwrap()
                        .delta
                        .clauses,
                );
            }
            cur = store.insert(n);
        }
        let mut pm = PathMap::identity();
        for r in 0..100 {
            pm = pm.with_prefix_rule([format!("r{r}")], Some([format!("q{r}")]));
        }
        let bridge = store.insert(SpecNode::new().with_parent(ParentEdge::Static {
            spec: cur,
            edge_map: EdgeMap::unified(pm),
        }));
        let mut root = SpecNode::new();
        for p in 0..600 {
            let mut pn = SpecNode::new().with_parent(ParentEdge::static_parent(bridge.clone()));
            pn.clauses.extend(
                parse_tx_sexpr(&format!("(:tx (:introduce p{p} : :U64 = {p}))"))
                    .unwrap()
                    .delta
                    .clauses,
            );
            let psh = store.insert(pn);
            root.parents.push(ParentEdge::static_parent(psh));
        }
        let root_sh = store.insert(root);
        assert!(
            matches!(
                c3::linearize(&store, root_sh),
                Err(ObjError::ResourceLimitExceeded(_))
            ),
            "R11-S2-04a: multiplicative fan-in C3 merge bomb must fail fast"
        );

        let mut store2 = SpecStore::new();
        let mut c2 = insert_tx(&mut store2, "(:tx (:introduce a0 : :U64 = 0))");
        for i in 1..=1_000 {
            let mut n = SpecNode::new().with_parent(ParentEdge::static_parent(c2));
            n.clauses.extend(
                parse_tx_sexpr(&format!("(:tx (:introduce a{i} : :U64 = {i}))"))
                    .unwrap()
                    .delta
                    .clauses,
            );
            c2 = store2.insert(n);
        }
        let mut pm500 = PathMap::identity();
        for r in 0..500 {
            pm500 = pm500.with_prefix_rule([format!("x{r}")], Some([format!("y{r}")]));
        }
        let r2 = store2.insert(SpecNode::new().with_parent(ParentEdge::Static {
            spec: c2,
            edge_map: EdgeMap::unified(pm500),
        }));
        assert!(
            matches!(
                resolve_object(&mut store2, r2),
                Err(ObjError::ResourceLimitExceeded(_))
            ),
            "R11-S2-04b: 1,000-node x 500-rule linear chain must fail fast"
        );

        let mut store3 = SpecStore::new();
        let mut cur3 = insert_tx(&mut store3, "(:tx (:introduce k : :U64 = 1))");
        for i in 0..400usize {
            cur3 = store3.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(cur3))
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
        for i in 0..1024usize {
            rules.insert(vec![format!("a{i}")], Some(vec![format!("b{i}")]));
        }
        let big_pm = PathMap::from_rules(rules).unwrap();
        let top = store3.insert(
            SpecNode::new().with_parent(ParentEdge::mapped(cur3, EdgeMap::unified(big_pm))),
        );
        let host = store3.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("A"),
            ClauseKind::Extend(SpecDelta {
                add_parents: vec![ParentEdge::static_parent(top)],
                ..SpecDelta::default()
            }),
        )));
        assert!(
            matches!(
                resolve_object(&mut store3, host),
                Err(ObjError::ResourceLimitExceeded(_))
            ),
            "R12-S2-04: Phase-2 collect_mapped_ancestors must enforce MAX_C3_TOTAL_RULES"
        );
    }
}
