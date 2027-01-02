//! Full-scale deep-stack, metering, and zero-copy Ctor/LazyVal scaling stress tests for `glam-eval`
//! (re-tiered out of fast unit tests into cone-gated `--profile stress`; small-scale structural
//! samples remain in `crates/glam-eval/src/lib.rs`).

use glam_eval::{EvalConfig, EvalError, ObjectEvaluator, Value, std_eval_env};
use glam_kernel::{IntKind, PrimOp, Term, Usage};
use glam_obj::{
    CheckCache, ClauseKind, ReadDep, SlotBody, SlotClause, SlotPath, SpecNode, SpecStore,
    check_object, parse_tx_sexpr,
};

#[test]
fn stress_test_audit_eval_deep_stack_and_metering_scaling() {
    let run_slot = |src: &str, slot: &str, cfg: EvalConfig| -> Result<Value, EvalError> {
        let mut store = SpecStore::new();
        let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
        let sh = store.insert(SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), sh)
            .unwrap_or_else(|e| panic!("check_object failed: {e}\n{src}"));
        let ev = ObjectEvaluator::new(rep.resolved, cfg);
        ev.eval_slot(&SlotPath::from_dotted(slot))
    };

    // ------------------------------------------------------------------
    // R6-S3-01: 1,000-var x 5,000-elem LazyVal capture metering bomb
    // ------------------------------------------------------------------
    {
        let mut src = String::from("(:tx (:introduce bomb : (:Array 5000 (:Lazy :U64)) = (:let* (");
        for i in 0..1000 {
            src.push_str(&format!(" ($x{i} : :U64 {i})"));
        }
        src.push_str(") (:array-tabulate (:Lazy :U64) 5000 (:lam ($i : :U64) (:lazy (:u64.add.wrap $i $x0)))))))");
        let res = run_slot(
            &src,
            "bomb",
            EvalConfig {
                max_steps: 200_000,
                threads: 1,
                par_threshold: usize::MAX,
            },
        );
        assert!(
            matches!(res, Err(EvalError::StepBudgetExhausted(_))),
            "R6-S3-01: LazyVal env capture + closure env clone in array_tabulate must hit StepBudgetExhausted, got {res:?}"
        );
    }

    // ------------------------------------------------------------------
    // R6-S3-02: 4,000-step `:let*` chain + `@prior` + `LazyVal` on 2 MiB stack
    // ------------------------------------------------------------------
    {
        let handle = std::thread::Builder::new()
            .name("r6-s3-02-let-4000".into())
            .stack_size(2 * 1024 * 1024)
            .spawn(move || {
                let mut src =
                    String::from("(:tx (:introduce base : :U64 = 1) (:override base = (:let* (");
                for i in 0..4000 {
                    if i == 0 {
                        src.push_str("($x0 : :U64 _base)");
                    } else {
                        src.push_str(&format!(" ($x{i} : :U64 (:u64.add.wrap $x{} 1))", i - 1));
                    }
                }
                src.push_str(") (:force (:lazy $x3999)))))");
                let mut store = SpecStore::new();
                let tx = parse_tx_sexpr(&src).expect("parse 4000-let");
                let sh = store.insert(SpecNode {
                    parents: tx.delta.add_parents,
                    clauses: tx.delta.clauses,
                });
                let obj = glam_obj::resolve_object(&mut store, sh).expect("resolve 4000-let");
                let ev = ObjectEvaluator::new(
                    obj,
                    EvalConfig {
                        max_steps: 2_000_000,
                        threads: 1,
                        par_threshold: usize::MAX,
                    },
                );
                let v = ev
                    .eval_slot(&SlotPath::single("base"))
                    .expect("R6-S3-02 eval 4000-let");
                assert_eq!(v, Value::Int(IntKind::U64, 4000));
            })
            .expect("spawn");
        handle.join().expect(
            "R6-S3-02: 4000-step Let chain with @prior & LazyVal must not overflow 2 MiB stack",
        );
    }

    // ------------------------------------------------------------------
    // R7-S3-03: 3,000-step scalar & Array `Usage::One` Let chain scaling
    // ------------------------------------------------------------------
    {
        let mut store = SpecStore::new();
        let mut term = Term::Var(0);
        for _ in 0..3_000 {
            term = Term::let_in(
                Usage::One,
                Term::u64_ty(),
                Term::prim(
                    PrimOp::IntAddWrap(IntKind::U64),
                    vec![Term::Var(0), Term::u64_val(1)],
                ),
                term,
            );
        }
        term = Term::let_in(Usage::One, Term::u64_ty(), Term::u64_val(0), term);
        let arr_ty = Term::array_ty(Term::u64_val(1), Term::u64_ty());
        let mut arr_term = Term::app(
            Term::app(
                Term::app(
                    Term::app(
                        Term::builtin(glam_kernel::BuiltinId::ArrayGet),
                        Term::u64_ty(),
                    ),
                    Term::u64_val(1),
                ),
                Term::Var(0),
            ),
            Term::u64_val(0),
        );
        for _ in 0..3_000 {
            arr_term = Term::let_in(Usage::One, arr_ty.clone(), Term::Var(0), arr_term);
        }
        let init_arr = Term::app(
            Term::app(
                Term::app(
                    Term::builtin(glam_kernel::BuiltinId::ArrayTabulate),
                    Term::u64_ty(),
                ),
                Term::u64_val(1),
            ),
            Term::lam(Usage::Many, Term::u64_ty(), Term::u64_val(42)),
        );
        arr_term = Term::let_in(Usage::One, arr_ty, init_arr, arr_term);
        let h = store.insert(
            SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::single("lin_chain"),
                    ClauseKind::Introduce {
                        contract: glam_obj::ObjTerm::u64_ty(),
                        body: SlotBody::term(glam_obj::kernel_term_to_obj(&term), vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("arr_lin_chain"),
                    ClauseKind::Introduce {
                        contract: glam_obj::ObjTerm::u64_ty(),
                        body: SlotBody::term(glam_obj::kernel_term_to_obj(&arr_term), vec![]),
                    },
                )),
        );
        let obj = glam_obj::resolve_object(&mut store, h).expect("resolve lin_chain");
        let ev = ObjectEvaluator::new(
            obj,
            EvalConfig {
                max_steps: 500_000,
                threads: 1,
                par_threshold: usize::MAX,
            },
        );
        let t0 = std::time::Instant::now();
        let v = ev
            .eval_slot(&SlotPath::single("lin_chain"))
            .expect("R7-S3-03a eval");
        assert_eq!(v, Value::Int(IntKind::U64, 3_000));
        let v_arr = ev
            .eval_slot(&SlotPath::single("arr_lin_chain"))
            .expect("R7-S3-03b eval");
        assert_eq!(v_arr, Value::Int(IntKind::U64, 42));
        assert!(
            t0.elapsed().as_millis() < 1500,
            "R7-S3-03: 3,000-step linear Let chains must stay O(N) & metered, took {:?}",
            t0.elapsed()
        );
    }

    // ------------------------------------------------------------------
    // R8-S3-03: 2,000x 512 KiB Ctor borrow + 5 MiB subst bailout + 200x 32-arg LazyVal
    // ------------------------------------------------------------------
    {
        let mut store = SpecStore::new();
        let big_ty = Term::array_ty(
            Term::prim(
                PrimOp::IntMulWrap(IntKind::U64),
                vec![
                    Term::u64_val(0),
                    Term::prim(PrimOp::BytesLen, vec![Term::BytesVal(vec![0u8; 524_288])]),
                ],
            ),
            Term::u64_ty(),
        );
        let empty_arr = Term::app(
            Term::app(
                Term::app(
                    Term::builtin(glam_kernel::BuiltinId::ArrayTabulate),
                    Term::u64_ty(),
                ),
                Term::u64_val(0),
            ),
            Term::lam(Usage::Many, Term::u64_ty(), Term::Var(0)),
        );
        let mk_big = Term::Ctor {
            data_name: "Big".into(),
            ctor_idx: 0,
            type_args: vec![],
            fields: vec![empty_arr.clone()],
        };
        let big_data = Term::DataTy {
            name: "Big".into(),
            args: vec![],
        };
        let loop_term = Term::app(
            Term::app(
                Term::app(
                    Term::app(
                        Term::builtin(glam_kernel::BuiltinId::ForRange),
                        big_data.clone(),
                    ),
                    Term::u64_val(2_000),
                ),
                mk_big.clone(),
            ),
            Term::lam(
                Usage::Many,
                Term::u64_ty(),
                Term::lam(Usage::Many, big_data.clone(), mk_big),
            ),
        );
        let h = store.insert(
            SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::single("Big"),
                    ClauseKind::Introduce {
                        contract: glam_obj::ObjTerm::type_u(0),
                        body: SlotBody::data_schema(vec![], vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::from_dotted("Big.MkBig"),
                    ClauseKind::Introduce {
                        contract: glam_obj::ObjTerm::type_u(0),
                        body: SlotBody::ctor_field(
                            vec![(Usage::Many, glam_obj::kernel_term_to_obj(&big_ty))],
                            vec![],
                        ),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("run_big"),
                    ClauseKind::Introduce {
                        contract: glam_obj::kernel_term_to_obj(&big_data),
                        body: SlotBody::term(
                            glam_obj::kernel_term_to_obj(&loop_term),
                            vec![ReadDep::interface(SlotPath::single("Big"))],
                        ),
                    },
                )),
        );
        let obj = glam_obj::resolve_object(&mut store, h).unwrap();
        let t0 = std::time::Instant::now();
        ObjectEvaluator::new(
            obj,
            EvalConfig {
                max_steps: 200_000,
                threads: 1,
                par_threshold: usize::MAX,
            },
        )
        .eval_slot(&SlotPath::single("run_big"))
        .expect("R8-S3-03a: 2000x 0-param Ctor must not clone 512KiB fty");
        assert!(
            t0.elapsed().as_millis() < 1_000,
            "R8-S3-03a: 2000x Ctor should borrow fty with 0 copies (took {:?})",
            t0.elapsed()
        );

        let mut store2 = SpecStore::new();
        let huge_body = Term::BytesVal(vec![0u8; 5 * 1024 * 1024]);
        let redex_ty = Term::app(
            Term::lam(Usage::Many, Term::UnitTy, huge_body),
            Term::UnitVal,
        );
        let let_loop = Term::app(
            Term::app(
                Term::app(
                    Term::app(
                        Term::builtin(glam_kernel::BuiltinId::ForRange),
                        Term::u64_ty(),
                    ),
                    Term::u64_val(500),
                ),
                Term::u64_val(0),
            ),
            Term::lam(
                Usage::Many,
                Term::u64_ty(),
                Term::lam(
                    Usage::Many,
                    Term::u64_ty(),
                    Term::let_in(Usage::Many, redex_ty, Term::UnitVal, Term::Var(1)),
                ),
            ),
        );
        let h2 = store2.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("subst_bail"),
            ClauseKind::Introduce {
                contract: glam_obj::ObjTerm::u64_ty(),
                body: SlotBody::term(glam_obj::kernel_term_to_obj(&let_loop), vec![]),
            },
        )));
        let obj2 = glam_obj::resolve_object(&mut store2, h2).unwrap();
        let t2 = std::time::Instant::now();
        let res2 = ObjectEvaluator::new(
            obj2,
            EvalConfig {
                max_steps: 20_000,
                threads: 1,
                par_threshold: usize::MAX,
            },
        )
        .eval_slot(&SlotPath::single("subst_bail"));
        // Under `ErasedIr`, the 5 MiB `redex_ty` annotation on `Let` is erased completely at
        // compile time — zero runtime type substitution or scanning occurs!
        assert_eq!(
            res2.expect("R8-S3-03b: ErasedIr strips 5 MiB Let type annotation at compile time"),
            Value::Int(IntKind::U64, 0)
        );
        assert!(
            t2.elapsed().as_millis() < 500,
            "R8-S3-03b: 500x loop with 5 MiB erased Let type must run in <500ms, took {:?}",
            t2.elapsed()
        );

        let mut store3 = SpecStore::new();
        let mut f_contract = big_ty;
        let mut f_body = empty_arr;
        for _ in 0..32 {
            f_contract = Term::pi(Usage::Many, Term::u64_ty(), f_contract);
            f_body = Term::lam(Usage::Many, Term::u64_ty(), f_body);
        }
        let mut call_f = Term::slot("f32");
        for _ in 0..32 {
            call_f = Term::app(call_f, Term::u64_val(0));
        }
        let lz_loop = Term::app(
            Term::app(
                Term::app(
                    Term::app(
                        Term::builtin(glam_kernel::BuiltinId::ForRange),
                        Term::u64_ty(),
                    ),
                    Term::u64_val(200),
                ),
                Term::u64_val(0),
            ),
            Term::lam(
                Usage::Many,
                Term::u64_ty(),
                Term::lam(
                    Usage::Many,
                    Term::u64_ty(),
                    Term::let_in(
                        Usage::Many,
                        Term::UnitTy,
                        Term::lazy_val(call_f),
                        Term::Var(1),
                    ),
                ),
            ),
        );
        let h3 = store3.insert(
            SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::single("f32"),
                    ClauseKind::Introduce {
                        contract: glam_obj::kernel_term_to_obj(&f_contract),
                        body: SlotBody::term(glam_obj::kernel_term_to_obj(&f_body), vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("run_f32"),
                    ClauseKind::Introduce {
                        contract: glam_obj::ObjTerm::u64_ty(),
                        body: SlotBody::term(
                            glam_obj::kernel_term_to_obj(&lz_loop),
                            vec![ReadDep::interface(SlotPath::single("f32"))],
                        ),
                    },
                )),
        );
        let obj3 = glam_obj::resolve_object(&mut store3, h3).unwrap();
        let t3 = std::time::Instant::now();
        ObjectEvaluator::new(
            obj3,
            EvalConfig {
                max_steps: 200_000,
                threads: 1,
                par_threshold: usize::MAX,
            },
        )
        .eval_slot(&SlotPath::single("run_f32"))
        .expect("R8-S3-03c: 200x LazyVal calling 32-arg fn must not clone 512KiB return type");
        assert!(
            t3.elapsed().as_millis() < 1_000,
            "R8-S3-03c: 200x LazyVal should stay O(1) without cloning contract (took {:?})",
            t3.elapsed()
        );
    }
}
