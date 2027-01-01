//! Full-scale deep-stack, fuel-exhaustion, and OOM-guard regression stress tests for `glam-kernel`
//! (re-tiered out of fast unit tests into cone-gated `--profile stress`; small-scale structural
//! samples remain in `crates/glam-kernel/src/lib.rs`).

use glam_kernel::{
    CtorDecl, Env, GlobalKey, KernelError, ResourceMode, Sort, Term, Usage, infer_closed,
};

fn reg_rec(env: &mut Env, name: &str, sorts: &[Sort]) {
    if env.get_inductive(name).is_some() {
        return;
    }
    let k = sorts.len();
    let params: Vec<(Usage, Term)> = sorts
        .iter()
        .map(|&s| (Usage::Zero, Term::Sort(s)))
        .collect();
    let fields: Vec<(Usage, Term)> = sorts
        .iter()
        .map(|&s| {
            let u = if s.mode().is_substructural() {
                Usage::One
            } else {
                Usage::Many
            };
            (u, Term::Var(k - 1))
        })
        .collect();
    let mode = sorts
        .iter()
        .fold(ResourceMode::UNRESTRICTED, |acc, &s| acc.join(s.mode()));
    env.register_inductive_with_mode(
        name,
        params,
        vec![CtorDecl {
            name: "Mk".into(),
            fields,
            ret_indices: vec![],
        }],
        mode,
    )
    .unwrap();
}

fn rec_ty(name: &str, args: Vec<Term>) -> Term {
    Term::DataTy {
        name: name.into(),
        args,
    }
}

fn rec_val(name: &str, type_args: Vec<Term>, fields: Vec<Term>) -> Term {
    Term::Ctor {
        data_name: name.into(),
        ctor_idx: 0,
        type_args,
        fields,
    }
}

#[test]
fn stress_test_audit_kernel_deep_stack_and_fuel_scaling() {
    // ------------------------------------------------------------------
    // R5-S1-02: 2,000-outer-Let closed O(N) unwind + open 32k-node fuel cap
    // ------------------------------------------------------------------
    {
        let mut closed_t = Term::refl(Term::type_u(0), Term::Var(0));
        for _ in 0..13 {
            closed_t = Term::let_in(
                Usage::Zero,
                Term::type_u(0),
                Term::sigma(Usage::Many, Term::Var(0), Term::Var(1)),
                closed_t,
            );
        }
        closed_t = Term::let_in(Usage::Zero, Term::type_u(0), Term::UnitTy, closed_t);
        for _ in 0..2_000 {
            closed_t = Term::let_in(Usage::Many, Term::UnitTy, Term::UnitVal, closed_t);
        }
        assert!(
            infer_closed(&Env::new(), &closed_t).is_ok(),
            "R5-S1-02a: closed body_ty under 2,000 outer Lets must finish fast in O(N)"
        );

        let mut open_t = Term::refl(Term::type_u(0), Term::Var(0));
        for _ in 0..13 {
            open_t = Term::let_in(
                Usage::Zero,
                Term::type_u(0),
                Term::sigma(Usage::Many, Term::Var(0), Term::Var(1)),
                open_t,
            );
        }
        open_t = Term::let_in(Usage::Zero, Term::type_u(0), Term::Var(2000), open_t);
        for _ in 0..2_000 {
            open_t = Term::let_in(Usage::Many, Term::UnitTy, Term::UnitVal, open_t);
        }
        let wrapped = Term::lam(Usage::Zero, Term::type_u(0), open_t);
        let res = infer_closed(&Env::new(), &wrapped);
        assert!(
            matches!(res, Err(KernelError::ReductionFuelExhausted)),
            "R5-S1-02b: open 2000 x 32k-node Let unwind must charge INFER_STEPS and exhaust budget, got {res:?}"
        );
    }

    // ------------------------------------------------------------------
    // R6-S1-03, R6-S1-04, R6-S1-05: Type-cloning OOM, Wide 200x170 fuel,
    // and 3,000-deep Let inside Eq on 2 MiB stack
    // ------------------------------------------------------------------
    {
        let mut env_r6 = Env::new();
        reg_rec(&mut env_r6, "PairP", &[Sort::Prop, Sort::Prop]);
        reg_rec(&mut env_r6, "PairT", &[Sort::TYPE0, Sort::TYPE0]);
        reg_rec(&mut env_r6, "Rec40", &[Sort::TYPE0; 40]);
        let big = Term::StrVal("a".repeat(100_000));
        let eq_ty = Term::eq(Term::StrTy, big, Term::StrVal(String::new()));
        let mut cur_ty = rec_ty("PairP", vec![eq_ty.clone(), eq_ty.clone()]);
        let mut tys = vec![cur_ty.clone()];
        for _ in 0..8 {
            cur_ty = rec_ty("PairT", vec![cur_ty.clone(), cur_ty]);
            tys.push(cur_ty.clone());
        }
        let mut body = rec_val("Rec40", vec![tys[8].clone(); 40], vec![Term::Var(1); 40]);
        for k in (0..8).rev() {
            body = Term::borrow(
                rec_val(
                    "PairT",
                    vec![tys[k].clone(), tys[k].clone()],
                    vec![Term::Var(1), Term::Var(1)],
                ),
                Term::UnitVal,
                body,
            );
        }
        body = Term::borrow(
            rec_val(
                "PairP",
                vec![eq_ty.clone(), eq_ty.clone()],
                vec![Term::Var(0), Term::Var(0)],
            ),
            Term::UnitVal,
            body,
        );
        let term = Term::lam(Usage::Many, eq_ty, body);
        let res = infer_closed(&env_r6, &term);
        assert!(
            matches!(res, Err(KernelError::ReductionFuelExhausted)),
            "R6-S1-03: exponential type-cloning via Borrow+Ctor must fail closed under MAX_SUBST_NODES, got {res:?}"
        );

        let mut env = Env::new();
        let p_cnt = 200usize;
        let f_cnt = 170usize;
        let params: Vec<(Usage, Term)> =
            (0..p_cnt).map(|_| (Usage::Zero, Term::type_u(0))).collect();
        let field_ty = Term::Var(p_cnt - 1);
        let fields: Vec<(Usage, Term)> = (0..f_cnt)
            .map(|_| (Usage::Zero, field_ty.clone()))
            .collect();
        env.register_inductive(
            "Wide",
            params,
            vec![CtorDecl {
                name: "MkWide".into(),
                fields,
                ret_indices: vec![],
            }],
        )
        .unwrap();
        let ctor_term = Term::Ctor {
            data_name: "Wide".into(),
            ctor_idx: 0,
            type_args: vec![Term::UnitTy; p_cnt],
            fields: vec![Term::UnitVal; f_cnt],
        };
        let t0 = std::time::Instant::now();
        let res = infer_closed(&env, &ctor_term);
        assert!(
            matches!(res, Err(KernelError::ReductionFuelExhausted)),
            "R6-S1-04: 200x170 subst_params_bounded must exhaust DEFAULT_FUEL, got {res:?}"
        );
        assert!(
            t0.elapsed().as_millis() < 2_000,
            "R6-S1-04: fuel exhaustion should trigger quickly, took {:?}",
            t0.elapsed()
        );

        let h = std::thread::Builder::new()
            .stack_size(2 * 1024 * 1024)
            .spawn(|| {
                let mut e = Term::UnitVal;
                for _ in 0..3_000 {
                    e = Term::let_in(Usage::Many, Term::UnitTy, Term::UnitVal, e);
                }
                let t = Term::lam(
                    Usage::Many,
                    Term::eq(Term::UnitTy, e, Term::UnitVal),
                    Term::Var(0),
                );
                let _ = infer_closed(&Env::new(), &t);
            })
            .unwrap();
        h.join()
            .expect("R6-S1-05: 3,000-deep Term::Let inside Eq must not stack-overflow 2 MiB stack");
    }

    // ------------------------------------------------------------------
    // R9-S1-04 & R9-S1-05: 4 MiB x 2,000 Force/def_eq churn + 7,000-deep
    // Let chain error formatting on 2 MiB stack
    // ------------------------------------------------------------------
    {
        let mut env = Env::new();
        let payload = vec![0u8; 4_194_304];
        env.insert_transparent(
            GlobalKey::slot("big"),
            Term::BytesTy,
            Term::BytesVal(payload.clone()),
        );
        env.insert_transparent(
            GlobalKey::slot("big_lazy"),
            Term::lazy_ty(Term::BytesTy),
            Term::lazy_val(Term::BytesVal(payload)),
        );
        let mut chain = Term::UnitVal;
        for _ in 0..2_000 {
            let force_call = Term::force(Term::slot("big_lazy"));
            let eq_ty = Term::eq(Term::BytesTy, force_call, Term::slot("big"));
            let pf = Term::refl(Term::BytesTy, Term::slot("big"));
            chain = Term::let_in(Usage::Zero, eq_ty, pf, chain);
        }
        let t0 = std::time::Instant::now();
        let res = infer_closed(&env, &chain);
        assert!(
            matches!(res, Err(KernelError::ReductionFuelExhausted)),
            "R9-S1-04: repeated 4 MiB Force/def_eq must exhaust fuel/steps, got {res:?}"
        );
        assert!(
            t0.elapsed().as_millis() < 1_000,
            "R9-S1-04: Force/def_eq churn must abort rapidly, took {:?}",
            t0.elapsed()
        );

        let h = std::thread::Builder::new()
            .stack_size(2 * 1024 * 1024)
            .spawn(|| {
                let mut t = Term::StrTy;
                for _ in 0..7_000 {
                    t = Term::let_in(Usage::Many, Term::UnitTy, Term::UnitVal, t);
                }
                let err = infer_closed(&Env::new(), &Term::flat_proof(t)).unwrap_err();
                let s = format!("{err}");
                assert!(!s.is_empty());
            })
            .unwrap();
        h.join().expect(
            "R9-S1-05: formatting KernelError on 7,000-deep Let chain must not overflow 2 MiB stack",
        );
    }
}
