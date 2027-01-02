//! `glam-kernel` — Tiny, zero-unsafe Quantitative Type Theory (`0`/`1`/`ω`) checker.
//!
//! Designed as a small, zero-unsafe, auditable Trusted Computing Base (bounded by `guardrails.toml`) with:
//! - Strict proof irrelevance (`Prop`) and canonical de Bruijn hashing,
//! - Second-class runtime function enforcement (no escaping runtime closures in data),
//! - `IsFlat` fixed-stride layout witnesses for JIT/GPGPU eligibility,
//! - `O(1)` constant-folding fixed-width `IntKind`/`PrimOp` arithmetic (for zero-cost `Range`/`Units`),
//! - Strictly positive inductive `data` ADTs and structurally terminating `Rec`.

pub mod check;
pub mod prim;
pub mod term;
pub mod usage;

pub use check::{
    CtorDecl, DEFAULT_WHNF_FUEL, Decl, Env, InductiveDecl, InductiveSpec, KernelError,
    KernelSortTable, LocalEntry, MAX_SUBST_NODES, MAX_WHNF_CONCAT_BYTES, NODE_FLAG_ARG_LINEAR,
    NODE_FLAG_ARG_ZERO, NODE_FLAG_BORROW_OBS_LIN, NODE_FLAG_BORROW_TGT_LIN, NODE_FLAG_BORROWED,
    NODE_FLAG_LP_FST_ZERO, NODE_FLAG_LP_SND_PROP, NODE_FLAG_MATCH_PROP, NodeSortInfo, check,
    check_with_sorts, def_eq_with_locals, infer_closed, infer_with_ctx, infer_with_locals,
    infer_with_sorts, is_copyable_type, is_copyable_type_with_ctx, is_copyable_type_with_locals,
    is_flat_type, type_resource_mode, whnf,
};
pub use prim::{
    ArithOp, IntKind, PrimOp, PrimOpTag, WrapArithOp, eval_add_carry, eval_arith_checked,
    eval_mul_wide, eval_sub_borrow,
};
pub use term::{BuiltinId, GlobalKey, MatchArm, Term};
pub use usage::{ResourceMode, Sort, Usage};

#[cfg(test)]
mod tests {
    use super::*;

    /// Test helper: register a single-constructor non-recursive polymorphic structure `name`
    /// with field sorts `sorts` (mirroring `glam-obj`'s canonical record desugaring).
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

    fn rec_proj(scrutinee: Term, field_count: usize, idx: usize, ret_ty: Term) -> Term {
        Term::Match {
            motive_arity: 0,
            scrutinee: Box::new(scrutinee),
            ret_ty: Box::new(ret_ty),
            arms: vec![MatchArm {
                ctor_idx: 0,
                field_count,
                body: Term::Var(field_count - 1 - idx),
            }],
        }
    }

    fn assembly_env() -> Env {
        let mut env = Env::new();
        env.insert_opaque(
            GlobalKey::slot("Cursor"),
            Term::val_sort(0, ResourceMode::LINEAR),
        );
        env.insert_opaque(
            GlobalKey::slot("Obligation"),
            Term::arrow(Usage::Zero, Term::prop(), Term::type_u(0)),
        );
        env.insert_opaque(
            GlobalKey::slot("LabelDef"),
            Term::arrow(Usage::Zero, Term::prop(), Term::type_u(0)),
        );
        env.insert_opaque(
            GlobalKey::slot("split"),
            Term::arrow(
                Usage::One,
                Term::slot("Cursor"),
                Term::sigma(Usage::One, Term::slot("Cursor"), Term::slot("Cursor")),
            ),
        );
        env.insert_opaque(
            GlobalKey::slot("write_u64"),
            Term::arrow(
                Usage::One,
                Term::slot("Cursor"),
                Term::arrow(Usage::Many, Term::u64_ty(), Term::slot("Cursor")),
            ),
        );
        env.insert_opaque(
            GlobalKey::slot("concat"),
            Term::arrow(
                Usage::One,
                Term::slot("Cursor"),
                Term::arrow(Usage::One, Term::slot("Cursor"), Term::slot("Cursor")),
            ),
        );
        env.insert_opaque(
            GlobalKey::slot("drop_cursor"),
            Term::arrow(Usage::One, Term::slot("Cursor"), Term::UnitTy),
        );
        env.insert_opaque(
            GlobalKey::slot("discharge"),
            Term::pi(
                Usage::Zero,
                Term::prop(),
                Term::pi(
                    Usage::One,
                    Term::app(Term::slot("Obligation"), Term::Var(0)),
                    Term::pi(Usage::Zero, Term::Var(1), Term::UnitTy),
                ),
            ),
        );
        env.insert_opaque(GlobalKey::slot("P"), Term::prop());
        env.insert_opaque(GlobalKey::slot("p1"), Term::slot("P"));
        env.insert_opaque(GlobalKey::slot("p2"), Term::slot("P"));
        env.insert_opaque(
            GlobalKey::slot("F"),
            Term::arrow(Usage::Zero, Term::slot("P"), Term::type_u(0)),
        );
        env.insert_opaque(
            GlobalKey::slot("mk_f"),
            Term::app(Term::slot("F"), Term::slot("p1")),
        );
        env
    }

    #[test]
    fn qtt_semiring_laws() {
        let all = [Usage::Zero, Usage::One, Usage::Many];
        for &a in &all {
            assert_eq!(Usage::Zero + a, a);
            assert_eq!(a + Usage::Zero, a);
            assert_eq!(Usage::One * a, a);
            assert_eq!(a * Usage::One, a);
            assert_eq!(Usage::Zero * a, Usage::Zero);
            assert_eq!(a * Usage::Zero, Usage::Zero);
            for &b in &all {
                assert_eq!(a + b, b + a);
                assert_eq!(a * b, b * a);
                for &c in &all {
                    assert_eq!((a + b) + c, a + (b + c));
                    assert_eq!((a * b) * c, a * (b * c));
                    assert_eq!(a * (b + c), (a * b) + (a * c));
                }
            }
        }
    }

    #[test]
    fn linear_cursor_split_write_concat_passes() {
        let env = assembly_env();
        let term = Term::lam(
            Usage::One,
            Term::slot("Cursor"),
            Term::let_pair(
                Term::app(Term::slot("split"), Term::Var(0)),
                Term::app(
                    Term::app(
                        Term::slot("concat"),
                        Term::app(
                            Term::app(Term::slot("write_u64"), Term::Var(1)),
                            Term::u64_val(1),
                        ),
                    ),
                    Term::app(
                        Term::app(Term::slot("write_u64"), Term::Var(0)),
                        Term::u64_val(2),
                    ),
                ),
            ),
        );
        let ty = Term::arrow(Usage::One, Term::slot("Cursor"), Term::slot("Cursor"));
        check(&env, &term, &ty).expect("valid linear cursor split/concat");
    }

    #[test]
    fn dropping_linear_obligation_is_rejected() {
        let env = assembly_env();
        let bad = Term::lam(
            Usage::One,
            Term::app(Term::slot("Obligation"), Term::slot("P")),
            Term::UnitVal,
        );
        let ty = Term::arrow(
            Usage::One,
            Term::app(Term::slot("Obligation"), Term::slot("P")),
            Term::UnitTy,
        );
        assert!(matches!(
            check(&env, &bad, &ty),
            Err(KernelError::MultiplicityViolation {
                declared: Usage::One,
                consumed: Usage::Zero,
                ..
            })
        ));
    }

    #[test]
    fn duplicating_linear_cursor_is_rejected() {
        let env = assembly_env();
        let bad = Term::lam(
            Usage::One,
            Term::slot("Cursor"),
            Term::app(Term::app(Term::slot("concat"), Term::Var(0)), Term::Var(0)),
        );
        let ty = Term::arrow(Usage::One, Term::slot("Cursor"), Term::slot("Cursor"));
        assert!(matches!(
            check(&env, &bad, &ty),
            Err(KernelError::MultiplicityViolation {
                declared: Usage::One,
                consumed: Usage::Many,
                ..
            })
        ));
    }

    #[test]
    fn runtime_use_of_erased_zero_binding_is_rejected() {
        let env = assembly_env();
        let bad = Term::lam(Usage::Zero, Term::u64_ty(), Term::Var(0));
        let ty = Term::arrow(Usage::Zero, Term::u64_ty(), Term::u64_ty());
        assert!(matches!(
            check(&env, &bad, &ty),
            Err(KernelError::MultiplicityViolation {
                declared: Usage::Zero,
                consumed: Usage::One,
                ..
            })
        ));
    }

    #[test]
    fn discharging_linear_obligation_with_erased_proof_passes() {
        let env = assembly_env();
        let good = Term::lam(
            Usage::Zero,
            Term::slot("P"),
            Term::lam(
                Usage::One,
                Term::app(Term::slot("Obligation"), Term::slot("P")),
                Term::app(
                    Term::app(
                        Term::app(Term::slot("discharge"), Term::slot("P")),
                        Term::Var(0),
                    ),
                    Term::Var(1),
                ),
            ),
        );
        let ty = Term::arrow(
            Usage::Zero,
            Term::slot("P"),
            Term::arrow(
                Usage::One,
                Term::app(Term::slot("Obligation"), Term::slot("P")),
                Term::UnitTy,
            ),
        );
        check(&env, &good, &ty).expect("valid obligation discharge");
    }

    #[test]
    fn branch_linear_mismatch_is_rejected() {
        let env = assembly_env();
        let bad = Term::lam(
            Usage::Many,
            Term::BoolTy,
            Term::lam(
                Usage::One,
                Term::slot("Cursor"),
                Term::If {
                    cond: Box::new(Term::Var(1)),
                    then_br: Box::new(Term::app(Term::slot("drop_cursor"), Term::Var(0))),
                    else_br: Box::new(Term::UnitVal),
                },
            ),
        );
        let ty = Term::arrow(
            Usage::Many,
            Term::BoolTy,
            Term::arrow(Usage::One, Term::slot("Cursor"), Term::UnitTy),
        );
        assert!(matches!(
            check(&env, &bad, &ty),
            Err(KernelError::BranchMultiplicityMismatch { .. })
        ));
    }

    #[test]
    fn strict_proof_irrelevance_identifies_distinct_proofs_of_same_prop() {
        let env = assembly_env();
        let expected = Term::app(Term::slot("F"), Term::slot("p2"));
        check(&env, &Term::slot("mk_f"), &expected).expect("Prop irrelevance");
    }

    #[test]
    fn opaque_global_does_not_unfold_while_transparent_does() {
        let mut env = Env::new();
        env.insert_opaque(GlobalKey::slot("opaque_n"), Term::u64_ty());
        env.insert_transparent(GlobalKey::slot("trans_n"), Term::u64_ty(), Term::u64_val(7));

        let eq_trans = Term::eq(Term::u64_ty(), Term::slot("trans_n"), Term::u64_val(7));
        check(
            &env,
            &Term::refl(Term::u64_ty(), Term::u64_val(7)),
            &eq_trans,
        )
        .expect("transparent global unfolds");

        let eq_opaque = Term::eq(Term::u64_ty(), Term::slot("opaque_n"), Term::u64_val(7));
        assert!(
            check(
                &env,
                &Term::refl(Term::u64_ty(), Term::u64_val(7)),
                &eq_opaque
            )
            .is_err()
        );
    }

    fn range_ty(kind: IntKind, lo: u64, hi: u64) -> Term {
        let in_lo = Term::prim(
            PrimOp::IntLe(kind),
            vec![Term::IntVal(kind, lo), Term::Var(0)],
        );
        let in_hi = Term::prim(
            PrimOp::IntLe(kind),
            vec![Term::Var(0), Term::IntVal(kind, hi)],
        );
        let cond = Term::prim(PrimOp::BoolAnd, vec![in_lo, in_hi]);
        Term::sigma(
            Usage::Many,
            Term::IntTy(kind),
            Term::eq(Term::BoolTy, cond, Term::BoolVal(true)),
        )
    }

    #[test]
    fn ranged_int_refinement_is_flat_and_discharges_const_bounds_in_o1() {
        let env = Env::new();
        // RV64I register index `Reg5 = U8[0..31]`
        let reg5_ty = range_ty(IntKind::U8, 0, 31);
        // `Reg5` is guaranteed fixed-stride unboxed (`IsFlat`) because its proof component is `Prop`!
        check(
            &env,
            &Term::flat_proof(reg5_ty.clone()),
            &Term::is_flat(reg5_ty.clone()),
        )
        .expect("Range refinement is IsFlat!");

        // Valid register `x10` discharges via `Refl` in O(1) via PrimOp constant-folding!
        let r10 = Term::pair(
            Usage::Many,
            Term::u8_val(10),
            Term::refl(Term::BoolTy, Term::BoolVal(true)),
            reg5_ty.clone(),
        );
        check(&env, &r10, &reg5_ty).expect("reg 10 in 0..31 passes");

        // Invalid register `x35` fails typecheck!
        let r35 = Term::pair(
            Usage::Many,
            Term::u8_val(35),
            Term::refl(Term::BoolTy, Term::BoolVal(true)),
            reg5_ty.clone(),
        );
        assert!(check(&env, &r35, &reg5_ty).is_err());

        // Flat RV64I I-type single-ctor struct `{ rd: Reg5, rs1: Reg5, imm: I32 }` is also `IsFlat`!
        let mut env = env;
        reg_rec(
            &mut env,
            "ITypeRec",
            &[Sort::TYPE0, Sort::TYPE0, Sort::TYPE0],
        );
        let itype_rec = rec_ty(
            "ITypeRec",
            vec![reg5_ty.clone(), reg5_ty, Term::IntTy(IntKind::I32)],
        );
        check(
            &env,
            &Term::flat_proof(itype_rec.clone()),
            &Term::is_flat(itype_rec.clone()),
        )
        .expect("flat record is IsFlat");
        // Whereas `Str` / `Bytes` / `Lazy U64` are NOT `IsFlat`!
        assert!(
            check(
                &env,
                &Term::flat_proof(Term::StrTy),
                &Term::is_flat(Term::StrTy)
            )
            .is_err()
        );
        assert!(
            check(
                &env,
                &Term::flat_proof(Term::lazy_ty(Term::u64_ty())),
                &Term::is_flat(Term::lazy_ty(Term::u64_ty()))
            )
            .is_err()
        );
    }

    #[test]
    fn second_class_runtime_functions_forbid_escaping_closures_in_data_and_lazy() {
        let mut env = Env::new();
        let fn_ty = Term::arrow(Usage::Many, Term::u64_ty(), Term::u64_ty());

        // `Lazy (U64 -> U64)` MUST be rejected (lazy thunks represent latent data, NOT functions!).
        assert!(matches!(
            check(&env, &Term::lazy_ty(fn_ty.clone()), &Term::type_u(0)),
            Err(KernelError::FirstClassFunctionForbidden(_, _))
        ));
        // `Array 4 (U64 -> U64)` MUST be rejected!
        assert!(matches!(
            check(
                &env,
                &Term::array_ty(Term::u64_val(4), fn_ty.clone()),
                &Term::type_u(0)
            ),
            Err(KernelError::FirstClassFunctionForbidden(_, _))
        ));
        // Polymorphic structure instantiated with `U64 -> U64` (`Comp(0) </: Val(0, UNR)`) MUST be rejected!
        reg_rec(&mut env, "Box1", &[Sort::TYPE0]);
        assert!(check(&env, &rec_ty("Box1", vec![fn_ty.clone()]), &Term::type_u(0)).is_err());
        // Inductive storing a runtime closure MUST be rejected!
        assert!(matches!(
            env.register_inductive(
                "BadBox",
                vec![],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![(Usage::Many, fn_ty)],
                    ret_indices: vec![]
                }],
            ),
            Err(KernelError::FirstClassFunctionForbidden(_, _))
        ));
        // Meanwhile `Lazy U64` and `Array 4 U64` PASS!
        check(&env, &Term::lazy_ty(Term::u64_ty()), &Term::type_u(0)).expect("Lazy U64 ok");
        check(
            &env,
            &Term::array_ty(Term::u64_val(4), Term::u64_ty()),
            &Term::type_u(0),
        )
        .expect("Array 4 U64 ok");
    }

    #[test]
    fn inductive_list_structural_recursion_passes_and_non_structural_fails() {
        let mut env = Env::new();
        let list_u64 = Term::DataTy {
            name: "U64List".into(),
            args: vec![],
        };
        env.register_inductive(
            "U64List",
            vec![],
            vec![
                CtorDecl {
                    name: "Nil".into(),
                    fields: vec![],
                    ret_indices: vec![],
                },
                CtorDecl {
                    name: "Cons".into(),
                    fields: vec![
                        (Usage::Many, Term::u64_ty()),
                        (Usage::Many, list_u64.clone()),
                    ],
                    ret_indices: vec![],
                },
            ],
        )
        .expect("register U64List");

        // Recursive `U64List` is NOT `IsFlat` (arena-allocated symbolic ADT).
        assert!(!is_flat_type(&env, &list_u64));

        // Valid structurally terminating `sum : U64List -> U64`:
        // `rec sum(xs) = match xs { Nil => 0, Cons(h, t) => h + sum(t) }`
        // Inside `Rec.body`: Var(0) = xs, Var(1) = sum.
        // Inside `Cons` arm (2 fields: h=Var(1), t=Var(0)): sum = Var(3).
        let sum_rec = Term::Rec {
            index_params: vec![],
            mult: Usage::Many,
            arg_ty: Box::new(list_u64.clone()),
            ret_ty: Box::new(Term::u64_ty()),
            body: Box::new(Term::Match {
                motive_arity: 0,
                scrutinee: Box::new(Term::Var(0)),
                ret_ty: Box::new(Term::u64_ty()),
                arms: vec![
                    MatchArm {
                        ctor_idx: 0,
                        field_count: 0,
                        body: Term::u64_val(0),
                    },
                    MatchArm {
                        ctor_idx: 1,
                        field_count: 2,
                        body: Term::prim(
                            PrimOp::IntAddWrap(IntKind::U64),
                            vec![Term::Var(1), Term::app(Term::Var(3), Term::Var(0))],
                        ),
                    },
                ],
            }),
        };
        let sum_ty = Term::arrow(Usage::Many, list_u64.clone(), Term::u64_ty());
        check(&env, &sum_rec, &sum_ty).expect("structural sum checks cleanly");

        // Evaluate `sum [10, 20, 12]` in `whnf` -> `42`!
        let nil = Term::Ctor {
            data_name: "U64List".into(),
            ctor_idx: 0,
            type_args: vec![],
            fields: vec![],
        };
        let cons = |h: u64, t: Term| Term::Ctor {
            data_name: "U64List".into(),
            ctor_idx: 1,
            type_args: vec![],
            fields: vec![Term::u64_val(h), t],
        };
        let xs = cons(10, cons(20, cons(12, nil)));
        assert_eq!(
            whnf(&env, &Term::app(sum_rec, xs), 256).expect("whnf sum"),
            Term::u64_val(42)
        );

        // Non-structural infinite recursion `rec loop(xs) = loop(xs)` MUST be rejected!
        let bad_rec = Term::Rec {
            index_params: vec![],
            mult: Usage::Many,
            arg_ty: Box::new(list_u64.clone()),
            ret_ty: Box::new(Term::u64_ty()),
            body: Box::new(Term::app(Term::Var(1), Term::Var(0))),
        };
        assert!(matches!(
            check(&env, &bad_rec, &sum_ty),
            Err(KernelError::NonStructuralRecursion)
        ));
    }

    #[test]
    fn def_eq_is_purely_structural_and_concrete_const_folds_only() {
        let env = Env::new();
        let i32_ty = Term::IntTy(IntKind::I32);
        let add_i32 = |x: Term, y: Term| Term::prim(PrimOp::IntAddWrap(IntKind::I32), vec![x, y]);
        let sub_i32 = |x: Term, y: Term| Term::prim(PrimOp::IntSubWrap(IntKind::I32), vec![x, y]);

        // Workstream A1: Abelian normalization is NOT in `def_eq` (propositional synthesis in `glam-obj`
        // discharges symbolic identities via explicit `:eq-subst` / `:eq-subst-prop` proofs instead).
        let locals = vec![(Usage::Zero, i32_ty.clone()), (Usage::Zero, i32_ty.clone())];
        assert!(
            !def_eq_with_locals(
                &env,
                &locals,
                &add_i32(Term::Var(1), Term::Var(0)),
                &add_i32(Term::Var(0), Term::Var(1))
            )
            .unwrap()
        );
        assert!(
            !def_eq_with_locals(
                &env,
                &locals,
                &sub_i32(Term::Var(0), Term::Var(0)),
                &Term::IntVal(IntKind::I32, 0)
            )
            .unwrap()
        );

        // Concrete modular constant folding in `whnf_primop` still holds in `def_eq`: `255u8 + 1u8 == 0u8`!
        let wrap_const = Term::prim(
            PrimOp::IntAddWrap(IntKind::U8),
            vec![Term::u8_val(255), Term::u8_val(1)],
        );
        assert!(def_eq_with_locals(&env, &[], &wrap_const, &Term::u8_val(0)).unwrap());

        // Cross-width mismatch remains rejected: `0i32 != 0u64`.
        assert!(
            !def_eq_with_locals(&env, &[], &Term::IntVal(IntKind::I32, 0), &Term::u64_val(0))
                .unwrap()
        );

        // BuiltinId tag roundtrip for all runtime + proof builtins (and invalid tags rejected).
        for tag in 0..=120u16 {
            if let Some(b) = BuiltinId::from_tag(tag) {
                assert_eq!(b.tag(), tag);
            }
        }
    }

    #[test]
    fn total_arithmetic_overflow_tiers_and_erased_exact_proofs() {
        let env = Env::new();
        let refl_true = Term::refl(Term::BoolTy, Term::BoolVal(true));

        // 1. Proof-guarded exact arithmetic: accepts valid proof, folds in O(1), rejects overflow & div-by-0!
        let ok_add = Term::prim(
            PrimOp::IntExact(IntKind::U64, ArithOp::Add),
            vec![Term::u64_val(10), Term::u64_val(20), refl_true.clone()],
        );
        check(&env, &ok_add, &Term::u64_ty()).expect("10 + 20 exact checks");
        assert_eq!(whnf(&env, &ok_add, 64).unwrap(), Term::u64_val(30));

        let ovf_add = Term::prim(
            PrimOp::IntExact(IntKind::U64, ArithOp::Add),
            vec![Term::u64_val(u64::MAX), Term::u64_val(1), refl_true.clone()],
        );
        assert!(matches!(
            check(&env, &ovf_add, &Term::u64_ty()),
            Err(KernelError::TypeMismatch { .. })
        ));

        let div_zero = Term::prim(
            PrimOp::IntExact(IntKind::U64, ArithOp::Div),
            vec![Term::u64_val(10), Term::u64_val(0), refl_true.clone()],
        );
        assert!(matches!(
            check(&env, &div_zero, &Term::u64_ty()),
            Err(KernelError::TypeMismatch { .. })
        ));

        // Signed MIN / -1 and MIN % -1 are BOTH rejected by `IntExact` and flagged `false` by `IntOpt`!
        let i8_min = Term::IntVal(IntKind::I8, (-128i8 as u8) as u64);
        let i8_neg1 = Term::IntVal(IntKind::I8, (-1i8 as u8) as u64);
        for aop in [ArithOp::Div, ArithOp::Rem] {
            let bad = Term::prim(
                PrimOp::IntExact(IntKind::I8, aop),
                vec![i8_min.clone(), i8_neg1.clone(), refl_true.clone()],
            );
            assert!(check(&env, &bad, &Term::IntTy(IntKind::I8)).is_err());

            let opt = Term::prim(
                PrimOp::IntOpt(IntKind::I8, aop),
                vec![i8_min.clone(), i8_neg1.clone()],
            );
            let opt_ty = Term::sigma(Usage::Many, Term::BoolTy, Term::IntTy(IntKind::I8));
            check(&env, &opt, &opt_ty).expect("opt div/rem is total");
            assert_eq!(
                whnf(&env, &opt, 64).unwrap(),
                Term::pair(
                    Usage::Many,
                    Term::BoolVal(false),
                    Term::IntVal(IntKind::I8, 0),
                    opt_ty
                )
            );
        }

        // 2. Carry / Borrow / Wide multiply (`IsFlat`, total, signed + unsigned exactness!)
        let carry_ty = Term::sigma(Usage::Many, Term::BoolTy, Term::u64_ty());
        assert!(is_flat_type(&env, &carry_ty));
        let carry_ovf = Term::prim(
            PrimOp::IntAddCarry(IntKind::U64),
            vec![Term::u64_val(u64::MAX), Term::u64_val(5)],
        );
        check(&env, &carry_ovf, &carry_ty).expect("add.carry checks");
        assert_eq!(
            whnf(&env, &carry_ovf, 64).unwrap(),
            Term::pair(
                Usage::Many,
                Term::BoolVal(true),
                Term::u64_val(4),
                carry_ty.clone()
            )
        );

        let borrow_und = Term::prim(
            PrimOp::IntSubBorrow(IntKind::U64),
            vec![Term::u64_val(3), Term::u64_val(5)],
        );
        assert_eq!(
            whnf(&env, &borrow_und, 64).unwrap(),
            Term::pair(
                Usage::Many,
                Term::BoolVal(true),
                Term::u64_val(u64::MAX - 1),
                carry_ty
            )
        );

        // `u64::MAX * u64::MAX = (u64::MAX - 1) * 2^64 + 1`
        let wide_u64_ty = Term::sigma(Usage::Many, Term::u64_ty(), Term::u64_ty());
        assert!(is_flat_type(&env, &wide_u64_ty));
        let wide_u64 = Term::prim(
            PrimOp::IntMulWide(IntKind::U64),
            vec![Term::u64_val(u64::MAX), Term::u64_val(u64::MAX)],
        );
        check(&env, &wide_u64, &wide_u64_ty).expect("u64.mul.wide checks");
        assert_eq!(
            whnf(&env, &wide_u64, 64).unwrap(),
            Term::pair(
                Usage::Many,
                Term::u64_val(u64::MAX - 1),
                Term::u64_val(1),
                wide_u64_ty
            )
        );

        // Signed `(-1i8) * 1i8 = (-1i8) * 256 + 255u8 = -1`
        let wide_i8_ty = Term::sigma(Usage::Many, Term::IntTy(IntKind::I8), Term::u8_ty());
        let wide_i8 = Term::prim(
            PrimOp::IntMulWide(IntKind::I8),
            vec![i8_neg1, Term::IntVal(IntKind::I8, 1)],
        );
        check(&env, &wide_i8, &wide_i8_ty).expect("i8.mul.wide checks");
        assert_eq!(
            whnf(&env, &wide_i8, 64).unwrap(),
            Term::pair(
                Usage::Many,
                Term::IntVal(IntKind::I8, 0xff),
                Term::u8_val(255),
                wide_i8_ty
            )
        );

        // 3. Proof arg of `IntExact` is truly `Usage::Zero` (erased!) — does NOT consume linear vars!
        let mut lin_env = assembly_env();
        let sym_ok = Term::eq(
            Term::BoolTy,
            Term::prim(
                PrimOp::IntArithOk(IntKind::U64, ArithOp::Add),
                vec![Term::Var(0), Term::u64_val(1)],
            ),
            Term::BoolVal(true),
        );
        let erased_fn = Term::lam(
            Usage::Many,
            Term::u64_ty(),
            Term::lam(
                Usage::Zero,
                sym_ok.clone(),
                Term::prim(
                    PrimOp::IntExact(IntKind::U64, ArithOp::Add),
                    vec![Term::Var(1), Term::u64_val(1), Term::Var(0)],
                ),
            ),
        );
        let erased_ty = Term::pi(
            Usage::Many,
            Term::u64_ty(),
            Term::pi(Usage::Zero, sym_ok, Term::u64_ty()),
        );
        check(&lin_env, &erased_fn, &erased_ty).expect("0-multiplicity proof witness checks");
        lin_env.insert_opaque(GlobalKey::slot("sym_a"), Term::u64_ty());
        let _ = lin_env;
    }

    #[test]
    fn linear_vs_unique_disciplines_structural_borrows_and_speculative_try_alt() {
        let mut env = Env::new();
        // Register `:linear` Obligation (1 field U64) and `:unique` MutBuf (1 field U64)
        env.register_inductive_with_mode(
            "LinOb",
            vec![],
            vec![CtorDecl {
                name: "MkOb".into(),
                fields: vec![(Usage::Many, Term::u64_ty())],
                ret_indices: vec![],
            }],
            ResourceMode::LINEAR,
        )
        .expect("register LinOb");
        env.register_inductive_with_mode(
            "UniqBuf",
            vec![],
            vec![CtorDecl {
                name: "MkBuf".into(),
                fields: vec![(Usage::Many, Term::u64_ty())],
                ret_indices: vec![],
            }],
            ResourceMode::UNIQUE,
        )
        .expect("register UniqBuf");

        let lin_ty = Term::DataTy {
            name: "LinOb".into(),
            args: vec![],
        };
        let uniq_ty = Term::DataTy {
            name: "UniqBuf".into(),
            args: vec![],
        };
        let borrow_uniq = Term::borrow_ty(uniq_ty.clone());

        // 1. Binding a `:linear` or `:unique` type at `Usage::Many` MUST be rejected!
        let bad_many_lam = Term::lam(Usage::Many, lin_ty.clone(), Term::u64_val(0));
        assert!(matches!(
            infer_closed(&env, &bad_many_lam),
            Err(KernelError::SubstructuralRequiresLinearUsage(_))
        ));
        let bad_many_uniq = Term::lam(Usage::Many, uniq_ty.clone(), Term::u64_val(0));
        assert!(matches!(
            infer_closed(&env, &bad_many_uniq),
            Err(KernelError::SubstructuralRequiresLinearUsage(_))
        ));

        // 2. Observer taking `(&b : BorrowTy(UniqBuf))` at `Usage::Many` matches `&b` read-only!
        let read_buf = Term::lam(
            Usage::Many,
            borrow_uniq.clone(),
            Term::Match {
                motive_arity: 0,
                scrutinee: Box::new(Term::Var(0)),
                ret_ty: Box::new(Term::u64_ty()),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: 1,
                    body: Term::Var(0),
                }],
            },
        );
        let read_ty = Term::arrow(Usage::Many, borrow_uniq.clone(), Term::u64_ty());
        check(&env, &read_buf, &read_ty).expect("read-only borrow observer checks");
        env.insert_transparent(GlobalKey::slot("read_buf"), read_ty, read_buf);

        // Mutator consuming owned `!b : UniqBuf`
        let push_ty = Term::arrow(
            Usage::One,
            uniq_ty.clone(),
            Term::arrow(Usage::Many, Term::u64_ty(), uniq_ty.clone()),
        );
        env.insert_opaque(GlobalKey::slot("push_buf"), push_ty);
        env.insert_opaque(
            GlobalKey::slot("drop_buf"),
            Term::arrow(Usage::One, uniq_ty.clone(), Term::UnitTy),
        );
        env.insert_opaque(
            GlobalKey::slot("discharge_ob"),
            Term::arrow(Usage::One, lin_ty.clone(), Term::u64_ty()),
        );

        // 3. Valid `Term::Borrow`: observe `&rb` twice, then consume restored owned `!b`!
        let valid_borrow = Term::lam(
            Usage::One,
            uniq_ty.clone(),
            Term::borrow(
                Term::Var(0),
                Term::prim(
                    PrimOp::IntAddWrap(IntKind::U64),
                    vec![
                        Term::app(Term::slot("read_buf"), Term::Var(0)),
                        Term::app(Term::slot("read_buf"), Term::Var(0)),
                    ],
                ),
                Term::app(
                    Term::app(Term::slot("push_buf"), Term::Var(1)),
                    Term::Var(0),
                ),
            ),
        );
        check(
            &env,
            &valid_borrow,
            &Term::arrow(Usage::One, uniq_ty.clone(), uniq_ty.clone()),
        )
        .expect("borrow + double read + restore + push checks");

        // 4. Intermediate edit inside `Borrow.obs` (touching outer `!b` while `&rb` is live!) MUST fail!
        let bad_intermediate_edit = Term::lam(
            Usage::One,
            uniq_ty.clone(),
            Term::borrow(
                Term::Var(0),
                Term::app(Term::slot("drop_buf"), Term::Var(1)),
                Term::Var(1),
            ),
        );
        assert!(matches!(
            infer_closed(&env, &bad_intermediate_edit),
            Err(KernelError::MultiplicityViolation { .. })
        ));

        // 5. Escaping `BorrowTy` from `Lam` return OR `Borrow.obs` MUST fail!
        let bad_escape_lam = Term::lam(Usage::Many, borrow_uniq.clone(), Term::Var(0));
        assert!(matches!(
            infer_closed(&env, &bad_escape_lam),
            Err(KernelError::SecondClassBorrowEscaped(_, _))
        ));
        let bad_escape_obs = Term::lam(
            Usage::One,
            uniq_ty.clone(),
            Term::borrow(Term::Var(0), Term::Var(0), Term::Var(1)),
        );
        assert!(matches!(
            infer_closed(&env, &bad_escape_obs),
            Err(KernelError::SecondClassBorrowEscaped(_, _))
        ));

        // 6. Speculative `TryAlt`:
        // - Capturing owned `:unique` `!b` MUST fail with `UniqueCapturedInSpeculation`!
        let prod_bool_u64 = Term::sigma(Usage::Many, Term::BoolTy, Term::u64_ty());
        let mk_res = |ok: bool, v: Term| {
            Term::pair(Usage::Many, Term::BoolVal(ok), v, prod_bool_u64.clone())
        };
        let bad_uniq_try = Term::lam(
            Usage::One,
            uniq_ty.clone(),
            Term::try_alt(
                mk_res(
                    false,
                    Term::let_in(
                        Usage::Many,
                        Term::UnitTy,
                        Term::app(Term::slot("drop_buf"), Term::Var(0)),
                        Term::u64_val(1),
                    ),
                ),
                mk_res(
                    true,
                    Term::let_in(
                        Usage::Many,
                        Term::UnitTy,
                        Term::app(Term::slot("drop_buf"), Term::Var(0)),
                        Term::u64_val(2),
                    ),
                ),
            ),
        );
        assert!(matches!(
            infer_closed(&env, &bad_uniq_try),
            Err(KernelError::UniqueCapturedInSpeculation(_))
        ));

        // - Capturing borrowed `&rb : BorrowTy(UniqBuf)` inside `TryAlt` MUST PASS!
        let ok_borrow_try = Term::lam(
            Usage::One,
            uniq_ty.clone(),
            Term::borrow(
                Term::Var(0),
                Term::try_alt(
                    mk_res(false, Term::app(Term::slot("read_buf"), Term::Var(0))),
                    mk_res(true, Term::app(Term::slot("read_buf"), Term::Var(0))),
                ),
                Term::let_in(
                    Usage::Many,
                    Term::UnitTy,
                    Term::app(Term::slot("drop_buf"), Term::Var(1)),
                    Term::Var(1),
                ),
            ),
        );
        check(
            &env,
            &ok_borrow_try,
            &Term::arrow(Usage::One, uniq_ty, prod_bool_u64.clone()),
        )
        .expect("borrowed &UniqBuf passes TryAlt cleanly");

        // - Capturing `:linear` `!ob` inside `TryAlt` (discharged identically in both branches) MUST PASS!
        let ok_lin_try = Term::lam(
            Usage::One,
            lin_ty.clone(),
            Term::try_alt(
                mk_res(false, Term::app(Term::slot("discharge_ob"), Term::Var(0))),
                mk_res(true, Term::app(Term::slot("discharge_ob"), Term::Var(0))),
            ),
        );
        check(
            &env,
            &ok_lin_try,
            &Term::arrow(Usage::One, lin_ty, prod_bool_u64),
        )
        .expect("linear obligation discharged in both TryAlt branches passes");
    }

    #[test]
    fn audit_k1_debruijn_simultaneous_subst_and_shift_escape() {
        let env = Env::new();
        let u64_ty = Term::u64_ty();
        let prod_u64 = Term::sigma(Usage::Many, u64_ty.clone(), u64_ty.clone());

        // AUD-001a: LetPair double subst_top must NOT capture outer Var(0) (cannot prove 0 == 1)
        let bad_letpair_ty = Term::pi(
            Usage::Many,
            u64_ty.clone(),
            Term::eq(
                u64_ty.clone(),
                Term::let_pair(
                    Term::pair(
                        Usage::Many,
                        Term::u64_val(1),
                        Term::Var(0),
                        prod_u64.clone(),
                    ),
                    Term::Var(0),
                ),
                Term::u64_val(1),
            ),
        );
        let bad_letpair = Term::lam(
            Usage::Many,
            u64_ty.clone(),
            Term::refl(u64_ty.clone(), Term::u64_val(1)),
        );
        assert!(
            check(&env, &bad_letpair, &bad_letpair_ty).is_err(),
            "AUD-001a: LetPair whnf must not capture free Var(0) to prove 0 == 1"
        );

        // AUD-001b: Borrow double subst_top must NOT capture outer Var(0)
        let bad_borrow_ty = Term::pi(
            Usage::Many,
            u64_ty.clone(),
            Term::eq(
                u64_ty.clone(),
                Term::borrow(Term::u64_val(1), Term::Var(1), Term::Var(0)),
                Term::u64_val(1),
            ),
        );
        assert!(
            check(&env, &bad_letpair, &bad_borrow_ty).is_err(),
            "AUD-001b: Borrow whnf must not capture free Var(0)"
        );

        // AUD-001c: Rec double subst_top must NOT capture outer Var(0)
        let mut env_box = Env::new();
        env_box
            .register_inductive(
                "UBox",
                vec![],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![(Usage::Many, u64_ty.clone())],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
        let ubox_ty = Term::DataTy {
            name: "UBox".into(),
            args: vec![],
        };
        let mk_ubox = |v: Term| Term::Ctor {
            data_name: "UBox".into(),
            ctor_idx: 0,
            type_args: vec![],
            fields: vec![v],
        };
        let rec_ret_u64 = Term::Rec {
            index_params: vec![],
            mult: Usage::Many,
            arg_ty: ubox_ty.clone().into(),
            ret_ty: u64_ty.clone().into(),
            body: Term::Match {
                motive_arity: 0,
                scrutinee: Term::Var(0).into(),
                ret_ty: u64_ty.clone().into(),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: 1,
                    body: Term::Var(0),
                }],
            }
            .into(),
        };
        let reduced = whnf(&env_box, &Term::app(rec_ret_u64, mk_ubox(Term::Var(0))), 64).unwrap();
        assert_eq!(
            reduced,
            Term::Var(0),
            "AUD-001c: Rec whnf must preserve free Var(0) inside argument Ctor"
        );

        // AUD-002: Negative shift wrap in LetPair / Borrow.cont / Match must NOT prove 1 == 0
        let dep_sig = Term::sigma(
            Usage::Many,
            u64_ty.clone(),
            Term::eq(u64_ty.clone(), Term::Var(0), Term::u64_val(0)),
        );
        let e1 = Term::let_pair(
            Term::pair(
                Usage::Many,
                Term::u64_val(0),
                Term::refl(u64_ty.clone(), Term::u64_val(0)),
                dep_sig,
            ),
            Term::Var(0),
        );
        assert!(
            infer_closed(&env, &e1).is_err(),
            "AUD-002a: LetPair must reject return type mentioning bound fst/snd"
        );
        let prod_unit = Term::sigma(Usage::Many, Term::UnitTy, Term::UnitTy);
        let e3 = Term::let_pair(
            Term::pair(Usage::Many, Term::UnitVal, Term::UnitVal, prod_unit),
            e1,
        );
        let bad_shift_proof = Term::borrow(
            e3,
            Term::UnitVal,
            Term::let_in(Usage::Many, u64_ty.clone(), Term::u64_val(1), Term::Var(2)),
        );
        assert!(
            check(
                &env,
                &bad_shift_proof,
                &Term::eq(u64_ty.clone(), Term::u64_val(1), Term::u64_val(0)),
            )
            .is_err(),
            "AUD-002b: negative shift wrap must NOT prove Eq U64 1 0"
        );

        // AUD-002c: Borrow.cont returning dependent type mentioning target/obs binder must fail
        let bad_borrow_cont = Term::borrow(
            Term::u64_val(0),
            Term::UnitVal,
            Term::refl(u64_ty.clone(), Term::Var(1)),
        );
        assert!(
            infer_closed(&env, &bad_borrow_cont).is_err(),
            "AUD-002c: Borrow.cont must reject type mentioning popped binders"
        );

        // AUD-013: Extreme AST indices must return Err, never panic or wrap
        assert!(infer_closed(&env, &Term::type_u(u32::MAX)).is_err());
        assert!(infer_closed(&env, &Term::Var(usize::MAX)).is_err());
        let bad_match_rec = Term::Rec {
            index_params: vec![],
            mult: Usage::Many,
            arg_ty: ubox_ty.clone().into(),
            ret_ty: u64_ty.clone().into(),
            body: Term::Match {
                motive_arity: 0,
                scrutinee: Term::Var(0).into(),
                ret_ty: u64_ty.clone().into(),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: usize::MAX,
                    body: Term::u64_val(0),
                }],
            }
            .into(),
        };
        assert!(infer_closed(&env_box, &bad_match_rec).is_err());
    }

    #[test]
    fn audit_k2_inductive_positivity_universe_and_dependent_params() {
        // AUD-003a: Non-positive inductive via polymorphic container `Cont A = MkCont (A -> Eq Bool true false)`
        let mut env = Env::new();
        let eq_false = Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(false));
        env.register_inductive(
            "Cont",
            vec![(Usage::Zero, Term::type_u(0))],
            vec![CtorDecl {
                name: "MkCont".into(),
                fields: vec![(
                    Usage::Zero,
                    Term::arrow(Usage::Many, Term::Var(0), eq_false.clone()),
                )],
                ret_indices: vec![],
            }],
        )
        .unwrap();
        let bad_res = env.register_inductive(
            "Bad",
            vec![],
            vec![CtorDecl {
                name: "MkBad".into(),
                fields: vec![(
                    Usage::Many,
                    Term::DataTy {
                        name: "Cont".into(),
                        args: vec![Term::DataTy {
                            name: "Bad".into(),
                            args: vec![],
                        }],
                    },
                )],
                ret_indices: vec![],
            }],
        );
        assert!(
            matches!(bad_res, Err(KernelError::NonPositiveInductive(_, _))),
            "AUD-003a: Cont Bad must be rejected as non-positive, got {bad_res:?}"
        );

        // AUD-003b: Transparent alias hiding negative occurrence `Neg = \X -> X -> Eq Bool true false`
        let mut env_alias = Env::new();
        env_alias.insert_transparent(
            GlobalKey::slot("Neg"),
            Term::arrow(Usage::Zero, Term::type_u(0), Term::type_u(0)),
            Term::lam(
                Usage::Zero,
                Term::type_u(0),
                Term::arrow(Usage::Many, Term::Var(0), eq_false),
            ),
        );
        let bad_alias = env_alias.register_inductive(
            "BadAlias",
            vec![],
            vec![CtorDecl {
                name: "Mk".into(),
                fields: vec![(
                    Usage::Zero,
                    Term::app(
                        Term::slot("Neg"),
                        Term::DataTy {
                            name: "BadAlias".into(),
                            args: vec![],
                        },
                    ),
                )],
                ret_indices: vec![],
            }],
        );
        assert!(
            matches!(bad_alias, Err(KernelError::NonPositiveInductive(_, _))),
            "AUD-003b: transparent Neg alias must not bypass strict positivity, got {bad_alias:?}"
        );

        // AUD-003c: Universe inconsistency — BoxU holding Type(0) must live in Type(1), NOT Type(0)!
        let mut env_u = Env::new();
        env_u
            .register_inductive(
                "BoxU",
                vec![],
                vec![CtorDecl {
                    name: "MkBoxU".into(),
                    fields: vec![(Usage::Many, Term::type_u(0))],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
        let boxu_sort = infer_closed(
            &env_u,
            &Term::DataTy {
                name: "BoxU".into(),
                args: vec![],
            },
        )
        .unwrap();
        assert_eq!(
            boxu_sort,
            Term::type_u(1),
            "AUD-003c: inductive containing Type(0) must have sort Type(1), not Type(0)"
        );

        // AUD-003d: Forward unregistered inductive reference must be rejected (no ResourceMode bypass)
        let mut env_fwd = Env::new();
        let fwd_res = env_fwd.register_inductive(
            "WrapFwd",
            vec![],
            vec![CtorDecl {
                name: "Mk".into(),
                fields: vec![(
                    Usage::Many,
                    Term::DataTy {
                        name: "NotYetDefined".into(),
                        args: vec![],
                    },
                )],
                ret_indices: vec![],
            }],
        );
        assert!(
            fwd_res.is_err(),
            "AUD-003d: unregistered forward inductive must be rejected, got {fwd_res:?}"
        );

        // Positive sanity: RoseTree via strictly positive List MUST STILL SUCCEED!
        let mut env_rose = Env::new();
        env_rose
            .register_inductive(
                "List",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![
                    CtorDecl {
                        name: "Nil".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    },
                    CtorDecl {
                        name: "Cons".into(),
                        fields: vec![
                            (Usage::Many, Term::Var(0)),
                            (
                                Usage::Many,
                                Term::DataTy {
                                    name: "List".into(),
                                    args: vec![Term::Var(1)],
                                },
                            ),
                        ],
                        ret_indices: vec![],
                    },
                ],
            )
            .unwrap();
        env_rose
            .register_inductive(
                "Rose",
                vec![],
                vec![CtorDecl {
                    name: "Node".into(),
                    fields: vec![
                        (Usage::Many, Term::u64_ty()),
                        (
                            Usage::Many,
                            Term::DataTy {
                                name: "List".into(),
                                args: vec![Term::DataTy {
                                    name: "Rose".into(),
                                    args: vec![],
                                }],
                            },
                        ),
                    ],
                    ret_indices: vec![],
                }],
            )
            .expect("strictly positive RoseTree over List must pass");

        // AUD-014: Dependent inductive parameter telescope `(0 A : Type 0) (0 x : A)`
        let mut env_dep = Env::new();
        env_dep
            .register_inductive(
                "Singleton",
                vec![(Usage::Zero, Term::type_u(0)), (Usage::Zero, Term::Var(0))],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
        let dep_ok = infer_closed(
            &env_dep,
            &Term::DataTy {
                name: "Singleton".into(),
                args: vec![Term::u64_ty(), Term::u64_val(42)],
            },
        );
        assert_eq!(
            dep_ok,
            Ok(Term::type_u(0)),
            "AUD-014: dependent DataTy params must substitute earlier args"
        );
        let dep_bad = infer_closed(
            &env_dep,
            &Term::DataTy {
                name: "Singleton".into(),
                args: vec![Term::u64_ty(), Term::BoolVal(true)],
            },
        );
        assert!(
            dep_bad.is_err(),
            "AUD-014: mismatched second dependent param must fail"
        );

        // AUD-003e: Mutual negative recursion (`A = MkA (B -> False), B = MkB A`) rejected
        let mut env_mut = Env::new();
        let eq_false2 = Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(false));
        let mut_neg = env_mut.register_inductive_group(vec![
            (
                "A".into(),
                vec![],
                vec![CtorDecl {
                    name: "MkA".into(),
                    fields: vec![(
                        Usage::Zero,
                        Term::arrow(
                            Usage::Many,
                            Term::DataTy {
                                name: "B".into(),
                                args: vec![],
                            },
                            eq_false2,
                        ),
                    )],
                    ret_indices: vec![],
                }],
                ResourceMode::UNRESTRICTED,
            ),
            (
                "B".into(),
                vec![],
                vec![CtorDecl {
                    name: "MkB".into(),
                    fields: vec![(
                        Usage::Many,
                        Term::DataTy {
                            name: "A".into(),
                            args: vec![],
                        },
                    )],
                    ret_indices: vec![],
                }],
                ResourceMode::UNRESTRICTED,
            ),
        ]);
        assert!(
            matches!(mut_neg, Err((_, KernelError::NonPositiveInductive(_, _)))),
            "AUD-003e: mutual negative recursion must be rejected, got {mut_neg:?}"
        );
    }

    #[test]
    fn audit_k3_substructural_borrow_rec_proj_sigma_tryalt_soundness() {
        let mut env = assembly_env();
        let u64_ty = Term::u64_ty();
        let cursor_ty = Term::slot("Cursor");
        let prod_bool_u64 = Term::sigma(Usage::Many, Term::BoolTy, u64_ty.clone());

        env.register_inductive_with_mode(
            "LinOb",
            vec![],
            vec![CtorDecl {
                name: "Mk".into(),
                fields: vec![],
                ret_indices: vec![],
            }],
            ResourceMode::LINEAR,
        )
        .unwrap();
        env.register_inductive_with_mode(
            "UniqBuf",
            vec![],
            vec![CtorDecl {
                name: "Mk".into(),
                fields: vec![(Usage::Many, u64_ty.clone())],
                ret_indices: vec![],
            }],
            ResourceMode::UNIQUE,
        )
        .unwrap();
        env.register_inductive_with_mode(
            "LinBox",
            vec![(Usage::Zero, Term::type_u(0))],
            vec![CtorDecl {
                name: "Mk".into(),
                fields: vec![(Usage::One, Term::Var(0))],
                ret_indices: vec![],
            }],
            ResourceMode::LINEAR,
        )
        .unwrap();
        env.register_inductive(
            "UList",
            vec![],
            vec![
                CtorDecl {
                    name: "Nil".into(),
                    fields: vec![],
                    ret_indices: vec![],
                },
                CtorDecl {
                    name: "Cons".into(),
                    fields: vec![
                        (Usage::Many, u64_ty.clone()),
                        (
                            Usage::Many,
                            Term::DataTy {
                                name: "UList".into(),
                                args: vec![],
                            },
                        ),
                    ],
                    ret_indices: vec![],
                },
            ],
        )
        .unwrap();
        let lin_ty = Term::DataTy {
            name: "LinOb".into(),
            args: vec![],
        };
        let uniq_ty = Term::DataTy {
            name: "UniqBuf".into(),
            args: vec![],
        };
        let ulist_ty = Term::DataTy {
            name: "UList".into(),
            args: vec![],
        };
        env.insert_opaque(
            GlobalKey::slot("read_buf"),
            Term::arrow(
                Usage::Many,
                Term::borrow_ty(uniq_ty.clone()),
                u64_ty.clone(),
            ),
        );
        env.insert_opaque(
            GlobalKey::slot("drop_buf"),
            Term::arrow(Usage::One, uniq_ty.clone(), Term::UnitTy),
        );

        // AUD-004: Proj (Match) on owned record must NOT silently drop unprojected linear field
        reg_rec(
            &mut env,
            "RecUL",
            &[Sort::TYPE0, Sort::Val(0, ResourceMode::LINEAR)],
        );
        let bad_proj_drop = Term::lam(
            Usage::One,
            lin_ty.clone(),
            rec_proj(
                rec_val(
                    "RecUL",
                    vec![Term::UnitTy, lin_ty.clone()],
                    vec![Term::UnitVal, Term::Var(0)],
                ),
                2,
                0,
                Term::UnitTy,
            ),
        );
        assert!(
            infer_closed(&env, &bad_proj_drop).is_err(),
            "AUD-004: owned Proj must reject dropping unprojected linear field"
        );

        // AUD-005: Rec must NOT duplicate captured outer linear Cursor across recursive calls
        let bad_rec_capture = Term::lam(
            Usage::One,
            cursor_ty.clone(),
            Term::app(
                Term::Rec {
                    index_params: vec![],
                    mult: Usage::Many,
                    arg_ty: ulist_ty.clone().into(),
                    ret_ty: cursor_ty.clone().into(),
                    body: Term::Match {
                        motive_arity: 0,
                        scrutinee: Term::Var(0).into(),
                        ret_ty: cursor_ty.clone().into(),
                        arms: vec![
                            MatchArm {
                                ctor_idx: 0,
                                field_count: 0,
                                body: Term::Var(2),
                            },
                            MatchArm {
                                ctor_idx: 1,
                                field_count: 2,
                                body: Term::app(
                                    Term::app(
                                        Term::slot("concat"),
                                        Term::app(Term::Var(3), Term::Var(0)),
                                    ),
                                    Term::Var(4),
                                ),
                            },
                        ],
                    }
                    .into(),
                },
                Term::Ctor {
                    data_name: "UList".into(),
                    ctor_idx: 0,
                    type_args: vec![],
                    fields: vec![],
                },
            ),
        );
        assert!(
            infer_closed(&env, &bad_rec_capture).is_err(),
            "AUD-005: Rec must reject capturing outer linear Cursor"
        );

        // AUD-006: Polymorphic sigma_snd_usage must NOT duplicate snd of Σ(ω: U64). A
        let dup_snd = Term::lam(
            Usage::Zero,
            Term::type_u(0),
            Term::lam(
                Usage::One,
                Term::sigma(Usage::Many, u64_ty.clone(), Term::Var(0)),
                Term::let_pair(
                    Term::Var(0),
                    Term::pair(
                        Usage::One,
                        Term::Var(0),
                        Term::Var(0),
                        Term::sigma(Usage::One, Term::Var(3), Term::Var(3)),
                    ),
                ),
            ),
        );
        assert!(
            infer_closed(&env, &dup_snd).is_err(),
            "AUD-006: polymorphic LetPair must not duplicate non-copyable Var(0) snd"
        );

        // AUD-007a: Borrow.obs returning a closure capturing &UniqBuf must be rejected
        let bad_obs_closure = Term::lam(
            Usage::One,
            uniq_ty.clone(),
            Term::borrow(
                Term::Var(0),
                Term::lam(
                    Usage::Many,
                    Term::UnitTy,
                    Term::app(Term::slot("read_buf"), Term::Var(1)),
                ),
                Term::let_in(
                    Usage::Many,
                    Term::UnitTy,
                    Term::app(Term::slot("drop_buf"), Term::Var(1)),
                    Term::app(Term::Var(1), Term::UnitVal),
                ),
            ),
        );
        assert!(
            infer_closed(&env, &bad_obs_closure).is_err(),
            "AUD-007a: Borrow.obs must forbid returning closure capturing &T"
        );

        // AUD-007b: LazyVal inside Borrow.obs capturing closure over &UniqBuf must be rejected
        let bad_obs_lazy = Term::lam(
            Usage::One,
            uniq_ty.clone(),
            Term::borrow(
                Term::Var(0),
                Term::let_in(
                    Usage::Many,
                    Term::arrow(Usage::Many, Term::UnitTy, u64_ty.clone()),
                    Term::lam(
                        Usage::Many,
                        Term::UnitTy,
                        Term::app(Term::slot("read_buf"), Term::Var(1)),
                    ),
                    Term::lazy_val(Term::app(Term::Var(0), Term::UnitVal)),
                ),
                Term::let_in(
                    Usage::Many,
                    Term::UnitTy,
                    Term::app(Term::slot("drop_buf"), Term::Var(1)),
                    Term::force(Term::Var(1)),
                ),
            ),
        );
        assert!(
            infer_closed(&env, &bad_obs_lazy).is_err(),
            "AUD-007b: LazyVal must forbid capturing local closure over &T"
        );

        // AUD-008a: Under stratified sorts, `A : Val(0, UNR)` is guaranteed copyable (safe to project),
        // while `A : Val(0, LINEAR_UNIQUE)` MUST reject projecting `&{x: A}` as escaping borrow!
        reg_rec(
            &mut env,
            "RecSub",
            &[Sort::Val(0, ResourceMode::LINEAR_UNIQUE)],
        );
        let steal_poly_sub = Term::lam(
            Usage::Zero,
            Term::val_sort(0, ResourceMode::LINEAR_UNIQUE),
            Term::lam(
                Usage::Many,
                Term::borrow_ty(rec_ty("RecSub", vec![Term::Var(0)])),
                rec_proj(Term::Var(0), 1, 0, Term::Var(1)),
            ),
        );
        assert!(
            infer_closed(&env, &steal_poly_sub).is_err(),
            "AUD-008a: Proj on &{{x: A}} for substructural A must reject escaping borrow"
        );

        // AUD-008b: Monomorphic Proj on &{c: Cursor} must yield &Cursor, not owned Cursor
        reg_rec(&mut env, "RecLin", &[Sort::Val(0, ResourceMode::LINEAR)]);
        let steal_cursor = Term::lam(
            Usage::One,
            cursor_ty.clone(),
            Term::borrow(
                rec_val("RecLin", vec![cursor_ty.clone()], vec![Term::Var(0)]),
                rec_proj(Term::Var(0), 1, 0, Term::borrow_ty(cursor_ty.clone())),
                Term::app(
                    Term::app(
                        Term::slot("concat"),
                        rec_proj(Term::Var(1), 1, 0, cursor_ty.clone()),
                    ),
                    Term::Var(0),
                ),
            ),
        );
        assert!(
            infer_closed(&env, &steal_cursor).is_err(),
            "AUD-008b: Proj on &{{c: Cursor}} must not clone owned opaque Cursor"
        );

        // AUD-009a: Linear closure capturing UniqBuf inside TryAlt must be rejected
        let mk_res = |ok: bool, v: Term| {
            Term::pair(Usage::Many, Term::BoolVal(ok), v, prod_bool_u64.clone())
        };
        let bad_try_clos = Term::lam(
            Usage::One,
            uniq_ty.clone(),
            Term::let_in(
                Usage::One,
                Term::arrow(Usage::Many, Term::UnitTy, prod_bool_u64.clone()),
                Term::lam(
                    Usage::Many,
                    Term::UnitTy,
                    Term::let_in(
                        Usage::Many,
                        Term::UnitTy,
                        Term::app(Term::slot("drop_buf"), Term::Var(1)),
                        mk_res(false, Term::u64_val(1)),
                    ),
                ),
                Term::try_alt(
                    Term::app(Term::Var(0), Term::UnitVal),
                    Term::app(Term::Var(0), Term::UnitVal),
                ),
            ),
        );
        assert!(
            infer_closed(&env, &bad_try_clos).is_err(),
            "AUD-009a: linear closure capturing UniqBuf in TryAlt must be rejected"
        );

        // AUD-009b: Polymorphic `1 x : A` with `A : Val(0, LINEAR_UNIQUE)` (or `UNIQUE`)
        // captured owned in `TryAlt` MUST be rejected (`UniqueCapturedInSpeculation`),
        // while `A : Val(0, LINEAR)` is statically non-unique and allowed!
        let bad_try_poly = Term::lam(
            Usage::Zero,
            Term::val_sort(0, ResourceMode::LINEAR_UNIQUE),
            Term::lam(
                Usage::One,
                Term::Var(0),
                Term::lam(
                    Usage::Many,
                    Term::arrow(Usage::One, Term::Var(1), prod_bool_u64.clone()),
                    Term::try_alt(
                        Term::app(Term::Var(0), Term::Var(1)),
                        Term::app(Term::Var(0), Term::Var(1)),
                    ),
                ),
            ),
        );
        assert!(
            infer_closed(&env, &bad_try_poly).is_err(),
            "AUD-009b: polymorphic 1 x:A (A : Val(0, LIN_UNIQ)) captured in TryAlt must be rejected"
        );

        // AUD-009c: LinBox UniqBuf must inherit UNIQUE and be rejected in TryAlt
        let linbox_uniq = Term::DataTy {
            name: "LinBox".into(),
            args: vec![uniq_ty.clone()],
        };
        let drop_box = Term::lam(
            Usage::One,
            linbox_uniq.clone(),
            Term::Match {
                motive_arity: 0,
                scrutinee: Term::Var(0).into(),
                ret_ty: prod_bool_u64.clone().into(),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: 1,
                    body: Term::let_in(
                        Usage::Many,
                        Term::UnitTy,
                        Term::app(Term::slot("drop_buf"), Term::Var(0)),
                        mk_res(true, Term::u64_val(0)),
                    ),
                }],
            },
        );
        let bad_try_linbox = Term::lam(
            Usage::One,
            linbox_uniq.clone(),
            Term::try_alt(
                Term::app(drop_box.clone(), Term::Var(0)),
                Term::app(drop_box, Term::Var(0)),
            ),
        );
        assert!(
            infer_closed(&env, &bad_try_linbox).is_err(),
            "AUD-009c: LinBox UniqBuf must propagate UNIQUE into TryAlt"
        );

        // AUD-009d: 17-deep nested structure wrapping UniqBuf must fail-closed (not UNRESTRICTED)
        reg_rec(&mut env, "RecUniq", &[Sort::Val(0, ResourceMode::UNIQUE)]);
        let mut deep_ty = uniq_ty.clone();
        for _ in 0..17 {
            deep_ty = rec_ty("RecUniq", vec![deep_ty]);
        }
        let bad_deep_many = Term::lam(Usage::Many, deep_ty, Term::UnitVal);
        assert!(
            infer_closed(&env, &bad_deep_many).is_err(),
            "AUD-009d: 17-deep structure wrapping UniqBuf must not be bindable at Usage::Many"
        );

        // AUD-012: Non-uniform unrestricted `Weird (0 A:Val(0, UNR)) = Base (1:A) | Wrap (1:Weird Cursor)`
        // is now rejected IMMEDIATELY at `register_inductive` because `Cursor : Val(0, LINEAR) </: Val(0, UNR)`!
        assert!(
            env.register_inductive(
                "Weird",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![
                    CtorDecl {
                        name: "Base".into(),
                        fields: vec![(Usage::One, Term::Var(0))],
                        ret_indices: vec![]
                    },
                    CtorDecl {
                        name: "Wrap".into(),
                        fields: vec![(
                            Usage::One,
                            Term::DataTy {
                                name: "Weird".into(),
                                args: vec![cursor_ty.clone()],
                            },
                        )],
                        ret_indices: vec![]
                    },
                ],
            )
            .is_err(),
            "AUD-012: unrestricted Weird passing linear Cursor MUST be rejected at registration"
        );
        // And if Weird is declared `:linear` with `A : Val(0, LINEAR)`, `Weird U64` has sort `Val(0, LINEAR)`
        // and STILL rejects binding at `Usage::Many`!
        env.register_inductive_with_mode(
            "Weird",
            vec![(Usage::Zero, Term::val_sort(0, ResourceMode::LINEAR))],
            vec![
                CtorDecl {
                    name: "Base".into(),
                    fields: vec![(Usage::One, Term::Var(0))],
                    ret_indices: vec![],
                },
                CtorDecl {
                    name: "Wrap".into(),
                    fields: vec![(
                        Usage::One,
                        Term::DataTy {
                            name: "Weird".into(),
                            args: vec![cursor_ty.clone()],
                        },
                    )],
                    ret_indices: vec![],
                },
            ],
            ResourceMode::LINEAR,
        )
        .unwrap();
        let weird_u64 = Term::DataTy {
            name: "Weird".into(),
            args: vec![u64_ty.clone()],
        };
        let bad_nonuniform = Term::lam(
            Usage::One,
            cursor_ty.clone(),
            Term::let_in(
                Usage::Many,
                weird_u64,
                Term::Ctor {
                    data_name: "Weird".into(),
                    ctor_idx: 1,
                    type_args: vec![u64_ty.clone()],
                    fields: vec![Term::Ctor {
                        data_name: "Weird".into(),
                        ctor_idx: 0,
                        type_args: vec![cursor_ty],
                        fields: vec![Term::Var(0)],
                    }],
                },
                Term::UnitVal,
            ),
        );
        assert!(
            infer_closed(&env, &bad_nonuniform).is_err(),
            "AUD-012: non-uniform Weird U64 wrapping Cursor must NOT be copyable"
        );
    }

    #[test]
    fn audit_k4_ctor_type_args_polymorphic_smuggling_record_eta_and_defeq() {
        let mut env = Env::new();
        let u64_ty = Term::u64_ty();
        let fn_ty = Term::arrow(Usage::Many, u64_ty.clone(), u64_ty.clone());
        let id_u64 = Term::lam(Usage::Many, u64_ty.clone(), Term::Var(0));

        env.register_inductive(
            "OneBox",
            vec![(Usage::Zero, Term::type_u(0))],
            vec![CtorDecl {
                name: "Mk".into(),
                fields: vec![(Usage::Many, Term::Var(0))],
                ret_indices: vec![],
            }],
        )
        .unwrap();
        env.register_inductive_with_mode(
            "UniqTok",
            vec![],
            vec![CtorDecl {
                name: "Mk".into(),
                fields: vec![],
                ret_indices: vec![],
            }],
            ResourceMode::UNIQUE,
        )
        .unwrap();
        let uniq_ty = Term::DataTy {
            name: "UniqTok".into(),
            args: vec![],
        };

        // AUD-010a: Polymorphic closure smuggling via App(_, U64 -> U64) into single-ctor struct
        let mk_rec = Term::lam(
            Usage::Zero,
            Term::type_u(0),
            Term::lam(
                Usage::Many,
                Term::Var(0),
                rec_val("OneBox", vec![Term::Var(1)], vec![Term::Var(0)]),
            ),
        );
        let smuggle_fn = Term::app(Term::app(mk_rec, fn_ty.clone()), id_u64.clone());
        assert!(
            infer_closed(&env, &smuggle_fn).is_err(),
            "AUD-010a: Type(0) param must reject runtime function type U64 -> U64"
        );

        // AUD-010b: Unvalidated Ctor.type_args must reject BoolVal(true) and U64 -> U64
        let bad_ctor_bool = Term::Ctor {
            data_name: "OneBox".into(),
            ctor_idx: 0,
            type_args: vec![Term::BoolVal(true)],
            fields: vec![Term::BoolVal(true)],
        };
        assert!(
            infer_closed(&env, &bad_ctor_bool).is_err(),
            "AUD-010b: Ctor.type_args must validate against decl.params"
        );
        let bad_ctor_fn = Term::Ctor {
            data_name: "OneBox".into(),
            ctor_idx: 0,
            type_args: vec![fn_ty.clone()],
            fields: vec![id_u64.clone()],
        };
        assert!(
            infer_closed(&env, &bad_ctor_fn).is_err(),
            "AUD-010b: Ctor.type_args must reject higher-order U64 -> U64"
        );

        // AUD-010c: `U64 -> Prop` has sort Comp(0), NOT Prop; must be rejected in OneBox
        let pred_fn_ty = Term::arrow(Usage::Many, u64_ty.clone(), Term::prop());
        let bad_pred_rec = rec_ty("OneBox", vec![pred_fn_ty]);
        assert!(
            infer_closed(&env, &bad_pred_rec).is_err(),
            "AUD-010c: U64 -> Prop is a Comp(0) function, not a Prop, and forbidden in OneBox"
        );

        // AUD-010d: Existential `Σ(0 A : Val(0, UNR)). A` rejects packing `U64 -> U64` (`Comp(0)`),
        // while `Σ(0 A : Val(0, LINEAR_UNIQUE)). A` has sort `Val(1, LINEAR_UNIQUE)` and rejects `Usage::Many`!
        let exist_ty = Term::sigma(Usage::Zero, Term::type_u(0), Term::Var(0));
        let bad_exist_fn = Term::pair(Usage::Zero, fn_ty.clone(), id_u64, exist_ty);
        assert!(
            infer_closed(&env, &bad_exist_fn).is_err(),
            "AUD-010d: Existential Sigma must reject packing runtime function U64 -> U64"
        );
        let exist_sub = Term::sigma(
            Usage::Zero,
            Term::val_sort(0, ResourceMode::LINEAR_UNIQUE),
            Term::Var(0),
        );
        let bad_exist_many = Term::lam(Usage::Many, exist_sub, Term::UnitVal);
        assert!(
            infer_closed(&env, &bad_exist_many).is_err(),
            "AUD-010d: Existential Sigma(0 A:Val(0, LIN_UNIQ)). A must reject Usage::Many"
        );
        let _ = uniq_ty;

        // AUD-011: Duplicate inductive registration must be rejected!
        assert!(
            env.register_inductive(
                "OneBox",
                vec![],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![],
                    ret_indices: vec![]
                }],
            )
            .is_err(),
            "AUD-011: duplicate inductive name must be rejected"
        );

        // AUD-015a: Unnormalized IntVal(U8, 256) == IntVal(U8, 0) in def_eq
        assert!(
            def_eq_with_locals(
                &env,
                &[],
                &Term::IntVal(IntKind::U8, 256),
                &Term::IntVal(IntKind::U8, 0),
            )
            .unwrap(),
            "AUD-015a: IntVal(U8, 256) must equal IntVal(U8, 0) in def_eq"
        );

        // AUD-015b: Checked lambda-eta must NOT equate linear Pi with Many Lam or 42 with Lam
        let lin_fn_ty = Term::arrow(Usage::One, u64_ty.clone(), u64_ty.clone());
        assert!(
            !def_eq_with_locals(
                &env,
                &[(Usage::Many, lin_fn_ty)],
                &Term::Var(0),
                &Term::lam(
                    Usage::Many,
                    u64_ty.clone(),
                    Term::app(Term::Var(1), Term::Var(0))
                ),
            )
            .unwrap(),
            "AUD-015b: lambda-eta must not equate (1:U64)->U64 with (ω:U64)->U64"
        );
        assert!(
            !def_eq_with_locals(
                &env,
                &[],
                &Term::u64_val(42),
                &Term::lam(
                    Usage::Many,
                    u64_ty.clone(),
                    Term::app(Term::u64_val(42), Term::Var(0))
                ),
            )
            .unwrap(),
            "AUD-015b: lambda-eta must not equate non-function 42 with a lambda"
        );

        // AUD-015c: Stuck Match and LetPair congruence in def_eq
        env.insert_transparent(GlobalKey::slot("seven"), u64_ty.clone(), Term::u64_val(7));
        let stuck_lp1 = Term::let_pair(
            Term::Var(0),
            Term::prim(
                PrimOp::IntAddWrap(IntKind::U64),
                vec![Term::Var(0), Term::slot("seven")],
            ),
        );
        let stuck_lp2 = Term::let_pair(
            Term::Var(0),
            Term::prim(
                PrimOp::IntAddWrap(IntKind::U64),
                vec![Term::Var(0), Term::u64_val(7)],
            ),
        );
        let pair_ty = Term::sigma(Usage::Many, u64_ty.clone(), u64_ty.clone());
        assert!(
            def_eq_with_locals(&env, &[(Usage::Many, pair_ty)], &stuck_lp1, &stuck_lp2).unwrap(),
            "AUD-015c: LetPair congruence must equate definitionally equal bodies"
        );
    }

    #[test]
    fn track4_adversarial_zero_erasure_fuel_abelian_record_eta_and_3param_match() {
        let mut env = Env::new();
        let u64_ty = Term::u64_ty();
        let u8_ty = Term::IntTy(IntKind::U8);

        // 1. 0-erasure leak attacks: `~x : Bool` / `~r : {a: U64}` / `~n : U64` cannot drive runtime
        //    `:if`, `:proj`, `:let`, `:lazy`, or `:match` scrutinee!
        let leak_if = Term::lam(
            Usage::Zero,
            Term::BoolTy,
            Term::If {
                cond: Term::Var(0).into(),
                then_br: Term::u64_val(1).into(),
                else_br: Term::u64_val(2).into(),
            },
        );
        assert!(
            check(
                &env,
                &leak_if,
                &Term::arrow(Usage::Zero, Term::BoolTy, u64_ty.clone())
            )
            .is_err(),
            "Track 4.1: erased Bool cannot drive runtime If"
        );

        reg_rec(&mut env, "Rec1", &[Sort::TYPE0]);
        let rec_ty_a = rec_ty("Rec1", vec![u64_ty.clone()]);
        let leak_proj = Term::lam(
            Usage::Zero,
            rec_ty_a.clone(),
            rec_proj(Term::Var(0), 1, 0, u64_ty.clone()),
        );
        assert!(
            check(
                &env,
                &leak_proj,
                &Term::arrow(Usage::Zero, rec_ty_a.clone(), u64_ty.clone())
            )
            .is_err(),
            "Track 4.1: erased record cannot be projected into runtime U64"
        );

        let leak_lazy = Term::lam(Usage::Zero, u64_ty.clone(), Term::lazy_val(Term::Var(0)));
        assert!(
            check(
                &env,
                &leak_lazy,
                &Term::arrow(Usage::Zero, u64_ty.clone(), Term::lazy_ty(u64_ty.clone()))
            )
            .is_err(),
            "Track 4.1: erased var cannot escape into runtime LazyVal"
        );

        // 2. Mixed-width / unsigned-cast Abelian & exact-proof refusal attacks!
        let add_exact_bad_proof = Term::prim(
            PrimOp::IntExact(IntKind::U64, ArithOp::Add),
            vec![
                Term::u64_val(u64::MAX),
                Term::u64_val(1),
                Term::refl(Term::BoolTy, Term::BoolVal(true)),
            ],
        );
        assert!(
            check(&env, &add_exact_bad_proof, &u64_ty).is_err(),
            "Track 4.7: IntExact on overflowing MAX + 1 with Refl(true) must be rejected"
        );

        let u8_vs_u64_eq = Term::eq(
            u64_ty.clone(),
            Term::IntVal(IntKind::U8, 5),
            Term::u64_val(5),
        );
        assert!(
            check(
                &env,
                &Term::refl(u64_ty.clone(), Term::u64_val(5)),
                &u8_vs_u64_eq
            )
            .is_err(),
            "Track 4.7: U8(5) must not be definitionally equal to U64(5)"
        );

        // 3. Structure-eta on empty structures and mismatched field order!
        reg_rec(&mut env, "Rec0", &[]);
        let empty_rec_ty = rec_ty("Rec0", vec![]);
        assert!(
            check(&env, &rec_val("Rec0", vec![], vec![]), &empty_rec_ty).is_ok(),
            "empty structure checks cleanly"
        );
        reg_rec(&mut env, "RecAB", &[Sort::TYPE0, Sort::TYPE0]);
        reg_rec(&mut env, "RecBA", &[Sort::TYPE0, Sort::TYPE0]);
        let r_ab = rec_ty("RecAB", vec![u64_ty.clone(), u8_ty.clone()]);
        let r_ba_val = rec_val(
            "RecBA",
            vec![u8_ty.clone(), u64_ty.clone()],
            vec![Term::IntVal(IntKind::U8, 1), Term::u64_val(2)],
        );
        assert!(
            check(&env, &r_ba_val, &r_ab).is_err(),
            "Track 4.7: structure field order mismatch must be rejected"
        );

        // 4. 3-parameter polymorphic inductive `Triple(A, B, C)` Match De Bruijn binder shifting!
        env.register_inductive(
            "Triple",
            vec![
                (Usage::Zero, Term::type_u(0)),
                (Usage::Zero, Term::type_u(0)),
                (Usage::Zero, Term::type_u(0)),
            ],
            vec![CtorDecl {
                name: "MkTriple".into(),
                fields: vec![
                    (Usage::Many, Term::Var(2)), // A
                    (Usage::Many, Term::Var(2)), // B (shifted +1 past field 0)
                    (Usage::Many, Term::Var(2)), // C (shifted +2 past fields 0..1)
                ],
                ret_indices: vec![],
            }],
        )
        .expect("register Triple");

        let triple_ty = Term::DataTy {
            name: "Triple".into(),
            args: vec![u64_ty.clone(), Term::BoolTy, u8_ty.clone()],
        };
        let mk_triple = Term::Ctor {
            data_name: "Triple".into(),
            type_args: vec![u64_ty.clone(), Term::BoolTy, u8_ty.clone()],
            ctor_idx: 0,
            fields: vec![
                Term::u64_val(10),
                Term::BoolVal(true),
                Term::IntVal(IntKind::U8, 3),
            ],
        };
        // Match extracting 3rd field (Var(0) : U8) and checking against U8, AND rejecting wrong index Var(2) as U8!
        let good_match = Term::Match {
            motive_arity: 0,
            scrutinee: mk_triple.clone().into(),
            ret_ty: u8_ty.clone().into(),
            arms: vec![MatchArm {
                ctor_idx: 0,
                field_count: 3,
                body: Term::Var(0),
            }],
        };
        assert!(
            check(&env, &good_match, &u8_ty).is_ok(),
            "Track 4.7: 3-param Match extracting 3rd field (Var(0) : U8) must check"
        );
        let bad_match = Term::Match {
            motive_arity: 0,
            scrutinee: mk_triple.into(),
            ret_ty: u8_ty.clone().into(),
            arms: vec![MatchArm {
                ctor_idx: 0,
                field_count: 3,
                body: Term::Var(2), // U64, not U8!
            }],
        };
        assert!(
            check(&env, &bad_match, &u8_ty).is_err(),
            "Track 4.7: 3-param Match returning 1st field (U64) as U8 must be rejected"
        );
        assert!(check(&env, &triple_ty, &Term::type_u(0)).is_ok());

        // 5. def_eq fails closed (`false`), never equates distinct functions!
        let f_distinct = Term::lam(
            Usage::Many,
            u64_ty.clone(),
            Term::prim(
                PrimOp::IntAddWrap(IntKind::U64),
                vec![Term::Var(0), Term::u64_val(1)],
            ),
        );
        let g_distinct = Term::lam(
            Usage::Many,
            u64_ty.clone(),
            Term::prim(
                PrimOp::IntAddWrap(IntKind::U64),
                vec![Term::Var(0), Term::u64_val(2)],
            ),
        );
        assert!(
            !def_eq_with_locals(&env, &[], &f_distinct, &g_distinct).unwrap(),
            "Track 4.7: distinct functions must never be equated"
        );
    }

    #[test]
    fn audit_r2_s1_kernel_positivity_substructural_borrow_and_defeq() {
        let u64_ty = Term::u64_ty();
        let false_prop = Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(false));

        // ------------------------------------------------------------------
        // R2-S1-01: PosCheck::strictly_pos `uniform` must track binder depth!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive("Empty", vec![], vec![]).unwrap();
            // Swap (0 A B K0 K1 : Type 0):
            //   ctor0: (ω: A -> False)
            //   ctor1: (ω: K0), (ω: Σ(0 X : Type 0). Swap B K0 K1 X)
            // Inside Sigma.snd_ty (binder depth 1), A=Var(4), B=Var(3), K0=Var(2), K1=Var(1), X=Var(0),
            // so [Var(3), Var(2), Var(1), Var(0)] rotates B into negative slot A!
            env.register_inductive_with_mode(
                "Swap",
                vec![
                    (Usage::Zero, Term::type_u(0)),
                    (Usage::Zero, Term::type_u(0)),
                    (Usage::Zero, Term::type_u(0)),
                    (Usage::Zero, Term::type_u(0)),
                ],
                vec![
                    CtorDecl {
                        name: "C0".into(),
                        fields: vec![(
                            Usage::Zero,
                            Term::arrow(Usage::Many, Term::Var(3), false_prop.clone()),
                        )],
                        ret_indices: vec![],
                    },
                    CtorDecl {
                        name: "C1".into(),
                        fields: vec![
                            (Usage::Many, Term::Var(1)),
                            (
                                Usage::One,
                                Term::sigma(
                                    Usage::Zero,
                                    Term::type_u(0),
                                    Term::DataTy {
                                        name: "Swap".into(),
                                        args: vec![
                                            Term::Var(4),
                                            Term::Var(3),
                                            Term::Var(2),
                                            Term::Var(0),
                                        ],
                                    },
                                ),
                            ),
                        ],
                        ret_indices: vec![],
                    },
                ],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let bad = env.register_inductive_with_mode(
                "Bad",
                vec![],
                vec![CtorDecl {
                    name: "MkBad".into(),
                    fields: vec![(
                        Usage::One,
                        Term::DataTy {
                            name: "Swap".into(),
                            args: vec![
                                Term::UnitTy,
                                Term::DataTy {
                                    name: "Bad".into(),
                                    args: vec![],
                                },
                                Term::UnitTy,
                                Term::DataTy {
                                    name: "Empty".into(),
                                    args: vec![],
                                },
                            ],
                        },
                    )],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            );
            assert!(
                !env.get_inductive("Swap").unwrap().param_strictly_positive[1],
                "R2-S1-01: rotated Swap parameter B under Sigma binder must have psp[1] == false"
            );
            assert!(
                bad.is_err(),
                "R2-S1-01: rotated Swap parameter under binder must NOT be strictly positive"
            );
        }

        // ------------------------------------------------------------------
        // R2-S1-02: register_inductive_group fixed-point cap & iter==0 break!
        // ------------------------------------------------------------------
        {
            // (a) 2-type mutual group rotating 5 params takes > g_len + 1 iterations!
            let mut env = Env::new();
            env.register_inductive("Empty", vec![], vec![]).unwrap();
            let ten_params = vec![(Usage::Zero, Term::type_u(0)); 10];
            let a_spec: crate::check::InductiveSpec = (
                "A".into(),
                ten_params.clone(),
                vec![CtorDecl {
                    name: "MkA".into(),
                    fields: vec![(
                        Usage::Many,
                        Term::DataTy {
                            name: "B".into(),
                            args: vec![
                                Term::Var(8),
                                Term::Var(7),
                                Term::Var(6),
                                Term::Var(5),
                                Term::UnitTy,
                                Term::Var(3),
                                Term::Var(2),
                                Term::Var(1),
                                Term::Var(0),
                                Term::DataTy {
                                    name: "Empty".into(),
                                    args: vec![],
                                },
                            ],
                        },
                    )],
                    ret_indices: vec![],
                }],
                ResourceMode::UNRESTRICTED,
            )
                .into();
            let b_spec: crate::check::InductiveSpec = (
                "B".into(),
                ten_params,
                vec![
                    CtorDecl {
                        name: "BBase".into(),
                        fields: vec![(
                            Usage::Zero,
                            Term::arrow(Usage::Many, Term::Var(9), false_prop.clone()),
                        )],
                        ret_indices: vec![],
                    },
                    CtorDecl {
                        name: "BStep".into(),
                        fields: vec![
                            (Usage::Many, Term::Var(4)),
                            (
                                Usage::Many,
                                Term::DataTy {
                                    name: "A".into(),
                                    args: (1..11).rev().map(Term::Var).collect(),
                                },
                            ),
                        ],
                        ret_indices: vec![],
                    },
                ],
                ResourceMode::UNRESTRICTED,
            )
                .into();
            env.register_inductive_group(vec![a_spec, b_spec]).unwrap();
            assert!(
                !env.get_inductive("B").unwrap().param_strictly_positive[4],
                "R2-S1-02a: B.psp[4] must converge to false across 5 rotations"
            );

            // (b) iter == 0 early break with forward reference to populated ctors!
            let mut env2 = Env::new();
            env2.register_inductive_with_mode(
                "UniqTok",
                vec![],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::UNIQUE,
            )
            .unwrap();
            let fwd_bad = env2.register_inductive_group(vec![
                (
                    "WrapA".into(),
                    vec![],
                    vec![CtorDecl {
                        name: "MkA".into(),
                        fields: vec![(
                            Usage::Many,
                            Term::DataTy {
                                name: "BoxB".into(),
                                args: vec![Term::DataTy {
                                    name: "UniqTok".into(),
                                    args: vec![],
                                }],
                            },
                        )],
                        ret_indices: vec![],
                    }],
                    ResourceMode::UNRESTRICTED,
                ),
                (
                    "BoxB".into(),
                    vec![(Usage::Zero, Term::type_u(0))],
                    vec![CtorDecl {
                        name: "MkB".into(),
                        fields: vec![(Usage::Many, Term::Var(0))],
                        ret_indices: vec![],
                    }],
                    ResourceMode::UNRESTRICTED,
                ),
            ]);
            assert!(
                fwd_bad.is_err(),
                "R2-S1-02b: forward reference WrapA -> BoxB(UniqTok) must not bypass iter==0 check"
            );
        }

        // ------------------------------------------------------------------
        // R2-S1-03: Overwriting existing inductives in Env must be rejected!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive(
                "A",
                vec![],
                vec![CtorDecl {
                    name: "MkA".into(),
                    fields: vec![(Usage::Many, Term::UnitTy)],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            env.register_inductive(
                "B",
                vec![],
                vec![CtorDecl {
                    name: "MkB".into(),
                    fields: vec![(
                        Usage::Zero,
                        Term::arrow(
                            Usage::Many,
                            Term::DataTy {
                                name: "A".into(),
                                args: vec![],
                            },
                            false_prop.clone(),
                        ),
                    )],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            let overwrite = env.register_inductive(
                "A",
                vec![],
                vec![CtorDecl {
                    name: "MkA".into(),
                    fields: vec![(
                        Usage::Many,
                        Term::DataTy {
                            name: "B".into(),
                            args: vec![],
                        },
                    )],
                    ret_indices: vec![],
                }],
            );
            assert!(
                overwrite.is_err(),
                "R2-S1-03: overwriting already-registered inductive A must be rejected"
            );
        }

        // ------------------------------------------------------------------
        // R2-S1-04 & R2-S1-05 & R2-S1-06: Substructural polymorphism,
        // non-Zero Sigma, Cursor LetPair/Proj, Let/Pair/HK BorrowTy & closure
        // smuggling, whnf fuel exhaustion, and nested DataTy validation!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive_with_mode(
                "UniqTok",
                vec![],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::UNIQUE,
            )
            .unwrap();
            let uniq_ty = Term::DataTy {
                name: "UniqTok".into(),
                args: vec![],
            };
            let mk_uniq = Term::Ctor {
                data_name: "UniqTok".into(),
                ctor_idx: 0,
                type_args: vec![],
                fields: vec![],
            };
            env.insert_opaque(
                GlobalKey::slot("Cursor"),
                Term::val_sort(0, ResourceMode::LINEAR),
            );
            let cursor_ty = Term::slot("Cursor");
            env.insert_opaque(
                GlobalKey::slot("mk_cursor"),
                Term::arrow(Usage::Many, Term::UnitTy, cursor_ty.clone()),
            );
            env.insert_opaque(
                GlobalKey::slot("concat_c"),
                Term::arrow(
                    Usage::One,
                    cursor_ty.clone(),
                    Term::arrow(Usage::One, cursor_ty.clone(), cursor_ty.clone()),
                ),
            );
            env.insert_opaque(
                GlobalKey::slot("drop_uniq"),
                Term::arrow(Usage::One, uniq_ty.clone(), Term::UnitTy),
            );
            env.insert_opaque(
                GlobalKey::slot("read_uniq"),
                Term::arrow(
                    Usage::Many,
                    Term::borrow_ty(uniq_ty.clone()),
                    u64_ty.clone(),
                ),
            );

            // R2-S1-04 (1): Polymorphic Let duplicating UniqTok
            reg_rec(&mut env, "Pair2", &[Sort::TYPE0, Sort::TYPE0]);
            let dup_poly = Term::lam(
                Usage::Zero,
                Term::type_u(0),
                Term::lam(
                    Usage::Many,
                    Term::arrow(Usage::Many, Term::UnitTy, Term::Var(0)),
                    Term::let_in(
                        Usage::Many,
                        Term::Var(1),
                        Term::app(Term::Var(0), Term::UnitVal),
                        rec_val(
                            "Pair2",
                            vec![Term::Var(2), Term::Var(2)],
                            vec![Term::Var(0), Term::Var(0)],
                        ),
                    ),
                ),
            );
            let dup_uniq_exploit = Term::app(
                Term::app(dup_poly, uniq_ty.clone()),
                Term::lam(Usage::Many, Term::UnitTy, mk_uniq.clone()),
            );
            assert!(
                infer_closed(&env, &dup_uniq_exploit).is_err(),
                "R2-S1-04(1): polymorphic dup applied to UniqTok must be rejected"
            );

            // R2-S1-04 (2): Sigma(Many, Type 0, Var 0) duplicating UniqTok
            let sig_many_dup = Term::let_pair(
                Term::pair(
                    Usage::Many,
                    uniq_ty.clone(),
                    mk_uniq.clone(),
                    Term::sigma(Usage::Many, Term::type_u(0), Term::Var(0)),
                ),
                rec_val(
                    "Pair2",
                    vec![Term::Var(1), Term::Var(1)],
                    vec![Term::Var(0), Term::Var(0)],
                ),
            );
            assert!(
                infer_closed(&env, &sig_many_dup).is_err(),
                "R2-S1-04(2): Sigma(Many, Type 0, Var 0) must not duplicate UniqTok"
            );

            // R2-S1-04 (3): Opaque Cursor duplicated via LetPair & dropped via Proj
            let lp_cursor_dup = Term::let_pair(
                Term::pair(
                    Usage::Many,
                    Term::UnitVal,
                    Term::app(Term::slot("mk_cursor"), Term::UnitVal),
                    Term::sigma(Usage::Many, Term::UnitTy, cursor_ty.clone()),
                ),
                Term::app(
                    Term::app(Term::slot("concat_c"), Term::Var(0)),
                    Term::Var(0),
                ),
            );
            assert!(
                infer_closed(&env, &lp_cursor_dup).is_err(),
                "R2-S1-04(3a): LetPair must not alias opaque Cursor from closed producer"
            );
            reg_rec(
                &mut env,
                "RecUL",
                &[Sort::TYPE0, Sort::Val(0, ResourceMode::LINEAR)],
            );
            let proj_cursor_drop = rec_proj(
                rec_val(
                    "RecUL",
                    vec![Term::UnitTy, cursor_ty.clone()],
                    vec![
                        Term::UnitVal,
                        Term::app(Term::slot("mk_cursor"), Term::UnitVal),
                    ],
                ),
                2,
                0,
                Term::UnitTy,
            );
            assert!(
                infer_closed(&env, &proj_cursor_drop).is_err(),
                "R2-S1-04(3b): Proj must not drop opaque Cursor from closed producer"
            );

            // R2-S1-05 (1): Term::Let smuggling BorrowTy out of Borrow & closure into Box1
            reg_rec(&mut env, "Box1", &[Sort::TYPE0]);
            let let_closure = Term::app(
                Term::let_in(
                    Usage::Zero,
                    Term::type_u(0),
                    Term::arrow(Usage::Many, u64_ty.clone(), u64_ty.clone()),
                    Term::lam(
                        Usage::Many,
                        Term::Var(0),
                        rec_val("Box1", vec![Term::Var(1)], vec![Term::Var(0)]),
                    ),
                ),
                Term::lam(Usage::Many, u64_ty.clone(), Term::Var(0)),
            );
            assert!(
                infer_closed(&env, &let_closure).is_err(),
                "R2-S1-05(1a): Term::Let must not smuggle first-class closure into RecordVal"
            );
            let let_borrow_id = Term::let_in(
                Usage::Zero,
                Term::type_u(0),
                Term::borrow_ty(uniq_ty.clone()),
                Term::lam(Usage::Many, Term::Var(0), Term::Var(0)),
            );
            assert!(
                infer_closed(&env, &let_borrow_id).is_err(),
                "R2-S1-05(1b): Term::Let must not bind BorrowTy as a Type 0 variable"
            );

            // R2-S1-05 (2): Non-Zero Pair smuggling closure
            let pair_closure = Term::pair(
                Usage::Many,
                Term::arrow(Usage::Many, u64_ty.clone(), u64_ty.clone()),
                Term::lam(Usage::Many, u64_ty.clone(), Term::Var(0)),
                Term::sigma(Usage::Many, Term::type_u(0), Term::Var(0)),
            );
            assert!(
                infer_closed(&env, &pair_closure).is_err(),
                "R2-S1-05(2): Pair(Many, U64->U64, ...) must not smuggle first-class closure"
            );

            // R2-S1-05 (3): Higher-kinded Bool -> Type 0 smuggling BorrowTy & closure
            let hk_bor = Term::app(
                Term::lam(
                    Usage::Zero,
                    Term::arrow(Usage::Many, Term::BoolTy, Term::type_u(0)),
                    Term::lam(
                        Usage::Many,
                        Term::app(Term::Var(0), Term::BoolVal(true)),
                        Term::Var(0),
                    ),
                ),
                Term::lam(Usage::Many, Term::BoolTy, Term::borrow_ty(uniq_ty.clone())),
            );
            assert!(
                infer_closed(&env, &hk_bor).is_err(),
                "R2-S1-05(3): Higher-kinded Bool -> Type 0 must not smuggle BorrowTy"
            );

            // R2-S1-06: Nested DataTy validation (Outer -> Maybe (U64 -> U64) & OuterLin -> Maybe UniqTok)
            env.register_inductive(
                "Maybe",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![
                    CtorDecl {
                        name: "None".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    },
                    CtorDecl {
                        name: "Some".into(),
                        fields: vec![(Usage::Many, Term::Var(0))],
                        ret_indices: vec![],
                    },
                ],
            )
            .unwrap();
            env.register_inductive(
                "Outer",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![
                    CtorDecl {
                        name: "Empty".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    },
                    CtorDecl {
                        name: "Wrap".into(),
                        fields: vec![(
                            Usage::Many,
                            Term::DataTy {
                                name: "Maybe".into(),
                                args: vec![Term::Var(0)],
                            },
                        )],
                        ret_indices: vec![],
                    },
                ],
            )
            .unwrap();
            env.register_inductive_with_mode(
                "OuterLin",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![
                    CtorDecl {
                        name: "Empty".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    },
                    CtorDecl {
                        name: "Wrap".into(),
                        fields: vec![(
                            Usage::One,
                            Term::DataTy {
                                name: "Maybe".into(),
                                args: vec![Term::Var(0)],
                            },
                        )],
                        ret_indices: vec![],
                    },
                ],
                ResourceMode::LINEAR.join(ResourceMode::UNIQUE),
            )
            .unwrap();
            assert!(
                infer_closed(
                    &env,
                    &Term::DataTy {
                        name: "Outer".into(),
                        args: vec![Term::arrow(Usage::Many, u64_ty.clone(), u64_ty.clone())],
                    }
                )
                .is_err(),
                "R2-S1-06a: Outer (U64 -> U64) must be rejected"
            );
            assert!(
                infer_closed(
                    &env,
                    &Term::DataTy {
                        name: "OuterLin".into(),
                        args: vec![uniq_ty.clone()],
                    }
                )
                .is_err(),
                "R2-S1-06b: OuterLin UniqTok wrapping unrestricted Maybe must be rejected"
            );

            // R2-S1-04(5) & R2-S1-05(4): whnf fuel exhaustion must fail closed, never allow
            // Usage::Many on UniqTok or RecordTy containing U64 -> U64!
            env.insert_transparent(
                GlobalKey::slot("BurnInf"),
                Term::BoolTy,
                Term::slot("BurnInf"),
            );
            let fuel_cond = Term::slot("BurnInf");
            let fuel_uniq_lam = Term::lam(
                Usage::Many,
                Term::If {
                    cond: fuel_cond.clone().into(),
                    then_br: uniq_ty.clone().into(),
                    else_br: Term::UnitTy.into(),
                },
                Term::UnitVal,
            );
            assert!(
                infer_closed(&env, &fuel_uniq_lam).is_err(),
                "R2-S1-04(5): whnf fuel exhaustion in ensure_binding_mult must fail closed"
            );
            let fuel_rec_fn = rec_ty(
                "Box1",
                vec![Term::If {
                    cond: fuel_cond.into(),
                    then_br: Term::arrow(Usage::Many, u64_ty.clone(), u64_ty.clone()).into(),
                    else_br: Term::UnitTy.into(),
                }],
            );
            assert!(
                infer_closed(&env, &fuel_rec_fn).is_err(),
                "R2-S1-05(4): whnf fuel exhaustion in Box1 first-order check must fail closed"
            );

            // R2-S1-Low2: Cyclic transparent Env definition must return Err(ReductionFuelExhausted), not stack overflow!
            let mut cyc_env = Env::new();
            cyc_env.insert_transparent(
                GlobalKey::slot("LoopLazy"),
                Term::val_sort(0, ResourceMode::LINEAR),
                Term::lazy_ty(Term::slot("LoopLazy")),
            );
            assert!(
                infer_closed(&cyc_env, &Term::lazy_ty(Term::slot("LoopLazy"))).is_err(),
                "R2-S1-Low2: cyclic LoopLazy with WHNF sort refinement must fail closed cleanly without stack overflow"
            );
        }

        // ------------------------------------------------------------------
        // R2-S1-07 + Duplicate MatchArm: def_eq for Match uses real field types
        // and rejects bogus field_count; Match rejects duplicate ctor_idx!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive(
                "PBox",
                vec![(Usage::Zero, Term::prop())],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![(Usage::Many, Term::Var(0))],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            env.insert_opaque(GlobalKey::slot("P"), Term::prop());
            env.insert_opaque(GlobalKey::slot("p1"), Term::slot("P"));
            env.insert_opaque(
                GlobalKey::slot("F"),
                Term::arrow(Usage::Many, Term::slot("P"), Term::type_u(0)),
            );
            let pbox_p = Term::DataTy {
                name: "PBox".into(),
                args: vec![Term::slot("P")],
            };
            let m1 = Term::Match {
                motive_arity: 0,
                scrutinee: Term::Var(0).into(),
                ret_ty: Term::type_u(0).into(),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: 1,
                    body: Term::app(Term::slot("F"), Term::Var(0)),
                }],
            };
            let m2 = Term::Match {
                motive_arity: 0,
                scrutinee: Term::Var(0).into(),
                ret_ty: Term::type_u(0).into(),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: 1,
                    body: Term::app(Term::slot("F"), Term::slot("p1")),
                }],
            };
            assert!(
                def_eq_with_locals(&env, &[(Usage::Many, pbox_p.clone())], &m1, &m2).unwrap(),
                "R2-S1-07a: def_eq on Match must push real field type P for Prop irrelevance"
            );
            // Bogus huge field_count must return Ok(false) immediately, never OOM!
            let bogus_m = Term::Match {
                motive_arity: 0,
                scrutinee: Term::UnitVal.into(),
                ret_ty: Term::UnitTy.into(),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: usize::MAX,
                    body: Term::UnitVal,
                }],
            };
            assert!(
                !def_eq_with_locals(
                    &env,
                    &[],
                    &bogus_m,
                    &Term::Match {
                        motive_arity: 0,
                        scrutinee: Term::UnitVal.into(),
                        ret_ty: Term::UnitTy.into(),
                        arms: vec![MatchArm {
                            ctor_idx: 0,
                            field_count: usize::MAX,
                            body: Term::BoolVal(true),
                        }],
                    }
                )
                .unwrap(),
                "R2-S1-07b: def_eq on ill-typed Match with usize::MAX field_count must return false"
            );
            // Duplicate MatchArm ctor_idx must be rejected!
            let dup_arm = Term::lam(
                Usage::Many,
                pbox_p,
                Term::Match {
                    motive_arity: 0,
                    scrutinee: Term::Var(0).into(),
                    ret_ty: Term::UnitTy.into(),
                    arms: vec![
                        MatchArm {
                            ctor_idx: 0,
                            field_count: 1,
                            body: Term::UnitVal,
                        },
                        MatchArm {
                            ctor_idx: 0,
                            field_count: 1,
                            body: Term::UnitVal,
                        },
                    ],
                },
            );
            assert!(
                infer_closed(&env, &dup_arm).is_err(),
                "R2-S1-Low1: duplicate MatchArm ctor_idx must be rejected"
            );
        }
    }

    #[test]
    fn audit_r3_s1_ctx_leak_poscheck_typelevel_sigma_fuel_and_params() {
        let u64_ty = Term::u64_ty();
        let false_ty = Term::pi(Usage::Zero, Term::prop(), Term::Var(0));

        // ------------------------------------------------------------------
        // R3-S1-01: `push_match_arm_fields` ctx leak + swallowed `infer` in `def_eq`
        // MUST NOT prove `False = ∀ P : Prop, P`!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive_with_mode(
                "Evil",
                vec![(Usage::Zero, Term::prop()), (Usage::Zero, Term::type_u(0))],
                vec![
                    CtorDecl {
                        name: "Mk0".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    },
                    CtorDecl {
                        name: "MkEvil".into(),
                        fields: vec![
                            (Usage::Zero, Term::Var(1)),
                            (Usage::Many, Term::UnitTy),
                            (Usage::One, Term::Var(2)),
                        ],
                        ret_indices: vec![],
                    },
                ],
                ResourceMode::LINEAR,
            )
            .unwrap();

            // Build `slow_true : BoolTy` hitting `DEFAULT_FUEL = 4096` via 13 nested `Let`s!
            let b_fn = Term::arrow(Usage::Many, Term::BoolTy, Term::BoolTy);
            let mut slow_body = Term::app(Term::Var(0), Term::BoolVal(true));
            for _ in 0..12 {
                let step = Term::lam(
                    Usage::Many,
                    Term::BoolTy,
                    Term::app(Term::Var(1), Term::app(Term::Var(1), Term::Var(0))),
                );
                slow_body = Term::let_in(Usage::Many, b_fn.clone(), step, slow_body);
            }
            let f0 = Term::lam(
                Usage::Many,
                Term::BoolTy,
                Term::prim(PrimOp::BoolAnd, vec![Term::Var(0), Term::BoolVal(true)]),
            );
            let slow_true = Term::let_in(Usage::Many, b_fn, f0, slow_body);
            let slow_ty = |b: Term| Term::If {
                cond: Term::If {
                    cond: b.into(),
                    then_br: slow_true.clone().into(),
                    else_br: Term::BoolVal(true).into(),
                }
                .into(),
                then_br: Term::UnitTy.into(),
                else_br: Term::UnitTy.into(),
            };
            let m_term = |b: Term| Term::Borrow {
                target: Term::Ctor {
                    data_name: "Evil".into(),
                    ctor_idx: 0,
                    type_args: vec![false_ty.clone(), slow_ty(b)],
                    fields: vec![],
                }
                .into(),
                obs: Term::Match {
                    motive_arity: 0,
                    scrutinee: Term::Var(0).into(),
                    ret_ty: Term::UnitTy.into(),
                    arms: vec![
                        MatchArm {
                            ctor_idx: 0,
                            field_count: 0,
                            body: Term::UnitVal,
                        },
                        MatchArm {
                            ctor_idx: 1,
                            field_count: 3,
                            body: Term::UnitVal,
                        },
                    ],
                }
                .into(),
                cont: Term::UnitVal.into(),
            };
            let mk_eq = Term::lam(
                Usage::Many,
                Term::BoolTy,
                Term::refl(Term::UnitTy, m_term(Term::Var(0))),
            );
            let p_trigger = Term::app(mk_eq, Term::BoolVal(true));
            let evil_ty = Term::app(
                Term::lam(
                    Usage::Many,
                    Term::eq(Term::UnitTy, Term::UnitVal, Term::UnitVal),
                    Term::UnitTy,
                ),
                p_trigger,
            );
            let exploit = Term::let_in(Usage::Many, evil_ty, Term::UnitVal, Term::Var(1));
            assert!(
                check(&env, &exploit, &false_ty).is_err(),
                "R3-S1-01: push_match_arm_fields ctx leak MUST NOT prove False!"
            );
        }

        // ------------------------------------------------------------------
        // R3-S1-02: Non-positive inductive via stuck `LetPair` in `PosCheck::strictly_pos`!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            let sig_ty = Term::sigma(Usage::Zero, Term::type_u(0), Term::UnitTy);
            let bad_true = Term::DataTy {
                name: "Bad".into(),
                args: vec![Term::BoolVal(true)],
            };
            let fty = Term::let_pair(
                Term::If {
                    cond: Term::Var(0).into(),
                    then_br: Term::pair(Usage::Zero, bad_true, Term::UnitVal, sig_ty.clone())
                        .into(),
                    else_br: Term::pair(Usage::Zero, Term::UnitTy, Term::UnitVal, sig_ty).into(),
                },
                Term::pi(Usage::Many, Term::Var(1), false_ty.clone()),
            );
            assert!(
                env.register_inductive(
                    "Bad",
                    vec![(Usage::Zero, Term::BoolTy)],
                    vec![CtorDecl {
                        name: "Mk".into(),
                        fields: vec![(Usage::Zero, fty)],
                        ret_indices: vec![]
                    }],
                )
                .is_err(),
                "R3-S1-02a: stuck LetPair hiding negative self-occurrence MUST be rejected by strictly_pos"
            );

            // R3-S1-02b: stuck Match hiding negative param occurrence in `Wrap`!
            env.register_inductive(
                "BoxT",
                vec![],
                vec![CtorDecl {
                    name: "MkBox".into(),
                    fields: vec![(Usage::Zero, Term::type_u(0))],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            let box_ty = Term::DataTy {
                name: "BoxT".into(),
                args: vec![],
            };
            env.register_inductive(
                "Wrap",
                vec![(Usage::Zero, box_ty)],
                vec![CtorDecl {
                    name: "MkWrap".into(),
                    fields: vec![(
                        Usage::Zero,
                        Term::Match {
                            motive_arity: 0,
                            scrutinee: Term::Var(0).into(),
                            ret_ty: Term::prop().into(),
                            arms: vec![MatchArm {
                                ctor_idx: 0,
                                field_count: 1,
                                body: Term::pi(Usage::Many, Term::Var(0), false_ty.clone()),
                            }],
                        },
                    )],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            assert!(
                !env.get_inductive("Wrap").unwrap().param_strictly_positive[0],
                "R3-S1-02b: Wrap's parameter used contravariantly via stuck Match MUST NOT be marked strictly positive"
            );
        }

        // ------------------------------------------------------------------
        // R3-S1-03: `LetPair`/`Match` in `check_type_level_term` & type-level Pair/Ctor smuggling!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive_with_mode(
                "Uniq",
                vec![],
                vec![CtorDecl {
                    name: "MkUniq".into(),
                    fields: vec![(Usage::Many, u64_ty.clone())],
                    ret_indices: vec![],
                }],
                ResourceMode::UNIQUE,
            )
            .unwrap();
            let uniq_ty = Term::DataTy {
                name: "Uniq".into(),
                args: vec![],
            };
            let pair_sig = Term::sigma(Usage::Many, Term::UnitTy, Term::type_u(0));
            let p_uniq = Term::pair(Usage::Many, Term::UnitVal, uniq_ty.clone(), pair_sig);
            let t_uniq = Term::let_pair(
                Term::If {
                    cond: Term::Var(0).into(),
                    then_br: p_uniq.clone().into(),
                    else_br: p_uniq.into(),
                },
                Term::Var(0),
            );
            let dup_from_prod = Term::lam(
                Usage::Zero,
                Term::type_u(0),
                Term::lam(
                    Usage::Many,
                    Term::arrow(Usage::Many, Term::UnitTy, Term::Var(1)),
                    Term::let_in(
                        Usage::Many,
                        Term::Var(1),
                        Term::app(Term::Var(0), Term::UnitVal),
                        Term::pair(
                            Usage::One,
                            Term::Var(0),
                            Term::Var(0),
                            Term::sigma(Usage::One, Term::Var(2), Term::Var(3)),
                        ),
                    ),
                ),
            );
            let smuggle_dup = Term::app(
                Term::app(
                    Term::lam(Usage::Many, Term::BoolTy, Term::app(dup_from_prod, t_uniq)),
                    Term::BoolVal(true),
                ),
                Term::lam(
                    Usage::Many,
                    Term::UnitTy,
                    Term::Ctor {
                        data_name: "Uniq".into(),
                        ctor_idx: 0,
                        type_args: vec![],
                        fields: vec![Term::u64_val(42)],
                    },
                ),
            );
            assert!(
                infer_closed(&env, &smuggle_dup).is_err(),
                "R3-S1-03a: LetPair-wrapped type-level Pair MUST NOT duplicate :unique resource"
            );

            // R3-S1-03b: BorrowTy(Uniq) UAF via `Hold (Pair(Many, UnitVal, BorrowTy(Uniq), ...))`!
            let pair_sig2 = Term::sigma(Usage::Many, Term::UnitTy, Term::type_u(0));
            env.register_inductive_with_mode(
                "Hold",
                vec![(Usage::Many, pair_sig2.clone())],
                vec![CtorDecl {
                    name: "MkHold".into(),
                    fields: vec![(Usage::One, Term::let_pair(Term::Var(0), Term::Var(0)))],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let p_bor = Term::pair(
                Usage::Many,
                Term::UnitVal,
                Term::borrow_ty(uniq_ty.clone()),
                pair_sig2.clone(),
            );
            let t_bor = Term::let_pair(
                Term::If {
                    cond: Term::Var(0).into(),
                    then_br: p_bor.clone().into(),
                    else_br: p_bor.into(),
                },
                Term::Var(0),
            );
            let wrap_p = Term::lam(
                Usage::Zero,
                Term::type_u(0),
                Term::lam(
                    Usage::One,
                    Term::Var(0),
                    Term::Ctor {
                        data_name: "Hold".into(),
                        ctor_idx: 0,
                        type_args: vec![Term::pair(
                            Usage::Many,
                            Term::UnitVal,
                            Term::Var(1),
                            pair_sig2,
                        )],
                        fields: vec![Term::Var(0)],
                    },
                ),
            );
            let wrap_bor = Term::lam(Usage::Many, Term::BoolTy, Term::app(wrap_p, t_bor));
            let drop_u = Term::lam(
                Usage::One,
                uniq_ty.clone(),
                Term::Match {
                    motive_arity: 0,
                    scrutinee: Term::Var(0).into(),
                    ret_ty: Term::UnitTy.into(),
                    arms: vec![MatchArm {
                        ctor_idx: 0,
                        field_count: 1,
                        body: Term::UnitVal,
                    }],
                },
            );
            let read_bor_u = Term::lam(
                Usage::Many,
                Term::borrow_ty(uniq_ty.clone()),
                Term::Match {
                    motive_arity: 0,
                    scrutinee: Term::Var(0).into(),
                    ret_ty: u64_ty.clone().into(),
                    arms: vec![MatchArm {
                        ctor_idx: 0,
                        field_count: 1,
                        body: Term::Var(0),
                    }],
                },
            );
            let uaf = Term::lam(
                Usage::One,
                uniq_ty,
                Term::borrow(
                    Term::Var(0),
                    Term::app(Term::app(wrap_bor, Term::BoolVal(true)), Term::Var(0)),
                    Term::let_in(
                        Usage::Many,
                        Term::UnitTy,
                        Term::app(drop_u, Term::Var(1)),
                        Term::Match {
                            motive_arity: 0,
                            scrutinee: Term::Var(1).into(),
                            ret_ty: u64_ty.clone().into(),
                            arms: vec![MatchArm {
                                ctor_idx: 0,
                                field_count: 1,
                                body: Term::app(read_bor_u, Term::Var(0)),
                            }],
                        },
                    ),
                ),
            );
            assert!(
                infer_closed(&env, &uaf).is_err(),
                "R3-S1-03b: BorrowTy(Uniq) MUST NOT escape through Hold(Pair(...)) for UAF"
            );
        }

        // ------------------------------------------------------------------
        // R3-S1-04: `Sigma` re-validation in `Pair`, `LetPair`, and `validate_nested_data_tys`!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive_with_mode(
                "Uniq",
                vec![],
                vec![CtorDecl {
                    name: "MkUniq".into(),
                    fields: vec![(Usage::Many, u64_ty.clone())],
                    ret_indices: vec![],
                }],
                ResourceMode::UNIQUE,
            )
            .unwrap();
            env.register_inductive(
                "BoxT",
                vec![],
                vec![CtorDecl {
                    name: "MkBox".into(),
                    fields: vec![(Usage::Zero, Term::type_u(0))],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            let uniq_ty = Term::DataTy {
                name: "Uniq".into(),
                args: vec![],
            };
            let sigma_ty = Term::Match {
                motive_arity: 0,
                scrutinee: Term::Ctor {
                    data_name: "BoxT".into(),
                    ctor_idx: 0,
                    type_args: vec![],
                    fields: vec![uniq_ty.clone()],
                }
                .into(),
                ret_ty: Term::type_u(0).into(),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: 1,
                    body: Term::sigma(Usage::Many, Term::Var(0), Term::UnitTy),
                }],
            };
            let p = Term::pair(
                Usage::Many,
                Term::Ctor {
                    data_name: "Uniq".into(),
                    ctor_idx: 0,
                    type_args: vec![],
                    fields: vec![Term::u64_val(42)],
                },
                Term::UnitVal,
                sigma_ty,
            );
            let drop_uniq = Term::let_pair(p, Term::UnitVal);
            assert!(
                infer_closed(&env, &drop_uniq).is_err(),
                "R3-S1-04a: Pair/LetPair must re-validate unfolded Sigma(Many, Uniq, UnitTy)"
            );

            // Via `PairBox (A : Type 0) : LINEAR = MkPairBox (One, Sigma(Many, A, UnitTy))`!
            env.register_inductive_with_mode(
                "PairBox",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![CtorDecl {
                    name: "MkPairBox".into(),
                    fields: vec![(
                        Usage::One,
                        Term::sigma(Usage::Many, Term::Var(0), Term::UnitTy),
                    )],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let bad_pairbox_drop = Term::lam(
                Usage::One,
                Term::DataTy {
                    name: "PairBox".into(),
                    args: vec![uniq_ty],
                },
                Term::Match {
                    motive_arity: 0,
                    scrutinee: Term::Var(0).into(),
                    ret_ty: Term::UnitTy.into(),
                    arms: vec![MatchArm {
                        ctor_idx: 0,
                        field_count: 1,
                        body: Term::let_pair(Term::Var(0), Term::UnitVal),
                    }],
                },
            );
            assert!(
                infer_closed(&env, &bad_pairbox_drop).is_err(),
                "R3-S1-04b: validate_nested_data_tys must reject PairBox Uniq containing Sigma(Many, Uniq, Unit)"
            );
        }

        // ------------------------------------------------------------------
        // R3-S1-06: `register_inductive_group` must re-validate `params` after convergence!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            let group = vec![
                (
                    "A".to_string(),
                    vec![(
                        Usage::Zero,
                        Term::eq(
                            Term::type_u(0),
                            Term::DataTy {
                                name: "B".into(),
                                args: vec![],
                            },
                            Term::UnitTy,
                        ),
                    )],
                    vec![CtorDecl {
                        name: "MkA".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    }],
                    ResourceMode::UNRESTRICTED,
                ),
                (
                    "B".to_string(),
                    vec![],
                    vec![CtorDecl {
                        name: "MkB".into(),
                        fields: vec![(Usage::Zero, Term::type_u(0))],
                        ret_indices: vec![],
                    }],
                    ResourceMode::UNRESTRICTED,
                ),
            ];
            assert!(
                env.register_inductive_group(group).is_err(),
                "R3-S1-06: register_inductive_group must re-check A's params after B.level converges to 1"
            );
        }

        // ------------------------------------------------------------------
        // R3-S1-05: Shared mutable fuel bounds binary-branching `Rec` & 28-level `Let` OOM!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive(
                "Nat",
                vec![],
                vec![
                    CtorDecl {
                        name: "Z".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    },
                    CtorDecl {
                        name: "S".into(),
                        fields: vec![(
                            Usage::Many,
                            Term::DataTy {
                                name: "Nat".into(),
                                args: vec![],
                            },
                        )],
                        ret_indices: vec![],
                    },
                ],
            )
            .unwrap();
            let nat_ty = Term::DataTy {
                name: "Nat".into(),
                args: vec![],
            };
            let mut nat40 = Term::Ctor {
                data_name: "Nat".into(),
                ctor_idx: 0,
                type_args: vec![],
                fields: vec![],
            };
            for _ in 0..40 {
                nat40 = Term::Ctor {
                    data_name: "Nat".into(),
                    ctor_idx: 1,
                    type_args: vec![],
                    fields: vec![nat40],
                };
            }
            let blowup = Term::Rec {
                index_params: vec![],
                mult: Usage::Many,
                arg_ty: nat_ty.into(),
                ret_ty: Term::BoolTy.into(),
                body: Term::Match {
                    motive_arity: 0,
                    scrutinee: Term::Var(0).into(),
                    ret_ty: Term::BoolTy.into(),
                    arms: vec![
                        MatchArm {
                            ctor_idx: 0,
                            field_count: 0,
                            body: Term::BoolVal(true),
                        },
                        MatchArm {
                            ctor_idx: 1,
                            field_count: 1,
                            body: Term::prim(
                                PrimOp::BoolAnd,
                                vec![
                                    Term::app(Term::Var(2), Term::Var(0)),
                                    Term::app(Term::Var(2), Term::Var(0)),
                                ],
                            ),
                        },
                    ],
                }
                .into(),
            };
            let t0 = std::time::Instant::now();
            assert!(
                matches!(
                    whnf(&env, &Term::app(blowup, nat40), 4096),
                    Err(KernelError::ReductionFuelExhausted)
                ),
                "R3-S1-05a: binary-branching Rec on nat40 must exhaust shared fuel immediately"
            );
            assert!(
                t0.elapsed().as_millis() < 1500,
                "R3-S1-05a: shared fuel check took {:?}",
                t0.elapsed()
            );

            // 28 nested Lets doubling AST via `body_ty.subst_top(val)` must return ReductionFuelExhausted, never OOM!
            let mut oom_let = Term::refl(Term::type_u(0), Term::Var(0));
            for _ in 0..28 {
                oom_let = Term::let_in(
                    Usage::Zero,
                    Term::type_u(0),
                    Term::sigma(Usage::Many, Term::Var(0), Term::Var(1)),
                    oom_let,
                );
            }
            oom_let = Term::let_in(Usage::Zero, Term::type_u(0), Term::UnitTy, oom_let);
            assert!(
                matches!(
                    infer_closed(&env, &oom_let),
                    Err(KernelError::ReductionFuelExhausted)
                ),
                "R3-S1-05b: 28-level AST-doubling Let must hit subst_top_bounded without OOM"
            );
        }
    }

    #[test]
    fn audit_r4_s1_typehas_pi_depth_defeq_fuel_subst_and_overflow() {
        let u64_ty = Term::u64_ty();

        // ------------------------------------------------------------------
        // R4-S1-01: `type_has_rec` MUST check `pi = true` on `DataTy` and stuck
        //           eliminators (`If`/`Match`/`LetPair`), blocking closure escape & UAF!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            let fn_ty = Term::arrow(Usage::Many, u64_ty.clone(), u64_ty.clone());
            let field_ty = Term::If {
                cond: Term::Var(0).into(),
                then_br: fn_ty.clone().into(),
                else_br: Term::UnitTy.into(),
            };
            assert!(
                env.register_inductive_with_mode(
                    "FunBox",
                    vec![(Usage::Zero, Term::BoolTy)],
                    vec![CtorDecl {
                        name: "MkFunBox".into(),
                        fields: vec![(Usage::One, field_ty.clone())],
                        ret_indices: vec![]
                    }],
                    ResourceMode::LINEAR,
                )
                .is_err(),
                "R4-S1-01a: FunBox hiding Pi inside If branch must be rejected at registration"
            );
            // Also Sigma(Many, BoolTy, If(Var(0), U64 -> U64, UnitTy)) must be rejected!
            let bad_sig = Term::sigma(Usage::Many, Term::BoolTy, field_ty);
            assert!(
                infer_closed(&env, &bad_sig).is_err(),
                "R4-S1-01b: Sigma hiding Pi inside stuck If branch must be rejected"
            );
        }

        // ------------------------------------------------------------------
        // R4-S1-02: `check_type_level_sub` MUST fail closed when `infer` hits
        //           `MAX_INFER_DEPTH` (must NOT duplicate `:unique` resource)!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive_with_mode(
                "Uniq",
                vec![],
                vec![CtorDecl {
                    name: "MkUniq".into(),
                    fields: vec![(Usage::Many, u64_ty.clone())],
                    ret_indices: vec![],
                }],
                ResourceMode::UNIQUE,
            )
            .unwrap();
            env.register_inductive(
                "Nat",
                vec![],
                vec![
                    CtorDecl {
                        name: "Z".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    },
                    CtorDecl {
                        name: "S".into(),
                        fields: vec![(
                            Usage::Many,
                            Term::DataTy {
                                name: "Nat".into(),
                                args: vec![],
                            },
                        )],
                        ret_indices: vec![],
                    },
                ],
            )
            .unwrap();
            let uniq_ty = Term::DataTy {
                name: "Uniq".into(),
                args: vec![],
            };
            let nat_ty = Term::DataTy {
                name: "Nat".into(),
                args: vec![],
            };
            let z_val = Term::Ctor {
                data_name: "Nat".into(),
                ctor_idx: 0,
                type_args: vec![],
                fields: vec![],
            };
            let s_val = |n: Term| Term::Ctor {
                data_name: "Nat".into(),
                ctor_idx: 1,
                type_args: vec![],
                fields: vec![n],
            };
            let nat_to_nat = Term::arrow(Usage::Many, nat_ty.clone(), nat_ty.clone());
            let double_into = Term::Rec {
                index_params: vec![],
                mult: Usage::Many,
                arg_ty: nat_ty.clone().into(),
                ret_ty: nat_to_nat.clone().into(),
                body: Term::Match {
                    motive_arity: 0,
                    scrutinee: Term::Var(0).into(),
                    ret_ty: nat_to_nat.into(),
                    arms: vec![
                        MatchArm {
                            ctor_idx: 0,
                            field_count: 0,
                            body: Term::lam(Usage::Many, nat_ty.clone(), Term::Var(0)),
                        },
                        MatchArm {
                            ctor_idx: 1,
                            field_count: 1,
                            body: Term::lam(
                                Usage::Many,
                                nat_ty.clone(),
                                Term::app(
                                    Term::app(Term::Var(3), Term::Var(1)),
                                    s_val(s_val(Term::Var(0))),
                                ),
                            ),
                        },
                    ],
                }
                .into(),
            };
            let dbl = |x: Term| Term::app(Term::app(double_into.clone(), x), z_val.clone());
            let n9 = (0..9).fold(z_val.clone(), |acc, _| s_val(acc));
            let n144 = dbl(dbl(dbl(dbl(n9))));
            let wrap = Term::Rec {
                index_params: vec![],
                mult: Usage::Many,
                arg_ty: nat_ty.clone().into(),
                ret_ty: Term::type_u(0).into(),
                body: Term::Match {
                    motive_arity: 0,
                    scrutinee: Term::Var(0).into(),
                    ret_ty: Term::type_u(0).into(),
                    arms: vec![
                        MatchArm {
                            ctor_idx: 0,
                            field_count: 0,
                            body: uniq_ty.clone(),
                        },
                        MatchArm {
                            ctor_idx: 1,
                            field_count: 1,
                            body: Term::If {
                                cond: Term::Var(3).into(),
                                then_br: Term::app(Term::Var(2), Term::Var(0)).into(),
                                else_br: Term::UnitTy.into(),
                            },
                        },
                    ],
                }
                .into(),
            };
            let dup_from_prod = Term::lam(
                Usage::Zero,
                Term::type_u(0),
                Term::lam(
                    Usage::One,
                    Term::arrow(Usage::Many, Term::UnitTy, Term::Var(0)),
                    Term::let_in(
                        Usage::Many,
                        Term::Var(1),
                        Term::app(Term::Var(0), Term::UnitVal),
                        Term::pair(
                            Usage::One,
                            Term::Var(0),
                            Term::Var(0),
                            Term::sigma(Usage::One, Term::Var(2), Term::Var(3)),
                        ),
                    ),
                ),
            );
            let dup_uniq = Term::lam(
                Usage::One,
                uniq_ty.clone(),
                Term::app(
                    Term::app(
                        Term::lam(
                            Usage::Many,
                            Term::BoolTy,
                            Term::app(dup_from_prod, Term::app(wrap, n144)),
                        ),
                        Term::BoolVal(true),
                    ),
                    Term::lam(Usage::Many, Term::UnitTy, Term::Var(1)),
                ),
            );
            assert!(
                check(
                    &env,
                    &dup_uniq,
                    &Term::arrow(
                        Usage::One,
                        uniq_ty.clone(),
                        Term::sigma(Usage::One, uniq_ty.clone(), uniq_ty),
                    ),
                )
                .is_err(),
                "R4-S1-02: check_type_level_sub hitting MAX_INFER_DEPTH must fail closed, not duplicate :unique!"
            );
        }

        // ------------------------------------------------------------------
        // R4-S1-03: 20-nested `Refl` term must NOT trigger 5^20 `def_eq` DoS!
        // ------------------------------------------------------------------
        {
            let env = Env::new();
            let f = Term::lam(
                Usage::Zero,
                Term::eq(u64_ty.clone(), Term::u64_val(0), Term::u64_val(0)),
                Term::u64_val(0),
            );
            let mut x = Term::u64_val(0);
            for _ in 0..20 {
                x = Term::app(f.clone(), Term::refl(u64_ty.clone(), x));
            }
            let t0 = std::time::Instant::now();
            let res = infer_closed(&env, &x);
            assert!(
                res.is_ok(),
                "R4-S1-03: valid 20-nested Refl term must check"
            );
            assert!(
                t0.elapsed().as_millis() < 200,
                "R4-S1-03: 20-nested Refl term must not trigger exponential def_eq, took {:?}",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R4-S1-04: Non-uniform polymorphic recursion `Grow16` MUST check in O(1)
        //           without exponential unrolling/OOM (and remain non-flat), while
        //           negative nested `GrowBad` is rejected by positivity & sorts!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            reg_rec(&mut env, "Tuple16", &[Sort::TYPE0; 16]);
            let rec16 = rec_ty("Tuple16", vec![Term::Var(0); 16]);
            env.register_inductive(
                "Grow16",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![CtorDecl {
                    name: "MkGrow".into(),
                    fields: vec![(
                        Usage::Many,
                        Term::DataTy {
                            name: "Grow16".into(),
                            args: vec![rec16],
                        },
                    )],
                    ret_indices: vec![],
                }],
            )
            .expect("R4-S1-04a: strictly-positive nested Grow16 checks in O(1) without OOM");
            assert!(!is_flat_type(
                &env,
                &Term::DataTy {
                    name: "Grow16".into(),
                    args: vec![Term::u64_ty()],
                }
            ));
            let neg_res = env.register_inductive(
                "GrowBad",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![CtorDecl {
                    name: "MkBad".into(),
                    fields: vec![(
                        Usage::Many,
                        Term::DataTy {
                            name: "GrowBad".into(),
                            args: vec![Term::arrow(Usage::Many, Term::Var(0), Term::u64_ty())],
                        },
                    )],
                    ret_indices: vec![],
                }],
            );
            assert!(
                neg_res.is_err(),
                "R4-S1-04b: negative nested GrowBad must be rejected"
            );
        }

        // ------------------------------------------------------------------
        // R4-S1-05: Large `StrVal`/`BytesVal` amplification via nested Lets must
        //           exhaust `MAX_SUBST_NODES` instead of allocating gigabytes!
        // ------------------------------------------------------------------
        {
            let mut env_amp = Env::new();
            reg_rec(&mut env_amp, "Amp16", &[Sort::TYPE0; 16]);
            reg_rec(&mut env_amp, "Amp14", &[Sort::TYPE0; 14]);
            let big = Term::StrVal("a".repeat(100_000));
            let rec_of = |name: &str, k: usize, elem_ty: Term| {
                rec_val(name, vec![elem_ty; k], vec![Term::Var(0); k])
            };
            let ty_of = |name: &str, k: usize, t: Term| rec_ty(name, vec![t; k]);
            let t1 = ty_of("Amp16", 16, Term::StrTy);
            let t2 = ty_of("Amp16", 16, t1.clone());
            let t3 = ty_of("Amp16", 16, t2.clone());
            let t4 = ty_of("Amp14", 14, t3.clone());
            let amp = Term::let_in(
                Usage::Many,
                Term::StrTy,
                big,
                Term::let_in(
                    Usage::Many,
                    t1.clone(),
                    rec_of("Amp16", 16, Term::StrTy),
                    Term::let_in(
                        Usage::Many,
                        t2.clone(),
                        rec_of("Amp16", 16, t1),
                        Term::let_in(
                            Usage::Many,
                            t3.clone(),
                            rec_of("Amp16", 16, t2),
                            Term::let_in(Usage::Many, t4, rec_of("Amp14", 14, t3), Term::Var(0)),
                        ),
                    ),
                ),
            );
            assert!(
                matches!(
                    whnf(&env_amp, &amp, 4096),
                    Err(KernelError::ReductionFuelExhausted)
                ),
                "R4-S1-05: 100KB StrVal amplification must exhaust MAX_SUBST_NODES without GB OOM"
            );
        }

        // ------------------------------------------------------------------
        // R4-S1-06: `MatchArm { field_count: usize::MAX }` must NOT overflow/panic
        //           in `term_nodes_and_var` / `whnf`!
        // ------------------------------------------------------------------
        {
            let inner = Term::Match {
                motive_arity: 0,
                scrutinee: Term::UnitVal.into(),
                ret_ty: Term::UnitTy.into(),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: 1,
                    body: Term::Var(usize::MAX),
                }],
            };
            let outer = Term::Match {
                motive_arity: 0,
                scrutinee: Term::UnitVal.into(),
                ret_ty: Term::UnitTy.into(),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: usize::MAX,
                    body: inner,
                }],
            };
            let t = Term::let_in(Usage::Many, Term::UnitTy, Term::UnitVal, outer);
            let _ = whnf(&Env::new(), &t, 64);
        }
    }

    #[test]
    fn audit_r5_s1_rec_fieldcount_let_chain_subst_and_defeq_guard() {
        // ------------------------------------------------------------------
        // R5-S1-01: `Term::Rec` MUST validate `MatchArm.field_count` in `infer`
        //           BEFORE `check_structural_rec` allocates `subs.extend(0..field_count)`!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            let nat_ty = Term::DataTy {
                name: "Nat".into(),
                args: vec![],
            };
            env.register_inductive(
                "Nat",
                vec![],
                vec![
                    CtorDecl {
                        name: "Zero".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    },
                    CtorDecl {
                        name: "Succ".into(),
                        fields: vec![(Usage::Many, nat_ty.clone())],
                        ret_indices: vec![],
                    },
                ],
            )
            .unwrap();
            // `body` mentions shifted `rec_var` so BEFORE fix `check_structural_rec` runs first
            // and returns `NonStructuralRecursion` (and OOMs on `u32::MAX`); AFTER fix `infer`
            // runs first and returns `ArityMismatch` in O(1) time without touching `subs`!
            let rec_bad_arity = Term::Rec {
                index_params: vec![],
                mult: Usage::Many,
                arg_ty: Box::new(nat_ty),
                ret_ty: Box::new(Term::UnitTy),
                body: Box::new(Term::Match {
                    motive_arity: 0,
                    scrutinee: Box::new(Term::Var(0)),
                    ret_ty: Box::new(Term::UnitTy),
                    arms: vec![MatchArm {
                        ctor_idx: 0,
                        field_count: 1000,
                        body: Term::Var(1001),
                    }],
                }),
            };
            let err = infer_closed(&env, &rec_bad_arity).unwrap_err();
            assert!(
                matches!(err, KernelError::ArityMismatch { .. }),
                "R5-S1-01a: infer must validate MatchArm.field_count before check_structural_rec, got {err:?}"
            );
            // Also verify `u32::MAX as usize` (wire-valid u32!) fails in O(1) without OOM:
            let rec_u32_max = Term::Rec {
                index_params: vec![],
                mult: Usage::Many,
                arg_ty: Box::new(Term::DataTy {
                    name: "Nat".into(),
                    args: vec![],
                }),
                ret_ty: Box::new(Term::UnitTy),
                body: Box::new(Term::Match {
                    motive_arity: 0,
                    scrutinee: Box::new(Term::Var(0)),
                    ret_ty: Box::new(Term::UnitTy),
                    arms: vec![MatchArm {
                        ctor_idx: 0,
                        field_count: u32::MAX as usize,
                        body: Term::UnitVal,
                    }],
                }),
            };
            let err2 = infer_closed(&env, &rec_u32_max).unwrap_err();
            assert!(
                matches!(err2, KernelError::ArityMismatch { .. }),
                "R5-S1-01b: u32::MAX field_count must reject in O(1) without OOM, got {err2:?}"
            );
        }

        // ------------------------------------------------------------------
        // R5-S1-02 (fast structural smoke; full 2,000-Let scaling in `audit_scaling_stress`):
        //           `infer_let_chain` fast-paths closed `body_ty` AND charges `INFER_STEPS`!
        // ------------------------------------------------------------------
        {
            // (a) Closed `body_ty` under outer Lets finishes fast in O(N):
            let mut closed_t = Term::refl(Term::type_u(0), Term::Var(0));
            for _ in 0..8 {
                closed_t = Term::let_in(
                    Usage::Zero,
                    Term::type_u(0),
                    Term::sigma(Usage::Many, Term::Var(0), Term::Var(1)),
                    closed_t,
                );
            }
            closed_t = Term::let_in(Usage::Zero, Term::type_u(0), Term::UnitTy, closed_t);
            for _ in 0..64 {
                closed_t = Term::let_in(Usage::Many, Term::UnitTy, Term::UnitVal, closed_t);
            }
            assert!(
                infer_closed(&Env::new(), &closed_t).is_ok(),
                "R5-S1-02a: closed body_ty under outer Lets must finish fast in O(N)"
            );

            // (b) Fast `INFER_STEPS` exhaustion probe (also seeds R5-S1-04 below):
            let mut env_ex = Env::new();
            let payload = vec![0u8; 4_194_304];
            env_ex.insert_transparent(
                GlobalKey::slot("big"),
                Term::BytesTy,
                Term::BytesVal(payload.clone()),
            );
            env_ex.insert_transparent(
                GlobalKey::slot("big_lazy"),
                Term::lazy_ty(Term::BytesTy),
                Term::lazy_val(Term::BytesVal(payload)),
            );
            let mut ex_chain = Term::UnitVal;
            for _ in 0..32 {
                let force_call = Term::force(Term::slot("big_lazy"));
                let eq_ty = Term::eq(Term::BytesTy, force_call, Term::slot("big"));
                let pf = Term::refl(Term::BytesTy, Term::slot("big"));
                ex_chain = Term::let_in(Usage::Zero, eq_ty, pf, ex_chain);
            }
            assert!(
                matches!(
                    infer_closed(&env_ex, &ex_chain),
                    Err(KernelError::ReductionFuelExhausted)
                ),
                "R5-S1-02b: metered work must exhaust INFER_STEPS cleanly"
            );
        }

        // ------------------------------------------------------------------
        // R5-S1-03: `subst_top_bounded_with_fuel` on `hits == 0` must NOT shift `val`,
        //           and `subst_params_bounded` must check `val` depth/nodes BEFORE shifting!
        // ------------------------------------------------------------------
        {
            // Construct a 200-deep term (> MAX_SUBST_DEPTH = 128)
            let mut deep_val = Term::UnitVal;
            for _ in 0..200 {
                deep_val = Term::let_in(Usage::Many, Term::UnitTy, Term::UnitVal, deep_val);
            }
            // hits == 0 -> must succeed without touching `deep_val`!
            let dead_let = Term::let_in(Usage::Many, Term::UnitTy, deep_val.clone(), Term::UnitVal);
            assert_eq!(whnf(&Env::new(), &dead_let, 64).unwrap(), Term::UnitVal);

            // hits == 0 inside LetPair (`subst_params_bounded`) -> must NOT shift `deep_val`!
            let dead_lp = Term::let_pair(
                Term::pair(
                    Usage::Many,
                    deep_val,
                    Term::UnitVal,
                    Term::sigma(Usage::Many, Term::UnitTy, Term::UnitTy),
                ),
                Term::UnitVal,
            );
            assert_eq!(whnf(&Env::new(), &dead_lp, 64).unwrap(), Term::UnitVal);
        }

        // ------------------------------------------------------------------
        // R5-S1-04: `def_eq_with_locals` MUST reset `INFER_STEPS` via `DepthGuard`
        //           so even immediately after an `infer_closed` hits `MAX_INFER_STEPS`,
        //           `def_eq_with_locals` NEVER inherits a poisoned thread-local counter!
        // ------------------------------------------------------------------
        {
            let env = Env::new();
            // The R5-S1-02 call above just exited with `INFER_STEPS == MAX_INFER_STEPS`!
            // Without `DepthGuard` in `def_eq`, this very first call immediately errors
            // with `ReductionFuelExhausted`.
            let a = Term::IntVal(IntKind::U8, 256);
            let b = Term::IntVal(IntKind::U8, 0);
            for i in 0..32 {
                let eq = def_eq_with_locals(&env, &[], &a, &b).unwrap_or_else(|e| {
                    panic!("R5-S1-04: def_eq_with_locals poisoned on call {i}: {e:?}")
                });
                assert!(eq);
            }
        }
    }

    #[test]
    fn audit_r6_s1_prop_erasure_type_clone_fuel_and_shift_stack() {
        // ------------------------------------------------------------------
        // R6-S1-01 & R6-S1-02 & R6-S1-L1: Prop-returning closures & Prop-typed
        // expressions MUST NOT bypass borrow escape, IsFlat, or linear usage!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive_with_mode(
                "UniqBuf",
                vec![],
                vec![CtorDecl {
                    name: "MkBuf".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::UNIQUE,
            )
            .unwrap();
            env.register_inductive_with_mode(
                "LinOb",
                vec![],
                vec![CtorDecl {
                    name: "MkOb".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let uniq_ty = Term::DataTy {
                name: "UniqBuf".into(),
                args: vec![],
            };
            let lin_ty = Term::DataTy {
                name: "LinOb".into(),
                args: vec![],
            };
            env.insert_opaque(
                GlobalKey::slot("read_buf"),
                Term::arrow(
                    Usage::Many,
                    Term::borrow_ty(uniq_ty.clone()),
                    Term::u64_ty(),
                ),
            );
            env.insert_opaque(
                GlobalKey::slot("drop_buf"),
                Term::arrow(Usage::One, uniq_ty.clone(), Term::UnitTy),
            );
            env.insert_opaque(
                GlobalKey::slot("discharge_ob"),
                Term::arrow(Usage::One, lin_ty.clone(), Term::u64_ty()),
            );
            let eq_tt = Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(true));
            let prop_fn_ty = Term::arrow(Usage::Many, Term::UnitTy, eq_tt.clone());

            // R6-S1-01a: Borrow UAF via LazyVal capturing Unit -> Eq Bool true true
            let uaf_lazy = Term::lam(
                Usage::One,
                uniq_ty.clone(),
                Term::borrow(
                    Term::Var(0),
                    Term::let_in(
                        Usage::Many,
                        prop_fn_ty.clone(),
                        Term::lam(
                            Usage::Many,
                            Term::UnitTy,
                            Term::let_in(
                                Usage::Many,
                                Term::u64_ty(),
                                Term::app(Term::slot("read_buf"), Term::Var(1)),
                                Term::refl(Term::BoolTy, Term::BoolVal(true)),
                            ),
                        ),
                        Term::lazy_val(Term::let_in(
                            Usage::Many,
                            eq_tt.clone(),
                            Term::app(Term::Var(0), Term::UnitVal),
                            Term::UnitVal,
                        )),
                    ),
                    Term::let_in(
                        Usage::Many,
                        Term::UnitTy,
                        Term::app(Term::slot("drop_buf"), Term::Var(1)),
                        Term::force(Term::Var(1)),
                    ),
                ),
            );
            assert!(
                check(
                    &env,
                    &uaf_lazy,
                    &Term::arrow(Usage::One, uniq_ty.clone(), Term::UnitTy)
                )
                .is_err(),
                "R6-S1-01a: LazyVal capturing Prop-returning closure must be rejected"
            );

            // R6-S1-01b: Borrow UAF via single-ctor structure storing Unit -> Eq Bool true true
            reg_rec(&mut env, "PropBox1", &[Sort::Prop]);
            reg_rec(&mut env, "UnitProp", &[Sort::TYPE0, Sort::Prop]);
            let uaf_rec = Term::lam(
                Usage::One,
                uniq_ty.clone(),
                Term::borrow(
                    Term::Var(0),
                    rec_val(
                        "PropBox1",
                        vec![prop_fn_ty.clone()],
                        vec![Term::lam(
                            Usage::Many,
                            Term::UnitTy,
                            Term::let_in(
                                Usage::Many,
                                Term::u64_ty(),
                                Term::app(Term::slot("read_buf"), Term::Var(1)),
                                Term::refl(Term::BoolTy, Term::BoolVal(true)),
                            ),
                        )],
                    ),
                    Term::let_in(
                        Usage::Many,
                        Term::UnitTy,
                        Term::app(Term::slot("drop_buf"), Term::Var(1)),
                        Term::let_in(
                            Usage::Many,
                            eq_tt.clone(),
                            Term::app(
                                rec_proj(Term::Var(1), 1, 0, prop_fn_ty.clone()),
                                Term::UnitVal,
                            ),
                            Term::UnitVal,
                        ),
                    ),
                ),
            );
            assert!(
                check(
                    &env,
                    &uaf_rec,
                    &Term::arrow(Usage::One, uniq_ty, Term::UnitTy)
                )
                .is_err(),
                "R6-S1-01b: PropBox1 storing Prop-returning closure must be rejected"
            );

            // R6-S1-01c: FlatProof on PropBox1 containing Unit -> Eq MUST fail!
            let bad_flat = Term::flat_proof(rec_ty("PropBox1", vec![prop_fn_ty.clone()]));
            assert!(
                infer_closed(&env, &bad_flat).is_err(),
                "R6-S1-01c: PropBox1 containing Prop-returning Pi must NOT be IsFlat"
            );

            // R6-S1-02a: Silent linear drop via Borrow.obs (both Lam AND non-Lam Prop!)
            let drop_via_borrow_lam = Term::lam(
                Usage::One,
                lin_ty.clone(),
                Term::borrow(
                    Term::UnitVal,
                    Term::lam(
                        Usage::Many,
                        Term::UnitTy,
                        Term::let_in(
                            Usage::Many,
                            Term::u64_ty(),
                            Term::app(Term::slot("discharge_ob"), Term::Var(2)),
                            Term::refl(Term::BoolTy, Term::BoolVal(true)),
                        ),
                    ),
                    Term::UnitVal,
                ),
            );
            assert!(
                check(
                    &env,
                    &drop_via_borrow_lam,
                    &Term::arrow(Usage::One, lin_ty.clone(), Term::UnitTy)
                )
                .is_err(),
                "R6-S1-02a: Borrow.obs suspended Prop lambda must NOT drop Usage::One LinOb"
            );

            let drop_via_borrow_eq = Term::lam(
                Usage::One,
                lin_ty.clone(),
                Term::borrow(
                    Term::UnitVal,
                    Term::let_in(
                        Usage::Many,
                        Term::u64_ty(),
                        Term::app(Term::slot("discharge_ob"), Term::Var(1)),
                        Term::refl(Term::BoolTy, Term::BoolVal(true)),
                    ),
                    Term::UnitVal,
                ),
            );
            assert!(
                check(
                    &env,
                    &drop_via_borrow_eq,
                    &Term::arrow(Usage::One, lin_ty.clone(), Term::UnitTy)
                )
                .is_err(),
                "R6-S1-02a2: Borrow.obs erased Prop Eq must NOT discharge Usage::One LinOb"
            );

            // R6-S1-02b: Silent linear drop via Ctor + Match (both Lam AND non-Lam Prop!)
            let drop_via_proj_lam = Term::lam(
                Usage::One,
                lin_ty.clone(),
                rec_proj(
                    rec_val(
                        "UnitProp",
                        vec![Term::UnitTy, prop_fn_ty],
                        vec![
                            Term::UnitVal,
                            Term::lam(
                                Usage::Many,
                                Term::UnitTy,
                                Term::let_in(
                                    Usage::Many,
                                    Term::u64_ty(),
                                    Term::app(Term::slot("discharge_ob"), Term::Var(1)),
                                    Term::refl(Term::BoolTy, Term::BoolVal(true)),
                                ),
                            ),
                        ],
                    ),
                    2,
                    0,
                    Term::UnitTy,
                ),
            );
            assert!(
                check(
                    &env,
                    &drop_via_proj_lam,
                    &Term::arrow(Usage::One, lin_ty.clone(), Term::UnitTy)
                )
                .is_err(),
                "R6-S1-02b: Ctor+Match suspended Prop lambda must NOT drop Usage::One LinOb"
            );

            let drop_via_proj_eq = Term::lam(
                Usage::One,
                lin_ty.clone(),
                rec_proj(
                    rec_val(
                        "UnitProp",
                        vec![Term::UnitTy, eq_tt.clone()],
                        vec![
                            Term::UnitVal,
                            Term::let_in(
                                Usage::Many,
                                Term::u64_ty(),
                                Term::app(Term::slot("discharge_ob"), Term::Var(0)),
                                Term::refl(Term::BoolTy, Term::BoolVal(true)),
                            ),
                        ],
                    ),
                    2,
                    0,
                    Term::UnitTy,
                ),
            );
            assert!(
                check(
                    &env,
                    &drop_via_proj_eq,
                    &Term::arrow(Usage::One, lin_ty, Term::UnitTy)
                )
                .is_err(),
                "R6-S1-02b2: Ctor+Match erased Prop Eq must NOT drop Usage::One LinOb"
            );

            // R6-S1-L1: Prop-sorted BorrowTy(Eq ...) must be rejected in PropBox1 & App(Lam(Zero, Prop, ...))!
            let bad_prop_bor_rec = rec_ty("PropBox1", vec![Term::borrow_ty(eq_tt.clone())]);
            assert!(
                infer_closed(&env, &bad_prop_bor_rec).is_err(),
                "R6-S1-L1a: PropBox1 with BorrowTy(Eq) must be rejected"
            );
            let bad_prop_bor_app = Term::app(
                Term::lam(
                    Usage::Zero,
                    Term::prop(),
                    Term::lam(Usage::Many, Term::Var(0), Term::Var(0)),
                ),
                Term::borrow_ty(eq_tt),
            );
            assert!(
                infer_closed(&env, &bad_prop_bor_app).is_err(),
                "R6-S1-L1b: Lam(Zero, Prop, ...) must reject BorrowTy(Eq) argument"
            );
        }

        // ------------------------------------------------------------------
        // R6-S1-03..05 (fast structural smoke; full 100k-str/200x170/3k-stack
        // scaling coverage lives in `tests/audit_scaling_stress.rs`):
        // ------------------------------------------------------------------
        {
            let mut e = Term::UnitVal;
            for _ in 0..64 {
                e = Term::let_in(Usage::Many, Term::UnitTy, Term::UnitVal, e);
            }
            let t = Term::lam(
                Usage::Many,
                Term::eq(Term::UnitTy, e, Term::UnitVal),
                Term::Var(0),
            );
            assert!(
                infer_closed(&Env::new(), &t).is_ok(),
                "R6-S1-05 smoke: Let spine inside Eq must infer cleanly"
            );
        }
    }

    #[test]
    fn audit_r7_s1_qtt_mode_prop_tryalt_borrow_flat_stack_and_whnf_dos() {
        let mut env = Env::new();
        env.register_inductive_with_mode(
            "UniqBuf",
            vec![],
            vec![CtorDecl {
                name: "MkBuf".into(),
                fields: vec![],
                ret_indices: vec![],
            }],
            ResourceMode::UNIQUE,
        )
        .unwrap();
        env.register_inductive_with_mode(
            "LinOb",
            vec![],
            vec![CtorDecl {
                name: "MkOb".into(),
                fields: vec![],
                ret_indices: vec![],
            }],
            ResourceMode::LINEAR,
        )
        .unwrap();
        let uniq_ty = Term::DataTy {
            name: "UniqBuf".into(),
            args: vec![],
        };
        let lin_ty = Term::DataTy {
            name: "LinOb".into(),
            args: vec![],
        };
        let mk_buf = Term::Ctor {
            data_name: "UniqBuf".into(),
            ctor_idx: 0,
            type_args: vec![],
            fields: vec![],
        };
        env.insert_opaque(
            GlobalKey::slot("discharge_ob"),
            Term::arrow(Usage::One, lin_ty.clone(), Term::u64_ty()),
        );
        let eq_tt = Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(true));
        let refl_tt = Term::refl(Term::BoolTy, Term::BoolVal(true));
        let prop_fn_ty = Term::arrow(Usage::Many, Term::UnitTy, eq_tt.clone());

        // ------------------------------------------------------------------
        // R7-S1-01: `let (ω f = ...)` / `App` MUST check `val` at `Usage::One`
        //           and scale outer usage vector by `Usage::Many` — NEVER collapse
        //           internal `Usage::One` binders to `Usage::Many`!
        // ------------------------------------------------------------------
        {
            // (a) Silent drop of :unique inside `let (ω f = λ(1 x) => ())`
            let drop_uniq = Term::let_in(
                Usage::Many,
                Term::arrow(Usage::One, uniq_ty.clone(), Term::UnitTy),
                Term::lam(Usage::One, uniq_ty.clone(), Term::UnitVal),
                Term::Var(0),
            );
            assert!(
                check(
                    &env,
                    &drop_uniq,
                    &Term::arrow(Usage::One, uniq_ty.clone(), Term::UnitTy)
                )
                .is_err(),
                "R7-S1-01a: let (ω f = λ(1 x : UniqBuf) => ()) MUST NOT silently drop UniqBuf"
            );

            // (b) Duplication/aliasing of :unique inside `let (ω dup = λ(1 x) => (x, x))`
            let pair_ty = Term::sigma(Usage::One, uniq_ty.clone(), uniq_ty.shift(1, 0));
            let dup_uniq = Term::let_in(
                Usage::Many,
                Term::arrow(Usage::One, uniq_ty.clone(), pair_ty.clone()),
                Term::lam(
                    Usage::One,
                    uniq_ty.clone(),
                    Term::pair(Usage::One, Term::Var(0), Term::Var(0), pair_ty.shift(1, 0)),
                ),
                Term::Var(0),
            );
            assert!(
                check(
                    &env,
                    &dup_uniq,
                    &Term::arrow(Usage::One, uniq_ty.clone(), pair_ty)
                )
                .is_err(),
                "R7-S1-01b: let (ω dup = λ(1 x : UniqBuf) => (x, x)) MUST NOT clone UniqBuf"
            );

            // (c) Capturing an outer `1`-linear var inside an `ω`-bound closure MUST still fail!
            let capture_outer_lin = Term::lam(
                Usage::One,
                lin_ty.clone(),
                Term::let_in(
                    Usage::Many,
                    Term::arrow(Usage::Many, Term::UnitTy, Term::u64_ty()),
                    Term::lam(
                        Usage::Many,
                        Term::UnitTy,
                        Term::app(Term::slot("discharge_ob"), Term::Var(1)),
                    ),
                    Term::app(Term::Var(0), Term::UnitVal),
                ),
            );
            assert!(
                check(
                    &env,
                    &capture_outer_lin,
                    &Term::arrow(Usage::One, lin_ty.clone(), Term::u64_ty())
                )
                .is_err(),
                "R7-S1-01c: ω-bound closure capturing outer Usage::One LinOb must fail outer scaling"
            );

            // (d) Valid `let (ω id = λ(1 x : UniqBuf) => x) in id` MUST STILL PASS!
            let valid_id = Term::let_in(
                Usage::Many,
                Term::arrow(Usage::One, uniq_ty.clone(), uniq_ty.clone()),
                Term::lam(Usage::One, uniq_ty.clone(), Term::Var(0)),
                Term::Var(0),
            );
            check(
                &env,
                &valid_id,
                &Term::arrow(Usage::One, uniq_ty.clone(), uniq_ty.clone()),
            )
            .expect("R7-S1-01d: valid ω-bound linear identity function must pass");
        }

        // ------------------------------------------------------------------
        // R7-S1-02: Missing `forbid_prop_runtime_capture` in `App`, `Borrow.target`,
        //           and `LetPair.pair` MUST reject discharging `LinOb` inside `Prop`!
        // ------------------------------------------------------------------
        {
            let discharge_into_refl = Term::let_in(
                Usage::Many,
                Term::u64_ty(),
                Term::app(Term::slot("discharge_ob"), Term::Var(0)),
                refl_tt.clone(),
            );
            let fn_ty = Term::arrow(Usage::One, lin_ty.clone(), Term::UnitTy);

            // (a) Via Term::App
            let via_app = Term::lam(
                Usage::One,
                lin_ty.clone(),
                Term::app(
                    Term::lam(Usage::Many, eq_tt.clone(), Term::UnitVal),
                    discharge_into_refl.clone(),
                ),
            );
            assert!(
                check(&env, &via_app, &fn_ty).is_err(),
                "R7-S1-02a: App with Prop-sorted arg discharging LinOb must be rejected"
            );

            // (b) Via Term::Borrow (target)
            let via_borrow = Term::lam(
                Usage::One,
                lin_ty.clone(),
                Term::borrow(discharge_into_refl, Term::UnitVal, Term::UnitVal),
            );
            assert!(
                check(&env, &via_borrow, &fn_ty).is_err(),
                "R7-S1-02b: Borrow with Prop-sorted target discharging LinOb must be rejected"
            );

            // (c) Via Term::LetPair (pair of sort Prop: Sigma(Many, eq_tt, eq_tt))
            let sig_pp = Term::sigma(Usage::Many, eq_tt.clone(), eq_tt.clone());
            let via_letpair = Term::lam(
                Usage::One,
                lin_ty.clone(),
                Term::let_pair(
                    Term::let_in(
                        Usage::Many,
                        Term::u64_ty(),
                        Term::app(Term::slot("discharge_ob"), Term::Var(0)),
                        Term::pair(
                            Usage::Many,
                            refl_tt.clone(),
                            refl_tt.clone(),
                            sig_pp.clone(),
                        ),
                    ),
                    Term::UnitVal,
                ),
            );
            assert!(
                check(&env, &via_letpair, &fn_ty).is_err(),
                "R7-S1-02c: LetPair on Prop-sorted Sigma discharging LinOb must be rejected"
            );
        }

        // ------------------------------------------------------------------
        // R7-S1-03: `Term::TryAlt` MUST verify `snd_ty[false/0]` is droppable
        //           (rejecting `(false, UniqBuf)` while allowing dependent `(false, ())`)!
        // ------------------------------------------------------------------
        {
            let sig_uniq = Term::sigma(Usage::Many, Term::BoolTy, uniq_ty.clone());
            let leak_uniq = Term::try_alt(
                Term::pair(
                    Usage::Many,
                    Term::BoolVal(false),
                    mk_buf.clone(),
                    sig_uniq.clone(),
                ),
                Term::pair(Usage::Many, Term::BoolVal(true), mk_buf.clone(), sig_uniq),
            );
            assert!(
                infer_closed(&env, &leak_uniq).is_err(),
                "R7-S1-03a: TryAlt with non-droppable UniqBuf failure payload must be rejected"
            );

            // Dependent `Σ(ω ok : Bool, If(ok, UniqBuf, Unit))`: failure payload is `Unit` (droppable!) -> OK!
            let dep_sig = Term::sigma(
                Usage::Many,
                Term::BoolTy,
                Term::If {
                    cond: Term::Var(0).into(),
                    then_br: uniq_ty.clone().into(),
                    else_br: Term::UnitTy.into(),
                },
            );
            let ok_dep = Term::try_alt(
                Term::pair(
                    Usage::Many,
                    Term::BoolVal(false),
                    Term::UnitVal,
                    dep_sig.clone(),
                ),
                Term::pair(Usage::Many, Term::BoolVal(true), mk_buf, dep_sig),
            );
            assert!(
                infer_closed(&env, &ok_dep).is_ok(),
                "R7-S1-03b: dependent TryAlt whose failure payload reduces to Unit must pass"
            );
        }

        // ------------------------------------------------------------------
        // R7-S1-04: `app_allows_substructural_arg` MUST NOT run `whnf` on
        //           value-level curried `Term::App` (regression from 4524109)!
        // ------------------------------------------------------------------
        {
            let mut nenv = Env::new();
            let nat = Term::DataTy {
                name: "Nat".into(),
                args: vec![],
            };
            nenv.register_inductive(
                "Nat",
                vec![],
                vec![
                    CtorDecl {
                        name: "Z".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    },
                    CtorDecl {
                        name: "S".into(),
                        fields: vec![(Usage::Many, nat.clone())],
                        ret_indices: vec![],
                    },
                ],
            )
            .unwrap();
            let z = Term::Ctor {
                data_name: "Nat".into(),
                ctor_idx: 0,
                type_args: vec![],
                fields: vec![],
            };
            let s = |x: Term| Term::Ctor {
                data_name: "Nat".into(),
                ctor_idx: 1,
                type_args: vec![],
                fields: vec![x],
            };
            let double_body = Term::Rec {
                index_params: vec![],
                mult: Usage::Many,
                arg_ty: nat.clone().into(),
                ret_ty: nat.clone().into(),
                body: Term::Match {
                    motive_arity: 0,
                    scrutinee: Term::Var(0).into(),
                    ret_ty: nat.clone().into(),
                    arms: vec![
                        MatchArm {
                            ctor_idx: 0,
                            field_count: 0,
                            body: z.clone(),
                        },
                        MatchArm {
                            ctor_idx: 1,
                            field_count: 1,
                            body: s(s(Term::app(Term::Var(2), Term::Var(0)))),
                        },
                    ],
                }
                .into(),
            };
            nenv.insert_transparent(
                GlobalKey::slot("double"),
                Term::arrow(Usage::Many, nat.clone(), nat.clone()),
                double_body,
            );
            let add_body = Term::Rec {
                index_params: vec![],
                mult: Usage::Many,
                arg_ty: nat.clone().into(),
                ret_ty: Term::arrow(Usage::Many, nat.clone(), nat.clone()).into(),
                body: Term::Match {
                    motive_arity: 0,
                    scrutinee: Term::Var(0).into(),
                    ret_ty: Term::arrow(Usage::Many, nat.clone(), nat.clone()).into(),
                    arms: vec![
                        MatchArm {
                            ctor_idx: 0,
                            field_count: 0,
                            body: Term::lam(Usage::Many, nat.clone(), Term::Var(0)),
                        },
                        MatchArm {
                            ctor_idx: 1,
                            field_count: 1,
                            body: Term::lam(
                                Usage::Many,
                                nat.clone(),
                                s(Term::app(
                                    Term::app(Term::Var(3), Term::Var(1)),
                                    Term::Var(0),
                                )),
                            ),
                        },
                    ],
                }
                .into(),
            };
            nenv.insert_transparent(
                GlobalKey::slot("add"),
                Term::arrow(
                    Usage::Many,
                    nat.clone(),
                    Term::arrow(Usage::Many, nat.clone(), nat.clone()),
                ),
                add_body,
            );
            let mut pow2_13 = s(z.clone());
            for _ in 0..13 {
                pow2_13 = Term::app(Term::slot("double"), pow2_13);
            }
            let curried_add = Term::app(Term::app(Term::slot("add"), pow2_13), z);
            assert_eq!(
                infer_closed(&nenv, &curried_add).expect(
                    "R7-S1-04: value-level curried App(App(add, double^13(1)), 0) must NOT unfold in typechecker"
                ),
                nat
            );
        }

        // ------------------------------------------------------------------
        // R7-S1-05: `Term::Borrow` (`target` & `obs`) MUST enforce stratified sorts
        //           so `BorrowTy`/`Pi`/substructural types cannot be smuggled into structures!
        // ------------------------------------------------------------------
        {
            reg_rec(
                &mut env,
                "BoxType1",
                &[Sort::Val(1, ResourceMode::UNRESTRICTED)],
            );
            let smuggle_target = Term::borrow(
                Term::borrow_ty(uniq_ty.clone()),
                Term::UnitVal,
                rec_val("BoxType1", vec![Term::type_u(0)], vec![Term::Var(1)]),
            );
            assert!(
                infer_closed(&env, &smuggle_target).is_err(),
                "R7-S1-05a: Borrow target smuggling BorrowTy into BoxType1 must be rejected"
            );
            let smuggle_obs = Term::borrow(
                Term::UnitVal,
                Term::arrow(Usage::Many, Term::u64_ty(), Term::u64_ty()),
                rec_val("BoxType1", vec![Term::type_u(0)], vec![Term::Var(0)]),
            );
            assert!(
                infer_closed(&env, &smuggle_obs).is_err(),
                "R7-S1-05b: Borrow obs smuggling Pi type into BoxType1 must be rejected"
            );
        }

        // ------------------------------------------------------------------
        // R7-S1-06: `is_flat_in_ctx` MUST reject `Prop`-sorted `Sigma`/`LazyTy`/
        //           `ArrayTy`/existential `Var` containing `Pi`!
        // ------------------------------------------------------------------
        {
            reg_rec(&mut env, "PropBox1", &[Sort::Prop]);
            let s1 = rec_ty(
                "PropBox1",
                vec![Term::sigma(Usage::Many, eq_tt.clone(), prop_fn_ty.clone())],
            );
            let s2 = rec_ty("PropBox1", vec![Term::lazy_ty(prop_fn_ty.clone())]);
            let s3 = rec_ty(
                "PropBox1",
                vec![Term::array_ty(Term::u64_val(1), prop_fn_ty)],
            );
            let s4 = Term::sigma(Usage::Zero, Term::prop(), Term::Var(0));
            for (lbl, bad) in [("Sigma", s1), ("LazyTy", s2), ("ArrayTy", s3), ("Var", s4)] {
                assert!(
                    infer_closed(&env, &Term::flat_proof(bad)).is_err(),
                    "R7-S1-06 ({lbl}): Prop-wrapped closure/thunk/abstract Var must NOT pass FlatProof"
                );
            }
            // Genuine flat `Eq` refinement (e.g. `RangeU8`) MUST still pass `FlatProof`!
            let ok_flat = Term::sigma(Usage::Many, Term::u8_ty(), eq_tt);
            assert!(
                infer_closed(&env, &Term::flat_proof(ok_flat)).is_ok(),
                "R7-S1-06 (ok): Sigma(U8, Eq) must remain IsFlat"
            );
        }

        // ------------------------------------------------------------------
        // R7-S1-07: Deep `Term::Let` spines (7,000) & deep `Term::Force` (25,000)
        //           MUST NOT stack-overflow `PartialEq`, `Drop`, `def_eq`, or `whnf`!
        // ------------------------------------------------------------------
        {
            let h = std::thread::Builder::new()
                .stack_size(2 * 1024 * 1024)
                .spawn(|| {
                    let mut e = Term::UnitVal;
                    for _ in 0..7_000 {
                        e = Term::let_in(Usage::Many, Term::UnitTy, Term::UnitVal, e);
                    }
                    assert!(def_eq_with_locals(&Env::new(), &[], &e, &e).unwrap());
                    drop(e);

                    let mut f = Term::UnitVal;
                    for _ in 0..25_000 {
                        f = Term::force(f);
                    }
                    assert_eq!(f, f);
                    assert!(matches!(
                        whnf(&Env::new(), &f, 4096),
                        Err(KernelError::ReductionFuelExhausted)
                    ));
                    drop(f);
                })
                .unwrap();
            h.join()
                .expect("R7-S1-07: deep Let/Force PartialEq, Drop, def_eq, and whnf must not overflow 2 MiB stack");
        }

        // ------------------------------------------------------------------
        // R7-S1-08: Repeated `whnf` on a 1 MiB `BytesConcat` alias inside a
        //           `Let` chain MUST charge `INFER_STEPS` and fail closed quickly!
        // ------------------------------------------------------------------
        {
            let mut senv = Env::new();
            let mut slow = Term::If {
                cond: Term::prim(
                    PrimOp::IntEq(IntKind::U64),
                    vec![
                        Term::prim(PrimOp::BytesLen, vec![Term::Var(0)]),
                        Term::u64_val(0),
                    ],
                )
                .into(),
                then_br: Term::UnitTy.into(),
                else_br: Term::UnitTy.into(),
            };
            for _ in 0..20 {
                slow = Term::let_in(
                    Usage::Many,
                    Term::BytesTy,
                    Term::prim(PrimOp::BytesConcat, vec![Term::Var(0), Term::Var(0)]),
                    slow,
                );
            }
            slow = Term::let_in(Usage::Many, Term::BytesTy, Term::BytesVal(vec![0u8]), slow);
            check(&senv, &slow, &Term::type_u(0)).expect("slow alias itself checks cleanly");
            senv.insert_transparent(GlobalKey::slot("slow"), Term::type_u(0), slow);

            let mut chain = Term::UnitVal;
            for _ in 0..200 {
                chain = Term::let_in(Usage::Many, Term::slot("slow"), Term::UnitVal, chain);
            }
            let t0 = std::time::Instant::now();
            let res = infer_closed(&senv, &chain);
            assert!(
                matches!(res, Err(KernelError::ReductionFuelExhausted)),
                "R7-S1-08: repeated 1 MiB whnf in Let chain must exhaust INFER_STEPS, got {res:?}"
            );
            assert!(
                t0.elapsed().as_millis() < 2_000,
                "R7-S1-08: whnf DoS should abort rapidly, took {:?}",
                t0.elapsed()
            );
        }
    }

    #[test]
    fn audit_r8_s1_sr_borrow_positivity_dos_clone_hash_and_prim_metering() {
        // ------------------------------------------------------------------
        // R8-S1-01: Closed-term Subject Reduction & BorrowTy escape via
        //           Prop-containing containers + Term::Borrow / Sigma(Zero, ...)
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            reg_rec(&mut env, "Box0", &[Sort::TYPE0]);
            // (a) Eq(BorrowTy(BoolTy), Var(0), Var(0)) hidden in Box0 inside Borrow.obs
            let t_a = Term::borrow(
                Term::BoolVal(true),
                rec_val(
                    "Box0",
                    vec![Term::prop()],
                    vec![Term::eq(
                        Term::borrow_ty(Term::BoolTy),
                        Term::Var(0),
                        Term::Var(0),
                    )],
                ),
                rec_proj(Term::Var(0), 1, 0, Term::prop()),
            );
            assert!(
                infer_closed(&env, &t_a).is_err(),
                "R8-S1-01a: Eq(BorrowTy(BoolTy), Var(0), Var(0)) in Box0 inside Borrow must be rejected"
            );

            // (b) Direct BorrowTy(Eq(BoolTy, true, true)) smuggled via Box0 out of Borrow
            let eq_tt = Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(true));
            let t_b = Term::borrow(
                Term::UnitVal,
                rec_val(
                    "Box0",
                    vec![Term::prop()],
                    vec![Term::borrow_ty(eq_tt.clone())],
                ),
                rec_proj(Term::Var(0), 1, 0, Term::prop()),
            );
            assert!(
                infer_closed(&env, &t_b).is_err(),
                "R8-S1-01b: BorrowTy(eq_tt) smuggled via Box0 out of Borrow must be rejected"
            );

            // (c) BorrowTy inside Sigma(Zero, ...) passing check_type_level_term
            let sig_prop = Term::sigma(Usage::Zero, Term::borrow_ty(eq_tt.clone()), eq_tt);
            let t_c = Term::app(
                Term::lam(
                    Usage::Zero,
                    Term::pi(Usage::Zero, Term::type_u(0), Term::prop()),
                    Term::UnitVal,
                ),
                Term::lam(Usage::Zero, Term::type_u(0), sig_prop),
            );
            assert!(
                infer_closed(&env, &t_c).is_err(),
                "R8-S1-01c: BorrowTy inside Sigma(Zero, ...) must be rejected"
            );
        }

        // ------------------------------------------------------------------
        // R8-S1-02: Exponential CPU hang in `register_inductive` & `is_flat_type`
        //           MUST hit `MAX_INFER_STEPS` rapidly instead of running >10^9 whnf calls!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.insert_opaque(GlobalKey::slot("b"), Term::BoolTy);
            env.insert_transparent(GlobalKey::slot("N30"), Term::u64_ty(), Term::u64_val(1));
            for i in (0..30).rev() {
                let next = Term::slot(format!("N{}", i + 1));
                env.insert_transparent(
                    GlobalKey::slot(format!("N{i}")),
                    Term::u64_ty(),
                    Term::If {
                        cond: Term::slot("b").into(),
                        then_br: next.clone().into(),
                        else_br: next.into(),
                    },
                );
            }
            let t0 = std::time::Instant::now();
            let res = env.register_inductive(
                "Boom",
                vec![],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![(Usage::Many, Term::array_ty(Term::slot("N0"), Term::UnitTy))],
                    ret_indices: vec![],
                }],
            );
            assert!(
                res.is_err(),
                "R8-S1-02a: exponential DAG in register_inductive must fail cleanly via shared step cap, got {res:?}"
            );
            assert!(
                t0.elapsed().as_millis() < 2_000,
                "R8-S1-02a: register_inductive must not hang exponentially, took {:?}",
                t0.elapsed()
            );

            let mut fenv = Env::new();
            fenv.insert_transparent(GlobalKey::slot("G31"), Term::type_u(0), Term::UnitTy);
            for i in (0..31).rev() {
                let next = Term::slot(format!("G{}", i + 1));
                fenv.insert_transparent(
                    GlobalKey::slot(format!("G{i}")),
                    Term::type_u(0),
                    Term::sigma(Usage::Many, next.clone(), next),
                );
            }
            let t1 = std::time::Instant::now();
            let flat = is_flat_type(&fenv, &Term::slot("G0"));
            assert!(
                !flat,
                "R8-S1-02b: exponential DAG in is_flat_type must bail out as false under shared step cap"
            );
            assert!(
                t1.elapsed().as_millis() < 2_000,
                "R8-S1-02b: is_flat_type must not hang exponentially, took {:?}",
                t1.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R8-S1-03: 25,000-deep non-`Let` AST (`Term::Force`) MUST NOT stack-overflow
        //           in `Term::clone`, `Term::term_hash`, `whnf`, or `def_eq_with_locals`!
        // ------------------------------------------------------------------
        {
            let mut f = Term::UnitVal;
            for _ in 0..25_000 {
                f = Term::force(f);
            }
            let f_clone = f.clone();
            assert_eq!(f.term_hash(), f_clone.term_hash());
            let wrapped_if = Term::If {
                cond: Term::BoolVal(true).into(),
                then_br: f.clone().into(),
                else_br: Term::UnitVal.into(),
            };
            let _ = whnf(&Env::new(), &wrapped_if, 4096);
            let app_a = Term::app(Term::slot("x"), f);
            let app_b = Term::app(Term::slot("y"), f_clone);
            let _ = def_eq_with_locals(&Env::new(), &[], &app_a, &app_b);
        }

        // ------------------------------------------------------------------
        // R8-S1-04: `Term::Match` on `:linear` inductive holding existential `Type(0)`
        //           MUST NOT break Subject Reduction by smuggling `Uniq` into `RecordVal`!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive_with_mode(
                "Uniq",
                vec![],
                vec![CtorDecl {
                    name: "MkUniq".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::UNIQUE,
            )
            .unwrap();
            env.register_inductive_with_mode(
                "LinBox",
                vec![],
                vec![CtorDecl {
                    name: "MkBox".into(),
                    fields: vec![(Usage::Zero, Term::type_u(0))],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let uniq_ty = Term::DataTy {
                name: "Uniq".into(),
                args: vec![],
            };
            reg_rec(
                &mut env,
                "BoxType1",
                &[Sort::Val(1, ResourceMode::UNRESTRICTED)],
            );
            let term = Term::Match {
                motive_arity: 0,
                scrutinee: Box::new(Term::Ctor {
                    data_name: "LinBox".into(),
                    ctor_idx: 0,
                    type_args: vec![],
                    fields: vec![uniq_ty],
                }),
                ret_ty: Box::new(rec_ty("BoxType1", vec![Term::type_u(0)])),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: 1,
                    body: rec_val("BoxType1", vec![Term::type_u(0)], vec![Term::Var(0)]),
                }],
            };
            assert!(
                infer_closed(&env, &term).is_err(),
                "R8-S1-04: existential Type(0) Ctor field must not smuggle Uniq out of Match into RecordVal"
            );
        }

        // ------------------------------------------------------------------
        // R8-S1-05: Unmetered heap-churn DoS via `whnf_cow` `BytesSlice`/`BytesPushLe`
        //           & `into_owned()` MUST hit `ReductionFuelExhausted` rapidly!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.insert_transparent(
                GlobalKey::slot("big"),
                Term::BytesTy,
                Term::BytesVal(vec![0u8; 1_048_576]),
            );
            let mut chain = Term::UnitVal;
            for _ in 0..500 {
                let slice_call = Term::prim(
                    PrimOp::BytesSlice,
                    vec![
                        Term::slot("big"),
                        Term::u64_val(0),
                        Term::u64_val(1_048_576),
                    ],
                );
                let eq_ty = Term::eq(Term::BytesTy, slice_call, Term::slot("big"));
                let pf = Term::refl(Term::BytesTy, Term::slot("big"));
                chain = Term::let_in(Usage::Zero, eq_ty, pf, chain);
            }
            let t0 = std::time::Instant::now();
            let res = infer_closed(&env, &chain);
            assert!(
                matches!(res, Err(KernelError::ReductionFuelExhausted)),
                "R8-S1-05: repeated 1 MiB BytesSlice in whnf_cow must exhaust INFER_STEPS, got {res:?}"
            );
            assert!(
                t0.elapsed().as_millis() < 2_000,
                "R8-S1-05: BytesSlice heap-churn DoS must abort rapidly, took {:?}",
                t0.elapsed()
            );
        }
    }

    #[test]
    fn audit_r9_s1_borrow_whnf_rec_flat_metering_and_debug() {
        // ------------------------------------------------------------------
        // R9-S1-01: `Term::Borrow` WHNF must preserve Subject Reduction &
        //           `Prop` proof irrelevance (never substitute owned `T` for `&T`).
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.insert_opaque(
                GlobalKey::slot("read_u64"),
                Term::arrow(Usage::Many, Term::borrow_ty(Term::u64_ty()), Term::u64_ty()),
            );
            let t = Term::borrow(
                Term::u64_val(42),
                Term::app(Term::slot("read_u64"), Term::Var(0)),
                Term::Var(0),
            );
            assert!(check(&env, &t, &Term::u64_ty()).is_ok());
            let red = whnf(&env, &t, 4096).expect("whnf succeeds");
            assert!(
                check(&env, &red, &Term::u64_ty()).is_ok(),
                "R9-S1-01a: Subject Reduction violated on Term::Borrow WHNF ({red:?})"
            );

            let eq_tt = Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(true));
            env.insert_opaque(
                GlobalKey::slot("p_read"),
                Term::arrow(Usage::Many, Term::borrow_ty(Term::u64_ty()), eq_tt.clone()),
            );
            let p1 = Term::borrow(
                Term::u64_val(0),
                Term::app(Term::slot("p_read"), Term::Var(0)),
                Term::Var(0),
            );
            let p2 = Term::refl(Term::BoolTy, Term::BoolVal(true));
            assert!(check(&env, &p1, &eq_tt).is_ok());
            assert!(check(&env, &p2, &eq_tt).is_ok());
            assert!(
                def_eq_with_locals(&env, &[], &p1, &p2).expect("def_eq succeeds"),
                "R9-S1-01b: Prop proof irrelevance failed for Term::Borrow proof"
            );

            // Structural congruence for Term::Borrow with def-eq subterms must still hold!
            let t2 = Term::borrow(
                Term::prim(
                    PrimOp::IntAddWrap(IntKind::U64),
                    vec![Term::u64_val(40), Term::u64_val(2)],
                ),
                Term::app(Term::slot("read_u64"), Term::Var(0)),
                Term::Var(0),
            );
            assert!(
                def_eq_with_locals(&env, &[], &t, &t2).expect("def_eq borrow congruence"),
                "R9-S1-01c: structural Borrow congruence must hold"
            );
        }

        // ------------------------------------------------------------------
        // R9-S1-02: `Term::Rec` returning `Prop` with `BorrowTy` body MUST be rejected
        //           (and level-0 `Nat -> Prop` must not bypass type-level checks).
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive(
                "Nat",
                vec![],
                vec![
                    CtorDecl {
                        name: "Z".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    },
                    CtorDecl {
                        name: "S".into(),
                        fields: vec![(
                            Usage::Many,
                            Term::DataTy {
                                name: "Nat".into(),
                                args: vec![],
                            },
                        )],
                        ret_indices: vec![],
                    },
                ],
            )
            .unwrap();
            let nat_ty = Term::DataTy {
                name: "Nat".into(),
                args: vec![],
            };
            let z_ctor = Term::Ctor {
                data_name: "Nat".into(),
                ctor_idx: 0,
                type_args: vec![],
                fields: vec![],
            };
            let eq_tt = Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(true));
            let bad_rec = Term::Rec {
                index_params: vec![],
                mult: Usage::Many,
                arg_ty: nat_ty.clone().into(),
                ret_ty: Term::prop().into(),
                body: Term::borrow_ty(eq_tt.clone()).into(),
            };
            assert!(
                infer_closed(&env, &bad_rec).is_err(),
                "R9-S1-02a: standalone Rec returning BorrowTy in Prop must be rejected"
            );
            reg_rec(&mut env, "Box0", &[Sort::TYPE0]);
            let sr_term = Term::let_in(
                Usage::Many,
                Term::arrow(Usage::Many, nat_ty, Term::prop()),
                bad_rec,
                rec_val(
                    "Box0",
                    vec![Term::prop()],
                    vec![Term::app(Term::Var(0), z_ctor)],
                ),
            );
            assert!(
                infer_closed(&env, &sr_term).is_err(),
                "R9-S1-02b: Let-bound Nat -> Prop Rec smuggling BorrowTy must be rejected"
            );
            let escape = Term::borrow(
                Term::UnitVal,
                sr_term,
                rec_proj(Term::Var(0), 1, 0, Term::prop()),
            );
            assert!(
                infer_closed(&env, &escape).is_err(),
                "R9-S1-02c: Borrow escape via Nat -> Prop Rec must be rejected"
            );
        }

        // ------------------------------------------------------------------
        // R9-S1-03: Exponential `is_flat_in_ctx` CPU hang via non-recursive
        //           `:linear` inductive DAG MUST terminate rapidly (< 250ms)!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive_with_mode(
                "D10",
                vec![],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![(Usage::One, Term::UnitTy)],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let mut dag_sorts = vec![Sort::Prop];
            dag_sorts.extend(std::iter::repeat_n(Sort::Val(0, ResourceMode::LINEAR), 10));
            reg_rec(&mut env, "DagRec11", &dag_sorts);
            for i in (0..10).rev() {
                let next = Term::DataTy {
                    name: format!("D{}", i + 1),
                    args: vec![],
                };
                let mut args = vec![Term::eq(Term::UnitTy, Term::Var(0), Term::Var(0))];
                for _ in 0..10 {
                    args.push(next.clone());
                }
                let sig = Term::sigma(Usage::Zero, Term::UnitTy, rec_ty("DagRec11", args));
                env.register_inductive_with_mode(
                    format!("D{i}"),
                    vec![],
                    vec![CtorDecl {
                        name: "Mk".into(),
                        fields: vec![(Usage::One, sig)],
                        ret_indices: vec![],
                    }],
                    ResourceMode::LINEAR,
                )
                .unwrap();
            }
            let d0 = Term::DataTy {
                name: "D0".into(),
                args: vec![],
            };
            let t0 = std::time::Instant::now();
            let _ = is_flat_type(&env, &d0);
            let _ = infer_closed(&env, &Term::flat_proof(d0));
            assert!(
                t0.elapsed().as_millis() < 250,
                "R9-S1-03: is_flat_type on 10^10 DAG must be bounded/memoized, took {:?}",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R9-S1-04 & R9-S1-05 (fast structural smoke; full 4 MiB x 2,000 &
        // 7,000-deep 2 MiB stack stress lives in `tests/audit_scaling_stress.rs`):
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
            for _ in 0..32 {
                let force_call = Term::force(Term::slot("big_lazy"));
                let eq_ty = Term::eq(Term::BytesTy, force_call, Term::slot("big"));
                let pf = Term::refl(Term::BytesTy, Term::slot("big"));
                chain = Term::let_in(Usage::Zero, eq_ty, pf, chain);
            }
            let res = infer_closed(&env, &chain);
            assert!(
                matches!(res, Err(KernelError::ReductionFuelExhausted)),
                "R9-S1-04 smoke: repeated 4 MiB Force/def_eq must exhaust fuel/steps, got {res:?}"
            );

            let mut t = Term::StrTy;
            for _ in 0..64 {
                t = Term::let_in(Usage::Many, Term::UnitTy, Term::UnitVal, t);
            }
            let err = infer_closed(&Env::new(), &Term::flat_proof(t)).unwrap_err();
            assert!(!format!("{err}").is_empty());
        }
    }

    #[test]
    fn audit_r10_s1_sr_borrow_sigma_metering_and_defeq_depth() {
        // ------------------------------------------------------------------
        // R10-S1-01 (HIGH): Closed-term Subject Reduction parity between
        // `check_type_level_term` and `TypeWalk::type_has` for `Pi` (`is_prop`),
        // `Eq`/`IsFlat` (with `bor = true`), and `Sigma(Zero, ...)`.
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            reg_rec(&mut env, "PropBox1", &[Sort::Prop]);
            let prop_pi = Term::pi(Usage::Many, Term::prop(), Term::Var(0));
            let fn_ty = Term::arrow(Usage::Many, Term::UnitTy, Term::UnitTy);
            let eq_tt = Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(true));

            for (name, ty_expr) in [
                ("Pi(Prop->Var0)", prop_pi.clone()),
                ("IsFlat(Unit->Unit)", Term::is_flat(fn_ty.clone())),
                (
                    "Eq(Comp0, Unit->Unit, Unit->Unit)",
                    Term::eq(Term::comp_sort(0), fn_ty.clone(), fn_ty),
                ),
                (
                    "Sigma(Zero, prop_pi, eq_tt)",
                    Term::sigma(Usage::Zero, prop_pi, eq_tt),
                ),
            ] {
                let t = Term::let_in(
                    Usage::Zero,
                    Term::prop(),
                    ty_expr,
                    rec_ty("PropBox1", vec![Term::Var(0)]),
                );
                let ty1 = infer_closed(&env, &t)
                    .unwrap_or_else(|e| panic!("R10-S1-01 ({name}): pre-whnf infer failed: {e}"));
                let red = whnf(&env, &t, 4096).expect("whnf");
                let ty2 = infer_closed(&env, &red).unwrap_or_else(|e| {
                    panic!("R10-S1-01 ({name}): post-whnf Subject Reduction failed: {e}")
                });
                assert_eq!(ty1, ty2);
            }
        }

        // ------------------------------------------------------------------
        // R10-S1-02 (HIGH): `Term::Borrow` in `check_type_level_term` (must NOT
        // skip `obs`/`cont`) and `TypeWalk::type_props` (benign `Borrow` preserves SR).
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            reg_rec(&mut env, "Box0", &[Sort::TYPE0]);
            // (a) Borrow hiding `Unit -> Unit` in `cont` must be rejected BEFORE `whnf`:
            let t_fn = Term::borrow(
                Term::UnitVal,
                Term::UnitVal,
                Term::arrow(Usage::Many, Term::UnitTy, Term::UnitTy),
            );
            let bad = Term::let_in(
                Usage::Zero,
                Term::type_u(0),
                t_fn,
                rec_ty("Box0", vec![Term::Var(0)]),
            );
            assert!(
                infer_closed(&env, &bad).is_err(),
                "R10-S1-02a: Borrow((), (), Unit -> Unit) MUST be rejected pre-whnf"
            );

            // (b) Benign `Borrow((), (), UnitTy)` must satisfy Subject Reduction:
            let t_unit = Term::borrow(Term::UnitVal, Term::UnitVal, Term::UnitTy);
            let good = Term::let_in(
                Usage::Zero,
                Term::type_u(0),
                t_unit,
                Term::lam(Usage::Many, Term::Var(0), Term::Var(0)),
            );
            assert!(
                infer_closed(&env, &good).is_ok(),
                "R10-S1-02b: pre-whnf benign Borrow type must check"
            );
            let red = whnf(&env, &good, 4096).expect("whnf");
            assert!(
                infer_closed(&env, &red).is_ok(),
                "R10-S1-02b: post-whnf benign Borrow type must satisfy Subject Reduction"
            );
        }

        // ------------------------------------------------------------------
        // R10-S1-03 (HIGH): `sigma_snd_usage` must NOT grant `Usage::Many`
        // for unknown `Term::Var(_)` `snd_ty` (prevents SR failure on `Type(0)` / `Cursor`).
        // ------------------------------------------------------------------
        {
            let env = Env::new();
            let t = Term::app(
                Term::lam(
                    Usage::Zero,
                    Term::type_u(1),
                    Term::lam(
                        Usage::Many,
                        Term::sigma(Usage::Many, Term::UnitTy, Term::Var(1)),
                        Term::let_pair(Term::Var(0), Term::UnitVal),
                    ),
                ),
                Term::type_u(0),
            );
            assert!(
                infer_closed(&env, &t).is_err(),
                "R10-S1-03: dropping unknown Var(_) snd_ty in LetPair must be rejected pre-whnf (matches post-whnf)"
            );
        }

        // ------------------------------------------------------------------
        // R10-S1-04 (HIGH): Metering in `TypeWalk::with_visit` & `abelian_eq`
        // must abort multi-GiB heap-churn DoS rapidly with `ReductionFuelExhausted`!
        // ------------------------------------------------------------------
        {
            // (a) `big_ty : Val(0, UNR)` completes in O(1) without cloning 4 MiB, while
            //     non-bottom `big_ty_lin : Val(0, LINEAR)` triggers metered WHNF and aborts cleanly!
            let mut env = Env::new();
            env.register_inductive(
                "BoxB",
                vec![(Usage::Zero, Term::BytesTy)],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            let payload = vec![0u8; 4_194_304];
            env.insert_transparent(
                GlobalKey::slot("big_ty"),
                Term::type_u(0),
                Term::DataTy {
                    name: "BoxB".into(),
                    args: vec![Term::BytesVal(payload.clone())],
                },
            );
            env.insert_transparent(
                GlobalKey::slot("big_ty_lin"),
                Term::val_sort(0, ResourceMode::LINEAR),
                Term::DataTy {
                    name: "BoxB".into(),
                    args: vec![Term::BytesVal(payload.clone())],
                },
            );
            reg_rec(&mut env, "WideUnr", &[Sort::TYPE0; 200]);
            reg_rec(
                &mut env,
                "WideLin",
                &[Sort::Val(0, ResourceMode::LINEAR); 200],
            );
            let t0 = std::time::Instant::now();
            assert_eq!(
                infer_closed(&env, &rec_ty("WideUnr", vec![Term::slot("big_ty"); 200])).unwrap(),
                Term::type_u(0),
                "R10-S1-04a: Val(0, UNR) DataTy checks in O(1) without cloning 4 MiB payload"
            );
            let res_a = infer_closed(
                &env,
                &rec_ty("WideUnr", vec![Term::slot("big_ty_lin"); 200]),
            );
            assert!(
                matches!(res_a, Err(KernelError::ReductionFuelExhausted)),
                "R10-S1-04a: metered WHNF on large DataTy args must abort cleanly, got {res_a:?}"
            );
            assert!(
                t0.elapsed().as_millis() < 1_000,
                "R10-S1-04a: took {:?}",
                t0.elapsed()
            );

            // (b) Without Abelian `def_eq` (Workstream A1), comparing a 4 MiB neutral `Term::Borrow`
            //     against `x + 1` fails structural `def_eq` immediately in O(1) without cloning!
            let mut env2 = Env::new();
            env2.insert_opaque(GlobalKey::slot("x"), Term::u64_ty());
            env2.insert_transparent(
                GlobalKey::slot("big_bor"),
                Term::u64_ty(),
                Term::borrow(Term::BytesVal(payload), Term::u64_val(0), Term::Var(0)),
            );
            let p1 = Term::slot("big_bor");
            let p2 = Term::prim(
                PrimOp::IntAddWrap(IntKind::U64),
                vec![Term::slot("x"), Term::u64_val(1)],
            );
            let eq_ty = Term::eq(Term::u64_ty(), p1.clone(), p2);
            let pf = Term::refl(Term::u64_ty(), p1);
            let t1 = std::time::Instant::now();
            let res_b = check(&env2, &pf, &eq_ty);
            assert!(
                res_b.is_err(),
                "R10-S1-04b: big_bor vs x + 1 must fail immediately without cloning 4 MiB Borrow, got {res_b:?}"
            );
            assert!(
                t1.elapsed().as_millis() < 100,
                "R10-S1-04b: took {:?}",
                t1.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R10-S1-05 (HIGH): `def_eq_inner` -> `try_infer_zero` -> `def_eq`
        // `MAX_WHNF_DEPTH` reset amplification MUST NOT overflow a 2 MiB debug stack!
        // ------------------------------------------------------------------
        {
            let h = std::thread::Builder::new()
                .stack_size(2 * 1024 * 1024)
                .spawn(|| {
                    let mut env = Env::new();
                    env.insert_opaque(GlobalKey::slot("P"), Term::prop());
                    env.insert_opaque(GlobalKey::slot("p1"), Term::slot("P"));
                    env.insert_opaque(GlobalKey::slot("p2"), Term::slot("P"));
                    env.insert_opaque(
                        GlobalKey::slot("F"),
                        Term::arrow(Usage::Many, Term::slot("P"), Term::type_u(0)),
                    );
                    for j in (0..=25).rev() {
                        if j == 25 {
                            env.insert_transparent(
                                GlobalKey::slot("A_25_0"),
                                Term::type_u(0),
                                Term::app(
                                    Term::slot("F"),
                                    Term::slot("p1"),
                                ),
                            );
                            env.insert_transparent(
                                GlobalKey::slot("B_25_0"),
                                Term::type_u(0),
                                Term::app(
                                    Term::slot("F"),
                                    Term::slot("p2"),
                                ),
                            );
                        } else {
                            let next_a = Term::slot(format!("A_{}_85", j + 1));
                            let next_b = Term::slot(format!("B_{}_85", j + 1));
                            let term_a_j = Term::borrow(
                                Term::app(
                                    Term::lam(
                                        Usage::Zero,
                                        Term::eq(Term::type_u(0), next_a.clone(), next_b),
                                        Term::UnitVal,
                                    ),
                                    Term::refl(Term::type_u(0), next_a),
                                ),
                                Term::UnitVal,
                                Term::slot("p1"),
                            );
                            env.insert_transparent(
                                GlobalKey::slot(format!("A_{j}_0")),
                                Term::type_u(0),
                                Term::app(Term::slot("F"), term_a_j),
                            );
                            env.insert_transparent(
                                GlobalKey::slot(format!("B_{j}_0")),
                                Term::type_u(0),
                                Term::app(
                                    Term::slot("F"),
                                    Term::slot("p2"),
                                ),
                            );
                        }
                        for k in 1..=85 {
                            env.insert_transparent(
                                GlobalKey::slot(format!("A_{j}_{k}")),
                                Term::type_u(0),
                                Term::lazy_ty(Term::slot(format!("A_{j}_{}", k - 1))),
                            );
                            env.insert_transparent(
                                GlobalKey::slot(format!("B_{j}_{k}")),
                                Term::type_u(0),
                                Term::lazy_ty(Term::slot(format!("B_{j}_{}", k - 1))),
                            );
                        }
                    }
                    let res = def_eq_with_locals(
                        &env,
                        &[],
                        &Term::slot("A_0_85"),
                        &Term::slot("B_0_85"),
                    );
                    assert!(
                        matches!(res, Err(KernelError::ReductionFuelExhausted)),
                        "R10-S1-05: def_eq_inner amplification must fail closed via DepthGuard, got {res:?}"
                    );
                })
                .unwrap();
            h.join().expect(
                "R10-S1-05: def_eq_inner depth amplification must not overflow 2 MiB stack",
            );
        }
    }

    #[test]
    fn audit_r11_s1_typehas_ctx_validate_borrow_metering_and_depth() {
        // ------------------------------------------------------------------
        // R11-S1-01 (CRITICAL): `TypeWalk::type_has` MUST shift `self.ctx`
        // under `LetPair`, `Match`, `Rec`/`Lam`, and `Borrow` (failing closed
        // if binder types cannot be inferred), rejecting first-class runtime
        // function escapes into `RecordVal`!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            reg_rec(&mut env, "PropBox1", &[Sort::Prop]);
            let sig_ty = Term::sigma(Usage::Zero, Term::type_u(0), Term::UnitTy);
            let t_ty = Term::let_pair(
                Term::Var(1),
                Term::pi(Usage::Many, Term::UnitTy, Term::Var(2)),
            );
            let fn_term = Term::lam(
                Usage::Many,
                sig_ty.clone(),
                Term::lam(
                    Usage::Zero,
                    Term::prop(),
                    Term::lam(
                        Usage::One,
                        t_ty.clone(),
                        rec_val("PropBox1", vec![t_ty.shift(1, 0)], vec![Term::Var(0)]),
                    ),
                ),
            );
            let arg0 = Term::pair(Usage::Zero, Term::UnitTy, Term::UnitVal, sig_ty);
            let arg1 = Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(true));
            let arg2 = Term::lam(Usage::Many, Term::UnitTy, Term::UnitVal);
            let exploit = Term::app(Term::app(Term::app(fn_term, arg0), arg1), arg2);
            assert!(
                infer_closed(&env, &exploit).is_err(),
                "R11-S1-01: unshifted LetPair in type_has MUST NOT allow first-class runtime closure in RecordVal"
            );
        }

        // ------------------------------------------------------------------
        // R11-S1-02 (HIGH): `validate_data_ty` MUST preserve local `ctx` for
        // `Prop`-sorted `Pi` under binders AND `validate_nested_data_tys` MUST
        // traverse `Term::Borrow`!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive_with_mode(
                "BoxP",
                vec![(Usage::Zero, Term::prop())],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![(Usage::One, Term::Var(0))],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let p_to_p = Term::pi(Usage::Zero, Term::prop(), Term::prop());
            let body_fn = Term::lam(
                Usage::Zero,
                p_to_p,
                Term::pi(
                    Usage::Zero,
                    Term::prop(),
                    Term::DataTy {
                        name: "BoxP".into(),
                        args: vec![Term::app(Term::Var(1), Term::Var(0))],
                    },
                ),
            );
            let arg_fn = Term::lam(
                Usage::Zero,
                Term::prop(),
                Term::pi(Usage::Many, Term::UnitTy, Term::Var(1)),
            );
            let e = Term::app(body_fn, arg_fn);
            let ty_pre = infer_closed(&env, &e).expect("R11-S1-02a pre-WHNF must typecheck");
            let red = whnf(&env, &e, 4096).unwrap();
            let ty_post = infer_closed(&env, &red)
                .expect("R11-S1-02a post-WHNF must preserve Subject Reduction with ctx");
            assert!(def_eq_with_locals(&env, &[], &ty_pre, &ty_post).unwrap());

            // (b) `validate_nested_data_tys` must reject `Box(LinTok)` nested inside `Term::Borrow`!
            env.register_inductive_with_mode(
                "LinTok",
                vec![],
                vec![CtorDecl {
                    name: "MkTok".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            env.register_inductive(
                "UnrBox",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![CtorDecl {
                    name: "MkBox".into(),
                    fields: vec![(Usage::Many, Term::Var(0))],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            env.register_inductive_with_mode(
                "WrapBor",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![CtorDecl {
                    name: "MkW".into(),
                    fields: vec![(
                        Usage::One,
                        Term::borrow(
                            Term::UnitVal,
                            Term::UnitVal,
                            Term::DataTy {
                                name: "UnrBox".into(),
                                args: vec![Term::Var(2)],
                            },
                        ),
                    )],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let bad = Term::DataTy {
                name: "WrapBor".into(),
                args: vec![Term::DataTy {
                    name: "LinTok".into(),
                    args: vec![],
                }],
            };
            assert!(
                infer_closed(&env, &bad).is_err(),
                "R11-S1-02b: WrapBor(LinTok) hiding UnrBox(LinTok) inside Term::Borrow MUST be rejected"
            );
        }

        // ------------------------------------------------------------------
        // R11-S1-03 (HIGH): `TypeWalk::type_has` MUST NOT walk value-level
        // terms and falsely reject valid non-escaping local `Lam(BorrowTy)`
        // annotations inside `Eq`/`Let`/`If`/`Match`/`DataTy` after WHNF!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            reg_rec(&mut env, "PropBox1", &[Sort::Prop]);
            let val = Term::borrow(
                Term::lam(Usage::Many, Term::borrow_ty(Term::UnitTy), Term::UnitVal),
                Term::UnitVal,
                Term::borrow(
                    Term::UnitVal,
                    Term::app(Term::Var(2), Term::Var(0)),
                    Term::UnitVal,
                ),
            );
            assert_eq!(infer_closed(&env, &val).unwrap(), Term::UnitTy);
            let e = Term::let_in(
                Usage::Many,
                Term::UnitTy,
                val,
                rec_ty(
                    "PropBox1",
                    vec![Term::eq(Term::UnitTy, Term::Var(0), Term::UnitVal)],
                ),
            );
            let ty_pre = infer_closed(&env, &e).expect("R11-S1-03 pre-WHNF must pass");
            let red = whnf(&env, &e, 4096).unwrap();
            let ty_post = infer_closed(&env, &red).expect(
                "R11-S1-03 post-WHNF must preserve Subject Reduction for local Lam(BorrowTy)",
            );
            assert!(def_eq_with_locals(&env, &[], &ty_pre, &ty_post).unwrap());
        }

        // ------------------------------------------------------------------
        // R11-S1-04 (HIGH): Unmetered heap-churn DoS via `TypeWalk::with_ctx`
        // (`ctx.to_vec()`), `Term::Global` (`d.ty.clone()`), and `type_props`
        // (`target.clone()`) MUST be eliminated / metered against `INFER_STEPS`!
        // ------------------------------------------------------------------
        {
            // Vector B (`Term::Global` cloning 4 MiB type 400 times -> must exhaust budget fast!)
            let mut env = Env::new();
            let big_ty = Term::let_in(
                Usage::Many,
                Term::BytesTy,
                Term::BytesVal(vec![0u8; 4 * 1024 * 1024]),
                Term::u64_ty(),
            );
            env.insert_opaque(GlobalKey::slot("g_big"), big_ty);
            let mut chain = Term::UnitVal;
            for _ in 0..10 {
                chain = Term::let_in(Usage::Many, Term::u64_ty(), Term::slot("g_big"), chain);
            }
            assert!(
                matches!(
                    infer_closed(&env, &chain),
                    Err(KernelError::ReductionFuelExhausted)
                ),
                "R11-S1-04b: repeated Term::Global clone of 4 MiB type must exhaust metered fuel"
            );

            // Vector C (non-bottom sort triggering WHNF refinement on 4 MiB Borrow.target -> metered fuel!)
            let mut env2 = Env::new();
            reg_rec(
                &mut env2,
                "Rec10Lin",
                &[Sort::Val(0, ResourceMode::LINEAR); 10],
            );
            let big_bor = Term::borrow(
                Term::BytesVal(vec![0u8; 4 * 1024 * 1024]),
                Term::UnitTy,
                Term::Var(0),
            );
            env2.insert_transparent(
                GlobalKey::slot("big_bor_ty"),
                Term::val_sort(0, ResourceMode::LINEAR),
                big_bor,
            );
            let rec = rec_ty(
                "Rec10Lin",
                vec![Term::sigma(Usage::Many, Term::slot("big_bor_ty"), Term::UnitTy); 10],
            );
            assert!(
                matches!(
                    infer_closed(&env2, &rec),
                    Err(KernelError::ReductionFuelExhausted)
                ),
                "R11-S1-04c: repeated WHNF clone of 4 MiB Borrow.target must exhaust metered fuel"
            );
        }

        // ------------------------------------------------------------------
        // R11-S1-05 (HIGH): Mutual `check_type_level_term` / `TypeWalk::type_has`
        // depth amplification MUST fail closed via `DepthGuard` without overflowing
        // a 2 MiB debug stack!
        // ------------------------------------------------------------------
        {
            let h = std::thread::Builder::new()
                .stack_size(2 * 1024 * 1024)
                .spawn(|| {
                    let mut env = Env::new();
                    reg_rec(&mut env, "Box0", &[Sort::TYPE0]);
                    let mut pi_tys = vec![Term::type_u(0)];
                    for k in 1..=28 {
                        pi_tys.push(Term::pi(Usage::Many, Term::UnitTy, pi_tys[k - 1].clone()));
                    }
                    let pi_28 = pi_tys[28].clone();
                    for j in 0..=45 {
                        let target_j = if j < 45 {
                            Term::let_in(
                                Usage::Zero,
                                pi_28.clone(),
                                Term::slot(format!("C_{}_28", j + 1)),
                                Term::UnitVal,
                            )
                        } else {
                            Term::UnitVal
                        };
                        env.insert_transparent(
                            GlobalKey::slot(format!("L_{j}_0")),
                            Term::type_u(0),
                            Term::borrow(target_j, Term::UnitVal, Term::UnitTy),
                        );
                        for k in 1..=28 {
                            env.insert_transparent(
                                GlobalKey::slot(format!("L_{j}_{k}")),
                                Term::type_u(0),
                                Term::lazy_ty(Term::slot(format!("L_{j}_{}", k - 1))),
                            );
                        }
                        env.insert_transparent(
                            GlobalKey::slot(format!("C_{j}_0")),
                            Term::type_u(0),
                            rec_ty("Box0", vec![Term::slot(format!("L_{j}_28"))]),
                        );
                        for (k, pty) in pi_tys.iter().enumerate().skip(1) {
                            env.insert_transparent(
                                GlobalKey::slot(format!("C_{j}_{k}")),
                                pty.clone(),
                                Term::lam(
                                    Usage::Many,
                                    Term::UnitTy,
                                    Term::slot(format!("C_{j}_{}", k - 1)),
                                ),
                            );
                        }
                    }
                    let term =
                        Term::let_in(Usage::Zero, pi_28, Term::slot("C_0_28"), Term::UnitVal);
                    // Under stratified sorts, the old type_has/check_type_level_term amplification
                    // completes in O(1) without overflowing; ALSO test a 100-deep LazyTy directly
                    // against `DepthGuard` on the 2 MiB debug stack!
                    assert_eq!(infer_closed(&env, &term).unwrap(), Term::UnitTy);
                    let mut deep_lz = Term::u64_ty();
                    for _ in 0..100 {
                        deep_lz = Term::lazy_ty(deep_lz);
                    }
                    assert!(matches!(
                        infer_closed(&env, &deep_lz),
                        Err(KernelError::ReductionFuelExhausted)
                    ));
                })
                .unwrap();
            h.join().expect(
                "R11-S1-05: mutual type_has/check_type_level_term amplification must not overflow 2 MiB stack",
            );
        }

        // ------------------------------------------------------------------
        // R11-S1-06 (MEDIUM): Exhausting `INFER_STEPS` in a prior call MUST
        // NOT poison subsequent `is_copyable_type`, `type_resource_mode`, or
        // `def_eq_with_locals` calls on the same thread!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive(
                "Nat",
                vec![],
                vec![
                    CtorDecl {
                        name: "Z".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    },
                    CtorDecl {
                        name: "S".into(),
                        fields: vec![(
                            Usage::Many,
                            Term::DataTy {
                                name: "Nat".into(),
                                args: vec![],
                            },
                        )],
                        ret_indices: vec![],
                    },
                ],
            )
            .unwrap();
            // Exhaust `INFER_STEPS` on this thread first:
            let big = Term::BytesVal(vec![0u8; 4 * 1024 * 1024]);
            let mut env_ex = Env::new();
            env_ex.insert_opaque(
                GlobalKey::slot("g"),
                Term::let_in(Usage::Many, Term::BytesTy, big.clone(), Term::u64_ty()),
            );
            let _ = whnf(
                &env_ex,
                &Term::let_in(
                    Usage::Many,
                    Term::BytesTy,
                    big.clone(),
                    Term::let_in(
                        Usage::Many,
                        Term::BytesTy,
                        big.clone(),
                        Term::let_in(
                            Usage::Many,
                            Term::BytesTy,
                            big.clone(),
                            Term::let_in(
                                Usage::Many,
                                Term::BytesTy,
                                big.clone(),
                                Term::let_in(Usage::Many, Term::BytesTy, big.clone(), Term::Var(0)),
                            ),
                        ),
                    ),
                ),
                usize::MAX,
            );
            let nat = Term::DataTy {
                name: "Nat".into(),
                args: vec![],
            };
            assert!(
                is_copyable_type(&env, &nat),
                "R11-S1-06a: is_copyable_type(Nat) must remain true after prior INFER_STEPS exhaustion"
            );
            assert_eq!(
                type_resource_mode(&env, &nat),
                ResourceMode::UNRESTRICTED,
                "R11-S1-06b: type_resource_mode(Nat) must remain UNRESTRICTED after prior INFER_STEPS exhaustion"
            );
            let t = Term::BytesVal(vec![1u8; 256]);
            assert_eq!(
                def_eq_with_locals(&env, &[], &t, &t.clone()),
                Ok(true),
                "R11-S1-06c: def_eq_with_locals must reset INFER_STEPS before term_eq_metered"
            );
        }
    }

    #[test]
    fn audit_r12_s1_borrow_field_sr_validate_data_and_type_has() {
        // ------------------------------------------------------------------
        // R12-S1-01 (HIGH): Closed-term Subject Reduction via `borrow_field_ty`
        // in `Term::Proj` and `Term::Match`! Polymorphic/unknown-copyability
        // borrowed fields MUST NOT infer `BorrowTy(Var)` pre-WHNF and bare
        // `U64` post-WHNF.
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            // (a) `Term::Match` on `&Box(T)` with polymorphic `T`:
            env.register_inductive(
                "Box",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![CtorDecl {
                    name: "MkBox".into(),
                    fields: vec![(Usage::Many, Term::Var(0))],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            let f_proj = Term::lam(
                Usage::Zero,
                Term::type_u(0),
                Term::lam(
                    Usage::Many,
                    Term::borrow_ty(rec_ty("Box", vec![Term::Var(0)])),
                    Term::app(
                        Term::lam(Usage::Many, Term::borrow_ty(Term::Var(1)), Term::UnitVal),
                        rec_proj(Term::Var(0), 1, 0, Term::borrow_ty(Term::Var(1))),
                    ),
                ),
            );
            let e_proj = Term::app(f_proj, Term::u64_ty());
            if let Ok(ty_pre) = infer_closed(&env, &e_proj) {
                let red = whnf(&env, &e_proj, 4096).unwrap();
                let ty_post = infer_closed(&env, &red).expect(
                    "R12-S1-01a: if Match-proj on &Box(T) checks pre-WHNF, post-WHNF MUST also check (Subject Reduction)",
                );
                assert!(def_eq_with_locals(&env, &[], &ty_pre, &ty_post).unwrap());
            }

            // (b) `Term::Match` on `&Box(T)` with polymorphic `T`:
            let f_match = Term::lam(
                Usage::Zero,
                Term::type_u(0),
                Term::lam(
                    Usage::Many,
                    Term::borrow_ty(Term::DataTy {
                        name: "Box".into(),
                        args: vec![Term::Var(0)],
                    }),
                    Term::Match {
                        motive_arity: 0,
                        scrutinee: Term::Var(0).into(),
                        ret_ty: Term::UnitTy.into(),
                        arms: vec![MatchArm {
                            ctor_idx: 0,
                            field_count: 1,
                            body: Term::app(
                                Term::lam(
                                    Usage::Many,
                                    Term::borrow_ty(Term::Var(2)),
                                    Term::UnitVal,
                                ),
                                Term::Var(0),
                            ),
                        }],
                    },
                ),
            );
            let e_match = Term::app(f_match, Term::u64_ty());
            if let Ok(ty_pre) = infer_closed(&env, &e_match) {
                let red = whnf(&env, &e_match, 4096).unwrap();
                let ty_post = infer_closed(&env, &red).expect(
                    "R12-S1-01b: if Match on &Box(T) checks pre-WHNF, post-WHNF MUST also check (Subject Reduction)",
                );
                assert!(def_eq_with_locals(&env, &[], &ty_pre, &ty_post).unwrap());
            }

            // (c) Concrete non-copyable & opaque borrowed fields MUST still work cleanly!
            env.insert_opaque(
                GlobalKey::slot("Cursor"),
                Term::val_sort(0, ResourceMode::LINEAR),
            );
            reg_rec(&mut env, "BoxLin", &[Sort::Val(0, ResourceMode::LINEAR)]);
            let ok_cur = Term::lam(
                Usage::Many,
                Term::borrow_ty(rec_ty("BoxLin", vec![Term::slot("Cursor")])),
                Term::app(
                    Term::lam(
                        Usage::Many,
                        Term::borrow_ty(Term::slot("Cursor")),
                        Term::UnitVal,
                    ),
                    rec_proj(Term::Var(0), 1, 0, Term::borrow_ty(Term::slot("Cursor"))),
                ),
            );
            infer_closed(&env, &ok_cur).expect(
                "R12-S1-01c: projecting concrete opaque Cursor from &BoxLin yields &Cursor",
            );
        }

        // ------------------------------------------------------------------
        // R12-S1-02 (HIGH): `validate_nested_data_tys` / `validate_data_ty`
        // MUST inspect `App`/`Borrow.target`/`Usage::Zero` fields and fail
        // closed instead of silently returning `Ok(())` or using unshifted ctx!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive_with_mode(
                "LinTok",
                vec![],
                vec![CtorDecl {
                    name: "MkTok".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            env.register_inductive(
                "UnrBox",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![CtorDecl {
                    name: "MkBox".into(),
                    fields: vec![(Usage::Many, Term::Var(0))],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            env.register_inductive_with_mode(
                "WrapApp",
                vec![
                    (
                        Usage::Zero,
                        Term::pi(Usage::Zero, Term::type_u(0), Term::type_u(0)),
                    ),
                    (Usage::Zero, Term::type_u(0)),
                ],
                vec![CtorDecl {
                    name: "MkWA".into(),
                    fields: vec![(
                        Usage::One,
                        Term::app(
                            Term::Var(1),
                            Term::DataTy {
                                name: "UnrBox".into(),
                                args: vec![Term::Var(0)],
                            },
                        ),
                    )],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let lin_tok = Term::DataTy {
                name: "LinTok".into(),
                args: vec![],
            };

            // (a) `WrapApp` with `App(Var(0), UnrBox(LinTok))`: must reject pre-WHNF!
            let e_app = Term::app(
                Term::lam(
                    Usage::Zero,
                    Term::pi(Usage::Zero, Term::type_u(0), Term::type_u(0)),
                    Term::DataTy {
                        name: "WrapApp".into(),
                        args: vec![Term::Var(0), lin_tok.clone()],
                    },
                ),
                Term::lam(Usage::Zero, Term::type_u(0), Term::Var(0)),
            );
            assert!(
                infer_closed(&env, &e_app).is_err(),
                "R12-S1-02a: WrapApp(F, LinTok) containing UnrBox(LinTok) inside App MUST be rejected pre-WHNF"
            );

            // (b) Direct `Borrow.target` holding `UnrBox(LinTok)`:
            env.register_inductive_with_mode(
                "WrapBorTarget",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![CtorDecl {
                    name: "MkWB".into(),
                    fields: vec![(
                        Usage::One,
                        Term::borrow(
                            Term::DataTy {
                                name: "UnrBox".into(),
                                args: vec![Term::Var(0)],
                            },
                            Term::UnitVal,
                            Term::UnitTy,
                        ),
                    )],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            assert!(
                infer_closed(
                    &env,
                    &Term::DataTy {
                        name: "WrapBorTarget".into(),
                        args: vec![lin_tok.clone()],
                    }
                )
                .is_err(),
                "R12-S1-02b: WrapBorTarget(LinTok) with ill-formed UnrBox(LinTok) in Borrow.target MUST be rejected"
            );

            // (c) `Usage::Zero` field holding `UnrBox(LinTok)`:
            env.register_inductive_with_mode(
                "WrapZero",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![CtorDecl {
                    name: "MkWZ".into(),
                    fields: vec![(
                        Usage::Zero,
                        Term::DataTy {
                            name: "UnrBox".into(),
                            args: vec![Term::Var(0)],
                        },
                    )],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            assert!(
                infer_closed(
                    &env,
                    &Term::DataTy {
                        name: "WrapZero".into(),
                        args: vec![lin_tok],
                    }
                )
                .is_err(),
                "R12-S1-02c: WrapZero(LinTok) with ill-formed UnrBox(LinTok) in Usage::Zero field MUST be rejected"
            );
        }

        // ------------------------------------------------------------------
        // R12-S1-03 (HIGH): `TypeWalk::type_has` MUST NOT walk value-level
        // subterms in `Proj`/`RecordVal`/`App.fun`!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            reg_rec(&mut env, "Box0", &[Sort::TYPE0]);
            reg_rec(
                &mut env,
                "PairUT",
                &[Sort::TYPE0, Sort::Val(1, ResourceMode::UNRESTRICTED)],
            );
            let bor_fn_ty = Term::pi(Usage::Many, Term::borrow_ty(Term::UnitTy), Term::UnitTy);
            let g = Term::borrow(
                Term::UnitVal,
                Term::UnitVal,
                Term::lam(Usage::Many, bor_fn_ty, Term::UnitVal),
            );
            let val = Term::app(
                g,
                Term::lam(Usage::Many, Term::borrow_ty(Term::UnitTy), Term::UnitVal),
            );
            let e = Term::let_in(
                Usage::Many,
                Term::UnitTy,
                val,
                Term::lam(
                    Usage::Many,
                    Term::BoolTy,
                    rec_ty(
                        "Box0",
                        vec![rec_proj(
                            Term::If {
                                cond: Term::Var(0).into(),
                                then_br: rec_val(
                                    "PairUT",
                                    vec![Term::UnitTy, Term::type_u(0)],
                                    vec![Term::Var(1), Term::UnitTy],
                                )
                                .into(),
                                else_br: rec_val(
                                    "PairUT",
                                    vec![Term::UnitTy, Term::type_u(0)],
                                    vec![Term::UnitVal, Term::UnitTy],
                                )
                                .into(),
                            },
                            2,
                            1,
                            Term::type_u(0),
                        )],
                    ),
                ),
            );
            let ty_pre = infer_closed(&env, &e).expect("R12-S1-03 pre-WHNF must pass");
            let red = whnf(&env, &e, 4096).unwrap();
            let ty_post = infer_closed(&env, &red).expect(
                "R12-S1-03 post-WHNF must preserve Subject Reduction when value-level App sits inside RecordVal",
            );
            assert!(def_eq_with_locals(&env, &[], &ty_pre, &ty_post).unwrap());
        }
    }

    #[test]
    fn audit_r13_s1_type_props_type_level_and_nested_data_tys() {
        // ------------------------------------------------------------------
        // R13-S1-01 (HIGH): `TypeWalk::type_props` MUST be invariant under
        // `def_eq` for `Term::Sigma` and `Term::Borrow` (closed-term SR)!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            reg_rec(
                &mut env,
                "Box1",
                &[Sort::Val(1, ResourceMode::UNRESTRICTED)],
            );
            // (1a) `Sigma(0, Type 0, (λ~_:Type 0. Unit) Var(0))` vs `Sigma(0, Type 0, Unit)`
            let t1 = Term::sigma(
                Usage::Zero,
                Term::type_u(0),
                Term::app(
                    Term::lam(Usage::Zero, Term::type_u(0), Term::UnitTy),
                    Term::Var(0),
                ),
            );
            let t2 = Term::sigma(Usage::Zero, Term::type_u(0), Term::UnitTy);
            assert!(def_eq_with_locals(&env, &[], &t1, &t2).unwrap());
            assert_eq!(
                is_copyable_type(&env, &t1),
                is_copyable_type(&env, &t2),
                "R13-S1-01a: def_eq Sigma types must agree on is_copyable_type"
            );
            let r1 = rec_ty("Box1", vec![t1.clone()]);
            let r2_val = rec_val(
                "Box1",
                vec![t2.clone()],
                vec![Term::pair(
                    Usage::Zero,
                    Term::UnitTy,
                    Term::UnitVal,
                    t2.clone(),
                )],
            );
            let e = Term::app(
                Term::lam(
                    Usage::One,
                    r1,
                    Term::borrow(
                        Term::Var(0),
                        Term::app(
                            Term::lam(Usage::Many, Term::borrow_ty(t1.clone()), Term::UnitVal),
                            rec_proj(Term::Var(0), 1, 0, Term::borrow_ty(t1.clone())),
                        ),
                        Term::Var(1),
                    ),
                ),
                r2_val,
            );
            // Now both `t1` and `t2` are `Copyable`, so `Proj(&r1, "x")` has type `t1` (not `&t1`),
            // rejecting `e` pre-WHNF OR if pre-WHNF accepts any term, post-WHNF MUST also accept it!
            if let Ok(ty_pre) = infer_closed(&env, &e) {
                let red = whnf(&env, &e, 4096).unwrap();
                let ty_post = infer_closed(&env, &red).expect(
                    "R13-S1-01a: Subject Reduction MUST hold across def_eq Sigma in Borrow/Proj",
                );
                assert!(def_eq_with_locals(&env, &[], &ty_pre, &ty_post).unwrap());
            }

            // (1b) `Borrow((), (λ_:&Unit. Unit) Var(0), Var(0))` vs `Borrow((), Unit, Var(0))`
            let b1 = Term::borrow(
                Term::UnitVal,
                Term::app(
                    Term::lam(Usage::Many, Term::borrow_ty(Term::UnitTy), Term::UnitTy),
                    Term::Var(0),
                ),
                Term::Var(0),
            );
            let b2 = Term::borrow(Term::UnitVal, Term::UnitTy, Term::Var(0));
            assert!(def_eq_with_locals(&env, &[], &b1, &b2).unwrap());
            assert_eq!(
                is_copyable_type(&env, &b1),
                is_copyable_type(&env, &b2),
                "R13-S1-01b: def_eq Borrow types must agree on is_copyable_type"
            );
            let sig1 = Term::sigma(
                Usage::Many,
                Term::BoolTy,
                Term::If {
                    cond: Term::Var(0).into(),
                    then_br: Term::UnitTy.into(),
                    else_br: b1.into(),
                },
            );
            let sig2 = Term::sigma(
                Usage::Many,
                Term::BoolTy,
                Term::If {
                    cond: Term::Var(0).into(),
                    then_br: Term::UnitTy.into(),
                    else_br: b2.into(),
                },
            );
            let p1 = Term::pair(Usage::Many, Term::BoolVal(true), Term::UnitVal, sig1);
            let p2 = Term::pair(
                Usage::Many,
                Term::BoolVal(true),
                Term::UnitVal,
                sig2.clone(),
            );
            let e_alt = Term::app(
                Term::lam(
                    Usage::Many,
                    sig2,
                    Term::lam(Usage::Many, Term::UnitTy, Term::try_alt(Term::Var(1), p2)),
                ),
                p1,
            );
            let ty_pre = infer_closed(&env, &e_alt).expect("R13-S1-01b pre-WHNF must succeed");
            let red = whnf(&env, &e_alt, 4096).unwrap();
            let ty_post = infer_closed(&env, &red)
                .expect("R13-S1-01b: Subject Reduction MUST hold across def_eq Borrow in TryAlt");
            assert!(def_eq_with_locals(&env, &[], &ty_pre, &ty_post).unwrap());
        }

        // ------------------------------------------------------------------
        // R13-S1-02 (HIGH): `check_prop_borrow` and `may_contain_type_or_prop`
        // MUST stay unified so Type Regularity & Subject Reduction hold for
        // `RecordTy([("p", Prop)])` AND opaque `Global("X") : Type(0)`!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            reg_rec(&mut env, "Box0", &[Sort::TYPE0]);
            let p_ty = rec_ty("Box0", vec![Term::prop()]);
            let p_val = rec_val(
                "Box0",
                vec![Term::prop()],
                vec![Term::eq(Term::UnitTy, Term::UnitVal, Term::UnitVal)],
            );
            let bor_fn_ty = Term::pi(Usage::Many, Term::borrow_ty(Term::UnitTy), Term::UnitTy);
            let g = Term::borrow(
                Term::UnitVal,
                Term::UnitVal,
                Term::lam(Usage::Many, bor_fn_ty, p_val.clone()),
            );
            let val = Term::app(
                g,
                Term::lam(Usage::Many, Term::borrow_ty(Term::UnitTy), Term::UnitVal),
            );
            // (2a) `Let(0, {p: Prop}, val, λ_:Unit. Refl({p: Prop}, Var(1)))`
            let e_a = Term::let_in(
                Usage::Zero,
                p_ty.clone(),
                val.clone(),
                Term::lam(
                    Usage::Many,
                    Term::UnitTy,
                    Term::refl(p_ty.clone(), Term::Var(1)),
                ),
            );
            if let Ok(ty_pre) = infer_closed(&env, &e_a) {
                infer_closed(&env, &ty_pre).expect("R13-S1-02a: Type Regularity MUST hold");
                let red = whnf(&env, &e_a, 4096).unwrap();
                let ty_post = infer_closed(&env, &red)
                    .expect("R13-S1-02a: Subject Reduction MUST hold on Prop-record val");
                assert!(def_eq_with_locals(&env, &[], &ty_pre, &ty_post).unwrap());
            }

            // (2b) Opaque `X : Type(0)` with `x0 : X` in RecordTy/Proj/If/RecordVal:
            let mut env_x = Env::new();
            reg_rec(&mut env_x, "Box0", &[Sort::TYPE0]);
            reg_rec(
                &mut env_x,
                "PairXT",
                &[Sort::TYPE0, Sort::Val(1, ResourceMode::UNRESTRICTED)],
            );
            env_x.insert_opaque(GlobalKey::slot("X"), Term::type_u(0));
            env_x.insert_opaque(GlobalKey::slot("x0"), Term::slot("X"));
            let x_ty = Term::slot("X");
            let x0 = Term::slot("x0");
            let bor_fn_ty_x = Term::pi(Usage::Many, Term::borrow_ty(Term::UnitTy), Term::UnitTy);
            let g_x = Term::borrow(
                Term::UnitVal,
                Term::UnitVal,
                Term::lam(Usage::Many, bor_fn_ty_x, x0.clone()),
            );
            let val_x = Term::app(
                g_x,
                Term::lam(Usage::Many, Term::borrow_ty(Term::UnitTy), Term::UnitVal),
            );
            let e_b = Term::let_in(
                Usage::Zero,
                x_ty.clone(),
                val_x,
                Term::lam(
                    Usage::Many,
                    Term::BoolTy,
                    rec_ty(
                        "Box0",
                        vec![rec_proj(
                            Term::If {
                                cond: Term::Var(0).into(),
                                then_br: rec_val(
                                    "PairXT",
                                    vec![x_ty.clone(), Term::type_u(0)],
                                    vec![Term::Var(1), Term::UnitTy],
                                )
                                .into(),
                                else_br: rec_val(
                                    "PairXT",
                                    vec![x_ty, Term::type_u(0)],
                                    vec![x0, Term::UnitTy],
                                )
                                .into(),
                            },
                            2,
                            1,
                            Term::type_u(0),
                        )],
                    ),
                ),
            );
            if let Ok(ty_pre) = infer_closed(&env_x, &e_b) {
                infer_closed(&env_x, &ty_pre).expect("R13-S1-02b: Type Regularity MUST hold");
                let red = whnf(&env_x, &e_b, 4096).unwrap();
                let ty_post = infer_closed(&env_x, &red)
                    .expect("R13-S1-02b: Subject Reduction MUST hold on opaque X : Type(0)");
                assert!(def_eq_with_locals(&env_x, &[], &ty_pre, &ty_post).unwrap());
            }
        }

        // ------------------------------------------------------------------
        // R13-S1-03 (MEDIUM): `validate_nested_data_tys` MUST check `DataTy`
        // parameter arguments (`check_type_level_term(..., decl.mode)`) so
        // `LinWrap(LinTok)` cannot sneak an ill-typed `UnrPhantom(LinTok)`
        // into `Match` context!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive_with_mode(
                "LinTok",
                vec![],
                vec![CtorDecl {
                    name: "MkTok".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            env.register_inductive_with_mode(
                "UnrPhantom",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![CtorDecl {
                    name: "MkP".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::UNRESTRICTED,
            )
            .unwrap();
            reg_rec(&mut env, "Box0", &[Sort::TYPE0]);
            env.register_inductive_with_mode(
                "LinWrap",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![
                    CtorDecl {
                        name: "MkEmpty".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    },
                    CtorDecl {
                        name: "MkHas".into(),
                        fields: vec![(
                            Usage::Many,
                            rec_ty(
                                "Box0",
                                vec![Term::DataTy {
                                    name: "UnrPhantom".into(),
                                    args: vec![Term::Var(0)],
                                }],
                            ),
                        )],
                        ret_indices: vec![],
                    },
                ],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let lin_tok = Term::DataTy {
                name: "LinTok".into(),
                args: vec![],
            };
            assert!(
                infer_closed(
                    &env,
                    &Term::DataTy {
                        name: "LinWrap".into(),
                        args: vec![lin_tok],
                    }
                )
                .is_err(),
                "R13-S1-03: LinWrap(LinTok) containing ill-formed UnrPhantom(LinTok) MUST be rejected"
            );
        }
    }

    #[test]
    fn audit_r14_s1_defeq_abelian_prop_sigma_record_eta_and_validate() {
        // ------------------------------------------------------------------
        // R14-S1-01 (HIGH) — eliminated structurally by Workstream A1:
        // Without Abelian `def_eq`, `F(x - x)` and `F(0)` are NOT equated,
        // so congruence / Subject Reduction / Type Regularity hold trivially!
        // ------------------------------------------------------------------
        {
            let env = Env::new();
            let f_fn = Term::lam(
                Usage::Many,
                Term::u64_ty(),
                Term::If {
                    cond: Term::prim(
                        PrimOp::IntEq(IntKind::U64),
                        vec![Term::Var(0), Term::u64_val(0)],
                    )
                    .into(),
                    then_br: Term::UnitTy.into(),
                    else_br: Term::BoolTy.into(),
                },
            );
            let fn_ty = Term::arrow(Usage::Many, Term::u64_ty(), Term::type_u(0));
            let body = Term::lam(
                Usage::Zero,
                fn_ty,
                Term::lam(
                    Usage::Many,
                    Term::u64_ty(),
                    Term::lam(
                        Usage::One,
                        Term::app(Term::Var(1), Term::u64_val(0)),
                        Term::app(
                            Term::lam(
                                Usage::One,
                                Term::app(
                                    Term::Var(2),
                                    Term::prim(
                                        PrimOp::IntSubWrap(IntKind::U64),
                                        vec![Term::Var(1), Term::Var(1)],
                                    ),
                                ),
                                Term::Var(0),
                            ),
                            Term::Var(0),
                        ),
                    ),
                ),
            );
            let e = Term::app(body, f_fn);
            assert!(
                infer_closed(&env, &e).is_err(),
                "R14-S1-01: F(x - x) and F(0) must not be equated in purely structural def_eq"
            );
        }

        // ------------------------------------------------------------------
        // R14-S1-02 (HIGH): `Prop`-sorted `Sigma` MUST NOT eliminate via
        // `LetPair` into non-`Prop` types (`Type 0` / values), while `Prop -> Prop` works!
        // ------------------------------------------------------------------
        {
            let env = Env::new();
            let eq_u = Term::eq(Term::UnitTy, Term::UnitVal, Term::UnitVal);
            let refl_u = Term::refl(Term::UnitTy, Term::UnitVal);
            let p_ty = Term::sigma(Usage::Zero, eq_u.clone(), eq_u.clone());
            let p_closed = Term::pair(Usage::Zero, refl_u.clone(), refl_u, p_ty.clone());
            let f_fn = Term::lam(
                Usage::Many,
                p_ty.clone(),
                Term::let_pair(Term::Var(0), Term::UnitTy),
            );
            let fn_ty = Term::arrow(Usage::Many, p_ty.clone(), Term::type_u(0));
            let e = Term::app(
                Term::lam(
                    Usage::Zero,
                    fn_ty,
                    Term::lam(
                        Usage::Many,
                        p_ty.clone(),
                        Term::lam(
                            Usage::One,
                            Term::app(Term::Var(1), p_closed),
                            Term::app(
                                Term::lam(
                                    Usage::One,
                                    Term::app(Term::Var(2), Term::Var(1)),
                                    Term::Var(0),
                                ),
                                Term::Var(0),
                            ),
                        ),
                    ),
                ),
                f_fn,
            );
            assert!(
                infer_closed(&env, &e).is_err(),
                "R14-S1-02a: LetPair eliminating Prop-sorted Sigma into Type(0) MUST be rejected"
            );

            // Prop -> Prop elimination of Prop-sorted Sigma MUST still work!
            let prop_elim = Term::lam(
                Usage::Zero,
                p_ty.clone(),
                Term::let_pair(Term::Var(0), Term::Var(0)),
            );
            check(&env, &prop_elim, &Term::arrow(Usage::Zero, p_ty, eq_u))
                .expect("R14-S1-02b: Prop -> Prop LetPair elimination must still succeed");
        }

        // ------------------------------------------------------------------
        // R14-S1-03 (HIGH): Lean-style structure eta (and `Pi`-into-eta-structure)
        // MUST preserve `def_eq` transitivity, Subject Reduction, & Type Regularity!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            reg_rec(&mut env, "Rec0", &[]);
            let r0 = rec_ty("Rec0", vec![]);
            let r0_val = rec_val("Rec0", vec![], vec![]);
            let fn_ty = Term::arrow(Usage::Many, r0.clone(), Term::type_u(0));

            let e_reg = Term::lam(
                Usage::Zero,
                fn_ty.clone(),
                Term::lam(
                    Usage::Many,
                    r0.clone(),
                    Term::lam(
                        Usage::Many,
                        r0.clone(),
                        Term::lam(
                            Usage::Zero,
                            Term::app(Term::Var(2), Term::Var(1)),
                            Term::app(
                                Term::lam(
                                    Usage::Zero,
                                    Term::app(Term::Var(3), r0_val.clone()),
                                    Term::refl(Term::app(Term::Var(4), Term::Var(2)), Term::Var(0)),
                                ),
                                Term::Var(0),
                            ),
                        ),
                    ),
                ),
            );
            let ty_reg = infer_closed(&env, &e_reg).expect("R14-S1-03a: infer e_reg");
            infer_closed(&env, &ty_reg)
                .expect("R14-S1-03a: Type Regularity MUST hold across transitive Record-eta");

            let mk_t = |ret_arg: Term| {
                Term::pi(
                    Usage::Zero,
                    fn_ty.clone(),
                    Term::pi(
                        Usage::Many,
                        r0.clone(),
                        Term::pi(
                            Usage::Many,
                            r0.clone(),
                            Term::pi(
                                Usage::One,
                                Term::app(Term::Var(2), Term::Var(1)),
                                Term::app(Term::Var(3), ret_arg),
                            ),
                        ),
                    ),
                )
            };
            let t_mid = mk_t(r0_val);
            let t_r2 = mk_t(Term::Var(1));
            let id_r1 = Term::lam(
                Usage::Zero,
                fn_ty,
                Term::lam(
                    Usage::Many,
                    r0.clone(),
                    Term::lam(
                        Usage::Many,
                        r0.clone(),
                        Term::lam(
                            Usage::One,
                            Term::app(Term::Var(2), Term::Var(1)),
                            Term::Var(0),
                        ),
                    ),
                ),
            );
            let e_sr = Term::app(
                Term::lam(
                    Usage::One,
                    t_mid,
                    Term::lam(
                        Usage::Many,
                        Term::UnitTy,
                        Term::app(Term::lam(Usage::One, t_r2, Term::Var(0)), Term::Var(1)),
                    ),
                ),
                id_r1,
            );
            let ty_pre = infer_closed(&env, &e_sr).expect("R14-S1-03b: infer e_sr");
            let red = whnf(&env, &e_sr, 4096).unwrap();
            check(&env, &red, &ty_pre)
                .expect("R14-S1-03b: Subject Reduction MUST hold across transitive Record-eta");

            // Neutral `Pi`-into-eta-record `f1 == f2 : Unit -> {}` must also be transitive!
            let unit_to_r0 = Term::arrow(Usage::Many, Term::UnitTy, r0);
            let ctx = vec![(Usage::Many, unit_to_r0.clone()), (Usage::Many, unit_to_r0)];
            assert!(
                def_eq_with_locals(&env, &ctx, &Term::Var(1), &Term::Var(0)).unwrap(),
                "R14-S1-03c: neutral f1, f2 : Unit -> {{}} must be def_eq via type-directed Pi+Record eta"
            );
        }

        // ------------------------------------------------------------------
        // R14-S1-04 (MEDIUM): `validate_nested_data_tys` MUST enforce
        // type-level/substructural checks on `App`, `RecordVal`, `Pair`,
        // `LazyVal`, `Ctor`, and `Borrow`!
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.insert_opaque(
                GlobalKey::slot("UnrBox"),
                Term::arrow(Usage::Zero, Term::type_u(0), Term::type_u(0)),
            );
            env.register_inductive_with_mode(
                "LinTok",
                vec![],
                vec![CtorDecl {
                    name: "MkTok".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            env.register_inductive_with_mode(
                "LinAppSneak",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![CtorDecl {
                    name: "MkS".into(),
                    fields: vec![(Usage::One, Term::app(Term::slot("UnrBox"), Term::Var(0)))],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            reg_rec(
                &mut env,
                "BoxType1",
                &[Sort::Val(1, ResourceMode::UNRESTRICTED)],
            );
            let rec_ty_t = rec_ty("BoxType1", vec![Term::type_u(0)]);
            let rec_a = rec_val("BoxType1", vec![Term::type_u(0)], vec![Term::Var(0)]);
            env.register_inductive_with_mode(
                "LinRecSneak",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![CtorDecl {
                    name: "MkS".into(),
                    fields: vec![(Usage::Zero, Term::eq(rec_ty_t, rec_a.clone(), rec_a))],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let lin_tok = Term::DataTy {
                name: "LinTok".into(),
                args: vec![],
            };
            assert!(
                infer_closed(
                    &env,
                    &Term::DataTy {
                        name: "LinAppSneak".into(),
                        args: vec![lin_tok.clone()],
                    }
                )
                .is_err(),
                "R14-S1-04a: LinAppSneak(LinTok) sneaking UnrBox(LinTok) MUST be rejected"
            );
            assert!(
                infer_closed(
                    &env,
                    &Term::DataTy {
                        name: "LinRecSneak".into(),
                        args: vec![lin_tok],
                    }
                )
                .is_err(),
                "R14-S1-04b: LinRecSneak(LinTok) sneaking RecordVal(t=LinTok) MUST be rejected"
            );
        }
    }

    #[test]
    fn stratified_sorts_subsorting_soundness_and_subject_reduction() {
        let mut env = Env::new();
        env.register_inductive_with_mode(
            "LinTok",
            vec![],
            vec![CtorDecl {
                name: "MkL".into(),
                fields: vec![],
                ret_indices: vec![],
            }],
            ResourceMode::LINEAR,
        )
        .unwrap();
        env.register_inductive_with_mode(
            "UniqBuf",
            vec![],
            vec![CtorDecl {
                name: "MkU".into(),
                fields: vec![],
                ret_indices: vec![],
            }],
            ResourceMode::UNIQUE,
        )
        .unwrap();
        let lin_ty = Term::DataTy {
            name: "LinTok".into(),
            args: vec![],
        };
        let uniq_ty = Term::DataTy {
            name: "UniqBuf".into(),
            args: vec![],
        };

        // 1. Exact sort inference across all 4 stratified sort families:
        assert_eq!(
            infer_closed(&env, &Term::u64_ty()).unwrap(),
            Term::val_sort(0, ResourceMode::UNRESTRICTED)
        );
        assert_eq!(
            infer_closed(&env, &lin_ty).unwrap(),
            Term::val_sort(0, ResourceMode::LINEAR)
        );
        assert_eq!(
            infer_closed(&env, &uniq_ty).unwrap(),
            Term::val_sort(0, ResourceMode::UNIQUE)
        );
        assert_eq!(
            infer_closed(
                &env,
                &Term::arrow(Usage::Many, Term::u64_ty(), Term::u64_ty())
            )
            .unwrap(),
            Term::comp_sort(0)
        );
        assert_eq!(
            infer_closed(&env, &Term::borrow_ty(uniq_ty.clone())).unwrap(),
            Term::borrow_sort(0)
        );
        // Sort of sorts preserves stratification (`Comp(u): Comp(u+1)`, `Borrow(u): Borrow(u+1)`):
        assert_eq!(
            infer_closed(&env, &Term::comp_sort(0)).unwrap(),
            Term::comp_sort(1)
        );
        assert_eq!(
            infer_closed(&env, &Term::borrow_sort(0)).unwrap(),
            Term::borrow_sort(1)
        );

        // 2. Borrow universe CANNOT be equated or stored in data:
        assert!(
            infer_closed(
                &env,
                &Term::eq(
                    Term::borrow_sort(0),
                    Term::borrow_ty(Term::u64_ty()),
                    Term::borrow_ty(Term::u64_ty())
                )
            )
            .is_err(),
            "Eq at Borrow(0) must be rejected"
        );
        reg_rec(
            &mut env,
            "Box1",
            &[Sort::Val(1, ResourceMode::UNRESTRICTED)],
        );
        assert!(
            infer_closed(&env, &rec_ty("Box1", vec![Term::comp_sort(0)])).is_err(),
            "Box1 storing Comp(0) must be rejected"
        );
        assert!(
            infer_closed(&env, &rec_ty("Box1", vec![Term::borrow_sort(0)])).is_err(),
            "Box1 storing Borrow(0) must be rejected"
        );

        // 3. Sort lattice join on `If`: `LinTok` join `UniqBuf` == `Val(0, LINEAR_UNIQUE)`,
        //    and `U64` join `(U64 -> U64)` == `Comp(0)`, while `U64` join `&U64` fails!
        let if_lin_uniq = Term::lam(
            Usage::Many,
            Term::BoolTy,
            Term::If {
                cond: Term::Var(0).into(),
                then_br: lin_ty.clone().into(),
                else_br: uniq_ty.clone().into(),
            },
        );
        assert_eq!(
            infer_closed(&env, &if_lin_uniq).unwrap(),
            Term::arrow(
                Usage::Many,
                Term::BoolTy,
                Term::val_sort(0, ResourceMode::LINEAR_UNIQUE)
            )
        );
        let if_val_comp = Term::lam(
            Usage::Many,
            Term::BoolTy,
            Term::If {
                cond: Term::Var(0).into(),
                then_br: Term::u64_ty().into(),
                else_br: Term::arrow(Usage::Many, Term::u64_ty(), Term::u64_ty()).into(),
            },
        );
        assert_eq!(
            infer_closed(&env, &if_val_comp).unwrap(),
            Term::arrow(Usage::Many, Term::BoolTy, Term::comp_sort(0))
        );
        let bad_if_bor = Term::lam(
            Usage::Many,
            Term::BoolTy,
            Term::If {
                cond: Term::Var(0).into(),
                then_br: Term::u64_ty().into(),
                else_br: Term::borrow_ty(Term::u64_ty()).into(),
            },
        );
        assert!(
            infer_closed(&env, &bad_if_bor).is_err(),
            "If cannot join Val(0, UNR) with Borrow(0)"
        );

        // 4. Polymorphic subsorting + Subject Reduction (`Val(0, UNR) <: Val(0, LINEAR_UNIQUE)`):
        //    `poly_id : (0 A : Val(0, LINEAR_UNIQUE)) -> (1 x : A) -> A` accepts U64, LinTok, AND UniqBuf!
        let poly_id = Term::lam(
            Usage::Zero,
            Term::val_sort(0, ResourceMode::LINEAR_UNIQUE),
            Term::lam(Usage::One, Term::Var(0), Term::Var(0)),
        );
        for (ty, val) in [
            (Term::u64_ty(), Term::u64_val(7)),
            (
                lin_ty.clone(),
                Term::Ctor {
                    data_name: "LinTok".into(),
                    ctor_idx: 0,
                    type_args: vec![],
                    fields: vec![],
                },
            ),
            (
                uniq_ty.clone(),
                Term::Ctor {
                    data_name: "UniqBuf".into(),
                    ctor_idx: 0,
                    type_args: vec![],
                    fields: vec![],
                },
            ),
        ] {
            let app = Term::app(Term::app(poly_id.clone(), ty.clone()), val);
            let pre = infer_closed(&env, &app).expect("poly_id pre-whnf");
            let red = whnf(&env, &app, 4096).unwrap();
            let post = infer_closed(&env, &red).expect("poly_id post-whnf SR");
            assert_eq!(pre, ty);
            assert_eq!(post, ty);
        }
        // Rejects `U64 -> U64` (`Comp(0)`) and `&U64` (`Borrow(0)`):
        assert!(
            infer_closed(
                &env,
                &Term::app(
                    poly_id.clone(),
                    Term::arrow(Usage::Many, Term::u64_ty(), Term::u64_ty())
                )
            )
            .is_err()
        );
        assert!(infer_closed(&env, &Term::app(poly_id, Term::borrow_ty(Term::u64_ty()))).is_err());

        // 5. Linear-only polymorphism in `TryAlt`: `A : Val(0, LINEAR)` is statically non-unique!
        let prod_bu = Term::sigma(Usage::Many, Term::BoolTy, Term::u64_ty());
        let ok_try_lin_poly = Term::lam(
            Usage::Zero,
            Term::val_sort(0, ResourceMode::LINEAR),
            Term::lam(
                Usage::One,
                Term::Var(0),
                Term::lam(
                    Usage::Many,
                    Term::arrow(Usage::One, Term::Var(1), prod_bu),
                    Term::try_alt(
                        Term::app(Term::Var(0), Term::Var(1)),
                        Term::app(Term::Var(0), Term::Var(1)),
                    ),
                ),
            ),
        );
        infer_closed(&env, &ok_try_lin_poly)
            .expect("A : Val(0, LINEAR) is statically non-unique and safe in TryAlt");
        // Applying `ok_try_lin_poly` to `UniqBuf` MUST fail because `UNIQUE </= LINEAR`:
        assert!(infer_closed(&env, &Term::app(ok_try_lin_poly, uniq_ty)).is_err());
    }

    // Compile-time bijection & uniqueness assertions for all kernel tag tables (`H1`).
    const _: () = {
        let mut i = 0;
        while i < Usage::ALL.len() {
            let u = Usage::ALL[i];
            assert!(matches!(Usage::from_tag(u.tag()), Some(x) if x as u8 == u as u8));
            i += 1;
        }
        let mut ki = 0;
        while ki < IntKind::ALL.len() {
            let k = IntKind::ALL[ki];
            assert!(matches!(IntKind::from_tag(k.tag()), Some(x) if x as u8 == k as u8));
            assert!(
                matches!(BuiltinId::from_tag(BuiltinId::IntAddComm(k).tag()), Some(b) if b.tag() == BuiltinId::IntAddComm(k).tag())
            );
            assert!(
                matches!(BuiltinId::from_tag(BuiltinId::IntAddAssoc(k).tag()), Some(b) if b.tag() == BuiltinId::IntAddAssoc(k).tag())
            );
            assert!(
                matches!(BuiltinId::from_tag(BuiltinId::IntAddZero(k).tag()), Some(b) if b.tag() == BuiltinId::IntAddZero(k).tag())
            );
            assert!(
                matches!(BuiltinId::from_tag(BuiltinId::IntSubEqAddNeg(k).tag()), Some(b) if b.tag() == BuiltinId::IntSubEqAddNeg(k).tag())
            );
            assert!(
                matches!(BuiltinId::from_tag(BuiltinId::IntAddNegCancel(k).tag()), Some(b) if b.tag() == BuiltinId::IntAddNegCancel(k).tag())
            );
            let mut wi = 0;
            while wi < WrapArithOp::ALL.len() {
                let w = WrapArithOp::ALL[wi];
                assert!(matches!(WrapArithOp::from_tag(w.tag()), Some(x) if x as u8 == w as u8));
                assert!(w.tag() == w.as_arith_op().tag());
                let b = BuiltinId::IntExactEqWrap(k, w);
                assert!(matches!(BuiltinId::from_tag(b.tag()), Some(x) if x.tag() == b.tag()));
                wi += 1;
            }
            ki += 1;
        }
        let mut ai = 0;
        while ai < ArithOp::ALL.len() {
            let a = ArithOp::ALL[ai];
            assert!(matches!(ArithOp::from_tag(a.tag()), Some(x) if x as u8 == a as u8));
            ai += 1;
        }
        let mut pi = 0;
        while pi < PrimOpTag::ALL.len() {
            let t = PrimOpTag::ALL[pi];
            assert!(matches!(PrimOpTag::from_u8(t as u8), Some(x) if x as u8 == t as u8));
            let mut pj = pi + 1;
            while pj < PrimOpTag::ALL.len() {
                assert!(PrimOpTag::ALL[pi] as u8 != PrimOpTag::ALL[pj] as u8);
                pj += 1;
            }
            pi += 1;
        }
        let mut bt = 0u16;
        while bt < 128 {
            if let Some(b) = BuiltinId::from_tag(bt) {
                assert!(b.tag() == bt);
            }
            bt += 1;
        }
    };

    #[test]
    fn audit_h3_bug_k1_prop_lam_body_forbids_linear_capture_under_borrow_comp_sort() {
        let mut env = Env::new();
        env.register_inductive_with_mode(
            "Tok",
            vec![],
            vec![CtorDecl {
                name: "MkTok".into(),
                fields: vec![],
                ret_indices: vec![],
            }],
            ResourceMode::LINEAR,
        )
        .unwrap();
        let tok_ty = Term::DataTy {
            name: "Tok".into(),
            args: vec![],
        };
        let eq_true = Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(true));
        let g_ty = Term::pi(Usage::One, tok_ty.clone(), eq_true.clone());
        let g_body = Term::lam(
            Usage::One,
            tok_ty.clone(),
            Term::refl(Term::BoolTy, Term::BoolVal(true)),
        );
        // Under `R17-S1-02`, Prop-sorted `Pi(One, Tok, Prop)` is itself rejected!
        assert!(
            check(&env, &g_body, &g_ty).is_err(),
            "R17-S1-02: Prop-sorted Pi with Usage::One param must be rejected"
        );
        // Even with a valid runtime consumer `discharge_tok : (1 t : Tok) -> Unit`,
        // `h : (1 t : Tok) -> (&Unit) -> Eq Bool true true` (sort `Comp(0)`) MUST still reject
        // capturing & dropping linear `Tok` inside its `Prop`-typed body (`BUG-K1`)!
        env.insert_opaque(
            GlobalKey::slot("discharge_tok"),
            Term::arrow(Usage::One, tok_ty.clone(), Term::UnitTy),
        );
        let h_ty = Term::pi(
            Usage::One,
            tok_ty.clone(),
            Term::pi(Usage::Many, Term::borrow_ty(Term::UnitTy), eq_true.clone()),
        );
        let h_body = Term::lam(
            Usage::One,
            tok_ty.clone(),
            Term::lam(
                Usage::Many,
                Term::borrow_ty(Term::UnitTy),
                Term::let_in(
                    Usage::Many,
                    Term::UnitTy,
                    Term::app(Term::slot("discharge_tok"), Term::Var(1)),
                    Term::refl(Term::BoolTy, Term::BoolVal(true)),
                ),
            ),
        );
        assert!(
            check(&env, &h_body, &h_ty).is_err(),
            "BUG-K1: Comp(0) lambda returning Prop must NOT capture & drop linear Tok"
        );

        // Direct `infer_closed` on `Lam(One, Tok, Let(Many, Unit, discharge_tok(Var(0)), Refl))`
        // must also reject linear param capture in Prop body!
        let direct_lam = Term::lam(
            Usage::One,
            tok_ty,
            Term::let_in(
                Usage::Many,
                Term::UnitTy,
                Term::app(Term::slot("discharge_tok"), Term::Var(0)),
                Term::refl(Term::BoolTy, Term::BoolVal(true)),
            ),
        );
        assert!(
            infer_closed(&env, &direct_lam).is_err(),
            "BUG-K1: infer_closed on Lam(One, Tok, ... -> Prop) must reject linear capture in Prop body"
        );
    }

    #[test]
    fn audit_r15_s1_stratified_comp_closures_subsingleton_eta_rec_pos_metering() {
        // ------------------------------------------------------------------
        // R15-S1-01 (CRITICAL): Val(u, LINEAR/UNIQUE) </: Comp(u, UNRESTRICTED)!
        // Must forbid polymorphic aliasing of :unique, drop of :linear, and
        // Type Regularity / Subject Reduction violations via Comp(0).
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive_with_mode(
                "MutBuf",
                vec![],
                vec![CtorDecl {
                    name: "MkBuf".into(),
                    fields: vec![(Usage::Many, Term::u64_ty())],
                    ret_indices: vec![],
                }],
                ResourceMode::UNIQUE,
            )
            .unwrap();
            env.register_inductive_with_mode(
                "LinTok",
                vec![],
                vec![CtorDecl {
                    name: "MkTok".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let mutbuf_ty = Term::DataTy {
                name: "MutBuf".into(),
                args: vec![],
            };
            let lintok_ty = Term::DataTy {
                name: "LinTok".into(),
                args: vec![],
            };
            let mk_buf = Term::Ctor {
                data_name: "MutBuf".into(),
                ctor_idx: 0,
                type_args: vec![],
                fields: vec![Term::u64_val(42)],
            };
            env.insert_opaque(
                GlobalKey::slot("use2"),
                Term::arrow(
                    Usage::One,
                    mutbuf_ty.clone(),
                    Term::arrow_mode(
                        Usage::One,
                        ResourceMode::LINEAR_UNIQUE,
                        mutbuf_ty.clone(),
                        Term::UnitTy,
                    ),
                ),
            );
            // Subsort lattice sanity: Val(0, UNIQUE) </: Comp(0, UNR), but Val(0, UNIQUE) <: Comp(0, UNIQUE).
            assert!(
                !Sort::Val(0, ResourceMode::UNIQUE)
                    .is_subsort_of(Sort::Comp(0, ResourceMode::UNRESTRICTED))
            );
            assert!(
                Sort::Val(0, ResourceMode::UNIQUE)
                    .is_subsort_of(Sort::Comp(0, ResourceMode::UNIQUE))
            );
            assert_eq!(
                Sort::Comp(0, ResourceMode::UNIQUE).mode(),
                ResourceMode::UNIQUE
            );

            // PoC 1: aliasing MutBuf via Comp(0, UNRESTRICTED) abstraction must fail!
            let dup_poly = Term::lam(
                Usage::Zero,
                Term::comp_sort(0),
                Term::lam(
                    Usage::Many,
                    Term::arrow(Usage::Many, Term::UnitTy, Term::Var(0)),
                    Term::lam(
                        Usage::Many,
                        Term::arrow(
                            Usage::One,
                            Term::Var(1),
                            Term::arrow_mode(
                                Usage::One,
                                ResourceMode::LINEAR_UNIQUE,
                                Term::Var(1),
                                Term::UnitTy,
                            ),
                        ),
                        Term::let_in(
                            Usage::Many,
                            Term::Var(2),
                            Term::app(Term::Var(1), Term::UnitVal),
                            Term::app(Term::app(Term::Var(1), Term::Var(0)), Term::Var(0)),
                        ),
                    ),
                ),
            );
            let exploit = Term::app(
                Term::app(
                    Term::app(dup_poly, mutbuf_ty),
                    Term::lam(Usage::Many, Term::UnitTy, mk_buf),
                ),
                Term::slot("use2"),
            );
            assert!(
                check(&env, &exploit, &Term::UnitTy).is_err(),
                "R15-S1-01a: MutBuf must NOT subsume into Comp(0, UNRESTRICTED)"
            );

            // PoC 2: Type Regularity / SR attack `App(Lam(0, Comp(0), Lam(ω, Var(0), ())), LinTok)`
            let reg_attack = Term::app(
                Term::lam(
                    Usage::Zero,
                    Term::comp_sort(0),
                    Term::lam(Usage::Many, Term::Var(0), Term::UnitVal),
                ),
                lintok_ty,
            );
            assert!(
                infer_closed(&env, &reg_attack).is_err(),
                "R15-S1-01b: LinTok must NOT pass as Comp(0, UNRESTRICTED) breaking Type Regularity"
            );
        }

        // ------------------------------------------------------------------
        // R15-S1-02 (CRITICAL): One-shot linear/unique closure escape MUST be
        // rejected (drop of LinOb, double-consume of MutBuf, TryAlt capture,
        // and partial application of curried linear-first functions).
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive_with_mode(
                "LinOb",
                vec![],
                vec![CtorDecl {
                    name: "MkOb".into(),
                    fields: vec![(Usage::Many, Term::u64_ty())],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            env.register_inductive_with_mode(
                "MutBuf",
                vec![],
                vec![CtorDecl {
                    name: "MkBuf".into(),
                    fields: vec![(Usage::Many, Term::u64_ty())],
                    ret_indices: vec![],
                }],
                ResourceMode::UNIQUE,
            )
            .unwrap();
            let lin_ty = Term::DataTy {
                name: "LinOb".into(),
                args: vec![],
            };
            let uniq_ty = Term::DataTy {
                name: "MutBuf".into(),
                args: vec![],
            };
            let mk_ob = Term::Ctor {
                data_name: "LinOb".into(),
                ctor_idx: 0,
                type_args: vec![],
                fields: vec![Term::u64_val(1)],
            };
            let mk_buf = Term::Ctor {
                data_name: "MutBuf".into(),
                ctor_idx: 0,
                type_args: vec![],
                fields: vec![Term::u64_val(42)],
            };
            env.insert_opaque(
                GlobalKey::slot("discharge"),
                Term::arrow(Usage::One, lin_ty.clone(), Term::UnitTy),
            );
            env.insert_opaque(
                GlobalKey::slot("mutate"),
                Term::arrow(Usage::One, uniq_ty.clone(), Term::UnitTy),
            );
            let unit_fn = Term::arrow(Usage::Many, Term::UnitTy, Term::UnitTy);
            let unit_fn_lin = Term::arrow_mode(
                Usage::Many,
                ResourceMode::LINEAR,
                Term::UnitTy,
                Term::UnitTy,
            );
            let unit_fn_lu = Term::arrow_mode(
                Usage::Many,
                ResourceMode::LINEAR_UNIQUE,
                Term::UnitTy,
                Term::UnitTy,
            );

            // (a) Silent drop of LinOb via Many-bound closure
            let drop_ob = Term::let_in(
                Usage::Many,
                unit_fn.clone(),
                Term::let_in(
                    Usage::One,
                    lin_ty.clone(),
                    mk_ob.clone(),
                    Term::lam(
                        Usage::Many,
                        Term::UnitTy,
                        Term::app(Term::slot("discharge"), Term::Var(1)),
                    ),
                ),
                Term::UnitVal,
            );
            assert!(
                check(&env, &drop_ob, &Term::UnitTy).is_err(),
                "R15-S1-02a: dropping LinOb inside ω-bound closure must be rejected"
            );

            // (b) Double-consume / aliasing of MutBuf via Many-bound closure (or annotated LINEAR_UNIQUE at Many)
            for ann in [unit_fn.clone(), unit_fn_lu.clone()] {
                let dup_buf = Term::let_in(
                    Usage::Many,
                    ann,
                    Term::let_in(
                        Usage::One,
                        uniq_ty.clone(),
                        mk_buf.clone(),
                        Term::lam(
                            Usage::Many,
                            Term::UnitTy,
                            Term::app(Term::slot("mutate"), Term::Var(1)),
                        ),
                    ),
                    Term::let_in(
                        Usage::Many,
                        Term::UnitTy,
                        Term::app(Term::Var(0), Term::UnitVal),
                        Term::app(Term::Var(1), Term::UnitVal),
                    ),
                );
                assert!(
                    check(&env, &dup_buf, &Term::UnitTy).is_err(),
                    "R15-S1-02b: aliasing MutBuf via ω-bound closure must be rejected"
                );
            }

            // (c) Partial application of curried `MutBuf -o Unit -> Unit` bound at Many must fail!
            let curried_mut = Term::lam(
                Usage::One,
                uniq_ty.clone(),
                Term::lam(
                    Usage::Many,
                    Term::UnitTy,
                    Term::app(Term::slot("mutate"), Term::Var(1)),
                ),
            );
            let partial_alias = Term::let_in(
                Usage::Many,
                unit_fn.clone(),
                Term::app(curried_mut.clone(), mk_buf.clone()),
                Term::let_in(
                    Usage::Many,
                    Term::UnitTy,
                    Term::app(Term::Var(0), Term::UnitVal),
                    Term::app(Term::Var(1), Term::UnitVal),
                ),
            );
            assert!(
                check(&env, &partial_alias, &Term::UnitTy).is_err(),
                "R15-S1-02c: partial application capturing MutBuf must not be bound at Usage::Many"
            );

            // (d) TryAlt capturing one-shot unique closure must fail!
            let prod_bu = Term::sigma(Usage::Many, Term::BoolTy, Term::UnitTy);
            let bad_try = Term::let_in(
                Usage::One,
                unit_fn_lu,
                Term::app(curried_mut.clone(), mk_buf.clone()),
                Term::try_alt(
                    Term::pair(
                        Usage::Many,
                        Term::BoolVal(false),
                        Term::app(Term::Var(0), Term::UnitVal),
                        prod_bu.clone(),
                    ),
                    Term::pair(
                        Usage::Many,
                        Term::BoolVal(true),
                        Term::app(Term::Var(0), Term::UnitVal),
                        prod_bu.clone(),
                    ),
                ),
            );
            assert!(
                check(&env, &bad_try, &prod_bu).is_err(),
                "R15-S1-02d: TryAlt capturing one-shot unique closure must be rejected"
            );

            // (e) Positive companions: invoking one-shot linear closure ONCE & saturated curried call succeed!
            let ok_once = Term::let_in(
                Usage::One,
                unit_fn_lin,
                Term::let_in(
                    Usage::One,
                    lin_ty,
                    mk_ob,
                    Term::lam(
                        Usage::Many,
                        Term::UnitTy,
                        Term::app(Term::slot("discharge"), Term::Var(1)),
                    ),
                ),
                Term::app(Term::Var(0), Term::UnitVal),
            );
            check(&env, &ok_once, &Term::UnitTy)
                .expect("R15-S1-02e: invoking one-shot linear closure exactly once must pass");
            let ok_sat = Term::app(Term::app(curried_mut, mk_buf), Term::UnitVal);
            check(&env, &ok_sat, &Term::UnitTy)
                .expect("R15-S1-02e: saturated call to curried unique function must pass");
        }

        // ------------------------------------------------------------------
        // R15-S1-03 (HIGH): `def_eq_struct_eta` MUST be transitive on 1-ctor
        // structs with `Prop` / 0-field struct fields (`is_def_subsingleton`).
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            let eq_tt = Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(true));
            env.register_inductive(
                "PWrap",
                vec![],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![(Usage::Zero, eq_tt)],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            let pwrap = Term::DataTy {
                name: "PWrap".into(),
                args: vec![],
            };
            env.insert_opaque(GlobalKey::slot("a"), pwrap.clone());
            env.insert_opaque(GlobalKey::slot("c"), pwrap.clone());
            let a = Term::slot("a");
            let c = Term::slot("c");
            let b = Term::Ctor {
                data_name: "PWrap".into(),
                ctor_idx: 0,
                type_args: vec![],
                fields: vec![Term::refl(Term::BoolTy, Term::BoolVal(true))],
            };
            assert!(def_eq_with_locals(&env, &[], &a, &b).unwrap());
            assert!(def_eq_with_locals(&env, &[], &b, &c).unwrap());
            assert!(
                def_eq_with_locals(&env, &[], &a, &c).unwrap(),
                "R15-S1-03: PWrap subsingleton equality must be transitive"
            );
            let t = Term::app(
                Term::lam(
                    Usage::Zero,
                    Term::eq(pwrap.clone(), b.clone(), b),
                    Term::Var(0),
                ),
                Term::refl(pwrap.clone(), a),
            );
            let expected = Term::eq(pwrap, c.clone(), c);
            check(&env, &t, &expected).expect("R15-S1-03: pre-reduction check");
            let t_red = whnf(&env, &t, 64).unwrap();
            check(&env, &t_red, &expected).expect("R15-S1-03: post-reduction SR must hold");
        }

        // ------------------------------------------------------------------
        // R15-S1-04 (HIGH): `Prop` proof irrelevance & Lambda-Eta MUST preserve
        // Subject Reduction under stratified `Pi` subtyping.
        // ------------------------------------------------------------------
        {
            let env = Env::new();
            let eq_tt = Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(true));
            let t1_p = Term::pi(
                Usage::Zero,
                Term::val_sort(0, ResourceMode::LINEAR),
                eq_tt.clone(),
            );
            let t2_p = Term::pi(Usage::Zero, Term::type_u(0), eq_tt);
            let p1 = Term::lam(
                Usage::Zero,
                Term::val_sort(0, ResourceMode::LINEAR),
                Term::refl(Term::BoolTy, Term::BoolVal(true)),
            );
            let p2 = Term::lam(
                Usage::Zero,
                Term::type_u(0),
                Term::refl(Term::BoolTy, Term::BoolVal(true)),
            );
            let _ = t1_p;
            let prop_sr = Term::let_in(
                Usage::Zero,
                t2_p.clone(),
                p1.clone(),
                Term::app(
                    Term::lam(
                        Usage::Zero,
                        Term::eq(t2_p.clone(), Term::Var(0), p2.clone()),
                        Term::Var(0),
                    ),
                    Term::refl(t2_p.clone(), Term::Var(0)),
                ),
            );
            let prop_exp = Term::eq(t2_p, p1, p2);
            check(&env, &prop_sr, &prop_exp).expect("R15-S1-04a: pre-zeta Prop check");
            let prop_red = whnf(&env, &prop_sr, 64).unwrap();
            check(&env, &prop_red, &prop_exp)
                .expect("R15-S1-04a: post-zeta Prop proof irrelevance SR must hold");

            // Lambda-eta SR under contravariant Pi subtyping
            let t2_f = Term::pi(Usage::Zero, Term::type_u(0), Term::u64_ty());
            let f1 = Term::lam(
                Usage::Zero,
                Term::val_sort(0, ResourceMode::LINEAR),
                Term::u64_val(7),
            );
            let eta_x = Term::lam(
                Usage::Zero,
                Term::type_u(0),
                Term::app(Term::Var(1), Term::Var(0)),
            );
            let eta_f1 = Term::lam(
                Usage::Zero,
                Term::type_u(0),
                Term::app(f1.clone(), Term::Var(0)),
            );
            let eta_sr = Term::let_in(
                Usage::Zero,
                t2_f.clone(),
                f1.clone(),
                Term::app(
                    Term::lam(
                        Usage::Zero,
                        Term::eq(t2_f.clone(), Term::Var(0), eta_x),
                        Term::Var(0),
                    ),
                    Term::refl(t2_f.clone(), Term::Var(0)),
                ),
            );
            let eta_exp = Term::eq(t2_f, f1, eta_f1);
            check(&env, &eta_sr, &eta_exp).expect("R15-S1-04b: pre-zeta lambda-eta check");
            let eta_red = whnf(&env, &eta_sr, 64).unwrap();
            check(&env, &eta_red, &eta_exp)
                .expect("R15-S1-04b: post-zeta lambda-eta SR under Pi subtyping must hold");
        }

        // ------------------------------------------------------------------
        // R15-S1-05 (MEDIUM): `Term::Rec` MUST forbid linear param capture in Prop body.
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive_with_mode(
                "Tok",
                vec![],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let tok_ty = Term::DataTy {
                name: "Tok".into(),
                args: vec![],
            };
            let eq_true = Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(true));
            let direct_rec = Term::Rec {
                index_params: vec![],
                mult: Usage::One,
                arg_ty: tok_ty.clone().into(),
                ret_ty: eq_true.clone().into(),
                body: Term::Match {
                    motive_arity: 0,
                    scrutinee: Term::Var(0).into(),
                    ret_ty: eq_true.clone().into(),
                    arms: vec![MatchArm {
                        ctor_idx: 0,
                        field_count: 0,
                        body: Term::refl(Term::BoolTy, Term::BoolVal(true)),
                    }],
                }
                .into(),
            };
            assert!(
                infer_closed(&env, &direct_rec).is_err(),
                "R15-S1-05a: direct Rec consuming linear Tok in Prop body must fail"
            );
            let h2_ty = Term::pi(
                Usage::Many,
                Term::borrow_ty(Term::UnitTy),
                Term::pi(Usage::One, tok_ty, eq_true),
            );
            let h2_body = Term::lam(Usage::Many, Term::borrow_ty(Term::UnitTy), direct_rec);
            assert!(
                check(&env, &h2_body, &h2_ty).is_err(),
                "R15-S1-05b: Rec inside Borrow->Prop Comp(0) lambda must fail"
            );
        }

        // ------------------------------------------------------------------
        // R15-S1-06 (MEDIUM): `register_inductive_group` MUST meter check_params,
        // positivity O(P*F), and Floyd-Warshall O(G^3) loops against DoS!
        // ------------------------------------------------------------------
        {
            // (a1) O(P^2) check_params DoS trips early.
            let mut env0 = Env::new();
            let t0 = std::time::Instant::now();
            let res0 = env0.register_inductive(
                "HugeParams",
                vec![(Usage::Zero, Term::type_u(0)); 10_000],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
            );
            assert!(
                matches!(res0, Err(KernelError::ReductionFuelExhausted)),
                "R15-S1-06a1: O(P^2) check_params must hit fuel cap: {res0:?}"
            );
            assert!(
                t0.elapsed().as_millis() < 2_000,
                "R15-S1-06a1 took too long: {:?}",
                t0.elapsed()
            );

            // (a2) O(P*F) positivity pass DoS (600 params * 600 fields = 360k > 250k).
            let mut env = Env::new();
            let t_pf = std::time::Instant::now();
            let res = env.register_inductive(
                "BigPos",
                vec![(Usage::Zero, Term::type_u(0)); 600],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![(Usage::Many, Term::UnitTy); 600],
                    ret_indices: vec![],
                }],
            );
            assert!(
                matches!(res, Err(KernelError::ReductionFuelExhausted)),
                "R15-S1-06a2: O(P*F) positivity check must hit fuel cap: {res:?}"
            );
            assert!(
                t_pf.elapsed().as_millis() < 2_000,
                "R15-S1-06a2 took too long: {:?}",
                t_pf.elapsed()
            );

            let mut env2 = Env::new();
            let t1 = std::time::Instant::now();
            let g_len = 490usize;
            let group: Vec<_> = (0..g_len)
                .map(|i| {
                    let next = format!("M{}", (i + 1) % g_len);
                    (
                        format!("M{i}"),
                        vec![],
                        vec![CtorDecl {
                            name: "Next".into(),
                            fields: vec![(
                                Usage::Many,
                                Term::DataTy {
                                    name: next,
                                    args: vec![],
                                },
                            )],
                            ret_indices: vec![],
                        }],
                        ResourceMode::UNRESTRICTED,
                    )
                })
                .collect();
            let res2 = env2.register_inductive_group(group);
            assert!(
                matches!(res2, Err((_, KernelError::ReductionFuelExhausted))),
                "R15-S1-06b: O(G^3) Floyd-Warshall mutual group must hit fuel cap: {res2:?}"
            );
            assert!(
                t1.elapsed().as_millis() < 2_000,
                "R15-S1-06b took too long: {:?}",
                t1.elapsed()
            );
        }
    }

    #[test]
    fn audit_r17_s1_replace_ind_prop_app_subty_rigid_global() {
        // ------------------------------------------------------------------
        // R17-S1-01 (CRITICAL): `Env::replace_inductive_group` MUST NOT corrupt
        // existing dependent inductives (proving `False` or aliasing `:unique`).
        // ------------------------------------------------------------------
        {
            // Trigger A: replacing B with `MkB(A -> False)` while A depends on B.
            let mut env = Env::new();
            let b_ty = Term::DataTy {
                name: "B".into(),
                args: vec![],
            };
            let a_ty = Term::DataTy {
                name: "A".into(),
                args: vec![],
            };
            let false_ty = Term::pi(Usage::Zero, Term::prop(), Term::Var(0));
            env.register_inductive(
                "B",
                vec![],
                vec![CtorDecl {
                    name: "MkB".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            env.register_inductive(
                "A",
                vec![],
                vec![CtorDecl {
                    name: "MkA".into(),
                    fields: vec![(Usage::Many, b_ty.clone())],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            let r_a = env.replace_inductive_group(vec![(
                "B".into(),
                vec![],
                vec![CtorDecl {
                    name: "MkB".into(),
                    fields: vec![(Usage::Many, Term::arrow(Usage::Many, a_ty, false_ty))],
                    ret_indices: vec![],
                }],
                ResourceMode::UNRESTRICTED,
            )]);
            assert!(
                r_a.is_err(),
                "R17-S1-01a: replace_inductive_group must reject replacing B when A depends on B"
            );

            // Trigger B: replacing Inner from UNRESTRICTED to UNIQUE while Outer depends on Inner.
            let mut env2 = Env::new();
            let inner_ty = Term::DataTy {
                name: "Inner".into(),
                args: vec![],
            };
            env2.register_inductive(
                "Inner",
                vec![],
                vec![CtorDecl {
                    name: "MkI".into(),
                    fields: vec![(Usage::Many, Term::u64_ty())],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            env2.register_inductive(
                "Outer",
                vec![],
                vec![CtorDecl {
                    name: "MkO".into(),
                    fields: vec![(Usage::Many, inner_ty)],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            let r_b = env2.replace_inductive_group(vec![(
                "Inner".into(),
                vec![],
                vec![CtorDecl {
                    name: "MkI".into(),
                    fields: vec![(Usage::Many, Term::u64_ty())],
                    ret_indices: vec![],
                }],
                ResourceMode::UNIQUE,
            )]);
            assert!(
                r_b.is_err(),
                "R17-S1-01b: replace_inductive_group must reject upgrading Inner while Outer depends on it"
            );

            // Trigger C: indirect dependency through transparent alias `AliasB = B`.
            let mut env3 = Env::new();
            env3.register_inductive(
                "B",
                vec![],
                vec![CtorDecl {
                    name: "MkB".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            env3.insert_transparent(GlobalKey::slot("AliasB"), Term::type_u(0), b_ty);
            env3.register_inductive(
                "A",
                vec![],
                vec![CtorDecl {
                    name: "MkA".into(),
                    fields: vec![(Usage::Many, Term::slot("AliasB"))],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            let r_c = env3.replace_inductive_group(vec![(
                "B".into(),
                vec![],
                vec![CtorDecl {
                    name: "MkB".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::UNIQUE,
            )]);
            assert!(
                r_c.is_err(),
                "R17-S1-01c: replace_inductive_group must reject replacing B when A references B via transparent alias"
            );
        }

        // ------------------------------------------------------------------
        // R17-S1-02 (CRITICAL) & R17-S1-03 (HIGH):
        // - Prop-sorted `Pi` cannot take `Usage::One` params (or drop fresh linear resources).
        // - `Prop`-sorted `Pi` cannot subtype or join with `Comp(_, LINEAR)`-sorted `Pi`.
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.register_inductive_with_mode(
                "Tok",
                vec![],
                vec![CtorDecl {
                    name: "MkTok".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let tok_ty = Term::DataTy {
                name: "Tok".into(),
                args: vec![],
            };
            let mk_tok = Term::Ctor {
                data_name: "Tok".into(),
                ctor_idx: 0,
                type_args: vec![],
                fields: vec![],
            };
            let eq_true = Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(true));
            let g_ty = Term::pi(Usage::One, tok_ty.clone(), eq_true.clone());
            let g_body = Term::lam(
                Usage::One,
                tok_ty.clone(),
                Term::refl(Term::BoolTy, Term::BoolVal(true)),
            );
            assert!(
                check(&env, &g_body, &g_ty).is_err(),
                "R17-S1-02a: Prop-sorted Pi with Usage::One param must be rejected"
            );

            // Even if injected via unchecked `insert_transparent`, calling `g` must fail!
            env.insert_transparent(GlobalKey::slot("g"), g_ty.clone(), g_body);
            let drop_fresh = Term::let_in(
                Usage::Many,
                eq_true.clone(),
                Term::app(Term::slot("g"), mk_tok),
                Term::UnitVal,
            );
            assert!(
                check(&env, &drop_fresh, &Term::UnitTy).is_err(),
                "R17-S1-02b: calling unchecked Prop-sorted Pi(One, Tok, Prop) on fresh MkTok must be rejected"
            );

            // R17-S1-03: `Prop`-sorted `Pi(Many, UNR, Unit, eq_true)` must NOT subtype or join
            // with `Comp(0, LINEAR)`-sorted `Pi(Many, LINEAR, Unit, eq_true)`.
            let t1 = Term::pi_mode(
                Usage::Many,
                ResourceMode::UNRESTRICTED,
                Term::UnitTy,
                eq_true.clone(),
            );
            let t2 = Term::pi_mode(
                Usage::Many,
                ResourceMode::LINEAR,
                Term::UnitTy,
                eq_true.clone(),
            );
            assert!(
                infer_closed(&env, &t2).is_err(),
                "R17-S1-03a: Prop-codomain Pi with substructural fn_mode must be rejected"
            );
            let lam_t1 = Term::lam(
                Usage::Many,
                Term::UnitTy,
                Term::refl(Term::BoolTy, Term::BoolVal(true)),
            );
            check(&env, &lam_t1, &t1).expect("lam_t1 has Prop-sorted type t1");
            assert!(
                check(&env, &lam_t1, &t2).is_err(),
                "R17-S1-03b: Prop-sorted Pi must NOT subtype Comp(0, LINEAR)-sorted Pi"
            );
            // Unchecked opaque `g_lin : T2` in `If` with `lam_t1 : T1` must NOT join!
            env.insert_opaque(GlobalKey::slot("g_lin"), t2.clone());
            let bad_if = Term::If {
                cond: Term::BoolVal(true).into(),
                then_br: lam_t1.into(),
                else_br: Term::slot("g_lin").into(),
            };
            assert!(
                infer_closed(&env, &bad_if).is_err(),
                "R17-S1-03c: join_types must NOT join Prop-sorted Pi with Comp(0, LINEAR)-sorted Pi"
            );
        }

        // ------------------------------------------------------------------
        // R17-S1-04 (HIGH): `rigid_substructural_status` must NOT treat opaque
        // `Val(0, UNRESTRICTED)` globals as `NonCopyable` (preserves beta SR).
        // ------------------------------------------------------------------
        {
            let mut env = Env::new();
            env.insert_opaque(GlobalKey::slot("CopyG"), Term::type_u(0));
            env.register_inductive_with_mode(
                "LinTok",
                vec![],
                vec![CtorDecl {
                    name: "MkTok".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let lin_tok = Term::DataTy {
                name: "LinTok".into(),
                args: vec![],
            };
            let dep_field = Term::If {
                cond: Term::Var(0).into(),
                then_br: Term::slot("CopyG").into(),
                else_br: lin_tok.into(),
            };
            env.register_inductive_with_mode(
                "BoxT",
                vec![(Usage::Zero, Term::BoolTy)],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![(Usage::One, dep_field.clone())],
                    ret_indices: vec![],
                }],
                ResourceMode::LINEAR,
            )
            .unwrap();
            env.insert_opaque(
                GlobalKey::slot("obs_fn"),
                Term::pi(
                    Usage::Zero,
                    Term::BoolTy,
                    Term::arrow(
                        Usage::Many,
                        Term::borrow_ty(dep_field.clone()),
                        Term::UnitTy,
                    ),
                ),
            );
            let box_v0 = Term::DataTy {
                name: "BoxT".into(),
                args: vec![Term::Var(0)],
            };
            env.insert_opaque(
                GlobalKey::slot("drop_box"),
                Term::pi(
                    Usage::Zero,
                    Term::BoolTy,
                    Term::arrow(Usage::One, box_v0.clone(), Term::UnitTy),
                ),
            );
            let f_ty = Term::pi(
                Usage::Zero,
                Term::BoolTy,
                Term::arrow(Usage::One, box_v0.clone(), Term::UnitTy),
            );
            let f_body = Term::lam(
                Usage::Zero,
                Term::BoolTy,
                Term::lam(
                    Usage::One,
                    box_v0,
                    Term::borrow(
                        Term::Var(0),
                        Term::Match {
                            motive_arity: 0,
                            scrutinee: Term::Var(0).into(),
                            ret_ty: Term::UnitTy.into(),
                            arms: vec![MatchArm {
                                ctor_idx: 0,
                                field_count: 1,
                                body: Term::app(
                                    Term::app(Term::slot("obs_fn"), Term::Var(3)),
                                    Term::Var(0),
                                ),
                            }],
                        },
                        Term::app(
                            Term::app(Term::slot("drop_box"), Term::Var(3)),
                            Term::Var(1),
                        ),
                    ),
                ),
            );
            // Must reject neutral `If(b, CopyG, LinTok)` borrow field (unknown copyability)
            // rather than falsely treating `CopyG` as NonCopyable and failing after beta reduction!
            assert!(
                check(&env, &f_body, &f_ty).is_err(),
                "R17-S1-04: neutral If(b, CopyG:Val(0,UNR), LinTok) must have Unknown copy_status (not NonCopyable)"
            );
        }
    }

    #[test]
    fn audit_r18_a_replace_inductive_decls_ctor_lam_prop_regularity() {
        // 1. R18-HB-01a: `Env::replace_inductive_group` MUST reject replacing an inductive
        //    referenced by an existing declaration in `self.decls` (prevents deriving `true = false`).
        {
            let mut env = Env::new();
            env.register_inductive(
                "G",
                vec![],
                vec![CtorDecl {
                    name: "MkG".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            let g_ty = Term::DataTy {
                name: "G".into(),
                args: vec![],
            };
            let mk = Term::Ctor {
                data_name: "G".into(),
                ctor_idx: 0,
                type_args: vec![],
                fields: vec![],
            };
            check(&env, &mk, &g_ty).unwrap();
            env.insert_transparent(GlobalKey::slot("mk_g"), g_ty, mk);
            assert!(
                env.replace_inductive_group(vec![(
                    "G".into(),
                    vec![],
                    vec![],
                    ResourceMode::UNRESTRICTED
                )])
                .is_err(),
                "R18-HB-01a: replace_inductive_group must reject when self.decls references G"
            );
        }

        // 2. R18-HB-01b: `mentions_target` MUST detect `Term::Ctor` reached via a transparent
        //    global (even when `self.decls` does not mention `G` in `dl.ty` — e.g. `dl.body`
        //    contains `Ctor("G", ...)` and an outside inductive references it).
        {
            let mut env = Env::new();
            env.register_inductive(
                "G",
                vec![],
                vec![CtorDecl {
                    name: "MkG".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            let g_ty = Term::DataTy {
                name: "G".into(),
                args: vec![],
            };
            env.insert_opaque(
                GlobalKey::slot("consume_g"),
                Term::arrow(Usage::Many, g_ty.clone(), Term::UnitTy),
            );
            let call_g = Term::app(
                Term::slot("consume_g"),
                Term::Ctor {
                    data_name: "G".into(),
                    ctor_idx: 0,
                    type_args: vec![],
                    fields: vec![],
                },
            );
            check(&env, &call_g, &Term::UnitTy).unwrap();
            env.insert_transparent(GlobalKey::slot("unit_via_g"), Term::UnitTy, call_g);
            env.register_inductive(
                "Outer",
                vec![],
                vec![CtorDecl {
                    name: "MkOuter".into(),
                    fields: vec![(
                        Usage::Zero,
                        Term::eq(Term::UnitTy, Term::slot("unit_via_g"), Term::UnitVal),
                    )],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            assert!(
                env.replace_inductive_group(vec![(
                    "G".into(),
                    vec![],
                    vec![],
                    ResourceMode::UNRESTRICTED
                )])
                .is_err(),
                "R18-HB-01b: replace_inductive_group must reject replacing G referenced via transparent Ctor"
            );
        }

        // 3. R18-HA-04: `Env::replace_inductive_group` MUST reject replacing `GroupInd`
        //    when an outside inductive `Other` references an opaque global `x : GroupInd` in `Match`.
        {
            let mut env = Env::new();
            env.register_inductive(
                "GroupInd",
                vec![],
                vec![
                    CtorDecl {
                        name: "A".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    },
                    CtorDecl {
                        name: "B".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    },
                ],
            )
            .unwrap();
            env.insert_opaque(
                GlobalKey::slot("x"),
                Term::DataTy {
                    name: "GroupInd".into(),
                    args: vec![],
                },
            );
            env.register_inductive(
                "Other",
                vec![],
                vec![CtorDecl {
                    name: "MkOther".into(),
                    fields: vec![(
                        Usage::Many,
                        Term::Match {
                            motive_arity: 0,
                            scrutinee: Term::slot("x").into(),
                            ret_ty: Term::type_u(0).into(),
                            arms: vec![
                                MatchArm {
                                    ctor_idx: 0,
                                    field_count: 0,
                                    body: Term::u64_ty(),
                                },
                                MatchArm {
                                    ctor_idx: 1,
                                    field_count: 0,
                                    body: Term::BoolTy,
                                },
                            ],
                        },
                    )],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            assert!(
                env.replace_inductive_group(vec![(
                    "GroupInd".into(),
                    vec![],
                    vec![CtorDecl {
                        name: "Only".into(),
                        fields: vec![(Usage::Many, Term::type_u(0))],
                        ret_indices: vec![]
                    }],
                    ResourceMode::UNRESTRICTED
                )])
                .is_err(),
                "R18-HA-04: replace_inductive_group must reject replacing GroupInd referenced via opaque Global in Match"
            );
        }

        // 4. R18-HB-05 / R18-HA-05: `Term::Lam` in `Zero` mode (`infer_with_locals`) MUST enforce
        //    the `R17-S1-02` `Prop`-sorted `Pi(One, non-Prop, Prop)` check (Type Regularity & Lean parity).
        {
            let env = Env::new();
            let bad_lam = Term::lam(
                Usage::One,
                Term::BoolTy,
                Term::refl(Term::BoolTy, Term::Var(0)),
            );
            assert!(
                infer_with_locals(&env, &[], &bad_lam).is_err(),
                "R18-HB-05: infer_with_locals(Lam(One, Bool, Refl)) must reject ill-sorted Prop Pi"
            );
        }
    }

    #[test]
    fn audit_r19_s1_recursive_flag_lam_prop_mult_and_replace_guard() {
        // 1. R19-S1-01a: `register_inductive_group` MUST compute `is_recursive` BEFORE the fixpoint
        //    loop so a recursive inductive `R` is NEVER accepted as `IsFlat(R)` during group check!
        {
            let mut env = Env::new();
            let r_ty = Term::DataTy {
                name: "R".into(),
                args: vec![],
            };
            let group = vec![
                (
                    "R".into(),
                    vec![],
                    vec![
                        CtorDecl {
                            name: "Base".into(),
                            fields: vec![],
                            ret_indices: vec![],
                        },
                        CtorDecl {
                            name: "Step".into(),
                            fields: vec![(Usage::Zero, r_ty.clone())],
                            ret_indices: vec![],
                        },
                    ],
                    ResourceMode::UNRESTRICTED,
                ),
                (
                    "BoxFlat".into(),
                    vec![(Usage::Zero, Term::is_flat(r_ty.clone()))],
                    vec![CtorDecl {
                        name: "MkBF".into(),
                        fields: vec![],
                        ret_indices: vec![],
                    }],
                    ResourceMode::UNRESTRICTED,
                ),
                (
                    "S".into(),
                    vec![],
                    vec![CtorDecl {
                        name: "MkS".into(),
                        fields: vec![(
                            Usage::Many,
                            Term::DataTy {
                                name: "BoxFlat".into(),
                                args: vec![Term::flat_proof(r_ty)],
                            },
                        )],
                        ret_indices: vec![],
                    }],
                    ResourceMode::UNRESTRICTED,
                ),
            ];
            assert!(
                env.register_inductive_group(group).is_err(),
                "R19-S1-01a: FlatProof of recursive inductive R in same group must be rejected"
            );
        }

        // 2. R19-S1-01b: Recursive 1-ctor inductive `R` in same group must NOT fire struct-eta!
        {
            let mut env = Env::new();
            let r_ty = Term::DataTy {
                name: "R".into(),
                args: vec![],
            };
            let proj_b = Term::Match {
                motive_arity: 0,
                scrutinee: Term::Var(0).into(),
                ret_ty: Term::BoolTy.into(),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: 2,
                    body: Term::Var(1),
                }],
            };
            let proj_r = Term::Match {
                motive_arity: 0,
                scrutinee: Term::Var(0).into(),
                ret_ty: r_ty.clone().into(),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: 2,
                    body: Term::Var(0),
                }],
            };
            let reconstructed = Term::Ctor {
                data_name: "R".into(),
                ctor_idx: 0,
                type_args: vec![],
                fields: vec![proj_b, proj_r],
            };
            let bogus_eta_eq = Term::eq(
                Term::eq(r_ty.clone(), reconstructed, Term::Var(0)),
                Term::refl(r_ty.clone(), Term::Var(0)),
                Term::refl(r_ty.clone(), Term::Var(0)),
            );
            let group = vec![
                (
                    "R".into(),
                    vec![],
                    vec![CtorDecl {
                        name: "MkR".into(),
                        fields: vec![(Usage::Many, Term::BoolTy), (Usage::Many, r_ty.clone())],
                        ret_indices: vec![],
                    }],
                    ResourceMode::UNRESTRICTED,
                ),
                (
                    "S".into(),
                    vec![(Usage::Zero, r_ty)],
                    vec![CtorDecl {
                        name: "MkS".into(),
                        fields: vec![(Usage::Zero, bogus_eta_eq)],
                        ret_indices: vec![],
                    }],
                    ResourceMode::UNRESTRICTED,
                ),
            ];
            assert!(
                env.register_inductive_group(group).is_err(),
                "R19-S1-01b: recursive 1-ctor R in same group must not satisfy struct-eta"
            );
        }

        // 3. R19-S1-02: `Term::Lam` MUST enforce `Usage::One` on `Prop`-sorted binders (matching
        //    `Term::Let` and `Typing.lean` for Quantitative Subject Reduction!).
        {
            let mut env = Env::new();
            env.insert_opaque(GlobalKey::slot("P"), Term::prop());
            env.insert_opaque(GlobalKey::slot("p0"), Term::slot("P"));
            let pre_beta = Term::let_in(
                Usage::One,
                Term::slot("P"),
                Term::slot("p0"),
                Term::app(
                    Term::lam(Usage::One, Term::slot("P"), Term::UnitVal),
                    Term::Var(0),
                ),
            );
            assert!(
                check(&env, &pre_beta, &Term::UnitTy).is_err(),
                "R19-S1-02: Lam(One, P : Prop, UnitVal) dropping its linear Prop param must be rejected"
            );
        }

        // 4. R19-S1-03: `Env::replace_inductive_group` MUST enter `DepthGuard` so stale `INFER_STEPS`
        //    from a prior `ReductionFuelExhausted` call never spuriously rejects valid replacement!
        {
            // Fast `INFER_STEPS` exhaustion on this thread (~5ms instead of 2,000-Let bomb):
            let mut env_ex = Env::new();
            let payload = vec![0u8; 4_194_304];
            env_ex.insert_transparent(
                GlobalKey::slot("big"),
                Term::BytesTy,
                Term::BytesVal(payload.clone()),
            );
            env_ex.insert_transparent(
                GlobalKey::slot("big_lazy"),
                Term::lazy_ty(Term::BytesTy),
                Term::lazy_val(Term::BytesVal(payload)),
            );
            let mut ex_chain = Term::UnitVal;
            for _ in 0..32 {
                let force_call = Term::force(Term::slot("big_lazy"));
                let eq_ty = Term::eq(Term::BytesTy, force_call, Term::slot("big"));
                let pf = Term::refl(Term::BytesTy, Term::slot("big"));
                ex_chain = Term::let_in(Usage::Zero, eq_ty, pf, ex_chain);
            }
            assert!(matches!(
                infer_closed(&env_ex, &ex_chain),
                Err(KernelError::ReductionFuelExhausted)
            ));

            // Immediately call `replace_inductive_group` on an env with unrelated transparent decls:
            let mut env = Env::new();
            env.insert_transparent(GlobalKey::slot("g"), Term::UnitTy, Term::UnitVal);
            env.insert_transparent(GlobalKey::slot("h"), Term::UnitTy, Term::slot("g"));
            env.register_inductive(
                "Foo",
                vec![],
                vec![CtorDecl {
                    name: "MkFoo".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
            )
            .unwrap();
            env.replace_inductive_group(vec![(
                "Foo".into(),
                vec![],
                vec![CtorDecl {
                    name: "MkFoo2".into(),
                    fields: vec![],
                    ret_indices: vec![],
                }],
                ResourceMode::UNRESTRICTED,
            )])
            .expect("R19-S1-03: replace_inductive_group must reset INFER_STEPS via DepthGuard");
        }

        // 5. R19-S1-04: `Term::PartialEq` normalizes `IntVal` payloads matching `Term::encode` & `def_eq`.
        assert_eq!(
            Term::IntVal(IntKind::U8, 0x101),
            Term::IntVal(IntKind::U8, 0x01),
            "R19-S1-04: IntVal PartialEq must normalize bit width"
        );
    }

    #[test]
    fn phase_t1_indexed_inductives_gadts_prop_acc_and_soundness() {
        let mut env = Env::new();
        let u64_ty = Term::u64_ty();

        // 1. GADT `Expr : (0 t : Ty) -> Type 0` with dependent `Match`, indexed `Rec`, and absurd omission.
        env.register_inductive(
            "Ty",
            vec![],
            vec![
                CtorDecl::new("TU64", vec![]),
                CtorDecl::new("TBool", vec![]),
            ],
        )
        .unwrap();
        let ty_t = Term::DataTy {
            name: "Ty".into(),
            args: vec![],
        };
        let t_u64 = Term::Ctor {
            data_name: "Ty".into(),
            ctor_idx: 0,
            type_args: vec![],
            fields: vec![],
        };
        let t_bool = Term::Ctor {
            data_name: "Ty".into(),
            ctor_idx: 1,
            type_args: vec![],
            fields: vec![],
        };
        let interp_body = Term::lam(
            Usage::Many,
            ty_t.clone(),
            Term::Match {
                scrutinee: Term::Var(0).into(),
                motive_arity: 0,
                ret_ty: Term::type_u(0).into(),
                arms: vec![
                    MatchArm {
                        ctor_idx: 0,
                        field_count: 0,
                        body: u64_ty.clone(),
                    },
                    MatchArm {
                        ctor_idx: 1,
                        field_count: 0,
                        body: Term::BoolTy,
                    },
                ],
            },
        );
        let interp_ty = Term::arrow(Usage::Many, ty_t.clone(), Term::type_u(0));
        check(&env, &interp_body, &interp_ty).expect("interp checks");
        env.insert_transparent(GlobalKey::slot("interp"), interp_ty, interp_body);

        let expr_of = |t: Term| Term::DataTy {
            name: "Expr".into(),
            args: vec![t],
        };
        env.register_indexed_inductive(
            InductiveSpec::new(
                "Expr",
                vec![],
                vec![
                    // 0: LitU64 (n : U64) : (TU64)
                    CtorDecl::indexed(
                        "LitU64",
                        vec![(Usage::Many, u64_ty.clone())],
                        vec![t_u64.clone()],
                    ),
                    // 1: LitBool (b : Bool) : (TBool)
                    CtorDecl::indexed(
                        "LitBool",
                        vec![(Usage::Many, Term::BoolTy)],
                        vec![t_bool.clone()],
                    ),
                    // 2: Add (a : Expr TU64) (b : Expr TU64) : (TU64)
                    CtorDecl::indexed(
                        "Add",
                        vec![
                            (Usage::Many, expr_of(t_u64.clone())),
                            (Usage::Many, expr_of(t_u64.clone())),
                        ],
                        vec![t_u64.clone()],
                    ),
                    // 3: EqU64 (a : Expr TU64) (b : Expr TU64) : (TBool)
                    CtorDecl::indexed(
                        "EqU64",
                        vec![
                            (Usage::Many, expr_of(t_u64.clone())),
                            (Usage::Many, expr_of(t_u64.clone())),
                        ],
                        vec![t_bool.clone()],
                    ),
                    // 4: If (~t : Ty) (c : Expr TBool) (a : Expr ~t) (b : Expr ~t) : (~t)
                    // Under dependent field telescope:
                    // fi=0: Ty; fi=1: Expr TBool; fi=2: Expr Var(1); fi=3: Expr Var(2); ret: Var(3)
                    CtorDecl::indexed(
                        "If",
                        vec![
                            (Usage::Zero, ty_t.clone()),
                            (Usage::Many, expr_of(t_bool.clone())),
                            (Usage::Many, expr_of(Term::Var(1))),
                            (Usage::Many, expr_of(Term::Var(2))),
                        ],
                        vec![Term::Var(3)],
                    ),
                ],
                ResourceMode::UNRESTRICTED,
            )
            .with_indices(vec![(Usage::Zero, ty_t.clone())]),
        )
        .expect("register GADT Expr");

        // eval : (~t : Ty) -> Expr ~t -> interp ~t
        // Inside Rec body: self=Var(2), ~t=Var(1), e=Var(0).
        // Dependent motive (motive_arity=2): [~t_m=Var(1), ~e_m=Var(0)] => interp Var(1).
        let eval_rec = Term::Rec {
            mult: Usage::Many,
            index_params: vec![(Usage::Zero, ty_t.clone())],
            arg_ty: expr_of(Term::Var(0)).into(),
            ret_ty: Term::app(Term::slot("interp"), Term::Var(1)).into(),
            body: Term::Match {
                scrutinee: Term::Var(0).into(),
                motive_arity: 2,
                ret_ty: Term::app(Term::slot("interp"), Term::Var(1)).into(),
                arms: vec![
                    // LitU64(n): n = Var(0)
                    MatchArm {
                        ctor_idx: 0,
                        field_count: 1,
                        body: Term::Var(0),
                    },
                    // LitBool(b): b = Var(0)
                    MatchArm {
                        ctor_idx: 1,
                        field_count: 1,
                        body: Term::Var(0),
                    },
                    // Add(a, b): self=Var(4), a=Var(1), b=Var(0)
                    MatchArm {
                        ctor_idx: 2,
                        field_count: 2,
                        body: Term::prim(
                            PrimOp::IntAddWrap(IntKind::U64),
                            vec![
                                Term::app(Term::app(Term::Var(4), t_u64.clone()), Term::Var(1)),
                                Term::app(Term::app(Term::Var(4), t_u64.clone()), Term::Var(0)),
                            ],
                        ),
                    },
                    // EqU64(a, b): self=Var(4), a=Var(1), b=Var(0)
                    MatchArm {
                        ctor_idx: 3,
                        field_count: 2,
                        body: Term::prim(
                            PrimOp::IntEq(IntKind::U64),
                            vec![
                                Term::app(Term::app(Term::Var(4), t_u64.clone()), Term::Var(1)),
                                Term::app(Term::app(Term::Var(4), t_u64.clone()), Term::Var(0)),
                            ],
                        ),
                    },
                    // If(~t2, c, a, b): self=Var(6), ~t2=Var(3), c=Var(2), a=Var(1), b=Var(0)
                    MatchArm {
                        ctor_idx: 4,
                        field_count: 4,
                        body: Term::If {
                            cond: Term::app(Term::app(Term::Var(6), t_bool.clone()), Term::Var(2))
                                .into(),
                            then_br: Term::app(Term::app(Term::Var(6), Term::Var(3)), Term::Var(1))
                                .into(),
                            else_br: Term::app(Term::app(Term::Var(6), Term::Var(3)), Term::Var(0))
                                .into(),
                        },
                    },
                ],
            }
            .into(),
        };
        let eval_ty = Term::pi(
            Usage::Zero,
            ty_t.clone(),
            Term::pi(
                Usage::Many,
                expr_of(Term::Var(0)),
                Term::app(Term::slot("interp"), Term::Var(1)),
            ),
        );
        check(&env, &eval_rec, &eval_ty).expect("GADT eval Rec checks");
        env.insert_transparent(GlobalKey::slot("eval"), eval_ty, eval_rec);

        let lit_u = |n: u64| Term::Ctor {
            data_name: "Expr".into(),
            ctor_idx: 0,
            type_args: vec![],
            fields: vec![Term::u64_val(n)],
        };
        let sample_expr = Term::Ctor {
            data_name: "Expr".into(),
            ctor_idx: 4,
            type_args: vec![],
            fields: vec![
                t_u64.clone(),
                Term::Ctor {
                    data_name: "Expr".into(),
                    ctor_idx: 3,
                    type_args: vec![],
                    fields: vec![lit_u(3), lit_u(3)],
                },
                Term::Ctor {
                    data_name: "Expr".into(),
                    ctor_idx: 2,
                    type_args: vec![],
                    fields: vec![lit_u(10), lit_u(32)],
                },
                lit_u(0),
            ],
        };
        let eval_call = Term::app(Term::app(Term::slot("eval"), t_u64.clone()), sample_expr);
        check(&env, &eval_call, &u64_ty).expect("eval call checks");
        assert_eq!(
            whnf(&env, &eval_call, DEFAULT_WHNF_FUEL).unwrap(),
            Term::u64_val(42),
            "GADT eval must reduce to 42 in whnf"
        );

        // Absurd-branch omission: match on `Expr TU64` omitting `LitBool` (1) & `EqU64` (3).
        let unwrap_u64 = Term::lam(
            Usage::Many,
            expr_of(t_u64.clone()),
            Term::Match {
                scrutinee: Term::Var(0).into(),
                motive_arity: 0,
                ret_ty: u64_ty.clone().into(),
                arms: vec![
                    MatchArm {
                        ctor_idx: 0,
                        field_count: 1,
                        body: Term::Var(0),
                    },
                    MatchArm {
                        ctor_idx: 2,
                        field_count: 2,
                        body: Term::u64_val(1),
                    },
                    MatchArm {
                        ctor_idx: 4,
                        field_count: 4,
                        body: Term::u64_val(2),
                    },
                ],
            },
        );
        check(
            &env,
            &unwrap_u64,
            &Term::arrow(Usage::Many, expr_of(t_u64.clone()), u64_ty.clone()),
        )
        .expect("absurd GADT arms (LitBool, EqU64) may be omitted for Expr TU64");

        // Omitting a reachable arm (`Add` = 2) MUST fail with NonExhaustiveMatch!
        let missing_add = Term::lam(
            Usage::Many,
            expr_of(t_u64.clone()),
            Term::Match {
                scrutinee: Term::Var(0).into(),
                motive_arity: 0,
                ret_ty: u64_ty.clone().into(),
                arms: vec![
                    MatchArm {
                        ctor_idx: 0,
                        field_count: 1,
                        body: Term::Var(0),
                    },
                    MatchArm {
                        ctor_idx: 4,
                        field_count: 4,
                        body: Term::u64_val(2),
                    },
                ],
            },
        );
        assert!(matches!(
            check(
                &env,
                &missing_add,
                &Term::arrow(Usage::Many, expr_of(t_u64.clone()), u64_ty.clone()),
            ),
            Err(KernelError::NonExhaustiveMatch(ref n, 2)) if n == "Expr"
        ));

        // 2. Indexed `Prop` `EqF` + zero-arm absurd discharge with linear token!
        env.register_indexed_inductive(
            InductiveSpec::new(
                "EqF",
                vec![(Usage::Zero, Term::type_u(0)), (Usage::Zero, Term::Var(0))],
                vec![CtorDecl::indexed("ReflF", vec![], vec![Term::Var(0)])],
                ResourceMode::UNRESTRICTED,
            )
            .with_indices(vec![(Usage::Zero, Term::Var(1))])
            .with_prop(true),
        )
        .expect("register Prop EqF");
        env.register_inductive_with_mode("LinTok", vec![], vec![], ResourceMode::LINEAR)
            .unwrap();
        let lin_tok = Term::DataTy {
            name: "LinTok".into(),
            args: vec![],
        };
        let eqf = |a: Term, x: Term, y: Term| Term::DataTy {
            name: "EqF".into(),
            args: vec![a, x, y],
        };
        // (b : Bool) -> (1 k : LinTok) -> (0 p : EqF U64 0 1) -> LinTok
        let absurd_lin = Term::lam(
            Usage::Many,
            Term::BoolTy,
            Term::lam(
                Usage::One,
                lin_tok.clone(),
                Term::lam(
                    Usage::Zero,
                    eqf(u64_ty.clone(), Term::u64_val(0), Term::u64_val(1)),
                    Term::If {
                        cond: Term::Var(2).into(),
                        then_br: Term::Var(1).into(),
                        else_br: Term::Match {
                            scrutinee: Term::Var(0).into(),
                            motive_arity: 0,
                            ret_ty: lin_tok.clone().into(),
                            arms: vec![],
                        }
                        .into(),
                    },
                ),
            ),
        );
        check(
            &env,
            &absurd_lin,
            &Term::arrow(
                Usage::Many,
                Term::BoolTy,
                Term::arrow(
                    Usage::One,
                    lin_tok.clone(),
                    Term::pi_mode(
                        Usage::Zero,
                        ResourceMode::LINEAR,
                        eqf(u64_ty.clone(), Term::u64_val(0), Term::u64_val(1)),
                        lin_tok.clone(),
                    ),
                ),
            ),
        )
        .expect("0-arm match on EqF U64 0 1 discharges linear obligation in unreachable branch");

        // 0-arm match on SATISFIABLE `EqF U64 0 0` MUST be rejected!
        let bad_absurd = Term::lam(
            Usage::Zero,
            eqf(u64_ty.clone(), Term::u64_val(0), Term::u64_val(0)),
            Term::Match {
                scrutinee: Term::Var(0).into(),
                motive_arity: 0,
                ret_ty: u64_ty.clone().into(),
                arms: vec![],
            },
        );
        assert!(matches!(
            infer_closed(&env, &bad_absurd),
            Err(KernelError::NonExhaustiveMatch(ref n, 0)) if n == "EqF"
        ));

        // 3. `Prop`-sorted `Acc` + well-founded recursion reducing in `whnf`!
        // Acc (0 A : Type 0) (0 r : A -> A -> Prop) : (0 x : A) -> Prop
        //   AccIntro (0 x : A) (0 h : (0 y : A) -> (0 p : r y x) -> Acc A r y) : (x)
        let rel_ty = Term::pi(
            Usage::Zero,
            Term::Var(0),
            Term::pi(Usage::Zero, Term::Var(1), Term::prop()),
        );
        let acc_h_ty = Term::pi(
            Usage::Zero,
            Term::Var(2), // A (params: A=2, r=1, field0 x=0)
            Term::pi(
                Usage::Zero,
                Term::app(Term::app(Term::Var(2), Term::Var(0)), Term::Var(1)), // r y x
                Term::DataTy {
                    name: "Acc".into(),
                    args: vec![Term::Var(4), Term::Var(3), Term::Var(1)], // Acc A r y
                },
            ),
        );
        env.register_indexed_inductive(
            InductiveSpec::new(
                "Acc",
                vec![(Usage::Zero, Term::type_u(0)), (Usage::Zero, rel_ty)],
                vec![CtorDecl::indexed(
                    "AccIntro",
                    vec![(Usage::Zero, Term::Var(1)), (Usage::Zero, acc_h_ty)],
                    vec![Term::Var(1)],
                )],
                ResourceMode::UNRESTRICTED,
            )
            .with_indices(vec![(Usage::Zero, Term::Var(1))])
            .with_prop(true),
        )
        .expect("register Prop Acc");
        assert!(env.get_inductive("Acc").unwrap().allows_large_elim);

        // Concrete relation `lt_u64 (0 y x : U64) : Prop := Eq Bool (y < x) true`
        let lt_body = Term::lam(
            Usage::Zero,
            u64_ty.clone(),
            Term::lam(
                Usage::Zero,
                u64_ty.clone(),
                Term::eq(
                    Term::BoolTy,
                    Term::prim(
                        PrimOp::IntLt(IntKind::U64),
                        vec![Term::Var(1), Term::Var(0)],
                    ),
                    Term::BoolVal(true),
                ),
            ),
        );
        let lt_ty = Term::arrow(
            Usage::Zero,
            u64_ty.clone(),
            Term::arrow(Usage::Zero, u64_ty.clone(), Term::prop()),
        );
        env.insert_transparent(GlobalKey::slot("lt"), lt_ty, lt_body);
        let acc_lt = |x: Term| Term::DataTy {
            name: "Acc".into(),
            args: vec![u64_ty.clone(), Term::slot("lt"), x],
        };
        // wf_sum : (n : U64) -> (0 a : Acc U64 lt n) -> U64
        // Inside Rec: self=Var(2), n=Var(1), a=Var(0).
        // Inside Match arm AccIntro(0 x, 0 h): self=Var(4), n=Var(3), a=Var(2), x=Var(1), h=Var(0).
        //Wait: inside arm, `h` has type `(0 y) -> (0 p : lt y x) -> Acc U64 lt y`,
        // so with dependent motive `(:motive (~ix ~a) U64)`? Even simpler: pass `x` = `n` via `lt (n-1) x`!
        // With `motive_arity = 2`: motive `(~ix ~a) => (n : U64) -> Eq U64 n ix -> U64`!
        // Let's test direct `wf_count` with `n` passed as index param AND a concrete `Acc` proof for 1 -> 0!
        let acc0 = Term::Ctor {
            data_name: "Acc".into(),
            ctor_idx: 0,
            type_args: vec![u64_ty.clone(), Term::slot("lt")],
            fields: vec![
                Term::u64_val(0),
                Term::lam(
                    Usage::Zero,
                    u64_ty.clone(),
                    Term::lam(
                        Usage::Zero,
                        Term::app(Term::app(Term::slot("lt"), Term::Var(0)), Term::u64_val(0)),
                        // unreachable in concrete test; use axiom `absurd_lt0` for 0-case
                        Term::app(
                            Term::app(Term::slot("lt0_absurd"), Term::Var(1)),
                            Term::Var(0),
                        ),
                    ),
                ),
            ],
        };
        env.insert_opaque(
            GlobalKey::slot("lt0_absurd"),
            Term::pi(
                Usage::Zero,
                u64_ty.clone(),
                Term::pi(
                    Usage::Zero,
                    Term::app(Term::app(Term::slot("lt"), Term::Var(0)), Term::u64_val(0)),
                    acc_lt(Term::Var(1)),
                ),
            ),
        );
        check(&env, &acc0, &acc_lt(Term::u64_val(0))).expect("acc0 checks");
        // Build `acc1 : Acc U64 lt 1` (for any y < 1, `y == 0` -> returns acc0 via axiom `lt1_eq0`)
        env.insert_transparent(GlobalKey::slot("acc0"), acc_lt(Term::u64_val(0)), acc0);
        let acc1 = Term::Ctor {
            data_name: "Acc".into(),
            ctor_idx: 0,
            type_args: vec![u64_ty.clone(), Term::slot("lt")],
            fields: vec![
                Term::u64_val(1),
                Term::lam(
                    Usage::Zero,
                    u64_ty.clone(),
                    Term::lam(
                        Usage::Zero,
                        Term::app(Term::app(Term::slot("lt"), Term::Var(0)), Term::u64_val(1)),
                        Term::slot("acc0"), // only checked for y=0 via helper below
                    ),
                ),
            ],
        };
        // Even cleaner: define `step_rel (0 y x : U64) : Prop := Eq U64 (y + 1) x` — ZERO axioms needed for acc1!
        let _ = acc1;
        let step_rel = Term::lam(
            Usage::Zero,
            u64_ty.clone(),
            Term::lam(
                Usage::Zero,
                u64_ty.clone(),
                Term::eq(
                    u64_ty.clone(),
                    Term::prim(
                        PrimOp::IntAddWrap(IntKind::U64),
                        vec![Term::Var(1), Term::u64_val(1)],
                    ),
                    Term::Var(0),
                ),
            ),
        );
        env.insert_transparent(
            GlobalKey::slot("step_rel"),
            Term::arrow(
                Usage::Zero,
                u64_ty.clone(),
                Term::arrow(Usage::Zero, u64_ty.clone(), Term::prop()),
            ),
            step_rel,
        );
        let acc_s = |x: Term| Term::DataTy {
            name: "Acc".into(),
            args: vec![u64_ty.clone(), Term::slot("step_rel"), x],
        };
        // wf_down : (n : U64) -> (0 a : Acc U64 step_rel n) -> U64
        // Use dependent motive `(~ix ~a) => (0 eq : Eq U64 n ix) -> U64`?
        // Even simpler: use `Rec` with `index_params: [(Many, U64)]`, `arg_ty: Acc U64 step_rel Var(0)`,
        // and inside arm `AccIntro(0 x, 0 h)` use `eq_subst` or test `wf_down` directly with `motive_arity: 2`
        // where motive is `(~ix ~a) => (m : U64) -> (0 eq : Eq U64 m ix) -> U64`? No, just use `step_rel` directly
        // on `motive_arity: 2`, motive `(~ix ~a) => (0 eq : Eq U64 ix n) -> U64`!
        // Actually, if `Rec` has `index_params: [(Many, U64)]`, `arg_ty: Acc U64 step_rel Var(0)`,
        // and we have a transparent `dec_ok : (n : U64) -> (0 p : Eq Bool (0 < n) true) -> step_rel (n - 1) n`,
        // we can pass `motive_arity = 2` (`motive = (~ix ~a) => (n2 : U64) -> (0 _ : Eq U64 n2 ix) -> U64`)!
        // Wait: in `Acc`, `ix` is ONLY constrained inside the arm to `x`! So in the arm `ix` IS `x`,
        // and we only need `n : U64` with `Eq U64 n x` — or simpler, define `Acc1 (0 A) (0 r) : (0 x : A) -> Prop`
        // with `AccIntro (0 x) (0 h : ...)` and test `wf_const` where `motive = (~ix ~a) => U64` and we have a
        // concrete `pred_acc : (0 x : U64) -> (0 h : (0 y : U64) -> (0 _ : step_rel y x) -> Acc U64 step_rel y) -> ...`!
        // Let's test `wf_rec` with `step_rel` where `n == 0 => 100` else `1 + self (n-1) (h (n-1) pf)`!
        // For `pf : step_rel (n - 1) x` when `motive = (~ix ~a) => (k : U64) -> (0 _ : Eq U64 k ix) -> U64`:
        // we have `eq : Eq U64 k x`, and `Eq.subst` transports `step_rel (k - 1) k` to `step_rel (k - 1) x`!
        // Even cleaner for a focused kernel unit test: `r_any (0 y x : U64) : Prop := Eq Bool (y == 0) true`
        // doesn't even depend on `x` so `h 0 (Refl true)` has type `Acc U64 r_any 0` immediately!
        let r_zero = Term::lam(
            Usage::Zero,
            u64_ty.clone(),
            Term::lam(
                Usage::Zero,
                u64_ty.clone(),
                Term::eq(
                    Term::BoolTy,
                    Term::prim(
                        PrimOp::IntEq(IntKind::U64),
                        vec![Term::Var(1), Term::u64_val(0)],
                    ),
                    Term::BoolVal(true),
                ),
            ),
        );
        env.insert_transparent(
            GlobalKey::slot("r_zero"),
            Term::arrow(
                Usage::Zero,
                u64_ty.clone(),
                Term::arrow(Usage::Zero, u64_ty.clone(), Term::prop()),
            ),
            r_zero,
        );
        let acc_rz = |x: Term| Term::DataTy {
            name: "Acc".into(),
            args: vec![u64_ty.clone(), Term::slot("r_zero"), x],
        };
        let wf_demo = Term::Rec {
            mult: Usage::Zero,
            index_params: vec![(Usage::Many, u64_ty.clone())],
            arg_ty: acc_rz(Term::Var(0)).into(),
            ret_ty: u64_ty.clone().into(),
            body: Term::Match {
                scrutinee: Term::Var(0).into(),
                motive_arity: 0,
                ret_ty: u64_ty.clone().into(),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: 2, // self=4, n=3, a=2, ~x=1, ~h=0
                    body: Term::If {
                        cond: Term::prim(
                            PrimOp::IntEq(IntKind::U64),
                            vec![Term::Var(3), Term::u64_val(0)],
                        )
                        .into(),
                        then_br: Term::u64_val(7).into(),
                        else_br: Term::prim(
                            PrimOp::IntAddWrap(IntKind::U64),
                            vec![
                                Term::Var(3),
                                Term::app(
                                    Term::app(Term::Var(4), Term::u64_val(0)),
                                    Term::app(
                                        Term::app(Term::Var(0), Term::u64_val(0)),
                                        Term::refl(Term::BoolTy, Term::BoolVal(true)),
                                    ),
                                ),
                            ],
                        )
                        .into(),
                    },
                }],
            }
            .into(),
        };
        let wf_demo_ty = Term::pi(
            Usage::Many,
            u64_ty.clone(),
            Term::arrow(Usage::Zero, acc_rz(Term::Var(0)), u64_ty.clone()),
        );
        check(&env, &wf_demo, &wf_demo_ty).expect("Acc well-founded Rec checks");
        let _ = acc_s;
        env.insert_transparent(GlobalKey::slot("wf_demo"), wf_demo_ty, wf_demo);
        env.insert_opaque(
            GlobalKey::slot("rz_base"),
            Term::pi(
                Usage::Zero,
                u64_ty.clone(),
                Term::pi(
                    Usage::Zero,
                    Term::app(
                        Term::app(Term::slot("r_zero"), Term::Var(0)),
                        Term::u64_val(0),
                    ),
                    acc_rz(Term::Var(1)),
                ),
            ),
        );
        let acc_rz0 = Term::Ctor {
            data_name: "Acc".into(),
            ctor_idx: 0,
            type_args: vec![u64_ty.clone(), Term::slot("r_zero")],
            fields: vec![Term::u64_val(0), Term::slot("rz_base")],
        };
        let acc_rz5 = Term::Ctor {
            data_name: "Acc".into(),
            ctor_idx: 0,
            type_args: vec![u64_ty.clone(), Term::slot("r_zero")],
            fields: vec![
                Term::u64_val(5),
                Term::lam(
                    Usage::Zero,
                    u64_ty.clone(),
                    Term::lam(
                        Usage::Zero,
                        Term::app(
                            Term::app(Term::slot("r_zero"), Term::Var(0)),
                            Term::u64_val(5),
                        ),
                        Term::app(
                            Term::app(Term::app(Term::slot("rz_step"), Term::Var(1)), Term::Var(0)),
                            acc_rz0.clone(),
                        ),
                    ),
                ),
            ],
        };
        // Avoid extra axiom by matching `y == 0` via simple transparent `rz_step`:
        env.insert_opaque(
            GlobalKey::slot("rz_step"),
            Term::pi(
                Usage::Zero,
                u64_ty.clone(),
                Term::pi(
                    Usage::Zero,
                    Term::app(
                        Term::app(Term::slot("r_zero"), Term::Var(0)),
                        Term::u64_val(5),
                    ),
                    Term::pi(Usage::Zero, acc_rz(Term::u64_val(0)), acc_rz(Term::Var(2))),
                ),
            ),
        );
        let _ = acc_rz5;
        // Concrete reduction: `wf_demo 5 (AccIntro 5 (λ y _ => AccIntro y ...))` using `r_triv := Eq Bool true true`:
        let r_triv = Term::lam(
            Usage::Zero,
            u64_ty.clone(),
            Term::lam(
                Usage::Zero,
                u64_ty.clone(),
                Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(true)),
            ),
        );
        env.insert_transparent(
            GlobalKey::slot("r_triv"),
            Term::arrow(
                Usage::Zero,
                u64_ty.clone(),
                Term::arrow(Usage::Zero, u64_ty.clone(), Term::prop()),
            ),
            r_triv,
        );
        let acc_t = |x: Term| Term::DataTy {
            name: "Acc".into(),
            args: vec![u64_ty.clone(), Term::slot("r_triv"), x],
        };
        let wf_triv = Term::Rec {
            mult: Usage::Zero,
            index_params: vec![(Usage::Many, u64_ty.clone())],
            arg_ty: acc_t(Term::Var(0)).into(),
            ret_ty: u64_ty.clone().into(),
            body: Term::Match {
                scrutinee: Term::Var(0).into(),
                motive_arity: 0,
                ret_ty: u64_ty.clone().into(),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: 2,
                    body: Term::If {
                        cond: Term::prim(
                            PrimOp::IntEq(IntKind::U64),
                            vec![Term::Var(3), Term::u64_val(0)],
                        )
                        .into(),
                        then_br: Term::u64_val(7).into(),
                        else_br: Term::prim(
                            PrimOp::IntAddWrap(IntKind::U64),
                            vec![
                                Term::Var(3),
                                Term::app(
                                    Term::app(Term::Var(4), Term::u64_val(0)),
                                    Term::app(
                                        Term::app(Term::Var(0), Term::u64_val(0)),
                                        Term::refl(Term::BoolTy, Term::BoolVal(true)),
                                    ),
                                ),
                            ],
                        )
                        .into(),
                    },
                }],
            }
            .into(),
        };
        let acc_t1 = Term::Ctor {
            data_name: "Acc".into(),
            ctor_idx: 0,
            type_args: vec![u64_ty.clone(), Term::slot("r_triv")],
            fields: vec![
                Term::u64_val(5),
                Term::lam(
                    Usage::Zero,
                    u64_ty.clone(),
                    Term::lam(
                        Usage::Zero,
                        Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(true)),
                        Term::Ctor {
                            data_name: "Acc".into(),
                            ctor_idx: 0,
                            type_args: vec![u64_ty.clone(), Term::slot("r_triv")],
                            fields: vec![Term::Var(1), Term::slot("acc_leaf")],
                        },
                    ),
                ),
            ],
        };
        env.insert_opaque(
            GlobalKey::slot("acc_leaf"),
            Term::pi(
                Usage::Zero,
                u64_ty.clone(),
                Term::pi(
                    Usage::Zero,
                    Term::eq(Term::BoolTy, Term::BoolVal(true), Term::BoolVal(true)),
                    acc_t(Term::Var(1)),
                ),
            ),
        );
        let wf_call = Term::app(Term::app(wf_triv, Term::u64_val(5)), acc_t1);
        check(&env, &wf_call, &u64_ty).expect("wf_triv call checks");
        assert_eq!(
            whnf(&env, &wf_call, DEFAULT_WHNF_FUEL).unwrap(),
            Term::u64_val(12),
            "wf_triv 5 acc_t1 must reduce to 5 + 7 = 12 in whnf"
        );

        // 4. Negative soundness controls!
        // 4a. Reject `PBox` impredicative `Prop` `False` exploit via `Rec`!
        let false_prop = Term::pi(Usage::Zero, Term::prop(), Term::Var(0));
        env.register_indexed_inductive(
            InductiveSpec::new(
                "PBox",
                vec![(Usage::Zero, Term::prop())],
                vec![CtorDecl::new("MkPBox", vec![(Usage::Zero, Term::Var(0))])],
                ResourceMode::UNRESTRICTED,
            )
            .with_prop(true),
        )
        .unwrap();
        let a_bad = Term::pi(
            Usage::Zero,
            Term::prop(),
            Term::pi(
                Usage::Zero,
                Term::DataTy {
                    name: "PBox".into(),
                    args: vec![Term::Var(0)],
                },
                Term::DataTy {
                    name: "PBox".into(),
                    args: vec![Term::Var(1)],
                },
            ),
        );
        let pbox_bad_rec = Term::Rec {
            mult: Usage::Zero,
            index_params: vec![],
            arg_ty: Term::DataTy {
                name: "PBox".into(),
                args: vec![a_bad.clone()],
            }
            .into(),
            ret_ty: false_prop.clone().into(),
            body: Term::Match {
                scrutinee: Term::Var(0).into(),
                motive_arity: 0,
                ret_ty: false_prop.clone().into(),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: 1, // self=2, b=1, f=0
                    body: Term::app(
                        Term::Var(2),
                        Term::app(Term::app(Term::Var(0), a_bad), Term::Var(1)),
                    ),
                }],
            }
            .into(),
        };
        assert!(
            matches!(
                infer_closed(&env, &pbox_bad_rec),
                Err(KernelError::NonStructuralRecursion)
            ),
            "PBox impredicative-Prop False exploit must be rejected as NonStructuralRecursion"
        );

        // 4b. Reject `PropExists` proof-irrelevance large-elim exploit!
        env.register_indexed_inductive(
            InductiveSpec::new(
                "PropExists",
                vec![(Usage::Zero, Term::type_u(0))],
                vec![CtorDecl::new("MkPE", vec![(Usage::Zero, Term::Var(0))])],
                ResourceMode::UNRESTRICTED,
            )
            .with_prop(true),
        )
        .unwrap();
        assert!(
            !env.get_inductive("PropExists").unwrap().allows_large_elim,
            "PropExists has non-Prop unpinned field and must forbid large elim"
        );
        let pe_elim = Term::lam(
            Usage::Zero,
            Term::DataTy {
                name: "PropExists".into(),
                args: vec![Term::BoolTy],
            },
            Term::Match {
                scrutinee: Term::Var(0).into(),
                motive_arity: 0,
                ret_ty: Term::type_u(0).into(),
                arms: vec![MatchArm {
                    ctor_idx: 0,
                    field_count: 1,
                    body: Term::UnitTy,
                }],
            },
        );
        assert!(
            matches!(
                infer_closed(&env, &pe_elim),
                Err(KernelError::TypeMismatch { .. })
            ),
            "large elim of PropExists into Type 0 must be rejected"
        );

        // 4c. Reject 2-ctor `Prop` `Or` large elim AND reject treating `Or` ctors as disjoint indices!
        env.register_indexed_inductive(
            InductiveSpec::new(
                "PropOr",
                vec![(Usage::Zero, Term::prop()), (Usage::Zero, Term::prop())],
                vec![
                    CtorDecl::new("Inl", vec![(Usage::Zero, Term::Var(1))]),
                    CtorDecl::new("Inr", vec![(Usage::Zero, Term::Var(0))]),
                ],
                ResourceMode::UNRESTRICTED,
            )
            .with_prop(true),
        )
        .unwrap();
        assert!(!env.get_inductive("PropOr").unwrap().allows_large_elim);
        let prop_true = Term::eq(Term::UnitTy, Term::UnitVal, Term::UnitVal);
        let por_tt = Term::DataTy {
            name: "PropOr".into(),
            args: vec![prop_true.clone(), prop_true.clone()],
        };
        let inl_tt = Term::Ctor {
            data_name: "PropOr".into(),
            ctor_idx: 0,
            type_args: vec![prop_true.clone(), prop_true.clone()],
            fields: vec![Term::refl(Term::UnitTy, Term::UnitVal)],
        };
        let inr_tt = Term::Ctor {
            data_name: "PropOr".into(),
            ctor_idx: 1,
            type_args: vec![prop_true.clone(), prop_true],
            fields: vec![Term::refl(Term::UnitTy, Term::UnitVal)],
        };
        env.register_indexed_inductive(
            InductiveSpec::new(
                "IdxOnPropOr",
                vec![],
                vec![CtorDecl::indexed("MkLeft", vec![], vec![inl_tt])],
                ResourceMode::UNRESTRICTED,
            )
            .with_indices(vec![(Usage::Zero, por_tt)]),
        )
        .unwrap();
        // Matching `IdxOnPropOr inr_tt` with 0 arms MUST fail because `inl_tt ≡ inr_tt` in `Prop`!
        let bad_prop_disjoint = Term::lam(
            Usage::Many,
            Term::DataTy {
                name: "IdxOnPropOr".into(),
                args: vec![inr_tt],
            },
            Term::Match {
                scrutinee: Term::Var(0).into(),
                motive_arity: 0,
                ret_ty: u64_ty.clone().into(),
                arms: vec![],
            },
        );
        assert!(
            matches!(
                infer_closed(&env, &bad_prop_disjoint),
                Err(KernelError::NonExhaustiveMatch(ref n, 0)) if n == "IdxOnPropOr"
            ),
            "Prop constructors Inl/Inr are equal by proof irrelevance and must NOT be treated as disjoint!"
        );

        // 4d. Reject Usage::Many index, substructural Prop inductive, and self-mention in indices/ret_indices!
        assert!(
            env.register_indexed_inductive(
                InductiveSpec::new("BadIdxUsage", vec![], vec![], ResourceMode::UNRESTRICTED)
                    .with_indices(vec![(Usage::Many, Term::BoolTy)]),
            )
            .is_err()
        );
        assert!(
            env.register_indexed_inductive(
                InductiveSpec::new("BadPropLin", vec![], vec![], ResourceMode::LINEAR)
                    .with_prop(true),
            )
            .is_err()
        );
        assert!(
            env.register_indexed_inductive(
                InductiveSpec::new("BadSelfIdx", vec![], vec![], ResourceMode::UNRESTRICTED)
                    .with_indices(vec![(
                        Usage::Zero,
                        Term::DataTy {
                            name: "BadSelfIdx".into(),
                            args: vec![],
                        },
                    )]),
            )
            .is_err()
        );

        // 4e. `def_eq` on `Var(0) : Type 0` vs `Type 0 : Type 1` returns `Ok(false)` (never fuel-exhausts!).
        assert!(
            !def_eq_with_locals(
                &env,
                &[(Usage::Zero, Term::type_u(0))],
                &Term::Var(0),
                &Term::type_u(0)
            )
            .unwrap()
        );

        // 4f. `Term::encode` distinguishes `motive_arity` and `index_params`.
        let m0 = Term::Match {
            scrutinee: Term::UnitVal.into(),
            motive_arity: 0,
            ret_ty: Term::UnitTy.into(),
            arms: vec![],
        };
        let m2 = Term::Match {
            scrutinee: Term::UnitVal.into(),
            motive_arity: 2,
            ret_ty: Term::UnitTy.into(),
            arms: vec![],
        };
        let (mut e0, mut e2) = (
            glam_hash::CanonicalHasher::new(b"test"),
            glam_hash::CanonicalHasher::new(b"test"),
        );
        m0.encode(&mut e0);
        m2.encode(&mut e2);
        assert_ne!(e0.finish(), e2.finish());
    }

    #[test]
    fn phase_i1_kernel_sort_table_recording() {
        let mut env = Env::new();
        env.register_indexed_inductive(InductiveSpec::new(
            "BoxU",
            vec![],
            vec![CtorDecl::new("Mk", vec![(Usage::Many, Term::u64_ty())])],
            ResourceMode::UNRESTRICTED,
        ))
        .unwrap();
        env.register_indexed_inductive(
            InductiveSpec::new(
                "PWrap",
                vec![],
                vec![CtorDecl::new("PMk", vec![])],
                ResourceMode::UNRESTRICTED,
            )
            .with_prop(true),
        )
        .unwrap();

        // Polymorphic app `((\0 A : Type 0. \w x : A. x) U64 42)` + Prop-snd Sigma + Match!
        let poly_lam = Term::lam(
            Usage::Zero,
            Term::type_u(0),
            Term::lam(Usage::Many, Term::Var(0), Term::Var(0)),
        );
        let app_zero = Term::app(poly_lam, Term::u64_ty());
        let app_val = Term::app(app_zero, Term::u64_val(42));
        let prop_sig = Term::sigma(
            Usage::Many,
            Term::u64_ty(),
            Term::eq(Term::u64_ty(), Term::Var(0), Term::Var(0)),
        );
        let pair_t = Term::pair(
            Usage::Many,
            app_val,
            Term::refl(Term::u64_ty(), Term::u64_val(42)),
            prop_sig,
        );
        let match_prop = Term::Match {
            scrutinee: Box::new(Term::Ctor {
                data_name: "PWrap".into(),
                ctor_idx: 0,
                type_args: vec![],
                fields: vec![],
            }),
            motive_arity: 0,
            ret_ty: Box::new(Term::u64_ty()),
            arms: vec![MatchArm {
                ctor_idx: 0,
                field_count: 0,
                body: Term::Var(1),
            }],
        };
        let root = Term::let_pair(pair_t, match_prop);
        let sorts = check_with_sorts(&env, &root, &Term::u64_ty()).expect("check_with_sorts");

        let root_info = sorts.get(&root).expect("root recorded");
        assert_eq!(root_info.sort, Sort::TYPE0);
        assert!(!root_info.erased_value);
        assert_ne!(root_info.flags & NODE_FLAG_LP_SND_PROP, 0);
        assert_eq!(root_info.flags & NODE_FLAG_LP_FST_ZERO, 0);

        if let Term::LetPair { pair, body } = &root {
            assert_eq!(sorts.match_data_name(body), Some("PWrap"));
            let m_info = sorts.get(body).expect("match recorded");
            assert_ne!(m_info.flags & NODE_FLAG_MATCH_PROP, 0);
            if let Term::Pair { fst, snd, .. } = pair.as_ref() {
                assert!(sorts.get(snd).expect("refl recorded").erased_value);
                assert_eq!(sorts.get(snd).unwrap().sort, Sort::Prop);
                let f_info = sorts.get(fst).expect("app_val recorded");
                assert_eq!(f_info.flags & NODE_FLAG_ARG_ZERO, 0);
                if let Term::App { fun, .. } = fst.as_ref() {
                    let z_info = sorts.get(fun).expect("app_zero recorded");
                    assert_ne!(z_info.flags & NODE_FLAG_ARG_ZERO, 0);
                }
            }
        }
    }

    #[test]
    fn audit_r1v_s1_erased_capture_live_sort_table_and_absurd_match() {
        let mut env = Env::new();
        // Opaque linear token + consumer + Empty + LinEmpty
        env.insert_opaque(
            GlobalKey::Slot("LinTok".into()),
            Term::Sort(Sort::Val(0, ResourceMode::LINEAR)),
        );
        let lin_tok = Term::Global(GlobalKey::Slot("LinTok".into()));
        env.insert_opaque(
            GlobalKey::Slot("drop_tok".into()),
            Term::pi(Usage::One, lin_tok.clone(), Term::u64_ty()),
        );
        let drop_tok = Term::Global(GlobalKey::Slot("drop_tok".into()));
        env.register_inductive_with_mode("Empty", vec![], vec![], ResourceMode::UNRESTRICTED)
            .unwrap();
        env.register_inductive_with_mode("LinEmpty", vec![], vec![], ResourceMode::LINEAR)
            .unwrap();
        let empty_ty = Term::DataTy {
            name: "Empty".into(),
            args: vec![],
        };
        let lin_empty_ty = Term::DataTy {
            name: "LinEmpty".into(),
            args: vec![],
        };

        // 1. R1V-S1-01: forbid Usage::One linear capture inside Type-valued Pair, Sort-codomain Lam, and Borrow.obs!
        let consume_and_type = Term::let_in(
            Usage::Many,
            Term::u64_ty(),
            Term::app(drop_tok.clone(), Term::Var(0)),
            Term::u64_ty(),
        );
        let bad_pair_sig = Term::sigma(Usage::One, Term::type_u(0), Term::u64_ty());
        let bad_pair = Term::lam(
            Usage::One,
            lin_tok.clone(),
            Term::pair(
                Usage::One,
                consume_and_type.clone(),
                Term::u64_val(42),
                bad_pair_sig.clone(),
            ),
        );
        assert!(
            check(
                &env,
                &bad_pair,
                &Term::pi(Usage::One, lin_tok.clone(), bad_pair_sig)
            )
            .is_err(),
            "R1V-S1-01: Type-valued Pair.fst MUST NOT consume linear token"
        );

        let bad_sort_lam = Term::lam(
            Usage::One,
            lin_tok.clone(),
            Term::lam(
                Usage::Many,
                Term::u64_ty(),
                Term::let_in(
                    Usage::Many,
                    Term::u64_ty(),
                    Term::app(drop_tok.clone(), Term::Var(1)),
                    Term::u64_ty(),
                ),
            ),
        );
        assert!(
            infer_closed(&env, &bad_sort_lam).is_err(),
            "R1V-S1-01: Sort-codomain closure MUST NOT capture/consume linear token"
        );

        let bad_borrow = Term::lam(
            Usage::One,
            lin_tok.clone(),
            Term::Borrow {
                target: Box::new(Term::u64_val(1)),
                obs: Box::new(Term::let_in(
                    Usage::Many,
                    Term::u64_ty(),
                    Term::app(drop_tok.clone(), Term::Var(1)),
                    Term::u64_ty(),
                )),
                cont: Box::new(Term::u64_val(0)),
            },
        );
        assert!(
            check(
                &env,
                &bad_borrow,
                &Term::pi(Usage::One, lin_tok.clone(), Term::u64_ty())
            )
            .is_err(),
            "R1V-S1-01: Type-valued Borrow.obs MUST NOT consume linear token"
        );

        // Positive control: pure unrestricted Type-valued function still passes!
        let ok_type_fn = Term::lam(
            Usage::Many,
            Term::BoolTy,
            Term::If {
                cond: Box::new(Term::Var(0)),
                then_br: Box::new(Term::u64_ty()),
                else_br: Box::new(Term::BoolTy),
            },
        );
        let ok_type_fn_ty = Term::pi(Usage::Many, Term::BoolTy, Term::type_u(0));
        check(&env, &ok_type_fn, &ok_type_fn_ty).expect("pure Type-valued fn must pass");

        // 2. R1V-S1-02: `check_with_sorts` MUST record ONLY live AST node addresses (zero dangling temporaries!)
        let pair_ty = Term::sigma(Usage::Many, Term::u64_ty(), Term::u64_ty());
        let live_term = Term::let_pair(
            Term::pair(Usage::Many, Term::u64_val(1), Term::u64_val(2), pair_ty),
            Term::prim(
                PrimOp::IntAddWrap(IntKind::U64),
                vec![Term::Var(1), Term::Var(0)],
            ),
        );
        let expected = Term::u64_ty();
        let sorts = check_with_sorts(&env, &live_term, &expected).expect("check_with_sorts");
        let mut live_ptrs = std::collections::BTreeSet::new();
        let mut stack = vec![&live_term, &expected];
        while let Some(t) = stack.pop() {
            if live_ptrs.insert(std::ptr::from_ref(t) as usize) {
                let _ = t.try_visit_children(&mut |_, c| {
                    stack.push(c);
                    Ok::<(), ()>(())
                });
            }
        }
        for &k in sorts.nodes.keys() {
            assert!(
                live_ptrs.contains(&k),
                "R1V-S1-02: KernelSortTable leaked dangling temporary address {k:#x}"
            );
        }
        for &k in sorts.match_data.keys() {
            assert!(
                live_ptrs.contains(&k),
                "R1V-S1-02: KernelSortTable.match_data leaked dangling address {k:#x}"
            );
        }

        // 3. R1V-S1-04: 0-arm unreachable Match polymorphic absurd usage
        let absurd_lin_scrut = Term::lam(
            Usage::One,
            lin_empty_ty.clone(),
            Term::Match {
                scrutinee: Box::new(Term::Var(0)),
                motive_arity: 0,
                ret_ty: Box::new(Term::u64_ty()),
                arms: vec![],
            },
        );
        check(
            &env,
            &absurd_lin_scrut,
            &Term::pi(Usage::One, lin_empty_ty, Term::u64_ty()),
        )
        .expect("R1V-S1-04: linear empty scrutinee 0-arm match must pass");

        // Linear token consumed BEFORE 0-arm match
        let pre_consume_absurd = Term::lam(
            Usage::One,
            lin_tok.clone(),
            Term::lam(
                Usage::Many,
                empty_ty.clone(),
                Term::let_in(
                    Usage::Many,
                    Term::u64_ty(),
                    Term::app(drop_tok.clone(), Term::Var(1)),
                    Term::Match {
                        scrutinee: Box::new(Term::Var(1)),
                        motive_arity: 0,
                        ret_ty: Box::new(Term::u64_ty()),
                        arms: vec![],
                    },
                ),
            ),
        );
        infer_closed(&env, &pre_consume_absurd)
            .expect("R1V-S1-04: linear token consumed before 0-arm match must pass");

        // Non-tail absurd branch joined with live branch followed by consuming tok AFTER `if`!
        let non_tail_absurd = Term::lam(
            Usage::One,
            lin_tok.clone(),
            Term::lam(
                Usage::Many,
                Term::BoolTy,
                Term::lam(
                    Usage::Many,
                    empty_ty.clone(),
                    Term::let_in(
                        Usage::Many,
                        Term::u64_ty(),
                        Term::If {
                            cond: Box::new(Term::Var(1)),
                            then_br: Box::new(Term::u64_val(0)),
                            else_br: Box::new(Term::Match {
                                scrutinee: Box::new(Term::Var(0)),
                                motive_arity: 0,
                                ret_ty: Box::new(Term::u64_ty()),
                                arms: vec![],
                            }),
                        },
                        Term::app(drop_tok.clone(), Term::Var(3)),
                    ),
                ),
            ),
        );
        infer_closed(&env, &non_tail_absurd)
            .expect("R1V-S1-04: non-tail absurd branch joined before linear consumer must pass");

        // Negative control 1: suspended Lam containing 0-arm match MUST NOT discharge outer linear token!
        let bad_suspended_absurd = Term::lam(
            Usage::One,
            lin_tok.clone(),
            Term::let_in(
                Usage::Many,
                Term::pi(Usage::Many, empty_ty.clone(), Term::u64_ty()),
                Term::lam(
                    Usage::Many,
                    empty_ty.clone(),
                    Term::Match {
                        scrutinee: Box::new(Term::Var(0)),
                        motive_arity: 0,
                        ret_ty: Box::new(Term::u64_ty()),
                        arms: vec![],
                    },
                ),
                Term::u64_val(42),
            ),
        );
        assert!(
            infer_closed(&env, &bad_suspended_absurd).is_err(),
            "R1V-S1-04 negative control: uncalled Lam with 0-arm match must NOT discharge linear token"
        );

        // Negative control 2: duplicating linear token BEFORE 0-arm match MUST STILL FAIL!
        let bad_dup_before_absurd = Term::lam(
            Usage::One,
            lin_tok,
            Term::lam(
                Usage::Many,
                empty_ty,
                Term::let_in(
                    Usage::Many,
                    Term::u64_ty(),
                    Term::app(drop_tok.clone(), Term::Var(1)),
                    Term::let_in(
                        Usage::Many,
                        Term::u64_ty(),
                        Term::app(drop_tok, Term::Var(2)),
                        Term::Match {
                            scrutinee: Box::new(Term::Var(2)),
                            motive_arity: 0,
                            ret_ty: Box::new(Term::u64_ty()),
                            arms: vec![],
                        },
                    ),
                ),
            ),
        );
        assert!(
            infer_closed(&env, &bad_dup_before_absurd).is_err(),
            "R1V-S1-04 negative control: duplicating linear token before 0-arm match must fail"
        );
    }

    #[test]
    fn audit_r1h_1_prop_match_capture_frozen_large_elim_and_merge_inds() {
        let mut env = Env::new();
        env.insert_opaque(
            GlobalKey::Slot("LinTok".into()),
            Term::Sort(Sort::Val(0, ResourceMode::LINEAR)),
        );
        let lin_tok = Term::Global(GlobalKey::Slot("LinTok".into()));
        env.insert_opaque(
            GlobalKey::Slot("drop_tok".into()),
            Term::pi(Usage::One, lin_tok.clone(), Term::UnitTy),
        );
        let drop_tok = Term::Global(GlobalKey::Slot("drop_tok".into()));
        env.register_inductive_group(vec![InductiveSpec {
            name: "EqUnit".into(),
            params: vec![],
            indices: vec![],
            ctors: vec![CtorDecl::new("Refl", vec![])],
            mode: ResourceMode::UNRESTRICTED,
            is_prop: true,
        }])
        .unwrap();
        let eq_refl = Term::Ctor {
            data_name: "EqUnit".into(),
            ctor_idx: 0,
            type_args: vec![],
            fields: vec![],
        };

        // 1. R1H-HB-09: `Match` on `Prop` scrutinee capturing/duplicating linear token MUST FAIL!
        let bad_prop_match = Term::lam(
            Usage::One,
            lin_tok.clone(),
            Term::let_in(
                Usage::Many,
                Term::UnitTy,
                Term::Match {
                    scrutinee: Box::new(Term::let_in(
                        Usage::Many,
                        Term::UnitTy,
                        Term::app(drop_tok.clone(), Term::Var(0)),
                        Term::let_in(
                            Usage::Many,
                            Term::UnitTy,
                            Term::app(drop_tok.clone(), Term::Var(1)),
                            eq_refl.clone(),
                        ),
                    )),
                    motive_arity: 0,
                    ret_ty: Box::new(Term::UnitTy),
                    arms: vec![MatchArm {
                        ctor_idx: 0,
                        field_count: 0,
                        body: Term::UnitVal,
                    }],
                },
                Term::app(drop_tok, Term::Var(1)),
            ),
        );
        assert!(
            infer_closed(&env, &bad_prop_match).is_err(),
            "R1H-HB-09: Match on Prop scrutinee duplicating linear handle MUST fail"
        );

        // 2. R1H-HC-01: `allows_large_elim` is frozen at registration time (immune to later decl mutation)!
        env.insert_opaque(GlobalKey::Slot("SProp".into()), Term::prop());
        env.register_inductive_group(vec![InductiveSpec {
            name: "BoxSProp".into(),
            params: vec![],
            indices: vec![],
            ctors: vec![CtorDecl::new(
                "Mk",
                vec![(Usage::Zero, Term::Global(GlobalKey::Slot("SProp".into())))],
            )],
            mode: ResourceMode::UNRESTRICTED,
            is_prop: true,
        }])
        .unwrap();
        assert!(env.get_inductive("BoxSProp").unwrap().allows_large_elim);
        // Removing `SProp` from a derived env MUST NOT flip `allows_large_elim`!
        let mut derived = env.clone();
        derived.remove(&GlobalKey::Slot("SProp".into()));
        assert!(derived.get_inductive("BoxSProp").unwrap().allows_large_elim);

        // 3. R1H-HB-04: `merge_inductives_from` preserves existing inductives even when `other` is empty!
        let empty = Env::new();
        derived.merge_inductives_from(&empty).unwrap();
        assert!(derived.get_inductive("BoxSProp").is_some());
        assert!(derived.get_inductive("EqUnit").is_some());
    }

    #[test]
    fn audit_r2v_1_erased_capture_absurd_join_and_merge_inductives() {
        let data_ty = |name: &str, args: Vec<Term>| Term::DataTy {
            name: name.into(),
            args,
        };
        let ctor_val =
            |data_name: &str, ctor_idx: usize, type_args: Vec<Term>, fields: Vec<Term>| {
                Term::Ctor {
                    data_name: data_name.into(),
                    ctor_idx,
                    type_args,
                    fields,
                }
            };
        let match_data =
            |scrutinee: Term, motive_arity: usize, ret_ty: Term, arms: Vec<MatchArm>| Term::Match {
                scrutinee: Box::new(scrutinee),
                motive_arity,
                ret_ty: Box::new(ret_ty),
                arms,
            };

        // 1. `R2V-S1-01`: Erased `Match` arm / `Let` returning `Sort(Prop)` / `Type 0` MUST NOT
        //    silently consume a `Usage::One` linear resource (preventing runtime drop in `ErasedIr`).
        {
            let mut env = Env::new();
            env.register_inductive(
                "MyBool",
                vec![],
                vec![
                    CtorDecl::new("MyTrue", vec![]),
                    CtorDecl::new("MyFalse", vec![]),
                ],
            )
            .unwrap();
            env.register_inductive_group(vec![InductiveSpec {
                name: "TrueProp".into(),
                params: vec![],
                indices: vec![],
                ctors: vec![CtorDecl::new("TrueVal", vec![])],
                mode: ResourceMode::UNRESTRICTED,
                is_prop: true,
            }])
            .unwrap();
            env.register_inductive_with_mode(
                "LinTok",
                vec![],
                vec![CtorDecl::new("MkLin", vec![])],
                ResourceMode::LINEAR,
            )
            .unwrap();
            let my_bool = data_ty("MyBool", vec![]);
            let lin_tok = data_ty("LinTok", vec![]);
            let true_prop = data_ty("TrueProp", vec![]);
            env.insert_opaque(
                GlobalKey::slot("discharge"),
                Term::pi(Usage::One, lin_tok.clone(), Term::UnitTy),
            );
            env.insert_opaque(
                GlobalKey::slot("mk_lin"),
                Term::pi(Usage::Many, Term::UnitTy, lin_tok.clone()),
            );
            let t_body = Term::lam(
                Usage::Many,
                my_bool.clone(),
                match_data(
                    Term::Var(0),
                    0,
                    Term::type_u(0),
                    vec![
                        MatchArm {
                            ctor_idx: 0,
                            field_count: 0,
                            body: Term::prop(),
                        },
                        MatchArm {
                            ctor_idx: 1,
                            field_count: 0,
                            body: Term::UnitTy,
                        },
                    ],
                ),
            );
            let t_ty = Term::pi(Usage::Many, my_bool.clone(), Term::type_u(0));
            check(&env, &t_body, &t_ty).unwrap();
            env.insert_transparent(GlobalKey::slot("T"), t_ty, t_body);

            // `f : (1 x : LinTok) -> (ω b : MyBool) -> T(b)`:
            // arm `MyTrue` runs `let _ = discharge x in TrueProp` (type `Sort(Prop)`, erased!).
            let evil_f = Term::lam(
                Usage::One,
                lin_tok.clone(),
                Term::lam(
                    Usage::Many,
                    my_bool.clone(),
                    match_data(
                        Term::Var(0),
                        1,
                        Term::app(Term::Global(GlobalKey::slot("T")), Term::Var(0)),
                        vec![
                            MatchArm {
                                ctor_idx: 0,
                                field_count: 0,
                                body: Term::let_in(
                                    Usage::Many,
                                    Term::UnitTy,
                                    Term::app(
                                        Term::Global(GlobalKey::slot("discharge")),
                                        Term::Var(1),
                                    ),
                                    true_prop,
                                ),
                            },
                            MatchArm {
                                ctor_idx: 1,
                                field_count: 0,
                                body: Term::app(
                                    Term::Global(GlobalKey::slot("discharge")),
                                    Term::Var(1),
                                ),
                            },
                        ],
                    ),
                ),
            );
            let err = infer_closed(&env, &evil_f).unwrap_err();
            assert!(
                matches!(err, KernelError::MultiplicityViolation { .. }),
                "R2V-S1-01: erased Match arm returning Sort(Prop) must NOT consume LinTok: {err:?}"
            );

            // Top-level `Let` returning `Type 0` must also reject consuming `LinTok`!
            let evil_top = Term::let_in(
                Usage::One,
                lin_tok,
                Term::app(Term::Global(GlobalKey::slot("mk_lin")), Term::UnitVal),
                Term::let_in(
                    Usage::Many,
                    Term::UnitTy,
                    Term::app(Term::Global(GlobalKey::slot("discharge")), Term::Var(0)),
                    Term::UnitTy,
                ),
            );
            let err_top = check(&env, &evil_top, &Term::type_u(0)).unwrap_err();
            assert!(
                matches!(err_top, KernelError::MultiplicityViolation { .. }),
                "R2V-S1-01: top-level Let returning Type 0 must NOT consume LinTok: {err_top:?}"
            );
        }

        // 2. `R2V-S1-02`: `join_branch_usages` MUST NOT drop `&T` borrow capture, hidden linear
        //    capture, or `Usage::Zero` runtime usage from an absurd branch!
        {
            let mut env = Env::new();
            env.register_inductive(
                "MyBool",
                vec![],
                vec![
                    CtorDecl::new("MyTrue", vec![]),
                    CtorDecl::new("MyFalse", vec![]),
                ],
            )
            .unwrap();
            let my_bool = data_ty("MyBool", vec![]);
            let my_true = ctor_val("MyBool", 0, vec![], vec![]);
            let my_false = ctor_val("MyBool", 1, vec![], vec![]);
            env.register_inductive_group(vec![InductiveSpec {
                name: "IsTrue".into(),
                params: vec![],
                indices: vec![(Usage::Zero, my_bool.clone())],
                ctors: vec![CtorDecl::indexed("IsTrueMk", vec![], vec![my_true.clone()])],
                mode: ResourceMode::UNRESTRICTED,
                is_prop: true,
            }])
            .unwrap();
            env.register_inductive_group(vec![InductiveSpec {
                name: "MaybeFalse".into(),
                params: vec![],
                indices: vec![(Usage::Zero, my_bool.clone())],
                ctors: vec![
                    CtorDecl::indexed("MkT", vec![], vec![my_true]),
                    CtorDecl::indexed(
                        "MkF",
                        vec![(Usage::Zero, data_ty("IsTrue", vec![my_false.clone()]))],
                        vec![my_false],
                    ),
                ],
                mode: ResourceMode::UNRESTRICTED,
                is_prop: false,
            }])
            .unwrap();
            env.register_inductive_with_mode(
                "UniqBuf",
                vec![],
                vec![CtorDecl::new("MkBuf", vec![])],
                ResourceMode::UNIQUE,
            )
            .unwrap();
            let uniq_buf = data_ty("UniqBuf", vec![]);
            env.insert_opaque(
                GlobalKey::slot("read_buf"),
                Term::pi(
                    Usage::Many,
                    Term::borrow_ty(uniq_buf.clone()),
                    Term::u64_ty(),
                ),
            );
            env.insert_opaque(
                GlobalKey::slot("use_uniq"),
                Term::pi(Usage::One, uniq_buf.clone(), Term::UnitTy),
            );

            // (a) `&UniqBuf` borrow escape out of `Borrow.obs` via `LazyVal`!
            let borrow_escape = Term::lam(
                Usage::One,
                uniq_buf.clone(),
                Term::lam(
                    Usage::Many,
                    my_bool.clone(),
                    Term::lam(
                        Usage::Many,
                        data_ty("MaybeFalse", vec![Term::Var(0)]),
                        Term::borrow(
                            Term::Var(2),
                            Term::lazy_val(match_data(
                                Term::Var(1),
                                0,
                                Term::UnitTy,
                                vec![
                                    MatchArm {
                                        ctor_idx: 0,
                                        field_count: 0,
                                        body: Term::UnitVal,
                                    },
                                    MatchArm {
                                        ctor_idx: 1,
                                        field_count: 1,
                                        body: Term::let_in(
                                            Usage::Many,
                                            Term::u64_ty(),
                                            Term::app(
                                                Term::Global(GlobalKey::slot("read_buf")),
                                                Term::Var(1),
                                            ),
                                            match_data(Term::Var(1), 0, Term::UnitTy, vec![]),
                                        ),
                                    },
                                ],
                            )),
                            Term::pair(
                                Usage::One,
                                Term::Var(1),
                                Term::Var(0),
                                Term::sigma(
                                    Usage::One,
                                    uniq_buf.clone(),
                                    Term::lazy_ty(Term::UnitTy),
                                ),
                            ),
                        ),
                    ),
                ),
            );
            let err_bor = infer_closed(&env, &borrow_escape).unwrap_err();
            assert!(
                matches!(err_bor, KernelError::SecondClassBorrowEscaped(..)),
                "R2V-S1-02a: LazyVal capturing &UniqBuf in absurd arm must be rejected: {err_bor:?}"
            );

            // (b) Hidden `Unique` capture inside absurd arm of `Lam` (trying to stay `UNRESTRICTED`)!
            let hidden_uniq = Term::lam(
                Usage::One,
                uniq_buf.clone(),
                Term::lam(
                    Usage::Many,
                    my_bool.clone(),
                    Term::lam(
                        Usage::Many,
                        data_ty("MaybeFalse", vec![Term::Var(0)]),
                        Term::let_in(
                            Usage::Many,
                            Term::pi(Usage::Many, Term::UnitTy, Term::UnitTy),
                            Term::lam(
                                Usage::Many,
                                Term::UnitTy,
                                match_data(
                                    Term::Var(1),
                                    0,
                                    Term::UnitTy,
                                    vec![
                                        MatchArm {
                                            ctor_idx: 0,
                                            field_count: 0,
                                            body: Term::UnitVal,
                                        },
                                        MatchArm {
                                            ctor_idx: 1,
                                            field_count: 1,
                                            body: Term::let_in(
                                                Usage::Many,
                                                Term::UnitTy,
                                                Term::app(
                                                    Term::Global(GlobalKey::slot("use_uniq")),
                                                    Term::Var(4),
                                                ),
                                                match_data(Term::Var(1), 0, Term::UnitTy, vec![]),
                                            ),
                                        },
                                    ],
                                ),
                            ),
                            Term::app(Term::Global(GlobalKey::slot("use_uniq")), Term::Var(3)),
                        ),
                    ),
                ),
            );
            let err_uniq = infer_closed(&env, &hidden_uniq).unwrap_err();
            assert!(
                matches!(err_uniq, KernelError::BranchMultiplicityMismatch { .. }),
                "R2V-S1-02b: absurd arm consuming linear/unique unused in live sibling must fail: {err_uniq:?}"
            );

            // (c) Runtime use of `Usage::Zero` local inside absurd arm!
            let zero_use = Term::lam(
                Usage::Zero,
                Term::BoolTy,
                Term::lam(
                    Usage::Many,
                    my_bool,
                    Term::lam(
                        Usage::Many,
                        data_ty("MaybeFalse", vec![Term::Var(0)]),
                        match_data(
                            Term::Var(0),
                            0,
                            Term::UnitTy,
                            vec![
                                MatchArm {
                                    ctor_idx: 0,
                                    field_count: 0,
                                    body: Term::UnitVal,
                                },
                                MatchArm {
                                    ctor_idx: 1,
                                    field_count: 1,
                                    body: Term::let_in(
                                        Usage::Many,
                                        Term::BoolTy,
                                        Term::prim(PrimOp::BoolNot, vec![Term::Var(3)]),
                                        match_data(Term::Var(1), 0, Term::UnitTy, vec![]),
                                    ),
                                },
                            ],
                        ),
                    ),
                ),
            );
            let err_zero = infer_closed(&env, &zero_use).unwrap_err();
            assert!(
                matches!(err_zero, KernelError::MultiplicityViolation { .. }),
                "R2V-S1-02c: runtime use of Usage::Zero local in absurd arm must fail: {err_zero:?}"
            );
        }

        // 3. `R2V-S1-03`: `Env::merge_inductives_from` MUST reject conflicting inductive overwrites
        //    AND incompatible declaration environments (frozen `allows_large_elim` cross-env smuggling)!
        {
            let mut env1 = Env::new();
            env1.register_inductive(
                "Inner",
                vec![],
                vec![CtorDecl::new("MkI", vec![(Usage::Many, Term::u64_ty())])],
            )
            .unwrap();
            let mut env2 = Env::new();
            env2.register_inductive_with_mode(
                "Inner",
                vec![],
                vec![CtorDecl::new("MkI", vec![(Usage::Many, Term::u64_ty())])],
                ResourceMode::UNIQUE,
            )
            .unwrap();
            assert!(
                env1.merge_inductives_from(&env2).is_err(),
                "R2V-S1-03a: conflicting inductive overwrite MUST be rejected"
            );

            let mut e_bool = Env::new();
            e_bool.insert_transparent(GlobalKey::slot("S"), Term::type_u(0), Term::BoolTy);
            let mut e_prop = Env::new();
            e_prop.insert_opaque(GlobalKey::slot("S"), Term::prop());
            e_prop
                .register_inductive_group(vec![InductiveSpec {
                    name: "BoxS".into(),
                    params: vec![],
                    indices: vec![],
                    ctors: vec![CtorDecl::new(
                        "Mk",
                        vec![(Usage::Zero, Term::Global(GlobalKey::slot("S")))],
                    )],
                    mode: ResourceMode::UNRESTRICTED,
                    is_prop: true,
                }])
                .unwrap();
            assert!(
                e_bool.merge_inductives_from(&e_prop).is_err(),
                "R2V-S1-03b: incompatible decl env MUST NOT import frozen allows_large_elim inductive"
            );
        }
    }

    #[test]
    fn audit_r3v_s1_01_borrowed_match_dependent_fields_and_ret_indices_preserve_ctx_wf() {
        let data_ty = |name: &str, args: Vec<Term>| Term::DataTy {
            name: name.into(),
            args,
        };
        let match_dep =
            |scrut: Term, motive_arity: usize, ret_ty: Term, arms: Vec<MatchArm>| Term::Match {
                scrutinee: scrut.into(),
                motive_arity,
                ret_ty: ret_ty.into(),
                arms,
            };
        let mut env = Env::new();
        // Linear `Tok` with 0-field `MkTok`.
        env.register_inductive_with_mode(
            "Tok",
            vec![],
            vec![CtorDecl::new("MkTok", vec![])],
            ResourceMode::LINEAR,
        )
        .unwrap();
        let tok_ty = data_ty("Tok", vec![]);
        let mk_tok = Term::Ctor {
            data_name: "Tok".into(),
            ctor_idx: 0,
            type_args: vec![],
            fields: vec![],
        };

        // 1. `DepTok`: linear indexed inductive whose `Usage::Zero` proof field depends on linear `Tok` field.
        env.register_inductive_group(vec![InductiveSpec {
            name: "DepTok".into(),
            params: vec![],
            indices: vec![(Usage::Zero, tok_ty.clone())],
            ctors: vec![CtorDecl::indexed(
                "MkDep",
                vec![
                    (Usage::One, tok_ty.clone()),
                    (
                        Usage::Zero,
                        Term::eq(tok_ty.clone(), Term::Var(0), mk_tok.clone()),
                    ),
                ],
                vec![Term::Var(1)],
            )],
            mode: ResourceMode::LINEAR,
            is_prop: false,
        }])
        .unwrap();

        let proof_ty = Term::pi(
            Usage::Zero,
            tok_ty.clone(),
            Term::pi(
                Usage::Zero,
                data_ty("DepTok", vec![Term::Var(0)]),
                Term::eq(tok_ty.clone(), Term::Var(1), mk_tok.clone()),
            ),
        );
        let proof_term = Term::lam(
            Usage::Zero,
            tok_ty.clone(),
            Term::lam(
                Usage::Zero,
                data_ty("DepTok", vec![Term::Var(0)]),
                Term::borrow(
                    Term::Var(0),
                    match_dep(
                        Term::Var(0),
                        2,
                        Term::eq(tok_ty.clone(), Term::Var(1), mk_tok.clone()),
                        vec![MatchArm {
                            ctor_idx: 0,
                            field_count: 2,
                            body: Term::Var(0),
                        }],
                    ),
                    Term::Var(0),
                ),
            ),
        );
        let runtime_term = Term::let_in(Usage::Zero, proof_ty, proof_term, Term::u64_val(42));
        let r_plain = check(&env, &runtime_term, &Term::u64_ty());
        let r_sorts = check_with_sorts(&env, &runtime_term, &Term::u64_ty());
        assert!(
            matches!(r_plain, Err(KernelError::TypeMismatch { .. })),
            "R3V-S1-01a: plain check() MUST reject borrowed Match with Usage::Zero field depending on borrowed linear field: {r_plain:?}"
        );
        assert!(
            matches!(r_sorts, Err(KernelError::TypeMismatch { .. })),
            "R3V-S1-01a: check_with_sorts() MUST agree with check(): {r_sorts:?}"
        );

        // 2. `IdxOnlyTok`: linear indexed inductive with NO `Usage::Zero` field, only `ret_indices = [Var(0)]`
        //    pointing at the borrowed linear `Tok` field!
        env.register_inductive_group(vec![InductiveSpec {
            name: "IdxOnlyTok".into(),
            params: vec![],
            indices: vec![(Usage::Zero, tok_ty.clone())],
            ctors: vec![CtorDecl::indexed(
                "MkIdx",
                vec![(Usage::One, tok_ty.clone())],
                vec![Term::Var(0)],
            )],
            mode: ResourceMode::LINEAR,
            is_prop: false,
        }])
        .unwrap();
        let idx_proof_ty = Term::pi(
            Usage::Zero,
            tok_ty.clone(),
            Term::pi(
                Usage::Zero,
                data_ty("IdxOnlyTok", vec![Term::Var(0)]),
                Term::eq(tok_ty.clone(), Term::Var(1), Term::Var(1)),
            ),
        );
        let idx_proof_term = Term::lam(
            Usage::Zero,
            tok_ty.clone(),
            Term::lam(
                Usage::Zero,
                data_ty("IdxOnlyTok", vec![Term::Var(0)]),
                Term::borrow(
                    Term::Var(0),
                    match_dep(
                        Term::Var(0),
                        2,
                        Term::eq(tok_ty.clone(), Term::Var(1), Term::Var(1)),
                        vec![MatchArm {
                            ctor_idx: 0,
                            field_count: 1,
                            body: Term::refl(tok_ty.clone(), Term::Var(0)),
                        }],
                    ),
                    Term::Var(0),
                ),
            ),
        );
        let idx_runtime = Term::let_in(Usage::Zero, idx_proof_ty, idx_proof_term, Term::u64_val(7));
        let r2_plain = check(&env, &idx_runtime, &Term::u64_ty());
        let r2_sorts = check_with_sorts(&env, &idx_runtime, &Term::u64_ty());
        assert!(
            matches!(r2_plain, Err(KernelError::TypeMismatch { .. })),
            "R3V-S1-01b: plain check() MUST reject borrowed dependent Match when ret_indices references borrowed linear field: {r2_plain:?}"
        );
        assert!(
            matches!(r2_sorts, Err(KernelError::TypeMismatch { .. })),
            "R3V-S1-01b: check_with_sorts() MUST agree with check(): {r2_sorts:?}"
        );

        // 3. Negative control: borrowed dependent Match over a linear inductive whose dependent
        //    `Usage::Zero` field and `ret_indices` depend ONLY on a copyable `U64` field MUST pass BOTH!
        env.register_inductive_group(vec![InductiveSpec {
            name: "DepU64Lin".into(),
            params: vec![],
            indices: vec![(Usage::Zero, Term::u64_ty())],
            ctors: vec![CtorDecl::indexed(
                "MkCopyIdx",
                vec![
                    (Usage::Many, Term::u64_ty()),
                    (Usage::One, tok_ty.clone()),
                    (
                        Usage::Zero,
                        Term::eq(Term::u64_ty(), Term::Var(1), Term::u64_val(0)),
                    ),
                ],
                vec![Term::Var(2)],
            )],
            mode: ResourceMode::LINEAR,
            is_prop: false,
        }])
        .unwrap();
        let ok_proof_ty = Term::pi(
            Usage::Zero,
            Term::u64_ty(),
            Term::pi(
                Usage::Zero,
                data_ty("DepU64Lin", vec![Term::Var(0)]),
                Term::eq(Term::u64_ty(), Term::Var(1), Term::u64_val(0)),
            ),
        );
        let ok_proof_term = Term::lam(
            Usage::Zero,
            Term::u64_ty(),
            Term::lam(
                Usage::Zero,
                data_ty("DepU64Lin", vec![Term::Var(0)]),
                Term::borrow(
                    Term::Var(0),
                    match_dep(
                        Term::Var(0),
                        2,
                        Term::eq(Term::u64_ty(), Term::Var(1), Term::u64_val(0)),
                        vec![MatchArm {
                            ctor_idx: 0,
                            field_count: 3,
                            body: Term::Var(0),
                        }],
                    ),
                    Term::Var(0),
                ),
            ),
        );
        let ok_runtime = Term::let_in(Usage::Zero, ok_proof_ty, ok_proof_term, Term::u64_val(1));
        assert!(
            check(&env, &ok_runtime, &Term::u64_ty()).is_ok(),
            "R3V-S1-01c: copyable-field dependent borrowed Match MUST pass check()"
        );
        assert!(
            check_with_sorts(&env, &ok_runtime, &Term::u64_ty()).is_ok(),
            "R3V-S1-01c: copyable-field dependent borrowed Match MUST pass check_with_sorts()"
        );
    }
}
