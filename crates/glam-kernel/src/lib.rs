//! `glam-kernel` — Tiny, zero-unsafe Quantitative Type Theory (`0`/`1`/`ω`) checker.
//!
//! Designed as a small, auditable Trusted Computing Base (`<= 2,500` LOC) with:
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
    CtorDecl, Decl, Env, InductiveDecl, KernelError, check, def_eq_with_locals, infer_closed,
    infer_with_locals, is_flat_type, whnf,
};
pub use prim::{IntKind, PrimOp};
pub use term::{MatchArm, Term};
pub use usage::Usage;

#[cfg(test)]
mod tests {
    use super::*;

    fn assembly_env() -> Env {
        let mut env = Env::new();
        env.insert_opaque("Cursor", Term::Type(0));
        env.insert_opaque(
            "Obligation",
            Term::arrow(Usage::Zero, Term::Prop, Term::Type(0)),
        );
        env.insert_opaque(
            "LabelDef",
            Term::arrow(Usage::Zero, Term::Prop, Term::Type(0)),
        );
        env.insert_opaque(
            "split",
            Term::arrow(
                Usage::One,
                Term::Global("Cursor".into()),
                Term::sigma(
                    Usage::One,
                    Term::Global("Cursor".into()),
                    Term::Global("Cursor".into()),
                ),
            ),
        );
        env.insert_opaque(
            "write_u64",
            Term::arrow(
                Usage::One,
                Term::Global("Cursor".into()),
                Term::arrow(Usage::Many, Term::u64_ty(), Term::Global("Cursor".into())),
            ),
        );
        env.insert_opaque(
            "concat",
            Term::arrow(
                Usage::One,
                Term::Global("Cursor".into()),
                Term::arrow(
                    Usage::One,
                    Term::Global("Cursor".into()),
                    Term::Global("Cursor".into()),
                ),
            ),
        );
        env.insert_opaque(
            "drop_cursor",
            Term::arrow(Usage::One, Term::Global("Cursor".into()), Term::UnitTy),
        );
        env.insert_opaque(
            "discharge",
            Term::pi(
                Usage::Zero,
                Term::Prop,
                Term::pi(
                    Usage::One,
                    Term::app(Term::Global("Obligation".into()), Term::Var(0)),
                    Term::pi(Usage::Zero, Term::Var(1), Term::UnitTy),
                ),
            ),
        );
        env.insert_opaque("P", Term::Prop);
        env.insert_opaque("p1", Term::Global("P".into()));
        env.insert_opaque("p2", Term::Global("P".into()));
        env.insert_opaque(
            "F",
            Term::arrow(Usage::Zero, Term::Global("P".into()), Term::Type(0)),
        );
        env.insert_opaque(
            "mk_f",
            Term::app(Term::Global("F".into()), Term::Global("p1".into())),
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
            Term::Global("Cursor".into()),
            Term::let_pair(
                Term::app(Term::Global("split".into()), Term::Var(0)),
                Term::app(
                    Term::app(
                        Term::Global("concat".into()),
                        Term::app(
                            Term::app(Term::Global("write_u64".into()), Term::Var(1)),
                            Term::u64_val(1),
                        ),
                    ),
                    Term::app(
                        Term::app(Term::Global("write_u64".into()), Term::Var(0)),
                        Term::u64_val(2),
                    ),
                ),
            ),
        );
        let ty = Term::arrow(
            Usage::One,
            Term::Global("Cursor".into()),
            Term::Global("Cursor".into()),
        );
        check(&env, &term, &ty).expect("valid linear cursor split/concat");
    }

    #[test]
    fn dropping_linear_obligation_is_rejected() {
        let env = assembly_env();
        let bad = Term::lam(
            Usage::One,
            Term::app(Term::Global("Obligation".into()), Term::Global("P".into())),
            Term::UnitVal,
        );
        let ty = Term::arrow(
            Usage::One,
            Term::app(Term::Global("Obligation".into()), Term::Global("P".into())),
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
            Term::Global("Cursor".into()),
            Term::app(
                Term::app(Term::Global("concat".into()), Term::Var(0)),
                Term::Var(0),
            ),
        );
        let ty = Term::arrow(
            Usage::One,
            Term::Global("Cursor".into()),
            Term::Global("Cursor".into()),
        );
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
            Term::Global("P".into()),
            Term::lam(
                Usage::One,
                Term::app(Term::Global("Obligation".into()), Term::Global("P".into())),
                Term::app(
                    Term::app(
                        Term::app(Term::Global("discharge".into()), Term::Global("P".into())),
                        Term::Var(0),
                    ),
                    Term::Var(1),
                ),
            ),
        );
        let ty = Term::arrow(
            Usage::Zero,
            Term::Global("P".into()),
            Term::arrow(
                Usage::One,
                Term::app(Term::Global("Obligation".into()), Term::Global("P".into())),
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
                Term::Global("Cursor".into()),
                Term::If {
                    cond: Box::new(Term::Var(1)),
                    then_br: Box::new(Term::app(Term::Global("drop_cursor".into()), Term::Var(0))),
                    else_br: Box::new(Term::UnitVal),
                },
            ),
        );
        let ty = Term::arrow(
            Usage::Many,
            Term::BoolTy,
            Term::arrow(Usage::One, Term::Global("Cursor".into()), Term::UnitTy),
        );
        assert!(matches!(
            check(&env, &bad, &ty),
            Err(KernelError::BranchMultiplicityMismatch { .. })
        ));
    }

    #[test]
    fn strict_proof_irrelevance_identifies_distinct_proofs_of_same_prop() {
        let env = assembly_env();
        let expected = Term::app(Term::Global("F".into()), Term::Global("p2".into()));
        check(&env, &Term::Global("mk_f".into()), &expected).expect("Prop irrelevance");
    }

    #[test]
    fn opaque_global_does_not_unfold_while_transparent_does() {
        let mut env = Env::new();
        env.insert_opaque("opaque_n", Term::u64_ty());
        env.insert_transparent("trans_n", Term::u64_ty(), Term::u64_val(7));

        let eq_trans = Term::eq(
            Term::u64_ty(),
            Term::Global("trans_n".into()),
            Term::u64_val(7),
        );
        check(
            &env,
            &Term::refl(Term::u64_ty(), Term::u64_val(7)),
            &eq_trans,
        )
        .expect("transparent global unfolds");

        let eq_opaque = Term::eq(
            Term::u64_ty(),
            Term::Global("opaque_n".into()),
            Term::u64_val(7),
        );
        assert!(
            check(
                &env,
                &Term::refl(Term::u64_ty(), Term::u64_val(7)),
                &eq_opaque
            )
            .is_err()
        );
    }

    #[test]
    fn ranged_int_refinement_is_flat_and_discharges_const_bounds_in_o1() {
        let env = Env::new();
        // RV64I register index `Reg5 = U8[0..31]`
        let reg5_ty = Term::range_ty(IntKind::U8, 0, 31);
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

        // Flat RV64I I-type record `{ rd: Reg5, rs1: Reg5, imm: I32 }` is also `IsFlat`!
        let itype_rec = Term::RecordTy(vec![
            ("rd".into(), reg5_ty.clone()),
            ("rs1".into(), reg5_ty),
            ("imm".into(), Term::i32_ty()),
        ]);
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
            check(&env, &Term::lazy_ty(fn_ty.clone()), &Term::Type(0)),
            Err(KernelError::FirstClassFunctionForbidden { .. })
        ));
        // `Array 4 (U64 -> U64)` MUST be rejected!
        assert!(matches!(
            check(
                &env,
                &Term::array_ty(Term::u64_val(4), fn_ty.clone()),
                &Term::Type(0)
            ),
            Err(KernelError::FirstClassFunctionForbidden { .. })
        ));
        // `Record { f : U64 -> U64 }` MUST be rejected!
        assert!(matches!(
            check(
                &env,
                &Term::RecordTy(vec![("f".into(), fn_ty.clone())]),
                &Term::Type(0)
            ),
            Err(KernelError::FirstClassFunctionForbidden { .. })
        ));
        // Inductive storing a runtime closure MUST be rejected!
        assert!(matches!(
            env.register_inductive(
                "BadBox",
                vec![],
                vec![CtorDecl {
                    name: "Mk".into(),
                    fields: vec![(Usage::Many, fn_ty)],
                }],
            ),
            Err(KernelError::FirstClassFunctionForbidden { .. })
        ));
        // Meanwhile `Lazy U64` and `Array 4 U64` PASS!
        check(&env, &Term::lazy_ty(Term::u64_ty()), &Term::Type(0)).expect("Lazy U64 ok");
        check(
            &env,
            &Term::array_ty(Term::u64_val(4), Term::u64_ty()),
            &Term::Type(0),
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
                },
                CtorDecl {
                    name: "Cons".into(),
                    fields: vec![
                        (Usage::Many, Term::u64_ty()),
                        (Usage::Many, list_u64.clone()),
                    ],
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
            mult: Usage::Many,
            arg_ty: Box::new(list_u64.clone()),
            ret_ty: Box::new(Term::u64_ty()),
            body: Box::new(Term::Match {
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
                            PrimOp::IntAdd(IntKind::U64),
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
    fn symbolic_abelian_group_normalization_in_def_eq() {
        let env = Env::new();
        let i32_ty = Term::i32_ty();
        let add_i32 = |x: Term, y: Term| Term::prim(PrimOp::IntAdd(IntKind::I32), vec![x, y]);
        let sub_i32 = |x: Term, y: Term| Term::prim(PrimOp::IntSub(IntKind::I32), vec![x, y]);

        // `∀ (~a ~b : I32). Eq I32 ((a + b) - b) a` via `refl`!
        let cancel_ty = Term::pi(
            Usage::Zero,
            i32_ty.clone(),
            Term::pi(
                Usage::Zero,
                i32_ty.clone(),
                Term::eq(
                    i32_ty.clone(),
                    sub_i32(add_i32(Term::Var(1), Term::Var(0)), Term::Var(0)),
                    Term::Var(1),
                ),
            ),
        );
        let cancel_pf = Term::lam(
            Usage::Zero,
            i32_ty.clone(),
            Term::lam(
                Usage::Zero,
                i32_ty.clone(),
                Term::refl(i32_ty.clone(), Term::Var(1)),
            ),
        );
        check(&env, &cancel_pf, &cancel_ty).expect("(a + b) - b == a");

        // Commutativity + identity + cancellation: `0 + (a + b) == (b + a) + (c - c)`
        let locals = vec![
            (Usage::Zero, i32_ty.clone()),
            (Usage::Zero, i32_ty.clone()),
            (Usage::Zero, i32_ty.clone()),
        ];
        let lhs = add_i32(Term::i32_val(0), add_i32(Term::Var(2), Term::Var(1)));
        let rhs = add_i32(
            add_i32(Term::Var(1), Term::Var(2)),
            sub_i32(Term::Var(0), Term::Var(0)),
        );
        assert!(def_eq_with_locals(&env, &locals, &lhs, &rhs).unwrap());

        // Modular U8 wraparound: `255u8 + 1u8 + x == x`
        let u8_locals = vec![(Usage::Zero, Term::u8_ty())];
        let wrap_lhs = Term::prim(
            PrimOp::IntAdd(IntKind::U8),
            vec![
                Term::prim(
                    PrimOp::IntAdd(IntKind::U8),
                    vec![Term::u8_val(255), Term::u8_val(1)],
                ),
                Term::Var(0),
            ],
        );
        assert!(def_eq_with_locals(&env, &u8_locals, &wrap_lhs, &Term::Var(0)).unwrap());

        // Soundness: unequal expressions MUST be rejected!
        let bad_rhs = sub_i32(Term::Var(2), Term::Var(1));
        assert!(!def_eq_with_locals(&env, &locals, &lhs, &bad_rhs).unwrap());
        let off1 = add_i32(Term::Var(2), Term::i32_val(1));
        assert!(!def_eq_with_locals(&env, &locals, &Term::Var(2), &off1).unwrap());
        // Cross-width mismatch: `a - a` (I32) != `0u64` (U64)
        let zero_i32 = sub_i32(Term::Var(2), Term::Var(2));
        assert!(!def_eq_with_locals(&env, &locals, &zero_i32, &Term::u64_val(0)).unwrap());
    }
}
