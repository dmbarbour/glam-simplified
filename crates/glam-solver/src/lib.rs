//! `glam-solver` — Isolated untrusted proof-discovery backends for `glam`.
//!
//! Keeps third-party SAT bindings (`rustsat-cadical`, bundling CaDiCaL 2.2.1) and
//! optional external SMT subprocess adapters (`z3`, `cvc5`) cleanly isolated from
//! the 5 zero-dependency core crates.
//!
//! **Zero-trust guarantee:** Every `UNSAT` proof from CaDiCaL is independently
//! verified by `glam_verify::verify_lrat` (~485 non-test LOC zero-dep pure Rust), and every `SAT`
//! assignment is verified against exact 64-bit concrete evaluation.

pub mod cadical;
pub mod external_smt;

use std::time::Duration;

use glam_verify::TieredSolver;

pub use cadical::CaDiCaLSatBackend;
pub use external_smt::{ExternalSmtKind, ExternalSmtRunner};

/// Construct the default 3-tier `QF_ABV` solver:
/// - Tier 1: Fast algebraic/McCarthy simplifier (`BuiltInSymbolicSolver`, `< 0.1 ms`, `VerifiedLocally`).
/// - Tier 2: Zero-dep `QF_ABV` bit-blaster + CaDiCaL 2.2.1 + local LRAT verifier (`VerifiedLocally`).
/// - Tier 3: Optional `z3`/`cvc5` escalation (`TrustedExternally`) for VCs exceeding bit-blasting limits.
pub fn default_tiered_solver(per_vc_timeout: Duration) -> TieredSolver<CaDiCaLSatBackend> {
    let mut solver = TieredSolver::new(CaDiCaLSatBackend, per_vc_timeout);
    if let Some(ext) = ExternalSmtRunner::detect_any() {
        solver = solver.with_external_smt(Box::new(ext));
    }
    solver
}

/// Construct a pure Tier 1 + Tier 2 locally-certified solver (no external SMT escalation).
pub fn local_lrat_solver(per_vc_timeout: Duration) -> TieredSolver<CaDiCaLSatBackend> {
    TieredSolver::new(CaDiCaLSatBackend, per_vc_timeout)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use glam_verify::{
        Pred, SymExpr, SymMem, VerificationCondition, VerifyOutcome, verify_vc_lrat_witness,
    };

    use super::*;

    fn sym(s: &str) -> SymExpr {
        SymExpr::Sym(s.into())
    }

    fn c(n: u64) -> SymExpr {
        SymExpr::Const(n)
    }

    fn add(a: SymExpr, b: SymExpr) -> SymExpr {
        SymExpr::Add(Box::new(a), Box::new(b))
    }

    fn sub(a: SymExpr, b: SymExpr) -> SymExpr {
        SymExpr::Sub(Box::new(a), Box::new(b))
    }

    fn bvand(a: SymExpr, b: SymExpr) -> SymExpr {
        SymExpr::And(Box::new(a), Box::new(b))
    }

    fn bvxor(a: SymExpr, b: SymExpr) -> SymExpr {
        SymExpr::Xor(Box::new(a), Box::new(b))
    }

    fn lshr(a: SymExpr, b: SymExpr) -> SymExpr {
        SymExpr::LShr(Box::new(a), Box::new(b))
    }

    fn ashr(a: SymExpr, b: SymExpr) -> SymExpr {
        SymExpr::AShr(Box::new(a), Box::new(b))
    }

    #[test]
    fn cadical_lrat_certifies_real_qfabv_theorems_and_rechecks_without_solver() {
        let solver = local_lrat_solver(Duration::from_secs(5));

        // 1. Overflow-safe binary search midpoint: `lo <u hi ==> lo <=u (lo + ((hi - lo) >> 1)) <u hi`
        let mid_safe = add(sym("lo"), lshr(sub(sym("hi"), sym("lo")), c(1)));
        let vc_mid_safe = VerificationCondition::new(
            "bsearch_midpoint_safe",
            vec![Pred::ULt(sym("lo"), sym("hi"))],
            Pred::And(vec![
                Pred::ULe(sym("lo"), mid_safe.clone()),
                Pred::ULt(mid_safe, sym("hi")),
            ]),
        );
        let res_mid = solver.solve_via_lrat(&vc_mid_safe);
        let VerifyOutcome::Valid(cert) = res_mid else {
            panic!("safe binary search midpoint MUST verify via LRAT, got: {res_mid:?}");
        };
        assert!(cert.backend.starts_with("glam-lrat-v1"));
        assert!(cert.witness_trace.starts_with("lrat-v1:\n"));
        // Re-verify LRAT witness offline WITHOUT running CaDiCaL!
        let steps = verify_vc_lrat_witness(&vc_mid_safe, &cert.witness_trace)
            .expect("offline LRAT re-check must succeed");
        assert!(steps > 0);

        // 2. Classic buggy midpoint `(lo + hi) >> 1` MUST be refuted with an exact counterexample!
        let mid_buggy = lshr(add(sym("lo"), sym("hi")), c(1));
        let vc_mid_buggy = VerificationCondition::new(
            "bsearch_midpoint_buggy",
            vec![Pred::ULt(sym("lo"), sym("hi"))],
            Pred::And(vec![
                Pred::ULe(sym("lo"), mid_buggy.clone()),
                Pred::ULt(mid_buggy, sym("hi")),
            ]),
        );
        let VerifyOutcome::Refuted { reason, .. } = solver.solve_via_lrat(&vc_mid_buggy) else {
            panic!("buggy `(lo + hi) >> 1` MUST be refuted with counterexample");
        };
        assert!(
            reason.contains("counterexample:"),
            "expected concrete counterexample, got: {reason}"
        );

        // 3. Branchless 64-bit signed abs: `(x ^ (x >>s 63)) - (x >>s 63)` equals `-x` when `x <s 0` and `x` when `x >=s 0`!
        let mask = ashr(sym("x"), c(63));
        let branchless_abs = sub(bvxor(sym("x"), mask.clone()), mask);
        let vc_abs = VerificationCondition::new(
            "branchless_abs_equiv",
            vec![],
            Pred::And(vec![
                Pred::Implies(
                    Box::new(Pred::SLt(sym("x"), c(0))),
                    Box::new(Pred::Eq(branchless_abs.clone(), sub(c(0), sym("x")))),
                ),
                Pred::Implies(
                    Box::new(Pred::SLe(c(0), sym("x"))),
                    Box::new(Pred::Eq(branchless_abs, sym("x"))),
                ),
            ]),
        );
        let VerifyOutcome::Valid(abs_cert) = solver.solve_via_lrat(&vc_abs) else {
            panic!("branchless abs equivalence MUST verify via LRAT");
        };
        verify_vc_lrat_witness(&vc_abs, &abs_cert.witness_trace).expect("recheck abs LRAT");

        // 4. Symbolic memory separation (non-aliasing via range disjointness!):
        //    `dst + 8 <=u src` (no wraparound) and `dst + 8 > dst` ==> writing `dst` preserves `mem[src]`!
        let m0 = SymMem::Init("mem".into());
        let m1 = SymMem::Store(
            Box::new(m0.clone()),
            Box::new(sym("dst")),
            Box::new(sym("val")),
        );
        let vc_sep = VerificationCondition::new(
            "symbolic_mem_separation",
            vec![
                Pred::ULt(sym("dst"), add(sym("dst"), c(8))),
                Pred::ULe(add(sym("dst"), c(8)), sym("src")),
            ],
            Pred::Eq(
                SymExpr::Select(Box::new(m1), Box::new(sym("src"))),
                SymExpr::Select(Box::new(m0), Box::new(sym("src"))),
            ),
        );
        let VerifyOutcome::Valid(sep_cert) = solver.solve_via_lrat(&vc_sep) else {
            panic!("symbolic memory separation MUST verify via LRAT");
        };
        verify_vc_lrat_witness(&vc_sep, &sep_cert.witness_trace).expect("recheck mem sep LRAT");

        // 5. Align-up-16: `x <=u U64::MAX - 15 ==> ((x + 15) & ~15)` is 16-byte aligned and `>=u x`!
        let aligned_up = bvand(add(sym("x"), c(15)), c(!15u64));
        let vc_align = VerificationCondition::new(
            "align_up_16_safe",
            vec![Pred::ULe(sym("x"), c(u64::MAX - 15))],
            Pred::And(vec![
                Pred::Aligned(aligned_up.clone(), 16),
                Pred::ULe(sym("x"), aligned_up),
            ]),
        );
        let VerifyOutcome::Valid(al_cert) = solver.solve_via_lrat(&vc_align) else {
            panic!("align_up_16 MUST verify via LRAT");
        };
        verify_vc_lrat_witness(&vc_align, &al_cert.witness_trace).expect("recheck align LRAT");
    }

    #[test]
    fn parallel_argmin_superopt_synthesizes_lrat_certified_sequences_deterministically() {
        use glam_verify::{SsaOp, SuperoptSpec, superopt_bv64};

        let solver = local_lrat_solver(Duration::from_secs(5));

        // 1. Synthesize minimal 2-instruction `align_up_16(x)` under `x <= U64::MAX - 15`.
        let align_spec = SuperoptSpec {
            name: "align_up_16".into(),
            input_names: vec!["x".into()],
            preconditions: vec![Pred::ULe(sym("x"), c(u64::MAX - 15))],
            spec_goal: Box::new(|res| {
                Pred::And(vec![
                    Pred::Aligned(res.clone(), 16),
                    Pred::ULe(sym("x"), res.clone()),
                    Pred::ULt(sub(res, sym("x")), c(16)),
                ])
            }),
            ops: vec![SsaOp::Add, SsaOp::Sub, SsaOp::And, SsaOp::Or, SsaOp::Xor],
            imms: vec![15, 16, !15u64],
            max_len: 3,
        };
        let r_1t = superopt_bv64(&align_spec, &solver, 1).expect("align_up_16 synthesized (1T)");
        let r_4t = superopt_bv64(&align_spec, &solver, 4).expect("align_up_16 synthesized (4T)");
        assert_eq!(r_1t.program.insts.len(), 2, "optimal align_up_16 is 2 ops");
        assert_eq!(
            r_1t.program.canonical_repr(),
            r_4t.program.canonical_repr(),
            "1T and 4T ArgMin MUST be bit-identical!"
        );
        assert!(
            r_4t.candidates_pruned > 0,
            "cost-level branch-and-bound MUST prune length-3 candidates"
        );
        assert!(r_4t.certificate.witness_trace.starts_with("lrat-v1:\n"));

        // 2. Synthesize 3-instruction branchless signed `abs(x)` across ALL 2^64 inputs!
        let abs_spec = SuperoptSpec {
            name: "branchless_abs".into(),
            input_names: vec!["x".into()],
            preconditions: vec![],
            spec_goal: Box::new(|res| {
                Pred::And(vec![
                    Pred::Implies(
                        Box::new(Pred::SLt(sym("x"), c(0))),
                        Box::new(Pred::Eq(res.clone(), sub(c(0), sym("x")))),
                    ),
                    Pred::Implies(
                        Box::new(Pred::SLe(c(0), sym("x"))),
                        Box::new(Pred::Eq(res, sym("x"))),
                    ),
                ])
            }),
            ops: vec![SsaOp::Sub, SsaOp::Xor, SsaOp::AShr, SsaOp::Add],
            imms: vec![63],
            max_len: 3,
        };
        let abs_1t = superopt_bv64(&abs_spec, &solver, 1).expect("branchless_abs synthesized (1T)");
        let abs_4t = superopt_bv64(&abs_spec, &solver, 4).expect("branchless_abs synthesized (4T)");
        assert_eq!(
            abs_1t.program.insts.len(),
            3,
            "optimal branchless abs is 3 ops"
        );
        assert_eq!(
            abs_1t.program.canonical_repr(),
            abs_4t.program.canonical_repr()
        );
        // Offline LRAT re-verification of synthesized sequence WITHOUT solver!
        let abs_vc = VerificationCondition::new(
            "recheck_synthesized_abs",
            vec![],
            (abs_spec.spec_goal)(abs_4t.program.to_sym_expr()),
        );
        verify_vc_lrat_witness(&abs_vc, &abs_4t.certificate.witness_trace)
            .expect("synthesized branchless_abs LRAT proof must re-verify offline");

        // 3. Synthesize shift-add `mul_by_10(x)` (`x * 10` without multiply instruction!).
        let mul10_spec = SuperoptSpec {
            name: "mul_by_10".into(),
            input_names: vec!["x".into()],
            preconditions: vec![],
            spec_goal: Box::new(|res| {
                Pred::Eq(res, SymExpr::Mul(Box::new(sym("x")), Box::new(c(10))))
            }),
            ops: vec![SsaOp::Add, SsaOp::Shl],
            imms: vec![1, 2, 3],
            max_len: 3,
        };
        let m10 = superopt_bv64(&mul10_spec, &solver, 4).expect("mul_by_10 synthesized");
        assert_eq!(m10.program.insts.len(), 3, "shift-add mul10 is 3 ops");
        assert!(
            m10.solver_calls <= 16 && m10.solver_calls * 20 < m10.candidates_evaluated,
            "CEGIS concrete filter should eliminate >95% before SAT! calls={} / evaluated={}",
            m10.solver_calls,
            m10.candidates_evaluated
        );
        let m10_vc = VerificationCondition::new(
            "recheck_synthesized_mul10",
            vec![],
            (mul10_spec.spec_goal)(m10.program.to_sym_expr()),
        );
        verify_vc_lrat_witness(&m10_vc, &m10.certificate.witness_trace)
            .expect("synthesized mul_by_10 LRAT proof must re-verify offline");
    }

    #[test]
    fn audit_v4_external_smt_pipe_deadlock_errors_and_cadical_duration_max() {
        use glam_verify::{CnfFormula, SatDiscoveryBackend, SatDiscoveryResult};

        // AUD-031: CaDiCaL with Duration::MAX must not panic on `Instant::now() + timeout`
        let mut cnf = CnfFormula::new();
        cnf.add_clause(vec![1]);
        cnf.add_clause(vec![-1]);
        let res = CaDiCaLSatBackend.solve_with_lrat(&cnf, Duration::MAX);
        assert!(
            matches!(res, SatDiscoveryResult::Unsat { .. }),
            "AUD-031: Duration::MAX must solve cleanly without panic, got: {res:?}"
        );

        // AUD-024: External SMT runner must handle > 64 KiB queries & > 64 KiB models without pipe deadlock,
        // accept Duration::MAX without panic, and reject SMT2 syntax errors cleanly.
        if let Some(ext) = ExternalSmtRunner::detect_any() {
            let mut huge_query =
                String::from("(set-logic QF_BV)\n(set-option :produce-models true)\n");
            for i in 0..1600 {
                huge_query.push_str(&format!(
                    "(declare-const v_{i} (_ BitVec 64))\n(assert (= v_{i} (_ bv{i} 64)))\n"
                ));
            }
            huge_query.push_str("(check-sat)\n(get-model)\n");
            assert!(
                huge_query.len() > 80_000,
                "query must exceed 64 KiB OS pipe buffer"
            );
            let (status, stdout) = ext
                .query_raw(&huge_query, Duration::from_secs(10))
                .expect("AUD-024: >64 KiB query + >64 KiB model must not deadlock");
            assert_eq!(status, "sat");
            assert!(
                stdout.len() > 65_536,
                "stdout model ({} bytes) must exceed 64 KiB pipe buffer",
                stdout.len()
            );

            // Clean unsat via solve_vc + Duration::MAX (no unconditional `(get-model)` error!)
            let vc_valid =
                VerificationCondition::new("ext_unsat_clean", vec![], Pred::Eq(sym("x"), sym("x")));
            assert!(
                matches!(
                    ext.solve_vc(&vc_valid, Duration::MAX),
                    VerifyOutcome::Valid(_)
                ),
                "AUD-024: solve_vc with Duration::MAX must cleanly prove valid VC"
            );

            // Malformed SMT2 must be rejected as Err (not ignored due to exit-1!)
            assert!(
                ext.query_raw(
                    "(assert (= bogus_undeclared 1))\n(check-sat)\n",
                    Duration::from_secs(5)
                )
                .is_err(),
                "AUD-024: undeclared symbol SMT2 error must return Err"
            );
        }
    }

    #[test]
    fn track5_three_way_bitblast_cadical_lrat_parity_on_bv64_edges() {
        let solver = local_lrat_solver(Duration::from_secs(5));
        let edges: [u64; 6] = [0, 1, 2, (1u64 << 63) - 1, 1u64 << 63, u64::MAX];
        for &a in &edges {
            for &b in &edges {
                // Force real SAT bit-blasting (non-constant symbolic vars constrained via assumptions!)
                let assumptions = vec![Pred::Eq(sym("a"), c(a)), Pred::Eq(sym("b"), c(b))];
                let ops: Vec<(&str, SymExpr, u64)> = vec![
                    ("add", add(sym("a"), sym("b")), a.wrapping_add(b)),
                    ("sub", sub(sym("a"), sym("b")), a.wrapping_sub(b)),
                    ("and", bvand(sym("a"), sym("b")), a & b),
                    ("or", SymExpr::Or(sym("a").into(), sym("b").into()), a | b),
                    ("xor", bvxor(sym("a"), sym("b")), a ^ b),
                ];
                for (name, expr, expected) in ops {
                    let vc = VerificationCondition::new(
                        format!("bb_{name}_{a}_{b}"),
                        assumptions.clone(),
                        Pred::Eq(expr, c(expected)),
                    );
                    let res = solver.solve_via_lrat(&vc);
                    assert!(
                        matches!(res, VerifyOutcome::Valid(_)),
                        "bitblast+CaDiCaL+LRAT mismatch on {name}({a},{b}) == {expected}: {res:?}"
                    );
                }
                // Unsigned & signed comparisons via real bit-blasting
                let ult_vc = VerificationCondition::new(
                    "bb_ult",
                    assumptions.clone(),
                    if a < b {
                        Pred::ULt(sym("a"), sym("b"))
                    } else {
                        Pred::Not(Box::new(Pred::ULt(sym("a"), sym("b"))))
                    },
                );
                assert!(matches!(
                    solver.solve_via_lrat(&ult_vc),
                    VerifyOutcome::Valid(_)
                ));

                let slt_vc = VerificationCondition::new(
                    "bb_slt",
                    assumptions.clone(),
                    if (a as i64) < (b as i64) {
                        Pred::SLt(sym("a"), sym("b"))
                    } else {
                        Pred::Not(Box::new(Pred::SLt(sym("a"), sym("b"))))
                    },
                );
                assert!(matches!(
                    solver.solve_via_lrat(&slt_vc),
                    VerifyOutcome::Valid(_)
                ));
            }
            for sh in [0u64, 1, 31, 63] {
                let assumptions = vec![Pred::Eq(sym("a"), c(a)), Pred::Eq(sym("s"), c(sh))];
                for (name, expr, expected) in [
                    (
                        "shl",
                        SymExpr::Shl(sym("a").into(), sym("s").into()),
                        a.wrapping_shl(sh as u32),
                    ),
                    ("lshr", lshr(sym("a"), sym("s")), a.wrapping_shr(sh as u32)),
                    (
                        "ashr",
                        ashr(sym("a"), sym("s")),
                        ((a as i64).wrapping_shr(sh as u32)) as u64,
                    ),
                ] {
                    let vc = VerificationCondition::new(
                        format!("bb_{name}"),
                        assumptions.clone(),
                        Pred::Eq(expr, c(expected)),
                    );
                    assert!(
                        matches!(solver.solve_via_lrat(&vc), VerifyOutcome::Valid(_)),
                        "bitblast+CaDiCaL+LRAT shift mismatch on {name}({a},{sh}) == {expected}"
                    );
                }
            }
        }
    }
}
