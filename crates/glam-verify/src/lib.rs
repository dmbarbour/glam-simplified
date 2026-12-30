//! `glam-verify` — Zero-dependency dual-level binary verification: symbolic `QF_ABV`
//! Hoare VCs, name-based typed `VCList` decoding (`vc_value`), Ackermannizer + Tseitin
//! bit-blaster + linear-time LRAT proof checker (`bitblast`/`lrat`), deterministic
//! parallel `ArgMin` superoptimization (`search`), SMT-LIB2 export, sidecar PCC
//! artifact packaging, and built-in timeout-guarded law mutation checking.

pub mod bitblast;
pub mod hoare;
pub mod lrat;
pub mod mutate;
pub mod search;
pub mod vc;
pub mod vc_sexpr;
pub mod vc_value;

pub use bitblast::{
    BitBlastError, BitBlastLimits, BitBlastedVc, ExternalSmtEscalation, SatDiscoveryBackend,
    SatDiscoveryResult, TieredSolver, bitblast_vc, eval_expr_concrete, eval_pred_concrete,
    verify_vc_lrat_witness, verify_witness_locally,
};
pub use hoare::{
    FnLogAddBug, LabelContract, SymState, TypedLabelDef, TypedLabelRef, VerifiedFrag,
    VerifiedFragBuilder, build_fn_log_add, concat_verified, package_pcc_dir, split_typed_label,
    split_typed_label_with_contract,
};
pub use lrat::{CnfFormula, LratCheckStats, LratProof, LratStep, verify_lrat};
pub use mutate::{LawMutant, MutantOutcome, MutationCache, MutationReport, run_law_mutations};
pub use search::{
    ArgMinResult, SearchCandidate, SsaInst, SsaOp, SsaOpnd, StraightLineProg, SuperoptOutcome,
    SuperoptSpec, enumerate_ssa_candidates, parallel_argmin_search, superopt_bv64,
};
pub use vc::{
    BuiltInSymbolicSolver, Pred, ProofCertificate, SolverBackend, SymExpr, SymMem, VCSet,
    VerificationCondition, VerifyCache, VerifyOutcome, VerifyReport, verify_vc_set,
};
pub use vc_sexpr::parse_vc_spec;
pub use vc_value::{
    decode_expr, decode_expr_with_obj, decode_mem, decode_mem_with_obj, decode_pred,
    decode_pred_with_obj, is_vc_data_type, vc_set_from_value, vc_set_from_value_with_obj,
};

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use glam_eval::{Artifact, Monoid, WriteOncePool};
    use glam_hash::GoalHash;

    use super::*;

    #[test]
    fn scenario_a_fn_log_add_verifies_for_align_16_and_32_with_sidecar_pcc() {
        let solver = BuiltInSymbolicSolver;
        let mut cache = VerifyCache::new();

        // 1. Default ABI (`stack_align = 16`): all Hoare splice + branch + postcondition VCs discharge!
        let (frag16, pool16) = build_fn_log_add(16, FnLogAddBug::None);
        let r1 = verify_vc_set(&solver, &mut cache, &frag16.vcs)
            .expect("fn_log_add (align=16) verifies cleanly");
        assert!(r1.solved_count >= 8);
        assert_eq!(r1.cached_count, 0);

        // 2. Re-verifying identical semantic VCs hits cache 100%!
        let r1_warm = verify_vc_set(&solver, &mut cache, &frag16.vcs).expect("warm cache");
        assert_eq!(r1_warm.solved_count, 0);
        assert_eq!(r1_warm.cached_count, r1.solved_count);

        // 3. Downstream deep override `ModTracing` changes `stack_align` from 16 -> 32:
        //    re-emits 32-byte frame and verifies automatically (reusing align-independent VCs!).
        let (frag32, pool32) = build_fn_log_add(32, FnLogAddBug::None);
        let r32 = verify_vc_set(&solver, &mut cache, &frag32.vcs)
            .expect("fn_log_add (align=32) verifies cleanly");
        assert!(
            r32.cached_count >= 3,
            "align-independent VCs should reuse cache"
        );

        // 4. Package sidecar PCC `Dir` and verify proof erasure & certificate binding!
        let (pcc_dir, bin_hash) =
            package_pcc_dir(&frag16, &pool16, &r1.certificates).expect("package pcc");
        let Artifact::Blob(bin_blob) = pcc_dir.open_path(&["bin", "fn_log_add"]).unwrap() else {
            panic!("expected binary blob");
        };
        let Artifact::Blob(cert_blob) = pcc_dir.open_path(&["proofs", "fn_log_add.cert"]).unwrap()
        else {
            panic!("expected cert blob");
        };
        let Artifact::Blob(smt_blob) = pcc_dir.open_path(&["proofs", "fn_log_add.smt2"]).unwrap()
        else {
            panic!("expected smt2 blob");
        };
        assert_eq!(bin_blob.content_hash(), bin_hash);
        let cert_str = String::from_utf8(cert_blob.to_bytes()).unwrap();
        assert!(cert_str.contains(&format!("binary_blake3={bin_hash}")));
        let smt_str = String::from_utf8(smt_blob.to_bytes()).unwrap();
        assert!(smt_str.contains("(set-logic QF_BV)"));

        // Ensure align=32 produced a distinct binary hash (different `addi sp, sp, -32`).
        let (_, bin_hash_32) =
            package_pcc_dir(&frag32, &pool32, &r32.certificates).expect("package 32");
        assert_ne!(bin_hash, bin_hash_32);
    }

    #[test]
    fn built_in_law_mutation_testing_kills_real_bugs_and_bounds_infinite_loops() {
        let mut law_h = GoalHash::hasher();
        law_h.write_str("fn_log_add_hoare_laws");
        let law_hash = GoalHash::from_digest(law_h.finish());

        let mutants = vec![
            LawMutant::new("forget_restore_s0", law_hash, "m1", || {
                let (frag, _) = build_fn_log_add(16, FnLogAddBug::ForgetRestoreS0);
                let mut cache = VerifyCache::new();
                verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &frag.vcs)
                    .map(|_| ())
                    .map_err(|(n, r)| format!("{n}: {r}"))
            }),
            LawMutant::new("misaligned_stack_frame", law_hash, "m2", || {
                let (frag, _) = build_fn_log_add(16, FnLogAddBug::MisalignedFrame);
                let mut cache = VerifyCache::new();
                verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &frag.vcs)
                    .map(|_| ())
                    .map_err(|(n, r)| format!("{n}: {r}"))
            }),
            LawMutant::new("off_by_one_return", law_hash, "m3", || {
                let (frag, _) = build_fn_log_add(16, FnLogAddBug::OffByOneReturn);
                let mut cache = VerifyCache::new();
                verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &frag.vcs)
                    .map(|_| ())
                    .map_err(|(n, r)| format!("{n}: {r}"))
            }),
            LawMutant::new("pool_drop_conflict_check", law_hash, "m4", || {
                // Broken merge that overwrites instead of detecting conflict breaks commutativity!
                let mut a = WriteOncePool::new();
                a.ensure(1u64, 10u64);
                let mut b = WriteOncePool::new();
                b.ensure(1u64, 20u64);
                let merged = a.combine(b);
                if merged.finalize().is_ok() {
                    Ok(())
                } else {
                    Err("conflict detected by JoinSemilattice law".into())
                }
            }),
            LawMutant::new_cancellable("infinite_loop_mutant", law_hash, "m5_loop", |cancel| {
                while !cancel.load(std::sync::atomic::Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Ok(())
            })
            .with_allow_timeout(true),
        ];

        let mut mut_cache = MutationCache::new();
        let report = run_law_mutations(mutants, &mut mut_cache, Duration::from_millis(40));
        assert!(
            report.all_caught(),
            "zero mutants should survive: {report:?}"
        );
        assert_eq!(report.killed, 4);
        assert_eq!(report.timed_out, 1);
        assert_eq!(report.survived, 0);
        assert!(
            report.elapsed_ms < 250.0,
            "timeout-guarded suite must finish fast without hanging: {:.1}ms",
            report.elapsed_ms
        );

        // Re-running deterministic killed mutants hits `MutationCache`!
        let replay = vec![LawMutant::new("forget_restore_s0", law_hash, "m1", || {
            panic!("should hit cache without executing!")
        })];
        let r2 = run_law_mutations(replay, &mut mut_cache, Duration::from_millis(40));
        assert_eq!(r2.cached, 1);
        assert_eq!(r2.killed, 1);
    }

    #[test]
    fn declarative_hoare_prog_sexpr_verifies_rv64_and_x86_64_and_rejects_broken_frame() {
        let rv64_spec = r#"
            (hoare-prog "rv64_add_frame"
              (align 16)
              (ops
                (addi sp sp -16)
                (sd ra sp 8)
                (sd s0 sp 0)
                (assert-aligned sp 16)
                (add s0 a0 a1)
                (mv a0 s0)
                (ld s0 sp 0)
                (ld ra sp 8)
                (addi sp sp 16))
              (post
                (= cur.sp init.sp)
                (= cur.ra init.ra)
                (= cur.s0 init.s0)
                (= cur.a0 (+ init.a0 init.a1))))
        "#;
        let vcs = parse_vc_spec(rv64_spec).expect("parse rv64 hoare-prog");
        let mut cache = VerifyCache::new();
        let rep = verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &vcs)
            .expect("rv64 hoare-prog verifies!");
        assert!(rep.solved_count >= 5);

        let x86_spec = r#"
            (hoare-prog "x86_64_exit42"
              (align 16)
              (ops
                (addi rsp rsp -16)
                (sd rbp rsp 0)
                (assert-aligned rsp 16)
                (mov64 rax 60)
                (mov64 rdi 42)
                (ld rbp rsp 0)
                (addi rsp rsp 16))
              (post
                (= cur.rsp init.rsp)
                (= cur.rbp init.rbp)
                (= cur.rax 60)
                (= cur.rdi 42)))
        "#;
        let vcs_x86 = parse_vc_spec(x86_spec).expect("parse x86 hoare-prog");
        let rep_x86 = verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &vcs_x86)
            .expect("x86-64 hoare-prog verifies!");
        assert!(rep_x86.solved_count >= 5);

        // Broken mutant forgetting to restore `rbp` MUST fail verification!
        let broken = x86_spec.replace("(ld rbp rsp 0)", "(mov64 rbp 999)");
        let vcs_bad = parse_vc_spec(&broken).expect("parse broken");
        assert!(verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &vcs_bad).is_err());
    }

    #[test]
    fn qfabv_mccarthy_memory_implies_and_value_data_adapter_verify_cleanly() {
        use glam_eval::Value;
        use glam_kernel::IntKind;

        let sp = SymExpr::Sym("init.sp".into());
        let ra = SymExpr::Sym("init.ra".into());
        let s0 = SymExpr::Sym("init.s0".into());
        let m0 = SymMem::Init("init.mem".into());
        // Store `ra` at `sp + 8`, then store `s0` at `sp` -> `select(m2, sp + 8)` reduces to `ra`!
        let m1 = SymMem::store(
            m0,
            SymExpr::bv_add(sp.clone(), SymExpr::Const(8)),
            ra.clone(),
        );
        let m2 = SymMem::store(m1, sp.clone(), s0.clone());
        let loaded_ra = SymExpr::select(m2.clone(), SymExpr::bv_add(sp.clone(), SymExpr::Const(8)));
        assert_eq!(loaded_ra, ra);

        // Unreduced symbolic select produces valid `(set-logic QF_ABV)` SMT-LIB2!
        let unk_addr = SymExpr::Sym("ptr".into());
        let vc_abv = VerificationCondition::new(
            "abv_query",
            vec![Pred::eq(unk_addr.clone(), sp.clone())],
            Pred::eq(SymExpr::select(m2, unk_addr), s0),
        );
        let smt2 = vc_abv.to_smt2_query();
        assert!(smt2.contains("(set-logic QF_ABV)"));
        assert!(smt2.contains("(Array (_ BitVec 64) (_ BitVec 64))"));

        // Direct `Value::Data` (`VC` -> `VCSet`) decoding without strings!
        // Canonical alphabetical order: Expr: 0=AShr, 1=Add, 2=And, 3=Const; Pred: 2=Eq; PredList: 0=PCons, 1=PNil; VC: 0=MkVC.
        let v_const = |n: u64| Value::Data {
            data_name: "logic.Expr".into(),
            ctor_idx: 3,
            fields: vec![Value::Int(IntKind::U64, n)],
        };
        let v_add = Value::Data {
            data_name: "logic.Expr".into(),
            ctor_idx: 1,
            fields: vec![v_const(19), v_const(23)],
        };
        let v_eq = Value::Data {
            data_name: "logic.Pred".into(),
            ctor_idx: 2,
            fields: vec![v_add, v_const(42)],
        };
        let v_vc = Value::Data {
            data_name: "logic.VC".into(),
            ctor_idx: 0,
            fields: vec![
                Value::Str("typed_19_plus_23".into()),
                Value::Data {
                    data_name: "logic.PredList".into(),
                    ctor_idx: 1,
                    fields: vec![],
                },
                v_eq,
            ],
        };
        let set = vc_set_from_value(&v_vc).expect("decode Value::Data VC");
        let mut cache = VerifyCache::new();
        let rep = verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &set)
            .expect("Value::Data VC verifies!");
        assert_eq!(rep.solved_count, 1);

        // Also test `vc_set_from_value_with_obj` when a user extends `Expr` with an extra
        // constructor (`AAExtra`) that shifts every constructor index by +1!
        use glam_obj::{SpecNode, SpecStore, parse_tx_sexpr, resolve_object};
        let mut store = SpecStore::new();
        let doc = parse_tx_sexpr(
            r#"(:tx
                (:data Expr () (AAExtra ($ :U64)) (Const ($ :U64)) (Add ($ .) ($ .)))
                (:data Pred () (Eq ($ ^Expr) ($ ^Expr)))
                (:data PredList () (PNil))
                (:data VC () (MkVC ($ :Str) ($ ^PredList) ($ ^Pred))))"#,
        )
        .expect("parse custom VC schema");
        let schema_spec = store.insert(SpecNode {
            parents: doc.delta.add_parents,
            clauses: doc.delta.clauses,
        });
        let obj = resolve_object(&mut store, schema_spec).expect("resolve schema");
        // In this custom Expr: 0=AAExtra, 1=Add, 2=Const!
        let c = |n: u64| Value::Data {
            data_name: "Expr".into(),
            ctor_idx: 2,
            fields: vec![Value::Int(IntKind::U64, n)],
        };
        let custom_vc = Value::Data {
            data_name: "VC".into(),
            ctor_idx: 0,
            fields: vec![
                Value::Str("shifted_ctor_vc".into()),
                Value::Data {
                    data_name: "PredList".into(),
                    ctor_idx: 0,
                    fields: vec![],
                },
                Value::Data {
                    data_name: "Pred".into(),
                    ctor_idx: 0,
                    fields: vec![
                        Value::Data {
                            data_name: "Expr".into(),
                            ctor_idx: 1,
                            fields: vec![c(10), c(33)],
                        },
                        c(43),
                    ],
                },
            ],
        };
        let custom_set = vc_set_from_value_with_obj(&obj, &custom_vc)
            .expect("decode shifted-ctor Value::Data via ResolvedObject");
        let rep2 = verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &custom_set)
            .expect("shifted VC verifies!");
        assert_eq!(rep2.solved_count, 1);
    }

    #[test]
    fn audit_v1_goalhash_smt_ident_aligned_and_model_soundness() {
        // AUD-017: Trojan disconnected contradictory assumptions MUST NOT prove Pred::False
        // or poison VerifyCache under identical GoalHash!
        let vc_trojan = VerificationCondition::new(
            "trojan",
            vec![
                Pred::eq(SymExpr::Sym("junk".into()), SymExpr::Const(0)),
                Pred::ne(SymExpr::Sym("junk".into()), SymExpr::Const(0)),
            ],
            Pred::False,
        );
        let vc_false = VerificationCondition::new("false", vec![], Pred::False);
        assert_eq!(vc_trojan.goal_hash(), vc_false.goal_hash());
        let mut cache = VerifyCache::new();
        let mut set1 = VCSet::new();
        set1.push(vc_trojan.clone());
        assert!(
            verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &set1).is_err(),
            "AUD-017: BuiltInSymbolicSolver must evaluate only relevant_assumptions matching GoalHash"
        );
        let mut set2 = VCSet::new();
        set2.push(vc_false);
        assert!(
            verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &set2).is_err(),
            "AUD-017: VerifyCache must not be poisoned to prove Pred::False"
        );
        // Also verify_counterexample must check only relevant_assumptions (no spurious SECURITY error
        // on satisfiable disconnected assumption y == 1):
        let vc_disconn = VerificationCondition::new(
            "disconn_sat",
            vec![Pred::eq(SymExpr::Sym("y".into()), SymExpr::Const(1))],
            Pred::eq(SymExpr::Sym("x".into()), SymExpr::Const(0)),
        );
        let bb = bitblast_vc(&vc_disconn, &BitBlastLimits::default()).unwrap();
        // Model setting all vars to false gives x = 0? Set x = 1:
        let mut model = vec![false; bb.cnf.num_vars as usize + 1];
        if let Some(xbits) = bb.sym_bits.get("sym:x") {
            model[xbits[0] as usize] = true; // x = 1 != 0
        }
        bb.verify_counterexample(&vc_disconn, &model)
            .expect("AUD-017: disconnected assumption y==1 must not reject valid counterexample");

        // AUD-018: smt_ident must be collision-free (`a.b` vs `a_b` vs `a-b`)
        let vc_alias = VerificationCondition::new(
            "alias_bug",
            vec![],
            Pred::eq(SymExpr::Sym("a.b".into()), SymExpr::Sym("a_b".into())),
        );
        let smt = vc_alias.to_smt2_query();
        assert_eq!(
            smt.matches("(declare-const ").count(),
            2,
            "AUD-018: Sym(\"a.b\") and Sym(\"a_b\") must declare two distinct SMT2 constants:\n{smt}"
        );

        // AUD-019: Pred::Aligned(e, 0) must NEVER be vacuously true, and non-pow2 must be exact
        let vc_zero = VerificationCondition::new(
            "align_zero",
            vec![],
            Pred::aligned(SymExpr::Sym("x".into()), 0),
        );
        assert!(
            matches!(
                BuiltInSymbolicSolver.solve(&vc_zero),
                VerifyOutcome::Refuted { .. }
            ),
            "AUD-019: Aligned(x, 0) must be refuted in BuiltInSymbolicSolver"
        );
        assert!(
            !eval_pred_concrete(
                &Pred::aligned(SymExpr::Const(0), 0),
                &Default::default(),
                &Default::default()
            ),
            "AUD-019: Aligned(0, 0) must be false concretely"
        );
        assert!(
            vc_zero.to_smt2_query().contains("(not false)"),
            "AUD-019: Aligned(x, 0) must emit false in SMT2:\n{}",
            vc_zero.to_smt2_query()
        );
        let vc_nonpow2_assump = VerificationCondition::new(
            "align_3_exfalso",
            vec![Pred::aligned(SymExpr::Sym("x".into()), 3)],
            Pred::eq(SymExpr::Sym("x".into()), SymExpr::Const(1)),
        );
        assert!(
            matches!(
                bitblast_vc(&vc_nonpow2_assump, &BitBlastLimits::default()),
                Err(BitBlastError::UnsupportedAlignment(3))
            ),
            "AUD-019: non-power-of-two Aligned(x, 3) must fail closed in bitblast (never FALSE_LIT)"
        );
        let smt3 = Pred::aligned(SymExpr::Const(1), 3).to_smt2();
        assert!(
            smt3.contains("bvurem"),
            "AUD-019: non-power-of-two Aligned must emit bvurem in SMT2, got {smt3}"
        );
        assert!(
            eval_pred_concrete(
                &Pred::aligned(SymExpr::Const(9), 3),
                &Default::default(),
                &Default::default()
            ),
            "AUD-019: 9 % 3 == 0 must be true concretely"
        );
        assert!(
            !eval_pred_concrete(
                &Pred::aligned(SymExpr::Const(1), 3),
                &Default::default(),
                &Default::default()
            ),
            "AUD-019: 1 % 3 != 0 must be false concretely"
        );

        // AUD-029: decode_full_model must not let Sym("reg:r0") overwrite InitReg(0)
        let vc_ns = VerificationCondition::new(
            "ns_clash",
            vec![],
            Pred::eq(SymExpr::Sym("reg:r0".into()), SymExpr::InitReg(0)),
        );
        let bb_ns = bitblast_vc(&vc_ns, &BitBlastLimits::default()).unwrap();
        let mut model_ns = vec![false; bb_ns.cnf.num_vars as usize + 1];
        if let Some(sbits) = bb_ns.sym_bits.get("sym:reg:r0") {
            model_ns[sbits[0] as usize] = true; // sym:reg:r0 = 1, reg:r0 = 0
        }
        bb_ns
            .verify_counterexample(&vc_ns, &model_ns)
            .expect("AUD-029: sym:reg:r0 must not overwrite reg:r0 in decode_full_model");

        // AUD-030: Unary And/Or must not emit invalid SMT2 `(and p)` / `(or p)`
        assert_eq!(Pred::And(vec![Pred::True]).to_smt2(), "true");
        assert_eq!(Pred::Or(vec![Pred::False]).to_smt2(), "false");
    }

    #[test]
    fn audit_v3_vc_sexpr_hoare_and_vc_value_soundness() {
        use crate::hoare::reg;
        // AUD-021a: hoare-prog memory aliasing soundness (a0 == a1 overwritten with 99 must fail a0 == 42!)
        let alias_prog = r#"
            (hoare-prog "alias_bug"
              (pre (= init.a0 init.a1))
              (ops (mov64 t0 42) (mov64 t1 99) (sd t0 a0 0) (sd t1 a1 0) (ld a0 a0 0))
              (post (= cur.a0 42)))
        "#;
        let alias_vcs = parse_vc_spec(alias_prog).expect("parse alias_prog");
        let mut cache = VerifyCache::new();
        assert!(
            verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &alias_vcs).is_err(),
            "AUD-021a: aliasing store through a1 == a0 must refute cur.a0 == 42"
        );

        // AUD-021b: x86-64 `(align 16)` must NOT assert Aligned(init.rdx, 16)!
        let rdx_prog = r#"
            (hoare-prog "x86_rdx_bug"
              (align 16)
              (pre (= init.rdx 1))
              (ops)
              (post false))
        "#;
        let rdx_vcs = parse_vc_spec(rdx_prog).expect("parse rdx_prog");
        assert!(
            verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &rdx_vcs).is_err(),
            "AUD-021b: x86-64 align 16 must NOT assume init.rdx % 16 == 0 (proving false)"
        );

        // AUD-021c: RV64 zero/x0 must be immutable 0 (never writable, never alias rax)
        let zero_prog = r#"
            (hoare-prog "rv64_zero_immutable"
              (ops (mov64 zero 99))
              (post (= cur.zero 0)))
        "#;
        let zero_vcs = parse_vc_spec(zero_prog).expect("parse zero_prog");
        verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &zero_vcs)
            .expect("AUD-021c: RV64 zero/x0 must remain constant 0 after mov64 zero 99");

        // AUD-025: Duplicate `(goal ...)` in `(vc ...)` must be rejected (never drop earlier goal!)
        let dup_goal = r#"(vc "dropped_obligation" (goal (= 1 2)) (goal true))"#;
        assert!(
            parse_vc_spec(dup_goal).is_err(),
            "AUD-025: duplicate (goal ...) clause must return Err"
        );

        // AUD-022: hoare.rs emit_opaque_call must clobber RA!
        let mut b = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
            SymExpr::InitReg(reg::SP),
            16,
        )]));
        b.emit_opaque_call("fn_report", 16);
        assert_ne!(
            b.state().reg(reg::RA),
            SymExpr::InitReg(reg::RA),
            "AUD-022: emit_opaque_call (jal ra, 0) must clobber RA in SymState"
        );

        // AUD-028: vc_set_from_value_with_obj must FAIL CLOSED on missing DataDecl (no silent canonical fallback)
        let mut empty_store = glam_obj::SpecStore::new();
        let empty_sh = empty_store.insert(glam_obj::SpecNode::new());
        let empty_obj = glam_obj::resolve_object(&mut empty_store, empty_sh).unwrap();
        let dummy_vc_val = glam_eval::Value::Data {
            data_name: "alias.VC".into(),
            ctor_idx: 0,
            fields: vec![
                glam_eval::Value::Str("x".into()),
                glam_eval::Value::Data {
                    data_name: "alias.PredList".into(),
                    ctor_idx: 0,
                    fields: vec![],
                },
                glam_eval::Value::Data {
                    data_name: "alias.Pred".into(),
                    ctor_idx: 0,
                    fields: vec![],
                },
            ],
        };
        assert!(
            vc_set_from_value_with_obj(&empty_obj, &dummy_vc_val).is_err(),
            "AUD-028: vc_set_from_value_with_obj must fail closed when DataDecl is missing in ResolvedObject"
        );

        // AUD-032: package_pcc_dir must escape multi-line LRAT trace and strip newlines from vc.name
        let (mut frag, pool) = build_fn_log_add(16, FnLogAddBug::None);
        frag.vcs.push(VerificationCondition::new(
            "evil\n(assert false)",
            vec![],
            Pred::True,
        ));
        let certs = vec![ProofCertificate {
            goal_hash: *frag.vcs.iter().next().unwrap().0,
            backend: "glam-lrat-v1".into(),
            witness_trace: "lrat-v1:\n1 0 1 0\n".into(),
        }];
        let (dir, _) = package_pcc_dir(&frag, &pool, &certs).unwrap();
        let smt_bytes = match dir.open_path(&["proofs", "fn_log_add.smt2"]).unwrap() {
            glam_eval::Artifact::Blob(b) => String::from_utf8(b.to_bytes()).unwrap(),
            _ => panic!("expected blob"),
        };
        assert!(
            !smt_bytes.contains("\n(assert false)"),
            "AUD-032: vc.name newlines must be sanitized in .smt2 comments"
        );
        let cert_bytes = match dir.open_path(&["proofs", "fn_log_add.cert"]).unwrap() {
            glam_eval::Artifact::Blob(b) => String::from_utf8(b.to_bytes()).unwrap(),
            _ => panic!("expected blob"),
        };
        assert_eq!(
            cert_bytes
                .lines()
                .filter(|l| l.starts_with("goal="))
                .count(),
            1,
            "AUD-032: multi-line LRAT trace must stay framed on one cert line:\n{cert_bytes}"
        );
        assert!(
            !cert_bytes.lines().any(|l| l == "1 0 1 0"),
            "AUD-032: raw LRAT newline must be escaped in .cert:\n{cert_bytes}"
        );
    }

    #[test]
    fn audit_v4_lrat_hardening_mutate_panic_and_search_determinism() {
        // AUD-023a: i32::MIN literal, i64::MIN hint, huge OOM var, lit==0, truncated/trailing lines
        assert!(
            LratProof::parse_ascii("1 -2147483648 0 0\n").is_err(),
            "AUD-023a: i32::MIN literal must be rejected at parse time (no negation overflow)"
        );
        assert!(
            LratProof::parse_ascii("1 2000000000 0 0\n").is_err(),
            "AUD-023b: out-of-range variable ID must be rejected (no 32 GiB OOM DoS)"
        );
        assert!(
            LratProof::parse_ascii("1 1 0 -9223372036854775808 0\n").is_err(),
            "AUD-023c: i64::MIN RAT hint must be rejected (no negation overflow)"
        );
        assert!(
            LratProof::parse_ascii("1 1 2\n").is_err(),
            "AUD-023d: truncated add line missing trailing 0 must be rejected"
        );
        assert!(
            LratProof::parse_ascii("1 0 0 garbage\n").is_err(),
            "AUD-023e: trailing garbage after final 0 must be rejected"
        );
        // Rust API lit == 0 rejection
        let mut bad_cnf = CnfFormula::new();
        bad_cnf.add_clause(vec![0]);
        let empty_proof = LratProof::parse_ascii("2 0 1 0\n").unwrap();
        assert!(
            verify_lrat(&bad_cnf, &empty_proof).is_err(),
            "AUD-023f: literal 0 in CNF must be rejected"
        );
        // Duplicate literal [1, 1] in clause must propagate cleanly as unit 1
        let mut dup_cnf = CnfFormula::new();
        dup_cnf.add_clause(vec![1, 1]);
        dup_cnf.add_clause(vec![-1]);
        let dup_proof = LratProof::parse_ascii("3 0 1 2 0\n").unwrap();
        verify_lrat(&dup_cnf, &dup_proof)
            .expect("AUD-023g: duplicate literal [1, 1] should propagate as unit 1");

        // AUD-026: Panicking mutant harness must NOT be cached as `Killed` or pass `all_caught()`
        let mut mcache = MutationCache::new();
        let panic_gh = VerificationCondition::new("p", vec![], Pred::True).goal_hash();
        let panic_mut = LawMutant::new("panicking_harness", panic_gh, "panic_v4", || {
            panic!("accidental test harness panic");
        });
        let mrep = run_law_mutations(vec![panic_mut], &mut mcache, Duration::from_millis(500));
        assert!(
            !mrep.all_caught(),
            "AUD-026: panicking mutant must NOT pass all_caught(): {mrep:?}"
        );
        assert_eq!(
            mcache.len(),
            0,
            "AUD-026: panicking mutant must NOT be cached in MutationCache"
        );

        // AUD-027a: StraightLineProg::eval_concrete must NOT panic on > 16 instructions!
        let long_prog = StraightLineProg {
            input_names: vec!["x".into()],
            insts: vec![
                SsaInst {
                    op: SsaOp::Add,
                    lhs: SsaOpnd::Input(0),
                    rhs: SsaOpnd::Imm(1),
                };
                20
            ],
        };
        assert_eq!(
            long_prog.eval_concrete(&[41]),
            42,
            "AUD-027a: eval_concrete must handle > 16 instructions without panicking"
        );

        // AUD-027b: parallel_argmin_search must break equal-canonical-key ties deterministically (1T == 4T)
        let cands: Vec<SearchCandidate<usize>> = (0..16usize)
            .map(|i| SearchCandidate {
                cost: 1,
                canonical_key: "same_key".into(),
                item: i,
            })
            .collect();
        let r1 = parallel_argmin_search(cands.clone(), 1, &|&item| {
            if item == 0 {
                std::thread::sleep(Duration::from_millis(15));
            }
            Some(item)
        })
        .unwrap();
        let r4 = parallel_argmin_search(cands, 4, &|&item| {
            if item == 0 {
                std::thread::sleep(Duration::from_millis(15));
            }
            Some(item)
        })
        .unwrap();
        assert_eq!(
            r1.item, r4.item,
            "AUD-027b: parallel_argmin_search must select identical tie-break item on 1T vs 4T"
        );
    }

    #[test]
    fn track5_three_way_arith_parity_all_8_int_widths_and_lrat_forgery_fuzz() {
        use glam_eval::{EvalConfig, ObjectEvaluator, Value, std_eval_env};
        use glam_kernel::{ArithOp, IntKind, PrimOp, Term};
        use glam_obj::{CheckCache, SpecNode, SpecStore, check_object};

        // Empty object evaluator for pure primop evaluation
        let mut store = SpecStore::new();
        let sh = store.insert(SpecNode::new());
        let k_env = std_eval_env();
        let rep = check_object(&mut store, &mut CheckCache::new(), &k_env, sh).unwrap();
        let ev = ObjectEvaluator::new(rep.resolved, EvalConfig::default());

        let all_kinds = [
            IntKind::U8,
            IntKind::U16,
            IntKind::U32,
            IntKind::U64,
            IntKind::I8,
            IntKind::I16,
            IntKind::I32,
            IntKind::I64,
        ];

        // 1. Track 5.1: Exhaustive boundary 3-way parity across ALL 8 integer widths!
        //    (glam-kernel::eval_prim == glam-eval::ObjectEvaluator == glam-verify::SymExpr/bitblast)
        for k in all_kinds {
            let max_u = k.mask();
            let half = 1u64 << (k.bits() - 1);
            let mut edges = vec![0u64, 1, 2, max_u.wrapping_sub(1) & max_u, max_u];
            if k.is_signed() {
                edges.extend([
                    half,                          // MIN
                    (half + 1) & max_u,            // MIN + 1
                    (half - 1) & max_u,            // MAX
                    (half - 2) & max_u,            // MAX - 1
                    max_u.wrapping_sub(1) & max_u, // -2
                ]);
            }
            edges.sort_unstable();
            edges.dedup();

            // Binary scalar ops (wrap arith, bitwise, compare, carry/borrow/wide, ok/opt)
            for &a in &edges {
                for &b in &edges {
                    for op in [
                        PrimOp::IntAddWrap(k),
                        PrimOp::IntSubWrap(k),
                        PrimOp::IntMulWrap(k),
                        PrimOp::IntAnd(k),
                        PrimOp::IntOr(k),
                        PrimOp::IntXor(k),
                        PrimOp::IntEq(k),
                        PrimOp::IntNe(k),
                        PrimOp::IntLt(k),
                        PrimOp::IntLe(k),
                        PrimOp::IntAddCarry(k),
                        PrimOp::IntSubBorrow(k),
                        PrimOp::IntMulWide(k),
                        PrimOp::IntArithOk(k, ArithOp::Add),
                        PrimOp::IntArithOk(k, ArithOp::Sub),
                        PrimOp::IntArithOk(k, ArithOp::Mul),
                        PrimOp::IntArithOk(k, ArithOp::Div),
                        PrimOp::IntArithOk(k, ArithOp::Rem),
                        PrimOp::IntOpt(k, ArithOp::Add),
                        PrimOp::IntOpt(k, ArithOp::Sub),
                        PrimOp::IntOpt(k, ArithOp::Mul),
                        PrimOp::IntOpt(k, ArithOp::Div),
                        PrimOp::IntOpt(k, ArithOp::Rem),
                    ] {
                        let args = vec![Term::IntVal(k, a), Term::IntVal(k, b)];
                        let term = Term::prim(op, args);
                        let whnf_res = glam_kernel::whnf(&k_env, &term, 1_000)
                            .unwrap_or_else(|e| panic!("whnf failed for {op:?}({a},{b}): {e}"));
                        let eval_res = ev
                            .eval_term(&term, &[])
                            .unwrap_or_else(|e| panic!("eval failed for {op:?}({a},{b}): {e}"));
                        match (&whnf_res, &eval_res) {
                            (Term::IntVal(wk, wv), Value::Int(ek, evv)) => {
                                assert_eq!(
                                    (*wk, *wv),
                                    (*ek, *evv),
                                    "whnf!=eval for {op:?}({a},{b})"
                                );
                            }
                            (Term::BoolVal(wb), Value::Bool(eb)) => {
                                assert_eq!(*wb, *eb, "whnf!=eval for {op:?}({a},{b})");
                            }
                            (Term::Pair { fst, snd, .. }, Value::Pair(ef, es)) => {
                                match (fst.as_ref(), ef.as_ref()) {
                                    (Term::BoolVal(wb), Value::Bool(eb)) => {
                                        assert_eq!(*wb, *eb, "pair.fst mismatch {op:?}({a},{b})");
                                    }
                                    (Term::IntVal(wk, wv), Value::Int(ek, evv)) => {
                                        assert_eq!(
                                            (*wk, *wv),
                                            (*ek, *evv),
                                            "pair.fst mismatch {op:?}({a},{b})"
                                        );
                                    }
                                    other => panic!("unexpected pair.fst {other:?}"),
                                }
                                match (snd.as_ref(), es.as_ref()) {
                                    (Term::IntVal(wk, wv), Value::Int(ek, evv)) => {
                                        assert_eq!(
                                            (*wk, *wv),
                                            (*ek, *evv),
                                            "pair.snd mismatch {op:?}({a},{b})"
                                        );
                                    }
                                    other => panic!("unexpected pair.snd {other:?}"),
                                }
                            }
                            other => panic!("shape mismatch whnf vs eval for {op:?}: {other:?}"),
                        }

                        // 3rd engine check (`glam-verify` bitblast/symbolic) for 64-bit ops!
                        if k == IntKind::U64 {
                            let se = match op {
                                PrimOp::IntAddWrap(_) => Some(SymExpr::Add(
                                    SymExpr::Const(a).into(),
                                    SymExpr::Const(b).into(),
                                )),
                                PrimOp::IntSubWrap(_) => Some(SymExpr::Sub(
                                    SymExpr::Const(a).into(),
                                    SymExpr::Const(b).into(),
                                )),
                                PrimOp::IntMulWrap(_) => Some(SymExpr::Mul(
                                    SymExpr::Const(a).into(),
                                    SymExpr::Const(b).into(),
                                )),
                                PrimOp::IntAnd(_) => Some(SymExpr::And(
                                    SymExpr::Const(a).into(),
                                    SymExpr::Const(b).into(),
                                )),
                                PrimOp::IntOr(_) => Some(SymExpr::Or(
                                    SymExpr::Const(a).into(),
                                    SymExpr::Const(b).into(),
                                )),
                                PrimOp::IntXor(_) => Some(SymExpr::Xor(
                                    SymExpr::Const(a).into(),
                                    SymExpr::Const(b).into(),
                                )),
                                _ => None,
                            };
                            if let Some(expr) = se {
                                let Term::IntVal(IntKind::U64, expected) = whnf_res else {
                                    unreachable!();
                                };
                                let vc = VerificationCondition::new(
                                    "parity_u64",
                                    vec![],
                                    Pred::Eq(expr, SymExpr::Const(expected)),
                                );
                                assert!(
                                    matches!(
                                        BuiltInSymbolicSolver.solve(&vc),
                                        VerifyOutcome::Valid(_)
                                    ),
                                    "3-way mismatch bitblast/symbolic for {op:?}({a},{b}) != {expected}"
                                );
                            }
                            let pr = match op {
                                PrimOp::IntLt(_) => {
                                    Some(Pred::ULt(SymExpr::Const(a), SymExpr::Const(b)))
                                }
                                PrimOp::IntLe(_) => {
                                    Some(Pred::ULe(SymExpr::Const(a), SymExpr::Const(b)))
                                }
                                _ => None,
                            };
                            if let Some(pred) = pr {
                                let Term::BoolVal(expected) = whnf_res else {
                                    unreachable!();
                                };
                                let vc = VerificationCondition::new("parity_u64_cmp", vec![], pred);
                                assert_eq!(
                                    matches!(
                                        BuiltInSymbolicSolver.solve(&vc),
                                        VerifyOutcome::Valid(_)
                                    ),
                                    expected,
                                    "3-way cmp mismatch for {op:?}({a},{b})"
                                );
                            }
                        } else if k == IntKind::I64 {
                            let pr = match op {
                                PrimOp::IntLt(_) => {
                                    Some(Pred::SLt(SymExpr::Const(a), SymExpr::Const(b)))
                                }
                                PrimOp::IntLe(_) => {
                                    Some(Pred::SLe(SymExpr::Const(a), SymExpr::Const(b)))
                                }
                                _ => None,
                            };
                            if let Some(pred) = pr {
                                let Term::BoolVal(expected) = whnf_res else {
                                    unreachable!();
                                };
                                let vc = VerificationCondition::new("parity_i64_cmp", vec![], pred);
                                assert_eq!(
                                    matches!(
                                        BuiltInSymbolicSolver.solve(&vc),
                                        VerifyOutcome::Valid(_)
                                    ),
                                    expected,
                                    "3-way signed cmp mismatch for {op:?}({a},{b})"
                                );
                            }
                        }
                    }

                    // Shift boundary amounts: 0, 1, w-1, w, w+1, 64, u64::MAX
                    for sh in [
                        0u64,
                        1,
                        (k.bits() - 1) as u64,
                        k.bits() as u64,
                        (k.bits() + 1) as u64,
                        64,
                        u64::MAX,
                    ] {
                        for op in [PrimOp::IntShl(k), PrimOp::IntShr(k)] {
                            let sh_norm = k.normalize(sh);
                            let term =
                                Term::prim(op, vec![Term::IntVal(k, a), Term::IntVal(k, sh_norm)]);
                            let Term::IntVal(wk, wv) =
                                glam_kernel::whnf(&k_env, &term, 1_000).unwrap()
                            else {
                                panic!("expected IntVal from shift");
                            };
                            let Value::Int(ek, evv) = ev.eval_term(&term, &[]).unwrap() else {
                                panic!("expected Value::Int from shift");
                            };
                            assert_eq!(
                                (wk, wv),
                                (ek, evv),
                                "shift whnf!=eval {op:?}({a},{sh_norm})"
                            );
                            // For in-range shifts (`sh_norm < 64`), SMT-LIB2 `bvshl`/`bvlshr`/`bvashr`
                            // agree bit-for-bit with hardware-masked `glam` shifts!
                            if sh_norm < 64
                                && (k == IntKind::U64
                                    || (k == IntKind::I64 && matches!(op, PrimOp::IntShr(_))))
                            {
                                let se = match op {
                                    PrimOp::IntShl(_) => SymExpr::Shl(
                                        SymExpr::Const(a).into(),
                                        SymExpr::Const(sh_norm).into(),
                                    ),
                                    PrimOp::IntShr(IntKind::U64) => SymExpr::LShr(
                                        SymExpr::Const(a).into(),
                                        SymExpr::Const(sh_norm).into(),
                                    ),
                                    PrimOp::IntShr(IntKind::I64) => SymExpr::AShr(
                                        SymExpr::Const(a).into(),
                                        SymExpr::Const(sh_norm).into(),
                                    ),
                                    _ => unreachable!(),
                                };
                                let vc = VerificationCondition::new(
                                    "parity_shift",
                                    vec![],
                                    Pred::Eq(se, SymExpr::Const(wv)),
                                );
                                assert!(
                                    matches!(
                                        BuiltInSymbolicSolver.solve(&vc),
                                        VerifyOutcome::Valid(_)
                                    ),
                                    "3-way shift mismatch for {op:?}({a},{sh_norm}) -> {wv}"
                                );
                            }
                        }
                    }
                }
                // Cross-width casts across all 8x8 = 64 pairs!
                for dst in all_kinds {
                    let op = PrimOp::IntCast { from: k, to: dst };
                    let term = Term::prim(op, vec![Term::IntVal(k, a)]);
                    let Term::IntVal(wk, wv) = glam_kernel::whnf(&k_env, &term, 1_000).unwrap()
                    else {
                        panic!("expected IntVal from cast");
                    };
                    let Value::Int(ek, evv) = ev.eval_term(&term, &[]).unwrap() else {
                        panic!("expected Value::Int from cast");
                    };
                    assert_eq!((wk, wv), (ek, evv), "cast whnf!=eval {k:?}->{dst:?}({a})");
                }
            }
        }

        // 2. Track 5.2: Exhaustive adversarial LRAT forgery battery (all 10 attack classes!)
        let mut cnf = CnfFormula::new();
        cnf.add_clause(vec![1, 2]);
        cnf.add_clause(vec![-1, 2]);
        cnf.add_clause(vec![1, -2]);
        cnf.add_clause(vec![-1, -2]);

        let check_lrat_str = |formula: &CnfFormula, s: &str| {
            LratProof::parse_ascii(s)
                .map_err(|e| e.to_string())
                .and_then(|p| verify_lrat(formula, &p).map_err(|e| format!("{e:?}")))
        };
        let valid_proof = "5 2 0 1 2 0\n6 0 5 3 4 0\n";
        assert!(
            check_lrat_str(&cnf, valid_proof).is_ok(),
            "sanity valid LRAT"
        );

        for (label, forged) in [
            ("missing_empty_clause", "5 2 0 1 2 0\n"),
            ("premature_empty_clause", "5 0 1 0\n"),
            ("invalid_hint_id", "5 2 0 1 999 0\n6 0 5 3 4 0\n"),
            (
                "deleted_clause_reused",
                "5 d 1 0\n6 2 0 1 2 0\n7 0 6 3 4 0\n",
            ),
            ("duplicate_clause_id", "1 2 0 1 2 0\n6 0 1 3 4 0\n"),
            ("out_of_range_var", "5 999999 0 1 2 0\n6 0 5 3 4 0\n"),
            (
                "tautological_complementary_dup",
                "5 1 -1 0 1 0\n6 0 5 3 4 0\n",
            ),
            ("truncated_no_trailing_zero", "5 2 0 1 2\n6 0 5 3 4 0\n"),
            ("rat_invalid_missing_resolvent", "5 2 0 -3 0\n6 0 5 3 4 0\n"),
            ("zero_clause_id", "0 0 1 2 0\n"),
        ] {
            assert!(
                check_lrat_str(&cnf, forged).is_err(),
                "Track 5.2 LRAT forgery `{label}` MUST be rejected!"
            );
        }

        // 3. Track 6.1: 1,000 seeded fuzz inputs to `verify_lrat` and `parse_vc_spec` (zero panics/OOMs/hangs)
        let mut seed = 0xCAFE_BEEF_1234_5678u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let lrat_alpha = b"0123456789- d\nc \t99999999999999999999";
        let vc_alpha = b"() \n\tvcgoalassume=+-*&|^<>!0123456789abcdefxyz\"selectstore";
        for i in 0..1000usize {
            let l1 = (next() as usize) % 128;
            let mut s1 = String::with_capacity(l1);
            for _ in 0..l1 {
                s1.push(lrat_alpha[(next() as usize) % lrat_alpha.len()] as char);
            }
            let t0 = std::time::Instant::now();
            let _ = check_lrat_str(&cnf, &s1);
            let l2 = (next() as usize) % 128;
            let mut s2 = String::with_capacity(l2);
            for _ in 0..l2 {
                s2.push(vc_alpha[(next() as usize) % vc_alpha.len()] as char);
            }
            let _ = parse_vc_spec(&s2);
            assert!(
                t0.elapsed().as_millis() < 50,
                "Track 6.1 LRAT/vc_sexpr fuzzer exceeded 50ms on case {i}"
            );
        }
    }

    #[test]
    fn audit_r2_s4_hoare_joins_splice_lrat_sparse_vc_oom_and_search() {
        use crate::hoare::reg;
        use glam_eval::LabelId;
        use std::collections::BTreeMap;

        let solver = BuiltInSymbolicSolver;
        let mut cache = VerifyCache::new();

        // ------------------------------------------------------------------
        // R2-S4-01a: Join-point unsoundness — taken branch clobbers S0=999 while
        // fallthrough restores S0; define_label MUST havoc unspecified S0!
        // ------------------------------------------------------------------
        {
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            let (ref_done, def_done) = split_typed_label(LabelId::new(9, 1), None, vec![]);
            b.emit_sd(reg::S0, reg::SP, 0);
            b.emit_li(reg::S0, 999);
            b.emit_relax_beqz(reg::A0, &ref_done);
            b.emit_ld(reg::S0, reg::SP, 0);
            b.define_label(def_done);
            b.add_vc(
                "post_s0",
                Pred::eq(b.state().reg(reg::S0), SymExpr::InitReg(reg::S0)),
            );
            let frag = b.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &frag.vcs).is_err(),
                "R2-S4-01a: clobbered S0 on taken branch must NOT verify as InitReg(S0) after join"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-01b: Dead-path state leak across unconditional `j`!
        // ------------------------------------------------------------------
        {
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![]));
            let (ref_zero, def_zero) = split_typed_label(LabelId::new(9, 2), None, vec![]);
            let (ref_done, def_done) = split_typed_label(LabelId::new(9, 3), None, vec![]);
            b.emit_relax_beqz(reg::A0, &ref_zero);
            b.emit_li(reg::A1, 42);
            b.emit_relax_j(&ref_done);
            // Unreachable dead-code instruction must also NOT mutate state!
            b.emit_li(reg::S0, 777);
            b.define_label(def_zero);
            b.add_vc(
                "bogus_a1",
                Pred::eq(b.state().reg(reg::A1), SymExpr::Const(42)),
            );
            b.define_label(def_done);
            let frag = b.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &frag.vcs).is_err(),
                "R2-S4-01b: A1=42 from fallthrough path must NOT leak across `j` into def_zero"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-02: `concat_verified` must verify preservation of A0 (and SP when None)!
        // ------------------------------------------------------------------
        {
            let mut body_b = VerifiedFragBuilder::new(SymState::entry(vec![]));
            body_b.emit_add(reg::A0, reg::A0, reg::A1);
            body_b.add_vc(
                "sum",
                Pred::eq(
                    body_b.state().reg(reg::A0),
                    SymExpr::bv_add(SymExpr::InitReg(reg::A0), SymExpr::InitReg(reg::A1)),
                ),
            );
            let body_frag = body_b.finish();

            let mut pro_b = VerifiedFragBuilder::new(SymState::entry(vec![]));
            pro_b.emit_li(reg::A0, 0); // BUG: prologue clobbers A0!
            let pro_frag = pro_b.finish();

            let spliced = concat_verified(pro_frag, body_frag, &BTreeMap::new());
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R2-S4-02: concat_verified must refute when prologue clobbers A0"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-03: `emit_opaque_call` must clobber ALL caller-saved regs (A1..A7, T1..T6)
        // and mint distinct fresh Params on repeated calls to the same callee!
        // ------------------------------------------------------------------
        {
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            b.emit_opaque_call("f", 16);
            b.add_vc(
                "a1_preserved",
                Pred::eq(b.state().reg(11), SymExpr::InitReg(11)),
            );
            let f1 = b.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &f1.vcs).is_err(),
                "R2-S4-03a: opaque call must clobber caller-saved A1 (x11)"
            );

            let mut b2 = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            b2.emit_opaque_call("f", 16);
            b2.emit_mv(reg::S0, reg::A0);
            b2.emit_opaque_call("f", 16);
            b2.add_vc(
                "equal_rets",
                Pred::eq(b2.state().reg(reg::A0), b2.state().reg(reg::S0)),
            );
            let f2 = b2.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &f2.vcs).is_err(),
                "R2-S4-03b: two opaque calls to `f` must produce distinct symbolic return values"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-04: Unaligned overlapping 64-bit `sd`/`ld` (+0 and +4) must be rejected!
        // ------------------------------------------------------------------
        {
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            b.emit_sd(reg::A0, reg::SP, 0);
            b.emit_sd(reg::A1, reg::SP, 4); // misaligned 64-bit store overlapping [sp..sp+8)!
            b.emit_ld(reg::T0, reg::SP, 0);
            b.add_vc(
                "ok",
                Pred::eq(b.state().reg(reg::T0), SymExpr::InitReg(reg::A0)),
            );
            let f = b.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &f.vcs).is_err(),
                "R2-S4-04a: hoare.rs sd at sp+4 must fail 8-byte alignment VC"
            );

            let overlap_sexpr = r#"
                (hoare-prog "overlap"
                  (align 16)
                  (ops (sd a0 sp 0) (sd a1 sp 4) (ld t0 sp 0))
                  (post (= cur.t0 init.a0)))
            "#;
            let vcs = parse_vc_spec(overlap_sexpr).expect("parse overlap");
            assert!(
                verify_vc_set(&solver, &mut cache, &vcs).is_err(),
                "R2-S4-04b: vc_sexpr sd at sp+4 must fail 8-byte alignment VC"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-05 + Low #2: LRAT ClauseDb sparse->dense migration & pure-literal RAT!
        // ------------------------------------------------------------------
        {
            let mut cnf = CnfFormula::new();
            cnf.add_clause(vec![1, 2]);
            cnf.add_clause(vec![-1, 2]);
            cnf.add_clause(vec![1, -2]);
            cnf.add_clause(vec![-1, -2]);

            // 5000 goes to sparse (> 4101), then 4100 grows dense to 4101, then 5001 grows dense to 5002!
            // Clause 5000 MUST remain visible AND rejecting duplicate ID 5000 MUST work!
            let valid_sparse_grow = "\
5000 2 0 1 2 0
4100 -2 0 3 4 0
5001 -2 0 3 4 0
5002 0 5000 5001 0
";
            let p_ok = LratProof::parse_ascii(valid_sparse_grow).unwrap();
            verify_lrat(&cnf, &p_ok).expect(
                "R2-S4-05a: valid clause 5000 stored in sparse must survive dense growth past 5000",
            );

            let dup_after_grow = "\
5000 2 0 1 2 0
4100 -2 0 3 4 0
5001 -2 0 3 4 0
5000 -2 0 3 4 0
5002 0 5000 5001 0
";
            let p_dup = LratProof::parse_ascii(dup_after_grow).unwrap();
            assert!(
                verify_lrat(&cnf, &p_dup).is_err(),
                "R2-S4-05b: duplicate clause ID 5000 after dense growth must be rejected"
            );

            // Low #2: Pure-literal RAT addition `5 3 0 0` (empty hints, no clause contains -3)!
            let pure_rat = "\
5 3 0 0
6 2 0 1 2 0
7 -2 0 3 4 0
8 0 6 7 0
";
            let p_rat = LratProof::parse_ascii(pure_rat).unwrap();
            let stats = verify_lrat(&cnf, &p_rat)
                .expect("R2-S4-Low2: pure-literal RAT step with empty hints must be accepted");
            assert_eq!(stats.rat_steps, 1);
        }

        // ------------------------------------------------------------------
        // R2-S4-08: Search pruning completeness & Stage A `"sym:"` aliasing!
        // ------------------------------------------------------------------
        {
            // Synthesize `f(x) = -x` (`sub(x, x); sub(t0, x)`) with `imms = []`!
            let spec_neg = SuperoptSpec {
                name: "neg_no_imms".into(),
                input_names: vec!["x".into()],
                preconditions: vec![],
                ops: vec![SsaOp::Sub],
                imms: vec![],
                max_len: 2,
                spec_goal: Box::new(|res| {
                    Pred::eq(
                        res,
                        SymExpr::bv_sub(SymExpr::Const(0), SymExpr::Sym("x".into())),
                    )
                }),
            };
            let out_neg = superopt_bv64(&spec_neg, &solver, 1);
            assert!(
                out_neg.is_some(),
                "R2-S4-08a: enum_rec must not prune sub(x, x) when 0 is not in imms"
            );

            // Synthesize identity `f(x) = x` with `ops = [Or]`, `imms = []`!
            let spec_id = SuperoptSpec {
                name: "id_or".into(),
                input_names: vec!["x".into()],
                preconditions: vec![],
                ops: vec![SsaOp::Or],
                imms: vec![],
                max_len: 1,
                spec_goal: Box::new(|res| Pred::eq(res, SymExpr::Sym("x".into()))),
            };
            assert!(
                superopt_bv64(&spec_id, &solver, 1).is_some(),
                "R2-S4-08b: enum_rec must allow or(x, x) at target_len == 1 for identity"
            );

            // Stage A CEGIS input name aliasing `["x", "sym:x"]`!
            let spec_alias = SuperoptSpec {
                name: "sym_alias".into(),
                input_names: vec!["x".into(), "sym:x".into()],
                preconditions: vec![],
                ops: vec![SsaOp::Or],
                imms: vec![],
                max_len: 1,
                spec_goal: Box::new(|res| Pred::eq(res, SymExpr::Sym("x".into()))),
            };
            assert!(
                superopt_bv64(&spec_alias, &solver, 1).is_some(),
                "R2-S4-08c: Stage A CEGIS must not alias input `x` with input `sym:x`"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-06: 35 chained `a_i == a_{i+1} * a_{i+1}` equalities MUST NOT OOM!
        // ------------------------------------------------------------------
        {
            let mut assumps = Vec::new();
            for i in 0..35usize {
                let lhs = SymExpr::Sym(format!("a{i:02}"));
                let next = SymExpr::Sym(format!("a{:02}", i + 1));
                assumps.push(Pred::eq(
                    lhs,
                    SymExpr::Mul(next.clone().into(), next.into()),
                ));
            }
            let vc = VerificationCondition::new(
                "oom_chain_35",
                assumps,
                Pred::eq(SymExpr::Sym("a00".into()), SymExpr::Const(0)),
            );
            let t0 = std::time::Instant::now();
            assert!(
                matches!(solver.solve(&vc), VerifyOutcome::Refuted { .. }),
                "R2-S4-06: 35-chain substitution must hit AST budget and return Refuted (escalate to Tier 2)"
            );
            assert!(
                t0.elapsed().as_millis() < 200,
                "R2-S4-06: 35-chain VC must bail out in <200ms without OOM (took {:?})",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-08 extra: `(Imm, Imm)` constant synthesis (`~x = xor(x, sub(0, 1))`) & `AShr >= 64`!
        // ------------------------------------------------------------------
        {
            let spec_not = SuperoptSpec {
                name: "bitnot_imm_synth".into(),
                input_names: vec!["x".into()],
                preconditions: vec![],
                ops: vec![SsaOp::Sub, SsaOp::Xor],
                imms: vec![0, 1],
                max_len: 2,
                spec_goal: Box::new(|res| {
                    Pred::eq(
                        res,
                        SymExpr::Xor(
                            SymExpr::Sym("x".into()).into(),
                            SymExpr::Const(u64::MAX).into(),
                        ),
                    )
                }),
            };
            assert!(
                superopt_bv64(&spec_not, &solver, 1).is_some(),
                "R2-S4-08d: enum_rec must allow sub(0, 1) when u64::MAX is not in imms"
            );

            let spec_sign = SuperoptSpec {
                name: "sign_mask_ashr64".into(),
                input_names: vec!["x".into()],
                preconditions: vec![],
                ops: vec![SsaOp::AShr],
                imms: vec![64],
                max_len: 1,
                spec_goal: Box::new(|res| {
                    Pred::eq(
                        res,
                        SymExpr::AShr(SymExpr::Sym("x".into()).into(), SymExpr::Const(64).into()),
                    )
                }),
            };
            assert!(
                superopt_bv64(&spec_sign, &solver, 1).is_some(),
                "R2-S4-08e: enum_rec must not prune AShr(_, 64) when 63 is not in imms"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-Low1: `init.zero` and `zero` in `(pre ...)` must parse as Const(0)!
        // ------------------------------------------------------------------
        {
            let z1 = r#"(hoare-prog "z" (ops) (post (= cur.zero init.zero)))"#;
            let z2 = r#"(hoare-prog "z2" (pre (= a0 zero)) (ops) (post (= cur.a0 0)))"#;
            verify_vc_set(&solver, &mut cache, &parse_vc_spec(z1).unwrap())
                .expect("R2-S4-Low1a: cur.zero == init.zero must verify as 0 == 0");
            verify_vc_set(&solver, &mut cache, &parse_vc_spec(z2).unwrap())
                .expect("R2-S4-Low1b: pre (= a0 zero) must prove cur.a0 == 0");
        }

        // ------------------------------------------------------------------
        // R2-S4-07: Unexpected timeout must NOT pass `all_caught()`!
        // ------------------------------------------------------------------
        {
            let mut lh = GoalHash::hasher();
            lh.write_str("r2_s4_07_law");
            let law_hash = GoalHash::from_digest(lh.finish());
            let mut mcache = MutationCache::new();
            let slow_unannotated = LawMutant::new("slow_unannotated", law_hash, "slow", || {
                std::thread::sleep(Duration::from_millis(80));
                Ok(())
            });
            let rep = run_law_mutations(
                vec![slow_unannotated],
                &mut mcache,
                Duration::from_millis(15),
            );
            assert_eq!(rep.timed_out, 1);
            assert!(
                !rep.all_caught(),
                "R2-S4-07: unexpected timeout on unannotated mutant must NOT silently pass all_caught()"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-Low3: BitBlaster must bound num_vars <= MAX_LRAT_VAR cleanly!
        // ------------------------------------------------------------------
        {
            let mut assumps = Vec::with_capacity(31_500);
            for i in 0..31_500usize {
                assumps.push(Pred::aligned(SymExpr::Sym(format!("v{i}")), 2));
            }
            // Reference one symbol in goal or connect via chain so all stay relevant?
            // Actually `goal = Pred::And(assumps)` keeps all 31,500 symbols relevant with ~31,500 clauses!
            let vc = VerificationCondition::new("many_vars", vec![], Pred::And(assumps));
            assert!(
                matches!(
                    bitblast_vc(&vc, &BitBlastLimits::default()),
                    Err(BitBlastError::VarLimitExceeded { limit }) if limit == crate::lrat::MAX_LRAT_VAR
                ),
                "R2-S4-Low3: >MAX_LRAT_VAR variables must return VarLimitExceeded instead of failing LRAT"
            );
        }
    }
}
