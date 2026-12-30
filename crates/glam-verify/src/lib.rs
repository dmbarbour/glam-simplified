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
    FnLogAddBug, SymState, TypedLabelDef, TypedLabelRef, VerifiedFrag, VerifiedFragBuilder,
    build_fn_log_add, concat_verified, package_pcc_dir, split_typed_label,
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
            LawMutant::new("infinite_loop_mutant", law_hash, "m5_loop", || {
                loop {
                    std::thread::sleep(Duration::from_millis(5));
                }
            }),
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
}
