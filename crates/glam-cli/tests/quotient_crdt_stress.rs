//! Phase T5 Stressor 12 (`quotient_crdt_stress`):
//! Quotiented CRDTs (`stdlib/quotient_crdt_stress.glam`) tested end-to-end:
//! 1. Full QTT type-checking via `glam tx` / `glam check` of `PNCounterQ` (full Abelian Group
//!    CRDT with `comm`, `assoc`, `zero_left`, `add_neg_cancel`, `rep_collapse`), `GCounterQ`,
//!    `MetricBagQ`, and bitwise tombstone-compacting `TwoPSetQ`,
//! 2. Zero-overhead `ErasedIr` verification: `compile_object_to_ir` eliminates 100% of
//!    `Quot`/`QuotMk`/`QuotLift`/`QuotInd`/`QuotSound`/`FunExt` wrappers (0 `Builtin(Quot*)`
//!    nodes in `IrArena`; all `thm_*` slots erased to `IrId::ERASED`),
//! 3. Parallel `1T == 4T` deterministic `array_reduce` over 2,048 `PNCounterQ` and 2,048
//!    `MetricBagQ` elements matching closed-form arithmetic formulas bit-for-bit,
//! 4. 5 negative controls proving `glam-kernel` statically rejects leaking raw `pos` on
//!    `PNCounterQ`, raw `r0` on `GCounterQ`, raw `r2` on `MetricBagQ`, raw `adds` on
//!    `TwoPSetQ`, and quotienting a `:linear` CRDT handle, and
//! 5. Independent Lean 4.37.1 export via `export_resolved_object_to_lean` verifying every
//!    Quotient CRDT type, lifted operation, and kernel theorem exports cleanly!

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use glam_db::GlamDb;
use glam_eval::{EvalConfig, ObjectEvaluator, Value, std_eval_env};
use glam_kernel::{BuiltinId, IntKind};
use glam_obj::{
    CheckCache, IrId, IrNode, SlotPath, SpecNode, SpecStore, check_object, compile_object_to_ir,
    parse_tx_sexpr,
};
use glam_verify::export_resolved_object_to_lean;

fn glam_bin() -> &'static str {
    env!("CARGO_BIN_EXE_glam")
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn temp_home(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "glam_quot_crdt_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&p);
    p
}

fn run_glam(home: &Path, args: &[&str]) -> String {
    let out = Command::new(glam_bin())
        .arg("--home")
        .arg(home)
        .args(args)
        .output()
        .expect("spawn glam");
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        out.status.success(),
        "glam {args:?} failed ({:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    stdout
}

#[test]
fn stress_test_12_quotient_crdts_and_invariance() {
    let home = temp_home("crdts");
    let root = workspace_root();
    run_glam(&home, &["init"]);
    run_glam(&home, &["project", "new", "qcrdt"]);
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/quotient_crdt_stress.glam")
                .to_str()
                .unwrap(),
            "--into",
            "qcrdt/head",
        ],
    );

    // 1. QTT check succeeds with 0 unfulfilled abstracts!
    let chk = run_glam(&home, &["check", "qcrdt/head", "--json"]);
    assert!(chk.contains("\"unfulfilled_abstracts\":[]"), "{chk}");

    let db = GlamDb::open(&home).unwrap();
    let head = db.get_ref("qcrdt", "head").unwrap().unwrap().commit_hash;
    let (spec_cas, _) = db.resolve_cas_to_spec(&head).unwrap();
    let resolved = db.resolve_spec(&spec_cas).unwrap();
    let base_env = std_eval_env();

    // 2. Zero-overhead `ErasedIr`: 0 `Builtin(Quot*)` nodes & all `thm_*` erased to `IrId::ERASED`!
    let (arena, roots) =
        compile_object_to_ir(&resolved, &base_env).expect("compile quotient_crdt_stress to IR");
    for (idx, node) in arena.nodes.iter().enumerate() {
        if let IrNode::Builtin(b) = *node {
            assert!(
                !matches!(
                    b,
                    BuiltinId::Quot
                        | BuiltinId::QuotMk
                        | BuiltinId::QuotLift
                        | BuiltinId::QuotInd
                        | BuiltinId::QuotSound
                        | BuiltinId::FunExt
                        | BuiltinId::FunExtZero
                ),
                "Quotient/FunExt builtin {b:?} must be 100% erased from ErasedIr (node {idx})"
            );
        }
    }
    for thm in [
        "thm_pn_rep_collapse",
        "thm_pn_merge_comm",
        "thm_pn_merge_assoc",
        "thm_pn_merge_zero_left",
        "thm_pn_add_neg_cancel",
        "thm_g_swap",
        "thm_metric_rotate",
        "thm_metric_merge_comm",
        "thm_twop_tombstone_gc",
    ] {
        assert_eq!(
            roots[&SlotPath::single(thm)],
            IrId::ERASED,
            "theorem {thm} must erase to IrId::ERASED"
        );
    }

    // 3. Deterministic 1T == 4T parallel evaluation over 2,048 quotiented CRDTs!
    let ev_1t = ObjectEvaluator::new(
        resolved.clone(),
        EvalConfig {
            max_steps: 20_000_000,
            threads: 1,
            par_threshold: 64,
        },
    );
    let ev_4t = ObjectEvaluator::new(
        resolved.clone(),
        EvalConfig {
            max_steps: 20_000_000,
            threads: 4,
            par_threshold: 64,
        },
    );

    // `(100 - 30) + (17 - 5) + (8 - 20) = 70 + 12 - 12 = 70`
    assert_eq!(
        ev_1t
            .eval_slot(&SlotPath::single("demo_pn_group_ops"))
            .unwrap(),
        Value::Int(IntKind::U64, 70)
    );
    assert_eq!(
        ev_1t
            .eval_slot(&SlotPath::single("demo_reorder_invariance"))
            .unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        ev_1t
            .eval_slot(&SlotPath::single("demo_twop_visible"))
            .unwrap(),
        Value::Int(IntKind::U64, 0xf0)
    );

    // Closed-form sum for `i in 0..2048`:
    //   `pn_i = (5*i + 17) - (2*i + 3) = 3*i + 14`
    //   `sum = 3 * (2048 * 2047 / 2) + 14 * 2048 = 6_317_056`
    let expected_pn: u64 = (0..2048u64).map(|i| 3 * i + 14).sum();
    let pn_1t = ev_1t
        .eval_slot(&SlotPath::single("demo_par_pn_reduce"))
        .unwrap();
    let pn_4t = ev_4t
        .eval_slot(&SlotPath::single("demo_par_pn_reduce"))
        .unwrap();
    assert_eq!(pn_1t, Value::Int(IntKind::U64, expected_pn));
    assert_eq!(pn_4t, pn_1t, "PNCounterQ parallel reduce 1T == 4T");

    // Closed-form sum for `i in 0..2048`:
    //   `metric_i = i + (i + 1) + 2*i = 4*i + 1`
    let expected_metric: u64 = (0..2048u64).map(|i| 4 * i + 1).sum();
    let m_1t = ev_1t
        .eval_slot(&SlotPath::single("demo_par_metric_reduce"))
        .unwrap();
    let m_4t = ev_4t
        .eval_slot(&SlotPath::single("demo_par_metric_reduce"))
        .unwrap();
    assert_eq!(m_1t, Value::Int(IntKind::U64, expected_metric));
    assert_eq!(m_4t, m_1t, "MetricBagQ parallel reduce 1T == 4T");

    // 4. Negative controls: `glam-kernel` MUST reject every representation-leaking observer
    //    and any attempt to quotient a `:linear` resource!
    let base_src = fs::read_to_string(root.join("stdlib/quotient_crdt_stress.glam")).unwrap();
    let base_tx = parse_tx_sexpr(&base_src).unwrap();
    let mut store = SpecStore::new();
    let base_hash = store.insert(SpecNode {
        parents: vec![],
        clauses: base_tx.delta.clauses,
    });
    let mut cache = CheckCache::new();
    let negative_controls = [
        (
            "leak_pn_pos",
            r#"(:tx (:introduce bad_pos : (:pi (($q : PNCounterQ)) :U64) =
                 (:lam (($q : PNCounterQ))
                   (:quot.lift PNCounterRep PNEqv :U64
                     (:lam (($p : PNCounterRep)) (:proj $p pos))
                     (:lam ((~x : PNCounterRep) (~y : PNCounterRep) (~h : (PNEqv ~x ~y))) ~h)
                     $q))))"#,
        ),
        (
            "leak_gcounter_r0",
            r#"(:tx (:introduce bad_r0 : (:pi (($q : GCounterQ)) :U64) =
                 (:lam (($q : GCounterQ))
                   (:quot.lift GCounterRep GEqv :U64
                     (:lam (($g : GCounterRep)) (:proj $g r0))
                     (:lam ((~x : GCounterRep) (~y : GCounterRep) (~h : (GEqv ~x ~y))) ~h)
                     $q))))"#,
        ),
        (
            "leak_metric_r2",
            r#"(:tx (:introduce bad_r2 : (:pi (($q : MetricBagQ)) :U64) =
                 (:lam (($q : MetricBagQ))
                   (:quot.lift MetricRep MetricEqv :U64
                     (:lam (($m : MetricRep)) (:proj $m r2))
                     (:lam ((~x : MetricRep) (~y : MetricRep) (~h : (MetricEqv ~x ~y))) ~h)
                     $q))))"#,
        ),
        (
            "leak_twop_raw_adds",
            r#"(:tx (:introduce bad_adds : (:pi (($q : TwoPSetQ)) :U64) =
                 (:lam (($q : TwoPSetQ))
                   (:quot.lift TwoPSetRep TwoPSetEqv :U64
                     (:lam (($s : TwoPSetRep)) (:proj $s adds))
                     (:lam ((~x : TwoPSetRep) (~y : TwoPSetRep) (~h : (TwoPSetEqv ~x ~y))) ~h)
                     $q))))"#,
        ),
        (
            "quotient_linear_crdt",
            r#"(:tx (:data :linear LinDelta () (Mk ($ :U64)))
                    (:introduce bad_lin_q : (:Type 0) =
                      (:Quot LinDelta (:lam ((~a : LinDelta) (~b : LinDelta)) (:Eq :U64 0 0)))))"#,
        ),
    ];
    for (label, bad_src) in negative_controls {
        let tx = parse_tx_sexpr(bad_src).unwrap_or_else(|e| panic!("parse {label}: {e:?}"));
        let child = store.insert(SpecNode {
            parents: vec![glam_obj::ParentEdge::static_parent(base_hash.clone())],
            clauses: tx.delta.clauses,
        });
        assert!(
            check_object(&mut store, &mut cache, &base_env, child).is_err(),
            "negative control '{label}' MUST be statically rejected by glam-kernel"
        );
    }

    // 5. Lean 4.37.1 export check: every CRDT quotient type, lifted op, and theorem exports!
    let exp = export_resolved_object_to_lean(&resolved, "stdlib/quotient_crdt_stress");
    for must_export in [
        "PNCounterQ",
        "pn_value",
        "pn_neg",
        "pn_merge",
        "thm_pn_rep_collapse",
        "thm_pn_merge_comm",
        "thm_pn_merge_assoc",
        "thm_pn_merge_zero_left",
        "thm_pn_add_neg_cancel",
        "GCounterQ",
        "g_total",
        "thm_g_swap",
        "MetricBagQ",
        "metric_total",
        "metric_merge",
        "thm_metric_rotate",
        "thm_metric_merge_comm",
        "TwoPSetQ",
        "twop_visible",
        "thm_twop_tombstone_gc",
    ] {
        assert!(
            exp.exported_terms.iter().any(|s| s == must_export),
            "expected '{must_export}' in Lean 4 export; skipped={:?}",
            exp.skipped_slots
        );
    }
    assert!(exp.lean_source.contains("Glam.quot"));
    assert!(exp.lean_source.contains("Glam.quotLift"));
    assert!(exp.lean_source.contains("Glam.quotInd"));
    assert!(exp.lean_source.contains("Glam.quotSound"));
    assert!(exp.lean_source.contains("Glam.funExt"));
    if let Ok(dir) = std::env::var("GLAM_DUMP_LEAN_DIR") {
        let p = Path::new(&dir);
        fs::create_dir_all(p).unwrap();
        fs::write(p.join("quotient_crdt_stress.lean"), &exp.lean_source).unwrap();
    }

    let _ = fs::remove_dir_all(&home);
}
