//! Stressor 10 — Speculative `:speculate` (`DeltaBuilder` / `OverlayBuilder` / `Reversible`),
//! Scoped `ST` Local Mutables, Parallel CRDTs (`WriteOncePool` / `ArgMin`), `Cursor.split`
//! Propositional Hoare Splicing, Knaster-Tarski Branch Relaxation, and Bump-Arena Rewind +
//! Ping-Pong Loop Arena Reclamation (`stdlib/speculate_crdt_stress.glam`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use glam_db::GlamDb;
use glam_eval::{EvalConfig, ObjectEvaluator, Value};
use glam_obj::SlotPath;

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
        "glam_speculate_crdt_{tag}_{}_{}",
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
fn stress_test_10_speculate_st_crdts_relaxation_and_arenas() {
    let home = temp_home("spec_crdt");
    let root = workspace_root();
    run_glam(&home, &["init"]);
    run_glam(&home, &["project", "new", "logic"]);
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/logic.glam").to_str().unwrap(),
            "--into",
            "logic/head",
        ],
    );
    let logic_spec = run_glam(&home, &["query", "spec-hash", "logic/head"])
        .trim()
        .to_string();

    run_glam(&home, &["project", "new", "spec_crdt"]);
    let tmp_inh = home.join("inherit_logic.glam");
    fs::write(&tmp_inh, format!("(:tx (:add-parent @{logic_spec}))")).unwrap();
    run_glam(
        &home,
        &["tx", tmp_inh.to_str().unwrap(), "--into", "spec_crdt/head"],
    );
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/speculate_crdt_stress.glam")
                .to_str()
                .unwrap(),
            "--into",
            "spec_crdt/head",
        ],
    );

    // 1. QTT typecheck all substructural disciplines, CRDT laws, and `:speculate` expansions!
    let chk = run_glam(&home, &["check", "spec_crdt/head", "--json"]);
    assert!(chk.contains("\"status\":\"ok\""), "{chk}");

    // 2. Verify propositional Hoare splice VC (`vc_prologue_body_splice`) via CaDiCaL LRAT!
    let ver = run_glam(&home, &["verify", "spec_crdt/head", "--json"]);
    assert!(
        ver.contains("\"status\":\"verified\"") && ver.contains("\"solved\":1"),
        "{ver}"
    );

    let db = GlamDb::open(&home).unwrap();
    let head = db
        .get_ref("spec_crdt", "head")
        .unwrap()
        .unwrap()
        .commit_hash;
    let (spec_cas, _) = db.resolve_cas_to_spec(&head).unwrap();
    let resolved = db.resolve_spec(&spec_cas).unwrap();

    // 3. Verify `DeltaBuilder` + `:speculate` + `O(1)` bump-arena rewind!
    let ev_rewind = ObjectEvaluator::new(resolved.clone(), EvalConfig::default());
    let delta_bytes = ev_rewind
        .eval_slot(&SlotPath::single("demo_speculate_delta"))
        .unwrap();
    assert_eq!(delta_bytes, Value::bytes(vec![0xAA, 0x11, 0x22]));
    let st_rewind = ev_rewind.arena_stats();
    assert!(
        st_rewind.backtrack_rewinds >= 1 && st_rewind.nodes_reclaimed_on_rewind >= 3,
        "failed speculative branch must trigger O(1) bump-arena rewind: {st_rewind:?}"
    );

    // 4. Verify `OverlayBuilder` (510 + par_check(10+70=80) = 590), `Reversible` (36),
    //    `ST` local mutables (sum 0^2..15^2 = 1240), and `Cursor.split` Hoare splice!
    assert_eq!(
        ev_rewind
            .eval_slot(&SlotPath::single("demo_speculate_overlay"))
            .unwrap()
            .as_u64(),
        Some(590)
    );
    assert_eq!(
        ev_rewind
            .eval_slot(&SlotPath::single("demo_reversible_rollback"))
            .unwrap()
            .as_u64(),
        Some(36)
    );
    assert_eq!(
        ev_rewind
            .eval_slot(&SlotPath::single("demo_st_local_mutables"))
            .unwrap()
            .as_u64(),
        Some(1240)
    );
    assert_eq!(
        ev_rewind
            .eval_slot(&SlotPath::single("demo_cursor_split_splice"))
            .unwrap(),
        Value::bytes(vec![0x13, 0x01, 0x01, 0xfe, 0x13, 0x05, 0xa5, 0x02])
    );

    // 5. Verify 2,000-step ping-pong loop arena bounds `peak_live_nodes` to `O(live_state)`!
    let ev_pp = ObjectEvaluator::new(resolved.clone(), EvalConfig::default());
    let pp_sum = ev_pp
        .eval_slot(&SlotPath::single("demo_ping_pong_2000"))
        .unwrap()
        .as_u64();
    assert_eq!(pp_sum, Some(2000 * 1999 / 2));
    let st_pp = ev_pp.arena_stats();
    assert!(
        st_pp.ping_pong_swaps == 2000
            && st_pp.total_symbolic_allocs >= 8000
            && st_pp.nodes_reclaimed_on_ping_pong >= 6000
            && st_pp.peak_live_nodes < 64,
        "ping-pong loop arena must keep peak live nodes O(live_state): {st_pp:?}"
    );

    // 6. Verify bit-identical 1T vs 4T parallel CRDTs (`WriteOncePool4`, `ArgMin`) &
    //    Knaster-Tarski monotone branch relaxation (`iterate_until` + Blelloch `array_scan`)!
    let ev_1t = ObjectEvaluator::new(
        resolved.clone(),
        EvalConfig {
            threads: 1,
            par_threshold: 4,
            ..Default::default()
        },
    );
    let ev_4t = ObjectEvaluator::new(
        resolved,
        EvalConfig {
            threads: 4,
            par_threshold: 4,
            ..Default::default()
        },
    );
    for (slot, expected) in [
        ("demo_par_pool_dedup", 460u64),
        ("demo_par_argmin", 5005u64),
        ("demo_knaster_tarski_relax", 328u64),
    ] {
        let v1 = ev_1t.eval_slot(&SlotPath::single(slot)).unwrap();
        let v4 = ev_4t.eval_slot(&SlotPath::single(slot)).unwrap();
        assert_eq!(v1, v4, "1T vs 4T mismatch on {slot}!");
        assert_eq!(v1.as_u64(), Some(expected), "unexpected value for {slot}");
    }

    // 7. Kill ALL 6/6 genuine scoped QTT + LRAT law mutants!
    let mrep = run_glam(
        &home,
        &["mutate", "spec_crdt/head", "--timeout-ms", "5000", "--json"],
    );
    assert!(
        mrep.contains("\"killed\":6")
            && mrep.contains("\"survived\":0")
            && !mrep.contains("ExcessParentDepth"),
        "expected 6/6 genuine Speculate/ST/CRDT/Splice mutants killed: {mrep}"
    );

    let _ = fs::remove_dir_all(&home);
}
