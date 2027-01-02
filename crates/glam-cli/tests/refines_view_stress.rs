//! Stressor 6 — Generalized Operational Data Refinement (`Refines Rep Spec` — AoS <-> SoA <-> Bit-Packed):
//! - Kernel-checked `0`-erased commuting diagrams for item-level `get`/`set`, column-level `shift_imms`,
//!   and downstream `:extend SoA3` fused column ops (discharged via Abelian `def_eq`).
//! - Universal `2^32` CaDiCaL LRAT proofs for bit-packed `PackedWord` field roundtrips & non-interference.
//! - One second-class `InsnStreamView` trait bundle executed identically across AoS, SoA (unboxed `I32`
//!   column), and Bit-Packed `U32` streams on both 1T and 4T parallel evaluation.
//! - 6/6 scoped QTT + LRAT law mutants killed!

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use glam_db::GlamDb;
use glam_eval::{EvalConfig, ObjectEvaluator};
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
        "glam_refines_stress_{tag}_{}_{}",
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
fn stress_test_7_refines_aos_soa_and_packed_views() {
    let home = temp_home("refines");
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

    run_glam(&home, &["project", "new", "views"]);
    let inherit_tx = format!("(:tx (:add-parent @{logic_spec}))");
    let tmp_tx = home.join("inherit_logic.glam");
    fs::write(&tmp_tx, inherit_tx).unwrap();
    run_glam(
        &home,
        &["tx", tmp_tx.to_str().unwrap(), "--into", "views/head"],
    );
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/refines_view_stress.glam")
                .to_str()
                .unwrap(),
            "--into",
            "views/head",
        ],
    );

    // 1. QTT typecheck all symbolic AoS<->SoA commuting theorems, Abelian fusion law, and 3 views!
    let chk = run_glam(&home, &["check", "views/head", "--json"]);
    assert!(chk.contains("\"status\":\"ok\""), "{chk}");

    // 2. Verify all 3 universal 2^32 LRAT bit-packing VCs!
    let ver = run_glam(&home, &["verify", "views/head", "--json"]);
    assert!(
        ver.contains("\"status\":\"verified\"") && ver.contains("\"solved\":3"),
        "{ver}"
    );

    // 3. Evaluate all 3 views via `ObjectEvaluator` on 1T vs 4T -> MUST be 100% bit-identical!
    let db = GlamDb::open(&home).unwrap();
    let head = db.get_ref("views", "head").unwrap().unwrap().commit_hash;
    let (spec_cas, _) = db.resolve_cas_to_spec(&head).unwrap();
    let resolved = db.resolve_spec(&spec_cas).unwrap();

    let ev_1t = ObjectEvaluator::new(
        resolved.clone(),
        EvalConfig {
            threads: 1,
            par_threshold: 8,
            ..Default::default()
        },
    );
    let ev_4t = ObjectEvaluator::new(
        resolved,
        EvalConfig {
            threads: 4,
            par_threshold: 8,
            ..Default::default()
        },
    );

    let aos_1 = ev_1t
        .eval_slot(&SlotPath::single("demo_aos_checksum"))
        .unwrap();
    let soa_1 = ev_1t
        .eval_slot(&SlotPath::single("demo_soa_checksum"))
        .unwrap();
    let pck_1 = ev_1t
        .eval_slot(&SlotPath::single("demo_packed_checksum"))
        .unwrap();
    let aos_4 = ev_4t
        .eval_slot(&SlotPath::single("demo_aos_checksum"))
        .unwrap();
    let soa_4 = ev_4t
        .eval_slot(&SlotPath::single("demo_soa_checksum"))
        .unwrap();
    let pck_4 = ev_4t
        .eval_slot(&SlotPath::single("demo_packed_checksum"))
        .unwrap();

    assert_eq!(aos_1, soa_1, "AoS and SoA views must agree bit-for-bit!");
    assert_eq!(
        aos_1, pck_1,
        "AoS and Bit-Packed views must agree bit-for-bit!"
    );
    assert_eq!(aos_1, aos_4, "1T vs 4T AoS must match bit-for-bit!");
    assert_eq!(soa_1, soa_4, "1T vs 4T SoA must match bit-for-bit!");
    assert_eq!(pck_1, pck_4, "1T vs 4T Packed must match bit-for-bit!");
    // Exact mathematical checksum check:
    //   orig imms[i] = 4*i - 100, shifted by +16 => 4*i - 84, sum_{i=0..63} = 4*2016 - 64*84 = 2688.
    //   index 7 was 4*7 - 84 = -56, replaced with -32 => delta = +24 => sum = 2712.
    //   checksum = rd(10)*1_000_000 + rs1(11)*10_000 + (2712 + 10_000) = 10_122_712!
    assert_eq!(aos_1.as_u64(), Some(10_122_712));

    // 3b. End-to-end Phase F1 FlatSlab verification: `sample_spec : (:Array 64 InsnRec)`
    //     where `InsnRec` is `(op: U8, rd: U8, rs1: U8, imm: I32)` MUST pack into a
    //     64 * 7 = 448 B contiguous FlatSlab with tag_bytes = 0 and 0 symbolic nodes!
    let spec_arr = ev_1t
        .eval_slot(&SlotPath::single("sample_spec"))
        .expect("eval sample_spec");
    assert_eq!(
        glam_eval::arena::symbolic_node_count(&spec_arr),
        0,
        "AoS InsnRec array must pack into FlatSlab with 0 symbolic heap nodes"
    );
    match spec_arr.into_array().as_deref() {
        Some(glam_eval::ArrayBuf::Flat(slab)) => {
            assert_eq!(slab.len, 64);
            assert_eq!(slab.codec.stride(), 7);
            assert_eq!(slab.data.len(), 64 * 7);
        }
        other => panic!("expected FlatSlab for Array 64 InsnRec, got {other:?}"),
    }

    // 4. Kill ALL 6/6 scoped QTT + LRAT law mutants!
    let mrep = run_glam(
        &home,
        &["mutate", "views/head", "--timeout-ms", "5000", "--json"],
    );
    assert!(
        mrep.contains("\"killed\":6")
            && mrep.contains("\"survived\":0")
            && !mrep.contains("ExcessParentDepth"),
        "expected 6/6 genuine Refines AoS/SoA/Packed mutants killed: {mrep}"
    );

    let _ = fs::remove_dir_all(&home);
}
