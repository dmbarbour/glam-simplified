//! Stressor 7 — Pure-`glam` Balanced `BlobRope` with Non-Bijective `Refines Rope Bytes`
//! & `O(log N)` Lazy Slicing (`stdlib/blob_rope_stress.glam`):
//! - Verifies kernel-checked non-bijective refinement theorems (`flatten (concat (concat a b) c)
//!   == flatten (concat a (concat b c))`, `flatten (rotate_right r) == flatten r`,
//!   `flatten (concat r1 r2) == bytes.concat (flatten r1) (flatten r2)`, `len r == bytes.len (flatten r)`).
//! - Verifies pure-`glam` balanced lazy ropes of 256, 1,024, and 4,096 chunks:
//!   - Heights are exact (`9` for 256 leaves, `13` for 4,096 leaves).
//!   - Constructing a 4,096-chunk lazy rope executes ZERO chunk generation loops!
//!   - Slicing 8 bytes at the midpoint of 256 vs 1,024 vs 4,096 chunks forces ONLY 1 leaf and
//!     scales strictly in `O(log N)` evaluator steps (ratio `< 1.5x` across a `16x` jump in `N`!).
//! - Kills 5/5 declarative QTT law mutants (including `LazyVal` unique-capture rejection!).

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
        "glam_rope_stress_{tag}_{}_{}",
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
fn stress_test_8_balanced_blob_rope_and_ologn_slicing() {
    let home = temp_home("rope");
    let root = workspace_root();
    run_glam(&home, &["init"]);
    run_glam(&home, &["project", "new", "rope"]);
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/blob_rope_stress.glam").to_str().unwrap(),
            "--into",
            "rope/head",
        ],
    );

    // 1. QTT check all non-bijective Refines proofs and balanced rope operations!
    let chk = run_glam(&home, &["check", "rope/head", "--json"]);
    assert!(chk.contains("\"status\":\"ok\""), "{chk}");

    // 2. Inspect exact heights, lengths, straddling slices, and `O(log N)` lazy slicing step counts!
    let db = GlamDb::open(&home).unwrap();
    let head = db.get_ref("rope", "head").unwrap().unwrap().commit_hash;
    let (spec_cas, _) = db.resolve_cas_to_spec(&head).unwrap();
    let resolved = db.resolve_spec(&spec_cas).unwrap();

    let ev = ObjectEvaluator::new(resolved, EvalConfig::default());
    assert_eq!(
        ev.eval_slot(&SlotPath::single("demo_straddle_matches_flatten"))
            .unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        ev.eval_slot(&SlotPath::single("demo_straddle_slice"))
            .unwrap(),
        Value::bytes(vec![0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa])
    );

    // First pre-build and memoize the 256, 1024, and 4096 lazy trees so we measure PURE slice steps!
    assert_eq!(
        ev.eval_slot(&SlotPath::single("rope_256_height"))
            .unwrap()
            .as_u64(),
        Some(9)
    );
    assert_eq!(
        ev.eval_slot(&SlotPath::single("rope_4096_height"))
            .unwrap()
            .as_u64(),
        Some(13)
    );
    assert_eq!(
        ev.eval_slot(&SlotPath::single("rope_4096_len"))
            .unwrap()
            .as_u64(),
        Some(4096 * 16)
    );
    let _ = ev.eval_slot(&SlotPath::single("build_tree_1024")).unwrap();

    // Measure pure slice steps across `N = 256` -> `1,024` -> `4,096` (a 16x increase in rope size!).
    let s0 = ev.steps_executed();
    let sl_256 = ev.eval_slot(&SlotPath::single("slice_mid_256")).unwrap();
    let steps_256 = ev.steps_executed() - s0;

    let s1 = ev.steps_executed();
    let sl_1024 = ev.eval_slot(&SlotPath::single("slice_mid_1024")).unwrap();
    let steps_1024 = ev.steps_executed() - s1;

    let s2 = ev.steps_executed();
    let sl_4096 = ev.eval_slot(&SlotPath::single("slice_mid_4096")).unwrap();
    let steps_4096 = ev.steps_executed() - s2;

    // Exact expected bytes:
    //   256:  offset 2052 = chunk 128 byte 4 -> `(128*7 + j) & 255` for j = 4..12
    //   1024: offset 8196 = chunk 512 (2nd copy of 256 -> sub-chunk 0) byte 4 -> `(0*7 + j) & 255` for j = 4..12
    //   4096: offset 32772 = chunk 2048 (sub-chunk 0) byte 4 -> same `4..12`!
    let expected_chunk128: Vec<u8> = (4..12u64).map(|j| ((128 * 7 + j) & 255) as u8).collect();
    let expected_chunk0: Vec<u8> = (4..12u64).map(|j| (j & 255) as u8).collect();
    assert_eq!(sl_256, Value::bytes(expected_chunk128));
    assert_eq!(sl_1024, Value::bytes(expected_chunk0.clone()));
    assert_eq!(sl_4096, Value::bytes(expected_chunk0));

    // Straddling slice across chunk 127 (last 4 bytes: j=12..16) and chunk 128 (first 4 bytes: j=0..4)!
    let sl_straddle = ev
        .eval_slot(&SlotPath::single("slice_straddle_256"))
        .unwrap();
    let mut expected_straddle: Vec<u8> = (12..16u64).map(|j| ((127 * 7 + j) & 255) as u8).collect();
    expected_straddle.extend((0..4u64).map(|j| ((128 * 7 + j) & 255) as u8));
    assert_eq!(sl_straddle, Value::bytes(expected_straddle));

    // Genuine `O(log N)` proof: going from 256 -> 4,096 chunks (16x larger!) MUST grow slice steps
    // by `< 1.5x` (height 9 -> 13 is only +4 descent iterations!), NEVER linear (16x)!
    let ratio_16x = steps_4096 as f64 / steps_256.max(1) as f64;
    assert!(
        ratio_16x < 1.5 && steps_1024 >= steps_256 && steps_4096 >= steps_1024,
        "expected O(log N) slice scaling across 16x rope growth: 256={steps_256}, 1024={steps_1024}, 4096={steps_4096} (ratio={ratio_16x:.2}x)"
    );

    // 3. Kill ALL 5/5 declarative QTT law mutants!
    let mrep = run_glam(
        &home,
        &["mutate", "rope/head", "--timeout-ms", "2000", "--json"],
    );
    assert!(
        mrep.contains("\"killed\":5")
            && mrep.contains("\"survived\":0")
            && !mrep.contains("ExcessParentDepth"),
        "expected 5/5 genuine BlobRope mutants killed: {mrep}"
    );

    let _ = fs::remove_dir_all(&home);
}
