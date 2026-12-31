//! Stressor 5 — Ranged Integers (`Range` / `Fin`) & Zero-Cost `IsFlat` Refinements
//! (`stdlib/ranged_int_stress.glam`):
//! - Verifies parameterized zero-cost `:alias` types (`RangeU8`, `RangeI32`, `Fin n`,
//!   `Reg5 = U8[0..31]`, `Imm12 = I32[-2048..2047]`, `Funct3 = U8[0..7]`).
//! - Verifies `IsFlat` fixed-stride GPU/JIT layout proofs on `Reg5`, `Imm12`, `Fin 8`,
//!   and flat RV64I `ITypeInsn` struct `{ rd: Reg5, rs1: Reg5, funct3: Funct3, imm: Imm12 }`.
//! - Verifies `(:auto ...)` / `:_` synthesis automatically discharges concrete range bounds
//!   via `(:refl :Bool :true)` in `O(1)` inside `glam-kernel` and rejects out-of-range values.
//! - Verifies `Fin 4` compile-time bounds-checked `array_get` and bit-exact RV64I I-type
//!   instruction encoding (`0xff01_0113`, `0x7ff5_8513`, `0x8000_0f93`).
//! - Verifies runtime proof erasure on `Reg5` (`Pair(Int(U8, 2), Erased)`).
//! - Kills 6/6 scoped mutants (5 QTT range/Fin/IsFlat mutants + 1 VC encoding mutant).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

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
        "glam_ranged_stress_{tag}_{}_{}",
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
fn stress_test_5_ranged_integers_and_fin() {
    let home = temp_home("ranged");
    let root = workspace_root();
    run_glam(&home, &["init"]);

    // 1. Load `stdlib/logic.glam` and inherit into `ranged` using canonical `@blake3-256:<hex>`
    run_glam(&home, &["project", "new", "std_logic"]);
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/logic.glam").to_str().unwrap(),
            "--into",
            "std_logic/head",
        ],
    );
    let logic_spec = run_glam(&home, &["query", "spec-hash", "std_logic/head"])
        .trim()
        .to_string();

    run_glam(&home, &["project", "new", "ranged"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "ranged/head",
            "-e",
            &format!("(:add-parent @{logic_spec})"),
            "-m",
            "inherit std/logic",
        ],
    );
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/ranged_int_stress.glam").to_str().unwrap(),
            "--into",
            "ranged/head",
        ],
    );

    // 2. QTT typecheck & typed VC proof check!
    let chk = run_glam(&home, &["check", "ranged/head", "--json"]);
    assert!(chk.contains("\"unfulfilled_abstracts\":[]"), "{chk}");
    let ver = run_glam(&home, &["verify", "ranged/head", "--json"]);
    assert!(ver.contains("\"status\":\"verified\""), "{ver}");

    // 3. Evaluate exact bit-exact RV64I I-type encodings fetched via `Fin 4` `array_get`!
    // 0xff01_0113 = 4278255891, 0x7ff5_8513 = 2146796819, 0x8000_0f93 = 2147487635
    let w0 = run_glam(&home, &["eval", "ranged/head", "rv64.lut_word_0"]);
    assert!(w0.contains("4278255891"), "expected 0xff010113: {w0}");
    let w1 = run_glam(&home, &["eval", "ranged/head", "rv64.lut_word_1"]);
    assert!(w1.contains("2146796819"), "expected 0x7ff58513: {w1}");
    let w2 = run_glam(&home, &["eval", "ranged/head", "rv64.lut_word_2"]);
    assert!(w2.contains("2147487635"), "expected 0x80000f93: {w2}");

    // Verify proof component of `Reg5` is `0`-erased at runtime (`(2, <erased>)`)!
    let sp_val = run_glam(&home, &["eval", "ranged/head", "rv64.x_sp"]);
    assert!(
        sp_val.contains("(2, <erased>)"),
        "expected runtime proof erasure on Reg5: {sp_val}"
    );

    // 4. Kill 6/6 scoped mutants (5 QTT range/Fin/IsFlat mutants + 1 VC shift mutant)!
    let mrep = run_glam(
        &home,
        &["mutate", "ranged/head", "--timeout-ms", "4000", "--json"],
    );
    assert!(
        mrep.contains("\"killed\":6") && mrep.contains("\"survived\":0"),
        "expected 6/6 range/Fin/codec mutants killed: {mrep}"
    );

    // 5. Verify symbolic Abelian `Fin (a + b) -> Fin (b + a)` works on composite CLI override!
    let comm_out = run_glam(
        &home,
        &[
            "-p",
            "ranged",
            "-p",
            "(:introduce test_fin_comm : :U64 = (:let ($f : (Fin (:u64.add.wrap 2 3))) (:auto fin.mk 3) (:auto fin.val (fin.cast_comm 2 3 $f))))",
            "eval",
            "test_fin_comm",
        ],
    );
    assert!(
        comm_out.contains("= 3 "),
        "expected Fin (2+3) -> Fin (3+2) = 3: {comm_out}"
    );

    let _ = fs::remove_dir_all(&home);
}
