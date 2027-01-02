//! Phase T5 Stressor 11 (`gadt_compiler_stress`):
//! One GADT typed expression DSL (`stdlib/gadt_compiler_stress.glam`) tested end-to-end across:
//! 1. Direct QTT-typed GADT interpretation (`eval_ast`),
//! 2. Phase T4 assembly-time partial evaluation (`compile_and_specialize_slot` over `ErasedIr`),
//!    verifying `0` `Match`/`Rec`/`Ctor`/`StaticRef(Ctor)`/`Slot` residual nodes, bit-exact parity
//!    with the interpreter across diverse `(x, y)` inputs, and >3x step reduction,
//! 3. Symbolic `QF_ABV` Hoare equivalence verification (`glam verify`) proving the recursive
//!    RV64I/RV64M compiler matches `sym_eval` for ALL 2^128 64-bit inputs `(a0, a1)` + stack
//!    balance/alignment via LRAT,
//! 4. Mutation testing (`glam mutate`) killing 4/4 scoped compiler law mutants, and
//! 5. Real RV64I Linux ELF64 extraction (`glam extract`), `readelf -h -l` verification, and
//!    live execution under `/usr/bin/qemu-riscv64` across both `poly_ast` branches (`x < y` and
//!    `x >= y`) AND `arith_ast` via 1-slot downstream `glam tx` overrides!

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use glam_db::GlamDb;
use glam_eval::{EvalConfig, ObjectEvaluator, Value, std_eval_env};
use glam_kernel::IntKind;
use glam_obj::{DEFAULT_SPECIALIZE_FUEL, SlotPath, compile_and_specialize_slot};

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
        "glam_gadt_compiler_{tag}_{}_{}",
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

fn run_qemu_riscv64(exe: &Path) -> i32 {
    let mut perms = fs::metadata(exe).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(exe, perms).unwrap();
    let out = Command::new("qemu-riscv64")
        .arg(exe)
        .output()
        .expect("spawn qemu-riscv64");
    out.status
        .code()
        .expect("qemu-riscv64 exited without status code")
}

#[test]
fn stress_test_11_gadt_compiler_staging_and_rv64i() {
    let home = temp_home("rv64");
    let root = workspace_root();
    run_glam(&home, &["init"]);

    // 1. Author `std/logic` -> `std/elf64` -> `gadt_compiler_stress`!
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

    run_glam(&home, &["project", "new", "elf64"]);
    let add_logic = format!("(:add-parent @{logic_spec})");
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "elf64/head",
            "-e",
            &add_logic,
            "-m",
            "inherit logic",
        ],
    );
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/elf64.glam").to_str().unwrap(),
            "--into",
            "elf64/head",
        ],
    );
    let elf_spec = run_glam(&home, &["query", "spec-hash", "elf64/head"])
        .trim()
        .to_string();

    run_glam(&home, &["project", "new", "gadt_comp"]);
    let add_elf = format!("(:add-parent @{elf_spec})");
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "gadt_comp/head",
            "-e",
            &add_elf,
            "-m",
            "inherit elf64",
        ],
    );
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/gadt_compiler_stress.glam")
                .to_str()
                .unwrap(),
            "--into",
            "gadt_comp/head",
        ],
    );

    // 2. QTT check + symbolic Hoare verification + 4/4 scoped compiler law mutants killed!
    let chk = run_glam(&home, &["check", "gadt_comp/head", "--json"]);
    assert!(chk.contains("\"unfulfilled_abstracts\":[]"), "{chk}");

    let ver = run_glam(&home, &["verify", "gadt_comp/head", "--json"]);
    assert!(ver.contains("\"status\":\"verified\""), "{ver}");
    assert!(ver.contains("symbolic-qfabv-gadt-rv64i"), "{ver}");

    let mut_out = run_glam(
        &home,
        &["mutate", "gadt_comp/head", "--timeout-ms", "2000", "--json"],
    );
    assert!(
        mut_out.contains("\"killed\":4") && mut_out.contains("\"survived\":0"),
        "expected 4/4 scoped compiler law mutants killed:\n{mut_out}"
    );

    // 3. Phase T4 assembly-time partial evaluation over `ErasedIr` (+ static `coeff_table` folding)
    let db = GlamDb::open(&home).unwrap();
    let head = db
        .get_ref("gadt_comp", "head")
        .unwrap()
        .unwrap()
        .commit_hash;
    let (spec_cas, _) = db.resolve_cas_to_spec(&head).unwrap();
    let resolved = db.resolve_spec(&spec_cas).unwrap();
    let base_env = std_eval_env();

    for slot_name in ["run_poly", "run_poly_staged", "run_arith"] {
        let (spec_arena, spec_root, stats) = compile_and_specialize_slot(
            &resolved,
            &base_env,
            &SlotPath::single(slot_name),
            DEFAULT_SPECIALIZE_FUEL,
        )
        .unwrap_or_else(|e| panic!("specialize {slot_name}: {e:?}"));
        assert_eq!(stats.residual_matches, 0, "{slot_name}: {stats:?}");
        assert_eq!(stats.residual_recs, 0, "{slot_name}: {stats:?}");
        assert_eq!(stats.residual_ctors, 0, "{slot_name}: {stats:?}");
        assert_eq!(stats.residual_static_ctors, 0, "{slot_name}: {stats:?}");
        assert_eq!(stats.residual_slots, 0, "{slot_name}: {stats:?}");
        if slot_name == "run_arith" {
            assert_eq!(stats.residual_ifs, 0, "run_arith has 0 branches: {stats:?}");
        } else {
            assert_eq!(
                stats.residual_ifs, 1,
                "{slot_name} has 1 runtime If: {stats:?}"
            );
        }

        let ev = ObjectEvaluator::new(resolved.clone(), EvalConfig::default());
        for (x, y) in [
            (5u64, 12u64),
            (14, 12),
            (0, 1),
            (1, 0),
            (7, 7),
            (25, 40),
            (100, 33),
        ] {
            let expected = if slot_name == "run_arith" {
                x.wrapping_mul(3)
                    .wrapping_add(y)
                    .wrapping_sub(5)
                    .wrapping_add(x.wrapping_add(23))
            } else if x < y {
                x.wrapping_mul(3).wrapping_add(y).wrapping_add(11)
            } else {
                x.wrapping_mul(7).wrapping_sub(y).wrapping_add(17)
            };
            let s0 = ev.steps_executed();
            let interp_val = ev
                .eval_slot_apply(
                    &SlotPath::single(slot_name),
                    vec![Value::Int(IntKind::U64, x), Value::Int(IntKind::U64, y)],
                )
                .unwrap();
            let interp_steps = ev.steps_executed() - s0;

            let s1 = ev.steps_executed();
            let spec_val = ev
                .eval_ir_apply(
                    spec_arena.clone(),
                    spec_root,
                    vec![Value::Int(IntKind::U64, x), Value::Int(IntKind::U64, y)],
                )
                .unwrap();
            let spec_steps = ev.steps_executed() - s1;

            assert_eq!(interp_val, Value::Int(IntKind::U64, expected));
            assert_eq!(spec_val, interp_val);
            assert!(
                spec_steps * 3 < interp_steps,
                "{slot_name}({x},{y}): specialized ({spec_steps}) must be >3x faster than interpreter ({interp_steps})"
            );
        }
    }

    // 4. Extract real RV64I Linux ELF64 for `poly_ast` on `(5, 12)` (then-branch => 38),
    //    validate with `readelf`, and EXECUTE under `qemu-riscv64`!
    let dist1 = home.join("dist_poly_then");
    run_glam(
        &home,
        &["extract", "gadt_comp/head", "-o", dist1.to_str().unwrap()],
    );
    let exe1 = dist1.join("bin/gadt_eval_rv64");
    assert!(exe1.exists());
    let re = Command::new("readelf")
        .args(["-h", "-l", exe1.to_str().unwrap()])
        .output()
        .expect("run readelf");
    assert!(re.status.success());
    let re_txt = String::from_utf8_lossy(&re.stdout);
    assert!(re_txt.contains("ELF64"), "{re_txt}");
    assert!(re_txt.contains("RISC-V"), "{re_txt}");
    assert!(re_txt.contains("R E"), "strict W^X segment:\n{re_txt}");
    assert_eq!(
        run_qemu_riscv64(&exe1),
        38,
        "RV64I ELF64 poly_ast(5, 12) must exit 38 (matching GADT interpreter & specialized IR!)"
    );

    // 5. 1-slot override `app.arg_x = 14i32` => `poly_ast(14, 12)` (else-branch => 103)!
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "gadt_comp/head",
            "-e",
            "(:override app.arg_x = 14i32)",
            "-m",
            "switch to else-branch (14 >= 12)",
        ],
    );
    let dist2 = home.join("dist_poly_else");
    run_glam(
        &home,
        &["extract", "gadt_comp/head", "-o", dist2.to_str().unwrap()],
    );
    assert_eq!(
        run_qemu_riscv64(&dist2.join("bin/gadt_eval_rv64")),
        103,
        "RV64I ELF64 poly_ast(14, 12) must exit 103!"
    );

    // 6. 1-slot override `app.use_poly = :false` => symbolically verified `arith_ast(14, 12)` (= 86)!
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "gadt_comp/head",
            "-e",
            "(:override app.use_poly = :false)",
            "-m",
            "select verified arith_ast",
        ],
    );
    let dist3 = home.join("dist_arith");
    run_glam(
        &home,
        &["extract", "gadt_comp/head", "-o", dist3.to_str().unwrap()],
    );
    assert_eq!(
        run_qemu_riscv64(&dist3.join("bin/gadt_eval_rv64")),
        86,
        "RV64I ELF64 arith_ast(14, 12) must exit 86!"
    );

    // 7. `R1V-S4-06` negative checks:
    //    (a) `LitU64 3000` overflows RV64I signed 12-bit `addi` immediate -> MUST fail verify!
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "gadt_comp/head",
            "-e",
            "(:override arith_ast = (:ctor Ast.LitU64 3000))",
            "-m",
            "override arith_ast with out-of-range imm12 literal 3000",
        ],
    );
    let out_imm12 = Command::new(glam_bin())
        .arg("--home")
        .arg(&home)
        .args(["verify", "gadt_comp/head", "--json"])
        .output()
        .expect("spawn glam verify");
    assert!(
        !out_imm12.status.success(),
        "R1V-S4-06: LitU64 3000 must fail lit_u64_fits_imm12 VC"
    );

    //    (b) `IfE` (branching `poly_ast`) MUST fail straight-line verification (`straight_line_only_if_unverified`)!
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "gadt_comp/head",
            "-e",
            "(:override arith_ast = poly_ast)",
            "-m",
            "override arith_ast with branching poly_ast",
        ],
    );
    let out_if = Command::new(glam_bin())
        .arg("--home")
        .arg(&home)
        .args(["verify", "gadt_comp/head", "--json"])
        .output()
        .expect("spawn glam verify");
    assert!(
        !out_if.status.success(),
        "R1V-S4-06: branching IfE AST must fail straight-line verification instead of falsely verifying!"
    );

    let _ = fs::remove_dir_all(&home);
}
