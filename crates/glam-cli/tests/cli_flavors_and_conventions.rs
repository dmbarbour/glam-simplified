//! Integration tests for Phase 4.5a:
//! - Top-level `asm.result` default extraction target + `--target <slot>` override
//! - Dedicated `conf.*` configuration namespace (CLI macros & viewer settings)
//! - Crypto-agile `@<alg>:<hex>` surface spec hashes (requiring explicit algorithm tag)
//! - Uniform composable multi-layer `-p` and `-u` CLI specifiers:
//!   local refs, `@blake3-256:<hex>`, inline `(...)` & `glam:(...)`,
//!   local `.glam` files, and live HTTP `http://.../v1/refs/<proj>/<ref>` URLs,
//!   producing anonymous cached C3 composites without mutating any named `refs`.

use std::fs;
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static FLAVOR_SEQ: AtomicU64 = AtomicU64::new(0);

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

fn temp_dir(label: &str) -> PathBuf {
    let n = FLAVOR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("glam_flavors_{label}_{}_{}", std::process::id(), n));
    let _ = fs::remove_dir_all(&dir);
    dir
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
        "glam {:?} failed (code {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        args,
        out.status.code()
    );
    stdout
}

fn run_glam_fail(home: &Path, args: &[&str]) -> String {
    let out = Command::new(glam_bin())
        .arg("--home")
        .arg(home)
        .args(args)
        .output()
        .expect("spawn glam");
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        !out.status.success(),
        "glam {:?} unexpectedly succeeded!\nstdout:\n{stdout}\nstderr:\n{stderr}",
        args
    );
    stderr
}

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn composable_cli_flavors_asm_result_target_and_conf_namespace() {
    let root = workspace_root();
    let home = temp_dir("flavors");
    let out_a = temp_dir("out_inline");
    let out_b = temp_dir("out_target");
    let file_dir = temp_dir("glam_files");
    fs::create_dir_all(&file_dir).unwrap();

    run_glam(&home, &["seed-demo"]);

    // =========================================================================
    // 1. Seed pure-glam x86-64 ELF64 using canonical `@blake3-256:<hex>` parent refs!
    // =========================================================================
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
    let logic_sh = run_glam(&home, &["query", "spec-hash", "logic/head"])
        .trim()
        .to_string();
    assert!(
        logic_sh.starts_with("blake3-256:"),
        "spec-hash must include canonical algorithm tag: {logic_sh}"
    );
    let logic_bare_hex = logic_sh.strip_prefix("blake3-256:").unwrap();

    // Bare `@<hex>` and shorthand `@b3:<hex>` MUST be rejected in both `tx` and `-p`!
    run_glam(&home, &["project", "new", "elf64"]);
    run_glam_fail(
        &home,
        &[
            "tx",
            "--into",
            "elf64/head",
            "-e",
            &format!("(:add-parent @{logic_bare_hex})"),
        ],
    );
    run_glam_fail(
        &home,
        &[
            "tx",
            "--into",
            "elf64/head",
            "-e",
            &format!("(:add-parent @b3:{logic_bare_hex})"),
        ],
    );
    run_glam_fail(&home, &["-p", &format!("@{logic_bare_hex}"), "check"]);
    run_glam_fail(&home, &["-p", &format!("@b3:{logic_bare_hex}"), "check"]);

    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "elf64/head",
            "-e",
            &format!("(:add-parent @{logic_sh})"),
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
    let elf_sh = run_glam(&home, &["query", "spec-hash", "elf64/head"])
        .trim()
        .to_string();

    run_glam(&home, &["project", "new", "hello_x86"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "hello_x86/head",
            "-e",
            &format!("(:add-parent @{elf_sh})"),
        ],
    );
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/isa_x86_64.glam").to_str().unwrap(),
            "--into",
            "hello_x86/head",
        ],
    );

    let refs_before = run_glam(&home, &["project", "refs"]);

    // =========================================================================
    // 2. Composable `-p hello_x86 -p '(:override app.exit_code = 9u32)'`
    //    extracts & executes a real native ELF64 exiting 9 WITHOUT mutating refs!
    // =========================================================================
    run_glam(
        &home,
        &[
            "-p",
            "hello_x86",
            "-p",
            "(:override app.exit_code = 9u32)",
            "extract",
            "-o",
            out_a.to_str().unwrap(),
        ],
    );

    let refs_after = run_glam(&home, &["project", "refs"]);
    assert_eq!(
        refs_before, refs_after,
        "ephemeral composite -p MUST NOT create or modify any named refs"
    );
    let orig_exit = run_glam(&home, &["-p", "hello_x86", "eval", "app.exit_code"]);
    assert!(
        orig_exit.contains("= 42 "),
        "base hello_x86/head must remain untouched at 42: {orig_exit}"
    );

    let bin_path = out_a.join("bin/hello_x86_64");
    assert!(bin_path.is_file(), "extracted ELF64 binary must exist");
    let mut perms = fs::metadata(&bin_path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&bin_path, perms).unwrap();
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        let run = Command::new(&bin_path).output().expect("exec ELF64");
        assert_eq!(run.status.code(), Some(9));
        assert_eq!(
            String::from_utf8_lossy(&run.stdout),
            "Hello from glam x86-64!\n"
        );
    }

    // Explicit `glam:(...)` URI form works identically!
    let eval_uri = run_glam(
        &home,
        &[
            "-p",
            "hello_x86",
            "-p",
            "glam:(:override app.exit_code = 13u32)",
            "eval",
            "app.exit_code",
        ],
    );
    assert!(eval_uri.contains("= 13 "), "got: {eval_uri}");

    // =========================================================================
    // 3. Custom `--target <slot>` extraction overrides default `asm.result`!
    // =========================================================================
    run_glam(
        &home,
        &[
            "-p",
            "hello_x86",
            "-p",
            "(:override app.exit_code = 9u32)",
            "-p",
            "(:introduce alt.raw_elf : :Bytes = elf.binary)",
            "extract",
            "--target",
            "alt.raw_elf",
            "-o",
            out_b.to_str().unwrap(),
        ],
    );
    let raw_bytes = fs::read(out_b.join("out.bin")).expect("raw out.bin");
    let dir_bytes = fs::read(&bin_path).expect("dir ELF64");
    assert_eq!(
        raw_bytes, dir_bytes,
        "`--target alt.raw_elf` bytes must match `asm.result` binary bit-for-bit"
    );

    let err_missing = run_glam_fail(
        &home,
        &[
            "-p",
            "hello_x86",
            "extract",
            "--target",
            "does.not.exist",
            "-o",
            out_b.to_str().unwrap(),
        ],
    );
    assert!(
        err_missing.contains("does.not.exist"),
        "missing --target should report slot name: {err_missing}"
    );

    // =========================================================================
    // 4. Multi-project C3 diamond composition + cache hit + `@blake3-256:<hex>` + `.glam` file
    // =========================================================================
    run_glam(&home, &["project", "new", "base"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "base/head",
            "-e",
            "(:introduce f : (:-> ($ :U64) :U64) = (:lam ($x : :U64) $x))",
        ],
    );
    let base_sh = run_glam(&home, &["query", "spec-hash", "base/head"])
        .trim()
        .to_string();

    run_glam(&home, &["project", "new", "mod_add10"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "mod_add10/head",
            "-e",
            &format!(
                "(:add-parent @{base_sh}) \
                 (:override f = (:lam ($x : :U64) (:u64.add.wrap (_f $x) 10)))"
            ),
        ],
    );
    let mod_add10_sh = run_glam(&home, &["query", "spec-hash", "mod_add10/head"])
        .trim()
        .to_string();

    run_glam(&home, &["project", "new", "mod_mul2"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "mod_mul2/head",
            "-e",
            &format!(
                "(:add-parent @{base_sh}) \
                 (:override f = (:lam ($x : :U64) (:u64.mul.wrap (_f $x) 2)))"
            ),
        ],
    );

    // Rightmost layer wraps outermost:
    // `-p base -p mod_add10 -p mod_mul2` => `(5 + 10) * 2 = 30`
    let overlay_file = file_dir.join("call5.glam");
    fs::write(&overlay_file, "(:introduce ans : :U64 = (f 5))\n").unwrap();

    let chk1 = run_glam(
        &home,
        &[
            "-p",
            "base",
            "-p",
            &format!("@{mod_add10_sh}"),
            "-p",
            "mod_mul2",
            "-p",
            overlay_file.to_str().unwrap(),
            "check",
            "--json",
        ],
    );
    assert!(chk1.contains("\"status\":\"ok\""), "got: {chk1}");

    // Second run of exact same anonymous composite hits 100% cache (`checked_slots":0`)!
    let chk2 = run_glam(
        &home,
        &[
            "-p",
            "base",
            "-p",
            &format!("@{mod_add10_sh}"),
            "-p",
            "mod_mul2",
            "-p",
            overlay_file.to_str().unwrap(),
            "check",
            "--json",
        ],
    );
    assert!(
        chk2.contains("\"checked_slots\":0"),
        "repeated anonymous composite MUST hit cache: {chk2}"
    );

    let ans_30 = run_glam(
        &home,
        &[
            "-p",
            "base",
            "-p",
            &format!("@{mod_add10_sh}"),
            "-p",
            "mod_mul2",
            "-p",
            overlay_file.to_str().unwrap(),
            "eval",
            "ans",
        ],
    );
    assert!(ans_30.contains("= 30 "), "expected (5+10)*2=30: {ans_30}");

    // Reversing order: `-p base -p mod_mul2 -p mod_add10` => `(5 * 2) + 10 = 20`!
    let ans_20 = run_glam(
        &home,
        &[
            "-p",
            "base",
            "-p",
            "mod_mul2",
            "-p",
            "mod_add10",
            "-p",
            &format!("file://{}", overlay_file.display()),
            "eval",
            "ans",
        ],
    );
    assert!(ans_20.contains("= 20 "), "expected (5*2)+10=20: {ans_20}");

    // =========================================================================
    // 5. Uniform composable `-u` configuration flavors (`conf.*`) + `--pure` guard!
    // =========================================================================
    let macro_out = run_glam(
        &home,
        &[
            "-p",
            "main",
            "-u",
            "user",
            "-u",
            "glam:(:introduce conf.cli.align : :Str = \"eval abi.stack_align\")",
            ":align",
        ],
    );
    assert!(
        macro_out.contains("abi.stack_align = 16"),
        "expected composed -u macro output: {macro_out}"
    );

    let pure_err = run_glam_fail(
        &home,
        &[
            "--pure",
            "-p",
            "main",
            "-u",
            "user",
            "-u",
            "glam:(:introduce conf.cli.align : :Str = \"eval abi.stack_align\")",
            ":align",
        ],
    );
    assert!(
        pure_err.contains("--pure"),
        "--pure must block user macro: {pure_err}"
    );

    let view_out = run_glam(
        &home,
        &[
            "-p",
            "main",
            "-u",
            "user",
            "-u",
            "(:override conf.view.asm_regs = \"raw-x\")",
            "view",
        ],
    );
    assert!(
        view_out.contains("asm_regs=raw-x"),
        "composed -u conf.view.asm_regs override must apply: {view_out}"
    );

    // =========================================================================
    // 6. Live loopback HTTP remote URL specifier composed with inline override!
    // =========================================================================
    let dst_home = temp_dir("remote_dst");
    // Pick a free ephemeral loopback port cleanly, then spawn `glam serve`.
    let free_port = {
        let l = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        l.local_addr().unwrap().port()
    };
    let bind_addr = format!("127.0.0.1:{free_port}");
    let child = Command::new(glam_bin())
        .arg("--home")
        .arg(&home)
        .args(["serve", "--bind", &bind_addr])
        .spawn()
        .expect("spawn glam serve");
    let _guard = ChildGuard(child);

    // Wait up to 3s for loopback server to accept connections.
    let deadline = Instant::now() + Duration::from_secs(3);
    while TcpStream::connect(&bind_addr).is_err() {
        assert!(Instant::now() < deadline, "glam serve did not bind in time");
        thread::sleep(Duration::from_millis(20));
    }

    let remote_url = format!("http://{bind_addr}/v1/refs/main/head");
    let remote_eval = run_glam(
        &dst_home,
        &[
            "-p",
            &remote_url,
            "-p",
            "(:override abi.stack_align = 32)",
            "eval",
            "abi.stack_align",
        ],
    );
    assert!(
        remote_eval.contains("= 32 "),
        "remote URL + inline override must evaluate to 32: {remote_eval}"
    );

    // Single-hash `SpecHash == CasEnvelope::content_hash()` end-to-end verification:
    // `glam query spec-hash mod_add10/head` emits `<alg>:<hex>`, which directly addresses
    // `/v1/cas/<alg>/<hex>` on `glam serve` with zero `spec_map` translation!
    let (alg_part, hex_part) = mod_add10_sh
        .split_once(':')
        .expect("canonical <alg>:<hex> spec-hash");
    let remote_spec_url = format!("http://{bind_addr}/v1/cas/{alg_part}/{hex_part}");
    let remote_spec_eval = run_glam(
        &dst_home,
        &[
            "-p",
            &remote_spec_url,
            "-p",
            "(:introduce ans : :U64 = (f 7))",
            "eval",
            "ans",
        ],
    );
    assert!(
        remote_spec_eval.contains("= 17 "),
        "fetching SpecHash directly via /v1/cas/<alg>/<hex> must evaluate (f 7) = 17: {remote_spec_eval}"
    );

    // `R1V-S5-03` & `R1V-S5-04`: `query autopar` MUST run full QTT `check_spec` (rejecting
    // ill-typed inline layers!), and `--threshold` MUST be rejected on non-autopar queries.
    let bad_autopar = run_glam_fail(
        &home,
        &[
            "-p",
            "(:tx (:introduce bad : :U64 = \"not_a_u64\"))",
            "query",
            "autopar",
            "bad",
        ],
    );
    assert!(
        bad_autopar.contains("TypeMismatch") || bad_autopar.contains("KernelCheckFailed"),
        "R1V-S5-03: query autopar must reject ill-typed QTT object: {bad_autopar}"
    );
    let bad_thresh = run_glam_fail(&home, &["query", "slots", "base/head", "--threshold", "10"]);
    assert!(
        bad_thresh.contains("--threshold is only valid for 'glam query autopar'"),
        "R1V-S5-04: --threshold must be rejected on query slots: {bad_thresh}"
    );

    // `R1H-HC-03`: `glam eval` MUST run cached QTT `check_spec` before evaluating `ErasedIr`,
    // rejecting ill-typed inline layers instead of executing unchecked terms!
    let bad_eval = run_glam_fail(
        &home,
        &["-p", "(:tx (:introduce bad : :Bool = 42))", "eval", "bad"],
    );
    assert!(
        bad_eval.contains("TypeMismatch") || bad_eval.contains("KernelCheckFailed"),
        "R1H-HC-03: glam eval must reject ill-typed QTT slot: {bad_eval}"
    );

    // Cleanup temp dirs
    drop(_guard);
    let _ = fs::remove_dir_all(&home);
    let _ = fs::remove_dir_all(&dst_home);
    let _ = fs::remove_dir_all(&out_a);
    let _ = fs::remove_dir_all(&out_b);
    let _ = fs::remove_dir_all(&file_dir);
}
