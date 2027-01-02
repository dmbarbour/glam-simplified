//! Phase 3 end-to-end milestone test:
//! - Authors ONE shared pure-`glam` `stdlib/elf64.glam` container via `glam tx`.
//! - Composes BOTH native Linux `x86-64` (`stdlib/isa_x86_64.glam`) and `RV64I`
//!   (`stdlib/isa_rv64i.glam`) executables inheriting the exact same content-addressed
//!   `std/elf64` `SpecHash`.
//! - Verifies all QTT linear cursor types, declarative `*.META.proof.*` Hoare obligations,
//!   and kills 100% of declarative `*.META.mutant.*` law mutants.
//! - Extracts pure reproducible ELF64 binaries + sidecar `.cert`/`.smt2` proofs.
//! - Inspects both binaries with `readelf` (`objdump` on x86-64), **EXECUTES the
//!   pure-`glam` x86-64 ELF64 binary natively on this Linux kernel** (exit 42 -> override exit 7!),
//!   and executes the pure-`glam` RV64I ELF64 binary through a reference RV64I ELF64
//!   emulator (exit 42 -> override exit 77!).

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static P3_SEQ: AtomicU64 = AtomicU64::new(0);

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
    let n = P3_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("glam_phase3_{label}_{}_{}", std::process::id(), n));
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

#[test]
fn phase3_shared_elf64_assembles_verifies_and_executes_native_x86_64_and_rv64i() {
    let root = workspace_root();
    let home = temp_dir("dual_elf64");
    run_glam(&home, &["init"]);

    // =========================================================================
    // 1. Author shared `stdlib/logic.glam` (QF_ABV Logic IR) & `stdlib/elf64.glam`
    // =========================================================================
    run_glam(&home, &["project", "new", "logic"]);
    let logic_path = root.join("stdlib/logic.glam");
    run_glam(
        &home,
        &["tx", logic_path.to_str().unwrap(), "--into", "logic/head"],
    );
    let logic_spec_hash = run_glam(&home, &["query", "spec-hash", "logic/head"])
        .trim()
        .to_string();
    assert!(
        logic_spec_hash.starts_with("blake3-256:") && logic_spec_hash.len() == 11 + 64,
        "expected canonical blake3-256:<64-hex> SpecHash: {logic_spec_hash}"
    );

    run_glam(&home, &["project", "new", "elf64"]);
    let add_logic_parent = format!("(:add-parent @{logic_spec_hash})");
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "elf64/head",
            "-e",
            &add_logic_parent,
            "-m",
            "inherit portable std/logic",
        ],
    );
    let elf64_path = root.join("stdlib/elf64.glam");
    run_glam(
        &home,
        &["tx", elf64_path.to_str().unwrap(), "--into", "elf64/head"],
    );
    let elf64_spec_hash = run_glam(&home, &["query", "spec-hash", "elf64/head"])
        .trim()
        .to_string();
    assert!(
        elf64_spec_hash.starts_with("blake3-256:") && elf64_spec_hash.len() == 11 + 64,
        "expected canonical blake3-256:<64-hex> SpecHash: {elf64_spec_hash}"
    );

    // =========================================================================
    // 2. Native Linux `x86-64` ELF64 inheriting `@<elf64_spec_hash>`
    // =========================================================================
    run_glam(&home, &["project", "new", "hello_x86"]);
    let add_parent_expr = format!("(:add-parent @{elf64_spec_hash})");
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "hello_x86/head",
            "-e",
            &add_parent_expr,
            "-m",
            "inherit shared std/elf64",
        ],
    );
    let x86_path = root.join("stdlib/isa_x86_64.glam");
    run_glam(
        &home,
        &["tx", x86_path.to_str().unwrap(), "--into", "hello_x86/head"],
    );

    // Check, verify typed `(Data VCList)` Hoare + ELF64 VCs, and kill 5/5 code-body & ABI mutants!
    let x86_chk = run_glam(&home, &["check", "hello_x86/head", "--json"]);
    assert!(x86_chk.contains("\"unfulfilled_abstracts\":[]"));
    let x86_ver = run_glam(&home, &["verify", "hello_x86/head", "--json"]);
    assert!(x86_ver.contains("\"status\":\"verified\""));
    assert!(x86_ver.contains("symbolic-qfabv-x86_64"));
    let x86_mut = run_glam(
        &home,
        &["mutate", "hello_x86/head", "--timeout-ms", "5000", "--json"],
    );
    assert!(
        x86_mut.contains("\"killed\":5") && x86_mut.contains("\"survived\":0"),
        "expected 5/5 declarative x86 code-body + ABI mutants killed: {x86_mut}"
    );

    // Extract pure reproducible `bin/hello_x86_64` + sidecar proofs!
    let x86_dist = home.join("dist_x86");
    run_glam(
        &home,
        &[
            "extract",
            "hello_x86/head",
            "-o",
            x86_dist.to_str().unwrap(),
        ],
    );
    let x86_exe = x86_dist.join("bin/hello_x86_64");
    assert!(x86_exe.exists());
    assert!(x86_dist.join("proofs/obligations.cert").exists());
    assert!(x86_dist.join("proofs/obligations.smt2").exists());

    // Validate ELF64 headers with system `readelf`!
    let re_x86 = Command::new("readelf")
        .args(["-h", "-l", x86_exe.to_str().unwrap()])
        .output()
        .expect("run readelf");
    assert!(re_x86.status.success());
    let re_x86_txt = String::from_utf8_lossy(&re_x86.stdout);
    assert!(re_x86_txt.contains("ELF64"), "readelf:\n{re_x86_txt}");
    assert!(
        re_x86_txt.contains("Advanced Micro Devices X86-64"),
        "readelf:\n{re_x86_txt}"
    );
    assert!(re_x86_txt.contains("LOAD"), "readelf:\n{re_x86_txt}");
    assert!(re_x86_txt.contains("R E"), "W^X R E segment:\n{re_x86_txt}");

    // EXECUTE THE PURE-GLAM x86-64 BINARY NATIVELY ON THIS LINUX KERNEL!
    let mut perms = fs::metadata(&x86_exe).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&x86_exe, perms).unwrap();
    let run_42 = Command::new(&x86_exe).output().expect("exec hello_x86_64");
    assert_eq!(run_42.status.code(), Some(42), "native x86-64 exit code");
    assert_eq!(
        String::from_utf8_lossy(&run_42.stdout),
        "Hello from glam x86-64!\n"
    );

    // 1-slot downstream override: `(override app.exit_code = 7u32)` -> incremental check + native exec!
    let t_inc = Instant::now();
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "hello_x86/head",
            "-e",
            "(:override app.exit_code = 7u32)",
            "-m",
            "override exit_code to 7",
        ],
    );
    let inc_ms = t_inc.elapsed().as_secs_f64() * 1000.0;
    assert!(
        inc_ms < 1000.0,
        "1-slot CLI override + incremental check should be fast (got {inc_ms:.1} ms)"
    );
    let chk_inc = run_glam(&home, &["check", "hello_x86/head", "--json"]);
    assert!(chk_inc.contains("\"checked_slots\":0")); // already cached by `tx`!
    run_glam(&home, &["verify", "hello_x86/head"]);
    let x86_dist_7 = home.join("dist_x86_7");
    run_glam(
        &home,
        &[
            "extract",
            "hello_x86/head",
            "-o",
            x86_dist_7.to_str().unwrap(),
        ],
    );
    let x86_exe_7 = x86_dist_7.join("bin/hello_x86_64");
    let mut perms7 = fs::metadata(&x86_exe_7).unwrap().permissions();
    perms7.set_mode(0o755);
    fs::set_permissions(&x86_exe_7, perms7).unwrap();
    let run_7 = Command::new(&x86_exe_7)
        .output()
        .expect("exec hello_x86_64 (exit 7)");
    assert_eq!(run_7.status.code(), Some(7));
    assert_eq!(
        String::from_utf8_lossy(&run_7.stdout),
        "Hello from glam x86-64!\n"
    );

    // =========================================================================
    // 3. Linux `RV64I` ELF64 inheriting the EXACT SAME `@<elf64_spec_hash>`!
    // =========================================================================
    run_glam(&home, &["project", "new", "hello_rv64"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "hello_rv64/head",
            "-e",
            &add_parent_expr,
            "-m",
            "inherit shared std/elf64",
        ],
    );
    let rv64_path = root.join("stdlib/isa_rv64i.glam");
    run_glam(
        &home,
        &[
            "tx",
            rv64_path.to_str().unwrap(),
            "--into",
            "hello_rv64/head",
        ],
    );

    let rv_chk = run_glam(&home, &["check", "hello_rv64/head", "--json"]);
    assert!(rv_chk.contains("\"unfulfilled_abstracts\":[]"));
    let rv_ver = run_glam(&home, &["verify", "hello_rv64/head", "--json"]);
    assert!(rv_ver.contains("\"status\":\"verified\""));
    assert!(rv_ver.contains("symbolic-qfabv-rv64i"));
    let rv_mut = run_glam(
        &home,
        &[
            "mutate",
            "hello_rv64/head",
            "--timeout-ms",
            "5000",
            "--json",
        ],
    );
    assert!(
        rv_mut.contains("\"killed\":6") && rv_mut.contains("\"survived\":0"),
        "expected 6/6 declarative RV64I code-body + imm12 + ABI mutants killed: {rv_mut}"
    );

    let rv_dist = home.join("dist_rv64");
    run_glam(
        &home,
        &[
            "extract",
            "hello_rv64/head",
            "-o",
            rv_dist.to_str().unwrap(),
        ],
    );
    let rv_exe = rv_dist.join("bin/hello_rv64i");
    assert!(rv_exe.exists());
    assert!(rv_dist.join("proofs/obligations.cert").exists());
    assert!(rv_dist.join("proofs/obligations.smt2").exists());
    let smt2_rv = fs::read_to_string(rv_dist.join("proofs/obligations.smt2")).unwrap();
    assert!(
        smt2_rv.contains("(set-logic QF_BV)"),
        "expected valid SMT-LIB2 output:\n{smt2_rv}"
    );

    // Validate RV64I ELF64 headers with system `readelf`!
    let re_rv = Command::new("readelf")
        .args(["-h", "-l", rv_exe.to_str().unwrap()])
        .output()
        .expect("run readelf rv64");
    assert!(re_rv.status.success());
    let re_rv_txt = String::from_utf8_lossy(&re_rv.stdout);
    assert!(re_rv_txt.contains("ELF64"), "readelf:\n{re_rv_txt}");
    assert!(re_rv_txt.contains("RISC-V"), "readelf:\n{re_rv_txt}");
    assert!(re_rv_txt.contains("LOAD"), "readelf:\n{re_rv_txt}");
    assert!(re_rv_txt.contains("R E"), "W^X R E segment:\n{re_rv_txt}");

    // Execute the pure-glam RV64I ELF64 binary through our reference RV64I ELF64 emulator!
    let rv_bytes = fs::read(&rv_exe).unwrap();
    let (rv_exit, rv_stdout) = emulate_rv64i_elf64(&rv_bytes);
    assert_eq!(rv_exit, 42);
    assert_eq!(rv_stdout, "Hello from glam RV64I!\n");

    // 1-slot downstream override: `(override app.arg_b = 58i32)` -> 19 + 58 = 77!
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "hello_rv64/head",
            "-e",
            "(:override app.arg_b = 58i32)",
            "-m",
            "override arg_b to 58",
        ],
    );
    run_glam(&home, &["verify", "hello_rv64/head"]);
    let rv_dist_77 = home.join("dist_rv64_77");
    run_glam(
        &home,
        &[
            "extract",
            "hello_rv64/head",
            "-o",
            rv_dist_77.to_str().unwrap(),
        ],
    );
    let rv_bytes_77 = fs::read(rv_dist_77.join("bin/hello_rv64i")).unwrap();
    let (rv_exit_77, rv_stdout_77) = emulate_rv64i_elf64(&rv_bytes_77);
    assert_eq!(rv_exit_77, 77);
    assert_eq!(rv_stdout_77, "Hello from glam RV64I!\n");

    // Also test the `beqz` TAKEN branch path (`19 + (-19) == 0` -> skips `addi t0, x0, 1`, exits 0)!
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "hello_rv64/head",
            "-e",
            "(:override app.arg_b = -19i32)",
            "-m",
            "override arg_b to -19 (exercise beqz taken edge)",
        ],
    );
    run_glam(&home, &["verify", "hello_rv64/head"]);
    let rv_dist_0 = home.join("dist_rv64_0");
    run_glam(
        &home,
        &[
            "extract",
            "hello_rv64/head",
            "-o",
            rv_dist_0.to_str().unwrap(),
        ],
    );
    let rv_bytes_0 = fs::read(rv_dist_0.join("bin/hello_rv64i")).unwrap();
    let (rv_exit_0, rv_stdout_0) = emulate_rv64i_elf64(&rv_bytes_0);
    assert_eq!(rv_exit_0, 0);
    assert_eq!(rv_stdout_0, "Hello from glam RV64I!\n");

    // Verify live computed `META.doc.summary` updated automatically on BOTH projects!
    let x86_doc = run_glam(&home, &["eval", "hello_x86/head", "META.doc.summary"]);
    assert!(x86_doc.contains("exit=7"));
    let rv_doc = run_glam(&home, &["eval", "hello_rv64/head", "META.doc.summary"]);
    assert!(rv_doc.contains("sum=0"));

    // R1V-S4-05 negative check: on the `sum == 0` path (`arg_a = 19, arg_b = -19`), `beqz` is
    // taken, so the post-guard join MUST NOT still carry `Ne(s0, 0)` (which would make `logic.false`
    // vacuously valid after `mark_nonzero_and_define_guard`!).
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "hello_rv64/head",
            "-e",
            "(:override app.META.proof.hoare = (logic.vcons (logic.vc \"rv64::post_guard_must_not_be_vacuous\" (logic.pcons (logic.eq (logic.sym \"rv64.init.s0\") (logic.sym \"rv64.init.s0\")) logic.pnil) logic.false) (:proj app.built vcs)))",
            "-m",
            "inject false post-guard VC to verify non-vacuity",
        ],
    );
    let rv_vac = Command::new(glam_bin())
        .arg("--home")
        .arg(&home)
        .args(["verify", "hello_rv64/head", "--json"])
        .output()
        .expect("spawn glam verify");
    assert!(
        !rv_vac.status.success(),
        "R1V-S4-05: false VC on sum==0 RV64I path MUST fail verification (non-vacuous!)"
    );

    // Also verify `mark_nonzero_and_define_guard` itself does not retain `Ne(s0, 0)` in `$path`
    // by overriding `rv64.emit_exit_and_verify` to inject `logic.false` under `$path`!
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "hello_rv64/head",
            "-e",
            "(:override rv64.emit_exit_and_verify = (:lam (!c : Rv64Cursor) (:match !c Rv64Cursor Rv64Cursor (:arm MkRv64Cursor (!buf $st $path $vcs) (:ctor Rv64Cursor.MkRv64Cursor !buf $st $path (logic.vcons (logic.vc \"rv64::after_guard_not_vacuous\" $path logic.false) $vcs))))))",
            "-m",
            "check post-guard $path is satisfiable when s0 == 0",
        ],
    );
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "hello_rv64/head",
            "-e",
            "(:override app.META.proof.hoare = (:proj app.built vcs))",
            "-m",
            "restore proof slot to app.built vcs",
        ],
    );
    let rv_path_vac = Command::new(glam_bin())
        .arg("--home")
        .arg(&home)
        .args(["verify", "hello_rv64/head", "--json"])
        .output()
        .expect("spawn glam verify");
    assert!(
        !rv_path_vac.status.success(),
        "R1V-S4-05: $path after mark_nonzero_and_define_guard must NOT be contradictory when s0==0"
    );

    // R1V-S4-07 negative check: `abi.stack_align = 128` overflows x86-64 signed `imm8`!
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "hello_x86/head",
            "-e",
            "(:override abi.stack_align = 128)",
            "-m",
            "overflow x86 imm8 stack_align",
        ],
    );
    let x86_bad_align = Command::new(glam_bin())
        .arg("--home")
        .arg(&home)
        .args(["verify", "hello_x86/head", "--json"])
        .output()
        .expect("spawn glam verify");
    assert!(
        !x86_bad_align.status.success(),
        "R1V-S4-07: abi.stack_align = 128 MUST fail x86-64 imm8 range verification"
    );

    let _ = fs::remove_dir_all(&home);
}

/// Minimal reference RV64I Linux ELF64 loader + interpreter validating that the raw
/// `bin/hello_rv64i` ELF64 bytes decode, preserve `sp`/`ra`/`s0`, execute Linux `SYS_write`
/// (`a7=64`) and `SYS_exit` (`a7=93`), and produce exact stdout + exit code.
fn emulate_rv64i_elf64(elf: &[u8]) -> (i64, String) {
    assert_eq!(&elf[0..4], b"\x7fELF", "ELF magic");
    assert_eq!(elf[4], 2, "ELFCLASS64");
    assert_eq!(elf[5], 1, "ELFDATA2LSB");
    let e_machine = u16::from_le_bytes(elf[18..20].try_into().unwrap());
    assert_eq!(e_machine, 243, "EM_RISCV");
    let e_entry = u64::from_le_bytes(elf[24..32].try_into().unwrap());
    let e_phoff = u64::from_le_bytes(elf[32..40].try_into().unwrap()) as usize;

    // Load PT_LOAD segment into byte-addressed virtual memory
    let p_type = u32::from_le_bytes(elf[e_phoff..e_phoff + 4].try_into().unwrap());
    assert_eq!(p_type, 1, "PT_LOAD");
    let p_offset = u64::from_le_bytes(elf[e_phoff + 8..e_phoff + 16].try_into().unwrap()) as usize;
    let p_vaddr = u64::from_le_bytes(elf[e_phoff + 16..e_phoff + 24].try_into().unwrap());
    let p_filesz = u64::from_le_bytes(elf[e_phoff + 32..e_phoff + 40].try_into().unwrap()) as usize;

    let mut mem: BTreeMap<u64, u8> = BTreeMap::new();
    for (i, &b) in elf[p_offset..p_offset + p_filesz].iter().enumerate() {
        mem.insert(p_vaddr + i as u64, b);
    }

    let init_sp: u64 = 0x7fff_0000;
    let init_ra: u64 = 0xdead_beef;
    let init_s0: u64 = 0xcafe_babe;
    let mut regs = [0u64; 32];
    regs[1] = init_ra;
    regs[2] = init_sp;
    regs[8] = init_s0;

    let mut pc = e_entry;
    let mut stdout = Vec::new();
    for _step in 0..1024 {
        let word = u32::from_le_bytes([
            *mem.get(&pc).expect("fetch b0"),
            *mem.get(&(pc + 1)).expect("fetch b1"),
            *mem.get(&(pc + 2)).expect("fetch b2"),
            *mem.get(&(pc + 3)).expect("fetch b3"),
        ]);
        let opcode = word & 0x7f;
        let rd = ((word >> 7) & 0x1f) as usize;
        let funct3 = (word >> 12) & 0x7;
        let rs1 = ((word >> 15) & 0x1f) as usize;
        let rs2 = ((word >> 20) & 0x1f) as usize;

        match opcode {
            // OP-IMM (`addi`)
            0x13 if funct3 == 0 => {
                let imm = ((word as i32) >> 20) as i64 as u64;
                if rd != 0 {
                    regs[rd] = regs[rs1].wrapping_add(imm);
                }
            }
            // OP (`add`)
            0x33 if funct3 == 0 => {
                if rd != 0 {
                    regs[rd] = regs[rs1].wrapping_add(regs[rs2]);
                }
            }
            // AUIPC
            0x17 => {
                let imm = ((word & 0xffff_f000) as i32) as i64 as u64;
                if rd != 0 {
                    regs[rd] = pc.wrapping_add(imm);
                }
            }
            // STORE (`sd`)
            0x23 if funct3 == 3 => {
                let imm_raw = (((word >> 25) & 0x7f) << 5) | ((word >> 7) & 0x1f);
                let imm = (((imm_raw as i32) << 20) >> 20) as i64 as u64;
                let addr = regs[rs1].wrapping_add(imm);
                for (i, b) in regs[rs2].to_le_bytes().into_iter().enumerate() {
                    mem.insert(addr + i as u64, b);
                }
            }
            // LOAD (`ld`)
            0x03 if funct3 == 3 => {
                let imm = ((word as i32) >> 20) as i64 as u64;
                let addr = regs[rs1].wrapping_add(imm);
                let mut bytes = [0u8; 8];
                for (i, slot) in bytes.iter_mut().enumerate() {
                    *slot = *mem.get(&(addr + i as u64)).unwrap_or(&0);
                }
                if rd != 0 {
                    regs[rd] = u64::from_le_bytes(bytes);
                }
            }
            // BRANCH (`beq`)
            0x63 if funct3 == 0 => {
                let b12 = (word >> 31) & 1;
                let b10_5 = (word >> 25) & 0x3f;
                let b4_1 = (word >> 8) & 0xf;
                let b11 = (word >> 7) & 1;
                let raw = (b12 << 12) | (b11 << 11) | (b10_5 << 5) | (b4_1 << 1);
                let imm = (((raw as i32) << 19) >> 19) as i64 as u64;
                if regs[rs1] == regs[rs2] {
                    pc = pc.wrapping_add(imm);
                    regs[0] = 0;
                    continue;
                }
            }
            // SYSTEM (`ecall`)
            0x73 if word == 0x0000_0073 => match regs[17] {
                64 => {
                    // Linux RV64 SYS_write(fd=a0, buf=a1, len=a2)
                    assert_eq!(regs[10], 1, "stdout fd");
                    let buf = regs[11];
                    let len = regs[12];
                    for i in 0..len {
                        stdout.push(*mem.get(&(buf + i)).expect("valid rodata byte"));
                    }
                    regs[10] = len;
                }
                93 => {
                    // Linux RV64 SYS_exit(code=a0) — also assert ABI invariants preserved!
                    assert_eq!(regs[2], init_sp, "sp preserved at exit");
                    assert_eq!(regs[1], init_ra, "ra preserved at exit");
                    assert_eq!(regs[8], init_s0, "s0 preserved at exit");
                    return (regs[10] as i64, String::from_utf8(stdout).unwrap());
                }
                other => panic!("unexpected RV64 syscall {other}"),
            },
            other => {
                panic!("unexpected RV64I opcode 0x{other:02x} (word=0x{word:08x}) at pc=0x{pc:x}")
            }
        }
        regs[0] = 0;
        pc += 4;
    }
    panic!("RV64I program did not exit within 1024 instructions");
}
