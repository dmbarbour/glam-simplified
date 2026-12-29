//! Phase 4 End-to-End Proof Stress Tests (run in parallel across Cargo test threads!):
//! 1. Wraparound-safe zero-copy TLV Binary Protocol + Typestate (`stdlib/tlv_proto.glam`)
//!    + offline `glam-bundle-v1` LRAT PCC re-verification & tamper rejection!
//! 2. Real executable RV64I loops with dynamic PC-relative label backpatching, disjoint `memcpy`,
//!    and overflow-safe binary search midpoint (`stdlib/loops_rv64i.glam`) — verified via LRAT,
//!    mutation-tested, extracted as ELF64, validated with `readelf`, and executed!
//! 3. Bit-exact RV64I I-type & scattered B-type encoder/decoder codecs (`stdlib/rv64_codecs.glam`)!

use std::collections::BTreeMap;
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
        "glam_p4_{tag}_{}_{}",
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
        .unwrap_or_else(|e| panic!("failed to run glam {args:?}: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        out.status.success(),
        "glam {args:?} failed ({:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    stdout
}

fn init_std_logic(home: &Path, root: &Path) -> String {
    run_glam(home, &["init"]);
    run_glam(home, &["project", "new", "std_logic"]);
    run_glam(
        home,
        &[
            "tx",
            root.join("stdlib/logic.glam").to_str().unwrap(),
            "--into",
            "std_logic/head",
        ],
    );
    let logic_spec = run_glam(home, &["query", "spec-hash", "std_logic/head"])
        .trim()
        .to_string();
    format!("(:add-parent @{logic_spec})")
}

#[test]
fn stress_test_1_tlv_protocol_and_offline_lrat_pcc() {
    let home = temp_home("tlv");
    let root = workspace_root();
    let inherit_logic = init_std_logic(&home, &root);

    run_glam(&home, &["project", "new", "tlv_proto"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "tlv_proto/head",
            "-e",
            &inherit_logic,
            "-m",
            "inherit std/logic",
        ],
    );
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/tlv_proto.glam").to_str().unwrap(),
            "--into",
            "tlv_proto/head",
        ],
    );

    let tlv_chk = run_glam(&home, &["check", "tlv_proto/head", "--json"]);
    assert!(
        tlv_chk.contains("\"unfulfilled_abstracts\":[]"),
        "{tlv_chk}"
    );
    let tlv_ver = run_glam(&home, &["verify", "tlv_proto/head", "--json"]);
    assert!(tlv_ver.contains("\"status\":\"verified\""), "{tlv_ver}");
    assert!(
        tlv_ver.contains("glam-lrat-v1"),
        "TLV protocol VCs must be certified via Tier 2 LRAT: {tlv_ver}"
    );
    let tlv_mut = run_glam(
        &home,
        &["mutate", "tlv_proto/head", "--timeout-ms", "5000", "--json"],
    );
    assert!(
        tlv_mut.contains("\"killed\":4") && tlv_mut.contains("\"survived\":0"),
        "expected 4/4 scoped TLV protocol mutants killed: {tlv_mut}"
    );

    // Export `tlv_proto` + its LRAT `Witness` nodes into a `glam-bundle-v1` archive and
    // import into a brand-new `$GLAM_HOME` (offline pure-Rust LRAT re-verification, ZERO solver!).
    let bundle_path = home.join("tlv_proto.glam.bundle");
    let exp_out = run_glam(
        &home,
        &[
            "export",
            "tlv_proto/head",
            "-o",
            bundle_path.to_str().unwrap(),
            "--with-proofs",
        ],
    );
    assert!(
        exp_out.contains("4 witnesses"),
        "expected 4 LRAT witnesses bundled: {exp_out}"
    );

    let fresh_home = temp_home("pcc_import");
    run_glam(&fresh_home, &["init"]);
    let imp_out = run_glam(&fresh_home, &["import", bundle_path.to_str().unwrap()]);
    assert!(
        imp_out.contains("verified_locally=4"),
        "imported bundle must re-verify all 4 LRAT certificates locally without solver: {imp_out}"
    );

    // Tamper check: corrupt an LRAT proof byte in the bundle -> `glam import` MUST reject it!
    let mut tampered = fs::read(&bundle_path).unwrap();
    let pos = tampered
        .windows(8)
        .position(|w| w == b"lrat-v1:")
        .expect("bundle must contain lrat-v1 witness");
    tampered[pos + 12] ^= 0x01;
    let bad_bundle = home.join("tampered.glam.bundle");
    fs::write(&bad_bundle, &tampered).unwrap();
    let bad_res = Command::new(glam_bin())
        .arg("--home")
        .arg(&fresh_home)
        .args(["import", bad_bundle.to_str().unwrap()])
        .output()
        .expect("run tampered import");
    assert!(
        !bad_res.status.success(),
        "tampered LRAT bundle MUST be rejected on import!"
    );

    let _ = fs::remove_dir_all(&home);
    let _ = fs::remove_dir_all(&fresh_home);
}

#[test]
fn stress_test_2_executable_rv64i_loops_backpatching_and_midpoint() {
    let home = temp_home("loops");
    let root = workspace_root();
    let inherit_logic = init_std_logic(&home, &root);

    run_glam(&home, &["project", "new", "std_elf64"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "std_elf64/head",
            "-e",
            &inherit_logic,
            "-m",
            "inherit std/logic",
        ],
    );
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/elf64.glam").to_str().unwrap(),
            "--into",
            "std_elf64/head",
        ],
    );
    let elf64_spec = run_glam(&home, &["query", "spec-hash", "std_elf64/head"])
        .trim()
        .to_string();
    let inherit_elf64 = format!("(:add-parent @{elf64_spec})");

    run_glam(&home, &["project", "new", "loops_rv64"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "loops_rv64/head",
            "-e",
            &inherit_elf64,
            "-m",
            "inherit std/elf64",
        ],
    );
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/loops_rv64i.glam").to_str().unwrap(),
            "--into",
            "loops_rv64/head",
        ],
    );

    let loops_chk = run_glam(&home, &["check", "loops_rv64/head", "--json"]);
    assert!(
        loops_chk.contains("\"unfulfilled_abstracts\":[]"),
        "{loops_chk}"
    );
    let loops_ver = run_glam(&home, &["verify", "loops_rv64/head", "--json"]);
    assert!(loops_ver.contains("\"status\":\"verified\""), "{loops_ver}");
    assert!(
        loops_ver.contains("glam-lrat-v1"),
        "RV64I loop & midpoint VCs must be LRAT certified: {loops_ver}"
    );
    let loops_mut = run_glam(
        &home,
        &[
            "mutate",
            "loops_rv64/head",
            "--timeout-ms",
            "5000",
            "--json",
        ],
    );
    assert!(
        loops_mut.contains("\"killed\":4") && loops_mut.contains("\"survived\":0"),
        "expected 4/4 RV64I loop/midpoint/backpatch/aliasing mutants killed: {loops_mut}"
    );

    let loops_dist = home.join("dist_loops");
    run_glam(
        &home,
        &[
            "extract",
            "loops_rv64/head",
            "-o",
            loops_dist.to_str().unwrap(),
        ],
    );
    let loops_exe = loops_dist.join("bin/loops_rv64i");
    assert!(loops_exe.exists());
    assert!(loops_dist.join("proofs/obligations.cert").exists());
    assert!(loops_dist.join("proofs/obligations.smt2").exists());

    let re = Command::new("readelf")
        .args(["-h", "-l", loops_exe.to_str().unwrap()])
        .output()
        .expect("run readelf");
    assert!(re.status.success());
    let re_txt = String::from_utf8_lossy(&re.stdout);
    assert!(re_txt.contains("ELF64") && re_txt.contains("RISC-V"));

    let elf_bytes = fs::read(&loops_exe).unwrap();
    let (exit_code, steps_executed) = emulate_rv64i_loops(&elf_bytes);
    assert_eq!(exit_code, 102);
    assert!(steps_executed > 40);

    let _ = fs::remove_dir_all(&home);
}

#[test]
fn stress_test_3_bit_exact_rv64i_itype_and_btype_codecs() {
    let home = temp_home("codecs");
    let root = workspace_root();
    let inherit_logic = init_std_logic(&home, &root);

    run_glam(&home, &["project", "new", "rv64_codecs"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "rv64_codecs/head",
            "-e",
            &inherit_logic,
            "-m",
            "inherit std/logic",
        ],
    );
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/rv64_codecs.glam").to_str().unwrap(),
            "--into",
            "rv64_codecs/head",
        ],
    );

    let codec_chk = run_glam(&home, &["check", "rv64_codecs/head", "--json"]);
    assert!(
        codec_chk.contains("\"unfulfilled_abstracts\":[]"),
        "{codec_chk}"
    );
    let codec_ver = run_glam(&home, &["verify", "rv64_codecs/head", "--json"]);
    assert!(codec_ver.contains("\"status\":\"verified\""), "{codec_ver}");
    assert!(
        codec_ver.contains("glam-lrat-v1"),
        "RV64I codec round-trip must be LRAT certified: {codec_ver}"
    );
    let codec_mut = run_glam(
        &home,
        &[
            "mutate",
            "rv64_codecs/head",
            "--timeout-ms",
            "5000",
            "--json",
        ],
    );
    assert!(
        codec_mut.contains("\"killed\":3") && codec_mut.contains("\"survived\":0"),
        "expected 3/3 RV64I codec mutants killed (including B-type bit-11 bug!): {codec_mut}"
    );

    let _ = fs::remove_dir_all(&home);
}

/// Reference RV64I ELF64 interpreter supporting `addi`, `srli`, `add`, `sub`, `ld`, `sd`, `bne`, `ecall`.
fn emulate_rv64i_loops(elf: &[u8]) -> (i64, usize) {
    assert_eq!(&elf[0..4], b"\x7fELF");
    let e_entry = u64::from_le_bytes(elf[24..32].try_into().unwrap());
    let e_phoff = u64::from_le_bytes(elf[32..40].try_into().unwrap()) as usize;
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
    for step in 1..=2048 {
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
        let funct7 = (word >> 25) & 0x7f;

        match opcode {
            // OP-IMM (`addi`, `srli`)
            0x13 if funct3 == 0 => {
                let imm = ((word as i32) >> 20) as i64 as u64;
                if rd != 0 {
                    regs[rd] = regs[rs1].wrapping_add(imm);
                }
            }
            0x13 if funct3 == 5 && (funct7 >> 1) == 0 => {
                let shamt = (word >> 20) & 0x3f;
                if rd != 0 {
                    regs[rd] = regs[rs1] >> shamt;
                }
            }
            // OP (`add`, `sub`)
            0x33 if funct3 == 0 && funct7 == 0x00 => {
                if rd != 0 {
                    regs[rd] = regs[rs1].wrapping_add(regs[rs2]);
                }
            }
            0x33 if funct3 == 0 && funct7 == 0x20 => {
                if rd != 0 {
                    regs[rd] = regs[rs1].wrapping_sub(regs[rs2]);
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
            // BRANCH (`bne`)
            0x63 if funct3 == 1 => {
                let b12 = (word >> 31) & 1;
                let b10_5 = (word >> 25) & 0x3f;
                let b4_1 = (word >> 8) & 0xf;
                let b11 = (word >> 7) & 1;
                let raw = (b12 << 12) | (b11 << 11) | (b10_5 << 5) | (b4_1 << 1);
                let imm = (((raw as i32) << 19) >> 19) as i64 as u64;
                if regs[rs1] != regs[rs2] {
                    pc = pc.wrapping_add(imm);
                    regs[0] = 0;
                    continue;
                }
            }
            // SYSTEM (`ecall`)
            0x73 if word == 0x0000_0073 && regs[17] == 93 => {
                assert_eq!(regs[2], init_sp, "sp preserved at exit");
                assert_eq!(regs[1], init_ra, "ra preserved at exit");
                assert_eq!(regs[8], init_s0, "s0 preserved at exit");
                return (regs[10] as i64, step);
            }
            other => {
                panic!("unexpected RV64I opcode 0x{other:02x} (word=0x{word:08x}) at pc=0x{pc:x}")
            }
        }
        regs[0] = 0;
        pc += 4;
    }
    panic!("RV64I loop binary did not exit within 2048 steps");
}
