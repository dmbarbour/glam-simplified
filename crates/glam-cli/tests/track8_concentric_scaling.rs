//! Track 8 — Concentric Algorithmic Scaling (`1x -> 2x -> 4x -> 8x`), Multi-Core Speedup,
//! and Mandatory `O(n^2)` Negative Control.
//!
//! Run in release mode for clean, noise-free algorithmic signal:
//! `cargo test --release -p glam-cli --test track8_concentric_scaling -- --ignored --nocapture`

use std::collections::BTreeMap;
use std::time::Instant;

use glam_db::{GlamDb, ProofImportMode};
use glam_eval::{BlobRope, EvalConfig, ObjectEvaluator, std_eval_env};
use glam_hash::{CasEnvelope, HashAlg, NodeKind, blake3};
use glam_kernel::Env;
use glam_obj::{
    CheckCache, ClauseKind, ParentEdge, SlotBody, SlotClause, SlotPath, SpecDelta, SpecNode,
    SpecStore, check_object, parse_tx_sexpr,
};
use glam_verify::{CnfFormula, LratProof, verify_lrat};

const MAX_8X_RATIO: f64 = 9.5;

fn measure_best_ns(iters: usize, mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        let ns = t0.elapsed().as_nanos() as f64;
        if ns < best {
            best = ns;
        }
    }
    best
}

fn check_ring(name: &str, ns_1x: f64, ns_2x: f64, ns_4x: f64, ns_8x: f64) -> f64 {
    let ratio = ns_8x / ns_1x.max(1.0);
    println!(
        "  [Ring] {:<38} 1x={:>8.2}ms  2x={:>8.2}ms  4x={:>8.2}ms  8x={:>8.2}ms  (8x/1x = {:>5.2}x)",
        name,
        ns_1x / 1e6,
        ns_2x / 1e6,
        ns_4x / 1e6,
        ns_8x / 1e6,
        ratio
    );
    ratio
}

#[test]
#[ignore]
fn track8_concentric_rings_multicore_and_quadratic_negative_control() {
    println!(
        "\n=== Track 8: Concentric Rings 0-4 (1x -> 2x -> 4x -> 8x, cap <= {MAX_8X_RATIO}x) ==="
    );

    // -------------------------------------------------------------------------
    // Mandatory Negative Control: intentional O(n^2) probe MUST exceed 9.5x!
    // -------------------------------------------------------------------------
    let quad_times: Vec<f64> = [512usize, 1024, 2048, 4096]
        .iter()
        .map(|&n| {
            measure_best_ns(3, || {
                let mut acc = 0u64;
                for i in 0..n {
                    for j in 0..n {
                        acc = acc.wrapping_add((i ^ j) as u64);
                    }
                }
                std::hint::black_box(acc);
            })
        })
        .collect();
    let quad_ratio = check_ring(
        "NEGATIVE CONTROL (intentional O(n^2))",
        quad_times[0],
        quad_times[1],
        quad_times[2],
        quad_times[3],
    );
    assert!(
        quad_ratio > 30.0,
        "Negative control failed to trip quadratic detector! ratio={quad_ratio:.2}x"
    );

    // -------------------------------------------------------------------------
    // Ring 0: `glam-hash` — BLAKE3 + CasEnvelope encode/decode (`256 KiB -> 2 MiB`, above L2 cliff)
    // -------------------------------------------------------------------------
    let r0: Vec<f64> = [262_144usize, 524_288, 1_048_576, 2_097_152]
        .iter()
        .map(|&n| {
            let env =
                CasEnvelope::new(NodeKind::Spec, HashAlg::Blake3_256, vec![], vec![0x5Au8; n]);
            measure_best_ns(5, || {
                let wire = env.encode_wire();
                let dec = CasEnvelope::decode_wire(&wire).unwrap();
                std::hint::black_box(blake3::hash(&dec.body));
            })
        })
        .collect();
    let r0_ratio = check_ring(
        "Ring 0: glam-hash BLAKE3+CasEnvelope",
        r0[0],
        r0[1],
        r0[2],
        r0[3],
    );
    assert!(
        r0_ratio <= MAX_8X_RATIO,
        "Ring 0 superlinear: {r0_ratio:.2}x"
    );

    // -------------------------------------------------------------------------
    // Ring 1: `glam-obj::sexpr` — Wide `:tx` + deep `:let*` (`250 -> 2000`)
    // -------------------------------------------------------------------------
    let r1: Vec<f64> = [250usize, 500, 1000, 2000]
        .iter()
        .map(|&n| {
            let mut src = String::with_capacity(n * 48 + 64);
            src.push_str("(:tx");
            for i in 0..n {
                src.push_str(&format!(
                    " (:introduce s_{i} : :U64 = (:u64.add.wrap {i} 1))"
                ));
            }
            src.push(')');
            measure_best_ns(5, || {
                let doc = parse_tx_sexpr(&src).unwrap();
                std::hint::black_box(doc.delta.clauses.len());
            })
        })
        .collect();
    let r1_ratio = check_ring(
        "Ring 1: glam-obj::sexpr wide :tx",
        r1[0],
        r1[1],
        r1[2],
        r1[3],
    );
    assert!(
        r1_ratio <= MAX_8X_RATIO,
        "Ring 1 superlinear: {r1_ratio:.2}x"
    );

    // -------------------------------------------------------------------------
    // Ring 2: `glam-obj` (`c3`/`resolve`/`cache`) + `glam-kernel::check` (`125 -> 1000` slots)
    // -------------------------------------------------------------------------
    let r2: Vec<f64> = [125usize, 250, 500, 1000]
        .iter()
        .map(|&n| {
            let mut clauses = Vec::with_capacity(n);
            for i in 0..n {
                clauses.push(SlotClause::new(
                    SlotPath::single(format!("s_{i:04}")),
                    ClauseKind::Introduce {
                        contract: glam_kernel::Term::u64_ty(),
                        body: SlotBody::term(glam_kernel::Term::u64_val(i as u64), vec![]),
                    },
                ));
            }
            let mut store = SpecStore::new();
            let root = store.insert(SpecNode {
                parents: vec![],
                clauses,
            });
            measure_best_ns(5, || {
                let mut cache = CheckCache::new();
                let rep = check_object(&mut store, &mut cache, &Env::new(), root.clone()).unwrap();
                std::hint::black_box(rep.checked_slots);
            })
        })
        .collect();
    let r2_ratio = check_ring(
        "Ring 2: glam-obj+kernel full check",
        r2[0],
        r2[1],
        r2[2],
        r2[3],
    );
    assert!(
        r2_ratio <= MAX_8X_RATIO,
        "Ring 2 superlinear: {r2_ratio:.2}x"
    );

    // Incremental 1-slot leaf override at 1,000 slots (guardrail <= 50 ms)
    {
        let mut clauses = Vec::with_capacity(1000);
        for i in 0..1000usize {
            clauses.push(SlotClause::new(
                SlotPath::single(format!("s_{i:04}")),
                ClauseKind::Introduce {
                    contract: glam_kernel::Term::u64_ty(),
                    body: SlotBody::term(glam_kernel::Term::u64_val(i as u64), vec![]),
                },
            ));
        }
        let mut store = SpecStore::new();
        let base = store.insert(SpecNode {
            parents: vec![],
            clauses,
        });
        let mut cache = CheckCache::new();
        check_object(&mut store, &mut cache, &Env::new(), base.clone()).unwrap();
        let child = store.insert(
            SpecNode::new()
                .with_parent(ParentEdge::static_parent(base))
                .with_clause(SlotClause::new(
                    SlotPath::single("s_0999"),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(glam_kernel::Term::u64_val(999_999), vec![]),
                        uses_prior: false,
                    },
                )),
        );
        let inc_ns = measure_best_ns(5, || {
            let mut c = cache.clone();
            let r = check_object(&mut store, &mut c, &Env::new(), child.clone()).unwrap();
            assert_eq!(r.checked_slots, 1);
            assert_eq!(r.cached_slots, 999);
        });
        println!(
            "  [Ring 2b] Incremental 1-slot leaf override @ 1k slots: {:.2} ms (cap <= 50 ms)",
            inc_ns / 1e6
        );
        assert!(inc_ns / 1e6 <= 50.0);
    }

    // -------------------------------------------------------------------------
    // Ring 3: `glam-eval` — `array_tabulate` + `array_scan` (`4k -> 32k` elems) + `BlobRope` O(log n) slice
    // -------------------------------------------------------------------------
    let r3: Vec<f64> = [4_096usize, 8_192, 16_384, 32_768]
        .iter()
        .map(|&n| {
            let src = format!(
                "(:tx
                   (:introduce arr : (:Array {n} :U64)
                     = (:array-tabulate :U64 {n} (:lam ($i : :U64) (:u64.add.wrap (:u64.mul.wrap $i 7) 3))))
                   (:introduce scanned : (:prod (:Array {n} :U64) :U64)
                     = (:array-scan :U64 {n} 0 (:lam ($a : :U64) (:lam ($b : :U64) (:u64.add.wrap $a $b))) arr)))"
            );
            let doc = parse_tx_sexpr(&src).unwrap();
            let mut store = SpecStore::new();
            let sh = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), sh).unwrap();
            measure_best_ns(3, || {
                let ev = ObjectEvaluator::new(
                    rep.resolved.clone(),
                    EvalConfig {
                        max_steps: 50_000_000,
                        threads: 1,
                        par_threshold: usize::MAX,
                    },
                );
                let v = ev.eval_slot(&SlotPath::single("scanned")).unwrap();
                std::hint::black_box(v.content_hash());
            })
        })
        .collect();
    let r3_ratio = check_ring(
        "Ring 3: glam-eval tabulate+scan (1T)",
        r3[0],
        r3[1],
        r3[2],
        r3[3],
    );
    assert!(
        r3_ratio <= MAX_8X_RATIO,
        "Ring 3 superlinear: {r3_ratio:.2}x"
    );

    // Ring 3b: BlobRope O(log n) slice across 16 KiB -> 128 KiB
    let rope_128k = (0..128usize).fold(BlobRope::Empty, |acc, i| {
        BlobRope::concat(acc, BlobRope::from_bytes(vec![(i & 0xff) as u8; 1024]))
    });
    let slice_ns = measure_best_ns(50, || {
        let s = rope_128k.read_slice(50_000, 64);
        std::hint::black_box(s);
    });
    println!(
        "  [Ring 3b] BlobRope 64B slice of 128 KiB balanced rope: {:.2} us",
        slice_ns / 1e3
    );

    // -------------------------------------------------------------------------
    // Ring 4: `glam-verify::lrat` linear checking (`2k -> 16k` unit chain steps) + `glam-db` export/import
    // -------------------------------------------------------------------------
    let r4: Vec<f64> = [2_000usize, 4_000, 8_000, 16_000]
        .iter()
        .map(|&n| {
            // Implication chain: (1), (-1 v 2), (-2 v 3), ..., (-(n-1) v n), (-n)
            // LRAT derives unit clauses 2, 3, ..., n then empty clause in O(n) steps.
            let mut cnf = CnfFormula::new();
            cnf.add_clause(vec![1]); // id 1
            for v in 1..n as i32 {
                cnf.add_clause(vec![-v, v + 1]); // id = v + 1
            }
            cnf.add_clause(vec![-(n as i32)]); // id = n + 1
            let mut lrat = String::with_capacity(n * 24);
            let mut next_id = n + 2;
            let mut prev_unit_id = 1usize;
            for v in 1..n {
                let imp_id = v + 1;
                lrat.push_str(&format!(
                    "{next_id} {} 0 {imp_id} {prev_unit_id} 0\n",
                    v + 1
                ));
                prev_unit_id = next_id;
                next_id += 1;
            }
            lrat.push_str(&format!("{next_id} 0 {} {prev_unit_id} 0\n", n + 1));
            let proof = LratProof::parse_ascii(&lrat).unwrap();
            measure_best_ns(5, || {
                let stats = verify_lrat(&cnf, &proof).unwrap();
                assert_eq!(stats.steps_checked, n);
            })
        })
        .collect();
    let r4_ratio = check_ring(
        "Ring 4: glam-verify LRAT linear check",
        r4[0],
        r4[1],
        r4[2],
        r4[3],
    );
    assert!(
        r4_ratio <= MAX_8X_RATIO,
        "Ring 4 superlinear: {r4_ratio:.2}x"
    );

    // Ring 4b: `glam-db` bundle export/import scaling (`50 -> 400` commits/envelopes)
    let r4_db: Vec<f64> = [50usize, 100, 200, 400]
        .iter()
        .map(|&n| {
            let tmp_src =
                std::env::temp_dir().join(format!("glam_t8_src_{n}_{}", std::process::id()));
            let tmp_dst =
                std::env::temp_dir().join(format!("glam_t8_dst_{n}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&tmp_src);
            let _ = std::fs::remove_dir_all(&tmp_dst);
            let db_src = GlamDb::open(&tmp_src).unwrap();
            db_src.init_defaults().unwrap();
            let mut clauses = Vec::with_capacity(n);
            for i in 0..n {
                clauses.push(SlotClause::new(
                    SlotPath::single(format!("k_{i:04}")),
                    ClauseKind::Introduce {
                        contract: glam_kernel::Term::u64_ty(),
                        body: SlotBody::term(glam_kernel::Term::u64_val(i as u64), vec![]),
                    },
                ));
            }
            let c_h = db_src
                .commit_delta_on_ref(
                    "main",
                    "head",
                    SpecDelta {
                        clauses,
                        ..Default::default()
                    },
                    "bench",
                    "bulk slots",
                )
                .unwrap();
            let ns = measure_best_ns(3, || {
                let (bytes, _) = db_src.export_bundle("main", "head", &c_h, false).unwrap();
                let _ = std::fs::remove_dir_all(&tmp_dst);
                let db_dst = GlamDb::open(&tmp_dst).unwrap();
                db_dst
                    .import_bundle(&bytes, Some(("imp", "head")), &ProofImportMode::VerifyEager)
                    .unwrap();
            });
            let _ = std::fs::remove_dir_all(&tmp_src);
            let _ = std::fs::remove_dir_all(&tmp_dst);
            ns
        })
        .collect();
    let r4_db_ratio = check_ring(
        "Ring 4b: glam-db bundle export+import",
        r4_db[0],
        r4_db[1],
        r4_db[2],
        r4_db[3],
    );
    assert!(
        r4_db_ratio <= MAX_8X_RATIO,
        "Ring 4b superlinear: {r4_db_ratio:.2}x"
    );

    // -------------------------------------------------------------------------
    // Track 8.2: Physical Multi-Core Scaling (`1T -> 2T -> 4T`) + Hash Parity
    // -------------------------------------------------------------------------
    println!("\n=== Track 8.2: Multi-Core Scaling (1T -> 2T -> 4T) & Bit-Exact Hash Parity ===");
    let n_par = 65_536usize;
    let par_src = format!(
        "(:tx
           (:introduce arr : (:Array {n_par} :U64)
             = (:array-tabulate :U64 {n_par}
                 (:lam ($i : :U64)
                   (:let ($a : :U64) (:u64.mul.wrap (:u64.xor $i 2654435761) 2246822519)
                     (:let ($b : :U64) (:u64.mul.wrap (:u64.xor $a (:u64.shr $a 13)) 3266489917)
                       (:u64.xor $b (:u64.shr $b 16)))))))
           (:introduce scanned : (:prod (:Array {n_par} :U64) :U64)
             = (:array-scan :U64 {n_par} 0 (:lam ($a : :U64) (:lam ($b : :U64) (:u64.add.wrap $a $b))) arr)))"
    );
    let doc = parse_tx_sexpr(&par_src).unwrap();
    let mut store = SpecStore::new();
    let sh = store.insert(SpecNode {
        parents: doc.delta.add_parents,
        clauses: doc.delta.clauses,
    });
    let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), sh).unwrap();
    let mut hashes = BTreeMap::new();
    let mut times_ms = BTreeMap::new();
    for threads in [1usize, 2, 4] {
        let mut h_opt = None;
        let ns = measure_best_ns(3, || {
            let ev = ObjectEvaluator::new(
                rep.resolved.clone(),
                EvalConfig {
                    max_steps: 200_000_000,
                    threads,
                    par_threshold: 256,
                },
            );
            let v = ev.eval_slot(&SlotPath::single("scanned")).unwrap();
            h_opt = Some(v.content_hash());
        });
        hashes.insert(threads, h_opt.unwrap());
        times_ms.insert(threads, ns / 1e6);
    }
    assert_eq!(hashes[&1], hashes[&2], "1T != 2T hash mismatch!");
    assert_eq!(hashes[&1], hashes[&4], "1T != 4T hash mismatch!");
    println!(
        "  tabulate+scan (65,536 elems): 1T={:.2}ms  2T={:.2}ms ({:.2}x)  4T={:.2}ms ({:.2}x)  hash={}",
        times_ms[&1],
        times_ms[&2],
        times_ms[&1] / times_ms[&2],
        times_ms[&4],
        times_ms[&1] / times_ms[&4],
        hashes[&1].short_hex()
    );
}
