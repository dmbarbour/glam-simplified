//! Spike 3 benchmark:
//! - Cold vs. warm GoalHash-cached verification of Scenario A (`fn_log_add`)
//! - Timeout-guarded law mutation suite (including bounded infinite-loop mutant)
//! - Sidecar PCC `Dir` packaging

use std::time::{Duration, Instant};

use glam_hash::GoalHash;
use glam_verify::{
    BuiltInSymbolicSolver, FnLogAddBug, LawMutant, MutationCache, VerifyCache, build_fn_log_add,
    package_pcc_dir, run_law_mutations, verify_vc_set,
};

fn main() {
    let solver = BuiltInSymbolicSolver;
    let mut cache = VerifyCache::new();

    let (frag, pool) = build_fn_log_add(16, FnLogAddBug::None);
    let t0 = Instant::now();
    let r_cold = verify_vc_set(&solver, &mut cache, &frag.vcs).expect("cold verify ok");
    let cold_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

    let t1 = Instant::now();
    let r_warm = verify_vc_set(&solver, &mut cache, &frag.vcs).expect("warm verify ok");
    let warm_us = t1.elapsed().as_secs_f64() * 1_000_000.0;

    let (_, bin_hash) = package_pcc_dir(&frag, &pool, &r_cold.certificates).expect("pcc ok");

    // Run law mutation suite (3 real Hoare bugs + 1 bounded infinite loop).
    let mut lh = GoalHash::hasher();
    lh.write_str("fn_log_add_hoare_laws");
    let law_hash = GoalHash::from_digest(lh.finish());

    let mutants = vec![
        LawMutant::new("forget_restore_s0", law_hash, "m1", || {
            let (f, _) = build_fn_log_add(16, FnLogAddBug::ForgetRestoreS0);
            let mut c = VerifyCache::new();
            verify_vc_set(&BuiltInSymbolicSolver, &mut c, &f.vcs)
                .map(|_| ())
                .map_err(|(n, r)| format!("{n}: {r}"))
        }),
        LawMutant::new("misaligned_stack_frame", law_hash, "m2", || {
            let (f, _) = build_fn_log_add(16, FnLogAddBug::MisalignedFrame);
            let mut c = VerifyCache::new();
            verify_vc_set(&BuiltInSymbolicSolver, &mut c, &f.vcs)
                .map(|_| ())
                .map_err(|(n, r)| format!("{n}: {r}"))
        }),
        LawMutant::new("off_by_one_return", law_hash, "m3", || {
            let (f, _) = build_fn_log_add(16, FnLogAddBug::OffByOneReturn);
            let mut c = VerifyCache::new();
            verify_vc_set(&BuiltInSymbolicSolver, &mut c, &f.vcs)
                .map(|_| ())
                .map_err(|(n, r)| format!("{n}: {r}"))
        }),
        LawMutant::new_cancellable("infinite_loop_mutant", law_hash, "m4_loop", |cancel| {
            while !cancel.load(std::sync::atomic::Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(2));
            }
            Ok(())
        })
        .with_allow_timeout(true),
    ];
    let mut mut_cache = MutationCache::new();
    let mut_report = run_law_mutations(mutants, &mut mut_cache, Duration::from_millis(30));
    assert!(mut_report.all_caught());

    println!(
        "fn_log_add verify: cold={cold_us:.1}us (solved={}) warm={warm_us:.1}us (cached={}) bin={}",
        r_cold.solved_count,
        r_warm.cached_count,
        bin_hash.short_hex()
    );
    println!(
        "law mutations: killed={} timed_out={} survived={} elapsed={:.2}ms",
        mut_report.killed, mut_report.timed_out, mut_report.survived, mut_report.elapsed_ms
    );
    println!("METRIC verify_cold_ms={:.4}", cold_us / 1000.0);
    println!("METRIC verify_warm_ms={:.4}", warm_us / 1000.0);
    println!("METRIC mutation_suite_ms={:.4}", mut_report.elapsed_ms);
}
