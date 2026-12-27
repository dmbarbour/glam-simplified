//! Spike 2 benchmark:
//! 1. Direct-style RV64I emission throughput (25k / 50k / 100k ops) + prologue splits
//!    + shared WriteOncePool + Knaster-Tarski branch relaxation.
//! 2. `1-core == N-core` bit-identical BLAKE3 verification.
//! 3. 10,000-entry lazy `Dir` + 10,000-chunk `BlobRope` surgical slicing (`<= 100 ms`).
//!
//! Pass `--ops N` to run a clean single-size emission pass (for `perf stat -e instructions:u`).

use std::env;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use glam_eval::{
    Artifact, BlobRope, Dir, FragmentBuf, LabelId, LazyArtifact, LinearBuilder, WriteOncePool,
    layout_and_relax, par_emit,
};

/// Emit one 100-instruction function with prologue-after-body `split`, shared `.rodata`,
/// internal labels, and relaxable branches.
fn emit_100_op_fn(id: u32, out: &mut FragmentBuf, pool: &mut WriteOncePool<u64, Vec<u8>>) {
    let builder = LinearBuilder::<FragmentBuf>::new();
    let (mut pro, mut body) = builder.split();

    let l_entry = LabelId::new(id, 0);
    let l_zero = LabelId::new(id, 1);
    let l_done = LabelId::new(id, 2);

    // Body: 90 arithmetic/branch/pool ops
    body.inner_mut().emit_add(5, 10, 11);
    body.inner_mut().emit_relax_beqz(10, l_zero);
    for k in 0..80i32 {
        body.inner_mut().emit_addi(5, 5, k & 0x3f);
    }
    body.inner_mut().emit_mv(10, 5);
    body.inner_mut().emit_relax_j(l_done);

    body.inner_mut().define_label(l_zero);
    let str_key = (id % 64) as u64;
    pool.ensure(str_key, format!("rodata_str_{str_key:02}\0").into_bytes());
    body.inner_mut().emit_load_pool(10, str_key);
    body.inner_mut().emit_addi(10, 10, 0);

    body.inner_mut().define_label(l_done);
    // Epilogue: 4 ops
    body.inner_mut().emit_ld(8, 2, 0);
    body.inner_mut().emit_ld(1, 2, 8);
    body.inner_mut().emit_addi(2, 2, 16);
    body.inner_mut().emit_ret();

    // Prologue written AFTER body: 4 ops + label/publish
    pro.inner_mut().define_label(l_entry);
    pro.inner_mut().publish(format!("fn_{id:05}"), l_entry);
    pro.inner_mut().emit_addi(2, 2, -16);
    pro.inner_mut().emit_sd(1, 2, 8);
    pro.inner_mut().emit_sd(8, 2, 0);

    let combined = LinearBuilder::join(pro, body).finish();
    out.items.extend(combined.items);
    for (k, v) in combined.published {
        out.published.insert(k, v);
    }
}

/// Fast direct-style emission benchmark (single-threaded in-place `LinearBuilder`, 0 extra copies)
/// for accurate `instructions / op` measurement.
fn bench_direct_emit_only(num_fns: u32) -> (f64, usize, glam_hash::ArtifactHash) {
    let ids: Vec<u32> = (0..num_fns).collect();
    let t0 = Instant::now();
    let mut buf = FragmentBuf::with_capacity(num_fns as usize * 100);
    let mut pool = WriteOncePool::new();
    for &id in &ids {
        emit_100_op_fn(id, &mut buf, &mut pool);
    }
    let linked = layout_and_relax(&buf, &pool).expect("link ok");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    (ms, linked.blob.len(), linked.hash)
}

fn bench_parallel(num_fns: u32, workers: usize) -> (f64, glam_hash::ArtifactHash, usize) {
    let ids: Vec<u32> = (0..num_fns).collect();
    let t0 = Instant::now();
    let (buf, pool) = par_emit(&ids, workers, |&id, b, p| emit_100_op_fn(id, b, p));
    let linked = layout_and_relax(&buf, &pool).expect("link ok");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    (ms, linked.hash, linked.blob.len())
}

fn bench_lazy_10k() -> (f64, usize, usize) {
    let t0 = Instant::now();
    let dir_evals = Arc::new(AtomicUsize::new(0));
    let mut dir = Dir::new();
    for i in 0..10_000usize {
        let c = Arc::clone(&dir_evals);
        dir.insert(
            format!("bin/fn_{i:05}"),
            LazyArtifact::lazy(move || {
                c.fetch_add(1, Ordering::Relaxed);
                Artifact::Blob(BlobRope::from_bytes(vec![(i & 0xff) as u8; 128]))
            }),
        );
    }
    let Artifact::Blob(b) = dir.open_path(&["bin/fn_08192"]).expect("found") else {
        panic!("expected blob");
    };
    let _ = b.read_slice(0, 64);

    let rope_evals = Arc::new(AtomicUsize::new(0));
    let chunks: Vec<BlobRope> = (0..10_000usize)
        .map(|i| {
            let c = Arc::clone(&rope_evals);
            BlobRope::lazy(128, move || {
                c.fetch_add(1, Ordering::Relaxed);
                vec![(i % 251) as u8; 128]
            })
        })
        .collect();
    let rope = BlobRope::from_chunks(chunks);
    let _ = rope.read_slice(7777 * 128 + 32, 64);

    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    (
        ms,
        dir_evals.load(Ordering::Relaxed),
        rope_evals.load(Ordering::Relaxed),
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 3 && args[1] == "--emit-only-fns" {
        let num_fns: u32 = args[2].parse().expect("u32");
        let (ms, bytes, hash) = bench_direct_emit_only(num_fns);
        let ops = num_fns as usize * 95;
        println!("emit_only fns={num_fns} ops={ops} bytes={bytes} ms={ms:.3} hash={hash}");
        return;
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);

    let (t25, h25, _) = bench_parallel(250, 1);
    let (t50, h50, _) = bench_parallel(500, 1);
    let (t100_1, h100_1, bytes_100) = bench_parallel(1000, 1);
    let (t100_n, h100_n, _) = bench_parallel(1000, workers);
    assert_eq!(h100_1, h100_n, "1-core == N-core determinism check failed!");
    let _ = (h25, h50);

    let r1 = t50 / t25.max(1e-6);
    let r2 = t100_1 / t50.max(1e-6);
    let max_ratio = r1.max(r2);

    let (lazy_ms, dir_evals, rope_evals) = bench_lazy_10k();
    assert_eq!(dir_evals, 1);
    assert_eq!(rope_evals, 1);

    println!("25k ops (1T):   {t25:.3}ms");
    println!("50k ops (1T):   {t50:.3}ms (doubling={r1:.2}x)");
    println!(
        "100k ops (1T):  {t100_1:.3}ms (doubling={r2:.2}x, {bytes_100} B, hash={})",
        h100_1.short_hex()
    );
    println!(
        "100k ops ({workers}T):  {t100_n:.3}ms (bit-identical hash={})",
        h100_n.short_hex()
    );
    println!(
        "10k lazy slice: {lazy_ms:.3}ms (dir_evals={dir_evals}/10000, rope_evals={rope_evals}/10000)"
    );
    println!("METRIC emit_100k_1t_ms={t100_1:.4}");
    println!("METRIC emit_100k_par_ms={t100_n:.4}");
    println!("METRIC eval_doubling_ratio={max_ratio:.4}");
    println!("METRIC lazy_slice_10k_ms={lazy_ms:.4}");
}
