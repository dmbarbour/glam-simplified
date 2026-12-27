//! `glam-eval` — Proven algebraic concurrency (`Monoid`, `CommutativeMonoid`,
//! `JoinSemilattice`), fast in-place `LinearBuilder` with disjoint `split`,
//! lock-free parallel `WriteOncePool` & `ArgMin`, lazy Merkle `BlobRope`/`Dir`
//! output trees, and a direct-style RV64I fragment + branch-relaxation library.

pub mod algebra;
pub mod artifact;
pub mod asm;
pub mod builder;

pub use algebra::{ArgMin, CommutativeMonoid, JoinSemilattice, Monoid, PoolEntry, WriteOncePool};
pub use artifact::{Artifact, BlobRope, Dir, LazyArtifact};
pub use asm::{FragmentBuf, FragmentItem, LabelId, LayoutError, LinkedBinary, layout_and_relax};
pub use builder::{LinearBuilder, par_emit, reduce_balanced};

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn write_once_pool_obeys_join_semilattice_laws() {
        let mut a = WriteOncePool::new();
        a.ensure(1u64, b"hello".to_vec());
        a.ensure(2u64, b"x".to_vec());

        let mut b = WriteOncePool::new();
        b.ensure(1u64, b"hello".to_vec()); // identical -> idempotent!
        b.ensure(3u64, b"world".to_vec());

        let mut c = WriteOncePool::new();
        c.ensure(2u64, b"conflict".to_vec()); // disagrees with `a` on key 2!

        // Commutativity: a ⊔ b == b ⊔ a
        assert_eq!(a.clone().combine(b.clone()), b.clone().combine(a.clone()));
        assert_eq!(a.clone().combine(c.clone()), c.clone().combine(a.clone()));
        // Idempotence: a ⊔ a == a
        assert_eq!(a.clone().combine(a.clone()), a);
        // Associativity: (a ⊔ b) ⊔ c == a ⊔ (b ⊔ c)
        assert_eq!(
            a.clone().combine(b.clone()).combine(c.clone()),
            a.clone().combine(b.clone().combine(c.clone()))
        );
        // Clean merge finalizes; conflicting merge reports exact conflicting key 2!
        assert!(a.clone().combine(b).finalize().is_ok());
        assert_eq!(a.combine(c).finalize().unwrap_err(), vec![&2u64]);
    }

    #[test]
    fn argmin_parallel_reduction_is_deterministic_join_semilattice() {
        let candidates = vec![
            ArgMin::candidate(10u32, "seq_b"),
            ArgMin::candidate(5u32, "seq_z"),
            ArgMin::candidate(5u32, "seq_a"), // same cost 5, wins tie-break!
            ArgMin::candidate(8u32, "seq_c"),
        ];
        let mut rev = candidates.clone();
        rev.reverse();
        assert_eq!(
            reduce_balanced(candidates).into_best(),
            Some((5u32, "seq_a"))
        );
        assert_eq!(reduce_balanced(rev).into_best(), Some((5u32, "seq_a")));
    }

    #[test]
    fn prologue_after_body_split_and_branch_relaxation_converge() {
        let mut pool = WriteOncePool::new();
        let builder = LinearBuilder::<FragmentBuf>::new();
        let (mut pro, mut body) = builder.split();

        // Emit body FIRST (including a long forward jump that forces `c.beqz` -> `beq` -> `bne+jal`!).
        let l_entry = LabelId::new(0, 0);
        let l_far = LabelId::new(0, 1);
        body.inner_mut().emit_relax_beqz(10, l_far); // a0(x10) is in 8..=15 -> starts at 2B c.beqz!
        // Emit 1,200 4-byte instructions (~4,800 bytes > 4,094B `beq` reach -> forces Tier 2 8-byte `bne+jal`!)
        for _ in 0..1200 {
            body.inner_mut().emit_addi(10, 10, 1);
        }
        body.inner_mut().define_label(l_far);
        pool.ensure(42, b"zero!\0".to_vec());
        body.inner_mut().emit_load_pool(10, 42);
        body.inner_mut().emit_ret();

        // Now fill prologue AFTER body (saving ra & s0).
        pro.inner_mut().define_label(l_entry);
        pro.inner_mut().publish("_start", l_entry);
        pro.inner_mut().emit_addi(2, 2, -16);
        pro.inner_mut().emit_sd(1, 2, 8);
        pro.inner_mut().emit_sd(8, 2, 0);

        let full = LinearBuilder::join(pro, body).finish();
        let linked = layout_and_relax(&full, &pool).expect("relaxation converges");
        assert_eq!(linked.symbols.get("_start"), Some(&0));
        assert!(linked.relaxation_passes >= 2 && linked.relaxation_passes <= 3);
        assert_eq!(linked.relaxed_branches, 1);
        assert!(linked.blob.len() > 4800);
    }

    #[test]
    fn parallel_emission_is_bit_identical_between_1_core_and_4_cores() {
        let fn_ids: Vec<u32> = (0..200).collect();
        let emit_fn = |&id: &u32, buf: &mut FragmentBuf, pool: &mut WriteOncePool<u64, Vec<u8>>| {
            let l_entry = LabelId::new(id, 0);
            let l_zero = LabelId::new(id, 1);
            let l_done = LabelId::new(id, 2);
            buf.define_label(l_entry);
            buf.publish(format!("fn_{id:04}"), l_entry);
            buf.emit_add(5, 10, 11);
            buf.emit_relax_beqz(10, l_zero);
            buf.emit_mv(10, 5);
            buf.emit_relax_j(l_done);
            buf.define_label(l_zero);
            // Shared deduplicated strings across all 200 functions!
            let key = (id % 16) as u64;
            pool.ensure(key, format!("msg_{key}\0").into_bytes());
            buf.emit_load_pool(10, key);
            buf.define_label(l_done);
            buf.emit_ret();
        };

        let (text1, pool1) = par_emit(&fn_ids, 1, emit_fn);
        let (text4, pool4) = par_emit(&fn_ids, 4, emit_fn);

        let bin1 = layout_and_relax(&text1, &pool1).expect("1-core link");
        let bin4 = layout_and_relax(&text4, &pool4).expect("4-core link");

        assert_eq!(
            bin1.hash, bin4.hash,
            "1-core and 4-core hashes must match bit-for-bit"
        );
        assert_eq!(bin1.blob.to_bytes(), bin4.blob.to_bytes());
        assert_eq!(bin1.symbols, bin4.symbols);
        assert_eq!(pool1.len(), 16);
    }

    #[test]
    fn lazy_dir_and_blob_rope_only_evaluate_demanded_slice() {
        let evals = Arc::new(AtomicUsize::new(0));
        let mut dir = Dir::new();
        for i in 0..10_000usize {
            let counter = Arc::clone(&evals);
            dir.insert(
                format!("mod_{i:05}.bin"),
                LazyArtifact::lazy(move || {
                    counter.fetch_add(1, Ordering::Relaxed);
                    Artifact::Blob(BlobRope::from_bytes(vec![(i & 0xff) as u8; 64]))
                }),
            );
        }

        // Listing all 10,000 names evaluates ZERO thunks!
        assert_eq!(dir.list_names().count(), 10_000);
        assert_eq!(evals.load(Ordering::Relaxed), 0);

        // Opening 1 single file evaluates EXACTLY 1 thunk out of 10,000!
        let Artifact::Blob(b) = dir.open_path(&["mod_07777.bin"]).expect("exists") else {
            panic!("expected blob");
        };
        assert_eq!(evals.load(Ordering::Relaxed), 1);
        assert_eq!(b.read_slice(10, 4), vec![(7777 & 0xff) as u8; 4]);

        // Test `O(log N)` lazy `BlobRope` slicing across 10,000 lazy leaves!
        let rope_evals = Arc::new(AtomicUsize::new(0));
        let chunks: Vec<BlobRope> = (0..10_000usize)
            .map(|i| {
                let c = Arc::clone(&rope_evals);
                BlobRope::lazy(64, move || {
                    c.fetch_add(1, Ordering::Relaxed);
                    vec![(i % 251) as u8; 64]
                })
            })
            .collect();
        let rope = BlobRope::from_chunks(chunks);
        assert_eq!(rope.len(), 640_000);
        assert_eq!(rope_evals.load(Ordering::Relaxed), 0);

        // Read 32 bytes inside chunk 5000 (offset 5000 * 64 + 16) -> forces ONLY 1 leaf!
        let slice = rope.read_slice(5000 * 64 + 16, 32);
        assert_eq!(slice, vec![(5000 % 251) as u8; 32]);
        assert_eq!(rope_evals.load(Ordering::Relaxed), 1);
    }
}
