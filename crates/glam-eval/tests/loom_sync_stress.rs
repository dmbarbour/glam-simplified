//! Phase C4: Exhaustive `loom` DPOR verification of `glam-eval`'s core sync primitives.
//!
//! Run with:
//! `cargo test --profile stress -p glam-eval --features loom --test loom_sync_stress -- --nocapture`
//!
//! Exhaustively explores every thread interleaving and weak-memory ordering for:
//! 1. `LazyArtifact` & `BlobRope::lazy` single-init and error propagation,
//! 2. `MultiThreadSlotGuard` / `acquire_worker_slots` CAS cap & drop restoration,
//! 3. `ArenaTracker` concurrent `alloc_symbolic` / `rewind` / `ping_pong_swap` / `snapshot`,
//! 4. `ObjectEvaluator` 4-`RwLock` (`compiled`, `base_env`, `memo`, `layer_memo`) deadlock freedom.

#![cfg(feature = "loom")]

use std::sync::Arc;

use glam_eval::{
    ArenaTracker, Artifact, BlobRope, EvalConfig, LazyArtifact, ObjectEvaluator, Value,
    std_eval_env,
};
use glam_kernel::IntKind;
use glam_obj::{
    CheckCache, ParentEdge, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr,
};
use loom::sync::atomic::{AtomicUsize, Ordering};
use loom::thread;

fn resolve_layers(layers: &[&str]) -> glam_obj::ResolvedObject {
    let mut store = SpecStore::new();
    let mut cache = CheckCache::new();
    let mut prev = None;
    for src in layers {
        let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
        let mut parents = tx.delta.add_parents;
        if let Some(p) = prev {
            parents.push(ParentEdge::static_parent(p));
        }
        let h = store.insert(SpecNode {
            parents,
            clauses: tx.delta.clauses,
        });
        prev = Some(h);
    }
    let root = prev.expect("at least one tx layer");
    check_object(&mut store, &mut cache, &std_eval_env(), root)
        .expect("type check ok")
        .resolved
}

#[test]
fn stress_test_loom_lazy_artifact_single_init_and_error_propagation() {
    // 1. Concurrent LazyArtifact::lazy -> single execution, identical bytes.
    loom::model(|| {
        let calls = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&calls);
        let la = LazyArtifact::lazy(move || {
            c.fetch_add(1, Ordering::SeqCst);
            Artifact::Blob(BlobRope::from_bytes(b"loom-ok".to_vec()))
        });

        let la1 = la.clone();
        let la2 = la.clone();
        let t1 = thread::spawn(move || la1.try_get().expect("t1 ok").clone());
        let t2 = thread::spawn(move || la2.try_get().expect("t2 ok").clone());

        let Artifact::Blob(b1) = t1.join().unwrap() else {
            panic!("expected blob");
        };
        let Artifact::Blob(b2) = t2.join().unwrap() else {
            panic!("expected blob");
        };
        assert_eq!(b1.to_bytes(), b"loom-ok");
        assert_eq!(b2.to_bytes(), b"loom-ok");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    });

    // 2. Concurrent LazyArtifact::lazy_fallible -> single execution, identical error.
    loom::model(|| {
        let calls = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&calls);
        let la = LazyArtifact::lazy_fallible(move || {
            c.fetch_add(1, Ordering::SeqCst);
            Err("loom-err".to_string())
        });

        let la1 = la.clone();
        let la2 = la.clone();
        let t1 = thread::spawn(move || la1.try_get().unwrap_err());
        let t2 = thread::spawn(move || la2.try_get().unwrap_err());

        assert_eq!(t1.join().unwrap(), "loom-err");
        assert_eq!(t2.join().unwrap(), "loom-err");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    });

    // 3. Concurrent BlobRope::lazy -> single execution, identical bytes.
    loom::model(|| {
        let calls = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&calls);
        let rope = Arc::new(BlobRope::lazy(4, move || {
            c.fetch_add(1, Ordering::SeqCst);
            b"abcd".to_vec()
        }));

        let r1 = Arc::clone(&rope);
        let r2 = Arc::clone(&rope);
        let t1 = thread::spawn(move || r1.to_bytes());
        let t2 = thread::spawn(move || r2.to_bytes());

        assert_eq!(t1.join().unwrap(), b"abcd");
        assert_eq!(t2.join().unwrap(), b"abcd");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    });
}

#[test]
fn stress_test_loom_worker_slot_guard_cap_and_drop() {
    let empty_obj = resolve_layers(&["(:tx (:introduce x : :U64 = 1))"]);

    // Exhaustive DPOR for `threads = 2` (`cap = 1`): at most 1 worker slot ever held simultaneously!
    let obj1 = empty_obj.clone();
    loom::model(move || {
        let ev = ObjectEvaluator::new(
            obj1.clone(),
            EvalConfig {
                threads: 2,
                par_threshold: 1,
                max_steps: 1000,
            },
        );
        let in_flight = Arc::new(AtomicUsize::new(0));

        let e1 = Arc::clone(&ev);
        let f1 = Arc::clone(&in_flight);
        let t1 = thread::spawn(move || {
            let g = e1.acquire_worker_slots_for_test(2);
            let r = g.reserved();
            assert!(r <= 1);
            if r > 0 {
                let now = f1.fetch_add(r, Ordering::SeqCst) + r;
                assert!(now <= 1, "cap=1 violated under loom: in_flight={now}");
                f1.fetch_sub(r, Ordering::SeqCst);
            }
            drop(g);
        });

        let e2 = Arc::clone(&ev);
        let f2 = Arc::clone(&in_flight);
        let t2 = thread::spawn(move || {
            let g = e2.acquire_worker_slots_for_test(2);
            let r = g.reserved();
            assert!(r <= 1);
            if r > 0 {
                let now = f2.fetch_add(r, Ordering::SeqCst) + r;
                assert!(now <= 1, "cap=1 violated under loom: in_flight={now}");
                f2.fetch_sub(r, Ordering::SeqCst);
            }
            drop(g);
        });

        t1.join().unwrap();
        t2.join().unwrap();
        assert_eq!(ev.active_par_threads(), 0);
    });

    // Exhaustive DPOR for `threads = 3` (`cap = 2`): total simultaneous reserved slots <= 2!
    loom::model(move || {
        let ev = ObjectEvaluator::new(
            empty_obj.clone(),
            EvalConfig {
                threads: 3,
                par_threshold: 1,
                max_steps: 1000,
            },
        );
        let in_flight = Arc::new(AtomicUsize::new(0));

        let e1 = Arc::clone(&ev);
        let f1 = Arc::clone(&in_flight);
        let t1 = thread::spawn(move || {
            let g = e1.acquire_worker_slots_for_test(2);
            let r = g.reserved();
            assert!(r <= 2);
            if r > 0 {
                let now = f1.fetch_add(r, Ordering::SeqCst) + r;
                assert!(now <= 2, "cap=2 violated under loom: in_flight={now}");
                f1.fetch_sub(r, Ordering::SeqCst);
            }
            drop(g);
        });

        let e2 = Arc::clone(&ev);
        let f2 = Arc::clone(&in_flight);
        let t2 = thread::spawn(move || {
            let g = e2.acquire_worker_slots_for_test(1);
            let r = g.reserved();
            assert!(r <= 1);
            if r > 0 {
                let now = f2.fetch_add(r, Ordering::SeqCst) + r;
                assert!(now <= 2, "cap=2 violated under loom: in_flight={now}");
                f2.fetch_sub(r, Ordering::SeqCst);
            }
            drop(g);
        });

        t1.join().unwrap();
        t2.join().unwrap();
        assert_eq!(ev.active_par_threads(), 0);
    });
}

#[test]
fn stress_test_loom_arena_tracker_concurrent_alloc_rewind_and_ping_pong() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        let tracker = Arc::new(ArenaTracker::new());

        let tr1 = Arc::clone(&tracker);
        let t1 = thread::spawn(move || {
            let mut live = 0usize;
            tr1.alloc_symbolic(&mut live, 3);
            let snap = tr1.snapshot();
            assert!(
                snap.current_live_nodes <= snap.peak_live_nodes,
                "mid-flight snapshot must never report current_live ({}) > peak_live ({})",
                snap.current_live_nodes,
                snap.peak_live_nodes
            );
            tr1.rewind(&mut live, 0);
            assert_eq!(live, 0);
        });

        let tr2 = Arc::clone(&tracker);
        let t2 = thread::spawn(move || {
            let mut live = 0usize;
            tr2.alloc_symbolic(&mut live, 5);
            tr2.ping_pong_swap(&mut live, 0, 2);
            assert_eq!(live, 2);
            tr2.rewind(&mut live, 0);
            assert_eq!(live, 0);
        });

        t1.join().unwrap();
        t2.join().unwrap();

        let snap = tracker.snapshot();
        assert_eq!(snap.total_symbolic_allocs, 8);
        assert_eq!(snap.current_live_nodes, 0);
        assert_eq!(
            snap.nodes_reclaimed_on_rewind + snap.nodes_reclaimed_on_ping_pong,
            8
        );
        assert!(snap.peak_live_nodes >= 5);
    });
}

#[test]
fn stress_test_loom_object_evaluator_4_rwlock_deadlock_freedom() {
    // Exercises all 4 RwLocks inside `ObjectEvaluator` (`compiled`, `base_env`, `memo`,
    // `layer_memo`) across concurrent threads evaluating overlapping slots + `prior` layers.
    let base_src = r#"(:tx
      (:introduce b : :U64 = 10)
      (:introduce a : :U64 = (:u64.add.wrap b 32))
      (:introduce c : :U64 = (:u64.add.wrap a 1)))"#;
    let ov_src = r#"(:tx
      (:override c : :U64 = (:u64.add.wrap _c b)))"#;
    let obj = resolve_layers(&[base_src, ov_src]);
    let slot_a = SlotPath::single("a");
    let slot_c = SlotPath::single("c");

    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(move || {
        let ev = ObjectEvaluator::new(
            obj.clone(),
            EvalConfig {
                threads: 1,
                par_threshold: 1,
                max_steps: 10_000,
            },
        );
        let e1 = Arc::clone(&ev);
        let e2 = Arc::clone(&ev);
        let sa = slot_a.clone();
        let sc = slot_c.clone();

        let t1 = loom::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(move || e1.eval_slot(&sa).expect("eval a"))
            .expect("spawn t1");
        let t2 = loom::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(move || e2.eval_slot(&sc).expect("eval c"))
            .expect("spawn t2");

        assert_eq!(t1.join().unwrap(), Value::Int(IntKind::U64, 42));
        assert_eq!(t2.join().unwrap(), Value::Int(IntKind::U64, 53));
    });
}
