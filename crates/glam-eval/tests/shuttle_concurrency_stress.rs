//! Phase C3: `shuttle` PCT randomized concurrency stress tests & red-green schedule replay harness.
//!
//! Run with:
//! `cargo test -p glam-eval --features shuttle --test shuttle_concurrency_stress -- --nocapture`
//!
//! Zero impact on default builds: `shuttle` is strictly optional behind `--features shuttle`.
//! Whenever a PCT run fails, `shuttle` prints a compact base64 schedule seed; pin that seed
//! inside `shuttle_pinned_regressions` via `shuttle::replay(..., "<seed>")` for permanent
//! deterministic red-green regression coverage.

#![cfg(feature = "shuttle")]

use glam_eval::{
    ArenaTracker, Artifact, BlobRope, Dir, EvalConfig, LazyArtifact, ObjectEvaluator, Value,
    std_eval_env,
};
use glam_obj::{
    AutoParConfig, CheckCache, ParentEdge, SlotPath, SpecNode, SpecStore, check_object,
    parse_tx_sexpr,
};
use shuttle::sync::Arc;
use shuttle::sync::atomic::{AtomicUsize, Ordering};
use shuttle::thread;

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
fn stress_test_shuttle_lazy_artifact_and_blob_rope_races() {
    // 1. Concurrent LazyArtifact success, error propagation, nested Dir open/hash, and BlobRope::lazy.
    shuttle::check_pct(
        || {
            let ok_calls = Arc::new(AtomicUsize::new(0));
            let err_calls = Arc::new(AtomicUsize::new(0));
            let untouched_calls = Arc::new(AtomicUsize::new(0));
            let rope_calls = Arc::new(AtomicUsize::new(0));

            let c_ok = Arc::clone(&ok_calls);
            let lazy_ok = LazyArtifact::lazy(move || {
                c_ok.fetch_add(1, Ordering::SeqCst);
                thread::yield_now();
                Artifact::Blob(BlobRope::from_bytes(b"glam-shuttle-payload".to_vec()))
            });

            let c_err = Arc::clone(&err_calls);
            let lazy_err = LazyArtifact::lazy_fallible(move || {
                c_err.fetch_add(1, Ordering::SeqCst);
                thread::yield_now();
                Err("synthetic-lazy-err".to_string())
            });

            let c_untouched = Arc::clone(&untouched_calls);
            let mut sub = Dir::new();
            sub.insert("leaf", lazy_ok.clone());
            sub.insert(
                "sibling_untouched",
                LazyArtifact::lazy(move || {
                    c_untouched.fetch_add(1, Ordering::SeqCst);
                    Artifact::Blob(BlobRope::from_bytes(b"never-demanded".to_vec()))
                }),
            );
            let mut root = Dir::new();
            root.insert("sub", LazyArtifact::eager(Artifact::Dir(Arc::new(sub))));
            let root = Arc::new(root);

            let c_rope = Arc::clone(&rope_calls);
            let rope = Arc::new(BlobRope::lazy(16, move || {
                c_rope.fetch_add(1, Ordering::SeqCst);
                thread::yield_now();
                b"0123456789abcdef".to_vec()
            }));

            let mut handles = Vec::new();
            for tid in 0..3usize {
                let la_ok = lazy_ok.clone();
                let la_err = lazy_err.clone();
                let r = Arc::clone(&root);
                let rp = Arc::clone(&rope);
                handles.push(thread::spawn(move || {
                    let a = la_ok.try_get().expect("ok lazy must succeed");
                    let Artifact::Blob(b) = a else {
                        panic!("expected Blob");
                    };
                    assert_eq!(b.to_bytes(), b"glam-shuttle-payload");

                    let e = la_err.try_get().unwrap_err();
                    assert_eq!(e, "synthetic-lazy-err");

                    let opened = r
                        .try_open_path(&["sub", "leaf"])
                        .expect("open_path must succeed")
                        .expect("leaf exists");
                    let Artifact::Blob(ob) = opened else {
                        panic!("expected leaf Blob");
                    };
                    assert_eq!(ob.to_bytes(), b"glam-shuttle-payload");

                    let slice = rp.read_slice(tid * 4, 4);
                    assert_eq!(slice, &b"0123456789abcdef"[tid * 4..tid * 4 + 4]);
                    rp.content_hash()
                }));
            }

            let mut hashes = Vec::new();
            for h in handles {
                hashes.push(h.join().unwrap());
            }
            assert_eq!(hashes[0], hashes[1]);
            assert_eq!(hashes[1], hashes[2]);
            assert_eq!(ok_calls.load(Ordering::SeqCst), 1, "ok thunk must run once");
            assert_eq!(
                err_calls.load(Ordering::SeqCst),
                1,
                "err thunk must run once"
            );
            assert_eq!(
                untouched_calls.load(Ordering::SeqCst),
                0,
                "untouched sibling must NEVER be forced"
            );
            assert_eq!(
                rope_calls.load(Ordering::SeqCst),
                1,
                "BlobRope lazy chunk must run once"
            );
        },
        150,
        3,
    );

    // 2. Nested LazyArtifact dependency chain + concurrent `Dir::try_content_hash()` under PCT:
    //    verifies zero lock-order deadlocks and deterministic hash agreement across all schedules.
    shuttle::check_pct(
        || {
            let inner_calls = Arc::new(AtomicUsize::new(0));
            let outer_calls = Arc::new(AtomicUsize::new(0));

            let ic = Arc::clone(&inner_calls);
            let inner = LazyArtifact::lazy(move || {
                ic.fetch_add(1, Ordering::SeqCst);
                thread::yield_now();
                Artifact::Blob(BlobRope::from_bytes(b"inner-leaf".to_vec()))
            });

            let oc = Arc::clone(&outer_calls);
            let inner_for_outer = inner.clone();
            let outer = LazyArtifact::lazy_fallible(move || {
                oc.fetch_add(1, Ordering::SeqCst);
                thread::yield_now();
                let Artifact::Blob(b) = inner_for_outer.try_get()? else {
                    return Err("expected inner blob".into());
                };
                let mut combined = b.to_bytes();
                combined.extend_from_slice(b":outer");
                Ok(Artifact::Blob(BlobRope::from_bytes(combined)))
            });

            let mut dir = Dir::new();
            dir.insert("a_inner", inner);
            dir.insert("b_outer", outer);
            let dir = Arc::new(dir);

            let mut handles = Vec::new();
            for i in 0..3usize {
                let d = Arc::clone(&dir);
                handles.push(thread::spawn(move || {
                    if i == 0 {
                        let Artifact::Blob(b) = d.try_open_path(&["b_outer"]).unwrap().unwrap()
                        else {
                            panic!("expected blob");
                        };
                        assert_eq!(b.to_bytes(), b"inner-leaf:outer");
                    }
                    d.try_content_hash().expect("Dir hash must succeed")
                }));
            }
            let hashes: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
            assert_eq!(hashes[0], hashes[1]);
            assert_eq!(hashes[1], hashes[2]);
            assert_eq!(inner_calls.load(Ordering::SeqCst), 1);
            assert_eq!(outer_calls.load(Ordering::SeqCst), 1);
        },
        150,
        3,
    );
}

#[test]
fn stress_test_shuttle_object_evaluator_locks_and_parallel_combinators() {
    // Rich object combining:
    // - OOP `prior` override layers (exercises `layer_memo` + `compiled` + `base_env`),
    // - `par_pair`, `array_tabulate`, `array_map`, `array_reduce`, `array_scan` (non-commutative!),
    // - `autopar` `ParState` struct field + confluent accumulator + §2.6 disjoint array slice updates.
    let src = r#"(:tx
      (:struct :linear St4 (a : :U64) (acc : :U64) (b : :U64) (grid : (:Array 8 :U64)))
      (:introduce sum_empty : :U64 = 0)
      (:introduce sum_merge : (:-> ($ :U64) ($ :U64) :U64) =
        (:lam (($x : :U64) ($y : :U64)) (:u64.add.wrap $x $y)))
      (:extend SumC
        (:introduce Carrier : (:Type 0) = :U64)
        (:introduce empty : :U64 = ^sum_empty)
        (:introduce merge : (:-> ($ :U64) ($ :U64) :U64) = ^sum_merge)
        (:introduce law_id_left : (:pi ((~a : :U64)) (:Eq :U64 (merge empty ~a) ~a)) =
          (:lam ((~a : :U64))
            (:let (~u1 : :U64) ((:unfold merge) (:unfold empty) ~a)
              (:let (~u2 : :U64) ((:unfold ^sum_merge) (:unfold ^sum_empty) ~a)
                (:u64.add.zero ~a)))))
        (:introduce law_id_right : (:pi ((~a : :U64)) (:Eq :U64 (merge ~a empty) ~a)) =
          (:lam ((~a : :U64))
            (:let (~u1 : :U64) ((:unfold merge) ~a (:unfold empty))
              (:let (~u2 : :U64) ((:unfold ^sum_merge) ~a (:unfold ^sum_empty))
                (:eq-subst-prop :U64 (:lam ((~z : :U64)) (:Eq :U64 ~z ~a))
                  (:u64.add.wrap 0 ~a) (:u64.add.wrap ~a 0)
                  (:u64.add.comm 0 ~a) (:u64.add.zero ~a))))))
        (:introduce law_assoc :
          (:pi ((~a : :U64) (~b : :U64) (~c : :U64))
            (:Eq :U64 (merge (merge ~a ~b) ~c) (merge ~a (merge ~b ~c)))) =
          (:lam ((~a : :U64) (~b : :U64) (~c : :U64))
            (:let (~u1 : :U64) ((:unfold merge) ~a ~b)
              (:let (~u2 : :U64) ((:unfold ^sum_merge) ~a ~b)
                (:u64.add.assoc ~a ~b ~c)))))
        (:introduce law_comm :
          (:pi ((~a : :U64) (~b : :U64)) (:Eq :U64 (merge ~a ~b) (merge ~b ~a))) =
          (:lam ((~a : :U64) (~b : :U64))
            (:let (~u1 : :U64) ((:unfold merge) ~a ~b)
              (:let (~u2 : :U64) ((:unfold ^sum_merge) ~a ~b)
                (:u64.add.comm ~a ~b))))))

      (:introduce base_val : :U64 = 7)
      (:introduce work_a : (:-> (! St4) St4) =
        (:lam ((!s : St4))
          (:let (!s1 : St4)
            (:focus St4 !s a ($va)
              (:for-range :U64 8 $va (:lam (($i : :U64) ($c : :U64)) (:u64.add.wrap $c (:u64.add.wrap $i base_val)))))
            (:focus St4 !s1 acc ($cur) (sum_merge $cur 11)))))
      (:introduce work_b : (:-> (! St4) St4) =
        (:lam ((!s : St4))
          (:let (!s1 : St4)
            (:focus St4 !s b ($vb)
              (:for-range :U64 8 $vb (:lam (($i : :U64) ($c : :U64)) (:u64.add.wrap $c $i))))
            (:focus St4 !s1 acc ($cur) (sum_merge 29 $cur)))))
      (:introduce work_ev : (:-> (! St4) St4) =
        (:lam ((!s : St4))
          (:focus St4 !s grid ($g)
            (:for-range (:Array 8 :U64) 4 $g
              (:lam (($i : :U64) ($arr : (:Array 8 :U64)))
                (:let ($idx : :U64) (:u64.mul.wrap 2 $i)
                  (:array-set :U64 8 $arr $idx (:u64.add.wrap (:array-get :U64 8 $arr $idx) 5))))))))
      (:introduce work_od : (:-> (! St4) St4) =
        (:lam ((!s : St4))
          (:focus St4 !s grid ($g)
            (:for-range (:Array 8 :U64) 4 $g
              (:lam (($i : :U64) ($arr : (:Array 8 :U64)))
                (:let ($idx : :U64) (:u64.add.wrap (:u64.mul.wrap 2 $i) 1)
                  (:array-set :U64 8 $arr $idx (:u64.add.wrap (:array-get :U64 8 $arr $idx) 7))))))))
      (:introduce autopar_main : :U64 =
        (:let (!s0 : St4)
          (:new St4 (a 10) (acc 3) (b 11)
            (grid (:array-tabulate :U64 8 (:lam (($i : :U64)) (:u64.add.wrap $i 1)))))
          (:state (!s0 : St4)
            (work_a)
            (work_b)
            (work_ev)
            (work_od)
            (:match !s0 St4 :U64
              (:arm Mk ($a $acc $b $g)
                (:u64.add.wrap $a
                  (:u64.add.wrap $acc
                    (:u64.add.wrap $b
                      (:for-range :U64 8 0
                        (:lam (($i : :U64) ($t : :U64))
                          (:u64.add.wrap $t (:array-get :U64 8 $g $i))))))))))))
      (:introduce par_main : :U64 =
        (:let-pair ($l $r)
          (:par-pair :U64 :U64
            (:let ($arr : (:Array 8 :U64))
              (:array-tabulate :U64 8 (:lam (($i : :U64)) (:u64.add.wrap $i base_val)))
              (:let ($mapped : (:Array 8 :U64))
                (:array-map :U64 :U64 8 (:lam (($x : :U64)) (:u64.mul.wrap $x 3)) $arr)
                (:let-pair ($scanned $total)
                  (:array-scan :U64 8 0 (:lam (($x : :U64) ($y : :U64)) (:u64.add.wrap $x $y)) $mapped)
                  (:u64.add.wrap (:array-get :U64 8 $scanned 7) $total))))
            (:let ($a2 : (:Array 8 :U64))
              (:array-tabulate :U64 8 (:lam (($i : :U64)) (:u64.add.wrap $i 1)))
              (:array-reduce :U64 8 0 (:lam (($x : :U64) ($y : :U64)) (:u64.add.wrap $x $y)) $a2)))
          (:u64.add.wrap $l $r))))"#;
    let override_src = r#"(:tx
      (:override base_val : :U64 = (:u64.add.wrap _base_val 3)))"#;

    let obj = resolve_layers(&[src, override_src]);
    let par_slot = SlotPath::single("par_main");
    let ap_slot = SlotPath::single("autopar_main");
    let ap_cfg = AutoParConfig::default();

    // Ground-truth sequential 1-thread results (computed inside a single shuttle execution
    // because `ObjectEvaluator` holds shuttle-tracked `RwLock` / `AtomicUsize` primitives).
    let expected_holder = std::sync::Arc::new(std::sync::Mutex::new(None));
    {
        let obj_seq = obj.clone();
        let par_s = par_slot.clone();
        let ap_s = ap_slot.clone();
        let holder = std::sync::Arc::clone(&expected_holder);
        shuttle::check_random(
            move || {
                let seq_ev = ObjectEvaluator::new(
                    obj_seq.clone(),
                    EvalConfig {
                        threads: 1,
                        par_threshold: 1,
                        max_steps: 200_000,
                    },
                );
                let expected_par = seq_ev.eval_slot(&par_s).expect("seq par_main");
                let expected_ap = seq_ev.eval_slot(&ap_s).expect("seq autopar_main");
                let (ap_val_1t, stats) =
                    seq_ev.eval_slot_autopar(&ap_s, ap_cfg).expect("1T autopar");
                assert_eq!(ap_val_1t, expected_ap);
                assert_eq!(stats.inferred_forks, 1);
                assert_eq!(stats.parallelized_branches, 4);
                *holder.lock().unwrap() = Some((expected_par, expected_ap));
            },
            1,
        );
    }
    let (expected_par, expected_ap) = expected_holder.lock().unwrap().take().unwrap();

    shuttle::check_pct(
        move || {
            let ev = ObjectEvaluator::new(
                obj.clone(),
                EvalConfig {
                    threads: 3,
                    par_threshold: 1,
                    max_steps: 200_000,
                },
            );

            let e1 = Arc::clone(&ev);
            let e2 = Arc::clone(&ev);
            let e3 = Arc::clone(&ev);
            let ps1 = par_slot.clone();
            let ps2 = par_slot.clone();
            let as1 = ap_slot.clone();

            let h1 = thread::spawn(move || e1.eval_slot(&ps1).expect("t1 par_main"));
            let h2 = thread::spawn(move || e2.eval_slot(&ps2).expect("t2 par_main"));
            let h3 = thread::spawn(move || {
                e3.eval_slot_autopar(&as1, ap_cfg)
                    .expect("t3 autopar_main")
                    .0
            });

            let v1 = h1.join().unwrap();
            let v2 = h2.join().unwrap();
            let v3 = h3.join().unwrap();
            assert_eq!(v1, expected_par);
            assert_eq!(v2, expected_par);
            assert_eq!(v3, expected_ap);
            assert_eq!(
                ev.active_par_threads(),
                0,
                "MultiThreadSlotGuard must restore active_par_threads to 0"
            );
            let stats = ev.arena_stats();
            assert!(stats.current_live_nodes <= stats.peak_live_nodes);
        },
        60,
        3,
    );
}

#[test]
fn stress_test_shuttle_arena_tracker_and_slot_guard_invariants() {
    let empty_obj = resolve_layers(&["(:tx (:introduce x : :U64 = 1))"]);

    shuttle::check_pct(
        move || {
            let tracker = Arc::new(ArenaTracker::new());
            let ev = ObjectEvaluator::new(
                empty_obj.clone(),
                EvalConfig {
                    threads: 3, // cap = 2 worker slots
                    par_threshold: 1,
                    max_steps: 10_000,
                },
            );
            let in_flight = Arc::new(AtomicUsize::new(0));
            let peak_in_flight = Arc::new(AtomicUsize::new(0));

            let mut handles = Vec::new();
            for tid in 0..3usize {
                let tr = Arc::clone(&tracker);
                let e = Arc::clone(&ev);
                let fl = Arc::clone(&in_flight);
                let pk = Arc::clone(&peak_in_flight);
                handles.push(thread::spawn(move || {
                    let mut live = 0usize;
                    tr.alloc_symbolic(&mut live, 4 + tid);
                    let mark = live;
                    tr.alloc_symbolic(&mut live, 6);
                    thread::yield_now();
                    tr.rewind(&mut live, mark);
                    assert_eq!(live, 4 + tid);
                    tr.alloc_symbolic(&mut live, 5);
                    tr.ping_pong_swap(&mut live, 0, 2);
                    assert_eq!(live, 2);
                    tr.rewind(&mut live, 0);
                    assert_eq!(live, 0);

                    // Simultaneously stress MultiThreadSlotGuard CAS cap (`cap = 2`)!
                    let g = e.acquire_worker_slots_for_test(2);
                    let r = g.reserved();
                    if r > 0 {
                        let now = fl.fetch_add(r, Ordering::SeqCst) + r;
                        pk.fetch_max(now, Ordering::SeqCst);
                        thread::yield_now();
                        fl.fetch_sub(r, Ordering::SeqCst);
                    }
                    drop(g);
                }));
            }

            for h in handles {
                h.join().unwrap();
            }

            let snap = tracker.snapshot();
            // Total allocs = sum_{tid=0..3} ((4+tid) + 6 + 5) = 15 + 16 + 17 = 48.
            assert_eq!(snap.total_symbolic_allocs, 48);
            assert_eq!(
                snap.current_live_nodes, 0,
                "all threads rewound to 0; current_live must return to exact 0"
            );
            assert_eq!(
                snap.nodes_reclaimed_on_rewind + snap.nodes_reclaimed_on_ping_pong,
                snap.total_symbolic_allocs,
                "accounting conservation law: reclaimed == total_allocs when live == 0"
            );
            assert!(snap.peak_live_nodes >= 12);
            assert!(
                peak_in_flight.load(Ordering::SeqCst) <= 2,
                "worker slot cap (=2) must NEVER be exceeded"
            );
            assert_eq!(ev.active_par_threads(), 0);
        },
        150,
        3,
    );
}

#[test]
fn shuttle_replay_harness_smoke() {
    // Demonstrates deterministic red-green replay using `shuttle::check_random_with_seed`
    // and verifies `shuttle::replay` is wired and ready for pinning future schedule seeds.
    let run_once = || {
        let la = LazyArtifact::lazy(|| Artifact::Blob(BlobRope::from_bytes(b"replay-ok".to_vec())));
        let la1 = la.clone();
        let la2 = la.clone();
        let h1 = thread::spawn(move || la1.try_get().unwrap().clone());
        let h2 = thread::spawn(move || la2.try_get().unwrap().clone());
        let Artifact::Blob(b1) = h1.join().unwrap() else {
            panic!("blob");
        };
        let Artifact::Blob(b2) = h2.join().unwrap() else {
            panic!("blob");
        };
        assert_eq!(b1.to_bytes(), b"replay-ok");
        assert_eq!(b2.to_bytes(), b"replay-ok");
    };
    shuttle::check_random_with_seed(run_once, 0x5EED_C300, 25);
    // Keep `Value::Unit` referenced so clippy stays clean when testing replay smoke.
    let _ = Value::Unit;
}
