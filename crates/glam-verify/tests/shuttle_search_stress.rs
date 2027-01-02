//! Phase C3: `shuttle` PCT controlled concurrency stress test for `parallel_argmin_search`.
//!
//! Run with:
//! `cargo test -p glam-verify --features shuttle --test shuttle_search_stress -- --nocapture`

#![cfg(feature = "shuttle")]

use glam_verify::{SearchCandidate, parallel_argmin_search};
use shuttle::thread;

#[test]
fn stress_test_shuttle_parallel_argmin_search() {
    let make_candidates = || {
        vec![
            SearchCandidate {
                cost: 1,
                canonical_key: "cost1_invalid_a".into(),
                item: (1u64, false, "a"),
            },
            SearchCandidate {
                cost: 1,
                canonical_key: "cost1_invalid_b".into(),
                item: (1u64, false, "b"),
            },
            SearchCandidate {
                cost: 2,
                canonical_key: "cost2_win_z".into(),
                item: (2u64, true, "z"),
            },
            SearchCandidate {
                cost: 2,
                canonical_key: "cost2_lose".into(),
                item: (2u64, false, "lose"),
            },
            SearchCandidate {
                cost: 2,
                canonical_key: "cost2_win_a".into(),
                item: (2u64, true, "a"),
            },
            SearchCandidate {
                cost: 2,
                canonical_key: "cost2_win_m".into(),
                item: (2u64, true, "m"),
            },
            SearchCandidate {
                cost: 3,
                canonical_key: "cost3_pruned".into(),
                item: (3u64, true, "pruned"),
            },
        ]
    };

    shuttle::check_pct(
        move || {
            let res = parallel_argmin_search(make_candidates(), 3, &|&(cost, ok, tag)| {
                // Deliberately yield on canonical winner so slower/later workers finish first!
                if tag == "a" {
                    thread::yield_now();
                    thread::yield_now();
                } else {
                    thread::yield_now();
                }
                assert!(
                    cost <= 2,
                    "higher cost bucket MUST be pruned once cost 2 wins"
                );
                ok.then_some(format!("witness:{tag}"))
            })
            .expect("must find minimal winner");

            assert_eq!(res.best_cost, 2);
            assert_eq!(res.canonical_key, "cost2_win_a");
            assert_eq!(res.witness, "witness:a");
            assert_eq!(res.levels_searched, 2);
            assert_eq!(res.candidates_evaluated, 6);
            assert_eq!(res.candidates_pruned, 1);
        },
        200,
        3,
    );
}
