//! Spike 1 scaling & incremental caching benchmark (`n`, `2n`, `4n` + 1k-slot leaf override).

use std::time::Instant;

use glam_kernel::{Env, Term, Usage};
use glam_obj::{
    CheckCache, ClauseKind, ParentEdge, ReadDep, SlotBody, SlotClause, SlotPath, SpecNode,
    SpecStore, check_object,
};

fn build_workspace(store: &mut SpecStore, n_callers: usize) -> glam_hash::SpecHash {
    let fn_ty = Term::arrow(Usage::Many, Term::u64_ty(), Term::u64_ty());
    let mut base = SpecNode::new().with_clause(SlotClause::new(
        SlotPath::single("fn_report"),
        ClauseKind::Introduce {
            contract: fn_ty,
            body: SlotBody::term(Term::lam(Usage::Many, Term::u64_ty(), Term::Var(0)), vec![]),
        },
    ));
    for i in 0..n_callers {
        base = base.with_clause(SlotClause::new(
            SlotPath::single(format!("caller_{i:05}")),
            ClauseKind::Introduce {
                contract: Term::u64_ty(),
                body: SlotBody::term(
                    Term::app(Term::Global("fn_report".into()), Term::u64_val(i as u64)),
                    vec![ReadDep::interface(SlotPath::single("fn_report"))],
                ),
            },
        ));
    }
    store.insert(base)
}

fn bench_size(n: usize) -> (f64, f64, usize, usize) {
    let mut store = SpecStore::new();
    let mut cache = CheckCache::new();
    let env = Env::new();
    let base_h = build_workspace(&mut store, n);

    let t0 = Instant::now();
    let r_cold = check_object(&mut store, &mut cache, &env, base_h.clone()).expect("cold ok");
    let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(r_cold.checked_slots, n + 1);

    let mod_fast = SpecNode::new()
        .with_parent(ParentEdge::static_parent(base_h))
        .with_clause(SlotClause::new(
            SlotPath::single("fn_report"),
            ClauseKind::Override {
                contract: None,
                body: SlotBody::term(
                    Term::lam(Usage::Many, Term::u64_ty(), Term::u64_val(99)),
                    vec![],
                ),
                uses_prior: false,
            },
        ));
    let fast_h = store.insert(mod_fast);

    let t1 = Instant::now();
    let r_inc = check_object(&mut store, &mut cache, &env, fast_h).expect("inc ok");
    let inc_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(r_inc.checked_slots, 1);
    assert_eq!(r_inc.cached_slots, n);

    (cold_ms, inc_ms, r_inc.checked_slots, r_inc.cached_slots)
}

fn main() {
    let (cold_1k, inc_1k, chk_1k, hit_1k) = bench_size(1_000);
    let (cold_2k, inc_2k, _, _) = bench_size(2_000);
    let (cold_4k, inc_4k, _, _) = bench_size(4_000);

    let ratio_1_2 = cold_2k / cold_1k.max(1e-6);
    let ratio_2_4 = cold_4k / cold_2k.max(1e-6);
    let max_ratio = ratio_1_2.max(ratio_2_4);

    println!("n=1000: cold={cold_1k:.3}ms inc={inc_1k:.3}ms (checked={chk_1k}, cached={hit_1k})");
    println!("n=2000: cold={cold_2k:.3}ms inc={inc_2k:.3}ms (doubling={ratio_1_2:.2}x)");
    println!("n=4000: cold={cold_4k:.3}ms inc={inc_4k:.3}ms (doubling={ratio_2_4:.2}x)");
    println!("METRIC incremental_1k_ms={inc_1k:.4}");
    println!("METRIC cold_1k_ms={cold_1k:.4}");
    println!("METRIC doubling_ratio={max_ratio:.4}");
}
