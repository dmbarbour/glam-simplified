//! Spike 1 scaling & incremental caching benchmark (`n`, `2n`, `4n` + 1k-slot leaf override).

use std::time::Instant;

use glam_kernel::{Env, Usage};
use glam_obj::{
    CheckCache, ClauseKind, ObjTerm, ParentEdge, ReadDep, SlotBody, SlotClause, SlotPath, SpecNode,
    SpecStore, check_object, parse_tx_sexpr,
};

fn build_workspace(store: &mut SpecStore, n_callers: usize) -> glam_hash::SpecHash {
    let fn_ty = ObjTerm::arrow(Usage::Many, ObjTerm::u64_ty(), ObjTerm::u64_ty());
    let mut base = SpecNode::new().with_clause(SlotClause::new(
        SlotPath::single("fn_report"),
        ClauseKind::Introduce {
            contract: fn_ty,
            body: SlotBody::term(
                ObjTerm::lam(Usage::Many, ObjTerm::u64_ty(), ObjTerm::Var(0)),
                vec![],
            ),
        },
    ));
    for i in 0..n_callers {
        base = base.with_clause(SlotClause::new(
            SlotPath::single(format!("caller_{i:05}")),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(
                    ObjTerm::app(ObjTerm::slot("fn_report"), ObjTerm::u64_val(i as u64)),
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
                    ObjTerm::lam(Usage::Many, ObjTerm::u64_ty(), ObjTerm::u64_val(99)),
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

fn bench_parser() -> f64 {
    fn gen_wide(n: usize) -> String {
        let mut s = String::with_capacity(n * 52 + 32);
        s.push_str("(:tx");
        for i in 0..n {
            s.push_str(&format!(
                " (:introduce s_{i:05} : :U64 = (:u64.add.wrap {i} 1))"
            ));
        }
        s.push(')');
        s
    }

    fn gen_deep_let(n: usize) -> String {
        let mut s = String::with_capacity(n * 42 + 64);
        s.push_str("(:introduce deep : :U64 = (:let* (($x0 : :U64 0)");
        for i in 1..n {
            s.push_str(&format!(" ($x{i} : :U64 (:u64.add.wrap $x{} 1))", i - 1));
        }
        s.push_str(&format!(") $x{}))", n - 1));
        s
    }

    fn gen_hex_blob(n_bytes: usize) -> String {
        let mut s = String::with_capacity(n_bytes * 2 + 64);
        s.push_str("(:introduce blob : :Bytes = #x\"");
        for i in 0..n_bytes {
            s.push_str(&format!("{:02x}", i & 0xff));
        }
        s.push_str("\")");
        s
    }

    fn gen_escaped_str(n_chars: usize) -> String {
        let mut s = String::with_capacity(n_chars * 2 + 64);
        s.push_str("(:introduce text : :Str = \"");
        for i in 0..n_chars {
            match i % 16 {
                0 => s.push_str("\\n"),
                1 => s.push_str("\\\""),
                _ => s.push((b'a' + (i % 26) as u8) as char),
            }
        }
        s.push_str("\")");
        s
    }

    let time_parse = |src: &str, reps: usize| -> f64 {
        let warm = parse_tx_sexpr(src).expect("warm parse ok");
        assert!(!warm.delta.clauses.is_empty());
        let t0 = Instant::now();
        for _ in 0..reps {
            let doc = parse_tx_sexpr(src).expect("parse ok");
            assert!(!doc.delta.clauses.is_empty());
        }
        t0.elapsed().as_secs_f64() * 1000.0 / reps as f64
    };

    let w2 = time_parse(&gen_wide(2_000), 5);
    let w4 = time_parse(&gen_wide(4_000), 5);
    let w8 = time_parse(&gen_wide(8_000), 5);
    let wr = (w4 / w2.max(1e-6)).max(w8 / w4.max(1e-6));

    let d2 = time_parse(&gen_deep_let(2_000), 5);
    let d4 = time_parse(&gen_deep_let(4_000), 5);
    let d8 = time_parse(&gen_deep_let(8_000), 5);
    let dr = (d4 / d2.max(1e-6)).max(d8 / d4.max(1e-6));

    let h1 = time_parse(&gen_hex_blob(100_000), 5);
    let h2 = time_parse(&gen_hex_blob(200_000), 5);
    let h4 = time_parse(&gen_hex_blob(400_000), 5);
    let hr = (h2 / h1.max(1e-6)).max(h4 / h2.max(1e-6));

    let s1 = time_parse(&gen_escaped_str(100_000), 5);
    let s2 = time_parse(&gen_escaped_str(200_000), 5);
    let s4 = time_parse(&gen_escaped_str(400_000), 5);
    let sr = (s2 / s1.max(1e-6)).max(s4 / s2.max(1e-6));

    println!("parser wide: 2k={w2:.2}ms 4k={w4:.2}ms 8k={w8:.2}ms (max_doubling={wr:.2}x)");
    println!("parser deep :let*: 2k={d2:.2}ms 4k={d4:.2}ms 8k={d8:.2}ms (max_doubling={dr:.2}x)");
    println!(
        "lexer hex blob: 100KB={h1:.2}ms 200KB={h2:.2}ms 400KB={h4:.2}ms (max_doubling={hr:.2}x)"
    );
    println!(
        "lexer escaped str: 100KB={s1:.2}ms 200KB={s2:.2}ms 400KB={s4:.2}ms (max_doubling={sr:.2}x)"
    );
    wr.max(dr).max(hr).max(sr)
}

fn main() {
    let (cold_1k, inc_1k, chk_1k, hit_1k) = bench_size(1_000);
    let (cold_2k, inc_2k, _, _) = bench_size(2_000);
    let (cold_4k, inc_4k, _, _) = bench_size(4_000);

    let ratio_1_2 = cold_2k / cold_1k.max(1e-6);
    let ratio_2_4 = cold_4k / cold_2k.max(1e-6);
    let max_ratio = ratio_1_2.max(ratio_2_4);
    let parser_ratio = bench_parser();

    println!("n=1000: cold={cold_1k:.3}ms inc={inc_1k:.3}ms (checked={chk_1k}, cached={hit_1k})");
    println!("n=2000: cold={cold_2k:.3}ms inc={inc_2k:.3}ms (doubling={ratio_1_2:.2}x)");
    println!("n=4000: cold={cold_4k:.3}ms inc={inc_4k:.3}ms (doubling={ratio_2_4:.2}x)");
    println!("METRIC incremental_1k_ms={inc_1k:.4}");
    println!("METRIC cold_1k_ms={cold_1k:.4}");
    println!("METRIC doubling_ratio={max_ratio:.4}");
    println!("METRIC parser_doubling_ratio={parser_ratio:.4}");
}
