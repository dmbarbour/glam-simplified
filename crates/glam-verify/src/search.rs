//! Deterministic parallel `ArgMin` branch-and-bound program search and CEGIS-accelerated
//! verified bitvector / instruction-selection superoptimization (`#![forbid(unsafe_code)]`).
//!
//! Determinism guarantee: candidates are partitioned by ascending cost level and evaluated
//! in parallel across `threads` via `std::thread::scope`. The first cost level containing at
//! least one certified candidate prunes all higher-cost levels and deterministically selects
//! the winner with the minimum canonical tie-break key—producing bit-identical results
//! regardless of thread count or scheduling order.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::bitblast::{eval_expr_concrete, eval_pred_concrete};
use crate::vc::{
    Pred, ProofCertificate, SolverBackend, SymExpr, VerificationCondition, VerifyOutcome,
};

/// One candidate in an `ArgMin` search space.
#[derive(Clone, Debug)]
pub struct SearchCandidate<C> {
    pub cost: u64,
    pub canonical_key: String,
    pub item: C,
}

/// Result of a deterministic parallel `ArgMin` search.
#[derive(Clone, Debug)]
pub struct ArgMinResult<C, W> {
    pub best_cost: u64,
    pub canonical_key: String,
    pub item: C,
    pub witness: W,
    pub levels_searched: usize,
    pub candidates_evaluated: usize,
    pub candidates_pruned: usize,
}

/// Deterministic fork-join `ArgMin` branch-and-bound search.
///
/// Groups `candidates` by ascending `cost`, evaluates each cost level across `threads`
/// worker threads, stops as soon as the minimal valid cost level finds `>= 1` winner,
/// and breaks ties strictly by `canonical_key`.
pub fn parallel_argmin_search<C, W, F>(
    candidates: Vec<SearchCandidate<C>>,
    threads: usize,
    evaluate: &F,
) -> Option<ArgMinResult<C, W>>
where
    C: Clone + Send + Sync,
    W: Send,
    F: Fn(&C) -> Option<W> + Send + Sync,
{
    let total = candidates.len();
    let mut by_cost: BTreeMap<u64, Vec<SearchCandidate<C>>> = BTreeMap::new();
    for cand in candidates {
        by_cost.entry(cand.cost).or_default().push(cand);
    }

    let n_threads = threads.max(1);
    let mut evaluated = 0usize;

    for (level_idx, (cost, mut bucket)) in by_cost.into_iter().enumerate() {
        let levels_searched = level_idx + 1;
        bucket.sort_by(|a, b| a.canonical_key.cmp(&b.canonical_key));
        let bucket_len = bucket.len();

        let hits: Vec<(String, usize, C, W)> = if n_threads == 1 || bucket_len <= 1 {
            bucket
                .iter()
                .enumerate()
                .filter_map(|(i, c)| {
                    evaluate(&c.item).map(|w| (c.canonical_key.clone(), i, c.item.clone(), w))
                })
                .collect()
        } else {
            let workers = n_threads.min(bucket_len);
            let next_idx = AtomicUsize::new(0);
            let bucket_ref = &bucket;
            let next_ref = &next_idx;

            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers);
                for _ in 0..workers {
                    handles.push(s.spawn(move || {
                        let mut local_hits = Vec::new();
                        loop {
                            let i = next_ref.fetch_add(1, Ordering::Relaxed);
                            if i >= bucket_ref.len() {
                                break;
                            }
                            let c = &bucket_ref[i];
                            if let Some(w) = evaluate(&c.item) {
                                local_hits.push((c.canonical_key.clone(), i, c.item.clone(), w));
                            }
                        }
                        local_hits
                    }));
                }
                let mut all_hits = Vec::new();
                for h in handles {
                    all_hits.extend(h.join().expect("argmin worker panicked"));
                }
                all_hits
            })
        };

        evaluated += bucket_len;
        if let Some((key, _, item, witness)) = hits
            .into_iter()
            .min_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)))
        {
            return Some(ArgMinResult {
                best_cost: cost,
                canonical_key: key,
                item,
                witness,
                levels_searched,
                candidates_evaluated: evaluated,
                candidates_pruned: total.saturating_sub(evaluated),
            });
        }
    }
    None
}

/// Operand in a straight-line SSA instruction sequence for superoptimization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SsaOpnd {
    /// Input register index (`0..num_inputs`).
    Input(usize),
    /// Output of a prior SSA instruction (`0..inst_idx`).
    Temp(usize),
    /// Immediate constant from the search palette.
    Imm(u64),
}

/// Machine-native 64-bit arithmetic/bitwise op (directly lowerable to RV64I / x86-64).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SsaOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Shl,
    LShr,
    AShr,
}

impl SsaOp {
    pub fn mnemonic(self) -> &'static str {
        match self {
            SsaOp::Add => "add",
            SsaOp::Sub => "sub",
            SsaOp::And => "and",
            SsaOp::Or => "or",
            SsaOp::Xor => "xor",
            SsaOp::Shl => "shl",
            SsaOp::LShr => "lshr",
            SsaOp::AShr => "ashr",
        }
    }

    pub fn is_commutative(self) -> bool {
        matches!(self, SsaOp::Add | SsaOp::And | SsaOp::Or | SsaOp::Xor)
    }
}

/// One straight-line SSA instruction `t_k = op(lhs, rhs)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SsaInst {
    pub op: SsaOp,
    pub lhs: SsaOpnd,
    pub rhs: SsaOpnd,
}

/// Candidate straight-line program whose final instruction produces the result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StraightLineProg {
    pub input_names: Vec<String>,
    pub insts: Vec<SsaInst>,
}

impl StraightLineProg {
    /// Canonical deterministic string key for tie-breaking and reporting.
    pub fn canonical_repr(&self) -> String {
        let mut out = String::new();
        for (idx, inst) in self.insts.iter().enumerate() {
            if idx > 0 {
                out.push_str("; ");
            }
            out.push_str(&format!(
                "t{idx} = {}({}, {})",
                inst.op.mnemonic(),
                self.fmt_opnd(inst.lhs),
                self.fmt_opnd(inst.rhs)
            ));
        }
        out
    }

    fn fmt_opnd(&self, o: SsaOpnd) -> String {
        match o {
            SsaOpnd::Input(i) => self.input_names[i].clone(),
            SsaOpnd::Temp(t) => format!("t{t}"),
            SsaOpnd::Imm(c) => format!("0x{c:x}"),
        }
    }

    /// Convert to a symbolic `SymExpr` for formal `QF_ABV` equivalence verification.
    pub fn to_sym_expr(&self) -> SymExpr {
        let mut temps: Vec<SymExpr> = Vec::with_capacity(self.insts.len());
        for inst in &self.insts {
            let l = self.opnd_to_expr(inst.lhs, &temps);
            let r = self.opnd_to_expr(inst.rhs, &temps);
            let e = match inst.op {
                SsaOp::Add => SymExpr::Add(Box::new(l), Box::new(r)),
                SsaOp::Sub => SymExpr::Sub(Box::new(l), Box::new(r)),
                SsaOp::And => SymExpr::And(Box::new(l), Box::new(r)),
                SsaOp::Or => SymExpr::Or(Box::new(l), Box::new(r)),
                SsaOp::Xor => SymExpr::Xor(Box::new(l), Box::new(r)),
                SsaOp::Shl => SymExpr::Shl(Box::new(l), Box::new(r)),
                SsaOp::LShr => SymExpr::LShr(Box::new(l), Box::new(r)),
                SsaOp::AShr => SymExpr::AShr(Box::new(l), Box::new(r)),
            };
            temps.push(e);
        }
        temps.pop().unwrap_or(SymExpr::Const(0))
    }

    fn opnd_to_expr(&self, o: SsaOpnd, temps: &[SymExpr]) -> SymExpr {
        match o {
            SsaOpnd::Input(i) => SymExpr::Sym(self.input_names[i].clone()),
            SsaOpnd::Temp(t) => temps[t].clone(),
            SsaOpnd::Imm(c) => SymExpr::Const(c),
        }
    }

    /// Fast concrete evaluation (`O(insts.len())`, nanoseconds) for Stage A CEGIS filtering.
    pub fn eval_concrete(&self, inputs: &[u64]) -> u64 {
        let mut temps = vec![0u64; self.insts.len()];
        for (idx, inst) in self.insts.iter().enumerate() {
            let l = match inst.lhs {
                SsaOpnd::Input(i) => inputs[i],
                SsaOpnd::Temp(t) => temps[t],
                SsaOpnd::Imm(c) => c,
            };
            let r = match inst.rhs {
                SsaOpnd::Input(i) => inputs[i],
                SsaOpnd::Temp(t) => temps[t],
                SsaOpnd::Imm(c) => c,
            };
            temps[idx] = match inst.op {
                SsaOp::Add => l.wrapping_add(r),
                SsaOp::Sub => l.wrapping_sub(r),
                SsaOp::And => l & r,
                SsaOp::Or => l | r,
                SsaOp::Xor => l ^ r,
                SsaOp::Shl => {
                    if r >= 64 {
                        0
                    } else {
                        l << r
                    }
                }
                SsaOp::LShr => {
                    if r >= 64 {
                        0
                    } else {
                        l >> r
                    }
                }
                SsaOp::AShr => {
                    let s = l as i64;
                    if r >= 64 {
                        if s < 0 { u64::MAX } else { 0 }
                    } else {
                        (s >> r) as u64
                    }
                }
            };
        }
        if self.insts.is_empty() {
            0
        } else {
            temps[self.insts.len() - 1]
        }
    }
}

/// Specification for verified BV64 superoptimization.
pub struct SuperoptSpec {
    pub name: String,
    pub input_names: Vec<String>,
    pub preconditions: Vec<Pred>,
    /// Given a candidate output expression `res`, returns the formal specification predicate
    /// that must hold for ALL 64-bit inputs satisfying `preconditions`.
    pub spec_goal: Box<dyn Fn(SymExpr) -> Pred + Send + Sync>,
    /// Allowed ops and immediate constants for candidate synthesis.
    pub ops: Vec<SsaOp>,
    pub imms: Vec<u64>,
    pub max_len: usize,
}

/// Output of verified superoptimization: minimal straight-line program + formal `ProofCertificate`.
#[derive(Clone, Debug)]
pub struct SuperoptOutcome {
    pub program: StraightLineProg,
    pub certificate: ProofCertificate,
    pub candidates_evaluated: usize,
    pub candidates_pruned: usize,
    pub solver_calls: usize,
}

/// Enumerate symmetry-reduced straight-line candidates of length `1..=max_len`.
///
/// Prunes redundant forms (commutative operand mirrors, constant-only folding ops, and
/// dead intermediate instructions whose outputs are never consumed).
pub fn enumerate_ssa_candidates(
    input_names: &[String],
    ops: &[SsaOp],
    imms: &[u64],
    max_len: usize,
) -> Vec<SearchCandidate<StraightLineProg>> {
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(max_len);
    for target_len in 1..=max_len {
        enum_rec(input_names, ops, imms, target_len, &mut cur, &mut out);
    }
    out
}

fn enum_rec(
    input_names: &[String],
    ops: &[SsaOp],
    imms: &[u64],
    target_len: usize,
    cur: &mut Vec<SsaInst>,
    out: &mut Vec<SearchCandidate<StraightLineProg>>,
) {
    let step = cur.len();
    if step == target_len {
        // Dead-code pruning: every intermediate temp `0..target_len-1` must be used by a later inst.
        for t in 0..(target_len - 1) {
            let used = cur[(t + 1)..]
                .iter()
                .any(|inst| inst.lhs == SsaOpnd::Temp(t) || inst.rhs == SsaOpnd::Temp(t));
            if !used {
                return;
            }
        }
        let prog = StraightLineProg {
            input_names: input_names.to_vec(),
            insts: cur.clone(),
        };
        let key = prog.canonical_repr();
        out.push(SearchCandidate {
            cost: target_len as u64,
            canonical_key: key,
            item: prog,
        });
        return;
    }

    let mut opnds = Vec::with_capacity(input_names.len() + step + imms.len());
    for i in 0..input_names.len() {
        opnds.push(SsaOpnd::Input(i));
    }
    for t in 0..step {
        opnds.push(SsaOpnd::Temp(t));
    }
    for &c in imms {
        opnds.push(SsaOpnd::Imm(c));
    }

    for &op in ops {
        for (li, &lhs) in opnds.iter().enumerate() {
            for (ri, &rhs) in opnds.iter().enumerate() {
                if matches!((lhs, rhs), (SsaOpnd::Imm(_), SsaOpnd::Imm(_))) {
                    continue; // Constant folding eliminates imm-op-imm
                }
                if op.is_commutative() && ri < li {
                    continue; // Commutative symmetry breaking
                }
                if matches!(op, SsaOp::Shl | SsaOp::LShr | SsaOp::AShr)
                    && matches!(rhs, SsaOpnd::Imm(k) if k == 0 || k >= 64)
                {
                    continue;
                }
                if matches!(op, SsaOp::Sub | SsaOp::Xor) && lhs == rhs {
                    continue; // x - x == 0, x ^ x == 0
                }
                if matches!(op, SsaOp::And | SsaOp::Or) && lhs == rhs {
                    continue; // x & x == x, x | x == x
                }
                cur.push(SsaInst { op, lhs, rhs });
                enum_rec(input_names, ops, imms, target_len, cur, out);
                cur.pop();
            }
        }
    }
}

/// Generate diverse 64-bit concrete test vectors (edge cases + deterministic SplitMix64 samples)
/// filtered to satisfy `preconditions`.
fn build_concrete_vectors(input_names: &[String], preconditions: &[Pred]) -> Vec<Vec<u64>> {
    let edges: &[u64] = &[
        0,
        1,
        2,
        7,
        15,
        16,
        17,
        31,
        32,
        63,
        64,
        1024,
        0x7fff_ffff_ffff_ffff,
        0x8000_0000_0000_0000,
        0x8000_0000_0000_0001,
        u64::MAX - 16,
        u64::MAX - 15,
        u64::MAX - 1,
        u64::MAX,
    ];
    let mut vectors = Vec::new();
    let empty_mem = BTreeMap::new();

    let mut try_add = |vals: Vec<u64>| {
        let mut env = BTreeMap::new();
        for (name, &v) in input_names.iter().zip(&vals) {
            env.insert(name.clone(), v);
        }
        if preconditions
            .iter()
            .all(|p| eval_pred_concrete(p, &env, &empty_mem))
        {
            vectors.push(vals);
        }
    };

    if input_names.len() == 1 {
        for &e in edges {
            try_add(vec![e]);
        }
    } else if input_names.len() == 2 {
        for &a in edges.iter().take(10) {
            for &b in edges.iter().take(10) {
                try_add(vec![a, b]);
            }
        }
    }

    // Add deterministic SplitMix64 pseudo-random vectors.
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    for _ in 0..64 {
        let vals: Vec<u64> = (0..input_names.len()).map(|_| next_u64()).collect();
        try_add(vals);
    }
    vectors
}

/// Run deterministic parallel CEGIS-accelerated `ArgMin` superoptimization!
///
/// 1. Stage A filters candidates on concrete 64-bit vectors in nanoseconds.
/// 2. Stage B certifies surviving candidates across ALL `2^64` inputs via `solver` (e.g.
///    `TieredSolver<CaDiCaLSatBackend>` with local LRAT proof verification!).
pub fn superopt_bv64<S: SolverBackend + Sync>(
    spec: &SuperoptSpec,
    solver: &S,
    threads: usize,
) -> Option<SuperoptOutcome> {
    let candidates =
        enumerate_ssa_candidates(&spec.input_names, &spec.ops, &spec.imms, spec.max_len);
    let vectors = build_concrete_vectors(&spec.input_names, &spec.preconditions);
    let solver_calls = AtomicUsize::new(0);
    let empty_mem = BTreeMap::new();

    // Pick a fresh output symbol name guaranteed not to collide with any `spec.input_names`.
    let mut cand_out = "__cand_out__".to_string();
    while spec.input_names.iter().any(|n| n == &cand_out) {
        cand_out.push('_');
    }
    let concrete_goal = (spec.spec_goal)(SymExpr::Sym(cand_out.clone()));

    let res = parallel_argmin_search(candidates, threads, &|prog: &StraightLineProg| {
        // Stage A: fast concrete vector rejection!
        for vec in &vectors {
            let out_val = prog.eval_concrete(vec);
            let mut env = BTreeMap::new();
            for (name, &v) in spec.input_names.iter().zip(vec) {
                env.insert(name.clone(), v);
            }
            env.insert(cand_out.clone(), out_val);
            if !eval_pred_concrete(&concrete_goal, &env, &empty_mem) {
                return None;
            }
        }

        // Stage B: formal 2^64 equivalence proof (Tier 2 Bit-Blaster + CaDiCaL + LRAT)!
        solver_calls.fetch_add(1, Ordering::Relaxed);
        let vc = VerificationCondition::new(
            format!("superopt::{}::{}", spec.name, prog.canonical_repr()),
            spec.preconditions.clone(),
            (spec.spec_goal)(prog.to_sym_expr()),
        );
        match solver.solve(&vc) {
            VerifyOutcome::Valid(cert) => Some(cert),
            VerifyOutcome::Refuted { .. } => None,
        }
    })?;

    Some(SuperoptOutcome {
        program: res.item,
        certificate: res.witness,
        candidates_evaluated: res.candidates_evaluated,
        candidates_pruned: res.candidates_pruned,
        solver_calls: solver_calls.load(Ordering::Relaxed),
    })
}

/// Evaluate `expr` cleanly on single-input environment (helper for specs & tests).
pub fn eval_unary(expr: &SymExpr, var: &str, val: u64) -> u64 {
    let mut env = BTreeMap::new();
    env.insert(var.to_string(), val);
    eval_expr_concrete(expr, &env, &BTreeMap::new())
}
