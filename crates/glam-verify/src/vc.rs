//! Symbolic BV64 machine-state expressions, Hoare verification conditions (`VC`),
//! parallel `VCSet` (`JoinSemilattice`), hash-cached proof certificates, built-in
//! algebraic/modular simplifier, and SMT-LIB2 export.

use std::collections::{BTreeMap, HashMap};

use glam_eval::{CommutativeMonoid, JoinSemilattice, Monoid};
use glam_hash::{CanonicalHasher, GoalHash};

/// Symbolic 64-bit bitvector expression over machine state & abstract parameters.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SymExpr {
    /// Concrete 64-bit constant.
    Const(u64),
    /// Symbolic entry value of register `r` (e.g., `a0_in`, `sp_in`, `ra_in`, `s0_in`).
    InitReg(u8),
    /// Symbolic parameter (e.g., `"frame_sz"`, `"stack_align"`), instantiated during Hoare splice.
    Param(String),
    /// Symbolic address of a deduplicated `.rodata` pool item.
    PoolAddr(u64),
    /// Wrapping 64-bit addition `a + b (mod 2^64)`.
    Add(Box<SymExpr>, Box<SymExpr>),
    /// Wrapping 64-bit subtraction `a - b (mod 2^64)`.
    Sub(Box<SymExpr>, Box<SymExpr>),
}

impl SymExpr {
    pub fn bv_add(a: SymExpr, b: SymExpr) -> SymExpr {
        SymExpr::Add(Box::new(a), Box::new(b)).simplify()
    }

    pub fn bv_sub(a: SymExpr, b: SymExpr) -> SymExpr {
        SymExpr::Sub(Box::new(a), Box::new(b)).simplify()
    }

    /// Instantiate symbolic parameters (used during out-of-order Hoare splicing!).
    pub fn instantiate(&self, bindings: &BTreeMap<String, SymExpr>) -> SymExpr {
        match self {
            SymExpr::Param(name) => bindings
                .get(name)
                .cloned()
                .unwrap_or_else(|| SymExpr::Param(name.clone())),
            SymExpr::Add(a, b) => SymExpr::bv_add(a.instantiate(bindings), b.instantiate(bindings)),
            SymExpr::Sub(a, b) => SymExpr::bv_sub(a.instantiate(bindings), b.instantiate(bindings)),
            other => other.clone(),
        }
    }

    /// Canonical algebraic simplification in the ring `Z / 2^64 Z`:
    /// flattens sums/differences into `(sorted symbolic terms, constant offset)` so
    /// `(sp_in - 16) + 16` simplifies directly to `sp_in` (zero Transport Hell!).
    pub fn simplify(&self) -> SymExpr {
        let mut coeffs: BTreeMap<SymAtom, i128> = BTreeMap::new();
        let mut const_acc: u64 = 0;
        collect_linear(self, 1, &mut coeffs, &mut const_acc);
        // Remove zeroed terms (e.g. `+x - x`).
        coeffs.retain(|_, c| *c != 0);

        let mut pos: Vec<SymExpr> = Vec::new();
        let mut neg: Vec<SymExpr> = Vec::new();
        for (atom, c) in coeffs {
            let expr = atom.into_expr();
            if c > 0 {
                for _ in 0..c {
                    pos.push(expr.clone());
                }
            } else {
                for _ in 0..(-c) {
                    neg.push(expr.clone());
                }
            }
        }

        let mut acc: Option<SymExpr> = None;
        for e in pos {
            acc = Some(match acc {
                None => e,
                Some(prev) => SymExpr::Add(Box::new(prev), Box::new(e)),
            });
        }
        for e in neg {
            acc = Some(match acc {
                None => SymExpr::Sub(Box::new(SymExpr::Const(0)), Box::new(e)),
                Some(prev) => SymExpr::Sub(Box::new(prev), Box::new(e)),
            });
        }
        match (acc, const_acc) {
            (None, c) => SymExpr::Const(c),
            (Some(e), 0) => e,
            (Some(e), c) => {
                // Keep small negative offsets readable as `Sub(e, k)` (e.g., `sp - 16`).
                let signed = c as i64;
                if signed < 0 && signed > -4096 {
                    SymExpr::Sub(Box::new(e), Box::new(SymExpr::Const((-signed) as u64)))
                } else {
                    SymExpr::Add(Box::new(e), Box::new(SymExpr::Const(c)))
                }
            }
        }
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            SymExpr::Const(v) => {
                h.write_u8(0).write_u64(*v);
            }
            SymExpr::InitReg(r) => {
                h.write_u8(1).write_u8(*r);
            }
            SymExpr::Param(s) => {
                h.write_u8(2).write_str(s);
            }
            SymExpr::PoolAddr(k) => {
                h.write_u8(3).write_u64(*k);
            }
            SymExpr::Add(a, b) => {
                h.write_u8(4);
                a.encode(h);
                b.encode(h);
            }
            SymExpr::Sub(a, b) => {
                h.write_u8(5);
                a.encode(h);
                b.encode(h);
            }
        }
    }

    /// Render to standard SMT-LIB2 `(_ BitVec 64)` syntax.
    pub fn to_smt2(&self) -> String {
        match self {
            SymExpr::Const(v) => format!("(_ bv{v} 64)"),
            SymExpr::InitReg(r) => format!("init_x{r}"),
            SymExpr::Param(s) => format!("param_{s}"),
            SymExpr::PoolAddr(k) => format!("pool_{k}"),
            SymExpr::Add(a, b) => format!("(bvadd {} {})", a.to_smt2(), b.to_smt2()),
            SymExpr::Sub(a, b) => format!("(bvsub {} {})", a.to_smt2(), b.to_smt2()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SymAtom {
    InitReg(u8),
    Param(String),
    PoolAddr(u64),
}

impl SymAtom {
    fn into_expr(self) -> SymExpr {
        match self {
            SymAtom::InitReg(r) => SymExpr::InitReg(r),
            SymAtom::Param(s) => SymExpr::Param(s),
            SymAtom::PoolAddr(k) => SymExpr::PoolAddr(k),
        }
    }
}

fn collect_linear(
    expr: &SymExpr,
    sign: i128,
    coeffs: &mut BTreeMap<SymAtom, i128>,
    const_acc: &mut u64,
) {
    match expr {
        SymExpr::Const(v) => {
            if sign > 0 {
                *const_acc = const_acc.wrapping_add(*v);
            } else {
                *const_acc = const_acc.wrapping_sub(*v);
            }
        }
        SymExpr::InitReg(r) => {
            *coeffs.entry(SymAtom::InitReg(*r)).or_insert(0) += sign;
        }
        SymExpr::Param(s) => {
            *coeffs.entry(SymAtom::Param(s.clone())).or_insert(0) += sign;
        }
        SymExpr::PoolAddr(k) => {
            *coeffs.entry(SymAtom::PoolAddr(*k)).or_insert(0) += sign;
        }
        SymExpr::Add(a, b) => {
            collect_linear(a, sign, coeffs, const_acc);
            collect_linear(b, sign, coeffs, const_acc);
        }
        SymExpr::Sub(a, b) => {
            collect_linear(a, sign, coeffs, const_acc);
            collect_linear(b, -sign, coeffs, const_acc);
        }
    }
}

/// First-order machine-state predicate (erased `0` at runtime).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Pred {
    True,
    False,
    Eq(SymExpr, SymExpr),
    Ne(SymExpr, SymExpr),
    /// `expr % align == 0` (where `align` is a power of two).
    Aligned(SymExpr, u64),
    And(Vec<Pred>),
}

impl Pred {
    pub fn eq(a: SymExpr, b: SymExpr) -> Pred {
        Pred::Eq(a.simplify(), b.simplify())
    }

    pub fn ne(a: SymExpr, b: SymExpr) -> Pred {
        Pred::Ne(a.simplify(), b.simplify())
    }

    pub fn aligned(e: SymExpr, align: u64) -> Pred {
        Pred::Aligned(e.simplify(), align)
    }

    pub fn and(preds: Vec<Pred>) -> Pred {
        let mut flat = Vec::new();
        for p in preds {
            match p {
                Pred::True => {}
                Pred::False => return Pred::False,
                Pred::And(sub) => flat.extend(sub),
                other => flat.push(other),
            }
        }
        match flat.len() {
            0 => Pred::True,
            1 => flat.pop().unwrap(),
            _ => Pred::And(flat),
        }
    }

    pub fn instantiate(&self, bindings: &BTreeMap<String, SymExpr>) -> Pred {
        match self {
            Pred::True => Pred::True,
            Pred::False => Pred::False,
            Pred::Eq(a, b) => Pred::eq(a.instantiate(bindings), b.instantiate(bindings)),
            Pred::Ne(a, b) => Pred::ne(a.instantiate(bindings), b.instantiate(bindings)),
            Pred::Aligned(e, a) => Pred::aligned(e.instantiate(bindings), *a),
            Pred::And(ps) => Pred::and(ps.iter().map(|p| p.instantiate(bindings)).collect()),
        }
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            Pred::True => {
                h.write_u8(0);
            }
            Pred::False => {
                h.write_u8(1);
            }
            Pred::Eq(a, b) => {
                h.write_u8(2);
                a.encode(h);
                b.encode(h);
            }
            Pred::Ne(a, b) => {
                h.write_u8(3);
                a.encode(h);
                b.encode(h);
            }
            Pred::Aligned(e, a) => {
                h.write_u8(4).write_u64(*a);
                e.encode(h);
            }
            Pred::And(ps) => {
                h.write_u8(5).write_usize(ps.len());
                for p in ps {
                    p.encode(h);
                }
            }
        }
    }

    pub fn to_smt2(&self) -> String {
        match self {
            Pred::True => "true".into(),
            Pred::False => "false".into(),
            Pred::Eq(a, b) => format!("(= {} {})", a.to_smt2(), b.to_smt2()),
            Pred::Ne(a, b) => format!("(not (= {} {}))", a.to_smt2(), b.to_smt2()),
            Pred::Aligned(e, align) => {
                let mask = align.saturating_sub(1);
                format!("(= (bvand {} (_ bv{mask} 64)) (_ bv0 64))", e.to_smt2())
            }
            Pred::And(ps) => {
                let parts: Vec<String> = ps.iter().map(Pred::to_smt2).collect();
                format!("(and {})", parts.join(" "))
            }
        }
    }
}

/// One self-contained verification condition: `assumptions ==> goal`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VerificationCondition {
    pub name: String,
    pub assumptions: Vec<Pred>,
    pub goal: Pred,
}

impl VerificationCondition {
    pub fn new(name: impl Into<String>, assumptions: Vec<Pred>, goal: Pred) -> Self {
        Self {
            name: name.into(),
            assumptions,
            goal,
        }
    }

    /// Prune assumptions down to the transitive variable cone-of-influence of `goal`
    /// (and drop all assumptions for tautological `e == e` / `True` goals).
    ///
    /// Keeps `GoalHash` stable against unrelated ambient assumptions (e.g., changing
    /// `stack_align` from 16 to 32 does not bust caches for functional or callee-saved VCs)
    /// and yields smaller, faster SMT-LIB2 queries.
    pub fn relevant_assumptions(&self) -> Vec<Pred> {
        let mut flat = Vec::new();
        for a in &self.assumptions {
            flatten_and(a, &mut flat);
        }
        match &self.goal {
            Pred::True => return Vec::new(),
            Pred::Eq(l, r)
                if SymExpr::bv_sub(l.clone(), r.clone()).simplify() == SymExpr::Const(0) =>
            {
                return Vec::new();
            }
            _ => {}
        }
        let mut active_vars = BTreeMap::<String, ()>::new();
        collect_pred_vars(&self.goal, &mut active_vars);

        let mut kept: Vec<Pred> = Vec::new();
        let mut used = vec![false; flat.len()];
        loop {
            let mut grew = false;
            for (i, a) in flat.iter().enumerate() {
                if used[i] {
                    continue;
                }
                let mut avars = BTreeMap::new();
                collect_pred_vars(a, &mut avars);
                if matches!(a, Pred::False) || avars.keys().any(|k| active_vars.contains_key(k)) {
                    used[i] = true;
                    kept.push(a.clone());
                    for k in avars.into_keys() {
                        if active_vars.insert(k, ()).is_none() {
                            grew = true;
                        }
                    }
                }
            }
            if !grew {
                break;
            }
        }
        kept.sort();
        kept.dedup();
        kept
    }

    /// Semantic `GoalHash` over the pruned cone-of-influence (excludes human `name` and
    /// unrelated ambient assumptions so renaming or unrelated overrides never bust caches!).
    pub fn goal_hash(&self) -> GoalHash {
        let mut h = GoalHash::hasher();
        let relevant = self.relevant_assumptions();
        h.write_usize(relevant.len());
        for a in &relevant {
            a.encode(&mut h);
        }
        self.goal.encode(&mut h);
        GoalHash::from_digest(h.finish())
    }

    /// Render a complete, self-contained SMT-LIB2 `(set-logic QF_BV)` query (check-sat of `¬goal`).
    pub fn to_smt2_query(&self) -> String {
        let relevant = self.relevant_assumptions();
        let mut vars = BTreeMap::<String, ()>::new();
        for a in &relevant {
            collect_pred_vars(a, &mut vars);
        }
        collect_pred_vars(&self.goal, &mut vars);

        let mut s = String::from("(set-logic QF_BV)\n");
        for v in vars.keys() {
            s.push_str(&format!("(declare-const {v} (_ BitVec 64))\n"));
        }
        for a in &relevant {
            s.push_str(&format!("(assert {})\n", a.to_smt2()));
        }
        s.push_str(&format!(
            "(assert (not {}))\n(check-sat)\n",
            self.goal.to_smt2()
        ));
        s
    }
}

fn collect_pred_vars(p: &Pred, out: &mut BTreeMap<String, ()>) {
    match p {
        Pred::True | Pred::False => {}
        Pred::Eq(a, b) | Pred::Ne(a, b) => {
            collect_expr_vars(a, out);
            collect_expr_vars(b, out);
        }
        Pred::Aligned(e, _) => collect_expr_vars(e, out),
        Pred::And(ps) => {
            for sub in ps {
                collect_pred_vars(sub, out);
            }
        }
    }
}

fn collect_expr_vars(e: &SymExpr, out: &mut BTreeMap<String, ()>) {
    match e {
        SymExpr::Const(_) => {}
        SymExpr::InitReg(r) => {
            out.insert(format!("init_x{r}"), ());
        }
        SymExpr::Param(p) => {
            out.insert(format!("param_{p}"), ());
        }
        SymExpr::PoolAddr(k) => {
            out.insert(format!("pool_{k}"), ());
        }
        SymExpr::Add(a, b) | SymExpr::Sub(a, b) => {
            collect_expr_vars(a, out);
            collect_expr_vars(b, out);
        }
    }
}

/// Content-addressed set of verification conditions forming a `JoinSemilattice`
/// so VCs accumulate in parallel across branches alongside code emission.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VCSet {
    vcs: BTreeMap<GoalHash, VerificationCondition>,
}

impl VCSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, vc: VerificationCondition) {
        let gh = vc.goal_hash();
        self.vcs.entry(gh).or_insert(vc);
    }

    pub fn len(&self) -> usize {
        self.vcs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vcs.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&GoalHash, &VerificationCondition)> {
        self.vcs.iter()
    }
}

impl Monoid for VCSet {
    fn empty() -> Self {
        Self::new()
    }

    fn combine(mut self, other: Self) -> Self {
        for (gh, vc) in other.vcs {
            self.vcs.entry(gh).or_insert(vc);
        }
        self
    }
}

impl CommutativeMonoid for VCSet {}
impl JoinSemilattice for VCSet {}

/// Independently checkable sidecar proof certificate (stored in `/proofs/*.cert`,
/// decoupled from binary hashes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofCertificate {
    pub goal_hash: GoalHash,
    pub backend: String,
    pub witness_trace: String,
}

/// Outcome of attempting to discharge a `VerificationCondition`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyOutcome {
    Valid(ProofCertificate),
    Refuted { vc_name: String, reason: String },
}

/// Abstract solver/certificate backend boundary (built-in symbolic prover, Z3/cvc5, or LRAT checker).
pub trait SolverBackend {
    fn name(&self) -> &'static str;
    fn solve(&self, vc: &VerificationCondition) -> VerifyOutcome;
}

/// Fast zero-dependency symbolic BV64/alignment/equality solver for compositional Hoare VCs.
///
/// Discharges:
/// - Reflexive & ring-simplified BV64 equalities (`(sp - 16) + 16 == sp`, `a0 + a1 == a1 + a0`)
/// - Assumption-rewritten equalities (e.g., `a0 + a1 == 0 ==> 0 == a0 + a1`)
/// - Modular alignment preservation (`sp % A == 0 ∧ k % A == 0 ==> (sp ± k) % A == 0`)
/// - Conjunction splitting
pub struct BuiltInSymbolicSolver;

impl SolverBackend for BuiltInSymbolicSolver {
    fn name(&self) -> &'static str {
        "glam-sym-bv64-v1"
    }

    fn solve(&self, vc: &VerificationCondition) -> VerifyOutcome {
        let mut flat_assumps = Vec::new();
        for a in &vc.assumptions {
            flatten_and(a, &mut flat_assumps);
        }
        let mut trace = Vec::new();
        match discharge_goal(&flat_assumps, &vc.goal, &mut trace) {
            Ok(()) => VerifyOutcome::Valid(ProofCertificate {
                goal_hash: vc.goal_hash(),
                backend: self.name().into(),
                witness_trace: trace.join("; "),
            }),
            Err(reason) => VerifyOutcome::Refuted {
                vc_name: vc.name.clone(),
                reason,
            },
        }
    }
}

fn flatten_and(p: &Pred, out: &mut Vec<Pred>) {
    match p {
        Pred::True => {}
        Pred::And(ps) => {
            for sub in ps {
                flatten_and(sub, out);
            }
        }
        other => out.push(other.clone()),
    }
}

fn discharge_goal(assumps: &[Pred], goal: &Pred, trace: &mut Vec<String>) -> Result<(), String> {
    // Contradiction in assumptions proves anything (`ex falso`).
    for a in assumps {
        if matches!(a, Pred::False) {
            trace.push("ex_falso(False)".into());
            return Ok(());
        }
        if let Pred::Eq(l, r) = a
            && let (SymExpr::Const(c1), SymExpr::Const(c2)) = (l.simplify(), r.simplify())
            && c1 != c2
        {
            trace.push(format!("ex_falso({c1}!={c2})"));
            return Ok(());
        }
    }

    match goal {
        Pred::True => {
            trace.push("trivial(True)".into());
            Ok(())
        }
        Pred::False => Err("goal is False with consistent assumptions".into()),
        Pred::And(ps) => {
            for p in ps {
                discharge_goal(assumps, p, trace)?;
            }
            Ok(())
        }
        Pred::Eq(lhs, rhs) => {
            let diff = SymExpr::bv_sub(lhs.clone(), rhs.clone()).simplify();
            if diff == SymExpr::Const(0) {
                trace.push("bv64_ring_refl".into());
                return Ok(());
            }
            // Check if any equality assumption directly equates `lhs` and `rhs` (in either direction).
            for a in assumps {
                if let Pred::Eq(al, ar) = a {
                    let adiff = SymExpr::bv_sub(al.clone(), ar.clone()).simplify();
                    let neg_adiff = SymExpr::bv_sub(ar.clone(), al.clone()).simplify();
                    if diff == adiff || diff == neg_adiff {
                        trace.push("assumption_eq".into());
                        return Ok(());
                    }
                }
            }
            Err(format!(
                "cannot prove {} == {} (residual diff: {:?})",
                lhs.to_smt2(),
                rhs.to_smt2(),
                diff
            ))
        }
        Pred::Ne(lhs, rhs) => {
            let diff = SymExpr::bv_sub(lhs.clone(), rhs.clone()).simplify();
            if let SymExpr::Const(c) = diff
                && c != 0
            {
                trace.push("const_ne".into());
                return Ok(());
            }
            for a in assumps {
                if let Pred::Ne(al, ar) = a {
                    let adiff = SymExpr::bv_sub(al.clone(), ar.clone()).simplify();
                    let neg_adiff = SymExpr::bv_sub(ar.clone(), al.clone()).simplify();
                    if diff == adiff || diff == neg_adiff {
                        trace.push("assumption_ne".into());
                        return Ok(());
                    }
                }
            }
            Err(format!(
                "cannot prove {} != {}",
                lhs.to_smt2(),
                rhs.to_smt2()
            ))
        }
        Pred::Aligned(expr, align) => {
            if *align <= 1 {
                trace.push("align_1".into());
                return Ok(());
            }
            if !align.is_power_of_two() {
                return Err(format!("non-power-of-two alignment {align}"));
            }
            let simp = expr.simplify();
            if let SymExpr::Const(c) = simp {
                if c % align == 0 {
                    trace.push(format!("const_align({c}%{align}==0)"));
                    return Ok(());
                }
                return Err(format!("constant {c} is not aligned to {align}"));
            }
            // Check if `simp == base ± k` where `Aligned(base, A)` with `A >= align` and `k % align == 0`.
            for a in assumps {
                if let Pred::Aligned(base, base_align) = a
                    && base_align.is_power_of_two()
                    && *base_align >= *align
                {
                    let delta = SymExpr::bv_sub(simp.clone(), base.clone()).simplify();
                    if let SymExpr::Const(k) = delta {
                        // In mod-2^64 arithmetic, `(base + k) % align == 0` iff `k % align == 0`
                        // (since `align | 2^64` for every power-of-two `align <= 2^63`).
                        if k % align == 0 {
                            trace.push(format!(
                                "align_preserve(base%{base_align}==0, delta%{align}==0)"
                            ));
                            return Ok(());
                        }
                        return Err(format!(
                            "misaligned offset delta={k} (as i64: {}) for alignment {align}",
                            k as i64
                        ));
                    }
                }
            }
            Err(format!(
                "cannot prove {} aligned to {align}",
                simp.to_smt2()
            ))
        }
    }
}

/// Content-addressed verification cache keyed by `GoalHash`.
#[derive(Clone, Debug, Default)]
pub struct VerifyCache {
    certs: HashMap<GoalHash, ProofCertificate>,
}

impl VerifyCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.certs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.certs.is_empty()
    }

    pub fn insert_cert(&mut self, cert: ProofCertificate) {
        self.certs.insert(cert.goal_hash, cert);
    }

    pub fn get_cert(&self, goal: &GoalHash) -> Option<&ProofCertificate> {
        self.certs.get(goal)
    }

    pub fn iter_certs(&self) -> impl Iterator<Item = (&GoalHash, &ProofCertificate)> {
        self.certs.iter()
    }
}

/// Summary of verifying a `VCSet` with caching.
#[derive(Clone, Debug)]
pub struct VerifyReport {
    pub certificates: Vec<ProofCertificate>,
    pub solved_count: usize,
    pub cached_count: usize,
}

/// Verify all VCs in `vc_set`, reusing cached certificates by semantic `GoalHash`.
pub fn verify_vc_set<S: SolverBackend>(
    solver: &S,
    cache: &mut VerifyCache,
    vc_set: &VCSet,
) -> Result<VerifyReport, (String, String)> {
    let mut certificates = Vec::with_capacity(vc_set.len());
    let mut solved_count = 0;
    let mut cached_count = 0;

    for (gh, vc) in vc_set.iter() {
        if let Some(cert) = cache.certs.get(gh) {
            certificates.push(cert.clone());
            cached_count += 1;
            continue;
        }
        match solver.solve(vc) {
            VerifyOutcome::Valid(cert) => {
                cache.certs.insert(*gh, cert.clone());
                certificates.push(cert);
                solved_count += 1;
            }
            VerifyOutcome::Refuted { vc_name, reason } => {
                return Err((vc_name, reason));
            }
        }
    }

    Ok(VerifyReport {
        certificates,
        solved_count,
        cached_count,
    })
}
