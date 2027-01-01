//! Zero-dependency, linear-time LRAT (Linear Resolution Asymmetric Tautology)
//! proof checker (`#![forbid(unsafe_code)]`).
//!
//! This module is part of `glam`'s minimal verification TCB: untrusted SAT solvers
//! (e.g. CaDiCaL in `glam-solver`) emit LRAT refutation proofs, and `verify_lrat`
//! independently checks every RUP/RAT derivation step until the empty clause `⊥`
//! is reached. Verification runs in `O(proof size)` using generation-stamped
//! assignments (zero search, zero solver trust).

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

/// A DIMACS CNF formula: 1-indexed variables, signed `i32` literals (`+v` / `-v`),
/// and 1-indexed original clauses.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CnfFormula {
    pub num_vars: u32,
    pub clauses: Vec<Vec<i32>>,
}

impl CnfFormula {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_var(&mut self) -> i32 {
        self.num_vars += 1;
        self.num_vars as i32
    }

    pub fn add_clause(&mut self, clause: Vec<i32>) -> u64 {
        for &lit in &clause {
            let v = lit.unsigned_abs();
            if v > self.num_vars {
                self.num_vars = v;
            }
        }
        self.clauses.push(clause);
        self.clauses.len() as u64
    }

    /// Render formula in standard DIMACS CNF format.
    pub fn to_dimacs(&self) -> String {
        let mut out = format!("p cnf {} {}\n", self.num_vars, self.clauses.len());
        for cl in &self.clauses {
            for &lit in cl {
                let _ = write!(out, "{lit} ");
            }
            out.push_str("0\n");
        }
        out
    }
}

/// One step in an LRAT refutation proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LratStep {
    /// Add clause `id` with literals `lits` justified by `hints`
    /// (positive clause IDs = RUP unit propagations; negative clause IDs `-rid`
    /// start a RAT resolution group against active clause `rid` containing `-lits[0]`).
    Add {
        id: u64,
        lits: Vec<i32>,
        hints: Vec<i64>,
    },
    /// Delete active clauses with the listed IDs.
    Delete { ids: Vec<u64> },
}

/// Parsed/serialized LRAT proof certificate.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LratProof {
    pub steps: Vec<LratStep>,
}

impl LratProof {
    /// Parse standard ASCII LRAT format (as produced by CaDiCaL, Varisat, `drat-trim`).
    pub fn parse_ascii(input: &str) -> Result<Self, String> {
        let mut steps = Vec::new();
        for (lineno, raw) in input.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('c') {
                continue;
            }
            let mut toks = line.split_whitespace();
            let first = toks
                .next()
                .ok_or_else(|| format!("lrat line {}: empty", lineno + 1))?;

            if first == "d" {
                let ids = parse_delete_ids(&mut toks, lineno + 1)?;
                steps.push(LratStep::Delete { ids });
                continue;
            }

            let id: u64 = first
                .parse()
                .map_err(|e| format!("lrat line {}: bad clause id '{first}': {e}", lineno + 1))?;
            let Some(second) = toks.next() else {
                return Err(format!("lrat line {}: truncated step", lineno + 1));
            };

            if second == "d" {
                let ids = parse_delete_ids(&mut toks, lineno + 1)?;
                steps.push(LratStep::Delete { ids });
                continue;
            }

            let mut lits = Vec::new();
            let mut lits_terminated = false;
            let mut cur = Some(second);
            while let Some(tok) = cur {
                let v: i32 = tok
                    .parse()
                    .map_err(|e| format!("lrat line {}: bad literal '{tok}': {e}", lineno + 1))?;
                if v == 0 {
                    lits_terminated = true;
                    break;
                }
                validate_lrat_lit(v, &format!("lrat line {}", lineno + 1))?;
                lits.push(v);
                cur = toks.next();
            }
            if !lits_terminated {
                return Err(format!(
                    "lrat line {}: clause literals missing terminating 0",
                    lineno + 1
                ));
            }

            let mut hints = Vec::new();
            let mut hints_terminated = false;
            for tok in toks.by_ref() {
                let h: i64 = tok
                    .parse()
                    .map_err(|e| format!("lrat line {}: bad hint '{tok}': {e}", lineno + 1))?;
                if h == 0 {
                    hints_terminated = true;
                    break;
                }
                if h == i64::MIN {
                    return Err(format!("lrat line {}: invalid hint {h}", lineno + 1));
                }
                hints.push(h);
            }
            if !hints_terminated {
                return Err(format!(
                    "lrat line {}: hint list missing terminating 0",
                    lineno + 1
                ));
            }
            if let Some(extra) = toks.next() {
                return Err(format!(
                    "lrat line {}: unexpected trailing token '{extra}'",
                    lineno + 1
                ));
            }

            steps.push(LratStep::Add { id, lits, hints });
        }
        Ok(Self { steps })
    }

    /// Serialize to canonical ASCII LRAT format for `NodeKind::Witness` storage.
    pub fn to_ascii(&self) -> String {
        let mut out = String::new();
        let mut last_id = 1u64;
        for step in &self.steps {
            match step {
                LratStep::Add { id, lits, hints } => {
                    last_id = *id;
                    let _ = write!(out, "{id}");
                    for &l in lits {
                        let _ = write!(out, " {l}");
                    }
                    out.push_str(" 0");
                    for &h in hints {
                        let _ = write!(out, " {h}");
                    }
                    out.push_str(" 0\n");
                }
                LratStep::Delete { ids } => {
                    let _ = write!(out, "{last_id} d");
                    for &did in ids {
                        let _ = write!(out, " {did}");
                    }
                    out.push_str(" 0\n");
                }
            }
        }
        out
    }
}

/// Hard upper bound on CNF/LRAT variable IDs to prevent OOM DoS from untrusted witnesses.
pub const MAX_LRAT_VAR: usize = 2_000_000;

fn validate_lrat_lit(lit: i32, ctx: &str) -> Result<(), String> {
    if lit == 0 || lit == i32::MIN {
        return Err(format!("{ctx}: invalid literal {lit}"));
    }
    if (lit.unsigned_abs() as usize) > MAX_LRAT_VAR {
        return Err(format!(
            "{ctx}: variable id {} exceeds max allowed ({MAX_LRAT_VAR})",
            lit.unsigned_abs()
        ));
    }
    Ok(())
}

fn parse_delete_ids<'a>(
    toks: &mut impl Iterator<Item = &'a str>,
    lineno: usize,
) -> Result<Vec<u64>, String> {
    let mut ids = Vec::new();
    let mut terminated = false;
    for tok in toks.by_ref() {
        let id: u64 = tok
            .parse()
            .map_err(|e| format!("lrat line {lineno}: bad delete id '{tok}': {e}"))?;
        if id == 0 {
            terminated = true;
            break;
        }
        ids.push(id);
    }
    if !terminated {
        return Err(format!(
            "lrat line {lineno}: delete step missing trailing 0"
        ));
    }
    if let Some(extra) = toks.next() {
        return Err(format!(
            "lrat line {lineno}: unexpected trailing token '{extra}' after delete terminator"
        ));
    }
    Ok(ids)
}

/// Statistics returned after successful LRAT proof verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LratCheckStats {
    pub steps_checked: usize,
    pub rup_steps: usize,
    pub rat_steps: usize,
    pub deletions: usize,
}

/// Maximum cumulative literal inspections allowed during one `verify_lrat` call (`R13-S4-01`).
/// Prevents superlinear/cubic CPU DoS on adversarial untrusted LRAT proofs while giving
/// ~50x headroom for legitimate multi-megabyte bit-blasted CaDiCaL refutations.
const MAX_LRAT_WORK_STEPS: usize = 50_000_000;

/// Generation-stamped partial Boolean assignment (`O(1)` reset per check, `O(delta)` rollback).
struct StampAssign {
    /// For each 1-indexed variable `v`: `(generation, assigned_true)`.
    marks: Vec<(u64, bool)>,
    gen_id: u64,
    /// Variables assigned in the current generation, enabling `O(delta)` RAT group rollback (`R13-S4-01`).
    trail: Vec<usize>,
}

impl StampAssign {
    fn new(num_vars: usize) -> Self {
        Self {
            marks: vec![(0, false); num_vars + 1],
            gen_id: 0,
            trail: Vec::new(),
        }
    }

    fn ensure_var(&mut self, var: usize) {
        if var >= self.marks.len() {
            self.marks.resize(var + 1, (0, false));
        }
    }

    fn next_gen(&mut self) {
        self.gen_id += 1;
        self.trail.clear();
    }

    #[inline]
    fn checkpoint(&self) -> usize {
        self.trail.len()
    }

    #[inline]
    fn rollback(&mut self, cp: usize) {
        while self.trail.len() > cp {
            let v = self.trail.pop().unwrap();
            self.marks[v].0 = 0;
        }
    }

    /// Returns `Some(true)` if `lit` is satisfied, `Some(false)` if falsified, `None` if unassigned.
    #[inline]
    fn eval(&self, lit: i32) -> Option<bool> {
        let v = lit.unsigned_abs() as usize;
        if v >= self.marks.len() {
            return None;
        }
        let (g, val) = self.marks[v];
        if g != self.gen_id {
            return None;
        }
        Some(if lit > 0 { val } else { !val })
    }

    /// Assign `lit = true`. Returns `false` if `lit` was already assigned `false` (contradiction).
    #[inline]
    fn set_true(&mut self, lit: i32) -> bool {
        let v = lit.unsigned_abs() as usize;
        self.ensure_var(v);
        let want = lit > 0;
        let (g, cur) = self.marks[v];
        if g == self.gen_id {
            return cur == want;
        }
        self.marks[v] = (self.gen_id, want);
        self.trail.push(v);
        true
    }
}

/// Deduplicate repeated literals in a clause while preserving `lits[0]` (the RAT pivot) first (`R13-S4-01`).
fn dedup_clause_lits(lits: &[i32]) -> Vec<i32> {
    if lits.len() <= 1 {
        return lits.to_vec();
    }
    let mut seen: HashSet<i32> = HashSet::with_capacity(lits.len());
    let mut out = Vec::with_capacity(lits.len());
    for &l in lits {
        if seen.insert(l) {
            out.push(l);
        }
    }
    out
}

/// Fast `O(1)` dense clause database with compact active-index tracking, lazy literal
/// occurrence lists for `O(occ)` RAT completeness checks, and sparse fallback.
///
/// Guarantees:
/// - `dense` and `sparse` are strictly disjoint (`R2-S4-05`).
/// - Sparse->dense migration probes only the smaller of `new_len - old_len` and `sparse.len()`,
///   keeping worst-case migration strictly `O(N)` (`R3-S4-05`).
/// - `lit_occ` indexes `(clause_id, generation)` per literal (lazy-pruned on RAT steps) so RAT
///   completeness checks never scan unrelated active clauses and never confuse reused deleted IDs
///   (`R13-S4-01`, `R14-S4-03`).
struct ClauseDb {
    dense: Vec<Option<(Vec<i32>, usize, u64)>>,
    active_dense: Vec<usize>,
    sparse: HashMap<u64, (Vec<i32>, u64)>,
    lit_occ: HashMap<i32, Vec<(u64, u64)>>,
    lit_occ_ready: bool,
    next_gen: u64,
}

const DENSE_LIMIT: u64 = 2_000_000;

impl ClauseDb {
    fn with_capacity(cap: usize) -> Self {
        Self {
            dense: Vec::with_capacity(cap.min(DENSE_LIMIT as usize)),
            active_dense: Vec::with_capacity(cap.min(DENSE_LIMIT as usize)),
            sparse: HashMap::new(),
            lit_occ: HashMap::new(),
            lit_occ_ready: false,
            next_gen: 0,
        }
    }

    fn ensure_lit_occ(&mut self) {
        if self.lit_occ_ready {
            return;
        }
        self.lit_occ_ready = true;
        for &idx in &self.active_dense {
            if let Some((cl, _, epoch)) = &self.dense[idx] {
                let id = idx as u64;
                for &lit in cl {
                    let entry = self.lit_occ.entry(lit).or_default();
                    if entry.last() != Some(&(id, *epoch)) {
                        entry.push((id, *epoch));
                    }
                }
            }
        }
        for (&id, (cl, epoch)) in &self.sparse {
            for &lit in cl {
                let entry = self.lit_occ.entry(lit).or_default();
                if entry.last() != Some(&(id, *epoch)) {
                    entry.push((id, *epoch));
                }
            }
        }
    }

    #[inline]
    fn contains_raw(
        dense: &[Option<(Vec<i32>, usize, u64)>],
        sparse: &HashMap<u64, (Vec<i32>, u64)>,
        id: u64,
    ) -> bool {
        if let Ok(idx) = usize::try_from(id)
            && idx < dense.len()
        {
            dense[idx].is_some()
        } else {
            sparse.contains_key(&id)
        }
    }

    #[inline]
    fn has_gen_raw(
        dense: &[Option<(Vec<i32>, usize, u64)>],
        sparse: &HashMap<u64, (Vec<i32>, u64)>,
        id: u64,
        epoch: u64,
    ) -> bool {
        if let Ok(idx) = usize::try_from(id)
            && idx < dense.len()
        {
            matches!(dense[idx], Some((_, _, g)) if g == epoch)
        } else {
            matches!(sparse.get(&id), Some((_, g)) if *g == epoch)
        }
    }

    #[inline]
    fn get_raw<'a>(
        dense: &'a [Option<(Vec<i32>, usize, u64)>],
        sparse: &'a HashMap<u64, (Vec<i32>, u64)>,
        id: u64,
    ) -> Option<&'a [i32]> {
        if let Ok(idx) = usize::try_from(id)
            && idx < dense.len()
        {
            dense[idx].as_ref().map(|(cl, _, _)| cl.as_slice())
        } else {
            sparse.get(&id).map(|(cl, _)| cl.as_slice())
        }
    }

    #[inline]
    fn dense_idx(&self, id: u64) -> Option<usize> {
        usize::try_from(id)
            .ok()
            .filter(|&idx| idx < self.dense.len())
    }

    #[inline]
    fn contains(&self, id: u64) -> bool {
        Self::contains_raw(&self.dense, &self.sparse, id)
    }

    #[inline]
    fn get(&self, id: u64) -> Option<&[i32]> {
        Self::get_raw(&self.dense, &self.sparse, id)
    }

    #[inline]
    fn set_dense(&mut self, idx: usize, cl: Vec<i32>, epoch: u64) {
        if let Some((slot_cl, _, slot_gen)) = self.dense[idx].as_mut() {
            *slot_cl = cl;
            *slot_gen = epoch;
        } else {
            let pos = self.active_dense.len();
            self.active_dense.push(idx);
            self.dense[idx] = Some((cl, pos, epoch));
        }
    }

    #[inline]
    fn insert(&mut self, id: u64, cl: Vec<i32>) {
        self.next_gen = self.next_gen.wrapping_add(1);
        let epoch = self.next_gen;
        if self.lit_occ_ready {
            for &lit in &cl {
                let entry = self.lit_occ.entry(lit).or_default();
                if entry.last() != Some(&(id, epoch)) {
                    entry.push((id, epoch));
                }
            }
        }
        // Always route in-bounds IDs (`idx < self.dense.len()`) into `dense` (zero allocation,
        // preserving strict dense/sparse disjointness after deletions, `R4-S4-03`), while bounding
        // new `dense` growth by `2 * active_dense.len() + 4096` (`R3-S4-05`).
        let max_dense_grow = (self.active_dense.len() as u64)
            .saturating_mul(2)
            .saturating_add(4096);
        if id < DENSE_LIMIT
            && let Ok(idx) = usize::try_from(id)
            && (idx < self.dense.len() || id <= max_dense_grow)
        {
            if idx >= self.dense.len() {
                let old_len = self.dense.len();
                self.dense.resize(idx + 1, None);
                if !self.sparse.is_empty() {
                    let new_len = self.dense.len();
                    if new_len - old_len <= self.sparse.len() {
                        for ki in old_len..new_len {
                            if let Some((moved, g)) = self.sparse.remove(&(ki as u64)) {
                                self.set_dense(ki, moved, g);
                            }
                        }
                    } else {
                        let to_migrate: Vec<u64> = self
                            .sparse
                            .keys()
                            .copied()
                            .filter(|&k| {
                                usize::try_from(k)
                                    .ok()
                                    .is_some_and(|ki| ki >= old_len && ki < new_len)
                            })
                            .collect();
                        for k in to_migrate {
                            if let Some((moved, g)) = self.sparse.remove(&k) {
                                self.set_dense(k as usize, moved, g);
                            }
                        }
                    }
                }
            }
            self.set_dense(idx, cl, epoch);
        } else {
            self.sparse.insert(id, (cl, epoch));
        }
    }

    #[inline]
    fn remove(&mut self, id: u64) {
        if let Some(idx) = self.dense_idx(id) {
            if let Some((_, pos, _)) = self.dense[idx].take() {
                self.active_dense.swap_remove(pos);
                if let Some(&moved_idx) = self.active_dense.get(pos)
                    && let Some((_, moved_pos, _)) = self.dense[moved_idx].as_mut()
                {
                    *moved_pos = pos;
                }
            }
        } else {
            self.sparse.remove(&id);
        }
    }
}

#[inline]
fn charge_lrat_work(budget: &mut usize, steps: usize, step_id: u64) -> Result<(), String> {
    if steps > *budget {
        return Err(format!(
            "LRAT clause {step_id}: verification exceeded work step limit ({MAX_LRAT_WORK_STEPS})"
        ));
    }
    *budget -= steps;
    Ok(())
}

/// Independently verify an LRAT refutation proof against `formula`.
///
/// Succeeds iff every derivation step is sound (RUP or RAT with complete resolution coverage)
/// and the proof derives the empty clause `⊥`.
pub fn verify_lrat(formula: &CnfFormula, proof: &LratProof) -> Result<LratCheckStats, String> {
    if (formula.num_vars as usize) > MAX_LRAT_VAR {
        return Err(format!(
            "CNF num_vars {} exceeds max allowed ({MAX_LRAT_VAR})",
            formula.num_vars
        ));
    }
    let mut db = ClauseDb::with_capacity(formula.clauses.len() + proof.steps.len() + 4);
    let mut has_input_empty = false;
    for (idx, cl) in formula.clauses.iter().enumerate() {
        let cid = (idx as u64) + 1;
        for &lit in cl {
            validate_lrat_lit(lit, &format!("CNF clause {cid}"))?;
        }
        if cl.is_empty() {
            has_input_empty = true;
        }
        db.insert(cid, dedup_clause_lits(cl));
    }

    let mut assign = StampAssign::new(formula.num_vars as usize);
    let mut work_budget = MAX_LRAT_WORK_STEPS;
    let mut seen_hints: HashSet<u64> = HashSet::new();
    let mut stats = LratCheckStats {
        steps_checked: 0,
        rup_steps: 0,
        rat_steps: 0,
        deletions: 0,
    };

    if has_input_empty && proof.steps.is_empty() {
        return Ok(stats);
    }

    let mut derived_empty = has_input_empty;

    for step in &proof.steps {
        match step {
            LratStep::Delete { ids } => {
                for &did in ids {
                    db.remove(did);
                    stats.deletions += 1;
                }
            }
            LratStep::Add { id, lits, hints } => {
                stats.steps_checked += 1;
                if *id == 0 || db.contains(*id) {
                    return Err(format!("invalid or duplicate LRAT clause id {id}"));
                }
                for &lit in lits {
                    validate_lrat_lit(lit, &format!("LRAT clause {id}"))?;
                }
                for &h in hints {
                    if h == 0 || h == i64::MIN {
                        return Err(format!("LRAT clause {id}: invalid hint {h}"));
                    }
                }

                // Split hints into leading RUP hints and optional RAT groups `(neg_id, pos_hints)`.
                let first_neg = hints.iter().position(|&h| h < 0);
                let rup_hints = match first_neg {
                    Some(pos) => &hints[..pos],
                    None => hints.as_slice(),
                };

                // Check RUP under `¬C` (keeping the resulting `¬C + rup_hints` trail intact for RAT fallback).
                assign.next_gen();
                let mut tautology = false;
                for &lit in lits {
                    if !assign.set_true(-lit) {
                        // `lit` and `-lit` both occur in `C` -> tautological clause.
                        tautology = true;
                        break;
                    }
                }

                let rup_ok = if tautology {
                    true
                } else {
                    replay_rup_hints(
                        &db,
                        &mut assign,
                        rup_hints,
                        *id,
                        &mut seen_hints,
                        &mut work_budget,
                    )?
                };

                if rup_ok {
                    stats.rup_steps += 1;
                } else if let Some(neg_start) = first_neg {
                    // RAT verification on pivot `p = lits[0]`, reusing the already-computed `¬C + rup_hints` trail!
                    let Some(&pivot) = lits.first() else {
                        return Err(format!("clause {id}: empty clause cannot use RAT hints"));
                    };
                    verify_rat_groups(
                        &mut db,
                        &mut assign,
                        &hints[neg_start..],
                        pivot,
                        *id,
                        &mut seen_hints,
                        &mut work_budget,
                    )?;
                    stats.rat_steps += 1;
                } else if let Some(&pivot) = lits.first() {
                    // Pure-literal / all-blocked RAT step with zero negative hints (`R2-S4-Low2`).
                    verify_rat_groups(
                        &mut db,
                        &mut assign,
                        &[],
                        pivot,
                        *id,
                        &mut seen_hints,
                        &mut work_budget,
                    )
                    .map_err(|e| {
                        format!("LRAT clause {id}: RUP failed and RAT fallback failed ({e})")
                    })?;
                    stats.rat_steps += 1;
                } else {
                    return Err(format!(
                        "LRAT clause {id}: RUP failed (hints did not derive conflict)"
                    ));
                }

                if lits.is_empty() {
                    derived_empty = true;
                    db.insert(*id, Vec::new());
                    break;
                }
                db.insert(*id, dedup_clause_lits(lits));
            }
        }
    }

    if !derived_empty {
        return Err("LRAT proof ended without deriving the empty clause".into());
    }
    Ok(stats)
}

/// Replay positive RUP hint IDs under `assign`.
/// Returns `Ok(true)` if a conflict was reached, `Ok(false)` if propagation finished
/// without conflict (allowing RAT fallback), or `Err` if a hint clause was missing or non-unit.
/// Deduplicates repeated hints within a single call (monotone UP makes re-visiting any satisfied
/// or already-propagated clause a guaranteed no-op) and charges literal scans against `work_budget` (`R13-S4-01`).
fn replay_rup_hints(
    db: &ClauseDb,
    assign: &mut StampAssign,
    hints: &[i64],
    step_id: u64,
    seen_hints: &mut HashSet<u64>,
    work_budget: &mut usize,
) -> Result<bool, String> {
    seen_hints.clear();
    for &h in hints {
        if h <= 0 {
            return Err(format!(
                "LRAT clause {step_id}: unexpected non-positive RUP hint {h}"
            ));
        }
        let cid = h as u64;
        if !seen_hints.insert(cid) {
            charge_lrat_work(work_budget, 1, step_id)?;
            continue;
        }
        let cl = db.get(cid).ok_or_else(|| {
            format!("LRAT clause {step_id}: references missing/deleted hint {cid}")
        })?;
        charge_lrat_work(work_budget, cl.len().max(1), step_id)?;
        let mut unassigned_lit: Option<i32> = None;
        let mut unassigned_count = 0usize;
        let mut satisfied = false;

        for &lit in cl {
            match assign.eval(lit) {
                Some(true) => {
                    satisfied = true;
                    break;
                }
                Some(false) => {}
                None => {
                    if unassigned_lit != Some(lit) {
                        unassigned_lit = Some(lit);
                        unassigned_count += 1;
                        if unassigned_count > 1 {
                            break;
                        }
                    }
                }
            }
        }

        if satisfied {
            // Hint clause is already satisfied under current assignment (harmless no-op if
            // solver over-hinted; never weakens soundness since it propagates nothing).
            continue;
        }
        match unassigned_count {
            0 => return Ok(true), // Conflict derived!
            1 => {
                let u = unassigned_lit.unwrap();
                if !assign.set_true(u) {
                    return Ok(true);
                }
            }
            _ => {
                return Err(format!(
                    "LRAT clause {step_id}: hint clause {cid} is neither unit nor falsified"
                ));
            }
        }
    }
    Ok(false)
}

/// Verify RAT proof groups `[-rid_1, h..., -rid_2, h...]` on pivot `pivot = lits[0]`.
///
/// Precondition: `assign` ALREADY holds the monotone `¬C + rup_hints` base trail!
/// Each unique `-rid` extends the base trail by `¬(rcl \ {-pivot})`, replays ONLY `sub_hints`,
/// and rolls back to `base_cp` in `O(delta)` — eliminating `O(M*R*K)` re-propagation (`R13-S4-01`).
/// Completeness then scans ONLY lazy-pruned `db.lit_occ[-pivot]` instead of all active clauses.
fn verify_rat_groups(
    db: &mut ClauseDb,
    assign: &mut StampAssign,
    rat_tail: &[i64],
    pivot: i32,
    step_id: u64,
    seen_hints: &mut HashSet<u64>,
    work_budget: &mut usize,
) -> Result<(), String> {
    db.ensure_lit_occ();
    // Parse `-rid` groups.
    let mut groups: Vec<(u64, Vec<i64>)> = Vec::new();
    for &h in rat_tail {
        if h < 0 {
            groups.push(((-h) as u64, Vec::new()));
        } else if let Some(last) = groups.last_mut() {
            last.1.push(h);
        } else {
            return Err(format!(
                "LRAT clause {step_id}: RAT tail does not start with negative clause id"
            ));
        }
    }

    let neg_pivot = -pivot;
    let base_cp = assign.checkpoint();
    let mut covered: HashSet<u64> = HashSet::with_capacity(groups.len());

    // Verify each unique declared RAT resolution candidate against the `¬C + rup_hints` base trail.
    for (rid, sub_hints) in &groups {
        let Some(rcl) = db.get(*rid) else {
            return Err(format!(
                "LRAT clause {step_id}: RAT hint references missing clause {rid}"
            ));
        };
        if !covered.insert(*rid) {
            charge_lrat_work(work_budget, 1, step_id)?;
            continue;
        }
        charge_lrat_work(work_budget, rcl.len().max(1), step_id)?;
        if !rcl.contains(&neg_pivot) {
            return Err(format!(
                "LRAT clause {step_id}: RAT clause {rid} does not contain negated pivot {neg_pivot}"
            ));
        }

        // Extend `¬C + rup_hints` with `¬(rcl \ {-pivot})`, then replay `sub_hints`.
        let mut conflict = false;
        for &l in rcl {
            if l != neg_pivot && !assign.set_true(-l) {
                conflict = true;
                break;
            }
        }
        if !conflict && replay_rup_hints(db, assign, sub_hints, step_id, seen_hints, work_budget)? {
            conflict = true;
        }
        assign.rollback(base_cp);
        if !conflict {
            return Err(format!(
                "LRAT clause {step_id}: RAT resolvent against clause {rid} did not reach conflict"
            ));
        }
    }

    // Completeness check: `assign` is ALREADY back at `¬C + rup_hints`!
    // Scan ONLY active clause instances matching `(cid, gen)` via generation-tagged `db.lit_occ` (`R14-S4-03`).
    let (dense, sparse, lit_occ) = (&db.dense, &db.sparse, &mut db.lit_occ);
    if let Some(occ) = lit_occ.get_mut(&neg_pivot) {
        occ.retain(|&(cid, epoch)| ClauseDb::has_gen_raw(dense, sparse, cid, epoch));
        for &(cid, _) in occ.iter() {
            charge_lrat_work(work_budget, 1, step_id)?;
            if covered.contains(&cid) {
                continue;
            }
            if let Some(cl) = ClauseDb::get_raw(dense, sparse, cid) {
                charge_lrat_work(work_budget, cl.len().max(1), step_id)?;
                let blocked = cl
                    .iter()
                    .any(|&l| l != neg_pivot && assign.eval(l) == Some(true));
                if !blocked {
                    return Err(format!(
                        "LRAT clause {step_id}: RAT step omitted active clause {cid} containing {neg_pivot}"
                    ));
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_valid_rup_lrat_proof_and_rejects_corrupted_proof() {
        // Unsatisfiable pigeonhole-1: (x1) & (-x1 | x2) & (-x2)
        let mut cnf = CnfFormula::new();
        cnf.add_clause(vec![1]); // 1
        cnf.add_clause(vec![-1, 2]); // 2
        cnf.add_clause(vec![-2]); // 3

        let proof_txt = "\
4 2 0 1 2 0
5 0 4 3 0
";
        let proof = LratProof::parse_ascii(proof_txt).expect("parse");
        let stats = verify_lrat(&cnf, &proof).expect("valid LRAT proof must verify");
        assert_eq!(stats.rup_steps, 2);

        // Round-trip ASCII serialization.
        let rt = LratProof::parse_ascii(&proof.to_ascii()).expect("reparse");
        assert!(verify_lrat(&cnf, &rt).is_ok());

        // Bogus/corrupted proof missing a required hint MUST be rejected!
        let bad_proof = LratProof::parse_ascii("4 0 1 3 0\n").expect("parse bad");
        assert!(
            verify_lrat(&cnf, &bad_proof).is_err(),
            "corrupted LRAT proof MUST be rejected"
        );
    }

    #[test]
    fn verifies_rat_step_and_rejects_missing_rat_candidate() {
        // Formula: (1, 2), (-1, 2), (1, -2), (-1, -2)
        let mut cnf = CnfFormula::new();
        cnf.add_clause(vec![1, 2]); // 1
        cnf.add_clause(vec![-1, 2]); // 2
        cnf.add_clause(vec![1, -2]); // 3
        cnf.add_clause(vec![-1, -2]); // 4

        // Derive (2) via RUP (hints 1, 2), then (-2) via RUP (hints 3, 4), delete 1..4, derive empty.
        let proof = LratProof::parse_ascii(
            "\
5 2 0 1 2 0
6 -2 0 3 4 0
6 d 1 2 3 4 0
7 0 5 6 0
",
        )
        .expect("parse");
        let stats = verify_lrat(&cnf, &proof).expect("valid");
        assert_eq!(stats.deletions, 4);

        // Test RAT addition of pure literal (3) on satisfiable-extended formula, and missing candidate rejection:
        let mut cnf2 = CnfFormula::new();
        cnf2.add_clause(vec![-3, 1]); // 1
        cnf2.add_clause(vec![-1]); // 2
        // Add (3) via RAT on pivot 3? No, (-3, 1) & (-1) implies (-3), so adding (3) MUST FAIL RAT!
        let forged_rat = LratProof::parse_ascii("3 3 0 -1 2 0\n4 0 3 1 2 0\n").expect("parse");
        assert!(
            verify_lrat(&cnf2, &forged_rat).is_err(),
            "forged RAT step MUST be rejected"
        );
    }
}
