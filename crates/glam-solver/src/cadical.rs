//! CaDiCaL SAT discovery backend (`rustsat-cadical`, CaDiCaL 2.2.1 bundled)
//! with in-memory online LRAT proof tracing (`connect_proof_tracer(..., true)`).
//!
//! CaDiCaL is strictly **untrusted discovery**: every `UNSAT` result produces an
//! [`LratProof`] verified independently by `glam_verify::verify_lrat`, and every
//! `SAT` assignment is verified against exact 64-bit semantics before acceptance.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use glam_verify::{CnfFormula, LratProof, LratStep, SatDiscoveryBackend, SatDiscoveryResult};
use rustsat::solvers::{ControlSignal, Solve, SolverResult, Terminate};
use rustsat::types::{Clause, Lit, TernaryVal, Var};
use rustsat_cadical::{CaDiCaL, CaDiCaLClause, ClauseId, TraceProof};

/// In-memory LRAT proof collector plugged into CaDiCaL's proof tracer API.
///
/// Remaps CaDiCaL's internal clause IDs (which can interleave original and derived
/// clauses during `add_clause` preprocessing) onto standard LRAT IDs:
/// - `1..=num_orig` -> exact indices into `cnf.clauses`
/// - `num_orig + 1, ...` -> strictly increasing derived clause IDs
struct LratCollector {
    current_orig_canon_id: Arc<AtomicU64>,
    next_derived_id: u64,
    id_map: HashMap<i64, u64>,
    steps: Vec<LratStep>,
}

impl LratCollector {
    fn new(num_orig_clauses: usize, current_orig_canon_id: Arc<AtomicU64>) -> Self {
        Self {
            current_orig_canon_id,
            next_derived_id: (num_orig_clauses as u64) + 1,
            id_map: HashMap::with_capacity(num_orig_clauses * 2),
            steps: Vec::new(),
        }
    }

    fn map_hint(&self, h: ClauseId) -> Option<i64> {
        if h.0 > 0 {
            self.id_map.get(&h.0).map(|&id| id as i64)
        } else if h.0 < 0 {
            self.id_map.get(&(-h.0)).map(|&id| -(id as i64))
        } else {
            None
        }
    }
}

impl TraceProof for LratCollector {
    fn add_original_clause(
        &mut self,
        id: ClauseId,
        _redundant: bool,
        _clause: &CaDiCaLClause,
        restored: bool,
    ) {
        if !restored && id.0 > 0 {
            let canon = self.current_orig_canon_id.load(Ordering::Relaxed);
            if canon > 0 {
                self.id_map.insert(id.0, canon);
            }
        }
    }

    fn add_derived_clause(
        &mut self,
        id: ClauseId,
        _redundant: bool,
        clause: &CaDiCaLClause,
        antecedents: &[ClauseId],
    ) {
        let canon = self.next_derived_id;
        self.next_derived_id += 1;
        if id.0 > 0 {
            self.id_map.insert(id.0, canon);
        }
        let lits: Vec<i32> = clause.iter().map(Lit::to_ipasir).collect();
        let hints: Vec<i64> = antecedents
            .iter()
            .filter_map(|&c| self.map_hint(c))
            .collect();
        self.steps.push(LratStep::Add {
            id: canon,
            lits,
            hints,
        });
    }

    fn delete_clause(&mut self, id: ClauseId, _redundant: bool, _clause: &CaDiCaLClause) {
        if id.0 > 0
            && let Some(&canon) = self.id_map.get(&id.0)
        {
            self.steps.push(LratStep::Delete { ids: vec![canon] });
        }
    }
}

/// Untrusted CaDiCaL SAT discovery backend emitting in-memory LRAT proofs.
#[derive(Clone, Copy, Debug, Default)]
pub struct CaDiCaLSatBackend;

impl SatDiscoveryBackend for CaDiCaLSatBackend {
    fn name(&self) -> &str {
        "cadical-2.2.1"
    }

    fn solve_with_lrat(&self, cnf: &CnfFormula, timeout: Duration) -> SatDiscoveryResult {
        let mut solver = CaDiCaL::default();
        let _ = solver.set_option("lrat", 1);

        let cur_orig = Arc::new(AtomicU64::new(0));
        let collector = LratCollector::new(cnf.clauses.len(), Arc::clone(&cur_orig));
        let handle = solver.connect_proof_tracer(collector, true);

        let deadline = Instant::now() + timeout;
        solver.attach_terminator(move || {
            if Instant::now() >= deadline {
                ControlSignal::Terminate
            } else {
                ControlSignal::Continue
            }
        });

        for (idx, raw_cl) in cnf.clauses.iter().enumerate() {
            cur_orig.store((idx as u64) + 1, Ordering::Relaxed);
            let mut cl = Clause::new();
            for &ilit in raw_cl {
                match Lit::from_ipasir(ilit) {
                    Ok(l) => cl.add(l),
                    Err(e) => {
                        let _ = solver.disconnect_proof_tracer(handle);
                        return SatDiscoveryResult::Unknown {
                            reason: format!("invalid IPASIR literal {ilit}: {e}"),
                        };
                    }
                }
            }
            if let Err(e) = solver.add_clause(cl) {
                let _ = solver.disconnect_proof_tracer(handle);
                return SatDiscoveryResult::Unknown {
                    reason: format!("cadical add_clause failed: {e}"),
                };
            }
        }
        cur_orig.store(0, Ordering::Relaxed);

        let res = match solver.solve() {
            Ok(r) => r,
            Err(e) => {
                let _ = solver.disconnect_proof_tracer(handle);
                return SatDiscoveryResult::Unknown {
                    reason: format!("cadical solve error: {e}"),
                };
            }
        };

        let collector = match solver.disconnect_proof_tracer(handle) {
            Ok(c) => c,
            Err(e) => {
                return SatDiscoveryResult::Unknown {
                    reason: format!("cadical disconnect_proof_tracer error: {e}"),
                };
            }
        };

        match res {
            SolverResult::Sat => {
                let mut model = vec![false; (cnf.num_vars as usize) + 1];
                for v in 1..=cnf.num_vars {
                    let var = Var::new(v - 1);
                    let tv = solver.var_val(var).unwrap_or(TernaryVal::False);
                    model[v as usize] = matches!(tv, TernaryVal::True);
                }
                SatDiscoveryResult::Sat { model }
            }
            SolverResult::Unsat => SatDiscoveryResult::Unsat {
                lrat: trim_rup_lrat(cnf.clauses.len() as u64, collector.steps),
            },
            SolverResult::Interrupted => SatDiscoveryResult::Unknown {
                reason: format!("timed out after {} ms", timeout.as_millis()),
            },
        }
    }
}

/// Backward dead-clause elimination + dense ID compaction for pure-RUP LRAT proofs.
///
/// Drops unused learned clauses and deletion steps that never contribute to deriving `⊥`,
/// typically shrinking proof certificates by 5x-20x and speeding up offline LRAT verification.
/// If any RAT step (negative hint) is present, returns the proof unmodified to preserve RAT coverage.
fn trim_rup_lrat(num_orig: u64, steps: Vec<LratStep>) -> LratProof {
    let has_rat = steps
        .iter()
        .any(|s| matches!(s, LratStep::Add { hints, .. } if hints.iter().any(|&h| h < 0)));
    if has_rat {
        return LratProof { steps };
    }
    let Some(empty_pos) = steps
        .iter()
        .position(|s| matches!(s, LratStep::Add { lits, .. } if lits.is_empty()))
    else {
        return LratProof { steps };
    };

    // Backward reachability pass from the empty clause `⊥` over derived clauses.
    let mut needed: std::collections::HashSet<u64> = std::collections::HashSet::new();
    if let LratStep::Add { id, .. } = &steps[empty_pos] {
        needed.insert(*id);
    }
    for step in steps[..=empty_pos].iter().rev() {
        if let LratStep::Add { id, hints, .. } = step
            && needed.contains(id)
        {
            for &h in hints {
                if h > 0 && (h as u64) > num_orig {
                    needed.insert(h as u64);
                }
            }
        }
    }

    // Forward pass keeping only live clauses and densely re-numbering derived IDs `num_orig + 1..`.
    let mut remap: HashMap<u64, u64> = HashMap::with_capacity(needed.len());
    let mut next_id = num_orig + 1;
    let mut trimmed = Vec::with_capacity(needed.len());
    for step in steps.into_iter().take(empty_pos + 1) {
        if let LratStep::Add { id, lits, hints } = step
            && needed.contains(&id)
        {
            let new_id = next_id;
            next_id += 1;
            remap.insert(id, new_id);
            let new_hints: Vec<i64> = hints
                .into_iter()
                .map(|h| {
                    let hu = h as u64;
                    if hu <= num_orig { h } else { remap[&hu] as i64 }
                })
                .collect();
            trimmed.push(LratStep::Add {
                id: new_id,
                lits,
                hints: new_hints,
            });
        }
    }
    LratProof { steps: trimmed }
}
