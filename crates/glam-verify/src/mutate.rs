//! First-class, timeout-guarded, content-addressed law mutation checker.
//!
//! Guards against vacuous laws/specs by executing intentional mutations against
//! stated laws/witnesses under a strict hard per-mutant timeout (preventing
//! mutated loops from ever wedging a development gate).

use std::collections::HashMap;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use glam_hash::{FactHash, GoalHash};

/// Outcome of testing one intentional code mutation against a law or witness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MutantOutcome {
    /// Good: the law or witness caught and rejected the broken mutant.
    Killed { reason: String },
    /// Bad: the broken mutant passed the law -> indicates a weak or vacuous law!
    Survived,
    /// Bounded: mutant exceeded `per_mutant_timeout` (e.g., mutated infinite loop)
    /// and was cleanly isolated without hanging the gate.
    TimedOut { limit_ms: u64 },
}

/// One registered mutation test case targeting a named law.
pub struct LawMutant {
    pub name: String,
    pub law_hash: GoalHash,
    pub mutant_hash: FactHash,
    /// Runs the mutated code against the law; returns `Ok(())` if the law STILL PASSED
    /// (mutant survived!) or `Err(reason)` if the law REJECTED the mutant (mutant killed!).
    pub check_fn: Box<dyn Fn() -> Result<(), String> + Send + 'static>,
}

impl LawMutant {
    pub fn new<F>(name: impl Into<String>, law_hash: GoalHash, mutant_id: &str, check_fn: F) -> Self
    where
        F: Fn() -> Result<(), String> + Send + 'static,
    {
        let mut h = FactHash::hasher();
        h.write_digest(law_hash.digest()).write_str(mutant_id);
        Self {
            name: name.into(),
            law_hash,
            mutant_hash: FactHash::from_digest(h.finish()),
            check_fn: Box::new(check_fn),
        }
    }
}

/// Persistent/in-memory cache of mutation verdicts keyed by `(law_hash, mutant_hash)`.
#[derive(Clone, Debug, Default)]
pub struct MutationCache {
    verdicts: HashMap<FactHash, MutantOutcome>,
}

impl MutationCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.verdicts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.verdicts.is_empty()
    }

    pub fn insert_verdict(&mut self, hash: FactHash, outcome: MutantOutcome) {
        self.verdicts.insert(hash, outcome);
    }

    pub fn iter_verdicts(&self) -> impl Iterator<Item = (&FactHash, &MutantOutcome)> {
        self.verdicts.iter()
    }
}

/// Summary report of a law mutation suite.
#[derive(Clone, Debug)]
pub struct MutationReport {
    pub results: Vec<(String, MutantOutcome)>,
    pub killed: usize,
    pub survived: usize,
    pub timed_out: usize,
    pub cached: usize,
    pub elapsed_ms: f64,
}

impl MutationReport {
    /// Suite passes iff zero mutants survived (every mutation was either killed or bounded).
    pub fn all_caught(&self) -> bool {
        self.survived == 0
    }
}

/// Execute `mutants` with a strict hard per-mutant timeout and content-addressed verdict cache.
pub fn run_law_mutations(
    mutants: Vec<LawMutant>,
    cache: &mut MutationCache,
    per_mutant_timeout: Duration,
) -> MutationReport {
    let t0 = Instant::now();
    let mut results = Vec::with_capacity(mutants.len());
    let mut killed = 0;
    let mut survived = 0;
    let mut timed_out = 0;
    let mut cached = 0;

    for m in mutants {
        let outcome = if let Some(prev) = cache.verdicts.get(&m.mutant_hash) {
            cached += 1;
            prev.clone()
        } else {
            let res = run_with_timeout(m.check_fn, per_mutant_timeout);
            // Never cache `TimedOut` unless explicitly desired; cache deterministic Killed/Survived.
            if !matches!(res, MutantOutcome::TimedOut { .. }) {
                cache.verdicts.insert(m.mutant_hash, res.clone());
            }
            res
        };

        match &outcome {
            MutantOutcome::Killed { .. } => killed += 1,
            MutantOutcome::Survived => survived += 1,
            MutantOutcome::TimedOut { .. } => timed_out += 1,
        }
        results.push((m.name, outcome));
    }

    MutationReport {
        results,
        killed,
        survived,
        timed_out,
        cached,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

fn run_with_timeout(
    f: Box<dyn Fn() -> Result<(), String> + Send + 'static>,
    timeout: Duration,
) -> MutantOutcome {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        let outcome = match out {
            Ok(Ok(())) => MutantOutcome::Survived,
            Ok(Err(reason)) => MutantOutcome::Killed { reason },
            Err(_) => MutantOutcome::Killed {
                reason: "mutant triggered assertion/panic".into(),
            },
        };
        let _ = tx.send(outcome);
    });
    match rx.recv_timeout(timeout) {
        Ok(outcome) => outcome,
        Err(_) => MutantOutcome::TimedOut {
            limit_ms: timeout.as_millis() as u64,
        },
    }
}
