//! First-class, timeout-guarded, content-addressed law mutation checker.
//!
//! Guards against vacuous laws/specs by executing intentional mutations against
//! stated laws/witnesses under a strict hard per-mutant timeout (preventing
//! mutated loops from ever wedging a development gate).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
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
    /// Bad: the mutant harness panicked instead of cleanly catching the mutation.
    /// Never cached and never counted as a valid kill!
    Panicked { message: String },
    /// Bad: solver hit a resource/bit-blast limit without proving validity OR a counterexample.
    /// Never cached and never counted as a valid kill (`R12-S5-02`)!
    Inconclusive { reason: String },
}

/// Signature of a cancellable law mutation check closure returning a full `MutantOutcome`.
pub type MutantCheckFn = Box<dyn Fn(&AtomicBool) -> MutantOutcome + Send + 'static>;

/// One registered mutation test case targeting a named law.
pub struct LawMutant {
    pub name: String,
    pub law_hash: GoalHash,
    pub mutant_hash: FactHash,
    /// Explicit opt-in for non-termination mutants where `TimedOut` is an acceptable catch
    /// (`R2-S4-07`: prevents CPU-starved surviving mutants from falsely passing `all_caught()`).
    pub allow_timeout: bool,
    /// Runs the mutated code against the law; receives a cooperative cancellation flag set
    /// upon timeout. Returns `Ok(())` if the law STILL PASSED (mutant survived!) or `Err(reason)`
    /// if the law REJECTED the mutant (mutant killed!).
    pub check_fn: MutantCheckFn,
}

impl LawMutant {
    pub fn new<F>(name: impl Into<String>, law_hash: GoalHash, mutant_id: &str, check_fn: F) -> Self
    where
        F: Fn() -> Result<(), String> + Send + 'static,
    {
        Self::new_cancellable(name, law_hash, mutant_id, move |_cancel| check_fn())
    }

    pub fn new_cancellable<F>(
        name: impl Into<String>,
        law_hash: GoalHash,
        mutant_id: &str,
        check_fn: F,
    ) -> Self
    where
        F: Fn(&AtomicBool) -> Result<(), String> + Send + 'static,
    {
        Self::new_outcome(name, law_hash, mutant_id, move |cancel| {
            match check_fn(cancel) {
                Ok(()) => MutantOutcome::Survived,
                Err(reason) => MutantOutcome::Killed { reason },
            }
        })
    }

    /// Register a law mutant whose closure returns a structured `MutantOutcome` directly
    /// (allowing inconclusive/timed-out solver exits to stay uncached and never masquerade as `Killed`, `R12-S5-02`).
    pub fn new_outcome<F>(
        name: impl Into<String>,
        law_hash: GoalHash,
        mutant_id: &str,
        check_fn: F,
    ) -> Self
    where
        F: Fn(&AtomicBool) -> MutantOutcome + Send + 'static,
    {
        let mut h = FactHash::hasher();
        h.write_digest(law_hash.digest()).write_str(mutant_id);
        Self {
            name: name.into(),
            law_hash,
            mutant_hash: FactHash::from_digest(h.finish()),
            allow_timeout: false,
            check_fn: Box::new(check_fn),
        }
    }

    /// Explicitly mark this mutant as an expected non-termination test (so `TimedOut` counts
    /// as caught by `all_caught()`, while unannotated slow/starved mutants still fail).
    pub fn with_allow_timeout(mut self, allow: bool) -> Self {
        self.allow_timeout = allow;
        self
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
    pub unexpected_timed_out: usize,
    pub panicked: usize,
    pub inconclusive: usize,
    pub cached: usize,
    pub elapsed_ms: f64,
}

impl MutationReport {
    /// Suite passes iff zero mutants survived, zero harnesses panicked, zero inconclusive solver
    /// outcomes occurred, and zero unannotated mutants timed out (`R2-S4-07`, `R12-S5-02`).
    pub fn all_caught(&self) -> bool {
        self.survived == 0
            && self.panicked == 0
            && self.inconclusive == 0
            && self.unexpected_timed_out == 0
    }

    /// Strict pass criterion: every mutant was explicitly killed (zero survived,
    /// zero panicked, zero inconclusive, zero timed out).
    pub fn all_killed_strict(&self) -> bool {
        self.survived == 0 && self.panicked == 0 && self.inconclusive == 0 && self.timed_out == 0
    }
}

/// Execute `mutants` in parallel (bounded by CPU parallelism) with a strict hard
/// per-mutant timeout, cooperative cancellation & clean `JoinHandle` reclamation (`R2-S4-07`),
/// deterministic output ordering, and content-addressed verdict caching.
pub fn run_law_mutations(
    mutants: Vec<LawMutant>,
    cache: &mut MutationCache,
    per_mutant_timeout: Duration,
) -> MutationReport {
    let max_par = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .max(1);
    run_law_mutations_with_parallelism(mutants, cache, per_mutant_timeout, max_par)
}

/// Run all law mutants with explicit batch parallelism `max_par` (`R1V-S4-08`: deterministic on 1-vCPU hosts).
pub fn run_law_mutations_with_parallelism(
    mutants: Vec<LawMutant>,
    cache: &mut MutationCache,
    per_mutant_timeout: Duration,
    max_par: usize,
) -> MutationReport {
    struct OutcomeSlot {
        name: String,
        mhash: FactHash,
        allow_timeout: bool,
        outcome: MutantOutcome,
        was_cached: bool,
    }

    let t0 = Instant::now();
    let total = mutants.len();
    let mut outcomes: Vec<Option<OutcomeSlot>> = (0..total).map(|_| None).collect();
    let mut to_run: Vec<(usize, LawMutant)> = Vec::new();

    for (idx, m) in mutants.into_iter().enumerate() {
        if let Some(prev) = cache.verdicts.get(&m.mutant_hash) {
            outcomes[idx] = Some(OutcomeSlot {
                name: m.name,
                mhash: m.mutant_hash,
                allow_timeout: m.allow_timeout,
                outcome: prev.clone(),
                was_cached: true,
            });
        } else {
            to_run.push((idx, m));
        }
    }

    let max_par = max_par.max(1);

    // Run uncached mutants in parallel batches of `max_par`, each with its own hard timeout.
    let mut pending = to_run.into_iter();
    loop {
        let mut batch = Vec::with_capacity(max_par);
        for _ in 0..max_par {
            let Some((idx, m)) = pending.next() else {
                break;
            };
            let (tx, rx) = mpsc::channel();
            let cancel = Arc::new(AtomicBool::new(false));
            let cancel_worker = Arc::clone(&cancel);
            let check_fn = m.check_fn;
            let started = Instant::now();
            let handle = thread::spawn(move || {
                let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    check_fn(&cancel_worker)
                }));
                let outcome = match out {
                    Ok(outcome) => outcome,
                    Err(payload) => {
                        let message = if let Some(s) = payload.downcast_ref::<&str>() {
                            (*s).to_string()
                        } else if let Some(s) = payload.downcast_ref::<String>() {
                            s.clone()
                        } else {
                            "mutant harness panicked".to_string()
                        };
                        MutantOutcome::Panicked { message }
                    }
                };
                let _ = tx.send(outcome);
            });
            batch.push((
                idx,
                m.name,
                m.mutant_hash,
                m.allow_timeout,
                started,
                cancel,
                rx,
                handle,
            ));
        }
        if batch.is_empty() {
            break;
        }
        for (idx, name, mhash, allow_timeout, started, cancel, rx, handle) in batch {
            let remaining = per_mutant_timeout.saturating_sub(started.elapsed());
            let res = match rx.recv_timeout(remaining) {
                Ok(outcome) => {
                    let _ = handle.join();
                    outcome
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    // Signal cooperative cancellation and give worker a brief grace window to join.
                    cancel.store(true, Ordering::Relaxed);
                    let grace_deadline = Instant::now() + Duration::from_millis(20);
                    while !handle.is_finished() && Instant::now() < grace_deadline {
                        thread::sleep(Duration::from_millis(1));
                    }
                    if handle.is_finished() {
                        let _ = handle.join();
                    }
                    MutantOutcome::TimedOut {
                        limit_ms: u64::try_from(per_mutant_timeout.as_millis()).unwrap_or(u64::MAX),
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    let _ = handle.join();
                    MutantOutcome::Panicked {
                        message: "mutant worker thread terminated unexpectedly".into(),
                    }
                }
            };
            outcomes[idx] = Some(OutcomeSlot {
                name,
                mhash,
                allow_timeout,
                outcome: res,
                was_cached: false,
            });
        }
    }

    let mut results = Vec::with_capacity(total);
    let mut killed = 0;
    let mut survived = 0;
    let mut timed_out = 0;
    let mut unexpected_timed_out = 0;
    let mut panicked = 0;
    let mut inconclusive = 0;
    let mut cached = 0;

    for slot in outcomes.into_iter().flatten() {
        let OutcomeSlot {
            name,
            mhash,
            allow_timeout,
            outcome,
            was_cached,
        } = slot;
        if was_cached {
            cached += 1;
        } else if !matches!(
            outcome,
            MutantOutcome::TimedOut { .. }
                | MutantOutcome::Panicked { .. }
                | MutantOutcome::Inconclusive { .. }
        ) {
            cache.verdicts.insert(mhash, outcome.clone());
        }
        match &outcome {
            MutantOutcome::Killed { .. } => killed += 1,
            MutantOutcome::Survived => survived += 1,
            MutantOutcome::TimedOut { .. } => {
                timed_out += 1;
                if !allow_timeout {
                    unexpected_timed_out += 1;
                }
            }
            MutantOutcome::Panicked { .. } => panicked += 1,
            MutantOutcome::Inconclusive { .. } => inconclusive += 1,
        }
        results.push((name, outcome));
    }

    MutationReport {
        results,
        killed,
        survived,
        timed_out,
        unexpected_timed_out,
        panicked,
        inconclusive,
        cached,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

#[cfg(test)]
mod phase_c2_mutate_concurrency_tests {
    use super::*;
    use std::sync::{Barrier, mpsc};

    #[test]
    fn phase_c2_mutant_cancel_panic_and_barrier_handshake() {
        let law = GoalHash::from_digest(glam_hash::Digest::from_bytes([7u8; 32]));
        let mut cache = MutationCache::new();
        let started_barrier = Arc::new(Barrier::new(2));
        let cancel_observed = Arc::new(AtomicBool::new(false));
        let (done_tx, done_rx) = mpsc::channel();

        let b1 = Arc::clone(&started_barrier);
        let m_killed = LawMutant::new("killed_a", law, "ka", move || {
            b1.wait();
            Err("violated invariant".into())
        });
        let b2 = Arc::clone(&started_barrier);
        let m_panic = LawMutant::new("panicked_b", law, "pb", move || {
            b2.wait();
            panic!("synthetic worker panic")
        });
        let co = Arc::clone(&cancel_observed);
        let m_timeout = LawMutant::new_cancellable("cancel_c", law, "cc", move |cancel| {
            // Spin-yield until cancellation signal arrives (zero arbitrary sleep length!).
            while !cancel.load(Ordering::Relaxed) {
                thread::yield_now();
            }
            co.store(true, Ordering::SeqCst);
            let _ = done_tx.send(());
            Ok(())
        })
        .with_allow_timeout(true);

        let report = run_law_mutations_with_parallelism(
            vec![m_killed, m_panic, m_timeout],
            &mut cache,
            Duration::from_millis(150),
            3,
        );
        assert_eq!(report.results.len(), 3);
        assert_eq!(report.results[0].0, "killed_a");
        assert!(matches!(report.results[0].1, MutantOutcome::Killed { .. }));
        assert_eq!(report.results[1].0, "panicked_b");
        assert!(matches!(
            report.results[1].1,
            MutantOutcome::Panicked { .. }
        ));
        assert_eq!(report.results[2].0, "cancel_c");
        assert!(matches!(
            report.results[2].1,
            MutantOutcome::TimedOut { .. }
        ));
        assert_eq!(report.killed, 1);
        assert_eq!(report.panicked, 1);
        assert_eq!(report.timed_out, 1);
        assert_eq!(report.unexpected_timed_out, 0);
        // Deterministic proof that cooperative cancel was received and worker exited cleanly!
        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("cancelled mutant worker must observe cancel flag and terminate");
        assert!(cancel_observed.load(Ordering::SeqCst));
        // Only definitive verdict (`killed_a`) is cached; panic and timeout are NOT cached!
        assert_eq!(cache.verdicts.len(), 1);
    }
}
