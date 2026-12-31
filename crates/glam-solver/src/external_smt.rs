//! Optional external SMT-LIB2 subprocess adapter (`z3` and `cvc5`).
//!
//! Serves two roles:
//! 1. **Tier 3 Escalation (`TrustedExternally`)**: For VCs that exceed Tier 2 bit-blasting
//!    limits (e.g., unconstrained `64x64` symbolic multiplication or large array chains).
//!    Certificates carry backend prefix `"external:"` so `glam-db` NEVER mislabels them as
//!    `VerifiedLocally`.
//! 2. **Differential Test Oracle**: Cross-checks our zero-dep `QF_ABV` bit-blaster against
//!    `z3` and `cvc5` across randomized and stress-test formulas.

use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use glam_verify::{ExternalSmtEscalation, ProofCertificate, VerificationCondition, VerifyOutcome};

/// Hard cap on captured stdout/stderr bytes from an external SMT solver subprocess.
const MAX_EXTERNAL_SMT_CAPTURE: usize = 16 * 1024 * 1024;

/// Drain `reader` completely (preventing pipe-buffer deadlocks) while keeping at most `cap` bytes.
fn drain_bounded<R: Read>(mut reader: R, cap: usize) -> Result<Vec<u8>, std::io::Error> {
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        if out.len() < cap {
            let take = (cap - out.len()).min(n);
            out.extend_from_slice(&buf[..take]);
        }
    }
    Ok(out)
}

/// Supported external SMT-LIB2 subprocess binaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalSmtKind {
    Z3,
    Cvc5,
}

impl ExternalSmtKind {
    pub fn binary_name(self) -> &'static str {
        match self {
            ExternalSmtKind::Z3 => "z3",
            ExternalSmtKind::Cvc5 => "cvc5",
        }
    }

    pub fn is_available(self) -> bool {
        Command::new(self.binary_name())
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }
}

/// External SMT-LIB2 subprocess runner implementing [`ExternalSmtEscalation`].
#[derive(Clone, Debug)]
pub struct ExternalSmtRunner {
    pub kind: ExternalSmtKind,
    pub version_tag: String,
}

impl ExternalSmtRunner {
    /// Detect and instantiate `kind` if installed on `PATH`.
    pub fn detect(kind: ExternalSmtKind) -> Option<Self> {
        let out = Command::new(kind.binary_name())
            .arg("--version")
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let first_line = String::from_utf8_lossy(&out.stdout)
            .lines()
            .next()
            .unwrap_or(kind.binary_name())
            .trim()
            .to_string();
        Some(Self {
            kind,
            version_tag: first_line,
        })
    }

    /// Auto-detect first available external SMT solver (`z3`, then `cvc5`).
    pub fn detect_any() -> Option<Self> {
        Self::detect(ExternalSmtKind::Z3).or_else(|| Self::detect(ExternalSmtKind::Cvc5))
    }

    /// Run an arbitrary SMT-LIB2 query with a hard timeout and return `(status_line, full_stdout)`.
    ///
    /// Drains `stdin`, `stdout`, and `stderr` concurrently on dedicated threads so queries or
    /// models exceeding the OS 64 KiB pipe buffer never deadlock, enforces checked wall-clock
    /// timeouts, and rejects non-zero exit statuses or `(error ...)` solver responses.
    pub fn query_raw(&self, smt2: &str, timeout: Duration) -> Result<(String, String), String> {
        let timeout_ms = timeout.as_millis().clamp(1, u64::MAX as u128) as u64;
        let mut cmd = Command::new(self.kind.binary_name());
        match self.kind {
            ExternalSmtKind::Z3 => {
                let secs = (timeout_ms.div_ceil(1000)).clamp(1, 3600);
                cmd.arg("-in").arg("-smt2").arg(format!("-T:{secs}"));
            }
            ExternalSmtKind::Cvc5 => {
                let tlimit = timeout_ms.min(3_600_000);
                cmd.arg("--lang")
                    .arg("smt2")
                    .arg(format!("--tlimit={tlimit}"));
            }
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to spawn {}: {e}", self.kind.binary_name()))?;

        // Drain stdout & stderr concurrently while streaming stdin to prevent 64 KiB pipe deadlocks.
        let stdout_pipe = child
            .stdout
            .take()
            .ok_or_else(|| format!("failed taking stdout for {}", self.kind.binary_name()))?;
        let stderr_pipe = child
            .stderr
            .take()
            .ok_or_else(|| format!("failed taking stderr for {}", self.kind.binary_name()))?;
        let stdin_pipe = child.stdin.take();

        let stdout_thread =
            std::thread::spawn(move || drain_bounded(stdout_pipe, MAX_EXTERNAL_SMT_CAPTURE));
        let stderr_thread = std::thread::spawn(move || drain_bounded(stderr_pipe, 256 * 1024));
        let input_bytes = smt2.as_bytes().to_vec();
        let stdin_thread = std::thread::spawn(move || -> Result<(), std::io::Error> {
            if let Some(mut stdin) = stdin_pipe {
                stdin.write_all(&input_bytes)?;
            }
            Ok(())
        });

        // Enforce strict wall-clock timeout without panicking on `Duration::MAX`.
        let deadline = Instant::now()
            .checked_add(timeout)
            .and_then(|d| d.checked_add(Duration::from_millis(250)));
        let exit_status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) => {
                    if deadline.is_some_and(|d| Instant::now() >= d) {
                        let _ = child.kill();
                        let _ = child.wait();
                        let _ = stdout_thread.join();
                        let _ = stderr_thread.join();
                        let _ = stdin_thread.join();
                        return Err(format!(
                            "{} timed out after {} ms",
                            self.kind.binary_name(),
                            timeout.as_millis()
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stdout_thread.join();
                    let _ = stderr_thread.join();
                    let _ = stdin_thread.join();
                    return Err(format!("wait failed: {e}"));
                }
            }
        };

        let stdin_res = stdin_thread
            .join()
            .map_err(|_| "stdin writer thread panicked".to_string())?;
        let stdout_bytes = stdout_thread
            .join()
            .map_err(|_| "stdout reader thread panicked".to_string())?
            .map_err(|e| format!("failed reading stdout: {e}"))?;
        let stderr_bytes = stderr_thread
            .join()
            .map_err(|_| "stderr reader thread panicked".to_string())?
            .map_err(|e| format!("failed reading stderr: {e}"))?;

        let stdout = String::from_utf8_lossy(&stdout_bytes).to_string();
        let stderr = String::from_utf8_lossy(&stderr_bytes).to_string();
        if let Some(err_line) = stdout
            .lines()
            .map(str::trim)
            .find(|l| l.starts_with("(error"))
        {
            return Err(format!(
                "{} reported SMT2 error: {err_line}",
                self.kind.binary_name()
            ));
        }
        if let Err(e) = stdin_res
            && (!exit_status.success() || e.kind() != std::io::ErrorKind::BrokenPipe)
        {
            return Err(format!(
                "failed writing SMT2 query to {}: {e}",
                self.kind.binary_name()
            ));
        }
        if !exit_status.success() {
            return Err(format!(
                "{} exited with status {exit_status} (stderr: {})",
                self.kind.binary_name(),
                stderr.trim()
            ));
        }
        let status = stdout
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with(';'))
            .unwrap_or("")
            .to_string();
        if status.is_empty() {
            return Err(format!(
                "{} returned empty output (stderr: {})",
                self.kind.binary_name(),
                stderr.trim()
            ));
        }
        Ok((status, stdout))
    }

    /// Solve a `VerificationCondition` via external SMT-LIB2, requesting a counterexample model only on `sat`.
    pub fn solve_vc(&self, vc: &VerificationCondition, timeout: Duration) -> VerifyOutcome {
        let start = Instant::now();
        let query = vc.to_smt2_query();
        match self.query_raw(&query, timeout) {
            Ok((status, stdout)) if status == "unsat" => {
                // Reject unexpected trailing stdout lines on `unsat` (`R2-S4-Low4`).
                let non_comment_lines: Vec<&str> = stdout
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty() && !l.starts_with(';'))
                    .collect();
                if non_comment_lines != ["unsat"] {
                    return VerifyOutcome::Inconclusive {
                        vc_name: vc.name.clone(),
                        reason: format!(
                            "{} returned unexpected extra output after unsat: {:?}",
                            self.kind.binary_name(),
                            non_comment_lines
                        ),
                        timed_out: false,
                    };
                }
                VerifyOutcome::Valid(ProofCertificate {
                    goal_hash: vc.goal_hash(),
                    backend: format!(
                        "external:{} ({})",
                        self.kind.binary_name(),
                        self.version_tag
                    ),
                    witness_trace: format!(
                        "external-smt-unsat:{}:{}",
                        self.kind.binary_name(),
                        vc.goal_hash()
                    ),
                })
            }
            Ok((status, _stdout)) if status == "sat" => {
                // Best-effort model query bounded by remaining timeout budget (`R2-S4-Low4`).
                let remaining = timeout.saturating_sub(start.elapsed());
                let model_snippet = if remaining >= Duration::from_millis(25) {
                    let mut model_smt2 = String::from("(set-option :produce-models true)\n");
                    model_smt2.push_str(&query);
                    model_smt2.push_str("(get-model)\n");
                    match self.query_raw(&model_smt2, remaining) {
                        Ok((_, stdout)) => stdout
                            .lines()
                            .skip(1)
                            .map(str::trim)
                            .filter(|l| !l.is_empty())
                            .take(12)
                            .collect::<Vec<_>>()
                            .join(" "),
                        Err(_) => String::new(),
                    }
                } else {
                    String::new()
                };
                VerifyOutcome::Refuted {
                    vc_name: vc.name.clone(),
                    reason: format!(
                        "{} counterexample: {}",
                        self.kind.binary_name(),
                        if model_snippet.is_empty() {
                            "sat".to_string()
                        } else {
                            model_snippet
                        }
                    ),
                }
            }
            Ok((status, _)) => VerifyOutcome::Inconclusive {
                vc_name: vc.name.clone(),
                timed_out: status == "timeout",
                reason: format!("{} returned '{}'", self.kind.binary_name(), status),
            },
            Err(e) => VerifyOutcome::Inconclusive {
                vc_name: vc.name.clone(),
                timed_out: e.contains("timed out"),
                reason: e,
            },
        }
    }
}

impl ExternalSmtEscalation for ExternalSmtRunner {
    fn name(&self) -> &str {
        self.kind.binary_name()
    }

    fn solve_smt(&self, vc: &VerificationCondition, timeout: Duration) -> VerifyOutcome {
        self.solve_vc(vc, timeout)
    }
}
