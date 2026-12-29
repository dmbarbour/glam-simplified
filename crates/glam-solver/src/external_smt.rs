//! Optional external SMT-LIB2 subprocess adapter (`z3` and `cvc5`).
//!
//! Serves two roles:
//! 1. **Tier 3 Escalation (`TrustedExternally`)**: For VCs that exceed Tier 2 bit-blasting
//!    limits (e.g., unconstrained `64x64` symbolic multiplication or large array chains).
//!    Certificates carry backend prefix `"external:"` so `glam-db` NEVER mislabels them as
//!    `VerifiedLocally`.
//! 2. **Differential Test Oracle**: Cross-checks our zero-dep `QF_ABV` bit-blaster against
//!    `z3` and `cvc5` across randomized and stress-test formulas.

use std::io::Write;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use glam_verify::{ExternalSmtEscalation, ProofCertificate, VerificationCondition, VerifyOutcome};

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
    pub fn query_raw(&self, smt2: &str, timeout: Duration) -> Result<(String, String), String> {
        let timeout_ms = timeout.as_millis().max(1);
        let mut cmd = Command::new(self.kind.binary_name());
        match self.kind {
            ExternalSmtKind::Z3 => {
                cmd.arg("-in")
                    .arg("-smt2")
                    .arg(format!("-T:{}", (timeout_ms.div_ceil(1000)).max(1)));
            }
            ExternalSmtKind::Cvc5 => {
                cmd.arg("--lang")
                    .arg("smt2")
                    .arg(format!("--tlimit={timeout_ms}"));
            }
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to spawn {}: {e}", self.kind.binary_name()))?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(smt2.as_bytes())
                .map_err(|e| format!("failed writing SMT2 stdin: {e}"))?;
        }

        // Enforce strict wall-clock timeout in case solver ignores soft flags.
        let deadline = Instant::now() + timeout + Duration::from_millis(250);
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err(format!(
                            "{} timed out after {} ms",
                            self.kind.binary_name(),
                            timeout.as_millis()
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => return Err(format!("wait failed: {e}")),
            }
        }

        let output = child
            .wait_with_output()
            .map_err(|e| format!("failed collecting output: {e}"))?;
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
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

    /// Solve a `VerificationCondition` via external SMT-LIB2, requesting a counterexample model on `sat`.
    pub fn solve_vc(&self, vc: &VerificationCondition, timeout: Duration) -> VerifyOutcome {
        let mut smt2 = String::from("(set-option :produce-models true)\n");
        smt2.push_str(&vc.to_smt2_query());
        smt2.push_str("(get-model)\n");

        match self.query_raw(&smt2, timeout) {
            Ok((status, _stdout)) if status == "unsat" => VerifyOutcome::Valid(ProofCertificate {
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
            }),
            Ok((status, stdout)) if status == "sat" => {
                let model_snippet: String = stdout
                    .lines()
                    .skip(1)
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .take(12)
                    .collect::<Vec<_>>()
                    .join(" ");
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
            Ok((status, _)) => VerifyOutcome::Refuted {
                vc_name: vc.name.clone(),
                reason: format!("{} returned '{}'", self.kind.binary_name(), status),
            },
            Err(e) => VerifyOutcome::Refuted {
                vc_name: vc.name.clone(),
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
