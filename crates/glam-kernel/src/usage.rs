//! Quantitative Type Theory (QTT) usage multiplicity semiring: `{0, 1, ω}`.
//!
//! - `Zero` (`0`): Erased at runtime (types, proofs, ghost state, Hoare specs).
//! - `One` (`1`): Linear resource used exactly once (cursors, label defs, proof obligations).
//! - `Many` (`ω`): Unrestricted, copyable, discardable pure value.

use core::fmt;
use core::ops::{Add, Mul};

/// QTT usage multiplicity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Usage {
    /// `0` — Erased / compile-time & proof-only.
    Zero,
    /// `1` — Strictly linear (must be consumed once).
    One,
    /// `ω` — Unrestricted (0, 1, or many uses).
    Many,
}

impl Usage {
    pub const fn tag(self) -> u8 {
        match self {
            Usage::Zero => 0,
            Usage::One => 1,
            Usage::Many => 2,
        }
    }

    /// Checks whether actual consumption `used` satisfies declared availability `self`.
    ///
    /// - `Zero` allows only `Zero` consumption (erased bindings cannot be used at runtime).
    /// - `One` requires exact `One` consumption (cannot be dropped or duplicated).
    /// - `Many` allows `Zero`, `One`, or `Many`.
    pub const fn allows_consumption(self, used: Usage) -> bool {
        match self {
            Usage::Zero => matches!(used, Usage::Zero),
            Usage::One => matches!(used, Usage::One),
            Usage::Many => true,
        }
    }
}

impl Add for Usage {
    type Output = Usage;

    fn add(self, rhs: Usage) -> Usage {
        match (self, rhs) {
            (Usage::Zero, x) | (x, Usage::Zero) => x,
            (Usage::One, Usage::One) | (Usage::Many, _) | (_, Usage::Many) => Usage::Many,
        }
    }
}

impl Mul for Usage {
    type Output = Usage;

    fn mul(self, rhs: Usage) -> Usage {
        match (self, rhs) {
            (Usage::Zero, _) | (_, Usage::Zero) => Usage::Zero,
            (Usage::One, x) | (x, Usage::One) => x,
            (Usage::Many, Usage::Many) => Usage::Many,
        }
    }
}

impl fmt::Display for Usage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Usage::Zero => f.write_str("0"),
            Usage::One => f.write_str("1"),
            Usage::Many => f.write_str("ω"),
        }
    }
}

/// Per-binder usage vector aligned with the local typing context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsageVec(pub Vec<Usage>);

impl UsageVec {
    pub fn zeros(len: usize) -> Self {
        Self(vec![Usage::Zero; len])
    }

    pub fn add(&self, other: &Self) -> Self {
        debug_assert_eq!(self.0.len(), other.0.len());
        Self(self.0.iter().zip(&other.0).map(|(&a, &b)| a + b).collect())
    }

    pub fn scale(&self, factor: Usage) -> Self {
        Self(self.0.iter().map(|&u| factor * u).collect())
    }

    pub fn pop_last(&mut self) -> Usage {
        self.0.pop().unwrap_or(Usage::Zero)
    }
}
