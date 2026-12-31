//! Quantitative Type Theory (QTT) usage multiplicity semiring: `{0, 1, ω}`.
//!
//! - `Zero` (`0`): Erased at runtime (types, proofs, ghost state, Hoare specs).
//! - `One` (`1`): Linear resource used exactly once (cursors, label defs, proof obligations).
//! - `Many` (`ω`): Unrestricted, copyable, discardable pure value.

use core::fmt;
use core::ops::{Add, Mul};

/// QTT usage multiplicity.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Usage {
    /// `0` — Erased / compile-time & proof-only.
    Zero = 0,
    /// `1` — Strictly linear (must be consumed once).
    One = 1,
    /// `ω` — Unrestricted (0, 1, or many uses).
    Many = 2,
}

impl Usage {
    pub const fn tag(self) -> u8 {
        self as u8
    }

    /// Checks whether actual consumption `used` satisfies declared availability `self`.
    pub const fn allows_consumption(self, used: Usage) -> bool {
        matches!(
            (self, used),
            (Usage::Many, _) | (Usage::One, Usage::One) | (Usage::Zero, Usage::Zero)
        )
    }
}

impl Add for Usage {
    type Output = Usage;
    fn add(self, rhs: Usage) -> Usage {
        match (self, rhs) {
            (Usage::Zero, x) | (x, Usage::Zero) => x,
            _ => Usage::Many,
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
        f.write_str(["0", "1", "ω"][*self as usize])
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
        if factor == Usage::One {
            self.clone()
        } else {
            Self(self.0.iter().map(|&u| factor * u).collect())
        }
    }

    pub fn pop_last(&mut self) -> Usage {
        self.0.pop().unwrap_or(Usage::Zero)
    }
}

/// Substructural resource discipline (2-bit join-semilattice):
/// - `UNRESTRICTED` (`0`): pure immutable data (copyable, droppable, shareable everywhere).
/// - `LINEAR` (`1`): future-facing obligation/capability (must be discharged once; allowed across
///   mutually exclusive `:if`/`:match`/`:try-alt` branches when consumed identically).
/// - `UNIQUE` (`2`): past-facing no-aliasing handle (`Usage::One`; forbidden to capture owned
///   across speculative `:try-alt` — borrow read-only via `BorrowTy` instead).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceMode(u8);

impl ResourceMode {
    pub const UNRESTRICTED: Self = Self(0);
    pub const LINEAR: Self = Self(1);
    pub const UNIQUE: Self = Self(2);
    pub const LINEAR_UNIQUE: Self = Self(3);

    pub const fn tag(self) -> u8 {
        self.0
    }
    pub const fn from_tag(tag: u8) -> Option<Self> {
        if tag <= 3 { Some(Self(tag)) } else { None }
    }
    pub const fn is_substructural(self) -> bool {
        self.0 != 0
    }
    pub const fn is_linear(self) -> bool {
        (self.0 & 1) != 0
    }
    pub const fn is_unique(self) -> bool {
        (self.0 & 2) != 0
    }
    pub const fn join(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}
