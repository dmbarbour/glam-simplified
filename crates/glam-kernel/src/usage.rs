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
    pub const ALL: [Self; 3] = [Self::Zero, Self::One, Self::Many];

    pub const fn tag(self) -> u8 {
        self as u8
    }

    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Zero),
            1 => Some(Self::One),
            2 => Some(Self::Many),
            _ => None,
        }
    }

    /// Checks whether actual consumption `used` satisfies declared availability `self`.
    pub const fn allows_consumption(self, used: Usage) -> bool {
        match self {
            Usage::Many => true,
            Usage::One => matches!(used, Usage::One),
            Usage::Zero => matches!(used, Usage::Zero),
        }
    }
}

impl Add for Usage {
    type Output = Usage;
    fn add(self, rhs: Usage) -> Usage {
        match (self, rhs) {
            (Usage::Zero, x) | (x, Usage::Zero) => x,
            (Usage::One | Usage::Many, Usage::One | Usage::Many) => Usage::Many,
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
        f.write_str(match self {
            Usage::Zero => "0",
            Usage::One => "1",
            Usage::Many => "ω",
        })
    }
}

/// Per-binder usage vector aligned with the local typing context (`absurd` tracks ex-falso paths).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsageVec {
    pub uses: Vec<Usage>,
    pub absurd: bool,
}

impl UsageVec {
    pub fn zeros(len: usize) -> Self {
        Self {
            uses: vec![Usage::Zero; len],
            absurd: false,
        }
    }

    pub fn absurd_zeros(len: usize) -> Self {
        Self {
            uses: vec![Usage::Zero; len],
            absurd: true,
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        debug_assert_eq!(self.uses.len(), other.uses.len());
        Self {
            uses: self
                .uses
                .iter()
                .zip(&other.uses)
                .map(|(&a, &b)| a + b)
                .collect(),
            absurd: self.absurd || other.absurd,
        }
    }

    pub fn scale(&self, factor: Usage) -> Self {
        match factor {
            Usage::One => self.clone(),
            Usage::Zero => Self::zeros(self.uses.len()),
            Usage::Many => Self {
                uses: self.uses.iter().map(|&u| factor * u).collect(),
                absurd: self.absurd,
            },
        }
    }

    pub fn pop_last(&mut self) -> Usage {
        self.uses.pop().unwrap_or(Usage::Zero)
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
    pub const ALL_MASK: u8 = Self::LINEAR.0 | Self::UNIQUE.0;

    pub const fn tag(self) -> u8 {
        self.0
    }
    pub const fn from_tag(tag: u8) -> Option<Self> {
        if (tag & !Self::ALL_MASK) == 0 {
            Some(Self(tag))
        } else {
            None
        }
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
    /// `true` iff every resource discipline bit in `self` is permitted by `other`.
    pub const fn is_subset_of(self, other: Self) -> bool {
        (self.0 & !other.0) == 0
    }
}

/// Stratified universe sort separating proof-irrelevant propositions, first-order value
/// types (indexed by `ResourceMode`), second-class computation (`Pi`) types, and
/// non-escaping second-class borrow (`&T`) types by construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Sort {
    /// Proof-irrelevant, erased proposition universe.
    Prop,
    /// First-order, borrow-free value types at universe level `u` with resource discipline `mode`.
    /// Default `:Type u` corresponds to `Sort::Val(u, ResourceMode::UNRESTRICTED)`.
    Val(u32, ResourceMode),
    /// Second-class computation / function types (`Pi` returning non-`Prop`), indexed by
    /// closure capture discipline (`UNRESTRICTED` = reusable `Fn`, `LINEAR`/`UNIQUE` = one-shot `FnOnce`).
    Comp(u32, ResourceMode),
    /// Second-class borrowed types (`&T`). Cannot escape or be stored in first-order data.
    Borrow(u32),
}

impl Sort {
    pub const TYPE0: Self = Self::Val(0, ResourceMode::UNRESTRICTED);

    /// Subsorting partial order `self <: other`:
    /// - `Prop <: Prop`
    /// - `Val(u, m1) <: Val(u, m2)` iff `m1 ⊆ m2`
    /// - `Val(u, m1) <: Comp(u, m2)` iff `m1 ⊆ m2` (`R15-S1-01`: never drops linearity/uniqueness!)
    /// - `Comp(u, m1) <: Comp(u, m2)` iff `m1 ⊆ m2` (`R15-S1-02`: `Fn <: FnOnce`)
    /// - `Borrow(u) <: Borrow(u)`
    pub const fn is_subsort_of(self, other: Self) -> bool {
        match self {
            Self::Prop => matches!(other, Self::Prop),
            Self::Val(u1, m1) => match other {
                Self::Val(u2, m2) | Self::Comp(u2, m2) => u1 == u2 && m1.is_subset_of(m2),
                Self::Prop | Self::Borrow(_) => false,
            },
            Self::Comp(u1, m1) => {
                matches!(other, Self::Comp(u2, m2) if u1 == u2 && m1.is_subset_of(m2))
            }
            Self::Borrow(u1) => matches!(other, Self::Borrow(u2) if u1 == u2),
        }
    }

    /// Least upper bound in the sort partial order (if comparable).
    pub const fn join(self, other: Self) -> Option<Self> {
        match (self, other) {
            (Self::Prop, Self::Prop) => Some(Self::Prop),
            (Self::Val(u1, m1), Self::Val(u2, m2)) if u1 == u2 => Some(Self::Val(u1, m1.join(m2))),
            (Self::Val(u1, m1), Self::Comp(u2, m2))
            | (Self::Comp(u1, m1), Self::Val(u2, m2))
            | (Self::Comp(u1, m1), Self::Comp(u2, m2))
                if u1 == u2 =>
            {
                Some(Self::Comp(u1, m1.join(m2)))
            }
            (Self::Borrow(u1), Self::Borrow(u2)) if u1 == u2 => Some(Self::Borrow(u1)),
            (Self::Prop | Self::Val(_, _) | Self::Comp(_, _) | Self::Borrow(_), _) => None,
        }
    }

    pub const fn is_prop(self) -> bool {
        matches!(self, Self::Prop)
    }
    pub const fn is_borrow(self) -> bool {
        matches!(self, Self::Borrow(_))
    }
    pub const fn is_comp(self) -> bool {
        matches!(self, Self::Comp(_, _))
    }
    /// Resource mode of inhabitants of a type `T : self`.
    pub const fn mode(self) -> ResourceMode {
        match self {
            Self::Val(_, m) | Self::Comp(_, m) => m,
            Self::Prop | Self::Borrow(_) => ResourceMode::UNRESTRICTED,
        }
    }
    /// Universe level (`Prop` sits at level 0 for `max` calculations).
    pub const fn level(self) -> u32 {
        match self {
            Self::Prop => 0,
            Self::Val(u, _) | Self::Comp(u, _) | Self::Borrow(u) => u,
        }
    }
    /// Sort of the universe term `Term::Sort(self)` itself:
    /// - `Prop : Val(0, UNRESTRICTED)`
    /// - `Val(u, _) : Val(u + 1, UNRESTRICTED)`
    /// - `Comp(u, _) : Comp(u + 1, UNRESTRICTED)`
    /// - `Borrow(u) : Borrow(u + 1)`
    pub const fn sort_of_sort(self) -> Option<Self> {
        match self {
            Self::Prop => Some(Self::TYPE0),
            Self::Val(u, _) => match u.checked_add(1) {
                Some(n) => Some(Self::Val(n, ResourceMode::UNRESTRICTED)),
                None => None,
            },
            Self::Comp(u, _) => match u.checked_add(1) {
                Some(n) => Some(Self::Comp(n, ResourceMode::UNRESTRICTED)),
                None => None,
            },
            Self::Borrow(u) => match u.checked_add(1) {
                Some(n) => Some(Self::Borrow(n)),
                None => None,
            },
        }
    }
}
