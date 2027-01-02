//! Synchronization and threading shim for `glam-verify` (`#![forbid(unsafe_code)]`).
//!
//! Zero-cost `std` re-exports by default (0 third-party dependencies); switches to
//! `shuttle` strictly under `--features shuttle`.

#[cfg(not(feature = "shuttle"))]
pub mod atomic {
    pub use std::sync::atomic::{AtomicUsize, Ordering};
}

#[cfg(not(feature = "shuttle"))]
pub mod thread {
    pub use std::thread::scope;
}

#[cfg(feature = "shuttle")]
pub mod atomic {
    pub use shuttle::sync::atomic::{AtomicUsize, Ordering};
}

#[cfg(feature = "shuttle")]
pub mod thread {
    pub use shuttle::thread::scope;
}
