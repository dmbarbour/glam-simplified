//! Synchronization and threading shim for `glam-verify` (`#![forbid(unsafe_code)]`).
//!
//! Zero-cost `std` re-exports by default (0 third-party dependencies); switches to
//! `shuttle` or `loom` strictly under `--features shuttle` / `--features loom`.

#[cfg(all(feature = "shuttle", feature = "loom"))]
compile_error!("features `shuttle` and `loom` are mutually exclusive; enable at most one");

#[cfg(not(any(feature = "shuttle", feature = "loom")))]
pub mod atomic {
    pub use std::sync::atomic::{AtomicUsize, Ordering};
}

#[cfg(not(any(feature = "shuttle", feature = "loom")))]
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

#[cfg(feature = "loom")]
pub mod atomic {
    pub use loom::sync::atomic::{AtomicUsize, Ordering};
}

#[cfg(feature = "loom")]
pub mod thread {
    pub use std::thread::scope;
}
