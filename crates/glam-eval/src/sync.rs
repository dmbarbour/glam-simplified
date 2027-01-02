//! Synchronization and threading shim (`#![forbid(unsafe_code)]`).
//!
//! - **Default builds (`!shuttle && !loom`):** zero-cost direct re-exports of `std::sync` and
//!   `std::thread` with **zero third-party dependencies**.
//! - **`--features shuttle`:** routes `Mutex`, `RwLock`, `OnceLock`, `AtomicUsize`, `AtomicBool`,
//!   and `thread::{scope, spawn, yield_now}` through `shuttle` for PCT randomized concurrency
//!   testing and deterministic base64 schedule replay (`Phase C3`).
//! - **`--features loom`:** routes `Mutex`, `RwLock`, `OnceLock`, `AtomicUsize`, `AtomicBool`,
//!   and `thread::{spawn, yield_now}` through `loom` for exhaustive DPOR verification (`Phase C4`).

#[cfg(all(feature = "shuttle", feature = "loom"))]
compile_error!("features `shuttle` and `loom` are mutually exclusive; enable at most one");

pub use std::sync::Arc;

#[cfg(not(any(feature = "shuttle", feature = "loom")))]
pub use std::sync::{Mutex, OnceLock, RwLock};

#[cfg(not(any(feature = "shuttle", feature = "loom")))]
pub mod atomic {
    pub use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
}

#[cfg(not(any(feature = "shuttle", feature = "loom")))]
pub mod thread {
    pub use std::thread::{available_parallelism, scope, spawn, yield_now};
}

#[cfg(feature = "shuttle")]
pub use shuttle::sync::{Mutex, RwLock};

#[cfg(feature = "shuttle")]
pub mod atomic {
    pub use shuttle::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
}

#[cfg(feature = "shuttle")]
pub mod thread {
    pub use shuttle::thread::{scope, spawn, yield_now};
    pub use std::thread::available_parallelism;
}

#[cfg(feature = "loom")]
pub use loom::sync::{Mutex, RwLock};

#[cfg(feature = "loom")]
pub mod atomic {
    pub use loom::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
}

#[cfg(feature = "loom")]
pub mod thread {
    pub use loom::thread::{spawn, yield_now};
    pub use std::thread::{available_parallelism, scope};
}

/// Safe, scheduler-tracked `OnceLock<T>` for `shuttle` and `loom` (`#![forbid(unsafe_code)]`).
///
/// Uses a scheduler-tracked `Mutex<()>` and `AtomicBool` (Release/Acquire) to expose every
/// concurrent initialization / contention / panic-unwind interleaving while delegating immutable
/// `&T` storage safely to `std::sync::OnceLock<T>`.
#[cfg(any(feature = "shuttle", feature = "loom"))]
pub struct OnceLock<T> {
    initialized: atomic::AtomicBool,
    gate: Mutex<()>,
    inner: std::sync::OnceLock<T>,
}

#[cfg(any(feature = "shuttle", feature = "loom"))]
impl<T: std::fmt::Debug> std::fmt::Debug for OnceLock<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnceLock")
            .field("value", &self.inner.get())
            .finish()
    }
}

#[cfg(any(feature = "shuttle", feature = "loom"))]
impl<T> Default for OnceLock<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(any(feature = "shuttle", feature = "loom"))]
impl<T> OnceLock<T> {
    pub fn new() -> Self {
        Self {
            initialized: atomic::AtomicBool::new(false),
            gate: Mutex::new(()),
            inner: std::sync::OnceLock::new(),
        }
    }

    pub fn get(&self) -> Option<&T> {
        if self.initialized.load(atomic::Ordering::Acquire) {
            self.inner.get()
        } else {
            None
        }
    }

    pub fn get_mut(&mut self) -> Option<&mut T> {
        self.inner.get_mut()
    }

    pub fn set(&self, val: T) -> Result<(), T> {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        if self.initialized.load(atomic::Ordering::Relaxed) {
            return Err(val);
        }
        let res = self.inner.set(val);
        if res.is_ok() {
            self.initialized.store(true, atomic::Ordering::Release);
        }
        res
    }

    pub fn get_or_init<F: FnOnce() -> T>(&self, f: F) -> &T {
        if self.initialized.load(atomic::Ordering::Acquire)
            && let Some(v) = self.inner.get()
        {
            return v;
        }
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        if self.initialized.load(atomic::Ordering::Relaxed)
            && let Some(v) = self.inner.get()
        {
            return v;
        }
        let val = f();
        let stored = self.inner.get_or_init(|| val);
        self.initialized.store(true, atomic::Ordering::Release);
        stored
    }
}

/// Cross-backend `AtomicUsize::try_update` (`std::sync` uses `try_update`; `shuttle`/`loom` use `fetch_update`).
#[inline]
pub fn atomic_try_update<F>(
    atom: &atomic::AtomicUsize,
    set_order: atomic::Ordering,
    fetch_order: atomic::Ordering,
    f: F,
) -> Result<usize, usize>
where
    F: FnMut(usize) -> Option<usize>,
{
    #[cfg(any(feature = "shuttle", feature = "loom"))]
    {
        atom.fetch_update(set_order, fetch_order, f)
    }
    #[cfg(not(any(feature = "shuttle", feature = "loom")))]
    {
        atom.try_update(set_order, fetch_order, f)
    }
}
