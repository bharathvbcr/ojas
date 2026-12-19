//! Adapter bridging [`ojas_core::Budget`] to `tessl`'s [`PoolLedger`] trait.
//!
//! `tessl` itself is a standalone leaf crate with zero `ojas-*` dependencies.
//! This module lives in `ojas-metal` and implements [`PoolLedger`] on top of
//! two children of one [`Budget`]:
//!
//! - `live`: buffers handed out or dropped and waiting for the GPU, and
//! - `cache`: buffers parked on the runtime's free list.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use ojas_core::{Budget, BudgetTrimHandler, OjasError, Reservation};
use tessl::pool_ledger::{LedgerClass, LedgerRefused, PoolLedger};

/// The reservations held for each balance, by the size they were taken at.
#[derive(Default)]
struct Held {
    live: HashMap<u64, Vec<Reservation>>,
    cached: HashMap<u64, Vec<Reservation>>,
    /// Releases for a size with no reservation held: a charge the pool never
    /// made. A correct pool leaves this at zero.
    unmatched: u64,
}

impl Held {
    fn of(&mut self, class: LedgerClass) -> &mut HashMap<u64, Vec<Reservation>> {
        match class {
            LedgerClass::Live => &mut self.live,
            LedgerClass::Cached => &mut self.cached,
        }
    }
}

#[derive(Debug)]
struct NoOpTrim;

impl BudgetTrimHandler for NoOpTrim {
    fn trim_memory(&self, _needed_bytes: u64) -> u64 {
        0
    }
}

/// A [`PoolLedger`] over two children of one [`ojas_core::Budget`]:
///
/// - `live`, the buffers handed out or dropped and waiting for the GPU, and
/// - `cache`, the buffers parked on the runtime's free list,
///
/// so the free-list cache is visible beside the live bytes and both count
/// against the parent's cap.
pub struct OjasBudgetLedger {
    live: Budget,
    cache: Budget,
    held: Mutex<Held>,
}

impl std::fmt::Debug for OjasBudgetLedger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OjasBudgetLedger")
            .field("live_bytes", &self.live_bytes())
            .field("cached_bytes", &self.cached_bytes())
            .finish()
    }
}

impl OjasBudgetLedger {
    /// A ledger charging `root`. The live child may take all of `root`'s cap;
    /// the cache child is capped at `cache_cap_bytes`.
    pub fn new(root: &Budget, cache_cap_bytes: u64) -> Arc<Self> {
        let live = root.child(root.cap_bytes());
        let cache = root.child(cache_cap_bytes);

        // Child budgets must not delegate to root's trim handler.
        // BufferPool::charge_fresh already drives its own ladder,
        // so try_charge must fail fast without recursing back to the device thread.
        let noop: Arc<dyn BudgetTrimHandler> = Arc::new(NoOpTrim);
        live.set_trim_handler(Arc::clone(&noop));
        cache.set_trim_handler(noop);

        Arc::new(Self {
            live,
            cache,
            held: Mutex::new(Held::default()),
        })
    }

    /// This ledger as the trait object `GpuRuntime::set_pool_ledger` installs.
    pub fn as_pool_ledger(self: &Arc<Self>) -> Arc<dyn PoolLedger> {
        self.clone()
    }

    /// Bytes charged for buffers handed out or waiting for the GPU.
    pub fn live_bytes(&self) -> u64 {
        self.live.live_bytes().unwrap_or(0)
    }

    /// Bytes charged for buffers parked on the runtime's free list.
    pub fn cached_bytes(&self) -> u64 {
        self.cache.live_bytes().unwrap_or(0)
    }

    /// Releases that matched no charge. Zero unless the pool is wrong.
    pub fn unmatched_releases(&self) -> u64 {
        self.lock().unmatched
    }

    /// The error for a pool allocation failure that `error` (a tessl pool
    /// message) reports as a refused charge; `None` for any other message.
    pub fn capacity_error(error: &str) -> Option<OjasError> {
        LedgerRefused::parse(error).map(Self::refusal_error)
    }

    /// A refused charge as the [`OjasError`] a caller sees.
    pub fn refusal_error(refused: LedgerRefused) -> OjasError {
        OjasError::CapacityExceeded {
            requested: refused.requested,
            cap: refused.cap,
            live: refused.live,
            detail: None,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn budget(&self, class: LedgerClass) -> &Budget {
        match class {
            LedgerClass::Live => &self.live,
            LedgerClass::Cached => &self.cache,
        }
    }

    /// The refusal for a reservation `OjasError` that is not a plain cap
    /// hit (an overflowing counter): numbers that cannot be exceeded.
    fn refused(&self, class: LedgerClass, bytes: u64, error: OjasError) -> LedgerRefused {
        match error {
            OjasError::CapacityExceeded {
                requested,
                cap,
                live,
                ..
            } => LedgerRefused {
                requested,
                cap,
                live,
            },
            _ => LedgerRefused {
                requested: bytes,
                cap: self.budget(class).cap_bytes(),
                live: u64::MAX,
            },
        }
    }
}

impl PoolLedger for OjasBudgetLedger {
    fn try_charge(&self, class: LedgerClass, bytes: u64) -> Result<(), LedgerRefused> {
        let reservation = self
            .budget(class)
            .try_reserve(bytes)
            .map_err(|e| self.refused(class, bytes, e))?;
        self.lock()
            .of(class)
            .entry(bytes)
            .or_default()
            .push(reservation);
        Ok(())
    }

    fn release(&self, class: LedgerClass, bytes: u64) {
        // Dropped outside the lock: dropping releases the charge up the chain.
        let reservation = {
            let mut held = self.lock();
            let popped = held.of(class).get_mut(&bytes).and_then(Vec::pop);
            if popped.is_none() {
                held.unmatched += 1;
            }
            popped
        };
        drop(reservation);
    }
}
