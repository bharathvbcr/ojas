//! Bounded LRU cache for lowered IR device pipelines.
//!
//! Enforces explicit entry count limits, byte limits charged to a [`Budget`],
//! and per-compilation execution deadlines so repeated strided shapes or
//! dynamic graph workloads cannot trigger unbounded memory growth or
//! compilation stalls inside Gusset-hosted Go services.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::ir::IrCacheKey;
use crate::{Budget, OjasError, Reservation};

/// Default maximum number of lowered IR pipelines cached per backend instance.
pub const DEFAULT_IR_CACHE_MAX_ENTRIES: usize = 256;
/// Default maximum byte footprint of cached IR pipelines (16 MiB).
pub const DEFAULT_IR_CACHE_MAX_BYTES: u64 = 16 << 20;
/// Default maximum wall-clock budget for a single pipeline compilation (2 s).
pub const DEFAULT_IR_COMPILE_DEADLINE: Duration = Duration::from_secs(2);

/// Hit, miss, eviction, and live footprint statistics for [`IrPipelineCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IrCacheStats {
    /// Number of cache lookups satisfied without recompiling.
    pub hits: u64,
    /// Number of cache lookups that compiled a new entry.
    pub misses: u64,
    /// Number of entries evicted to respect entry or byte limits.
    pub evictions: u64,
    /// Current number of cached entries.
    pub live_entries: usize,
    /// Current byte footprint of cached entries.
    pub live_bytes: u64,
}

struct Entry<V> {
    value: V,
    bytes: u64,
    last_used: u64,
    _reservation: Option<Reservation>,
}

/// Bounded LRU cache of compiled IR pipelines backed by [`Budget`] accounting
/// and explicit compilation deadline enforcement.
pub struct IrPipelineCache<V> {
    entries: HashMap<IrCacheKey, Entry<V>>,
    max_entries: usize,
    max_bytes: u64,
    live_bytes: u64,
    clock: u64,
    compile_deadline: Option<Duration>,
    stats: IrCacheStats,
}

impl<V: Clone> IrPipelineCache<V> {
    /// Construct a bounded cache. Both `max_entries` and `max_bytes` must be positive.
    pub fn new(
        max_entries: usize,
        max_bytes: u64,
        compile_deadline: Option<Duration>,
    ) -> Result<Self, OjasError> {
        if max_entries == 0 || max_bytes == 0 {
            return Err(OjasError::OutOfRange {
                op: "IrPipelineCache::new",
                detail: format!(
                    "cache bounds must be positive, got max_entries={max_entries}, max_bytes={max_bytes}"
                ),
            });
        }
        Ok(Self {
            entries: HashMap::new(),
            max_entries,
            max_bytes,
            live_bytes: 0,
            clock: 0,
            compile_deadline,
            stats: IrCacheStats::default(),
        })
    }

    /// Construct a cache with default Gusset-safe bounds.
    pub fn with_defaults() -> Self {
        Self {
            entries: HashMap::new(),
            max_entries: DEFAULT_IR_CACHE_MAX_ENTRIES,
            max_bytes: DEFAULT_IR_CACHE_MAX_BYTES,
            live_bytes: 0,
            clock: 0,
            compile_deadline: Some(DEFAULT_IR_COMPILE_DEADLINE),
            stats: IrCacheStats::default(),
        }
    }

    /// Current cache statistics.
    pub fn stats(&self) -> IrCacheStats {
        IrCacheStats {
            live_entries: self.entries.len(),
            live_bytes: self.live_bytes,
            ..self.stats
        }
    }

    /// Clear all cached pipelines, releasing their [`Budget`] reservations.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.live_bytes = 0;
    }

    /// Look up `key` or compile it via `compile`, enforcing `max_entries`,
    /// `max_bytes`, optional `budget` reservation, and `compile_deadline`.
    ///
    /// A failed compilation or exceeded deadline/budget caches nothing.
    pub fn get_or_compile(
        &mut self,
        op: &'static str,
        key: IrCacheKey,
        budget: Option<&Budget>,
        compile: impl FnOnce() -> Result<(V, u64), OjasError>,
    ) -> Result<V, OjasError> {
        if let Some(entry) = self.entries.get_mut(&key) {
            self.clock = self.clock.saturating_add(1);
            entry.last_used = self.clock;
            self.stats.hits = self.stats.hits.saturating_add(1);
            return Ok(entry.value.clone());
        }

        if let Some(deadline) = self.compile_deadline {
            if deadline.is_zero() {
                return Err(OjasError::Unsupported {
                    op,
                    detail: "IR pipeline compilation deadline expired before start".to_string(),
                });
            }
        }

        let started = Instant::now();
        let (value, bytes) = compile()?;
        if let Some(deadline) = self.compile_deadline {
            let elapsed = started.elapsed();
            if elapsed > deadline {
                return Err(OjasError::Unsupported {
                    op,
                    detail: format!(
                        "IR pipeline compilation exceeded deadline ({elapsed:?} > {deadline:?})"
                    ),
                });
            }
        }

        if bytes > self.max_bytes {
            return Err(OjasError::CapacityExceeded {
                requested: bytes,
                cap: self.max_bytes,
                live: self.live_bytes,
                detail: None,
            });
        }

        // Evict LRU entries until entry count and byte limits fit.
        while self.entries.len() >= self.max_entries
            || self.live_bytes.saturating_add(bytes) > self.max_bytes
        {
            if !self.evict_lru() {
                break;
            }
        }

        // Charge to Budget if provided; if Budget is tight, evict more cached
        // pipelines before refusing fail-closed.
        let reservation = if let Some(b) = budget {
            match b.try_reserve(bytes) {
                Ok(r) => Some(r),
                Err(OjasError::CapacityExceeded { .. }) => {
                    let mut res = None;
                    while self.evict_lru() {
                        if let Ok(r) = b.try_reserve(bytes) {
                            res = Some(r);
                            break;
                        }
                    }
                    match res {
                        Some(r) => Some(r),
                        None => Some(b.try_reserve(bytes)?),
                    }
                }
                Err(e) => return Err(e),
            }
        } else {
            None
        };

        self.clock = self.clock.saturating_add(1);
        self.stats.misses = self.stats.misses.saturating_add(1);
        self.live_bytes = self.live_bytes.saturating_add(bytes);
        self.entries.insert(
            key,
            Entry {
                value: value.clone(),
                bytes,
                last_used: self.clock,
                _reservation: reservation,
            },
        );
        Ok(value)
    }

    fn evict_lru(&mut self) -> bool {
        let Some(victim_key) = self
            .entries
            .iter()
            .min_by_key(|(_, e)| e.last_used)
            .map(|(k, _)| k.clone())
        else {
            return false;
        };
        if let Some(evicted) = self.entries.remove(&victim_key) {
            self.live_bytes = self.live_bytes.saturating_sub(evicted.bytes);
            self.stats.evictions = self.stats.evictions.saturating_add(1);
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::fnv1a64;

    fn key(name: &str) -> IrCacheKey {
        IrCacheKey {
            hash: fnv1a64(name.as_bytes()),
            signature: name.to_string(),
        }
    }

    #[test]
    fn lru_eviction_and_budget_bounds_hold() {
        let budget = Budget::new(256);
        let mut cache = IrPipelineCache::<u32>::new(2, 200, Some(Duration::from_secs(1))).unwrap();

        let v1 = cache
            .get_or_compile("test", key("a"), Some(&budget), || Ok((1, 100)))
            .unwrap();
        assert_eq!(v1, 1);
        assert_eq!(budget.live_bytes().unwrap(), 100);

        let v2 = cache
            .get_or_compile("test", key("b"), Some(&budget), || Ok((2, 100)))
            .unwrap();
        assert_eq!(v2, 2);
        assert_eq!(budget.live_bytes().unwrap(), 200);

        // Hit "a" so "b" becomes LRU.
        let v1_hit = cache
            .get_or_compile("test", key("a"), Some(&budget), || panic!("should hit"))
            .unwrap();
        assert_eq!(v1_hit, 1);

        // Inserting "c" evicts "b" and keeps total bytes == 200.
        let v3 = cache
            .get_or_compile("test", key("c"), Some(&budget), || Ok((3, 100)))
            .unwrap();
        assert_eq!(v3, 3);
        let st = cache.stats();
        assert_eq!(st.hits, 1);
        assert_eq!(st.misses, 3);
        assert_eq!(st.evictions, 1);
        assert_eq!(st.live_entries, 2);
        assert_eq!(st.live_bytes, 200);
        assert_eq!(budget.live_bytes().unwrap(), 200);

        // Single entry larger than max_bytes is refused fail-closed.
        assert!(matches!(
            cache.get_or_compile("test", key("huge"), Some(&budget), || Ok((9, 201))),
            Err(OjasError::CapacityExceeded { .. })
        ));
    }

    #[test]
    fn zero_deadline_refuses_compilation_fail_closed() {
        let mut cache = IrPipelineCache::<u32>::new(4, 1024, Some(Duration::ZERO)).unwrap();
        assert!(matches!(
            cache.get_or_compile("test", key("k"), None, || Ok((1, 16))),
            Err(OjasError::Unsupported { .. })
        ));
        assert_eq!(cache.stats().live_entries, 0);
    }
}
