//! A typed, process-wide provider registry.
//!
//! [`ProviderRegistry`] maps a small copyable key (a device code, a provider
//! kind) to one shared provider object. It is the one registry ojas builds
//! extension points on: `ojas-cluster`'s clustering-engine providers and
//! `ojas-capi`'s external device providers each hold their own
//! `ProviderRegistry` with their own key and provider types, so a lookup can
//! never return a provider of the wrong kind.
//!
//! Registration never overwrites: registering a key that already has a
//! provider is [`RegistryError::AlreadyRegistered`], and the caller
//! unregisters first to replace it. A poisoned lock (a panic while another
//! thread held it) recovers the inner map, because every operation leaves the
//! map consistent before it can panic.
//!
//! A registry that lives in a `static` wraps it in a [`std::sync::LazyLock`]:
//!
//! ```
//! use std::sync::{Arc, LazyLock};
//! use ojas_core::registry::{ProviderRegistry, RegistryError};
//!
//! trait Greeter: Send + Sync {
//!     fn greet(&self) -> &'static str;
//! }
//! struct Hello;
//! impl Greeter for Hello {
//!     fn greet(&self) -> &'static str {
//!         "hello"
//!     }
//! }
//!
//! static GREETERS: LazyLock<ProviderRegistry<u32, dyn Greeter>> =
//!     LazyLock::new(ProviderRegistry::new);
//!
//! GREETERS.register(7, Arc::new(Hello)).unwrap();
//! assert_eq!(GREETERS.get(7).unwrap().greet(), "hello");
//! assert_eq!(
//!     GREETERS.register(7, Arc::new(Hello)),
//!     Err(RegistryError::AlreadyRegistered)
//! );
//! assert!(GREETERS.unregister(7).is_some());
//! assert!(!GREETERS.contains(7));
//! ```

use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Why a [`ProviderRegistry`] refused a registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegistryError {
    /// The key already has a registered provider. Unregister it first to
    /// replace it.
    AlreadyRegistered,
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyRegistered => f.write_str("a provider is already registered for this key"),
        }
    }
}

impl std::error::Error for RegistryError {}

/// A thread-safe map from a key `K` to one shared provider `Arc<P>`.
///
/// `P` is usually a trait object (`dyn SomeProvider`). See the
/// [module documentation](self) for the contract.
pub struct ProviderRegistry<K, P: ?Sized> {
    map: RwLock<HashMap<K, Arc<P>>>,
}

impl<K, P: ?Sized> fmt::Debug for ProviderRegistry<K, P>
where
    K: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let map = self.map.read().unwrap_or_else(PoisonError::into_inner);
        let keys: Vec<&K> = map.keys().collect();
        f.debug_struct("ProviderRegistry")
            .field("keys", &keys)
            .finish_non_exhaustive()
    }
}

impl<K: Eq + Hash + Copy, P: ?Sized> Default for ProviderRegistry<K, P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash + Copy, P: ?Sized> ProviderRegistry<K, P> {
    /// An empty registry. A `static` registry wraps this in a
    /// [`std::sync::LazyLock`].
    pub fn new() -> Self {
        Self {
            map: RwLock::new(HashMap::new()),
        }
    }

    fn read(&self) -> RwLockReadGuard<'_, HashMap<K, Arc<P>>> {
        self.map.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> RwLockWriteGuard<'_, HashMap<K, Arc<P>>> {
        self.map.write().unwrap_or_else(PoisonError::into_inner)
    }

    /// Register `provider` for `key`.
    ///
    /// # Errors
    ///
    /// [`RegistryError::AlreadyRegistered`] if `key` already has a provider;
    /// the registered provider is left in place. The check and the insert
    /// happen under one write lock, so two racing registrations of one key
    /// cannot both succeed.
    pub fn register(&self, key: K, provider: Arc<P>) -> Result<(), RegistryError> {
        let mut map = self.write();
        if map.contains_key(&key) {
            return Err(RegistryError::AlreadyRegistered);
        }
        map.insert(key, provider);
        Ok(())
    }

    /// Remove and return the provider registered for `key`, if any.
    pub fn unregister(&self, key: K) -> Option<Arc<P>> {
        self.write().remove(&key)
    }

    /// The provider registered for `key`, if any.
    pub fn get(&self, key: K) -> Option<Arc<P>> {
        self.read().get(&key).cloned()
    }

    /// Whether a provider is registered for `key`.
    pub fn contains(&self, key: K) -> bool {
        self.read().contains_key(&key)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::thread;

    use super::*;

    trait Named: Send + Sync {
        fn name(&self) -> &'static str;
    }

    struct A;
    impl Named for A {
        fn name(&self) -> &'static str {
            "a"
        }
    }

    struct B;
    impl Named for B {
        fn name(&self) -> &'static str {
            "b"
        }
    }

    #[test]
    fn a_registered_provider_is_returned_until_it_is_unregistered() {
        let reg: ProviderRegistry<u32, dyn Named> = ProviderRegistry::new();
        assert!(!reg.contains(1));
        assert!(reg.get(1).is_none());
        reg.register(1, Arc::new(A)).unwrap();
        assert!(reg.contains(1));
        assert_eq!(reg.get(1).unwrap().name(), "a");
        assert!(!reg.contains(2), "keys are independent");
        assert_eq!(reg.unregister(1).unwrap().name(), "a");
        assert!(!reg.contains(1));
        assert!(reg.unregister(1).is_none());
    }

    #[test]
    fn a_duplicate_registration_is_refused_and_keeps_the_first_provider() {
        let reg: ProviderRegistry<u32, dyn Named> = ProviderRegistry::default();
        reg.register(5, Arc::new(A)).unwrap();
        assert_eq!(
            reg.register(5, Arc::new(B)),
            Err(RegistryError::AlreadyRegistered)
        );
        assert_eq!(reg.get(5).unwrap().name(), "a");
        // Replacing is unregister, then register.
        reg.unregister(5).unwrap();
        reg.register(5, Arc::new(B)).unwrap();
        assert_eq!(reg.get(5).unwrap().name(), "b");
    }

    #[test]
    fn racing_registrations_of_one_key_admit_exactly_one() {
        let reg: Arc<ProviderRegistry<u32, dyn Named>> = Arc::new(ProviderRegistry::new());
        let threads = 8;
        let barrier = Arc::new(Barrier::new(threads));
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let reg = Arc::clone(&reg);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    barrier.wait();
                    reg.register(9, Arc::new(A)).is_ok()
                })
            })
            .collect();
        let wins = handles
            .into_iter()
            .map(|h| h.join().expect("registering thread panicked"))
            .filter(|won| *won)
            .count();
        assert_eq!(wins, 1);
    }

    #[test]
    fn a_poisoned_lock_recovers_the_map() {
        let reg: Arc<ProviderRegistry<u32, dyn Named>> = Arc::new(ProviderRegistry::new());
        reg.register(3, Arc::new(A)).unwrap();
        let poisoner = Arc::clone(&reg);
        let joined = thread::spawn(move || {
            let _guard = poisoner.map.write().unwrap();
            panic!("poison the registry lock");
        })
        .join();
        assert!(joined.is_err(), "the poisoning thread must have panicked");
        assert!(reg.map.is_poisoned());
        assert_eq!(reg.get(3).unwrap().name(), "a");
        assert_eq!(
            reg.register(3, Arc::new(B)),
            Err(RegistryError::AlreadyRegistered)
        );
        reg.register(4, Arc::new(B)).unwrap();
        assert!(reg.contains(4));
        assert!(reg.unregister(3).is_some());
    }
}
