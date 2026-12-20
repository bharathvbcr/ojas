//! `ClusterDevice::Metal` reaches its device only through a registered
//! `ojas_cluster::provider::ClusterEngineProvider`.
//!
//! The registry is process-global, so every test here holds `SERIAL` and
//! registers through `Registered`, which unregisters on drop (also when the
//! test panics). These tests live in their own binary: the `open_metal_engine`
//! helpers in the other test binaries expect the unregistered refusal.

use std::sync::{Arc, Mutex, MutexGuard};

use ojas_cluster::cpu::MatrixView;
use ojas_cluster::provider::{
    cluster_engine_provider, register_cluster_engine_provider, unregister_cluster_engine_provider,
    ClusterEngineBackend, ClusterEngineProvider, ClusterProviderKind, ClusterSessionBackend,
};
use ojas_cluster::{
    emeans_assign, emeans_fit, resolve_recipe, ClusterDevice, CpuMath, EmeansConfig, EmeansEngine,
    EmeansFit, EmeansSession, MetalPrecision, ResolvedRecipe,
};
use ojas_core::{Budget, OjasError, Tensor};

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

const PRECISIONS: [MetalPrecision; 3] = [
    MetalPrecision::Bf16,
    MetalPrecision::Bf16AssignF32Stats,
    MetalPrecision::F32,
];

/// Registers a provider for `kind` and unregisters it on drop.
struct Registered(ClusterProviderKind);

impl Registered {
    fn new(kind: ClusterProviderKind, provider: Arc<dyn ClusterEngineProvider>) -> Self {
        register_cluster_engine_provider(kind, provider).expect("slot must start empty");
        Self(kind)
    }
}

impl Drop for Registered {
    fn drop(&mut self) {
        let _ = unregister_cluster_engine_provider(self.0);
    }
}

type Log = Arc<Mutex<Vec<String>>>;

fn record(log: &Log, entry: impl Into<String>) {
    log.lock()
        .unwrap_or_else(|p| p.into_inner())
        .push(entry.into());
}

fn entries(log: &Log) -> Vec<String> {
    log.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

/// A provider that records every call that reaches it and answers with fixed,
/// recognisable values, so a test can tell its answers from the CPU's.
struct MockProvider {
    log: Log,
}

#[derive(Debug)]
struct MockEngine {
    log: Log,
}

#[derive(Debug)]
struct MockSession {
    log: Log,
    k: usize,
    d: usize,
}

const MOCK_TRIMMED: usize = 4242;
const MOCK_OBJECTIVE: f64 = 7.5;
const MOCK_CENTROID: f32 = 0.625;

impl ClusterEngineProvider for MockProvider {
    fn open(
        &self,
        device: &ClusterDevice,
        _budget: &Budget,
    ) -> Result<Box<dyn ClusterEngineBackend>, OjasError> {
        record(&self.log, format!("open {device:?}"));
        Ok(Box::new(MockEngine {
            log: Arc::clone(&self.log),
        }))
    }
}

impl ClusterEngineBackend for MockEngine {
    fn trim_pool(&self) -> usize {
        record(&self.log, "trim_pool");
        MOCK_TRIMMED
    }

    fn fit(
        &self,
        x: &Tensor,
        init_centroids: Option<&Tensor>,
        cfg: &EmeansConfig,
        budget: &Budget,
    ) -> Result<EmeansFit, OjasError> {
        record(&self.log, format!("fit init={}", init_centroids.is_some()));
        let n = x.shape()[0];
        let d = x.shape()[1];
        let recipe = resolve_recipe(n, d, cfg)?;
        Ok(EmeansFit {
            centroids: Tensor::from_f32(&vec![MOCK_CENTROID; cfg.k * d], &[cfg.k, d], budget)?,
            labels: vec![0; n],
            cluster_counts: vec![0; cfg.k],
            usage: vec![0.0; cfg.k],
            epoch_stats: Vec::new(),
            recipe,
        })
    }

    fn assign(
        &self,
        x: &Tensor,
        _centroids: &Tensor,
        spherical: bool,
        chunk_size: usize,
        _budget: &Budget,
    ) -> Result<(Vec<u32>, f64), OjasError> {
        record(
            &self.log,
            format!("assign spherical={spherical} chunk={chunk_size}"),
        );
        Ok((vec![1; x.shape()[0]], MOCK_OBJECTIVE))
    }

    fn begin_session(
        &self,
        recipe: &ResolvedRecipe,
        init_centroids_f32: &[f32],
    ) -> Result<Box<dyn ClusterSessionBackend>, OjasError> {
        record(
            &self.log,
            format!(
                "begin k={} d={} init={}",
                recipe.k,
                recipe.d,
                init_centroids_f32.len()
            ),
        );
        Ok(Box::new(MockSession {
            log: Arc::clone(&self.log),
            k: recipe.k,
            d: recipe.d,
        }))
    }
}

impl ClusterSessionBackend for MockSession {
    fn accumulate(
        &mut self,
        _chunk: &Tensor,
        chunk_view: MatrixView<'_>,
        capture_labels: bool,
        _budget: &Budget,
    ) -> Result<Option<Vec<u32>>, OjasError> {
        record(&self.log, format!("accumulate rows={}", chunk_view.rows()));
        Ok(capture_labels.then(|| vec![1; chunk_view.rows()]))
    }

    fn update(&mut self, _alpha: f32, step: u64, _check_revive: bool) -> Result<usize, OjasError> {
        record(&self.log, format!("update step={step}"));
        Ok(0)
    }

    fn end_epoch(&mut self, next_final_epoch: Option<bool>) -> Result<(f64, Vec<u64>), OjasError> {
        record(
            &self.log,
            format!("end_epoch next_final={next_final_epoch:?}"),
        );
        Ok((MOCK_OBJECTIVE, vec![3; self.k]))
    }

    fn current_centroids(
        &self,
        k: usize,
        d: usize,
        spherical: bool,
    ) -> Result<Vec<f32>, OjasError> {
        record(
            &self.log,
            format!("current_centroids spherical={spherical}"),
        );
        Ok(vec![MOCK_CENTROID; k * d])
    }

    fn finalize(self: Box<Self>) -> Result<(Vec<f32>, Vec<f32>), OjasError> {
        record(&self.log, "finalize");
        Ok((vec![MOCK_CENTROID; self.k * self.d], vec![0.5; self.k]))
    }
}

/// A provider whose device never opens.
struct NoDeviceProvider;

impl ClusterEngineProvider for NoDeviceProvider {
    fn open(
        &self,
        _device: &ClusterDevice,
        _budget: &Budget,
    ) -> Result<Box<dyn ClusterEngineBackend>, OjasError> {
        Err(OjasError::Unsupported {
            op: "emeans",
            detail: "mock: no Metal device".to_string(),
        })
    }
}

fn data(n: usize, d: usize, budget: &Budget) -> Tensor {
    let v: Vec<f32> = (0..n * d)
        .map(|i| ((i * 37) % 101) as f32 / 101.0)
        .collect();
    Tensor::from_f32(&v, &[n, d], budget).unwrap()
}

fn assert_unregistered_refusal(res: Result<impl std::fmt::Debug, OjasError>, ctx: &str) {
    match res {
        Err(OjasError::Unsupported {
            op: "emeans",
            detail,
        }) => {
            assert!(
                detail.contains("no registered provider")
                    && detail.contains("ojas-cluster-metal")
                    && detail.contains("register()"),
                "{ctx}: refusal detail does not name the missing provider: {detail}"
            );
        }
        other => panic!("{ctx}: expected Unsupported {{ op: \"emeans\" }}, got {other:?}"),
    }
}

#[test]
fn with_nothing_registered_metal_refuses_on_every_platform() {
    let _g = serial();
    assert!(cluster_engine_provider(ClusterProviderKind::Metal).is_none());
    let budget = Budget::new(16 << 20);
    let x = data(32, 4, &budget);
    let c = data(2, 4, &budget);
    for precision in PRECISIONS {
        let device = ClusterDevice::Metal { precision };
        assert_unregistered_refusal(EmeansEngine::new(device, &budget), "EmeansEngine::new");
        assert_unregistered_refusal(
            emeans_fit(&x, &EmeansConfig::new(2), device, &budget),
            "emeans_fit",
        );
        assert_unregistered_refusal(
            emeans_assign(&x, &c, false, device, &budget),
            "emeans_assign",
        );
    }
    // The refusal is not a CPU fallback: the CPU device is unaffected.
    let cpu = ClusterDevice::Cpu {
        threads: Some(1),
        math: CpuMath::Exact,
    };
    assert!(EmeansEngine::new(cpu, &budget).is_ok());
}

#[test]
fn a_registered_provider_is_reached_by_every_engine_and_session_method() {
    let _g = serial();
    let log: Log = Arc::new(Mutex::new(Vec::new()));
    let _reg = Registered::new(
        ClusterProviderKind::Metal,
        Arc::new(MockProvider {
            log: Arc::clone(&log),
        }),
    );
    let budget = Budget::new(64 << 20);
    let device = ClusterDevice::Metal {
        precision: MetalPrecision::F32,
    };
    let engine = EmeansEngine::new(device, &budget).expect("the mock provider opens");
    assert_eq!(engine.device(), device);
    assert_eq!(
        entries(&log),
        vec![format!("open {device:?}")],
        "open receives the requested device"
    );

    assert_eq!(engine.trim_pool(), MOCK_TRIMMED);

    let (n, d, k) = (64, 4, 2);
    let x = data(n, d, &budget);
    let init = data(k, d, &budget);
    let cfg = EmeansConfig::new(k);
    let fit = engine.fit(&x, &cfg).unwrap();
    assert_eq!(
        fit.centroids.to_f32_vec().unwrap(),
        vec![MOCK_CENTROID; k * d]
    );
    let fit = engine.fit_with_init(&x, &init, &cfg).unwrap();
    assert_eq!(
        fit.centroids.to_f32_vec().unwrap(),
        vec![MOCK_CENTROID; k * d]
    );
    let (labels, obj) = engine.assign(&x, &init, true, 16).unwrap();
    assert_eq!(labels, vec![1; n]);
    assert_eq!(obj, MOCK_OBJECTIVE);

    // Drive a whole session through the mock.
    let mut session = EmeansSession::begin(&engine, n, &init, &cfg).unwrap();
    let epochs = session.recipe().epoch_rows.len();
    let mut updates = 0usize;
    let mut accumulated = 0usize;
    let mut final_labels = 0usize;
    for _ in 0..epochs {
        while session.remaining_in_epoch() > 0 {
            let take = session.remaining_in_batch().min(n);
            let chunk = data(take, d, &budget);
            let (step, labels) = session.accumulate(&chunk).unwrap();
            accumulated += 1;
            assert_eq!(step.rows_accepted, take);
            if let Some(l) = labels {
                assert_eq!(l, vec![1; take]);
                final_labels += take;
            }
            if step.batch_ready {
                session.update().unwrap();
                updates += 1;
            }
        }
        let stat = session.end_epoch().unwrap();
        assert_eq!(stat.mean_objective, MOCK_OBJECTIVE / stat.rows_seen as f64);
    }
    let snapshot = session.current_centroids().unwrap();
    assert_eq!(snapshot.to_f32_vec().unwrap(), vec![MOCK_CENTROID; k * d]);
    let fit = session.finalize().unwrap();
    assert_eq!(
        fit.centroids.to_f32_vec().unwrap(),
        vec![MOCK_CENTROID; k * d]
    );
    assert_eq!(fit.usage, vec![0.5; k]);
    assert_eq!(
        fit.cluster_counts,
        vec![3; k],
        "final-epoch counts come from the mock"
    );
    assert_eq!(fit.labels.len(), final_labels);

    let log = entries(&log);
    let count = |prefix: &str| log.iter().filter(|e| e.starts_with(prefix)).count();
    assert_eq!(count("open "), 1);
    assert_eq!(count("trim_pool"), 1);
    assert_eq!(count("fit init=false"), 1);
    assert_eq!(count("fit init=true"), 1);
    assert_eq!(count("assign spherical=true chunk=16"), 1);
    assert_eq!(count(&format!("begin k={k} d={d} init={}", k * d)), 1);
    assert_eq!(count("accumulate rows="), accumulated);
    assert_eq!(count("update step="), updates);
    assert!(updates >= 1, "the session ran at least one update");
    assert_eq!(count("end_epoch next_final="), epochs);
    assert_eq!(count("current_centroids spherical=false"), 1);
    assert_eq!(count("finalize"), 1);
    assert_eq!(log.last().map(String::as_str), Some("finalize"));
}

#[test]
fn a_provider_whose_device_does_not_open_returns_its_error() {
    let _g = serial();
    let _reg = Registered::new(ClusterProviderKind::Metal, Arc::new(NoDeviceProvider));
    let budget = Budget::new(16 << 20);
    match EmeansEngine::new(
        ClusterDevice::Metal {
            precision: MetalPrecision::Bf16,
        },
        &budget,
    ) {
        Err(OjasError::Unsupported {
            op: "emeans",
            detail,
        }) => {
            assert_eq!(detail, "mock: no Metal device");
        }
        other => panic!("expected the provider's refusal, got {other:?}"),
    }
}

#[test]
fn a_duplicate_registration_errors_and_keeps_the_first_provider() {
    let _g = serial();
    let log: Log = Arc::new(Mutex::new(Vec::new()));
    let first: Arc<dyn ClusterEngineProvider> = Arc::new(MockProvider {
        log: Arc::clone(&log),
    });
    let reg = Registered::new(ClusterProviderKind::Metal, Arc::clone(&first));
    match register_cluster_engine_provider(ClusterProviderKind::Metal, Arc::new(NoDeviceProvider)) {
        Err(OjasError::OutOfRange {
            op: "emeans",
            detail,
        }) => {
            assert!(detail.contains("already registered"), "{detail}");
        }
        other => panic!("expected the duplicate to be refused, got {other:?}"),
    }
    let held = cluster_engine_provider(ClusterProviderKind::Metal).expect("still registered");
    assert!(
        Arc::ptr_eq(&held, &first),
        "the first provider stays registered"
    );
    drop(reg);
    assert!(
        cluster_engine_provider(ClusterProviderKind::Metal).is_none(),
        "dropping the guard unregisters"
    );
    assert!(unregister_cluster_engine_provider(ClusterProviderKind::Metal).is_none());
}

#[test]
fn the_provider_kind_of_each_device() {
    assert_eq!(
        ClusterProviderKind::for_device(&ClusterDevice::Metal {
            precision: MetalPrecision::Bf16
        }),
        Some(ClusterProviderKind::Metal)
    );
    assert_eq!(
        ClusterProviderKind::for_device(&ClusterDevice::default()),
        None
    );
}
