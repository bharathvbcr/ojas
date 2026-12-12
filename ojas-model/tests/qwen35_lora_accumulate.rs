//! Every LoRA part of the Qwen3.5 tower adds its up-projection into the base output through
//! one `BackendFloat::linear_accumulate` call that is handed the base output itself (uniquely
//! owned, so a backend may add in place), and no LoRA part leaves a product or an add on the
//! tape: a forward's only adds are the two residual adds of each layer.

mod qwen35_common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ojas_core::{
    forward_backend_methods, BackendCore, BackendFloat, BackendInt, BackendModule, BackendOptim,
    OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_model::ActivationCheckpoint;
use qwen35_common::lora::*;
use qwen35_common::*;

macro_rules! all_but_the_counted {
    (linear_accumulate, { $($item:tt)* }) => {};
    (residual_add_forward, { $($item:tt)* }) => {};
    ($name:ident, { $($item:tt)* }) => {
        $($item)*
    };
}

/// A CPU backend that counts residual adds and records, per accumulate, whether its `acc`
/// was uniquely owned.
#[derive(Clone)]
struct Probe {
    inner: CpuBackend,
    adds: Arc<AtomicUsize>,
    sole: Arc<Mutex<Vec<bool>>>,
}

impl BackendCore for Probe {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_the_counted, core }
    );
}

impl BackendFloat for Probe {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_the_counted, float }
    );

    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        self.adds.fetch_add(1, Ordering::Relaxed);
        self.inner.residual_add_forward(x, y)
    }

    fn linear_accumulate(
        &self,
        acc: &mut Tensor,
        input: &Tensor,
        weight: &Tensor,
    ) -> Result<(), OjasError> {
        self.sole.lock().unwrap().push(!acc.shares_allocation());
        self.inner.linear_accumulate(acc, input, weight)
    }
}

impl BackendInt for Probe {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_the_counted, int }
    );
}

impl BackendModule for Probe {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_the_counted, module }
    );
}

impl BackendOptim for Probe {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_the_counted, optim }
    );
}

/// The accumulates' ownership flags and the residual adds of one LoRA step.
fn counted(activations: ActivationCheckpoint) -> (Vec<bool>, usize) {
    let probe = Probe {
        inner: cpu(),
        adds: Arc::new(AtomicUsize::new(0)),
        sole: Arc::new(Mutex::new(Vec::new())),
    };
    let (d, host, sites) = (data(), host_params(), fixture_sites(&lora_file(), true));
    let o = Opts {
        activations,
        ..Opts::new()
    };
    lora_step(probe.clone(), &host, &sites, &d, &o);
    let sole = probe.sole.lock().unwrap().clone();
    (sole, probe.adds.load(Ordering::Relaxed))
}

/// The B parts the fixture's targets carry: one per target, three for `in_proj_qkv` (q, k, v)
/// and two for `q_proj` (query rows and output gate).
fn parts() -> usize {
    targets().iter().map(|t| t.out_parts.len()).sum()
}

#[test]
fn every_lora_part_accumulates_into_its_own_base_output() {
    let layers = spec().layers.len();
    let (sole, adds_off) = counted(ActivationCheckpoint::Off);
    assert_eq!(sole.len(), parts(), "one accumulate per LoRA part");
    assert!(
        sole.iter().all(|s| *s),
        "a base output was shared: {sole:?}"
    );

    // Per-block checkpointing records every block twice (forward and replay).
    let (sole, adds_blocks) = counted(ActivationCheckpoint::Blocks);
    assert_eq!(sole.len(), 2 * parts());
    assert!(
        sole.iter().all(|s| *s),
        "a replayed base output was shared: {sole:?}"
    );

    // `residual_add_forward` also sums gradients in the backward walk, which runs once in both
    // modes; the blocks run their forward twice. So the difference is one forward's adds: the two
    // residual adds of each layer and nothing for the LoRA parts. A per-part add (the unfused
    // graph's) would make it `2 * layers + parts()`.
    assert_eq!(
        adds_blocks - adds_off,
        2 * layers,
        "one forward's adds are the residual adds alone (off {adds_off}, blocks {adds_blocks})"
    );
}
