//! Composable neural network modules, stateful device-resident optimizers,
//! and generic training helpers for `ojas`.
//!
//! Every module implements [`Module`] once and executes identically on
//! [`ojas_autograd::Tape`] (training) and [`Eval`] (inference). All parameter
//! buffers, running statistics, and optimizer moments are charged to an
//! explicit [`ojas_core::Budget`].
//!
//! # Training a `Sequential` MLP and Running `Eval`
//!
//! ```
//! use ojas_core::{AdamWConfig, Budget, Tensor};
//! use ojas_cpu::CpuBackend;
//! use ojas_nn::{
//!     AdamW, Eval, Gelu, Linear, LrSchedule, ParamStore, Sequential, Trainer, TrainerConfig,
//! };
//!
//! let budget = Budget::new(16 * 1024 * 1024);
//! let backend = CpuBackend::new(budget.clone());
//! let mut store = ParamStore::new();
//!
//! let model = Sequential::<CpuBackend>::new()
//!     .push(Linear::new("fc1", 4, 8, true, 1, &budget, &mut store)?)
//!     .push(Gelu)
//!     .push(Linear::new("fc2", 8, 2, true, 2, &budget, &mut store)?);
//!
//! let x = Tensor::randn_seeded(&[4, 4], 10, 0, &budget)?;
//! let y = Tensor::randn_seeded(&[4, 2], 11, 0, &budget)?;
//!
//! let opt = AdamW::new(
//!     &backend,
//!     store.trainable(),
//!     AdamWConfig::nanolab(1e-2, 0.0),
//!     &budget,
//! )?;
//! let cfg = TrainerConfig {
//!     grad_accum_steps: 1,
//!     max_grad_norm: Some(5.0),
//!     lr_schedule: LrSchedule::Constant(1e-2),
//! };
//! let mut trainer = Trainer::new(backend, opt, cfg)?;
//!
//! let report = trainer.step(&[(&x, &y)], |tape, (bx, by)| {
//!     let x_var = tape.frozen_leaf((*bx).clone())?;
//!     let y_var = tape.frozen_leaf((*by).clone())?;
//!     let pred = model.forward_tape(tape, x_var)?;
//!     tape.mse_loss(pred, y_var)
//! })?;
//! assert!(report.loss.is_finite());
//!
//! let mut eval = Eval::new(trainer.backend().clone());
//! let preds = model.forward_eval(&mut eval, x)?;
//! assert_eq!(preds.shape(), &[4, 2]);
//! # Ok::<(), ojas_core::OjasError>(())
//! ```
//!
//! # Executing a Single [`Module`] on [`ojas_autograd::Tape`] and [`Eval`]
//!
//! ```
//! use ojas_autograd::Tape;
//! use ojas_core::{Budget, Numerics, Tensor};
//! use ojas_cpu::CpuBackend;
//! use ojas_nn::{Eval, Linear, Module, ParamStore};
//!
//! let budget = Budget::new(4 * 1024 * 1024);
//! let backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
//! let mut store = ParamStore::new();
//! let linear = Linear::new("proj", 3, 2, true, 42, &budget, &mut store)?;
//!
//! let x = Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], &budget)?;
//!
//! // Inference via Eval
//! let mut eval = Eval::new(backend.clone());
//! let y_eval = linear.forward(&mut eval, x.clone())?;
//!
//! // Training via Tape
//! let mut tape = Tape::new(backend);
//! let x_var = tape.frozen_leaf(x)?;
//! let y_var = linear.forward(&mut tape, x_var)?;
//! assert_eq!(tape.value(y_var)?.to_f32_vec()?, y_eval.to_f32_vec()?);
//! # Ok::<(), ojas_core::OjasError>(())
//! ```

#![forbid(unsafe_code)]

pub mod exec;
pub mod layers;
pub mod module;
pub mod optim;
pub mod param;
pub mod train;

pub use exec::{Eval, Executor};
pub use layers::{
    BatchNorm2d, Conv2d, Dropout, Embedding, Flatten, Gelu, GroupNorm, LayerNorm, Linear, Relu,
    RmsNorm, Sequential, Sigmoid, Silu, Tanh,
};
pub use module::{AnyModule, Module};
pub use optim::{extract_grads_and_clear, AdamW, Muon, Optimizer, Sgd, SgdConfig, GRAD_ABS_LIMIT};
pub use param::{ParamStore, Parameter};
pub use train::{LrSchedule, StepReport, Trainer, TrainerConfig};
