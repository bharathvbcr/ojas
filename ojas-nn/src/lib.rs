//! Composable neural network modules, stateful device-resident optimizers,
//! and generic training helpers for `ojas`.
//!
//! Every module implements [`Module`] once and executes identically on
//! [`ojas_autograd::Tape`] (training) and [`Eval`] (inference). All parameter
//! buffers, running statistics, and optimizer moments are charged to an
//! explicit [`ojas_core::Budget`].
//!
//! # Quickstart
//!
//! Build a two-layer MLP with [`Sequential`], register parameters in a
//! [`ParamStore`], run one [`Trainer`] step with [`AdamW`], and evaluate with
//! [`Eval`]:
//!
//! ```
//! use ojas_core::{AdamWConfig, Budget, Tensor};
//! use ojas_cpu::CpuBackend;
//! use ojas_nn::{
//!     AdamW, Eval, Linear, LrSchedule, ParamStore, Relu, Sequential, Trainer, TrainerConfig,
//! };
//!
//! let budget = Budget::new(16 * 1024 * 1024);
//! let backend = CpuBackend::new(budget.clone());
//! let mut store = ParamStore::new();
//!
//! let model = Sequential::<CpuBackend>::new()
//!     .push(Linear::new("fc1", 4, 8, true, 1, &budget, &mut store)?)
//!     .push(Relu)
//!     .push(Linear::new("fc2", 8, 2, true, 2, &budget, &mut store)?);
//!
//! let x = Tensor::randn_seeded(&[4, 4], 42, 0, &budget)?;
//! let y = Tensor::randn_seeded(&[4, 2], 43, 0, &budget)?;
//!
//! let opt = AdamW::new(
//!     &backend,
//!     store.trainable(),
//!     AdamWConfig::nanolab(1e-2, 0.0),
//!     &budget,
//! )?;
//! let cfg = TrainerConfig {
//!     grad_accum_steps: 1,
//!     max_grad_norm: Some(1.0),
//!     lr_schedule: LrSchedule::Constant(1e-2),
//! };
//! let mut trainer = Trainer::new(backend, opt, cfg)?;
//! let report = trainer.step(&[(&x, &y)], |tape, (bx, by)| {
//!     let x_var = tape.frozen_leaf((*bx).clone())?;
//!     let y_var = tape.frozen_leaf((*by).clone())?;
//!     let pred = model.forward_tape(tape, x_var)?;
//!     tape.mse_loss(pred, y_var)
//! })?;
//! assert!(report.loss.is_finite());
//!
//! let mut eval = Eval::new(trainer.backend().clone());
//! let out = model.forward_eval(&mut eval, x)?;
//! assert_eq!(out.shape(), &[4, 2]);
//! # Ok::<(), ojas_core::OjasError>(())
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod decision;
pub mod dense_step_provider;
pub mod exec;
pub mod hf;
pub mod layers;
pub mod module;
pub mod optim;
pub mod param;
pub mod train;
pub mod transformer;

pub use decision::{
    binary_focal_loss_with_logits, binary_margin_loss, BinaryDecisionHead, FocalLossConfig,
    MarginLossConfig,
};
pub use dense_step_provider::{DenseLmStepProvider, RebindHook, RowFit, DEFAULT_CE_CHUNK};
pub use exec::{Eval, Executor};
pub use layers::{
    BatchNorm2d, Conv2d, Dropout, Embedding, EvalSequential, Flatten, Gelu, GroupNorm, LayerNorm,
    Linear, LoraAdapter, Relu, RmsNorm, Sequential, Sigmoid, Silu, Tanh,
};
pub use module::{AnyModule, Module};
pub use optim::{
    extract_grads, extract_grads_and_clear, Adagrad, Adam, AdamW, GradScaler, GradScalerConfig,
    MultiOptimizer, Muon, Optimizer, ParamGroup, RMSprop, Sgd, SgdConfig, GRAD_ABS_LIMIT,
};
pub use param::{LoadReport, ParamStore, Parameter};
pub use train::{
    LrSchedule, StepReport, Trainer, TrainerConfig, MODEL_FILE, OPTIM_FILE, STATE_FILE,
    STATE_FORMAT,
};
pub use transformer::{
    ActivationCheckpoint, DenseArchitecture, DenseCausalLm, DenseCausalLmConfig, DenseLoraConfig,
    DenseLoraTargets, GroupedQueryAttention, RotaryEmbedding, SwiGluMlp, TransformerBlock,
};
