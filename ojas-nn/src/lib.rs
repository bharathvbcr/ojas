//! Composable neural network modules, stateful device-resident optimizers,
//! and generic training helpers for `ojas`.
//!
//! Every module implements [`Module`] once and executes identically on
//! [`ojas_autograd::Tape`] (training) and [`Eval`] (inference). All parameter
//! buffers, running statistics, and optimizer moments are charged to an
//! explicit [`ojas_core::Budget`].
//!
//! # Example
//!
//! ```
//! use ojas_autograd::Tape;
//! use ojas_core::{Budget, Tensor};
//! use ojas_cpu::CpuBackend;
//! use ojas_nn::{Eval, Linear, Module, ParamStore, Sequential, Silu};
//!
//! let budget = Budget::new(16 * 1024 * 1024);
//! let backend = CpuBackend::new(budget.clone());
//! let mut store = ParamStore::new();
//!
//! let mlp = Sequential::<CpuBackend>::new()
//!     .push(Linear::new("fc1", 4, 8, true, 1, &budget, &mut store).unwrap())
//!     .push(Silu)
//!     .push(Linear::new("fc2", 8, 2, false, 2, &budget, &mut store).unwrap());
//!
//! let x = Tensor::from_f32(&[1.0, -0.5, 0.25, 0.75], &[1, 4], &budget).unwrap();
//!
//! let mut eval = Eval::new(backend.clone());
//! let y_eval = mlp.forward_eval(&mut eval, x.clone()).unwrap();
//!
//! let mut tape = Tape::new(backend);
//! let x_var = tape.leaf(x).unwrap();
//! let y_var = mlp.forward_tape(&mut tape, x_var).unwrap();
//! assert_eq!(
//!     tape.value(y_var).unwrap().to_f32_vec().unwrap(),
//!     y_eval.to_f32_vec().unwrap(),
//! );
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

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
