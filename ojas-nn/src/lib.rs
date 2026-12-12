//! Composable neural network modules, stateful device-resident optimizers,
//! and generic training helpers for `ojas`.
//!
//! Every module implements [`Module`] once and executes identically on
//! [`ojas_autograd::Tape`] (training) and [`Eval`] (inference). All parameter
//! buffers, running statistics, and optimizer moments are charged to an
//! explicit [`ojas_core::Budget`].

#![forbid(unsafe_code)]

pub mod conv3d;
pub mod exec;
pub mod layers;
pub mod losses;
pub mod module;
pub mod optim;
pub mod param;
pub mod recurrent;
pub mod train;

pub use conv3d::{Conv3d, Conv3dParams};
pub use exec::{Eval, Executor};
pub use layers::{
    BatchNorm2d, Conv2d, Dropout, Embedding, Flatten, Gelu, GroupNorm, LayerNorm, Linear, Relu,
    RmsNorm, Sequential, Sigmoid, Silu, Tanh,
};
pub use losses::{bce_loss, bce_with_logits_loss, kl_div_loss, kl_div_loss_log_target, mse_loss};
pub use module::{AnyModule, Module};
pub use optim::{extract_grads_and_clear, AdamW, Muon, Optimizer, Sgd, SgdConfig, GRAD_ABS_LIMIT};
pub use param::{ParamStore, Parameter};
pub use recurrent::{Gru, Lstm, Rnn};
pub use train::{LrSchedule, StepReport, Trainer, TrainerConfig};
