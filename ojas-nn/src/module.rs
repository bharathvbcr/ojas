//! Composable [`Module`] trait usable with both [`ojas_autograd::Tape`] and
//! [`crate::Eval`].

use ojas_autograd::{Tape, Var};
use ojas_core::{Backend, OjasError, Tensor};

use crate::exec::{Eval, Executor};

/// A composable neural network module.
///
/// Implement this once to execute on both [`Tape`] (training) and [`Eval`]
/// (inference).
pub trait Module {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError>;

    /// Set this module's training mode (`true` = training, `false` = eval).
    ///
    /// Defaults to a no-op so stateless layers and custom user modules do not
    /// need to implement it.
    fn set_training(&self, _training: bool) {}

    /// Switch this module into training mode.
    fn train(&self) {
        self.set_training(true);
    }

    /// Switch this module into evaluation mode.
    fn eval(&self) {
        self.set_training(false);
    }
}

/// Object-safe bridge for [`Module`] so heterogeneous [`crate::Sequential`]
/// containers can hold both built-in and custom user modules while executing
/// on either [`Tape`] or [`Eval`].
pub trait AnyModule<B: Backend> {
    fn forward_tape(&self, tape: &mut Tape<B>, input: Var) -> Result<Var, OjasError>;
    fn forward_eval(&self, eval: &mut Eval<B>, input: Tensor) -> Result<Tensor, OjasError>;
    fn forward_eval_ref(&self, eval: &mut Eval<&B>, input: Tensor) -> Result<Tensor, OjasError>;
    fn set_training(&self, training: bool);
}

impl<B: Backend, M: Module> AnyModule<B> for M {
    fn forward_tape(&self, tape: &mut Tape<B>, input: Var) -> Result<Var, OjasError> {
        self.forward(tape, input)
    }

    fn forward_eval(&self, eval: &mut Eval<B>, input: Tensor) -> Result<Tensor, OjasError> {
        self.forward(eval, input)
    }

    fn forward_eval_ref(&self, eval: &mut Eval<&B>, input: Tensor) -> Result<Tensor, OjasError> {
        self.forward(eval, input)
    }

    fn set_training(&self, training: bool) {
        Module::set_training(self, training);
    }
}
