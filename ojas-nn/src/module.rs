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
    /// Executes or returns forward.
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError>;
}

/// Object-safe bridge for [`Module`] so heterogeneous [`crate::Sequential`]
/// containers can hold both built-in and custom user modules while executing
/// on either [`Tape`] or [`Eval`].
pub trait AnyModule<B: Backend> {
    /// Executes or returns forward tape.
    fn forward_tape(&self, tape: &mut Tape<B>, input: Var) -> Result<Var, OjasError>;
    /// Executes or returns forward eval.
    fn forward_eval(&self, eval: &mut Eval<B>, input: Tensor) -> Result<Tensor, OjasError>;
}

impl<B: Backend, M: Module> AnyModule<B> for M {
    fn forward_tape(&self, tape: &mut Tape<B>, input: Var) -> Result<Var, OjasError> {
        self.forward(tape, input)
    }

    fn forward_eval(&self, eval: &mut Eval<B>, input: Tensor) -> Result<Tensor, OjasError> {
        self.forward(eval, input)
    }
}
