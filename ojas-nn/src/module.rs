//! Composable [`Module`] trait usable with both [`ojas_autograd::Tape`] and
//! [`crate::Eval`].

use ojas_autograd::{Tape, Var};
use ojas_core::{Backend, OjasError, Tensor};

use crate::exec::{Eval, Executor};

/// A composable neural network module.
///
/// Implement this once to execute on both [`Tape`] (training) and [`Eval`]
/// (inference).
///
/// # Example
///
/// ```
/// use ojas_autograd::Tape;
/// use ojas_core::{Budget, OjasError, Tensor};
/// use ojas_cpu::CpuBackend;
/// use ojas_nn::{Eval, Executor, Linear, Module, ParamStore};
///
/// struct TwoLayerMlp {
///     fc1: Linear,
///     fc2: Linear,
/// }
///
/// impl Module for TwoLayerMlp {
///     fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
///         let h = self.fc1.forward(exec, input)?;
///         let h = exec.silu(&h)?;
///         self.fc2.forward(exec, h)
///     }
/// }
///
/// let budget = Budget::new(8 * 1024 * 1024);
/// let mut store = ParamStore::new();
/// let mlp = TwoLayerMlp {
///     fc1: Linear::new("fc1", 4, 6, true, 1, &budget, &mut store)?,
///     fc2: Linear::new("fc2", 6, 2, true, 2, &budget, &mut store)?,
/// };
///
/// let x = Tensor::randn_seeded(&[2, 4], 7, 0, &budget)?;
/// let mut eval = Eval::new(CpuBackend::new(budget.clone()));
/// let y_eval = mlp.forward(&mut eval, x.clone())?;
///
/// let mut tape = Tape::new(CpuBackend::new(budget));
/// let x_var = tape.frozen_leaf(x)?;
/// let y_var = mlp.forward(&mut tape, x_var)?;
/// assert_eq!(y_eval.shape(), tape.value(y_var)?.shape());
/// # Ok::<(), OjasError>(())
/// ```
pub trait Module {
    /// Executes or returns forward.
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
    /// Executes or returns forward tape.
    fn forward_tape(&self, tape: &mut Tape<B>, input: Var) -> Result<Var, OjasError>;
    /// Executes or returns forward eval.
    fn forward_eval(&self, eval: &mut Eval<B>, input: Tensor) -> Result<Tensor, OjasError>;
    /// Run this module in evaluation mode against a borrowed-backend [`Eval<&B>`].
    fn forward_eval_ref(&self, eval: &mut Eval<&B>, input: Tensor) -> Result<Tensor, OjasError>;
    /// Set this module's training mode (`true` for training, `false` for evaluation).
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
