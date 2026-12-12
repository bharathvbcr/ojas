//! Composable loss functions built on the primitive operator IR via [`Executor`].
//!
//! Every loss executes identically on [`ojas_autograd::Tape`] (training) and
//! [`crate::Eval`] (inference) and returns a scalar `[1]` tensor.

use ojas_core::{BinaryOp, CompareOp, OjasError, ReduceOp, UnaryOp};

use crate::exec::Executor;

fn mean_all<E: Executor>(exec: &mut E, x: &E::Value) -> Result<E::Value, OjasError> {
    let shape = exec.shape_of(x)?;
    let axes: Vec<usize> = (0..shape.len()).collect();
    let m = exec.reduce_op(x, &axes, ReduceOp::Mean, false)?;
    exec.reshape(&m, &[1])
}

/// Mean squared error: `mean((pred - target)^2)`, composed on primitive IR.
pub fn mse_loss<E: Executor>(
    exec: &mut E,
    pred: &E::Value,
    target: &E::Value,
) -> Result<E::Value, OjasError> {
    let diff = exec.binary_op(pred, target, BinaryOp::Sub)?;
    let sq = exec.unary_op(&diff, UnaryOp::Square)?;
    mean_all(exec, &sq)
}

/// Binary cross entropy on probabilities `pred` in `(0, 1)` against `target`
/// in `[0, 1]`, clamping probabilities into `[eps, 1 - eps]` for numerical
/// safety:
/// `-mean(target * log(p) + (1 - target) * log(1 - p))`.
pub fn bce_loss<E: Executor>(
    exec: &mut E,
    pred: &E::Value,
    target: &E::Value,
    eps: f32,
) -> Result<E::Value, OjasError> {
    let dt = exec.dtype_of(pred)?;
    let lo = exec.fill(&[1], dt, eps)?;
    let hi = exec.fill(&[1], dt, 1.0 - eps)?;
    let one = exec.fill(&[1], dt, 1.0)?;

    let p_lo = exec.binary_op(pred, &lo, BinaryOp::Max)?;
    let p = exec.binary_op(&p_lo, &hi, BinaryOp::Min)?;
    let one_minus_p = exec.binary_op(&one, &p, BinaryOp::Sub)?;
    let one_minus_t = exec.binary_op(&one, target, BinaryOp::Sub)?;

    let log_p = exec.unary_op(&p, UnaryOp::Log)?;
    let log_1mp = exec.unary_op(&one_minus_p, UnaryOp::Log)?;
    let term1 = exec.binary_op(target, &log_p, BinaryOp::Mul)?;
    let term2 = exec.binary_op(&one_minus_t, &log_1mp, BinaryOp::Mul)?;
    let sum = exec.binary_op(&term1, &term2, BinaryOp::Add)?;
    let neg = exec.unary_op(&sum, UnaryOp::Neg)?;
    mean_all(exec, &neg)
}

/// Numerically stable binary cross entropy with logits:
/// `mean(max(logits, 0) - logits * target + log(1 + exp(-|logits|)))`.
pub fn bce_with_logits_loss<E: Executor>(
    exec: &mut E,
    logits: &E::Value,
    target: &E::Value,
) -> Result<E::Value, OjasError> {
    let dt = exec.dtype_of(logits)?;
    let zero = exec.fill(&[1], dt, 0.0)?;
    let one = exec.fill(&[1], dt, 1.0)?;

    let max_zero = exec.binary_op(logits, &zero, BinaryOp::Max)?;
    let xy = exec.binary_op(logits, target, BinaryOp::Mul)?;
    let abs_x = exec.unary_op(logits, UnaryOp::Abs)?;
    let neg_abs = exec.unary_op(&abs_x, UnaryOp::Neg)?;
    let exp_neg = exec.unary_op(&neg_abs, UnaryOp::Exp)?;
    let one_plus = exec.binary_op(&one, &exp_neg, BinaryOp::Add)?;
    let log1p = exec.unary_op(&one_plus, UnaryOp::Log)?;

    let diff = exec.binary_op(&max_zero, &xy, BinaryOp::Sub)?;
    let elem = exec.binary_op(&diff, &log1p, BinaryOp::Add)?;
    mean_all(exec, &elem)
}

/// Kullback-Leibler divergence loss between log-probabilities `log_input` and
/// target probabilities `target`:
/// `mean(where(target > 0, target * (log(target) - log_input), 0))`.
pub fn kl_div_loss<E: Executor>(
    exec: &mut E,
    log_input: &E::Value,
    target: &E::Value,
) -> Result<E::Value, OjasError> {
    let dt = exec.dtype_of(log_input)?;
    let zero = exec.fill(&[1], dt, 0.0)?;
    let eps = exec.fill(&[1], dt, 1e-12)?;

    let pos_mask_b = exec.compare_op(target, &zero, CompareOp::Gt)?;
    let pos_mask = exec.cast(&pos_mask_b, dt)?;
    let safe_t = exec.binary_op(target, &eps, BinaryOp::Max)?;
    let log_t = exec.unary_op(&safe_t, UnaryOp::Log)?;
    let diff = exec.binary_op(&log_t, log_input, BinaryOp::Sub)?;
    let prod = exec.binary_op(target, &diff, BinaryOp::Mul)?;
    let masked = exec.binary_op(&prod, &pos_mask, BinaryOp::Mul)?;
    mean_all(exec, &masked)
}

/// Kullback-Leibler divergence loss when targets are also log-probabilities:
/// `mean(exp(log_target) * (log_target - log_input))`.
pub fn kl_div_loss_log_target<E: Executor>(
    exec: &mut E,
    log_input: &E::Value,
    log_target: &E::Value,
) -> Result<E::Value, OjasError> {
    let target_prob = exec.unary_op(log_target, UnaryOp::Exp)?;
    let diff = exec.binary_op(log_target, log_input, BinaryOp::Sub)?;
    let elem = exec.binary_op(&target_prob, &diff, BinaryOp::Mul)?;
    mean_all(exec, &elem)
}
