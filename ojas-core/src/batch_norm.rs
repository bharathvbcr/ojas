//! The contract of BatchNorm2d (torch's `nn.BatchNorm2d`) over the channel axis
//! of `[N, C, H, W]`: the output type of the forward, the dimensions both
//! passes share and the pure validators a backend calls first.
//!
//! The backend ops are functional, with no hidden mutation: the running
//! statistics go in as operands and the updated ones come back in
//! [`BatchNormOut::running`]; the caller owns them. Like [`crate::shapes`],
//! every `*_dims` function is pure: it reads tensor metadata and scalars,
//! never values, placement or a [`crate::Budget`], and a malformed call is
//! refused with the same variant, op name and detail on every backend.

use crate::shapes::{f32_operands, f32_product, rank4, refuse, same, too_large};
use crate::{OjasError, Tensor};

const BATCH_NORM_FORWARD: &str = "batch_norm_forward";
const BATCH_NORM_BACKWARD: &str = "batch_norm_backward";

/// The updated running statistics of a training-mode
/// [`crate::BackendModule::batch_norm_forward`], each `[C]`.
#[derive(Clone, Debug)]
pub struct RunningStats {
    /// `(1 - momentum) * running_mean + momentum * batch_mean`.
    pub mean: Tensor,
    /// `(1 - momentum) * running_var + momentum * batch_var_unbiased`, the
    /// batch variance scaled by `n / (n - 1)` for `n = N * H * W`.
    pub var: Tensor,
}

/// The results of [`crate::BackendModule::batch_norm_forward`].
///
/// `saved_mean` and `saved_invstd` (each `[C]`) are the statistics the
/// output was normalised with, and are what
/// [`crate::BackendModule::batch_norm_backward`] takes: the batch's mean and
/// `1 / sqrt(var_biased + eps)` in training mode, `running_mean` and
/// `1 / sqrt(running_var + eps)` in eval mode. Returning them in both modes
/// lets the backward need neither `eps` nor the running statistics.
///
/// `running` is `Some` exactly when the forward was in training mode, as
/// [`crate::ConvGrad::bias`] is `Some` exactly when the forward had a bias:
/// an eval forward updates nothing and returns no copies.
#[derive(Clone, Debug)]
pub struct BatchNormOut {
    /// `y = (x - saved_mean) * saved_invstd * weight + bias`, shaped like the input.
    pub output: Tensor,
    pub saved_mean: Tensor,
    pub saved_invstd: Tensor,
    pub running: Option<RunningStats>,
}

/// Validated dimensions of BatchNorm2d.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchNormDims {
    pub batch: usize,
    pub channels: usize,
    /// `height * width`.
    pub spatial: usize,
}

impl BatchNormDims {
    /// Values per channel, `N * H * W`: the count a channel's statistics
    /// are taken over.
    pub fn count(&self) -> usize {
        self.batch * self.spatial
    }
}

/// The rules the forward and backward share, after the per-operand dtype and
/// empty-tensor checks: `input` is rank 4 and every named vector is `[C]`.
fn layout(
    op: &'static str,
    input: &Tensor,
    vectors: &[(&str, &Tensor)],
) -> Result<BatchNormDims, OjasError> {
    let [batch, channels, height, width] = rank4(op, "input [N, C, H, W]", input)?;
    for (name, t) in vectors {
        if t.shape() != [channels] {
            return Err(refuse(
                op,
                format!("{name} shape {:?} is not [{channels}]", t.shape()),
            ));
        }
    }
    f32_product(op, input.shape())?;
    Ok(BatchNormDims {
        batch,
        channels,
        spatial: height * width,
    })
}

/// Training takes the statistics of the batch, which needs a second value:
/// one value per channel has a variance of 0 and an unbiased one of 0/0.
/// torch refuses it too.
fn training_count(
    op: &'static str,
    dims: BatchNormDims,
    training: bool,
) -> Result<BatchNormDims, OjasError> {
    if training && dims.count() < 2 {
        return Err(refuse(
            op,
            format!(
                "training needs more than one value per channel, got {} (N * H * W)",
                dims.count()
            ),
        ));
    }
    Ok(dims)
}

/// [`crate::BackendModule::batch_norm_forward`]: `input` `[N, C, H, W]`,
/// `weight`, `bias`, `running_mean` and `running_var` `[C]`, all `F32`.
/// Refused in this order, after the per-operand rules (dtype, no empty
/// extent): a rank other than 4, a vector that is not `[C]`, `eps` (non-finite
/// is [`OjasError::NonFinite`], one not above 0 is [`OjasError::OutOfRange`]),
/// `momentum` (non-finite is [`OjasError::NonFinite`], outside `[0, 1]` is
/// [`OjasError::OutOfRange`], checked in both modes), then, in training mode,
/// `N * H * W == 1` ([`OjasError::Shape`]).
#[allow(clippy::too_many_arguments)]
pub fn batch_norm_forward_dims(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    running_mean: &Tensor,
    running_var: &Tensor,
    training: bool,
    momentum: f32,
    eps: f32,
) -> Result<BatchNormDims, OjasError> {
    const OP: &str = BATCH_NORM_FORWARD;
    f32_operands(OP, &[input, weight, bias, running_mean, running_var])?;
    let dims = layout(
        OP,
        input,
        &[
            ("weight", weight),
            ("bias", bias),
            ("running_mean", running_mean),
            ("running_var", running_var),
        ],
    )?;
    if !eps.is_finite() {
        return Err(OjasError::NonFinite {
            op: OP,
            detail: Some(format!("eps is {eps}")),
        });
    }
    if eps <= 0.0 {
        return Err(too_large(OP, format!("eps {eps} is not above 0")));
    }
    if !momentum.is_finite() {
        return Err(OjasError::NonFinite {
            op: OP,
            detail: Some(format!("momentum is {momentum}")),
        });
    }
    if !(0.0..=1.0).contains(&momentum) {
        return Err(too_large(
            OP,
            format!("momentum {momentum} is not in [0, 1]"),
        ));
    }
    training_count(OP, dims, training)
}

/// [`crate::BackendModule::batch_norm_backward`]: `grad_output` shaped like
/// `input` (checked after the operands' own rules and before the rest), then
/// `weight`, `saved_mean` and `saved_invstd` `[C]`, and in training mode
/// `N * H * W` of at least 2, as the forward.
pub fn batch_norm_backward_dims(
    input: &Tensor,
    weight: &Tensor,
    saved_mean: &Tensor,
    saved_invstd: &Tensor,
    grad_output: &Tensor,
    training: bool,
) -> Result<BatchNormDims, OjasError> {
    const OP: &str = BATCH_NORM_BACKWARD;
    f32_operands(OP, &[input, weight, saved_mean, saved_invstd, grad_output])?;
    same(OP, input.shape(), grad_output.shape())?;
    let dims = layout(
        OP,
        input,
        &[
            ("weight", weight),
            ("saved_mean", saved_mean),
            ("saved_invstd", saved_invstd),
        ],
    )?;
    training_count(OP, dims, training)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Budget, DType};

    fn f(shape: &[usize]) -> Tensor {
        Tensor::zeros(shape, DType::F32, &Budget::new(1 << 24)).unwrap()
    }

    fn forward(
        shape: &[usize],
        c: &[usize],
        training: bool,
        momentum: f32,
        eps: f32,
    ) -> Result<BatchNormDims, OjasError> {
        batch_norm_forward_dims(
            &f(shape),
            &f(c),
            &f(c),
            &f(c),
            &f(c),
            training,
            momentum,
            eps,
        )
    }

    #[test]
    fn forward_dims_split_the_channel_axis_and_count_the_values_per_channel() {
        let d = forward(&[4, 3, 5, 6], &[3], true, 0.1, 1e-5).unwrap();
        assert_eq!((d.batch, d.channels, d.spatial, d.count()), (4, 3, 30, 120));
        // The backward's dims are the forward's.
        let b = batch_norm_backward_dims(
            &f(&[4, 3, 5, 6]),
            &f(&[3]),
            &f(&[3]),
            &f(&[3]),
            &f(&[4, 3, 5, 6]),
            true,
        )
        .unwrap();
        assert_eq!(b, d);
    }

    #[test]
    fn forward_dims_refuse_each_malformed_call_under_the_forwards_name() {
        let shape_err = |r: Result<BatchNormDims, OjasError>, needle: &str| match r {
            Err(OjasError::Shape { op, detail }) => {
                assert_eq!(op, "batch_norm_forward");
                assert!(detail.contains(needle), "{detail}");
            }
            other => panic!("expected Shape ({needle}), got {other:?}"),
        };
        shape_err(forward(&[3, 4], &[4], true, 0.1, 1e-5), "rank 2");
        shape_err(forward(&[2, 4, 2, 2], &[3], true, 0.1, 1e-5), "not [4]");
        shape_err(
            forward(&[2, 0, 2, 2], &[0], true, 0.1, 1e-5),
            "empty tensor",
        );
        shape_err(
            forward(&[1, 4, 1, 1], &[4], true, 0.1, 1e-5),
            "more than one value",
        );
        // One value per channel is fine for eval: the statistics are given.
        forward(&[1, 4, 1, 1], &[4], false, 0.1, 1e-5).unwrap();
        for eps in [0.0, -1e-5] {
            assert!(matches!(
                forward(&[2, 4, 2, 2], &[4], true, 0.1, eps),
                Err(OjasError::OutOfRange {
                    op: "batch_norm_forward",
                    ..
                })
            ));
        }
        for bad in [f32::NAN, f32::INFINITY] {
            assert!(matches!(
                forward(&[2, 4, 2, 2], &[4], true, 0.1, bad),
                Err(OjasError::NonFinite {
                    op: "batch_norm_forward",
                    ..
                })
            ));
            assert!(matches!(
                forward(&[2, 4, 2, 2], &[4], true, bad, 1e-5),
                Err(OjasError::NonFinite {
                    op: "batch_norm_forward",
                    ..
                })
            ));
        }
        for momentum in [-0.01, 1.01] {
            assert!(matches!(
                forward(&[2, 4, 2, 2], &[4], false, momentum, 1e-5),
                Err(OjasError::OutOfRange {
                    op: "batch_norm_forward",
                    ..
                })
            ));
        }
        // The bounds of [0, 1] are accepted.
        forward(&[2, 4, 2, 2], &[4], true, 0.0, 1e-5).unwrap();
        forward(&[2, 4, 2, 2], &[4], true, 1.0, 1e-5).unwrap();
    }

    #[test]
    fn backward_dims_refuse_under_the_backwards_name() {
        let x = f(&[2, 3, 2, 2]);
        let r = batch_norm_backward_dims(&x, &f(&[3]), &f(&[3]), &f(&[3]), &f(&[2, 3, 2, 3]), true);
        assert!(matches!(
            r,
            Err(OjasError::Shape {
                op: "batch_norm_backward",
                ..
            })
        ));
        let r = batch_norm_backward_dims(&x, &f(&[3]), &f(&[2]), &f(&[3]), &x, true);
        assert!(matches!(
            r,
            Err(OjasError::Shape {
                op: "batch_norm_backward",
                ..
            })
        ));
        let one = f(&[1, 3, 1, 1]);
        let r = batch_norm_backward_dims(&one, &f(&[3]), &f(&[3]), &f(&[3]), &one, true);
        assert!(matches!(
            r,
            Err(OjasError::Shape {
                op: "batch_norm_backward",
                ..
            })
        ));
        batch_norm_backward_dims(&one, &f(&[3]), &f(&[3]), &f(&[3]), &one, false).unwrap();
    }
}
