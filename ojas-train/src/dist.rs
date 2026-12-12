//! Optional distributed training helpers integrated with `ojas-dist`
//! (enabled via `--features dist`).

use ojas_core::{Backend, Budget, GradScaler, OjasError, Tensor};
pub use ojas_dist::{
    CollectiveBackend, DdpConfig, DistributedDataParallel, ReduceOp, TcpCollective, Zero1Optimizer,
    Zero1Rule,
};

use crate::lappi::schedule::{LrSchedule, ScheduleError};

/// Outcome of a single distributed training step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistStepOutcome {
    /// Learning rate used for this step.
    pub lr: f64,
    /// `true` if the optimizer stepped; `false` if skipped due to non-finite
    /// gradients under `GradScaler`.
    pub stepped: bool,
    /// Active loss scale after the step (or `1.0` when no `GradScaler` is used).
    pub grad_scale: f64,
}

/// Run one scheduled ZeRO-1 optimizer step, optionally unscaling gradients
/// through a [`GradScaler`] (skipping the step and backing off the scale if
/// any rank observes non-finite gradients).
#[allow(clippy::too_many_arguments)]
pub fn zero1_scheduled_step<C: CollectiveBackend, B: Backend>(
    optimizer: &mut Zero1Optimizer<C>,
    backend: &B,
    params: &mut [Tensor],
    grads: &mut [Tensor],
    schedule: &LrSchedule,
    step_index: u64,
    scaler: Option<&mut GradScaler>,
    budget: &Budget,
) -> Result<DistStepOutcome, OjasError> {
    let lr = schedule
        .lr_at(step_index)
        .map_err(|e: ScheduleError| OjasError::OutOfRange {
            op: "zero1_scheduled_step",
            detail: e.to_string(),
        })?;

    if let Some(scaler) = scaler {
        let all_finite = scaler.unscale_grads(backend, grads)?;
        if !all_finite {
            scaler.update();
            return Ok(DistStepOutcome {
                lr,
                stepped: false,
                grad_scale: scaler.scale(),
            });
        }
        let stepped = match optimizer.step(backend, params, grads, Some(lr), budget) {
            Ok(()) => true,
            Err(OjasError::NonFinite { .. }) => false,
            Err(e) => return Err(e),
        };
        if !stepped {
            // Force backoff on distributed non-finite.
            let nan_t = Tensor::from_f32(&[f32::NAN], &[1], budget)?;
            let _ = scaler.unscale_grads(backend, &mut [nan_t]);
        }
        scaler.update();
        Ok(DistStepOutcome {
            lr,
            stepped,
            grad_scale: scaler.scale(),
        })
    } else {
        optimizer.step(backend, params, grads, Some(lr), budget)?;
        Ok(DistStepOutcome {
            lr,
            stepped: true,
            grad_scale: 1.0,
        })
    }
}
