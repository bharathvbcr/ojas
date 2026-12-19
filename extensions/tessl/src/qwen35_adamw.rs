//! One AdamW step on device-resident f32 tensors, in place: the launcher of
//! `kernels/qwen35_adamw.metal`'s plain f32 kernel (`qwen35_adamw_f32`).
//!
//! This is the only part of tessl's old Qwen3.5 AdamW that remains. The
//! optimizer object (its state per parameter-table entry), its
//! stored-precision update rules and moment storage, the fused step and the
//! checkpoint reads of the moments retired with the Qwen3.5
//! training step (ABI 14): ojas owns Metal training through the Tape and
//! `Backend::adamw_step`, and tessl keeps the kernels and this launcher
//! (no ojas crate imports it: `ojas-metal` compiles the shared
//! `kernels/qwen35_adamw_math.h` into its own kernel, and `ojas-cuda`'s host
//! scalars mirror this file's overflow checks but not its eps rule: ojas-cuda
//! builds with `--ftz=false`, so it accepts a subnormal eps on purpose, which
//! this Metal launcher refuses).
//!
//! The update is `torch.optim.AdamW`'s single-tensor path with `amsgrad` and
//! `maximize` off: the step count increments first, the bias corrections and
//! step size are formed in f64 (`lr / (1 - beta1^t)`, `(1 - beta2^t)^0.5`) and
//! passed as f32, and the kernel (`kernels/qwen35_adamw_math.h`) applies
//! decoupled weight decay, then the moments (the first through torch's
//! `lerp`), then `p += -step_size * m / (sqrt(v) / sqrt(bc2) + eps)`.

use std::sync::Arc;

use crate::dispatch::{dispatch_2d, set_gpu_buf_offset, set_u32};
use crate::qwen35_params::Window;
use crate::runtime::GpuRuntime;
use crate::tensor::{DType, Tensor};

/// AdamW's hyperparameters other than weight decay, as torch names them,
/// and the step's gradient scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamWHyper {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    /// Added to the denominator. Must be finite and, as an f32, a normal number
    /// (at least `f32::MIN_POSITIVE`, about 1.2e-38): the device flushes f32
    /// subnormals to 0, which would leave a 0 denominator wherever the second
    /// moment is 0. `adamw_step` refuses a smaller eps. This departs from
    /// torch, which accepts a subnormal eps on CPU.
    pub eps: f64,
    /// Every gradient is multiplied by this (as f32) before the update:
    /// `torch.nn.utils.clip_grad_norm_`'s clip coefficient (see
    /// [`crate::capi::tessl_clip_coef`]), or 1. The gradients themselves are
    /// left as they are.
    pub grad_scale: f64,
}

impl Default for AdamWHyper {
    /// torch's defaults, with transformers' fine-tuning learning rate, and
    /// no clipping.
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            grad_scale: 1.0,
        }
    }
}

fn check_hyper(what: &str, hyper: &AdamWHyper) -> Result<(), String> {
    let AdamWHyper {
        lr,
        beta1,
        beta2,
        eps,
        grad_scale,
    } = *hyper;
    if !(lr.is_finite() && lr >= 0.0) {
        return Err(format!("{what}: lr {lr} must be finite and >= 0"));
    }
    // torch would carry a non-finite norm's coefficient into every
    // parameter; refused here instead, before anything moves.
    if !(grad_scale.is_finite() && grad_scale >= 0.0) {
        return Err(format!("{what}: grad_scale {grad_scale} must be finite and >= 0"));
    }
    for (name, b) in [("beta1", beta1), ("beta2", beta2)] {
        if !(0.0..1.0).contains(&b) {
            return Err(format!("{what}: {name} {b} must lie in [0, 1)"));
        }
    }
    if !(eps.is_finite() && eps > 0.0) {
        return Err(format!("{what}: eps {eps} must be finite and > 0"));
    }
    Ok(())
}

/// Exact binary exponentiation in f64 for AdamW bias correction (`beta^step`).
pub fn pow_u64(base: f64, mut exp: u64) -> f64 {
    let mut result = 1.0f64;
    let mut b = base;
    while exp > 0 {
        if exp & 1 == 1 {
            result *= b;
        }
        exp >>= 1;
        if exp > 0 {
            b *= b;
        }
    }
    result
}

/// Host-side scalars, in the order `kernels/qwen35_adamw_math.h` reads them.
///
/// `step` is torch's count after it has incremented (1-based).
pub fn adamw_scalars(hyper: &AdamWHyper, step: u64, weight_decay: f64) -> Result<[f32; 8], String> {
    check_hyper("adamw_step", hyper)?;
    if !(weight_decay.is_finite() && weight_decay >= 0.0) {
        return Err(format!(
            "adamw_step: weight_decay {weight_decay} must be finite and >= 0"
        ));
    }
    if step == 0 {
        return Err("adamw_step: step must be >= 1".into());
    }
    let bc1 = 1.0 - pow_u64(hyper.beta1, step);
    let bc2 = 1.0 - pow_u64(hyper.beta2, step);
    if !(bc1.is_finite() && bc2.is_finite() && bc1 > 0.0 && bc2 > 0.0) {
        return Err("adamw_step: bias correction is not a positive finite value".into());
    }
    let decay = 1.0 - hyper.lr * weight_decay;
    let one_minus_b1 = 1.0 - hyper.beta1;
    let one_minus_b2 = 1.0 - hyper.beta2;
    let step_size = hyper.lr / bc1;
    let bc2_sqrt = bc2.sqrt();
    let w = [
        decay as f32,
        one_minus_b1 as f32,
        hyper.beta2 as f32,
        one_minus_b2 as f32,
        step_size as f32,
        bc2_sqrt as f32,
        hyper.eps as f32,
    ];
    if w.iter().any(|v| !v.is_finite()) {
        return Err("adamw_step: scalar overflows f32".into());
    }
    // The kernels are built with fast math and this device flushes f32 subnormals to 0, so an eps
    // that is not a normal f32 acts as 0: the denominator is 0 wherever v is 0 (0 / 0 is NaN, any
    // other numerator gives +-inf). `bc2_sqrt` needs no such check: 1 - beta2 >= 2^-53 for beta2 < 1
    // and a bias correction that rounds to 0 is already refused, so sqrt(bc2) >= ~9.5e-9 is normal.
    if !w[6].is_normal() {
        return Err(format!(
            "adamw_step: eps {:e} is not a normal f32 (the word sent to the device is {:e}); the device flushes subnormals to 0, which would make the denominator 0",
            hyper.eps, w[6]
        ));
    }
    let grad_scale = hyper.grad_scale as f32;
    if !grad_scale.is_finite() {
        return Err(format!("adamw_step: grad_scale {} overflows f32", hyper.grad_scale));
    }
    Ok([w[0], w[1], w[2], w[3], w[4], w[5], w[6], grad_scale])
}

fn le_bytes<const N: usize, T: Copy>(xs: [T; N], f: impl Fn(T) -> [u8; 4]) -> Vec<u8> {
    xs.iter().flat_map(|&x| f(x)).collect()
}

fn on_runtime(rt: &GpuRuntime, t: &Tensor) -> bool {
    std::ptr::eq(Arc::as_ptr(t.runtime()), rt)
}

/// One AdamW step on device-resident f32 tensors, in place.
///
/// `param`, `grad`, `m` and `v` must share `rt`, the same shape and
/// [`DType::F32`]. Storage may be a view: [`Tensor::byte_offset`] is the
/// start of the window, and the elements are contiguous in that shape. `m`
/// and `v` are torch's `exp_avg` and `exp_avg_sq`; they start at zero on the
/// first step. `step` is the 1-based count torch stores after incrementing.
/// Step 0 is refused: it is what `u64::MAX + 1` wraps to, and it zeroes the
/// bias correction. The caller increments with `checked_add` and refuses
/// `u64::MAX` before calling.
///
/// Also refused, before anything is encoded: a hyperparameter whose f32 word
/// overflows, and an `eps` that is not a normal f32 (zero or subnormal, below
/// `f32::MIN_POSITIVE`), because the device flushes subnormals to 0 and a zero
/// denominator turns a zero second moment into NaN or infinity.
///
/// The update is encoded and not waited on. Call [`GpuRuntime::synchronize`]
/// before reading the tensors on the host. A later kernel on `rt` is ordered
/// after this one by the runtime's encoder barrier.
///
/// # Passing a gradient that already lives on the device
///
/// `grad` is not copied. A buffer tessl allocated (`cross_entropy`'s `dW`,
/// `rt.alloc_tensor_f32`, or [`Tensor::try_view`] into one of those) is passed
/// as `&grad`. A foreign `MTLBuffer` on the same device is wrapped once with
/// [`Tensor::from_mtl_buffer`] and then passed the same way. `param`, `m` and
/// `v` are written through the pointers they already hold.
#[allow(clippy::too_many_arguments)]
pub fn adamw_step(
    rt: &GpuRuntime,
    param: &mut Tensor,
    grad: &Tensor,
    m: &mut Tensor,
    v: &mut Tensor,
    hyper: &AdamWHyper,
    step: u64,
    weight_decay: f32,
) -> Result<(), String> {
    const WHAT: &str = "adamw_step";
    check_hyper(WHAT, hyper)?;
    if step == 0 {
        return Err(format!(
            "{WHAT}: step 0 is refused; a count of u64::MAX cannot advance, and 0 zeroes the bias correction"
        ));
    }
    if !(weight_decay.is_finite() && weight_decay >= 0.0) {
        return Err(format!("{WHAT}: weight decay {weight_decay} must be finite and >= 0"));
    }
    let tensors = [
        ("param", param as &Tensor),
        ("grad", grad),
        ("m", m as &Tensor),
        ("v", v as &Tensor),
    ];
    for (name, t) in tensors {
        t.validate().map_err(|e| format!("{WHAT}: {name}: {e}"))?;
        if t.dtype != DType::F32 {
            return Err(format!("{WHAT}: {name} is {:?}, not f32", t.dtype));
        }
        if !on_runtime(rt, t) {
            return Err(format!("{WHAT}: {name} belongs to a different runtime"));
        }
    }
    if param.shape() != grad.shape() || param.shape() != m.shape() || param.shape() != v.shape() {
        return Err(format!(
            "{WHAT}: shapes differ: param {:?}, grad {:?}, m {:?}, v {:?}",
            param.shape(),
            grad.shape(),
            m.shape(),
            v.shape()
        ));
    }
    let names = ["param", "grad", "m", "v"];
    let views = [param as &Tensor, grad, m as &Tensor, v as &Tensor];
    for i in 0..4 {
        for j in (i + 1)..4 {
            if views[i].overlaps(views[j]) {
                return Err(format!("{WHAT}: {} overlaps {}", names[i], names[j]));
            }
        }
    }
    // Formed before the empty-tensor return, so an overflowing hyperparameter is refused whether or
    // not a parameter would move.
    let bytes = le_bytes(adamw_scalars(hyper, step, f64::from(weight_decay))?, f32::to_le_bytes);
    let n = param.try_numel()?;
    if n == 0 {
        return Ok(());
    }
    let w: Vec<Window<'_>> = views
        .iter()
        .map(|t| Window::dense(&t.buffer, t.byte_offset(), DType::F32, n))
        .collect();
    for (x, name) in w.iter().zip(names) {
        x.check(format_args!("{WHAT}: {name}"))?;
    }
    let p = rt.pipeline("qwen35_adamw_f32")?;
    dispatch_2d(rt, &p, n, 1, |bnd| {
        for (i, x) in w.iter().enumerate() {
            set_gpu_buf_offset(bnd, x.buf, x.byte_off, i);
        }
        bnd.bind_bytes(&bytes, 4);
        set_u32(bnd, 1, 5);
        set_u32(bnd, n as u32, 6);
        set_u32(bnd, n as u32, 7);
        set_u32(bnd, 0, 8);
    })
}
