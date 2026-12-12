//! 3D convolution ([`Conv3d`]) composed on the primitive operator IR via
//! [`Executor`].
//!
//! Accepts `[N, C_in, D, H, W]` and produces `[N, C_out, D_out, H_out, W_out]`,
//! supporting stride, padding, dilation, groups, and optional bias.

use ojas_core::{BinaryOp, Budget, DType, OjasError, Tensor};

use crate::exec::Executor;
use crate::module::Module;
use crate::param::{ParamStore, Parameter};

/// Hyperparameters for [`Conv3d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv3dParams {
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub dilation: [usize; 3],
    pub groups: usize,
}

impl Conv3dParams {
    pub const fn new() -> Self {
        Self {
            stride: [1, 1, 1],
            padding: [0, 0, 0],
            dilation: [1, 1, 1],
            groups: 1,
        }
    }
}

impl Default for Conv3dParams {
    fn default() -> Self {
        Self::new()
    }
}

/// 3D convolution layer composed over `slice`, `concat`, `reshape`, `permute`,
/// `matmul`, and broadcast `binary_op(Add)`.
pub struct Conv3d {
    pub weight: Parameter,
    pub bias: Option<Parameter>,
    pub params: Conv3dParams,
}

impl Conv3d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        store: &mut ParamStore,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 3],
        params: Conv3dParams,
        with_bias: bool,
        seed: u64,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        if params.groups == 0
            || !in_channels.is_multiple_of(params.groups)
            || !out_channels.is_multiple_of(params.groups)
        {
            return Err(OjasError::Shape {
                op: "Conv3d::new",
                detail: format!(
                    "in_channels ({in_channels}) and out_channels ({out_channels}) must be divisible by groups ({})",
                    params.groups
                ),
            });
        }
        let c_per_g = in_channels / params.groups;
        let fan_in = c_per_g * kernel_size[0] * kernel_size[1] * kernel_size[2];
        let scale = 1.0 / (fan_in as f32).sqrt();
        let mut wt = Tensor::randn_seeded(
            &[
                out_channels,
                c_per_g,
                kernel_size[0],
                kernel_size[1],
                kernel_size[2],
            ],
            seed,
            0,
            budget,
        )?;
        for v in wt.f32_slice_mut()? {
            *v = (f64::from(*v) * f64::from(scale)) as f32;
        }
        let weight = store.register(format!("{prefix}.weight"), wt)?;
        let bias = if with_bias {
            let bt = Tensor::zeros(&[out_channels], DType::F32, budget)?;
            Some(store.register(format!("{prefix}.bias"), bt)?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            params,
        })
    }

    fn pad_axis<E: Executor>(
        exec: &mut E,
        x: E::Value,
        axis: usize,
        pad: usize,
    ) -> Result<E::Value, OjasError> {
        if pad == 0 {
            return Ok(x);
        }
        let mut pad_shape = exec.shape_of(&x)?;
        pad_shape[axis] = pad;
        let dt = exec.dtype_of(&x)?;
        let z = exec.fill(&pad_shape, dt, 0.0)?;
        exec.concat(&[&z, &x, &z], axis)
    }
}

impl Module for Conv3d {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        const OP: &str = "Conv3d::forward";
        let in_shape = exec.shape_of(&input)?;
        if in_shape.len() != 5 {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("expected 5D input [N, C, D, H, W], got {in_shape:?}"),
            });
        }
        let w = exec.param(&self.weight)?;
        let w_shape = exec.shape_of(&w)?;
        if w_shape.len() != 5 {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("expected 5D weight [C_out, C_in/g, kD, kH, kW], got {w_shape:?}"),
            });
        }
        let [n, c_in, d_in, h_in, w_in] = [
            in_shape[0],
            in_shape[1],
            in_shape[2],
            in_shape[3],
            in_shape[4],
        ];
        let [c_out, c_per_g, kd, kh, kw] =
            [w_shape[0], w_shape[1], w_shape[2], w_shape[3], w_shape[4]];
        let groups = self.params.groups;
        if groups == 0 || c_in != c_per_g * groups || !c_out.is_multiple_of(groups) {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "channel/group mismatch: c_in={c_in}, c_out={c_out}, c_per_g={c_per_g}, groups={groups}"
                ),
            });
        }
        let [sd, sh, sw] = self.params.stride;
        let [pd, ph, pw] = self.params.padding;
        let [dd, dh, dw] = self.params.dilation;
        if sd == 0 || sh == 0 || sw == 0 || dd == 0 || dh == 0 || dw == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "stride and dilation must be positive".to_string(),
            });
        }

        let eff_kd = dd * (kd - 1) + 1;
        let eff_kh = dh * (kh - 1) + 1;
        let eff_kw = dw * (kw - 1) + 1;
        let d_pad = d_in + 2 * pd;
        let h_pad = h_in + 2 * ph;
        let w_pad = w_in + 2 * pw;
        if d_pad < eff_kd || h_pad < eff_kh || w_pad < eff_kw {
            return Err(OjasError::Shape {
                op: OP,
                detail: "kernel larger than padded input".to_string(),
            });
        }
        let d_out = (d_pad - eff_kd) / sd + 1;
        let h_out = (h_pad - eff_kh) / sh + 1;
        let w_out = (w_pad - eff_kw) / sw + 1;

        let x = Self::pad_axis(exec, input, 2, pd)?;
        let x = Self::pad_axis(exec, x, 3, ph)?;
        let x = Self::pad_axis(exec, x, 4, pw)?;

        let out_c_per_g = c_out / groups;
        let k_vol = c_per_g * kd * kh * kw;
        let spatial_out = d_out * h_out * w_out;

        let mut group_outs = Vec::with_capacity(groups);
        for g in 0..groups {
            let x_g = if groups == 1 {
                x.clone()
            } else {
                exec.slice(&x, 1, g * c_per_g, c_per_g)?
            };
            let w_g = if groups == 1 {
                w.clone()
            } else {
                exec.slice(&w, 0, g * out_c_per_g, out_c_per_g)?
            };
            let w_mat = exec.reshape(&w_g, &[out_c_per_g, k_vol])?;

            // Build im2col patches of shape [N, k_vol, d_out * h_out * w_out].
            let mut patches = Vec::with_capacity(spatial_out);
            for od in 0..d_out {
                let mut d_slices = Vec::with_capacity(kd);
                for ikd in 0..kd {
                    d_slices.push(exec.slice(&x_g, 2, od * sd + ikd * dd, 1)?);
                }
                let d_refs: Vec<&E::Value> = d_slices.iter().collect();
                let x_d = if kd == 1 {
                    d_slices.remove(0)
                } else {
                    exec.concat(&d_refs, 2)?
                };
                for oh in 0..h_out {
                    let mut h_slices = Vec::with_capacity(kh);
                    for ikh in 0..kh {
                        h_slices.push(exec.slice(&x_d, 3, oh * sh + ikh * dh, 1)?);
                    }
                    let h_refs: Vec<&E::Value> = h_slices.iter().collect();
                    let x_dh = if kh == 1 {
                        h_slices.remove(0)
                    } else {
                        exec.concat(&h_refs, 3)?
                    };
                    for ow in 0..w_out {
                        let mut w_slices = Vec::with_capacity(kw);
                        for ikw in 0..kw {
                            w_slices.push(exec.slice(&x_dh, 4, ow * sw + ikw * dw, 1)?);
                        }
                        let w_refs: Vec<&E::Value> = w_slices.iter().collect();
                        let patch = if kw == 1 {
                            w_slices.remove(0)
                        } else {
                            exec.concat(&w_refs, 4)?
                        };
                        patches.push(exec.reshape(&patch, &[n, k_vol, 1])?);
                    }
                }
            }
            let p_refs: Vec<&E::Value> = patches.iter().collect();
            let cols = if patches.len() == 1 {
                patches.remove(0)
            } else {
                exec.concat(&p_refs, 2)?
            };
            // [1, out_c_per_g, k_vol] @ [N, k_vol, spatial_out] -> [N, out_c_per_g, spatial_out]
            let w_b = exec.reshape(&w_mat, &[1, out_c_per_g, k_vol])?;
            let y_g = exec.matmul(&w_b, &cols)?;
            let y_g = exec.reshape(&y_g, &[n, out_c_per_g, d_out, h_out, w_out])?;
            group_outs.push(y_g);
        }

        let g_refs: Vec<&E::Value> = group_outs.iter().collect();
        let mut out = if groups == 1 {
            group_outs.remove(0)
        } else {
            exec.concat(&g_refs, 1)?
        };
        if let Some(ref b_param) = self.bias {
            let b = exec.param(b_param)?;
            let b_view = exec.reshape(&b, &[1, c_out, 1, 1, 1])?;
            out = exec.binary_op(&out, &b_view, BinaryOp::Add)?;
        }
        Ok(out)
    }
}
