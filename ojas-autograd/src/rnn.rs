//! Recurrent cell helpers (`RnnCell`, `LstmCell`, `GruCell`) composed over
//! [`Tape`] ops so forward and backward run on any [`Backend`].

use ojas_core::{Backend, OjasError, Tensor};

use crate::{Tape, Var};

/// Helper: `x @ w^T` plus optional bias `b` (broadcast over leading axes).
fn affine<B: Backend>(
    tape: &mut Tape<B>,
    x: Var,
    w: Var,
    b: Option<Var>,
) -> Result<Var, OjasError> {
    match b {
        Some(bias) => tape.linear_bias(x, w, bias),
        None => tape.linear(x, w),
    }
}

/// Elman RNN cell:
/// `h_next = tanh(x @ w_ih^T + b_ih + h @ w_hh^T + b_hh)`.
#[derive(Clone, Copy, Debug)]
pub struct RnnCell {
    pub w_ih: Var,
    pub w_hh: Var,
    pub b_ih: Option<Var>,
    pub b_hh: Option<Var>,
}

impl RnnCell {
    pub fn new(w_ih: Var, w_hh: Var, b_ih: Option<Var>, b_hh: Option<Var>) -> Self {
        Self {
            w_ih,
            w_hh,
            b_ih,
            b_hh,
        }
    }

    pub fn step<B: Backend>(&self, tape: &mut Tape<B>, x: Var, h: Var) -> Result<Var, OjasError> {
        let ih = affine(tape, x, self.w_ih, self.b_ih)?;
        let hh = affine(tape, h, self.w_hh, self.b_hh)?;
        let pre = tape.add(ih, hh)?;
        tape.tanh(pre)
    }
}

/// Standard LSTM cell with PyTorch gate order `(i, f, g, o)`:
/// - `gates = x @ w_ih^T + b_ih + h @ w_hh^T + b_hh` (`[..., 4 * hidden]`)
/// - `i = sigmoid(gates_i)`, `f = sigmoid(gates_f)`, `g = tanh(gates_g)`, `o = sigmoid(gates_o)`
/// - `c_next = f * c + i * g`
/// - `h_next = o * tanh(c_next)`
#[derive(Clone, Copy, Debug)]
pub struct LstmCell {
    pub w_ih: Var,
    pub w_hh: Var,
    pub b_ih: Option<Var>,
    pub b_hh: Option<Var>,
    pub hidden_size: usize,
}

impl LstmCell {
    pub fn new(
        w_ih: Var,
        w_hh: Var,
        b_ih: Option<Var>,
        b_hh: Option<Var>,
        hidden_size: usize,
    ) -> Self {
        Self {
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            hidden_size,
        }
    }

    pub fn step<B: Backend>(
        &self,
        tape: &mut Tape<B>,
        x: Var,
        h: Var,
        c: Var,
    ) -> Result<(Var, Var), OjasError> {
        let ih = affine(tape, x, self.w_ih, self.b_ih)?;
        let hh = affine(tape, h, self.w_hh, self.b_hh)?;
        let gates = tape.add(ih, hh)?;
        let axis = tape.value(gates)?.shape().len() - 1;
        let hs = self.hidden_size;

        let i_raw = tape.slice(gates, axis, 0, hs)?;
        let f_raw = tape.slice(gates, axis, hs, hs)?;
        let g_raw = tape.slice(gates, axis, 2 * hs, hs)?;
        let o_raw = tape.slice(gates, axis, 3 * hs, hs)?;

        let i = tape.sigmoid(i_raw)?;
        let f = tape.sigmoid(f_raw)?;
        let g = tape.tanh(g_raw)?;
        let o = tape.sigmoid(o_raw)?;

        let fc = tape.mul(f, c)?;
        let ig = tape.mul(i, g)?;
        let c_next = tape.add(fc, ig)?;
        let tc = tape.tanh(c_next)?;
        let h_next = tape.mul(o, tc)?;
        Ok((h_next, c_next))
    }
}

/// Standard GRU cell with PyTorch gate order `(r, z, n)`:
/// - `gi = x @ w_ih^T + b_ih`, `gh = h @ w_hh^T + b_hh` (each `[..., 3 * hidden]`)
/// - `r = sigmoid(r_i + r_h)`
/// - `z = sigmoid(z_i + z_h)`
/// - `n = tanh(n_i + r * n_h)`
/// - `h_next = (1 - z) * n + z * h`
#[derive(Clone, Copy, Debug)]
pub struct GruCell {
    pub w_ih: Var,
    pub w_hh: Var,
    pub b_ih: Option<Var>,
    pub b_hh: Option<Var>,
    pub hidden_size: usize,
}

impl GruCell {
    pub fn new(
        w_ih: Var,
        w_hh: Var,
        b_ih: Option<Var>,
        b_hh: Option<Var>,
        hidden_size: usize,
    ) -> Self {
        Self {
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            hidden_size,
        }
    }

    pub fn step<B: Backend>(&self, tape: &mut Tape<B>, x: Var, h: Var) -> Result<Var, OjasError> {
        let gi = affine(tape, x, self.w_ih, self.b_ih)?;
        let gh = affine(tape, h, self.w_hh, self.b_hh)?;
        let axis = tape.value(gi)?.shape().len() - 1;
        let hs = self.hidden_size;

        let r_i = tape.slice(gi, axis, 0, hs)?;
        let z_i = tape.slice(gi, axis, hs, hs)?;
        let n_i = tape.slice(gi, axis, 2 * hs, hs)?;

        let r_h = tape.slice(gh, axis, 0, hs)?;
        let z_h = tape.slice(gh, axis, hs, hs)?;
        let n_h = tape.slice(gh, axis, 2 * hs, hs)?;

        let r_pre = tape.add(r_i, r_h)?;
        let r = tape.sigmoid(r_pre)?;

        let z_pre = tape.add(z_i, z_h)?;
        let z = tape.sigmoid(z_pre)?;

        let r_nh = tape.mul(r, n_h)?;
        let n_pre = tape.add(n_i, r_nh)?;
        let n = tape.tanh(n_pre)?;

        let z_shape = tape.value(z)?.shape().to_vec();
        let ones_t = Tensor::ones(&z_shape, ojas_core::DType::F32, tape.backend().budget())?;
        let ones = tape.frozen_leaf(ones_t)?;
        let one_minus_z = tape.sub(ones, z)?;

        let term1 = tape.mul(one_minus_z, n)?;
        let term2 = tape.mul(z, h)?;
        tape.add(term1, term2)
    }
}
