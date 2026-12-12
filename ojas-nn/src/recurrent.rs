//! Recurrent neural network layers ([`Rnn`], [`Lstm`], [`Gru`]) composed on
//! the primitive operator IR via [`Executor`].
//!
//! All three accept `[B, T, input_size]` and produce `[B, T, hidden_size]`
//! (batch-first). Each implements [`Module`] so it plugs directly into
//! [`crate::Sequential`] and runs identically on [`ojas_autograd::Tape`] and
//! [`crate::Eval`].

use ojas_core::{BinaryOp, Budget, DType, OjasError, Tensor, UnaryOp};

use crate::exec::Executor;
use crate::module::Module;
use crate::param::{ParamStore, Parameter};

fn kaiming_bound(hidden_size: usize) -> f32 {
    1.0 / (hidden_size as f32).sqrt()
}

fn reg_randn(
    store: &mut ParamStore,
    name: String,
    shape: &[usize],
    scale: f32,
    seed: u64,
    stream: u64,
    budget: &Budget,
) -> Result<Parameter, OjasError> {
    let mut t = Tensor::randn_seeded(shape, seed, stream, budget)?;
    for v in t.f32_slice_mut()? {
        *v = (f64::from(*v) * f64::from(scale)) as f32;
    }
    store.register(name, t)
}

fn reg_zeros(
    store: &mut ParamStore,
    name: String,
    shape: &[usize],
    budget: &Budget,
) -> Result<Parameter, OjasError> {
    let t = Tensor::zeros(shape, DType::F32, budget)?;
    store.register(name, t)
}

/// Single-layer Elman RNN with `tanh` nonlinearity:
/// `h_t = tanh(x_t @ W_ih^T + b_ih + h_{t-1} @ W_hh^T + b_hh)`.
pub struct Rnn {
    pub input_size: usize,
    pub hidden_size: usize,
    pub weight_ih: Parameter,
    pub weight_hh: Parameter,
    pub bias_ih: Option<Parameter>,
    pub bias_hh: Option<Parameter>,
}

impl Rnn {
    pub fn new(
        store: &mut ParamStore,
        prefix: &str,
        input_size: usize,
        hidden_size: usize,
        with_bias: bool,
        seed: u64,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        let scale = kaiming_bound(hidden_size);
        let weight_ih = reg_randn(
            store,
            format!("{prefix}.weight_ih"),
            &[hidden_size, input_size],
            scale,
            seed,
            0,
            budget,
        )?;
        let weight_hh = reg_randn(
            store,
            format!("{prefix}.weight_hh"),
            &[hidden_size, hidden_size],
            scale,
            seed,
            1,
            budget,
        )?;
        let (bias_ih, bias_hh) = if with_bias {
            (
                Some(reg_zeros(
                    store,
                    format!("{prefix}.bias_ih"),
                    &[hidden_size],
                    budget,
                )?),
                Some(reg_zeros(
                    store,
                    format!("{prefix}.bias_hh"),
                    &[hidden_size],
                    budget,
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            input_size,
            hidden_size,
            weight_ih,
            weight_hh,
            bias_ih,
            bias_hh,
        })
    }

    /// Run `[B, T, input_size]` with optional initial state `h0` `[B, hidden_size]`,
    /// returning `(output [B, T, hidden_size], h_n [B, hidden_size])`.
    pub fn forward_with_state<E: Executor>(
        &self,
        exec: &mut E,
        input: E::Value,
        h0: Option<E::Value>,
    ) -> Result<(E::Value, E::Value), OjasError> {
        let shape = exec.shape_of(&input)?;
        if shape.len() != 3 || shape[2] != self.input_size {
            return Err(OjasError::Shape {
                op: "Rnn::forward",
                detail: format!("expected [B, T, {}], got {shape:?}", self.input_size),
            });
        }
        let (b, t) = (shape[0], shape[1]);
        let dt = exec.dtype_of(&input)?;
        let w_ih = exec.param(&self.weight_ih)?;
        let w_hh = exec.param(&self.weight_hh)?;
        let b_ih = self.bias_ih.as_ref().map(|p| exec.param(p)).transpose()?;
        let b_hh = self.bias_hh.as_ref().map(|p| exec.param(p)).transpose()?;

        let mut h = match h0 {
            Some(v) => v,
            None => exec.fill(&[b, self.hidden_size], dt, 0.0)?,
        };

        let mut steps = Vec::with_capacity(t);
        for step in 0..t {
            let x_step = exec.slice(&input, 1, step, 1)?;
            let x_t = exec.reshape(&x_step, &[b, self.input_size])?;
            let mut ih = exec.linear(&x_t, &w_ih)?;
            if let Some(ref bi) = b_ih {
                ih = exec.binary_op(&ih, bi, BinaryOp::Add)?;
            }
            let mut hh = exec.linear(&h, &w_hh)?;
            if let Some(ref bh) = b_hh {
                hh = exec.binary_op(&hh, bh, BinaryOp::Add)?;
            }
            let pre = exec.binary_op(&ih, &hh, BinaryOp::Add)?;
            h = exec.unary_op(&pre, UnaryOp::Tanh)?;
            steps.push(exec.reshape(&h, &[b, 1, self.hidden_size])?);
        }
        let refs: Vec<&E::Value> = steps.iter().collect();
        let out = exec.concat(&refs, 1)?;
        Ok((out, h))
    }
}

impl Module for Rnn {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let (out, _) = self.forward_with_state(exec, input, None)?;
        Ok(out)
    }
}

/// Single-layer LSTM with standard `(i, f, g, o)` gate order:
/// `gates = x_t @ W_ih^T + b_ih + h_{t-1} @ W_hh^T + b_hh` (`[B, 4*H]`).
pub struct Lstm {
    pub input_size: usize,
    pub hidden_size: usize,
    pub weight_ih: Parameter,
    pub weight_hh: Parameter,
    pub bias_ih: Option<Parameter>,
    pub bias_hh: Option<Parameter>,
}

impl Lstm {
    pub fn new(
        store: &mut ParamStore,
        prefix: &str,
        input_size: usize,
        hidden_size: usize,
        with_bias: bool,
        seed: u64,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        let scale = kaiming_bound(hidden_size);
        let g4 = 4 * hidden_size;
        let weight_ih = reg_randn(
            store,
            format!("{prefix}.weight_ih"),
            &[g4, input_size],
            scale,
            seed,
            0,
            budget,
        )?;
        let weight_hh = reg_randn(
            store,
            format!("{prefix}.weight_hh"),
            &[g4, hidden_size],
            scale,
            seed,
            1,
            budget,
        )?;
        let (bias_ih, bias_hh) = if with_bias {
            (
                Some(reg_zeros(
                    store,
                    format!("{prefix}.bias_ih"),
                    &[g4],
                    budget,
                )?),
                Some(reg_zeros(
                    store,
                    format!("{prefix}.bias_hh"),
                    &[g4],
                    budget,
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            input_size,
            hidden_size,
            weight_ih,
            weight_hh,
            bias_ih,
            bias_hh,
        })
    }

    /// Run `[B, T, input_size]` with optional initial `(h0, c0)`, returning
    /// `(output [B, T, H], (h_n [B, H], c_n [B, H]))`.
    #[allow(clippy::type_complexity)]
    pub fn forward_with_state<E: Executor>(
        &self,
        exec: &mut E,
        input: E::Value,
        state: Option<(E::Value, E::Value)>,
    ) -> Result<(E::Value, (E::Value, E::Value)), OjasError> {
        let shape = exec.shape_of(&input)?;
        if shape.len() != 3 || shape[2] != self.input_size {
            return Err(OjasError::Shape {
                op: "Lstm::forward",
                detail: format!("expected [B, T, {}], got {shape:?}", self.input_size),
            });
        }
        let (b, t) = (shape[0], shape[1]);
        let hdim = self.hidden_size;
        let dt = exec.dtype_of(&input)?;
        let w_ih = exec.param(&self.weight_ih)?;
        let w_hh = exec.param(&self.weight_hh)?;
        let b_ih = self.bias_ih.as_ref().map(|p| exec.param(p)).transpose()?;
        let b_hh = self.bias_hh.as_ref().map(|p| exec.param(p)).transpose()?;

        let (mut h, mut c) = match state {
            Some(s) => s,
            None => (
                exec.fill(&[b, hdim], dt, 0.0)?,
                exec.fill(&[b, hdim], dt, 0.0)?,
            ),
        };

        let mut steps = Vec::with_capacity(t);
        for step in 0..t {
            let x_step = exec.slice(&input, 1, step, 1)?;
            let x_t = exec.reshape(&x_step, &[b, self.input_size])?;
            let mut ih = exec.linear(&x_t, &w_ih)?;
            if let Some(ref bi) = b_ih {
                ih = exec.binary_op(&ih, bi, BinaryOp::Add)?;
            }
            let mut hh = exec.linear(&h, &w_hh)?;
            if let Some(ref bh) = b_hh {
                hh = exec.binary_op(&hh, bh, BinaryOp::Add)?;
            }
            let gates = exec.binary_op(&ih, &hh, BinaryOp::Add)?;

            let i_pre = exec.slice(&gates, 1, 0, hdim)?;
            let f_pre = exec.slice(&gates, 1, hdim, hdim)?;
            let g_pre = exec.slice(&gates, 1, 2 * hdim, hdim)?;
            let o_pre = exec.slice(&gates, 1, 3 * hdim, hdim)?;

            let i_g = exec.unary_op(&i_pre, UnaryOp::Sigmoid)?;
            let f_g = exec.unary_op(&f_pre, UnaryOp::Sigmoid)?;
            let g_g = exec.unary_op(&g_pre, UnaryOp::Tanh)?;
            let o_g = exec.unary_op(&o_pre, UnaryOp::Sigmoid)?;

            let fc = exec.binary_op(&f_g, &c, BinaryOp::Mul)?;
            let ig = exec.binary_op(&i_g, &g_g, BinaryOp::Mul)?;
            c = exec.binary_op(&fc, &ig, BinaryOp::Add)?;
            let tanh_c = exec.unary_op(&c, UnaryOp::Tanh)?;
            h = exec.binary_op(&o_g, &tanh_c, BinaryOp::Mul)?;

            steps.push(exec.reshape(&h, &[b, 1, hdim])?);
        }
        let refs: Vec<&E::Value> = steps.iter().collect();
        let out = exec.concat(&refs, 1)?;
        Ok((out, (h, c)))
    }
}

impl Module for Lstm {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let (out, _) = self.forward_with_state(exec, input, None)?;
        Ok(out)
    }
}

/// Single-layer GRU with standard PyTorch `(r, z, n)` gate order:
/// `r = sigmoid(W_ir x + b_ir + W_hr h + b_hr)`
/// `z = sigmoid(W_iz x + b_iz + W_hz h + b_hz)`
/// `n = tanh(W_in x + b_in + r * (W_hn h + b_hn))`
/// `h' = (1 - z) * n + z * h`.
pub struct Gru {
    pub input_size: usize,
    pub hidden_size: usize,
    pub weight_ih: Parameter,
    pub weight_hh: Parameter,
    pub bias_ih: Option<Parameter>,
    pub bias_hh: Option<Parameter>,
}

impl Gru {
    pub fn new(
        store: &mut ParamStore,
        prefix: &str,
        input_size: usize,
        hidden_size: usize,
        with_bias: bool,
        seed: u64,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        let scale = kaiming_bound(hidden_size);
        let g3 = 3 * hidden_size;
        let weight_ih = reg_randn(
            store,
            format!("{prefix}.weight_ih"),
            &[g3, input_size],
            scale,
            seed,
            0,
            budget,
        )?;
        let weight_hh = reg_randn(
            store,
            format!("{prefix}.weight_hh"),
            &[g3, hidden_size],
            scale,
            seed,
            1,
            budget,
        )?;
        let (bias_ih, bias_hh) = if with_bias {
            (
                Some(reg_zeros(
                    store,
                    format!("{prefix}.bias_ih"),
                    &[g3],
                    budget,
                )?),
                Some(reg_zeros(
                    store,
                    format!("{prefix}.bias_hh"),
                    &[g3],
                    budget,
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            input_size,
            hidden_size,
            weight_ih,
            weight_hh,
            bias_ih,
            bias_hh,
        })
    }

    /// Run `[B, T, input_size]` with optional initial state `h0` `[B, hidden_size]`,
    /// returning `(output [B, T, H], h_n [B, H])`.
    pub fn forward_with_state<E: Executor>(
        &self,
        exec: &mut E,
        input: E::Value,
        h0: Option<E::Value>,
    ) -> Result<(E::Value, E::Value), OjasError> {
        let shape = exec.shape_of(&input)?;
        if shape.len() != 3 || shape[2] != self.input_size {
            return Err(OjasError::Shape {
                op: "Gru::forward",
                detail: format!("expected [B, T, {}], got {shape:?}", self.input_size),
            });
        }
        let (b, t) = (shape[0], shape[1]);
        let hdim = self.hidden_size;
        let dt = exec.dtype_of(&input)?;
        let w_ih = exec.param(&self.weight_ih)?;
        let w_hh = exec.param(&self.weight_hh)?;
        let b_ih = self.bias_ih.as_ref().map(|p| exec.param(p)).transpose()?;
        let b_hh = self.bias_hh.as_ref().map(|p| exec.param(p)).transpose()?;
        let one = exec.fill(&[1], dt, 1.0)?;

        let mut h = match h0 {
            Some(v) => v,
            None => exec.fill(&[b, hdim], dt, 0.0)?,
        };

        let mut steps = Vec::with_capacity(t);
        for step in 0..t {
            let x_step = exec.slice(&input, 1, step, 1)?;
            let x_t = exec.reshape(&x_step, &[b, self.input_size])?;
            let mut gi = exec.linear(&x_t, &w_ih)?;
            if let Some(ref bi) = b_ih {
                gi = exec.binary_op(&gi, bi, BinaryOp::Add)?;
            }
            let mut gh = exec.linear(&h, &w_hh)?;
            if let Some(ref bh) = b_hh {
                gh = exec.binary_op(&gh, bh, BinaryOp::Add)?;
            }

            let gi_r = exec.slice(&gi, 1, 0, hdim)?;
            let gi_z = exec.slice(&gi, 1, hdim, hdim)?;
            let gi_n = exec.slice(&gi, 1, 2 * hdim, hdim)?;

            let gh_r = exec.slice(&gh, 1, 0, hdim)?;
            let gh_z = exec.slice(&gh, 1, hdim, hdim)?;
            let gh_n = exec.slice(&gh, 1, 2 * hdim, hdim)?;

            let r_pre = exec.binary_op(&gi_r, &gh_r, BinaryOp::Add)?;
            let r = exec.unary_op(&r_pre, UnaryOp::Sigmoid)?;

            let z_pre = exec.binary_op(&gi_z, &gh_z, BinaryOp::Add)?;
            let z = exec.unary_op(&z_pre, UnaryOp::Sigmoid)?;

            let r_gh_n = exec.binary_op(&r, &gh_n, BinaryOp::Mul)?;
            let n_pre = exec.binary_op(&gi_n, &r_gh_n, BinaryOp::Add)?;
            let n = exec.unary_op(&n_pre, UnaryOp::Tanh)?;

            let one_minus_z = exec.binary_op(&one, &z, BinaryOp::Sub)?;
            let term1 = exec.binary_op(&one_minus_z, &n, BinaryOp::Mul)?;
            let term2 = exec.binary_op(&z, &h, BinaryOp::Mul)?;
            h = exec.binary_op(&term1, &term2, BinaryOp::Add)?;

            steps.push(exec.reshape(&h, &[b, 1, hdim])?);
        }
        let refs: Vec<&E::Value> = steps.iter().collect();
        let out = exec.concat(&refs, 1)?;
        Ok((out, h))
    }
}

impl Module for Gru {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let (out, _) = self.forward_with_state(exec, input, None)?;
        Ok(out)
    }
}
