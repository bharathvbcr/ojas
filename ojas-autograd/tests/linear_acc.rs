//! `Tape::linear_acc` (`base + x @ w^T` through `BackendFloat::linear_accumulate`): its value
//! and every gradient equal `Tape::linear` then `Tape::add` bit for bit, directly and inside
//! checkpointed segments; the backend is handed `base`'s own value only when nothing reads it
//! again; and a consumed `base` is refused afterwards.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use ojas_autograd::{Tape, Var};
use ojas_core::{
    forward_backend_methods, Backend, BackendCore, BackendFloat, BackendInt, BackendModule,
    BackendOptim, Budget, Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_test_support::vals::vals_range as vals;

const ROWS: usize = 12;
const DIM: usize = 8;
const OUT: usize = 10;
const RANK: usize = 3;

macro_rules! all_but_the_counted {
    (linear_forward, { $($item:tt)* }) => {};
    (linear_accumulate, { $($item:tt)* }) => {};
    (residual_add_forward, { $($item:tt)* }) => {};
    ($name:ident, { $($item:tt)* }) => {
        $($item)*
    };
}

/// A CPU backend that counts the linear, add and accumulate calls a tape makes, and records
/// for each accumulate whether its `acc` was handed over uniquely owned.
struct Probe {
    inner: CpuBackend,
    linears: AtomicUsize,
    adds: AtomicUsize,
    sole: Mutex<Vec<bool>>,
}

impl Probe {
    fn new(numerics: Numerics) -> Self {
        Self {
            inner: CpuBackend::new(Budget::new(1 << 26)).with_numerics(numerics),
            linears: AtomicUsize::new(0),
            adds: AtomicUsize::new(0),
            sole: Mutex::new(Vec::new()),
        }
    }

    fn sole(&self) -> Vec<bool> {
        self.sole.lock().unwrap().clone()
    }
}

impl BackendCore for Probe {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_the_counted, core }
    );
}

impl BackendFloat for Probe {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_the_counted, float }
    );

    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        self.adds.fetch_add(1, Ordering::Relaxed);
        self.inner.residual_add_forward(x, y)
    }

    fn linear_accumulate(
        &self,
        acc: &mut Tensor,
        input: &Tensor,
        weight: &Tensor,
    ) -> Result<(), OjasError> {
        self.sole.lock().unwrap().push(!acc.shares_allocation());
        self.inner.linear_accumulate(acc, input, weight)
    }
}

impl BackendInt for Probe {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_the_counted, int }
    );
}

impl BackendModule for Probe {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_the_counted, module }
    );

    fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
        self.linears.fetch_add(1, Ordering::Relaxed);
        self.inner.linear_forward(input, weight)
    }
}

impl BackendOptim for Probe {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_the_counted, optim }
    );
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// Seed every element of `y` with 1 (the gradient of the sum of its elements), which is what
/// `Tape::backward` did on a non-scalar root before it became scalar-only.
fn backward_ones<B: Backend>(t: &mut Tape<B>, y: Var) {
    let shape = t.value(y).unwrap().shape().to_vec();
    let n = shape.iter().product();
    let ones = Tensor::from_f32(&vec![1.0; n], &shape, &Budget::new(1 << 20)).unwrap();
    t.backward_with_grad(y, ones).unwrap();
}

fn host(seed: u64, shape: &[usize], lo: f32, hi: f32) -> Tensor {
    let n = shape.iter().product();
    Tensor::from_f32(&vals(seed, n, lo, hi), shape, &Budget::new(1 << 20)).unwrap()
}

/// The leaves of two LoRA sites over one input.
struct Leaves {
    x: Var,
    w1: Var,
    w2: Var,
    a1: Var,
    a2: Var,
    b1: Var,
    b2: Var,
    scale: Var,
}

impl Leaves {
    fn new<B: Backend>(t: &mut Tape<B>) -> Self {
        Self {
            x: t.leaf(host(1, &[ROWS, DIM], -1.0, 1.0)).unwrap(),
            w1: t.frozen_leaf(host(2, &[OUT, DIM], -0.5, 0.5)).unwrap(),
            w2: t.frozen_leaf(host(3, &[OUT, DIM], -0.5, 0.5)).unwrap(),
            a1: t.leaf(host(4, &[RANK, DIM], -0.3, 0.3)).unwrap(),
            a2: t.leaf(host(5, &[RANK, DIM], -0.3, 0.3)).unwrap(),
            b1: t.leaf(host(6, &[OUT, RANK], -0.2, 0.2)).unwrap(),
            b2: t.leaf(host(7, &[OUT, RANK], -0.2, 0.2)).unwrap(),
            scale: t
                .frozen_leaf(
                    Tensor::from_f32(&[2.0; OUT * RANK], &[OUT, RANK], &Budget::new(1 << 20))
                        .unwrap(),
                )
                .unwrap(),
        }
    }

    /// Their gradients, in a fixed order.
    fn grads<B: Backend>(&self, t: &Tape<B>) -> Vec<Vec<u32>> {
        [self.x, self.a1, self.a2, self.b1, self.b2]
            .iter()
            .map(|v| {
                bits(
                    t.grad(*v)
                        .unwrap()
                        .present()
                        .expect("a trainable leaf has a gradient"),
                )
            })
            .collect()
    }
}

/// `base + h b^T`, fused or as the linear and the add.
fn up<B: Backend>(
    t: &mut Tape<B>,
    fused: bool,
    base: Var,
    h: Var,
    b: Var,
) -> Result<Var, OjasError> {
    if fused {
        t.linear_acc(base, h, b)
    } else {
        let delta = t.linear(h, b)?;
        t.add(base, delta)
    }
}

/// Two sites over `x` in the orders the Qwen3.5 tower records them: the first takes its base
/// before its down-projection and scales `B`, the second takes its down-projection first. Both
/// add into `x`'s gradient, so a reordered contribution would change bits.
fn sites<B: Backend>(t: &mut Tape<B>, p: &Leaves, fused: bool) -> Result<Var, OjasError> {
    let base1 = t.linear(p.x, p.w1)?;
    let h1 = t.linear(p.x, p.a1)?;
    let b1 = t.mul(p.b1, p.scale)?;
    let y1 = up(t, fused, base1, h1, b1)?;
    let h2 = t.linear(p.x, p.a2)?;
    let base2 = t.linear(p.x, p.w2)?;
    let y2 = up(t, fused, base2, h2, p.b2)?;
    let s = t.silu(y1)?;
    t.mul(s, y2)
}

/// The output bits and the leaves' gradient bits of `sites`, recorded directly or as one
/// checkpointed segment.
fn run(numerics: Numerics, fused: bool, segment: bool) -> (Vec<u32>, Vec<Vec<u32>>, Vec<bool>) {
    let mut t = Tape::new(Probe::new(numerics));
    let p = Leaves::new(&mut t);
    let y = if segment {
        t.checkpoint(|t| Ok(vec![sites(t, &p, fused)?])).unwrap()[0]
    } else {
        sites(&mut t, &p, fused).unwrap()
    };
    let out = bits(t.value(y).unwrap());
    backward_ones(&mut t, y);
    (out, p.grads(&t), t.backend().sole())
}

#[test]
fn linear_acc_gives_the_bits_of_linear_then_add() {
    for numerics in [Numerics::Exact, Numerics::Fast] {
        let (want_y, want_g, _) = run(numerics, false, false);
        for segment in [false, true] {
            let (y, g, _) = run(numerics, true, segment);
            assert_eq!(y, want_y, "{numerics:?} segment {segment}: value");
            assert_eq!(g, want_g, "{numerics:?} segment {segment}: gradients");
        }
        let (y, g, _) = run(numerics, false, true);
        assert_eq!(
            (y, g),
            (want_y, want_g),
            "{numerics:?}: the unfused segment"
        );
    }
}

#[test]
fn linear_acc_hands_over_base_and_records_no_product_or_add() {
    let mut t = Tape::new(Probe::new(Numerics::Exact));
    let p = Leaves::new(&mut t);
    let y = sites(&mut t, &p, true).unwrap();
    // Four linears (two bases, two downs) and no add; the unfused graph makes six and two.
    assert_eq!(t.backend().linears.load(Ordering::Relaxed), 4);
    assert_eq!(t.backend().adds.load(Ordering::Relaxed), 0);
    assert_eq!(t.backend().sole(), [true, true]);
    backward_ones(&mut t, y);

    let mut u = Tape::new(Probe::new(Numerics::Exact));
    let q = Leaves::new(&mut u);
    sites(&mut u, &q, false).unwrap();
    assert_eq!(u.backend().linears.load(Ordering::Relaxed), 6);
    assert_eq!(u.backend().adds.load(Ordering::Relaxed), 2);

    // Each segment's replay hands over its own copy of the base again.
    let (_, _, sole) = run(Numerics::Exact, true, true);
    assert_eq!(sole, [true; 4]);
}

#[test]
fn a_consumed_base_is_refused_afterwards() {
    let mut t = Tape::new(Probe::new(Numerics::Exact));
    let p = Leaves::new(&mut t);
    let base = t.linear(p.x, p.w1).unwrap();
    let h = t.linear(p.x, p.a1).unwrap();
    let y = t.linear_acc(base, h, p.b1).unwrap();
    assert!(t.value(y).is_ok());
    let consumed = |e: OjasError| matches!(e, OjasError::Shape { ref detail, .. } if detail.contains("consumed"));
    assert!(consumed(t.value(base).unwrap_err()));
    assert!(consumed(t.add(base, y).unwrap_err()));
    assert!(consumed(t.linear_acc(base, h, p.b1).unwrap_err()));
    // A segment cannot return it either.
    let err = t
        .checkpoint(|t| {
            let b = t.linear(p.x, p.w2)?;
            let h = t.linear(p.x, p.a2)?;
            let out = t.linear_acc(b, h, p.b2)?;
            Ok(vec![out, b])
        })
        .unwrap_err();
    assert!(consumed(err), "a consumed segment output was returned");
}

/// A base something else read before it is consumed, a leaf, and the input of the segment
/// being recorded are each passed as a copy of the handle (the value is read again), and the
/// gradients are still the unfused pair's.
#[test]
fn a_base_that_is_read_again_is_not_handed_over() {
    fn graph<B: Backend>(t: &mut Tape<B>, p: &Leaves, fused: bool) -> Var {
        // Read before the accumulate: a silu of the base.
        let base = t.linear(p.x, p.w1).unwrap();
        let early = t.silu(base).unwrap();
        let h = t.linear(p.x, p.a1).unwrap();
        let y = up(t, fused, base, h, p.b1).unwrap();
        // A leaf base.
        let leaf = t.leaf(host(9, &[ROWS, OUT], -1.0, 1.0)).unwrap();
        let h2 = t.linear(p.x, p.a2).unwrap();
        let z = up(t, fused, leaf, h2, p.b2).unwrap();
        // A base recorded before the segment and accumulated into inside it.
        let outer = t.linear(p.x, p.w2).unwrap();
        let inner = t
            .checkpoint(|t| {
                let h3 = t.linear(p.x, p.a1)?;
                Ok(vec![up(t, fused, outer, h3, p.b2)?])
            })
            .unwrap()[0];
        let yz = t.mul(y, z).unwrap();
        let e = t.mul(early, inner).unwrap();
        t.add(yz, e).unwrap()
    }
    let fused = {
        let mut t = Tape::new(Probe::new(Numerics::Exact));
        let p = Leaves::new(&mut t);
        let out = graph(&mut t, &p, true);
        assert_eq!(t.backend().sole(), [false, false, false]);
        let value = bits(t.value(out).unwrap());
        backward_ones(&mut t, out);
        // The replay of the segment again leaves the outer base alone.
        assert_eq!(t.backend().sole(), [false, false, false, false]);
        (value, p.grads(&t))
    };
    let unfused = {
        let mut t = Tape::new(Probe::new(Numerics::Exact));
        let p = Leaves::new(&mut t);
        let out = graph(&mut t, &p, false);
        let value = bits(t.value(out).unwrap());
        backward_ones(&mut t, out);
        (value, p.grads(&t))
    };
    assert_eq!(fused, unfused);
}

#[test]
fn a_malformed_accumulate_is_refused_before_anything_is_recorded() {
    let mut t = Tape::new(Probe::new(Numerics::Exact));
    let p = Leaves::new(&mut t);
    let h = t.linear(p.x, p.a1).unwrap();
    // A base of the wrong shape: [ROWS, RANK] for a [ROWS, OUT] product.
    let eye = t_eye(&mut t);
    let wrong = t.linear(h, eye).unwrap();
    match t.linear_acc(wrong, h, p.b1) {
        Err(OjasError::Shape { op, .. }) => assert_eq!(op, "linear_accumulate"),
        other => panic!("expected a linear_accumulate refusal, got {other:?}"),
    }
    // Refused before the backend was called, and the base is not consumed.
    assert!(t.backend().sole().is_empty());
    assert!(t.value(wrong).is_ok());
}

/// A frozen `[RANK, RANK]` identity.
fn t_eye<B: Backend>(t: &mut Tape<B>) -> Var {
    let mut eye = vec![0.0f32; RANK * RANK];
    for i in 0..RANK {
        eye[i * RANK + i] = 1.0;
    }
    t.frozen_leaf(Tensor::from_f32(&eye, &[RANK, RANK], &Budget::new(1 << 20)).unwrap())
        .unwrap()
}

/// Which record produces the base: one that reads its own output in its backward.
#[derive(Clone, Copy, Debug)]
enum Producer {
    Tanh,
    Softmax,
    CausalSdpa,
    Attention,
    /// A checkpointed segment's output.
    Checkpoint,
}

/// `producer(..) + h b^T`, fused or as the linear and the add, and the leaves whose gradients
/// are compared. The attention producers take the [1, 1, ROWS, OUT] shape of their output.
fn own_output_graph<B: Backend>(
    t: &mut Tape<B>,
    producer: Producer,
    fused: bool,
) -> (Var, Vec<Var>) {
    let b1 = t.leaf(host(6, &[OUT, RANK], -0.2, 0.2)).unwrap();
    let a1 = t.leaf(host(4, &[RANK, DIM], -0.3, 0.3)).unwrap();
    let w1 = t.frozen_leaf(host(2, &[OUT, DIM], -0.5, 0.5)).unwrap();
    let attn = matches!(producer, Producer::CausalSdpa | Producer::Attention);
    let lead: &[usize] = if attn { &[1, 1, ROWS] } else { &[ROWS] };
    let x = t
        .leaf(host(1, &[lead, &[DIM]].concat(), -1.0, 1.0))
        .unwrap();
    let mut leaves = vec![x, a1, b1];
    let base = match producer {
        Producer::Tanh => {
            let l = t.linear(x, w1).unwrap();
            t.tanh(l).unwrap()
        }
        Producer::Softmax => {
            let l = t.linear(x, w1).unwrap();
            t.softmax(l).unwrap()
        }
        Producer::CausalSdpa | Producer::Attention => {
            let shape = [1, 1, ROWS, OUT];
            let q = t.leaf(host(21, &shape, -1.0, 1.0)).unwrap();
            let k = t.leaf(host(22, &shape, -1.0, 1.0)).unwrap();
            let v = t.leaf(host(23, &shape, -1.0, 1.0)).unwrap();
            leaves.extend([q, k, v]);
            if matches!(producer, Producer::CausalSdpa) {
                t.causal_sdpa(q, k, v, None).unwrap()
            } else {
                t.attention(q, k, v, None, None, true, None).unwrap()
            }
        }
        Producer::Checkpoint => t
            .checkpoint(|t| {
                let l = t.linear(x, w1)?;
                Ok(vec![t.tanh(l)?])
            })
            .unwrap()[0],
    };
    let h = t.linear(x, a1).unwrap();
    let y = up(t, fused, base, h, b1).unwrap();
    (y, leaves)
}

/// A base produced by a record that reads its own output in its backward (tanh, softmax, causal
/// and general attention) is not handed over: the unfused pair's gradients come out, bit for
/// bit, and so for a checkpoint output (also refused the handover, and replayed). Before the
/// walk started at the base's own record, each of these ran the producer's backward on the sum.
#[test]
fn a_base_whose_producer_reads_its_own_output_is_not_handed_over() {
    for producer in [
        Producer::Tanh,
        Producer::Softmax,
        Producer::CausalSdpa,
        Producer::Attention,
        Producer::Checkpoint,
    ] {
        let run = |fused: bool| {
            let mut t = Tape::new(Probe::new(Numerics::Exact));
            let (y, leaves) = own_output_graph(&mut t, producer, fused);
            let value = bits(t.value(y).unwrap());
            backward_ones(&mut t, y);
            let grads: Vec<Vec<u32>> = leaves
                .iter()
                .map(|v| {
                    bits(
                        t.grad(*v)
                            .unwrap()
                            .present()
                            .expect("a trainable leaf has a gradient"),
                    )
                })
                .collect();
            (value, grads, t.backend().sole())
        };
        let (want_value, want_grads, _) = run(false);
        let (value, grads, sole) = run(true);
        assert_eq!(sole, [false], "{producer:?}: the base was handed over");
        assert_eq!(value, want_value, "{producer:?}: value");
        assert_eq!(grads, want_grads, "{producer:?}: gradients");
    }
}
