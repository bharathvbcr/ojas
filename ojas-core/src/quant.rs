//! MLX-exact affine group quantisation on the host.
//!
//! The one owner of the packed-affine format a resident quantised base is stored in, and the
//! oracle every device kernel is checked against. [`quantize_affine`] reproduces
//! `mx.quantize(w, group_size=64, bits=B, stream=mx.gpu)` bit for bit on a bf16 weight, and
//! [`dequantize_affine_bf16`] reproduces `mx.dequantize(..., stream=mx.gpu)`: both are pinned by
//! golden arrays from mlx 0.31.2 (`ojas-core/tests/fixtures/mlx_affine/`, made by
//! `ojas-oracle/python/mlx_affine_goldens.py`). The target is mlx's **GPU** path: `mx.cpu`
//! disagrees with it on roughly 0.2 to 0.4 percent of the codes, so "MLX-exact" names a device.
//!
//! # The format
//!
//! A weight `[rows, cols]` is cut into groups of 64 consecutive values along a row (`cols` is a
//! multiple of 64). Each group stores one bf16 `scale` and one bf16 `bias`, and one code per value
//! in `0..=2^bits - 1`. [`AffineQuantized`] holds three tensors, the layout mlx and `mlx_lm` use
//! for a quantised linear (`<prefix>.weight`, `.scales`, `.biases`):
//!
//! - `packed`: `U32` `[rows, cols * bits / 32]`. Code `i` of a word sits at bits
//!   `[bits * i, bits * (i + 1))`, little-endian lanes: 8 codes per word for q4, 4 for q8.
//! - `scales`, `biases`: `Bf16` `[rows, cols / 64]`.
//!
//! There is no `DType` variant: the packed codes are an ordinary `U32` tensor.
//!
//! # The quantiser (all arithmetic in IEEE f32)
//!
//! Per group `w` (bf16 widened to f32), `n_bins = 2^bits - 1`:
//!
//! ```text
//! w_min  = min(bf16::MAX, min(w))      w_max = max(0, max(w))       (w_max starts at 0, not -inf)
//! scale  = max((w_max - w_min) / n_bins, 1e-7)
//! side   = |w_min| > |w_max|           scale = side ? scale : -scale
//! edge   = side ? w_min : w_max
//! q0     = round(edge / scale)         (round half away from zero)
//! scale  = q0 == 0 ? scale : edge / q0
//! bias   = q0 == 0 ? 0 : edge
//! code   = min(round((w - bias) / scale), n_bins)     (the unrounded f32 scale and bias)
//! stored scale, bias = bf16 round-to-nearest-even of the f32 values
//! ```
//!
//! # Decisions the goldens made
//!
//! - **Subnormals are flushed.** Apple GPU f32 arithmetic treats a subnormal operand as zero
//!   (`ojas` card ft-8f8e3fac). The goldens show it in the `side` test: a group of zeros with one
//!   `-3e-40` has `|w_min| == |w_max| == 0`, so the scale comes out negative. The quantiser
//!   flushes every input value (`flush`). Result flushes cannot change a bit here: `scale` is
//!   floored at `1e-7`, so every later operand is either a flushed input or at least `5e-8` in
//!   magnitude, and a subnormal `(w - bias) / scale` rounds to code 0 either way. The dequantiser
//!   flushes its operands (a subnormal scale or bias) and the fused `scale * code + bias` result,
//!   which the `deq_params_w64` golden shows matters (the quantiser never writes such a scale or bias,
//!   a loaded checkpoint could carry one).
//! - **`min` ignores a NaN.** A constant group of `bf16::MAX` has `scale = -1e-7`, `q0 = -inf`,
//!   `scale = edge / -inf = -0.0`, and `(w - bias) / scale = 0 / -0 = NaN`. mlx's `min(NaN, n_bins)`
//!   returns `n_bins`; so does `f32::min`. The stored scale is `-0.0`, the bias `bf16::MAX`, and
//!   the dequantised value `-0.0 * 255 + bias`, the weight again.
//! - **A negative code cannot happen except as `-0.0`.** With the edge the larger-magnitude end,
//!   `(w - bias) / scale` is non-negative; when `q0 == 0` the bias is 0 and every `|w|` is under
//!   half the scale, so each code is `+-0.0`, which maps to 0. A strictly negative rounded code
//!   would be a logic error (Metal's float to uint8 conversion of a negative is undefined), so it
//!   is refused with [`OjasError::OutOfRange`], never clamped.
//! - **A group whose range overflows f32** (a `+bf16::MAX` beside a `-bf16::MAX`) has no finite
//!   scale; mlx returns `-inf` there. It is refused with [`OjasError::OutOfRange`].
//! - **Rounding.** `f32::round` (exact, half away from zero) is used. The goldens cannot separate
//!   it from `floor(x + 0.5)`, which differs only at `x = 0.49999997` (and its negative): no group
//!   in 335 million random bf16 weights produced that quotient. Unverified on the GPU.

use crate::{
    bf16_to_f32, f32_to_bf16, Backend, BackendId, Budget, DType, OjasError, Scratch, Tensor,
};

/// The default MLX group size (64): the size the mlx goldens cover.
pub const AFFINE_GROUP_SIZE: usize = 64;

/// Supported affine and FP8 quantisation group sizes.
pub const AFFINE_GROUP_SIZES: &[usize] = &[32, 64, 128, 256];

/// Elements per GGUF K-quant super-block (`Q4_K` and `Q6_K`).
pub const QK_K: usize = 256;

/// Raw byte size of one GGUF `Q4_K` super-block (256 elements):
/// `d: f16` (2) + `dmin: f16` (2) + `scales: [u8; 12]` (12) + `qs: [u8; 128]` (128) = 144 bytes.
pub const Q4_K_BLOCK_BYTES: usize = 144;

/// Raw byte size of one GGUF `Q6_K` super-block (256 elements):
/// `ql: [u8; 128]` (128) + `qh: [u8; 64]` (64) + `scales: [i8; 16]` (16) + `d: f16` (2) = 210 bytes.
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// The identity of what [`quantize_affine`] and [`dequantize_affine_bf16`] write: a quantised
/// base or twin records it beside the bytes it made. It changes whenever the codes, scales,
/// biases or dequantised values written for any input change; ojas-model's
/// `qwen35_quant_base` test pins it together with the digest of the tiny base's q8 and q4
/// outputs, so a change to the outputs without a new id fails there.
pub const AFFINE_QUANTISER_ID: &str = "ojas-core.quantize_affine.mlx-gpu.v1";

/// The mlx version whose `mx.quantize` / `mx.dequantize` (`stream=mx.gpu`) outputs the
/// quantiser reproduces byte for byte: the oracle of the goldens.
pub const AFFINE_ORACLE_MLX_VERSION: &str = "0.31.2";

/// `bf16::MAX` as f32 (`0x7F7F0000`): the initial `w_min` of the quantiser.
const BF16_MAX: f32 = 3.389_531_4e38;
/// The smallest scale the quantiser writes before the `edge / q0` refinement (mlx `eps`).
const SCALE_FLOOR: f32 = 1e-7;

/// Code width of an affine quantisation. Only 4 and 8 bits have goldens, so only they exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AffineBits {
    /// `Q4` variant (q4).
    Q4,
    /// `Q8` variant (q8).
    Q8,
}

impl AffineBits {
    /// `4` or `8`; any other width is [`OjasError::OutOfRange`].
    pub fn from_bits(bits: u32) -> Result<Self, OjasError> {
        match bits {
            4 => Ok(AffineBits::Q4),
            8 => Ok(AffineBits::Q8),
            _ => Err(OjasError::OutOfRange {
                op: "AffineBits::from_bits",
                detail: format!("{bits}-bit affine quantisation is not supported (4 or 8)"),
            }),
        }
    }

    /// Width of one code in bits.
    pub fn bits(self) -> u32 {
        match self {
            AffineBits::Q4 => 4,
            AffineBits::Q8 => 8,
        }
    }

    /// Largest code, `2^bits - 1`.
    pub fn max_code(self) -> u32 {
        (1u32 << self.bits()) - 1
    }

    /// Codes in one packed `u32` word: 8 for q4, 4 for q8.
    pub fn codes_per_word(self) -> usize {
        (32 / self.bits()) as usize
    }
}

/// Width and group size of an affine quantisation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AffineSpec {
    bits: AffineBits,
    group_size: usize,
}

impl AffineSpec {
    /// A spec for `bits` (4 or 8) and `group_size` (32, 64, 128, or 256).
    /// Group size 64 matches the MLX GPU goldens bit for bit.
    pub fn new(bits: u32, group_size: usize) -> Result<Self, OjasError> {
        let bits = AffineBits::from_bits(bits)?;
        if !AFFINE_GROUP_SIZES.contains(&group_size) {
            return Err(OjasError::OutOfRange {
                op: "AffineSpec::new",
                detail: format!(
                    "group size {group_size} is not supported (expected one of {AFFINE_GROUP_SIZES:?})"
                ),
            });
        }
        Ok(Self { bits, group_size })
    }

    /// 8-bit codes, group size 64.
    pub fn q8() -> Self {
        Self {
            bits: AffineBits::Q8,
            group_size: AFFINE_GROUP_SIZE,
        }
    }

    /// 4-bit codes, group size 64.
    pub fn q4() -> Self {
        Self {
            bits: AffineBits::Q4,
            group_size: AFFINE_GROUP_SIZE,
        }
    }

    /// Executes or returns bits.
    pub fn bits(&self) -> AffineBits {
        self.bits
    }

    /// Executes or returns group size.
    pub fn group_size(&self) -> usize {
        self.group_size
    }

    /// `u32` words holding one group's codes: 8 for q4, 16 for q8 at group size 64.
    pub fn words_per_group(&self) -> usize {
        self.group_size / self.bits.codes_per_word()
    }

    /// Checked `[rows, cols]` geometry of a quantised matrix: groups per row and packed words per
    /// row. The one owner of the size arithmetic: [`quantize_affine`],
    /// [`AffineQuantized::from_parts`], [`dequant_affine_bf16_dims`](crate::shapes::dequant_affine_bf16_dims)
    /// and the loaders and row helpers in other crates all call it, so no copy can drift.
    ///
    /// `rows` and `cols` must be non-zero ([`OjasError::Shape`]) and `cols` a multiple of the group
    /// size ([`OjasError::Shape`]). Every count the three parts and the bf16 result need must fit
    /// `usize`, in elements and in bytes ([`OjasError::OutOfRange`], named by `op`): `rows * cols`
    /// and its bf16 byte count, `rows * words` and its byte count, `rows * groups` and its byte
    /// count. Nothing is allocated.
    pub fn geometry(
        &self,
        op: &'static str,
        rows: usize,
        cols: usize,
    ) -> Result<AffineGeometry, OjasError> {
        if rows == 0 || cols == 0 {
            return Err(OjasError::Shape {
                op,
                detail: format!("an empty matrix [{rows}, {cols}] cannot be quantised"),
            });
        }
        if !cols.is_multiple_of(self.group_size) {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "cols {cols} is not a multiple of the group size {}",
                    self.group_size
                ),
            });
        }
        let groups = cols / self.group_size;
        let words = groups
            .checked_mul(self.words_per_group())
            .ok_or_else(|| overflow(op, "packed words per row"))?;
        let elems = rows
            .checked_mul(cols)
            .ok_or_else(|| overflow(op, "rows * cols"))?;
        elems
            .checked_mul(DType::Bf16.size())
            .ok_or_else(|| overflow(op, "rows * cols * 2 bytes"))?;
        rows.checked_mul(words)
            .and_then(|n| n.checked_mul(DType::U32.size()))
            .ok_or_else(|| overflow(op, "rows * packed words * 4 bytes"))?;
        rows.checked_mul(groups)
            .and_then(|n| n.checked_mul(DType::Bf16.size()))
            .ok_or_else(|| overflow(op, "rows * groups * 2 bytes"))?;
        Ok(AffineGeometry { groups, words })
    }
}

/// Per-row counts of a checked quantised matrix, from [`AffineSpec::geometry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineGeometry {
    /// Groups per row, `cols / group_size`: the width of `scales` and `biases`.
    pub groups: usize,
    /// Packed `u32` words per row: the width of `packed`.
    pub words: usize,
}

fn overflow(op: &'static str, what: &str) -> OjasError {
    OjasError::OutOfRange {
        op,
        detail: format!("{what} overflows usize"),
    }
}

/// An affine-quantised `[rows, cols]` matrix: packed codes plus bf16 scales and biases.
///
/// Built by [`quantize_affine`] or, from stored parts, by [`AffineQuantized::from_parts`], which
/// checks every part so a value of this type always has the shapes, dtypes and finite scales and
/// biases [`dequantize_affine_bf16`] relies on.
#[derive(Clone, Debug)]
pub struct AffineQuantized {
    spec: AffineSpec,
    rows: usize,
    cols: usize,
    packed: Tensor,
    scales: Tensor,
    biases: Tensor,
}

impl AffineQuantized {
    /// Validate stored parts. `packed` is `U32 [rows, cols * bits / 32]`, `scales` and `biases`
    /// are `Bf16 [rows, cols / group_size]`, all host tensors with a readable window, and every
    /// scale and bias is finite (`+-0.0` is allowed: a constant `bf16::MAX` group stores `-0.0`).
    /// A refusal returns the parts' own errors: [`OjasError::Shape`] for rows or cols that are
    /// zero, not a multiple of the group size, or tensors whose shape differs,
    /// [`OjasError::Dtype`] for a wrong dtype, [`OjasError::NonFinite`] for a NaN or infinite
    /// scale or bias, and the tensor accessors' errors for a device or non-contiguous tensor.
    /// Parts are read through the host slice accessors, so device-resident tensors are refused
    /// today (a validated host-to-device path is a later wave).
    pub fn from_parts(
        spec: AffineSpec,
        rows: usize,
        cols: usize,
        packed: Tensor,
        scales: Tensor,
        biases: Tensor,
    ) -> Result<Self, OjasError> {
        const OP: &str = "AffineQuantized::from_parts";
        let AffineGeometry { groups, words } = spec.geometry(OP, rows, cols)?;
        check_part(OP, "packed", &packed, DType::U32, &[rows, words])?;
        check_part(OP, "scales", &scales, DType::Bf16, &[rows, groups])?;
        check_part(OP, "biases", &biases, DType::Bf16, &[rows, groups])?;
        packed.u32_slice()?;
        for part in [&scales, &biases] {
            if part.bf16_slice()?.iter().any(|&bits| !bf16_is_finite(bits)) {
                return Err(OjasError::NonFinite { op: OP });
            }
        }
        Ok(Self {
            spec,
            rows,
            cols,
            packed,
            scales,
            biases,
        })
    }

    /// Executes or returns spec.
    pub fn spec(&self) -> AffineSpec {
        self.spec
    }

    /// Executes or returns rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Executes or returns cols.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// `U32 [rows, cols * bits / 32]`.
    pub fn packed(&self) -> &Tensor {
        &self.packed
    }

    /// `Bf16 [rows, cols / group_size]`.
    pub fn scales(&self) -> &Tensor {
        &self.scales
    }

    /// `Bf16 [rows, cols / group_size]`.
    pub fn biases(&self) -> &Tensor {
        &self.biases
    }

    /// Bytes the three tensors hold.
    pub fn nbytes(&self) -> Result<usize, OjasError> {
        let mut total = 0usize;
        for t in [&self.packed, &self.scales, &self.biases] {
            total = t
                .num_elements()?
                .checked_mul(t.dtype().size())
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or_else(|| overflow("AffineQuantized::nbytes", "byte count"))?;
        }
        Ok(total)
    }

    /// The three tensors, `(packed, scales, biases)`.
    pub fn into_parts(self) -> (Tensor, Tensor, Tensor) {
        (self.packed, self.scales, self.biases)
    }

    /// Make the weight resident where `backend` computes, once: the owner of the placement a
    /// resident quantised base needs ([`PlacedAffine`]).
    ///
    /// On the CPU backend the host tensors are kept as they are. On any other backend each
    /// part is uploaded and `self`'s host copies are dropped, so no host copy of a placed
    /// weight survives. The room for all three parts is checked on `backend`'s budget
    /// ([`Budget::check_room`]) before the first upload, so a refusal leaves nothing uploaded.
    /// A part the backend returns that is not resident on it is [`OjasError::Placement`].
    /// The parts were validated by [`AffineQuantized::from_parts`] on the host, so a placed
    /// weight has the shapes, dtypes and finite scales and biases the dequantiser relies on.
    pub fn place<B: Backend + ?Sized>(self, backend: &B) -> Result<PlacedAffine, OjasError> {
        const OP: &str = "AffineQuantized::place";
        let id = backend.id();
        let (packed, scales, biases) = if id == BackendId::Cpu {
            (self.packed, self.scales, self.biases)
        } else {
            let bytes = self.nbytes()?;
            backend.budget().check_room(bytes as u64)?;
            let up = |t: &Tensor| -> Result<Tensor, OjasError> {
                let placed = backend.upload(t)?;
                if placed.device() != Some(id) {
                    return Err(OjasError::Placement {
                        op: OP,
                        expected: Some(id),
                        found: placed.device(),
                    });
                }
                Ok(placed)
            };
            (up(&self.packed)?, up(&self.scales)?, up(&self.biases)?)
        };
        Ok(PlacedAffine {
            backend: id,
            spec: self.spec,
            rows: self.rows,
            cols: self.cols,
            packed,
            scales,
            biases,
        })
    }
}

/// An affine-quantised `[rows, cols]` weight resident where one backend computes: the packed
/// codes and the bf16 scales and biases, each a tensor on that backend (host tensors for the
/// CPU backend).
///
/// The only constructor is [`AffineQuantized::place`], so every value was validated on the host
/// first and uploaded exactly once. [`AffineQuantized::from_parts`] refuses device tensors, so a
/// placed weight needs a type of its own. Cloning is cheap: the tensors are shared. The weight is
/// never held dequantised; a `linear_q` over it dequantises to a bf16 `[rows, cols]` transient
/// each time it runs (`ojas_autograd::Tape::linear_q`).
#[derive(Clone, Debug)]
pub struct PlacedAffine {
    backend: BackendId,
    spec: AffineSpec,
    rows: usize,
    cols: usize,
    packed: Tensor,
    scales: Tensor,
    biases: Tensor,
}

impl PlacedAffine {
    /// The backend whose memory holds the parts.
    pub fn backend(&self) -> BackendId {
        self.backend
    }

    /// Executes or returns spec.
    pub fn spec(&self) -> AffineSpec {
        self.spec
    }

    /// Output features of a linear over this weight.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Input features of a linear over this weight.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// `U32 [rows, cols * bits / 32]`.
    pub fn packed(&self) -> &Tensor {
        &self.packed
    }

    /// `Bf16 [rows, cols / group_size]`.
    pub fn scales(&self) -> &Tensor {
        &self.scales
    }

    /// `Bf16 [rows, cols / group_size]`.
    pub fn biases(&self) -> &Tensor {
        &self.biases
    }

    /// Bytes the three parts hold: what stays resident, never the dequantised weight.
    pub fn nbytes(&self) -> Result<usize, OjasError> {
        let mut total = 0usize;
        for t in [&self.packed, &self.scales, &self.biases] {
            total = t
                .num_elements()?
                .checked_mul(t.dtype().size())
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or_else(|| overflow("PlacedAffine::nbytes", "byte count"))?;
        }
        Ok(total)
    }

    /// The bytes of the bf16 `[rows, cols]` transient a dequantisation of this weight makes.
    pub fn dequantised_bytes(&self) -> Result<usize, OjasError> {
        self.rows
            .checked_mul(self.cols)
            .and_then(|n| n.checked_mul(DType::Bf16.size()))
            .ok_or_else(|| overflow("PlacedAffine::dequantised_bytes", "rows * cols * 2 bytes"))
    }

    /// The shape check every `linear_q` runs before any dispatch: `x` (the input's shape) is
    /// rank 2 or more (a rank-1 input is refused, so the check never depends on what a backend's
    /// linear does with one) and its last extent is this weight's input width, `cols`. A refusal
    /// is [`OjasError::Shape`] naming `op`.
    pub fn check_input(&self, op: &'static str, x: &[usize]) -> Result<(), OjasError> {
        match x.last() {
            Some(&last) if x.len() >= 2 && last == self.cols => Ok(()),
            _ => Err(OjasError::Shape {
                op,
                detail: format!(
                    "x {x:?} is not rank 2 or more ending in the quantised weight's {} input features \
                     ([{}, {}])",
                    self.cols, self.rows, self.cols
                ),
            }),
        }
    }

    /// Refuse a weight that was placed on another backend than `computes_on`, with
    /// [`OjasError::Placement`] naming `op`. Nothing is copied implicitly: a host weight handed
    /// to a GPU tape would otherwise be uploaded again for every tape (1.46 GB per sequence at
    /// 2B), and a device weight handed to a CPU tape would be read back. A weight from another
    /// device of the same backend is refused by that backend's own operand check at the first
    /// dequantisation.
    pub fn require_on(&self, op: &'static str, computes_on: BackendId) -> Result<(), OjasError> {
        if self.backend == computes_on {
            return Ok(());
        }
        Err(OjasError::Placement {
            op,
            // Host memory is `None` on both sides, as the CPU backend reports it.
            expected: (computes_on != BackendId::Cpu).then_some(computes_on),
            found: (self.backend != BackendId::Cpu).then_some(self.backend),
        })
    }
}

fn check_part(
    op: &'static str,
    name: &str,
    t: &Tensor,
    dtype: DType,
    shape: &[usize],
) -> Result<(), OjasError> {
    if t.dtype() != dtype {
        return Err(OjasError::Dtype {
            op,
            expected: dtype,
            got: t.dtype(),
        });
    }
    if t.shape() != shape {
        return Err(OjasError::Shape {
            op,
            detail: format!("{name} has shape {:?}, expected {shape:?}", t.shape()),
        });
    }
    Ok(())
}

fn bf16_is_finite(bits: u16) -> bool {
    bits & 0x7F80 != 0x7F80
}

/// Apple-GPU float behaviour: a subnormal f32 is treated as a zero of the same sign.
fn flush(x: f32) -> f32 {
    if x.is_subnormal() {
        0.0f32.copysign(x)
    } else {
        x
    }
}

/// Why one group could not be quantised.
enum GroupRefusal {
    /// `w_max - w_min` is not finite.
    RangeOverflow,
    /// A rounded code below zero (cannot happen for finite input; refused, not clamped).
    NegativeCode,
}

/// The code of one value: `min(x, n_bins)` as an integer. `x` is the rounded
/// `(w - bias) / scale`. A NaN takes `n_bins` (`f32::min` ignores it, as Metal's `min` does), and
/// `-0.0` is code 0. A strictly negative value is [`GroupRefusal::NegativeCode`].
fn code_of(x: f32, n_bins: f32) -> Result<u32, GroupRefusal> {
    let c = x.min(n_bins);
    if c < 0.0 {
        return Err(GroupRefusal::NegativeCode);
    }
    Ok(c as u32)
}

/// Quantise one group of already-flushed values; returns the unrounded f32 `(scale, bias)` and
/// writes the codes.
fn quantize_group(w: &[f32], n_bins: f32, codes: &mut [u32]) -> Result<(f32, f32), GroupRefusal> {
    let mut w_min = BF16_MAX;
    let mut w_max = 0.0f32;
    for &x in w {
        w_min = w_min.min(x);
        w_max = w_max.max(x);
    }
    let range = w_max - w_min;
    if !range.is_finite() {
        return Err(GroupRefusal::RangeOverflow);
    }
    let mut scale = (range / n_bins).max(SCALE_FLOOR);
    let side = w_min.abs() > w_max.abs();
    if !side {
        scale = -scale;
    }
    let edge = if side { w_min } else { w_max };
    let q0 = (edge / scale).round();
    let at_zero = q0 == 0.0;
    if !at_zero {
        scale = edge / q0;
    }
    let bias = if at_zero { 0.0 } else { edge };
    for (code, &x) in codes.iter_mut().zip(w) {
        *code = code_of(((x - bias) / scale).round(), n_bins)?;
    }
    Ok((scale, bias))
}

/// Quantise a bf16 weight `[rows, cols]` exactly as `mx.quantize(w, group_size=64, bits,
/// stream=mx.gpu)` does.
///
/// `weight` is `Bf16`, or `F32` with every value exactly representable in bf16 (the definition of
/// "MLX-exact" is for bf16 input; any other `F32` is [`OjasError::OutOfRange`]). Refusals, all
/// before anything is allocated except the range overflow, which is found while quantising and
/// releases what was charged: a dtype other than `Bf16`/`F32` is [`OjasError::Dtype`]; rank not 2,
/// zero rows or cols, or cols not a multiple of the group size is [`OjasError::Shape`]; a NaN or
/// infinity is [`OjasError::NonFinite`]; a group whose `w_max - w_min` overflows f32 is
/// [`OjasError::OutOfRange`]. The three outputs are charged to `budget` before they are
/// allocated, and a charge that does not fit is [`OjasError::CapacityExceeded`] with nothing left
/// charged.
pub fn quantize_affine(
    weight: &Tensor,
    spec: AffineSpec,
    budget: &Budget,
) -> Result<AffineQuantized, OjasError> {
    const OP: &str = "quantize_affine";
    let shape = weight.shape();
    let [rows, cols] = *shape else {
        return Err(OjasError::Shape {
            op: OP,
            detail: format!("weight must be 2-D, got shape {shape:?}"),
        });
    };
    let src = match weight.dtype() {
        DType::Bf16 => Source::Bf16(weight.bf16_slice()?),
        DType::F32 => Source::F32(weight.f32_slice()?),
        got => {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::Bf16,
                got,
            })
        }
    };
    let AffineGeometry { groups, words } = spec.geometry(OP, rows, cols)?;
    src.validate()?;

    let packed_len = rows * words;
    let mut packed = Scratch::<u32>::try_alloc(packed_len, budget)?;
    let mut scales = Tensor::zeros(&[rows, groups], DType::Bf16, budget)?;
    let mut biases = Tensor::zeros(&[rows, groups], DType::Bf16, budget)?;
    {
        let scale_bits = scales.bf16_slice_mut()?;
        let bias_bits = biases.bf16_slice_mut()?;
        let n_bins = spec.bits.max_code() as f32;
        let per_word = spec.bits.codes_per_word();
        let lane_bits = spec.bits.bits();
        let wpg = spec.words_per_group();
        let gs = spec.group_size();
        let mut w = vec![0.0f32; gs];
        let mut codes = vec![0u32; gs];
        for (g, out) in packed.as_mut_slice().chunks_exact_mut(wpg).enumerate() {
            src.load_group(g * gs, &mut w);
            let (scale, bias) = match quantize_group(&w, n_bins, &mut codes) {
                Ok(sb) => sb,
                Err(GroupRefusal::RangeOverflow) => {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!(
                        "row {}, group {}: the value range overflows f32, there is no finite scale",
                        g / groups,
                        g % groups
                    ),
                    })
                }
                Err(GroupRefusal::NegativeCode) => {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!(
                            "row {}, group {}: a rounded code is negative",
                            g / groups,
                            g % groups
                        ),
                    })
                }
            };
            scale_bits[g] = f32_to_bf16(scale);
            bias_bits[g] = f32_to_bf16(bias);
            for (word, lanes) in out.iter_mut().zip(codes.chunks_exact(per_word)) {
                *word = lanes
                    .iter()
                    .enumerate()
                    .fold(0u32, |acc, (i, &c)| acc | (c << (lane_bits * i as u32)));
            }
        }
    }
    let packed = Tensor::from_scratch(packed, &[rows, words])?;
    AffineQuantized::from_parts(spec, rows, cols, packed, scales, biases)
}

/// The weight values of one `quantize_affine` call, read as f32.
enum Source<'a> {
    Bf16(&'a [u16]),
    F32(&'a [f32]),
}

impl Source<'_> {
    /// Refuse a non-finite value, then an `F32` value that is not bf16-exact.
    fn validate(&self) -> Result<(), OjasError> {
        const OP: &str = "quantize_affine";
        match self {
            Source::Bf16(bits) => {
                if bits.iter().any(|&b| !bf16_is_finite(b)) {
                    return Err(OjasError::NonFinite { op: OP });
                }
            }
            Source::F32(values) => {
                if values.iter().any(|v| !v.is_finite()) {
                    return Err(OjasError::NonFinite { op: OP });
                }
                if let Some(i) = values.iter().position(|v| v.to_bits() & 0xFFFF != 0) {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!(
                            "F32 value {} at index {i} is not exactly representable in bf16; \
                             MLX-exact quantisation is defined for bf16 input",
                            values[i]
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Copy `out.len()` values starting at element `start` into `out`, flushing subnormals.
    fn load_group(&self, start: usize, out: &mut [f32]) {
        let len = out.len();
        match self {
            Source::Bf16(bits) => {
                for (o, &b) in out.iter_mut().zip(&bits[start..start + len]) {
                    *o = flush(bf16_to_f32(b));
                }
            }
            Source::F32(values) => {
                for (o, &v) in out.iter_mut().zip(&values[start..start + len]) {
                    *o = flush(v);
                }
            }
        }
    }
}

/// Dequantise to bf16 `[rows, cols]` exactly as `mx.dequantize(..., stream=mx.gpu)` does:
/// `bf16(flush(fma(flush(scale), code, flush(bias))))`, one rounding.
///
/// The multiply-add is fused (`f32::mul_add`, a correctly rounded fma on every target). The
/// product `scale * code` is exact in f32, so fused and unfused agree except where the unfused
/// product overflows: scale `2^125`, code 8, bias `-bf16::MAX` is `inf` unfused and finite fused,
/// and mlx returns the finite value (checked against `mx.dequantize(stream=mx.gpu)`). The
/// two-rounding form `bf16(bf16(scale * code) + bias)` is not what mlx computes. The output is charged to `budget`
/// before it is allocated. A weight that would round to a bf16 infinity (stored parts whose
/// affine map overflows) is [`OjasError::NonFinite`]: no valid weight is infinite, and the
/// refusal is loud rather than a poisoned base.
pub fn dequantize_affine_bf16(q: &AffineQuantized, budget: &Budget) -> Result<Tensor, OjasError> {
    const OP: &str = "dequantize_affine_bf16";
    let packed = q.packed.u32_slice()?;
    let scales = q.scales.bf16_slice()?;
    let biases = q.biases.bf16_slice()?;
    let mut out = Tensor::zeros(&[q.rows, q.cols], DType::Bf16, budget)?;
    expand(OP, q.spec, packed, scales, biases, out.bf16_slice_mut()?)?;
    Ok(out)
}

/// [`dequantize_affine_bf16`] on three loose tensors: the host implementation of
/// [`BackendModule::dequant_affine_bf16`](crate::BackendModule::dequant_affine_bf16), under the
/// op name `"dequant_affine_bf16"` every backend reports.
///
/// The operands are checked by [`dequant_affine_bf16_dims`](crate::shapes::dequant_affine_bf16_dims)
/// first, then read through the host slice accessors (a device-resident or non-contiguous operand
/// is refused by them, before anything is charged). The `[rows, cols]` bf16 output is charged to
/// `budget` before it is written. The inputs are not scanned: a non-finite scale or bias makes
/// every output of its group non-finite, and so does a finite pair whose affine map overflows, so
/// the check stays on the output, as the device's fault word does.
pub fn dequantize_affine_bf16_tensors(
    packed: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    spec: AffineSpec,
    budget: &Budget,
) -> Result<Tensor, OjasError> {
    const OP: &str = "dequant_affine_bf16";
    let dims = crate::shapes::dequant_affine_bf16_dims(packed, scales, biases, spec)?;
    let (packed, scales, biases) = (
        packed.u32_slice()?,
        scales.bf16_slice()?,
        biases.bf16_slice()?,
    );
    let mut out = Tensor::zeros(&[dims.rows, dims.cols], DType::Bf16, budget)?;
    expand(OP, spec, packed, scales, biases, out.bf16_slice_mut()?)?;
    Ok(out)
}

/// The one dequantisation loop. `packed` is `rows * words` words, `scales` and `biases` are
/// `rows * groups` values, and `dst` is `rows * cols` values; the callers validated the geometry,
/// so a group of `words_per_group` words always pairs with a whole group of `dst`. Any output that
/// is not a finite bf16 is [`OjasError::NonFinite`] under `op`.
fn expand(
    op: &'static str,
    spec: AffineSpec,
    packed: &[u32],
    scales: &[u16],
    biases: &[u16],
    dst: &mut [u16],
) -> Result<(), OjasError> {
    let per_word = spec.bits.codes_per_word();
    let lane_bits = spec.bits.bits();
    let mask = spec.bits.max_code();
    let wpg = spec.words_per_group();
    let gs = spec.group_size();
    for (g, (words, values)) in packed
        .chunks_exact(wpg)
        .zip(dst.chunks_exact_mut(gs))
        .enumerate()
    {
        let scale = flush(bf16_to_f32(scales[g]));
        let bias = flush(bf16_to_f32(biases[g]));
        for (word, lanes) in words.iter().zip(values.chunks_exact_mut(per_word)) {
            for (i, v) in lanes.iter_mut().enumerate() {
                let code = ((word >> (lane_bits * i as u32)) & mask) as f32;
                let r = flush(scale.mul_add(code, bias));
                if !r.is_finite() {
                    return Err(OjasError::NonFinite { op });
                }
                let bits = f32_to_bf16(r);
                if !bf16_is_finite(bits) {
                    return Err(OjasError::NonFinite { op });
                }
                *v = bits;
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------------- FP8 E4M3FN weights ---

/// Group-size specification for FP8 E4M3FN block-scaled weights.
///
/// Each group of `group_size` consecutive elements along a row shares one `Bf16` scale,
/// and each element is stored as an OCP FP8 E4M3FN byte (`DType::Fp8E4M3`).
/// Dequantised value: `bf16(flush(fp8_e4m3_to_f32(code) * flush(bf16_to_f32(scale))))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fp8Spec {
    group_size: usize,
}

impl Fp8Spec {
    /// A spec for `group_size` in [`AFFINE_GROUP_SIZES`] (`32`, `64`, `128`, or `256`).
    pub fn new(group_size: usize) -> Result<Self, OjasError> {
        if !AFFINE_GROUP_SIZES.contains(&group_size) {
            return Err(OjasError::OutOfRange {
                op: "Fp8Spec::new",
                detail: format!(
                    "FP8 group size {group_size} is not supported (expected one of {AFFINE_GROUP_SIZES:?})"
                ),
            });
        }
        Ok(Self { group_size })
    }

    /// Default FP8 group size (64).
    pub fn g64() -> Self {
        Self {
            group_size: AFFINE_GROUP_SIZE,
        }
    }

    /// Number of elements per quantisation group.
    pub fn group_size(&self) -> usize {
        self.group_size
    }

    /// Checked `[rows, cols]` geometry of an FP8 quantised matrix.
    pub fn geometry(
        &self,
        op: &'static str,
        rows: usize,
        cols: usize,
    ) -> Result<Fp8Geometry, OjasError> {
        if rows == 0 || cols == 0 {
            return Err(OjasError::Shape {
                op,
                detail: format!("an empty matrix [{rows}, {cols}] cannot be quantised"),
            });
        }
        if !cols.is_multiple_of(self.group_size) {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "cols {cols} is not a multiple of the FP8 group size {}",
                    self.group_size
                ),
            });
        }
        let groups = cols / self.group_size;
        let elems = rows
            .checked_mul(cols)
            .ok_or_else(|| overflow(op, "rows * cols"))?;
        elems
            .checked_mul(DType::Bf16.size())
            .ok_or_else(|| overflow(op, "rows * cols * 2 bytes"))?;
        rows.checked_mul(groups)
            .and_then(|n| n.checked_mul(DType::Bf16.size()))
            .ok_or_else(|| overflow(op, "rows * groups * 2 bytes"))?;
        Ok(Fp8Geometry { groups })
    }
}

/// Per-row group count of a checked FP8 quantised matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8Geometry {
    /// Number of quantisation groups per row.
    pub groups: usize,
}

/// An FP8 E4M3FN block-scaled `[rows, cols]` matrix: `Fp8E4m3` codes plus `Bf16` scales.
#[derive(Clone, Debug)]
pub struct Fp8Quantized {
    spec: Fp8Spec,
    rows: usize,
    cols: usize,
    data: Tensor,
    scales: Tensor,
}

impl Fp8Quantized {
    /// Validate stored parts: `data` is `Fp8E4m3 [rows, cols]` (all finite), `scales` is
    /// `Bf16 [rows, cols / group_size]` (all finite).
    pub fn from_parts(
        spec: Fp8Spec,
        rows: usize,
        cols: usize,
        data: Tensor,
        scales: Tensor,
    ) -> Result<Self, OjasError> {
        const OP: &str = "Fp8Quantized::from_parts";
        let Fp8Geometry { groups } = spec.geometry(OP, rows, cols)?;
        check_part(OP, "data", &data, DType::Fp8E4M3, &[rows, cols])?;
        check_part(OP, "scales", &scales, DType::Bf16, &[rows, groups])?;
        if data
            .fp8_slice()?
            .iter()
            .any(|&b| !crate::fp8::fp8_e4m3_is_finite(b))
        {
            return Err(OjasError::NonFinite { op: OP });
        }
        if scales.bf16_slice()?.iter().any(|&b| !bf16_is_finite(b)) {
            return Err(OjasError::NonFinite { op: OP });
        }
        Ok(Self {
            spec,
            rows,
            cols,
            data,
            scales,
        })
    }

    /// Quantisation specification.
    pub fn spec(&self) -> Fp8Spec {
        self.spec
    }

    /// Number of rows in the matrix.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns in the matrix.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Quantised `Fp8E4m3` codes tensor `[rows, cols]`.
    pub fn data(&self) -> &Tensor {
        &self.data
    }

    /// Per-group `Bf16` scale tensor `[rows, cols / group_size]`.
    pub fn scales(&self) -> &Tensor {
        &self.scales
    }

    /// Total byte footprint of the quantised codes and scales.
    pub fn nbytes(&self) -> Result<usize, OjasError> {
        let d = self.data.num_elements()?;
        let s = self
            .scales
            .num_elements()?
            .checked_mul(DType::Bf16.size())
            .ok_or_else(|| overflow("Fp8Quantized::nbytes", "scales bytes"))?;
        d.checked_add(s)
            .ok_or_else(|| overflow("Fp8Quantized::nbytes", "total bytes"))
    }

    /// Consume the wrapper and return `(data, scales)`.
    pub fn into_parts(self) -> (Tensor, Tensor) {
        (self.data, self.scales)
    }

    /// Upload the FP8 weight to `backend` (or keep on host for CPU).
    pub fn place<B: Backend + ?Sized>(self, backend: &B) -> Result<PlacedFp8, OjasError> {
        const OP: &str = "Fp8Quantized::place";
        let id = backend.id();
        let (data, scales) = if id == BackendId::Cpu {
            (self.data, self.scales)
        } else {
            let bytes = self.nbytes()?;
            backend.budget().check_room(bytes as u64)?;
            let up = |t: &Tensor| -> Result<Tensor, OjasError> {
                let placed = backend.upload(t)?;
                if placed.device() != Some(id) {
                    return Err(OjasError::Placement {
                        op: OP,
                        expected: Some(id),
                        found: placed.device(),
                    });
                }
                Ok(placed)
            };
            (up(&self.data)?, up(&self.scales)?)
        };
        Ok(PlacedFp8 {
            backend: id,
            spec: self.spec,
            rows: self.rows,
            cols: self.cols,
            data,
            scales,
        })
    }
}

/// An FP8 E4M3FN weight resident on one backend.
#[derive(Clone, Debug)]
pub struct PlacedFp8 {
    backend: BackendId,
    spec: Fp8Spec,
    rows: usize,
    cols: usize,
    data: Tensor,
    scales: Tensor,
}

impl PlacedFp8 {
    /// Backend on which the weight is resident.
    pub fn backend(&self) -> BackendId {
        self.backend
    }

    /// Quantisation specification.
    pub fn spec(&self) -> Fp8Spec {
        self.spec
    }

    /// Number of rows in the matrix.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns in the matrix.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Device-resident `Fp8E4m3` codes tensor `[rows, cols]`.
    pub fn data(&self) -> &Tensor {
        &self.data
    }

    /// Device-resident `Bf16` scale tensor `[rows, cols / group_size]`.
    pub fn scales(&self) -> &Tensor {
        &self.scales
    }
}

/// Quantise a 2-D `F32` or `Bf16` weight `[rows, cols]` to block-scaled OCP FP8 E4M3FN.
///
/// For each group of `spec.group_size()` values, `scale = max(|w|) / 448.0` (floored at `1e-7`,
/// rounded to bf16), and each element is encoded as `f32_to_fp8_e4m3(w / bf16_to_f32(scale))`.
pub fn quantize_fp8_e4m3(
    weight: &Tensor,
    spec: Fp8Spec,
    budget: &Budget,
) -> Result<Fp8Quantized, OjasError> {
    const OP: &str = "quantize_fp8_e4m3";
    let shape = weight.shape();
    let [rows, cols] = *shape else {
        return Err(OjasError::Shape {
            op: OP,
            detail: format!("weight must be 2-D, got shape {shape:?}"),
        });
    };
    let Fp8Geometry { groups } = spec.geometry(OP, rows, cols)?;
    let vals: Vec<f32> = match weight.dtype() {
        DType::Bf16 => {
            let s = weight.bf16_slice()?;
            if s.iter().any(|&b| !bf16_is_finite(b)) {
                return Err(OjasError::NonFinite { op: OP });
            }
            s.iter().map(|&b| flush(bf16_to_f32(b))).collect()
        }
        DType::F32 => {
            let s = weight.f32_slice()?;
            if s.iter().any(|v| !v.is_finite()) {
                return Err(OjasError::NonFinite { op: OP });
            }
            s.iter().map(|&v| flush(v)).collect()
        }
        got => {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::Bf16,
                got,
            })
        }
    };
    let mut data = Tensor::zeros(&[rows, cols], DType::Fp8E4M3, budget)?;
    let mut scales = Tensor::zeros(&[rows, groups], DType::Bf16, budget)?;
    {
        let dst = data.fp8_slice_mut()?;
        let scale_bits = scales.bf16_slice_mut()?;
        let gs = spec.group_size();
        for (g, (src_grp, dst_grp)) in vals
            .chunks_exact(gs)
            .zip(dst.chunks_exact_mut(gs))
            .enumerate()
        {
            let amax = src_grp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let raw_scale = (amax / crate::fp8::FP8_E4M3_MAX).max(SCALE_FLOOR);
            let sb = f32_to_bf16(raw_scale);
            let eff_scale = flush(bf16_to_f32(sb));
            scale_bits[g] = sb;
            for (out_b, &v) in dst_grp.iter_mut().zip(src_grp) {
                *out_b = crate::fp8::f32_to_fp8_e4m3(v / eff_scale);
            }
        }
    }
    Fp8Quantized::from_parts(spec, rows, cols, data, scales)
}

/// Dequantise an [`Fp8Quantized`] weight to `Bf16 [rows, cols]`.
pub fn dequantize_fp8_bf16(q: &Fp8Quantized, budget: &Budget) -> Result<Tensor, OjasError> {
    dequantize_fp8_bf16_tensors(&q.data, &q.scales, q.spec, budget)
}

/// Host reference implementation of [`crate::BackendModule::dequant_fp8_bf16`].
///
/// Each element is `bf16(flush(fp8_e4m3_to_f32(data[i]) * flush(bf16_to_f32(scales[i / gs]))))`.
/// Any NaN code, non-finite scale, or overflowing product is [`OjasError::NonFinite`].
pub fn dequantize_fp8_bf16_tensors(
    data: &Tensor,
    scales: &Tensor,
    spec: Fp8Spec,
    budget: &Budget,
) -> Result<Tensor, OjasError> {
    const OP: &str = "dequant_fp8_bf16";
    let dims = crate::shapes::dequant_fp8_bf16_dims(data, scales, spec)?;
    let codes = data.fp8_slice()?;
    let scale_bits = scales.bf16_slice()?;
    let mut out = Tensor::zeros(&[dims.rows, dims.cols], DType::Bf16, budget)?;
    let dst = out.bf16_slice_mut()?;
    let gs = spec.group_size();
    for (g, (src_grp, dst_grp)) in codes
        .chunks_exact(gs)
        .zip(dst.chunks_exact_mut(gs))
        .enumerate()
    {
        let scale = flush(bf16_to_f32(scale_bits[g]));
        if !scale.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        for (o, &code) in dst_grp.iter_mut().zip(src_grp) {
            if !crate::fp8::fp8_e4m3_is_finite(code) {
                return Err(OjasError::NonFinite { op: OP });
            }
            let r = flush(crate::fp8::fp8_e4m3_to_f32(code) * scale);
            if !r.is_finite() {
                return Err(OjasError::NonFinite { op: OP });
            }
            let bits = f32_to_bf16(r);
            if !bf16_is_finite(bits) {
                return Err(OjasError::NonFinite { op: OP });
            }
            *o = bits;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Unified QuantScheme: MLX Affine (g=32/64/128), GGUF K-quant (Q4_K, Q6_K),
// and symmetric per-channel Int8.
// ---------------------------------------------------------------------------

/// Unified block-quantization scheme supported across `ojas` backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantScheme {
    /// MLX-style asymmetric affine group quantization (`Q4` or `Q8`, group size 32, 64, or 128).
    Affine(AffineSpec),
    /// GGUF 4-bit K-quant super-blocks (`QK_K = 256` elements, 144 bytes per block).
    GgufQ4K,
    /// GGUF 6-bit K-quant super-blocks (`QK_K = 256` elements, 210 bytes per block).
    GgufQ6K,
    /// Symmetric per-channel signed 8-bit integer quantization (one `F32` scale per output row,
    /// 4 `i8` codes packed little-endian per `u32` word).
    Int8PerChannel,
}

impl QuantScheme {
    /// Required column alignment (`cols % col_alignment() == 0`) for this scheme.
    pub const fn col_alignment(self) -> usize {
        match self {
            QuantScheme::Affine(spec) => spec.group_size,
            QuantScheme::GgufQ4K | QuantScheme::GgufQ6K => QK_K,
            QuantScheme::Int8PerChannel => 1,
        }
    }

    /// Number of `U32` words per row in the `packed` tensor for a matrix with `cols` columns.
    pub fn packed_words_per_row(self, op: &'static str, cols: usize) -> Result<usize, OjasError> {
        if cols == 0 {
            return Err(OjasError::Shape {
                op,
                detail: "cols must be non-zero".to_string(),
            });
        }
        let align = self.col_alignment();
        if !cols.is_multiple_of(align) {
            return Err(OjasError::Shape {
                op,
                detail: format!("cols {cols} is not a multiple of {align} for {self:?}"),
            });
        }
        match self {
            QuantScheme::Affine(spec) => {
                let groups = cols / spec.group_size;
                groups
                    .checked_mul(spec.words_per_group())
                    .ok_or_else(|| overflow(op, "affine packed words per row"))
            }
            QuantScheme::GgufQ4K => {
                let blocks = cols / QK_K;
                blocks
                    .checked_mul(Q4_K_BLOCK_BYTES / 4)
                    .ok_or_else(|| overflow(op, "q4_k packed words per row"))
            }
            QuantScheme::GgufQ6K => {
                let blocks = cols / QK_K;
                let bytes = blocks
                    .checked_mul(Q6_K_BLOCK_BYTES)
                    .ok_or_else(|| overflow(op, "q6_k block bytes per row"))?;
                Ok(bytes.div_ceil(4))
            }
            QuantScheme::Int8PerChannel => Ok(cols.div_ceil(4)),
        }
    }
}

/// Exact IEEE-754 binary16 (f16) to f32 conversion.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(sign | (e << 23) | (m << 13))
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
        }
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
    }
}

/// IEEE-754 f32 to binary16 (f16) round-to-nearest-even conversion.
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00
        };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32;
        let m = 0x0080_0000 | mant;
        let round_bit = 1u32 << (shift + 12);
        let half = (m >> (shift + 13)) as u16;
        let rem = m & ((1u32 << (shift + 13)) - 1);
        let inc = if rem > round_bit || (rem == round_bit && (half & 1) != 0) {
            1
        } else {
            0
        };
        return sign | (half + inc);
    }
    let half_exp = ((unbiased + 15) as u16) << 10;
    let half_mant = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    let inc = if rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0) {
        1
    } else {
        0
    };
    let out = half_exp.wrapping_add(half_mant).wrapping_add(inc);
    sign | out
}

/// Unpack the 6-bit scale and min for sub-block `j` (`0..8`) of a GGUF `Q4_K` super-block.
#[inline]
pub fn q4_k_scale_min(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

/// Dequantize a single 144-byte GGUF `Q4_K` super-block into 256 `f32` values.
///
/// Follows the canonical ggml `dequantize_row_q4_K` bit layout exactly.
pub fn dequantize_q4_k_block(
    block: &[u8; Q4_K_BLOCK_BYTES],
    out: &mut [f32; QK_K],
) -> Result<(), OjasError> {
    const OP: &str = "dequantize_q4_k_block";
    let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
    if !d.is_finite() || !dmin.is_finite() {
        return Err(OjasError::NonFinite { op: OP });
    }
    let scales: &[u8; 12] = block[4..16].try_into().unwrap();
    let qs = &block[16..144];
    let mut is = 0usize;
    let mut q_off = 0usize;
    let mut y_off = 0usize;
    for _ in 0..4 {
        let (sc0, m0) = q4_k_scale_min(is, scales);
        let d1 = d * (sc0 as f32);
        let m1 = dmin * (m0 as f32);
        let (sc1, m1_raw) = q4_k_scale_min(is + 1, scales);
        let d2 = d * (sc1 as f32);
        let m2 = dmin * (m1_raw as f32);
        for l in 0..32 {
            out[y_off + l] = d1 * ((qs[q_off + l] & 0x0F) as f32) - m1;
        }
        for l in 0..32 {
            out[y_off + 32 + l] = d2 * ((qs[q_off + l] >> 4) as f32) - m2;
        }
        q_off += 32;
        y_off += 64;
        is += 2;
    }
    Ok(())
}

/// Quantize 256 finite `f32` values into a canonical 144-byte GGUF `Q4_K` super-block.
pub fn quantize_q4_k_block(src: &[f32; QK_K]) -> Result<[u8; Q4_K_BLOCK_BYTES], OjasError> {
    const OP: &str = "quantize_q4_k_block";
    if !src.iter().all(|v| v.is_finite()) {
        return Err(OjasError::NonFinite { op: OP });
    }
    let mut sub_scales = [0.0f32; 8];
    let mut sub_mins = [0.0f32; 8];
    let mut max_scale = 0.0f32;
    let mut max_min = 0.0f32;
    for j in 0..8 {
        let slice = &src[j * 32..(j + 1) * 32];
        let mut mn = 0.0f32;
        let mut mx = 0.0f32;
        for &v in slice {
            mn = mn.min(v);
            mx = mx.max(v);
        }
        let min_val = -mn;
        let sc = (mx - mn) / 15.0;
        sub_scales[j] = sc;
        sub_mins[j] = min_val;
        max_scale = max_scale.max(sc);
        max_min = max_min.max(min_val);
    }
    let d = if max_scale > 0.0 {
        max_scale / 63.0
    } else {
        0.0
    };
    let dmin = if max_min > 0.0 { max_min / 63.0 } else { 0.0 };
    let d_f16 = f32_to_f16_bits(d);
    let dmin_f16 = f32_to_f16_bits(dmin);
    let d_eff = f16_bits_to_f32(d_f16);
    let dmin_eff = f16_bits_to_f32(dmin_f16);

    let mut q_scales = [0u8; 8];
    let mut q_mins = [0u8; 8];
    for j in 0..8 {
        q_scales[j] = if d_eff > 0.0 {
            (sub_scales[j] / d_eff).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
        q_mins[j] = if dmin_eff > 0.0 {
            (sub_mins[j] / dmin_eff).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
    }

    let mut scales_packed = [0u8; 12];
    for j in 0..4 {
        scales_packed[j] = q_scales[j] & 63;
        scales_packed[j + 4] = q_mins[j] & 63;
    }
    for j in 4..8 {
        scales_packed[j + 4] = (q_scales[j] & 0x0F) | ((q_mins[j] & 0x0F) << 4);
        scales_packed[j - 4] |= (q_scales[j] >> 4) << 6;
        scales_packed[j] |= (q_mins[j] >> 4) << 6;
    }

    let mut block = [0u8; Q4_K_BLOCK_BYTES];
    block[0..2].copy_from_slice(&d_f16.to_le_bytes());
    block[2..4].copy_from_slice(&dmin_f16.to_le_bytes());
    block[4..16].copy_from_slice(&scales_packed);

    let qs = &mut block[16..144];
    for group in 0..4 {
        let j0 = group * 2;
        let j1 = j0 + 1;
        let d0 = d_eff * (q_scales[j0] as f32);
        let m0 = dmin_eff * (q_mins[j0] as f32);
        let d1 = d_eff * (q_scales[j1] as f32);
        let m1 = dmin_eff * (q_mins[j1] as f32);
        for l in 0..32 {
            let v0 = src[group * 64 + l];
            let q0 = if d0 > 0.0 {
                ((v0 + m0) / d0).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            let v1 = src[group * 64 + 32 + l];
            let q1 = if d1 > 0.0 {
                ((v1 + m1) / d1).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            qs[group * 32 + l] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }
    Ok(block)
}

/// Dequantize a single 210-byte GGUF `Q6_K` super-block into 256 `f32` values.
///
/// Follows the canonical ggml `dequantize_row_q6_K` bit layout exactly.
pub fn dequantize_q6_k_block(
    block: &[u8; Q6_K_BLOCK_BYTES],
    out: &mut [f32; QK_K],
) -> Result<(), OjasError> {
    const OP: &str = "dequantize_q6_k_block";
    let ql = &block[0..128];
    let qh = &block[128..192];
    let sc = &block[192..208];
    let d = f16_bits_to_f32(u16::from_le_bytes([block[208], block[209]]));
    if !d.is_finite() {
        return Err(OjasError::NonFinite { op: OP });
    }
    for n in 0..2 {
        let ql_base = n * 64;
        let qh_base = n * 32;
        let sc_base = n * 8;
        let y_base = n * 128;
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[ql_base + l] & 0x0F) | ((qh[qh_base + l] & 3) << 4)) as i8 - 32;
            let q2 =
                ((ql[ql_base + l + 32] & 0x0F) | (((qh[qh_base + l] >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((ql[ql_base + l] >> 4) | (((qh[qh_base + l] >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((ql[ql_base + l + 32] >> 4) | (((qh[qh_base + l] >> 6) & 3) << 4)) as i8 - 32;
            out[y_base + l] = d * (sc[sc_base + is] as i8 as f32) * (q1 as f32);
            out[y_base + l + 32] = d * (sc[sc_base + is + 2] as i8 as f32) * (q2 as f32);
            out[y_base + l + 64] = d * (sc[sc_base + is + 4] as i8 as f32) * (q3 as f32);
            out[y_base + l + 96] = d * (sc[sc_base + is + 6] as i8 as f32) * (q4 as f32);
        }
    }
    Ok(())
}

/// Quantize 256 finite `f32` values into a canonical 210-byte GGUF `Q6_K` super-block.
pub fn quantize_q6_k_block(src: &[f32; QK_K]) -> Result<[u8; Q6_K_BLOCK_BYTES], OjasError> {
    const OP: &str = "quantize_q6_k_block";
    if !src.iter().all(|v| v.is_finite()) {
        return Err(OjasError::NonFinite { op: OP });
    }
    let mut sub_scales = [0.0f32; 16];
    let mut max_sub = 0.0f32;
    for s in 0..16 {
        let mut m = 0.0f32;
        for &v in &src[s * 16..(s + 1) * 16] {
            m = m.max(v.abs());
        }
        let sc = m / 31.0;
        sub_scales[s] = sc;
        max_sub = max_sub.max(sc);
    }
    let d = if max_sub > 0.0 { max_sub / 127.0 } else { 0.0 };
    let d_f16 = f32_to_f16_bits(d);
    let d_eff = f16_bits_to_f32(d_f16);

    let mut q_sc = [0i8; 16];
    let mut q_vals = [0u8; QK_K];
    for s in 0..16 {
        let sc_i8 = if d_eff > 0.0 {
            (sub_scales[s] / d_eff).round().clamp(1.0, 127.0) as i8
        } else {
            0
        };
        q_sc[s] = sc_i8;
        let eff = d_eff * (sc_i8 as f32);
        for k in 0..16 {
            let v = src[s * 16 + k];
            let q = if eff > 0.0 {
                (v / eff).round().clamp(-32.0, 31.0) as i32
            } else {
                0
            };
            q_vals[s * 16 + k] = (q + 32) as u8;
        }
    }

    let mut block = [0u8; Q6_K_BLOCK_BYTES];
    for n in 0..2 {
        let ql_base = n * 64;
        let qh_base = n * 32;
        let sc_base = n * 8;
        let y_base = n * 128;
        for j in 0..8 {
            block[192 + sc_base + j] = q_sc[sc_base + j] as u8;
        }
        for l in 0..32 {
            let q1 = q_vals[y_base + l];
            let q2 = q_vals[y_base + l + 32];
            let q3 = q_vals[y_base + l + 64];
            let q4 = q_vals[y_base + l + 96];
            block[ql_base + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
            block[ql_base + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
            block[128 + qh_base + l] = ((q1 >> 4) & 3)
                | (((q2 >> 4) & 3) << 2)
                | (((q3 >> 4) & 3) << 4)
                | (((q4 >> 4) & 3) << 6);
        }
    }
    block[208..210].copy_from_slice(&d_f16.to_le_bytes());
    Ok(block)
}

/// Unified host-side quantized `[rows, cols]` weight matrix covering all [`QuantScheme`] formats.
#[derive(Clone, Debug)]
pub struct QuantizedWeight {
    scheme: QuantScheme,
    rows: usize,
    cols: usize,
    packed: Tensor,
    scales: Option<Tensor>,
    biases: Option<Tensor>,
}

impl QuantizedWeight {
    /// Construct and validate a [`QuantizedWeight`] from raw host tensors.
    pub fn from_parts(
        scheme: QuantScheme,
        rows: usize,
        cols: usize,
        packed: Tensor,
        scales: Option<Tensor>,
        biases: Option<Tensor>,
    ) -> Result<Self, OjasError> {
        const OP: &str = "QuantizedWeight::from_parts";
        if rows == 0 || cols == 0 {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("empty matrix [{rows}, {cols}] cannot be quantized"),
            });
        }
        let words = scheme.packed_words_per_row(OP, cols)?;
        check_part(OP, "packed", &packed, DType::U32, &[rows, words])?;
        packed.u32_slice()?;

        match scheme {
            QuantScheme::Affine(spec) => {
                let s = scales.ok_or_else(|| OjasError::Shape {
                    op: OP,
                    detail: "Affine scheme requires scales tensor".to_string(),
                })?;
                let b = biases.ok_or_else(|| OjasError::Shape {
                    op: OP,
                    detail: "Affine scheme requires biases tensor".to_string(),
                })?;
                let aq = AffineQuantized::from_parts(spec, rows, cols, packed, s, b)?;
                let (p, s, b) = aq.into_parts();
                Ok(Self {
                    scheme,
                    rows,
                    cols,
                    packed: p,
                    scales: Some(s),
                    biases: Some(b),
                })
            }
            QuantScheme::GgufQ4K | QuantScheme::GgufQ6K => {
                if scales.is_some() || biases.is_some() {
                    return Err(OjasError::Shape {
                        op: OP,
                        detail: format!(
                            "{scheme:?} embeds scales in packed blocks; scales/biases must be None"
                        ),
                    });
                }
                Ok(Self {
                    scheme,
                    rows,
                    cols,
                    packed,
                    scales: None,
                    biases: None,
                })
            }
            QuantScheme::Int8PerChannel => {
                let s = scales.ok_or_else(|| OjasError::Shape {
                    op: OP,
                    detail: "Int8PerChannel scheme requires F32 [rows] scales tensor".to_string(),
                })?;
                if biases.is_some() {
                    return Err(OjasError::Shape {
                        op: OP,
                        detail: "Int8PerChannel scheme does not take biases".to_string(),
                    });
                }
                check_part(OP, "scales", &s, DType::F32, &[rows])?;
                if s.f32_slice()?.iter().any(|v| !v.is_finite()) {
                    return Err(OjasError::NonFinite { op: OP });
                }
                Ok(Self {
                    scheme,
                    rows,
                    cols,
                    packed,
                    scales: Some(s),
                    biases: None,
                })
            }
        }
    }

    /// Wrap an existing [`AffineQuantized`] as a unified [`QuantizedWeight`].
    pub fn from_affine(q: AffineQuantized) -> Self {
        let spec = q.spec();
        let rows = q.rows();
        let cols = q.cols();
        let (packed, scales, biases) = q.into_parts();
        Self {
            scheme: QuantScheme::Affine(spec),
            rows,
            cols,
            packed,
            scales: Some(scales),
            biases: Some(biases),
        }
    }

    /// Quantize a host `F32` (or `Bf16` for `Affine`) `[rows, cols]` weight matrix under `scheme`.
    pub fn quantize(
        weight: &Tensor,
        scheme: QuantScheme,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "QuantizedWeight::quantize";
        match scheme {
            QuantScheme::Affine(spec) => {
                Ok(Self::from_affine(quantize_affine(weight, spec, budget)?))
            }
            QuantScheme::GgufQ4K => {
                let [rows, cols] = *weight.shape() else {
                    return Err(OjasError::Shape {
                        op: OP,
                        detail: format!("weight must be 2-D, got {:?}", weight.shape()),
                    });
                };
                let words = scheme.packed_words_per_row(OP, cols)?;
                let vals = weight.to_f32_vec()?;
                if !vals.iter().all(|v| v.is_finite()) {
                    return Err(OjasError::NonFinite { op: OP });
                }
                let mut packed_u32 = vec![0u32; rows * words];
                let blocks_per_row = cols / QK_K;
                for r in 0..rows {
                    for b in 0..blocks_per_row {
                        let start = r * cols + b * QK_K;
                        let block_in: &[f32; QK_K] = vals[start..start + QK_K].try_into().unwrap();
                        let raw = quantize_q4_k_block(block_in)?;
                        let word_base = r * words + b * (Q4_K_BLOCK_BYTES / 4);
                        for w in 0..(Q4_K_BLOCK_BYTES / 4) {
                            packed_u32[word_base + w] = u32::from_le_bytes([
                                raw[w * 4],
                                raw[w * 4 + 1],
                                raw[w * 4 + 2],
                                raw[w * 4 + 3],
                            ]);
                        }
                    }
                }
                let packed = Tensor::from_u32(&packed_u32, &[rows, words], budget)?;
                Self::from_parts(scheme, rows, cols, packed, None, None)
            }
            QuantScheme::GgufQ6K => {
                let [rows, cols] = *weight.shape() else {
                    return Err(OjasError::Shape {
                        op: OP,
                        detail: format!("weight must be 2-D, got {:?}", weight.shape()),
                    });
                };
                let words = scheme.packed_words_per_row(OP, cols)?;
                let vals = weight.to_f32_vec()?;
                if !vals.iter().all(|v| v.is_finite()) {
                    return Err(OjasError::NonFinite { op: OP });
                }
                let mut packed_u32 = vec![0u32; rows * words];
                let blocks_per_row = cols / QK_K;
                let mut row_buf = vec![0u8; words * 4];
                for r in 0..rows {
                    row_buf.fill(0);
                    for b in 0..blocks_per_row {
                        let start = r * cols + b * QK_K;
                        let block_in: &[f32; QK_K] = vals[start..start + QK_K].try_into().unwrap();
                        let raw = quantize_q6_k_block(block_in)?;
                        row_buf[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES]
                            .copy_from_slice(&raw);
                    }
                    for w in 0..words {
                        packed_u32[r * words + w] = u32::from_le_bytes([
                            row_buf[w * 4],
                            row_buf[w * 4 + 1],
                            row_buf[w * 4 + 2],
                            row_buf[w * 4 + 3],
                        ]);
                    }
                }
                let packed = Tensor::from_u32(&packed_u32, &[rows, words], budget)?;
                Self::from_parts(scheme, rows, cols, packed, None, None)
            }
            QuantScheme::Int8PerChannel => {
                let [rows, cols] = *weight.shape() else {
                    return Err(OjasError::Shape {
                        op: OP,
                        detail: format!("weight must be 2-D, got {:?}", weight.shape()),
                    });
                };
                let words = scheme.packed_words_per_row(OP, cols)?;
                let vals = weight.to_f32_vec()?;
                if !vals.iter().all(|v| v.is_finite()) {
                    return Err(OjasError::NonFinite { op: OP });
                }
                let mut packed_u32 = vec![0u32; rows * words];
                let mut scales_f32 = vec![0.0f32; rows];
                for r in 0..rows {
                    let row = &vals[r * cols..(r + 1) * cols];
                    let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
                    scales_f32[r] = scale;
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    for (w_idx, chunk) in row.chunks(4).enumerate() {
                        let mut word = 0u32;
                        for (lane, &v) in chunk.iter().enumerate() {
                            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                            word |= ((q as u8) as u32) << (lane * 8);
                        }
                        packed_u32[r * words + w_idx] = word;
                    }
                }
                let packed = Tensor::from_u32(&packed_u32, &[rows, words], budget)?;
                let scales = Tensor::from_f32(&scales_f32, &[rows], budget)?;
                Self::from_parts(scheme, rows, cols, packed, Some(scales), None)
            }
        }
    }

    /// Quantization scheme describing the packed weight encoding.
    pub fn scheme(&self) -> QuantScheme {
        self.scheme
    }

    /// Logical output row count.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Logical input column count.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Packed quantized weight tensor.
    pub fn packed(&self) -> &Tensor {
        &self.packed
    }

    /// Optional per-group or per-channel scale tensor.
    pub fn scales(&self) -> Option<&Tensor> {
        self.scales.as_ref()
    }

    /// Optional per-group bias/zero-point tensor.
    pub fn biases(&self) -> Option<&Tensor> {
        self.biases.as_ref()
    }

    /// Total resident byte count across packed codes and optional scale/bias tensors.
    pub fn nbytes(&self) -> Result<usize, OjasError> {
        let mut total = self
            .packed
            .num_elements()?
            .checked_mul(self.packed.dtype().size())
            .ok_or_else(|| overflow("QuantizedWeight::nbytes", "packed bytes"))?;
        for t in [self.scales.as_ref(), self.biases.as_ref()]
            .into_iter()
            .flatten()
        {
            let b = t
                .num_elements()?
                .checked_mul(t.dtype().size())
                .ok_or_else(|| overflow("QuantizedWeight::nbytes", "aux bytes"))?;
            total = total
                .checked_add(b)
                .ok_or_else(|| overflow("QuantizedWeight::nbytes", "total bytes"))?;
        }
        Ok(total)
    }

    /// Upload once to `backend`, checking upfront against `backend.budget()`.
    pub fn place<B: Backend + ?Sized>(
        self,
        backend: &B,
    ) -> Result<PlacedQuantizedWeight, OjasError> {
        const OP: &str = "QuantizedWeight::place";
        let id = backend.id();
        let (packed, scales, biases) = if id == BackendId::Cpu {
            (self.packed, self.scales, self.biases)
        } else {
            let bytes = self.nbytes()?;
            backend.budget().check_room(bytes as u64)?;
            let up = |t: &Tensor| -> Result<Tensor, OjasError> {
                let placed = backend.upload(t)?;
                if placed.device() != Some(id) {
                    return Err(OjasError::Placement {
                        op: OP,
                        expected: Some(id),
                        found: placed.device(),
                    });
                }
                Ok(placed)
            };
            let p = up(&self.packed)?;
            let s = self.scales.as_ref().map(up).transpose()?;
            let b = self.biases.as_ref().map(up).transpose()?;
            (p, s, b)
        };
        Ok(PlacedQuantizedWeight {
            backend: id,
            scheme: self.scheme,
            rows: self.rows,
            cols: self.cols,
            packed,
            scales,
            biases,
        })
    }

    /// Deterministic host dequantization of row `row` into `out` (`out.len() == self.cols`).
    pub fn dequantize_row_f32(&self, row: usize, out: &mut [f32]) -> Result<(), OjasError> {
        const OP: &str = "QuantizedWeight::dequantize_row_f32";
        if row >= self.rows || out.len() != self.cols {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "row {row}/{} or out len {}/{}",
                    self.rows,
                    out.len(),
                    self.cols
                ),
            });
        }
        dequantize_scheme_row_f32(
            OP,
            self.scheme,
            self.cols,
            self.packed.u32_slice()?,
            self.scales.as_ref(),
            self.biases.as_ref(),
            row,
            out,
        )
    }
}

/// A [`QuantizedWeight`] resident on a specific backend.
#[derive(Clone, Debug)]
pub struct PlacedQuantizedWeight {
    backend: BackendId,
    scheme: QuantScheme,
    rows: usize,
    cols: usize,
    packed: Tensor,
    scales: Option<Tensor>,
    biases: Option<Tensor>,
}

impl PlacedQuantizedWeight {
    /// Backend on which this quantized weight is resident.
    pub fn backend(&self) -> BackendId {
        self.backend
    }

    /// Quantization scheme describing the packed weight encoding.
    pub fn scheme(&self) -> QuantScheme {
        self.scheme
    }

    /// Logical output row count.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Logical input column count.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Device-resident packed quantized weight tensor.
    pub fn packed(&self) -> &Tensor {
        &self.packed
    }

    /// Optional device-resident scale tensor.
    pub fn scales(&self) -> Option<&Tensor> {
        self.scales.as_ref()
    }

    /// Optional device-resident bias/zero-point tensor.
    pub fn biases(&self) -> Option<&Tensor> {
        self.biases.as_ref()
    }
}

/// Deterministic host dequantization of one row of any [`QuantScheme`] into `out[0..cols]`.
///
/// Used by `CpuBackend`'s fused `linear_quant_forward` (dequantizing one row/tile at a time
/// without ever materializing a full `[rows, cols]` weight matrix).
#[allow(clippy::too_many_arguments)]
pub fn dequantize_scheme_row_f32(
    op: &'static str,
    scheme: QuantScheme,
    cols: usize,
    packed: &[u32],
    scales: Option<&Tensor>,
    biases: Option<&Tensor>,
    row: usize,
    out: &mut [f32],
) -> Result<(), OjasError> {
    let words = scheme.packed_words_per_row(op, cols)?;
    let row_words = &packed[row * words..(row + 1) * words];
    match scheme {
        QuantScheme::Affine(spec) => {
            let s_slice = scales
                .ok_or_else(|| OjasError::Shape {
                    op,
                    detail: "missing affine scales".to_string(),
                })?
                .bf16_slice()?;
            let b_slice = biases
                .ok_or_else(|| OjasError::Shape {
                    op,
                    detail: "missing affine biases".to_string(),
                })?
                .bf16_slice()?;
            let gs = spec.group_size();
            let groups = cols / gs;
            let per_word = spec.bits.codes_per_word();
            let lane_bits = spec.bits.bits();
            let mask = spec.bits.max_code();
            let wpg = spec.words_per_group();
            for g in 0..groups {
                let scale = flush(bf16_to_f32(s_slice[row * groups + g]));
                let bias = flush(bf16_to_f32(b_slice[row * groups + g]));
                for w in 0..wpg {
                    let word = row_words[g * wpg + w];
                    for lane in 0..per_word {
                        let code = ((word >> (lane_bits * lane as u32)) & mask) as f32;
                        let r = flush(scale.mul_add(code, bias));
                        if !r.is_finite() {
                            return Err(OjasError::NonFinite { op });
                        }
                        let bf = f32_to_bf16(r);
                        if !bf16_is_finite(bf) {
                            return Err(OjasError::NonFinite { op });
                        }
                        out[g * gs + w * per_word + lane] = bf16_to_f32(bf);
                    }
                }
            }
            Ok(())
        }
        QuantScheme::GgufQ4K => {
            let blocks_per_row = cols / QK_K;
            let mut block_bytes = [0u8; Q4_K_BLOCK_BYTES];
            let mut block_out = [0.0f32; QK_K];
            for b in 0..blocks_per_row {
                let w_base = b * (Q4_K_BLOCK_BYTES / 4);
                for w in 0..(Q4_K_BLOCK_BYTES / 4) {
                    let le = row_words[w_base + w].to_le_bytes();
                    block_bytes[w * 4..w * 4 + 4].copy_from_slice(&le);
                }
                dequantize_q4_k_block(&block_bytes, &mut block_out)?;
                out[b * QK_K..(b + 1) * QK_K].copy_from_slice(&block_out);
            }
            Ok(())
        }
        QuantScheme::GgufQ6K => {
            let blocks_per_row = cols / QK_K;
            let mut block_bytes = [0u8; Q6_K_BLOCK_BYTES];
            let mut block_out = [0.0f32; QK_K];
            for b in 0..blocks_per_row {
                let byte_base = b * Q6_K_BLOCK_BYTES;
                for (i, slot) in block_bytes.iter_mut().enumerate() {
                    let byte_idx = byte_base + i;
                    let word = row_words[byte_idx >> 2];
                    *slot = ((word >> ((byte_idx & 3) * 8)) & 0xFF) as u8;
                }
                dequantize_q6_k_block(&block_bytes, &mut block_out)?;
                out[b * QK_K..(b + 1) * QK_K].copy_from_slice(&block_out);
            }
            Ok(())
        }
        QuantScheme::Int8PerChannel => {
            let s_slice = scales
                .ok_or_else(|| OjasError::Shape {
                    op,
                    detail: "missing int8 scales".to_string(),
                })?
                .f32_slice()?;
            let scale = s_slice[row];
            if !scale.is_finite() {
                return Err(OjasError::NonFinite { op });
            }
            for (w_idx, chunk) in out.chunks_mut(4).enumerate() {
                let word = row_words[w_idx];
                for (lane, dst) in chunk.iter_mut().enumerate() {
                    let q = ((word >> (lane * 8)) & 0xFF) as u8 as i8;
                    *dst = (q as f32) * scale;
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_max_constant_is_the_bf16_maximum() {
        assert_eq!(BF16_MAX.to_bits(), 0x7F7F_0000);
    }

    #[test]
    fn code_of_maps_signed_zero_and_nan_and_refuses_a_negative() {
        assert!(matches!(code_of(-0.0, 255.0), Ok(0)));
        assert!(matches!(code_of(0.0, 255.0), Ok(0)));
        assert!(matches!(code_of(f32::NAN, 255.0), Ok(255)));
        assert!(matches!(code_of(254.0, 255.0), Ok(254)));
        assert!(matches!(code_of(300.0, 255.0), Ok(255)));
        assert!(matches!(code_of(f32::INFINITY, 15.0), Ok(15)));
        assert!(matches!(
            code_of(-1.0, 255.0),
            Err(GroupRefusal::NegativeCode)
        ));
        assert!(matches!(
            code_of(f32::NEG_INFINITY, 255.0),
            Err(GroupRefusal::NegativeCode)
        ));
    }

    #[test]
    fn flush_zeroes_subnormals_keeping_the_sign() {
        assert_eq!(flush(1e-39).to_bits(), 0);
        assert_eq!(flush(-3e-40).to_bits(), 0x8000_0000);
        assert_eq!(flush(f32::MIN_POSITIVE), f32::MIN_POSITIVE);
        assert_eq!(flush(-1.5), -1.5);
    }
}
