use crate::backend::BackendId;
use crate::budget::{Budget, Reservation, Scratch};
use crate::dtype::DType;
use crate::hal::{HostLease, MappedBuffer};
use crate::lend::HostSlice;
use crate::limits::shape_product;
use crate::rng::{stafford_mix13, STAFFORD_MIX_1, WEYL_INCREMENT};
use crate::OjasError;
use std::any::Any;
use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// Memory owned by a device backend.
///
/// A backend wraps its own buffer type (an `MTLBuffer`, a `wgpu::Buffer`)
/// and hands it to [`Tensor::from_device`]. Host accessors such as
/// [`Tensor::f32_slice`] refuse a device tensor with
/// [`OjasError::Placement`]; the only way back to host memory is
/// [`Tensor::to_host`], which calls [`DeviceBuffer::read_bytes`] and is
/// counted in [`crate::Budget::device_readbacks`].
pub trait DeviceBuffer: Any + Send + Sync + fmt::Debug {
    /// Backend that owns the memory.
    fn backend(&self) -> BackendId;

    /// Allocation size in bytes. Views are checked against this.
    fn byte_len(&self) -> usize;

    /// Copy `len` bytes starting at `offset` to the host. The range is
    /// already checked against [`DeviceBuffer::byte_len`]. Pending device
    /// work that writes this buffer must finish before the copy.
    ///
    /// This is a raw read. It returns the bytes exactly as the device wrote
    /// them, a NaN or infinity included, and it does not refuse a buffer
    /// that an op faulted: a non-finite fault is not an error of the read.
    /// The fault stays pending for the backend to report:
    /// - Metal reports it at the next
    ///   [`BackendCore::sync`](crate::BackendCore::sync),
    ///   [`BackendCore::download`](crate::BackendCore::download),
    ///   [`BackendOptim::clip_grad_norm`](crate::BackendOptim::clip_grad_norm)
    ///   or `MetalBackend::with_runtime`.
    ///   [`BackendOptim::adamw_step`](crate::BackendOptim::adamw_step)
    ///   neither reports nor clears it.
    /// - wgpu defers the fault the read observed to one pair shared by every
    ///   thread of the context, which the next `sync`, `download`,
    ///   `clip_grad_norm` or `adamw_step` takes and reports. A read that
    ///   overlaps another read of the same held fault may make both report
    ///   it; ojas-wgpu's module docs give no "reported once" guarantee under
    ///   overlap.
    ///
    /// A caller that needs checked bytes calls `sync` or `download` first,
    /// or reads with `download`.
    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError>;

    /// Downcast hook so a backend can recover its concrete buffer type.
    fn as_any(&self) -> &dyn Any;

    /// Mutable downcast hook so a backend can recover its concrete buffer type
    /// for an in-place update through [`Tensor::device_buffer_mut`].
    ///
    /// Defaults to `None` so read-only or mock buffers do not need to opt in.
    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        None
    }
}

/// An element type a host tensor can be built from with
/// [`Tensor::from_scratch`]: `f32` ([`DType::F32`]) and `u32`
/// ([`DType::U32`]). Sealed.
pub trait HostElement: Copy + Default + Send + Sync + 'static + sealed::Sealed {
    /// The dtype of a tensor that holds this element type.
    const DTYPE: DType;
}

impl HostElement for f32 {
    const DTYPE: DType = DType::F32;
}

impl HostElement for u32 {
    const DTYPE: DType = DType::U32;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for u32 {}
}

/// Largest buffer [`Tensor::from_le_reader`] hands its `read` callback.
///
/// It is also the only transient a load adds beside the tensor, so it is
/// kept far below any large parameter: 64 KiB, the piece a checkpoint save
/// writes (`ojas-model`'s `LE_CHUNK`). A 1.5 GB checkpoint takes about
/// 24k reads.
pub const LE_READ_CHUNK_BYTES: usize = 64 << 10;

/// Largest piece [`Tensor::to_host`] reads from a device at once.
///
/// Each piece is one [`DeviceBuffer::read_bytes`] call, charged while it is
/// decoded. Smaller pieces lower the peak a readback adds to the window;
/// larger ones make fewer calls, each of which may wait on the device. A
/// MiB keeps a checkpoint save of a 150 MB tensor to about 150 calls.
pub const READBACK_CHUNK_BYTES: usize = 1 << 20;

/// The device-read hook of [`Tensor::to_host_via`]: bytes at `(offset, len)` of the allocation.
type DeviceReader<'a> =
    dyn FnMut(&Arc<dyn DeviceBuffer>, usize, usize) -> Result<Vec<u8>, OjasError> + 'a;

/// Owned elements plus view metadata.
///
/// `byte_offset` is the start of element 0 inside the allocation, in bytes.
/// It is always a multiple of the dtype size. A view that stores the parent
/// buffer and then assumes offset 0 writes at the start of that allocation.
/// [`Tensor::narrow`] adds to the current offset. [`Tensor::view`] takes an
/// absolute offset and does not inherit this one.
///
/// Host memory is typed: an `F32` tensor holds a `Vec<f32>`, a `U32` tensor a
/// `Vec<u32>`, and `Bf16` and `F16` tensors a `Vec<u16>` of raw bits. A view
/// never changes the dtype, so the element type is fixed when the storage is
/// created.
///
/// Non-contiguous layouts are legal metadata. Kernel crates may still refuse
/// them with [`OjasError::Shape`] until they implement the strides.
#[derive(Clone)]
pub struct Tensor {
    storage: Arc<Storage>,
    shape: Box<[usize]>,
    /// Element strides, one per axis. Non-negative only.
    strides: Box<[usize]>,
    dtype: DType,
    byte_offset: usize,
}

/// Bounded `Debug`: dtype, shape, strides, byte offset, allocation size and
/// placement, never the contents. Its length grows with the rank, never with the
/// element count. It reads no device or mapped storage, so it causes no readback
/// and no budget charge.
impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let placement = match &self.storage.payload {
            Payload::Host(_) => "host".to_string(),
            Payload::Device(buf) => format!("device({:?})", buf.backend()),
            Payload::Mapped(buf) => format!("mapped({:?})", buf.backend()),
        };
        f.debug_struct("Tensor")
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .field("strides", &self.strides)
            .field("byte_offset", &self.byte_offset)
            .field("storage_bytes", &self.storage.len())
            .field("placement", &format_args!("{placement}"))
            .finish_non_exhaustive()
    }
}

/// Maximum number of host elements printed in full by [`fmt::Display`].
/// Larger tensors print the first half, `...`, and the last half so formatting
/// is always O(1).
const DISPLAY_MAX_ELEMS: usize = 16;
const DISPLAY_EDGE_ELEMS: usize = 8;

fn fmt_bounded_slice<T: Copy>(
    f: &mut fmt::Formatter<'_>,
    slice: &[T],
    mut fmt_one: impl FnMut(&mut fmt::Formatter<'_>, T) -> fmt::Result,
) -> fmt::Result {
    f.write_str("[")?;
    if slice.len() <= DISPLAY_MAX_ELEMS {
        for (i, &val) in slice.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            fmt_one(f, val)?;
        }
    } else {
        for (i, &val) in slice[..DISPLAY_EDGE_ELEMS].iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            fmt_one(f, val)?;
        }
        f.write_str(", ..., ")?;
        for (i, &val) in slice[slice.len() - DISPLAY_EDGE_ELEMS..].iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            fmt_one(f, val)?;
        }
    }
    f.write_str("]")
}

/// Bounded `Display`: prints dtype, shape, and up to `DISPLAY_MAX_ELEMS`
/// host elements (first 8, `...`, last 8 for larger host tensors). Never calls
/// [`DeviceBuffer::read_bytes`] or triggers device/mapped readbacks.
impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.storage.payload {
            Payload::Device(buf) => write!(
                f,
                "Tensor(dtype={:?}, shape={:?}, device={:?})",
                self.dtype,
                self.shape,
                buf.backend()
            ),
            Payload::Mapped(buf) => write!(
                f,
                "Tensor(dtype={:?}, shape={:?}, mapped={:?})",
                self.dtype,
                self.shape,
                buf.backend()
            ),
            Payload::Host(_) => match self.host_slice() {
                Ok(slice) => {
                    write!(f, "Tensor(dtype={:?}, shape={:?}, ", self.dtype, self.shape)?;
                    match slice {
                        HostSlice::F32(s) => fmt_bounded_slice(f, s, |f, v| write!(f, "{v}"))?,
                        HostSlice::F64(s) => fmt_bounded_slice(f, s, |f, v| write!(f, "{v}"))?,
                        HostSlice::U32(s) => fmt_bounded_slice(f, s, |f, v| write!(f, "{v}"))?,
                        HostSlice::I8(s) => fmt_bounded_slice(f, s, |f, v| write!(f, "{v}"))?,
                        HostSlice::I16(s) => fmt_bounded_slice(f, s, |f, v| write!(f, "{v}"))?,
                        HostSlice::I32(s) => fmt_bounded_slice(f, s, |f, v| write!(f, "{v}"))?,
                        HostSlice::I64(s) => fmt_bounded_slice(f, s, |f, v| write!(f, "{v}"))?,
                        HostSlice::U8(s) => fmt_bounded_slice(f, s, |f, v| write!(f, "{v}"))?,
                        HostSlice::Bool(s) => {
                            fmt_bounded_slice(f, s, |f, b| write!(f, "{}", b != 0))?
                        }
                        HostSlice::Bf16(s) => fmt_bounded_slice(f, s, |f, bits| {
                            write!(f, "{}", crate::bf16_to_f32(bits))
                        })?,
                        HostSlice::F16(s) => {
                            fmt_bounded_slice(f, s, |f, bits| write!(f, "0x{bits:04x}"))?
                        }
                        HostSlice::Fp8E4M3(s) | HostSlice::Fp8E5M2(s) => {
                            fmt_bounded_slice(f, s, |f, bits| write!(f, "0x{bits:02x}"))?
                        }
                    }
                    f.write_str(")")
                }
                Err(_) => write!(
                    f,
                    "Tensor(dtype={:?}, shape={:?}, strides={:?}, host)",
                    self.dtype, self.shape, self.strides
                ),
            },
        }
    }
}

/// `payload` is declared before `_reservation`. Fields drop in order, so the
/// memory is freed and then the charge comes off the budget.
#[derive(Debug)]
struct Storage {
    payload: Payload,
    /// What a scan of the whole host allocation found: [`FINITE_UNKNOWN`],
    /// [`FINITE_YES`] or [`FINITE_NO`]. Every storage starts unknown; only
    /// [`Tensor::all_finite_cached`] over the whole allocation sets it, and
    /// [`Tensor::host_data_mut`], the one path to mutable host elements,
    /// resets it.
    finite: AtomicU8,
    /// Compute tag for dynamic bf16 autocast. [`COMPUTE_F32`] is an ordinary
    /// f32 value. [`COMPUTE_BF16`] means every element is a bf16 value widened
    /// back to f32 (low 16 bits zero). Views share this atomic. An in-place
    /// write clears it: the new bytes need not be bf16-exact.
    compute: AtomicU8,
    _reservation: Reservation,
}

const FINITE_UNKNOWN: u8 = 0;
const FINITE_YES: u8 = 1;
const FINITE_NO: u8 = 2;

/// Untagged f32. New storage starts here.
pub(crate) const COMPUTE_F32: u8 = 0;
/// Bits are bf16-rounded. Set only by the autocast wrapper after a cast.
pub(crate) const COMPUTE_BF16: u8 = 1;
/// Bits are f16-rounded. Set only by the autocast wrapper after a cast.
pub(crate) const COMPUTE_F16: u8 = 2;
/// Bits are fp8-e4m3-rounded. Set only by the autocast wrapper after a cast.
pub(crate) const COMPUTE_FP8_E4M3: u8 = 3;

/// Magnitude bits of an f32 (the sign cleared).
const MAGNITUDE: u32 = 0x7fff_ffff;
/// An f32 is NaN or infinite exactly when its magnitude bits are at least
/// this: all eight exponent bits set.
const NON_FINITE: u32 = 0x7f80_0000;
/// Values per block of [`f32_all_finite`]. A block is folded to its largest
/// magnitude without an early exit, which vectorizes to one mask and one
/// unsigned max per four values; a block with a bad value ends the scan.
const SCAN_BLOCK: usize = 1024;

/// 64-bit FNV-1a hash of a parameter or op name, used as a deterministic
/// stream key for [`Tensor::rand_seeded`], [`Tensor::randn_seeded`], and
/// seeded dropout.
pub fn stream_key(name: &str) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    name.as_bytes().iter().fold(FNV_OFFSET, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
    })
}

/// Derive a base state from an explicit `(seed, stream)` pair.
#[inline]
pub fn mix_seed_stream(seed: u64, stream: u64) -> u64 {
    let s0 = stafford_mix13(seed.wrapping_add(WEYL_INCREMENT));
    let s1 = stafford_mix13(stream.wrapping_add(STAFFORD_MIX_1));
    s0 ^ s1.rotate_left(31)
}

/// Counter-based SplitMix64 output at element `counter` for a `base` key.
#[inline]
pub fn splitmix64_counter(base: u64, counter: u64) -> u64 {
    let state = base.wrapping_add(counter.wrapping_add(1).wrapping_mul(WEYL_INCREMENT));
    stafford_mix13(state)
}

/// No NaN or infinity in `data`, scanned serially in blocks of 1024 values.
///
/// This is the finiteness test a scan passed to
/// [`Tensor::all_finite_cached`] should apply, on the whole window or on
/// each piece of it when a backend splits the scan across threads.
pub fn f32_all_finite(data: &[f32]) -> bool {
    let top = |chunk: &[f32]| {
        chunk
            .iter()
            .fold(0u32, |top, value| top.max(value.to_bits() & MAGNITUDE))
    };
    let (blocks, rest) = data.as_chunks::<SCAN_BLOCK>();
    blocks.iter().all(|block| top(block) < NON_FINITE) && top(rest) < NON_FINITE
}

#[derive(Debug)]
enum Payload {
    Host(HostData),
    Device(Arc<dyn DeviceBuffer>),
    Mapped(Arc<dyn MappedBuffer>),
}

/// Host elements. Which variant a storage holds follows from its dtype.
#[derive(Debug)]
enum HostData {
    F32(Vec<f32>),
    F64(Vec<f64>),
    U32(Vec<u32>),
    /// `Bf16` and `F16` bits; the tensor's dtype says which.
    Half(Vec<u16>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    /// `U8`, `Bool`, `Fp8E4M3`, and `Fp8E5M2` bytes; the tensor's dtype says which.
    U8(Vec<u8>),
}

impl HostData {
    fn byte_len(&self) -> usize {
        match self {
            HostData::F64(v) => v.len() * 8,
            HostData::I64(v) => v.len() * 8,
            HostData::F32(v) => v.len() * 4,
            HostData::U32(v) => v.len() * 4,
            HostData::I32(v) => v.len() * 4,
            HostData::Half(v) => v.len() * 2,
            HostData::I16(v) => v.len() * 2,
            HostData::I8(v) => v.len(),
            HostData::U8(v) => v.len(),
        }
    }

    /// `n` zero elements of `dtype`, or `None` when the allocator refuses.
    fn try_zeroed(dtype: DType, n: usize) -> Option<Self> {
        Some(match dtype {
            DType::F32 => HostData::F32(try_zeroed_vec(n)?),
            DType::F64 => HostData::F64(try_zeroed_vec(n)?),
            DType::U32 => HostData::U32(try_zeroed_vec(n)?),
            DType::Bf16 | DType::F16 => HostData::Half(try_zeroed_vec(n)?),
            DType::I8 => HostData::I8(try_zeroed_vec(n)?),
            DType::I16 => HostData::I16(try_zeroed_vec(n)?),
            DType::I32 => HostData::I32(try_zeroed_vec(n)?),
            DType::I64 => HostData::I64(try_zeroed_vec(n)?),
            DType::U8 | DType::Bool | DType::Fp8E4M3 | DType::Fp8E5M2 => {
                HostData::U8(try_zeroed_vec(n)?)
            }
        })
    }

    /// No elements yet, with room for `n` of `dtype`, or `None` when the
    /// allocator refuses. Unlike [`Self::try_zeroed`] it writes nothing, so
    /// filling it with [`Self::extend_decoded`] touches each byte once.
    fn try_with_capacity(dtype: DType, n: usize) -> Option<Self> {
        Some(match dtype {
            DType::F32 => HostData::F32(try_empty_vec(n)?),
            DType::F64 => HostData::F64(try_empty_vec(n)?),
            DType::U32 => HostData::U32(try_empty_vec(n)?),
            DType::Bf16 | DType::F16 => HostData::Half(try_empty_vec(n)?),
            DType::I8 => HostData::I8(try_empty_vec(n)?),
            DType::I16 => HostData::I16(try_empty_vec(n)?),
            DType::I32 => HostData::I32(try_empty_vec(n)?),
            DType::I64 => HostData::I64(try_empty_vec(n)?),
            DType::U8 | DType::Bool | DType::Fp8E4M3 | DType::Fp8E5M2 => {
                HostData::U8(try_empty_vec(n)?)
            }
        })
    }

    /// Append the elements `bytes` encodes. `bytes.len()` is a whole number
    /// of elements, and the total stays within the capacity
    /// [`Self::try_with_capacity`] reserved, so nothing reallocates.
    fn extend_decoded(&mut self, bytes: &[u8], endian: Endian) {
        match self {
            HostData::F32(v) => {
                let (words, _) = bytes.as_chunks::<4>();
                v.extend(words.iter().map(|w| f32::from_bits(endian.u32(*w))));
            }
            HostData::F64(v) => {
                let (words, _) = bytes.as_chunks::<8>();
                v.extend(words.iter().map(|w| f64::from_bits(endian.u64(*w))));
            }
            HostData::U32(v) => {
                let (words, _) = bytes.as_chunks::<4>();
                v.extend(words.iter().map(|w| endian.u32(*w)));
            }
            HostData::Half(v) => {
                let (halves, _) = bytes.as_chunks::<2>();
                v.extend(halves.iter().map(|h| endian.u16(*h)));
            }
            HostData::I8(v) => {
                v.extend(bytes.iter().map(|&b| b as i8));
            }
            HostData::I16(v) => {
                let (halves, _) = bytes.as_chunks::<2>();
                v.extend(halves.iter().map(|h| endian.u16(*h) as i16));
            }
            HostData::I32(v) => {
                let (words, _) = bytes.as_chunks::<4>();
                v.extend(words.iter().map(|w| endian.u32(*w) as i32));
            }
            HostData::I64(v) => {
                let (words, _) = bytes.as_chunks::<8>();
                v.extend(words.iter().map(|w| endian.u64(*w) as i64));
            }
            HostData::U8(v) => {
                v.extend_from_slice(bytes);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Endian {
    Native,
    Little,
}

impl Endian {
    fn u64(self, b: [u8; 8]) -> u64 {
        match self {
            Endian::Native => u64::from_ne_bytes(b),
            Endian::Little => u64::from_le_bytes(b),
        }
    }

    fn u32(self, b: [u8; 4]) -> u32 {
        match self {
            Endian::Native => u32::from_ne_bytes(b),
            Endian::Little => u32::from_le_bytes(b),
        }
    }

    fn u16(self, b: [u8; 2]) -> u16 {
        match self {
            Endian::Native => u16::from_ne_bytes(b),
            Endian::Little => u16::from_le_bytes(b),
        }
    }
}

/// Metadata describing a tensor's layout (including non-contiguous strided views)
/// for backend operator dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StridedDescriptor {
    /// Logical tensor dimensions.
    pub shape: Vec<usize>,
    /// Element strides along each axis.
    pub strides: Vec<usize>,
    /// Byte offset into the underlying storage.
    pub byte_offset: usize,
    /// Element data type.
    pub dtype: DType,
    /// Owning device backend, or `None` for host memory.
    pub device: Option<BackendId>,
    /// Whether the view is row-major contiguous.
    pub is_contiguous: bool,
    /// Total logical element count.
    pub num_elements: usize,
}

/// `src` copied into a new vector whose allocation may fail:
/// `CapacityExceeded` for the bytes asked, with no budget behind them (cap
/// and live 0, as [`Tensor::to_ne_bytes`] reports).
fn try_copy<T: Copy>(src: &[T]) -> Result<Vec<T>, OjasError> {
    let mut v = Vec::new();
    if v.try_reserve_exact(src.len()).is_err() {
        return Err(OjasError::capacity_exceeded(
            std::mem::size_of_val(src) as u64,
            0,
            0,
        ));
    }
    v.extend_from_slice(src);
    Ok(v)
}

fn try_empty_vec<T>(n: usize) -> Option<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).ok()?;
    Some(v)
}

fn try_zeroed_vec<T: Copy + Default>(n: usize) -> Option<Vec<T>> {
    let mut v = try_empty_vec(n)?;
    v.resize(n, T::default());
    Some(v)
}

impl Storage {
    fn new(payload: Payload, reservation: Reservation) -> Self {
        Self {
            payload,
            finite: AtomicU8::new(FINITE_UNKNOWN),
            compute: AtomicU8::new(COMPUTE_F32),
            _reservation: reservation,
        }
    }

    /// Size in bytes.
    fn len(&self) -> usize {
        match &self.payload {
            Payload::Host(data) => data.byte_len(),
            Payload::Device(buf) => buf.byte_len(),
            Payload::Mapped(buf) => buf.byte_len(),
        }
    }
}

/// A contiguous host window: element `start`, `len` elements.
struct Window {
    start: usize,
    len: usize,
}

struct HostSliceLease {
    bytes: Vec<u8>,
    f32s: Option<Vec<f32>>,
    u32s: Option<Vec<u32>>,
}

impl HostLease for HostSliceLease {
    fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    fn as_f32(&self) -> Result<&[f32], OjasError> {
        self.f32s.as_deref().ok_or_else(|| OjasError::Unsupported {
            op: "HostLease::as_f32",
            detail: "lease does not view as f32".to_string(),
        })
    }

    fn as_u32(&self) -> Result<&[u32], OjasError> {
        self.u32s.as_deref().ok_or_else(|| OjasError::Unsupported {
            op: "HostLease::as_u32",
            detail: "lease does not view as u32".to_string(),
        })
    }
}

/// A [`HostLease`] narrowed to `start..end` of the lease it wraps. The inner
/// lease stays alive, so its fence is held for as long as this one lives.
struct WindowedLease {
    inner: Box<dyn HostLease>,
    start: usize,
    end: usize,
}

impl WindowedLease {
    /// The element range of `size`-byte words this window covers, refused
    /// when the window does not begin and end on a word boundary.
    fn words(&self, op: &'static str, size: usize) -> Result<std::ops::Range<usize>, OjasError> {
        if !self.start.is_multiple_of(size) || !self.end.is_multiple_of(size) {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "window {}..{} is not aligned to {size}-byte words",
                    self.start, self.end
                ),
            });
        }
        Ok(self.start / size..self.end / size)
    }
}

impl HostLease for WindowedLease {
    fn as_bytes(&self) -> &[u8] {
        &self.inner.as_bytes()[self.start..self.end]
    }

    fn as_f32(&self) -> Result<&[f32], OjasError> {
        let range = self.words("HostLease::as_f32", 4)?;
        self.inner
            .as_f32()?
            .get(range)
            .ok_or_else(|| OjasError::Shape {
                op: "HostLease::as_f32",
                detail: "window lies outside the leased f32 view".to_string(),
            })
    }

    fn as_u32(&self) -> Result<&[u32], OjasError> {
        let range = self.words("HostLease::as_u32", 4)?;
        self.inner
            .as_u32()?
            .get(range)
            .ok_or_else(|| OjasError::Shape {
                op: "HostLease::as_u32",
                detail: "window lies outside the leased u32 view".to_string(),
            })
    }
}

impl Tensor {
    /// Zero-filled contiguous allocation. `byte_offset` is 0.
    pub fn zeros(shape: &[usize], dtype: DType, budget: &Budget) -> Result<Self, OjasError> {
        let strides = contiguous_strides(shape)?;
        let nbytes = contiguous_nbytes(shape, dtype)?;
        let nbytes_u64 = u64_len(nbytes, "Tensor::zeros")?;
        let reservation = budget.try_reserve(nbytes_u64)?;
        let Some(data) = HostData::try_zeroed(dtype, nbytes / dtype.size()) else {
            // Release first so `live` does not count the refused request.
            drop(reservation);
            return Err(OjasError::capacity_exceeded(
                nbytes_u64,
                budget.cap_bytes(),
                budget.live_bytes()?,
            ));
        };
        let tensor = Self {
            storage: Arc::new(Storage::new(Payload::Host(data), reservation)),
            shape: shape.to_vec().into_boxed_slice(),
            strides: strides.into_boxed_slice(),
            dtype,
            byte_offset: 0,
        };
        tensor.check_window()?;
        Ok(tensor)
    }

    /// One-filled contiguous allocation. `byte_offset` is 0.
    ///
    /// Writes `1.0` for `F32`, `0x3f80` (`1.0`) for `Bf16`, `0x3c00` (`1.0`)
    /// for `F16`, and `1` for `U32`.
    pub fn ones(shape: &[usize], dtype: DType, budget: &Budget) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::ones";
        let mut tensor = Self::zeros(shape, dtype, budget)?;
        match tensor.host_data_mut(OP)? {
            HostData::F32(v) => v.fill(1.0),
            HostData::F64(v) => v.fill(1.0),
            HostData::U32(v) => v.fill(1),
            HostData::I8(v) => v.fill(1),
            HostData::I16(v) => v.fill(1),
            HostData::I32(v) => v.fill(1),
            HostData::I64(v) => v.fill(1),
            HostData::Half(v) => {
                let bits = match dtype {
                    DType::Bf16 => 0x3f80u16,
                    DType::F16 => 0x3c00u16,
                    _ => return Err(storage_mismatch(OP, dtype)),
                };
                v.fill(bits);
            }
            HostData::U8(v) => {
                let bits = match dtype {
                    DType::U8 | DType::Bool => 1u8,
                    DType::Fp8E4M3 => crate::dtype::f32_to_fp8_e4m3(1.0),
                    DType::Fp8E5M2 => crate::dtype::f32_to_fp8_e5m2(1.0),
                    _ => return Err(storage_mismatch(OP, dtype)),
                };
                v.fill(bits);
            }
        }
        Ok(tensor)
    }

    /// Deterministic uniform `[0, 1)` `F32` host tensor charged to `budget`.
    ///
    /// Uses a counter-based SplitMix64 PRNG keyed by `(seed, stream)` with
    /// explicit element counters, so values depend solely on `(seed, stream,
    /// index)` and are bit-identical across runs and platforms.
    pub fn rand_seeded(
        shape: &[usize],
        seed: u64,
        stream: u64,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::rand_seeded";
        let mut tensor = Self::zeros(shape, DType::F32, budget)?;
        let base = mix_seed_stream(seed, stream);
        match tensor.host_data_mut(OP)? {
            HostData::F32(v) => {
                for (i, slot) in v.iter_mut().enumerate() {
                    let word = splitmix64_counter(base, i as u64);
                    // Top 24 bits are exact in f32 and strictly in [0, 1).
                    *slot = (word >> 40) as f32 / (1u64 << 24) as f32;
                }
            }
            _ => return Err(storage_mismatch(OP, DType::F32)),
        }
        Ok(tensor)
    }

    /// Deterministic standard normal `N(0, 1)` `F32` host tensor charged to
    /// `budget`.
    ///
    /// Uses a counter-based SplitMix64 PRNG keyed by `(seed, stream)` and the
    /// Marsaglia polar method in `f64` with `crate::exp_exact::ln_wide` (no
    /// libm calls), producing bit-identical values across runs and platforms.
    pub fn randn_seeded(
        shape: &[usize],
        seed: u64,
        stream: u64,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::randn_seeded";
        const ULP53: f64 = 1.0 / (1u64 << 53) as f64;
        let mut tensor = Self::zeros(shape, DType::F32, budget)?;
        let base = mix_seed_stream(seed, stream);
        let mut counter = 0u64;
        match tensor.host_data_mut(OP)? {
            HostData::F32(v) => {
                let mut i = 0;
                while i < v.len() {
                    let (z0, z1) = loop {
                        let w1 = splitmix64_counter(base, counter);
                        counter = counter.wrapping_add(1);
                        let w2 = splitmix64_counter(base, counter);
                        counter = counter.wrapping_add(1);
                        let u = 2.0 * ((w1 >> 11) as f64 * ULP53) - 1.0;
                        let v_coord = 2.0 * ((w2 >> 11) as f64 * ULP53) - 1.0;
                        let s = u * u + v_coord * v_coord;
                        if s > 0.0 && s < 1.0 {
                            let scale = (-2.0 * crate::exp_exact::ln_wide(s) / s).sqrt();
                            break ((u * scale) as f32, (v_coord * scale) as f32);
                        }
                    };
                    v[i] = z0;
                    i += 1;
                    if i < v.len() {
                        v[i] = z1;
                        i += 1;
                    }
                }
            }
            _ => return Err(storage_mismatch(OP, DType::F32)),
        }
        Ok(tensor)
    }

    /// A new contiguous host tensor whose elements `read` supplies as
    /// little-endian bytes.
    ///
    /// This is the path for a loader that reads a tensor from a file (for
    /// example `ojas_io::SafeTensors::read_into`). `read(byte_offset, chunk)`
    /// fills `chunk` with the tensor's bytes starting at `byte_offset`; each
    /// chunk is at most [`LE_READ_CHUNK_BYTES`] and a whole number of
    /// elements, and the chunks cover the tensor in order. The chunk buffer
    /// is charged to `budget` beside the tensor and released before this
    /// returns. Decoding is little-endian on every target. An error from
    /// `read` is returned unchanged, and the tensor and the chunk, with their
    /// charges, are dropped. A tensor with no elements never calls `read`.
    pub fn from_le_reader<E: From<OjasError>>(
        shape: &[usize],
        dtype: DType,
        budget: &Budget,
        mut read: impl FnMut(u64, &mut [u8]) -> Result<(), E>,
    ) -> Result<Self, E> {
        const OP: &str = "Tensor::from_le_reader";
        let strides = contiguous_strides(shape)?;
        let total = contiguous_nbytes(shape, dtype)?;
        let total_u64 = u64_len(total, OP)?;
        let reservation = budget.try_reserve(total_u64)?;
        // Reserved but not zeroed: every element is written once by the
        // decode below, and an error drops the half-built data first.
        let Some(mut data) = HostData::try_with_capacity(dtype, total / dtype.size()) else {
            drop(reservation);
            return Err(OjasError::capacity_exceeded(
                total_u64,
                budget.cap_bytes(),
                budget.live_bytes()?,
            )
            .into());
        };
        let chunk_len = total.min(LE_READ_CHUNK_BYTES);
        let mut chunk = Scratch::<u8>::try_alloc(chunk_len, budget)?;
        let mut offset = 0usize;
        while offset < total {
            let n = (total - offset).min(chunk_len);
            let buf = &mut chunk.as_mut_slice()[..n];
            buf.fill(0);
            read(u64_len(offset, OP)?, buf)?;
            data.extend_decoded(buf, Endian::Little);
            offset += n;
        }
        drop(chunk);
        let tensor = Self {
            storage: Arc::new(Storage::new(Payload::Host(data), reservation)),
            shape: shape.to_vec().into_boxed_slice(),
            strides: strides.into_boxed_slice(),
            dtype,
            byte_offset: 0,
        };
        tensor.check_window()?;
        Ok(tensor)
    }

    /// Copy `data` into a new contiguous `F32` allocation.
    pub fn from_f32(data: &[f32], shape: &[usize], budget: &Budget) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::from_f32";
        let n = num_elements(shape)?;
        if data.len() != n {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("data len {} != shape product {n}", data.len()),
            });
        }
        let mut tensor = Self::zeros(shape, DType::F32, budget)?;
        match tensor.host_data_mut(OP)? {
            HostData::F32(v) => v.copy_from_slice(data),
            _ => return Err(storage_mismatch(OP, DType::F32)),
        }
        Ok(tensor)
    }

    /// Copy `data` into a new contiguous `U32` allocation.
    pub fn from_u32(data: &[u32], shape: &[usize], budget: &Budget) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::from_u32";
        let n = num_elements(shape)?;
        if data.len() != n {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("data len {} != shape product {n}", data.len()),
            });
        }
        let mut tensor = Self::zeros(shape, DType::U32, budget)?;
        match tensor.host_data_mut(OP)? {
            HostData::U32(v) => v.copy_from_slice(data),
            _ => return Err(storage_mismatch(OP, DType::U32)),
        }
        Ok(tensor)
    }

    /// Read a single host element at absolute storage element index `elem_idx`
    /// as `f64`, supporting arbitrary strided host views across all 13 dtypes.
    pub fn read_host_f64_at_elem(
        &self,
        op: &'static str,
        elem_idx: usize,
    ) -> Result<f64, OjasError> {
        let data = self.host_data(op)?;
        let oob = || OjasError::OutOfRange {
            op,
            detail: format!("element index {elem_idx} out of host storage bounds"),
        };
        Ok(match (data, self.dtype) {
            (HostData::F32(v), DType::F32) => f64::from(*v.get(elem_idx).ok_or_else(oob)?),
            (HostData::F64(v), DType::F64) => *v.get(elem_idx).ok_or_else(oob)?,
            (HostData::Half(v), DType::Bf16) => f64::from(crate::autocast::bf16_to_f32(
                *v.get(elem_idx).ok_or_else(oob)?,
            )),
            (HostData::Half(v), DType::F16) => {
                f64::from(crate::dtype::f16_to_f32(*v.get(elem_idx).ok_or_else(oob)?))
            }
            (HostData::U8(v), DType::Fp8E4M3) => f64::from(crate::dtype::fp8_e4m3_to_f32(
                *v.get(elem_idx).ok_or_else(oob)?,
            )),
            (HostData::U8(v), DType::Fp8E5M2) => f64::from(crate::dtype::fp8_e5m2_to_f32(
                *v.get(elem_idx).ok_or_else(oob)?,
            )),
            (HostData::I8(v), DType::I8) => f64::from(*v.get(elem_idx).ok_or_else(oob)?),
            (HostData::I16(v), DType::I16) => f64::from(*v.get(elem_idx).ok_or_else(oob)?),
            (HostData::I32(v), DType::I32) => f64::from(*v.get(elem_idx).ok_or_else(oob)?),
            (HostData::I64(v), DType::I64) => *v.get(elem_idx).ok_or_else(oob)? as f64,
            (HostData::U8(v), DType::U8) => f64::from(*v.get(elem_idx).ok_or_else(oob)?),
            (HostData::U32(v), DType::U32) => f64::from(*v.get(elem_idx).ok_or_else(oob)?),
            (HostData::U8(v), DType::Bool) => {
                if *v.get(elem_idx).ok_or_else(oob)? != 0 {
                    1.0
                } else {
                    0.0
                }
            }
            _ => return Err(storage_mismatch(op, self.dtype)),
        })
    }

    /// Write a single `f64` value into a uniquely owned contiguous host tensor
    /// at element index `elem_idx`, converting to `self.dtype`.
    pub fn write_host_f64_at_elem(
        &mut self,
        op: &'static str,
        elem_idx: usize,
        value: f64,
    ) -> Result<(), OjasError> {
        let dtype = self.dtype;
        let data = self.host_data_mut(op)?;
        let oob = || OjasError::OutOfRange {
            op,
            detail: format!("element index {elem_idx} out of host storage bounds"),
        };
        match (data, dtype) {
            (HostData::F32(v), DType::F32) => *v.get_mut(elem_idx).ok_or_else(oob)? = value as f32,
            (HostData::F64(v), DType::F64) => *v.get_mut(elem_idx).ok_or_else(oob)? = value,
            (HostData::Half(v), DType::Bf16) => {
                *v.get_mut(elem_idx).ok_or_else(oob)? = crate::autocast::f32_to_bf16(value as f32);
            }
            (HostData::Half(v), DType::F16) => {
                *v.get_mut(elem_idx).ok_or_else(oob)? = crate::dtype::f32_to_f16(value as f32);
            }
            (HostData::U8(v), DType::Fp8E4M3) => {
                *v.get_mut(elem_idx).ok_or_else(oob)? = crate::dtype::f32_to_fp8_e4m3(value as f32);
            }
            (HostData::U8(v), DType::Fp8E5M2) => {
                *v.get_mut(elem_idx).ok_or_else(oob)? = crate::dtype::f32_to_fp8_e5m2(value as f32);
            }
            (HostData::I8(v), DType::I8) => *v.get_mut(elem_idx).ok_or_else(oob)? = value as i8,
            (HostData::I16(v), DType::I16) => *v.get_mut(elem_idx).ok_or_else(oob)? = value as i16,
            (HostData::I32(v), DType::I32) => *v.get_mut(elem_idx).ok_or_else(oob)? = value as i32,
            (HostData::I64(v), DType::I64) => *v.get_mut(elem_idx).ok_or_else(oob)? = value as i64,
            (HostData::U8(v), DType::U8) => *v.get_mut(elem_idx).ok_or_else(oob)? = value as u8,
            (HostData::U32(v), DType::U32) => *v.get_mut(elem_idx).ok_or_else(oob)? = value as u32,
            (HostData::U8(v), DType::Bool) => {
                *v.get_mut(elem_idx).ok_or_else(oob)? = u8::from(value != 0.0);
            }
            _ => return Err(storage_mismatch(op, dtype)),
        }
        Ok(())
    }

    /// Copy raw bf16 bits (`f32` bits `>> 16`) into a new contiguous `Bf16`
    /// allocation. The bits are stored as given; NaN payloads are kept.
    pub fn from_bf16_bits(
        bits: &[u16],
        shape: &[usize],
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::from_bf16_bits";
        let n = num_elements(shape)?;
        if bits.len() != n {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("data len {} != shape product {n}", bits.len()),
            });
        }
        let mut tensor = Self::zeros(shape, DType::Bf16, budget)?;
        tensor.bf16_slice_mut()?.copy_from_slice(bits);
        Ok(tensor)
    }

    /// Build a contiguous host `F16` tensor from raw IEEE-754 half-precision bits.
    pub fn from_f16(bits: &[u16], shape: &[usize], budget: &Budget) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::from_f16";
        let n = num_elements(shape)?;
        if bits.len() != n {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("data len {} != shape product {n}", bits.len()),
            });
        }
        let mut tensor = Self::zeros(shape, DType::F16, budget)?;
        tensor.f16_slice_mut()?.copy_from_slice(bits);
        Ok(tensor)
    }

    /// Copy raw IEEE-754 `F16` bits into a new contiguous `F16` allocation; the
    /// same construction as [`Tensor::from_f16`].
    pub fn from_f16_bits(
        bits: &[u16],
        shape: &[usize],
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        Self::from_f16(bits, shape, budget)
    }
    /// Copy `data` into a new contiguous `F64` allocation.
    pub fn from_f64(data: &[f64], shape: &[usize], budget: &Budget) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::from_f64";
        let n = num_elements(shape)?;
        if data.len() != n {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("data len {} != shape product {n}", data.len()),
            });
        }
        let mut tensor = Self::zeros(shape, DType::F64, budget)?;
        match tensor.host_data_mut(OP)? {
            HostData::F64(v) => v.copy_from_slice(data),
            _ => return Err(storage_mismatch(OP, DType::F64)),
        }
        Ok(tensor)
    }

    /// Copy `data` into a new contiguous `I8` allocation.
    pub fn from_i8(data: &[i8], shape: &[usize], budget: &Budget) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::from_i8";
        let n = num_elements(shape)?;
        if data.len() != n {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("data len {} != shape product {n}", data.len()),
            });
        }
        let mut tensor = Self::zeros(shape, DType::I8, budget)?;
        match tensor.host_data_mut(OP)? {
            HostData::I8(v) => v.copy_from_slice(data),
            _ => return Err(storage_mismatch(OP, DType::I8)),
        }
        Ok(tensor)
    }

    /// Copy `data` into a new contiguous `I16` allocation.
    pub fn from_i16(data: &[i16], shape: &[usize], budget: &Budget) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::from_i16";
        let n = num_elements(shape)?;
        if data.len() != n {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("data len {} != shape product {n}", data.len()),
            });
        }
        let mut tensor = Self::zeros(shape, DType::I16, budget)?;
        match tensor.host_data_mut(OP)? {
            HostData::I16(v) => v.copy_from_slice(data),
            _ => return Err(storage_mismatch(OP, DType::I16)),
        }
        Ok(tensor)
    }

    /// Copy `data` into a new contiguous `I32` allocation.
    pub fn from_i32(data: &[i32], shape: &[usize], budget: &Budget) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::from_i32";
        let n = num_elements(shape)?;
        if data.len() != n {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("data len {} != shape product {n}", data.len()),
            });
        }
        let mut tensor = Self::zeros(shape, DType::I32, budget)?;
        match tensor.host_data_mut(OP)? {
            HostData::I32(v) => v.copy_from_slice(data),
            _ => return Err(storage_mismatch(OP, DType::I32)),
        }
        Ok(tensor)
    }

    /// Copy `data` into a new contiguous `I64` allocation.
    pub fn from_i64(data: &[i64], shape: &[usize], budget: &Budget) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::from_i64";
        let n = num_elements(shape)?;
        if data.len() != n {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("data len {} != shape product {n}", data.len()),
            });
        }
        let mut tensor = Self::zeros(shape, DType::I64, budget)?;
        match tensor.host_data_mut(OP)? {
            HostData::I64(v) => v.copy_from_slice(data),
            _ => return Err(storage_mismatch(OP, DType::I64)),
        }
        Ok(tensor)
    }

    /// Copy `data` into a new contiguous `U8` allocation.
    pub fn from_u8(data: &[u8], shape: &[usize], budget: &Budget) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::from_u8";
        let n = num_elements(shape)?;
        if data.len() != n {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("data len {} != shape product {n}", data.len()),
            });
        }
        let mut tensor = Self::zeros(shape, DType::U8, budget)?;
        match tensor.host_data_mut(OP)? {
            HostData::U8(v) => v.copy_from_slice(data),
            _ => return Err(storage_mismatch(OP, DType::U8)),
        }
        Ok(tensor)
    }

    /// Copy `data` into a new contiguous `Bool` allocation (`false => 0`, `true => 1`).
    pub fn from_bool(data: &[bool], shape: &[usize], budget: &Budget) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::from_bool";
        let n = num_elements(shape)?;
        if data.len() != n {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("data len {} != shape product {n}", data.len()),
            });
        }
        let mut tensor = Self::zeros(shape, DType::Bool, budget)?;
        match tensor.host_data_mut(OP)? {
            HostData::U8(v) => {
                for (slot, &b) in v.iter_mut().zip(data.iter()) {
                    *slot = u8::from(b);
                }
            }
            _ => return Err(storage_mismatch(OP, DType::Bool)),
        }
        Ok(tensor)
    }

    /// Copy raw OCP FP8 E4M3FN bits into a new contiguous `Fp8E4M3` allocation.
    pub fn from_fp8_e4m3_bits(
        bits: &[u8],
        shape: &[usize],
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::from_fp8_e4m3_bits";
        let n = num_elements(shape)?;
        if bits.len() != n {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("data len {} != shape product {n}", bits.len()),
            });
        }
        let mut tensor = Self::zeros(shape, DType::Fp8E4M3, budget)?;
        match tensor.host_data_mut(OP)? {
            HostData::U8(v) => v.copy_from_slice(bits),
            _ => return Err(storage_mismatch(OP, DType::Fp8E4M3)),
        }
        Ok(tensor)
    }

    /// Copy raw FP8 E5M2 bits into a new contiguous `Fp8E5M2` allocation.
    pub fn from_fp8_e5m2_bits(
        bits: &[u8],
        shape: &[usize],
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::from_fp8_e5m2_bits";
        let n = num_elements(shape)?;
        if bits.len() != n {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("data len {} != shape product {n}", bits.len()),
            });
        }
        let mut tensor = Self::zeros(shape, DType::Fp8E5M2, budget)?;
        match tensor.host_data_mut(OP)? {
            HostData::U8(v) => v.copy_from_slice(bits),
            _ => return Err(storage_mismatch(OP, DType::Fp8E5M2)),
        }
        Ok(tensor)
    }

    /// The contiguous `F16` window as raw bits, borrowed. Refusals as for
    /// [`Tensor::f32_slice`]. A `Bf16` tensor is a dtype refusal: its bits
    /// share the storage type but are not f16.
    pub fn f16_slice(&self) -> Result<&[u16], OjasError> {
        const OP: &str = "Tensor::f16_slice";
        self.expect_dtype(OP, DType::F16)?;
        let w = self.host_window(OP)?;
        match self.host_data(OP)? {
            HostData::Half(v) => Ok(&v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, self.dtype)),
        }
    }

    /// The contiguous `F16` window as raw bits, mutable. Refusals as for
    /// [`Tensor::f32_slice_mut`]; the allocation must be uniquely owned.
    pub fn f16_slice_mut(&mut self) -> Result<&mut [u16], OjasError> {
        const OP: &str = "Tensor::f16_slice_mut";
        self.expect_dtype(OP, DType::F16)?;
        let w = self.host_window(OP)?;
        let dtype = self.dtype;
        match self.host_data_mut(OP)? {
            HostData::Half(v) => Ok(&mut v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, dtype)),
        }
    }

    /// The contiguous `F64` window, borrowed.
    pub fn f64_slice(&self) -> Result<&[f64], OjasError> {
        const OP: &str = "Tensor::f64_slice";
        self.expect_dtype(OP, DType::F64)?;
        let w = self.host_window(OP)?;
        match self.host_data(OP)? {
            HostData::F64(v) => Ok(&v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, self.dtype)),
        }
    }

    /// The contiguous `F64` window, mutable.
    pub fn f64_slice_mut(&mut self) -> Result<&mut [f64], OjasError> {
        const OP: &str = "Tensor::f64_slice_mut";
        self.expect_dtype(OP, DType::F64)?;
        let w = self.host_window(OP)?;
        let dtype = self.dtype;
        match self.host_data_mut(OP)? {
            HostData::F64(v) => Ok(&mut v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, dtype)),
        }
    }

    /// The contiguous `I8` window, borrowed.
    pub fn i8_slice(&self) -> Result<&[i8], OjasError> {
        const OP: &str = "Tensor::i8_slice";
        self.expect_dtype(OP, DType::I8)?;
        let w = self.host_window(OP)?;
        match self.host_data(OP)? {
            HostData::I8(v) => Ok(&v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, self.dtype)),
        }
    }

    /// The contiguous `I8` window, mutable.
    pub fn i8_slice_mut(&mut self) -> Result<&mut [i8], OjasError> {
        const OP: &str = "Tensor::i8_slice_mut";
        self.expect_dtype(OP, DType::I8)?;
        let w = self.host_window(OP)?;
        let dtype = self.dtype;
        match self.host_data_mut(OP)? {
            HostData::I8(v) => Ok(&mut v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, dtype)),
        }
    }

    /// The contiguous `I16` window, borrowed.
    pub fn i16_slice(&self) -> Result<&[i16], OjasError> {
        const OP: &str = "Tensor::i16_slice";
        self.expect_dtype(OP, DType::I16)?;
        let w = self.host_window(OP)?;
        match self.host_data(OP)? {
            HostData::I16(v) => Ok(&v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, self.dtype)),
        }
    }

    /// The contiguous `I16` window, mutable.
    pub fn i16_slice_mut(&mut self) -> Result<&mut [i16], OjasError> {
        const OP: &str = "Tensor::i16_slice_mut";
        self.expect_dtype(OP, DType::I16)?;
        let w = self.host_window(OP)?;
        let dtype = self.dtype;
        match self.host_data_mut(OP)? {
            HostData::I16(v) => Ok(&mut v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, dtype)),
        }
    }

    /// The contiguous `I32` window, borrowed.
    pub fn i32_slice(&self) -> Result<&[i32], OjasError> {
        const OP: &str = "Tensor::i32_slice";
        self.expect_dtype(OP, DType::I32)?;
        let w = self.host_window(OP)?;
        match self.host_data(OP)? {
            HostData::I32(v) => Ok(&v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, self.dtype)),
        }
    }

    /// The contiguous `I32` window, mutable.
    pub fn i32_slice_mut(&mut self) -> Result<&mut [i32], OjasError> {
        const OP: &str = "Tensor::i32_slice_mut";
        self.expect_dtype(OP, DType::I32)?;
        let w = self.host_window(OP)?;
        let dtype = self.dtype;
        match self.host_data_mut(OP)? {
            HostData::I32(v) => Ok(&mut v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, dtype)),
        }
    }

    /// The contiguous `I64` window, borrowed.
    pub fn i64_slice(&self) -> Result<&[i64], OjasError> {
        const OP: &str = "Tensor::i64_slice";
        self.expect_dtype(OP, DType::I64)?;
        let w = self.host_window(OP)?;
        match self.host_data(OP)? {
            HostData::I64(v) => Ok(&v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, self.dtype)),
        }
    }

    /// The contiguous `I64` window, mutable.
    pub fn i64_slice_mut(&mut self) -> Result<&mut [i64], OjasError> {
        const OP: &str = "Tensor::i64_slice_mut";
        self.expect_dtype(OP, DType::I64)?;
        let w = self.host_window(OP)?;
        let dtype = self.dtype;
        match self.host_data_mut(OP)? {
            HostData::I64(v) => Ok(&mut v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, dtype)),
        }
    }

    /// The contiguous `U8` window, borrowed.
    pub fn u8_slice(&self) -> Result<&[u8], OjasError> {
        const OP: &str = "Tensor::u8_slice";
        self.expect_dtype(OP, DType::U8)?;
        let w = self.host_window(OP)?;
        match self.host_data(OP)? {
            HostData::U8(v) => Ok(&v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, self.dtype)),
        }
    }

    /// The contiguous `U8` window, mutable.
    pub fn u8_slice_mut(&mut self) -> Result<&mut [u8], OjasError> {
        const OP: &str = "Tensor::u8_slice_mut";
        self.expect_dtype(OP, DType::U8)?;
        let w = self.host_window(OP)?;
        let dtype = self.dtype;
        match self.host_data_mut(OP)? {
            HostData::U8(v) => Ok(&mut v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, dtype)),
        }
    }

    /// The contiguous `Bool` window as raw bytes (`0`/`1`), borrowed.
    pub fn bool_slice(&self) -> Result<&[u8], OjasError> {
        const OP: &str = "Tensor::bool_slice";
        self.expect_dtype(OP, DType::Bool)?;
        let w = self.host_window(OP)?;
        match self.host_data(OP)? {
            HostData::U8(v) => Ok(&v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, self.dtype)),
        }
    }

    /// The contiguous `Bool` window as raw bytes (`0`/`1`), mutable.
    pub fn bool_slice_mut(&mut self) -> Result<&mut [u8], OjasError> {
        const OP: &str = "Tensor::bool_slice_mut";
        self.expect_dtype(OP, DType::Bool)?;
        let w = self.host_window(OP)?;
        let dtype = self.dtype;
        match self.host_data_mut(OP)? {
            HostData::U8(v) => Ok(&mut v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, dtype)),
        }
    }

    /// The contiguous `Fp8E4M3` or `Fp8E5M2` window as raw bytes, borrowed.
    pub fn fp8_slice(&self) -> Result<&[u8], OjasError> {
        const OP: &str = "Tensor::fp8_slice";
        if !self.dtype.is_fp8() {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::Fp8E4M3,
                got: self.dtype,
            });
        }
        let w = self.host_window(OP)?;
        match self.host_data(OP)? {
            HostData::U8(v) => Ok(&v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, self.dtype)),
        }
    }

    /// The contiguous `Fp8E4M3` or `Fp8E5M2` window as raw bytes, mutable.
    pub fn fp8_slice_mut(&mut self) -> Result<&mut [u8], OjasError> {
        const OP: &str = "Tensor::fp8_slice_mut";
        if !self.dtype.is_fp8() {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::Fp8E4M3,
                got: self.dtype,
            });
        }
        let w = self.host_window(OP)?;
        let dtype = self.dtype;
        match self.host_data_mut(OP)? {
            HostData::U8(v) => Ok(&mut v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, dtype)),
        }
    }

    /// Contiguous `F64` elements in row-major order.
    pub fn to_f64_vec(&self) -> Result<Vec<f64>, OjasError> {
        try_copy(self.f64_slice()?)
    }

    /// Contiguous `I8` elements in row-major order.
    pub fn to_i8_vec(&self) -> Result<Vec<i8>, OjasError> {
        try_copy(self.i8_slice()?)
    }

    /// Contiguous `I16` elements in row-major order.
    pub fn to_i16_vec(&self) -> Result<Vec<i16>, OjasError> {
        try_copy(self.i16_slice()?)
    }

    /// Contiguous `I32` elements in row-major order.
    pub fn to_i32_vec(&self) -> Result<Vec<i32>, OjasError> {
        try_copy(self.i32_slice()?)
    }

    /// Contiguous `I64` elements in row-major order.
    pub fn to_i64_vec(&self) -> Result<Vec<i64>, OjasError> {
        try_copy(self.i64_slice()?)
    }

    /// Contiguous `U8` elements in row-major order.
    pub fn to_u8_vec(&self) -> Result<Vec<u8>, OjasError> {
        try_copy(self.u8_slice()?)
    }

    /// Contiguous `Bool` elements in row-major order.
    pub fn to_bool_vec(&self) -> Result<Vec<bool>, OjasError> {
        Ok(self.bool_slice()?.iter().map(|&b| b != 0).collect())
    }

    /// Contiguous `F16` bit patterns in row-major order.
    pub fn to_f16_bits_vec(&self) -> Result<Vec<u16>, OjasError> {
        try_copy(self.f16_slice()?)
    }

    /// Contiguous `Fp8E4M3` or `Fp8E5M2` bit patterns in row-major order.
    pub fn to_fp8_bits_vec(&self) -> Result<Vec<u8>, OjasError> {
        try_copy(self.fp8_slice()?)
    }

    /// Return a [`StridedDescriptor`] describing this tensor's shape, element
    /// strides, byte offset, dtype, device placement, and contiguity.
    ///
    /// Unlike [`Tensor::f32_slice`] or [`Tensor::to_ne_bytes`], this accepts
    /// non-contiguous strided views on both host and device so they can be
    /// passed directly to backend operator dispatch layers.
    pub fn strided_descriptor(&self) -> Result<StridedDescriptor, OjasError> {
        Ok(StridedDescriptor {
            shape: self.shape.to_vec(),
            strides: self.strides.to_vec(),
            byte_offset: self.byte_offset,
            dtype: self.dtype,
            device: self.device(),
            is_contiguous: self.is_contiguous()?,
            num_elements: self.num_elements()?,
        })
    }

    /// Encode this host tensor's logical elements in row-major order into
    /// contiguous native-endian bytes, supporting arbitrary strided views.
    pub fn strided_to_ne_bytes(&self) -> Result<Vec<u8>, OjasError> {
        const OP: &str = "Tensor::strided_to_ne_bytes";
        if self.is_contiguous()? {
            return self.to_ne_bytes();
        }
        let n = self.num_elements()?;
        let elem_size = self.dtype.size();
        let total_bytes = n
            .checked_mul(elem_size)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "strided byte length overflows usize".to_string(),
            })?;
        let mut out = Vec::new();
        if out.try_reserve_exact(total_bytes).is_err() {
            return Err(OjasError::capacity_exceeded(total_bytes as u64, 0, 0));
        }
        let base_elem = self.byte_offset / elem_size;
        let data = self.host_data(OP)?;
        let rank = self.shape.len();
        let mut coords = vec![0usize; rank];
        for _ in 0..n {
            let mut idx = base_elem;
            for d in 0..rank {
                idx = idx
                    .checked_add(coords[d].checked_mul(self.strides[d]).ok_or_else(|| {
                        OjasError::OutOfRange {
                            op: OP,
                            detail: "strided index overflows".to_string(),
                        }
                    })?)
                    .ok_or_else(|| OjasError::OutOfRange {
                        op: OP,
                        detail: "strided index overflows".to_string(),
                    })?;
            }
            match data {
                HostData::F32(v) => out.extend_from_slice(&v[idx].to_ne_bytes()),
                HostData::F64(v) => out.extend_from_slice(&v[idx].to_ne_bytes()),
                HostData::U32(v) => out.extend_from_slice(&v[idx].to_ne_bytes()),
                HostData::Half(v) => out.extend_from_slice(&v[idx].to_ne_bytes()),
                HostData::I8(v) => out.extend_from_slice(&v[idx].to_ne_bytes()),
                HostData::I16(v) => out.extend_from_slice(&v[idx].to_ne_bytes()),
                HostData::I32(v) => out.extend_from_slice(&v[idx].to_ne_bytes()),
                HostData::I64(v) => out.extend_from_slice(&v[idx].to_ne_bytes()),
                HostData::U8(v) => out.push(v[idx]),
            }
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < self.shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Ok(out)
    }

    /// Materialize a host tensor (contiguous or strided) into a contiguous host
    /// tensor charged to `budget`. If already contiguous on host, returns a
    /// shared clone with no allocation.
    pub fn materialize_contiguous(&self, budget: &Budget) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::materialize_contiguous";
        if let Some(backend) = self.device() {
            return Err(OjasError::Placement {
                op: OP,
                expected: None,
                found: Some(backend),
            });
        }
        if self.is_contiguous()? {
            return Ok(self.clone());
        }
        let ne_bytes = self.strided_to_ne_bytes()?;
        let nbytes = ne_bytes.len();
        let nbytes_u64 = u64_len(nbytes, OP)?;
        let reservation = budget.try_reserve(nbytes_u64)?;
        let Some(mut data) = HostData::try_with_capacity(self.dtype, nbytes / self.dtype.size())
        else {
            drop(reservation);
            return Err(OjasError::capacity_exceeded(
                nbytes_u64,
                budget.cap_bytes(),
                budget.live_bytes()?,
            ));
        };
        data.extend_decoded(&ne_bytes, Endian::Native);
        let strides = contiguous_strides(&self.shape)?;
        let tensor = Self {
            storage: Arc::new(Storage::new(Payload::Host(data), reservation)),
            shape: self.shape.clone(),
            strides: strides.into_boxed_slice(),
            dtype: self.dtype,
            byte_offset: 0,
        };
        tensor.check_window()?;
        Ok(tensor)
    }

    /// Check whether all elements of a host tensor (of any dtype, contiguous or
    /// strided) are finite. Integer and `Bool` dtypes are always finite.
    pub fn all_finite_any_dtype(&self) -> Result<bool, OjasError> {
        const OP: &str = "Tensor::all_finite_any_dtype";
        if !self.dtype.is_floating() {
            // Still verify host placement.
            let _ = self.host_data(OP)?;
            return Ok(true);
        }
        if !self.is_contiguous()? {
            let n = self.num_elements()?;
            let elem_size = self.dtype.size();
            let base_elem = self.byte_offset / elem_size;
            let data = self.host_data(OP)?;
            let rank = self.shape.len();
            let mut coords = vec![0usize; rank];
            for _ in 0..n {
                let mut idx = base_elem;
                for d in 0..rank {
                    idx += coords[d] * self.strides[d];
                }
                let ok = match (data, self.dtype) {
                    (HostData::F32(v), DType::F32) => v[idx].is_finite(),
                    (HostData::F64(v), DType::F64) => v[idx].is_finite(),
                    (HostData::Half(v), DType::Bf16) => crate::dtype::bf16_is_finite(v[idx]),
                    (HostData::Half(v), DType::F16) => crate::dtype::f16_is_finite(v[idx]),
                    (HostData::U8(v), DType::Fp8E4M3) => crate::dtype::fp8_e4m3_is_finite(v[idx]),
                    (HostData::U8(v), DType::Fp8E5M2) => crate::dtype::fp8_e5m2_is_finite(v[idx]),
                    _ => return Err(storage_mismatch(OP, self.dtype)),
                };
                if !ok {
                    return Ok(false);
                }
                for d in (0..rank).rev() {
                    coords[d] += 1;
                    if coords[d] < self.shape[d] {
                        break;
                    }
                    coords[d] = 0;
                }
            }
            return Ok(true);
        }
        let w = self.host_window(OP)?;
        let range = w.start..w.start + w.len;
        Ok(match (self.host_data(OP)?, self.dtype) {
            (HostData::F32(v), DType::F32) => f32_all_finite(&v[range]),
            (HostData::F64(v), DType::F64) => v[range].iter().all(|x| x.is_finite()),
            (HostData::Half(v), DType::Bf16) => {
                v[range].iter().all(|&b| crate::dtype::bf16_is_finite(b))
            }
            (HostData::Half(v), DType::F16) => {
                v[range].iter().all(|&b| crate::dtype::f16_is_finite(b))
            }
            (HostData::U8(v), DType::Fp8E4M3) => v[range]
                .iter()
                .all(|&b| crate::dtype::fp8_e4m3_is_finite(b)),
            (HostData::U8(v), DType::Fp8E5M2) => v[range]
                .iter()
                .all(|&b| crate::dtype::fp8_e5m2_is_finite(b)),
            _ => return Err(storage_mismatch(OP, self.dtype)),
        })
    }

    /// The contiguous `F32` window, borrowed. Refusals, in order: dtype,
    /// placement, layout, window bounds.
    pub fn f32_slice(&self) -> Result<&[f32], OjasError> {
        self.f32_window("Tensor::f32_slice")
    }

    /// The contiguous `Fp8E4M3` window as raw bits, borrowed.
    pub fn fp8_e4m3_slice(&self) -> Result<&[u8], OjasError> {
        const OP: &str = "Tensor::fp8_e4m3_slice";
        self.expect_dtype(OP, DType::Fp8E4M3)?;
        let w = self.host_window(OP)?;
        match self.host_data(OP)? {
            HostData::U8(v) => Ok(&v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, self.dtype)),
        }
    }

    /// The contiguous `Fp8E5M2` window as raw bits, borrowed.
    pub fn fp8_e5m2_slice(&self) -> Result<&[u8], OjasError> {
        const OP: &str = "Tensor::fp8_e5m2_slice";
        self.expect_dtype(OP, DType::Fp8E5M2)?;
        let w = self.host_window(OP)?;
        match self.host_data(OP)? {
            HostData::U8(v) => Ok(&v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, self.dtype)),
        }
    }

    /// The underlying host `F32` storage and starting element offset for a
    /// possibly non-contiguous strided view. Validates placement, dtype, and
    /// that the maximum accessed element stays within storage bounds.
    pub fn strided_f32_storage(&self, op: &'static str) -> Result<(&[f32], usize), OjasError> {
        self.expect_dtype(op, DType::F32)?;
        let offset = self.strided_host_offset(op)?;
        match self.host_data(op)? {
            HostData::F32(v) => Ok((v.as_slice(), offset)),
            _ => Err(storage_mismatch(op, self.dtype)),
        }
    }

    /// The underlying host `F16` storage and starting element offset for a
    /// possibly non-contiguous strided view. Validates placement, dtype, and
    /// that the maximum accessed element stays within storage bounds.
    pub fn strided_f16_storage(&self, op: &'static str) -> Result<(&[u16], usize), OjasError> {
        self.expect_dtype(op, DType::F16)?;
        let offset = self.strided_host_offset(op)?;
        match self.host_data(op)? {
            HostData::Half(v) => Ok((v.as_slice(), offset)),
            _ => Err(storage_mismatch(op, self.dtype)),
        }
    }

    /// Validate host placement and strided view bounds, returning the starting
    /// element offset into the backing storage.
    fn strided_host_offset(&self, op: &'static str) -> Result<usize, OjasError> {
        if let Some(backend) = self.device() {
            return Err(OjasError::Placement {
                op,
                expected: None,
                found: Some(backend),
            });
        }
        let size = self.dtype.size();
        let storage_elems = self.storage.len() / size;
        let start = self.byte_offset / size;
        if self.shape.contains(&0) {
            return Ok(start);
        }
        let mut max_elem = start;
        for (&dim, &stride) in self.shape.iter().zip(self.strides.iter()) {
            let span = (dim - 1)
                .checked_mul(stride)
                .ok_or_else(|| OjasError::OutOfRange {
                    op,
                    detail: "strided view index overflows".to_string(),
                })?;
            max_elem = max_elem
                .checked_add(span)
                .ok_or_else(|| OjasError::OutOfRange {
                    op,
                    detail: "strided view offset overflows".to_string(),
                })?;
        }
        if max_elem >= storage_elems {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("strided element {max_elem} exceeds storage {storage_elems}"),
            });
        }
        Ok(start)
    }

    /// The contiguous `Bf16` window as raw bits, borrowed. Refusals as for
    /// [`Tensor::f32_slice`]. An `F16` tensor is a dtype refusal: its bits
    /// share the storage type but are not bf16.
    pub fn bf16_slice(&self) -> Result<&[u16], OjasError> {
        const OP: &str = "Tensor::bf16_slice";
        self.expect_dtype(OP, DType::Bf16)?;
        let w = self.host_window(OP)?;
        match self.host_data(OP)? {
            HostData::Half(v) => Ok(&v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, self.dtype)),
        }
    }

    /// The contiguous `Bf16` window as raw bits, mutable. Refusals as for
    /// [`Tensor::f32_slice_mut`]; the allocation must be uniquely owned.
    pub fn bf16_slice_mut(&mut self) -> Result<&mut [u16], OjasError> {
        const OP: &str = "Tensor::bf16_slice_mut";
        self.expect_dtype(OP, DType::Bf16)?;
        let w = self.host_window(OP)?;
        let dtype = self.dtype;
        match self.host_data_mut(OP)? {
            HostData::Half(v) => Ok(&mut v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, dtype)),
        }
    }

    /// Mutable `U32` host slice over this tensor's contiguous window.
    pub fn u32_slice_mut(&mut self) -> Result<&mut [u32], OjasError> {
        const OP: &str = "Tensor::u32_slice_mut";
        self.expect_dtype(OP, DType::U32)?;
        let w = self.host_window(OP)?;
        let dtype = self.dtype;
        match self.host_data_mut(OP)? {
            HostData::U32(v) => Ok(&mut v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(OP, dtype)),
        }
    }

    /// Build a contiguous `Fp8E4M3` host tensor from raw E4M3FN bytes, charged to `budget`.
    pub fn from_fp8_bits(bits: &[u8], shape: &[usize], budget: &Budget) -> Result<Self, OjasError> {
        Self::from_fp8_e4m3_bits(bits, shape, budget)
    }

    /// Whether the contiguous `F32` window holds no NaN or infinity, with
    /// the answer for the whole allocation cached on its storage.
    ///
    /// `scan` is called on the window at most once and must return whether
    /// every value it is given is finite. An error it returns is passed on
    /// and caches nothing. It is skipped when a scan of the whole allocation
    /// already found every value finite, which answers for every view of it.
    /// A window that is the whole allocation records its result, so a later
    /// call on it, or on any view of the same storage after a finite result,
    /// does not scan. A smaller window over a storage not known finite is
    /// scanned and records nothing, since values outside it say nothing
    /// about it.
    ///
    /// The result of `scan` is trusted, so it must check every element, with
    /// [`f32_all_finite`] on the whole window or on each piece of it. A scan
    /// that reports `true` for a window holding a NaN or an infinity turns
    /// off NaN refusal for that storage, in every op and every view, until
    /// the storage is next written. Debug builds re-check a `true` result for
    /// the whole allocation and panic on a lie.
    ///
    /// Every mutable access to host elements ([`Tensor::f32_slice_mut`],
    /// [`Tensor::write_f32`]) needs sole ownership of the storage and resets
    /// the cached answer, so a value written after a finite result is
    /// scanned on the next call. Refusals, in order, as for
    /// [`Tensor::f32_slice`].
    pub fn all_finite_cached(
        &self,
        scan: impl FnOnce(&[f32]) -> Result<bool, OjasError>,
    ) -> Result<bool, OjasError> {
        const OP: &str = "Tensor::all_finite_cached";
        let window = self.f32_window(OP)?;
        let whole = match self.host_data(OP)? {
            HostData::F32(v) => window.len() == v.len(),
            _ => return Err(storage_mismatch(OP, self.dtype)),
        };
        match self.storage.finite.load(Ordering::Acquire) {
            FINITE_YES => return Ok(true),
            FINITE_NO if whole => return Ok(false),
            _ => {}
        }
        let finite = scan(window)?;
        if whole {
            debug_assert!(
                !finite || window.iter().all(|x| x.is_finite()),
                "{OP}: scan reported a non-finite window as finite"
            );
            let state = if finite { FINITE_YES } else { FINITE_NO };
            self.storage.finite.store(state, Ordering::Release);
        }
        Ok(finite)
    }

    /// The contiguous `U32` window, borrowed. Refusals as for
    /// [`Tensor::f32_slice`].
    pub fn u32_slice(&self) -> Result<&[u32], OjasError> {
        self.u32_window("Tensor::u32_slice")
    }

    /// The contiguous `F32` window, mutable. Refusals, in order: dtype,
    /// placement, layout, window overflow, a shared allocation, window
    /// bounds. The allocation must be uniquely owned: no clone or view of
    /// this tensor may be alive.
    pub fn f32_slice_mut(&mut self) -> Result<&mut [f32], OjasError> {
        const OP: &str = "Tensor::f32_slice_mut";
        self.expect_dtype(OP, DType::F32)?;
        self.f32_window_mut(OP)
    }

    /// Contiguous `F32` elements in row-major order. The copy is not charged
    /// to a budget, and an allocation the heap refuses is
    /// `CapacityExceeded`, never an abort, as for [`Tensor::to_ne_bytes`].
    pub fn to_f32_vec(&self) -> Result<Vec<f32>, OjasError> {
        try_copy(self.f32_window("Tensor::to_f32_vec")?)
    }

    /// Contiguous `U32` elements in row-major order. Fallible as
    /// [`Tensor::to_f32_vec`].
    pub fn to_u32_vec(&self) -> Result<Vec<u32>, OjasError> {
        try_copy(self.u32_window("Tensor::to_u32_vec")?)
    }

    /// Extract the single `f32` value of a 1-element host `F32` tensor (e.g.
    /// shape `[]`, `[1]`, or `[1, 1]`).
    ///
    /// Refuses device or mapped tensors with [`OjasError::Placement`], non-`F32`
    /// tensors with [`OjasError::Dtype`], and tensors whose element count is not
    /// 1 with [`OjasError::Shape`].
    pub fn item_f32(&self) -> Result<f32, OjasError> {
        const OP: &str = "Tensor::item_f32";
        let slice = self.f32_window(OP)?;
        if slice.len() != 1 {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "expected 1 element, got {} (shape {:?})",
                    slice.len(),
                    self.shape
                ),
            });
        }
        Ok(slice[0])
    }

    /// Extract the single `u32` value of a 1-element host `U32` tensor (e.g.
    /// shape `[]`, `[1]`, or `[1, 1]`).
    ///
    /// Refuses device or mapped tensors with [`OjasError::Placement`], non-`U32`
    /// tensors with [`OjasError::Dtype`], and tensors whose element count is not
    /// 1 with [`OjasError::Shape`].
    pub fn item_u32(&self) -> Result<u32, OjasError> {
        const OP: &str = "Tensor::item_u32";
        let slice = self.u32_window(OP)?;
        if slice.len() != 1 {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "expected 1 element, got {} (shape {:?})",
                    slice.len(),
                    self.shape
                ),
            });
        }
        Ok(slice[0])
    }

    /// The contiguous host window, borrowed read-only, tagged with its
    /// dtype: what a [`crate::HostFold`] is lent. Any dtype. Refusals, in
    /// order: placement (a device or mapped tensor), layout (a strided
    /// view), window bounds.
    pub fn host_slice(&self) -> Result<HostSlice<'_>, OjasError> {
        const OP: &str = "Tensor::host_slice";
        let w = self.host_window(OP)?;
        let range = w.start..w.start + w.len;
        Ok(match (self.host_data(OP)?, self.dtype) {
            (HostData::F32(v), DType::F32) => HostSlice::F32(&v[range]),
            (HostData::F64(v), DType::F64) => HostSlice::F64(&v[range]),
            (HostData::U32(v), DType::U32) => HostSlice::U32(&v[range]),
            (HostData::Half(v), DType::Bf16) => HostSlice::Bf16(&v[range]),
            (HostData::Half(v), DType::F16) => HostSlice::F16(&v[range]),
            (HostData::I8(v), DType::I8) => HostSlice::I8(&v[range]),
            (HostData::I16(v), DType::I16) => HostSlice::I16(&v[range]),
            (HostData::I32(v), DType::I32) => HostSlice::I32(&v[range]),
            (HostData::I64(v), DType::I64) => HostSlice::I64(&v[range]),
            (HostData::U8(v), DType::U8) => HostSlice::U8(&v[range]),
            (HostData::U8(v), DType::Bool) => HostSlice::Bool(&v[range]),
            (HostData::U8(v), DType::Fp8E4M3) => HostSlice::Fp8E4M3(&v[range]),
            (HostData::U8(v), DType::Fp8E5M2) => HostSlice::Fp8E5M2(&v[range]),
            _ => return Err(storage_mismatch(OP, self.dtype)),
        })
    }

    /// Encode the contiguous window, native-endian, into `dst`. Any dtype.
    ///
    /// `dst.len()` must be the window's byte length (element count times
    /// `dtype.size()`), or the call is [`OjasError::Shape`]. The caller
    /// owns `dst`, so the caller decides whether that memory is charged.
    /// Refusals, in order: placement, layout, window bounds, `dst` length.
    pub fn write_ne_bytes(&self, dst: &mut [u8]) -> Result<(), OjasError> {
        const OP: &str = "Tensor::write_ne_bytes";
        let w = self.host_window(OP)?;
        let want = w.len * self.dtype.size();
        if dst.len() != want {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("destination of {} bytes != window {want}", dst.len()),
            });
        }
        match self.host_data(OP)? {
            HostData::F32(v) => {
                let (slots, _) = dst.as_chunks_mut::<4>();
                for (slot, x) in slots.iter_mut().zip(&v[w.start..w.start + w.len]) {
                    *slot = x.to_ne_bytes();
                }
            }
            HostData::F64(v) => {
                let (slots, _) = dst.as_chunks_mut::<8>();
                for (slot, x) in slots.iter_mut().zip(&v[w.start..w.start + w.len]) {
                    *slot = x.to_ne_bytes();
                }
            }
            HostData::U32(v) => {
                let (slots, _) = dst.as_chunks_mut::<4>();
                for (slot, x) in slots.iter_mut().zip(&v[w.start..w.start + w.len]) {
                    *slot = x.to_ne_bytes();
                }
            }
            HostData::Half(v) => {
                let (slots, _) = dst.as_chunks_mut::<2>();
                for (slot, x) in slots.iter_mut().zip(&v[w.start..w.start + w.len]) {
                    *slot = x.to_ne_bytes();
                }
            }
            HostData::I8(v) => {
                for (slot, x) in dst.iter_mut().zip(&v[w.start..w.start + w.len]) {
                    *slot = *x as u8;
                }
            }
            HostData::I16(v) => {
                let (slots, _) = dst.as_chunks_mut::<2>();
                for (slot, x) in slots.iter_mut().zip(&v[w.start..w.start + w.len]) {
                    *slot = x.to_ne_bytes();
                }
            }
            HostData::I32(v) => {
                let (slots, _) = dst.as_chunks_mut::<4>();
                for (slot, x) in slots.iter_mut().zip(&v[w.start..w.start + w.len]) {
                    *slot = x.to_ne_bytes();
                }
            }
            HostData::I64(v) => {
                let (slots, _) = dst.as_chunks_mut::<8>();
                for (slot, x) in slots.iter_mut().zip(&v[w.start..w.start + w.len]) {
                    *slot = x.to_ne_bytes();
                }
            }
            HostData::U8(v) => {
                dst.copy_from_slice(&v[w.start..w.start + w.len]);
            }
        }
        Ok(())
    }

    /// The contiguous window encoded native-endian, in a new vector. Any
    /// dtype. Refusals as for [`Tensor::write_ne_bytes`], all before
    /// anything is allocated; an allocation the allocator refuses is
    /// [`OjasError::CapacityExceeded`] with `cap` and `live` 0, since no
    /// budget is involved. The vector is not charged to any budget: this is for a caller
    /// that hands the bytes on at once, such as a device upload that has
    /// already reserved the device copy.
    pub fn to_ne_bytes(&self) -> Result<Vec<u8>, OjasError> {
        const OP: &str = "Tensor::to_ne_bytes";
        let w = self.host_window(OP)?;
        let len = w.len * self.dtype.size();
        let mut out = Vec::new();
        if out.try_reserve_exact(len).is_err() {
            return Err(OjasError::capacity_exceeded(len as u64, 0, 0));
        }
        out.resize(len, 0);
        self.write_ne_bytes(&mut out)?;
        Ok(out)
    }

    /// The contiguous window encoded native-endian, handed to `sink` in
    /// order, at most `piece` bytes at a time (rounded down to whole
    /// elements, at least one). The host holds one piece, never the window:
    /// for a device upload that writes each piece into mapped or staged
    /// memory as it goes, so no full host copy exists outside the budget, as
    /// [`Tensor::to_ne_bytes`] makes. Any dtype. Refusals, in order:
    /// placement, layout, window bounds, an allocation the allocator refuses
    /// for the piece (`CapacityExceeded`), then whatever `sink` returns,
    /// which stops the walk.
    pub fn for_each_ne_piece(
        &self,
        piece: usize,
        mut sink: impl FnMut(&[u8]) -> Result<(), OjasError>,
    ) -> Result<(), OjasError> {
        const OP: &str = "Tensor::for_each_ne_piece";
        let w = self.host_window(OP)?;
        let size = self.dtype.size();
        let per = (piece / size).max(1).min(w.len.max(1));
        let mut buf = Vec::new();
        if buf.try_reserve_exact(per * size).is_err() {
            return Err(OjasError::capacity_exceeded((per * size) as u64, 0, 0));
        }
        fn walk<T: Copy, const N: usize>(
            values: &[T],
            per: usize,
            buf: &mut Vec<u8>,
            enc: impl Fn(T) -> [u8; N],
            sink: &mut impl FnMut(&[u8]) -> Result<(), OjasError>,
        ) -> Result<(), OjasError> {
            for part in values.chunks(per) {
                buf.clear();
                buf.extend(part.iter().flat_map(|&x| enc(x)));
                sink(buf)?;
            }
            Ok(())
        }
        let range = w.start..w.start + w.len;
        match self.host_data(OP)? {
            HostData::F32(v) => walk(&v[range], per, &mut buf, f32::to_ne_bytes, &mut sink),
            HostData::F64(v) => walk(&v[range], per, &mut buf, f64::to_ne_bytes, &mut sink),
            HostData::U32(v) => walk(&v[range], per, &mut buf, u32::to_ne_bytes, &mut sink),
            HostData::Half(v) => walk(&v[range], per, &mut buf, u16::to_ne_bytes, &mut sink),
            HostData::I8(v) => walk(&v[range], per, &mut buf, i8::to_ne_bytes, &mut sink),
            HostData::I16(v) => walk(&v[range], per, &mut buf, i16::to_ne_bytes, &mut sink),
            HostData::I32(v) => walk(&v[range], per, &mut buf, i32::to_ne_bytes, &mut sink),
            HostData::I64(v) => walk(&v[range], per, &mut buf, i64::to_ne_bytes, &mut sink),
            HostData::U8(v) => walk(&v[range], per, &mut buf, u8::to_ne_bytes, &mut sink),
        }
    }

    /// Replace contiguous `F32` elements. The allocation must be uniquely owned.
    pub fn write_f32(&mut self, values: &[f32]) -> Result<(), OjasError> {
        self.writable_f32(values.len())?.copy_from_slice(values);
        Ok(())
    }

    /// Whether [`Tensor::write_f32`] of `len` values would be accepted, without
    /// writing. It runs the same checks on the same path: `F32`, `len` equal to
    /// the element count, a contiguous host view, and a uniquely owned
    /// allocation.
    ///
    /// A caller that must update several tensors all-or-nothing checks every
    /// target first. Because this takes `&mut self`, no new handle to the
    /// allocation can appear between the check and the write.
    pub fn ensure_writable_f32(&mut self, len: usize) -> Result<(), OjasError> {
        self.writable_f32(len).map(|_| ())
    }

    /// The window [`Tensor::write_f32`] writes: dtype, then `len`, then the
    /// checks of [`Tensor::f32_slice_mut`]. The returned slice has exactly
    /// `len` elements.
    fn writable_f32(&mut self, len: usize) -> Result<&mut [f32], OjasError> {
        const OP: &str = "Tensor::write_f32";
        self.expect_dtype(OP, DType::F32)?;
        let n = self.num_elements()?;
        if len != n {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("data len {len} != shape product {n}"),
            });
        }
        self.f32_window_mut(OP)
    }

    fn expect_dtype(&self, op: &'static str, expected: DType) -> Result<(), OjasError> {
        if self.dtype != expected {
            return Err(OjasError::Dtype {
                op,
                expected,
                got: self.dtype,
            });
        }
        Ok(())
    }

    fn f32_window(&self, op: &'static str) -> Result<&[f32], OjasError> {
        self.expect_dtype(op, DType::F32)?;
        let w = self.host_window(op)?;
        match self.host_data(op)? {
            HostData::F32(v) => Ok(&v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(op, self.dtype)),
        }
    }

    fn u32_window(&self, op: &'static str) -> Result<&[u32], OjasError> {
        self.expect_dtype(op, DType::U32)?;
        let w = self.host_window(op)?;
        match self.host_data(op)? {
            HostData::U32(v) => Ok(&v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(op, self.dtype)),
        }
    }

    /// The dtype is already checked. Placement, layout, window overflow,
    /// sole ownership, then bounds.
    fn f32_window_mut(&mut self, op: &'static str) -> Result<&mut [f32], OjasError> {
        let w = self.host_window(op)?;
        let dtype = self.dtype;
        match self.host_data_mut(op)? {
            HostData::F32(v) => Ok(&mut v[w.start..w.start + w.len]),
            _ => Err(storage_mismatch(op, dtype)),
        }
    }

    /// The contiguous host window, in elements. Placement before layout: a
    /// strided device view reports where it lives.
    fn host_window(&self, op: &'static str) -> Result<Window, OjasError> {
        if let Some(backend) = self.device() {
            return Err(OjasError::Placement {
                op,
                expected: None,
                found: Some(backend),
            });
        }
        if !self.is_contiguous()? {
            return Err(OjasError::Shape {
                op,
                detail: "view is not contiguous".to_string(),
            });
        }
        let nbytes = contiguous_nbytes(&self.shape, self.dtype)?;
        let end = self
            .byte_offset
            .checked_add(nbytes)
            .ok_or_else(|| OjasError::OutOfRange {
                op,
                detail: "window end overflows".to_string(),
            })?;
        let len = self.storage.len();
        if end > len {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("window {end} exceeds storage {len}"),
            });
        }
        let size = self.dtype.size();
        Ok(Window {
            start: self.byte_offset / size,
            len: nbytes / size,
        })
    }

    fn host_data(&self, op: &'static str) -> Result<&HostData, OjasError> {
        if let Some(backend) = self.device() {
            return Err(OjasError::Placement {
                op,
                expected: None,
                found: Some(backend),
            });
        }
        match &self.storage.payload {
            Payload::Host(data) => Ok(data),
            _ => Err(OjasError::Placement {
                op,
                expected: None,
                found: self.device(),
            }),
        }
    }

    /// The whole host allocation, mutable, when this tensor solely owns it.
    ///
    /// The caller may write any element, so the cached result of
    /// [`Tensor::all_finite_cached`] is reset here, once, for every mutator.
    /// Sole ownership means no other handle can be reading the flag.
    fn host_data_mut(&mut self, op: &'static str) -> Result<&mut HostData, OjasError> {
        if let Some(backend) = self.device() {
            return Err(OjasError::Placement {
                op,
                expected: None,
                found: Some(backend),
            });
        }
        let storage = Arc::get_mut(&mut self.storage).ok_or_else(|| OjasError::Shape {
            op,
            detail: "contiguous write requires a uniquely owned allocation".to_string(),
        })?;
        *storage.finite.get_mut() = FINITE_UNKNOWN;
        *storage.compute.get_mut() = COMPUTE_F32;
        match &mut storage.payload {
            Payload::Host(data) => Ok(data),
            Payload::Device(buf) => Err(OjasError::Placement {
                op,
                expected: None,
                found: Some(buf.backend()),
            }),
            Payload::Mapped(buf) => Err(OjasError::Placement {
                op,
                expected: None,
                found: Some(buf.backend()),
            }),
        }
    }

    /// Executes or returns dtype.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Whether another handle (a clone, or a view of the same allocation)
    /// holds this tensor's storage, on the host or a device. An in-place
    /// write to a shared tensor is refused ([`Tensor::f32_slice_mut`],
    /// [`Tensor::device_buffer_mut`]), so a caller that wants to write picks
    /// a handle for which this is false. `true` can go stale when the other
    /// handles drop; `false` holds until this handle is cloned or viewed.
    pub fn shares_allocation(&self) -> bool {
        Arc::strong_count(&self.storage) > 1
    }

    /// [`COMPUTE_F32`] or [`COMPUTE_BF16`]. Views of one allocation agree.
    pub(crate) fn compute_tag(&self) -> u8 {
        self.storage.compute.load(Ordering::Acquire)
    }

    /// Record whether these bits are bf16-rounded. Shared by every view.
    pub(crate) fn set_compute_tag(&self, tag: u8) {
        self.storage.compute.store(tag, Ordering::Release);
    }

    /// An `F32` tensor that [`crate::Autocast`] rounded: every element is a
    /// bf16 value widened back to f32 (`COMPUTE_BF16`). An in-place write
    /// clears it. A backend may multiply two such operands on a bf16 lane:
    /// each product of two bf16 values is exact in f32, so only the order
    /// of the f32 sums differs from the same product on f32 operands.
    pub fn bf16_exact(&self) -> bool {
        self.dtype == DType::F32 && self.compute_tag() == COMPUTE_BF16
    }

    /// An `F32` tensor that [`crate::Autocast`] rounded in [`crate::AutocastMode::F16`]:
    /// every element is an IEEE-754 f16 value widened back to f32 (`COMPUTE_F16`).
    pub fn f16_exact(&self) -> bool {
        self.dtype == DType::F32 && self.compute_tag() == COMPUTE_F16
    }

    /// An `F32` tensor whose elements are `Fp8E4M3`-rounded (`COMPUTE_FP8_E4M3`).
    pub fn fp8_exact(&self) -> bool {
        self.dtype == DType::F32 && self.compute_tag() == COMPUTE_FP8_E4M3
    }
    /// Executes or returns shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Executes or returns strides.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Executes or returns byte offset.
    pub fn byte_offset(&self) -> usize {
        self.byte_offset
    }

    /// Size of the whole allocation in bytes.
    pub fn storage_len(&self) -> usize {
        self.storage.len()
    }

    /// Wrap a fresh device allocation. The whole allocation
    /// (`buffer.byte_len()`) is charged to `budget` until the last view
    /// drops. The view is contiguous from byte 0 and must fit in the
    /// allocation.
    ///
    /// Every call charges. Wrapping one buffer twice (two clones of the same
    /// `Arc`) charges it twice. Share a wrapped buffer with [`Tensor::clone`]
    /// or [`Tensor::view`]; wrap bytes that are already reserved with
    /// [`Tensor::from_device_reserved`].
    pub fn from_device(
        buffer: Arc<dyn DeviceBuffer>,
        shape: &[usize],
        dtype: DType,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        let nbytes_u64 = u64_len(buffer.byte_len(), "Tensor::from_device")?;
        let reservation = budget.try_reserve(nbytes_u64)?;
        Self::from_device_reserved(buffer, shape, dtype, reservation)
    }

    /// Wrap device memory whose bytes the caller already reserved, for
    /// example before allocating on the device. Takes ownership of
    /// `reservation` and does not charge again; the reservation is released
    /// when the last view drops, or immediately if this call fails.
    ///
    /// The reservation must be exactly `buffer.byte_len()` bytes, or the
    /// call is [`OjasError::OutOfRange`]. This is the constructor to re-wrap
    /// a buffer without the second charge that [`Tensor::from_device`] makes.
    pub fn from_device_reserved(
        buffer: Arc<dyn DeviceBuffer>,
        shape: &[usize],
        dtype: DType,
        reservation: Reservation,
    ) -> Result<Self, OjasError> {
        let nbytes_u64 = u64_len(buffer.byte_len(), "Tensor::from_device_reserved")?;
        if reservation.bytes() != nbytes_u64 {
            return Err(OjasError::OutOfRange {
                op: "Tensor::from_device_reserved",
                detail: format!(
                    "reservation of {} bytes != device allocation {nbytes_u64}",
                    reservation.bytes()
                ),
            });
        }
        let strides = contiguous_strides(shape)?;
        let tensor = Self {
            storage: Arc::new(Storage::new(Payload::Device(buffer), reservation)),
            shape: shape.to_vec().into_boxed_slice(),
            strides: strides.into_boxed_slice(),
            dtype,
            byte_offset: 0,
        };
        tensor.check_window()?;
        Ok(tensor)
    }

    /// Wrap a unified memory buffer with reservation charged against budget.
    pub fn from_mapped(
        buffer: Arc<dyn MappedBuffer>,
        shape: &[usize],
        dtype: DType,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        let nbytes_u64 = u64_len(buffer.byte_len(), "Tensor::from_mapped")?;
        let reservation = budget.try_reserve(nbytes_u64)?;
        Self::from_mapped_reserved(buffer, shape, dtype, reservation)
    }

    /// Wrap a unified memory buffer with pre-reserved budget.
    pub fn from_mapped_reserved(
        buffer: Arc<dyn MappedBuffer>,
        shape: &[usize],
        dtype: DType,
        reservation: Reservation,
    ) -> Result<Self, OjasError> {
        let nbytes_u64 = u64_len(buffer.byte_len(), "Tensor::from_mapped_reserved")?;
        if reservation.bytes() != nbytes_u64 {
            return Err(OjasError::OutOfRange {
                op: "Tensor::from_mapped_reserved",
                detail: format!(
                    "reservation of {} bytes != mapped buffer length {nbytes_u64}",
                    reservation.bytes()
                ),
            });
        }
        let strides = contiguous_strides(shape)?;
        let tensor = Self {
            storage: Arc::new(Storage::new(Payload::Mapped(buffer), reservation)),
            shape: shape.to_vec().into_boxed_slice(),
            strides: strides.into_boxed_slice(),
            dtype,
            byte_offset: 0,
        };
        tensor.check_window()?;
        Ok(tensor)
    }

    /// Host tensor that takes the elements and the reservation from
    /// `scratch`. The dtype is `T`'s ([`HostElement::DTYPE`]).
    ///
    /// The scratch is not copied and its budget is not charged again. The
    /// reservation moves into this tensor and is released when the last view
    /// drops. A length (in elements) that is not the element count of `shape`
    /// is [`OjasError::Shape`]; the scratch is dropped and its charge
    /// released. This constructor always builds host memory. Device buffers
    /// stay on [`Tensor::from_device`] and [`Tensor::from_device_reserved`].
    pub fn from_scratch<T: HostElement>(
        scratch: Scratch<T>,
        shape: &[usize],
    ) -> Result<Self, OjasError> {
        let (data, reservation) = scratch.into_raw();
        Self::from_host_parts(
            "Tensor::from_scratch",
            data,
            reservation,
            shape,
            T::DTYPE,
            |data| {
                // `T` is sealed to f32 and u32; the downcast moves the vector,
                // it does not copy its elements.
                let any: Box<dyn Any> = Box::new(data);
                match any.downcast::<Vec<f32>>() {
                    Ok(v) => Some(HostData::F32(*v)),
                    Err(any) => any.downcast::<Vec<u32>>().ok().map(|v| HostData::U32(*v)),
                }
            },
        )
    }

    /// [`Tensor::from_scratch`] for half-width bits: a host tensor of
    /// `dtype`, [`DType::Bf16`] or [`DType::F16`], that takes the `u16` bits
    /// and the reservation from `scratch`. The bits are kept as given.
    ///
    /// `u16` is not a [`HostElement`] because its bits are either dtype, so
    /// the caller names it; any other `dtype` is [`OjasError::Dtype`]. Every
    /// other refusal, and the moved charge, are `from_scratch`'s. A refused
    /// scratch is dropped and its charge released.
    pub fn from_half_scratch(
        scratch: Scratch<u16>,
        dtype: DType,
        shape: &[usize],
    ) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::from_half_scratch";
        let (data, reservation) = scratch.into_raw();
        if !matches!(dtype, DType::Bf16 | DType::F16) {
            drop(data);
            drop(reservation);
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::Bf16,
                got: dtype,
            });
        }
        Self::from_host_parts(OP, data, reservation, shape, dtype, |data| {
            Some(HostData::Half(data))
        })
    }

    /// The checks behind [`Tensor::from_scratch`] and
    /// [`Tensor::from_half_scratch`]: `data` holds the element count of
    /// `shape` and `reservation` charges exactly its bytes as `dtype`, then
    /// `wrap` moves it into host storage. On a refusal `data` is freed before
    /// the reservation releases.
    fn from_host_parts<T>(
        op: &'static str,
        data: Vec<T>,
        reservation: Reservation,
        shape: &[usize],
        dtype: DType,
        wrap: impl FnOnce(Vec<T>) -> Option<HostData>,
    ) -> Result<Self, OjasError> {
        let refuse = |data: Vec<T>, reservation: Reservation, err: OjasError| {
            drop(data);
            drop(reservation);
            Err(err)
        };
        let expected = match num_elements(shape) {
            Ok(n) => n,
            Err(e) => return refuse(data, reservation, e),
        };
        if data.len() != expected {
            let got = data.len();
            return refuse(
                data,
                reservation,
                OjasError::Shape {
                    op,
                    detail: format!("scratch len {got} != shape product {expected}"),
                },
            );
        }
        let nbytes = match contiguous_nbytes(shape, dtype).and_then(|n| u64_len(n, op)) {
            Ok(n) => n,
            Err(e) => return refuse(data, reservation, e),
        };
        if reservation.bytes() != nbytes {
            let held = reservation.bytes();
            return refuse(
                data,
                reservation,
                OjasError::OutOfRange {
                    op,
                    detail: format!("reservation of {held} bytes != scratch bytes {nbytes}"),
                },
            );
        }
        let Some(host) = wrap(data) else {
            return Err(storage_mismatch(op, dtype));
        };
        let strides = contiguous_strides(shape)?;
        let tensor = Self {
            storage: Arc::new(Storage::new(Payload::Host(host), reservation)),
            shape: shape.to_vec().into_boxed_slice(),
            strides: strides.into_boxed_slice(),
            dtype,
            byte_offset: 0,
        };
        tensor.check_window()?;
        Ok(tensor)
    }

    /// Backend that owns the memory, or `None` for host memory.
    pub fn device(&self) -> Option<BackendId> {
        match &self.storage.payload {
            Payload::Host(_) => None,
            Payload::Device(buf) => Some(buf.backend()),
            Payload::Mapped(buf) => Some(buf.backend()),
        }
    }

    /// The device allocation behind this view, or `None` for host memory.
    pub fn device_buffer(&self) -> Option<&Arc<dyn DeviceBuffer>> {
        match &self.storage.payload {
            Payload::Host(_) => None,
            Payload::Device(buf) => Some(buf),
            Payload::Mapped(_) => None,
        }
    }

    /// The mapped buffer behind this view, or `None` if the tensor is not mapped.
    pub fn mapped_buffer(&self) -> Option<&Arc<dyn MappedBuffer>> {
        match &self.storage.payload {
            Payload::Mapped(buf) => Some(buf),
            _ => None,
        }
    }

    /// Exclusive access to the device allocation, for an in-place update.
    ///
    /// Succeeds only when this tensor is the sole owner of its storage and
    /// the storage holds the only `Arc` to the device buffer, so no clone,
    /// view or outside handle can observe the write. A host tensor is
    /// [`OjasError::Placement`]; a shared device tensor is
    /// [`OjasError::Shape`] naming the sharing. Downcast with
    /// [`DeviceBuffer::as_any`] or [`DeviceBuffer::as_any_mut`].
    pub fn device_buffer_mut(&mut self) -> Result<&mut dyn DeviceBuffer, OjasError> {
        const OP: &str = "Tensor::device_buffer_mut";
        if self.device().is_none() {
            return Err(OjasError::Placement {
                op: OP,
                expected: None,
                found: None,
            });
        }
        let storage = Arc::get_mut(&mut self.storage).ok_or_else(|| OjasError::Shape {
            op: OP,
            detail: "device storage is shared with another tensor view".to_string(),
        })?;
        // An in-place device write can destroy bf16-exactness. Clear the tag
        // before the caller receives the buffer, including when the buffer
        // Arc is shared and the call then refuses: a cleared tag only causes
        // a later cast, and that cast is idempotent.
        *storage.compute.get_mut() = COMPUTE_F32;
        match &mut storage.payload {
            Payload::Host(_) => Err(OjasError::Placement {
                op: OP,
                expected: None,
                found: None,
            }),
            Payload::Device(buf) => match Arc::get_mut(buf) {
                Some(buf) => Ok(buf),
                None => Err(OjasError::Shape {
                    op: OP,
                    detail: "device buffer is shared with another Arc<dyn DeviceBuffer>"
                        .to_string(),
                }),
            },
            Payload::Mapped(buf) => match Arc::get_mut(buf) {
                Some(buf) => Ok(buf),
                None => Err(OjasError::Shape {
                    op: OP,
                    detail: "mapped buffer is shared with another Arc<dyn MappedBuffer>"
                        .to_string(),
                }),
            },
        }
    }

    /// Acquire a shared read lease over mapped or host memory.
    ///
    /// For a mapped tensor the lease is [`MappedBuffer::host_read`] as given:
    /// it covers the base allocation, not this view's window, and the caller
    /// applies [`Tensor::byte_offset`] and the strides itself. Nothing is
    /// copied and no budget is charged, and a non-contiguous view is not
    /// refused. A host tensor's lease holds the view's window as a copy. Use
    /// [`Tensor::host_view_window`] for a lease narrowed to the window.
    pub fn host_view(&self) -> Result<Box<dyn HostLease>, OjasError> {
        match &self.storage.payload {
            Payload::Mapped(mbuf) => mbuf.host_read().map_err(|e| e.into_ojas(mbuf.backend())),
            Payload::Host(_) => {
                let bytes = self.to_ne_bytes()?;
                let f32s = if self.dtype == DType::F32 {
                    Some(self.f32_slice()?.to_vec())
                } else {
                    None
                };
                let u32s = if self.dtype == DType::U32 {
                    Some(self.u32_slice()?.to_vec())
                } else {
                    None
                };
                Ok(Box::new(HostSliceLease { bytes, f32s, u32s }))
            }
            Payload::Device(buf) => Err(OjasError::Placement {
                op: "Tensor::host_view",
                expected: None,
                found: Some(buf.backend()),
            }),
        }
    }

    /// Acquire a shared read lease narrowed to this view's window.
    ///
    /// A mapped tensor's lease is the zero-copy borrow
    /// [`MappedBuffer::host_read`] gives (it waits for the device's last
    /// submitted write, refuses one not yet submitted, as
    /// [`Tensor::to_host`] says, and holds the buffer's fence while it
    /// lives), sliced to the
    /// view's `byte_offset` and contiguous length; no bytes are copied and no
    /// budget is charged. A non-contiguous mapped view is
    /// [`OjasError::Shape`], since its window is not one run of bytes
    /// ([`Tensor::to_host`] is the way to read it), and a window past the
    /// lease is [`OjasError::OutOfRange`]. A host tensor's lease already holds
    /// exactly its window, so it is [`Tensor::host_view`] unchanged (a
    /// non-contiguous host view is refused there); a device tensor is
    /// [`OjasError::Placement`].
    pub fn host_view_window(&self) -> Result<Box<dyn HostLease>, OjasError> {
        match &self.storage.payload {
            Payload::Mapped(mbuf) => {
                const OP: &str = "Tensor::host_view_window";
                if !self.is_contiguous()? {
                    return Err(OjasError::Shape {
                        op: OP,
                        detail: "a non-contiguous mapped view is not one run of bytes; \
                                 use Tensor::to_host for a host snapshot"
                            .to_string(),
                    });
                }
                let len = contiguous_nbytes(&self.shape, self.dtype)?;
                let end =
                    self.byte_offset
                        .checked_add(len)
                        .ok_or_else(|| OjasError::OutOfRange {
                            op: OP,
                            detail: "window end overflows".to_string(),
                        })?;
                let lease = mbuf.host_read().map_err(|e| e.into_ojas(mbuf.backend()))?;
                if end > lease.as_bytes().len() {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!(
                            "window {end} exceeds the leased {} bytes",
                            lease.as_bytes().len()
                        ),
                    });
                }
                Ok(Box::new(WindowedLease {
                    inner: lease,
                    start: self.byte_offset,
                    end,
                }))
            }
            Payload::Host(_) | Payload::Device(_) => self.host_view(),
        }
    }

    /// Host copy with the same shape. A host tensor is returned as a cheap
    /// clone that shares storage. A device or mapped tensor is read back into
    /// a `Payload::Host` snapshot and counted in
    /// [`crate::Budget::device_readbacks`] on `budget`; the result has
    /// `device() == None` and is unchanged by any later device write. A
    /// contiguous view copies only its window; a strided one copies the whole
    /// allocation and keeps its strides.
    ///
    /// A mapped tensor is read through [`MappedBuffer::host_read`], the lease
    /// that waits for the device's last write; the lease is dropped once the
    /// bytes are copied. The zero-copy borrow is [`Tensor::host_view`]. The
    /// lease waits only on submitted work: if a device has recorded work on
    /// the buffer and not committed it, the read is refused
    /// (the HAL rule in `ojas-core/src/hal.rs`, "Never wait on an uncommitted
    /// value"), and the caller
    /// has that device commit first (Metal's `MetalBackend::flush`;
    /// [`BackendCore::download`](crate::BackendCore::download) does it).
    ///
    /// A device window is read with [`DeviceBuffer::read_bytes`] in pieces of at
    /// most [`READBACK_CHUNK_BYTES`], each decoded straight into the typed
    /// result, which is reserved up front and never zero-filled, so each
    /// result byte is written once. `budget` is charged for the result and
    /// for one piece; the piece's charge is released before this returns, so
    /// the peak is the window plus one piece, not twice the window. A mapped
    /// window is decoded straight from the lease, so only the result is
    /// charged. A short read is [`OjasError::Backend`] and nothing is kept.
    ///
    /// On a device tensor this is a raw read, like
    /// [`DeviceBuffer::read_bytes`]: the bytes come back as written, a
    /// non-finite value included, and a fault an op raised on the output is
    /// not checked here. It stays pending for the backend to report, at the
    /// points listed on [`DeviceBuffer::read_bytes`]. A caller that needs
    /// checked bytes uses
    /// [`BackendCore::download`](crate::BackendCore::download), or syncs
    /// before reading.
    pub fn to_host(&self, budget: &Budget) -> Result<Self, OjasError> {
        self.to_host_with(budget, &mut |buf, offset, len| buf.read_bytes(offset, len))
    }

    /// [`Self::to_host`] with the device reads supplied by the caller:
    /// `read(offset, len)` returns `len` bytes at `offset` of the device
    /// allocation, in the same pieces `to_host` asks for, in place of
    /// [`DeviceBuffer::read_bytes`]. A backend whose own read yields more than
    /// bytes (a deferred-fault mask, say) takes it from the closure's
    /// captures instead of a side channel. Windowing, budget charges, the
    /// short-read check and the [`crate::Budget::device_readbacks`] count are
    /// exactly `to_host`'s, and this is where a tensor read counts it (a backend's own lend
    /// route counts its copies with [`crate::Budget::record_readback`]). A
    /// host tensor is cloned without calling `read`; a mapped one is read
    /// from its lease, also without it.
    pub fn to_host_via(
        &self,
        budget: &Budget,
        mut read: impl FnMut(usize, usize) -> Result<Vec<u8>, OjasError>,
    ) -> Result<Self, OjasError> {
        self.to_host_with(budget, &mut |_, offset, len| read(offset, len))
    }

    fn to_host_with(
        &self,
        budget: &Budget,
        read: &mut DeviceReader<'_>,
    ) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::to_host";
        enum Source<'a> {
            Device(&'a Arc<dyn DeviceBuffer>),
            Lease(Box<dyn HostLease>),
        }
        let (src, backend, total) = match &self.storage.payload {
            Payload::Host(_) => return Ok(self.clone()),
            Payload::Mapped(mbuf) => {
                // The read lease the HAL defines for exactly this: a borrow
                // valid only after the device finished its last write.
                // Waiting on `Timeline::current_value()` could not provide
                // that -- it is the value already *completed*, and
                // `Timeline::wait` returns without blocking on a value already
                // reached.
                let lease = mbuf.host_read().map_err(|e| e.into_ojas(mbuf.backend()))?;
                if lease.as_bytes().len() < mbuf.byte_len() {
                    return Err(OjasError::Backend {
                        id: mbuf.backend(),
                        detail: format!(
                            "host_read lease holds {} bytes, the mapped buffer has {}",
                            lease.as_bytes().len(),
                            mbuf.byte_len()
                        ),
                    });
                }
                (Source::Lease(lease), mbuf.backend(), mbuf.byte_len())
            }
            Payload::Device(buf) => (Source::Device(buf), buf.backend(), buf.byte_len()),
        };
        let (offset, len, strides, byte_offset) = if self.is_contiguous()? {
            let len = contiguous_nbytes(&self.shape, self.dtype)?;
            let strides = self.strides.to_vec();
            (self.byte_offset, len, strides, 0)
        } else {
            (0, total, self.strides.to_vec(), self.byte_offset)
        };
        let end = offset
            .checked_add(len)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "window end overflows".to_string(),
            })?;
        if end > total {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("window {end} exceeds device storage {total}"),
            });
        }
        if !len.is_multiple_of(self.dtype.size()) {
            return Err(OjasError::Backend {
                id: backend,
                detail: format!(
                    "device allocation of {len} bytes is not a whole number of {:?} elements",
                    self.dtype
                ),
            });
        }
        let len_u64 = u64_len(len, OP)?;
        let size = self.dtype.size();
        let reservation = budget.try_reserve(len_u64)?;
        let chunk_len = len.min(READBACK_CHUNK_BYTES);
        // Only a device read copies through a transient piece.
        let transient = match &src {
            Source::Device(_) => Some(budget.try_reserve(u64_len(chunk_len, OP)?)?),
            Source::Lease(_) => None,
        };
        // Reserved, not zeroed: the pieces below append every element once.
        let Some(mut data) = HostData::try_with_capacity(self.dtype, len / size) else {
            drop(transient);
            drop(reservation);
            return Err(OjasError::capacity_exceeded(
                len_u64,
                budget.cap_bytes(),
                budget.live_bytes()?,
            ));
        };
        let mut done = 0usize;
        while done < len {
            let n = (len - done).min(chunk_len);
            match &src {
                Source::Device(buf) => {
                    let bytes = read(buf, offset + done, n)?;
                    if bytes.len() != n {
                        return Err(OjasError::Backend {
                            id: backend,
                            detail: format!(
                                "read_bytes returned {} bytes, asked {n} at offset {}",
                                bytes.len(),
                                offset + done
                            ),
                        });
                    }
                    data.extend_decoded(&bytes, Endian::Native);
                }
                Source::Lease(lease) => {
                    // `end <= total <= lease length` was checked above.
                    let from = offset + done;
                    data.extend_decoded(&lease.as_bytes()[from..from + n], Endian::Native);
                }
            }
            done += n;
        }
        drop(transient);
        drop(src);
        budget.record_readback(len_u64);
        let host = Self {
            storage: Arc::new(Storage::new(Payload::Host(data), reservation)),
            shape: self.shape.clone(),
            strides: strides.into_boxed_slice(),
            dtype: self.dtype,
            byte_offset,
        };
        host.check_window()?;
        Ok(host)
    }

    /// Executes or returns num elements.
    pub fn num_elements(&self) -> Result<usize, OjasError> {
        num_elements(&self.shape)
    }

    /// Executes or returns is contiguous.
    pub fn is_contiguous(&self) -> Result<bool, OjasError> {
        let expect = contiguous_strides(&self.shape)?;
        Ok(self.strides.as_ref() == expect.as_slice())
    }

    /// Absolute byte offset of `index` (row-major index into the view, not into the allocation).
    pub fn element_byte_offset(&self, index: &[usize]) -> Result<usize, OjasError> {
        if index.len() != self.shape.len() {
            return Err(OjasError::Shape {
                op: "Tensor::element_byte_offset",
                detail: format!(
                    "index rank {} != shape rank {}",
                    index.len(),
                    self.shape.len()
                ),
            });
        }
        let mut elem = 0usize;
        for (axis, (&idx, &dim)) in index.iter().zip(self.shape.iter()).enumerate() {
            if idx >= dim {
                return Err(OjasError::OutOfRange {
                    op: "Tensor::element_byte_offset",
                    detail: format!("index[{axis}]={idx} >= dim {dim}"),
                });
            }
            let stride = *self.strides.get(axis).ok_or_else(|| OjasError::Shape {
                op: "Tensor::element_byte_offset",
                detail: format!("missing stride for axis {axis}"),
            })?;
            let term = idx
                .checked_mul(stride)
                .ok_or_else(|| OjasError::OutOfRange {
                    op: "Tensor::element_byte_offset",
                    detail: format!("index[{axis}] * stride overflows"),
                })?;
            elem = elem
                .checked_add(term)
                .ok_or_else(|| OjasError::OutOfRange {
                    op: "Tensor::element_byte_offset",
                    detail: "element index overflows".to_string(),
                })?;
        }
        let bytes = elem
            .checked_mul(self.dtype.size())
            .ok_or_else(|| OjasError::OutOfRange {
                op: "Tensor::element_byte_offset",
                detail: "element byte offset overflows".to_string(),
            })?;
        self.byte_offset
            .checked_add(bytes)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "Tensor::element_byte_offset",
                detail: "absolute byte offset overflows".to_string(),
            })
    }

    /// The same elements, in the same row-major order, viewed as `shape`.
    ///
    /// No copy: the result shares this tensor's storage and byte offset, and
    /// has contiguous strides. A non-contiguous view, or a `shape` whose
    /// element count differs, is [`OjasError::Shape`]; a `shape` whose
    /// element count overflows is [`OjasError::OutOfRange`].
    pub fn reshape(&self, shape: &[usize]) -> Result<Self, OjasError> {
        const OP: &str = "Tensor::reshape";
        let want = num_elements(shape)?;
        let have = self.num_elements()?;
        if have != want {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "cannot view {:?} ({have} elements) as {shape:?}",
                    self.shape
                ),
            });
        }
        if !self.is_contiguous()? {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("view {:?} is not contiguous", self.shape),
            });
        }
        self.view(shape, &contiguous_strides(shape)?, self.byte_offset)
    }

    /// New metadata over the same allocation.
    ///
    /// `byte_offset` is absolute. It does not add to [`Tensor::byte_offset`].
    /// It must be a multiple of the dtype size, or the call is [`OjasError::OutOfRange`].
    pub fn view(
        &self,
        shape: &[usize],
        strides: &[usize],
        byte_offset: usize,
    ) -> Result<Self, OjasError> {
        if shape.len() != strides.len() {
            return Err(OjasError::Shape {
                op: "Tensor::view",
                detail: format!("rank {} != stride rank {}", shape.len(), strides.len()),
            });
        }
        let viewed = Self {
            storage: Arc::clone(&self.storage),
            shape: shape.to_vec().into_boxed_slice(),
            strides: strides.to_vec().into_boxed_slice(),
            dtype: self.dtype,
            byte_offset,
        };
        viewed.check_window()?;
        Ok(viewed)
    }

    /// Same as [`Tensor::view`], but `extra_byte_offset` is added to the current offset.
    pub fn narrow(
        &self,
        extra_byte_offset: usize,
        shape: &[usize],
        strides: &[usize],
    ) -> Result<Self, OjasError> {
        let byte_offset = self
            .byte_offset
            .checked_add(extra_byte_offset)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "Tensor::narrow",
                detail: "byte offset overflow".to_string(),
            })?;
        self.view(shape, strides, byte_offset)
    }

    fn check_window(&self) -> Result<(), OjasError> {
        window_fits(
            self.storage.len(),
            self.dtype,
            &self.shape,
            &self.strides,
            self.byte_offset,
        )
    }
}

fn window_fits(
    storage_len: usize,
    dtype: DType,
    shape: &[usize],
    strides: &[usize],
    byte_offset: usize,
) -> Result<(), OjasError> {
    if shape.len() != strides.len() {
        return Err(OjasError::Shape {
            op: "Tensor::window",
            detail: format!("rank {} != stride rank {}", shape.len(), strides.len()),
        });
    }
    if byte_offset > storage_len {
        return Err(OjasError::OutOfRange {
            op: "Tensor::window",
            detail: format!("byte_offset {byte_offset} > storage {storage_len}"),
        });
    }
    if !byte_offset.is_multiple_of(dtype.size()) {
        return Err(OjasError::OutOfRange {
            op: "Tensor::window",
            detail: format!(
                "byte_offset {byte_offset} is not a multiple of {dtype:?} size {}",
                dtype.size()
            ),
        });
    }
    if shape.contains(&0) {
        return Ok(());
    }
    let mut max_elem = 0usize;
    for (axis, (&dim, &stride)) in shape.iter().zip(strides.iter()).enumerate() {
        let last = dim - 1;
        let term = last
            .checked_mul(stride)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "Tensor::window",
                detail: format!("axis {axis} extent overflows"),
            })?;
        max_elem = max_elem
            .checked_add(term)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "Tensor::window",
                detail: "view extent overflows".to_string(),
            })?;
    }
    let elem = dtype.size();
    let span = max_elem
        .checked_add(1)
        .and_then(|n| n.checked_mul(elem))
        .ok_or_else(|| OjasError::OutOfRange {
            op: "Tensor::window",
            detail: "view byte span overflows".to_string(),
        })?;
    let end = byte_offset
        .checked_add(span)
        .ok_or_else(|| OjasError::OutOfRange {
            op: "Tensor::window",
            detail: "view end overflows".to_string(),
        })?;
    if end > storage_len {
        return Err(OjasError::OutOfRange {
            op: "Tensor::window",
            detail: format!("view end {end} > storage {storage_len}"),
        });
    }
    Ok(())
}

pub(crate) fn contiguous_strides(shape: &[usize]) -> Result<Vec<usize>, OjasError> {
    let mut strides = vec![0; shape.len()];
    let mut acc = 1usize;
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        // The product over every axis is not a stride; do not refuse it here.
        if i == 0 {
            break;
        }
        acc = acc
            .checked_mul(shape[i])
            .ok_or_else(|| OjasError::OutOfRange {
                op: "contiguous_strides",
                detail: "shape product overflows".to_string(),
            })?;
    }
    Ok(strides)
}

fn num_elements(shape: &[usize]) -> Result<usize, OjasError> {
    shape_product(shape)
}

fn contiguous_nbytes(shape: &[usize], dtype: DType) -> Result<usize, OjasError> {
    num_elements(shape)?
        .checked_mul(dtype.size())
        .ok_or_else(|| OjasError::OutOfRange {
            op: "contiguous_nbytes",
            detail: "byte length overflows".to_string(),
        })
}

/// A host storage whose element type is not the tensor's dtype. Every
/// constructor picks the variant from the dtype and a view never changes
/// it, so this is unreachable; it is reported, not a panic.
fn storage_mismatch(op: &'static str, dtype: DType) -> OjasError {
    OjasError::Shape {
        op,
        detail: format!("host storage does not hold {dtype:?} elements"),
    }
}

fn u64_len(nbytes: usize, op: &'static str) -> Result<u64, OjasError> {
    u64::try_from(nbytes).map_err(|_| OjasError::OutOfRange {
        op,
        detail: "byte length does not fit in u64".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn f32_tensor(n: usize, budget: &Budget) -> Tensor {
        let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
        Tensor::from_f32(&data, &[n], budget).unwrap()
    }

    #[test]
    fn misaligned_byte_offset_is_refused() {
        let budget = Budget::new(1 << 20);
        let t = f32_tensor(4, &budget);
        for offset in [1usize, 2, 3, 5, 7] {
            let err = t.view(&[1], &[1], offset).unwrap_err();
            assert!(
                matches!(err, OjasError::OutOfRange { .. }),
                "{offset}: {err}"
            );
            let err = t.narrow(offset, &[1], &[1]).unwrap_err();
            assert!(
                matches!(err, OjasError::OutOfRange { .. }),
                "{offset}: {err}"
            );
        }
        let aligned = t.narrow(4, &[3], &[1]).unwrap();
        assert_eq!(aligned.to_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
        let empty_at_end = t.view(&[0], &[1], 16).unwrap();
        assert_eq!(empty_at_end.to_f32_vec().unwrap(), Vec::<f32>::new());
        assert!(t.view(&[0], &[1], 14).is_err());
    }

    #[test]
    fn is_contiguous_does_not_overflow_on_unused_outer_product() {
        let budget = Budget::new(1 << 20);
        let t = f32_tensor(2, &budget);
        let broadcast = t.view(&[usize::MAX, 2], &[0, 1], 0).unwrap();
        assert!(!broadcast.is_contiguous().unwrap());
        let err = broadcast.f32_slice().unwrap_err();
        assert!(matches!(err, OjasError::Shape { .. }), "{err}");
        assert_eq!(
            broadcast.element_byte_offset(&[usize::MAX - 1, 1]).unwrap(),
            4
        );
    }

    #[test]
    fn zero_dim_num_elements_is_zero_even_with_huge_dims() {
        let budget = Budget::new(1 << 20);
        let t = f32_tensor(2, &budget);
        let empty = t.view(&[usize::MAX, usize::MAX, 0], &[0, 0, 1], 0).unwrap();
        assert_eq!(empty.num_elements().unwrap(), 0);
        assert!(empty.is_contiguous().unwrap());
        assert_eq!(empty.to_f32_vec().unwrap(), Vec::<f32>::new());
        let err = Tensor::zeros(&[0, usize::MAX, usize::MAX], DType::F32, &budget).unwrap_err();
        assert!(matches!(err, OjasError::OutOfRange { .. }), "{err}");
        let zeros = Tensor::zeros(&[usize::MAX, 0, usize::MAX], DType::F32, &budget).unwrap();
        assert_eq!(zeros.strides(), &[0, usize::MAX, 1]);
        let zeros = Tensor::zeros(&[usize::MAX, usize::MAX, 0], DType::F32, &budget).unwrap();
        assert_eq!(zeros.num_elements().unwrap(), 0);
        assert_eq!(zeros.storage_len(), 0);
        assert_eq!(budget.live_bytes().unwrap(), 8);
    }

    #[test]
    fn allocation_failure_reports_live_before_request() {
        let budget = Budget::new(u64::MAX);
        let _held = budget.try_reserve(16).unwrap();
        let elems = isize::MAX as usize / 4 + 1;
        let err = Tensor::zeros(&[elems], DType::F32, &budget).unwrap_err();
        match err {
            OjasError::CapacityExceeded {
                requested,
                cap,
                live,
                ..
            } => {
                assert_eq!(requested, (elems * 4) as u64);
                assert_eq!(cap, u64::MAX);
                assert_eq!(live, 16);
            }
            other => panic!("unexpected {other}"),
        }
        assert_eq!(budget.live_bytes().unwrap(), 16);
    }

    #[test]
    fn overflowing_shapes_are_errors_not_panics() {
        let budget = Budget::new(u64::MAX);
        let shapes: [&[usize]; 5] = [
            &[usize::MAX, 2],
            &[usize::MAX / 2 + 1, 2],
            &[usize::MAX / 4 + 1],
            &[1 << 32, 1 << 32],
            &[usize::MAX, usize::MAX, usize::MAX],
        ];
        for shape in shapes {
            for dtype in [DType::F32, DType::Bf16, DType::F16, DType::U32] {
                let err = Tensor::zeros(shape, dtype, &budget).unwrap_err();
                assert!(
                    matches!(
                        err,
                        OjasError::OutOfRange { .. } | OjasError::CapacityExceeded { .. }
                    ),
                    "{shape:?} {dtype:?}: {err}"
                );
            }
        }
        assert_eq!(budget.live_bytes().unwrap(), 0);
        let t = f32_tensor(4, &budget);
        assert!(t.view(&[2], &[usize::MAX], 0).is_err());
        assert!(t.view(&[usize::MAX], &[1], 0).is_err());
        assert!(t.view(&[1], &[1], usize::MAX).is_err());
        assert!(t.narrow(usize::MAX, &[1], &[1]).is_err());
        assert!(t
            .narrow(4, &[1], &[1])
            .unwrap()
            .narrow(usize::MAX - 3, &[1], &[1])
            .is_err());
        assert!(t.view(&[2, 2], &[1], 0).is_err());
        assert!(t.element_byte_offset(&[4]).is_err());
        assert!(t.element_byte_offset(&[0, 0]).is_err());
        assert!(t.element_byte_offset(&[usize::MAX]).is_err());
    }

    #[test]
    fn scalar_and_empty_round_trip() {
        let budget = Budget::new(64);
        let scalar = Tensor::from_f32(&[f32::NAN], &[], &budget).unwrap();
        assert_eq!(scalar.num_elements().unwrap(), 1);
        assert!(scalar.to_f32_vec().unwrap()[0].is_nan());
        let empty = Tensor::from_u32(&[], &[3, 0], &budget).unwrap();
        assert_eq!(empty.to_u32_vec().unwrap(), Vec::<u32>::new());
        assert!(Tensor::from_f32(&[1.0], &[0], &budget).is_err());
        assert!(Tensor::from_u32(&[1, 2], &[3], &budget).is_err());
        let specials = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            f32::MIN_POSITIVE / 2.0,
        ];
        let t = Tensor::from_f32(&specials, &[4], &budget).unwrap();
        let back = t.to_f32_vec().unwrap();
        for (a, b) in specials.iter().zip(back.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert!(t.to_u32_vec().is_err());
    }

    #[test]
    fn write_requires_unique_owner_and_matching_len() {
        let budget = Budget::new(1 << 10);
        let mut t = f32_tensor(3, &budget);
        assert!(t.write_f32(&[1.0, 2.0]).is_err());
        let shared = t.clone();
        assert!(t.write_f32(&[1.0, 2.0, 3.0]).is_err());
        drop(shared);
        t.write_f32(&[7.0, 8.0, 9.0]).unwrap();
        assert_eq!(t.to_f32_vec().unwrap(), vec![7.0, 8.0, 9.0]);
        let mut u = Tensor::from_u32(&[1], &[1], &budget).unwrap();
        assert!(u.write_f32(&[1.0]).is_err());
    }

    #[test]
    fn reshape_is_a_shared_contiguous_view_or_a_refusal() {
        let budget = Budget::new(1 << 10);
        let values: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let t = Tensor::from_f32(&values, &[2, 3, 4], &budget).unwrap();
        let live = budget.live_bytes().unwrap();

        let r = t.reshape(&[6, 4]).unwrap();
        assert_eq!(r.shape(), &[6, 4]);
        assert_eq!(r.strides(), &[4, 1]);
        assert_eq!(r.to_f32_vec().unwrap(), values);
        assert_eq!(budget.live_bytes().unwrap(), live, "reshape copied");
        assert_eq!(t.reshape(&[24]).unwrap().to_f32_vec().unwrap(), values);
        assert_eq!(t.reshape(&[1, 24, 1]).unwrap().strides(), &[24, 1, 1]);

        // A contiguous window keeps its byte offset.
        let row = t.narrow(4 * 12, &[3, 4], &[4, 1]).unwrap();
        let flat = row.reshape(&[12]).unwrap();
        assert_eq!(flat.byte_offset(), 48);
        assert_eq!(flat.to_f32_vec().unwrap(), values[12..].to_vec());

        let refused = |r: Result<Tensor, OjasError>, want: &str| match r {
            Err(OjasError::Shape { op, detail }) => {
                assert_eq!(op, "Tensor::reshape");
                assert!(detail.contains(want), "{detail}");
            }
            other => panic!("expected Shape ({want}), got {other:?}"),
        };
        refused(t.reshape(&[5, 5]), "elements");
        refused(t.reshape(&[]), "elements");
        refused(t.reshape(&[2, 0, 4]), "elements");
        // A transposed view of the same storage is not contiguous.
        let transposed = t.view(&[4, 6], &[1, 4], 0).unwrap();
        refused(transposed.reshape(&[24]), "not contiguous");
        assert!(matches!(
            t.reshape(&[usize::MAX, 2]),
            Err(OjasError::OutOfRange { .. })
        ));
    }

    #[test]
    fn ensure_writable_agrees_with_write_and_never_writes() {
        let budget = Budget::new(1 << 10);
        let mut t = f32_tensor(3, &budget);
        let before = t.to_f32_vec().unwrap();
        // Wrong length, shared allocation, narrowed view of a live parent,
        // and a non-F32 tensor: each is refused by both calls.
        assert!(t.ensure_writable_f32(2).is_err());
        let shared = t.clone();
        assert!(t.ensure_writable_f32(3).is_err());
        assert!(t.write_f32(&[0.0; 3]).is_err());
        drop(shared);
        let parent = f32_tensor(4, &budget);
        let mut view = parent.narrow(4, &[2], &[1]).unwrap();
        assert!(view.ensure_writable_f32(2).is_err());
        assert!(view.write_f32(&[0.0; 2]).is_err());
        let mut u = Tensor::from_u32(&[1], &[1], &budget).unwrap();
        assert!(u.ensure_writable_f32(1).is_err());
        // Accepted: and the check alone changes nothing.
        t.ensure_writable_f32(3).unwrap();
        assert_eq!(t.to_f32_vec().unwrap(), before);
        t.write_f32(&[4.0, 5.0, 6.0]).unwrap();
        assert_eq!(t.to_f32_vec().unwrap(), vec![4.0, 5.0, 6.0]);
    }

    #[test]
    fn budget_is_released_when_last_view_drops() {
        let budget = Budget::new(64);
        let t = f32_tensor(4, &budget);
        let view = t.narrow(8, &[2], &[1]).unwrap();
        drop(t);
        assert_eq!(budget.live_bytes().unwrap(), 16);
        assert_eq!(view.to_f32_vec().unwrap(), vec![2.0, 3.0]);
        drop(view);
        assert_eq!(budget.live_bytes().unwrap(), 0);
        assert!(Tensor::zeros(&[17], DType::F32, &budget).is_err());
        assert_eq!(budget.live_bytes().unwrap(), 0);
    }

    fn reference_fits(
        storage_len: usize,
        size: usize,
        shape: &[usize],
        strides: &[usize],
        off: usize,
    ) -> bool {
        if !off.is_multiple_of(size) || off > storage_len {
            return false;
        }
        if shape.contains(&0) {
            return true;
        }
        let mut max_elem: u128 = 0;
        for (&d, &s) in shape.iter().zip(strides) {
            match (d as u128 - 1)
                .checked_mul(s as u128)
                .and_then(|t| max_elem.checked_add(t))
            {
                Some(m) => max_elem = m,
                None => return false,
            }
        }
        (max_elem + 1)
            .checked_mul(size as u128)
            .and_then(|span| span.checked_add(off as u128))
            .is_some_and(|end| end <= storage_len as u128)
    }

    #[test]
    fn randomized_views_match_reference_bounds() {
        let budget = Budget::new(1 << 20);
        let base = f32_tensor(64, &budget);
        let mut rng = SplitMix64(0x0BAD_5EED);
        let edge = [
            0usize,
            1,
            2,
            3,
            63,
            64,
            65,
            usize::MAX / 4,
            usize::MAX - 1,
            usize::MAX,
        ];
        for _ in 0..20_000 {
            let rank = rng.below(4) as usize;
            let pick = |rng: &mut SplitMix64| {
                if rng.below(4) == 0 {
                    edge[rng.below(edge.len() as u64) as usize]
                } else {
                    rng.below(9) as usize
                }
            };
            let shape: Vec<usize> = (0..rank).map(|_| pick(&mut rng)).collect();
            let strides: Vec<usize> = (0..rank).map(|_| pick(&mut rng)).collect();
            let off = if rng.below(2) == 0 {
                pick(&mut rng).wrapping_mul(4)
            } else {
                pick(&mut rng)
            };
            let expect = reference_fits(256, 4, &shape, &strides, off);
            let got = base.view(&shape, &strides, off);
            assert_eq!(got.is_ok(), expect, "{shape:?} {strides:?} {off}");
            if let Ok(v) = got {
                if v.num_elements().unwrap_or(0) > 0 {
                    let last: Vec<usize> = shape.iter().map(|d| d - 1).collect();
                    let at = v.element_byte_offset(&last).unwrap();
                    assert!(at + 4 <= v.storage_len());
                }
                if v.is_contiguous().unwrap_or(false) {
                    let n = v.to_f32_vec().unwrap().len();
                    assert_eq!(n, v.num_elements().unwrap());
                }
            }
        }
    }

    #[derive(Debug)]
    struct FakeDevice {
        bytes: Vec<u8>,
        short_read: bool,
        reads: AtomicU64,
    }

    impl DeviceBuffer for FakeDevice {
        fn backend(&self) -> BackendId {
            BackendId::Wgpu
        }
        fn byte_len(&self) -> usize {
            self.bytes.len()
        }
        fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            let mut out = self.bytes[offset..offset + len].to_vec();
            if self.short_read {
                out.pop();
            }
            Ok(out)
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    fn fake(values: &[f32], short_read: bool) -> Arc<FakeDevice> {
        let bytes = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        Arc::new(FakeDevice {
            bytes,
            short_read,
            reads: AtomicU64::new(0),
        })
    }

    #[test]
    fn device_tensor_refuses_every_host_accessor() {
        let budget = Budget::new(1 << 10);
        let mut t =
            Tensor::from_device(fake(&[1.0, 2.0], false), &[2], DType::F32, &budget).unwrap();
        assert_eq!(t.device(), Some(BackendId::Wgpu));
        let placement = |err: OjasError| {
            matches!(
                err,
                OjasError::Placement {
                    expected: None,
                    found: Some(BackendId::Wgpu),
                    ..
                }
            )
        };
        assert!(placement(t.f32_slice().unwrap_err()));
        assert!(placement(t.to_f32_vec().unwrap_err()));
        assert!(placement(t.write_f32(&[3.0, 4.0]).unwrap_err()));
        // A shared device tensor still reports placement, not sharing.
        let alias = t.clone();
        assert!(placement(t.write_f32(&[3.0, 4.0]).unwrap_err()));
        drop(alias);
    }

    #[test]
    fn to_host_round_trips_contiguous_and_narrowed_views() {
        let budget = Budget::new(1 << 10);
        let buf = fake(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], false);
        let t = Tensor::from_device(buf.clone(), &[2, 3], DType::F32, &budget).unwrap();
        assert_eq!(
            t.to_host(&budget).unwrap().to_f32_vec().unwrap(),
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        );
        let row1 = t.narrow(12, &[3], &[1]).unwrap();
        let host = row1.to_host(&budget).unwrap();
        assert_eq!(host.device(), None);
        assert_eq!(host.byte_offset(), 0);
        assert_eq!(
            host.storage_len(),
            12,
            "contiguous view copies its window only"
        );
        assert_eq!(host.to_f32_vec().unwrap(), [3.0, 4.0, 5.0]);
        let col = t.view(&[2], &[3], 4).unwrap();
        let host = col.to_host(&budget).unwrap();
        assert_eq!(host.strides(), [3]);
        assert_eq!(host.element_byte_offset(&[1]).unwrap(), 16);
        assert_eq!(buf.reads.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn device_memory_is_charged_and_released() {
        let budget = Budget::new(24);
        let t = Tensor::from_device(fake(&[0.0; 6], false), &[6], DType::F32, &budget).unwrap();
        assert_eq!(budget.live_bytes().unwrap(), 24);
        assert!(matches!(
            Tensor::from_device(fake(&[0.0], false), &[1], DType::F32, &budget),
            Err(OjasError::CapacityExceeded { .. })
        ));
        // A readback is a host allocation and must fit too.
        assert!(matches!(
            t.to_host(&budget),
            Err(OjasError::CapacityExceeded { .. })
        ));
        drop(t);
        assert_eq!(budget.live_bytes().unwrap(), 0);
    }

    #[test]
    fn device_view_larger_than_allocation_is_refused() {
        let budget = Budget::new(1 << 10);
        assert!(matches!(
            Tensor::from_device(fake(&[0.0; 3], false), &[4], DType::F32, &budget),
            Err(OjasError::OutOfRange { .. })
        ));
        assert_eq!(budget.live_bytes().unwrap(), 0);
    }

    #[test]
    fn short_device_read_is_a_backend_error_not_a_torn_tensor() {
        let budget = Budget::new(1 << 10);
        let t = Tensor::from_device(fake(&[1.0, 2.0], true), &[2], DType::F32, &budget).unwrap();
        assert!(matches!(
            t.to_host(&budget),
            Err(OjasError::Backend {
                id: BackendId::Wgpu,
                ..
            })
        ));
    }

    #[test]
    fn budget_readbacks_count_only_their_own_tree_across_threads() {
        // Two sibling budgets under one root, read back from eight threads at
        // once. Each sibling sees exactly its own copies; the root sees both;
        // a host clone and a failed short read are not counted.
        let root = Budget::new(1 << 20);
        let a = root.child(1 << 19);
        let b = root.child(1 << 19);
        let host = f32_tensor(4, &a);
        host.to_host(&a).unwrap();
        let bad = Tensor::from_device(fake(&[1.0, 2.0], true), &[2], DType::F32, &b).unwrap();
        assert!(bad.to_host(&b).is_err());
        assert_eq!(a.device_readbacks(), (0, 0));
        assert_eq!(b.device_readbacks(), (0, 0));

        const PER_THREAD: u64 = 25;
        std::thread::scope(|s| {
            for i in 0..8 {
                let target = if i % 2 == 0 { a.clone() } else { b.clone() };
                s.spawn(move || {
                    let t = Tensor::from_device(
                        fake(&[1.0, 2.0, 3.0], false),
                        &[3],
                        DType::F32,
                        &target,
                    )
                    .unwrap();
                    for _ in 0..PER_THREAD {
                        drop(t.to_host(&target).unwrap());
                    }
                });
            }
        });
        let each = 4 * PER_THREAD;
        assert_eq!(a.device_readbacks(), (each, each * 12));
        assert_eq!(b.device_readbacks(), (each, each * 12));
        assert_eq!(root.device_readbacks(), (2 * each, 2 * each * 12));
    }

    fn shared_error(err: OjasError) -> bool {
        matches!(err, OjasError::Shape { ref detail, .. } if detail.contains("shared"))
    }

    #[test]
    fn device_buffer_mut_requires_sole_ownership_of_storage_and_buffer() {
        let budget = Budget::new(1 << 10);
        let mut t =
            Tensor::from_device(fake(&[1.0, 2.0], false), &[2], DType::F32, &budget).unwrap();
        let alias = t.clone();
        assert!(shared_error(t.device_buffer_mut().unwrap_err()));
        let view = alias.narrow(4, &[1], &[1]).unwrap();
        drop(alias);
        assert!(shared_error(t.device_buffer_mut().unwrap_err()));
        drop(view);
        let buf = t.device_buffer_mut().unwrap();
        assert_eq!(buf.backend(), BackendId::Wgpu);
        assert!(buf.as_any().downcast_ref::<FakeDevice>().is_some());

        let outside: Arc<dyn DeviceBuffer> = fake(&[1.0], false);
        let held = Arc::clone(&outside);
        let mut t = Tensor::from_device(outside, &[1], DType::F32, &budget).unwrap();
        assert!(shared_error(t.device_buffer_mut().unwrap_err()));
        drop(held);
        assert_eq!(t.device_buffer_mut().unwrap().backend(), BackendId::Wgpu);

        let mut host = f32_tensor(2, &budget);
        assert!(matches!(
            host.device_buffer_mut().unwrap_err(),
            OjasError::Placement { found: None, .. }
        ));
    }

    #[test]
    fn device_buffer_as_any_mut_defaults_to_none_and_supports_opt_in() {
        #[derive(Debug)]
        struct MutDevice {
            values: Vec<f32>,
        }

        impl DeviceBuffer for MutDevice {
            fn backend(&self) -> BackendId {
                BackendId::Cuda
            }

            fn byte_len(&self) -> usize {
                self.values.len() * std::mem::size_of::<f32>()
            }

            fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
                let bytes: Vec<u8> = self.values.iter().flat_map(|v| v.to_ne_bytes()).collect();
                Ok(bytes[offset..offset + len].to_vec())
            }

            fn as_any(&self) -> &dyn Any {
                self
            }

            fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
                Some(self)
            }
        }

        let budget = Budget::new(1 << 10);
        // Default implementation returns None.
        let mut plain =
            Tensor::from_device(fake(&[1.0, 2.0], false), &[2], DType::F32, &budget).unwrap();
        assert!(plain.device_buffer_mut().unwrap().as_any_mut().is_none());

        // Opt-in implementation allows mutable downcast and in-place update when uniquely owned.
        let dev: Arc<dyn DeviceBuffer> = Arc::new(MutDevice {
            values: vec![1.0, 2.0],
        });
        let mut t = Tensor::from_device(dev, &[2], DType::F32, &budget).unwrap();
        let mutable = t
            .device_buffer_mut()
            .unwrap()
            .as_any_mut()
            .expect("MutDevice opts into as_any_mut")
            .downcast_mut::<MutDevice>()
            .expect("downcast_mut::<MutDevice>");
        mutable.values[0] += 3.0;
        mutable.values[1] += 4.0;

        let host = t.to_host(&budget).unwrap();
        assert_eq!(host.to_f32_vec().unwrap(), vec![4.0, 6.0]);

        // Sharing the tensor still refuses device_buffer_mut.
        let alias = t.clone();
        assert!(shared_error(t.device_buffer_mut().unwrap_err()));
        drop(alias);
    }

    #[test]
    fn from_device_charges_per_call_and_reserved_charges_once() {
        let budget = Budget::new(1 << 10);
        let buf: Arc<dyn DeviceBuffer> = fake(&[0.0; 4], false);
        let a = Tensor::from_device(Arc::clone(&buf), &[4], DType::F32, &budget).unwrap();
        let b = Tensor::from_device(Arc::clone(&buf), &[4], DType::F32, &budget).unwrap();
        assert_eq!(budget.live_bytes().unwrap(), 32, "two wraps charge twice");
        drop((a, b));
        assert_eq!(budget.live_bytes().unwrap(), 0);

        let reservation = budget.try_reserve(16).unwrap();
        assert_eq!(budget.live_bytes().unwrap(), 16);
        let t =
            Tensor::from_device_reserved(Arc::clone(&buf), &[4], DType::F32, reservation).unwrap();
        assert_eq!(budget.live_bytes().unwrap(), 16, "no second charge");
        drop(t);
        assert_eq!(budget.live_bytes().unwrap(), 0);

        // The view does not fit; the reservation is released, not leaked.
        let reservation = budget.try_reserve(16).unwrap();
        assert!(matches!(
            Tensor::from_device_reserved(Arc::clone(&buf), &[5], DType::F32, reservation),
            Err(OjasError::OutOfRange { .. })
        ));
        assert_eq!(budget.live_bytes().unwrap(), 0);

        // A reservation that does not match the allocation cannot under-charge it.
        let reservation = budget.try_reserve(4).unwrap();
        assert!(matches!(
            Tensor::from_device_reserved(buf, &[1], DType::F32, reservation),
            Err(OjasError::OutOfRange { .. })
        ));
        assert_eq!(budget.live_bytes().unwrap(), 0);
    }

    #[test]
    fn strided_device_view_reports_placement_not_layout() {
        let budget = Budget::new(1 << 10);
        let t = Tensor::from_device(fake(&[0.0; 6], false), &[2, 3], DType::F32, &budget).unwrap();
        let mut col = t.view(&[2], &[3], 4).unwrap();
        assert!(!col.is_contiguous().unwrap());
        let placement = |err: OjasError| {
            matches!(
                err,
                OjasError::Placement {
                    found: Some(BackendId::Wgpu),
                    ..
                }
            )
        };
        assert!(placement(col.to_f32_vec().unwrap_err()));
        assert!(placement(col.f32_slice().unwrap_err()));
        assert!(placement(col.write_f32(&[1.0, 2.0]).unwrap_err()));
        let ids = Tensor::from_device(fake(&[0.0; 4], false), &[2, 2], DType::U32, &budget)
            .unwrap()
            .view(&[2], &[2], 0)
            .unwrap();
        assert!(placement(ids.to_u32_vec().unwrap_err()));
    }

    #[test]
    fn host_to_host_is_a_shared_clone_and_not_a_readback() {
        let budget = Budget::new(1 << 10);
        let t = f32_tensor(4, &budget);
        let h = t.to_host(&budget).unwrap();
        assert_eq!(budget.live_bytes().unwrap(), 16, "no second allocation");
        assert_eq!(h.to_f32_vec().unwrap(), t.to_f32_vec().unwrap());
    }

    #[derive(Debug, PartialEq)]
    enum Load {
        Core,
        Short,
    }

    impl From<OjasError> for Load {
        fn from(_: OjasError) -> Self {
            Load::Core
        }
    }

    #[test]
    fn from_le_reader_decodes_little_endian_and_drops_on_error() {
        let budget = Budget::new(1 << 10);
        let values = [1.5f32, -0.0, f32::MIN_POSITIVE, 3.0e38];
        let le: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut calls = Vec::new();
        let t = Tensor::from_le_reader(&[2, 2], DType::F32, &budget, |offset, chunk| {
            calls.push((offset, chunk.len()));
            assert!(chunk.iter().all(|&b| b == 0), "chunk not zeroed");
            let at = offset as usize;
            chunk.copy_from_slice(&le[at..at + chunk.len()]);
            Ok::<(), OjasError>(())
        })
        .unwrap();
        assert_eq!(calls, [(0, 16)]);
        let got: Vec<u32> = t.f32_slice().unwrap().iter().map(|v| v.to_bits()).collect();
        let want: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, want);
        // The chunk was released: only the tensor stays charged.
        assert_eq!(budget.live_bytes().unwrap(), 16);

        let ids = Tensor::from_le_reader(&[2], DType::U32, &budget, |_, chunk| {
            chunk.copy_from_slice(&[7, 0, 0, 0, 0, 1, 0, 0]);
            Ok::<(), OjasError>(())
        })
        .unwrap();
        assert_eq!(ids.u32_slice().unwrap(), [7, 256]);
        let half = Tensor::from_le_reader(&[2], DType::Bf16, &budget, |_, chunk| {
            chunk.copy_from_slice(&[0x80, 0x3f, 0x00, 0xc0]);
            Ok::<(), OjasError>(())
        })
        .unwrap();
        let mut ne = [0u8; 4];
        half.write_ne_bytes(&mut ne).unwrap();
        assert_eq!(
            [
                u16::from_ne_bytes([ne[0], ne[1]]),
                u16::from_ne_bytes([ne[2], ne[3]])
            ],
            [0x3f80, 0xc000]
        );
        drop((t, ids, half));
        assert_eq!(budget.live_bytes().unwrap(), 0);

        let failed = Tensor::from_le_reader(&[4], DType::F32, &budget, |_, _| Err(Load::Short));
        assert_eq!(failed.unwrap_err(), Load::Short);
        assert_eq!(
            budget.live_bytes().unwrap(),
            0,
            "a failed read kept a charge"
        );
        // Over budget: the core error converts, and read never runs.
        let over = Tensor::from_le_reader(
            &[1 << 20],
            DType::F32,
            &budget,
            |_, _| -> Result<(), Load> { panic!("read ran without a reservation") },
        );
        assert_eq!(over.unwrap_err(), Load::Core);
        // The tensor fits but its chunk does not: refused before any read.
        let tight = Budget::new(16 + 15);
        let no_chunk =
            Tensor::from_le_reader(&[4], DType::F32, &tight, |_, _| -> Result<(), Load> {
                panic!("read ran without a charged chunk")
            });
        assert_eq!(no_chunk.unwrap_err(), Load::Core);
        assert_eq!(tight.live_bytes().unwrap(), 0);
        // An empty tensor never calls read.
        let empty =
            Tensor::from_le_reader(&[3, 0], DType::F32, &budget, |_, _| -> Result<(), Load> {
                panic!("read ran for an empty tensor")
            });
        assert_eq!(empty.unwrap().num_elements().unwrap(), 0);
    }

    #[test]
    fn from_le_reader_chunks_cover_the_tensor_and_a_late_short_read_drops_both_charges() {
        let n = LE_READ_CHUNK_BYTES / 4 * 2 + 3;
        let total = n * 4;
        let budget = Budget::new((total + LE_READ_CHUNK_BYTES) as u64);
        let mut calls = Vec::new();
        let t = Tensor::from_le_reader(&[n], DType::F32, &budget, |offset, chunk| {
            calls.push((offset, chunk.len()));
            for (i, word) in chunk.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *word = ((offset as usize / 4 + i) as f32).to_le_bytes();
            }
            Ok::<(), OjasError>(())
        })
        .unwrap();
        let c = LE_READ_CHUNK_BYTES as u64;
        assert_eq!(
            calls,
            [
                (0, LE_READ_CHUNK_BYTES),
                (c, LE_READ_CHUNK_BYTES),
                (2 * c, 12)
            ]
        );
        let v = t.f32_slice().unwrap();
        assert!(v.iter().enumerate().all(|(i, &x)| x == i as f32));
        assert_eq!(budget.live_bytes().unwrap(), total as u64);
        drop(t);

        let late = Tensor::from_le_reader(&[n], DType::F32, &budget, |offset, _| {
            if offset > 0 {
                Err(Load::Short)
            } else {
                Ok(())
            }
        });
        assert_eq!(late.unwrap_err(), Load::Short);
        assert_eq!(
            budget.live_bytes().unwrap(),
            0,
            "tensor or chunk charge leaked"
        );
    }

    #[test]
    fn typed_slices_follow_views_and_refuse_the_wrong_dtype() {
        let budget = Budget::new(1 << 10);
        let t = f32_tensor(6, &budget);
        assert_eq!(t.f32_slice().unwrap(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let tail = t.narrow(8, &[2, 2], &[2, 1]).unwrap();
        assert_eq!(tail.f32_slice().unwrap(), [2.0, 3.0, 4.0, 5.0]);
        let mid = t.view(&[3], &[1], 4).unwrap();
        assert_eq!(mid.f32_slice().unwrap(), [1.0, 2.0, 3.0]);
        let strided = t.view(&[3], &[2], 0).unwrap();
        assert!(matches!(
            strided.f32_slice().unwrap_err(),
            OjasError::Shape { op: "Tensor::f32_slice", ref detail } if detail == "view is not contiguous"
        ));

        let ids = Tensor::from_u32(&[4, 5, 6], &[3], &budget).unwrap();
        assert_eq!(
            ids.narrow(4, &[2], &[1]).unwrap().u32_slice().unwrap(),
            [5, 6]
        );
        assert!(matches!(
            ids.f32_slice().unwrap_err(),
            OjasError::Dtype {
                op: "Tensor::f32_slice",
                expected: DType::F32,
                got: DType::U32
            }
        ));
        assert!(matches!(
            t.u32_slice().unwrap_err(),
            OjasError::Dtype {
                op: "Tensor::u32_slice",
                expected: DType::U32,
                got: DType::F32
            }
        ));
        let half = Tensor::zeros(&[2], DType::F16, &budget).unwrap();
        assert!(matches!(
            half.f32_slice().unwrap_err(),
            OjasError::Dtype { .. }
        ));
        assert!(matches!(
            half.u32_slice().unwrap_err(),
            OjasError::Dtype { .. }
        ));
        assert_eq!(half.storage_len(), 4);
    }

    #[test]
    fn f32_slice_mut_needs_sole_ownership_and_writes_only_its_window() {
        let budget = Budget::new(1 << 10);
        let mut t = f32_tensor(4, &budget);
        let alias = t.clone();
        assert!(matches!(
            t.f32_slice_mut().unwrap_err(),
            OjasError::Shape { op: "Tensor::f32_slice_mut", ref detail } if detail.contains("uniquely owned")
        ));
        drop(alias);
        t.f32_slice_mut().unwrap()[1] = 9.0;
        assert_eq!(t.to_f32_vec().unwrap(), [0.0, 9.0, 2.0, 3.0]);

        let mut window = t.narrow(8, &[2], &[1]).unwrap();
        drop(t);
        window.f32_slice_mut().unwrap().copy_from_slice(&[7.0, 8.0]);
        assert_eq!(window.f32_slice().unwrap(), [7.0, 8.0]);
        assert_eq!(
            window.storage_len(),
            16,
            "the window still owns the whole allocation"
        );

        let mut ids = Tensor::from_u32(&[1], &[1], &budget).unwrap();
        assert!(matches!(
            ids.f32_slice_mut().unwrap_err(),
            OjasError::Dtype { .. }
        ));
    }

    #[test]
    fn write_f32_checks_length_before_placement() {
        let budget = Budget::new(1 << 10);
        let mut t =
            Tensor::from_device(fake(&[1.0, 2.0], false), &[2], DType::F32, &budget).unwrap();
        assert!(matches!(
            t.write_f32(&[1.0]).unwrap_err(),
            OjasError::Shape { op: "Tensor::write_f32", ref detail } if detail.contains("data len 1")
        ));
        assert!(matches!(
            t.ensure_writable_f32(3).unwrap_err(),
            OjasError::Shape { .. }
        ));
        assert!(matches!(
            t.write_f32(&[1.0, 2.0]).unwrap_err(),
            OjasError::Placement { .. }
        ));
    }

    #[test]
    fn for_each_ne_piece_streams_the_window_in_bounded_pieces() {
        let budget = Budget::new(1 << 16);
        let vals: Vec<f32> = (0..1001).map(|i| i as f32 * 0.5 - 7.0).collect();
        let t = Tensor::from_f32(&vals, &[1001], &budget).unwrap();
        let tail = t.narrow(12, &[998], &[1]).unwrap();
        for piece in [1usize, 4, 7, 64, 4096, 1 << 20] {
            let mut got = Vec::new();
            let mut largest = 0usize;
            tail.for_each_ne_piece(piece, |b| {
                largest = largest.max(b.len());
                got.extend_from_slice(b);
                Ok(())
            })
            .unwrap();
            assert_eq!(got, tail.to_ne_bytes().unwrap(), "piece {piece}");
            assert!(
                largest <= piece.max(4),
                "piece {piece}: a {largest}-byte piece"
            );
        }
        let half = Tensor::from_bf16_bits(&[1, 2, 3], &[3], &budget).unwrap();
        let mut got = Vec::new();
        half.for_each_ne_piece(2, |b| {
            got.extend_from_slice(b);
            Ok(())
        })
        .unwrap();
        assert_eq!(got, half.to_ne_bytes().unwrap());
        // The sink's error stops the walk and is returned.
        let mut calls = 0;
        let err = t
            .for_each_ne_piece(400, |_| {
                calls += 1;
                Err(OjasError::Poisoned)
            })
            .unwrap_err();
        assert!(matches!(err, OjasError::Poisoned));
        assert_eq!(calls, 1);
        let dev = Tensor::from_device(fake(&[1.0], false), &[1], DType::F32, &budget).unwrap();
        assert!(matches!(
            dev.for_each_ne_piece(4, |_| Ok(())).unwrap_err(),
            OjasError::Placement { .. }
        ));
    }

    #[test]
    fn write_ne_bytes_encodes_every_dtype_and_checks_its_destination() {
        let budget = Budget::new(1 << 10);
        let t = Tensor::from_f32(&[1.5, -2.0, 3.25], &[3], &budget).unwrap();
        let tail = t.narrow(4, &[2], &[1]).unwrap();
        let mut out = [0u8; 8];
        tail.write_ne_bytes(&mut out).unwrap();
        let want: Vec<u8> = [-2.0f32, 3.25]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        assert_eq!(out.as_slice(), want.as_slice());
        let ids = Tensor::from_u32(&[0xDEAD_BEEF], &[1], &budget).unwrap();
        let mut out = [0u8; 4];
        ids.write_ne_bytes(&mut out).unwrap();
        assert_eq!(out, 0xDEAD_BEEFu32.to_ne_bytes());
        let half = Tensor::zeros(&[3], DType::Bf16, &budget).unwrap();
        let mut out = [0xFFu8; 6];
        half.write_ne_bytes(&mut out).unwrap();
        assert_eq!(out, [0; 6]);

        let mut short = [0u8; 7];
        assert!(matches!(
            tail.write_ne_bytes(&mut short).unwrap_err(),
            OjasError::Shape {
                op: "Tensor::write_ne_bytes",
                ..
            }
        ));
        let strided = t.view(&[2], &[2], 0).unwrap();
        assert!(matches!(
            strided.write_ne_bytes(&mut [0u8; 8]).unwrap_err(),
            OjasError::Shape { ref detail, .. } if detail == "view is not contiguous"
        ));
        let dev = Tensor::from_device(fake(&[1.0], false), &[1], DType::F32, &budget).unwrap();
        assert!(matches!(
            dev.write_ne_bytes(&mut [0u8; 4]).unwrap_err(),
            OjasError::Placement {
                op: "Tensor::write_ne_bytes",
                found: Some(BackendId::Wgpu),
                ..
            }
        ));

        // to_ne_bytes: the same encoding, validated before it allocates.
        assert_eq!(tail.to_ne_bytes().unwrap(), want);
        let live = budget.live_bytes().unwrap();
        let _ = half.to_ne_bytes().unwrap();
        assert_eq!(
            budget.live_bytes().unwrap(),
            live,
            "to_ne_bytes is not charged"
        );
        let huge = t.view(&[usize::MAX / 8, 3], &[0, 1], 0).unwrap();
        assert!(matches!(
            huge.to_ne_bytes().unwrap_err(),
            OjasError::Shape { op: "Tensor::to_ne_bytes", ref detail } if detail == "view is not contiguous"
        ));
        assert!(matches!(
            dev.to_ne_bytes().unwrap_err(),
            OjasError::Placement {
                op: "Tensor::to_ne_bytes",
                ..
            }
        ));
    }

    #[test]
    fn to_host_charges_the_readback_bytes_while_it_decodes() {
        // 24 device bytes, a 24-byte result, and the 24 bytes read_bytes
        // returns: 72 fits, 71 does not, and a refusal keeps no charge.
        let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let budget = Budget::new(72);
        let t = Tensor::from_device(fake(&values, false), &[6], DType::F32, &budget).unwrap();
        let host = t.to_host(&budget).unwrap();
        assert_eq!(host.f32_slice().unwrap(), values);
        assert_eq!(
            budget.live_bytes().unwrap(),
            48,
            "the transient was released"
        );
        drop(host);

        let tight = Budget::new(71);
        let t = Tensor::from_device(fake(&values, false), &[6], DType::F32, &tight).unwrap();
        assert!(matches!(
            t.to_host(&tight),
            Err(OjasError::CapacityExceeded {
                requested: 24,
                live: 48,
                ..
            })
        ));
        assert_eq!(tight.live_bytes().unwrap(), 24);
        assert_eq!(
            tight.device_readbacks(),
            (0, 0),
            "a refused readback is not counted"
        );
    }

    /// A device whose reads past `short_after` bytes come back one byte short.
    #[derive(Debug)]
    struct LateShort {
        bytes: Vec<u8>,
        short_after: usize,
        reads: AtomicU64,
    }

    impl DeviceBuffer for LateShort {
        fn backend(&self) -> BackendId {
            BackendId::Metal
        }
        fn byte_len(&self) -> usize {
            self.bytes.len()
        }
        fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            let mut out = self.bytes[offset..offset + len].to_vec();
            if offset >= self.short_after {
                out.pop();
            }
            Ok(out)
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[test]
    fn to_host_reads_in_pieces_and_peaks_at_one_piece_over_the_window() {
        let n = READBACK_CHUNK_BYTES / 4 * 2 + 5;
        let len = n * 4;
        let values: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
        let device = |short_after| {
            Arc::new(LateShort {
                bytes: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
                short_after,
                reads: AtomicU64::new(0),
            })
        };
        // Device copy, result, and one piece: exactly enough.
        let need = (2 * len + READBACK_CHUNK_BYTES) as u64;
        let budget = Budget::new(need);
        let buf = device(usize::MAX);
        let t = Tensor::from_device(buf.clone(), &[n], DType::F32, &budget).unwrap();
        let host = t.to_host(&budget).unwrap();
        assert_eq!(
            buf.reads.load(Ordering::Relaxed),
            3,
            "ceil(len / piece) reads"
        );
        assert_eq!(host.f32_slice().unwrap(), values.as_slice());
        assert_eq!(
            budget.live_bytes().unwrap(),
            2 * len as u64,
            "the piece was released"
        );
        assert_eq!(
            budget.device_readbacks(),
            (1, len as u64),
            "one readback, not three"
        );
        drop((t, host));

        // One byte less refuses before reading, and keeps only the device copy.
        let tight = Budget::new(need - 1);
        let buf = device(usize::MAX);
        let t = Tensor::from_device(buf.clone(), &[n], DType::F32, &tight).unwrap();
        assert!(matches!(
            t.to_host(&tight),
            Err(OjasError::CapacityExceeded { .. })
        ));
        assert_eq!(buf.reads.load(Ordering::Relaxed), 0);
        assert_eq!(tight.live_bytes().unwrap(), len as u64);
        drop(t);

        // A short second piece is a backend error; both charges are released
        // and nothing is counted as a readback.
        let budget = Budget::new(need);
        let t =
            Tensor::from_device(device(READBACK_CHUNK_BYTES), &[n], DType::F32, &budget).unwrap();
        assert!(matches!(
            t.to_host(&budget),
            Err(OjasError::Backend { id: BackendId::Metal, ref detail }) if detail.contains("at offset 1048576")
        ));
        assert_eq!(budget.live_bytes().unwrap(), len as u64);
        assert_eq!(budget.device_readbacks(), (0, 0));
    }

    #[test]
    fn half_precision_reads_back_bit_exact() {
        let budget = Budget::new(1 << 10);
        let bits: [u16; 4] = [0x3f80, 0x8000, 0x7f80, 0x0001];
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_ne_bytes()).collect();
        let buf = Arc::new(FakeDevice {
            bytes,
            short_read: false,
            reads: AtomicU64::new(0),
        });
        let t = Tensor::from_device(buf, &[4], DType::Bf16, &budget).unwrap();
        let host = t.to_host(&budget).unwrap();
        assert_eq!(host.storage_len(), 8);
        let mut out = [0u8; 8];
        host.write_ne_bytes(&mut out).unwrap();
        let back: Vec<u16> = out
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_ne_bytes(*c))
            .collect();
        assert_eq!(back, bits);
    }

    /// `to_host` and `from_le_reader` build their result by appending decoded
    /// pieces to reserved, unzeroed storage. The bytes must equal the
    /// device's (or the reader's) for every dtype, with arbitrary bit
    /// patterns (NaN payloads, infinities, negative zero, subnormals) and
    /// element counts on both sides of a piece boundary.
    #[test]
    fn readback_and_le_load_are_bit_exact_for_every_dtype_across_pieces() {
        let budget = Budget::new(1 << 30);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for dtype in [DType::F32, DType::U32, DType::Bf16, DType::F16] {
            let size = dtype.size();
            let per_piece = READBACK_CHUNK_BYTES / size;
            for n in [
                1,
                7,
                per_piece - 1,
                per_piece,
                per_piece + 1,
                2 * per_piece + 3,
            ] {
                let mut bytes: Vec<u8> = (0..n * size).map(|_| next() as u8).collect();
                // Plant the special values at the start and at a piece edge.
                if dtype == DType::F32 {
                    let specials = [f32::NAN, f32::INFINITY, -0.0, f32::MIN_POSITIVE / 4.0];
                    for (i, v) in specials.iter().enumerate().take(n) {
                        bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
                    }
                }
                let device = Arc::new(FakeDevice {
                    bytes: bytes.clone(),
                    short_read: false,
                    reads: AtomicU64::new(0),
                });
                let t = Tensor::from_device(device, &[n], dtype, &budget).unwrap();
                let host = t.to_host(&budget).unwrap();
                assert_eq!(host.dtype(), dtype);
                assert_eq!(host.storage_len(), n * size);
                let mut out = vec![0u8; n * size];
                host.write_ne_bytes(&mut out).unwrap();
                assert!(out == bytes, "to_host {dtype:?} n={n} differs");
                drop((t, host));

                if cfg!(target_endian = "little") {
                    let loaded = Tensor::from_le_reader(&[n], dtype, &budget, |off, chunk| {
                        let off = off as usize;
                        chunk.copy_from_slice(&bytes[off..off + chunk.len()]);
                        Ok::<(), OjasError>(())
                    })
                    .unwrap();
                    let mut out = vec![0u8; n * size];
                    loaded.write_ne_bytes(&mut out).unwrap();
                    assert!(out == bytes, "from_le_reader {dtype:?} n={n} differs");
                }
            }
        }
        assert_eq!(budget.live_bytes().unwrap(), 0, "every charge was released");
    }

    #[test]
    fn from_le_reader_releases_everything_when_the_reader_fails() {
        let budget = Budget::new(1 << 20);
        let err = Tensor::from_le_reader(&[1000], DType::F32, &budget, |off, _| {
            if off == 0 {
                Err(OjasError::Shape {
                    op: "test",
                    detail: "reader refused".to_string(),
                })
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert!(matches!(err, OjasError::Shape { op: "test", .. }));
        assert_eq!(budget.live_bytes().unwrap(), 0);

        // The tensor charge alone does not fit: nothing stays reserved.
        let tight = Budget::new(3999);
        let err =
            Tensor::from_le_reader(&[1000], DType::F32, &tight, |_, _| Ok::<(), OjasError>(()))
                .unwrap_err();
        assert!(matches!(err, OjasError::CapacityExceeded { .. }));
        assert_eq!(tight.live_bytes().unwrap(), 0);
    }

    #[test]
    fn from_scratch_keeps_one_charge_and_stays_on_the_host() {
        use crate::Scratch;
        let budget = Budget::new(64);
        let mut scratch = Scratch::<f32>::try_alloc(2, &budget).unwrap();
        scratch.as_mut_slice().copy_from_slice(&[1.5, -2.5]);
        assert_eq!(budget.live_bytes().unwrap(), 8);
        let tensor = Tensor::from_scratch(scratch, &[2]).unwrap();
        assert_eq!(
            budget.live_bytes().unwrap(),
            8,
            "the reservation moved, it was not charged again"
        );
        assert_eq!(tensor.device(), None);
        assert_eq!(tensor.dtype(), DType::F32);
        assert_eq!(tensor.f32_slice().unwrap(), [1.5, -2.5]);

        let mut ids = Scratch::<u32>::try_alloc(3, &budget).unwrap();
        ids.as_mut_slice().copy_from_slice(&[3, 1, 2]);
        let ids = Tensor::from_scratch(ids, &[3, 1]).unwrap();
        assert_eq!(ids.dtype(), DType::U32);
        assert_eq!(ids.u32_slice().unwrap(), [3, 1, 2]);

        let bad = Scratch::<f32>::try_alloc(1, &budget).unwrap();
        assert!(matches!(
            Tensor::from_scratch(bad, &[2]).unwrap_err(),
            OjasError::Shape { op: "Tensor::from_scratch", ref detail } if detail == "scratch len 1 != shape product 2"
        ));
        drop((tensor, ids));
        assert_eq!(
            budget.live_bytes().unwrap(),
            0,
            "a refused scratch kept its charge"
        );
    }

    #[test]
    fn from_half_scratch_keeps_the_bits_and_one_charge_and_refuses_a_wide_dtype() {
        use crate::Scratch;
        let budget = Budget::new(64);
        // A NaN payload, -0.0 and a subnormal, as bf16 bits: kept as given.
        let bits = [0x7fc1u16, 0x8000, 0x0001];
        for dtype in [DType::Bf16, DType::F16] {
            let scratch =
                Scratch::<u16>::try_extend(3, &budget, |v| v.extend_from_slice(&bits)).unwrap();
            assert_eq!(budget.live_bytes().unwrap(), 6);
            let tensor = Tensor::from_half_scratch(scratch, dtype, &[3]).unwrap();
            assert_eq!(
                budget.live_bytes().unwrap(),
                6,
                "the reservation moved, it was not charged again"
            );
            assert_eq!(tensor.device(), None);
            assert_eq!(tensor.dtype(), dtype);
            let got = match dtype {
                DType::Bf16 => tensor.bf16_slice().unwrap().to_vec(),
                _ => tensor.to_ne_bytes().unwrap()[..]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| u16::from_ne_bytes(*b))
                    .collect(),
            };
            assert_eq!(got, bits);
            drop(tensor);
            assert_eq!(budget.live_bytes().unwrap(), 0);
        }

        for wide in [DType::F32, DType::U32] {
            let scratch = Scratch::<u16>::try_extend(2, &budget, |v| v.extend([1, 2])).unwrap();
            assert!(matches!(
                Tensor::from_half_scratch(scratch, wide, &[2]).unwrap_err(),
                OjasError::Dtype { op: "Tensor::from_half_scratch", expected: DType::Bf16, got }
                    if got == wide
            ));
            assert_eq!(
                budget.live_bytes().unwrap(),
                0,
                "a refused {wide:?} kept its charge"
            );
        }

        let short = Scratch::<u16>::try_extend(1, &budget, |v| v.push(1)).unwrap();
        assert!(matches!(
            Tensor::from_half_scratch(short, DType::Bf16, &[2]).unwrap_err(),
            OjasError::Shape { op: "Tensor::from_half_scratch", ref detail }
                if detail == "scratch len 1 != shape product 2"
        ));
        assert_eq!(
            budget.live_bytes().unwrap(),
            0,
            "a refused scratch kept its charge"
        );
    }

    /// `t.all_finite_cached` with an honest scan that counts its calls.
    fn finite_counted(t: &Tensor, scans: &std::cell::Cell<usize>) -> bool {
        t.all_finite_cached(|w| {
            scans.set(scans.get() + 1);
            Ok(w.iter().all(|x| x.is_finite()))
        })
        .unwrap()
    }

    #[test]
    fn a_write_after_a_finite_scan_resets_the_cached_result() {
        let budget = Budget::new(1 << 20);
        let scans = std::cell::Cell::new(0);
        let mut t = f32_tensor(8, &budget);
        assert!(finite_counted(&t, &scans));
        assert!(finite_counted(&t, &scans));
        assert_eq!(scans.get(), 1, "a finite whole storage is scanned once");
        t.write_f32(&[1.0; 8]).unwrap();
        assert!(finite_counted(&t, &scans));
        assert_eq!(scans.get(), 2, "write_f32 must reset the cached result");
        t.f32_slice_mut().unwrap()[0] = 2.0;
        assert!(finite_counted(&t, &scans));
        assert_eq!(scans.get(), 3, "f32_slice_mut must reset the cached result");
        // Asking for the mutable window resets it even if nothing is written.
        let _ = t.f32_slice_mut().unwrap();
        assert!(finite_counted(&t, &scans));
        assert_eq!(scans.get(), 4);
    }

    #[test]
    fn a_shared_storage_cannot_be_written_so_its_cached_result_holds() {
        let budget = Budget::new(1 << 20);
        let scans = std::cell::Cell::new(0);
        let mut t = f32_tensor(8, &budget);
        assert!(finite_counted(&t, &scans));
        let clone = t.clone();
        let view = t.view(&[2], &[1], 8).unwrap();
        let reshaped = t.reshape(&[2, 4]).unwrap();
        assert!(matches!(t.f32_slice_mut(), Err(OjasError::Shape { .. })));
        assert!(matches!(
            t.write_f32(&[f32::NAN; 8]),
            Err(OjasError::Shape { .. })
        ));
        for other in [&t, &clone, &view, &reshaped] {
            assert!(finite_counted(other, &scans));
        }
        assert_eq!(scans.get(), 1, "a refused write must not reset the result");
        assert_eq!(t.f32_slice().unwrap()[0], 0.0);
    }

    /// The one test that fails if `host_data_mut` stops resetting the flag:
    /// the NaN is written after a cached finite result and must be found.
    #[test]
    fn a_nan_written_after_a_finite_result_is_caught_on_the_next_call() {
        let budget = Budget::new(1 << 20);
        let scans = std::cell::Cell::new(0);
        let mut t = f32_tensor(8, &budget);
        assert!(finite_counted(&t, &scans));
        t.f32_slice_mut().unwrap()[5] = f32::NAN;
        assert!(!finite_counted(&t, &scans));
        assert_eq!(scans.get(), 2);
        // A whole storage known non-finite answers without a scan, and so do
        // its whole-window views; a fresh view after the write is not stale.
        assert!(!finite_counted(&t, &scans));
        assert!(!finite_counted(&t.reshape(&[4, 2]).unwrap(), &scans));
        assert_eq!(scans.get(), 2);
        t.f32_slice_mut().unwrap()[5] = f32::INFINITY;
        assert!(!finite_counted(&t, &scans));
        t.f32_slice_mut().unwrap()[5] = 5.0;
        assert!(finite_counted(&t, &scans));
        assert_eq!(scans.get(), 4);
    }

    #[test]
    fn a_view_over_a_non_finite_storage_scans_its_own_window() {
        let budget = Budget::new(1 << 20);
        let scans = std::cell::Cell::new(0);
        let t = Tensor::from_f32(&[1.0, f32::NAN, 3.0, 4.0], &[4], &budget).unwrap();
        let tail = t.view(&[2], &[1], 8).unwrap();
        let head = t.view(&[2], &[1], 0).unwrap();
        // Before the storage is known: a window scan records nothing.
        assert!(finite_counted(&tail, &scans));
        assert!(finite_counted(&tail, &scans));
        assert_eq!(scans.get(), 2, "a smaller window caches nothing");
        assert!(!finite_counted(&t, &scans));
        assert_eq!(scans.get(), 3);
        // After: the storage is known non-finite, but each window is
        // still scanned on its own.
        assert!(finite_counted(&tail, &scans));
        assert!(!finite_counted(&head, &scans));
        assert_eq!(scans.get(), 5);
        assert!(!finite_counted(&t, &scans));
        assert_eq!(scans.get(), 5);
    }

    #[test]
    fn a_failed_scan_is_passed_on_and_caches_nothing() {
        let budget = Budget::new(1 << 20);
        let scans = std::cell::Cell::new(0);
        let t = f32_tensor(4, &budget);
        let err = t
            .all_finite_cached(|_| {
                Err(OjasError::Shape {
                    op: "scan",
                    detail: "pool failed".to_string(),
                })
            })
            .unwrap_err();
        assert!(matches!(err, OjasError::Shape { op: "scan", .. }));
        assert!(finite_counted(&t, &scans));
        assert_eq!(scans.get(), 1);
    }

    #[test]
    fn refusals_come_before_the_scan() {
        let budget = Budget::new(1 << 20);
        let called = std::cell::Cell::new(false);
        let scan = |_: &[f32]| {
            called.set(true);
            Ok(true)
        };
        let ids = Tensor::from_u32(&[1, 2], &[2], &budget).unwrap();
        assert!(matches!(
            ids.all_finite_cached(scan),
            Err(OjasError::Dtype {
                op: "Tensor::all_finite_cached",
                ..
            })
        ));
        let t = f32_tensor(4, &budget);
        let strided = t.view(&[2], &[2], 0).unwrap();
        assert!(matches!(
            strided.all_finite_cached(scan),
            Err(OjasError::Shape { .. })
        ));
        assert!(!called.get());
    }

    /// The cache is set by a check, so a scan that calls a NaN finite is a
    /// bug the debug build reports instead of caching.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "scan reported a non-finite window as finite")]
    fn a_scan_that_lies_about_a_whole_storage_panics_in_debug() {
        let budget = Budget::new(1 << 20);
        let t = Tensor::from_f32(&[f32::NAN], &[1], &budget).unwrap();
        let _ = t.all_finite_cached(|_| Ok(true));
    }

    /// Every non-finite class is caught at every position (first, inside a
    /// whole block, in the tail past the last block); every finite edge value
    /// passes.
    #[test]
    fn finite_scans_catch_every_nonfinite_at_every_position() {
        let bad = [
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7f80_0001),
            f32::from_bits(0xffc0_0000),
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let good = [
            0.0,
            -0.0,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            1.0,
        ];
        for len in [1usize, 7, 255, 256, 257, 1023, 1024, 1025, 4100] {
            let mut data: Vec<f32> = (0..len).map(|i| good[i % good.len()]).collect();
            assert!(f32_all_finite(&data), "len {len}");
            for at in [0, len / 2, len - 1] {
                for &value in &bad {
                    let keep = data[at];
                    data[at] = value;
                    assert!(
                        !f32_all_finite(&data),
                        "len {len} at {at} {:#x}",
                        value.to_bits()
                    );
                    data[at] = keep;
                }
            }
        }
        assert!(f32_all_finite(&[]));
    }

    use crate::hal::{FenceError, MappedBuffer, Timeline};

    #[derive(Debug)]
    struct FakeTimeline {
        val: AtomicU64,
    }

    impl Timeline for FakeTimeline {
        fn current_value(&self) -> u64 {
            self.val.load(Ordering::Relaxed)
        }
    }

    #[derive(Debug)]
    struct FakeMapped {
        bytes: Vec<u8>,
        timeline: FakeTimeline,
    }

    impl DeviceBuffer for FakeMapped {
        fn backend(&self) -> BackendId {
            BackendId::Metal
        }
        fn byte_len(&self) -> usize {
            self.bytes.len()
        }
        fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
            Ok(self.bytes[offset..offset + len].to_vec())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    impl MappedBuffer for FakeMapped {
        fn host_ptr(&self) -> *mut u8 {
            std::ptr::null_mut()
        }
        fn gpu_address(&self) -> u64 {
            0x4000
        }
        fn timeline(&self) -> &dyn Timeline {
            &self.timeline
        }
        fn host_read(&self) -> Result<Box<dyn HostLease>, FenceError> {
            let f32s: Vec<f32> = self
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_ne_bytes(*b))
                .collect();
            Ok(Box::new(HostSliceLease {
                bytes: self.bytes.clone(),
                f32s: Some(f32s),
                u32s: None,
            }))
        }
    }

    /// A timeline with a committed write still in flight: `submitted` is 9,
    /// `completed` is 5. `wait` advances completion the way a real one does,
    /// never past what was submitted, so what the caller waited *on* decides
    /// whether the pending write is drained.
    #[derive(Debug)]
    struct PendingWrite {
        completed: std::sync::atomic::AtomicU64,
        submitted: u64,
    }

    impl Timeline for PendingWrite {
        fn submitted(&self) -> Result<u64, FenceError> {
            Ok(self.submitted)
        }
        fn completed(&self) -> Result<u64, FenceError> {
            Ok(self.completed.load(Ordering::Relaxed))
        }
        fn wait(&self, value: u64) -> Result<(), FenceError> {
            let target = value.min(self.submitted);
            self.completed.fetch_max(target, Ordering::Relaxed);
            Ok(())
        }
    }

    #[derive(Debug)]
    struct PendingMapped {
        bytes: Vec<u8>,
        timeline: PendingWrite,
    }

    impl DeviceBuffer for PendingMapped {
        fn backend(&self) -> BackendId {
            BackendId::Metal
        }
        fn byte_len(&self) -> usize {
            self.bytes.len()
        }
        fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
            Ok(self.bytes[offset..offset + len].to_vec())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    impl MappedBuffer for PendingMapped {
        fn timeline(&self) -> &dyn Timeline {
            &self.timeline
        }
        /// A read lease is defined as a borrow taken *after the device
        /// finished its last write*, so taking one drains the timeline.
        fn host_read(&self) -> Result<Box<dyn HostLease>, FenceError> {
            self.timeline.wait(self.timeline.submitted)?;
            Ok(Box::new(HostSliceLease {
                bytes: self.bytes.clone(),
                f32s: None,
                u32s: None,
            }))
        }
    }

    /// `to_host` on a mapped buffer must not return while a committed device
    /// write is still outstanding.
    ///
    /// It waited on `Timeline::current_value()`, which is
    /// `completed().unwrap_or(0)` -- the value the device has already
    /// *finished*. `Timeline::wait`'s own contract says "a `value` already
    /// completed returns without blocking", so that wait could never block on
    /// anything: a host read could observe memory the GPU was still writing.
    /// The fix takes the read lease the trait already defines for exactly this,
    /// as `Tensor::host_view` does.
    #[test]
    fn to_host_on_a_mapped_buffer_waits_for_the_last_device_write() {
        let budget = Budget::new(1 << 20);
        let mapped = Arc::new(PendingMapped {
            bytes: 1.0f32.to_ne_bytes().repeat(4),
            timeline: PendingWrite {
                completed: std::sync::atomic::AtomicU64::new(5),
                submitted: 9,
            },
        });
        let t =
            Tensor::from_mapped(mapped.clone(), &[4], DType::F32, &budget).expect("mapped tensor");

        // Precondition: a write committed at 9, only 5 completed.
        assert_eq!(mapped.timeline.completed().unwrap(), 5);
        assert_eq!(mapped.timeline.submitted().unwrap(), 9);

        t.to_host(&budget).expect("to_host");

        assert_eq!(
            mapped.timeline.completed().unwrap(),
            9,
            "to_host returned with a committed device write still in flight \
             (completed {}, submitted 9): a host read can race the GPU",
            mapped.timeline.completed().unwrap()
        );
    }

    /// A mapped buffer whose read lease ran out of its wait budget: the work
    /// is still queued, nothing was committed, and the device is not lost.
    #[derive(Debug)]
    struct TimedOutMapped {
        bytes: Vec<u8>,
        timeline: FakeTimeline,
    }

    impl DeviceBuffer for TimedOutMapped {
        fn backend(&self) -> BackendId {
            BackendId::Metal
        }
        fn byte_len(&self) -> usize {
            self.bytes.len()
        }
        fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
            Ok(self.bytes[offset..offset + len].to_vec())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    impl MappedBuffer for TimedOutMapped {
        fn timeline(&self) -> &dyn Timeline {
            &self.timeline
        }
        fn host_read(&self) -> Result<Box<dyn HostLease>, FenceError> {
            Err(FenceError::TimedOut {
                value: 7,
                completed: 3,
                waited_ms: 7,
            })
        }
    }

    /// A host lease that times out is a retryable `WaitTimeout`, as
    /// `OjasError`'s own docs define a single wait that ran out of budget,
    /// not a permanent `DeviceLost`: every host read of a mapped tensor says
    /// so, under the backend that answered.
    #[test]
    fn a_lease_that_times_out_is_a_wait_timeout_not_device_loss() {
        let budget = Budget::new(1 << 20);
        let mapped = Arc::new(TimedOutMapped {
            bytes: 1.0f32.to_ne_bytes().repeat(4),
            timeline: FakeTimeline {
                val: AtomicU64::new(3),
            },
        });
        let t = Tensor::from_mapped(mapped, &[4], DType::F32, &budget).expect("mapped tensor");
        let reads: [(&str, OjasError); 3] = [
            ("host_view", t.host_view().err().expect("host_view refused")),
            (
                "host_view_window",
                t.host_view_window()
                    .err()
                    .expect("host_view_window refused"),
            ),
            ("to_host", t.to_host(&budget).expect_err("to_host refused")),
        ];
        for (what, e) in reads {
            assert!(
                matches!(
                    e,
                    OjasError::WaitTimeout {
                        backend: BackendId::Metal,
                        waited_ms: 7,
                        ..
                    }
                ),
                "{what}: a timed-out lease should be WaitTimeout with its 7 ms budget, got {e:?}"
            );
        }
    }

    #[test]
    fn mapped_tensor_leases_through_host_view_snapshots_through_to_host_and_fails_closed() {
        let budget = Budget::new(1024);
        let values = [1.0f32, 2.0, 3.0, 4.0];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let mapped = Arc::new(FakeMapped {
            bytes,
            timeline: FakeTimeline {
                val: AtomicU64::new(1),
            },
        });

        let t = Tensor::from_mapped(mapped.clone(), &[4], DType::F32, &budget).unwrap();
        assert_eq!(t.device(), Some(BackendId::Metal));
        assert!(t.mapped_buffer().is_some());
        assert_eq!(budget.live_bytes().unwrap(), 16);

        // Fail-closed placement checks on CPU accessors
        assert!(matches!(
            t.f32_slice().unwrap_err(),
            OjasError::Placement {
                found: Some(BackendId::Metal),
                ..
            }
        ));
        assert!(matches!(
            t.to_f32_vec().unwrap_err(),
            OjasError::Placement {
                found: Some(BackendId::Metal),
                ..
            }
        ));
        let mut t_mut = t.clone();
        assert!(matches!(
            t_mut.write_f32(&values).unwrap_err(),
            OjasError::Placement {
                found: Some(BackendId::Metal),
                ..
            }
        ));

        // host_view returns the lease
        let lease = t.host_view().unwrap();
        assert_eq!(lease.as_f32().unwrap(), &values);

        // to_host is a host snapshot: it charges the window, is CPU-readable,
        // and is a Host payload rather than the mapped buffer.
        let host = t.to_host(&budget).unwrap();
        assert_eq!(budget.live_bytes().unwrap(), 32);
        assert_eq!(budget.device_readbacks(), (1, 16));
        assert_eq!(host.device(), None);
        assert!(host.mapped_buffer().is_none());
        assert_eq!(host.to_f32_vec().unwrap(), values);

        // from_mapped_reserved with matching reservation
        let res = budget.try_reserve(16).unwrap();
        let t2 = Tensor::from_mapped_reserved(mapped, &[4], DType::F32, res).unwrap();
        assert_eq!(budget.live_bytes().unwrap(), 48);
        drop((t, t_mut, host, t2));
        assert_eq!(budget.live_bytes().unwrap(), 0);
    }
    #[test]
    fn ones_fills_every_dtype_and_charges_budget() {
        let budget = Budget::new(1 << 16);
        let f = Tensor::ones(&[2, 3], DType::F32, &budget).unwrap();
        assert_eq!(f.to_f32_vec().unwrap(), vec![1.0; 6]);
        let bf = Tensor::ones(&[4], DType::Bf16, &budget).unwrap();
        assert_eq!(bf.bf16_slice().unwrap(), &[0x3f80; 4]);
        let f16 = Tensor::ones(&[3], DType::F16, &budget).unwrap();
        assert_eq!(f16.to_ne_bytes().unwrap().len(), 6);
        let u = Tensor::ones(&[5], DType::U32, &budget).unwrap();
        assert_eq!(u.to_u32_vec().unwrap(), vec![1u32; 5]);

        let tiny = Budget::new(4);
        assert!(matches!(
            Tensor::ones(&[4], DType::F32, &tiny),
            Err(OjasError::CapacityExceeded { .. })
        ));
    }

    #[test]
    fn rand_and_randn_seeded_are_deterministic_finite_and_budgeted() {
        let budget = Budget::new(1 << 20);
        let u1 = Tensor::rand_seeded(&[17, 13], 12345, 0, &budget).unwrap();
        let u2 = Tensor::rand_seeded(&[17, 13], 12345, 0, &budget).unwrap();
        let u3 = Tensor::rand_seeded(&[17, 13], 54321, 0, &budget).unwrap();
        assert_eq!(
            u1.to_f32_vec()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            u2.to_f32_vec()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        assert_ne!(u1.to_f32_vec().unwrap(), u3.to_f32_vec().unwrap());
        for v in u1.to_f32_vec().unwrap() {
            assert!((0.0..1.0).contains(&v), "rand value {v} out of [0, 1)");
        }

        // Odd length tests the unpaired last element of the normal pairs.
        let n1 = Tensor::randn_seeded(&[1001], 999, 0, &budget).unwrap();
        let n2 = Tensor::randn_seeded(&[1001], 999, 0, &budget).unwrap();
        let n3 = Tensor::randn_seeded(&[1001], 1000, 0, &budget).unwrap();
        let v1 = n1.to_f32_vec().unwrap();
        let v2 = n2.to_f32_vec().unwrap();
        assert_eq!(
            v1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            v2.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_ne!(v1, n3.to_f32_vec().unwrap());
        assert!(v1.iter().all(|x| x.is_finite()));
        let mean: f64 = v1.iter().map(|&x| f64::from(x)).sum::<f64>() / v1.len() as f64;
        let var: f64 = v1
            .iter()
            .map(|&x| {
                let d = f64::from(x) - mean;
                d * d
            })
            .sum::<f64>()
            / v1.len() as f64;
        assert!(mean.abs() < 0.15, "mean {mean} far from 0");
        assert!((var - 1.0).abs() < 0.2, "var {var} far from 1");

        let tiny = Budget::new(8);
        assert!(matches!(
            Tensor::rand_seeded(&[16], 1, 0, &tiny),
            Err(OjasError::CapacityExceeded { .. })
        ));
        assert!(matches!(
            Tensor::randn_seeded(&[16], 1, 0, &tiny),
            Err(OjasError::CapacityExceeded { .. })
        ));
    }

    #[test]
    fn item_f32_and_item_u32_host_and_device_contracts() {
        use std::sync::atomic::AtomicUsize;

        #[derive(Debug)]
        struct NoReadBuf {
            reads: Arc<AtomicUsize>,
        }
        impl DeviceBuffer for NoReadBuf {
            fn backend(&self) -> BackendId {
                BackendId::Metal
            }
            fn byte_len(&self) -> usize {
                4
            }
            fn read_bytes(&self, _offset: usize, _len: usize) -> Result<Vec<u8>, OjasError> {
                self.reads.fetch_add(1, Ordering::SeqCst);
                panic!("read_bytes must never be called by item or Display/Debug");
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
        }

        let budget = Budget::new(1 << 20);
        let s_f32 = Tensor::from_f32(&[3.25], &[1], &budget).unwrap();
        assert_eq!(s_f32.item_f32().unwrap(), 3.25);
        assert!(matches!(s_f32.item_u32(), Err(OjasError::Dtype { .. })));

        let rank0 = Tensor::from_f32(&[-1.5], &[], &budget).unwrap();
        assert_eq!(rank0.item_f32().unwrap(), -1.5);

        let multi = Tensor::from_f32(&[1.0, 2.0], &[2], &budget).unwrap();
        assert!(matches!(multi.item_f32(), Err(OjasError::Shape { .. })));

        let s_u32 = Tensor::from_u32(&[42], &[1, 1], &budget).unwrap();
        assert_eq!(s_u32.item_u32().unwrap(), 42);
        assert!(matches!(s_u32.item_f32(), Err(OjasError::Dtype { .. })));

        let multi_u32 = Tensor::from_u32(&[1, 2], &[2], &budget).unwrap();
        assert!(matches!(multi_u32.item_u32(), Err(OjasError::Shape { .. })));

        let reads = Arc::new(AtomicUsize::new(0));
        let dev = Tensor::from_device(
            Arc::new(NoReadBuf {
                reads: reads.clone(),
            }),
            &[1],
            DType::F32,
            &budget,
        )
        .unwrap();
        assert!(matches!(dev.item_f32(), Err(OjasError::Placement { .. })));
        let dev_u32 = Tensor::from_device(
            Arc::new(NoReadBuf {
                reads: reads.clone(),
            }),
            &[1],
            DType::U32,
            &budget,
        )
        .unwrap();
        assert!(matches!(
            dev_u32.item_u32(),
            Err(OjasError::Placement { .. })
        ));

        // Display and Debug on device tensors must never read back.
        let dev_disp = format!("{dev}");
        assert!(dev_disp.contains("device=Metal"), "{dev_disp}");
        let dev_dbg = format!("{dev:?}");
        assert!(dev_dbg.contains("device(Metal)"), "{dev_dbg}");
        assert_eq!(reads.load(Ordering::SeqCst), 0);
        assert_eq!(budget.device_readbacks(), (0, 0));
    }

    #[test]
    fn display_formats_small_and_large_host_tensors_bounded() {
        let budget = Budget::new(1 << 20);
        let small = Tensor::from_f32(&[1.0, 2.5, -3.0], &[3], &budget).unwrap();
        let s = format!("{small}");
        assert_eq!(s, "Tensor(dtype=F32, shape=[3], [1, 2.5, -3])");

        let small_u32 = Tensor::from_u32(&[7, 8], &[2], &budget).unwrap();
        assert_eq!(
            format!("{small_u32}"),
            "Tensor(dtype=U32, shape=[2], [7, 8])"
        );

        let big_data: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let big = Tensor::from_f32(&big_data, &[10, 10], &budget).unwrap();
        let bs = format!("{big}");
        assert!(bs.contains("..."), "{bs}");
        assert!(bs.contains("shape=[10, 10]"), "{bs}");
        assert!(
            bs.contains("0, 1, 2, 3, 4, 5, 6, 7, ..., 92, 93, 94, 95, 96, 97, 98, 99"),
            "{bs}"
        );
        assert!(bs.len() < 200, "Display output was not bounded: {bs}");
    }
}
