//! Feature-gated NVIDIA NCCL collective backend (`--features nccl`).
//!
//! Dynamically loads `libnccl.so.2` / `libnccl.so` at runtime via POSIX
//! `dlopen`/`dlsym` so single-device builds and systems without NCCL installed
//! compile cleanly without link-time dependency on NCCL.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;
use std::sync::Mutex;

use ojas_core::{BackendId, DType, OjasError, Tensor};

use crate::collective::{read_finite_f32, tensor_numel, CollectiveBackend, ReduceOp};

/// Opaque NCCL communicator handle (`ncclComm_t`).
pub type NcclComm = *mut c_void;
/// Opaque CUDA stream handle (`cudaStream_t`).
pub type CudaStream = *mut c_void;

/// NCCL unique rendezvous identifier (`ncclUniqueId`, 128 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcclUniqueId {
    pub internal: [c_char; 128],
}

impl Default for NcclUniqueId {
    fn default() -> Self {
        Self { internal: [0; 128] }
    }
}

const NCCL_SUCCESS: c_int = 0;
const NCCL_FLOAT32: c_int = 7;
const NCCL_SUM: c_int = 0;
const NCCL_MAX: c_int = 2;
const NCCL_MIN: c_int = 3;
const NCCL_AVG: c_int = 4;

type FnNcclGetVersion = unsafe extern "C" fn(*mut c_int) -> c_int;
type FnNcclGetUniqueId = unsafe extern "C" fn(*mut NcclUniqueId) -> c_int;
type FnNcclCommInitRank = unsafe extern "C" fn(*mut NcclComm, c_int, NcclUniqueId, c_int) -> c_int;
type FnNcclCommDestroy = unsafe extern "C" fn(NcclComm) -> c_int;
type FnNcclAllReduce = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    NcclComm,
    CudaStream,
) -> c_int;
type FnNcclReduceScatter = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    NcclComm,
    CudaStream,
) -> c_int;
type FnNcclAllGather =
    unsafe extern "C" fn(*const c_void, *mut c_void, usize, c_int, NcclComm, CudaStream) -> c_int;
type FnNcclBroadcast = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    NcclComm,
    CudaStream,
) -> c_int;

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[cfg(unix)]
const RTLD_LAZY: c_int = 1;

struct NcclLibrary {
    handle: *mut c_void,
    get_version: FnNcclGetVersion,
    get_unique_id: FnNcclGetUniqueId,
    comm_init_rank: FnNcclCommInitRank,
    comm_destroy: FnNcclCommDestroy,
    all_reduce: FnNcclAllReduce,
    reduce_scatter: FnNcclReduceScatter,
    all_gather: FnNcclAllGather,
    broadcast: FnNcclBroadcast,
}

// SAFETY: Dynamic library handle and function pointers are immutable after load.
unsafe impl Send for NcclLibrary {}
unsafe impl Sync for NcclLibrary {}

impl Drop for NcclLibrary {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by `dlopen`.
            unsafe {
                let _ = dlclose(self.handle);
            }
        }
    }
}

impl NcclLibrary {
    fn load(op: &'static str) -> Result<Self, OjasError> {
        #[cfg(not(unix))]
        {
            Err(OjasError::Unsupported {
                op,
                detail: "NCCL dynamic loading is only supported on Unix targets".to_string(),
            })
        }
        #[cfg(unix)]
        {
            const CANDIDATES: &[&CStr] = &[c"libnccl.so.2", c"libnccl.so"];
            let mut handle = ptr::null_mut();
            for name in CANDIDATES {
                // SAFETY: `name` is a valid NUL-terminated C string.
                let h = unsafe { dlopen(name.as_ptr(), RTLD_LAZY) };
                if !h.is_null() {
                    handle = h;
                    break;
                }
            }
            if handle.is_null() {
                return Err(OjasError::Unsupported {
                    op,
                    detail: "libnccl.so.2 / libnccl.so not found at runtime".to_string(),
                });
            }
            let sym = |name: &CStr| -> Result<*mut c_void, OjasError> {
                // SAFETY: `handle` is valid and `name` is NUL-terminated.
                let ptr = unsafe { dlsym(handle, name.as_ptr()) };
                if ptr.is_null() {
                    Err(OjasError::Unsupported {
                        op,
                        detail: "required NCCL symbol missing from libnccl".to_string(),
                    })
                } else {
                    Ok(ptr)
                }
            };
            // SAFETY: Each symbol matches the documented NCCL C ABI.
            unsafe {
                Ok(Self {
                    handle,
                    get_version: std::mem::transmute::<*mut c_void, FnNcclGetVersion>(sym(
                        c"ncclGetVersion",
                    )?),
                    get_unique_id: std::mem::transmute::<*mut c_void, FnNcclGetUniqueId>(sym(
                        c"ncclGetUniqueId",
                    )?),
                    comm_init_rank: std::mem::transmute::<*mut c_void, FnNcclCommInitRank>(sym(
                        c"ncclCommInitRank",
                    )?),
                    comm_destroy: std::mem::transmute::<*mut c_void, FnNcclCommDestroy>(sym(
                        c"ncclCommDestroy",
                    )?),
                    all_reduce: std::mem::transmute::<*mut c_void, FnNcclAllReduce>(sym(
                        c"ncclAllReduce",
                    )?),
                    reduce_scatter: std::mem::transmute::<*mut c_void, FnNcclReduceScatter>(sym(
                        c"ncclReduceScatter",
                    )?),
                    all_gather: std::mem::transmute::<*mut c_void, FnNcclAllGather>(sym(
                        c"ncclAllGather",
                    )?),
                    broadcast: std::mem::transmute::<*mut c_void, FnNcclBroadcast>(sym(
                        c"ncclBroadcast",
                    )?),
                })
            }
        }
    }
}

fn to_nccl_op(op: ReduceOp) -> c_int {
    match op {
        ReduceOp::Sum => NCCL_SUM,
        ReduceOp::Mean => NCCL_AVG,
        ReduceOp::Max => NCCL_MAX,
        ReduceOp::Min => NCCL_MIN,
    }
}

fn check_nccl(op: &'static str, code: c_int) -> Result<(), OjasError> {
    if code == NCCL_SUCCESS {
        Ok(())
    } else {
        Err(OjasError::Backend {
            id: BackendId::Cuda,
            detail: format!("{op}: NCCL call failed with ncclResult_t={code}"),
        })
    }
}

/// NVIDIA NCCL collective communicator implementing [`CollectiveBackend`].
pub struct NcclCollective {
    rank: usize,
    world_size: usize,
    lib: NcclLibrary,
    comm: Mutex<NcclComm>,
    stream: CudaStream,
}

// SAFETY: Communicator access is serialized by `Mutex<NcclComm>`.
unsafe impl Send for NcclCollective {}
unsafe impl Sync for NcclCollective {}

impl Drop for NcclCollective {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.comm.lock() {
            if !guard.is_null() {
                // SAFETY: `*guard` was initialized by `ncclCommInitRank`.
                unsafe {
                    let _ = (self.lib.comm_destroy)(*guard);
                }
                *guard = ptr::null_mut();
            }
        }
    }
}

impl NcclCollective {
    /// Returns `true` if `libnccl` is present and loadable at runtime.
    pub fn is_available() -> bool {
        NcclLibrary::load("nccl_probe").is_ok()
    }

    /// Query the runtime NCCL version integer (e.g. `22105`).
    pub fn version() -> Result<i32, OjasError> {
        let lib = NcclLibrary::load("nccl_version")?;
        let mut ver: c_int = 0;
        // SAFETY: `ver` is a valid out-pointer.
        let code = unsafe { (lib.get_version)(&mut ver) };
        check_nccl("nccl_version", code)?;
        Ok(ver)
    }

    /// Generate a fresh `NcclUniqueId` on rank 0 to broadcast out-of-band to
    /// peers before calling [`Self::init_rank`].
    pub fn unique_id() -> Result<NcclUniqueId, OjasError> {
        let lib = NcclLibrary::load("nccl_unique_id")?;
        let mut id = NcclUniqueId::default();
        // SAFETY: `id` is a valid out-pointer.
        let code = unsafe { (lib.get_unique_id)(&mut id) };
        check_nccl("nccl_unique_id", code)?;
        Ok(id)
    }

    /// Initialize an NCCL communicator for `(rank, world_size)` using `id` and
    /// optional CUDA `stream` (pass `null_mut()` for default stream).
    pub fn init_rank(
        rank: usize,
        world_size: usize,
        id: NcclUniqueId,
        stream: CudaStream,
    ) -> Result<Self, OjasError> {
        const OP: &str = "nccl_init";
        if world_size == 0 || rank >= world_size {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("invalid rank {rank} for world_size {world_size}"),
            });
        }
        let lib = NcclLibrary::load(OP)?;
        let mut comm: NcclComm = ptr::null_mut();
        // SAFETY: `comm` is a valid out-pointer and `id` is a valid NcclUniqueId.
        let code =
            unsafe { (lib.comm_init_rank)(&mut comm, world_size as c_int, id, rank as c_int) };
        check_nccl(OP, code)?;
        Ok(Self {
            rank,
            world_size,
            lib,
            comm: Mutex::new(comm),
            stream,
        })
    }
}

impl CollectiveBackend for NcclCollective {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn all_reduce(&self, tensor: &mut Tensor, op: ReduceOp) -> Result<(), OjasError> {
        const OP: &str = "nccl_all_reduce";
        let _ = read_finite_f32(OP, tensor)?;
        let slice = tensor.f32_slice_mut()?;
        let comm = self.comm.lock().map_err(|_| OjasError::Backend {
            id: BackendId::Cuda,
            detail: format!("{OP}: NCCL communicator lock poisoned"),
        })?;
        // SAFETY: `slice` is a valid f32 buffer of length `slice.len()`.
        let code = unsafe {
            (self.lib.all_reduce)(
                slice.as_ptr().cast(),
                slice.as_mut_ptr().cast(),
                slice.len(),
                NCCL_FLOAT32,
                to_nccl_op(op),
                *comm,
                self.stream,
            )
        };
        check_nccl(OP, code)
    }

    fn reduce_scatter(
        &self,
        input: &Tensor,
        output: &mut Tensor,
        op: ReduceOp,
    ) -> Result<(), OjasError> {
        const OP: &str = "nccl_reduce_scatter";
        if tensor_numel(input) != tensor_numel(output) * self.world_size {
            return Err(OjasError::Shape {
                op: OP,
                detail: "input len must equal output len * world_size".to_string(),
            });
        }
        let in_vals = read_finite_f32(OP, input)?;
        if output.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::F32,
                got: output.dtype(),
            });
        }
        let out_slice = output.f32_slice_mut()?;
        let comm = self.comm.lock().map_err(|_| OjasError::Backend {
            id: BackendId::Cuda,
            detail: format!("{OP}: NCCL communicator lock poisoned"),
        })?;
        // SAFETY: `in_vals` and `out_slice` have validated lengths.
        let code = unsafe {
            (self.lib.reduce_scatter)(
                in_vals.as_ptr().cast(),
                out_slice.as_mut_ptr().cast(),
                out_slice.len(),
                NCCL_FLOAT32,
                to_nccl_op(op),
                *comm,
                self.stream,
            )
        };
        check_nccl(OP, code)
    }

    fn all_gather(&self, input: &Tensor, output: &mut Tensor) -> Result<(), OjasError> {
        const OP: &str = "nccl_all_gather";
        if tensor_numel(output) != tensor_numel(input) * self.world_size {
            return Err(OjasError::Shape {
                op: OP,
                detail: "output len must equal input len * world_size".to_string(),
            });
        }
        let in_vals = read_finite_f32(OP, input)?;
        if output.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::F32,
                got: output.dtype(),
            });
        }
        let out_slice = output.f32_slice_mut()?;
        let comm = self.comm.lock().map_err(|_| OjasError::Backend {
            id: BackendId::Cuda,
            detail: format!("{OP}: NCCL communicator lock poisoned"),
        })?;
        // SAFETY: `in_vals` and `out_slice` have validated lengths.
        let code = unsafe {
            (self.lib.all_gather)(
                in_vals.as_ptr().cast(),
                out_slice.as_mut_ptr().cast(),
                in_vals.len(),
                NCCL_FLOAT32,
                *comm,
                self.stream,
            )
        };
        check_nccl(OP, code)
    }

    fn broadcast(&self, tensor: &mut Tensor, root: usize) -> Result<(), OjasError> {
        const OP: &str = "nccl_broadcast";
        if root >= self.world_size {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("broadcast root {root} >= world_size {}", self.world_size),
            });
        }
        if self.rank == root {
            let _ = read_finite_f32(OP, tensor)?;
        }
        let slice = tensor.f32_slice_mut()?;
        let comm = self.comm.lock().map_err(|_| OjasError::Backend {
            id: BackendId::Cuda,
            detail: format!("{OP}: NCCL communicator lock poisoned"),
        })?;
        // SAFETY: `slice` is a valid f32 buffer of length `slice.len()`.
        let code = unsafe {
            (self.lib.broadcast)(
                slice.as_ptr().cast(),
                slice.as_mut_ptr().cast(),
                slice.len(),
                NCCL_FLOAT32,
                root as c_int,
                *comm,
                self.stream,
            )
        };
        check_nccl(OP, code)
    }

    fn barrier(&self) -> Result<(), OjasError> {
        const OP: &str = "nccl_barrier";
        let mut sentinel = [0.0f32; 1];
        let comm = self.comm.lock().map_err(|_| OjasError::Backend {
            id: BackendId::Cuda,
            detail: format!("{OP}: NCCL communicator lock poisoned"),
        })?;
        // SAFETY: 1-element all_reduce implements a collective barrier.
        let code = unsafe {
            (self.lib.all_reduce)(
                sentinel.as_ptr().cast(),
                sentinel.as_mut_ptr().cast(),
                1,
                NCCL_FLOAT32,
                NCCL_SUM,
                *comm,
                self.stream,
            )
        };
        check_nccl(OP, code)
    }
}
