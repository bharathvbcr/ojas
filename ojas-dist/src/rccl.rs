//! Feature-gated AMD RCCL collective backend (`--features rccl`).
//!
//! Dynamically loads `librccl.so.1` / `librccl.so` at runtime via POSIX
//! `dlopen`/`dlsym` so single-device builds and systems without ROCm/RCCL
//! installed compile cleanly without link-time dependency on RCCL.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;
use std::sync::Mutex;

use ojas_core::{BackendId, DType, OjasError, Tensor};

use crate::collective::{read_finite_f32, tensor_numel, CollectiveBackend, ReduceOp};

/// Opaque RCCL communicator handle (`ncclComm_t` in RCCL ABI).
pub type RcclComm = *mut c_void;
/// Opaque HIP stream handle (`hipStream_t`).
pub type HipStream = *mut c_void;

/// RCCL unique rendezvous identifier (`ncclUniqueId`, 128 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RcclUniqueId {
    pub internal: [c_char; 128],
}

impl Default for RcclUniqueId {
    fn default() -> Self {
        Self { internal: [0; 128] }
    }
}

const RCCL_SUCCESS: c_int = 0;
const RCCL_FLOAT32: c_int = 7;
const RCCL_SUM: c_int = 0;
const RCCL_MAX: c_int = 2;
const RCCL_MIN: c_int = 3;
const RCCL_AVG: c_int = 4;

type FnRcclGetVersion = unsafe extern "C" fn(*mut c_int) -> c_int;
type FnRcclGetUniqueId = unsafe extern "C" fn(*mut RcclUniqueId) -> c_int;
type FnRcclCommInitRank = unsafe extern "C" fn(*mut RcclComm, c_int, RcclUniqueId, c_int) -> c_int;
type FnRcclCommDestroy = unsafe extern "C" fn(RcclComm) -> c_int;
type FnRcclAllReduce = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    RcclComm,
    HipStream,
) -> c_int;
type FnRcclReduceScatter = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    RcclComm,
    HipStream,
) -> c_int;
type FnRcclAllGather =
    unsafe extern "C" fn(*const c_void, *mut c_void, usize, c_int, RcclComm, HipStream) -> c_int;
type FnRcclBroadcast = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    RcclComm,
    HipStream,
) -> c_int;

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[cfg(unix)]
const RTLD_LAZY: c_int = 1;

struct RcclLibrary {
    handle: *mut c_void,
    get_version: FnRcclGetVersion,
    get_unique_id: FnRcclGetUniqueId,
    comm_init_rank: FnRcclCommInitRank,
    comm_destroy: FnRcclCommDestroy,
    all_reduce: FnRcclAllReduce,
    reduce_scatter: FnRcclReduceScatter,
    all_gather: FnRcclAllGather,
    broadcast: FnRcclBroadcast,
}

// SAFETY: Dynamic library handle and function pointers are immutable after load.
unsafe impl Send for RcclLibrary {}
unsafe impl Sync for RcclLibrary {}

impl Drop for RcclLibrary {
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

impl RcclLibrary {
    fn load(op: &'static str) -> Result<Self, OjasError> {
        #[cfg(not(unix))]
        {
            Err(OjasError::Unsupported {
                op,
                detail: "RCCL dynamic loading is only supported on Unix targets".to_string(),
            })
        }
        #[cfg(unix)]
        {
            const CANDIDATES: &[&CStr] = &[c"librccl.so.1", c"librccl.so"];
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
                    detail: "librccl.so.1 / librccl.so not found at runtime".to_string(),
                });
            }
            let sym = |name: &CStr| -> Result<*mut c_void, OjasError> {
                // SAFETY: `handle` is valid and `name` is NUL-terminated.
                let ptr = unsafe { dlsym(handle, name.as_ptr()) };
                if ptr.is_null() {
                    Err(OjasError::Unsupported {
                        op,
                        detail: "required RCCL symbol missing from librccl".to_string(),
                    })
                } else {
                    Ok(ptr)
                }
            };
            // SAFETY: RCCL exports the NCCL-compatible C ABI.
            unsafe {
                Ok(Self {
                    handle,
                    get_version: std::mem::transmute::<*mut c_void, FnRcclGetVersion>(sym(
                        c"ncclGetVersion",
                    )?),
                    get_unique_id: std::mem::transmute::<*mut c_void, FnRcclGetUniqueId>(sym(
                        c"ncclGetUniqueId",
                    )?),
                    comm_init_rank: std::mem::transmute::<*mut c_void, FnRcclCommInitRank>(sym(
                        c"ncclCommInitRank",
                    )?),
                    comm_destroy: std::mem::transmute::<*mut c_void, FnRcclCommDestroy>(sym(
                        c"ncclCommDestroy",
                    )?),
                    all_reduce: std::mem::transmute::<*mut c_void, FnRcclAllReduce>(sym(
                        c"ncclAllReduce",
                    )?),
                    reduce_scatter: std::mem::transmute::<*mut c_void, FnRcclReduceScatter>(sym(
                        c"ncclReduceScatter",
                    )?),
                    all_gather: std::mem::transmute::<*mut c_void, FnRcclAllGather>(sym(
                        c"ncclAllGather",
                    )?),
                    broadcast: std::mem::transmute::<*mut c_void, FnRcclBroadcast>(sym(
                        c"ncclBroadcast",
                    )?),
                })
            }
        }
    }
}

fn to_rccl_op(op: ReduceOp) -> c_int {
    match op {
        ReduceOp::Sum => RCCL_SUM,
        ReduceOp::Mean => RCCL_AVG,
        ReduceOp::Max => RCCL_MAX,
        ReduceOp::Min => RCCL_MIN,
    }
}

fn check_rccl(op: &'static str, code: c_int) -> Result<(), OjasError> {
    if code == RCCL_SUCCESS {
        Ok(())
    } else {
        Err(OjasError::Backend {
            id: BackendId::Hip,
            detail: format!("{op}: RCCL call failed with ncclResult_t={code}"),
        })
    }
}

/// AMD RCCL collective communicator implementing [`CollectiveBackend`].
pub struct RcclCollective {
    rank: usize,
    world_size: usize,
    lib: RcclLibrary,
    comm: Mutex<RcclComm>,
    stream: HipStream,
}

// SAFETY: Communicator access is serialized by `Mutex<RcclComm>`.
unsafe impl Send for RcclCollective {}
unsafe impl Sync for RcclCollective {}

impl Drop for RcclCollective {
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

impl RcclCollective {
    /// Returns `true` if `librccl` is present and loadable at runtime.
    pub fn is_available() -> bool {
        RcclLibrary::load("rccl_probe").is_ok()
    }

    /// Query the runtime RCCL version integer.
    pub fn version() -> Result<i32, OjasError> {
        let lib = RcclLibrary::load("rccl_version")?;
        let mut ver: c_int = 0;
        // SAFETY: `ver` is a valid out-pointer.
        let code = unsafe { (lib.get_version)(&mut ver) };
        check_rccl("rccl_version", code)?;
        Ok(ver)
    }

    /// Generate a fresh `RcclUniqueId` on rank 0 to broadcast out-of-band to
    /// peers before calling [`Self::init_rank`].
    pub fn unique_id() -> Result<RcclUniqueId, OjasError> {
        let lib = RcclLibrary::load("rccl_unique_id")?;
        let mut id = RcclUniqueId::default();
        // SAFETY: `id` is a valid out-pointer.
        let code = unsafe { (lib.get_unique_id)(&mut id) };
        check_rccl("rccl_unique_id", code)?;
        Ok(id)
    }

    /// Initialize an RCCL communicator for `(rank, world_size)` using `id` and
    /// optional HIP `stream` (pass `null_mut()` for default stream).
    pub fn init_rank(
        rank: usize,
        world_size: usize,
        id: RcclUniqueId,
        stream: HipStream,
    ) -> Result<Self, OjasError> {
        const OP: &str = "rccl_init";
        if world_size == 0 || rank >= world_size {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("invalid rank {rank} for world_size {world_size}"),
            });
        }
        let lib = RcclLibrary::load(OP)?;
        let mut comm: RcclComm = ptr::null_mut();
        // SAFETY: `comm` is a valid out-pointer and `id` is a valid RcclUniqueId.
        let code =
            unsafe { (lib.comm_init_rank)(&mut comm, world_size as c_int, id, rank as c_int) };
        check_rccl(OP, code)?;
        Ok(Self {
            rank,
            world_size,
            lib,
            comm: Mutex::new(comm),
            stream,
        })
    }
}

impl CollectiveBackend for RcclCollective {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn all_reduce(&self, tensor: &mut Tensor, op: ReduceOp) -> Result<(), OjasError> {
        const OP: &str = "rccl_all_reduce";
        let _ = read_finite_f32(OP, tensor)?;
        let slice = tensor.f32_slice_mut()?;
        let comm = self.comm.lock().map_err(|_| OjasError::Backend {
            id: BackendId::Hip,
            detail: format!("{OP}: RCCL communicator lock poisoned"),
        })?;
        // SAFETY: `slice` is a valid f32 buffer of length `slice.len()`.
        let code = unsafe {
            (self.lib.all_reduce)(
                slice.as_ptr().cast(),
                slice.as_mut_ptr().cast(),
                slice.len(),
                RCCL_FLOAT32,
                to_rccl_op(op),
                *comm,
                self.stream,
            )
        };
        check_rccl(OP, code)
    }

    fn reduce_scatter(
        &self,
        input: &Tensor,
        output: &mut Tensor,
        op: ReduceOp,
    ) -> Result<(), OjasError> {
        const OP: &str = "rccl_reduce_scatter";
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
            id: BackendId::Hip,
            detail: format!("{OP}: RCCL communicator lock poisoned"),
        })?;
        // SAFETY: `in_vals` and `out_slice` have validated lengths.
        let code = unsafe {
            (self.lib.reduce_scatter)(
                in_vals.as_ptr().cast(),
                out_slice.as_mut_ptr().cast(),
                out_slice.len(),
                RCCL_FLOAT32,
                to_rccl_op(op),
                *comm,
                self.stream,
            )
        };
        check_rccl(OP, code)
    }

    fn all_gather(&self, input: &Tensor, output: &mut Tensor) -> Result<(), OjasError> {
        const OP: &str = "rccl_all_gather";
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
            id: BackendId::Hip,
            detail: format!("{OP}: RCCL communicator lock poisoned"),
        })?;
        // SAFETY: `in_vals` and `out_slice` have validated lengths.
        let code = unsafe {
            (self.lib.all_gather)(
                in_vals.as_ptr().cast(),
                out_slice.as_mut_ptr().cast(),
                in_vals.len(),
                RCCL_FLOAT32,
                *comm,
                self.stream,
            )
        };
        check_rccl(OP, code)
    }

    fn broadcast(&self, tensor: &mut Tensor, root: usize) -> Result<(), OjasError> {
        const OP: &str = "rccl_broadcast";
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
            id: BackendId::Hip,
            detail: format!("{OP}: RCCL communicator lock poisoned"),
        })?;
        // SAFETY: `slice` is a valid f32 buffer of length `slice.len()`.
        let code = unsafe {
            (self.lib.broadcast)(
                slice.as_ptr().cast(),
                slice.as_mut_ptr().cast(),
                slice.len(),
                RCCL_FLOAT32,
                root as c_int,
                *comm,
                self.stream,
            )
        };
        check_rccl(OP, code)
    }

    fn barrier(&self) -> Result<(), OjasError> {
        const OP: &str = "rccl_barrier";
        let mut sentinel = [0.0f32; 1];
        let comm = self.comm.lock().map_err(|_| OjasError::Backend {
            id: BackendId::Hip,
            detail: format!("{OP}: RCCL communicator lock poisoned"),
        })?;
        // SAFETY: 1-element all_reduce implements a collective barrier.
        let code = unsafe {
            (self.lib.all_reduce)(
                sentinel.as_ptr().cast(),
                sentinel.as_mut_ptr().cast(),
                1,
                RCCL_FLOAT32,
                RCCL_SUM,
                *comm,
                self.stream,
            )
        };
        check_rccl(OP, code)
    }
}
