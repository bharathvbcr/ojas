//! Deterministic TCP (Gloo-compatible) collective backend built solely on
//! `std::net`.
//!
//! Rank 0 acts as the rendezvous coordinator and reduction hub. Every
//! collective exchanges status + payload frames with all ranks, performs
//! reductions in strict rank order `0..world_size` using `f64` accumulation,
//! and refuses to mutate any rank's output tensor if any rank supplied a
//! non-finite value or if the reduction overflows.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use ojas_core::{BackendId, OjasError, Tensor};

use crate::collective::{
    read_finite_f32, reduce_rank_ordered, tensor_numel, write_f32, CollectiveBackend, ReduceOp,
};

const STATUS_OK: u8 = 0;
const STATUS_NONFINITE: u8 = 1;
const STATUS_SHAPE: u8 = 2;

const OP_ALL_REDUCE: u8 = 1;
const OP_REDUCE_SCATTER: u8 = 2;
const OP_ALL_GATHER: u8 = 3;
const OP_BROADCAST: u8 = 4;
const OP_BARRIER: u8 = 5;

const CONNECT_RETRIES: usize = 100;
const CONNECT_RETRY_DELAY: Duration = Duration::from_millis(10);

fn backend_err(op: &'static str, msg: impl Into<String>) -> OjasError {
    OjasError::Backend {
        id: BackendId::Cpu,
        detail: format!("{op}: {}", msg.into()),
    }
}

fn write_frame(
    op: &'static str,
    stream: &mut TcpStream,
    tag: u8,
    status: u8,
    payload: &[f32],
) -> Result<(), OjasError> {
    let mut header = [0u8; 10];
    header[0] = tag;
    header[1] = status;
    header[2..10].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    stream
        .write_all(&header)
        .map_err(|e| backend_err(op, format!("tcp write header failed: {e}")))?;
    if !payload.is_empty() {
        let mut bytes = Vec::with_capacity(payload.len() * 4);
        for &v in payload {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        stream
            .write_all(&bytes)
            .map_err(|e| backend_err(op, format!("tcp write payload failed: {e}")))?;
    }
    stream
        .flush()
        .map_err(|e| backend_err(op, format!("tcp flush failed: {e}")))?;
    Ok(())
}

fn read_frame(
    op: &'static str,
    stream: &mut TcpStream,
    expected_tag: u8,
) -> Result<(u8, Vec<f32>), OjasError> {
    let mut header = [0u8; 10];
    stream
        .read_exact(&mut header)
        .map_err(|e| backend_err(op, format!("tcp read header failed: {e}")))?;
    if header[0] != expected_tag {
        return Err(backend_err(
            op,
            format!(
                "tcp protocol mismatch: expected tag {expected_tag}, got {}",
                header[0]
            ),
        ));
    }
    let status = header[1];
    let len = u64::from_le_bytes(header[2..10].try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(len);
    if len > 0 {
        let mut bytes = vec![0u8; len * 4];
        stream
            .read_exact(&mut bytes)
            .map_err(|e| backend_err(op, format!("tcp read payload failed: {e}")))?;
        for chunk in bytes.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*chunk));
        }
    }
    Ok((status, out))
}

fn status_to_err(op: &'static str, status: u8) -> OjasError {
    match status {
        STATUS_NONFINITE => OjasError::NonFinite { op },
        STATUS_SHAPE => OjasError::Shape {
            op,
            detail: "collective rank shape mismatch".to_string(),
        },
        other => backend_err(op, format!("collective failed with status {other}")),
    }
}

enum TcpRole {
    Single,
    /// Rank 0 holds one stream per worker rank `1..world_size` (index `r - 1`).
    Master(Mutex<Vec<TcpStream>>),
    /// Worker rank `1..world_size` holds a stream to rank 0.
    Worker(Mutex<TcpStream>),
}

/// Deterministic TCP collective backend (Gloo-compatible rendezvous over
/// `std::net::TcpStream`).
pub struct TcpCollective {
    rank: usize,
    world_size: usize,
    role: TcpRole,
}

impl TcpCollective {
    /// Initialize a collective group where rank 0 binds `master_addr` and
    /// worker ranks `1..world_size` connect to `master_addr`.
    pub fn init(
        rank: usize,
        world_size: usize,
        master_addr: SocketAddr,
    ) -> Result<Self, OjasError> {
        const OP: &str = "tcp_collective_init";
        if world_size == 0 || rank >= world_size {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("invalid rank {rank} for world_size {world_size}"),
            });
        }
        if world_size == 1 {
            return Ok(Self {
                rank,
                world_size,
                role: TcpRole::Single,
            });
        }
        if rank == 0 {
            let listener = TcpListener::bind(master_addr)
                .map_err(|e| backend_err(OP, format!("failed to bind {master_addr}: {e}")))?;
            Self::init_master_from_listener(world_size, listener)
        } else {
            Self::init_worker(rank, world_size, master_addr)
        }
    }

    /// Initialize rank 0 from an already-bound [`TcpListener`] (useful when
    /// binding port 0 to avoid port collisions in tests).
    pub fn init_master_from_listener(
        world_size: usize,
        listener: TcpListener,
    ) -> Result<Self, OjasError> {
        const OP: &str = "tcp_collective_init";
        if world_size == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "world_size must be at least 1".to_string(),
            });
        }
        if world_size == 1 {
            return Ok(Self {
                rank: 0,
                world_size: 1,
                role: TcpRole::Single,
            });
        }
        let mut slots: Vec<Option<TcpStream>> = (0..world_size - 1).map(|_| None).collect();
        for _ in 1..world_size {
            let (mut stream, _) = listener
                .accept()
                .map_err(|e| backend_err(OP, format!("accept failed: {e}")))?;
            let _ = stream.set_nodelay(true);
            let mut rank_buf = [0u8; 4];
            stream
                .read_exact(&mut rank_buf)
                .map_err(|e| backend_err(OP, format!("failed to read worker rank: {e}")))?;
            let worker_rank = u32::from_le_bytes(rank_buf) as usize;
            if worker_rank == 0 || worker_rank >= world_size {
                return Err(OjasError::OutOfRange {
                    op: OP,
                    detail: format!("invalid worker rank {worker_rank}"),
                });
            }
            if slots[worker_rank - 1].is_some() {
                return Err(backend_err(
                    OP,
                    format!("duplicate worker rank {worker_rank}"),
                ));
            }
            slots[worker_rank - 1] = Some(stream);
        }
        let mut streams: Vec<TcpStream> = slots
            .into_iter()
            .map(|s| s.ok_or_else(|| backend_err(OP, "missing worker stream")))
            .collect::<Result<Vec<_>, _>>()?;
        // Rendezvous ack so workers know all peers have joined.
        for s in &mut streams {
            s.write_all(&[1u8])
                .map_err(|e| backend_err(OP, format!("rendezvous ack failed: {e}")))?;
        }
        Ok(Self {
            rank: 0,
            world_size,
            role: TcpRole::Master(Mutex::new(streams)),
        })
    }

    fn init_worker(
        rank: usize,
        world_size: usize,
        master_addr: SocketAddr,
    ) -> Result<Self, OjasError> {
        const OP: &str = "tcp_collective_init";
        let mut last_err = None;
        let mut stream_opt = None;
        for _ in 0..CONNECT_RETRIES {
            match TcpStream::connect(master_addr) {
                Ok(s) => {
                    stream_opt = Some(s);
                    break;
                }
                Err(e) => {
                    last_err = Some(e);
                    thread::sleep(CONNECT_RETRY_DELAY);
                }
            }
        }
        let mut stream = stream_opt.ok_or_else(|| {
            backend_err(
                OP,
                format!(
                    "worker {rank} failed to connect to {master_addr}: {:?}",
                    last_err
                ),
            )
        })?;
        let _ = stream.set_nodelay(true);
        stream
            .write_all(&(rank as u32).to_le_bytes())
            .map_err(|e| backend_err(OP, format!("failed to send worker rank: {e}")))?;
        let mut ack = [0u8; 1];
        stream
            .read_exact(&mut ack)
            .map_err(|e| backend_err(OP, format!("rendezvous ack read failed: {e}")))?;
        Ok(Self {
            rank,
            world_size,
            role: TcpRole::Worker(Mutex::new(stream)),
        })
    }

    /// Convenience helper that spawns an in-process `world_size`-rank TCP
    /// collective group over loopback (`127.0.0.1:0`), returning one
    /// `TcpCollective` per rank `0..world_size`.
    pub fn spawn_local_group(world_size: usize) -> Result<Vec<Self>, OjasError> {
        const OP: &str = "tcp_collective_init";
        if world_size == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "world_size must be at least 1".to_string(),
            });
        }
        if world_size == 1 {
            return Ok(vec![Self {
                rank: 0,
                world_size: 1,
                role: TcpRole::Single,
            }]);
        }
        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|e| backend_err(OP, format!("loopback bind failed: {e}")))?;
        let addr = listener
            .local_addr()
            .map_err(|e| backend_err(OP, format!("local_addr failed: {e}")))?;
        let master_handle =
            thread::spawn(move || Self::init_master_from_listener(world_size, listener));
        let mut worker_handles = Vec::with_capacity(world_size - 1);
        for r in 1..world_size {
            worker_handles.push(thread::spawn(move || Self::init(r, world_size, addr)));
        }
        let mut group = Vec::with_capacity(world_size);
        let master = master_handle
            .join()
            .map_err(|_| backend_err(OP, "master init thread panicked"))??;
        group.push(master);
        for h in worker_handles {
            let worker = h
                .join()
                .map_err(|_| backend_err(OP, "worker init thread panicked"))??;
            group.push(worker);
        }
        Ok(group)
    }
}

impl CollectiveBackend for TcpCollective {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn all_reduce(&self, tensor: &mut Tensor, op: ReduceOp) -> Result<(), OjasError> {
        const OP: &str = "all_reduce";
        let local_res = read_finite_f32(OP, tensor);
        match &self.role {
            TcpRole::Single => {
                let vals = local_res?;
                // Single rank: Sum/Mean/Max/Min are all identity on finite values.
                write_f32(OP, tensor, &vals)
            }
            TcpRole::Master(streams) => {
                let mut streams = streams
                    .lock()
                    .map_err(|_| backend_err(OP, "master stream lock poisoned"))?;
                let mut status = STATUS_OK;
                let mut per_rank = Vec::with_capacity(self.world_size);
                match local_res {
                    Ok(v) => per_rank.push(v),
                    Err(OjasError::NonFinite { .. }) => {
                        status = STATUS_NONFINITE;
                        per_rank.push(Vec::new());
                    }
                    Err(_) => {
                        status = STATUS_SHAPE;
                        per_rank.push(Vec::new());
                    }
                }
                for s in streams.iter_mut() {
                    let (st, data) = read_frame(OP, s, OP_ALL_REDUCE)?;
                    if st != STATUS_OK && status == STATUS_OK {
                        status = st;
                    }
                    per_rank.push(data);
                }
                let reduced = if status == STATUS_OK {
                    match reduce_rank_ordered(OP, &per_rank, op) {
                        Ok(r) => r,
                        Err(OjasError::NonFinite { .. }) => {
                            status = STATUS_NONFINITE;
                            Vec::new()
                        }
                        Err(_) => {
                            status = STATUS_SHAPE;
                            Vec::new()
                        }
                    }
                } else {
                    Vec::new()
                };
                for s in streams.iter_mut() {
                    write_frame(OP, s, OP_ALL_REDUCE, status, &reduced)?;
                }
                if status != STATUS_OK {
                    return Err(status_to_err(OP, status));
                }
                write_f32(OP, tensor, &reduced)
            }
            TcpRole::Worker(stream) => {
                let mut stream = stream
                    .lock()
                    .map_err(|_| backend_err(OP, "worker stream lock poisoned"))?;
                match local_res {
                    Ok(v) => write_frame(OP, &mut stream, OP_ALL_REDUCE, STATUS_OK, &v)?,
                    Err(OjasError::NonFinite { .. }) => {
                        write_frame(OP, &mut stream, OP_ALL_REDUCE, STATUS_NONFINITE, &[])?
                    }
                    Err(_) => write_frame(OP, &mut stream, OP_ALL_REDUCE, STATUS_SHAPE, &[])?,
                }
                let (status, reduced) = read_frame(OP, &mut stream, OP_ALL_REDUCE)?;
                if status != STATUS_OK {
                    return Err(status_to_err(OP, status));
                }
                write_f32(OP, tensor, &reduced)
            }
        }
    }

    fn reduce_scatter(
        &self,
        input: &Tensor,
        output: &mut Tensor,
        op: ReduceOp,
    ) -> Result<(), OjasError> {
        const OP: &str = "reduce_scatter";
        let in_len = tensor_numel(input);
        let chunk = tensor_numel(output);
        let expected_in =
            chunk
                .checked_mul(self.world_size)
                .ok_or_else(|| OjasError::OutOfRange {
                    op: OP,
                    detail: "reduce_scatter size overflow".to_string(),
                })?;
        let shape_ok = in_len == expected_in;
        let local_res = if shape_ok {
            read_finite_f32(OP, input)
        } else {
            Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "input len {in_len} != output len {chunk} * world_size {}",
                    self.world_size
                ),
            })
        };
        match &self.role {
            TcpRole::Single => {
                let vals = local_res?;
                write_f32(OP, output, &vals)
            }
            TcpRole::Master(streams) => {
                let mut streams = streams
                    .lock()
                    .map_err(|_| backend_err(OP, "master stream lock poisoned"))?;
                let mut status = STATUS_OK;
                let mut per_rank = Vec::with_capacity(self.world_size);
                match local_res {
                    Ok(v) => per_rank.push(v),
                    Err(OjasError::NonFinite { .. }) => {
                        status = STATUS_NONFINITE;
                        per_rank.push(Vec::new());
                    }
                    Err(_) => {
                        status = STATUS_SHAPE;
                        per_rank.push(Vec::new());
                    }
                }
                for s in streams.iter_mut() {
                    let (st, data) = read_frame(OP, s, OP_REDUCE_SCATTER)?;
                    if st != STATUS_OK && status == STATUS_OK {
                        status = st;
                    }
                    per_rank.push(data);
                }
                let reduced = if status == STATUS_OK {
                    match reduce_rank_ordered(OP, &per_rank, op) {
                        Ok(r) if r.len() == chunk * self.world_size => r,
                        Ok(_) => {
                            status = STATUS_SHAPE;
                            Vec::new()
                        }
                        Err(OjasError::NonFinite { .. }) => {
                            status = STATUS_NONFINITE;
                            Vec::new()
                        }
                        Err(_) => {
                            status = STATUS_SHAPE;
                            Vec::new()
                        }
                    }
                } else {
                    Vec::new()
                };
                for (idx, s) in streams.iter_mut().enumerate() {
                    let r = idx + 1;
                    let slice = if status == STATUS_OK {
                        &reduced[r * chunk..(r + 1) * chunk]
                    } else {
                        &[]
                    };
                    write_frame(OP, s, OP_REDUCE_SCATTER, status, slice)?;
                }
                if status != STATUS_OK {
                    return Err(status_to_err(OP, status));
                }
                write_f32(OP, output, &reduced[..chunk])
            }
            TcpRole::Worker(stream) => {
                let mut stream = stream
                    .lock()
                    .map_err(|_| backend_err(OP, "worker stream lock poisoned"))?;
                match local_res {
                    Ok(v) => write_frame(OP, &mut stream, OP_REDUCE_SCATTER, STATUS_OK, &v)?,
                    Err(OjasError::NonFinite { .. }) => {
                        write_frame(OP, &mut stream, OP_REDUCE_SCATTER, STATUS_NONFINITE, &[])?
                    }
                    Err(_) => write_frame(OP, &mut stream, OP_REDUCE_SCATTER, STATUS_SHAPE, &[])?,
                }
                let (status, shard) = read_frame(OP, &mut stream, OP_REDUCE_SCATTER)?;
                if status != STATUS_OK {
                    return Err(status_to_err(OP, status));
                }
                write_f32(OP, output, &shard)
            }
        }
    }

    fn all_gather(&self, input: &Tensor, output: &mut Tensor) -> Result<(), OjasError> {
        const OP: &str = "all_gather";
        let chunk = tensor_numel(input);
        let out_len = tensor_numel(output);
        let expected_out =
            chunk
                .checked_mul(self.world_size)
                .ok_or_else(|| OjasError::OutOfRange {
                    op: OP,
                    detail: "all_gather size overflow".to_string(),
                })?;
        let shape_ok = out_len == expected_out;
        let local_res = if shape_ok {
            read_finite_f32(OP, input)
        } else {
            Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "output len {out_len} != input len {chunk} * world_size {}",
                    self.world_size
                ),
            })
        };
        match &self.role {
            TcpRole::Single => {
                let vals = local_res?;
                write_f32(OP, output, &vals)
            }
            TcpRole::Master(streams) => {
                let mut streams = streams
                    .lock()
                    .map_err(|_| backend_err(OP, "master stream lock poisoned"))?;
                let mut status = STATUS_OK;
                let mut gathered = Vec::with_capacity(expected_out);
                match local_res {
                    Ok(v) => gathered.extend_from_slice(&v),
                    Err(OjasError::NonFinite { .. }) => status = STATUS_NONFINITE,
                    Err(_) => status = STATUS_SHAPE,
                }
                for s in streams.iter_mut() {
                    let (st, data) = read_frame(OP, s, OP_ALL_GATHER)?;
                    if st != STATUS_OK && status == STATUS_OK {
                        status = st;
                    } else if status == STATUS_OK && data.len() != chunk {
                        status = STATUS_SHAPE;
                    } else if status == STATUS_OK {
                        gathered.extend_from_slice(&data);
                    }
                }
                let payload = if status == STATUS_OK {
                    gathered.as_slice()
                } else {
                    &[]
                };
                for s in streams.iter_mut() {
                    write_frame(OP, s, OP_ALL_GATHER, status, payload)?;
                }
                if status != STATUS_OK {
                    return Err(status_to_err(OP, status));
                }
                write_f32(OP, output, &gathered)
            }
            TcpRole::Worker(stream) => {
                let mut stream = stream
                    .lock()
                    .map_err(|_| backend_err(OP, "worker stream lock poisoned"))?;
                match local_res {
                    Ok(v) => write_frame(OP, &mut stream, OP_ALL_GATHER, STATUS_OK, &v)?,
                    Err(OjasError::NonFinite { .. }) => {
                        write_frame(OP, &mut stream, OP_ALL_GATHER, STATUS_NONFINITE, &[])?
                    }
                    Err(_) => write_frame(OP, &mut stream, OP_ALL_GATHER, STATUS_SHAPE, &[])?,
                }
                let (status, gathered) = read_frame(OP, &mut stream, OP_ALL_GATHER)?;
                if status != STATUS_OK {
                    return Err(status_to_err(OP, status));
                }
                write_f32(OP, output, &gathered)
            }
        }
    }

    fn broadcast(&self, tensor: &mut Tensor, root: usize) -> Result<(), OjasError> {
        const OP: &str = "broadcast";
        if root >= self.world_size {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("broadcast root {root} >= world_size {}", self.world_size),
            });
        }
        let local_res = if self.rank == root {
            read_finite_f32(OP, tensor)
        } else {
            Ok(Vec::new())
        };
        match &self.role {
            TcpRole::Single => {
                let vals = local_res?;
                write_f32(OP, tensor, &vals)
            }
            TcpRole::Master(streams) => {
                let mut streams = streams
                    .lock()
                    .map_err(|_| backend_err(OP, "master stream lock poisoned"))?;
                let (status, payload) = if root == 0 {
                    match local_res {
                        Ok(v) => (STATUS_OK, v),
                        Err(OjasError::NonFinite { .. }) => (STATUS_NONFINITE, Vec::new()),
                        Err(_) => (STATUS_SHAPE, Vec::new()),
                    }
                } else {
                    read_frame(OP, &mut streams[root - 1], OP_BROADCAST)?
                };
                for (idx, s) in streams.iter_mut().enumerate() {
                    let r = idx + 1;
                    if r != root {
                        write_frame(OP, s, OP_BROADCAST, status, &payload)?;
                    } else {
                        // Send ack to root so all ranks return symmetrically.
                        write_frame(OP, s, OP_BROADCAST, status, &[])?;
                    }
                }
                if status != STATUS_OK {
                    return Err(status_to_err(OP, status));
                }
                if root != 0 {
                    write_f32(OP, tensor, &payload)?;
                }
                Ok(())
            }
            TcpRole::Worker(stream) => {
                let mut stream = stream
                    .lock()
                    .map_err(|_| backend_err(OP, "worker stream lock poisoned"))?;
                if self.rank == root {
                    match local_res {
                        Ok(v) => write_frame(OP, &mut stream, OP_BROADCAST, STATUS_OK, &v)?,
                        Err(OjasError::NonFinite { .. }) => {
                            write_frame(OP, &mut stream, OP_BROADCAST, STATUS_NONFINITE, &[])?
                        }
                        Err(_) => write_frame(OP, &mut stream, OP_BROADCAST, STATUS_SHAPE, &[])?,
                    }
                    let (status, _) = read_frame(OP, &mut stream, OP_BROADCAST)?;
                    if status != STATUS_OK {
                        return Err(status_to_err(OP, status));
                    }
                    Ok(())
                } else {
                    let (status, payload) = read_frame(OP, &mut stream, OP_BROADCAST)?;
                    if status != STATUS_OK {
                        return Err(status_to_err(OP, status));
                    }
                    write_f32(OP, tensor, &payload)
                }
            }
        }
    }

    fn barrier(&self) -> Result<(), OjasError> {
        const OP: &str = "barrier";
        match &self.role {
            TcpRole::Single => Ok(()),
            TcpRole::Master(streams) => {
                let mut streams = streams
                    .lock()
                    .map_err(|_| backend_err(OP, "master stream lock poisoned"))?;
                for s in streams.iter_mut() {
                    let _ = read_frame(OP, s, OP_BARRIER)?;
                }
                for s in streams.iter_mut() {
                    write_frame(OP, s, OP_BARRIER, STATUS_OK, &[])?;
                }
                Ok(())
            }
            TcpRole::Worker(stream) => {
                let mut stream = stream
                    .lock()
                    .map_err(|_| backend_err(OP, "worker stream lock poisoned"))?;
                write_frame(OP, &mut stream, OP_BARRIER, STATUS_OK, &[])?;
                let _ = read_frame(OP, &mut stream, OP_BARRIER)?;
                Ok(())
            }
        }
    }
}
