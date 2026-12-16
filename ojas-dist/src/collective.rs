//! Deterministic in-process multi-rank CPU collective implementation.
//!
//! All reductions accumulate in fixed rank order (`0..world_size`) using `f64`
//! for `Sum` and `Mean`, so outputs are bit-identical regardless of thread
//! scheduling order. Every collective barrier has a bounded `Duration` timeout
//! so a stalled or dropped rank fails closed rather than deadlocking.

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use ojas_core::{BackendCollective, BackendId, Budget, DType, OjasError, ReduceOp, Tensor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CollectiveKind {
    AllReduce(ReduceOp),
    ReduceScatter(ReduceOp),
    AllGather,
    Broadcast(usize),
}

struct BarrierState {
    generation: u64,
    kind: Option<CollectiveKind>,
    expected_len: Option<usize>,
    inputs: Vec<Option<Vec<f32>>>,
    arrived: usize,
    output: Option<Result<Vec<f32>, String>>,
    completed_readers: usize,
    failed: Option<String>,
}

struct SharedGroup {
    world_size: usize,
    timeout: Duration,
    state: Mutex<BarrierState>,
    cvar: Condvar,
}

/// Factory for a synchronized in-process multi-rank [`CpuCollective`] group.
pub struct CpuCollectiveGroup;

impl CpuCollectiveGroup {
    /// Create `world_size` rank handles sharing a synchronized collective group.
    ///
    /// Each rank charges its output tensors to `budgets[rank]` (or a cloned
    /// shared budget). `timeout` bounds every collective rendezvous.
    #[allow(clippy::new_ret_no_self)]
    pub fn new(
        world_size: usize,
        budgets: Vec<Budget>,
        timeout: Duration,
    ) -> Result<Vec<CpuCollective>, OjasError> {
        const OP: &str = "CpuCollectiveGroup::new";
        if world_size == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "world_size must be >= 1".to_string(),
            });
        }
        if budgets.len() != world_size {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "expected {} budgets for world_size {}, got {}",
                    world_size,
                    world_size,
                    budgets.len()
                ),
            });
        }
        if timeout.is_zero() {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "collective timeout must be > 0".to_string(),
            });
        }
        let shared = Arc::new(SharedGroup {
            world_size,
            timeout,
            state: Mutex::new(BarrierState {
                generation: 0,
                kind: None,
                expected_len: None,
                inputs: vec![None; world_size],
                arrived: 0,
                output: None,
                completed_readers: 0,
                failed: None,
            }),
            cvar: Condvar::new(),
        });
        Ok(budgets
            .into_iter()
            .enumerate()
            .map(|(rank, budget)| CpuCollective {
                rank,
                budget,
                shared: Arc::clone(&shared),
            })
            .collect())
    }
}

/// One rank's handle into a [`CpuCollectiveGroup`].
#[derive(Clone)]
pub struct CpuCollective {
    rank: usize,
    budget: Budget,
    shared: Arc<SharedGroup>,
}

impl CpuCollective {
    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    fn backend_err(detail: String) -> OjasError {
        OjasError::Backend {
            id: BackendId::Cpu,
            detail,
        }
    }

    /// Execute one synchronized collective round across all `world_size` ranks.
    /// Returns the flat `Vec<f32>` result for this rank.
    fn rendezvous(
        &self,
        op_name: &'static str,
        kind: CollectiveKind,
        local: Vec<f32>,
    ) -> Result<Vec<f32>, OjasError> {
        let ws = self.shared.world_size;
        let deadline = Instant::now() + self.shared.timeout;
        let mut st = self.shared.state.lock().map_err(|_| OjasError::Poisoned)?;

        // Wait until any previous generation has finished draining all readers.
        while st.output.is_some() && st.failed.is_none() {
            let now = Instant::now();
            if now >= deadline {
                let msg = format!(
                    "{op_name}: rank {} timed out waiting for previous collective",
                    self.rank
                );
                st.failed = Some(msg.clone());
                self.shared.cvar.notify_all();
                return Err(Self::backend_err(msg));
            }
            let (guard, _) = self
                .shared
                .cvar
                .wait_timeout(st, deadline - now)
                .map_err(|_| OjasError::Poisoned)?;
            st = guard;
        }

        if let Some(err) = &st.failed {
            return Err(Self::backend_err(err.clone()));
        }

        // Validate collective kind and element length match across ranks.
        let my_gen = st.generation;
        if let Some(prev_kind) = st.kind {
            if prev_kind != kind {
                let msg = format!(
                    "{op_name}: rank {} collective mismatch (expected {:?}, got {:?})",
                    self.rank, prev_kind, kind
                );
                st.failed = Some(msg.clone());
                self.shared.cvar.notify_all();
                return Err(Self::backend_err(msg));
            }
        } else {
            st.kind = Some(kind);
        }

        if let Some(expected_len) = st.expected_len {
            if expected_len != local.len() {
                let msg = format!(
                    "{op_name}: rank {} length mismatch (expected {expected_len}, got {})",
                    self.rank,
                    local.len()
                );
                st.failed = Some(msg.clone());
                self.shared.cvar.notify_all();
                return Err(Self::backend_err(msg));
            }
        } else {
            st.expected_len = Some(local.len());
        }

        if st.inputs[self.rank].is_some() {
            let msg = format!(
                "{op_name}: rank {} entered collective twice in generation {my_gen}",
                self.rank
            );
            st.failed = Some(msg.clone());
            self.shared.cvar.notify_all();
            return Err(Self::backend_err(msg));
        }

        st.inputs[self.rank] = Some(local);
        st.arrived += 1;

        if st.arrived == ws {
            // Last rank to arrive computes the deterministic fixed-rank-order result.
            let computed = compute_collective(op_name, kind, &st.inputs);
            st.output = Some(computed);
            st.completed_readers = 0;
            self.shared.cvar.notify_all();
        } else {
            while st.output.is_none() && st.failed.is_none() && st.generation == my_gen {
                let now = Instant::now();
                if now >= deadline {
                    let msg = format!(
                        "{op_name}: rank {} timed out after {:?} ({}/{} ranks arrived)",
                        self.rank, self.shared.timeout, st.arrived, ws
                    );
                    st.failed = Some(msg.clone());
                    self.shared.cvar.notify_all();
                    return Err(Self::backend_err(msg));
                }
                let (guard, _) = self
                    .shared
                    .cvar
                    .wait_timeout(st, deadline - now)
                    .map_err(|_| OjasError::Poisoned)?;
                st = guard;
            }
        }

        if let Some(err) = &st.failed {
            return Err(Self::backend_err(err.clone()));
        }

        let res = match st.output.as_ref() {
            Some(Ok(full)) => match kind {
                CollectiveKind::ReduceScatter(_) => {
                    let shard_len = full.len() / ws;
                    let start = self.rank * shard_len;
                    Ok(full[start..start + shard_len].to_vec())
                }
                _ => Ok(full.clone()),
            },
            Some(Err(msg)) => Err(Self::backend_err(msg.clone())),
            None => Err(Self::backend_err(format!(
                "{op_name}: missing collective output"
            ))),
        };

        st.completed_readers += 1;
        if st.completed_readers == ws {
            st.generation += 1;
            st.kind = None;
            st.expected_len = None;
            st.inputs.fill(None);
            st.arrived = 0;
            st.output = None;
            st.completed_readers = 0;
            self.shared.cvar.notify_all();
        }
        res
    }
}

fn compute_collective(
    op_name: &'static str,
    kind: CollectiveKind,
    inputs: &[Option<Vec<f32>>],
) -> Result<Vec<f32>, String> {
    let ws = inputs.len();
    let slices: Vec<&[f32]> = inputs
        .iter()
        .map(|o| {
            o.as_deref()
                .ok_or_else(|| format!("{op_name}: missing rank input"))
        })
        .collect::<Result<_, _>>()?;
    let len = slices[0].len();

    match kind {
        CollectiveKind::AllReduce(op) | CollectiveKind::ReduceScatter(op) => {
            if matches!(kind, CollectiveKind::ReduceScatter(_)) && !len.is_multiple_of(ws) {
                return Err(format!(
                    "{op_name}: element count {len} is not divisible by world_size {ws}"
                ));
            }
            let mut out = vec![0.0f32; len];
            for i in 0..len {
                let val = match op {
                    ReduceOp::Sum => {
                        let mut acc = 0.0f64;
                        for s in &slices {
                            if !s[i].is_finite() {
                                return Err(format!("{op_name}: non-finite input at index {i}"));
                            }
                            acc += f64::from(s[i]);
                        }
                        acc as f32
                    }
                    ReduceOp::Mean => {
                        let mut acc = 0.0f64;
                        for s in &slices {
                            if !s[i].is_finite() {
                                return Err(format!("{op_name}: non-finite input at index {i}"));
                            }
                            acc += f64::from(s[i]);
                        }
                        (acc / ws as f64) as f32
                    }
                    ReduceOp::Max => {
                        let mut m = f32::NEG_INFINITY;
                        for s in &slices {
                            if !s[i].is_finite() {
                                return Err(format!("{op_name}: non-finite input at index {i}"));
                            }
                            if s[i] > m {
                                m = s[i];
                            }
                        }
                        m
                    }
                    ReduceOp::Min => {
                        let mut m = f32::INFINITY;
                        for s in &slices {
                            if !s[i].is_finite() {
                                return Err(format!("{op_name}: non-finite input at index {i}"));
                            }
                            if s[i] < m {
                                m = s[i];
                            }
                        }
                        m
                    }
                };
                if !val.is_finite() {
                    return Err(format!("{op_name}: non-finite reduced value at index {i}"));
                }
                out[i] = val;
            }
            Ok(out)
        }
        CollectiveKind::AllGather => {
            let mut out = Vec::with_capacity(len * ws);
            for s in &slices {
                if !s.iter().all(|v| v.is_finite()) {
                    return Err(format!("{op_name}: non-finite input in all_gather"));
                }
                out.extend_from_slice(s);
            }
            Ok(out)
        }
        CollectiveKind::Broadcast(root) => {
            if root >= ws {
                return Err(format!(
                    "{op_name}: root rank {root} out of range for world_size {ws}"
                ));
            }
            let src = slices[root];
            if !src.iter().all(|v| v.is_finite()) {
                return Err(format!("{op_name}: non-finite input on root rank {root}"));
            }
            Ok(src.to_vec())
        }
    }
}

impl BackendCollective for CpuCollective {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.shared.world_size
    }

    fn all_reduce(&self, tensor: &mut Tensor, op: ReduceOp) -> Result<(), OjasError> {
        const OP: &str = "CpuCollective::all_reduce";
        if tensor.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::F32,
                got: tensor.dtype(),
            });
        }
        let len = tensor.num_elements()?;
        tensor.ensure_writable_f32(len)?;
        let local = tensor.to_f32_vec()?;
        let reduced = self.rendezvous(OP, CollectiveKind::AllReduce(op), local)?;
        tensor.f32_slice_mut()?.copy_from_slice(&reduced);
        Ok(())
    }

    fn reduce_scatter(&self, input: &Tensor, op: ReduceOp) -> Result<Tensor, OjasError> {
        const OP: &str = "CpuCollective::reduce_scatter";
        if input.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::F32,
                got: input.dtype(),
            });
        }
        let local = input.to_f32_vec()?;
        let shard = self.rendezvous(OP, CollectiveKind::ReduceScatter(op), local)?;
        let shard_len = shard.len();
        Tensor::from_f32(&shard, &[shard_len], &self.budget)
    }

    fn all_gather(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "CpuCollective::all_gather";
        if input.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::F32,
                got: input.dtype(),
            });
        }
        let local = input.to_f32_vec()?;
        let full = self.rendezvous(OP, CollectiveKind::AllGather, local)?;
        let full_len = full.len();
        Tensor::from_f32(&full, &[full_len], &self.budget)
    }

    fn broadcast(&self, tensor: &mut Tensor, root: usize) -> Result<(), OjasError> {
        const OP: &str = "CpuCollective::broadcast";
        if tensor.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::F32,
                got: tensor.dtype(),
            });
        }
        if root >= self.shared.world_size {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "root rank {root} out of range for world_size {}",
                    self.shared.world_size
                ),
            });
        }
        let len = tensor.num_elements()?;
        tensor.ensure_writable_f32(len)?;
        let local = tensor.to_f32_vec()?;
        let out = self.rendezvous(OP, CollectiveKind::Broadcast(root), local)?;
        tensor.f32_slice_mut()?.copy_from_slice(&out);
        Ok(())
    }
}
