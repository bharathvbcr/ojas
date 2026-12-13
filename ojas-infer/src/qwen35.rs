//! `Eval`-backed Qwen3.5 text generator over [`ojas_model::qwen35::forward_hidden`].
//!
//! Each decoding step recomputes the full accumulated prefix through the
//! Qwen3.5 hybrid tower (`GatedDeltaNet` + `Attention`), projects the last
//! hidden row through the tied embedding table, and reuses `ojas-infer`'s
//! shared decode and sampling loops ([`crate::decode::decode`],
//! [`crate::decode::generate`], [`crate::argmax_token`], [`crate::sample_token`]).

use std::path::Path;
use std::sync::Arc;

use ojas_core::{Backend, DType, OjasError, Tensor};
use ojas_io::CheckpointView;
use ojas_model::qwen35::{bind, forward_hidden, place_hf, Qwen35Params, Qwen35Spec, Qwen35Tables};
use ojas_model::{ActivationCheckpoint, Eval, Graph};

use crate::decode::{self, check_token, Forward, Pick};
use crate::sample::GenerateConfig;

const OP: &str = "Qwen35Decoder::forward";

/// An `Eval`-backed Qwen3.5 text decoder on any [`Backend`].
pub struct Qwen35Decoder<B: Backend> {
    eval: Eval<B>,
    spec: Qwen35Spec,
    params: Qwen35Params<Tensor>,
    tables: Qwen35Tables,
    max_seq: usize,
}

impl<B: Backend> Qwen35Decoder<B> {
    /// Construct a decoder from already-loaded Qwen3.5 parameters, uploading
    /// them to `backend` and building the partial-RoPE tables for `max_seq`
    /// positions.
    pub fn new(
        backend: B,
        spec: &Qwen35Spec,
        params: &Qwen35Params<Tensor>,
        max_seq: usize,
    ) -> Result<Self, OjasError> {
        check_max_seq("Qwen35Decoder::new", spec, max_seq)?;
        let mut eval = Eval::new(backend);
        let params = bind(&mut eval, params)?;
        let tables =
            Qwen35Tables::new(spec, max_seq, eval.backend().budget())?.upload(eval.backend())?;
        Ok(Self {
            eval,
            spec: spec.clone(),
            params,
            tables,
            max_seq,
        })
    }

    /// Open a single-file or sharded Hugging Face Qwen3.5 checkpoint at `path`
    /// through [`CheckpointView`], place its weights directly onto `backend`
    /// via [`place_hf`], and build the partial-RoPE tables for `max_seq`
    /// positions.
    #[allow(clippy::too_many_arguments)]
    pub fn from_checkpoint(
        backend: B,
        path: &Path,
        spec: &Qwen35Spec,
        prefix: &str,
        linears: DType,
        table: DType,
        max_seq: usize,
    ) -> Result<Self, OjasError> {
        check_max_seq("Qwen35Decoder::from_checkpoint", spec, max_seq)?;
        let view = CheckpointView::open(path).map_err(|e| OjasError::Shape {
            op: "Qwen35Decoder::from_checkpoint",
            detail: format!("open checkpoint {}: {}", path.display(), e.detail()),
        })?;
        let params = place_hf(&backend, spec, &Arc::new(view), prefix, linears, table)?;
        let tables = Qwen35Tables::new(spec, max_seq, backend.budget())?.upload(&backend)?;
        Ok(Self {
            eval: Eval::new(backend),
            spec: spec.clone(),
            params,
            tables,
            max_seq,
        })
    }

    /// The model specification.
    pub fn spec(&self) -> &Qwen35Spec {
        &self.spec
    }

    /// Maximum sequence length supported by this decoder's RoPE tables.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// The backend every op runs on.
    pub fn backend(&self) -> &B {
        self.eval.backend()
    }

    /// Forward `tokens` (`1..=self.max_seq`) through the Qwen3.5 tower and
    /// return the last position's `[vocab]` logits on the host.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, OjasError> {
        if tokens.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "tokens is empty".into(),
            });
        }
        if tokens.len() > self.max_seq {
            return Err(OjasError::CapacityExceeded {
                requested: tokens.len() as u64,
                cap: self.max_seq as u64,
                live: 0,
            });
        }
        for &id in tokens {
            check_token(OP, id, self.spec.vocab)?;
        }
        let host_ids = Tensor::from_u32(tokens, &[1, tokens.len()], self.eval.backend().budget())?;
        let ids = self.eval.backend().upload(&host_ids)?;
        drop(host_ids);
        let h = forward_hidden(
            &mut self.eval,
            &self.spec,
            &self.params,
            &ids,
            &self.tables,
            ActivationCheckpoint::Off,
        )?;
        let d = self.spec.hidden;
        let row_bytes = d * h.dtype().size();
        let last = h.narrow((tokens.len() - 1) * row_bytes, &[1, d], &[d, 1])?;
        let logits = self.eval.linear(&last, &self.params.embed)?;
        self.eval.backend().sync()?;
        let host = self.eval.backend().download(&logits)?;
        host.to_f32_vec()
    }

    /// Greedy continuation of `prompt` up to `max_new_tokens`, stopping early
    /// if any token in `stop_tokens` is emitted (the stop token is included).
    pub fn greedy_decode(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        stop_tokens: &[u32],
    ) -> Result<Vec<u32>, OjasError> {
        let mut step = PrefixStep {
            decoder: self,
            prefix: Vec::new(),
        };
        decode::decode_vec(
            &mut step,
            "Qwen35Decoder::greedy_decode",
            prompt,
            max_new_tokens,
            stop_tokens,
            Pick::Greedy,
        )
    }

    /// Sampled continuation of `prompt` under `cfg`, using `ojas-infer`'s
    /// shared sampling loop (`sample_token` + `SplitMix64`).
    pub fn generate(
        &mut self,
        prompt: &[u32],
        cfg: &GenerateConfig,
    ) -> Result<Vec<u32>, OjasError> {
        let mut step = PrefixStep {
            decoder: self,
            prefix: Vec::new(),
        };
        decode::generate(&mut step, "Qwen35Decoder::generate", prompt, cfg)
    }
}

fn check_max_seq(op: &'static str, spec: &Qwen35Spec, max_seq: usize) -> Result<(), OjasError> {
    spec.validate()?;
    if max_seq == 0 {
        return Err(OjasError::Shape {
            op,
            detail: "max_seq must be at least 1".into(),
        });
    }
    if let Some(limit) = spec.max_positions {
        if max_seq > limit {
            return Err(OjasError::Shape {
                op,
                detail: format!("max_seq {max_seq} exceeds max_position_embeddings {limit}"),
            });
        }
    }
    Ok(())
}

/// Adapts [`Qwen35Decoder`] to [`Forward`] by accumulating the token prefix
/// and recomputing the sequence on each step.
struct PrefixStep<'a, B: Backend> {
    decoder: &'a mut Qwen35Decoder<B>,
    prefix: Vec<u32>,
}

impl<B: Backend> Forward for PrefixStep<'_, B> {
    fn room(&self) -> usize {
        self.decoder.max_seq.saturating_sub(self.prefix.len())
    }

    fn refusal(&self, needed: usize) -> OjasError {
        OjasError::CapacityExceeded {
            requested: self.prefix.len().saturating_add(needed) as u64,
            cap: self.decoder.max_seq as u64,
            live: self.prefix.len() as u64,
        }
    }

    fn vocab(&self) -> usize {
        self.decoder.spec.vocab
    }

    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, OjasError> {
        self.prefix.extend_from_slice(tokens);
        self.decoder.forward(&self.prefix)
    }
}
