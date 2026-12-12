//! Neuron Kernel Interface (NKI) kernel descriptor and NEFF artifact lookup
//! for every [`ojas_core::Backend`] op executed on AWS Trainium.
//!
//! Each op produces a deterministic [`NkiKernelSpec`] naming the NKI kernel
//! entry point, input/output tensor bindings, and NEFF cache filename so
//! `TrainiumRuntime` can load and cache the compiled Neuron Executable File
//! Format (`.neff`) on the target NeuronCore.

#![cfg_attr(not(feature = "trainium"), allow(dead_code))]

use ojas_core::DType;

/// Descriptor for one compiled NKI kernel executable (`.neff`) on Trainium.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NkiKernelSpec {
    pub(crate) kernel_name: String,
    pub(crate) cache_key: String,
    pub(crate) input_names: Vec<String>,
    pub(crate) output_names: Vec<String>,
}

fn dtype_tag(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "f32",
        DType::Bf16 => "bf16",
        DType::F16 => "f16",
        DType::U32 => "u32",
    }
}

fn shape_tag(shape: &[usize]) -> String {
    shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("x")
}

/// Build an [`NkiKernelSpec`] for an op with named inputs, outputs, and scalar
/// compile-time parameters.
pub(crate) fn kernel_spec(
    op: &str,
    inputs: &[(&str, &[usize], DType)],
    outputs: &[(&str, &[usize], DType)],
    params: &str,
) -> NkiKernelSpec {
    let in_sig = inputs
        .iter()
        .map(|(_, s, d)| format!("{}_{}", shape_tag(s), dtype_tag(*d)))
        .collect::<Vec<_>>()
        .join("__");
    let out_sig = outputs
        .iter()
        .map(|(_, s, d)| format!("{}_{}", shape_tag(s), dtype_tag(*d)))
        .collect::<Vec<_>>()
        .join("__");
    let cache_key = if params.is_empty() {
        format!("ojas_nki_{op}__{in_sig}__to__{out_sig}")
    } else {
        format!("ojas_nki_{op}__{in_sig}__to__{out_sig}__{params}")
    };
    NkiKernelSpec {
        kernel_name: format!("ojas_nki_{op}"),
        cache_key,
        input_names: inputs.iter().map(|(n, _, _)| (*n).to_string()).collect(),
        output_names: outputs.iter().map(|(n, _, _)| (*n).to_string()).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nki_kernel_specs_are_deterministic_and_distinct() {
        let lin = kernel_spec(
            "linear_fwd",
            &[("x", &[4, 16], DType::F32), ("w", &[8, 16], DType::F32)],
            &[("y", &[4, 8], DType::F32)],
            "",
        );
        assert_eq!(lin.kernel_name, "ojas_nki_linear_fwd");
        assert_eq!(lin.input_names, vec!["x", "w"]);
        assert_eq!(lin.output_names, vec!["y"]);

        let argmax = kernel_spec(
            "argmax_rows",
            &[("logits", &[4, 32], DType::F32)],
            &[("indices", &[4], DType::U32)],
            "",
        );
        let topk = kernel_spec(
            "topk_rows",
            &[("logits", &[4, 32], DType::F32)],
            &[
                ("values", &[4, 5], DType::F32),
                ("indices", &[4, 5], DType::U32),
            ],
            "k5",
        );
        assert_ne!(lin.cache_key, argmax.cache_key);
        assert_ne!(argmax.cache_key, topk.cache_key);
    }
}
