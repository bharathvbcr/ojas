//! Starter example: encoding and parsing BF16, F16, and F32 safetensors with `ojas-io`.

#![forbid(unsafe_code)]

fn main() {
    // snippet:start using_ojas_io_safetensors
    use ojas_io::{encode_f32_as, encode_safetensors, SafeTensors, StDtype, TensorOut};

    let values = [1.0f32, -2.5, 0.1, 65504.0];
    let bf = encode_f32_as(StDtype::BF16, &values).unwrap();
    let hf = encode_f32_as(StDtype::F16, &values).unwrap();
    let f = encode_f32_as(StDtype::F32, &values).unwrap();

    let file = encode_safetensors(
        &[
            TensorOut {
                name: "b",
                dtype: StDtype::BF16,
                shape: &[2, 2],
                data: &bf,
            },
            TensorOut {
                name: "h",
                dtype: StDtype::F16,
                shape: &[4],
                data: &hf,
            },
            TensorOut {
                name: "f",
                dtype: StDtype::F32,
                shape: &[4],
                data: &f,
            },
        ],
        &[], // no metadata
    )
    .unwrap();

    let st = SafeTensors::parse(&file).unwrap();
    assert_eq!(st.info("b").unwrap().dtype, StDtype::BF16);
    assert_eq!(st.info("h").unwrap().dtype, StDtype::F16);
    let (shape, _) = st.read_f32_widened("b").unwrap();
    assert_eq!(shape, vec![2, 2]);
    // snippet:end using_ojas_io_safetensors
    println!("io_safetensors ok: bytes={}", file.len());
}
