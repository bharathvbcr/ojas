//! Reproducible benchmark harness for `MetalBackend` serving kernels:
//! - `linear_quant_forward` across decode (`m=1`) and prefill (`m=64`, `m=512`) shapes
//!   for `Affine(4, 64)`, `Affine(4, 128)`, `GgufQ4K`, `GgufQ6K`, and `Int8PerChannel`.
//! - `paged_kv_attention_forward` across decode (`tq=1`, `ctx=256/1024`) and
//!   prefill (`tq=64`, `ctx=256`) shapes for `F32`, `Bf16`, and `Q8`.
//!
//! Run on Apple Silicon macOS:
//! ```text
//! cargo run --release -p ojas-metal --features metal --example serving_kernels_bench
//! ```

#[cfg(all(target_os = "macos", feature = "metal"))]
mod bench {
    use std::time::Instant;

    use ojas_core::{
        AffineSpec, BackendCore, BackendModule, BlockTable, Budget, KvBlockPool, KvPageDType,
        QuantScheme, QuantizedWeight, Tensor,
    };
    use ojas_metal::MetalBackend;

    fn fill_f32(seed: u64, shape: &[usize], budget: &Budget) -> Tensor {
        let n: usize = shape.iter().product();
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            data.push(bits * 0.2 - 0.1);
        }
        Tensor::from_f32(&data, shape, budget).unwrap()
    }

    pub fn run() {
        let hb = Budget::new(2u64 << 30);
        let backend = MetalBackend::new(Budget::new(4u64 << 30)).expect("Metal device required");

        let rows = 4096usize;
        let cols = 4096usize;
        let hw_raw = fill_f32(1001, &[rows, cols], &hb);
        let bf_bits: Vec<u16> = hw_raw
            .f32_slice()
            .unwrap()
            .iter()
            .map(|&v| ojas_core::f32_to_bf16(v))
            .collect();
        let hw_bf16 = Tensor::from_bf16_bits(&bf_bits, &[rows, cols], &hb).unwrap();

        let schemes = [
            (
                "affine_4b_g64",
                QuantScheme::Affine(AffineSpec::new(4, 64).unwrap()),
            ),
            (
                "affine_4b_g128",
                QuantScheme::Affine(AffineSpec::new(4, 128).unwrap()),
            ),
            ("gguf_q4k", QuantScheme::GgufQ4K),
            ("gguf_q6k", QuantScheme::GgufQ6K),
            ("int8_per_channel", QuantScheme::Int8PerChannel),
        ];

        println!("=== Metal linear_quant_forward (rows={rows}, cols={cols}) ===");
        for (name, scheme) in schemes {
            let src_w = match scheme {
                QuantScheme::Affine(_) => &hw_bf16,
                _ => &hw_raw,
            };
            let qw = QuantizedWeight::quantize(src_w, scheme, &hb).unwrap();
            let dp = backend.upload(qw.packed()).unwrap();
            let ds = qw.scales().map(|s| backend.upload(s).unwrap());
            let db = qw.biases().map(|b| backend.upload(b).unwrap());

            for &m in &[1usize, 64, 512] {
                let hx = fill_f32(2000 + m as u64, &[m, cols], &hb);
                let dx = backend.upload(&hx).unwrap();

                for _ in 0..3 {
                    let _ = backend
                        .linear_quant_forward(
                            &dx,
                            &dp,
                            ds.as_ref(),
                            db.as_ref(),
                            scheme,
                            rows,
                            cols,
                        )
                        .unwrap();
                }
                backend.sync().unwrap();

                let iters = if m == 1 { 50 } else { 15 };
                let t0 = Instant::now();
                for _ in 0..iters {
                    let _ = backend
                        .linear_quant_forward(
                            &dx,
                            &dp,
                            ds.as_ref(),
                            db.as_ref(),
                            scheme,
                            rows,
                            cols,
                        )
                        .unwrap();
                }
                backend.sync().unwrap();
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);
                let flops = 2.0 * (m as f64) * (rows as f64) * (cols as f64);
                let tflops = flops / (elapsed_ms * 1e-3) / 1e12;
                println!("  {name:18} m={m:4}  {elapsed_ms:8.3} ms/iter  ({tflops:6.3} TFLOP/s)");
            }
        }

        let batch = 4usize;
        let n_head = 32usize;
        let n_kv_head = 8usize;
        let head_dim = 128usize;
        let block_size = 16usize;

        println!("\n=== Metal paged_kv_attention_forward (B={batch}, H={n_head}, Hkv={n_kv_head}, D={head_dim}) ===");
        for &(label, tq, ctx) in &[
            ("decode_ctx256", 1usize, 256usize),
            ("decode_ctx1024", 1usize, 1024usize),
            ("prefill_tq64_ctx256", 64usize, 256usize),
        ] {
            let blocks_per_seq = ctx.div_ceil(block_size);
            let num_blocks = batch * blocks_per_seq;
            let hq = fill_f32(3001, &[batch, tq, n_head, head_dim], &hb);
            let dq = backend.upload(&hq).unwrap();

            let mut tables = Vec::with_capacity(batch);
            let mut all_slots = Vec::with_capacity(batch * ctx);
            for b in 0..batch {
                let mut bt = BlockTable::new(block_size).unwrap();
                for blk in 0..blocks_per_seq {
                    bt.push_block((b * blocks_per_seq + blk) as u32);
                }
                bt.advance(ctx).unwrap();
                for p in 0..ctx {
                    all_slots.push(bt.physical_slot(p).unwrap());
                }
                tables.push(bt);
            }
            let table_refs: Vec<&BlockTable> = tables.iter().collect();
            let (h_bt, h_ctx) = BlockTable::pack_batch(&table_refs, &hb).unwrap();
            let d_bt = backend.upload(&h_bt).unwrap();
            let d_ctx = backend.upload(&h_ctx).unwrap();
            let h_slots = Tensor::from_u32(&all_slots, &[batch * ctx], &hb).unwrap();
            let d_slots = backend.upload(&h_slots).unwrap();
            let hk = fill_f32(3002, &[batch * ctx, n_kv_head, head_dim], &hb);
            let hv = fill_f32(3003, &[batch * ctx, n_kv_head, head_dim], &hb);
            let dk = backend.upload(&hk).unwrap();
            let dv = backend.upload(&hv).unwrap();

            for page_dtype in [KvPageDType::F32, KvPageDType::Bf16, KvPageDType::Q8] {
                let mut pool = KvBlockPool::new(
                    &backend, 1, num_blocks, block_size, n_kv_head, head_dim, page_dtype,
                )
                .unwrap();
                {
                    let (k_pages, v_pages) = pool.layer_mut(0).unwrap();
                    backend
                        .paged_kv_write(k_pages, &dk, &d_slots, block_size, page_dtype)
                        .unwrap();
                    backend
                        .paged_kv_write(v_pages, &dv, &d_slots, block_size, page_dtype)
                        .unwrap();
                }
                let (k_pages, v_pages) = pool.layer(0).unwrap();

                for _ in 0..3 {
                    let _ = backend
                        .paged_kv_attention_forward(
                            &dq, k_pages, v_pages, &d_bt, &d_ctx, block_size, page_dtype, None,
                        )
                        .unwrap();
                }
                backend.sync().unwrap();

                let iters = 20;
                let t0 = Instant::now();
                for _ in 0..iters {
                    let _ = backend
                        .paged_kv_attention_forward(
                            &dq, k_pages, v_pages, &d_bt, &d_ctx, block_size, page_dtype, None,
                        )
                        .unwrap();
                }
                backend.sync().unwrap();
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);
                println!("  {label:22} {page_dtype:?}: {elapsed_ms:8.3} ms/iter");
            }
        }
    }
}

fn main() {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    bench::run();

    #[cfg(not(all(target_os = "macos", feature = "metal")))]
    eprintln!("serving_kernels_bench requires macOS with `--features metal`");
}
