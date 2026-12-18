//! Decisive check: do the TensorOps and simdgroup GEMM lanes agree bit-for-bit?
//! Separate C buffers (no reuse), compared in-process against a CPU f64 reference.

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
mod common;

#[cfg(target_os = "macos")]
use tessl::gemm::{cast_f32_to_bf16, gemm, gemm_f32_cpu, GemmBackend};
#[cfg(target_os = "macos")]
use tessl::runtime::GpuRuntime;

#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    let rt = GpuRuntime::new()?;
    let (m, n, k) = (256usize, 256usize, 1024usize);
    let a = rt.alloc_tensor_f32(&[m, k])?;
    let b = rt.alloc_tensor_f32(&[k, n])?;
    let c_t = rt.alloc_tensor_f32(&[m, n])?;
    let c_s = rt.alloc_tensor_f32(&[m, n])?;
    let ah = common::fill(m * k, 1);
    let bh = common::fill(k * n, 2);
    a.buffer.write_f32(&ah);
    b.buffer.write_f32(&bh);

    gemm(&a, &b, &c_t, GemmBackend::TensorOps)?;
    rt.synchronize()?;
    let ct = c_t.buffer.read_f32()[..m * n].to_vec();

    gemm(&a, &b, &c_s, GemmBackend::Simdgroup)?;
    rt.synchronize()?;
    let cs = c_s.buffer.read_f32()[..m * n].to_vec();

    let cpu = gemm_f32_cpu(&ah, &bh, m, n, k);

    let mut ref64 = vec![0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0f64;
            for kk in 0..k {
                acc += ah[i * k + kk] as f64 * bh[kk * n + j] as f64;
            }
            ref64[i * n + j] = acc;
        }
    }

    let a_bf = cast_f32_to_bf16(&a)?;
    let b_bf = cast_f32_to_bf16(&b)?;
    let c_bf = rt.alloc_tensor_f32(&[m, n])?;
    gemm(&a_bf, &b_bf, &c_bf, GemmBackend::TensorOps)?;
    rt.synchronize()?;
    let cb = c_bf.buffer.read_f32()[..m * n].to_vec();

    let diff_ts = ct.iter().zip(&cs).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let diff_tc = ct.iter().zip(&cpu).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    // The shared comparator, so a NaN or an empty read is an error here and not
    // the worst of the rest (`f64::max` drops a NaN).
    let err = |lane: &str, v: &[f32]| common::check_against(lane, v, &ref64, common::UNBOUNDED, 0.0);
    let (err_t, err_s, err_cpu, err_bf) = (
        err("tensorops", &ct)?,
        err("simdgroup", &cs)?,
        err("cpu-f32", &cpu)?,
        err("bf16 tensorops", &cb)?,
    );
    println!("M={m} N={n} K={k}  ({} elems)", m * n);
    println!("  tensorops vs simdgroup: {diff_ts} differing floats");
    println!("  tensorops vs cpu-f32  : {diff_tc} differing floats");
    println!(
        "  max|err vs f64 ref| tensorops={:.3e} simdgroup={:.3e} cpu={:.3e}",
        err_t, err_s, err_cpu
    );
    println!(
        "  bf16 lane: max|err vs f64 ref|={:.3e}  rel={:.3e}",
        err_bf,
        err_bf / ref64.iter().fold(0.0f64, |a, r| a.max(r.abs()))
    );
    println!("  samples t/s/cpu: {:?} {:?} {:?}", &ct[..3], &cs[..3], &cpu[..3]);
    Ok(())
}
