//! Host cost of the two paths every `SharedBuf` fence check sits on: an owned
//! bind (`bind_gpu_buf`) and a host map (`try_contents_f32`), each on a plain
//! pooled buffer (no fence) and on one that backs a `SharedBuf` (fenced).
//!
//! Nothing here runs a kernel. The bind loop encodes `BINDS` binds into one
//! open command buffer and times only that loop; the map loop times `MAPS`
//! map/unmap pairs. Each figure is the minimum over `REPEATS` repeats, in
//! nanoseconds, printed as a `METRIC name value` line for
//! `bench_paired --format metrics`.
//!
//! Environment: `BENCH_BINDS` (default 4096), `BENCH_MAPS` (default 256),
//! `BENCH_REPEATS` (default 15).

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
use std::time::Instant;

#[cfg(target_os = "macos")]
use tessl::shared_buf::SharedAlloc;
#[cfg(target_os = "macos")]
use tessl::tensor::GpuBuffer;
#[cfg(target_os = "macos")]
use tessl::GpuRuntime;

#[cfg(target_os = "macos")]
fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

/// Nanoseconds per bind of `buf`, over `binds` binds in one binder scope.
#[cfg(target_os = "macos")]
fn bind_ns(rt: &GpuRuntime, buf: &GpuBuffer, binds: usize) -> Result<f64, String> {
    let mut ns = 0.0;
    rt.with_binder(|bnd| {
        let t = Instant::now();
        for i in 0..binds {
            bnd.bind_gpu_buf(buf, i % 8);
        }
        ns = t.elapsed().as_nanos() as f64 / binds as f64;
        Ok(())
    })?;
    rt.synchronize()?;
    Ok(ns)
}

/// Nanoseconds per host map and unmap of `buf`.
#[cfg(target_os = "macos")]
fn map_ns(buf: &GpuBuffer, maps: usize) -> Result<f64, String> {
    let t = Instant::now();
    for _ in 0..maps {
        let m = buf.try_contents_f32()?;
        std::hint::black_box(m.len());
    }
    Ok(t.elapsed().as_nanos() as f64 / maps as f64)
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    let binds = env_usize("BENCH_BINDS", 4096);
    let maps = env_usize("BENCH_MAPS", 256);
    let repeats = env_usize("BENCH_REPEATS", 15);
    let rt = GpuRuntime::new()?;
    rt.set_async_encode(true)?;
    let plain = rt.alloc_buffer(4096)?;
    let alloc = SharedAlloc::new(&rt, 4096)?;
    let fenced = alloc
        .shared_buf()
        .to_gpu_buffer()
        .ok_or("to_gpu_buffer is None on the runtime's thread")?;

    let (mut bp, mut bf, mut mp, mut mf) = (f64::MAX, f64::MAX, f64::MAX, f64::MAX);
    for _ in 0..repeats {
        bp = bp.min(bind_ns(&rt, &plain, binds)?);
        bf = bf.min(bind_ns(&rt, &fenced, binds)?);
        mp = mp.min(map_ns(&plain, maps)?);
        mf = mf.min(map_ns(&fenced, maps)?);
    }
    println!("METRIC bind_plain_ns {bp:.3}");
    println!("METRIC bind_fenced_ns {bf:.3}");
    println!("METRIC map_plain_ns {mp:.3}");
    println!("METRIC map_fenced_ns {mf:.3}");
    Ok(())
}
