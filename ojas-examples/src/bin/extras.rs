//! Starter example: `ojas-cluster` CPU fitting, `ojas-simd` tile GEMM,
//! and `ojas-device` resource planning.

#![forbid(unsafe_code)]

fn cluster_cpu() {
    // snippet:start using_ojas_cluster_cpu
    use ojas_cluster::{fit_cpu, CpuMath, CpuPool, EmeansConfig};
    use ojas_core::{Budget, Tensor};

    let budget = Budget::new(1 << 24);
    let rows = [
        0.0f32, 0.0, 0.1, -0.1, -0.1, 0.1, 5.0, 5.0, 5.1, 4.9, 4.9, 5.1,
    ];
    let x_f32 = Tensor::from_f32(&rows, &[6, 2], &budget).unwrap();
    let cfg = EmeansConfig::new(2);

    let pool_pinned = CpuPool::new(Some(2)).unwrap();
    let fit = fit_cpu(&pool_pinned, &x_f32, None, &cfg, CpuMath::Fast, &budget).unwrap();
    assert_eq!(fit.centroids.shape(), &[2, 2]);
    // snippet:end using_ojas_cluster_cpu
    println!("cluster_cpu ok: centroids={:?}", fit.centroids.shape());
}

fn simd_gemm() {
    // snippet:start using_ojas_simd_gemm
    use ojas_simd::sgemm_tile;

    let mut c = [10.0f32];
    sgemm_tile(1, 1, 1, &[3.0], 1, 1, &[4.0], 1, 1, &mut c, 1, true).unwrap();
    assert_eq!(c, [22.0]);
    sgemm_tile(1, 1, 1, &[3.0], 1, 1, &[4.0], 1, 1, &mut c, 1, false).unwrap();
    assert_eq!(c, [12.0]);
    // snippet:end using_ojas_simd_gemm
    println!("simd_gemm ok: c={c:?}");
}

fn device_plan() {
    // snippet:start using_ojas_device_plan
    use ojas_device::{
        Device, HostMemory, MemoryArchitecture, MemoryProbe, MemoryReport, ResourcePlan,
        ResourcePolicy, SystemProfile,
    };

    struct NoGpu;
    impl MemoryProbe for NoGpu {
        fn kind(&self) -> Device {
            Device::Cpu
        }
        fn memory_bytes(&self) -> MemoryReport {
            MemoryReport::Unknown
        }
    }

    let mut profile = SystemProfile::from_memory(HostMemory::all_unknown());
    profile.architecture = MemoryArchitecture::Unified;
    let plan = ResourcePlan::derive(&ResourcePolicy::new(10), &profile, &[] as &[NoGpu]);
    assert!(!plan.shared_budget);
    // snippet:end using_ojas_device_plan
    println!("device_plan ok: budget_bytes={}", plan.budget_bytes);
}

fn main() {
    cluster_cpu();
    simd_gemm();
    device_plan();
}
