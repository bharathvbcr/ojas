# Ephemeral Cloud GPU Runners (`ojas`)

`.github/workflows/test.yml` includes two ephemeral cloud GPU pipelines alongside the existing hosted CPU, lavapipe, and compile jobs:

1. **Apple Silicon Metal 4 (`provision-metal-gpu` -> `macos-metal-gpu` -> `teardown-metal-gpu`)**:
   - Provisions a single-use bare-metal Apple Silicon host (e.g., MacStadium Orka or dedicated cloud Mac host with Metal 4 command queues and M5-class TensorOps).
   - Executes the full workspace test suite including `ojas-metal` with `OJAS_ALLOW_NO_GPU` unset and enforces `./scripts/check_skips.sh count darwin-gpu` (`0` skips in `scripts/skip_counts.txt`).
2. **AMD ROCm HIP (`provision-rocm-gpu` -> `rocm-hip-gpu` -> `teardown-rocm-gpu`)**:
   - Provisions a single-use ephemeral Linux AMD ROCm GPU host with `hip/hip_runtime_api.h` and `libamdhip64`.
   - Compiles and executes `ojas-hip --features hip` (`HipDevice::open` and `copy_roundtrip` tests) on real AMD hardware.

## Lifecycle and Isolation

- **Single-use ephemeral runners:** Every instance registers with `--ephemeral` (one job only) and is terminated immediately by `teardown-*-gpu` (`if: always()`) upon completion, failure, cancellation, or timeout. Provisioning payloads also include `max_lifetime_minutes` so the cloud provider enforces a hard TTL independently.
- **Trigger and fork PR gating:** Ephemeral GPU pipelines run only on:
  - Pushes to `main`
  - Nightly schedule (`0 6 * * *` UTC)
  - Manual `workflow_dispatch`
  - Pull requests carrying the maintainer-applied `run-gpu` label
  - Hosted CPU, lavapipe, Go, MSRV, and compile checks run automatically on every PR. Fork pull requests never trigger cloud GPU runners without maintainer review and `run-gpu` label approval (paired with GitHub Actions repository setting *Require approval for all external contributors*).

## OIDC Authentication (Zero Static Cloud Secrets)

No long-lived cloud credentials or API keys are stored in repository secrets.

- `provision-*-gpu` and `teardown-*-gpu` run on hosted `ubuntu-24.04` with `permissions: { contents: read, id-token: write }` and mint a short-lived GitHub OIDC JWT scoped to `vars.CLOUD_OIDC_AUDIENCE` (default `ojas-ci-gpu-runners`).
- `macos-metal-gpu` and `rocm-hip-gpu` execute with `permissions: { contents: read }` only (no `id-token: write`).

## Repository Variables

Configure under **Settings -> Secrets and variables -> Actions -> Variables**:

| Variable | Purpose |
| --- | --- |
| `EPHEMERAL_METAL_RUNNER_ENABLED` | Set to `true` to enable ephemeral Apple Silicon Metal 4 runs. |
| `METAL_CLOUD_PROVISION_URL` | Optional OIDC-authenticated provisioner endpoint for ephemeral bare-metal Apple Silicon (e.g. Orka/cloud Mac controller). |
| `METAL_GPU_RUNNER` | Optional autoscaled ephemeral Apple Silicon runner label if using a runner scale set instead of `METAL_CLOUD_PROVISION_URL`. |
| `EPHEMERAL_ROCM_RUNNER_ENABLED` | Set to `true` to enable ephemeral AMD ROCm HIP runs. |
| `ROCM_CLOUD_PROVISION_URL` | Optional OIDC-authenticated provisioner endpoint for ephemeral AMD ROCm GPU runners. |
| `ROCM_GPU_RUNNER` | Optional autoscaled ephemeral AMD ROCm runner label if using a runner scale set instead of `ROCM_CLOUD_PROVISION_URL`. |
| `CLOUD_OIDC_AUDIENCE` | Optional OIDC JWT audience (defaults to `ojas-ci-gpu-runners`). |
| `GPU_MONTHLY_SPEND_CAP_USD` | Monthly spend ceiling forwarded in provisioning metadata and enforced by cloud billing alarms (defaults to `300`). |

## Timeouts and Cost Controls

- `provision-metal-gpu` / `teardown-metal-gpu`: `10` minutes each; `macos-metal-gpu`: `90` minutes.
- `provision-rocm-gpu` / `teardown-rocm-gpu`: `10` minutes each; `rocm-hip-gpu`: `45` minutes.
- Configure cloud billing budget alerts at 50%, 80%, and 100% of `GPU_MONTHLY_SPEND_CAP_USD` with automatic provisioning cutoff at 100%.
- Throughput benchmarking remains out of scope for ephemeral shared cloud hosts and stays on dedicated bare-metal runs.
