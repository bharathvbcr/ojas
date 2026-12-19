#!/usr/bin/env bash
# Self-test for check_workflow_gates.sh. Verifies that clean workflows pass and
# that vulnerable fork-PR label-only GPU guards, unguarded self-hosted jobs,
# and unguarded pull_request id-token: write jobs are rejected.
# Invoke: ./scripts/check_workflow_gates_test.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

fail() { echo "check_workflow_gates_test: FAIL: $1" >&2; exit 1; }

expect_fail() {
  local label="$1"
  local content="$2"
  local dir="$tmp/$label"
  mkdir -p "$dir"
  printf '%s\n' "$content" >"$dir/wf.yml"
  if "$HERE/check_workflow_gates.sh" "$dir" >/dev/null 2>&1; then
    fail "$label: vulnerable workflow was accepted"
  fi
}

expect_pass() {
  local label="$1"
  local content="$2"
  local dir="$tmp/$label"
  mkdir -p "$dir"
  printf '%s\n' "$content" >"$dir/wf.yml"
  if ! "$HERE/check_workflow_gates.sh" "$dir" >/dev/null 2>&1; then
    fail "$label: valid workflow was rejected"
  fi
}

# 1. Vulnerable label-only pull_request guard on non-hosted GPU job
expect_fail "label_only_gpu" "name: ci
on:
  pull_request:
    types: [opened, synchronize, labeled]
jobs:
  gpu:
    if: \${{ vars.EPHEMERAL_METAL_RUNNER_ENABLED == 'true' && (github.event_name == 'pull_request' && contains(github.event.pull_request.labels.*.name, 'run-gpu')) }}
    runs-on: \${{ needs.provision.outputs.runner_label }}
"

# 2. Vulnerable pull_request id-token: write job without same-repo guard or environment
expect_fail "unguarded_oidc_pr" "name: ci
on:
  pull_request:
    types: [opened, synchronize]
jobs:
  provision:
    if: \${{ vars.EPHEMERAL_METAL_RUNNER_ENABLED == 'true' && (github.event_name == 'pull_request' && contains(github.event.pull_request.labels.*.name, 'run-gpu')) }}
    runs-on: ubuntu-24.04
    permissions:
      contents: read
      id-token: write
"

# 3. Unguarded self-hosted job
expect_fail "unguarded_self_hosted" "name: ci
on: push
jobs:
  gpu:
    runs-on: [self-hosted, macOS]
"

# 4. Valid same-repo guarded + environment-bound OIDC job and GPU job
expect_pass "guarded_oidc_and_gpu" "name: ci
on:
  push:
    branches: [main]
  pull_request:
    types: [opened, synchronize, labeled]
jobs:
  provision:
    if: \${{ vars.EPHEMERAL_METAL_RUNNER_ENABLED == 'true' && ((github.event_name == 'push' && github.ref == 'refs/heads/main') || (github.event_name == 'pull_request' && github.event.pull_request.head.repo.full_name == github.repository && contains(github.event.pull_request.labels.*.name, 'run-gpu'))) }}
    environment: gpu-runners
    runs-on: ubuntu-24.04
    permissions:
      contents: read
      id-token: write
  gpu:
    if: \${{ vars.EPHEMERAL_METAL_RUNNER_ENABLED == 'true' && ((github.event_name == 'push' && github.ref == 'refs/heads/main') || (github.event_name == 'pull_request' && github.event.pull_request.head.repo.full_name == github.repository && contains(github.event.pull_request.labels.*.name, 'run-gpu'))) }}
    runs-on: \${{ needs.provision.outputs.runner_label }}
  teardown:
    if: \${{ always() && needs.provision-metal-gpu.outputs.instance_id != '' && (github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository) }}
    runs-on: ubuntu-24.04
    permissions:
      contents: read
      id-token: write
"

# 5. Valid push-only OIDC job (e.g. deploy-pages)
expect_pass "push_only_oidc" "name: deploy
on:
  push:
    branches: [main]
jobs:
  deploy:
    runs-on: ubuntu-24.04
    permissions:
      contents: read
      id-token: write
"

# 6. Hosted matrix passes; matrix containing self-hosted is rejected
expect_pass "hosted_matrix" "name: ci
on: pull_request
jobs:
  go:
    strategy:
      matrix:
        include:
          - os: ubuntu-24.04
          - os: macos-latest
    runs-on: \${{ matrix.os }}
"

expect_fail "self_hosted_matrix" "name: ci
on: pull_request
jobs:
  go:
    strategy:
      matrix:
        include:
          - os: ubuntu-24.04
          - os: self-hosted
    runs-on: \${{ matrix.os }}
"

# 7. Reusable workflow_call with hosted default and local caller passing hosted runs-on passes;
#    caller passing self-hosted without if: guard, or reusable workflow with self-hosted default, fails.
dir_reusable_ok="$tmp/reusable_ok"
mkdir -p "$dir_reusable_ok"
cat >"$dir_reusable_ok/reusable-audit.yml" <<'EOF'
name: reusable-audit
on:
  workflow_call:
    inputs:
      runs-on:
        type: string
        default: '["ubuntu-24.04"]'
jobs:
  audit:
    runs-on: ${{ fromJSON(inputs.runs-on) }}
EOF
cat >"$dir_reusable_ok/caller.yml" <<'EOF'
name: caller
on: pull_request
jobs:
  audit:
    uses: ./.github/workflows/reusable-audit.yml
    with:
      runs-on: '["ubuntu-24.04"]'
EOF
if ! "$HERE/check_workflow_gates.sh" "$dir_reusable_ok" >/dev/null 2>&1; then
  fail "reusable_ok: valid hosted reusable workflow caller was rejected"
fi

dir_reusable_self_hosted="$tmp/reusable_self_hosted"
mkdir -p "$dir_reusable_self_hosted"
cp "$dir_reusable_ok/reusable-audit.yml" "$dir_reusable_self_hosted/"
cat >"$dir_reusable_self_hosted/caller.yml" <<'EOF'
name: caller
on: pull_request
jobs:
  audit:
    uses: ./.github/workflows/reusable-audit.yml
    with:
      runs-on: '["self-hosted", "linux", "forge"]'
EOF
if "$HERE/check_workflow_gates.sh" "$dir_reusable_self_hosted" >/dev/null 2>&1; then
  fail "reusable_self_hosted: unguarded self-hosted reusable caller was accepted"
fi

expect_fail "reusable_self_hosted_default" "name: reusable-bad
on:
  workflow_call:
    inputs:
      runs-on:
        type: string
        default: '[\"self-hosted\", \"linux\"]'
jobs:
  audit:
    runs-on: \${{ fromJSON(inputs.runs-on) }}
"

echo "check_workflow_gates_test: ok"
