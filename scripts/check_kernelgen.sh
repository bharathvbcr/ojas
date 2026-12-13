#!/usr/bin/env bash
# Verify that every GPU shader and host-mirror file emitted by `ojas-kernelgen`
# matches the committed file in this repository byte for byte.
set -euo pipefail

cd "$(dirname "$0")/.."
cargo run -p ojas-kernelgen -- --check
