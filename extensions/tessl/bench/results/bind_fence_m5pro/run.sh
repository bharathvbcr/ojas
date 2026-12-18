#!/usr/bin/env bash
# D1 (owner review 2026-11-30): the paired bind-fence benchmark the +0.45 ns
# figure never had. One tree copy at /Users/bharath/Code/bindbench/{ojas,tessl}
# with one target dir: "before" is tessl 01488db (the parent of the w11-fence
# merge, co-dated with ojas 1100a98) plus bench_bind_fence from c429412 (the same
# file as in 7eae28d); "after" is tessl 7eae28d beside ojas 3047e79. A third
# lane, "control", runs the after binary again: after/control is the noise floor.
set -eu
B=/Users/bharath/Code/bindbench
T=/Users/bharath/Code/research/tessl
O=/Users/bharath/Code/research/ojas
rm -rf "$B"
mkdir -p "$B/ojas" "$B/tessl" "$B/bins"
# One target dir per arm: git archive stamps files with commit times, older
# than a shared dir's fingerprints, so a shared dir silently reuses the
# first arm's build (the first run produced two identical binaries).
export CARGO_BUILD_JOBS=2

echo "== before: tessl 01488db + bench file, ojas 1100a98"
export CARGO_TARGET_DIR="$B/target-before"
git -C "$O" archive 1100a98 | tar -x -C "$B/ojas"
git -C "$T" archive 01488db | tar -x -C "$B/tessl"
git -C "$T" show c429412:src/bin/bench_bind_fence.rs > "$B/tessl/src/bin/bench_bind_fence.rs"
cargo build --release --manifest-path "$B/tessl/Cargo.toml" --bin bench_bind_fence
cp "$CARGO_TARGET_DIR/release/bench_bind_fence" "$B/bins/before"

echo "== after: tessl 7eae28d, ojas 3047e79"
export CARGO_TARGET_DIR="$B/target-after"
rm -rf "$B/ojas" "$B/tessl"
mkdir -p "$B/ojas" "$B/tessl"
git -C "$O" archive 3047e79 | tar -x -C "$B/ojas"
git -C "$T" archive 7eae28d | tar -x -C "$B/tessl"
cargo build --release --manifest-path "$B/tessl/Cargo.toml" --bin bench_bind_fence --bin bench_paired
cp "$CARGO_TARGET_DIR/release/bench_bind_fence" "$B/bins/after"
cp "$CARGO_TARGET_DIR/release/bench_paired" "$B/bins/bench_paired"
shasum -a 256 "$B/bins/before" "$B/bins/after"
[ "$(shasum -a 256 < "$B/bins/before")" != "$(shasum -a 256 < "$B/bins/after")" ] || { echo "before and after are the same binary"; exit 4; }

echo "== load before: $(sysctl -n vm.loadavg)"
"$B/bins/bench_paired" --format metrics --evidence --rounds 8 --out "$B/bind_fence_m5pro.json" \
  "before=$B/bins/before" "after=$B/bins/after" "control=$B/bins/after"
echo "== load after: $(sysctl -n vm.loadavg)"
