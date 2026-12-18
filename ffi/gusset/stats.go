package gusset

import (
	"math"
	"runtime/debug"

	"github.com/bharathvbcr/gusset/internal/ffi"
)

// AllocStats represents memory statistics exported by the Rust allocator and
// any registered external device memory hooks.
type AllocStats struct {
	LiveBytes          uint64
	PeakBytes          uint64
	AllocCount         uint64
	DeviceLiveBytes    uint64
	UnifiedDeviceBytes uint64
	ParkedDrops        uint64
}

// Stats returns the current memory allocation statistics from Rust, including
// device memory and parked drop telemetry reported by registered engines.
//
// The figures are process-global: they count the Rust and device allocations
// of every handle in the process, not of one handle.
func Stats() AllocStats {
	return AllocStats(ffi.GetAllocStats())
}

func clampInt64(v uint64) int64 {
	if v > uint64(math.MaxInt64) {
		return math.MaxInt64
	}
	return int64(v)
}

func adviseTarget(total int64, st AllocStats) int64 {
	const floor = int64(16 * 1024 * 1024) // 16 MiB floor
	rustLive := clampInt64(st.LiveBytes)
	unifiedGPU := clampInt64(st.UnifiedDeviceBytes)
	// Saturating sum of Rust host heap and unified-memory GPU residency.
	var combined int64
	if rustLive > math.MaxInt64-unifiedGPU {
		combined = math.MaxInt64
	} else {
		combined = rustLive + unifiedGPU
	}

	target := total - combined
	if target < floor {
		target = floor
	}
	return target
}

// AdviseMemoryLimit adjusts Go's runtime memory limit based on total budget,
// Rust live memory, and unified-memory GPU residency.
// Calls debug.SetMemoryLimit(max(total - (rustLive + unifiedGPU), floor)).
// If total < 0, queries the current limit non-destructively.
//
// It returns the limit that was in force before the call, as
// debug.SetMemoryLimit does. A total of 0, or any total at or below
// rustLive + unifiedGPU, makes the target negative or zero, which is raised to
// the 16 MiB floor: 0 sets a 16 MiB limit, it does not remove the limit.
//
// rustLive is what Gusset's counting allocator and its buffers report, and
// unifiedGPU is the unified-memory GPU residency reported via Rust's
// set_external_memory_hook (excluding host staging buffers already counted in
// rustLive). Discrete VRAM (DeviceLiveBytes - UnifiedDeviceBytes) does not
// consume host RAM and is not subtracted here.
func AdviseMemoryLimit(total int64) int64 {
	if total < 0 {
		return debug.SetMemoryLimit(-1)
	}
	return debug.SetMemoryLimit(adviseTarget(total, Stats()))
}
