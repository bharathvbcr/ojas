package gusset

import (
	"math"
	"testing"
)

func TestAdviseTarget_SubtractsUnifiedDeviceBytesAndIgnoresDiscreteVRAM(t *testing.T) {
	const (
		mib = int64(1 << 20)
		gib = int64(1 << 30)
	)

	// Host heap + unified GPU bytes are both subtracted from total.
	stUnified := AllocStats{
		LiveBytes:          100 * uint64(mib),
		DeviceLiveBytes:    300 * uint64(mib),
		UnifiedDeviceBytes: 250 * uint64(mib),
		ParkedDrops:        1,
	}
	got := adviseTarget(gib, stUnified)
	want := gib - 350*mib
	if got != want {
		t.Fatalf("unified target = %d, want %d", got, want)
	}

	// Pure discrete VRAM (UnifiedDeviceBytes == 0) does not shrink Go's host RAM limit.
	stDiscrete := AllocStats{
		LiveBytes:          100 * uint64(mib),
		DeviceLiveBytes:    8 * uint64(gib),
		UnifiedDeviceBytes: 0,
	}
	got = adviseTarget(gib, stDiscrete)
	want = gib - 100*mib
	if got != want {
		t.Fatalf("discrete target = %d, want %d", got, want)
	}

	// Saturated unified bytes clamp to the 16 MiB floor without underflow.
	stSaturated := AllocStats{
		LiveBytes:          math.MaxUint64,
		DeviceLiveBytes:    math.MaxUint64,
		UnifiedDeviceBytes: math.MaxUint64,
	}
	got = adviseTarget(gib, stSaturated)
	if got != 16*mib {
		t.Fatalf("saturated target = %d, want %d", got, 16*mib)
	}
}
