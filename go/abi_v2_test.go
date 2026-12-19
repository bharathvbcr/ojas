package ojas

import (
	"context"
	"errors"
	"math"
	"sync"
	"testing"
)

func TestDecisionBCEStepAndScore(t *testing.T) {
	if err := Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = Close(context.Background()) })

	ctx := context.Background()
	id, err := NewDecisionModel(ctx, DecisionOptions{
		LoadOptions: LoadOptions{Device: DeviceCPU, BudgetBytes: 32 << 20},
		InFeatures:  4,
		LR:          0.2,
		Seed:        42,
	})
	if err != nil {
		t.Fatalf("NewDecisionModel: %v", err)
	}
	defer func() { _ = Free(ctx, id) }()

	features := []float32{
		2.0, 1.0, 0.5, 0.0,
		1.5, 2.0, 0.0, 0.5,
		-2.0, -1.0, -0.5, 0.0,
		-1.5, -2.0, 0.0, -0.5,
	}
	labels := []float32{1, 1, 0, 0}

	var firstLoss, lastLoss float32
	for step := 1; step <= 25; step++ {
		res, err := DecisionBCEStep(ctx, id, 4, features, labels, DecisionStepOptions{
			PosWeight: 1.0,
		})
		if err != nil {
			t.Fatalf("DecisionBCEStep(%d): %v", step, err)
		}
		if res.Step != uint64(step) {
			t.Fatalf("step = %d, want %d", res.Step, step)
		}
		if math.IsNaN(float64(res.Loss)) || math.IsInf(float64(res.Loss), 0) {
			t.Fatalf("non-finite loss at step %d: %v", step, res.Loss)
		}
		if step == 1 {
			firstLoss = res.Loss
		}
		lastLoss = res.Loss
	}
	if lastLoss >= firstLoss {
		t.Fatalf("expected BCE loss to decrease: first=%v last=%v", firstLoss, lastLoss)
	}

	logits, err := DecisionScore(ctx, id, 4, features)
	if err != nil {
		t.Fatalf("DecisionScore: %v", err)
	}
	if len(logits) != 4 {
		t.Fatalf("len(logits) = %d, want 4", len(logits))
	}
	if !(logits[0] > 0 && logits[1] > 0 && logits[2] < 0 && logits[3] < 0) {
		t.Fatalf("expected linearly separable logits [+ + - -], got %v", logits)
	}
}

func TestCalibrateAndThresholdRoundTrip(t *testing.T) {
	if err := Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = Close(context.Background()) })

	ctx := context.Background()
	logits := []float32{-3.0, -2.0, -1.0, -0.2, 0.2, 1.0, 2.0, 3.0}
	labels := []uint32{0, 0, 0, 0, 1, 1, 1, 1}

	for _, kind := range []CalibratorKind{CalibratorTemperature, CalibratorPlatt, CalibratorIsotonic} {
		calJSON, err := FitCalibrator(ctx, kind, logits, labels, CalibratorFitOptions{})
		if err != nil {
			t.Fatalf("FitCalibrator(%d): %v", kind, err)
		}
		probs, err := ApplyCalibrator(ctx, calJSON, logits)
		if err != nil {
			t.Fatalf("ApplyCalibrator(%d): %v", kind, err)
		}
		if len(probs) != len(logits) {
			t.Fatalf("ApplyCalibrator(%d): got %d probs, want %d", kind, len(probs), len(logits))
		}
		for i, p := range probs {
			if p < 0 || p > 1 || math.IsNaN(float64(p)) {
				t.Fatalf("ApplyCalibrator(%d): invalid prob[%d]=%v", kind, i, p)
			}
		}
		report, err := ComputeCalibrationReport(ctx, probs, labels, 4, BinningFixedWidth)
		if err != nil {
			t.Fatalf("ComputeCalibrationReport(%d): %v", kind, err)
		}
		if report.SampleCount != uint64(len(labels)) || len(report.Bins) != 4 {
			t.Fatalf("unexpected report: samples=%d bins=%d", report.SampleCount, len(report.Bins))
		}

		sol, err := SolveDualThreshold(ctx, probs, labels, DualThresholdObjective{
			MaxSelectiveRisk: 0.25,
			MinCoverage:      0.5,
		})
		if err != nil {
			t.Fatalf("SolveDualThreshold(%d): %v", kind, err)
		}
		if sol.TLow > sol.THigh {
			t.Fatalf("SolveDualThreshold(%d): tLow=%v > tHigh=%v", kind, sol.TLow, sol.THigh)
		}

		ev, err := EvalDualThreshold(ctx, probs, sol.TLow, sol.THigh, labels, 1, 1, 0)
		if err != nil {
			t.Fatalf("EvalDualThreshold(%d): %v", kind, err)
		}
		if ev.Point == nil || len(ev.Outcomes) != len(probs) {
			t.Fatalf("EvalDualThreshold(%d): unexpected result point=%v len=%d", kind, ev.Point, len(ev.Outcomes))
		}
	}
}

func TestDPOLoraEnabledAndDisabled(t *testing.T) {
	if err := Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = Close(context.Background()) })

	ctx := context.Background()
	chosen := []uint32{1, 2, 3, 4, 5}
	rejected := []uint32{1, 2, 6, 7, 8}

	for _, loraEnabled := range []bool{true, false} {
		id, err := NewModel(ctx, nanoSpec(), 7, LoadOptions{
			Device:      DeviceCPU,
			BudgetBytes: 64 << 20,
		})
		if err != nil {
			t.Fatalf("NewModel (lora=%v): %v", loraEnabled, err)
		}
		err = OpenDPO(ctx, id, DPOOptions{
			LoraEnabled: loraEnabled,
			LoraRank:    2,
			LoraAlpha:   4.0,
			LoraTargets: LoraTargetQ | LoraTargetV,
			Beta:        0.1,
			LR:          1e-3,
			Seed:        11,
		})
		if err != nil {
			_ = Free(ctx, id)
			t.Fatalf("OpenDPO (lora=%v): %v", loraEnabled, err)
		}
		res, err := DPOStep(ctx, id, chosen, rejected, 2, 0)
		if err != nil {
			_ = Free(ctx, id)
			t.Fatalf("DPOStep (lora=%v): %v", loraEnabled, err)
		}
		if res.Step != 1 || math.IsNaN(res.Loss) || math.IsInf(res.Loss, 0) {
			_ = Free(ctx, id)
			t.Fatalf("DPOStep (lora=%v): unexpected result %+v", loraEnabled, res)
		}
		if res.RefForwardPasses == 0 {
			_ = Free(ctx, id)
			t.Fatalf("DPOStep (lora=%v): expected RefForwardPasses > 0", loraEnabled)
		}
		if err := Free(ctx, id); err != nil {
			t.Fatalf("Free (lora=%v): %v", loraEnabled, err)
		}
	}
}

func TestDeviceProfileCUDAFailsClosed(t *testing.T) {
	if err := Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = Close(context.Background()) })

	ctx := context.Background()
	if err := ClearCUDAPlugin(ctx); err != nil {
		t.Fatalf("ClearCUDAPlugin: %v", err)
	}
	_, err := DeviceProfile(ctx, 0, DeviceCUDA)
	if err == nil {
		t.Fatalf("expected DeviceProfile(DeviceCUDA) to fail closed when no CUDA plugin is loaded")
	}
	if !errors.Is(err, ErrDeviceUnavailable) {
		t.Fatalf("expected ErrDeviceUnavailable, got: %v", err)
	}
	var refusal *RefusalError
	if !errors.As(err, &refusal) || refusal.Device != RefusalDeviceCUDA {
		t.Fatalf("expected RefusalError for cuda, got: %v", err)
	}
}

func TestControlPlaneConcurrentWithClose(t *testing.T) {
	if err := Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	if err := SetPoolSize(2); err != nil {
		t.Fatalf("SetPoolSize(2): %v", err)
	}
	t.Cleanup(func() {
		_ = Close(context.Background())
		_ = SetPoolSize(1)
	})

	dir := t.TempDir()
	ctx := context.Background()

	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			for j := 0; j < 10; j++ {
				switch (idx + j) % 4 {
				case 0:
					_ = SetModelRoot(ctx, dir)
				case 1:
					_ = SetPluginRoot(ctx, dir)
				case 2:
					_ = SetCUDAPlugin(ctx, "missing.so")
				case 3:
					_ = ClearCUDAPlugin(ctx)
				}
			}
		}(i)
	}
	// Interleave Close with concurrent control-plane calls; race detector
	// verifies callGate synchronization and absence of LAST_ERROR races.
	for i := 0; i < 3; i++ {
		_ = Close(ctx)
	}
	wg.Wait()

	// After Close settles, control-plane calls work cleanly again.
	if err := SetModelRoot(ctx, dir); err != nil {
		t.Fatalf("SetModelRoot after concurrent Close: %v", err)
	}
	if err := SetPluginRoot(ctx, dir); err != nil {
		t.Fatalf("SetPluginRoot after concurrent Close: %v", err)
	}
	if err := ClearCUDAPlugin(ctx); err != nil {
		t.Fatalf("ClearCUDAPlugin after concurrent Close: %v", err)
	}
}
