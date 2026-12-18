package ojas

import (
	"context"
	"errors"
	"math"
	"testing"
	"time"
)

func makeSyntheticDecisionData(n, inDim int) (features, labels, weights []float32) {
	features = make([]float32, 0, n*inDim)
	labels = make([]float32, 0, n)
	weights = make([]float32, 0, n)
	for i := 0; i < n; i++ {
		pos := i%2 == 0
		sign := float32(-1.0)
		if pos {
			sign = 1.0
		}
		for d := 0; d < inDim; d++ {
			jitter := float32((i*31+d*17)%13)*0.05 - 0.3
			features = append(features, sign*(1.2+0.1*float32(d))+jitter)
		}
		if pos {
			labels = append(labels, 1.0)
			weights = append(weights, 1.2)
		} else {
			labels = append(labels, 0.0)
			weights = append(weights, 1.0)
		}
	}
	return features, labels, weights
}

func TestDecisionEndToEndTrainScoreCalibrateThresholdAndResume(t *testing.T) {
	harness(t)
	ctx := context.Background()
	if err := SetModelRoot(ctx, t.TempDir()); err != nil {
		t.Fatal(err)
	}

	spec := DecisionModelSpec{
		InputDim:     4,
		HiddenDims:   []uint32{8},
		Activation:   DecisionActivationReLU,
		UseLayerNorm: true,
	}
	opts := LoadOptions{
		Device:      DeviceCPU,
		Numerics:    NumericsExact,
		BudgetBytes: 64 << 20,
	}
	info, err := NewDecisionModelInfo(ctx, spec, 42, opts)
	if err != nil {
		t.Fatalf("NewDecisionModelInfo: %v", err)
	}
	defer func() { _ = Free(ctx, info.ID) }()
	if info.ID == 0 || info.Tensors == 0 || info.BudgetBytes == 0 {
		t.Fatalf("unexpected ModelInfo: %+v", info)
	}

	cfg := DecisionTrainConfig{
		Optimizer:   DecisionOptimizerAdamW,
		LR:          0.05,
		WeightDecay: 0.001,
		Beta1:       0.9,
		Beta2:       0.999,
		Eps:         1e-8,
		GradClip:    1.0,
		PosWeight:   1.0,
	}
	if err := OpenDecisionTrainer(ctx, info.ID, cfg); err != nil {
		t.Fatalf("OpenDecisionTrainer: %v", err)
	}

	x, y, w := makeSyntheticDecisionData(32, 4)
	batch := DecisionBatch{
		Samples:       32,
		Features:      x,
		Labels:        y,
		SampleWeights: w,
	}
	var firstLoss, lastLoss float32
	for i := 0; i < 15; i++ {
		res, err := DecisionTrainStep(ctx, info.ID, batch)
		if err != nil {
			t.Fatalf("DecisionTrainStep %d: %v", i, err)
		}
		if math.IsNaN(float64(res.Loss)) || math.IsInf(float64(res.Loss), 0) {
			t.Fatalf("non-finite loss at step %d: %v", i, res.Loss)
		}
		if res.Step != uint64(i+1) || res.Samples != 32 {
			t.Fatalf("unexpected step result %+v", res)
		}
		if i == 0 {
			firstLoss = res.Loss
		}
		lastLoss = res.Loss
	}
	if !(lastLoss < firstLoss) {
		t.Fatalf("expected loss to decrease: first=%v last=%v", firstLoss, lastLoss)
	}

	logits, err := DecisionScore(ctx, info.ID, 32, x)
	if err != nil {
		t.Fatalf("DecisionScore: %v", err)
	}
	if len(logits) != 32 {
		t.Fatalf("got %d logits, want 32", len(logits))
	}

	var lastProbs []float32
	for _, method := range []uint32{CalibrationTemperature, CalibrationPlatt, CalibrationIsotonic} {
		cal, err := FitCalibrator(ctx, info.ID, logits, y, w, CalibrationConfig{
			Method:  method,
			MaxIter: 200,
			LR:      0.05,
			Tol:     1e-6,
			L2Reg:   1e-4,
		})
		if err != nil {
			t.Fatalf("FitCalibrator(method=%d): %v", method, err)
		}
		if cal.Method != method || len(cal.Params) == 0 {
			t.Fatalf("unexpected calibrator: %+v", cal)
		}
		if cal.NLLAfter > cal.NLLBefore+1e-4 {
			t.Fatalf("method %d: NLLAfter %v > NLLBefore %v", method, cal.NLLAfter, cal.NLLBefore)
		}
		probs, err := ScoreCalibrated(ctx, info.ID, nil, logits)
		if err != nil {
			t.Fatalf("ScoreCalibrated(session): %v", err)
		}
		stateless, err := ScoreCalibrated(ctx, 0, &cal, logits)
		if err != nil {
			t.Fatalf("ScoreCalibrated(stateless): %v", err)
		}
		if len(probs) != 32 || len(stateless) != 32 {
			t.Fatalf("unexpected probs len: %d vs %d", len(probs), len(stateless))
		}
		for i := range probs {
			if probs[i] < 0 || probs[i] > 1 {
				t.Fatalf("prob[%d]=%v out of [0,1]", i, probs[i])
			}
			if math.Float32bits(probs[i]) != math.Float32bits(stateless[i]) {
				t.Fatalf("session vs stateless mismatch at %d: %v vs %v", i, probs[i], stateless[i])
			}
		}
		lastProbs = probs
	}

	thr, err := SolveDualThresholds(ctx, lastProbs, y, w, DualThresholdConfig{
		FPCost:      2.0,
		FNCost:      3.0,
		AbstainCost: 0.25,
		MinCoverage: 0.6,
		MaxAbstain:  0.4,
		GridSteps:   50,
	})
	if err != nil {
		t.Fatalf("SolveDualThresholds: %v", err)
	}
	if thr.LowThreshold > thr.HighThreshold {
		t.Fatalf("low=%v > high=%v", thr.LowThreshold, thr.HighThreshold)
	}
	if thr.Coverage < 0.6-1e-6 || thr.AbstainRate > 0.4+1e-6 {
		t.Fatalf("threshold constraints violated: %+v", thr)
	}

	if err := SaveDecisionCheckpoint(ctx, info.ID, "ckpt1"); err != nil {
		t.Fatalf("SaveDecisionCheckpoint: %v", err)
	}
	if err := Free(ctx, info.ID); err != nil {
		t.Fatalf("Free: %v", err)
	}

	resumedID, err := ResumeDecisionModel(ctx, "ckpt1", opts)
	if err != nil {
		t.Fatalf("ResumeDecisionModel: %v", err)
	}
	defer func() { _ = Free(ctx, resumedID) }()

	logits2, err := DecisionScore(ctx, resumedID, 32, x)
	if err != nil {
		t.Fatalf("DecisionScore(resumed): %v", err)
	}
	for i := range logits {
		if math.Float32bits(logits[i]) != math.Float32bits(logits2[i]) {
			t.Fatalf("resumed logit mismatch at %d: %v vs %v", i, logits[i], logits2[i])
		}
	}
	probs2, err := ScoreCalibrated(ctx, resumedID, nil, logits2)
	if err != nil {
		t.Fatalf("ScoreCalibrated(resumed): %v", err)
	}
	for i := range lastProbs {
		if math.Float32bits(lastProbs[i]) != math.Float32bits(probs2[i]) {
			t.Fatalf("resumed calibrated prob mismatch at %d: %v vs %v", i, lastProbs[i], probs2[i])
		}
	}
}

func TestDecisionLargeBatchCallBufferAndNumericsFailClosed(t *testing.T) {
	harness(t)
	ctx := context.Background()

	// GPU + NumericsExact must fail closed with RefusalReasonUnsupportedNumerics.
	_, err := NewDecisionModel(ctx, DecisionModelSpec{InputDim: 4}, 1, LoadOptions{
		Device:      DeviceWgpu,
		Numerics:    NumericsExact,
		BudgetBytes: 32 << 20,
	})
	var ref *RefusalError
	if !errors.As(err, &ref) || ref.Reason != RefusalReasonUnsupportedNumerics {
		t.Fatalf("expected RefusalError(unsupported_numerics) for wgpu+exact, got %v", err)
	}

	// DeviceCUDA without plugin/provider must fail closed with ErrDeviceUnavailable.
	_, err = NewDecisionModel(ctx, DecisionModelSpec{InputDim: 4}, 1, LoadOptions{
		Device:      DeviceCUDA,
		Numerics:    NumericsFast,
		BudgetBytes: 32 << 20,
	})
	if !errors.Is(err, ErrDeviceUnavailable) {
		t.Fatalf("expected ErrDeviceUnavailable for CUDA without plugin, got %v", err)
	}
	if !errors.As(err, &ref) || ref.Device != RefusalDeviceCUDA {
		t.Fatalf("expected RefusalDeviceCUDA, got %v", err)
	}

	// Large batch > 4096 bytes round-trips cleanly through CallBuffer on both request & reply.
	id, err := NewDecisionModel(ctx, DecisionModelSpec{
		InputDim:   8,
		HiddenDims: []uint32{16},
	}, 123, LoadOptions{
		Device:      DeviceCPU,
		Numerics:    NumericsExact,
		BudgetBytes: 64 << 20,
	})
	if err != nil {
		t.Fatalf("NewDecisionModel: %v", err)
	}
	defer func() { _ = Free(ctx, id) }()

	if err := OpenDecisionTrainer(ctx, id, DecisionTrainConfig{
		Optimizer: DecisionOptimizerSGD,
		LR:        0.01,
		Momentum:  0.9,
	}); err != nil {
		t.Fatalf("OpenDecisionTrainer: %v", err)
	}

	// 1200 samples * 8 features * 4 bytes = 38,400 bytes (> 4096 CallBuffer threshold);
	// 1200 logits * 4 bytes = 4,800 bytes (> 4096 reply threshold).
	x, y, w := makeSyntheticDecisionData(1200, 8)
	res, err := DecisionTrainStep(ctx, id, DecisionBatch{
		Samples:       1200,
		Features:      x,
		Labels:        y,
		SampleWeights: w,
	})
	if err != nil {
		t.Fatalf("DecisionTrainStep(large): %v", err)
	}
	if res.Step != 1 || res.Samples != 1200 || math.IsNaN(float64(res.Loss)) {
		t.Fatalf("unexpected large step result: %+v", res)
	}

	logits, err := DecisionScore(ctx, id, 1200, x)
	if err != nil {
		t.Fatalf("DecisionScore(large): %v", err)
	}
	if len(logits) != 1200 {
		t.Fatalf("got %d logits, want 1200", len(logits))
	}
}

func TestDecisionCancellationLeavesSessionUsable(t *testing.T) {
	harness(t)
	ctx := context.Background()
	id, err := NewDecisionModel(ctx, DecisionModelSpec{
		InputDim:   4,
		HiddenDims: []uint32{8},
	}, 99, LoadOptions{
		Device:      DeviceCPU,
		Numerics:    NumericsExact,
		BudgetBytes: 32 << 20,
	})
	if err != nil {
		t.Fatalf("NewDecisionModel: %v", err)
	}
	defer func() { _ = Free(ctx, id) }()

	if err := OpenDecisionTrainer(ctx, id, DecisionTrainConfig{
		Optimizer: DecisionOptimizerAdam,
		LR:        0.05,
	}); err != nil {
		t.Fatalf("OpenDecisionTrainer: %v", err)
	}

	x, y, w := makeSyntheticDecisionData(16, 4)
	before, err := DecisionScore(ctx, id, 16, x)
	if err != nil {
		t.Fatalf("DecisionScore(before): %v", err)
	}

	canceled, cancel := context.WithCancel(ctx)
	cancel()
	_, err = DecisionTrainStep(canceled, id, DecisionBatch{
		Samples:       16,
		Features:      x,
		Labels:        y,
		SampleWeights: w,
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled on pre-canceled step, got %v", err)
	}

	_, err = FitCalibrator(canceled, id, before, y, w, CalibrationConfig{
		Method: CalibrationPlatt,
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled on pre-canceled FitCalibrator, got %v", err)
	}

	// Session must remain unpoisoned and weights unchanged.
	after, err := DecisionScore(ctx, id, 16, x)
	if err != nil {
		t.Fatalf("DecisionScore(after): %v", err)
	}
	for i := range before {
		if math.Float32bits(before[i]) != math.Float32bits(after[i]) {
			t.Fatalf("canceled step mutated logits at %d", i)
		}
	}

	// Follow-up uncancelled step with a generous deadline succeeds as step 1.
	stepCtx, stepCancel := context.WithTimeout(ctx, 10*time.Second)
	defer stepCancel()
	res, err := DecisionTrainStep(stepCtx, id, DecisionBatch{
		Samples:       16,
		Features:      x,
		Labels:        y,
		SampleWeights: w,
	})
	if err != nil {
		t.Fatalf("DecisionTrainStep(after cancel): %v", err)
	}
	if res.Step != 1 {
		t.Fatalf("expected step 1 after canceled step, got %d", res.Step)
	}
}
