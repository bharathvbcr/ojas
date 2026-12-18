package ojas

import (
	"context"
	"errors"
	"math"
	"testing"
)

func TestDecisionBCETrainScoreCalibrateSaveResume(t *testing.T) {
	harness(t)
	ctx := context.Background()

	info, err := NewDecisionModelInfo(ctx, DecisionSpec{
		InputDim:     4,
		HiddenDims:   []uint32{8},
		Activation:   DecisionActivationGELU,
		UseLayerNorm: true,
	}, 42, LoadOptions{Device: DeviceCPU, BudgetBytes: 32 << 20})
	if err != nil {
		t.Fatalf("NewDecisionModelInfo: %v", err)
	}
	id := info.ID
	if id == 0 || info.Tensors < 4 {
		t.Fatalf("unexpected ModelInfo: %+v", info)
	}

	if err := OpenDecisionTrainer(ctx, id, DecisionTrainConfig{
		Optimizer:   DecisionOptimizerAdamW,
		LR:          0.05,
		WeightDecay: 0.01,
		GradClip:    1.0,
		PosWeight:   1.5,
	}); err != nil {
		t.Fatalf("OpenDecisionTrainer: %v", err)
	}

	features := []float32{
		2.0, 1.5, 1.0, 0.5,
		1.8, 1.2, 0.8, 0.4,
		1.5, 1.0, 1.2, 0.6,
		2.2, 0.9, 1.1, 0.7,
		-2.0, -1.5, -1.0, -0.5,
		-1.8, -1.2, -0.8, -0.4,
		-1.5, -1.0, -1.2, -0.6,
		-2.2, -0.9, -1.1, -0.7,
	}
	labels := []float32{1, 1, 1, 1, 0, 0, 0, 0}

	var firstLoss, lastLoss float32
	for step := uint64(1); step <= 40; step++ {
		res, err := DecisionTrainStep(ctx, id, 8, features, labels, nil)
		if err != nil {
			t.Fatalf("step %d: %v", step, err)
		}
		if res.Step != step || res.Samples != 8 {
			t.Fatalf("unexpected step result: %+v", res)
		}
		if math.IsNaN(float64(res.Loss)) || math.IsInf(float64(res.Loss), 0) {
			t.Fatalf("non-finite loss at step %d: %v", step, res.Loss)
		}
		if step == 1 {
			firstLoss = res.Loss
		}
		lastLoss = res.Loss
	}
	if lastLoss >= firstLoss*0.2 {
		t.Fatalf("expected BCE loss to drop: first=%v last=%v", firstLoss, lastLoss)
	}

	logits, err := DecisionScore(ctx, id, 8, features)
	if err != nil {
		t.Fatalf("DecisionScore: %v", err)
	}
	if len(logits) != 8 {
		t.Fatalf("len(logits) = %d, want 8", len(logits))
	}
	for i := 0; i < 4; i++ {
		if logits[i] <= 0 {
			t.Fatalf("positive sample %d logit = %v, want > 0", i, logits[i])
		}
	}
	for i := 4; i < 8; i++ {
		if logits[i] >= 0 {
			t.Fatalf("negative sample %d logit = %v, want < 0", i, logits[i])
		}
	}

	// Attach a temperature calibrator to the session.
	calRes, err := FitCalibrator(ctx, CalibrateTemperature, logits, labels, CalibrateFitOptions{
		SessionID: id,
	})
	if err != nil {
		t.Fatalf("FitCalibrator: %v", err)
	}
	if calRes.Method != CalibrateTemperature || len(calRes.Params) != 1 || calRes.Params[0] <= 0 {
		t.Fatalf("unexpected calibrator result: %+v", calRes)
	}

	calProbs, err := ScoreCalibratedSession(ctx, id, logits)
	if err != nil {
		t.Fatalf("ScoreCalibratedSession: %v", err)
	}
	if len(calProbs) != len(logits) {
		t.Fatalf("len(calProbs) = %d, want %d", len(calProbs), len(logits))
	}

	// Save checkpoint, free, resume, and confirm bit-for-bit logits + persisted calibrator.
	if err := SaveDecisionCheckpoint(ctx, id, "decision-ckpt"); err != nil {
		t.Fatalf("SaveDecisionCheckpoint: %v", err)
	}
	if err := Free(ctx, id); err != nil {
		t.Fatalf("Free: %v", err)
	}

	id2, err := ResumeDecisionModel(ctx, "decision-ckpt", LoadOptions{Device: DeviceCPU, BudgetBytes: 32 << 20})
	if err != nil {
		t.Fatalf("ResumeDecisionModel: %v", err)
	}
	defer func() { _ = Free(ctx, id2) }()

	logits2, err := DecisionScore(ctx, id2, 8, features)
	if err != nil {
		t.Fatalf("DecisionScore resumed: %v", err)
	}
	for i := range logits {
		if logits[i] != logits2[i] {
			t.Fatalf("resumed logit[%d] = %v, want %v", i, logits2[i], logits[i])
		}
	}
	calProbs2, err := ScoreCalibratedSession(ctx, id2, logits2)
	if err != nil {
		t.Fatalf("ScoreCalibratedSession resumed: %v", err)
	}
	for i := range calProbs {
		if calProbs[i] != calProbs2[i] {
			t.Fatalf("resumed calProb[%d] = %v, want %v", i, calProbs2[i], calProbs[i])
		}
	}
}

func TestCalibrateMethodsReportAndDualThresholds(t *testing.T) {
	harness(t)
	ctx := context.Background()

	logits := []float32{-3.0, -2.1, -1.2, -0.4, 0.3, 1.1, 2.0, 3.2}
	labels := []float32{0, 0, 0, 0, 1, 1, 1, 1}

	for _, method := range []CalibrationMethod{CalibrateTemperature, CalibratePlatt, CalibrateIsotonic} {
		fit, err := FitCalibrator(ctx, method, logits, labels, CalibrateFitOptions{})
		if err != nil {
			t.Fatalf("FitCalibrator(method=%d): %v", method, err)
		}
		if fit.Method != method || len(fit.Params) == 0 {
			t.Fatalf("unexpected fit result for method %d: %+v", method, fit)
		}
		probs, err := ScoreCalibrated(ctx, method, fit.Params, logits)
		if err != nil {
			t.Fatalf("ScoreCalibrated(method=%d): %v", method, err)
		}
		if len(probs) != len(logits) {
			t.Fatalf("len(probs) = %d, want %d", len(probs), len(logits))
		}
		for i := 1; i < len(probs); i++ {
			if probs[i] < probs[i-1]-1e-6 {
				t.Fatalf("method %d: non-monotonic probs %v", method, probs)
			}
		}
	}

	probs := []float32{0.05, 0.12, 0.25, 0.42, 0.58, 0.78, 0.89, 0.96}
	for _, strat := range []BinningStrategy{BinFixedWidth, BinEqualMass} {
		rep, err := ComputeCalibrationReport(ctx, probs, labels, 4, strat)
		if err != nil {
			t.Fatalf("ComputeCalibrationReport(strat=%d): %v", strat, err)
		}
		if rep.SampleCount != 8 || len(rep.Bins) != 4 {
			t.Fatalf("unexpected report: %+v", rep)
		}
		if rep.ECE < 0 || rep.ECE > 1 || rep.MCE < rep.ECE-1e-9 {
			t.Fatalf("invalid ECE/MCE: %+v", rep)
		}
	}

	minCov := float32(0.5)
	maxRisk := float32(0.25)
	sol, err := SolveDualThresholds(ctx, probs, labels, DualThresholdObjective{
		FalsePositiveCost: 2.0,
		FalseNegativeCost: 2.0,
		AbstainCost:       0.25,
		MinCoverage:       &minCov,
		MaxSelectiveRisk:  &maxRisk,
		MaxCandidates:     64,
	})
	if err != nil {
		t.Fatalf("SolveDualThresholds: %v", err)
	}
	if sol.Selected.TLow > sol.Selected.THigh {
		t.Fatalf("invalid thresholds: %+v", sol.Selected)
	}

	eval, err := EvalDualThresholds(ctx, float32(sol.Selected.TLow), float32(sol.Selected.THigh), probs, labels, 2.0, 2.0, 0.25)
	if err != nil {
		t.Fatalf("EvalDualThresholds: %v", err)
	}
	if eval.Metrics == nil || len(eval.Outcomes) != len(probs) {
		t.Fatalf("unexpected eval result: %+v", eval)
	}

	// Unlabeled evaluation returns nil Metrics and valid Outcomes.
	evalUnlabeled, err := EvalDualThresholds(ctx, 0.3, 0.7, probs, nil, 0, 0, 0)
	if err != nil {
		t.Fatalf("EvalDualThresholds unlabeled: %v", err)
	}
	if evalUnlabeled.Metrics != nil || len(evalUnlabeled.Outcomes) != len(probs) {
		t.Fatalf("unexpected unlabeled eval: %+v", evalUnlabeled)
	}
	if evalUnlabeled.Outcomes[0] != OutcomeNegative || evalUnlabeled.Outcomes[3] != OutcomeAbstain || evalUnlabeled.Outcomes[7] != OutcomePositive {
		t.Fatalf("unexpected outcomes: %v", evalUnlabeled.Outcomes)
	}
}

func TestDecisionLargeCallBufferAndCUDAFailClosed(t *testing.T) {
	harness(t)
	ctx := context.Background()

	// Large payload (> inlineLimit = 4096 bytes) exercises Gusset CallBuffer path.
	const samples = 256
	const inputDim = 16
	id, err := NewDecisionModel(ctx, DecisionSpec{
		InputDim: inputDim,
	}, 9, LoadOptions{Device: DeviceCPU, BudgetBytes: 32 << 20})
	if err != nil {
		t.Fatalf("NewDecisionModel: %v", err)
	}
	defer func() { _ = Free(ctx, id) }()

	features := make([]float32, samples*inputDim)
	for i := range features {
		features[i] = float32(i%7-3) * 0.1
	}
	logits, err := DecisionScore(ctx, id, samples, features)
	if err != nil {
		t.Fatalf("DecisionScore large buffer: %v", err)
	}
	if len(logits) != samples {
		t.Fatalf("len(logits) = %d, want %d", len(logits), samples)
	}

	// Fail-closed DeviceCUDA without plugin.
	_ = ClearCUDAPlugin(ctx)
	_, err = NewDecisionModel(ctx, DecisionSpec{InputDim: 4}, 1, LoadOptions{Device: DeviceCUDA, BudgetBytes: 32 << 20})
	var refusal *RefusalError
	if !errors.Is(err, ErrDeviceUnavailable) || !errors.As(err, &refusal) || refusal.Device != RefusalDeviceCUDA {
		t.Fatalf("expected CUDA RefusalError(ErrDeviceUnavailable), got %T: %v", err, err)
	}
}
