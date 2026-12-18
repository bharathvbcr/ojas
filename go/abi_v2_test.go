package ojas

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestABIV2Version(t *testing.T) {
	if ojasABIVersion != 2 {
		t.Fatalf("ojasABIVersion = %d, want 2", ojasABIVersion)
	}
}

func TestABIV2ControlPlaneContextCancellation(t *testing.T) {
	canceled, cancel := context.WithCancel(context.Background())
	cancel()

	if err := SetModelRoot(canceled, t.TempDir()); !errors.Is(err, context.Canceled) {
		t.Fatalf("SetModelRoot(canceled): got %v, want context.Canceled", err)
	}
	if err := SetPluginRoot(canceled, t.TempDir()); !errors.Is(err, context.Canceled) {
		t.Fatalf("SetPluginRoot(canceled): got %v, want context.Canceled", err)
	}
	if err := SetCUDAPlugin(canceled, "libojas_cuda.so"); !errors.Is(err, context.Canceled) {
		t.Fatalf("SetCUDAPlugin(canceled): got %v, want context.Canceled", err)
	}
	if err := ClearCUDAPlugin(canceled); !errors.Is(err, context.Canceled) {
		t.Fatalf("ClearCUDAPlugin(canceled): got %v, want context.Canceled", err)
	}

	expired, stop := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer stop()
	if err := ClearCUDAPlugin(expired); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("ClearCUDAPlugin(expired): got %v, want context.DeadlineExceeded", err)
	}
}

func TestABIV2DeviceProfileCUDAFailsClosed(t *testing.T) {
	ctx := context.Background()
	if err := ClearCUDAPlugin(ctx); err != nil {
		t.Fatalf("ClearCUDAPlugin: %v", err)
	}
	_, err := DeviceProfile(ctx, 1<<30, DeviceCUDA)
	if !errors.Is(err, ErrDeviceUnavailable) {
		t.Fatalf("DeviceProfile(DeviceCUDA) without provider/plugin: got %v, want ErrDeviceUnavailable", err)
	}
	var refusal *RefusalError
	if !errors.As(err, &refusal) {
		t.Fatalf("DeviceProfile(DeviceCUDA): expected *RefusalError, got %T", err)
	}
	if refusal.Device != RefusalDeviceCUDA {
		t.Fatalf("refusal.Device = %q, want %q", refusal.Device, RefusalDeviceCUDA)
	}
}

func TestABIV2ScoreAndDecoderBranchedMask(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	if err := SetModelRoot(ctx, dir); err != nil {
		t.Fatalf("SetModelRoot: %v", err)
	}
	spec := ModelSpec{
		Vocab: 32, NEmbd: 16, NLayer: 2, NHead: 2, NKVHead: 2,
		HeadDim: 8, Hidden: 32, MaxSeq: 32, RopeBase: 10000, RMSEps: 1e-5,
	}
	m, err := NewModel(ctx, spec, 42, LoadOptions{
		Device:      DeviceCPU,
		Numerics:    NumericsExact,
		BudgetBytes: 64 << 20,
	})
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	defer func() { _ = Free(ctx, m) }()

	full := []uint32{1, 2, 3, 4, 5}
	cands := []uint32{0, 7, 15, 31}
	s1, err := Score(ctx, m, ScoreLogits, ScoreOptions{Prompt: full, CandidateTokens: cands})
	if err != nil {
		t.Fatalf("Score(logits): %v", err)
	}
	s2, err := Score(ctx, m, ScoreLogits, ScoreOptions{Prompt: full, CandidateTokens: cands})
	if err != nil {
		t.Fatalf("Score(logits repeat): %v", err)
	}
	if s1.Rows != 5 || s1.Cols != 4 || len(s1.Values) != 20 {
		t.Fatalf("unexpected score shape: %+v", s1)
	}
	for i := range s1.Values {
		if math.Float32bits(s1.Values[i]) != math.Float32bits(s2.Values[i]) {
			t.Fatalf("NumericsExact mismatch at %d: %v vs %v", i, s1.Values[i], s2.Values[i])
		}
	}

	// ScoreLogProbs + ScorePooled
	lp, err := Score(ctx, m, ScoreLogProbs, ScoreOptions{
		Prompt:  full,
		Targets: []uint32{2, 3, 4, 5, 6},
	})
	if err != nil {
		t.Fatalf("Score(log_probs): %v", err)
	}
	poolMean := PoolMean
	pooled, err := Score(ctx, m, ScorePooled, ScoreOptions{
		Prompt:   full,
		Targets:  []uint32{2, 3, 4, 5, 6},
		PoolMode: &poolMean,
	})
	if err != nil {
		t.Fatalf("Score(pooled): %v", err)
	}
	var sum float32
	for _, v := range lp.Values {
		sum += v
	}
	if math.Abs(float64(pooled.Values[0]-sum/5)) > 1e-5 {
		t.Fatalf("pooled mean = %v, want %v", pooled.Values[0], sum/5)
	}

	// Branched 4D mask on OP_SCORE vs OP_DECODER_STEP with KV prefix reuse.
	const neg float32 = -1e9
	fullMask := []float32{
		0, neg, neg, neg, neg,
		0, 0, neg, neg, neg,
		0, 0, 0, neg, neg,
		0, 0, 0, 0, neg,
		0, 0, 0, neg, 0,
	}
	maskedScore, err := Score(ctx, m, ScoreLogits, ScoreOptions{
		Prompt:          full,
		CandidateTokens: cands,
		AttnMask:        fullMask,
		MaskShape:       []uint32{1, 1, 5, 5},
	})
	if err != nil {
		t.Fatalf("Score(branched mask): %v", err)
	}

	dec, err := OpenDecoder(ctx, m, DecoderOptions{Capacity: 16})
	if err != nil {
		t.Fatalf("OpenDecoder: %v", err)
	}
	defer func() { _ = dec.Close(ctx) }()

	if err := dec.Prefill(ctx, []uint32{1, 2, 3}); err != nil {
		t.Fatalf("Prefill: %v", err)
	}
	keepFalse := false
	branchMask := []float32{
		0, 0, 0, 0, neg,
		0, 0, 0, neg, 0,
	}
	decRes, err := DecoderScore(ctx, m, ScoreLogits, ScoreOptions{
		Prompt:          []uint32{4, 5},
		CandidateTokens: cands,
		AttnMask:        branchMask,
		MaskShape:       []uint32{1, 1, 2, 5},
		KeepKV:          &keepFalse,
	})
	if err != nil {
		t.Fatalf("DecoderScore: %v", err)
	}
	if decRes.KVLen != 3 {
		t.Fatalf("DecoderScore(KeepKV=false) KVLen = %d, want 3", decRes.KVLen)
	}
	for i := range decRes.Values {
		want := maskedScore.Values[3*4+i]
		if math.Abs(float64(decRes.Values[i]-want)) > 1e-5 {
			t.Fatalf("DecoderScore[%d] = %v, want %v", i, decRes.Values[i], want)
		}
	}
}

func TestABIV2LoRABCEAndSingleModelDPO(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	if err := SetModelRoot(ctx, dir); err != nil {
		t.Fatalf("SetModelRoot: %v", err)
	}
	spec := ModelSpec{
		Vocab: 32, NEmbd: 16, NLayer: 2, NHead: 2, NKVHead: 2,
		HeadDim: 8, Hidden: 32, MaxSeq: 32, RopeBase: 10000, RMSEps: 1e-5,
	}

	// 1. Single-model LoRA-toggled DPO + Save + Detach.
	m, err := NewModel(ctx, spec, 101, LoadOptions{
		Device:      DeviceCPU,
		Numerics:    NumericsExact,
		BudgetBytes: 64 << 20,
	})
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	defer func() { _ = Free(ctx, m) }()

	prompt := []uint32{1, 2, 3, 4}
	cands := []uint32{5, 6}
	baseScore, err := Score(ctx, m, ScoreLogits, ScoreOptions{Prompt: prompt, CandidateTokens: cands})
	if err != nil {
		t.Fatalf("Score(base): %v", err)
	}

	nTensors, err := LoRAAttach(ctx, m, LoRAConfig{
		Rank:    4,
		Alpha:   8.0,
		Targets: LoRATargetAttn,
		Seed:    7,
	})
	if err != nil {
		t.Fatalf("LoRAAttach: %v", err)
	}
	if nTensors != 16 {
		t.Fatalf("LoRAAttach tensors = %d, want 16", nTensors)
	}

	refToggle := true
	dpoCfg := TrainConfig{
		Batch: 1, Seq: 4, Accum: 1, Seed: 1,
		Schedule:         Schedule{Kind: ScheduleCosine, Warmup: 0, Total: 10},
		MatrixLR:         1e-2,
		AdamLR:           5e-2,
		GradClip:         1.0,
		OnNonFinite:      OnNonFiniteAbort,
		Objective:        ObjectiveDPO,
		DPOBeta:          0.2,
		DPOLoRARefToggle: &refToggle,
	}
	if err := OpenTrainer(ctx, m, dpoCfg); err != nil {
		t.Fatalf("OpenTrainer(DPO): %v", err)
	}

	var firstLoss, lastLoss float32
	for i := 0; i < 3; i++ {
		res, err := TrainStepDPO(ctx, m, DPOStepOptions{
			ChosenIDs:   []uint32{1, 2, 5, 7},
			RejectedIDs: []uint32{1, 2, 6, 8},
			PromptLen:   2,
		})
		if err != nil {
			t.Fatalf("TrainStepDPO[%d]: %v", i, err)
		}
		if i == 0 {
			firstLoss = res.Loss
		}
		lastLoss = res.Loss
	}
	if !(lastLoss < firstLoss) {
		t.Fatalf("DPO loss did not decrease: first=%v last=%v", firstLoss, lastLoss)
	}

	// Toggling LoRA off restores bit-exact base logits.
	enabled, err := LoRAToggle(ctx, m, false)
	if err != nil || enabled {
		t.Fatalf("LoRAToggle(false): enabled=%v err=%v", enabled, err)
	}
	refScore, err := Score(ctx, m, ScoreLogits, ScoreOptions{Prompt: prompt, CandidateTokens: cands})
	if err != nil {
		t.Fatalf("Score(ref): %v", err)
	}
	for i := range baseScore.Values {
		if math.Float32bits(baseScore.Values[i]) != math.Float32bits(refScore.Values[i]) {
			t.Fatalf("base weights modified at %d: %v vs %v", i, baseScore.Values[i], refScore.Values[i])
		}
	}

	if err := LoRASave(ctx, m, "dpo_lora.safetensors"); err != nil {
		t.Fatalf("LoRASave: %v", err)
	}
	if st, err := os.Stat(filepath.Join(dir, "dpo_lora.safetensors")); err != nil || st.Size() == 0 {
		t.Fatalf("saved LoRA file missing or empty: err=%v", err)
	}
	if err := LoRADetach(ctx, m); err != nil {
		t.Fatalf("LoRADetach: %v", err)
	}

	// 2. Weighted/masked BCE training.
	mBCE, err := NewModel(ctx, spec, 202, LoadOptions{
		Device:      DeviceCPU,
		Numerics:    NumericsExact,
		BudgetBytes: 64 << 20,
	})
	if err != nil {
		t.Fatalf("NewModel(BCE): %v", err)
	}
	defer func() { _ = Free(ctx, mBCE) }()

	bceCfg := TrainConfig{
		Batch: 1, Seq: 4, Accum: 1, Seed: 1,
		Schedule:     Schedule{Kind: ScheduleCosine, Warmup: 0, Total: 10},
		MatrixLR:     1e-2,
		AdamLR:       5e-2,
		GradClip:     1.0,
		OnNonFinite:  OnNonFiniteAbort,
		Objective:    ObjectiveBCELogits,
		BCEPosWeight: 2.0,
	}
	if err := OpenTrainer(ctx, mBCE, bceCfg); err != nil {
		t.Fatalf("OpenTrainer(BCE): %v", err)
	}
	r1, err := TrainStepBCE(ctx, mBCE, BCEStepOptions{
		Prompt:          []uint32{1, 2, 3, 4},
		CandidateTokens: []uint32{5, 6, 7},
		Targets:         []float32{1, 0, 1},
		Weights:         []float32{2, 1, 1},
		Mask:            []float32{1, 1, 0},
	})
	if err != nil {
		t.Fatalf("TrainStepBCE[0]: %v", err)
	}
	r2, err := TrainStepBCE(ctx, mBCE, BCEStepOptions{
		Prompt:          []uint32{1, 2, 3, 4},
		CandidateTokens: []uint32{5, 6, 7},
		Targets:         []float32{1, 0, 1},
		Weights:         []float32{2, 1, 1},
		Mask:            []float32{1, 1, 0},
	})
	if err != nil {
		t.Fatalf("TrainStepBCE[1]: %v", err)
	}
	if !(r2.Loss < r1.Loss) {
		t.Fatalf("BCE loss did not decrease: %v -> %v", r1.Loss, r2.Loss)
	}
}
