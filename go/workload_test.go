package ojas

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestControlPlaneCancellationAndDeviceCUDAProfile(t *testing.T) {
	dir := harness(t)

	// Cancelled context is honored by every OP_CONTROL wrapper.
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	if err := SetModelRoot(canceled, dir); !errors.Is(err, context.Canceled) {
		t.Fatalf("SetModelRoot with canceled ctx: got %v, want context.Canceled", err)
	}
	if err := SetPluginRoot(canceled, dir); !errors.Is(err, context.Canceled) {
		t.Fatalf("SetPluginRoot with canceled ctx: got %v, want context.Canceled", err)
	}
	if err := SetCUDAPlugin(canceled, "libojas_cuda.so"); !errors.Is(err, context.Canceled) {
		t.Fatalf("SetCUDAPlugin with canceled ctx: got %v, want context.Canceled", err)
	}
	if err := ClearCUDAPlugin(canceled); !errors.Is(err, context.Canceled) {
		t.Fatalf("ClearCUDAPlugin with canceled ctx: got %v, want context.Canceled", err)
	}
	if _, err := DeviceProfile(canceled, 1<<30, DeviceCUDA); !errors.Is(err, context.Canceled) {
		t.Fatalf("DeviceProfile(DeviceCUDA) with canceled ctx: got %v, want context.Canceled", err)
	}

	// Expired deadline is honored by OP_CONTROL.
	expired, expCancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer expCancel()
	if err := SetModelRoot(expired, dir); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("SetModelRoot with expired ctx: got %v, want context.DeadlineExceeded", err)
	}

	// DeviceProfile(DeviceCUDA) without a CUDA provider or plugin fails closed
	// with a structured *RefusalError matching ErrDeviceUnavailable.
	ctx := context.Background()
	if err := ClearCUDAPlugin(ctx); err != nil {
		t.Fatalf("ClearCUDAPlugin: %v", err)
	}
	_, err := DeviceProfile(ctx, 1<<30, DeviceCUDA)
	if err == nil {
		t.Fatal("DeviceProfile(DeviceCUDA) succeeded without CUDA provider or plugin")
	}
	var refusal *RefusalError
	if !errors.Is(err, ErrDeviceUnavailable) || !errors.As(err, &refusal) || refusal.Device != RefusalDeviceCUDA {
		t.Fatalf("expected structured CUDA refusal, got %T: %v", err, err)
	}

	// decodeProfile accepts DeviceCUDA as ProbeDevice.
	cudaRec := profileRecord(1, allProfileFields, func(i int) (byte, uint64) {
		if i == 20 {
			return 1, uint64(DeviceCUDA)
		}
		if i == 25 || i == 26 {
			return 1, 0
		}
		return allKnown(i)
	})
	p, err := decodeProfile(cudaRec)
	if err != nil {
		t.Fatalf("decodeProfile(DeviceCUDA): %v", err)
	}
	if p.ProbeDevice != (Reading{uint64(DeviceCUDA), true}) {
		t.Fatalf("ProbeDevice = %+v, want DeviceCUDA", p.ProbeDevice)
	}

	// Unknown OP_CONTROL sub-op is rejected cleanly.
	bad := new(record).bytes(binary.LittleEndian.AppendUint32(nil, 999))
	if _, err := callEngine(ctx, opControl, bad); err == nil || !strings.Contains(err.Error(), "unknown sub-op") {
		t.Fatalf("unknown OP_CONTROL sub-op: got %v", err)
	}
}

func TestScorerLogitsLogProbsMask4DPrefixSharingAndExactDeterminism(t *testing.T) {
	harness(t)
	ctx := context.Background()

	id, err := LoadModel(ctx, "model.safetensors", LoadOptions{
		Device:   DeviceCPU,
		Numerics: NumericsExact,
	})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer func() { _ = Free(ctx, id) }()

	scorer, err := OpenScorer(ctx, id, ScorerOptions{
		MaxBatch:      2,
		MaxSeq:        12,
		OutputMode:    ScoreOutputBoth,
		Use4DMask:     true,
		PrefixSharing: true,
		LoRA: &LoRAOptions{
			Rank:  2,
			Alpha: 4,
			Seed:  17,
		},
	})
	if err != nil {
		t.Fatalf("OpenScorer: %v", err)
	}

	// Prefix sharing [1, 2] + 2 continuations of length 3 => total key len 5.
	mask := &Mask4D{
		Shape:  [4]uint32{1, 1, 3, 5},
		Values: make([]float32, 3*5),
	}
	req := ScoreRequest{
		PrefixTokens: []uint32{1, 2},
		Tokens: [][]uint32{
			{3, 4, 5},
			{6, 7, 8},
		},
		Mask: mask,
	}
	res1, err := scorer.Score(ctx, req)
	if err != nil {
		t.Fatalf("Score 1: %v", err)
	}
	res2, err := scorer.Score(ctx, req)
	if err != nil {
		t.Fatalf("Score 2: %v", err)
	}
	if !reflect.DeepEqual(res1, res2) {
		t.Fatal("NumericsExact scoring was not bitwise deterministic")
	}
	wantElems := int(2 * 3 * testVocab)
	if len(res1.Logits) != wantElems || len(res1.LogProbs) != wantElems {
		t.Fatalf("got logits=%d logprobs=%d, want %d", len(res1.Logits), len(res1.LogProbs), wantElems)
	}

	// Verify exp(log_probs) sums to ~1 for every [b, t] position.
	for pos := 0; pos < 2*3; pos++ {
		var sum float64
		for v := 0; v < testVocab; v++ {
			sum += math.Exp(float64(res1.LogProbs[pos*testVocab+v]))
		}
		if math.Abs(sum-1.0) > 1e-4 {
			t.Fatalf("pos %d: sum(exp(log_probs)) = %v, want 1.0", pos, sum)
		}
	}

	// Verify KV prefix sharing matches full unsplit causal scoring on the same
	// [prefix..., continuation...] sequence.
	fullScorer, err := OpenScorer(ctx, id, ScorerOptions{
		MaxBatch:   2,
		MaxSeq:     12,
		OutputMode: ScoreOutputLogProbs,
	})
	if err != nil {
		t.Fatalf("OpenScorer(full): %v", err)
	}
	defer func() { _ = fullScorer.Close(ctx) }()

	splitScorer, err := OpenScorer(ctx, id, ScorerOptions{
		MaxBatch:      2,
		MaxSeq:        12,
		OutputMode:    ScoreOutputLogProbs,
		PrefixSharing: true,
	})
	if err != nil {
		t.Fatalf("OpenScorer(split): %v", err)
	}
	defer func() { _ = splitScorer.Close(ctx) }()

	fullRes, err := fullScorer.Score(ctx, ScoreRequest{
		Tokens: [][]uint32{
			{1, 2, 3, 4, 5},
			{1, 2, 6, 7, 8},
		},
	})
	if err != nil {
		t.Fatalf("Score(full): %v", err)
	}
	splitRes, err := splitScorer.Score(ctx, ScoreRequest{
		PrefixTokens: []uint32{1, 2},
		Tokens: [][]uint32{
			{3, 4, 5},
			{6, 7, 8},
		},
	})
	if err != nil {
		t.Fatalf("Score(split): %v", err)
	}
	for b := 0; b < 2; b++ {
		for tIdx := 0; tIdx < 3; tIdx++ {
			for v := 0; v < testVocab; v++ {
				got := splitRes.LogProbs[(b*3+tIdx)*testVocab+v]
				want := fullRes.LogProbs[(b*5+(tIdx+2))*testVocab+v]
				if math.Abs(float64(got-want)) > 1e-4 {
					t.Fatalf("prefix sharing mismatch at b=%d t=%d v=%d: got=%v want=%v", b, tIdx, v, got, want)
				}
			}
		}
	}

	// Toggle LoRA off and back on.
	if err := scorer.SetLoRAEnabled(ctx, false); err != nil {
		t.Fatalf("SetLoRAEnabled(false): %v", err)
	}
	if err := scorer.SetLoRAEnabled(ctx, true); err != nil {
		t.Fatalf("SetLoRAEnabled(true): %v", err)
	}

	// Closing the workload rejects subsequent calls.
	if err := scorer.Close(ctx); err != nil {
		t.Fatalf("scorer.Close: %v", err)
	}
	if _, err := scorer.Score(ctx, req); err == nil {
		t.Fatal("Score succeeded after Close")
	}
}

func TestBCETrainerWeightedLossDecreaseAndCheckpointSave(t *testing.T) {
	dir := harness(t)
	ctx := context.Background()

	id, err := LoadModel(ctx, "model.safetensors", LoadOptions{
		Device:   DeviceCPU,
		Numerics: NumericsExact,
	})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer func() { _ = Free(ctx, id) }()

	trainer, err := OpenBCETrainer(ctx, id, BCEOptions{
		MaxBatch: 2,
		MaxSeq:   8,
		Pooling:  BCEPoolLastToken,
		LR:       1e-2,
		GradClip: 1.0,
		LoRA: &LoRAOptions{
			Rank:  2,
			Alpha: 4,
			Seed:  9,
		},
	})
	if err != nil {
		t.Fatalf("OpenBCETrainer: %v", err)
	}
	defer func() { _ = trainer.Close(ctx) }()

	req := BCEStepRequest{
		Tokens: [][]uint32{
			{1, 2, 3, 4},
			{5, 6, 7, 8},
		},
		Targets: []float32{1.0, 0.0},
		Weights: []float32{2.0, 1.0},
	}
	r1, err := trainer.Step(ctx, req)
	if err != nil {
		t.Fatalf("BCE step 1: %v", err)
	}
	req.SaveDir = "bce_ckpt"
	r2, err := trainer.Step(ctx, req)
	if err != nil {
		t.Fatalf("BCE step 2: %v", err)
	}
	if r1.Step != 1 || r2.Step != 2 {
		t.Fatalf("unexpected steps: %d, %d", r1.Step, r2.Step)
	}
	if !r1.LoRAEnabled || !r2.LoRAEnabled {
		t.Fatalf("expected LoRAEnabled=true, got %v, %v", r1.LoRAEnabled, r2.LoRAEnabled)
	}
	if !(r2.Loss < r1.Loss) {
		t.Fatalf("expected BCE loss to decrease: %v -> %v", r1.Loss, r2.Loss)
	}
	if len(r2.Logits) != 2 {
		t.Fatalf("expected 2 logits, got %d", len(r2.Logits))
	}
	if _, err := os.Stat(filepath.Join(dir, "bce_ckpt", "workload_adapters.safetensors")); err != nil {
		t.Fatalf("expected BCE checkpoint file: %v", err)
	}
}

func TestDPOTrainerSingleModelLoRAToggledAlignmentAndCheckpointSave(t *testing.T) {
	dir := harness(t)
	ctx := context.Background()

	id, err := LoadModel(ctx, "model.safetensors", LoadOptions{
		Device:   DeviceCPU,
		Numerics: NumericsExact,
	})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer func() { _ = Free(ctx, id) }()

	dpo, err := OpenDPOTrainer(ctx, id, DPOOptions{
		MaxBatch: 2,
		MaxSeq:   8,
		Beta:     0.2,
		LR:       1e-2,
		GradClip: 1.0,
		LoRA: LoRAOptions{
			Rank:  2,
			Alpha: 4,
			Seed:  11,
		},
	})
	if err != nil {
		t.Fatalf("OpenDPOTrainer: %v", err)
	}
	defer func() { _ = dpo.Close(ctx) }()

	req := DPOStepRequest{
		Chosen: [][]uint32{
			{1, 2, 3, 4},
			{1, 2, 5, 6},
		},
		Rejected: [][]uint32{
			{1, 2, 7, 8},
			{1, 2, 9, 10},
		},
		PromptLen: 2,
	}
	r1, err := dpo.Step(ctx, req)
	if err != nil {
		t.Fatalf("DPO step 1: %v", err)
	}
	if math.Abs(float64(r1.Loss)-math.Ln2) > 1e-3 {
		t.Fatalf("initial DPO loss = %v, want ~ln(2) (%v)", r1.Loss, math.Ln2)
	}
	req.SaveDir = "dpo_ckpt"
	r2, err := dpo.Step(ctx, req)
	if err != nil {
		t.Fatalf("DPO step 2: %v", err)
	}
	if !(r2.Loss < r1.Loss) {
		t.Fatalf("expected DPO loss to decrease: %v -> %v", r1.Loss, r2.Loss)
	}
	if !(r2.RewardMargin > 0) {
		t.Fatalf("expected positive DPO reward margin after update, got %v", r2.RewardMargin)
	}
	if _, err := os.Stat(filepath.Join(dir, "dpo_ckpt", "workload_adapters.safetensors")); err != nil {
		t.Fatalf("expected DPO checkpoint file: %v", err)
	}
}

func TestWorkloadManifestValidationFailsClosed(t *testing.T) {
	harness(t)
	ctx := context.Background()

	id, err := LoadModel(ctx, "model.safetensors", LoadOptions{
		Device:   DeviceCPU,
		Numerics: NumericsExact,
	})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer func() { _ = Free(ctx, id) }()

	// 1. Unknown manifest version.
	badVer := make([]byte, 0, 16)
	badVer = binary.LittleEndian.AppendUint64(badVer, id)
	badVer = binary.LittleEndian.AppendUint32(badVer, 99)
	badVer = binary.LittleEndian.AppendUint32(badVer, workloadKindScoring)
	badVer = new(record).u32(tagWorkloadMaxBatch, 1).u32(tagWorkloadMaxSeq, 4).bytes(badVer)
	if _, err := callEngine(ctx, opWorkloadOpen, badVer); err == nil || !strings.Contains(err.Error(), "manifest version") {
		t.Fatalf("bad version: got %v", err)
	}

	// 2. Online GRPO rollout kind is explicitly rejected.
	grpo := make([]byte, 0, 16)
	grpo = binary.LittleEndian.AppendUint64(grpo, id)
	grpo = binary.LittleEndian.AppendUint32(grpo, workloadManifestVersion)
	grpo = binary.LittleEndian.AppendUint32(grpo, workloadKindGRPO)
	grpo = new(record).u32(tagWorkloadMaxBatch, 1).u32(tagWorkloadMaxSeq, 4).bytes(grpo)
	if _, err := callEngine(ctx, opWorkloadOpen, grpo); err == nil || !errors.Is(err, ErrUnsupported) {
		t.Fatalf("GRPO kind: expected ErrUnsupported, got %v", err)
	}

	// 3. Recursive graph flag is explicitly rejected.
	rec := make([]byte, 0, 16)
	rec = binary.LittleEndian.AppendUint64(rec, id)
	rec = binary.LittleEndian.AppendUint32(rec, workloadManifestVersion)
	rec = binary.LittleEndian.AppendUint32(rec, workloadKindScoring)
	rec = new(record).
		u32(tagWorkloadMaxBatch, 1).
		u32(tagWorkloadMaxSeq, 4).
		u32(tagWorkloadGraphFlags, graphFlagRecursive).
		bytes(rec)
	if _, err := callEngine(ctx, opWorkloadOpen, rec); err == nil || !errors.Is(err, ErrUnsupported) {
		t.Fatalf("recursive graph: expected ErrUnsupported, got %v", err)
	}

	// 4. NumericsExact refuses bf16 autocast upfront.
	if _, err := OpenScorer(ctx, id, ScorerOptions{
		MaxBatch: 1,
		MaxSeq:   4,
		Autocast: 1,
	}); err == nil || !errors.Is(err, ErrUnsupported) {
		t.Fatalf("Exact + bf16 autocast: expected ErrUnsupported, got %v", err)
	}

	// 5. Unknown TLV tag and trailing bytes are refused.
	unkTag := make([]byte, 0, 16)
	unkTag = binary.LittleEndian.AppendUint64(unkTag, id)
	unkTag = binary.LittleEndian.AppendUint32(unkTag, workloadManifestVersion)
	unkTag = binary.LittleEndian.AppendUint32(unkTag, workloadKindScoring)
	unkTag = new(record).u32(tagWorkloadMaxBatch, 1).u32(tagWorkloadMaxSeq, 4).u32(9999, 1).bytes(unkTag)
	if _, err := callEngine(ctx, opWorkloadOpen, unkTag); err == nil || !strings.Contains(err.Error(), "unknown option field") {
		t.Fatalf("unknown tag: got %v", err)
	}

	trailing := make([]byte, 0, 16)
	trailing = binary.LittleEndian.AppendUint64(trailing, id)
	trailing = binary.LittleEndian.AppendUint32(trailing, workloadManifestVersion)
	trailing = binary.LittleEndian.AppendUint32(trailing, workloadKindScoring)
	trailing = append(new(record).u32(tagWorkloadMaxBatch, 1).u32(tagWorkloadMaxSeq, 4).bytes(trailing), 0xff)
	if _, err := callEngine(ctx, opWorkloadOpen, trailing); err == nil || !strings.Contains(err.Error(), "trailing") {
		t.Fatalf("trailing bytes: got %v", err)
	}
}
