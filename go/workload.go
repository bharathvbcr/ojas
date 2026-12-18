package ojas

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// ScoreOutputMode chooses what a Scorer returns from each Score call.
type ScoreOutputMode uint32

const (
	// ScoreOutputLogits returns raw logits [Batch, Seq, Vocab].
	ScoreOutputLogits ScoreOutputMode = ScoreOutputMode(scoreOutputLogits)
	// ScoreOutputLogProbs returns log-probabilities [Batch, Seq, Vocab] via
	// log_softmax.
	ScoreOutputLogProbs ScoreOutputMode = ScoreOutputMode(scoreOutputLogProbs)
	// ScoreOutputBoth returns both raw logits and log-probabilities.
	ScoreOutputBoth ScoreOutputMode = ScoreOutputMode(scoreOutputBoth)
)

// BCEPooling selects how hidden states are pooled before the binary head.
type BCEPooling uint32

const (
	// BCEPoolLastToken scores the final token position of each sequence ([Batch]).
	BCEPoolLastToken BCEPooling = BCEPooling(bcePoolLastToken)
	// BCEPoolPerToken scores every token position ([Batch * Seq]).
	BCEPoolPerToken BCEPooling = BCEPooling(bcePoolPerToken)
)

// LoRAOptions configures low-rank adapters on attention projections (q, k, v, o).
type LoRAOptions struct {
	// Rank is the LoRA rank r (must be >= 1 when adapters are enabled).
	Rank uint32
	// Alpha is the LoRA scaling numerator (scale = Alpha / Rank). When 0,
	// defaults to float32(Rank).
	Alpha float32
	// Dropout is the adapter dropout probability in [0, 1).
	Dropout float32
	// Disabled initializes the adapter in the toggled-off state when true.
	Disabled bool
	// Seed seeds deterministic LoRA initialization.
	Seed uint64
}

func (l *LoRAOptions) put(r *record) {
	if l == nil || l.Rank == 0 {
		return
	}
	r.u32(tagWorkloadLoRARank, l.Rank)
	if l.Alpha != 0 {
		r.f32(tagWorkloadLoRAAlpha, l.Alpha)
	}
	if l.Dropout != 0 {
		r.f32(tagWorkloadLoRADropout, l.Dropout)
	}
	if l.Disabled {
		r.u32(tagWorkloadLoRAEnabled, 0)
	} else {
		r.u32(tagWorkloadLoRAEnabled, 1)
	}
	if l.Seed != 0 {
		r.u64(tagSeed, l.Seed)
	}
}

// Mask4D is an explicit 4D additive attention bias tensor of shape
// [Batch|1, Heads|1, QuerySeq, KeySeq].
type Mask4D struct {
	Shape  [4]uint32
	Values []float32
}

// ScorerOptions configures an LLM scoring workload opened via OpenScorer.
type ScorerOptions struct {
	MaxBatch      uint32
	MaxSeq        uint32
	OutputMode    ScoreOutputMode
	Use4DMask     bool
	PrefixSharing bool
	LoRA          *LoRAOptions
	// Autocast selects the matmul-class autocast mode (0 is off, 1 is bf16).
	Autocast uint32
}

// ScoreRequest is one batch submitted to Scorer.Score.
type ScoreRequest struct {
	// Tokens holds [Batch][Seq] token ids (all rows must have equal length).
	Tokens [][]uint32
	// PrefixTokens is an optional shared prompt prefix whose K/V cache is
	// computed once and broadcast across all rows in Tokens. Requires
	// ScorerOptions.PrefixSharing = true.
	PrefixTokens []uint32
	// Mask is an optional 4D additive attention bias. Requires
	// ScorerOptions.Use4DMask = true.
	Mask *Mask4D
}

// ScoreResult is the typed output decoded from OP_WORKLOAD_RUN for a Scorer.
type ScoreResult struct {
	Batch    uint32
	Seq      uint32
	Vocab    uint32
	Logits   []float32
	LogProbs []float32
}

// Scorer is a compiled scoring workload handle attached to a model session.
type Scorer struct {
	modelID    uint64
	workloadID uint64
}

// OpenScorer compiles and validates an LLM scoring manifest on modelID via
// OP_WORKLOAD_OPEN before any device tensor is allocated.
func OpenScorer(ctx context.Context, modelID uint64, opts ScorerOptions) (*Scorer, error) {
	if ctx == nil {
		return nil, errors.New("ojas: nil context")
	}
	if opts.MaxBatch == 0 || opts.MaxSeq == 0 {
		return nil, errors.New("ojas: scorer MaxBatch and MaxSeq must be positive")
	}
	mode := opts.OutputMode
	if mode == 0 {
		mode = ScoreOutputLogits
	}
	r := new(record).
		u32(tagWorkloadMaxBatch, opts.MaxBatch).
		u32(tagWorkloadMaxSeq, opts.MaxSeq).
		u32(tagWorkloadOutputMode, uint32(mode))
	if opts.Use4DMask {
		r.u32(tagWorkloadUse4DMask, 1)
	}
	if opts.PrefixSharing {
		r.u32(tagWorkloadPrefixSharing, 1)
	}
	if opts.Autocast != 0 {
		r.u32(tagAutocast, opts.Autocast)
	}
	opts.LoRA.put(r)

	wid, err := openWorkload(ctx, modelID, workloadKindScoring, r)
	if err != nil {
		return nil, err
	}
	return &Scorer{modelID: modelID, workloadID: wid}, nil
}

// Score executes one scoring batch on the model's device.
func (s *Scorer) Score(ctx context.Context, req ScoreRequest) (ScoreResult, error) {
	if s == nil {
		return ScoreResult{}, errors.New("ojas: nil scorer")
	}
	if ctx == nil {
		return ScoreResult{}, errors.New("ojas: nil context")
	}
	batch, seq, flat, err := flattenTokenBatch(req.Tokens)
	if err != nil {
		return ScoreResult{}, err
	}
	r := new(record).
		u32(tagBatch, batch).
		u32(tagSeq, seq).
		u32s(tagWorkloadTokens, flat)
	if len(req.PrefixTokens) > 0 {
		r.u32s(tagWorkloadPrefixTokens, req.PrefixTokens)
	}
	if req.Mask != nil {
		r.u32s(tagWorkloadMaskShape, req.Mask.Shape[:]).
			f32s(tagWorkloadMask4D, req.Mask.Values)
	}
	out, err := runWorkload(ctx, s.modelID, s.workloadID, workloadActionRun, r)
	if err != nil {
		return ScoreResult{}, err
	}
	return decodeScoreResult(out)
}

// SetLoRAEnabled toggles the scorer's LoRA adapter on or off in place.
func (s *Scorer) SetLoRAEnabled(ctx context.Context, enabled bool) error {
	if s == nil {
		return errors.New("ojas: nil scorer")
	}
	return toggleWorkloadLoRA(ctx, s.modelID, s.workloadID, enabled)
}

// Close releases the compiled scorer workload and its device tensors.
func (s *Scorer) Close(ctx context.Context) error {
	if s == nil {
		return nil
	}
	return closeWorkload(ctx, s.modelID, s.workloadID)
}

// BCEOptions configures a weighted binary cross-entropy training workload.
type BCEOptions struct {
	MaxBatch    uint32
	MaxSeq      uint32
	Pooling     BCEPooling
	LR          float64
	WeightDecay float64
	GradClip    float32
	LoRA        *LoRAOptions
	// Autocast selects the matmul-class autocast mode (0 is off, 1 is bf16).
	Autocast uint32
}

// BCEStepRequest is one training batch submitted to BCETrainer.Step.
type BCEStepRequest struct {
	// Tokens holds [Batch][Seq] token ids.
	Tokens [][]uint32
	// Targets holds binary targets in [0, 1]: length Batch (BCEPoolLastToken)
	// or Batch*Seq (BCEPoolPerToken).
	Targets []float32
	// Weights holds optional non-negative per-example weights matching Targets.
	Weights []float32
	// SaveDir optionally saves adapter and BCE head weights atomically under
	// SetModelRoot's directory after the optimizer step commits.
	SaveDir string
}

// BCEStepResult is the typed output decoded from OP_WORKLOAD_RUN for a BCE step.
type BCEStepResult struct {
	Step        uint64
	Loss        float32
	GradNorm    float32
	LoRAEnabled bool
	Logits      []float32
}

// BCETrainer is a compiled weighted BCE training workload handle.
type BCETrainer struct {
	modelID    uint64
	workloadID uint64
}

// OpenBCETrainer compiles and validates a weighted BCE training manifest on
// modelID via OP_WORKLOAD_OPEN.
func OpenBCETrainer(ctx context.Context, modelID uint64, opts BCEOptions) (*BCETrainer, error) {
	if ctx == nil {
		return nil, errors.New("ojas: nil context")
	}
	if opts.MaxBatch == 0 || opts.MaxSeq == 0 {
		return nil, errors.New("ojas: BCE trainer MaxBatch and MaxSeq must be positive")
	}
	r := new(record).
		u32(tagWorkloadMaxBatch, opts.MaxBatch).
		u32(tagWorkloadMaxSeq, opts.MaxSeq).
		u32(tagWorkloadPooling, uint32(opts.Pooling))
	if opts.LR != 0 {
		r.f64(tagWorkloadLR, opts.LR)
	}
	if opts.WeightDecay != 0 {
		r.f64(tagWorkloadWeightDecay, opts.WeightDecay)
	}
	if opts.GradClip != 0 {
		r.f32(tagGradClip, opts.GradClip)
	}
	if opts.Autocast != 0 {
		r.u32(tagAutocast, opts.Autocast)
	}
	opts.LoRA.put(r)

	wid, err := openWorkload(ctx, modelID, workloadKindBCETrain, r)
	if err != nil {
		return nil, err
	}
	return &BCETrainer{modelID: modelID, workloadID: wid}, nil
}

// Step runs one weighted BCE forward/backward/AdamW step on the model's device.
func (b *BCETrainer) Step(ctx context.Context, req BCEStepRequest) (BCEStepResult, error) {
	if b == nil {
		return BCEStepResult{}, errors.New("ojas: nil BCE trainer")
	}
	if ctx == nil {
		return BCEStepResult{}, errors.New("ojas: nil context")
	}
	batch, seq, flat, err := flattenTokenBatch(req.Tokens)
	if err != nil {
		return BCEStepResult{}, err
	}
	r := new(record).
		u32(tagBatch, batch).
		u32(tagSeq, seq).
		u32s(tagWorkloadTokens, flat).
		f32s(tagWorkloadTargets, req.Targets)
	if len(req.Weights) > 0 {
		r.f32s(tagWorkloadWeights, req.Weights)
	}
	if req.SaveDir != "" {
		r.str(tagWorkloadSaveDir, req.SaveDir)
	}
	out, err := runWorkload(ctx, b.modelID, b.workloadID, workloadActionRun, r)
	if err != nil {
		return BCEStepResult{}, err
	}
	return decodeBCEResult(out)
}

// SetLoRAEnabled toggles the BCE trainer's LoRA adapter on or off in place.
func (b *BCETrainer) SetLoRAEnabled(ctx context.Context, enabled bool) error {
	if b == nil {
		return errors.New("ojas: nil BCE trainer")
	}
	return toggleWorkloadLoRA(ctx, b.modelID, b.workloadID, enabled)
}

// Close releases the compiled BCE trainer workload and its device tensors.
func (b *BCETrainer) Close(ctx context.Context) error {
	if b == nil {
		return nil
	}
	return closeWorkload(ctx, b.modelID, b.workloadID)
}

// DPOOptions configures a single-model LoRA-toggled DPO alignment workload.
type DPOOptions struct {
	MaxBatch    uint32
	MaxSeq      uint32
	Beta        float32
	LR          float64
	WeightDecay float64
	GradClip    float32
	LoRA        LoRAOptions
	// Autocast selects the matmul-class autocast mode (0 is off, 1 is bf16).
	Autocast uint32
}

// DPOStepRequest is one preference batch submitted to DPOTrainer.Step.
type DPOStepRequest struct {
	// Chosen holds [Batch][ChosenSeq] token ids for preferred responses.
	Chosen [][]uint32
	// Rejected holds [Batch][RejectedSeq] token ids for dispreferred responses.
	Rejected [][]uint32
	// PromptLen is the number of leading prompt tokens excluded from the DPO
	// log-probability sum.
	PromptLen uint32
	// SaveDir optionally saves LoRA adapter weights atomically under
	// SetModelRoot's directory after the optimizer step commits.
	SaveDir string
}

// DPOStepResult is the typed output decoded from OP_WORKLOAD_RUN for a DPO step.
type DPOStepResult struct {
	Step           uint64
	Loss           float32
	GradNorm       float32
	ChosenReward   float32
	RejectedReward float32
	RewardMargin   float32
}

// DPOTrainer is a compiled single-model LoRA-toggled DPO alignment workload.
type DPOTrainer struct {
	modelID    uint64
	workloadID uint64
}

// OpenDPOTrainer compiles and validates a single-model LoRA-toggled DPO
// training manifest on modelID via OP_WORKLOAD_OPEN.
func OpenDPOTrainer(ctx context.Context, modelID uint64, opts DPOOptions) (*DPOTrainer, error) {
	if ctx == nil {
		return nil, errors.New("ojas: nil context")
	}
	if opts.MaxBatch == 0 || opts.MaxSeq == 0 {
		return nil, errors.New("ojas: DPO trainer MaxBatch and MaxSeq must be positive")
	}
	r := new(record).
		u32(tagWorkloadMaxBatch, opts.MaxBatch).
		u32(tagWorkloadMaxSeq, opts.MaxSeq)
	if opts.Beta != 0 {
		r.f32(tagWorkloadBeta, opts.Beta)
	}
	if opts.LR != 0 {
		r.f64(tagWorkloadLR, opts.LR)
	}
	if opts.WeightDecay != 0 {
		r.f64(tagWorkloadWeightDecay, opts.WeightDecay)
	}
	if opts.GradClip != 0 {
		r.f32(tagGradClip, opts.GradClip)
	}
	if opts.Autocast != 0 {
		r.u32(tagAutocast, opts.Autocast)
	}
	opts.LoRA.put(r)

	wid, err := openWorkload(ctx, modelID, workloadKindDPOTrain, r)
	if err != nil {
		return nil, err
	}
	return &DPOTrainer{modelID: modelID, workloadID: wid}, nil
}

// Step runs one single-model LoRA-toggled DPO step: base-model reference
// log-probs with LoRA off, policy log-probs with LoRA on, DPO loss backward,
// AdamW update on LoRA adapters, and optional checkpoint save.
func (d *DPOTrainer) Step(ctx context.Context, req DPOStepRequest) (DPOStepResult, error) {
	if d == nil {
		return DPOStepResult{}, errors.New("ojas: nil DPO trainer")
	}
	if ctx == nil {
		return DPOStepResult{}, errors.New("ojas: nil context")
	}
	cBatch, cSeq, cFlat, err := flattenTokenBatch(req.Chosen)
	if err != nil {
		return DPOStepResult{}, fmt.Errorf("chosen: %w", err)
	}
	rBatch, rSeq, rFlat, err := flattenTokenBatch(req.Rejected)
	if err != nil {
		return DPOStepResult{}, fmt.Errorf("rejected: %w", err)
	}
	if cBatch != rBatch {
		return DPOStepResult{}, fmt.Errorf("ojas: chosen batch %d != rejected batch %d", cBatch, rBatch)
	}
	r := new(record).
		u32(tagBatch, cBatch).
		u32(tagWorkloadChosenSeq, cSeq).
		u32(tagWorkloadRejectedSeq, rSeq).
		u32s(tagWorkloadChosenTokens, cFlat).
		u32s(tagWorkloadRejectedTokens, rFlat).
		u32(tagWorkloadPromptLen, req.PromptLen)
	if req.SaveDir != "" {
		r.str(tagWorkloadSaveDir, req.SaveDir)
	}
	out, err := runWorkload(ctx, d.modelID, d.workloadID, workloadActionRun, r)
	if err != nil {
		return DPOStepResult{}, err
	}
	return decodeDPOResult(out)
}

// Close releases the compiled DPO trainer workload and its device tensors.
func (d *DPOTrainer) Close(ctx context.Context) error {
	if d == nil {
		return nil
	}
	return closeWorkload(ctx, d.modelID, d.workloadID)
}

func openWorkload(ctx context.Context, modelID uint64, kind uint32, r *record) (uint64, error) {
	prefix := make([]byte, 0, 16)
	prefix = binary.LittleEndian.AppendUint64(prefix, modelID)
	prefix = binary.LittleEndian.AppendUint32(prefix, workloadManifestVersion)
	prefix = binary.LittleEndian.AppendUint32(prefix, kind)
	out, err := callEngine(ctx, opWorkloadOpen, r.bytes(prefix))
	if err != nil {
		return 0, err
	}
	if len(out) != 8 {
		return 0, fmt.Errorf("ojas: workload open returned %d bytes, want 8", len(out))
	}
	return binary.LittleEndian.Uint64(out), nil
}

func runWorkload(ctx context.Context, modelID, workloadID uint64, action uint32, r *record) ([]byte, error) {
	prefix := make([]byte, 0, 20)
	prefix = binary.LittleEndian.AppendUint64(prefix, modelID)
	prefix = binary.LittleEndian.AppendUint64(prefix, workloadID)
	prefix = binary.LittleEndian.AppendUint32(prefix, action)
	return callEngine(ctx, opWorkloadRun, r.bytes(prefix))
}

func toggleWorkloadLoRA(ctx context.Context, modelID, workloadID uint64, enabled bool) error {
	if ctx == nil {
		return errors.New("ojas: nil context")
	}
	var v uint32
	if enabled {
		v = 1
	}
	_, err := runWorkload(ctx, modelID, workloadID, workloadActionToggleLoRA, new(record).u32(tagWorkloadLoRAEnabled, v))
	return err
}

func closeWorkload(ctx context.Context, modelID, workloadID uint64) error {
	if ctx == nil {
		return errors.New("ojas: nil context")
	}
	_, err := runWorkload(ctx, modelID, workloadID, workloadActionClose, new(record))
	return err
}

func flattenTokenBatch(rows [][]uint32) (uint32, uint32, []uint32, error) {
	if len(rows) == 0 {
		return 0, 0, nil, errors.New("ojas: token batch is empty")
	}
	seq := len(rows[0])
	if seq == 0 {
		return 0, 0, nil, errors.New("ojas: token sequence is empty")
	}
	flat := make([]uint32, 0, len(rows)*seq)
	for i, row := range rows {
		if len(row) != seq {
			return 0, 0, nil, fmt.Errorf("ojas: token row %d has length %d, want %d", i, len(row), seq)
		}
		flat = append(flat, row...)
	}
	if err := fitUint32(len(rows)); err != nil {
		return 0, 0, nil, err
	}
	if err := fitUint32(seq); err != nil {
		return 0, 0, nil, err
	}
	return uint32(len(rows)), uint32(seq), flat, nil
}

func decodeScoreResult(out []byte) (ScoreResult, error) {
	if len(out) < 24 {
		return ScoreResult{}, fmt.Errorf("ojas: short scoring result (%d bytes)", len(out))
	}
	ver := binary.LittleEndian.Uint32(out[0:4])
	kind := binary.LittleEndian.Uint32(out[4:8])
	if ver != workloadManifestVersion || kind != workloadKindScoring {
		return ScoreResult{}, fmt.Errorf("ojas: unexpected scoring frame version=%d kind=%d", ver, kind)
	}
	batch := binary.LittleEndian.Uint32(out[8:12])
	seq := binary.LittleEndian.Uint32(out[12:16])
	vocab := binary.LittleEndian.Uint32(out[16:20])
	flags := binary.LittleEndian.Uint32(out[20:24])
	wantLogits := (flags & 1) != 0
	wantLogProbs := (flags & 2) != 0
	n := uint64(batch) * uint64(seq) * uint64(vocab)
	expected := uint64(24)
	if wantLogits {
		expected += n * 4
	}
	if wantLogProbs {
		expected += n * 4
	}
	if uint64(len(out)) != expected {
		return ScoreResult{}, fmt.Errorf("ojas: scoring result length %d, want %d", len(out), expected)
	}
	res := ScoreResult{Batch: batch, Seq: seq, Vocab: vocab}
	off := 24
	if wantLogits {
		res.Logits = decodeF32Slice(out[off : off+int(n*4)])
		off += int(n * 4)
	}
	if wantLogProbs {
		res.LogProbs = decodeF32Slice(out[off : off+int(n*4)])
	}
	return res, nil
}

func decodeBCEResult(out []byte) (BCEStepResult, error) {
	if len(out) < 32 {
		return BCEStepResult{}, fmt.Errorf("ojas: short BCE result (%d bytes)", len(out))
	}
	ver := binary.LittleEndian.Uint32(out[0:4])
	kind := binary.LittleEndian.Uint32(out[4:8])
	if ver != workloadManifestVersion || kind != workloadKindBCETrain {
		return BCEStepResult{}, fmt.Errorf("ojas: unexpected BCE frame version=%d kind=%d", ver, kind)
	}
	step := binary.LittleEndian.Uint64(out[8:16])
	loss := math.Float32frombits(binary.LittleEndian.Uint32(out[16:20]))
	gradNorm := math.Float32frombits(binary.LittleEndian.Uint32(out[20:24]))
	loraEnabled := binary.LittleEndian.Uint32(out[24:28]) != 0
	nLogits := binary.LittleEndian.Uint32(out[28:32])
	expected := 32 + int(nLogits)*4
	if len(out) != expected {
		return BCEStepResult{}, fmt.Errorf("ojas: BCE result length %d, want %d", len(out), expected)
	}
	return BCEStepResult{
		Step:        step,
		Loss:        loss,
		GradNorm:    gradNorm,
		LoRAEnabled: loraEnabled,
		Logits:      decodeF32Slice(out[32:]),
	}, nil
}

func decodeDPOResult(out []byte) (DPOStepResult, error) {
	if len(out) != 36 {
		return DPOStepResult{}, fmt.Errorf("ojas: DPO result length %d, want 36", len(out))
	}
	ver := binary.LittleEndian.Uint32(out[0:4])
	kind := binary.LittleEndian.Uint32(out[4:8])
	if ver != workloadManifestVersion || kind != workloadKindDPOTrain {
		return DPOStepResult{}, fmt.Errorf("ojas: unexpected DPO frame version=%d kind=%d", ver, kind)
	}
	return DPOStepResult{
		Step:           binary.LittleEndian.Uint64(out[8:16]),
		Loss:           math.Float32frombits(binary.LittleEndian.Uint32(out[16:20])),
		GradNorm:       math.Float32frombits(binary.LittleEndian.Uint32(out[20:24])),
		ChosenReward:   math.Float32frombits(binary.LittleEndian.Uint32(out[24:28])),
		RejectedReward: math.Float32frombits(binary.LittleEndian.Uint32(out[28:32])),
		RewardMargin:   math.Float32frombits(binary.LittleEndian.Uint32(out[32:36])),
	}, nil
}

func decodeF32Slice(b []byte) []float32 {
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i : 4*i+4]))
	}
	return out
}
