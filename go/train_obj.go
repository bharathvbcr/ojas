package ojas

import (
	"context"
	"encoding/binary"
	"errors"
)

// TrainObjective selects the loss objective for OpenTrainer.
type TrainObjective uint32

const (
	// ObjectiveNextTokenCE is the default next-token cross-entropy objective.
	ObjectiveNextTokenCE TrainObjective = 0
	// ObjectiveBCELogits trains with weighted/masked binary cross-entropy via TrainStepBCE.
	ObjectiveBCELogits TrainObjective = 1
	// ObjectiveDPO trains with Direct Preference Optimization via TrainStepDPO.
	ObjectiveDPO TrainObjective = 2
)

// BCEStepOptions configures one TrainStepBCE optimizer step.
type BCEStepOptions struct {
	// Prompt holds flattened [Batch, Seq] input token IDs (required).
	Prompt []uint32
	// Batch is the batch size (defaults to 1 when 0).
	Batch uint32
	// CandidateTokens optionally selects a subset of vocab logits to train.
	CandidateTokens []uint32
	// Targets holds f32 binary targets, length Batch*Cols (last position) or
	// Batch*Seq*Cols (all positions).
	Targets []float32
	// Weights optionally scales each target's loss contribution (same length as Targets).
	Weights []float32
	// Mask optionally masks entries (0 excludes, >0 includes; same length as Targets).
	Mask []float32
}

// TrainStepBCE runs one weighted/masked binary cross-entropy training step on
// session id (opened with ObjectiveBCELogits). Updates LoRA weights when an
// enabled LoRA adapter is attached, otherwise updates base weights.
func TrainStepBCE(ctx context.Context, id uint64, opts BCEStepOptions) (StepResult, error) {
	if ctx == nil {
		return StepResult{}, errors.New("ojas: nil context")
	}
	prefix := binary.LittleEndian.AppendUint64(nil, id)
	prefix = binary.LittleEndian.AppendUint32(prefix, stepBCE)
	r := new(record)
	r.u32s(tagPrompt, opts.Prompt)
	if opts.Batch != 0 {
		r.u32(tagBatch, opts.Batch)
	}
	if len(opts.CandidateTokens) > 0 {
		r.u32s(tagCandidateTokens, opts.CandidateTokens)
	}
	r.f32s(tagBCETargets, opts.Targets)
	if len(opts.Weights) > 0 {
		r.f32s(tagBCEWeights, opts.Weights)
	}
	if len(opts.Mask) > 0 {
		r.f32s(tagBCEMask, opts.Mask)
	}
	return trainStep(ctx, r.bytes(prefix))
}

// DPOStepOptions configures one TrainStepDPO optimizer step.
type DPOStepOptions struct {
	// ChosenIDs holds flattened [Batch, SeqC] preferred sequences (prompt + response).
	ChosenIDs []uint32
	// RejectedIDs holds flattened [Batch, SeqR] dispreferred sequences (prompt + response).
	RejectedIDs []uint32
	// Batch is the number of preference pairs (defaults to 1 when 0).
	Batch uint32
	// PromptLen is the shared prompt prefix length (>= 1, < SeqC and < SeqR).
	// Defaults to 1 when 0.
	PromptLen uint32
	// RefChosenLogP and RefRejectedLogP supply precomputed reference response
	// log-probabilities (length Batch) when DPOLoRARefToggle is false.
	RefChosenLogP   []float32
	RefRejectedLogP []float32
}

// TrainStepDPO runs one Direct Preference Optimization step on session id
// (opened with ObjectiveDPO). When DPOLoRARefToggle is enabled, reference
// log-probabilities are computed in a single model by toggling the attached
// LoRA adapter off for the reference pass and restoring it for the policy pass.
func TrainStepDPO(ctx context.Context, id uint64, opts DPOStepOptions) (StepResult, error) {
	if ctx == nil {
		return StepResult{}, errors.New("ojas: nil context")
	}
	prefix := binary.LittleEndian.AppendUint64(nil, id)
	prefix = binary.LittleEndian.AppendUint32(prefix, stepDPO)
	r := new(record)
	r.u32s(tagChosenIDs, opts.ChosenIDs).u32s(tagRejectedIDs, opts.RejectedIDs)
	if opts.Batch != 0 {
		r.u32(tagBatch, opts.Batch)
	}
	if opts.PromptLen != 0 {
		r.u32(tagPromptLen, opts.PromptLen)
	}
	if len(opts.RefChosenLogP) > 0 {
		r.f32s(tagRefChosenLogP, opts.RefChosenLogP)
	}
	if len(opts.RefRejectedLogP) > 0 {
		r.f32s(tagRefRejectedLogP, opts.RefRejectedLogP)
	}
	return trainStep(ctx, r.bytes(prefix))
}
