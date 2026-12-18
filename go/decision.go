package ojas

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// DecisionActivation selects the hidden-layer activation for a binary decision
// model created via NewDecisionModel.
type DecisionActivation uint32

const (
	// DecisionActivationReLU selects rectified linear units.
	DecisionActivationReLU DecisionActivation = 0
	// DecisionActivationGELU selects error-function GELU.
	DecisionActivationGELU DecisionActivation = 1
	// DecisionActivationTanh selects hyperbolic tangent.
	DecisionActivationTanh DecisionActivation = 2
)

// DecisionOptimizer selects the optimizer used by OpenDecisionTrainer.
type DecisionOptimizer uint32

const (
	// DecisionOptimizerAdamW selects decoupled AdamW.
	DecisionOptimizerAdamW DecisionOptimizer = 0
	// DecisionOptimizerAdam selects Adam (AdamW with weight decay 0).
	DecisionOptimizerAdam DecisionOptimizer = 1
	// DecisionOptimizerSGD selects stochastic gradient descent (with optional momentum).
	DecisionOptimizerSGD DecisionOptimizer = 2
)

// DecisionSpec describes the architecture of a binary decision model whose
// readout layer is ojas_nn::BinaryDecisionHead.
type DecisionSpec struct {
	InputDim     uint32
	HiddenDims   []uint32
	Activation   DecisionActivation
	UseLayerNorm bool
	// DisableBias omits additive bias terms when true. Default (false) includes bias.
	DisableBias bool
}

// DecisionTrainConfig configures binary cross-entropy training on a decision session.
type DecisionTrainConfig struct {
	Optimizer   DecisionOptimizer
	LR          float64
	WeightDecay float64
	Beta1       float64 // 0 uses default 0.9
	Beta2       float64 // 0 uses default 0.999
	Eps         float64 // 0 uses default 1e-8
	Momentum    float64
	GradClip    float32 // 0 uses default 1.0
	PosWeight   float32 // 0 uses default 1.0
	OnNonFinite uint32
}

// DecisionStepResult holds the telemetry returned by DecisionTrainStep.
type DecisionStepResult struct {
	Loss     float32
	GradNorm float32
	LR       float64
	Step     uint64
	Samples  uint64
}

// NewDecisionModel creates a fresh binary decision model session on the device
// requested in opts and returns its session id.
func NewDecisionModel(ctx context.Context, spec DecisionSpec, seed uint64, opts LoadOptions) (uint64, error) {
	info, err := NewDecisionModelInfo(ctx, spec, seed, opts)
	return info.ID, err
}

// NewDecisionModelInfo is NewDecisionModel, also returning the session budget
// and tensor count.
func NewDecisionModelInfo(ctx context.Context, spec DecisionSpec, seed uint64, opts LoadOptions) (ModelInfo, error) {
	r := opts.put(new(record))
	r.u32(tagInputDim, spec.InputDim)
	if len(spec.HiddenDims) > 0 {
		r.u32s(tagHiddenDims, spec.HiddenDims)
	}
	r.u32(tagActivation, uint32(spec.Activation))
	if spec.UseLayerNorm {
		r.u32(tagUseLayerNorm, 1)
	} else {
		r.u32(tagUseLayerNorm, 0)
	}
	if spec.DisableBias {
		r.u32(tagUseBias, 0)
	} else {
		r.u32(tagUseBias, 1)
	}
	r.u64(tagSeed, seed)
	return session(ctx, opDecisionNew, r.bytes(nil))
}

// OpenDecisionTrainer allocates optimizer state for a binary decision session.
func OpenDecisionTrainer(ctx context.Context, id uint64, cfg DecisionTrainConfig) error {
	r := new(record).
		u32(tagOptimizer, uint32(cfg.Optimizer)).
		f64(tagLR, cfg.LR).
		f64(tagWeightDecay, cfg.WeightDecay)
	if cfg.Beta1 != 0 {
		r.f64(tagBeta1, cfg.Beta1)
	}
	if cfg.Beta2 != 0 {
		r.f64(tagBeta2, cfg.Beta2)
	}
	if cfg.Eps != 0 {
		r.f64(tagEps, cfg.Eps)
	}
	if cfg.Momentum != 0 {
		r.f64(tagMomentum, cfg.Momentum)
	}
	if cfg.GradClip != 0 {
		r.f32(tagGradClip, cfg.GradClip)
	}
	if cfg.PosWeight != 0 {
		r.f32(tagPosWeight, cfg.PosWeight)
	}
	if cfg.OnNonFinite != 0 {
		r.u32(tagOnNonFinite, cfg.OnNonFinite)
	}
	prefix := binary.LittleEndian.AppendUint64(nil, id)
	_, err := callEngine(ctx, opDecisionTrainOpen, r.bytes(prefix))
	return err
}

// DecisionTrainStep runs one binary cross-entropy forward, backward, and
// optimizer update step on a batch of samples. features has length
// samples*inputDim; labels has length samples (values in {0, 1}); sampleWeights
// is optional (pass nil for uniform weights).
func DecisionTrainStep(
	ctx context.Context,
	id uint64,
	samples uint32,
	features []float32,
	labels []float32,
	sampleWeights []float32,
) (DecisionStepResult, error) {
	r := new(record).
		u32(tagSamples, samples).
		f32s(tagFeatures, features).
		f32s(tagLabels, labels)
	if len(sampleWeights) > 0 {
		r.f32s(tagSampleWeights, sampleWeights)
	}
	prefix := binary.LittleEndian.AppendUint64(nil, id)
	out, err := callEngine(ctx, opDecisionTrainStep, r.bytes(prefix))
	if err != nil {
		return DecisionStepResult{}, err
	}
	if len(out) != 32 {
		return DecisionStepResult{}, fmt.Errorf("decision train step: unexpected result length %d", len(out))
	}
	return DecisionStepResult{
		Loss:     math.Float32frombits(binary.LittleEndian.Uint32(out[0:4])),
		GradNorm: math.Float32frombits(binary.LittleEndian.Uint32(out[4:8])),
		LR:       math.Float64frombits(binary.LittleEndian.Uint64(out[8:16])),
		Step:     binary.LittleEndian.Uint64(out[16:24]),
		Samples:  binary.LittleEndian.Uint64(out[24:32]),
	}, nil
}

// DecisionScore evaluates a binary decision model on a batch of samples and
// returns raw logits (length == samples).
func DecisionScore(ctx context.Context, id uint64, samples uint32, features []float32) ([]float32, error) {
	r := new(record).
		u32(tagSamples, samples).
		f32s(tagFeatures, features)
	prefix := binary.LittleEndian.AppendUint64(nil, id)
	out, err := callEngine(ctx, opDecisionScore, r.bytes(prefix))
	if err != nil {
		return nil, err
	}
	return decodeFloat32s(out, "decision score")
}

// SaveDecisionCheckpoint atomically writes the decision model weights,
// architecture metadata, and any attached calibrator to dir (relative to
// SetModelRoot).
func SaveDecisionCheckpoint(ctx context.Context, id uint64, dir string) error {
	if len(dir) > inlineLimit {
		return errors.New("path exceeds 4096 bytes")
	}
	payload := binary.LittleEndian.AppendUint64(make([]byte, 0, 8+len(dir)), id)
	payload = append(payload, dir...)
	_, err := callEngine(ctx, opDecisionSave, payload)
	return err
}

// ResumeDecisionModel loads a decision checkpoint saved by
// SaveDecisionCheckpoint onto the device requested in opts.
func ResumeDecisionModel(ctx context.Context, dir string, opts LoadOptions) (uint64, error) {
	info, err := ResumeDecisionModelInfo(ctx, dir, opts)
	return info.ID, err
}

// ResumeDecisionModelInfo is ResumeDecisionModel, also returning the session
// budget and tensor count.
func ResumeDecisionModelInfo(ctx context.Context, dir string, opts LoadOptions) (ModelInfo, error) {
	if len(dir) > inlineLimit {
		return ModelInfo{}, errors.New("path exceeds 4096 bytes")
	}
	r := opts.put(new(record)).str(tagPath, dir)
	return session(ctx, opDecisionResume, r.bytes(nil))
}

func decodeFloat32s(b []byte, op string) ([]float32, error) {
	if len(b)%4 != 0 {
		return nil, fmt.Errorf("%s: malformed f32 payload length %d", op, len(b))
	}
	n := len(b) / 4
	out := make([]float32, n)
	for i := range n {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i : 4*i+4]))
	}
	return out, nil
}
