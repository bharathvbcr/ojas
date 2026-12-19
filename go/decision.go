package ojas

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// DecisionOptions configures NewDecisionModel / NewDecisionModelInfo.
type DecisionOptions struct {
	LoadOptions
	// InFeatures is the input feature dimension (> 0).
	InFeatures uint32
	// NoBias disables the linear bias term when true (default false enables bias).
	NoBias bool
	// DropoutP is the optional dropout probability in [0, 1).
	DropoutP float32
	// LR is the AdamW learning rate (0 uses the engine default 1e-2).
	LR float64
	// WeightDecay is the AdamW weight decay (0 uses the engine default 0.0).
	WeightDecay float64
	// GradClip is the global L2 gradient norm clip (0 disables clipping).
	GradClip float32
	// Seed is the PRNG seed for head initialization (0 uses the engine default).
	Seed uint64
}

// DecisionStepOptions holds optional overrides for DecisionBCEStep.
type DecisionStepOptions struct {
	// SampleWeights are optional per-sample non-negative weights (length == batch).
	SampleWeights []float32
	// PosWeight is the optional positive-class weight (> 0; 0 omits it).
	PosWeight float32
	// LR overrides the session learning rate for this step when > 0.
	LR float64
	// WeightDecay overrides weight decay for this step when > 0.
	WeightDecay float64
	// GradClip overrides gradient clipping for this step when > 0.
	GradClip float32
}

// DecisionStepResult is returned by DecisionBCEStep.
type DecisionStepResult struct {
	Loss     float32
	GradNorm float32
	Step     uint64
}

// NewDecisionModel creates a BinaryDecisionHead session with AdamW optimizer
// state and returns its session id. Release it with Free.
func NewDecisionModel(ctx context.Context, opts DecisionOptions) (uint64, error) {
	info, err := NewDecisionModelInfo(ctx, opts)
	return info.ID, err
}

// NewDecisionModelInfo is NewDecisionModel, returning ModelInfo as well.
func NewDecisionModelInfo(ctx context.Context, opts DecisionOptions) (ModelInfo, error) {
	if ctx == nil {
		return ModelInfo{}, errors.New("ojas: nil context")
	}
	if opts.InFeatures == 0 {
		return ModelInfo{}, errors.New("ojas: decision InFeatures must be > 0")
	}
	rec := opts.LoadOptions.put(new(record)).u32(tagInFeatures, opts.InFeatures)
	if opts.NoBias {
		rec.u32(tagUseBias, 0)
	}
	if opts.DropoutP != 0 {
		rec.f32(tagDropoutP, opts.DropoutP)
	}
	if opts.LR != 0 {
		rec.f64(tagLR, opts.LR)
	}
	if opts.WeightDecay != 0 {
		rec.f64(tagWeightDecay, opts.WeightDecay)
	}
	if opts.GradClip != 0 {
		rec.f32(tagGradClip, opts.GradClip)
	}
	if opts.Seed != 0 {
		rec.u64(tagSeed, opts.Seed)
	}
	return session(ctx, opDecisionNew, rec.bytes(nil))
}

// DecisionScore evaluates a BinaryDecisionHead session on a row-major
// [batch, inFeatures] feature matrix and returns one raw logit per sample.
func DecisionScore(ctx context.Context, id uint64, batch uint32, features []float32) ([]float32, error) {
	if batch == 0 {
		return nil, errors.New("ojas: decision batch must be > 0")
	}
	prefix := binary.LittleEndian.AppendUint64(nil, id)
	payload := new(record).u32(tagBatch, batch).f32s(tagFeatures, features).bytes(prefix)
	out, err := callEngine(ctx, opDecisionScore, payload)
	if err != nil {
		return nil, err
	}
	return decodeFloat32Slice(out, int(batch), "decision score")
}

// DecisionBCEStep runs one exact BCE-with-logits forward, backward, and AdamW
// update step on a BinaryDecisionHead session.
func DecisionBCEStep(ctx context.Context, id uint64, batch uint32, features, labels []float32, opts DecisionStepOptions) (DecisionStepResult, error) {
	if batch == 0 {
		return DecisionStepResult{}, errors.New("ojas: decision batch must be > 0")
	}
	prefix := binary.LittleEndian.AppendUint64(nil, id)
	rec := new(record).
		u32(tagBatch, batch).
		f32s(tagFeatures, features).
		f32s(tagLabelsF32, labels)
	if len(opts.SampleWeights) > 0 {
		rec.f32s(tagSampleWeights, opts.SampleWeights)
	}
	if opts.PosWeight != 0 {
		rec.f32(tagPosWeight, opts.PosWeight)
	}
	if opts.LR != 0 {
		rec.f64(tagLR, opts.LR)
	}
	if opts.WeightDecay != 0 {
		rec.f64(tagWeightDecay, opts.WeightDecay)
	}
	if opts.GradClip != 0 {
		rec.f32(tagGradClip, opts.GradClip)
	}
	out, err := callEngine(ctx, opDecisionBCEStep, rec.bytes(prefix))
	if err != nil {
		return DecisionStepResult{}, err
	}
	if len(out) != 16 {
		return DecisionStepResult{}, fmt.Errorf("ojas: decision bce step: short response (%d bytes)", len(out))
	}
	return DecisionStepResult{
		Loss:     math.Float32frombits(binary.LittleEndian.Uint32(out[0:4])),
		GradNorm: math.Float32frombits(binary.LittleEndian.Uint32(out[4:8])),
		Step:     binary.LittleEndian.Uint64(out[8:16]),
	}, nil
}

// CalibratorKind selects the post-hoc binary probability calibrator.
type CalibratorKind uint32

const (
	CalibratorTemperature CalibratorKind = 0
	CalibratorPlatt       CalibratorKind = 1
	CalibratorIsotonic    CalibratorKind = 2
)

// CalibratorFitOptions tunes temperature scaling or Platt scaling fitting.
// Zero values select the engine defaults.
type CalibratorFitOptions struct {
	MaxIters               uint32
	Tol                    float64
	MinTemp                float64
	MaxTemp                float64
	Damping                float64
	L2Reg                  float64
	DisableTargetSmoothing bool
}

// FitCalibrator fits a post-hoc binary calibrator on logits and binary labels
// (0 or 1) and returns its canonical JSON representation.
func FitCalibrator(ctx context.Context, kind CalibratorKind, logits []float32, labels []uint32, opts CalibratorFitOptions) (string, error) {
	rec := new(record).
		u32(tagCalibratorKind, uint32(kind)).
		f32s(tagLogits, logits).
		u32s(tagLabelsU32, labels)
	if opts.MaxIters != 0 {
		rec.u32(tagMaxIters, opts.MaxIters)
	}
	if opts.Tol != 0 {
		rec.f64(tagTol, opts.Tol)
	}
	if opts.MinTemp != 0 {
		rec.f64(tagMinTemp, opts.MinTemp)
	}
	if opts.MaxTemp != 0 {
		rec.f64(tagMaxTemp, opts.MaxTemp)
	}
	if opts.Damping != 0 {
		rec.f64(tagDamping, opts.Damping)
	}
	if opts.L2Reg != 0 {
		rec.f64(tagL2Reg, opts.L2Reg)
	}
	if opts.DisableTargetSmoothing {
		rec.u32(tagTargetSmoothing, 0)
	}
	out, err := callEngine(ctx, opCalibrateFit, rec.bytes(nil))
	if err != nil {
		return "", err
	}
	return string(out), nil
}

// ApplyCalibrator maps raw logits to calibrated probabilities using a
// serialized calibrator JSON string returned by FitCalibrator.
func ApplyCalibrator(ctx context.Context, calibratorJSON string, logits []float32) ([]float32, error) {
	payload := new(record).
		str(tagCalibratorJSON, calibratorJSON).
		f32s(tagLogits, logits).
		bytes(nil)
	out, err := callEngine(ctx, opCalibrateApply, payload)
	if err != nil {
		return nil, err
	}
	return decodeFloat32Slice(out, len(logits), "calibrate apply")
}

// BinningStrategy chooses how reliability diagram bins are partitioned.
type BinningStrategy uint32

const (
	BinningFixedWidth BinningStrategy = 0
	BinningEqualMass  BinningStrategy = 1
)

// ReliabilityBin is one bin in a calibration reliability diagram.
type ReliabilityBin struct {
	Lower          float64
	Upper          float64
	Count          uint64
	MeanConfidence float64
	EmpiricalAcc   float64
	Gap            float64
}

// CalibrationReport summarizes calibration quality metrics and bins.
type CalibrationReport struct {
	SampleCount uint64
	ECE         float64
	MCE         float64
	Brier       float64
	NLL         float64
	Bins        []ReliabilityBin
}

// ComputeCalibrationReport computes ECE, MCE, Brier score, NLL, and reliability
// bins for predicted probabilities and binary labels (0 or 1).
func ComputeCalibrationReport(ctx context.Context, probs []float32, labels []uint32, numBins uint32, binning BinningStrategy) (CalibrationReport, error) {
	rec := new(record).
		f32s(tagProbs, probs).
		u32s(tagLabelsU32, labels)
	if numBins != 0 {
		rec.u32(tagNumBins, numBins)
	}
	if binning != BinningFixedWidth {
		rec.u32(tagBinning, uint32(binning))
	}
	out, err := callEngine(ctx, opCalibrateReport, rec.bytes(nil))
	if err != nil {
		return CalibrationReport{}, err
	}
	const headerBytes = 8 + 8*4 + 4
	if len(out) < headerBytes {
		return CalibrationReport{}, fmt.Errorf("ojas: calibrate report: short response (%d bytes)", len(out))
	}
	binCount := int(binary.LittleEndian.Uint32(out[40:44]))
	const binBytes = 48
	if len(out) != headerBytes+binCount*binBytes {
		return CalibrationReport{}, fmt.Errorf("ojas: calibrate report: length %d disagrees with %d bins", len(out), binCount)
	}
	bins := make([]ReliabilityBin, binCount)
	off := headerBytes
	for i := range bins {
		bins[i] = ReliabilityBin{
			Lower:          math.Float64frombits(binary.LittleEndian.Uint64(out[off : off+8])),
			Upper:          math.Float64frombits(binary.LittleEndian.Uint64(out[off+8 : off+16])),
			Count:          binary.LittleEndian.Uint64(out[off+16 : off+24]),
			MeanConfidence: math.Float64frombits(binary.LittleEndian.Uint64(out[off+24 : off+32])),
			EmpiricalAcc:   math.Float64frombits(binary.LittleEndian.Uint64(out[off+32 : off+40])),
			Gap:            math.Float64frombits(binary.LittleEndian.Uint64(out[off+40 : off+48])),
		}
		off += binBytes
	}
	return CalibrationReport{
		SampleCount: binary.LittleEndian.Uint64(out[0:8]),
		ECE:         math.Float64frombits(binary.LittleEndian.Uint64(out[8:16])),
		MCE:         math.Float64frombits(binary.LittleEndian.Uint64(out[16:24])),
		Brier:       math.Float64frombits(binary.LittleEndian.Uint64(out[24:32])),
		NLL:         math.Float64frombits(binary.LittleEndian.Uint64(out[32:40])),
		Bins:        bins,
	}, nil
}

// DualThresholdObjective specifies constraints and costs for SolveDualThreshold.
type DualThresholdObjective struct {
	// MaxSelectiveRisk caps selective risk on accepted samples (0 disables).
	MaxSelectiveRisk float64
	// MinCoverage sets the minimum accepted fraction (0 disables).
	MinCoverage float64
	// FalsePositiveCost weights false positives (0 uses engine default 1.0).
	FalsePositiveCost float64
	// FalseNegativeCost weights false negatives (0 uses engine default 1.0).
	FalseNegativeCost float64
	// AbstainCost weights abstentions (0 uses engine default 0.0).
	AbstainCost float64
	// MaxCandidates caps candidate thresholds evaluated (0 uses engine default).
	MaxCandidates uint32
}

// RiskCoveragePoint summarizes selective classification metrics at (TLow, THigh).
type RiskCoveragePoint struct {
	TLow           float64
	THigh          float64
	Coverage       float64
	AbstentionRate float64
	SelectiveRisk  float64
	WeightedCost   float64
	AcceptedCount  uint64
	AbstainedCount uint64
	FalsePositives uint64
	FalseNegatives uint64
}

// DualThresholdSolution is returned by SolveDualThreshold.
type DualThresholdSolution struct {
	TLow     float64
	THigh    float64
	Selected RiskCoveragePoint
	Frontier []RiskCoveragePoint
}

// DecisionOutcome is the per-sample decision from EvalDualThreshold.
type DecisionOutcome uint8

const (
	OutcomeNegative DecisionOutcome = 0
	OutcomeAbstain  DecisionOutcome = 1
	OutcomePositive DecisionOutcome = 2
)

// DualThresholdEval is returned by EvalDualThreshold.
type DualThresholdEval struct {
	// Point is non-nil when binary labels were supplied to EvalDualThreshold.
	Point    *RiskCoveragePoint
	Outcomes []DecisionOutcome
}

// SolveDualThreshold selects optimal (t_low, t_high) abstention thresholds and
// returns the Pareto risk-coverage frontier.
func SolveDualThreshold(ctx context.Context, probs []float32, labels []uint32, obj DualThresholdObjective) (DualThresholdSolution, error) {
	rec := new(record).
		f32s(tagProbs, probs).
		u32s(tagLabelsU32, labels)
	if obj.MaxSelectiveRisk != 0 {
		rec.f64(tagMaxSelectiveRisk, obj.MaxSelectiveRisk)
	}
	if obj.MinCoverage != 0 {
		rec.f64(tagMinCoverage, obj.MinCoverage)
	}
	if obj.FalsePositiveCost != 0 {
		rec.f64(tagFPCost, obj.FalsePositiveCost)
	}
	if obj.FalseNegativeCost != 0 {
		rec.f64(tagFNCost, obj.FalseNegativeCost)
	}
	if obj.AbstainCost != 0 {
		rec.f64(tagAbstainCost, obj.AbstainCost)
	}
	if obj.MaxCandidates != 0 {
		rec.u32(tagMaxCandidates, obj.MaxCandidates)
	}
	out, err := callEngine(ctx, opThresholdSolve, rec.bytes(nil))
	if err != nil {
		return DualThresholdSolution{}, err
	}
	const pointBytes = 80
	const minBytes = 16 + pointBytes + 4
	if len(out) < minBytes {
		return DualThresholdSolution{}, fmt.Errorf("ojas: threshold solve: short response (%d bytes)", len(out))
	}
	tLow := math.Float64frombits(binary.LittleEndian.Uint64(out[0:8]))
	tHigh := math.Float64frombits(binary.LittleEndian.Uint64(out[8:16]))
	selected := decodeRiskCoveragePoint(out[16 : 16+pointBytes])
	frontierLen := int(binary.LittleEndian.Uint32(out[16+pointBytes : minBytes]))
	if len(out) != minBytes+frontierLen*pointBytes {
		return DualThresholdSolution{}, fmt.Errorf("ojas: threshold solve: length %d disagrees with %d frontier points", len(out), frontierLen)
	}
	frontier := make([]RiskCoveragePoint, frontierLen)
	off := minBytes
	for i := range frontier {
		frontier[i] = decodeRiskCoveragePoint(out[off : off+pointBytes])
		off += pointBytes
	}
	return DualThresholdSolution{
		TLow:     tLow,
		THigh:    tHigh,
		Selected: selected,
		Frontier: frontier,
	}, nil
}

// EvalDualThreshold classifies probabilities against (tLow, tHigh). When
// labels is non-empty, it also computes the RiskCoveragePoint metrics.
func EvalDualThreshold(ctx context.Context, probs []float32, tLow, tHigh float64, labels []uint32, fpCost, fnCost, abstainCost float64) (DualThresholdEval, error) {
	rec := new(record).
		f32s(tagProbs, probs).
		f64(tagTLow, tLow).
		f64(tagTHigh, tHigh)
	if len(labels) > 0 {
		rec.u32s(tagLabelsU32, labels)
	}
	if fpCost != 0 {
		rec.f64(tagFPCost, fpCost)
	}
	if fnCost != 0 {
		rec.f64(tagFNCost, fnCost)
	}
	if abstainCost != 0 {
		rec.f64(tagAbstainCost, abstainCost)
	}
	out, err := callEngine(ctx, opThresholdEval, rec.bytes(nil))
	if err != nil {
		return DualThresholdEval{}, err
	}
	if len(out) < 5 {
		return DualThresholdEval{}, fmt.Errorf("ojas: threshold eval: short response (%d bytes)", len(out))
	}
	off := 1
	var pt *RiskCoveragePoint
	if out[0] == 1 {
		const pointBytes = 80
		if len(out) < 1+pointBytes+4 {
			return DualThresholdEval{}, fmt.Errorf("ojas: threshold eval: short point response (%d bytes)", len(out))
		}
		p := decodeRiskCoveragePoint(out[off : off+pointBytes])
		pt = &p
		off += pointBytes
	} else if out[0] != 0 {
		return DualThresholdEval{}, fmt.Errorf("ojas: threshold eval: invalid has_point byte %d", out[0])
	}
	n := int(binary.LittleEndian.Uint32(out[off : off+4]))
	off += 4
	if len(out) != off+n {
		return DualThresholdEval{}, fmt.Errorf("ojas: threshold eval: length %d disagrees with %d outcomes", len(out), n)
	}
	outcomes := make([]DecisionOutcome, n)
	for i := 0; i < n; i++ {
		outcomes[i] = DecisionOutcome(out[off+i])
	}
	return DualThresholdEval{
		Point:    pt,
		Outcomes: outcomes,
	}, nil
}

// LoRA target projection bitmask flags for DPOOptions.LoraTargets.
const (
	LoraTargetQ    uint32 = 1 << 0
	LoraTargetK    uint32 = 1 << 1
	LoraTargetV    uint32 = 1 << 2
	LoraTargetO    uint32 = 1 << 3
	LoraTargetGate uint32 = 1 << 4
	LoraTargetUp   uint32 = 1 << 5
	LoraTargetDown uint32 = 1 << 6
)

// DPOOptions configures OpenDPO on an existing GPT session.
type DPOOptions struct {
	// LoraEnabled attaches LoRA adapters and uses zero-copy frozen base
	// reference forward passes when true. When false, full-parameter DPO runs
	// against a frozen reference snapshot.
	LoraEnabled bool
	LoraRank    uint32
	LoraAlpha   float32
	LoraDropout float32
	// LoraTargets is a bitmask of LoraTarget* flags (0 defaults to Q+V).
	LoraTargets uint32
	// Beta is the DPO inverse temperature (0 uses engine default 0.1).
	Beta float64
	// LR is the AdamW learning rate (0 uses engine default 1e-4).
	LR float64
	// WeightDecay is the AdamW weight decay (0 uses engine default 0.0).
	WeightDecay float64
	// GradClip is the global L2 gradient norm clip (0 disables clipping).
	GradClip float32
	// Seed is the PRNG seed for LoRA adapter initialization.
	Seed uint64
}

// DPOStepResult is returned by DPOStep.
type DPOStepResult struct {
	Step               uint64
	Loss               float64
	MeanMargin         float64
	MeanRewardChosen   float64
	MeanRewardRejected float64
	RewardAccuracy     float64
	GradNorm           float64
	RefForwardPasses   uint64
}

// OpenDPO attaches a Direct Preference Optimization trainer to an existing GPT
// session id.
func OpenDPO(ctx context.Context, id uint64, opts DPOOptions) error {
	prefix := binary.LittleEndian.AppendUint64(nil, id)
	rec := new(record)
	if opts.LoraEnabled {
		rec.u32(tagLoraEnabled, 1)
	} else {
		rec.u32(tagLoraEnabled, 0)
	}
	if opts.LoraRank != 0 {
		rec.u32(tagLoraRank, opts.LoraRank)
	}
	if opts.LoraAlpha != 0 {
		rec.f32(tagLoraAlpha, opts.LoraAlpha)
	}
	if opts.LoraDropout != 0 {
		rec.f32(tagLoraDropout, opts.LoraDropout)
	}
	if opts.LoraTargets != 0 {
		rec.u32(tagLoraTargets, opts.LoraTargets)
	}
	if opts.Beta != 0 {
		rec.f64(tagDPOBeta, opts.Beta)
	}
	if opts.LR != 0 {
		rec.f64(tagLR, opts.LR)
	}
	if opts.WeightDecay != 0 {
		rec.f64(tagWeightDecay, opts.WeightDecay)
	}
	if opts.GradClip != 0 {
		rec.f32(tagGradClip, opts.GradClip)
	}
	if opts.Seed != 0 {
		rec.u64(tagSeed, opts.Seed)
	}
	_, err := callEngine(ctx, opDPOOpen, rec.bytes(prefix))
	return err
}

// DPOStep executes one DPO preference optimization step on a single
// (chosen, rejected) token sequence pair with promptLen shared prefix tokens.
// lr overrides the step learning rate when > 0.
func DPOStep(ctx context.Context, id uint64, chosen, rejected []uint32, promptLen uint32, lr float64) (DPOStepResult, error) {
	prefix := binary.LittleEndian.AppendUint64(nil, id)
	rec := new(record).
		u32s(tagChosen, chosen).
		u32s(tagRejected, rejected)
	if promptLen != 0 {
		rec.u32(tagPromptLen, promptLen)
	}
	if lr != 0 {
		rec.f64(tagLR, lr)
	}
	out, err := callEngine(ctx, opDPOStep, rec.bytes(prefix))
	if err != nil {
		return DPOStepResult{}, err
	}
	if len(out) != 64 {
		return DPOStepResult{}, fmt.Errorf("ojas: dpo step: short response (%d bytes)", len(out))
	}
	return DPOStepResult{
		Step:               binary.LittleEndian.Uint64(out[0:8]),
		Loss:               math.Float64frombits(binary.LittleEndian.Uint64(out[8:16])),
		MeanMargin:         math.Float64frombits(binary.LittleEndian.Uint64(out[16:24])),
		MeanRewardChosen:   math.Float64frombits(binary.LittleEndian.Uint64(out[24:32])),
		MeanRewardRejected: math.Float64frombits(binary.LittleEndian.Uint64(out[32:40])),
		RewardAccuracy:     math.Float64frombits(binary.LittleEndian.Uint64(out[40:48])),
		GradNorm:           math.Float64frombits(binary.LittleEndian.Uint64(out[48:56])),
		RefForwardPasses:   binary.LittleEndian.Uint64(out[56:64]),
	}, nil
}

func decodeFloat32Slice(out []byte, want int, opName string) ([]float32, error) {
	if len(out) != 4*want {
		return nil, fmt.Errorf("ojas: %s: got %d bytes, want %d", opName, len(out), 4*want)
	}
	res := make([]float32, want)
	for i := range res {
		res[i] = math.Float32frombits(binary.LittleEndian.Uint32(out[4*i : 4*i+4]))
	}
	return res, nil
}

func decodeRiskCoveragePoint(b []byte) RiskCoveragePoint {
	return RiskCoveragePoint{
		TLow:           math.Float64frombits(binary.LittleEndian.Uint64(b[0:8])),
		THigh:          math.Float64frombits(binary.LittleEndian.Uint64(b[8:16])),
		Coverage:       math.Float64frombits(binary.LittleEndian.Uint64(b[16:24])),
		AbstentionRate: math.Float64frombits(binary.LittleEndian.Uint64(b[24:32])),
		SelectiveRisk:  math.Float64frombits(binary.LittleEndian.Uint64(b[32:40])),
		WeightedCost:   math.Float64frombits(binary.LittleEndian.Uint64(b[40:48])),
		AcceptedCount:  binary.LittleEndian.Uint64(b[48:56]),
		AbstainedCount: binary.LittleEndian.Uint64(b[56:64]),
		FalsePositives: binary.LittleEndian.Uint64(b[64:72]),
		FalseNegatives: binary.LittleEndian.Uint64(b[72:80]),
	}
}
