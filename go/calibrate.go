package ojas

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
)

// CalibrationMethod identifies a post-hoc probability calibration algorithm
// backed by ojas-calibrate.
type CalibrationMethod uint32

const (
	// CalibrateTemperature selects single-parameter temperature scaling.
	CalibrateTemperature CalibrationMethod = 0
	// CalibratePlatt selects affine Platt scaling (sigmoid(slope*z + intercept)).
	CalibratePlatt CalibrationMethod = 1
	// CalibrateIsotonic selects non-parametric isotonic regression (PAVA).
	CalibrateIsotonic CalibrationMethod = 2
)

// BinningStrategy selects how reliability diagram bins are constructed.
type BinningStrategy uint32

const (
	// BinFixedWidth partitions [0, 1] into uniform-width intervals.
	BinFixedWidth BinningStrategy = 0
	// BinEqualMass partitions samples into equal-mass quantile bins.
	BinEqualMass BinningStrategy = 1
)

// DecisionOutcome is the selective-classification decision produced by a
// DualThresholdPolicy.
type DecisionOutcome uint8

const (
	// OutcomeNegative indicates p <= TLow.
	OutcomeNegative DecisionOutcome = 0
	// OutcomeAbstain indicates TLow < p < THigh (deferred / abstained).
	OutcomeAbstain DecisionOutcome = 1
	// OutcomePositive indicates p >= THigh.
	OutcomePositive DecisionOutcome = 2
)

// CalibrateFitOptions holds optional tuning parameters for FitCalibrator.
type CalibrateFitOptions struct {
	// SessionID, when non-zero, attaches the fitted calibrator to that
	// decision session so ScoreCalibratedSession and SaveDecisionCheckpoint
	// can use and persist it.
	SessionID uint64
	// SampleWeights is optional per-sample non-negative weights (used by isotonic).
	SampleWeights []float32
	MaxIter       uint32
	Tol           float64
	L2Reg         float64
	Damping       float64
	// TargetSmoothing controls Platt target smoothing (nil uses default).
	TargetSmoothing *bool
	MinTemp         float64
	MaxTemp         float64
	NumBins         uint32
	BinStrategy     BinningStrategy
}

// CalibratorResult is returned by FitCalibrator.
type CalibratorResult struct {
	Method     CalibrationMethod
	NLLBefore  float32
	NLLAfter   float32
	BrierAfter float32
	ECEAfter   float32
	MCEAfter   float32
	// Params holds method-specific parameters:
	// - CalibrateTemperature: [temperature]
	// - CalibratePlatt: [slope, intercept]
	// - CalibrateIsotonic: [x_knots..., y_knots...]
	Params []float32
}

// CalibrationBin summarizes one bin of a reliability diagram.
type CalibrationBin struct {
	Lower             float64
	Upper             float64
	Count             uint64
	MeanConfidence    float64
	EmpiricalAccuracy float64
	CalibrationGap    float64
}

// CalibrationReport holds calibration quality metrics and reliability bins.
type CalibrationReport struct {
	SampleCount uint64
	ECE         float64
	MCE         float64
	BrierScore  float64
	NLL         float64
	Bins        []CalibrationBin
}

// DualThresholdObjective configures the cost and constraints for
// SolveDualThresholds.
type DualThresholdObjective struct {
	FalsePositiveCost float32 // 0 uses default 1.0
	FalseNegativeCost float32 // 0 uses default 1.0
	AbstainCost       float32
	MinCoverage       *float32
	MaxSelectiveRisk  *float32
	MaxCandidates     uint32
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

// DualThresholdSolution holds the selected operating point and the
// risk-coverage Pareto frontier from SolveDualThresholds.
type DualThresholdSolution struct {
	Selected       RiskCoveragePoint
	ParetoFrontier []RiskCoveragePoint
}

// DualThresholdEvalResult holds per-sample outcomes and optional labeled
// metrics from EvalDualThresholds.
type DualThresholdEvalResult struct {
	Metrics  *RiskCoveragePoint
	Outcomes []DecisionOutcome
}

const riskCoveragePointBytes = 80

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

// FitCalibrator fits a Temperature, Platt, or Isotonic calibrator on validation
// logits and binary labels ({0, 1}). If opts.SessionID is non-zero, the fitted
// calibrator is also attached to that decision session.
func FitCalibrator(
	ctx context.Context,
	method CalibrationMethod,
	logits []float32,
	labels []float32,
	opts CalibrateFitOptions,
) (CalibratorResult, error) {
	r := new(record).
		u32(tagCalMethod, uint32(method)).
		f32s(tagLogits, logits).
		f32s(tagLabels, labels)
	if len(opts.SampleWeights) > 0 {
		r.f32s(tagSampleWeights, opts.SampleWeights)
	}
	if opts.SessionID != 0 {
		r.u64(tagSessionID, opts.SessionID)
	}
	if opts.MaxIter != 0 {
		r.u32(tagCalMaxIter, opts.MaxIter)
	}
	if opts.Tol != 0 {
		r.f64(tagCalTol, opts.Tol)
	}
	if opts.L2Reg != 0 {
		r.f64(tagCalL2Reg, opts.L2Reg)
	}
	if opts.Damping != 0 {
		r.f64(tagCalDamping, opts.Damping)
	}
	if opts.TargetSmoothing != nil {
		if *opts.TargetSmoothing {
			r.u32(tagCalTargetSmoothing, 1)
		} else {
			r.u32(tagCalTargetSmoothing, 0)
		}
	}
	if opts.MinTemp != 0 {
		r.f64(tagCalMinTemp, opts.MinTemp)
	}
	if opts.MaxTemp != 0 {
		r.f64(tagCalMaxTemp, opts.MaxTemp)
	}
	if opts.NumBins != 0 {
		r.u32(tagCalNumBins, opts.NumBins)
	}
	if opts.BinStrategy != 0 {
		r.u32(tagCalBinStrategy, uint32(opts.BinStrategy))
	}

	out, err := callEngine(ctx, opCalibrateFit, r.bytes(nil))
	if err != nil {
		return CalibratorResult{}, err
	}
	if len(out) < 28 {
		return CalibratorResult{}, fmt.Errorf("calibrate fit: short result (%d bytes)", len(out))
	}
	nParams := int(binary.LittleEndian.Uint32(out[24:28]))
	if len(out) != 28+4*nParams {
		return CalibratorResult{}, fmt.Errorf("calibrate fit: length %d disagrees with %d params", len(out), nParams)
	}
	params, err := decodeFloat32s(out[28:], "calibrate fit")
	if err != nil {
		return CalibratorResult{}, err
	}
	return CalibratorResult{
		Method:     CalibrationMethod(binary.LittleEndian.Uint32(out[0:4])),
		NLLBefore:  math.Float32frombits(binary.LittleEndian.Uint32(out[4:8])),
		NLLAfter:   math.Float32frombits(binary.LittleEndian.Uint32(out[8:12])),
		BrierAfter: math.Float32frombits(binary.LittleEndian.Uint32(out[12:16])),
		ECEAfter:   math.Float32frombits(binary.LittleEndian.Uint32(out[16:20])),
		MCEAfter:   math.Float32frombits(binary.LittleEndian.Uint32(out[20:24])),
		Params:     params,
	}, nil
}

// ScoreCalibrated maps raw logits to calibrated probabilities using explicit
// calibrator parameters returned by FitCalibrator.
func ScoreCalibrated(
	ctx context.Context,
	method CalibrationMethod,
	params []float32,
	logits []float32,
) ([]float32, error) {
	r := new(record).
		u32(tagCalMethod, uint32(method)).
		f32s(tagCalParams, params).
		f32s(tagLogits, logits)
	out, err := callEngine(ctx, opCalibrateScore, r.bytes(nil))
	if err != nil {
		return nil, err
	}
	return decodeFloat32s(out, "calibrate score")
}

// ScoreCalibratedSession maps raw logits to calibrated probabilities using the
// calibrator attached to decision session sessionID.
func ScoreCalibratedSession(
	ctx context.Context,
	sessionID uint64,
	logits []float32,
) ([]float32, error) {
	r := new(record).
		u64(tagSessionID, sessionID).
		f32s(tagLogits, logits)
	out, err := callEngine(ctx, opCalibrateScore, r.bytes(nil))
	if err != nil {
		return nil, err
	}
	return decodeFloat32s(out, "calibrate score")
}

// ComputeCalibrationReport computes ECE, MCE, Brier score, NLL, and reliability
// diagram bins for predicted probabilities and binary labels ({0, 1}).
func ComputeCalibrationReport(
	ctx context.Context,
	probs []float32,
	labels []float32,
	numBins uint32,
	strategy BinningStrategy,
) (CalibrationReport, error) {
	r := new(record).
		f32s(tagProbs, probs).
		f32s(tagLabels, labels)
	if numBins != 0 {
		r.u32(tagCalNumBins, numBins)
	}
	if strategy != 0 {
		r.u32(tagCalBinStrategy, uint32(strategy))
	}
	out, err := callEngine(ctx, opCalibrateReport, r.bytes(nil))
	if err != nil {
		return CalibrationReport{}, err
	}
	if len(out) < 44 {
		return CalibrationReport{}, fmt.Errorf("calibrate report: short result (%d bytes)", len(out))
	}
	nBins := int(binary.LittleEndian.Uint32(out[40:44]))
	if len(out) != 44+48*nBins {
		return CalibrationReport{}, fmt.Errorf("calibrate report: length %d disagrees with %d bins", len(out), nBins)
	}
	bins := make([]CalibrationBin, nBins)
	for i := range nBins {
		off := 44 + 48*i
		bins[i] = CalibrationBin{
			Lower:             math.Float64frombits(binary.LittleEndian.Uint64(out[off : off+8])),
			Upper:             math.Float64frombits(binary.LittleEndian.Uint64(out[off+8 : off+16])),
			Count:             binary.LittleEndian.Uint64(out[off+16 : off+24]),
			MeanConfidence:    math.Float64frombits(binary.LittleEndian.Uint64(out[off+24 : off+32])),
			EmpiricalAccuracy: math.Float64frombits(binary.LittleEndian.Uint64(out[off+32 : off+40])),
			CalibrationGap:    math.Float64frombits(binary.LittleEndian.Uint64(out[off+40 : off+48])),
		}
	}
	return CalibrationReport{
		SampleCount: binary.LittleEndian.Uint64(out[0:8]),
		ECE:         math.Float64frombits(binary.LittleEndian.Uint64(out[8:16])),
		MCE:         math.Float64frombits(binary.LittleEndian.Uint64(out[16:24])),
		BrierScore:  math.Float64frombits(binary.LittleEndian.Uint64(out[24:32])),
		NLL:         math.Float64frombits(binary.LittleEndian.Uint64(out[32:40])),
		Bins:        bins,
	}, nil
}

// SolveDualThresholds finds optimal dual thresholds (TLow, THigh) and the
// risk-coverage Pareto frontier for selective binary classification.
func SolveDualThresholds(
	ctx context.Context,
	probs []float32,
	labels []float32,
	obj DualThresholdObjective,
) (DualThresholdSolution, error) {
	r := new(record).
		f32s(tagProbs, probs).
		f32s(tagLabels, labels)
	if obj.FalsePositiveCost != 0 {
		r.f32(tagFPCost, obj.FalsePositiveCost)
	}
	if obj.FalseNegativeCost != 0 {
		r.f32(tagFNCost, obj.FalseNegativeCost)
	}
	if obj.AbstainCost != 0 {
		r.f32(tagAbstainCost, obj.AbstainCost)
	}
	if obj.MinCoverage != nil {
		r.f32(tagMinCoverage, *obj.MinCoverage)
	}
	if obj.MaxSelectiveRisk != nil {
		r.f32(tagMaxSelectiveRisk, *obj.MaxSelectiveRisk)
	}
	if obj.MaxCandidates != 0 {
		r.u32(tagMaxCandidates, obj.MaxCandidates)
	}

	out, err := callEngine(ctx, opThresholdSolve, r.bytes(nil))
	if err != nil {
		return DualThresholdSolution{}, err
	}
	if len(out) < riskCoveragePointBytes+4 {
		return DualThresholdSolution{}, fmt.Errorf("threshold solve: short result (%d bytes)", len(out))
	}
	selected := decodeRiskCoveragePoint(out[:riskCoveragePointBytes])
	nFrontier := int(binary.LittleEndian.Uint32(out[riskCoveragePointBytes : riskCoveragePointBytes+4]))
	want := riskCoveragePointBytes + 4 + nFrontier*riskCoveragePointBytes
	if len(out) != want {
		return DualThresholdSolution{}, fmt.Errorf("threshold solve: length %d disagrees with %d frontier points", len(out), nFrontier)
	}
	frontier := make([]RiskCoveragePoint, nFrontier)
	for i := range nFrontier {
		off := riskCoveragePointBytes + 4 + i*riskCoveragePointBytes
		frontier[i] = decodeRiskCoveragePoint(out[off : off+riskCoveragePointBytes])
	}
	return DualThresholdSolution{
		Selected:       selected,
		ParetoFrontier: frontier,
	}, nil
}

// EvalDualThresholds applies a DualThresholdPolicy (tLow, tHigh) to probs,
// returning per-sample outcomes and, when labels is non-empty, the evaluated
// RiskCoveragePoint under the provided costs.
func EvalDualThresholds(
	ctx context.Context,
	tLow float32,
	tHigh float32,
	probs []float32,
	labels []float32,
	fpCost float32,
	fnCost float32,
	abstainCost float32,
) (DualThresholdEvalResult, error) {
	r := new(record).
		f32(tagTLow, tLow).
		f32(tagTHigh, tHigh).
		f32s(tagProbs, probs)
	if len(labels) > 0 {
		r.f32s(tagLabels, labels)
	}
	if fpCost != 0 {
		r.f32(tagFPCost, fpCost)
	}
	if fnCost != 0 {
		r.f32(tagFNCost, fnCost)
	}
	if abstainCost != 0 {
		r.f32(tagAbstainCost, abstainCost)
	}

	out, err := callEngine(ctx, opThresholdEval, r.bytes(nil))
	if err != nil {
		return DualThresholdEvalResult{}, err
	}
	if len(out) < 5 {
		return DualThresholdEvalResult{}, fmt.Errorf("threshold eval: short result (%d bytes)", len(out))
	}
	off := 1
	var metrics *RiskCoveragePoint
	if out[0] == 1 {
		if len(out) < 1+riskCoveragePointBytes+4 {
			return DualThresholdEvalResult{}, fmt.Errorf("threshold eval: truncated metrics (%d bytes)", len(out))
		}
		pt := decodeRiskCoveragePoint(out[1 : 1+riskCoveragePointBytes])
		metrics = &pt
		off += riskCoveragePointBytes
	} else if out[0] != 0 {
		return DualThresholdEvalResult{}, fmt.Errorf("threshold eval: invalid has_metrics byte %d", out[0])
	}
	nOutcomes := int(binary.LittleEndian.Uint32(out[off : off+4]))
	off += 4
	if len(out) != off+nOutcomes {
		return DualThresholdEvalResult{}, fmt.Errorf("threshold eval: length %d disagrees with %d outcomes", len(out), nOutcomes)
	}
	outcomes := make([]DecisionOutcome, nOutcomes)
	for i := range nOutcomes {
		outcomes[i] = DecisionOutcome(out[off+i])
	}
	return DualThresholdEvalResult{
		Metrics:  metrics,
		Outcomes: outcomes,
	}, nil
}
