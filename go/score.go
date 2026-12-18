package ojas

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// ScoreMode selects what Score and DecoderScore return.
type ScoreMode uint32

const (
	// ScoreLogits returns selected or full logits.
	ScoreLogits ScoreMode = 0
	// ScoreLogProbs returns token log-probabilities (log_softmax of logits).
	ScoreLogProbs ScoreMode = 1
	// ScorePooled returns pooled scores across the sequence dimension.
	ScorePooled ScoreMode = 2
)

// PoolMode selects how ScorePooled reduces the sequence dimension.
type PoolMode uint32

const (
	// PoolLast selects the last sequence position.
	PoolLast PoolMode = 0
	// PoolMean averages across the sequence dimension.
	PoolMean PoolMode = 1
	// PoolSum sums across the sequence dimension.
	PoolSum PoolMode = 2
)

// ScoreOptions configures a Score or DecoderScore call.
type ScoreOptions struct {
	// Prompt holds flattened [Batch, Seq] token IDs (required).
	Prompt []uint32
	// Batch is the batch size for Score (defaults to 1 when 0).
	// DecoderScore always runs with batch size 1.
	Batch uint32
	// CandidateTokens optionally restricts output columns to these vocab IDs.
	CandidateTokens []uint32
	// Targets optionally selects one target token ID per position
	// (length Batch*Seq) for ScoreLogProbs or ScorePooled.
	Targets []uint32
	// AttnMask and MaskShape optionally supply a 4D additive attention bias
	// shaped [mb, mh, tq, tk] (finite f32s; 0 attends, large negative masks).
	AttnMask  []float32
	MaskShape []uint32
	// PoolMode selects sequence reduction for ScorePooled (default PoolMean).
	PoolMode *PoolMode
	// KeepKV controls whether DecoderScore appends the scored tokens into the
	// open decoder's KV cache (default true when nil). Set to false to score
	// candidate branches against a shared cached prefix without advancing len.
	KeepKV *bool
}

// ScoreResult is the typed output of Score or DecoderScore.
type ScoreResult struct {
	// Rows and Cols are the logical 2D dimensions of Values (len == Rows*Cols).
	Rows uint32
	Cols uint32
	// Values holds the row-major f32 scores.
	Values []float32
	// KVLen is the open decoder's KV-cache length after DecoderScore (0 for Score).
	KVLen uint32
}

func (o ScoreOptions) put(r *record, includeBatch, includeKeepKV bool) {
	r.u32s(tagPrompt, o.Prompt)
	if includeBatch && o.Batch != 0 {
		r.u32(tagBatch, o.Batch)
	}
	if len(o.CandidateTokens) > 0 {
		r.u32s(tagCandidateTokens, o.CandidateTokens)
	}
	if len(o.Targets) > 0 {
		r.u32s(tagTargets, o.Targets)
	}
	if len(o.AttnMask) > 0 || len(o.MaskShape) > 0 {
		r.f32s(tagAttnMask, o.AttnMask)
		r.u32s(tagMaskShape, o.MaskShape)
	}
	if o.PoolMode != nil {
		r.u32(tagPoolMode, uint32(*o.PoolMode))
	}
	if includeKeepKV && o.KeepKV != nil {
		if *o.KeepKV {
			r.u32(tagKeepKV, 1)
		} else {
			r.u32(tagKeepKV, 0)
		}
	}
}

func decodeScorePayload(out []byte, withKVLen bool) (ScoreResult, error) {
	hdr := 12
	if withKVLen {
		hdr = 16
	}
	if len(out) < hdr {
		return ScoreResult{}, fmt.Errorf("ojas: score: short result (%d bytes)", len(out))
	}
	off := 0
	var kvLen uint32
	if withKVLen {
		kvLen = binary.LittleEndian.Uint32(out[0:4])
		off = 4
	}
	count := binary.LittleEndian.Uint32(out[off : off+4])
	rows := binary.LittleEndian.Uint32(out[off+4 : off+8])
	cols := binary.LittleEndian.Uint32(out[off+8 : off+12])
	body := out[hdr:]
	if len(body) != int(count)*4 {
		return ScoreResult{}, fmt.Errorf("ojas: score: %d value bytes for count %d", len(body), count)
	}
	vals := make([]float32, count)
	for i := range vals {
		vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(body[i*4 : (i+1)*4]))
	}
	return ScoreResult{
		Rows:   rows,
		Cols:   cols,
		Values: vals,
		KVLen:  kvLen,
	}, nil
}

// Score runs a forward scoring pass on session id and returns selected logits,
// token log-probabilities, or pooled scores with optional 4D attention masks.
func Score(ctx context.Context, id uint64, mode ScoreMode, opts ScoreOptions) (ScoreResult, error) {
	if ctx == nil {
		return ScoreResult{}, errors.New("ojas: nil context")
	}
	prefix := binary.LittleEndian.AppendUint64(nil, id)
	prefix = binary.LittleEndian.AppendUint32(prefix, uint32(mode))
	r := new(record)
	opts.put(r, true, false)
	out, err := callEngine(ctx, opScore, r.bytes(prefix))
	if err != nil {
		return ScoreResult{}, err
	}
	return decodeScorePayload(out, false)
}

// DecoderScore runs a scoring step on session id's open persistent decoder,
// reusing its cached KV prefix and optionally applying a 4D branched attention
// mask. When opts.KeepKV is false, the decoder's KV length stays at the prefix
// length so multiple candidate branches can be scored against the same prefix.
func DecoderScore(ctx context.Context, id uint64, mode ScoreMode, opts ScoreOptions) (ScoreResult, error) {
	if ctx == nil {
		return ScoreResult{}, errors.New("ojas: nil context")
	}
	var stepMode uint32
	switch mode {
	case ScoreLogits:
		stepMode = decoderScoreLogits
	case ScoreLogProbs:
		stepMode = decoderScoreLogProbs
	case ScorePooled:
		stepMode = decoderScorePooled
	default:
		return ScoreResult{}, fmt.Errorf("ojas: decoder score: unknown mode %d", mode)
	}
	prefix := binary.LittleEndian.AppendUint64(nil, id)
	prefix = binary.LittleEndian.AppendUint32(prefix, stepMode)
	r := new(record)
	opts.put(r, false, true)
	out, err := callEngine(ctx, opDecoderStep, r.bytes(prefix))
	if err != nil {
		return ScoreResult{}, err
	}
	return decodeScorePayload(out, true)
}
