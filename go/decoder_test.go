package ojas

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"
)

// TestDecoderStreamMatchesGenerateIDs verifies that streaming through a
// persistent Decoder delivers token 1 before token 2 computes and emits the
// exact same token sequence as GenerateIDs for greedy, sampled, and stop-token
// configurations.
func TestDecoderStreamMatchesGenerateIDs(t *testing.T) {
	harness(t)
	ctx := context.Background()
	id, err := LoadModel(ctx, "model.safetensors", LoadOptions{Numerics: NumericsExact})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = Free(ctx, id) }()

	prompt := []uint32{3, 1, 4, 1, 5}
	cases := []struct {
		name string
		opts SampleOptions
	}{
		{"greedy", SampleOptions{Temperature: 0, Seed: 0, MaxNewTokens: 8}},
		{"top_k", SampleOptions{Temperature: 0.85, TopK: 10, Seed: 42, MaxNewTokens: 8}},
		{"top_p", SampleOptions{Temperature: 0.9, TopP: 0.9, Seed: 77, MaxNewTokens: 8}},
		{"full", SampleOptions{Temperature: 1.0, Seed: 123, MaxNewTokens: 8}},
	}

	dec, err := OpenDecoder(ctx, id, DecoderOptions{Capacity: 32})
	if err != nil {
		t.Fatal(err)
	}
	if dec.ModelID() != id || dec.Capacity() != 32 {
		t.Fatalf("unexpected decoder metadata: id=%d cap=%d", dec.ModelID(), dec.Capacity())
	}
	defer func() { _ = dec.Close(ctx) }()

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			want, err := GenerateIDs(ctx, id, prompt, tc.opts)
			if err != nil {
				t.Fatal(err)
			}
			if err := dec.Reset(ctx); err != nil {
				t.Fatal(err)
			}
			var got []uint32
			err = dec.Stream(ctx, prompt, tc.opts, func(tok uint32) bool {
				// Token 1 must be delivered immediately after prompt prefill,
				// before token 2 computes (so KV length is still len(prompt)).
				if len(got) == 0 {
					kvLen, lerr := dec.Len(ctx)
					if lerr != nil {
						t.Errorf("Len inside yield: %v", lerr)
						return false
					}
					if kvLen != uint32(len(prompt)) {
						t.Errorf("token 1 delivered at kvLen=%d, want %d (before token 2 computes)", kvLen, len(prompt))
						return false
					}
				}
				got = append(got, tok)
				return true
			})
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("stream %v != GenerateIDs %v", got, want)
			}

			// Stop token ends stream inclusively and matches GenerateIDs.
			stopOpts := tc.opts
			stopOpts.Stop = []uint32{want[3]}
			wantStop, err := GenerateIDs(ctx, id, prompt, stopOpts)
			if err != nil {
				t.Fatal(err)
			}
			if err := dec.Reset(ctx); err != nil {
				t.Fatal(err)
			}
			var gotStop []uint32
			if err := dec.Stream(ctx, prompt, stopOpts, func(tok uint32) bool {
				gotStop = append(gotStop, tok)
				return true
			}); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(gotStop, wantStop) {
				t.Fatalf("stop stream %v != GenerateIDs %v", gotStop, wantStop)
			}
		})
	}
}

// TestDecoderMultiTurnTruncateAndReset verifies multi-turn KV-cache reuse,
// Prefill, Truncate rewind, and Reset on a single open Decoder.
func TestDecoderMultiTurnTruncateAndReset(t *testing.T) {
	harness(t)
	ctx := context.Background()
	id, err := LoadModel(ctx, "model.safetensors", LoadOptions{Numerics: NumericsExact})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = Free(ctx, id) }()

	dec, err := OpenDecoder(ctx, id, DecoderOptions{
		Capacity: 32,
		Sample:   SampleOptions{Temperature: 0, Seed: 0},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dec.Close(ctx) }()

	// Prefill a shared system prefix.
	prefix := []uint32{1, 2, 3}
	if err := dec.Prefill(ctx, prefix); err != nil {
		t.Fatal(err)
	}
	kvLen, err := dec.Len(ctx)
	if err != nil || kvLen != 3 {
		t.Fatalf("Len after Prefill = %d, %v", kvLen, err)
	}

	// Turn 1: append turn 1 tokens without re-prefilling prefix.
	turn1 := []uint32{4, 5}
	t1Tok1, stop, err := dec.Step(ctx, turn1)
	if err != nil || stop {
		t.Fatalf("turn1 step 1: tok=%d stop=%v err=%v", t1Tok1, stop, err)
	}
	kvLen, err = dec.Len(ctx)
	if err != nil || kvLen != 5 {
		t.Fatalf("Len after turn1 step 1 = %d, %v", kvLen, err)
	}
	t1Tok2, _, err := dec.Step(ctx, nil)
	if err != nil {
		t.Fatal(err)
	}
	kvLen, err = dec.Len(ctx)
	if err != nil || kvLen != 6 {
		t.Fatalf("Len after turn1 step 2 = %d, %v", kvLen, err)
	}

	// Verify multi-turn continuation matches a fresh full-context GenerateIDs.
	fullPrompt := append(append([]uint32{}, prefix...), turn1...)
	wantTurn1, err := GenerateIDs(ctx, id, fullPrompt, SampleOptions{Temperature: 0, MaxNewTokens: 2})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual([]uint32{t1Tok1, t1Tok2}, wantTurn1) {
		t.Fatalf("multi-turn %v != full GenerateIDs %v", []uint32{t1Tok1, t1Tok2}, wantTurn1)
	}

	// Truncate back to right after prefix and replay turn 1: must produce the exact same tokens.
	if err := dec.Truncate(ctx, 3); err != nil {
		t.Fatal(err)
	}
	kvLen, err = dec.Len(ctx)
	if err != nil || kvLen != 3 {
		t.Fatalf("Len after Truncate(3) = %d, %v", kvLen, err)
	}
	// Truncate past current len is refused and leaves len unchanged.
	if err := dec.Truncate(ctx, 10); err == nil {
		t.Fatal("Truncate past len succeeded")
	}
	kvLen, err = dec.Len(ctx)
	if err != nil || kvLen != 3 {
		t.Fatalf("Len after failed Truncate = %d, %v", kvLen, err)
	}

	replay1, _, err := dec.Step(ctx, turn1)
	if err != nil {
		t.Fatal(err)
	}
	replay2, _, err := dec.Step(ctx, nil)
	if err != nil {
		t.Fatal(err)
	}
	if replay1 != t1Tok1 || replay2 != t1Tok2 {
		t.Fatalf("replayed after Truncate: [%d %d] != [%d %d]", replay1, replay2, t1Tok1, t1Tok2)
	}

	// Reset clears KV cache to 0.
	if err := dec.Reset(ctx); err != nil {
		t.Fatal(err)
	}
	kvLen, err = dec.Len(ctx)
	if err != nil || kvLen != 0 {
		t.Fatalf("Len after Reset = %d, %v", kvLen, err)
	}
}

// TestDecoderCancelMidStreamLeavesSessionUsable verifies that cancelling ctx
// mid-stream stops generation cleanly and does not poison ModelState.
func TestDecoderCancelMidStreamLeavesSessionUsable(t *testing.T) {
	harness(t)
	ctx := context.Background()
	id, err := LoadModel(ctx, "model.safetensors", LoadOptions{Numerics: NumericsExact})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = Free(ctx, id) }()

	dec, err := OpenDecoder(ctx, id, DecoderOptions{Capacity: 32})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dec.Close(ctx) }()

	streamCtx, cancel := context.WithCancel(ctx)
	var seen []uint32
	err = dec.Stream(streamCtx, []uint32{2, 4, 6}, SampleOptions{Temperature: 0, MaxNewTokens: 10}, func(tok uint32) bool {
		seen = append(seen, tok)
		if len(seen) == 2 {
			cancel()
		}
		return true
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
	if len(seen) != 2 {
		t.Fatalf("expected 2 tokens before cancel, got %d", len(seen))
	}

	// Session and decoder remain usable after cancellation.
	if err := dec.Reset(ctx); err != nil {
		t.Fatalf("Reset after cancel: %v", err)
	}
	tok, _, err := dec.Step(ctx, []uint32{2, 4, 6})
	if err != nil {
		t.Fatalf("Step after cancel: %v", err)
	}
	if tok != seen[0] {
		t.Fatalf("first token after reset %d != %d", tok, seen[0])
	}
}

// TestDecoderInvalidatedByTrainStep verifies that TrainStep invalidates an open
// decoder so stale weights/KV cache are refused, and a new decoder can be opened.
func TestDecoderInvalidatedByTrainStep(t *testing.T) {
	harness(t)
	ctx := context.Background()
	id := trainedModel(t, LoadOptions{Numerics: NumericsExact})
	defer func() { _ = Free(ctx, id) }()

	dec, err := OpenDecoder(ctx, id, DecoderOptions{Capacity: 32})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := dec.Step(ctx, []uint32{1, 2, 3}); err != nil {
		t.Fatal(err)
	}

	if _, err := TrainStep(ctx, id); err != nil {
		t.Fatal(err)
	}

	if _, _, err := dec.Step(ctx, nil); err == nil || !strings.Contains(err.Error(), "invalidated") {
		t.Fatalf("Step after TrainStep = %v, want invalidated error", err)
	}
	if _, err := dec.Len(ctx); err == nil || !strings.Contains(err.Error(), "invalidated") {
		t.Fatalf("Len after TrainStep = %v, want invalidated error", err)
	}
	if err := dec.Close(ctx); err != nil {
		t.Fatalf("Close on invalidated decoder = %v", err)
	}

	// Opening a fresh decoder after TrainStep uses the updated weights cleanly.
	dec2, err := OpenDecoder(ctx, id, DecoderOptions{Capacity: 32})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dec2.Close(ctx) }()
	tok, _, err := dec2.Step(ctx, []uint32{1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}
	want, err := GenerateGreedy(ctx, id, []uint32{1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}
	if tok != want {
		t.Fatalf("fresh decoder token %d != GenerateGreedy %d", tok, want)
	}
}

// TestDecoderVocabCapacityAndBudgetRelease verifies vocab bounds, capacity
// checks leaving KV length unchanged, and budget release on Close and Free.
func TestDecoderVocabCapacityAndBudgetRelease(t *testing.T) {
	harness(t)
	ctx := context.Background()
	id, err := LoadModel(ctx, "model.safetensors", LoadOptions{Numerics: NumericsExact})
	if err != nil {
		t.Fatal(err)
	}

	dec, err := OpenDecoder(ctx, id, DecoderOptions{Capacity: 4})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := dec.Step(ctx, []uint32{1, 2}); err != nil {
		t.Fatal(err)
	}

	// Out-of-vocab token is refused and leaves Len unchanged.
	if _, _, err := dec.Step(ctx, []uint32{testVocab}); err == nil {
		t.Fatal("out-of-vocab step succeeded")
	}
	kvLen, err := dec.Len(ctx)
	if err != nil || kvLen != 2 {
		t.Fatalf("Len after vocab error = %d, %v", kvLen, err)
	}

	// Exceeding capacity returns ErrCapacity and leaves Len unchanged.
	if _, _, err := dec.Step(ctx, []uint32{1, 2, 3}); !errors.Is(err, ErrCapacity) {
		t.Fatalf("overflow step err = %v, want ErrCapacity", err)
	}
	kvLen, err = dec.Len(ctx)
	if err != nil || kvLen != 2 {
		t.Fatalf("Len after capacity error = %d, %v", kvLen, err)
	}

	// Close and Free release all charges so SetMemoryCeiling succeeds.
	if err := dec.Close(ctx); err != nil {
		t.Fatal(err)
	}
	if err := Free(ctx, id); err != nil {
		t.Fatal(err)
	}
	if err := SetMemoryCeiling(ctx, DefaultMemoryCeiling); err != nil {
		t.Fatalf("SetMemoryCeiling after Free = %v (memory still charged)", err)
	}
}
