package ojas

import (
	"context"
	"errors"
	"slices"
	"testing"
)

func newStreamTestModel(t *testing.T, seed uint64) uint64 {
	t.Helper()
	t.Cleanup(func() {
		_ = Close(context.Background())
	})
	spec := ModelSpec{
		Vocab:    32,
		NEmbd:    16,
		NLayer:   1,
		NHead:    2,
		NKVHead:  2,
		HeadDim:  8,
		Hidden:   32,
		MaxSeq:   32,
		RopeBase: 10000,
		RMSEps:   1e-5,
	}
	id, err := NewModel(context.Background(), spec, seed, LoadOptions{
		Device:      DeviceCPU,
		BudgetBytes: 16 << 20,
	})
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	return id
}

func TestGenerateStream_MatchesGenerateIDs(t *testing.T) {
	ctx := context.Background()
	id := newStreamTestModel(t, 7)

	prompt := []uint32{1, 2, 3}
	cases := []struct {
		name string
		opts SampleOptions
	}{
		{
			name: "greedy",
			opts: SampleOptions{Temperature: 0, Seed: 11, MaxNewTokens: 8},
		},
		{
			name: "sampled_topk_topp",
			opts: SampleOptions{Temperature: 0.8, TopK: 5, TopP: 0.9, Seed: 99, MaxNewTokens: 8},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := ResetDecoder(ctx, id); err != nil {
				t.Fatalf("ResetDecoder: %v", err)
			}
			want, err := GenerateIDs(ctx, id, prompt, tc.opts)
			if err != nil {
				t.Fatalf("GenerateIDs: %v", err)
			}
			var got []uint32
			if err := GenerateStream(ctx, id, prompt, tc.opts, func(tok uint32) error {
				got = append(got, tok)
				return nil
			}); err != nil {
				t.Fatalf("GenerateStream: %v", err)
			}
			if !slices.Equal(got, want) {
				t.Fatalf("streamed = %v, GenerateIDs = %v", got, want)
			}
			n, err := DecoderLen(ctx, id)
			if err != nil {
				t.Fatalf("DecoderLen: %v", err)
			}
			wantLen := uint64(len(prompt) + len(got) - 1)
			if n != wantLen {
				t.Fatalf("DecoderLen = %d, want %d", n, wantLen)
			}
		})
	}
}

func TestGenerateStream_MultiTurnKVCacheReuseAndTruncateReset(t *testing.T) {
	ctx := context.Background()
	id := newStreamTestModel(t, 13)

	prompt := []uint32{1, 4}
	// Reference: 6 greedy tokens in one turn.
	wantAll, err := GenerateIDs(ctx, id, prompt, SampleOptions{
		Temperature:  0,
		Seed:         1,
		MaxNewTokens: 6,
	})
	if err != nil {
		t.Fatalf("GenerateIDs: %v", err)
	}
	if len(wantAll) != 6 {
		t.Fatalf("want 6 tokens, got %d", len(wantAll))
	}

	// Turn 1: 3 tokens from prompt.
	var turn1 []uint32
	if err := GenerateStream(ctx, id, prompt, SampleOptions{
		Temperature:  0,
		Seed:         1,
		MaxNewTokens: 3,
	}, func(tok uint32) error {
		turn1 = append(turn1, tok)
		return nil
	}); err != nil {
		t.Fatalf("turn 1: %v", err)
	}
	if !slices.Equal(turn1, wantAll[:3]) {
		t.Fatalf("turn1 = %v, want %v", turn1, wantAll[:3])
	}

	// KV cache should hold prompt (2) + first 2 emitted tokens = 4 positions.
	n, err := DecoderLen(ctx, id)
	if err != nil {
		t.Fatalf("DecoderLen after turn 1: %v", err)
	}
	if n != 4 {
		t.Fatalf("DecoderLen after turn 1 = %d, want 4", n)
	}

	// Turn 2: feed only the last uncached token from turn 1 and generate 3 more.
	var turn2 []uint32
	if err := GenerateStream(ctx, id, []uint32{turn1[2]}, SampleOptions{
		Temperature:  0,
		Seed:         1,
		MaxNewTokens: 3,
	}, func(tok uint32) error {
		turn2 = append(turn2, tok)
		return nil
	}); err != nil {
		t.Fatalf("turn 2: %v", err)
	}
	if !slices.Equal(turn2, wantAll[3:]) {
		t.Fatalf("turn2 = %v, want %v (KV cache was not reused)", turn2, wantAll[3:])
	}

	// Truncate back to position 4 and replay turn 2: must match identically.
	if err := TruncateDecoder(ctx, id, 4); err != nil {
		t.Fatalf("TruncateDecoder(4): %v", err)
	}
	n, err = DecoderLen(ctx, id)
	if err != nil || n != 4 {
		t.Fatalf("DecoderLen after truncate = %d, %v; want 4", n, err)
	}
	var turn2Replay []uint32
	if err := GenerateStream(ctx, id, []uint32{turn1[2]}, SampleOptions{
		Temperature:  0,
		Seed:         1,
		MaxNewTokens: 3,
	}, func(tok uint32) error {
		turn2Replay = append(turn2Replay, tok)
		return nil
	}); err != nil {
		t.Fatalf("turn 2 replay: %v", err)
	}
	if !slices.Equal(turn2Replay, wantAll[3:]) {
		t.Fatalf("turn2Replay = %v, want %v", turn2Replay, wantAll[3:])
	}

	// Reset clears KV cache back to 0.
	if err := ResetDecoder(ctx, id); err != nil {
		t.Fatalf("ResetDecoder: %v", err)
	}
	n, err = DecoderLen(ctx, id)
	if err != nil || n != 0 {
		t.Fatalf("DecoderLen after reset = %d, %v; want 0", n, err)
	}
}

func TestGenerateStream_EarlyStopAndCustomError(t *testing.T) {
	ctx := context.Background()
	id := newStreamTestModel(t, 21)

	// ErrStop cleanly stops generation and returns nil.
	var got []uint32
	err := GenerateStream(ctx, id, []uint32{1, 2}, SampleOptions{
		Temperature:  0,
		MaxNewTokens: 16,
	}, func(tok uint32) error {
		got = append(got, tok)
		if len(got) == 2 {
			return ErrStop
		}
		return nil
	})
	if err != nil {
		t.Fatalf("ErrStop returned err = %v, want nil", err)
	}
	if len(got) != 2 {
		t.Fatalf("got %d tokens, want 2", len(got))
	}

	// Custom callback error stops generation and returns that error.
	if err := ResetDecoder(ctx, id); err != nil {
		t.Fatalf("ResetDecoder: %v", err)
	}
	boom := errors.New("caller aborted")
	got = nil
	err = GenerateStream(ctx, id, []uint32{1, 2}, SampleOptions{
		Temperature:  0,
		MaxNewTokens: 16,
	}, func(tok uint32) error {
		got = append(got, tok)
		if len(got) == 3 {
			return boom
		}
		return nil
	})
	if !errors.Is(err, boom) {
		t.Fatalf("custom error returned %v, want %v", err, boom)
	}
	if len(got) != 3 {
		t.Fatalf("got %d tokens, want 3", len(got))
	}

	// Session remains healthy after early stop.
	if err := ResetDecoder(ctx, id); err != nil {
		t.Fatalf("post-stop ResetDecoder: %v", err)
	}
}

func TestGenerateStream_ContextCancel(t *testing.T) {
	id := newStreamTestModel(t, 31)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var got []uint32
	err := GenerateStream(ctx, id, []uint32{1, 2}, SampleOptions{
		Temperature:  0,
		MaxNewTokens: 20,
	}, func(tok uint32) error {
		got = append(got, tok)
		if len(got) == 2 {
			cancel()
		}
		return nil
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled stream err = %v, want context.Canceled", err)
	}
	if len(got) < 2 || len(got) >= 20 {
		t.Fatalf("got %d tokens, expected early stop after cancel", len(got))
	}

	// Session remains healthy after context cancellation.
	if err := ResetDecoder(context.Background(), id); err != nil {
		t.Fatalf("post-cancel ResetDecoder: %v", err)
	}
}

func TestGenerateStream_ReentrantOpReturnsErrBusy(t *testing.T) {
	ctx := context.Background()
	id := newStreamTestModel(t, 41)

	var busyErr error
	checked := false
	err := GenerateStream(ctx, id, []uint32{1, 2}, SampleOptions{
		Temperature:  0,
		MaxNewTokens: 12,
	}, func(tok uint32) error {
		if !checked {
			checked = true
			// ModelState is locked by the active GenerateStream worker; a
			// re-entrant op on the same id must fail with ErrBusy instead of
			// deadlocking.
			_, busyErr = DecoderLen(ctx, id)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("GenerateStream: %v", err)
	}
	if !errors.Is(busyErr, ErrBusy) {
		t.Fatalf("re-entrant DecoderLen err = %v, want ErrBusy", busyErr)
	}
}
