package ojas

import (
	"context"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/bharathvbcr/gusset"
)

func TestHandlePoisonedErrorMatchesSentinelsAndHasRecoveryMessage(t *testing.T) {
	dir := harness(t)
	ctx := context.Background()

	id := trainedModel(t, LoadOptions{})
	if err := poisonHandle(ctx); !errors.Is(err, gusset.ErrPanic) {
		t.Fatalf("poisonHandle: got %v, want gusset.ErrPanic", err)
	}

	_, err := TrainStep(ctx, id)
	if err == nil {
		t.Fatal("TrainStep on poisoned handle succeeded")
	}
	if !errors.Is(err, ErrHandlePoisoned) {
		t.Fatalf("errors.Is(err, ErrHandlePoisoned) = false: %v", err)
	}
	if !errors.Is(err, gusset.ErrPoisoned) {
		t.Fatalf("errors.Is(err, gusset.ErrPoisoned) = false: %v", err)
	}
	if errors.Is(err, ErrPoisoned) {
		t.Fatalf("handle poison must not match model-level ErrPoisoned: %v", err)
	}
	msg := err.Error()
	if msg == "" || msg == "gusset error [3]: " {
		t.Fatalf("poisoned error message is empty/unhelpful: %q", msg)
	}
	if !strings.Contains(msg, "Recover") || !strings.Contains(msg, "Close") {
		t.Fatalf("poisoned error message missing recovery guidance: %q", msg)
	}

	if err := Recover(ctx); err != nil {
		t.Fatalf("Recover: %v", err)
	}
	if err := SetModelRoot(ctx, dir); err != nil {
		t.Fatal(err)
	}
}

func TestRecoverClearsPoisonedHandleAndAllowsFreshCalls(t *testing.T) {
	if err := Recover(nil); err == nil || !strings.Contains(err.Error(), "nil context") {
		t.Fatalf("Recover(nil): %v", err)
	}

	dir := harness(t)
	ctx := context.Background()

	id := trainedModel(t, LoadOptions{})
	if err := poisonHandle(ctx); !errors.Is(err, gusset.ErrPanic) {
		t.Fatalf("poisonHandle: %v", err)
	}
	if _, err := LoadModel(ctx, "model.safetensors", LoadOptions{}); !errors.Is(err, ErrHandlePoisoned) {
		t.Fatalf("LoadModel while poisoned: %v", err)
	}

	if err := Recover(ctx); err != nil {
		t.Fatalf("Recover: %v", err)
	}
	if poisoned.Load() {
		t.Fatal("poisoned flag remained true after Recover")
	}
	if err := SetModelRoot(ctx, dir); err != nil {
		t.Fatal(err)
	}
	if err := Free(ctx, id); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Fatalf("pre-panic session survived Recover: %v", err)
	}

	fresh := trainedModel(t, LoadOptions{})
	if _, err := TrainStep(ctx, fresh); err != nil {
		t.Fatalf("TrainStep after Recover: %v", err)
	}
	if err := Free(ctx, fresh); err != nil {
		t.Fatalf("Free after Recover: %v", err)
	}
}

func TestBackgroundDrainWaitsForSiblingAndReclaimsSessionsBeforeClose(t *testing.T) {
	ctx := context.Background()
	if err := Close(ctx); err != nil {
		t.Fatal(err)
	}
	if err := SetPoolSize(2); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		onEngineReset.Store(nil)
		_ = Close(context.Background())
		_ = SetPoolSize(1)
	})

	dir := harness(t)

	// Part 1: Deterministic gate check with a held sibling call.
	id := trainedModel(t, LoadOptions{})

	var resetCount atomic.Int32
	resetCh := make(chan struct{}, 4)
	hook := func() {
		resetCount.Add(1)
		select {
		case resetCh <- struct{}{}:
		default:
		}
	}
	onEngineReset.Store(&hook)

	// Hold an active sibling inside callGate while worker 2 panics.
	if err := calls.enter(); err != nil {
		t.Fatalf("sibling enter: %v", err)
	}
	siblingLeft := false
	defer func() {
		if !siblingLeft {
			calls.leave()
		}
	}()

	if err := poisonHandle(ctx); !errors.Is(err, gusset.ErrPanic) {
		t.Fatalf("poisonHandle: %v", err)
	}

	// While the sibling is still in flight, engineReset must NOT run.
	select {
	case <-resetCh:
		t.Fatal("engineReset ran while a sibling call was still active in callGate")
	case <-time.After(40 * time.Millisecond):
	}
	if got := resetCount.Load(); got != 0 {
		t.Fatalf("resetCount while sibling active = %d, want 0", got)
	}

	// Release the sibling. The background drain must run engineReset automatically
	// before Recover or Close is called.
	calls.leave()
	siblingLeft = true

	select {
	case <-resetCh:
	case <-time.After(5 * time.Second):
		t.Fatal("background drain did not run engineReset after sibling exited")
	}
	if got := resetCount.Load(); got != 1 {
		t.Fatalf("resetCount after sibling exit = %d, want 1", got)
	}

	// Recover should not call engineReset a second time, and the pre-panic
	// session must already be gone from TABLE.sessions.
	if err := Recover(ctx); err != nil {
		t.Fatalf("Recover: %v", err)
	}
	if got := resetCount.Load(); got != 1 {
		t.Fatalf("resetCount after Recover = %d, want 1 (exactly once)", got)
	}
	if err := SetModelRoot(ctx, dir); err != nil {
		t.Fatal(err)
	}
	if err := Free(ctx, id); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Fatalf("session survived background drain: %v", err)
	}

	// Part 2: Real concurrent sibling TrainStepTokens on a 2-worker pool.
	resetCount.Store(0)
	for len(resetCh) > 0 {
		<-resetCh
	}
	id1 := trainedModel(t, LoadOptions{})
	x := [][]uint32{tokenRows(32)}

	stepDone := make(chan error, 1)
	go func() {
		_, err := TrainStepTokens(ctx, id1, testSeq, x, x)
		stepDone <- err
	}()
	// Trigger panic concurrently with the sibling step.
	if err := poisonHandle(ctx); !errors.Is(err, gusset.ErrPanic) {
		t.Fatalf("concurrent poisonHandle: %v", err)
	}
	var stepErr error
	select {
	case stepErr = <-stepDone:
	case <-time.After(30 * time.Second):
		t.Fatal("sibling TrainStepTokens did not return")
	}
	// The sibling must either succeed cleanly or be refused as poisoned/panic —
	// never fail with "unknown model" from a premature engineReset.
	if stepErr != nil && !errors.Is(stepErr, ErrHandlePoisoned) && !errors.Is(stepErr, gusset.ErrPoisoned) && !errors.Is(stepErr, gusset.ErrPanic) {
		t.Fatalf("sibling step failed unexpectedly: %v", stepErr)
	}
	select {
	case <-resetCh:
	case <-time.After(5 * time.Second):
		t.Fatal("background drain did not reclaim sessions after real sibling exited")
	}
	if err := Recover(ctx); err != nil {
		t.Fatalf("Recover after real sibling: %v", err)
	}
	if got := resetCount.Load(); got != 1 {
		t.Fatalf("resetCount after real sibling + Recover = %d, want 1", got)
	}
	if err := SetModelRoot(ctx, dir); err != nil {
		t.Fatal(err)
	}
	if err := Free(ctx, id1); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Fatalf("id1 survived background drain: %v", err)
	}
}

func TestCloseRacingBackgroundDrainResetsExactlyOnce(t *testing.T) {
	ctx := context.Background()
	if err := Close(ctx); err != nil {
		t.Fatal(err)
	}
	if err := SetPoolSize(2); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		onEngineReset.Store(nil)
		_ = Close(context.Background())
		_ = SetPoolSize(1)
	})

	dir := harness(t)

	for i := 0; i < 10; i++ {
		if err := SetModelRoot(ctx, dir); err != nil {
			t.Fatal(err)
		}
		id, err := load("model.safetensors")
		if err != nil {
			t.Fatalf("iter %d load: %v", i, err)
		}

		var resetCount atomic.Int32
		hook := func() {
			resetCount.Add(1)
		}
		onEngineReset.Store(&hook)

		if err := poisonHandle(ctx); !errors.Is(err, gusset.ErrPanic) {
			t.Fatalf("iter %d poisonHandle: %v", i, err)
		}

		// Immediately race Close/Recover against the newly spawned background drain.
		var closeErr error
		if i%2 == 0 {
			closeErr = Close(ctx)
		} else {
			closeErr = Recover(ctx)
		}
		if closeErr != nil {
			t.Fatalf("iter %d close/recover: %v", i, closeErr)
		}

		// Wait briefly for any racing drain goroutine to finish its exit path.
		deadline := time.Now().Add(2 * time.Second)
		for {
			calls.mu.Lock()
			draining := calls.poisonDraining
			calls.mu.Unlock()
			if !draining || time.Now().After(deadline) {
				break
			}
			time.Sleep(time.Millisecond)
		}

		if got := resetCount.Load(); got != 1 {
			t.Fatalf("iter %d: engineReset count = %d, want 1", i, got)
		}
		onEngineReset.Store(nil)

		if err := SetModelRoot(ctx, dir); err != nil {
			t.Fatal(err)
		}
		if err := Free(ctx, id); err == nil || !strings.Contains(err.Error(), "unknown model") {
			t.Fatalf("iter %d: session survived raced close: %v", i, err)
		}
	}
}
