//go:build ojas_default_archive

package ojas

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/bharathvbcr/gusset"
)

// TestDefaultArchiveRejectsOpPanic verifies that a default build of
// ojas-gusset-engine (without --features test-panic-op) omits OP_PANIC (5),
// rejects it with a normal error, and leaves the gusset handle unpoisoned.
func TestDefaultArchiveRejectsOpPanic(t *testing.T) {
	harness(t)
	ctx := context.Background()

	err := poisonHandle(ctx)
	if err == nil {
		t.Fatal("default archive accepted opcode 5 (OP_PANIC)")
	}
	if errors.Is(err, gusset.ErrPanic) || errors.Is(err, gusset.ErrPoisoned) || errors.Is(err, ErrHandlePoisoned) {
		t.Fatalf("default archive panicked or poisoned handle on opcode 5: %v", err)
	}
	if !strings.Contains(err.Error(), "unknown opcode") && !strings.Contains(err.Error(), "not registered") && !strings.Contains(err.Error(), "opcode") {
		t.Logf("opcode 5 error: %v", err)
	}
	if poisoned.Load() {
		t.Fatal("handle was marked poisoned by rejected opcode 5")
	}

	// Normal engine calls still succeed on the unpoisoned handle.
	id, err := load("model.safetensors")
	if err != nil {
		t.Fatalf("load after rejected opcode 5: %v", err)
	}
	if err := Free(ctx, id); err != nil {
		t.Fatalf("free after rejected opcode 5: %v", err)
	}
}
