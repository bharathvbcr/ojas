package ojas

import (
	"context"
	"fmt"
	"strings"
	"testing"
)

func TestABIVersionMatches(t *testing.T) {
	if got := abiVersionFn(); got != ojasABIVersion {
		t.Fatalf("ojas_abi_version() = %d, want %d", got, ojasABIVersion)
	}
	if err := engineInit(); err != nil {
		t.Fatalf("engineInit() failed with matching ABI %d: %v", ojasABIVersion, err)
	}
}

func TestABIVersionMismatchRefusedAtInit(t *testing.T) {
	if err := Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
	orig := abiVersionFn
	t.Cleanup(func() {
		abiVersionFn = orig
		_ = Close(context.Background())
	})

	for _, bogusABI := range []uint32{1, ojasABIVersion + 99} {
		abiVersionFn = func() uint32 { return bogusABI }

		if err := engineInit(); err == nil {
			t.Fatalf("engineInit() succeeded with mismatched ABI %d (expected %d)", bogusABI, ojasABIVersion)
		} else {
			msg := err.Error()
			wantGot := fmt.Sprintf("ABI %d", bogusABI)
			wantExpect := fmt.Sprintf("expects %d", ojasABIVersion)
			if !strings.Contains(msg, "C-ABI version mismatch") ||
				!strings.Contains(msg, wantGot) ||
				!strings.Contains(msg, wantExpect) {
				t.Fatalf("unexpected mismatch error: %q", msg)
			}
		}

		// Ensure handle creation also refuses before dispatching any opcode.
		if _, err := ensureHandle(); err == nil {
			t.Fatalf("ensureHandle() succeeded with mismatched ABI %d", bogusABI)
		} else if !strings.Contains(err.Error(), "C-ABI version mismatch") {
			t.Fatalf("ensureHandle() unexpected error: %v", err)
		}
		handleMu.Lock()
		h := handle
		handleMu.Unlock()
		if h != nil {
			t.Fatalf("expected nil handle after ABI mismatch, got %v", h)
		}
	}
}
