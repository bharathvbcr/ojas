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

	const bogusABI = ojasABIVersion + 99
	abiVersionFn = func() uint32 { return bogusABI }

	if err := engineInit(); err == nil {
		t.Fatalf("engineInit() succeeded with mismatched ABI %d (expected %d)", bogusABI, ojasABIVersion)
	} else {
		msg := err.Error()
		wantGot := fmt.Sprintf("%d", bogusABI)
		wantExp := fmt.Sprintf("expects %d", ojasABIVersion)
		if !strings.Contains(msg, "C-ABI version mismatch") ||
			!strings.Contains(msg, wantGot) ||
			!strings.Contains(msg, wantExp) {
			t.Fatalf("unexpected mismatch error: %q", msg)
		}
	}

	// Verify ABI v1 is also refused now that the package requires ABI v2.
	abiVersionFn = func() uint32 { return 1 }
	if err := engineInit(); err == nil {
		t.Fatalf("engineInit() succeeded with stale ABI 1 (expected %d)", ojasABIVersion)
	} else if !strings.Contains(err.Error(), "C-ABI version mismatch") {
		t.Fatalf("unexpected ABI 1 mismatch error: %v", err)
	}
	abiVersionFn = func() uint32 { return bogusABI }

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
