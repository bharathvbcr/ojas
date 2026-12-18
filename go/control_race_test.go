package ojas

import (
	"context"
	"errors"
	"sync"
	"testing"
)

func TestControlPlaneCanceledContextPreCheck(t *testing.T) {
	harness(t)
	canceled, cancel := context.WithCancel(context.Background())
	cancel()

	if err := SetModelRoot(canceled, t.TempDir()); !errors.Is(err, context.Canceled) {
		t.Fatalf("SetModelRoot(canceled) = %v, want context.Canceled", err)
	}
	if err := SetPluginRoot(canceled, t.TempDir()); !errors.Is(err, context.Canceled) {
		t.Fatalf("SetPluginRoot(canceled) = %v, want context.Canceled", err)
	}
	if err := SetCUDAPlugin(canceled, "nonexistent.so"); !errors.Is(err, context.Canceled) {
		t.Fatalf("SetCUDAPlugin(canceled) = %v, want context.Canceled", err)
	}
	if err := ClearCUDAPlugin(canceled); !errors.Is(err, context.Canceled) {
		t.Fatalf("ClearCUDAPlugin(canceled) = %v, want context.Canceled", err)
	}
}

func TestControlPlaneConcurrentSettersAndCloseRaceFree(t *testing.T) {
	harness(t)
	dir := t.TempDir()
	ctx := context.Background()

	// Exercise concurrent control-plane setters (both succeeding and failing paths
	// that read lastCError()) alongside Close(). Under `go test -race`, controlMu
	// and callGate must serialize lastCError() reads and drain in-flight setters
	// before Close resets the engine.
	var wg sync.WaitGroup
	for g := 0; g < 6; g++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := 0; i < 40; i++ {
				switch (worker + i) % 5 {
				case 0:
					_ = SetModelRoot(ctx, dir)
				case 1:
					_ = SetPluginRoot(ctx, dir)
				case 2:
					// Intentionally triggers lastCError() on invalid relative traversal.
					err := SetCUDAPlugin(ctx, "../escape.so")
					if err == nil {
						t.Errorf("SetCUDAPlugin(../escape.so) unexpectedly succeeded")
					}
				case 3:
					// Intentionally triggers lastCError() on nonexistent plugin file.
					err := SetCUDAPlugin(ctx, "missing_plugin.so")
					if err == nil {
						t.Errorf("SetCUDAPlugin(missing_plugin.so) unexpectedly succeeded")
					}
				case 4:
					_ = ClearCUDAPlugin(ctx)
				}
			}
		}(g)
	}

	// Interleave Close calls while control setters are active.
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 5; i++ {
			_ = Close(ctx)
		}
	}()

	wg.Wait()

	// Restore valid model root for subsequent tests in the package.
	if err := SetModelRoot(ctx, dir); err != nil {
		t.Fatalf("post-race SetModelRoot: %v", err)
	}
}
