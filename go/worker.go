package ojas

import (
	"fmt"
	"os"
	"time"

	"github.com/bharathvbcr/gusset"
	"github.com/bharathvbcr/gusset/ipc"
)

// EnvModelRoot is inherited by supervised ojas worker processes so each fresh
// worker generation configures SetModelRoot before serving requests.
const EnvModelRoot = "OJAS_MODEL_ROOT"

// WorkerOptions configures an out-of-process ojas-gusset-engine worker served
// via ServeWorker.
type WorkerOptions struct {
	// PoolSize is the in-worker gusset pool size. Zero defaults to 1.
	PoolSize int
	// BufferBudget is the in-worker gusset Buffer budget. Zero uses
	// defaultBufferBudget (64 MiB); negative means unlimited.
	BufferBudget int64
	// TelemetryInterval is how often host heap, Metal VRAM, wgpu residency,
	// and parked drop counts are streamed over the dedicated control pipe.
	// Zero uses ipc's default interval (200ms).
	TelemetryInterval time.Duration
	// ModelRoot sets the worker's model root directory before serving.
	// Empty falls back to os.Getenv(EnvModelRoot).
	ModelRoot string
}

// ServeWorker hosts ojas-gusset-engine inside a child process started by
// gusset/ipc. It reads requests from stdin, writes responses to ProtocolOut,
// transfers large tensors via shared memory (ShmDir), and streams periodic
// memory telemetry (gusset::Counting, MetalMemory, WgpuMemory, DropStats) over
// the dedicated ControlOut pipe.
func ServeWorker(opts WorkerOptions) error {
	if opts.PoolSize <= 0 {
		opts.PoolSize = 1
	}
	if opts.PoolSize > gusset.MaxPoolSize {
		return fmt.Errorf("ojas: worker pool size %d outside 1..=%d", opts.PoolSize, gusset.MaxPoolSize)
	}
	budget := opts.BufferBudget
	if budget == 0 {
		budget = defaultBufferBudget
	} else if budget < 0 {
		budget = 0
	}

	if err := engineInit(); err != nil {
		return fmt.Errorf("ojas: worker engine init: %w", err)
	}
	root := opts.ModelRoot
	if root == "" {
		root = os.Getenv(EnvModelRoot)
	}
	if root != "" {
		if err := setRoot(root); err != nil {
			return fmt.Errorf("ojas: worker set model root: %w", err)
		}
	}

	protoOut, err := ipc.ProtocolOut()
	if err != nil {
		return err
	}
	defer func() { _ = protoOut.Close() }()

	ctrlOut, err := ipc.ControlOut()
	if err != nil {
		return err
	}
	if ctrlOut != nil {
		defer func() { _ = ctrlOut.Close() }()
	}

	h, err := openHandleHook(
		gusset.WithPoolSize(opts.PoolSize),
		gusset.WithBufferBudget(budget),
	)
	if err != nil {
		return fmt.Errorf("ojas: worker open gusset handle: %w", err)
	}
	defer func() {
		engineReset()
		_ = h.Close()
	}()

	return ipc.ServeWithOptions(os.Stdin, protoOut, h, opts.PoolSize, ipc.ServeOptions{
		ControlOut:        ctrlOut,
		Telemetry:         localMemoryTelemetry,
		TelemetryInterval: opts.TelemetryInterval,
		ShmDir:            ipc.ShmDir(),
	})
}
