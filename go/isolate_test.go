package ojas

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"testing"
	"time"

	"github.com/bharathvbcr/gusset"
	"github.com/bharathvbcr/gusset/ipc"
)

const (
	testIPCWorkerEnv     = "OJAS_TEST_IPC_WORKER"
	testIPCDiagnosticEnv = "OJAS_TEST_IPC_DIAGNOSTIC"
)

func TestMain(m *testing.M) {
	if os.Getenv(testIPCWorkerEnv) == "1" {
		if os.Getenv(testIPCDiagnosticEnv) == "1" {
			openHandleHook = func(opts ...gusset.Option) (*gusset.Handle, error) {
				return gusset.Open(append(opts, gusset.WithDiagnosticEngine())...)
			}
		}
		err := ServeWorker(WorkerOptions{
			PoolSize:          1,
			TelemetryInterval: 30 * time.Millisecond,
		})
		if err != nil {
			fmt.Fprintln(os.Stderr, "ojas test worker:", err)
			os.Exit(1)
		}
		os.Exit(0)
	}
	os.Exit(m.Run())
}

func testWorkerFactory(extraEnv ...string) ipc.Factory {
	return func() (*exec.Cmd, error) {
		cmd := exec.Command(os.Args[0])
		cmd.Env = append(os.Environ(), testIPCWorkerEnv+"=1")
		cmd.Env = append(cmd.Env, extraEnv...)
		return cmd, nil
	}
}

func TestIsolatedWorker_TrainCheckpointRecycleAndResume(t *testing.T) {
	dir := harness(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	pol := ipc.Policy{
		MaxRestarts:  3,
		Window:       time.Minute,
		StallTimeout: 2 * time.Second,
		CloseTimeout: time.Second,
	}
	if err := EnableIsolatedWorkers(ctx, IsolatedConfig{
		Factory:   testWorkerFactory(),
		Policy:    pol,
		ModelRoot: dir,
	}); err != nil {
		t.Fatalf("EnableIsolatedWorkers: %v", err)
	}
	t.Cleanup(func() { _ = DisableIsolatedWorkers() })

	// Create model, open trainer, run step 1, and save checkpoint on gen 1.
	id, err := NewModel(ctx, nanoSpec(), 1337, LoadOptions{Device: DeviceCPU})
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	trainOpts := NanolabTrainConfig("tokens.bin", 2, testSeq, 1, 7, Schedule{Kind: ScheduleCosine, Total: 10})
	if err := OpenTrainer(ctx, id, trainOpts); err != nil {
		t.Fatalf("OpenTrainer: %v", err)
	}
	step1, err := TrainStep(ctx, id)
	if err != nil {
		t.Fatalf("TrainStep 1: %v", err)
	}
	if step1.Step != 1 {
		t.Fatalf("step1.Step = %d, want 1", step1.Step)
	}
	if err := SaveCheckpoint(ctx, id, "ckpt-1"); err != nil {
		t.Fatalf("SaveCheckpoint: %v", err)
	}

	// Wait for dedicated control-channel telemetry to report live session + heap.
	deadline := time.Now().Add(3 * time.Second)
	var tel ipc.Telemetry
	for time.Now().Before(deadline) {
		tel = WorkerTelemetry()
		if tel.ActiveSessions >= 1 && tel.HostHeapLiveBytes > 0 {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if tel.ActiveSessions < 1 || tel.HostHeapLiveBytes == 0 {
		t.Fatalf("telemetry did not report live worker state: %+v", tel)
	}
	if st := SupervisorStats(); st.Generation != 1 {
		t.Fatalf("SupervisorStats.Generation = %d, want 1", st.Generation)
	}

	// Simulate proactive worker recycle (e.g. GPU stall or memory threshold).
	if err := RecycleWorker("simulated gpu stall"); err != nil {
		t.Fatalf("RecycleWorker: %v", err)
	}

	// Calling TrainStep on the old model id must report ErrSessionRecycled
	// with MustReloadCheckpoint=true and LastCheckpoint="ckpt-1".
	_, err = TrainStep(ctx, id)
	if !errors.Is(err, ErrSessionRecycled) {
		t.Fatalf("TrainStep after recycle err = %v, want ErrSessionRecycled", err)
	}
	var recErr *SessionRecycledError
	if !errors.As(err, &recErr) {
		t.Fatalf("expected *SessionRecycledError, got %T", err)
	}
	if !recErr.MustReloadCheckpoint || recErr.LastCheckpoint != "ckpt-1" || recErr.OldGeneration != 1 {
		t.Fatalf("unexpected SessionRecycledError: %+v", recErr)
	}

	// Resume from the checkpoint on generation 2 and continue training.
	resumedID, err := Resume(ctx, recErr.LastCheckpoint, LoadOptions{Device: DeviceCPU}, trainOpts)
	if err != nil {
		t.Fatalf("Resume on gen 2: %v", err)
	}
	step2, err := TrainStep(ctx, resumedID)
	if err != nil {
		t.Fatalf("TrainStep 2 on gen 2: %v", err)
	}
	if step2.Step != 2 {
		t.Fatalf("step2.Step = %d, want 2", step2.Step)
	}
	if st := SupervisorStats(); st.Generation != 2 {
		t.Fatalf("SupervisorStats.Generation = %d, want 2", st.Generation)
	}

	// Disable isolated workers and verify in-process mode still works cleanly.
	if err := DisableIsolatedWorkers(); err != nil {
		t.Fatalf("DisableIsolatedWorkers: %v", err)
	}
	inProcID, err := NewModel(ctx, nanoSpec(), 7, LoadOptions{Device: DeviceCPU})
	if err != nil {
		t.Fatalf("in-process NewModel after DisableIsolatedWorkers: %v", err)
	}
	if err := Free(ctx, inProcID); err != nil {
		t.Fatalf("in-process Free: %v", err)
	}
}

func TestIsolatedWorker_LargeLogitsOverSharedMemory(t *testing.T) {
	dir := harness(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	if err := EnableIsolatedWorkers(ctx, IsolatedConfig{
		Factory:   testWorkerFactory(),
		Policy:    ipc.DefaultPolicy,
		ModelRoot: dir,
	}); err != nil {
		t.Fatalf("EnableIsolatedWorkers: %v", err)
	}
	t.Cleanup(func() { _ = DisableIsolatedWorkers() })

	id, err := NewModel(ctx, nanoSpec(), 42, LoadOptions{Device: DeviceCPU})
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	// 4096 float32s = 16 KiB (> 4 KiB inline limit), transferred over shm.
	logits := make([]float32, 4096)
	logits[2718] = 99.5
	tok, err := Generate(ctx, id, logits)
	if err != nil {
		t.Fatalf("Generate(16 KiB over shm): %v", err)
	}
	if tok != 2718 {
		t.Fatalf("Generate argmax = %d, want 2718", tok)
	}
}

func TestIsolatedWorker_PanicAndRestartBudget(t *testing.T) {
	dir := harness(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	pol := ipc.Policy{
		MaxRestarts:  1,
		Window:       time.Minute,
		CloseTimeout: time.Second,
	}
	if err := EnableIsolatedWorkers(ctx, IsolatedConfig{
		Factory:   testWorkerFactory(testIPCDiagnosticEnv + "=1"),
		Policy:    pol,
		ModelRoot: dir,
	}); err != nil {
		t.Fatalf("EnableIsolatedWorkers: %v", err)
	}
	t.Cleanup(func() { _ = DisableIsolatedWorkers() })

	// Two panics exceed MaxRestarts=1 -> circuit breaker opens.
	for i := 1; i <= 2; i++ {
		err := poisonHandle(ctx)
		if !errors.Is(err, gusset.ErrPanic) && !errors.Is(err, gusset.ErrPoisoned) {
			t.Fatalf("panic %d err = %v, want ErrPanic/ErrPoisoned", i, err)
		}
	}

	_, err := NewModel(ctx, nanoSpec(), 1, LoadOptions{Device: DeviceCPU})
	if !errors.Is(err, ipc.ErrBudgetExhausted) || !errors.Is(err, gusset.ErrPoisoned) {
		t.Fatalf("post-budget NewModel err = %v, want ErrBudgetExhausted + ErrPoisoned", err)
	}
	if st := SupervisorStats(); !st.CircuitOpen {
		t.Fatalf("SupervisorStats.CircuitOpen = false, want true (stats=%+v)", st)
	}
}
