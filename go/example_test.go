package ojas_test

import (
	"context"
	"encoding/binary"
	"fmt"
	"log"
	"os"
	"path/filepath"

	ojas "github.com/bharathvbcr/ojas/go"
)

// prepareStarterRoot copies the checked-in tiny nanolab model and writes a
// small deterministic headerless uint16 token file into a temporary directory.
func prepareStarterRoot() (string, func()) {
	dir, err := os.MkdirTemp("", "ojas-go-example-*")
	if err != nil {
		log.Fatal(err)
	}
	modelBytes, err := os.ReadFile("../ojas-capi/tests/fixtures/nano.safetensors")
	if err != nil {
		_ = os.RemoveAll(dir)
		log.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "init.safetensors"), modelBytes, 0o644); err != nil {
		_ = os.RemoveAll(dir)
		log.Fatal(err)
	}
	tokens := make([]byte, 2*4096)
	for i := 0; i < 4096; i++ {
		binary.LittleEndian.PutUint16(tokens[2*i:], uint16((i*7+i/64)%64))
	}
	if err := os.WriteFile(filepath.Join(dir, "tokens.bin"), tokens, 0o644); err != nil {
		_ = os.RemoveAll(dir)
		log.Fatal(err)
	}
	return dir, func() { _ = os.RemoveAll(dir) }
}

func Example_gettingStarted() {
	modelDir, cleanup := prepareStarterRoot()
	defer cleanup()

	// snippet:start getting_started_hello_go
	ctx := context.Background()
	if err := ojas.SetModelRoot(ctx, modelDir); err != nil {
		log.Fatal(err)
	}
	// Register Close before Free so LIFO defers drop the model before closing the pool.
	defer func() { _ = ojas.Close(ctx) }()

	// A nanolab safetensors file. DeviceMetal and DeviceWgpu fail closed: no device
	// means an error, never a CPU model. The zero value of Device is DeviceCPU.
	id, err := ojas.LoadModel(ctx, "init.safetensors", ojas.LoadOptions{Device: ojas.DeviceCPU})
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = ojas.Free(ctx, id) }()

	cfg := ojas.NanolabTrainConfig("tokens.bin", 2, 8, 2, 7,
		ojas.Schedule{Kind: ojas.ScheduleCosine, Warmup: 2, Total: 40})
	if err := ojas.OpenTrainer(ctx, id, cfg); err != nil {
		log.Fatal(err)
	}
	res, err := ojas.TrainStep(ctx, id)
	if err != nil {
		log.Fatal(err) // errors.Is(err, ojas.ErrNonFinite), ErrCapacity, ...
	}
	fmt.Printf("step %d finite=%v\n", res.Step, res.Loss > 0)
	// snippet:end getting_started_hello_go

	// Output:
	// step 1 finite=true
}

func Example_trainStep() {
	modelDir, cleanup := prepareStarterRoot()
	defer cleanup()

	ctx := context.Background()
	if err := ojas.SetModelRoot(ctx, modelDir); err != nil {
		log.Fatal(err)
	}
	// snippet:start using_ojas_go_train
	cfg := ojas.NanolabTrainConfig("tokens.bin", 2, 8, 2, 7,
		ojas.Schedule{Kind: ojas.ScheduleCosine, Warmup: 2, Total: 40})
	id, err := ojas.LoadModel(ctx, "init.safetensors", ojas.LoadOptions{})
	if err != nil {
		log.Fatal(err)
	}
	if err := ojas.OpenTrainer(ctx, id, cfg); err != nil {
		log.Fatal(err)
	}
	got, err := ojas.TrainStep(ctx, id) // StepResult{Loss, GradNorm, MatrixLR, AdamLR, Step, Tokens}
	if err != nil {
		log.Fatal(err)
	}
	if err := ojas.Free(ctx, id); err != nil {
		log.Fatal(err)
	}
	if err := ojas.Close(ctx); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("step %d tokens %d\n", got.Step, got.Tokens)
	// snippet:end using_ojas_go_train

	// Output:
	// step 1 tokens 32
}
