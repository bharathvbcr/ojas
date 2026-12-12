package ojas_test

import (
	"context"
	"encoding/binary"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"

	ojas "github.com/bharathvbcr/ojas/go"
)

func ExampleTrainStep() {
	ctx := context.Background()

	dir, err := os.MkdirTemp("", "ojas-example-*")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)

	modelBytes, err := os.ReadFile("../ojas-capi/tests/fixtures/nano.safetensors")
	if err != nil {
		log.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "init.safetensors"), modelBytes, 0o644); err != nil {
		log.Fatal(err)
	}

	tokens := make([]byte, 2*4096)
	for i := 0; i < 4096; i++ {
		binary.LittleEndian.PutUint16(tokens[2*i:], uint16((i*7+i/64)%64))
	}
	if err := os.WriteFile(filepath.Join(dir, "tokens.bin"), tokens, 0o644); err != nil {
		log.Fatal(err)
	}

	if err := ojas.Close(ctx); err != nil {
		log.Fatal(err)
	}
	if err := ojas.SetModelRoot(ctx, dir); err != nil {
		log.Fatal(err)
	}
	// Register Close before Free so LIFO defer order frees the model before closing the engine.
	defer func() {
		if err := ojas.Close(ctx); err != nil {
			log.Fatal(err)
		}
	}()

	id, err := ojas.LoadModel(ctx, "init.safetensors", ojas.LoadOptions{Device: ojas.DeviceCPU})
	if err != nil {
		log.Fatal(err)
	}
	defer func() {
		if err := ojas.Free(ctx, id); err != nil {
			log.Fatal(err)
		}
	}()

	cfg := ojas.NanolabTrainConfig("tokens.bin", 2, 8, 2, 7,
		ojas.Schedule{Kind: ojas.ScheduleCosine, Warmup: 2, Total: 40})
	if err := ojas.OpenTrainer(ctx, id, cfg); err != nil {
		log.Fatal(err)
	}
	res, err := ojas.TrainStep(ctx, id)
	if err != nil {
		log.Fatal(err)
	}
	finite := !math.IsNaN(float64(res.Loss)) && !math.IsInf(float64(res.Loss), 0) && res.Loss > 0
	fmt.Printf("step %d finite=%v tokens=%d\n", res.Step, finite, res.Tokens)
	// Output:
	// step 1 finite=true tokens=32
}
