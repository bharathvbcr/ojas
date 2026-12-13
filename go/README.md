# ojas Go Client

The Go package `github.com/bharathvbcr/ojas/go` trains and serves the nanolab GPT in process: the Rust engine (`ojas-capi`, through `gusset`) holds each model on its device, and Go sends paths, token ids and options.

---

## Integration Architecture & FFI Bridge

```mermaid
sequenceDiagram
    autonumber
    participant App as Go Application
    participant SDK as ojas Go Package (go/api.go)
    participant FFI as CGO Bridge (go/ffi.go)
    participant Gusset as Worker Pool (libgusset.a)
    participant Rust as ojas-capi Engine

    App->>SDK: ojas.SetModelRoot(ctx, "./models")
    App->>SDK: id, err := ojas.LoadModel(ctx, "init.safetensors", LoadOptions{Device: DeviceMetal})
    SDK->>FFI: callEngine(ctx, opLoad, record)
    FFI->>Gusset: Submit to Worker Queue
    Gusset->>Rust: dispatch(OP_LOAD): read, check, upload the weights
    Rust-->>App: model id (uint64)

    App->>SDK: ojas.OpenTrainer(ctx, id, cfg)
    App->>SDK: res, err := ojas.TrainStep(ctx, id)
    Gusset->>Rust: dispatch(OP_TRAIN_STEP)
    Note over Rust: Forward, backward, Muon + AdamW on the device#59; reads back the loss
    Rust-->>App: StepResult{Loss, GradNorm, MatrixLR, AdamLR, Step, Tokens}

    App->>SDK: ojas.SaveCheckpoint(ctx, id, "runs/ckpt")
    App->>SDK: ids, err := ojas.GenerateIDs(ctx, id, prompt, opts)
    App->>SDK: ojas.Free(ctx, id)#59; ojas.Close(ctx)
```

---

## Usage Example

```go
package main

import (
	"context"
	"fmt"
	"log"

	ojas "github.com/bharathvbcr/ojas/go"
)

func main() {
	ctx := context.Background()
	if err := ojas.SetModelRoot(ctx, "./models"); err != nil {
		log.Fatal(err)
	}

	// Every model's BudgetBytes draws from the process-wide memory ceiling
	// (1 GiB by default). Raise it before any model is open; it is refused
	// while one is. Here it comes from the machine: SystemProfile cuts the
	// 16 GiB asked for by RAM, available memory and any cgroup limit. The
	// ceiling counts logical tensor bytes and a Metal buffer can take up to
	// twice that, so this caller keeps half as headroom. The fraction is the
	// caller's choice; nothing picks it for you.
	prof, err := ojas.SystemProfile(ctx, 16<<30, false)
	if err != nil {
		log.Fatal(err)
	}
	ceiling := prof.BudgetBytes / 2
	if ceiling == 0 { // SetMemoryCeiling refuses 0
		log.Fatal("no memory to spare on this machine")
	}
	if err := ojas.SetMemoryCeiling(ctx, ceiling); err != nil {
		log.Fatal(err)
	}

	// A nanolab safetensors file (nanolab state_dict names, spec in metadata).
	// Metal or wgpu fail closed: no device means an error, never a CPU model.
	id, err := ojas.LoadModel(ctx, "init.safetensors", ojas.LoadOptions{
		Device:      ojas.DeviceMetal,
		BudgetBytes: ceiling, // above the ceiling is ErrCapacity
	})
	if err != nil {
		log.Fatal(err)
	}
	defer ojas.Free(ctx, id)

	cfg := ojas.NanolabTrainConfig("fineweb_train_000.bin", 4, 1024, 16, 1337,
		ojas.Schedule{Kind: ojas.ScheduleCosine, Warmup: 30, Total: 300})
	cfg.BinFormat = ojas.BinFineWeb
	if err := ojas.OpenTrainer(ctx, id, cfg); err != nil {
		log.Fatal(err)
	}
	for i := 0; i < 300; i++ {
		res, err := ojas.TrainStep(ctx, id)
		if err != nil {
			log.Fatal(err) // errors.Is(err, ojas.ErrNonFinite), ErrCapacity, ...
		}
		fmt.Printf("step %d loss %.4f\n", res.Step, res.Loss)
	}
	if err := ojas.SaveCheckpoint(ctx, id, "runs/ckpt"); err != nil {
		log.Fatal(err)
	}

	if err := ojas.LoadTokenizer(ctx, id, "gpt2/vocab.json", "gpt2/merges.txt"); err != nil {
		log.Fatal(err)
	}
	prompt, _ := ojas.Tokenize(ctx, id, "Once upon a time")
	eot, _ := ojas.TokenID(ctx, id, ojas.EndOfText) // 50256 for GPT-2
	out, err := ojas.GenerateIDs(ctx, id, prompt, ojas.SampleOptions{
		Temperature: 0.8, TopK: 50, Seed: 1, MaxNewTokens: 64, Stop: []uint32{eot},
	})
	if err != nil {
		log.Fatal(err)
	}
	// MaxNewTokens can stop inside a character; the lossy decode shows U+FFFD there.
	text, _ := ojas.DetokenizeLossy(ctx, id, out)
	fmt.Println(text)

	_ = ojas.Close(ctx)
}
```

`Resume(ctx, "runs/ckpt", opts, cfg)` continues the run in a new id; `cfg` must equal the saved config. `NewModel(ctx, spec, seed, opts)` starts from a fresh nanolab init. `Inspect(ctx, path)` counts a file's tensors without loading it. On `DeviceMetal` and `DeviceWgpu` a budget past the device's room is cut to it, never raised: `LoadModelInfo`, `NewModelInfo` and `ResumeInfo` return the model's id with the budget it got (`ModelInfo.BudgetBytes`).

---

## Errors

| Sentinel | In-band kind | Meaning |
| :--- | :--- | :--- |
| `ErrCapacity` | `ojas:E_CAPACITY:` | a byte budget, the process memory ceiling (`SetMemoryCeiling`), the 64-model table, or the model's context length |
| `ErrNonFinite` | `ojas:E_NONFINITE:` | a NaN or infinity before the optimizer; the step committed nothing (one that surfaces after parameters were updated is `ErrPoisoned`) |
| `ErrDeviceLost` | `ojas:E_DEVICE_LOST:` | the device was lost; during a trainer's optimizer this still leaves the model poisoned |
| `ErrTimeout` | `ojas:E_TIMEOUT:` | a wait for the device ran out of its budget; the model is usable (not poisoned) and retrying is safe, and a held step is not re-applied; a later call may still surface a fault the device owed for that work (`ErrPoisoned` or `ErrDeviceLost`) |
| `ErrBusy` | `ojas:E_BUSY:` | another call holds this id (pool size > 1) |
| `ErrPoisoned` | `ojas:E_POISONED:` | the trainer was left partly updated (any cause except a lost device, which reports `ErrDeviceLost`); the cause is in the message; Resume |
| `ErrPressure` | `ojas:E_PRESSURE:` | critical memory pressure refused a call that would allocate, before it started; nothing changed, Save and Free still run; back off and retry |
| `ErrTarget` | `ojas:E_TARGET:` | SaveCheckpoint named an existing directory that is neither empty nor an earlier checkpoint; every file in it is unchanged |
| `context.Canceled` | (gusset) | the call's context ended; a cancelled step commits nothing |

A kind counts only at the start of the engine's message, so a path that spells one never selects it.

---

## Hardware Device Selection

```mermaid
flowchart TD
    DeviceEnum["LoadOptions.Device"]

    DeviceEnum -->|DeviceCPU| D0["DeviceCPU\nSingle-threaded CPU execution (1 thread)"]
    DeviceEnum -->|DeviceCPUParallel| D1["DeviceCPUParallel\nMultithreaded CPU pool (1..=256 threads)"]
    DeviceEnum -->|DeviceCPUAuto| D4["DeviceCPUAuto\nAutomatic thread count from system thread ceiling"]
    DeviceEnum -->|DeviceMetal| D2["DeviceMetal\nApple Silicon Metal 4 (tessl + MSL)"]
    DeviceEnum -->|DeviceWgpu| D3["DeviceWgpu\nPortable WebGPU / WGSL (Metal on macOS, Vulkan elsewhere; DX12 is never requested)"]
    DeviceEnum -->|DeviceCUDA| D5["DeviceCUDA\nReserved: refused"]
```

> [!IMPORTANT]
> * **Zero Silent Fallback:** Selecting `DeviceMetal` or `DeviceWgpu` on a system where that hardware or driver is absent **returns an error immediately**. The client never silently degrades to CPU execution.
> * **CUDA is refused:** `DeviceCUDA` (5) returns an error naming CUDA and creates no model.
> * **Thread Constraints:** `DeviceCPUParallel` needs $1 \le \text{Threads} \le 256$ (`MaxCPUThreads`). 0 or more than 256 is an error.
> * **Auto Thread Sizing:** `DeviceCPUAuto` sizes the CPU pool from this machine's thread ceiling (`SystemProfile`'s `ThreadCeiling`, clamped to `MaxCPUThreads`), factoring in usable CPUs and cgroup CPU quotas. An unreadable CPU count is refused, not guessed.
> * **Numerics:** `NumericsExact` makes a CPU model bitwise reproducible; Metal and wgpu refuse a Numerics setting.
> * **Memory Ceiling Validation:** `SetMemoryCeiling` replaces the process ceiling (default 1 GiB, or machine hard limit if tighter). It refuses 0, while any model is open, or if the requested bytes exceed the machine's physical RAM or cgroup limit (`ErrCapacity`).

---

## Compiling & Testing

### Option A — Prefix installation (`pkg-config`, recommended)

Building `libgusset.a` from an `ojas` checkout requires the sibling checkout layout (`../tessl` and `../../devtools/gusset`; see the repository [Quick start](../README.md#quick-start)). Once installed into an out-of-tree `PREFIX`, external Go modules outside the `ojas` repository can import `github.com/bharathvbcr/ojas/go` with no sibling checkout or `replace` directive.

```bash
# 1. Build, strip LLVM bitcode (GO-2026-6853), and install libgusset.a + gusset.pc
#    PROFILE defaults to release; pass PROFILE=debug for faster dev builds.
#    Requires an objcopy (`llvm-tools` rustup component, `llvm-objcopy`, or Linux `objcopy`).
make install PREFIX=/opt/ojas PROFILE=debug

# 2. Run the Go tests against the installed prefix.
#    -a is required: Go's build cache does not track libgusset.a!
cd go && PKG_CONFIG_PATH=/opt/ojas/lib/pkgconfig go test -a -tags gusset_pkgconfig -v -count=1 ./...
```

`make install` runs `gussetseal -strip-lto` to remove LLVM bitcode sections from `libgusset.a` (required by Go 1.26.11 and 1.27.4+ under GO-2026-6853) and generates `$(PREFIX)/lib/pkgconfig/gusset.pc` (`Version: 0.0.3`) with OS-appropriate linker flags: Apple frameworks on macOS and standard glibc libraries (`-lgcc_s -lutil -lrt -lpthread -lm -ldl -lc`) on Linux.

* **Custom prefix & staged packaging:** `PREFIX` defaults to `/usr/local` (when writable) or `$HOME/.local` and must not contain whitespace. Pass `DESTDIR=/path/to/stage` when packaging into a container rootfs; `DESTDIR` controls where files are written and is never embedded in `gusset.pc`.
* **Uninstall:** `make uninstall PREFIX=/opt/ojas` removes the installed `libgusset.a` and `gusset.pc`.
* **External Go applications:** Import `github.com/bharathvbcr/ojas/go` and build with `PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig" go build -tags gusset_pkgconfig ./...`.

### Option B — Direct `CGO_LDFLAGS` fallback

If you prefer not to use `pkg-config`, link directly against the stripped archive (or an out-of-tree Cargo output directory):

```bash
# Linux
CGO_LDFLAGS="-L/opt/ojas/lib -lgusset -lgcc_s -lutil -lrt -lpthread -lm -ldl -lc" go test -a -count=1 ./...

# macOS
CGO_LDFLAGS="-L/opt/ojas/lib -lgusset -lpthread -lm -ldl -lobjc -framework Metal -framework Foundation -framework QuartzCore -framework CoreFoundation -framework CoreGraphics -framework Accelerate -framework AudioToolbox -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework ImageIO -framework VideoToolbox" go test -a -count=1 ./...
```

The tests load `../ojas-capi/tests/fixtures/nano.safetensors`, a checked-in 40 KB nanolab model (2 layers, d 16, vocab 64).

> [!CAUTION]
> The `-a` flag is **strictly required** for the first `go build` or `go test` after reinstalling `libgusset.a`, switching branches, or changing `PROFILE` (`debug` vs `release`). Go's build cache does not hash external static archives or `pkg-config` outputs, so omitting `-a` can link against stale object code.
