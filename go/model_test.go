package ojas

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/bharathvbcr/gusset"
)

// roundTrip trains 4 steps straight, and separately 2 steps, saves, frees,
// resumes into a new id and trains 2 more: every step's loss, gradient norm
// and learning rate are bit-identical, and both models then sample the same
// ids.
func roundTrip(t *testing.T, opts LoadOptions) {
	t.Helper()
	ctx := context.Background()
	straight := trainedModel(t, opts)
	want := make([]StepResult, 0, 4)
	for i := 0; i < 4; i++ {
		r, err := TrainStep(ctx, straight)
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, r)
	}
	first := trainedModel(t, opts)
	got := make([]StepResult, 0, 4)
	for i := 0; i < 2; i++ {
		r, err := TrainStep(ctx, first)
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, r)
	}
	if err := SaveCheckpoint(ctx, first, "ckpt"); err != nil {
		t.Fatal(err)
	}
	if err := Free(ctx, first); err != nil {
		t.Fatal(err)
	}
	resumed, err := Resume(ctx, "ckpt", opts, testConfig())
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		r, err := TrainStep(ctx, resumed)
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, r)
	}
	for i := range want {
		a, b := want[i], got[i]
		if math.Float32bits(a.Loss) != math.Float32bits(b.Loss) || math.Float32bits(a.GradNorm) != math.Float32bits(b.GradNorm) ||
			a.Step != b.Step || math.Float64bits(a.MatrixLR) != math.Float64bits(b.MatrixLR) || a.Tokens != b.Tokens {
			t.Fatalf("step %d: straight %+v, resumed %+v", i, a, b)
		}
	}
	opt := SampleOptions{Temperature: 0.8, TopK: 20, Seed: 5, MaxNewTokens: 6}
	x, err := GenerateIDs(ctx, straight, []uint32{9, 8, 7}, opt)
	if err != nil {
		t.Fatal(err)
	}
	y, err := GenerateIDs(ctx, resumed, []uint32{9, 8, 7}, opt)
	if err != nil || fmt.Sprint(x) != fmt.Sprint(y) {
		t.Fatalf("samples: straight %v, resumed %v (%v)", x, y, err)
	}
	// Resume refuses another run's config and creates nothing.
	other := testConfig()
	other.Seed++
	if id, err := Resume(ctx, "ckpt", opts, other); err == nil || !strings.Contains(err.Error(), "differs") {
		t.Fatalf("resume with another seed: id=%d err=%v", id, err)
	}
	for _, id := range []uint64{straight, resumed} {
		if err := Free(ctx, id); err != nil {
			t.Fatal(err)
		}
	}
}

func TestTrainSaveResumeGenerateRoundTripCPU(t *testing.T) {
	harness(t)
	roundTrip(t, LoadOptions{Numerics: NumericsExact})
}

func TestTrainSaveResumeGenerateRoundTripMetal(t *testing.T) {
	if runtime.GOOS != "darwin" {
		t.Skip("Metal needs macOS")
	}
	harness(t)
	skipWithoutMetal4(t)
	roundTrip(t, LoadOptions{Device: DeviceMetal})
}

func TestTrainSaveResumeGenerateRoundTripWgpu(t *testing.T) {
	harness(t)
	probe, err := LoadModel(context.Background(), "model.safetensors", LoadOptions{Device: DeviceWgpu})
	if err != nil {
		var refusal *RefusalError
		if !errors.Is(err, ErrDeviceUnavailable) || !errors.As(err, &refusal) ||
			refusal.Device != RefusalDeviceWgpu || refusal.Reason != RefusalReasonNoDevice {
			t.Fatal(err)
		}
		t.Skipf("no wgpu adapter: %v", err)
	}
	if err := Free(context.Background(), probe); err != nil {
		t.Fatal(err)
	}
	roundTrip(t, LoadOptions{Device: DeviceWgpu})
}

// Wire ID 5 (deviceCUDA) is reserved and refused by name, not as an unknown
// device, by every call that places a model (LoadModel, NewModel, Resume), and
// no model is created.
func TestDeviceCUDAIsRefusedUntilItsProviderLands(t *testing.T) {
	harness(t)
	ctx := context.Background()
	opts := LoadOptions{Device: deviceCUDA}
	calls := map[string]func() (uint64, error){
		"LoadModel": func() (uint64, error) { return LoadModel(ctx, "model.safetensors", opts) },
		"NewModel":  func() (uint64, error) { return NewModel(ctx, nanoSpec(), 1, opts) },
		"Resume":    func() (uint64, error) { return Resume(ctx, "ckpt", opts, testConfig()) },
	}
	for name, call := range calls {
		id, err := call()
		if err == nil {
			_ = Free(ctx, id)
			t.Fatalf("%s on CUDA succeeded", name)
		}
		var refusal *RefusalError
		if !errors.Is(err, ErrDeviceUnavailable) || errors.Is(err, ErrUnsupported) || !errors.As(err, &refusal) {
			t.Fatalf("%s on CUDA: expected RefusalError/ErrDeviceUnavailable, got %v", name, err)
		}
		if refusal.Class != RefusalClassDeviceUnavailable ||
			refusal.Device != RefusalDeviceCUDA ||
			refusal.Reason != RefusalReasonNotCompiled {
			t.Fatalf("%s on CUDA: unexpected metadata %+v", name, refusal)
		}
		if !strings.HasPrefix(refusal.Detail, "load: device 5 (CUDA) is refused") ||
			!strings.Contains(refusal.Detail, "does not link the separate CUDA extension") {
			t.Fatalf("%s on CUDA: unexpected detail %q", name, refusal.Detail)
		}
		if strings.Contains(err.Error(), "ojas:REFUSAL[") {
			t.Fatalf("%s on CUDA: wire header leaked into Error(): %v", name, err)
		}
		var ge *gusset.Error
		if !errors.As(err, &ge) {
			t.Fatalf("%s on CUDA: original gusset.Error lost from unwrap chain: %v", name, err)
		}
	}
}

func TestStructuredRefusalHeaderParsingAndSpoofingProtection(t *testing.T) {
	validCases := []struct {
		msg        string
		wantClass  string
		wantDevice string
		wantReason string
		wantDetail string
		wantTarget error
	}{
		{
			msg:        "ojas:REFUSAL[class=device_unavailable,device=metal,reason=not_compiled]: metal: Metal requires macOS",
			wantClass:  RefusalClassDeviceUnavailable,
			wantDevice: RefusalDeviceMetal,
			wantReason: RefusalReasonNotCompiled,
			wantDetail: "metal: Metal requires macOS",
			wantTarget: ErrDeviceUnavailable,
		},
		{
			msg:        "ojas:REFUSAL[class=device_unavailable,device=wgpu,reason=no_device]: wgpu: no Vulkan device: none",
			wantClass:  RefusalClassDeviceUnavailable,
			wantDevice: RefusalDeviceWgpu,
			wantReason: RefusalReasonNoDevice,
			wantDetail: "wgpu: no Vulkan device: none",
			wantTarget: ErrDeviceUnavailable,
		},
		{
			msg:        "ojas:REFUSAL[class=device_unavailable,device=cuda,reason=unsupported_device]: cuda: compute capability too old",
			wantClass:  RefusalClassDeviceUnavailable,
			wantDevice: RefusalDeviceCUDA,
			wantReason: RefusalReasonUnsupportedDevice,
			wantDetail: "cuda: compute capability too old",
			wantTarget: ErrDeviceUnavailable,
		},
		{
			msg:        "ojas:REFUSAL[class=unsupported,reason=unsupported_op]: train_step: unsupported: no trainer",
			wantClass:  RefusalClassUnsupported,
			wantDevice: "",
			wantReason: RefusalReasonUnsupportedOp,
			wantDetail: "train_step: unsupported: no trainer",
			wantTarget: ErrUnsupported,
		},
		{
			msg:        "ojas:REFUSAL[class=unsupported,device=metal,reason=unsupported_head_dim]: load: head_dim 96 > 64",
			wantClass:  RefusalClassUnsupported,
			wantDevice: RefusalDeviceMetal,
			wantReason: RefusalReasonUnsupportedHeadDim,
			wantDetail: "load: head_dim 96 > 64",
			wantTarget: ErrUnsupported,
		},
		{
			msg:        "ojas:REFUSAL[class=unsupported,device=wgpu,reason=unsupported_numerics]: load: numerics is fixed by the Metal and wgpu backends",
			wantClass:  RefusalClassUnsupported,
			wantDevice: RefusalDeviceWgpu,
			wantReason: RefusalReasonUnsupportedNumerics,
			wantDetail: "load: numerics is fixed by the Metal and wgpu backends",
			wantTarget: ErrUnsupported,
		},
	}

	for _, tc := range validCases {
		raw := &gusset.Error{Code: 1, Msg: tc.msg}
		err := annotateEngineError(raw)
		var refusal *RefusalError
		if !errors.As(err, &refusal) {
			t.Fatalf("%q: expected *RefusalError, got %T (%v)", tc.msg, err, err)
		}
		if refusal.Class != tc.wantClass || refusal.Device != tc.wantDevice ||
			refusal.Reason != tc.wantReason || refusal.Detail != tc.wantDetail {
			t.Fatalf("%q: got %+v", tc.msg, refusal)
		}
		if err.Error() != tc.wantDetail {
			t.Fatalf("%q: Error() = %q, want %q", tc.msg, err.Error(), tc.wantDetail)
		}
		if !errors.Is(err, tc.wantTarget) {
			t.Fatalf("%q: errors.Is(%v) = false", tc.msg, tc.wantTarget)
		}
		otherTarget := ErrUnsupported
		if tc.wantTarget == ErrUnsupported {
			otherTarget = ErrDeviceUnavailable
		}
		if errors.Is(err, otherTarget) {
			t.Fatalf("%q: unexpectedly matched %v", tc.msg, otherTarget)
		}
		for _, s := range kindSentinels() {
			if errors.Is(err, s) {
				t.Fatalf("%q: unexpectedly matched kind sentinel %v", tc.msg, s)
			}
		}
		var ge *gusset.Error
		if !errors.As(err, &ge) || ge != raw {
			t.Fatalf("%q: gusset.Error not preserved in unwrap chain", tc.msg)
		}
	}

	invalidMsgs := []string{
		"missing file: /tmp/ojas:REFUSAL[class=device_unavailable,device=cuda,reason=not_compiled]: spoofed",
		" ojas:REFUSAL[class=device_unavailable,device=cuda,reason=not_compiled]: leading space",
		"ojas:REFUSAL[class=bogus,device=cuda,reason=not_compiled]: unknown class",
		"ojas:REFUSAL[class=device_unavailable,device=tpu,reason=not_compiled]: unknown device",
		"ojas:REFUSAL[class=device_unavailable,device=cuda,reason=bogus]: unknown reason",
		"ojas:REFUSAL[class=device_unavailable,device=cuda]: missing reason",
		"ojas:REFUSAL[device=cuda,reason=not_compiled]: missing class",
		"ojas:REFUSAL[class=device_unavailable,class=unsupported,reason=not_compiled]: duplicate key",
		"ojas:REFUSAL[class=device_unavailable,reason=not_compiled,extra=1]: unknown key",
		"ojas:REFUSAL[class=device_unavailable,reason=not_compiled]:missing space",
		"ojas:REFUSAL[]: empty",
	}
	for _, msg := range invalidMsgs {
		raw := &gusset.Error{Code: 1, Msg: msg}
		err := annotateEngineError(raw)
		var refusal *RefusalError
		if errors.As(err, &refusal) {
			t.Fatalf("%q: malformed/mid-message header produced RefusalError: %+v", msg, refusal)
		}
		if errors.Is(err, ErrDeviceUnavailable) || errors.Is(err, ErrUnsupported) {
			t.Fatalf("%q: malformed/mid-message header matched refusal sentinel: %v", msg, err)
		}
		if err != raw {
			t.Fatalf("%q: expected raw error unchanged, got %v", msg, err)
		}
	}
}

func TestStructuredRefusalIntegrationUnsupportedAndNonRefusals(t *testing.T) {
	harness(t)
	ctx := context.Background()

	// 1. GPU numerics refusal -> ErrUnsupported with Reason=unsupported_numerics.
	_, err := LoadModel(ctx, "model.safetensors", LoadOptions{
		Device:   DeviceWgpu,
		Numerics: NumericsExact,
	})
	var refusal *RefusalError
	if !errors.Is(err, ErrUnsupported) || errors.Is(err, ErrDeviceUnavailable) || !errors.As(err, &refusal) {
		t.Fatalf("GPU numerics refusal: expected ErrUnsupported/RefusalError, got %v", err)
	}
	if refusal.Device != RefusalDeviceWgpu || refusal.Reason != RefusalReasonUnsupportedNumerics {
		t.Fatalf("GPU numerics refusal metadata: %+v", refusal)
	}
	if strings.Contains(err.Error(), "ojas:REFUSAL[") {
		t.Fatalf("GPU numerics refusal leaked wire header: %v", err)
	}

	// 2. Unsupported capability op (TrainStep without OpenTrainer) -> ErrUnsupported with Reason=unsupported_op.
	id, err := LoadModel(ctx, "model.safetensors", LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer Free(ctx, id)
	_, err = TrainStep(ctx, id)
	refusal = nil
	if !errors.Is(err, ErrUnsupported) || !errors.As(err, &refusal) || refusal.Reason != RefusalReasonUnsupportedOp {
		t.Fatalf("TrainStep without trainer: expected unsupported_op RefusalError, got %v", err)
	}

	// 3. Non-refusal errors (missing file, unknown model id) must NOT produce RefusalError.
	_, err = LoadModel(ctx, "does-not-exist.safetensors", LoadOptions{})
	refusal = nil
	if err == nil || errors.As(err, &refusal) || errors.Is(err, ErrDeviceUnavailable) || errors.Is(err, ErrUnsupported) {
		t.Fatalf("missing file should not be a RefusalError: %v", err)
	}
	if err := Free(ctx, 999999); err == nil || errors.As(err, &refusal) ||
		errors.Is(err, ErrDeviceUnavailable) || errors.Is(err, ErrUnsupported) {
		t.Fatalf("unknown model id should not be a RefusalError: %v", err)
	}
}

// With two workers, two goroutines stepping one id either both succeed (one
// waited for the pool) or exactly one gets ErrBusy; never both. Every
// success is committed once: the step count is the successes plus one.
func TestTwoCallsOnOneIDAreBusyOrSerialized(t *testing.T) {
	if err := Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	if err := SetPoolSize(2); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = Close(context.Background())
		if err := SetPoolSize(1); err != nil {
			t.Error(err)
		}
	})
	harness(t)
	id := trainedModel(t, LoadOptions{})
	x := [][]uint32{tokenRows(64)}
	var successes, busy int
	finished := make(chan struct{})
	var failure error
	go func() {
		defer close(finished)
		for round := 0; round < 40; round++ {
			var wg sync.WaitGroup
			errs := make([]error, 2)
			start := make(chan struct{})
			for g := 0; g < 2; g++ {
				wg.Add(1)
				go func(g int) {
					defer wg.Done()
					<-start
					_, errs[g] = TrainStepTokens(context.Background(), id, testSeq, x, x)
				}(g)
			}
			close(start)
			wg.Wait()
			ok := 0
			for _, err := range errs {
				switch {
				case err == nil:
					ok++
				case errors.Is(err, ErrBusy):
					busy++
				default:
					failure = fmt.Errorf("round %d: %v", round, err)
					return
				}
			}
			if ok == 0 {
				failure = fmt.Errorf("round %d: both calls were busy: %v", round, errs)
				return
			}
			successes += ok
		}
	}()
	select {
	case <-finished:
	case <-time.After(2 * time.Minute):
		t.Fatal("watchdog: two goroutines on one id did not finish within 2m")
	}
	if failure != nil {
		t.Fatal(failure)
	}
	next, err := TrainStepTokens(context.Background(), id, testSeq, x, x)
	if err != nil {
		t.Fatal(err)
	}
	if next.Step != uint64(successes)+1 {
		t.Fatalf("step %d after %d successful steps (%d busy)", next.Step, successes, busy)
	}
	t.Logf("%d steps, %d busy refusals", successes, busy)
}

// A context cancelled mid-step returns context.Canceled at once. The engine
// stops at its next op before the optimizer, so nothing is committed: the
// next step (queued behind the stopping job on a pool of 1) is step 1 and
// has the loss a fresh model's first step has.
func TestACancelMidStepCommitsNothing(t *testing.T) {
	harness(t)
	cfg := testConfig()
	open := func() uint64 {
		id, err := LoadModel(context.Background(), "model.safetensors", LoadOptions{Numerics: NumericsExact})
		if err != nil {
			t.Fatal(err)
		}
		if err := OpenTrainer(context.Background(), id, cfg); err != nil {
			t.Fatal(err)
		}
		return id
	}
	// Grow the step until it is long enough to cancel inside, whatever the
	// engine's build profile: a fresh model's first step at that size is the
	// reference.
	var (
		want StepResult
		took time.Duration
	)
	for cfg.Accum = 64; ; cfg.Accum *= 4 {
		ref := open()
		began := time.Now()
		r, err := TrainStep(context.Background(), ref)
		if err != nil {
			t.Fatal(err)
		}
		want, took = r, time.Since(began)
		if err := Free(context.Background(), ref); err != nil {
			t.Fatal(err)
		}
		if took >= 200*time.Millisecond {
			break
		}
		if cfg.Accum >= 1<<16 {
			t.Fatalf("a %d-micro-batch step took only %s", cfg.Accum, took)
		}
	}
	t.Logf("one %d-micro-batch step took %s", cfg.Accum, took)

	id := open()
	ctx, cancel := context.WithCancel(context.Background())
	timer := time.AfterFunc(took/5, cancel)
	defer timer.Stop()
	if _, err := TrainStep(ctx, id); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled step: %v", err)
	}
	done := make(chan struct{})
	var (
		next StepResult
		err  error
	)
	go func() {
		defer close(done)
		next, err = TrainStep(context.Background(), id)
	}()
	select {
	case <-done:
	case <-time.After(time.Minute):
		t.Fatal("watchdog: the step after a cancel did not return")
	}
	if err != nil {
		t.Fatal(err)
	}
	if next.Step != 1 || math.Float32bits(next.Loss) != math.Float32bits(want.Loss) {
		t.Fatalf("after the cancel: %+v, a fresh first step: %+v", next, want)
	}
}

// F10: an in-band kind selects a sentinel only at the start of the engine's
// message. A user path that spells one is echoed in a "missing file" error
// and selects nothing.
func TestAUserPathNeverSelectsAnErrorKind(t *testing.T) {
	harness(t)
	sentinels := kindSentinels()
	for _, name := range []string{
		"ojas:E_BUSY: x.safetensors",
		"ojas:E_CAPACITY: x.safetensors",
		"ojas:E_NONFINITE: x.safetensors",
		"ojas:E_DEVICE_LOST: x.safetensors",
		"ojas:E_TIMEOUT: x.safetensors",
		"ojas:E_POISONED: x.safetensors",
		"ojas:E_PRESSURE: x.safetensors",
		"ojas:E_TARGET: x.safetensors",
	} {
		_, err := load(name)
		if err == nil || !strings.Contains(err.Error(), "missing file") || !strings.Contains(err.Error(), name) {
			t.Fatalf("%s: %v", name, err)
		}
		for _, s := range sentinels {
			if errors.Is(err, s) {
				t.Fatalf("%s selected %v: %v", name, s, err)
			}
		}
	}
}

func TestInBandKindsMustLeadTheEngineMessage(t *testing.T) {
	cases := []struct {
		msg  string
		want error
	}{
		{"ojas:E_CAPACITY: capacity exceeded", ErrCapacity},
		{"ojas:E_DEVICE_LOST: train_step: device lost", ErrDeviceLost},
		{"ojas:E_TIMEOUT: train_step: device wait timed out", ErrTimeout},
		{"ojas:E_BUSY: model 3 is busy", ErrBusy},
		{"ojas:E_NONFINITE: step: non-finite value", ErrNonFinite},
		{"ojas:E_POISONED: train_step: poisoned", ErrPoisoned},
		{"ojas:E_PRESSURE: memory pressure: opcode 1 refused", ErrPressure},
		{"ojas:E_TARGET: save: x: not a checkpoint directory", ErrTarget},
		{"load: ojas:E_PRESSURE: inside", nil},
		{"missing file: /root/ojas:E_BUSY: x", nil},
		{"load: ojas:E_CAPACITY: inside", nil},
		{" ojas:E_NONFINITE: leading space", nil},
	}
	for _, c := range cases {
		err := annotateEngineError(&gusset.Error{Code: 1, Msg: c.msg})
		for _, s := range kindSentinels() {
			if errors.Is(err, s) != (s == c.want) {
				t.Fatalf("%q: errors.Is(%v) = %v", c.msg, s, errors.Is(err, s))
			}
		}
		var ge *gusset.Error
		if !errors.As(err, &ge) || ge.Msg != c.msg {
			t.Fatalf("%q: the engine error left the chain: %v", c.msg, err)
		}
	}
	// A message made from ojas_take_last_error is read the same way.
	if err := annotateEngineError(errors.New("ojas:E_CAPACITY: root")); !errors.Is(err, ErrCapacity) {
		t.Fatalf("plain error: %v", err)
	}
}

// NewModel is the same init the fixture was written from (seed 1337), and a
// spec the engine cannot run is refused.
func TestNewModelIsTheFixturesInit(t *testing.T) {
	harness(t)
	ctx := context.Background()
	fresh, err := NewModel(ctx, nanoSpec(), 1337, LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	loaded, err := load("model.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	opt := SampleOptions{Temperature: 1, Seed: 3, MaxNewTokens: 10}
	a, err := GenerateIDs(ctx, fresh, []uint32{4, 2}, opt)
	if err != nil {
		t.Fatal(err)
	}
	b, err := GenerateIDs(ctx, loaded, []uint32{4, 2}, opt)
	if err != nil || fmt.Sprint(a) != fmt.Sprint(b) {
		t.Fatalf("new %v, loaded %v (%v)", a, b, err)
	}
	bad := nanoSpec()
	bad.HeadDim = 7
	if _, err := NewModel(ctx, bad, 1, LoadOptions{}); err == nil || !strings.Contains(err.Error(), "head_dim") {
		t.Fatalf("odd head_dim: %v", err)
	}
	if _, err := NewModel(ctx, nanoSpec(), 1, LoadOptions{BudgetBytes: 1024}); !errors.Is(err, ErrCapacity) {
		t.Fatalf("tiny budget: %v", err)
	}
}

// gpt2ByteRunes is GPT-2's bytes_to_unicode table.
func gpt2ByteRunes() [256]rune {
	var out [256]rune
	n := 0
	for b := 0; b < 256; b++ {
		if (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF) {
			out[b] = rune(b)
		} else {
			out[b] = rune(256 + n)
			n++
		}
	}
	return out
}

func TestTokenizerRoundTrip(t *testing.T) {
	dir := harness(t)
	var vocab strings.Builder
	vocab.WriteString("{")
	for i, r := range gpt2ByteRunes() {
		piece := string(r)
		switch r {
		case '"':
			piece = `\"`
		case '\\':
			piece = `\\`
		}
		vocab.WriteString(`"` + piece + `":` + fmt.Sprint(i) + ",")
	}
	vocab.WriteString(`"he":256,"ll":257,"<|endoftext|>":258}`)
	if err := os.WriteFile(filepath.Join(dir, "vocab.json"), []byte(vocab.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "merges.txt"), []byte("#version: 0.2\nh e\nl l\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	id, err := load("model.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Tokenize(ctx, id, "hello"); err == nil || !strings.Contains(err.Error(), "no tokenizer") {
		t.Fatalf("before LoadTokenizer: %v", err)
	}
	if err := LoadTokenizer(ctx, id, "missing.json", "merges.txt"); err == nil || !strings.Contains(err.Error(), "missing file") {
		t.Fatalf("missing vocab: %v", err)
	}
	if err := LoadTokenizer(ctx, id, "vocab.json", "merges.txt"); err != nil {
		t.Fatal(err)
	}
	ids, err := Tokenize(ctx, id, "hello héllo")
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) < 3 || ids[0] != 256 || ids[1] != 257 || ids[2] != 'o' {
		t.Fatalf("ids %v", ids)
	}
	text, err := Detokenize(ctx, id, ids)
	if err != nil || text != "hello héllo" {
		t.Fatalf("detokenize: %q %v", text, err)
	}
	if _, err := Detokenize(ctx, id, []uint32{999}); err == nil || !strings.Contains(err.Error(), "outside the vocabulary") {
		t.Fatalf("id past the vocabulary: %v", err)
	}
	// A generation cut off inside "é" (0xC3 0xA9): strict refuses, lossy shows U+FFFD.
	cut := append(append([]uint32{}, ids[:3]...), 0xC3)
	if _, err := Detokenize(ctx, id, cut); err == nil || !strings.Contains(err.Error(), "utf-8") {
		t.Fatalf("cut codepoint: %v", err)
	}
	if text, err := DetokenizeLossy(ctx, id, cut); err != nil || text != "hello\uFFFD" {
		t.Fatalf("lossy: %q %v", text, err)
	}
	if text, err := DetokenizeLossy(ctx, id, ids); err != nil || text != "hello héllo" {
		t.Fatalf("lossy of valid ids: %q %v", text, err)
	}
	eot, err := TokenID(ctx, id, EndOfText)
	if err != nil || eot != 258 {
		t.Fatalf("TokenID(EndOfText) = %d %v", eot, err)
	}
	if _, err := TokenID(ctx, id, "hello"); err == nil || !strings.Contains(err.Error(), "no vocabulary piece") {
		t.Fatalf("absent piece: %v", err)
	}
	special, err := Tokenize(ctx, id, EndOfText)
	if err != nil || len(special) < 2 {
		t.Fatalf("special text is ordinary text: %v %v", special, err)
	}
	for _, v := range special {
		if v == eot {
			t.Fatalf("Tokenize emitted the special id: %v", special)
		}
	}
}

func TestTokenizerJSONRoundTrip(t *testing.T) {
	dir := harness(t)
	runes := gpt2ByteRunes()
	var vocab strings.Builder
	vocab.WriteString("{")
	for i, r := range runes {
		if i > 0 {
			vocab.WriteString(",")
		}
		piece := string(r)
		switch r {
		case '"':
			piece = `\"`
		case '\\':
			piece = `\\`
		}
		vocab.WriteString(`"` + piece + `":` + fmt.Sprint(i))
	}
	eAcute := string([]rune{runes[0xC3], runes[0xA9]})
	vocab.WriteString(`,"he":256,"ll":257,"` + eAcute + `":258}`)

	qwenRegex := `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	escapedRegex := strings.ReplaceAll(qwenRegex, `\`, `\\`)
	tokJSON := fmt.Sprintf(`{
		"version": "1.0",
		"normalizer": {"type": "NFC"},
		"pre_tokenizer": {
			"type": "Sequence",
			"pretokenizers": [
				{"type": "Split", "pattern": {"Regex": "%s"}, "behavior": "Isolated", "invert": false},
				{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
			]
		},
		"added_tokens": [
			{"id": 1000, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 1001, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
		],
		"model": {
			"type": "BPE",
			"vocab": %s,
			"merges": [
				["h", "e"],
				["l", "l"],
				["%s", "%s"]
			]
		}
	}`, escapedRegex, vocab.String(), string(runes[0xC3]), string(runes[0xA9]))

	if err := os.WriteFile(filepath.Join(dir, "qwen35.json"), []byte(tokJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "bad.json"), []byte(`{"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"model":{"type":"Unigram","vocab":[]}}`), 0o644); err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	id, err := load("model.safetensors")
	if err != nil {
		t.Fatal(err)
	}

	if err := LoadTokenizerJSON(ctx, id, "bad.json"); err == nil || !strings.Contains(err.Error(), "Unigram") {
		t.Fatalf("expected Unigram refusal, got %v", err)
	}
	if err := LoadTokenizerJSON(ctx, id, "qwen35.json"); err != nil {
		t.Fatal(err)
	}

	// Non-NFC input (e + combining acute) normalizes to precomposed é -> id 258.
	nfdIDs, err := Tokenize(ctx, id, "e\u0301")
	if err != nil {
		t.Fatal(err)
	}
	if len(nfdIDs) != 1 || nfdIDs[0] != 258 {
		t.Fatalf("expected [258] for NFC-normalized e+acute, got %v", nfdIDs)
	}

	// CJK and emoji round-trip.
	for _, sample := range []string{"你好世界", "🙂🚀", "café 123"} {
		ids, err := Tokenize(ctx, id, sample)
		if err != nil {
			t.Fatalf("Tokenize(%q): %v", sample, err)
		}
		got, err := Detokenize(ctx, id, ids)
		if err != nil || got != sample {
			t.Fatalf("round-trip %q -> %q (%v)", sample, got, err)
		}
	}

	// Piece ID lookup for added tokens.
	imStart, err := TokenID(ctx, id, "<|im_start|>")
	if err != nil || imStart != 1000 {
		t.Fatalf("TokenID(<|im_start|>) = %d, %v", imStart, err)
	}

	// Special-token-aware encoding and decoding (both keeping and skipping special tokens).
	prompt := "<|im_start|>hello<|im_end|>"
	ids, err := TokenizeWithSpecial(ctx, id, prompt)
	if err != nil {
		t.Fatal(err)
	}
	wantIDs := []uint32{1000, 256, 257, 'o', 1001}
	if len(ids) != len(wantIDs) {
		t.Fatalf("TokenizeWithSpecial: got %v, want %v", ids, wantIDs)
	}
	for i := range wantIDs {
		if ids[i] != wantIDs[i] {
			t.Fatalf("TokenizeWithSpecial[%d]: got %d, want %d (%v)", i, ids[i], wantIDs[i], ids)
		}
	}
	if got, err := Detokenize(ctx, id, ids); err != nil || got != prompt {
		t.Fatalf("Detokenize: %q %v", got, err)
	}
	if got, err := DetokenizeSkipSpecial(ctx, id, ids); err != nil || got != "hello" {
		t.Fatalf("DetokenizeSkipSpecial: %q %v", got, err)
	}

	// Lossy decode with cut UTF-8 byte before <|im_end|>.
	cut := []uint32{1000, 256, 257, 'o', 0xC3, 1001}
	if got, err := DetokenizeLossy(ctx, id, cut); err != nil || got != "<|im_start|>hello\uFFFD<|im_end|>" {
		t.Fatalf("DetokenizeLossy: %q %v", got, err)
	}
	if got, err := DetokenizeSkipSpecialLossy(ctx, id, cut); err != nil || got != "hello\uFFFD" {
		t.Fatalf("DetokenizeSkipSpecialLossy: %q %v", got, err)
	}
}
