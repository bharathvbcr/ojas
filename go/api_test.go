package ojas

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/bharathvbcr/gusset"
)

// The checked-in nanolab model ojas-capi's tests use: 2 layers, d 16,
// 2 x 8 heads, vocab 64, block 32, init seed 1337.
const (
	fixturePath = "../ojas-capi/tests/fixtures/nano.safetensors"
	testSeq     = 8
	testVocab   = 64
)

func nanoSpec() ModelSpec {
	return ModelSpec{Vocab: 64, NEmbd: 16, NLayer: 2, NHead: 2, NKVHead: 2, HeadDim: 8, Hidden: 64, MaxSeq: 32, RopeBase: 10000, RMSEps: 1e-6}
}

// harness closes the handle, drops every model, and sets a new root that
// holds the fixture as model.safetensors and a token bin as tokens.bin.
func harness(t *testing.T) string {
	t.Helper()
	if err := Close(context.Background()); err != nil {
		t.Fatalf("close: %v", err)
	}
	engineReset()
	dir := t.TempDir()
	if err := SetModelRoot(context.Background(), dir); err != nil {
		t.Fatal(err)
	}
	installModel(t, dir, "model.safetensors")
	writeBin(t, dir, "tokens.bin")
	t.Cleanup(func() { _ = Close(context.Background()) })
	return dir
}

func installModel(t *testing.T, dir, name string) {
	t.Helper()
	body, err := os.ReadFile(fixturePath)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, name), body, 0o644); err != nil {
		t.Fatal(err)
	}
}

// installNaNModel writes the fixture with blocks.0.norm1.weight[0] = NaN.
func installNaNModel(t *testing.T, dir, name string) {
	t.Helper()
	body, err := os.ReadFile(fixturePath)
	if err != nil {
		t.Fatal(err)
	}
	n := binary.LittleEndian.Uint64(body[:8])
	var header map[string]json.RawMessage
	if err := json.Unmarshal(body[8:8+n], &header); err != nil {
		t.Fatal(err)
	}
	var info struct {
		DataOffsets [2]uint64 `json:"data_offsets"`
	}
	if err := json.Unmarshal(header["blocks.0.norm1.weight"], &info); err != nil {
		t.Fatal(err)
	}
	at := 8 + n + info.DataOffsets[0]
	binary.LittleEndian.PutUint32(body[at:], math.Float32bits(float32(math.NaN())))
	if err := os.WriteFile(filepath.Join(dir, name), body, 0o644); err != nil {
		t.Fatal(err)
	}
}

// writeTensor is a valid one-tensor safetensors file with no spec.
func writeTensor(t *testing.T, dir, name string) string {
	t.Helper()
	header := []byte(`{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`)
	body := make([]byte, 8+len(header)+4)
	body[0] = byte(len(header))
	copy(body[8:], header)
	if err := os.WriteFile(filepath.Join(dir, name), body, 0o644); err != nil {
		t.Fatal(err)
	}
	return name
}

// writeBin is 4096 headerless uint16 ids below the fixture's vocabulary.
func writeBin(t *testing.T, dir, name string) {
	t.Helper()
	body := make([]byte, 2*4096)
	for i := 0; i < 4096; i++ {
		binary.LittleEndian.PutUint16(body[2*i:], uint16((i*7+i/64)%64))
	}
	if err := os.WriteFile(filepath.Join(dir, name), body, 0o644); err != nil {
		t.Fatal(err)
	}
}

func testConfig() TrainConfig {
	return NanolabTrainConfig("tokens.bin", 2, testSeq, 2, 7, Schedule{Kind: ScheduleCosine, Warmup: 2, Total: 40})
}

func trainedModel(t *testing.T, opts LoadOptions) uint64 {
	t.Helper()
	id, err := LoadModel(context.Background(), "model.safetensors", opts)
	if err != nil {
		t.Fatal(err)
	}
	if err := OpenTrainer(context.Background(), id, testConfig()); err != nil {
		t.Fatal(err)
	}
	return id
}

// tokenRows is rows x testSeq ids below the vocabulary.
func tokenRows(rows int) []uint32 {
	x := make([]uint32, rows*testSeq)
	for i := range x {
		x[i] = uint32((i*5 + 1) % testVocab)
	}
	return x
}

func load(path string) (uint64, error) {
	return LoadModel(context.Background(), path, LoadOptions{})
}

func TestPathEscapeAndMissingFile(t *testing.T) {
	harness(t)
	for _, path := range []string{"../secret.safetensors", "a/../../etc/passwd", "/etc/passwd"} {
		if _, err := load(path); err == nil || !(strings.Contains(err.Error(), "..") || strings.Contains(err.Error(), "relative") || strings.Contains(err.Error(), "escapes")) {
			t.Fatalf("LoadModel(%q) = %v", path, err)
		}
		if _, err := Inspect(context.Background(), path); err == nil || !(strings.Contains(err.Error(), "..") || strings.Contains(err.Error(), "relative") || strings.Contains(err.Error(), "escapes")) {
			t.Fatalf("Inspect(%q) = %v", path, err)
		}
	}
	if _, err := load("missing.safetensors"); err == nil || !strings.Contains(err.Error(), "missing file") {
		t.Fatalf("missing file: %v", err)
	}
	if _, err := TrainStep(context.Background(), 0); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Fatalf("unknown id: %v", err)
	}
}

// Inspect counts tensors from the header; LoadModel reads a real model and
// refuses a file without a spec.
func TestInspectAndLoadModel(t *testing.T) {
	dir := harness(t)
	writeTensor(t, dir, "one.safetensors")
	if n, err := Inspect(context.Background(), "one.safetensors"); err != nil || n != 1 {
		t.Fatalf("inspect one: %d %v", n, err)
	}
	n, err := Inspect(context.Background(), "model.safetensors")
	// 2 + 14 per layer (ojas_model::param_count).
	if err != nil || n != 2+14*2 {
		t.Fatalf("inspect model: %d %v", n, err)
	}
	if _, err := load("one.safetensors"); err == nil || !strings.Contains(err.Error(), "ojas.spec") {
		t.Fatalf("load without a spec: %v", err)
	}
	id, err := load("model.safetensors")
	if err != nil || id == 0 {
		t.Fatalf("load: %d %v", id, err)
	}
	// The reply names the model's tensors and the budget it was given: the
	// caller's, or the 1 GiB default (a CPU model is never planned down).
	for _, c := range []struct{ asked, want uint64 }{{64 << 20, 64 << 20}, {0, 1 << 30}} {
		info, err := LoadModelInfo(context.Background(), "model.safetensors", LoadOptions{BudgetBytes: c.asked})
		if err != nil || info.ID == 0 || info.Tensors != 2+14*2 || info.BudgetBytes != c.want {
			t.Fatalf("LoadModelInfo(budget %d) = %+v, %v; want budget %d", c.asked, info, err, c.want)
		}
		if err := Free(context.Background(), info.ID); err != nil {
			t.Fatal(err)
		}
	}
}

// A model-creating reply is exactly id, tensors and budget; any other
// length is refused, not read as zeros.
func TestDecodeModelInfo(t *testing.T) {
	out := binary.LittleEndian.AppendUint64(nil, 7)
	out = binary.LittleEndian.AppendUint32(out, 30)
	out = binary.LittleEndian.AppendUint64(out, 5<<30)
	info, err := decodeModelInfo(out)
	if err != nil || info != (ModelInfo{ID: 7, Tensors: 30, BudgetBytes: 5 << 30}) {
		t.Fatalf("decode: %+v %v", info, err)
	}
	for _, n := range []int{0, 12, 19, 21} {
		if _, err := decodeModelInfo(make([]byte, n)); err == nil {
			t.Fatalf("a %d-byte reply decoded", n)
		}
	}
}

func TestDoubleFree(t *testing.T) {
	harness(t)
	id, err := load("model.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if err := Free(context.Background(), id); err != nil {
		t.Fatal(err)
	}
	if err := Free(context.Background(), id); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Fatalf("double free: %v", err)
	}
	if err := Free(context.Background(), 0); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Fatalf("unknown id: %v", err)
	}
}

func TestSessionCap(t *testing.T) {
	harness(t)
	ids := make([]uint64, 0, 64)
	for i := 0; i < 64; i++ {
		id, err := load("model.safetensors")
		if err != nil {
			t.Fatal(err)
		}
		ids = append(ids, id)
	}
	if _, err := load("model.safetensors"); !errors.Is(err, ErrCapacity) || !strings.Contains(err.Error(), "capacity exceeded") {
		t.Fatalf("cap: %v", err)
	}
	for _, id := range ids {
		if err := Free(context.Background(), id); err != nil {
			t.Fatal(err)
		}
	}
}

// The process memory ceiling caps every model's budget: a BudgetBytes above
// it is ErrCapacity at load. SetMemoryCeiling refuses 0 and refuses while a
// model is open; once the model is freed it takes effect, and the larger
// budget then loads.
func TestMemoryCeilingRoundTripsAndRefusesWhileAModelIsOpen(t *testing.T) {
	harness(t)
	ctx := context.Background()
	t.Cleanup(func() {
		if err := Close(ctx); err != nil {
			t.Errorf("close: %v", err)
		}
		if err := SetMemoryCeiling(ctx, DefaultMemoryCeiling); err != nil {
			t.Errorf("restore the default ceiling: %v", err)
		}
	})
	const big = 2 << 30
	if err := SetMemoryCeiling(ctx, 0); err == nil || !strings.Contains(err.Error(), "0 bytes") {
		t.Fatalf("zero ceiling: %v", err)
	}
	if _, err := LoadModel(ctx, "model.safetensors", LoadOptions{BudgetBytes: big}); !errors.Is(err, ErrCapacity) || !strings.Contains(err.Error(), "process ceiling") {
		t.Fatalf("budget above the default ceiling: %v", err)
	}
	id, err := load("model.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if err := SetMemoryCeiling(ctx, big); err == nil || !strings.Contains(err.Error(), "free them first") {
		t.Fatalf("ceiling change with a model open: %v", err)
	}
	if err := Free(ctx, id); err != nil {
		t.Fatal(err)
	}
	if err := SetMemoryCeiling(ctx, big); err != nil {
		t.Fatalf("ceiling change with no model open: %v", err)
	}
	id, err = LoadModel(ctx, "model.safetensors", LoadOptions{BudgetBytes: big})
	if err != nil {
		t.Fatalf("budget under the raised ceiling: %v", err)
	}
	if err := Free(ctx, id); err != nil {
		t.Fatal(err)
	}
	if err := SetMemoryCeiling(ctx, DefaultMemoryCeiling); err != nil {
		t.Fatalf("restore: %v", err)
	}
}

func TestCloseEmpty(t *testing.T) {
	if err := Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	harness(t)
	id, err := load("model.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if err := Free(context.Background(), id); err != nil {
		t.Fatal(err)
	}
	if err := Close(context.Background()); err != nil {
		t.Fatal(err)
	}
}

// A step returns the model's loss and moves the step count; another batch
// gives another loss; a step before OpenTrainer or with the wrong seq is
// refused and the model stays.
func TestTrainStepLossAndShape(t *testing.T) {
	harness(t)
	id, err := load("model.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := TrainStep(context.Background(), id); err == nil || !strings.Contains(err.Error(), "no trainer") {
		t.Fatalf("step before OpenTrainer: %v", err)
	}
	if err := OpenTrainer(context.Background(), id, testConfig()); err != nil {
		t.Fatal(err)
	}
	got, err := TrainStep(context.Background(), id)
	if err != nil {
		t.Fatal(err)
	}
	if got.Loss <= 0 || math.IsNaN(float64(got.Loss)) || math.IsInf(float64(got.Loss), 0) || got.Step != 1 || got.Tokens != 2*2*testSeq {
		t.Fatalf("step = %+v", got)
	}
	if got.MatrixLR <= 0 || got.MatrixLR > 0.025 || got.AdamLR <= 0 || got.AdamLR > 6e-4 {
		t.Fatalf("lrs = %+v", got)
	}
	x := tokenRows(2)
	y := append([]uint32(nil), x...)
	tok, err := TrainStepTokens(context.Background(), id, testSeq, [][]uint32{x}, [][]uint32{y})
	if err != nil {
		t.Fatal(err)
	}
	for i := range y {
		y[i] = (y[i] + 3) % testVocab
	}
	other, err := TrainStepTokens(context.Background(), id, testSeq, [][]uint32{x}, [][]uint32{y})
	if err != nil {
		t.Fatal(err)
	}
	if tok.Loss == other.Loss || other.Step != 3 {
		t.Fatalf("tokens: %+v then %+v", tok, other)
	}
	if _, err := TrainStepTokens(context.Background(), id, testSeq-1, [][]uint32{x[:14]}, [][]uint32{y[:14]}); err == nil || !strings.Contains(err.Error(), "shape") {
		t.Fatalf("wrong seq: %v", err)
	}
	if err := Free(context.Background(), id); err != nil {
		t.Fatal(err)
	}
}

// Go refuses token batches it cannot encode before calling the engine.
func TestTrainStepTokensRejectsRaggedBatches(t *testing.T) {
	harness(t)
	id := trainedModel(t, LoadOptions{})
	x := tokenRows(1)
	for name, c := range map[string]struct {
		seq  uint32
		x, y [][]uint32
	}{
		"seq 0":         {0, [][]uint32{x}, [][]uint32{x}},
		"no batches":    {testSeq, nil, nil},
		"x and y count": {testSeq, [][]uint32{x, x}, [][]uint32{x}},
		"x and y len":   {testSeq, [][]uint32{x}, [][]uint32{x[:7]}},
		"not seq rows":  {testSeq, [][]uint32{x[:7]}, [][]uint32{x[:7]}},
		"empty batch":   {testSeq, [][]uint32{{}}, [][]uint32{{}}},
	} {
		if _, err := TrainStepTokens(context.Background(), id, c.seq, c.x, c.y); err == nil || !strings.HasPrefix(err.Error(), "ojas: ") {
			t.Errorf("%s: %v", name, err)
		}
	}
	if err := Free(context.Background(), id); err != nil {
		t.Fatal(err)
	}
}

// TestConcurrentLoadStepGenerateFreeOneHandle hammers the one gusset
// handle this package opens (pool size 1) from many goroutines. Expected
// contention is unknown-model and capacity errors, not a deadlock.
func TestConcurrentLoadStepGenerateFreeOneHandle(t *testing.T) {
	const (
		goroutines = 32
		rounds     = 8
	)
	harness(t)
	seed := trainedModel(t, LoadOptions{})
	stepStarted := time.Now()
	if _, err := TrainStep(context.Background(), seed); err != nil {
		t.Fatal(err)
	}
	t.Logf("one TrainStep took %s", time.Since(stepStarted))
	x := [][]uint32{tokenRows(1)}

	var (
		wg     sync.WaitGroup
		issued sync.Map
		errs   = make(chan error, goroutines)
	)
	issued.Store(seed, -1)
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			fail := func(format string, args ...any) {
				errs <- fmt.Errorf("goroutine %d: "+format, append([]any{g}, args...)...)
			}
			tolerated := func(err error) bool {
				return err != nil && (strings.Contains(err.Error(), "unknown model") || strings.Contains(err.Error(), "capacity exceeded"))
			}
			for r := 0; r < rounds; r++ {
				id, err := load("model.safetensors")
				if err != nil {
					if !tolerated(err) {
						fail("load: %v", err)
						return
					}
				} else {
					if _, dup := issued.LoadOrStore(id, struct{}{}); dup {
						fail("id %d reused", id)
						return
					}
					if err := OpenTrainer(context.Background(), id, testConfig()); err != nil {
						fail("open trainer: %v", err)
						return
					}
					if _, err := TrainStepTokens(context.Background(), id, testSeq, x, x); err != nil {
						fail("step: %v", err)
						return
					}
					if tok, err := Generate(context.Background(), id, []float32{0, 2, 1}); err != nil || tok != 1 {
						fail("generate: tok=%d err=%v", tok, err)
						return
					}
					if _, err := GenerateGreedy(context.Background(), id, []uint32{1, 2}); err != nil {
						fail("greedy: %v", err)
						return
					}
					if err := Free(context.Background(), id); err != nil {
						fail("free: %v", err)
						return
					}
				}
				if _, err := TrainStepTokens(context.Background(), seed, testSeq, x, x); err != nil && !tolerated(err) {
					fail("seed step: %v", err)
					return
				}
				if _, err := Generate(context.Background(), seed, []float32{3, 1}); err != nil && !tolerated(err) {
					fail("seed generate: %v", err)
					return
				}
				if g%4 == 0 {
					if err := Free(context.Background(), seed); err != nil && !tolerated(err) {
						fail("seed free: %v", err)
						return
					}
				}
			}
		}(g)
	}
	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(60 * time.Second):
		t.Fatal("deadlock: LoadModel, TrainStep, Generate, and Free on one pool-size-1 handle did not finish within 60s")
	}
	close(errs)
	for err := range errs {
		t.Error(err)
	}

	id := trainedModel(t, LoadOptions{})
	if _, err := TrainStep(context.Background(), id); err != nil {
		t.Fatal(err)
	}
	if tok, err := Generate(context.Background(), id, []float32{0, 2, 1}); err != nil || tok != 1 {
		t.Fatalf("generate after hammer: tok=%d err=%v", tok, err)
	}
	if err := Free(context.Background(), id); err != nil {
		t.Fatal(err)
	}
	if err := Free(context.Background(), seed); err != nil && !strings.Contains(err.Error(), "unknown model") {
		t.Fatal(err)
	}
}

func TestConcurrentSessionStress(t *testing.T) {
	const goroutines = 64
	const rounds = 25
	if err := Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	if err := SetPoolSize(1); err != nil {
		t.Fatal(err)
	}
	if poolSize.Load() != 1 {
		t.Fatalf("stress pool size %d, want 1", poolSize.Load())
	}
	harness(t)
	// 80 rows of 8 ids, twice: past the inline limit, so the buffer path.
	big := [][]uint32{tokenRows(80)}
	small := [][]uint32{tokenRows(1)}
	var (
		wg     sync.WaitGroup
		issued sync.Map
		errs   = make(chan error, goroutines)
	)
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			fail := func(format string, args ...any) {
				errs <- fmt.Errorf("goroutine %d: "+format, append([]any{g}, args...)...)
			}
			gone := func(err error) bool {
				if err == nil {
					return false
				}
				msg := err.Error()
				return strings.Contains(msg, "handle is closed") || strings.Contains(msg, "unknown model")
			}
			for r := 0; r < rounds; r++ {
				id, err := load("model.safetensors")
				if err != nil {
					if strings.Contains(err.Error(), "capacity exceeded") || gone(err) {
						continue
					}
					fail("load: %v", err)
					return
				}
				if _, dup := issued.LoadOrStore(id, g); dup {
					fail("id %d reused", id)
					return
				}
				if err := OpenTrainer(context.Background(), id, testConfig()); err != nil {
					if gone(err) {
						continue
					}
					fail("open trainer: %v", err)
					return
				}
				if _, err := TrainStepTokens(context.Background(), id, testSeq, small, small); err != nil {
					if gone(err) {
						continue
					}
					fail("step: %v", err)
					return
				}
				if r%5 == 0 {
					if _, err := TrainStepTokens(context.Background(), id, testSeq, big, big); err != nil {
						if gone(err) {
							continue
						}
						fail("buffer step: %v", err)
						return
					}
				}
				if tok, err := Generate(context.Background(), id, []float32{0, 2, 1}); err != nil || tok != 1 {
					if gone(err) {
						continue
					}
					fail("generate: %d %v", tok, err)
					return
				}
				if _, err := GenerateGreedy(context.Background(), id, []uint32{0, 1}); err != nil {
					if gone(err) {
						continue
					}
					fail("greedy: %v", err)
					return
				}
				if (g+r)%7 == 0 {
					if err := Close(context.Background()); err != nil {
						fail("close: %v", err)
						return
					}
					if err := Close(context.Background()); err != nil {
						fail("double close: %v", err)
						return
					}
				}
				if err := Free(context.Background(), id); err != nil {
					// Close already dropped every session. A second owner must
					// not still count toward the cap.
					if gone(err) {
						continue
					}
					fail("free: %v", err)
					return
				}
				if err := Free(context.Background(), id); err == nil || !gone(err) {
					fail("double free: %v", err)
					return
				}
				if _, err := Generate(context.Background(), id, []float32{1}); err == nil || !strings.Contains(err.Error(), "unknown model") {
					if gone(err) {
						continue
					}
					fail("generate after free: %v", err)
					return
				}
			}
		}(g)
	}
	finished := make(chan struct{})
	go func() {
		wg.Wait()
		close(finished)
	}()
	select {
	case <-finished:
	case <-time.After(4 * time.Minute):
		t.Fatal("watchdog: 64 goroutines on a pool of size 1 did not finish within 4m")
	}
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	// Every session was freed, so the whole cap is available again.
	ids := make([]uint64, 0, 64)
	for i := 0; i < 64; i++ {
		id, err := load("model.safetensors")
		if err != nil {
			t.Fatalf("load %d after stress: %v", i, err)
		}
		ids = append(ids, id)
	}
	if _, err := load("model.safetensors"); err == nil || !strings.Contains(err.Error(), "capacity exceeded") {
		t.Fatalf("cap after stress: %v", err)
	}
	for _, id := range ids {
		if err := Free(context.Background(), id); err != nil {
			t.Fatal(err)
		}
	}
	// Close during Generate must not leave a session counted after it returns.
	freed, err := load("model.safetensors")
	if err != nil {
		t.Fatalf("cap stayed occupied after Close: %v", err)
	}
	if err := Free(context.Background(), freed); err != nil {
		t.Fatal(err)
	}
}

func TestMalformedInputsAreErrors(t *testing.T) {
	dir := harness(t)
	id := trainedModel(t, LoadOptions{})
	for _, path := range []string{"", "a\x00b", "\xff\xfe", "model.safetensors/", strings.Repeat("a", 4096), strings.Repeat("a", 4097)} {
		if _, err := load(path); err == nil {
			t.Errorf("LoadModel(%q) succeeded", path)
		}
		if _, err := Inspect(context.Background(), path); err == nil {
			t.Errorf("Inspect(%q) succeeded", path)
		}
	}
	x := tokenRows(1)
	bad := append([]uint32(nil), x...)
	bad[2] = testVocab
	steps := map[string][2][][]uint32{
		"id past the vocabulary":     {{bad}, {x}},
		"target past the vocabulary": {{x}, {bad}},
	}
	for name, xy := range steps {
		if _, err := TrainStepTokens(context.Background(), id, testSeq, xy[0], xy[1]); err == nil {
			t.Errorf("%s: step succeeded", name)
		}
	}
	samples := map[string]SampleOptions{
		"nan temperature":      {Temperature: float32(math.NaN()), MaxNewTokens: 1},
		"negative temperature": {Temperature: -1, MaxNewTokens: 1},
		"top_p past 1":         {Temperature: 1, TopP: 2, MaxNewTokens: 1},
		"stop past vocabulary": {MaxNewTokens: 1, Stop: []uint32{testVocab}},
		"past the context":     {MaxNewTokens: 40},
	}
	for name, opts := range samples {
		if _, err := GenerateIDs(context.Background(), id, []uint32{1}, opts); err == nil {
			t.Errorf("%s: sample succeeded", name)
		}
	}
	if _, err := Generate(context.Background(), id, nil); err == nil {
		t.Error("empty logits returned a token")
	}
	if _, err := Generate(context.Background(), id, []float32{float32(math.Inf(-1)), 0}); !errors.Is(err, ErrNonFinite) {
		t.Errorf("inf logit: %v", err)
	}
	if _, err := GenerateGreedy(context.Background(), id, nil); err == nil {
		t.Error("empty prompt returned a token")
	}
	if _, err := TrainStep(context.Background(), math.MaxUint64); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Errorf("unknown id step: %v", err)
	}
	if err := Free(context.Background(), math.MaxUint64); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Errorf("unknown id free: %v", err)
	}
	if err := SetModelRoot(context.Background(), ""); err == nil {
		t.Error("empty model root accepted")
	}
	if err := SetModelRoot(context.Background(), dir+"\x00x"); err == nil {
		t.Error("NUL model root accepted")
	}
	if err := SetModelRoot(context.Background(), dir); err != nil {
		t.Fatal(err)
	}
	if err := Free(context.Background(), id); err != nil {
		t.Fatal(err)
	}
}

// Caller-logits argmax is unchanged; greedy generation reads the model, so
// its token is in the vocabulary and an id outside it is refused.
func TestGenerateNaNAndGreedy(t *testing.T) {
	harness(t)
	id, err := load("model.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	token, err := Generate(context.Background(), id, []float32{0.1, 2.5, 0.2})
	if err != nil {
		t.Fatal(err)
	}
	if token != 1 {
		t.Fatalf("argmax = %d", token)
	}
	if _, err := Generate(context.Background(), id, []float32{float32(math.NaN()), float32(math.NaN())}); !errors.Is(err, ErrNonFinite) || !strings.Contains(err.Error(), "non-finite") {
		t.Fatalf("nan logits: %v", err)
	}
	next, err := GenerateGreedy(context.Background(), id, []uint32{0})
	if err != nil {
		t.Fatal(err)
	}
	if next >= testVocab {
		t.Fatalf("greedy token %d", next)
	}
	ids, err := GenerateIDs(context.Background(), id, []uint32{0}, SampleOptions{MaxNewTokens: 3})
	if err != nil || len(ids) != 3 || ids[0] != next {
		t.Fatalf("greedy ids %v %v, first %d", ids, err, next)
	}
	if _, err := GenerateGreedy(context.Background(), id, []uint32{testVocab}); err == nil {
		t.Fatal("out of range prompt returned a token")
	}
}

func enableDiagnosticEngine(t *testing.T) {
	t.Helper()
	if err := Close(context.Background()); err != nil {
		t.Fatalf("close before enabling diagnostic engine: %v", err)
	}
	prev := openHandleHook
	openHandleHook = func(opts ...gusset.Option) (*gusset.Handle, error) {
		return gusset.Open(append(opts, gusset.WithDiagnosticEngine())...)
	}
	t.Cleanup(func() {
		_ = Close(context.Background())
		openHandleHook = prev
	})
}

func poisonHandle(ctx context.Context) error {
	_, err := callEngine(ctx, 0, []byte{1})
	return err
}

func assertWrappedPoisonError(t *testing.T, err error) {
	t.Helper()
	if !errors.Is(err, gusset.ErrPoisoned) {
		t.Fatalf("expected errors.Is(err, gusset.ErrPoisoned), got: %v", err)
	}
	msg := err.Error()
	if strings.Contains(msg, "gusset error [3]: ") {
		t.Fatalf("poisoned error leaked bare sentinel formatting: %q", msg)
	}
	if !strings.Contains(msg, "ojas.Close(ctx)") {
		t.Fatalf("poisoned error does not instruct caller to run ojas.Close(ctx): %q", msg)
	}
}

func TestPoisonDropsSession(t *testing.T) {
	dir := harness(t)
	enableDiagnosticEngine(t)
	id, err := load("model.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	// Close calls engineReset before it returns, so a Free after Close
	// passes even when this reset left the session in the table.
	engineReset()
	if err := Free(context.Background(), id); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Fatalf("reset dropped nothing: %v", err)
	}
	id = trainedModel(t, LoadOptions{})
	err = poisonHandle(context.Background())
	if !errors.Is(err, gusset.ErrPanic) {
		t.Fatalf("panic: %v", err)
	}
	_, err = TrainStep(context.Background(), id)
	assertWrappedPoisonError(t, err)
	if err := Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	if err := SetModelRoot(context.Background(), dir); err != nil {
		t.Fatal(err)
	}
	if err := Free(context.Background(), id); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Fatalf("freed session survived poison: %v", err)
	}
}

func TestPoisonMultiWorkerIsolatesInFlightAndCloseDropsSessions(t *testing.T) {
	dir := harness(t)
	enableDiagnosticEngine(t)
	if err := SetPoolSize(2); err != nil {
		t.Fatalf("SetPoolSize(2): %v", err)
	}
	t.Cleanup(func() {
		_ = Close(context.Background())
		_ = SetPoolSize(1)
	})

	ctx := context.Background()
	id, err := load("model.safetensors")
	if err != nil {
		t.Fatal(err)
	}

	// Start an in-flight sibling call on worker 1 using gusset's diagnostic
	// sleep mode (mode 5, 25 iterations * 10ms = 250ms).
	siblingDone := make(chan error, 1)
	go func() {
		_, callErr := callEngine(ctx, 0, []byte{5, 25})
		siblingDone <- callErr
	}()

	// Give worker 1 a moment to enter Rust before worker 2 panics.
	time.Sleep(30 * time.Millisecond)

	if err := poisonHandle(ctx); !errors.Is(err, gusset.ErrPanic) {
		t.Fatalf("panic on worker 2: %v", err)
	}

	// New submissions must fail fast with the wrapped poison error while
	// worker 1 is still active.
	assertWrappedPoisonError(t, Free(ctx, id))

	// Confirm TABLE.sessions was NOT cleared by the panic while the sibling
	// call is still in flight, by probing opGenerate for id on an independent
	// gusset handle against the same process-global session table.
	probe, err := gusset.Open(gusset.WithPoolSize(1))
	if err != nil {
		t.Fatalf("open probe handle: %v", err)
	}
	defer probe.Close()

	payload := make([]byte, 0, 16+3*4)
	payload = binary.LittleEndian.AppendUint64(payload, id)
	payload = binary.LittleEndian.AppendUint32(payload, genLogits)
	payload = binary.LittleEndian.AppendUint32(payload, 3)
	for _, v := range []float32{0.1, 2.5, 0.2} {
		payload = binary.LittleEndian.AppendUint32(payload, math.Float32bits(v))
	}
	out, err := probe.Call(gusset.ContextWithOpcode(ctx, opGenerate), payload)
	if err != nil {
		t.Fatalf("session was cleared before Close while sibling call was active: %v", err)
	}
	if len(out) != 4 || binary.LittleEndian.Uint32(out) != 1 {
		t.Fatalf("unexpected probe generate reply: %v", out)
	}

	// Verify sibling is still running or finishes cleanly, and Close drains
	// it before calling engineReset().
	if err := Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := <-siblingDone; err != nil {
		t.Fatalf("in-flight sibling call failed after panic on another worker: %v", err)
	}

	// After Close, the session table must have been reset.
	if err := SetModelRoot(ctx, dir); err != nil {
		t.Fatal(err)
	}
	if err := Free(ctx, id); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Fatalf("session survived Close after poison: %v", err)
	}
}

func TestOpcode5RefusedOnDefaultArchive(t *testing.T) {
	harness(t)
	ctx := context.Background()
	id, err := load("model.safetensors")
	if err != nil {
		t.Fatal(err)
	}

	_, err = callEngine(ctx, 5, nil)
	if err == nil {
		t.Fatal("expected opcode 5 to be refused on default archive, got nil")
	}
	if errors.Is(err, gusset.ErrPanic) || errors.Is(err, gusset.ErrPoisoned) {
		t.Fatalf("opcode 5 must fail closed without panicking or poisoning: %v", err)
	}
	if !strings.Contains(err.Error(), "opcode 5") {
		t.Fatalf("expected unregistered/unknown opcode 5 error, got: %v", err)
	}

	// Handle must remain usable after the refused opcode 5 call.
	token, err := Generate(ctx, id, []float32{0.1, 2.5, 0.2})
	if err != nil || token != 1 {
		t.Fatalf("handle unusable after opcode 5 refusal: token=%d err=%v", token, err)
	}
	if err := Free(ctx, id); err != nil {
		t.Fatalf("Free after opcode 5 refusal: %v", err)
	}
}

func TestOverflowAndPoolSizeAreRefused(t *testing.T) {
	if err := fitUint32(int(math.MaxUint32) + 1); err == nil || !strings.Contains(err.Error(), "uint32") {
		t.Fatalf("len: %v", err)
	}
	if _, err := encodeTokens(0, 0, [][]uint32{{1}}, [][]uint32{{1}}); err == nil {
		t.Fatal("encode accepted seq 0")
	}
	if _, err := encodeTokens(0, 3, [][]uint32{{1, 2}}, [][]uint32{{1, 2}}); err == nil {
		t.Fatal("encode accepted a batch that is not whole rows")
	}
	if err := SetPoolSize(0); err == nil {
		t.Fatal("zero pool size")
	}
	if err := SetPoolSize(1); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadModel(nil, "model.safetensors", LoadOptions{}); err == nil || !strings.Contains(err.Error(), "nil context") {
		t.Fatalf("nil context: %v", err)
	}
}

// deviceLeg trains and samples on a device id and compares with a CPU id:
// each step's loss within 1e-4 relative, greedy ids equal. A NaN weight is
// ErrNonFinite from the step that hit it, and the next call on that model
// (SaveCheckpoint, which synchronizes) does not inherit it.
func deviceLeg(t *testing.T, dir string, device uint32) {
	ctx := context.Background()
	dev := trainedModel(t, LoadOptions{Device: device})
	cpu := trainedModel(t, LoadOptions{})
	near := func(a, b float32) bool {
		return math.Abs(float64(a-b)) <= 1e-4*math.Max(math.Abs(float64(b)), math.SmallestNonzeroFloat32)
	}
	for i := 0; i < 3; i++ {
		want, err := TrainStep(ctx, cpu)
		if err != nil {
			t.Fatalf("cpu step %d: %v", i, err)
		}
		got, err := TrainStep(ctx, dev)
		if err != nil {
			t.Fatalf("device step %d: %v", i, err)
		}
		if !near(got.Loss, want.Loss) || !near(got.GradNorm, want.GradNorm) || got.Step != want.Step || got.MatrixLR != want.MatrixLR {
			t.Fatalf("step %d: device %+v, cpu %+v", i, got, want)
		}
	}
	for _, prompt := range [][]uint32{{0}, {1}, {0, 1, 1}} {
		want, err := GenerateIDs(ctx, cpu, prompt, SampleOptions{MaxNewTokens: 3})
		if err != nil {
			t.Fatal(err)
		}
		got, err := GenerateIDs(ctx, dev, prompt, SampleOptions{MaxNewTokens: 3})
		if err != nil || fmt.Sprint(got) != fmt.Sprint(want) {
			t.Fatalf("greedy %v: device %v (%v), cpu %v", prompt, got, err, want)
		}
	}
	if tok, err := Generate(ctx, dev, []float32{0, 2, 1}); err != nil || tok != 1 {
		t.Fatalf("Generate on the device = %d, %v", tok, err)
	}
	installNaNModel(t, dir, "nan.safetensors")
	nan, err := LoadModel(ctx, "nan.safetensors", LoadOptions{Device: device})
	if err != nil {
		t.Fatal(err)
	}
	if err := OpenTrainer(ctx, nan, testConfig()); err != nil {
		t.Fatal(err)
	}
	if _, err := TrainStep(ctx, nan); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("NaN step on the device: %v", err)
	}
	if err := SaveCheckpoint(ctx, nan, "nan-ckpt"); err != nil {
		t.Fatalf("the call after a NaN step inherited it: %v", err)
	}
	for _, id := range []uint64{dev, cpu, nan} {
		if err := Free(ctx, id); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := TrainStep(ctx, dev); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Fatalf("step after free: %v", err)
	}
}

// DeviceWgpu trains and samples like a CPU model. With no wgpu adapter the
// load fails with a *RefusalError matching ErrDeviceUnavailable and leaves no
// session behind.
func TestWgpuSessionMatchesCPU(t *testing.T) {
	dir := harness(t)
	ctx := context.Background()
	probe, err := LoadModel(ctx, "model.safetensors", LoadOptions{Device: DeviceWgpu})
	if err != nil {
		var refusal *RefusalError
		if !errors.Is(err, ErrDeviceUnavailable) || !errors.As(err, &refusal) ||
			refusal.Device != RefusalDeviceWgpu || refusal.Reason != RefusalReasonNoDevice ||
			!strings.HasPrefix(refusal.Detail, "wgpu:") {
			t.Fatalf("wgpu load: %v", err)
		}
		if strings.Contains(err.Error(), "ojas:REFUSAL[") {
			t.Fatalf("wire header leaked into Error(): %v", err)
		}
		t.Logf("no wgpu adapter; checking the load failed closed: %v", err)
		ids := make([]uint64, 0, 64)
		for i := 0; i < 64; i++ {
			id, err := load("model.safetensors")
			if err != nil {
				t.Fatalf("load %d after a wgpu refusal: %v", i, err)
			}
			ids = append(ids, id)
		}
		for _, id := range ids {
			if err := Free(ctx, id); err != nil {
				t.Fatal(err)
			}
		}
		return
	}
	if err := Free(ctx, probe); err != nil {
		t.Fatal(err)
	}
	deviceLeg(t, dir, DeviceWgpu)
}

// isMetalNotLinked reports whether err is the refusal of an engine that links
// no Metal backend: ojas-metal lives in the tessl repository and reaches the
// engine only as an external provider registered for DeviceMetal, which this
// package's libgusset.a never does.
func isMetalNotLinked(err error) bool {
	var refusal *RefusalError
	return errors.Is(err, ErrDeviceUnavailable) && errors.As(err, &refusal) &&
		refusal.Class == RefusalClassDeviceUnavailable &&
		refusal.Device == RefusalDeviceMetal &&
		refusal.Reason == RefusalReasonNotCompiled &&
		strings.HasPrefix(refusal.Detail, "metal:")
}

// skipWithoutMetal4 loads and frees a Metal model. An engine that links no
// Metal backend (see isMetalNotLinked), or a Mac whose GPU has no Metal 4
// command queue, such as a GitHub-hosted runner's paravirtual GPU, skips the
// test. Any other load error fails it.
func skipWithoutMetal4(t *testing.T) {
	t.Helper()
	ctx := context.Background()
	probe, err := LoadModel(ctx, "model.safetensors", LoadOptions{Device: DeviceMetal})
	if err != nil {
		if isMetalNotLinked(err) {
			t.Skipf("this engine links no Metal backend: %v", err)
		}
		var refusal *RefusalError
		if errors.Is(err, ErrDeviceUnavailable) && errors.As(err, &refusal) &&
			refusal.Device == RefusalDeviceMetal && strings.Contains(refusal.Detail, "requires Metal 4") {
			t.Skipf("no Metal 4 device: %v", err)
		}
		t.Fatalf("metal load: %v", err)
	}
	if err := Free(ctx, probe); err != nil {
		t.Fatal(err)
	}
}

// DeviceMetal trains and samples like a CPU model when the engine has a Metal
// provider registered. This package's engine links none (ojas-metal is in the
// tessl repository), so on every platform the load fails with the Metal
// not_compiled *RefusalError and leaves no session.
func TestMetalSessionMatchesCPU(t *testing.T) {
	dir := harness(t)
	ctx := context.Background()
	id, err := LoadModel(ctx, "model.safetensors", LoadOptions{Device: DeviceMetal})
	if err != nil {
		if !isMetalNotLinked(err) {
			if runtime.GOOS != "darwin" {
				t.Fatalf("Metal off macOS: id=%d err=%v", id, err)
			}
			skipWithoutMetal4(t)
		}
		if strings.Contains(err.Error(), "ojas:REFUSAL[") {
			t.Fatalf("wire header leaked into Error(): %v", err)
		}
		cpu, err := load("model.safetensors")
		if err != nil {
			t.Fatalf("CPU load after a Metal refusal: %v", err)
		}
		if err := Free(ctx, cpu); err != nil {
			t.Fatal(err)
		}
		return
	}
	if err := Free(ctx, id); err != nil {
		t.Fatal(err)
	}
	deviceLeg(t, dir, DeviceMetal)
}

func TestCPUParallelThreadCountIsBounded(t *testing.T) {
	harness(t)
	for _, threads := range []uint32{1, 4, MaxCPUThreads} {
		id := trainedModel(t, LoadOptions{Device: DeviceCPUParallel, Threads: threads})
		if _, err := TrainStep(context.Background(), id); err != nil {
			t.Fatalf("threads %d step: %v", threads, err)
		}
		if err := Free(context.Background(), id); err != nil {
			t.Fatal(err)
		}
	}
	for _, threads := range []uint32{MaxCPUThreads + 1, 1 << 20, math.MaxUint32} {
		if id, err := LoadModel(context.Background(), "model.safetensors", LoadOptions{Device: DeviceCPUParallel, Threads: threads}); err == nil || !strings.Contains(err.Error(), "exceeds") {
			t.Fatalf("threads %d: id=%d err=%v", threads, id, err)
		}
	}
	if _, err := LoadModel(context.Background(), "model.safetensors", LoadOptions{Device: DeviceCPUParallel}); err == nil || !strings.Contains(err.Error(), "thread count is 0") {
		t.Fatalf("zero threads: %v", err)
	}
	// DeviceCPUAuto sizes its own pool; Threads is not read, so 0 loads.
	auto := trainedModel(t, LoadOptions{Device: DeviceCPUAuto})
	if _, err := TrainStep(context.Background(), auto); err != nil {
		t.Fatalf("auto step: %v", err)
	}
	if err := Free(context.Background(), auto); err != nil {
		t.Fatal(err)
	}
	for _, dev := range []uint32{DeviceMetal, DeviceWgpu} {
		if _, err := LoadModel(context.Background(), "model.safetensors", LoadOptions{Device: dev, Numerics: NumericsExact}); err == nil || !strings.Contains(err.Error(), "CPU") {
			t.Fatalf("NumericsExact on device %d: %v", dev, err)
		}
	}
	// NumericsFast is accepted on CPU as well as Metal and wgpu (never refused
	// for numerics placement; on a host without Metal/wgpu it may fail only at
	// device open).
	fastCPU := trainedModel(t, LoadOptions{Device: DeviceCPU, Numerics: NumericsFast})
	if err := Free(context.Background(), fastCPU); err != nil {
		t.Fatal(err)
	}
	for _, dev := range []uint32{DeviceMetal, DeviceWgpu} {
		id, err := LoadModel(context.Background(), "model.safetensors", LoadOptions{Device: dev, Numerics: NumericsFast})
		if err == nil {
			if freeErr := Free(context.Background(), id); freeErr != nil {
				t.Fatal(freeErr)
			}
		} else if strings.Contains(err.Error(), "Numerics") || strings.Contains(err.Error(), "numerics") {
			t.Fatalf("NumericsFast on device %d was refused for numerics: %v", dev, err)
		}
	}
}

func TestCancelledContextIsAContextError(t *testing.T) {
	harness(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if id, err := LoadModel(ctx, "model.safetensors", LoadOptions{}); err == nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("LoadModel on a cancelled context: id=%d err=%v", id, err)
	}
	expired, stop := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer stop()
	if _, err := Generate(expired, 1, []float32{0, 1}); err == nil || !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Generate past its deadline: %v", err)
	}
	// A refused call did not leave a session behind.
	id, err := load("model.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if err := Free(context.Background(), id); err != nil {
		t.Fatal(err)
	}
}

func TestPkgconfigNamesAppleFrameworks(t *testing.T) {
	repoRoot, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}

	// Read expected version from the vendored ffi/gusset crate manifest so
	// version bumps or overrides stay in sync with the workspace.
	manifestBytes, err := os.ReadFile(filepath.Join(repoRoot, "ffi", "gusset", "crates", "gusset", "Cargo.toml"))
	if err != nil {
		t.Fatalf("read ffi/gusset Cargo.toml: %v", err)
	}
	var expectedVersion string
	inPkg := false
	for _, line := range strings.Split(string(manifestBytes), "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "[package]" {
			inPkg = true
			continue
		}
		if strings.HasPrefix(trimmed, "[") {
			inPkg = false
		}
		if inPkg && strings.HasPrefix(trimmed, "version") {
			if parts := strings.SplitN(trimmed, "\"", 3); len(parts) >= 2 {
				expectedVersion = parts[1]
				break
			}
		}
	}
	if expectedVersion == "" {
		t.Fatal("could not determine gusset version from ffi/gusset/crates/gusset/Cargo.toml")
	}

	expectedTargetDir := filepath.Join(repoRoot, "target")
	if envTarget := os.Getenv("CARGO_TARGET_DIR"); envTarget != "" {
		if filepath.IsAbs(envTarget) {
			expectedTargetDir = filepath.Clean(envTarget)
		} else {
			expectedTargetDir = filepath.Clean(filepath.Join(repoRoot, envTarget))
		}
	}

	gen := func(t *testing.T, osName, profile string, extraEnv ...string) string {
		t.Helper()
		outDir := t.TempDir()
		cmd := exec.Command("./gen-pkgconfig.sh", "--os", osName, "--profile", profile, "--out", outDir)
		if len(extraEnv) > 0 {
			cmd.Env = append(os.Environ(), extraEnv...)
		}
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("gen-pkgconfig.sh --os %s --profile %s failed: %v\n%s", osName, profile, err, out)
		}
		body, err := os.ReadFile(filepath.Join(outDir, "gusset.pc"))
		if err != nil {
			t.Fatal(err)
		}
		text := string(body)
		if strings.Contains(text, "devtools/gusset") {
			t.Fatalf("generated gusset.pc (%s/%s) must not reference devtools/gusset:\n%s", osName, profile, text)
		}
		wantVer := "Version: " + expectedVersion
		if !strings.Contains(text, wantVer) {
			t.Fatalf("generated gusset.pc (%s/%s) must declare %q:\n%s", osName, profile, wantVer, text)
		}
		return text
	}

	debug := gen(t, "darwin", "debug")
	release := gen(t, "darwin", "release")
	for name, text := range map[string]string{"darwin/debug": debug, "darwin/release": release} {
		for _, fragment := range []string{"-framework Metal", "-framework Foundation", "-framework QuartzCore", "-framework CoreFoundation", "-framework CoreGraphics", "-framework Accelerate", "-framework AudioToolbox", "-framework AVFoundation", "-framework CoreMedia", "-framework CoreVideo", "-framework ImageIO", "-framework VideoToolbox", "-lobjc"} {
			if !strings.Contains(text, fragment) {
				t.Fatalf("%s gusset.pc missing %s", name, fragment)
			}
		}
	}
	wantDebugLib := "libdir=" + filepath.Join(expectedTargetDir, "debug")
	wantReleaseLib := "libdir=" + filepath.Join(expectedTargetDir, "release")
	if !strings.Contains(debug, wantDebugLib) || !strings.Contains(release, wantReleaseLib) {
		t.Fatalf("generated pc files do not name distinct expected profiles (want %q and %q):\ndebug:\n%s\nrelease:\n%s", wantDebugLib, wantReleaseLib, debug, release)
	}

	linux := gen(t, "linux", "debug")
	if strings.Contains(linux, "-framework") || !strings.Contains(linux, wantDebugLib) || !strings.Contains(linux, "-lgusset") {
		t.Fatalf("linux gusset.pc must link %s libgusset without Apple frameworks:\n%s", wantDebugLib, linux)
	}

	// Relative CARGO_TARGET_DIR must resolve to an absolute path in libdir.
	relCustom := gen(t, "linux", "release", "CARGO_TARGET_DIR=custom-rel-target")
	wantRelLib := "libdir=" + filepath.Join(repoRoot, "custom-rel-target", "release")
	if !strings.Contains(relCustom, wantRelLib) {
		t.Fatalf("relative CARGO_TARGET_DIR must resolve to %q:\n%s", wantRelLib, relCustom)
	}
}

// dirDigest is every entry under dir by relative path with a digest of its
// bytes (symlinks and directories by kind), so a refused save can be shown to
// have changed nothing.
func dirDigest(t *testing.T, dir string) map[string]string {
	t.Helper()
	out := map[string]string{}
	err := filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(dir, path)
		switch {
		case d.Type()&os.ModeSymlink != 0:
			out[rel] = "link"
		case d.IsDir():
			out[rel] = "dir"
		default:
			body, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			out[rel] = fmt.Sprintf("%x", sha256.Sum256(body))
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// SaveCheckpoint replaces an absent path, an empty directory and an earlier
// checkpoint, and refuses every other existing directory with all of its
// files unchanged.
func TestSaveCheckpointReplacesOnlyCheckpointDirectories(t *testing.T) {
	dir := harness(t)
	ctx := context.Background()
	id := trainedModel(t, LoadOptions{})
	if _, err := TrainStep(ctx, id); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(dir, "empty"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, target := range []string{"fresh", "empty", "fresh", "empty"} {
		if err := SaveCheckpoint(ctx, id, target); err != nil {
			t.Fatalf("save to %s: %v", target, err)
		}
		entries, err := os.ReadDir(filepath.Join(dir, target))
		if err != nil || len(entries) != 3 {
			t.Fatalf("%s holds %v, %v", target, entries, err)
		}
	}
	if err := os.MkdirAll(filepath.Join(dir, "runs", "a"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := SaveCheckpoint(ctx, id, "runs/a"); err != nil {
		t.Fatal(err)
	}
	for name, body := range map[string][]string{
		"notes":  {"log.txt"},
		"upper":  {"STATE.OJCK"},
		"nostat": {"model.safetensors"},
		"extra":  {"state.ojck", "extra.bin"},
	} {
		if err := os.Mkdir(filepath.Join(dir, name), 0o755); err != nil {
			t.Fatal(err)
		}
		for _, f := range body {
			if err := os.WriteFile(filepath.Join(dir, name, f), []byte("keep "+f), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := os.Symlink("runs", filepath.Join(dir, "runs-link")); err != nil {
		t.Fatal(err)
	}
	before := dirDigest(t, dir)
	for _, target := range []string{"runs", "notes", "upper", "nostat", "extra", "runs-link"} {
		err := SaveCheckpoint(ctx, id, target)
		if err == nil || !strings.Contains(err.Error(), "not a checkpoint directory") || !errors.Is(err, ErrTarget) {
			t.Fatalf("save to %s: %v", target, err)
		}
		if got := dirDigest(t, dir); !reflect.DeepEqual(got, before) {
			t.Fatalf("a refused save to %s changed the model root:\nbefore %v\nafter  %v", target, before, got)
		}
	}
	if err := Free(ctx, id); err != nil {
		t.Fatal(err)
	}
}

// A SaveCheckpoint whose caller gave up leaves the earlier checkpoint whole
// and no staging directory, and Close after it succeeds rather than leaving
// the process in the stuck-close state.
func TestCancelledSaveCheckpointThenCloseIsNotStuck(t *testing.T) {
	dir := harness(t)
	id := trainedModel(t, LoadOptions{})
	if err := SaveCheckpoint(context.Background(), id, "ckpt"); err != nil {
		t.Fatal(err)
	}
	before := dirDigest(t, dir)
	for i := 0; i < 20; i++ {
		ctx, cancel := context.WithCancel(context.Background())
		go func() {
			time.Sleep(time.Duration(i) * 100 * time.Microsecond)
			cancel()
		}()
		_ = SaveCheckpoint(ctx, id, "ckpt")
		cancel()
	}
	closeCtx, stop := context.WithTimeout(context.Background(), time.Minute)
	defer stop()
	if err := Close(closeCtx); err != nil {
		t.Fatalf("Close after cancelled saves: %v", err)
	}
	if err := SetModelRoot(context.Background(), dir); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadModel(context.Background(), "model.safetensors", LoadOptions{}); err != nil {
		t.Fatalf("a load after Close: %v", err)
	}
	// A save that finished before its cancel rewrote ckpt's bytes, never its
	// entries: nothing else, a stage included, may be there.
	got := dirDigest(t, dir)
	for name := range got {
		if _, ok := before[name]; !ok {
			t.Fatalf("the model root gained %q", name)
		}
	}
	for name := range before {
		if _, ok := got[name]; !ok {
			t.Fatalf("the model root lost %q", name)
		}
	}
}

func TestInit_VerifiedOjasABIVersionAgainstLiveLibrary(t *testing.T) {
	if abiVersionAtInit != ojasABIVersion {
		t.Fatalf("init did not verify ojas ABI version: got %d, want %d", abiVersionAtInit, ojasABIVersion)
	}
	if live := abiVersion(); live != abiVersionAtInit {
		t.Fatalf("init verified ABI version %d, but live library reports %d", abiVersionAtInit, live)
	}
}

func TestMustCheckABIVersion_PanicsOnMismatch(t *testing.T) {
	if got := mustCheckABIVersion(ojasABIVersion); got != ojasABIVersion {
		t.Fatalf("mustCheckABIVersion(%d) = %d, want %d", ojasABIVersion, got, ojasABIVersion)
	}

	for _, drifted := range []uint32{0, ojasABIVersion + 1, ^uint32(0)} {
		t.Run(fmt.Sprintf("version_%d", drifted), func(t *testing.T) {
			defer func() {
				v := recover()
				msg, _ := v.(string)
				if !strings.Contains(msg, "ABI version mismatch") {
					t.Fatalf("want panic naming ABI version mismatch, got %v", v)
				}
			}()
			mustCheckABIVersion(drifted)
			t.Fatalf("mustCheckABIVersion(%d) did not panic", drifted)
		})
	}
}
