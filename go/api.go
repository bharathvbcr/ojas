// Package ojas is the in-process training and inference API.
//
// A model id names a nanolab GPT held on one device by the Rust engine
// (ojas-capi). LoadModel reads one from a safetensors file, NewModel
// initialises one, and Resume restores one with its trainer from a
// checkpoint directory. OpenTrainer attaches a trainer over a token bin;
// TrainStep and TrainStepTokens run optimizer steps on the device;
// SaveCheckpoint writes the checkpoint directory. LoadTokenizer, Tokenize,
// Detokenize, DetokenizeLossy and TokenID use the GPT-2 byte-level BPE;
// GenerateIDs samples continuations
// on the device. Every path is relative to SetModelRoot's directory.
//
// One gusset handle runs every call. The worker count defaults to 1 and
// changes with SetPoolSize before the first call. WithDerivedPoolSize uses
// runtime.GOMAXPROCS(0), capped at gusset.MaxPoolSize; the default stays 1
// because the tests in this package open that pool. Payloads up to 4 KiB go
// inline; larger ones go through a gusset Buffer. Those buffers share a
// 64 MiB live budget (SetBufferBudget) so queued callers cannot each hold a
// 1 GiB buffer. Weights are not sent. WithMemoryGovernor is off until called.
//
// Concurrency: calls on different ids overlap (with a pool larger than 1).
// Two calls on one id never overlap: the second is refused with ErrBusy
// while the first runs. With a pool of 1, calls run one at a time and
// ErrBusy cannot occur.
//
// Cancellation: a cancelled or expired ctx returns its error at once
// (errors.Is(err, context.Canceled) or context.DeadlineExceeded); gusset
// detaches from the job. The engine stops the job at its next op, and a
// TrainStep stopped that way commits nothing: the next TrainStep is the same
// step. A cancel that lands after the step's last cancellable op (its
// optimizer has started) does not stop it, and that step commits even though
// the caller saw context.Canceled; the next result's Step says which
// happened. Until the detached job stops, a pool of 1 queues the next call
// behind it, and a larger pool returns ErrBusy for the same id.
//
// SaveCheckpoint polls the cancel before each tensor is downloaded and once
// more before its swap, so a cancel stops it within one tensor's write; the
// earlier checkpoint is then intact and no staging directory is left. A
// cancel that lands after that last poll does not stop the swap: the new
// checkpoint is in place even though the caller saw context.Canceled. The
// model ops stop at their next op as above. LoadTokenizer polls before it
// opens its files and again once both are parsed, and installs nothing when
// cancelled; the two parses themselves (each file is capped at 32 MiB) run
// to the end, so a cancel during them takes effect when they return. Not
// cancellable once started: SetModelRoot, Free, SetMemoryCeiling, the
// profile call, and the commit phase of TrainStep above. Tokenize,
// Detokenize, DetokenizeLossy and TokenID check once before they run.
//
// Link the umbrella archive before `go test`. The gusset module's default
// linker path is its own checkout, which does not contain ojas_engine_init,
// so the test uses pkg-config. -a is required because Go's build cache does
// not track libgusset.a. On Linux use PKG_CONFIG_PATH="$PWD/linux".
//
//	cargo build -p ojas-gusset-engine
//	cd go && PKG_CONFIG_PATH="$PWD" go test -a -tags gusset_pkgconfig -count=1 -timeout 10m
package ojas

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// SetModelRoot is the directory every relative path is resolved under.
func SetModelRoot(ctx context.Context, dir string) error {
	if ctx == nil {
		return errors.New("ojas: nil context")
	}
	return setRoot(dir)
}

// SetPluginRoot configures the trusted root directory from which dynamic
// backend plugins (such as libojas_cuda.so / libojas_cuda.dylib) may be
// loaded. Relative plugin paths passed to SetCUDAPlugin are resolved strictly
// under this directory with O_NOFOLLOW identity checks; absolute paths,
// parent traversals (..), and symlinks are refused.
func SetPluginRoot(ctx context.Context, dir string) error {
	if ctx == nil {
		return errors.New("ojas: nil context")
	}
	return setPluginRoot(dir)
}

// SetCUDAPlugin resolves relPath under SetPluginRoot's directory, verifies its
// file identity without following symlinks, loads the shared library once via
// dlopen, validates the versioned Gusset plugin ABI handshake (ABI version,
// struct layout, device code, and contract hash), caches the handle, and
// activates it for DeviceCUDA sessions. On any path, loader, or ABI mismatch
// error, no plugin is activated and existing state is left unchanged.
func SetCUDAPlugin(ctx context.Context, relPath string) error {
	if ctx == nil {
		return errors.New("ojas: nil context")
	}
	return setCUDAPlugin(relPath)
}

// ClearCUDAPlugin deactivates the currently active CUDA plugin so subsequent
// DeviceCUDA sessions fail closed until a compatible plugin is configured.
func ClearCUDAPlugin(ctx context.Context) error {
	if ctx == nil {
		return errors.New("ojas: nil context")
	}
	return clearCUDAPlugin()
}

// Device selectors for LoadOptions.Device.
//
// DeviceCPU and DeviceCPUParallel compute on the CPU. DeviceCPUParallel
// splits large linears across Threads (1..=MaxCPUThreads). DeviceMetal
// opens the Metal device at load and keeps the model there; DeviceWgpu does
// the same with a wgpu device. With no such device the load fails with a
// *RefusalError matching ErrDeviceUnavailable (never a CPU session), with
// Device and Reason populated. Generate with caller logits takes the argmax
// on the host.
//
// DeviceCPUAuto is DeviceCPUParallel with Threads chosen by the engine from
// this machine: the usable CPUs, cut to a cgroup CPU quota, at most
// MaxCPUThreads (SystemProfile's ThreadCeiling, clamped). Threads is not
// read. A machine whose CPU count cannot be read is refused, not guessed.
// Budgets are unchanged: BudgetBytes and the memory ceiling stay the
// caller's.
//
// On Metal and wgpu a non-finite value (ErrNonFinite) or a lost device
// (ErrDeviceLost) is detected on the device and reported when the call
// synchronizes, so it may come from an earlier op of the same call. Every
// call synchronizes before it returns, so it never comes from an earlier
// call.
//
// DeviceCUDA runs on NVIDIA CUDA. The session uses an external CUDA provider
// (such as ojas-cuda's capi feature) when one has been registered in this
// process; otherwise it uses a dynamically loaded ojas-cuda shared library
// configured via SetPluginRoot and SetCUDAPlugin. Either way the budget,
// cancellation and synchronization rules are those of DeviceMetal and
// DeviceWgpu. Because ojas-cuda is maintained outside the public ojas
// repository, libgusset.a does not link CUDA at compile time. With neither a
// registered provider nor a compatible loaded plugin, LoadModel, NewModel and
// Resume refuse DeviceCUDA with an error naming CUDA, create nothing and never
// fall back to CPU; when a plugin fails ABI version or contract hash
// verification, SetCUDAPlugin returns a version mismatch error before any
// session is created.
const (
	DeviceCPU         uint32 = deviceCPU
	DeviceCPUParallel uint32 = deviceCPUParallel
	DeviceMetal       uint32 = deviceMetal
	DeviceWgpu        uint32 = deviceWgpu
	DeviceCPUAuto     uint32 = deviceCPUAuto
	DeviceCUDA        uint32 = deviceCUDA
)

// MaxCPUThreads is the largest Threads DeviceCPUParallel accepts. Larger
// values are refused, not clamped.
const MaxCPUThreads uint32 = 256

// In-band error kinds. When an engine message starts with one of these
// prefixes, errors.Is matches the corresponding sentinel. ojas-capi chooses
// the kind from the typed Rust error (ojas-capi/src/lib.rs kind_of) or from
// the session lock, never from message text, and puts it first; a prefix
// anywhere else in a message (a user path, say) selects nothing.
//
//	ojas:E_CAPACITY:    a byte budget, the process memory ceiling, the
//	                    64-session table or a context length: the work does
//	                    not fit, and retrying the same call will not help
//	ojas:E_DEVICE_LOST: the device was lost
//	ojas:E_TIMEOUT:     a wait for the device ran out of its budget; the
//	                    work is queued, not faulted; retry, see ErrTimeout
//	ojas:E_BUSY:        another call holds this model id
//	ojas:E_NONFINITE:   a NaN or infinity in a loss, gradient or logit
//	ojas:E_POISONED:    the trainer was left partly updated by a failed
//	                    optimizer step, or a call panicked holding the model
//	ojas:E_PRESSURE:    the machine reports critical memory pressure, so a
//	                    call that would allocate was refused before it
//	                    started; transient, see ErrPressure
//	ojas:E_TARGET:      SaveCheckpoint named an existing directory that is
//	                    neither empty nor an earlier checkpoint; see ErrTarget
var (
	ErrCapacity = errors.New("ojas: capacity")
	// ErrDeviceLost is a lost device. It may leave the model poisoned (a loss
	// during a trainer's optimizer does); then every later call is ErrPoisoned.
	ErrDeviceLost = errors.New("ojas: device lost")
	// ErrTimeout is a wait for the device to finish recorded work that ran
	// out of its budget (Metal: tessl's event-wait budget, 30 s unless
	// TESSL_EVENT_WAIT_MS says otherwise). The work is slow, not faulted.
	//
	// What a call that returns ErrTimeout guarantees: the model is usable,
	// not poisoned, and retrying is safe. Work the device had already
	// accepted (a step, a write, a provider run: the Rust with_runtime
	// closure) is committed, not complete: its effect lands exactly once
	// when the device finishes, so never re-issue that work, which would
	// apply it twice. The next call waits for the device first and returns
	// ErrTimeout again if it is still slow. What it does not guarantee: a
	// later call may still surface a fault the device owed for that work,
	// as ErrPoisoned (a fault in a trainer's updated parameters) or
	// ErrDeviceLost. A call that leaves the model poisoned never returns
	// ErrTimeout. A call that failed before it committed anything may be
	// repeated. The count of three below includes the backend's own waits
	// while it encodes an op, not only the waits a caller asked for. A
	// device that times out three waits in a row is lost instead
	// (ErrDeviceLost): the limit is tessl's CONSECUTIVE_EVENT_WAIT_TIMEOUTS
	// (tessl/src/runtime.rs), which a completed wait resets.
	ErrTimeout   = errors.New("ojas: device wait timed out")
	ErrBusy      = errors.New("ojas: busy")
	ErrNonFinite = errors.New("ojas: non-finite")
	// ErrPoisoned is the model's state, not the gusset handle's
	// (gusset.ErrPoisoned). Every later TrainStep, SaveCheckpoint and
	// GenerateIDs on the id refuses with it; Resume from a checkpoint.
	ErrPoisoned = errors.New("ojas: model poisoned")
	// ErrPressure refuses LoadModel, NewModel, OpenTrainer, TrainStep,
	// TrainStepTokens, Resume, GenerateIDs, GenerateGreedy, Generate, and
	// OpenDecoder while the kernel reports critical memory pressure (macOS's
	// pressure level; on Linux, pressure stall information). Nothing changed:
	// the model and trainer are as they were, and SaveCheckpoint, Decoder.Close
	// and Free still run. Back off and retry the same call; it is not
	// ErrCapacity.
	ErrPressure = errors.New("ojas: memory pressure")
	// ErrTarget is SaveCheckpoint's refusal of an existing directory that is
	// neither empty nor an earlier checkpoint. Every file in it is as it
	// was; save to an absent path or an empty directory instead.
	ErrTarget = errors.New("ojas: save target is not a checkpoint directory")
	// ErrDeviceUnavailable matches a *RefusalError whose Class is
	// RefusalClassDeviceUnavailable: the requested backend is not compiled
	// into this build, no usable device answered, or the device generation
	// is unsupported. Use errors.As(err, &refusal) to inspect Device and
	// Reason.
	ErrDeviceUnavailable = errors.New("ojas: device unavailable")
	// ErrUnsupported matches a *RefusalError whose Class is
	// RefusalClassUnsupported: the requested operation, head dimension, or
	// numerics mode is refused by the engine or backend. Use
	// errors.As(err, &refusal) to inspect Reason (and Device when set).
	ErrUnsupported = errors.New("ojas: unsupported")
)

// Structured refusal metadata values carried by RefusalError.
const (
	RefusalClassDeviceUnavailable = "device_unavailable"
	RefusalClassUnsupported       = "unsupported"

	RefusalDeviceMetal = "metal"
	RefusalDeviceWgpu  = "wgpu"
	RefusalDeviceCUDA  = "cuda"
	RefusalDeviceCPU   = "cpu"

	RefusalReasonNotCompiled         = "not_compiled"
	RefusalReasonNoDevice            = "no_device"
	RefusalReasonUnsupportedDevice   = "unsupported_device"
	RefusalReasonUnsupportedOp       = "unsupported_op"
	RefusalReasonUnsupportedHeadDim  = "unsupported_head_dim"
	RefusalReasonUnsupportedNumerics = "unsupported_numerics"
)

// RefusalError is a structured engine refusal carrying machine-readable
// refusal class, target device, and reason metadata parsed from ojas-capi's
// in-band refusal header.
//
// Callers can match broad refusal classes with errors.Is(err, ErrDeviceUnavailable)
// or errors.Is(err, ErrUnsupported), or inspect Device and Reason with
// errors.As(err, &refusal). Error() returns the clean human-readable Detail
// with the internal wire header stripped, while Unwrap() preserves the
// original underlying error chain (including *gusset.Error).
type RefusalError struct {
	// Class is RefusalClassDeviceUnavailable or RefusalClassUnsupported.
	Class string
	// Device is the target device tag when applicable (RefusalDeviceMetal,
	// RefusalDeviceWgpu, RefusalDeviceCUDA, or RefusalDeviceCPU), or empty
	// when the refusal is not device-specific.
	Device string
	// Reason is the machine-readable refusal reason code (RefusalReason*).
	Reason string
	// Detail is the engine's diagnostic message with the internal wire header
	// stripped.
	Detail string
	// Err is the underlying error from gusset or the C ABI.
	Err error
}

// Error returns the clean diagnostic message without the internal wire header.
func (e *RefusalError) Error() string {
	if e == nil {
		return ""
	}
	if e.Detail != "" {
		return e.Detail
	}
	if e.Err != nil {
		return e.Err.Error()
	}
	return "ojas: refusal"
}

// Unwrap returns the underlying error so errors.As / errors.Is can still
// inspect the original gusset.Error chain.
func (e *RefusalError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

// Is matches ErrDeviceUnavailable or ErrUnsupported according to Class.
func (e *RefusalError) Is(target error) bool {
	if e == nil {
		return false
	}
	switch target {
	case ErrDeviceUnavailable:
		return e.Class == RefusalClassDeviceUnavailable
	case ErrUnsupported:
		return e.Class == RefusalClassUnsupported
	default:
		return false
	}
}

// Numerics selects a session's arithmetic contract.
type Numerics uint32

const (
	// NumericsDefault keeps the backend's default (NumericsFast on CPU, Metal, and wgpu).
	NumericsDefault Numerics = 0
	// NumericsExact is strict ascending-index f32 without fused multiply-add;
	// results are bitwise reproducible. Supported on CPU devices only; Metal
	// and wgpu refuse it and advise using a CPU device.
	NumericsExact Numerics = 1
	// NumericsFast allows SIMD, vendor BLAS, and GPU kernels with reordered
	// reductions. Supported on CPU, Metal, and wgpu.
	NumericsFast Numerics = 2
)

// LoadOptions says where a new model id computes and what it may hold.
type LoadOptions struct {
	// Device is one of the Device constants. The zero value is DeviceCPU.
	Device uint32
	// Threads is read only for DeviceCPUParallel.
	Threads uint32
	// BudgetBytes caps what the model, its trainer and every call on it may
	// allocate. 0 means 1 GiB. Every model's budget draws from the
	// process-wide memory ceiling (SetMemoryCeiling, 1 GiB by default), so a
	// BudgetBytes above the ceiling is ErrCapacity at load, and all open
	// models together never pass it. A 124M training session needs several
	// GiB: raise the ceiling first. On DeviceMetal and DeviceWgpu the budget
	// is then planned against what the device reports, as DeviceProfile
	// shows: a budget past the device's room (its memory less what the
	// process holds and the memory the runtime may hold outside the
	// budget, DevicePoolCacheBytes), or on shared memory past
	// what the host can spare, is cut to that, never raised; a device with
	// no room at all is ErrCapacity. LoadModelInfo, NewModelInfo and
	// ResumeInfo return the budget the model got.
	BudgetBytes uint64
	// Numerics selects the arithmetic tier. NumericsDefault and NumericsFast
	// are supported on CPU, Metal, and wgpu; NumericsExact is CPU only.
	Numerics Numerics
}

func (o LoadOptions) put(r *record) *record {
	r.u32(tagDevice, o.Device)
	if o.Device == DeviceCPUParallel {
		r.u32(tagThreads, o.Threads)
	}
	if o.BudgetBytes != 0 {
		r.u64(tagBudget, o.BudgetBytes)
	}
	if o.Numerics != NumericsDefault {
		r.u32(tagNumerics, uint32(o.Numerics))
	}
	return r
}

// ModelInfo is what LoadModelInfo, NewModelInfo and ResumeInfo return for
// the model they create.
type ModelInfo struct {
	// ID names the model in every later call.
	ID uint64
	// Tensors counts its parameter tensors.
	Tensors uint32
	// BudgetBytes is what the model's budget allows: LoadOptions.BudgetBytes
	// (1 GiB when 0), or less on DeviceMetal and DeviceWgpu when the device
	// plan cut it to the device's room (see LoadOptions.BudgetBytes).
	BudgetBytes uint64
}

// LoadModel reads a nanolab safetensors file (nanolab state_dict names, the
// spec in __metadata__["ojas.spec"]) and returns a model id on opts.Device.
// The path is relative to the model root, at most 4 KiB, and opened once
// without following a final symlink. Every tensor is checked against the
// spec before any is kept, and the weights are uploaded to the device.
func LoadModel(ctx context.Context, path string, opts LoadOptions) (uint64, error) {
	info, err := LoadModelInfo(ctx, path, opts)
	return info.ID, err
}

// LoadModelInfo is LoadModel, returning the budget the model was given too.
func LoadModelInfo(ctx context.Context, path string, opts LoadOptions) (ModelInfo, error) {
	if ctx == nil {
		return ModelInfo{}, errors.New("ojas: nil context")
	}
	if len(path) > inlineLimit {
		return ModelInfo{}, errors.New("path exceeds 4096 bytes")
	}
	return session(ctx, opLoad, opts.put(new(record)).str(tagPath, path).bytes(nil))
}

// Inspect counts the tensors in a safetensors file from its header alone.
// No model id is created.
func Inspect(ctx context.Context, path string) (uint32, error) {
	if len(path) > inlineLimit {
		return 0, errors.New("path exceeds 4096 bytes")
	}
	out, err := callEngine(ctx, opInspect, []byte(path))
	if err != nil {
		return 0, err
	}
	if len(out) != 4 {
		return 0, errors.New("inspect: short result")
	}
	return binary.LittleEndian.Uint32(out), nil
}

// ModelSpec is a nanolab GPT shape. The embedding is tied, and QK-norm, the
// per-head gate and the value residual are always on.
type ModelSpec struct {
	Vocab, NEmbd, NLayer, NHead, NKVHead, HeadDim, Hidden, MaxSeq uint32
	RopeBase, RMSEps                                              float64
}

// NewModel returns a model id holding a fresh nanolab init of spec: each
// parameter is drawn from its own counter RNG keyed by seed and its name.
func NewModel(ctx context.Context, spec ModelSpec, seed uint64, opts LoadOptions) (uint64, error) {
	info, err := NewModelInfo(ctx, spec, seed, opts)
	return info.ID, err
}

// NewModelInfo is NewModel, returning the budget the model was given too.
func NewModelInfo(ctx context.Context, spec ModelSpec, seed uint64, opts LoadOptions) (ModelInfo, error) {
	r := opts.put(new(record))
	for _, f := range []struct{ tag, v uint32 }{
		{tagVocab, spec.Vocab}, {tagNEmbd, spec.NEmbd}, {tagNLayer, spec.NLayer},
		{tagNHead, spec.NHead}, {tagNKVHead, spec.NKVHead}, {tagHeadDim, spec.HeadDim},
		{tagHidden, spec.Hidden}, {tagMaxSeq, spec.MaxSeq},
	} {
		r.u32(f.tag, f.v)
	}
	r.f64(tagRopeBase, spec.RopeBase).f64(tagRMSEps, spec.RMSEps).u64(tagSeed, seed)
	return session(ctx, opNew, r.bytes(nil))
}

// ScheduleKind is the learning-rate schedule's shape.
type ScheduleKind uint32

const (
	// ScheduleCosine warms up linearly, then decays by cosine.
	ScheduleCosine ScheduleKind = 0
	// ScheduleWSD warms up, holds, then decays over the last DecayFrac.
	ScheduleWSD ScheduleKind = 1
)

// Schedule scales every group's peak learning rate per step.
type Schedule struct {
	Kind          ScheduleKind
	Warmup, Total uint64
	// DecayFrac is read only for ScheduleWSD.
	DecayFrac float64
}

// BinFormat is a token bin's layout.
type BinFormat uint32

const (
	// BinHeaderless is little-endian uint16 tokens and nothing else.
	BinHeaderless BinFormat = 0
	// BinFineWeb is the FineWeb 256 x int32 header, then uint16 tokens (or uint32 if magic is 20240801).
	BinFineWeb BinFormat = 1
	// BinHeaderlessU32 is little-endian uint32 tokens and nothing else.
	BinHeaderlessU32 BinFormat = 2
	// BinFineWebU32 is the FineWeb 256 x int32 header with magic 20240801, then uint32 tokens.
	BinFineWebU32 BinFormat = 3
)

// NonFinitePolicy is what a non-finite loss or gradient does to the data
// cursor. Either way a step that hits it before its optimizer returns
// ErrNonFinite and commits nothing else. A non-finite value that only
// surfaces after earlier parameters were updated (a device defers it to its
// next sync) leaves the model poisoned and returns ErrPoisoned.
type NonFinitePolicy uint32

const (
	// OnNonFiniteAbort keeps the cursor: the next step retries the batches.
	OnNonFiniteAbort NonFinitePolicy = 0
	// OnNonFiniteSkipBatch moves the cursor past them.
	OnNonFiniteSkipBatch NonFinitePolicy = 1
)

// TrainConfig is a trainer's data and optimizer setup. Every field is sent;
// a zero learning rate trains with a zero learning rate. NanolabTrainConfig
// fills nanolab's optimizer defaults.
type TrainConfig struct {
	// TokenBin is a path under the model root.
	TokenBin  string
	BinFormat BinFormat
	// Batch rows of Seq tokens per micro-batch, Accum micro-batches a step.
	Batch, Seq, Accum uint32
	// Seed keys the sampler's per-epoch permutation of windows.
	Seed     uint64
	Schedule Schedule
	// MatrixLR is the Muon peak for hidden matrices; AdamLR the AdamW peak
	// for the embedding and every vector.
	MatrixLR, AdamLR float64
	// GradClip is the global-norm clip: finite and positive. 0 is refused,
	// not "no clipping": torch's clip_grad_norm_ with max_norm 0 zeroes every
	// gradient, and so would this.
	GradClip    float32
	OnNonFinite NonFinitePolicy
	// TokenizerHash names the tokenizer that made the bin. It is saved with
	// every checkpoint and Resume refuses a different one.
	TokenizerHash [32]byte
	// Autocast selects the matmul-class region. 0 is off and is not sent,
	// so an off payload stays the bytes it had before the field existed.
	// 1 is bf16. Any other value is refused.
	Autocast uint32
}

// NanolabTrainConfig is cfg with nanolab's optimizer defaults: Muon 0.025,
// AdamW 6e-4, clip 1.0, abort on a non-finite value.
func NanolabTrainConfig(tokenBin string, batch, seq, accum uint32, seed uint64, schedule Schedule) TrainConfig {
	return TrainConfig{
		TokenBin: tokenBin, BinFormat: BinHeaderless,
		Batch: batch, Seq: seq, Accum: accum, Seed: seed, Schedule: schedule,
		MatrixLR: 0.025, AdamLR: 6e-4, GradClip: 1.0, OnNonFinite: OnNonFiniteAbort,
	}
}

func (c TrainConfig) put(r *record) *record {
	r.str(tagTokenBin, c.TokenBin).u32(tagBinFormat, uint32(c.BinFormat))
	r.u32(tagBatch, c.Batch).u32(tagSeq, c.Seq).u32(tagAccum, c.Accum).u64(tagDataSeed, c.Seed)
	r.u32(tagSchedule, uint32(c.Schedule.Kind)).u64(tagWarmup, c.Schedule.Warmup).u64(tagTotal, c.Schedule.Total)
	if c.Schedule.Kind == ScheduleWSD {
		r.f64(tagDecayFrac, c.Schedule.DecayFrac)
	}
	r.f64(tagMatrixLR, c.MatrixLR).f64(tagAdamLR, c.AdamLR).f32(tagGradClip, c.GradClip)
	r.u32(tagOnNonFinite, uint32(c.OnNonFinite))
	if c.TokenizerHash != ([32]byte{}) {
		r.raw(tagTokenizerHash, c.TokenizerHash[:])
	}
	if c.Autocast != 0 {
		r.u32(tagAutocast, c.Autocast)
	}
	return r
}

// OpenTrainer attaches a trainer to id at step 0 over cfg.TokenBin. The
// model's weights become the trainer's; a model that already trains is
// refused. A refusal changes nothing.
func OpenTrainer(ctx context.Context, id uint64, cfg TrainConfig) error {
	payload := cfg.put(new(record)).bytes(binary.LittleEndian.AppendUint64(nil, id))
	_, err := callEngine(ctx, opTrainOpen, payload)
	return err
}

// StepResult is what one optimizer step did.
type StepResult struct {
	// Loss is the mean of the step's micro-batch losses.
	Loss float32
	// GradNorm is the global gradient norm before clipping.
	GradNorm float32
	// MatrixLR and AdamLR are the learning rates this step applied.
	MatrixLR, AdamLR float64
	// Step is the count of completed steps after this one.
	Step uint64
	// Tokens is the number of input tokens in the step.
	Tokens uint64
}

// TrainStep runs one step on the trainer's next Accum sampled micro-batches.
// It reads back the loss and nothing else. A step that fails before its
// optimizer (ErrNonFinite, ErrCapacity, ErrDeviceLost, a cancellation)
// commits nothing. One that fails in or after its optimizer leaves the model
// poisoned and returns ErrPoisoned carrying the cause, except a lost device,
// which returns ErrDeviceLost and still poisons it.
//
// If every update applied but the device's wait for them ran out of its
// budget, the step is committed and TrainStep returns ErrTimeout with no
// result: the step counts and its loss is not reported. The model is not
// poisoned and repeating the step would apply it twice, so do not. The next
// call on the id waits for the device first: it returns ErrTimeout again if
// the device is still slow, and ErrPoisoned or ErrDeviceLost if the device
// then reports a fault for that step.
func TrainStep(ctx context.Context, id uint64) (StepResult, error) {
	payload := binary.LittleEndian.AppendUint64(nil, id)
	payload = binary.LittleEndian.AppendUint32(payload, stepSampled)
	return trainStep(ctx, payload)
}

// TrainStepTokens runs one step on caller micro-batches: x[i] and y[i] are
// row-major [rows, seq] input and target ids, seq the trainer's Seq. The
// sampler's cursor does not move.
func TrainStepTokens(ctx context.Context, id uint64, seq uint32, x, y [][]uint32) (StepResult, error) {
	payload, err := encodeTokens(id, seq, x, y)
	if err != nil {
		return StepResult{}, err
	}
	return trainStep(ctx, payload)
}

func encodeTokens(id uint64, seq uint32, x, y [][]uint32) ([]byte, error) {
	if seq == 0 {
		return nil, errors.New("ojas: seq is 0")
	}
	if len(x) == 0 || len(x) != len(y) {
		return nil, fmt.Errorf("ojas: %d input and %d target micro-batches", len(x), len(y))
	}
	if err := fitUint32(len(x)); err != nil {
		return nil, err
	}
	total := 0
	for i := range x {
		if len(x[i]) != len(y[i]) || len(x[i]) == 0 || len(x[i])%int(seq) != 0 {
			return nil, fmt.Errorf("ojas: micro-batch %d has %d inputs and %d targets; each must be a non-zero multiple of seq %d", i, len(x[i]), len(y[i]), seq)
		}
		if err := fitUint32(len(x[i]) / int(seq)); err != nil {
			return nil, err
		}
		total += 2 * len(x[i])
	}
	payload := make([]byte, 0, 20+8*len(x)+4*total)
	payload = binary.LittleEndian.AppendUint64(payload, id)
	payload = binary.LittleEndian.AppendUint32(payload, stepTokens)
	payload = binary.LittleEndian.AppendUint32(payload, uint32(len(x)))
	payload = binary.LittleEndian.AppendUint32(payload, seq)
	for i := range x {
		payload = binary.LittleEndian.AppendUint32(payload, uint32(len(x[i])/int(seq)))
		for _, v := range x[i] {
			payload = binary.LittleEndian.AppendUint32(payload, v)
		}
		for _, v := range y[i] {
			payload = binary.LittleEndian.AppendUint32(payload, v)
		}
	}
	return payload, nil
}

func trainStep(ctx context.Context, payload []byte) (StepResult, error) {
	out, err := callEngine(ctx, opTrainStep, payload)
	if err != nil {
		return StepResult{}, err
	}
	if len(out) != 40 {
		return StepResult{}, errors.New("train step: short result")
	}
	le := binary.LittleEndian
	return StepResult{
		Loss:     math.Float32frombits(le.Uint32(out[0:4])),
		GradNorm: math.Float32frombits(le.Uint32(out[4:8])),
		MatrixLR: math.Float64frombits(le.Uint64(out[8:16])),
		AdamLR:   math.Float64frombits(le.Uint64(out[16:24])),
		Step:     le.Uint64(out[24:32]),
		Tokens:   le.Uint64(out[32:40]),
	}, nil
}

// SaveCheckpoint writes id's trainer to the checkpoint directory dir under
// the model root: model.safetensors (loadable by LoadModel and torch),
// optim.safetensors and state.ojck. dir may not exist yet; its parent must.
// The directory is written beside dir and swapped in whole. An existing dir
// is replaced only when it is empty or an earlier checkpoint (it holds
// state.ojck and nothing but the three files above, each a regular file;
// names are compared exactly, so STATE.OJCK is not state.ojck; Finder's
// .DS_Store, as a regular file, is tolerated beside them or alone, and goes
// with the old directory). Any other
// existing directory, such as a runs directory or one holding a symlink, is
// refused with ErrTarget and every file in it is left as it was. Any other error leaves an
// earlier checkpoint as it was too, and a cancel does (see the package
// comment). A poisoned trainer is refused.
func SaveCheckpoint(ctx context.Context, id uint64, dir string) error {
	if len(dir) > inlineLimit {
		return errors.New("path exceeds 4096 bytes")
	}
	payload := append(binary.LittleEndian.AppendUint64(nil, id), dir...)
	_, err := callEngine(ctx, opSave, payload)
	return err
}

// Resume returns a new model id with the trainer saved in dir, continuing
// the same run on opts.Device. cfg must equal the saved TrainConfig field
// for field, TokenizerHash included; this is how the run is identified, so
// Resume takes it rather than trusting the directory. A refusal creates
// nothing.
func Resume(ctx context.Context, dir string, opts LoadOptions, cfg TrainConfig) (uint64, error) {
	info, err := ResumeInfo(ctx, dir, opts, cfg)
	return info.ID, err
}

// ResumeInfo is Resume, returning the budget the model was given too.
func ResumeInfo(ctx context.Context, dir string, opts LoadOptions, cfg TrainConfig) (ModelInfo, error) {
	if len(dir) > inlineLimit {
		return ModelInfo{}, errors.New("path exceeds 4096 bytes")
	}
	r := cfg.put(opts.put(new(record))).str(tagPath, dir)
	return session(ctx, opResume, r.bytes(nil))
}

// LoadTokenizer gives id a GPT-2 byte-level BPE from a Hugging Face
// vocab.json and merges.txt under the model root (each at most 32 MiB).
func LoadTokenizer(ctx context.Context, id uint64, vocabJSON, mergesTXT string) error {
	r := new(record).str(tagVocabJSON, vocabJSON).str(tagMergesTXT, mergesTXT)
	_, err := callEngine(ctx, opTokenizer, r.bytes(binary.LittleEndian.AppendUint64(nil, id)))
	return err
}

// LoadTokenizerJSON gives id a BPE tokenizer loaded from a Hugging Face
// tokenizer.json under the model root (at most 32 MiB), supporting GPT-2,
// Qwen2/3/3.5, Llama-3 (cl100k), and o200k pre-tokenizers, optional NFC
// normalization, and added_tokens. Unsupported normalizers, pre-tokenizers,
// regex patterns, or model types are refused with a diagnostic error.
func LoadTokenizerJSON(ctx context.Context, id uint64, tokenizerJSON string) error {
	r := new(record).str(tagTokenizerJSON, tokenizerJSON)
	_, err := callEngine(ctx, opTokenizer, r.bytes(binary.LittleEndian.AppendUint64(nil, id)))
	return err
}

// Tokenize encodes text with id's tokenizer using ordinary encoding
// (special tokens are encoded as plain text).
func Tokenize(ctx context.Context, id uint64, text string) ([]uint32, error) {
	return tokenize(ctx, id, tokenizeText, text)
}

// TokenizeWithSpecial encodes text with id's tokenizer, matching added_tokens
// from tokenizer.json directly as their token ids before normalization and
// pre-tokenization.
func TokenizeWithSpecial(ctx context.Context, id uint64, text string) ([]uint32, error) {
	return tokenize(ctx, id, tokenizeTextSpecial, text)
}

func tokenize(ctx context.Context, id uint64, mode uint32, text string) ([]uint32, error) {
	payload := binary.LittleEndian.AppendUint64(nil, id)
	payload = binary.LittleEndian.AppendUint32(payload, mode)
	out, err := callEngine(ctx, opTokenize, append(payload, text...))
	if err != nil {
		return nil, err
	}
	return decodeIDs(out)
}

// Detokenize decodes ids with id's tokenizer. Ids that do not form UTF-8
// are an error. Text over 32 MiB is refused.
func Detokenize(ctx context.Context, id uint64, ids []uint32) (string, error) {
	return detokenize(ctx, id, tokenizeIDs, ids)
}

// DetokenizeLossy is Detokenize with each invalid UTF-8 sequence replaced by
// U+FFFD, so ids that stop inside a character (a generation cut off at
// MaxNewTokens) still decode.
func DetokenizeLossy(ctx context.Context, id uint64, ids []uint32) (string, error) {
	return detokenize(ctx, id, tokenizeLossy, ids)
}

// DetokenizeSkipSpecial decodes ids with id's tokenizer, omitting tokens
// marked special in tokenizer.json's added_tokens.
func DetokenizeSkipSpecial(ctx context.Context, id uint64, ids []uint32) (string, error) {
	return detokenize(ctx, id, tokenizeIDsSkipSpecial, ids)
}

// DetokenizeSkipSpecialLossy is DetokenizeSkipSpecial with each invalid UTF-8
// sequence replaced by U+FFFD.
func DetokenizeSkipSpecialLossy(ctx context.Context, id uint64, ids []uint32) (string, error) {
	return detokenize(ctx, id, tokenizeLossySkipSpecial, ids)
}

func detokenize(ctx context.Context, id uint64, mode uint32, ids []uint32) (string, error) {
	payload := binary.LittleEndian.AppendUint64(nil, id)
	payload = binary.LittleEndian.AppendUint32(payload, mode)
	for _, v := range ids {
		payload = binary.LittleEndian.AppendUint32(payload, v)
	}
	out, err := callEngine(ctx, opTokenize, payload)
	if err != nil {
		return "", err
	}
	return string(out), nil
}

// EndOfText is GPT-2's end-of-text piece. TokenID(ctx, id, EndOfText) is its
// id (50256 in GPT-2's vocab.json), for SampleOptions.Stop.
const EndOfText = "<|endoftext|>"

// TokenID returns the id of one vocabulary piece of id's tokenizer, spelled
// as vocab.json spells it (a special token such as EndOfText as itself;
// other pieces in GPT-2's byte alphabet, so " the" is "Ġthe"). A piece the
// vocabulary does not hold is an error. Tokenize still encodes a special
// token's text as ordinary text.
func TokenID(ctx context.Context, id uint64, piece string) (uint32, error) {
	payload := binary.LittleEndian.AppendUint64(nil, id)
	payload = binary.LittleEndian.AppendUint32(payload, tokenizePieceID)
	out, err := callEngine(ctx, opTokenize, append(payload, piece...))
	if err != nil {
		return 0, err
	}
	if len(out) != 4 {
		return 0, errors.New("tokenize: short result")
	}
	return binary.LittleEndian.Uint32(out), nil
}

// SampleOptions controls GenerateIDs. Temperature 0 is greedy. TopK 0 and
// TopP 0 are off; otherwise TopK >= 1 and TopP in (0, 1].
type SampleOptions struct {
	Temperature  float32
	TopK         uint32
	TopP         float32
	Seed         uint64
	MaxNewTokens uint32
	// Stop ends generation right after one of these ids is emitted; that id
	// is the last returned. TokenID(ctx, id, EndOfText) gives GPT-2's.
	Stop []uint32
}

// GenerateIDs continues prompt with id's current weights (its trainer's,
// once one is open) on its device and returns the new ids. The prompt and
// every new id but the last must fit the model's context (MaxSeq);
// otherwise it is ErrCapacity before anything runs. Each forward reads back
// one logit row.
func GenerateIDs(ctx context.Context, id uint64, prompt []uint32, opts SampleOptions) ([]uint32, error) {
	r := new(record).f32(tagTemperature, opts.Temperature)
	if opts.TopK != 0 {
		r.u32(tagTopK, opts.TopK)
	}
	if opts.TopP != 0 {
		r.f32(tagTopP, opts.TopP)
	}
	r.u64(tagSeed, opts.Seed).u32(tagMaxNew, opts.MaxNewTokens)
	if len(opts.Stop) > 0 {
		r.u32s(tagStop, opts.Stop)
	}
	r.u32s(tagPrompt, prompt)
	out, err := callEngine(ctx, opSample, r.bytes(binary.LittleEndian.AppendUint64(nil, id)))
	if err != nil {
		return nil, err
	}
	return decodeIDs(out)
}

// GenerateGreedy is GenerateIDs with temperature 0 and one new token.
func GenerateGreedy(ctx context.Context, id uint64, prompt []uint32) (uint32, error) {
	ids, err := GenerateIDs(ctx, id, prompt, SampleOptions{MaxNewTokens: 1})
	if err != nil {
		return 0, err
	}
	if len(ids) != 1 {
		return 0, errors.New("generate: short result")
	}
	return ids[0], nil
}

func putSample(r *record, opts SampleOptions) *record {
	r.f32(tagTemperature, opts.Temperature)
	if opts.TopK != 0 {
		r.u32(tagTopK, opts.TopK)
	}
	if opts.TopP != 0 {
		r.f32(tagTopP, opts.TopP)
	}
	r.u64(tagSeed, opts.Seed)
	if len(opts.Stop) > 0 {
		r.u32s(tagStop, opts.Stop)
	}
	return r
}

// DecoderOptions configures OpenDecoder. Capacity is the KV-cache length in
// tokens; 0 uses the model's MaxSeq. Sample sets the initial sampling
// configuration (Temperature 0 is greedy).
type DecoderOptions struct {
	Capacity uint32
	Sample   SampleOptions
}

// Decoder is a stateful, persistent decoder handle bound to a loaded model id.
// It retains its device-resident KV cache, RoPE table, sampling configuration,
// RNG state, and stop tokens across calls so callers can stream tokens one
// step at a time and reuse the KV cache across multi-turn conversations.
//
// Only one Decoder may be open on a model id at a time. Concurrent calls on
// the same model id return ErrBusy (with a pool size > 1). A TrainStep on the
// model invalidates an open Decoder; open a new one to decode with the updated
// weights. Close (or Free on the model id) releases KV-cache and RoPE memory
// back to the model's budget.
type Decoder struct {
	id       uint64
	capacity uint32
}

// OpenDecoder allocates a persistent device-resident decoder on id, charged to
// id's session budget. Refused with ErrPressure under critical memory pressure
// or ErrCapacity if the KV cache and RoPE table do not fit the budget.
func OpenDecoder(ctx context.Context, id uint64, opts DecoderOptions) (*Decoder, error) {
	r := new(record)
	if opts.Capacity != 0 {
		r.u32(tagCapacity, opts.Capacity)
	}
	putSample(r, opts.Sample)
	out, err := callEngine(ctx, opDecoderOpen, r.bytes(binary.LittleEndian.AppendUint64(nil, id)))
	if err != nil {
		return nil, err
	}
	if len(out) != 4 {
		return nil, errors.New("decoder open: short result")
	}
	return &Decoder{
		id:       id,
		capacity: binary.LittleEndian.Uint32(out),
	}, nil
}

// ModelID returns the model id this decoder is bound to.
func (d *Decoder) ModelID() uint64 {
	if d == nil {
		return 0
	}
	return d.id
}

// Capacity returns the KV-cache capacity in tokens allocated for this decoder.
func (d *Decoder) Capacity() uint32 {
	if d == nil {
		return 0
	}
	return d.capacity
}

// Step advances the decoder by one step and returns the emitted token id and
// whether it matched one of the decoder's stop tokens.
//
// When tokens is non-empty, those tokens are forwarded from the current
// KV-cache length before sampling. When tokens is empty, the token emitted by
// the previous Step is forwarded (reusing the device-resident pending token
// when greedy or top-k == 1). The returned token is not yet in the KV cache.
func (d *Decoder) Step(ctx context.Context, tokens []uint32) (uint32, bool, error) {
	if d == nil {
		return 0, false, errors.New("ojas: nil decoder")
	}
	r := new(record)
	if len(tokens) > 0 {
		r.u32s(tagPrompt, tokens)
	}
	return d.stepRecord(ctx, r)
}

func (d *Decoder) stepRecord(ctx context.Context, r *record) (uint32, bool, error) {
	prefix := binary.LittleEndian.AppendUint64(nil, d.id)
	prefix = binary.LittleEndian.AppendUint32(prefix, decoderSample)
	out, err := callEngine(ctx, opDecoderStep, r.bytes(prefix))
	if err != nil {
		return 0, false, err
	}
	if len(out) != 9 {
		return 0, false, errors.New("decoder step: short result")
	}
	tok := binary.LittleEndian.Uint32(out[0:4])
	stop := out[4] != 0
	return tok, stop, nil
}

// Prefill forwards tokens into the KV cache without sampling a token, advancing
// Len by len(tokens). Vocabulary bounds and remaining capacity are checked
// before any forward so a refused call leaves Len unchanged.
func (d *Decoder) Prefill(ctx context.Context, tokens []uint32) error {
	if d == nil {
		return errors.New("ojas: nil decoder")
	}
	r := new(record).u32s(tagPrompt, tokens)
	return d.prefillRecord(ctx, r)
}

func (d *Decoder) prefillRecord(ctx context.Context, r *record) error {
	prefix := binary.LittleEndian.AppendUint64(nil, d.id)
	prefix = binary.LittleEndian.AppendUint32(prefix, decoderPrefill)
	out, err := callEngine(ctx, opDecoderStep, r.bytes(prefix))
	if err != nil {
		return err
	}
	if len(out) != 4 {
		return errors.New("decoder prefill: short result")
	}
	return nil
}

// Stream prefills prompt from the current KV-cache position and streams up to
// opts.MaxNewTokens generated token ids one step at a time, invoking yield
// immediately after each token is computed. Returning false from yield stops
// generation early. A stop token in opts.Stop is delivered to yield and ends
// the stream.
//
// Cancelling ctx between or during steps stops generation cleanly and returns
// ctx's error without poisoning the model. When opts.MaxNewTokens is 0, prompt
// is prefilled into the KV cache and yield is not called.
func (d *Decoder) Stream(ctx context.Context, prompt []uint32, opts SampleOptions, yield func(uint32) bool) error {
	if d == nil {
		return errors.New("ojas: nil decoder")
	}
	if ctx == nil {
		return errors.New("ojas: nil context")
	}
	if yield == nil {
		return errors.New("ojas: nil yield callback")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	r := putSample(new(record), opts).u32s(tagPrompt, prompt)
	if opts.MaxNewTokens == 0 {
		return d.prefillRecord(ctx, r)
	}
	tok, stop, err := d.stepRecord(ctx, r)
	if err != nil {
		return err
	}
	if !yield(tok) || stop || opts.MaxNewTokens == 1 {
		return nil
	}
	for emitted := uint32(1); emitted < opts.MaxNewTokens; emitted++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		tok, stop, err = d.stepRecord(ctx, new(record))
		if err != nil {
			return err
		}
		if !yield(tok) || stop {
			return nil
		}
	}
	return nil
}

// Len returns the number of positions currently filled in the KV cache.
func (d *Decoder) Len(ctx context.Context) (uint32, error) {
	if d == nil {
		return 0, errors.New("ojas: nil decoder")
	}
	out, err := callEngine(ctx, opDecoderLen, binary.LittleEndian.AppendUint64(nil, d.id))
	if err != nil {
		return 0, err
	}
	if len(out) != 4 {
		return 0, errors.New("decoder len: short result")
	}
	return binary.LittleEndian.Uint32(out), nil
}

// Truncate keeps positions 0..length in the KV cache and forgets the rest.
// Passing length > Len returns an error and leaves the cache unchanged.
func (d *Decoder) Truncate(ctx context.Context, length uint32) error {
	if d == nil {
		return errors.New("ojas: nil decoder")
	}
	payload := binary.LittleEndian.AppendUint64(nil, d.id)
	payload = binary.LittleEndian.AppendUint32(payload, length)
	_, err := callEngine(ctx, opDecoderTrunc, payload)
	return err
}

// Reset clears the KV cache back to length 0 while keeping its allocated
// buffers on the device.
func (d *Decoder) Reset(ctx context.Context) error {
	if d == nil {
		return errors.New("ojas: nil decoder")
	}
	_, err := callEngine(ctx, opDecoderReset, binary.LittleEndian.AppendUint64(nil, d.id))
	return err
}

// Close drops the persistent decoder on the model and releases its KV-cache
// and RoPE memory back to the model's budget.
func (d *Decoder) Close(ctx context.Context) error {
	if d == nil {
		return errors.New("ojas: nil decoder")
	}
	_, err := callEngine(ctx, opDecoderClose, binary.LittleEndian.AppendUint64(nil, d.id))
	return err
}

// Generate returns argmax of caller logits on the host. It needs a live id
// but reads no model. A non-finite logit is ErrNonFinite.
func Generate(ctx context.Context, id uint64, logits []float32) (uint32, error) {
	if err := fitUint32(len(logits)); err != nil {
		return 0, err
	}
	buf := make([]byte, 0, 16+len(logits)*4)
	buf = binary.LittleEndian.AppendUint64(buf, id)
	buf = binary.LittleEndian.AppendUint32(buf, genLogits)
	buf = binary.LittleEndian.AppendUint32(buf, uint32(len(logits)))
	for _, v := range logits {
		buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(v))
	}
	out, err := callEngine(ctx, opGenerate, buf)
	if err != nil {
		return 0, err
	}
	if len(out) != 4 {
		return 0, errors.New("generate: short result")
	}
	return binary.LittleEndian.Uint32(out), nil
}

// DefaultMemoryCeiling is the process-wide memory ceiling until
// SetMemoryCeiling changes it: 1 GiB.
const DefaultMemoryCeiling uint64 = 1 << 30

// SetMemoryCeiling replaces the process-wide byte ceiling every model's
// budget (LoadOptions.BudgetBytes) draws from. All open models together
// never account more than the ceiling; a charge past it is ErrCapacity.
//
// It is refused for 0, and while any model is open or still being built or
// released, because a ceiling cannot change under live models without
// splitting their accounting: Free every id (or Close) first. A refusal
// changes nothing. The ceiling outlives Close; it changes only through this
// call.
//
// The ceiling counts tensors' logical bytes. On unified memory (Apple
// silicon) a Metal model's resident memory can exceed its charge by tessl's
// rounding (under 16 KiB per buffer past 1 MiB, under 512 KiB per smaller
// one) plus its uncharged pool cache and the dropped buffers and temporaries
// that wait for a commit, each up to a quarter of the model's budget and at
// most 1 GiB (DeviceProfile's DevicePoolCacheBytes sums the three), and comes
// out of the same RAM, so size the ceiling from SystemProfile with headroom,
// not equal to free memory.
func SetMemoryCeiling(ctx context.Context, bytes uint64) error {
	_, err := callEngine(ctx, opSetCeiling, binary.LittleEndian.AppendUint64(nil, bytes))
	return err
}

// NoHeapCeiling is SetHeapCeiling's "no ceiling", the default.
const NoHeapCeiling uint64 = ^uint64(0)

// SetHeapCeiling caps the engine's Rust heap and returns the previous cap;
// NoHeapCeiling removes it. It is not SetMemoryCeiling, which caps what
// models may charge.
//
// While it is set, one Rust allocation of 1 MiB or more that would take the
// live Rust heap (gusset.Stats().LiveBytes) past bytes fails. Every such
// allocation on an engine path is fallible, so the call that made it
// returns ErrCapacity and the process, and every other model, carries on.
// Smaller allocations are never refused. Use it to keep the engine inside
// a hard heap limit, or to rehearse running out of memory. It takes effect
// at once, process-wide.
func SetHeapCeiling(bytes uint64) uint64 {
	return setHeapCeiling(bytes)
}

// Free drops a model id. An unknown id, including a second free, is an
// error. A call already running on the id finishes first.
func Free(ctx context.Context, id uint64) error {
	_, err := callEngine(ctx, opFree, binary.LittleEndian.AppendUint64(nil, id))
	return err
}

// Close joins the worker pool. It returns when that join finishes or ctx
// ends, whichever comes first. A cancelled or expired context does not
// open a second pool: if the join is still running, later calls wait for
// it or refuse. If gusset reports that workers are still running after
// its join budget (30s), Close returns that error and this process will
// not open another pool on top of those workers. Close drains in-flight
// calls and drops every model.
//
// Close is also the recovery path after a Rust panic (gusset.ErrPanic)
// poisons the gusset handle (gusset.ErrPoisoned, distinct from model-level
// ojas.ErrPoisoned): it drains active sibling calls, resets the Rust
// session table, clears the poisoned state, and closes the pool so the
// next engine call opens a fresh handle.
func Close(ctx context.Context) error {
	if ctx == nil {
		return errors.New("ojas: nil context")
	}
	return closeHandle(ctx)
}

// session runs an op that creates a model id and decodes its reply:
// id u64, tensors u32, budget u64.
func session(ctx context.Context, op uint32, payload []byte) (ModelInfo, error) {
	out, err := callEngine(ctx, op, payload)
	if err != nil {
		return ModelInfo{}, err
	}
	return decodeModelInfo(out)
}

func decodeModelInfo(out []byte) (ModelInfo, error) {
	if len(out) != 20 {
		return ModelInfo{}, fmt.Errorf("ojas: model reply of %d bytes, want 20 (id, tensors, budget)", len(out))
	}
	return ModelInfo{
		ID:          binary.LittleEndian.Uint64(out[:8]),
		Tensors:     binary.LittleEndian.Uint32(out[8:12]),
		BudgetBytes: binary.LittleEndian.Uint64(out[12:]),
	}, nil
}

func decodeIDs(out []byte) ([]uint32, error) {
	if len(out)%4 != 0 {
		return nil, errors.New("ojas: result is not whole uint32 ids")
	}
	ids := make([]uint32, len(out)/4)
	for i := range ids {
		ids[i] = binary.LittleEndian.Uint32(out[4*i:])
	}
	return ids, nil
}

func fitUint32(n int) error {
	if n < 0 || uint64(n) > math.MaxUint32 {
		return errors.New("ojas: length exceeds uint32")
	}
	return nil
}

// Hidden-layer activations for DecisionModelSpec.Activation.
const (
	DecisionActivationReLU uint32 = 0
	DecisionActivationGELU uint32 = 1
	DecisionActivationTanh uint32 = 2
)

// Optimizers for DecisionTrainConfig.Optimizer.
const (
	DecisionOptimizerAdamW uint32 = 0
	DecisionOptimizerAdam  uint32 = 1
	DecisionOptimizerSGD   uint32 = 2
)

// Post-hoc probability calibration methods for CalibrationConfig.Method.
const (
	CalibrationTemperature uint32 = 0
	CalibrationPlatt       uint32 = 1
	CalibrationIsotonic    uint32 = 2
)

// DecisionModelSpec describes an MLP or linear binary decision model whose
// output is a single logit per sample. Empty HiddenDims builds a linear
// classifier.
type DecisionModelSpec struct {
	InputDim     uint32
	HiddenDims   []uint32
	Activation   uint32
	UseLayerNorm bool
}

// DecisionTrainConfig configures the binary cross-entropy with logits trainer
// attached to a decision model session.
type DecisionTrainConfig struct {
	Optimizer   uint32
	LR          float64
	WeightDecay float64
	Beta1       float64
	Beta2       float64
	Eps         float64
	Momentum    float64
	GradClip    float32
	PosWeight   float32
	OnNonFinite uint32
}

// DecisionBatch holds one mini-batch of features, binary labels in [0, 1],
// and optional non-negative sample weights.
type DecisionBatch struct {
	Samples       uint32
	Features      []float32
	Labels        []float32
	SampleWeights []float32
}

// DecisionStepResult reports metrics from one completed binary decision
// training step.
type DecisionStepResult struct {
	Loss     float32
	GradNorm float32
	LR       float64
	Step     uint64
	Samples  uint64
}

// CalibrationConfig controls post-hoc probability calibration fitting.
type CalibrationConfig struct {
	Method  uint32
	MaxIter uint32
	LR      float64
	Tol     float64
	L2Reg   float64
}

// CalibratorModel holds a fitted post-hoc probability calibrator and its
// validation metrics.
type CalibratorModel struct {
	Method     uint32
	Params     []float32
	NLLBefore  float32
	NLLAfter   float32
	BrierAfter float32
	ECEAfter   float32
	Iterations uint32
	Converged  bool
}

// DualThresholdConfig configures cost-sensitive dual-threshold solving
// [LowThreshold, HighThreshold] with an abstain band in between.
type DualThresholdConfig struct {
	FPCost      float32
	FNCost      float32
	AbstainCost float32
	MinCoverage float32
	MaxAbstain  float32
	GridSteps   uint32
}

// DualThresholdResult reports the optimal dual thresholds and evaluation
// metrics over the calibration/validation probabilities.
type DualThresholdResult struct {
	LowThreshold    float32
	HighThreshold   float32
	ExpectedCost    float32
	Coverage        float32
	AbstainRate     float32
	Precision       float32
	Recall          float32
	AccuracyCovered float32
	TP              uint64
	FP              uint64
	TN              uint64
	FN              uint64
	Abstained       uint64
}

// NewDecisionModel initializes a fresh binary decision model session on the
// device specified by opts. On CPU, opts.Numerics=NumericsExact enforces
// deterministic exact execution; on GPU devices NumericsExact fails closed
// with a *RefusalError (RefusalReasonUnsupportedNumerics).
func NewDecisionModel(ctx context.Context, spec DecisionModelSpec, seed uint64, opts LoadOptions) (uint64, error) {
	info, err := NewDecisionModelInfo(ctx, spec, seed, opts)
	return info.ID, err
}

// NewDecisionModelInfo is NewDecisionModel returning the full ModelInfo
// (session ID, tensor count, and planned session budget).
func NewDecisionModelInfo(ctx context.Context, spec DecisionModelSpec, seed uint64, opts LoadOptions) (ModelInfo, error) {
	if ctx == nil {
		return ModelInfo{}, errors.New("ojas: nil context")
	}
	var r record
	r.u32(tagInputDim, spec.InputDim)
	if len(spec.HiddenDims) > 0 {
		r.u32s(tagHiddenDims, spec.HiddenDims)
	}
	if spec.Activation != 0 {
		r.u32(tagActivation, spec.Activation)
	}
	if spec.UseLayerNorm {
		r.u32(tagUseLayerNorm, 1)
	}
	r.u64(tagSeed, seed)
	opts.put(&r)
	return session(ctx, opDecisionNew, r.bytes(nil))
}

// OpenDecisionTrainer attaches a binary decision trainer (AdamW, Adam, or SGD)
// to an existing decision session.
func OpenDecisionTrainer(ctx context.Context, id uint64, cfg DecisionTrainConfig) error {
	if ctx == nil {
		return errors.New("ojas: nil context")
	}
	var r record
	if cfg.Optimizer != 0 {
		r.u32(tagOptimizer, cfg.Optimizer)
	}
	r.f64(tagLR, cfg.LR)
	if cfg.WeightDecay != 0 {
		r.f64(tagWeightDecay, cfg.WeightDecay)
	}
	if cfg.Beta1 != 0 {
		r.f64(tagBeta1, cfg.Beta1)
	}
	if cfg.Beta2 != 0 {
		r.f64(tagBeta2, cfg.Beta2)
	}
	if cfg.Eps != 0 {
		r.f64(tagEps, cfg.Eps)
	}
	if cfg.Momentum != 0 {
		r.f64(tagMomentum, cfg.Momentum)
	}
	if cfg.GradClip != 0 {
		r.f32(tagGradClip, cfg.GradClip)
	}
	if cfg.PosWeight != 0 {
		r.f32(tagPosWeight, cfg.PosWeight)
	}
	if cfg.OnNonFinite != 0 {
		r.u32(tagOnNonFinite, cfg.OnNonFinite)
	}
	prefix := binary.LittleEndian.AppendUint64(nil, id)
	_, err := callEngine(ctx, opDecisionTrainOpen, r.bytes(prefix))
	return err
}

// DecisionTrainStep executes one binary BCE-with-logits forward/backward and
// optimizer step on the decision session. Payloads larger than 4 KiB transfer
// automatically through a gusset CallBuffer.
func DecisionTrainStep(ctx context.Context, id uint64, batch DecisionBatch) (DecisionStepResult, error) {
	if ctx == nil {
		return DecisionStepResult{}, errors.New("ojas: nil context")
	}
	var r record
	r.u32(tagSamples, batch.Samples)
	r.f32s(tagFeatures, batch.Features)
	r.f32s(tagLabels, batch.Labels)
	if len(batch.SampleWeights) > 0 {
		r.f32s(tagSampleWeights, batch.SampleWeights)
	}
	prefix := binary.LittleEndian.AppendUint64(nil, id)
	out, err := callEngine(ctx, opDecisionTrainStep, r.bytes(prefix))
	if err != nil {
		return DecisionStepResult{}, err
	}
	if len(out) != 32 {
		return DecisionStepResult{}, fmt.Errorf("ojas: decision step reply of %d bytes, want 32", len(out))
	}
	return DecisionStepResult{
		Loss:     math.Float32frombits(binary.LittleEndian.Uint32(out[0:4])),
		GradNorm: math.Float32frombits(binary.LittleEndian.Uint32(out[4:8])),
		LR:       math.Float64frombits(binary.LittleEndian.Uint64(out[8:16])),
		Step:     binary.LittleEndian.Uint64(out[16:24]),
		Samples:  binary.LittleEndian.Uint64(out[24:32]),
	}, nil
}

// DecisionScore runs forward inference on a batch of features and returns one
// raw logit per sample.
func DecisionScore(ctx context.Context, id uint64, samples uint32, features []float32) ([]float32, error) {
	if ctx == nil {
		return nil, errors.New("ojas: nil context")
	}
	var r record
	r.u32(tagSamples, samples)
	r.f32s(tagFeatures, features)
	prefix := binary.LittleEndian.AppendUint64(nil, id)
	out, err := callEngine(ctx, opDecisionScore, r.bytes(prefix))
	if err != nil {
		return nil, err
	}
	return decodeFloat32s(out)
}

// SaveDecisionCheckpoint persists a decision session (weights, optimizer state,
// and fitted calibrator, if any) atomically under dir relative to SetModelRoot.
// Always admitted even under critical memory pressure.
func SaveDecisionCheckpoint(ctx context.Context, id uint64, dir string) error {
	if ctx == nil {
		return errors.New("ojas: nil context")
	}
	payload := binary.LittleEndian.AppendUint64(nil, id)
	payload = append(payload, dir...)
	_, err := callEngine(ctx, opDecisionSave, payload)
	return err
}

// ResumeDecisionModel restores a saved decision checkpoint directory under
// SetModelRoot onto the device selected by opts.
func ResumeDecisionModel(ctx context.Context, dir string, opts LoadOptions) (uint64, error) {
	info, err := ResumeDecisionModelInfo(ctx, dir, opts)
	return info.ID, err
}

// ResumeDecisionModelInfo is ResumeDecisionModel returning the full ModelInfo.
func ResumeDecisionModelInfo(ctx context.Context, dir string, opts LoadOptions) (ModelInfo, error) {
	if ctx == nil {
		return ModelInfo{}, errors.New("ojas: nil context")
	}
	var r record
	r.str(tagPath, dir)
	opts.put(&r)
	return session(ctx, opDecisionResume, r.bytes(nil))
}

// FitCalibrator fits a post-hoc probability calibrator (Temperature scaling,
// Platt scaling, or Isotonic PAV) on validation logits and labels. When
// sessionID is non-zero, the fitted calibrator is atomically attached to that
// decision session and persisted by SaveDecisionCheckpoint.
func FitCalibrator(
	ctx context.Context,
	sessionID uint64,
	logits []float32,
	labels []float32,
	sampleWeights []float32,
	cfg CalibrationConfig,
) (CalibratorModel, error) {
	if ctx == nil {
		return CalibratorModel{}, errors.New("ojas: nil context")
	}
	var r record
	r.u32(tagCalMethod, cfg.Method)
	r.f32s(tagLogits, logits)
	r.f32s(tagLabels, labels)
	if len(sampleWeights) > 0 {
		r.f32s(tagSampleWeights, sampleWeights)
	}
	if sessionID != 0 {
		r.u64(tagSessionID, sessionID)
	}
	if cfg.MaxIter != 0 {
		r.u32(tagCalMaxIter, cfg.MaxIter)
	}
	if cfg.LR != 0 {
		r.f64(tagCalLR, cfg.LR)
	}
	if cfg.Tol != 0 {
		r.f64(tagCalTol, cfg.Tol)
	}
	if cfg.L2Reg != 0 {
		r.f64(tagCalL2Reg, cfg.L2Reg)
	}
	out, err := callEngine(ctx, opCalibrateFit, r.bytes(nil))
	if err != nil {
		return CalibratorModel{}, err
	}
	return decodeCalibratorModel(out)
}

// ScoreCalibrated maps raw logits to calibrated probabilities in [0, 1].
// Pass a non-zero sessionID to use the calibrator attached to that session,
// or sessionID == 0 with a non-nil calibrator to score statelessly.
func ScoreCalibrated(
	ctx context.Context,
	sessionID uint64,
	calibrator *CalibratorModel,
	logits []float32,
) ([]float32, error) {
	if ctx == nil {
		return nil, errors.New("ojas: nil context")
	}
	var r record
	r.f32s(tagLogits, logits)
	if sessionID != 0 {
		r.u64(tagSessionID, sessionID)
	} else {
		if calibrator == nil {
			return nil, errors.New("ojas: ScoreCalibrated requires either a non-zero sessionID or a non-nil calibrator")
		}
		r.u32(tagCalMethod, calibrator.Method)
		r.f32s(tagCalParams, calibrator.Params)
	}
	out, err := callEngine(ctx, opCalibrateScore, r.bytes(nil))
	if err != nil {
		return nil, err
	}
	return decodeFloat32s(out)
}

// SolveDualThresholds finds cost-optimal abstain thresholds
// [LowThreshold, HighThreshold] over calibrated probabilities in [0, 1]
// subject to MinCoverage and MaxAbstain constraints.
func SolveDualThresholds(
	ctx context.Context,
	probs []float32,
	labels []float32,
	sampleWeights []float32,
	cfg DualThresholdConfig,
) (DualThresholdResult, error) {
	if ctx == nil {
		return DualThresholdResult{}, errors.New("ojas: nil context")
	}
	var r record
	r.f32s(tagProbs, probs)
	r.f32s(tagLabels, labels)
	if len(sampleWeights) > 0 {
		r.f32s(tagSampleWeights, sampleWeights)
	}
	r.f32(tagFPCost, cfg.FPCost)
	r.f32(tagFNCost, cfg.FNCost)
	r.f32(tagAbstainCost, cfg.AbstainCost)
	if cfg.MinCoverage != 0 {
		r.f32(tagMinCoverage, cfg.MinCoverage)
	}
	if cfg.MaxAbstain != 0 {
		r.f32(tagMaxAbstain, cfg.MaxAbstain)
	}
	if cfg.GridSteps != 0 {
		r.u32(tagGridSteps, cfg.GridSteps)
	}
	out, err := callEngine(ctx, opThresholdSolve, r.bytes(nil))
	if err != nil {
		return DualThresholdResult{}, err
	}
	return decodeDualThresholdResult(out)
}

func decodeFloat32s(out []byte) ([]float32, error) {
	if len(out)%4 != 0 {
		return nil, errors.New("ojas: result is not whole float32 values")
	}
	vals := make([]float32, len(out)/4)
	for i := range vals {
		vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(out[4*i:]))
	}
	return vals, nil
}

func decodeCalibratorModel(out []byte) (CalibratorModel, error) {
	if len(out) < 29 {
		return CalibratorModel{}, fmt.Errorf("ojas: calibrate reply of %d bytes, want at least 29", len(out))
	}
	method := binary.LittleEndian.Uint32(out[0:4])
	iterations := binary.LittleEndian.Uint32(out[4:8])
	converged := out[8] != 0
	nllBefore := math.Float32frombits(binary.LittleEndian.Uint32(out[9:13]))
	nllAfter := math.Float32frombits(binary.LittleEndian.Uint32(out[13:17]))
	brierAfter := math.Float32frombits(binary.LittleEndian.Uint32(out[17:21]))
	eceAfter := math.Float32frombits(binary.LittleEndian.Uint32(out[21:25]))
	nParams := binary.LittleEndian.Uint32(out[25:29])
	expected := 29 + 4*int(nParams)
	if len(out) != expected {
		return CalibratorModel{}, fmt.Errorf("ojas: calibrate reply of %d bytes, want %d for %d params", len(out), expected, nParams)
	}
	params, err := decodeFloat32s(out[29:])
	if err != nil {
		return CalibratorModel{}, err
	}
	return CalibratorModel{
		Method:     method,
		Params:     params,
		NLLBefore:  nllBefore,
		NLLAfter:   nllAfter,
		BrierAfter: brierAfter,
		ECEAfter:   eceAfter,
		Iterations: iterations,
		Converged:  converged,
	}, nil
}

func decodeDualThresholdResult(out []byte) (DualThresholdResult, error) {
	if len(out) != 72 {
		return DualThresholdResult{}, fmt.Errorf("ojas: threshold reply of %d bytes, want 72", len(out))
	}
	return DualThresholdResult{
		LowThreshold:    math.Float32frombits(binary.LittleEndian.Uint32(out[0:4])),
		HighThreshold:   math.Float32frombits(binary.LittleEndian.Uint32(out[4:8])),
		ExpectedCost:    math.Float32frombits(binary.LittleEndian.Uint32(out[8:12])),
		Coverage:        math.Float32frombits(binary.LittleEndian.Uint32(out[12:16])),
		AbstainRate:     math.Float32frombits(binary.LittleEndian.Uint32(out[16:20])),
		Precision:       math.Float32frombits(binary.LittleEndian.Uint32(out[20:24])),
		Recall:          math.Float32frombits(binary.LittleEndian.Uint32(out[24:28])),
		AccuracyCovered: math.Float32frombits(binary.LittleEndian.Uint32(out[28:32])),
		TP:              binary.LittleEndian.Uint64(out[32:40]),
		FP:              binary.LittleEndian.Uint64(out[40:48]),
		TN:              binary.LittleEndian.Uint64(out[48:56]),
		FN:              binary.LittleEndian.Uint64(out[56:64]),
		Abstained:       binary.LittleEndian.Uint64(out[64:72]),
	}, nil
}
