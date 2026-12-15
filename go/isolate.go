package ojas

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/bharathvbcr/gusset"
	"github.com/bharathvbcr/gusset/ipc"
)

// ErrSessionRecycled is returned when a model or stateful training session was
// hosted by a worker generation that has since been retired (due to crash,
// stall, OOM, or proactive memory recycling). Callers can inspect
// *SessionRecycledError via errors.As to determine whether they must reload
// from their last saved checkpoint using Resume.
var ErrSessionRecycled = errors.New("ojas: worker recycled; session state lost")

// SessionRecycledError describes a session invalidated by a worker recycle.
type SessionRecycledError struct {
	ModelID              uint64
	OldGeneration        uint64
	CurrentGeneration    uint64
	Cause                string
	MustReloadCheckpoint bool
	LastCheckpoint       string
}

func (e *SessionRecycledError) Error() string {
	if e.MustReloadCheckpoint {
		if e.LastCheckpoint != "" {
			return fmt.Sprintf(
				"ojas: worker recycled (gen %d -> %d, cause=%q): stateful session %d lost; reload from checkpoint %q with Resume",
				e.OldGeneration, e.CurrentGeneration, e.Cause, e.ModelID, e.LastCheckpoint,
			)
		}
		return fmt.Sprintf(
			"ojas: worker recycled (gen %d -> %d, cause=%q): stateful session %d lost; reload from last checkpoint with Resume",
			e.OldGeneration, e.CurrentGeneration, e.Cause, e.ModelID,
		)
	}
	return fmt.Sprintf(
		"ojas: worker recycled (gen %d -> %d, cause=%q): model %d lost; reload model on new worker",
		e.OldGeneration, e.CurrentGeneration, e.Cause, e.ModelID,
	)
}

func (e *SessionRecycledError) Unwrap() error { return ErrSessionRecycled }

// IsolatedConfig configures supervised out-of-process worker execution for
// ojas GPU workloads.
type IsolatedConfig struct {
	// Factory creates the worker subprocess command (for example, an
	// ojas-worker binary or a test binary invoking ojas.ServeWorker).
	Factory ipc.Factory
	// Policy configures restart budgets, StallTimeout, CloseTimeout,
	// BufferBudget, and telemetry-driven MemoryPolicy. Zero defaults to
	// ipc.DefaultPolicy.
	Policy ipc.Policy
	// ModelRoot optionally sets the model root passed to every worker
	// generation via EnvModelRoot. Empty uses the last SetModelRoot value.
	ModelRoot string
}

type sessionRecord struct {
	generation     uint64
	training       bool
	lastCheckpoint string
}

type isolatedRuntime struct {
	sup *ipc.Supervisor

	mu       sync.Mutex
	sessions map[uint64]sessionRecord
	lastEvt  ipc.RetireEvent
}

var (
	isolationMu   sync.Mutex
	isolationPtr  atomic.Pointer[isolatedRuntime]
	modelRootMu   sync.RWMutex
	lastModelRoot string
)

func recordModelRoot(dir string) {
	modelRootMu.Lock()
	lastModelRoot = dir
	modelRootMu.Unlock()
}

func currentModelRoot() string {
	modelRootMu.RLock()
	defer modelRootMu.RUnlock()
	return lastModelRoot
}

func activeIsolation() *isolatedRuntime {
	return isolationPtr.Load()
}

// EnableIsolatedWorkers routes engine calls through a supervised gusset/ipc
// worker process instead of the in-process *gusset.Handle. Existing in-process
// mode remains the default until this is called (and is restored by
// DisableIsolatedWorkers).
func EnableIsolatedWorkers(ctx context.Context, cfg IsolatedConfig) error {
	if ctx == nil {
		return errors.New("ojas: nil context")
	}
	if cfg.Factory == nil {
		return errors.New("ojas: isolated worker factory is nil")
	}
	if cfg.ModelRoot != "" {
		recordModelRoot(cfg.ModelRoot)
	}

	pol := cfg.Policy
	if pol.MaxRestarts == 0 && pol.Window == 0 && pol.StartTimeout == 0 && pol.StallTimeout == 0 && pol.CloseTimeout == 0 {
		pol = ipc.DefaultPolicy
	}
	if pol.BufferBudget == 0 {
		pol.BufferBudget = bufferBudget.Load()
	}

	iso := &isolatedRuntime{
		sessions: make(map[uint64]sessionRecord),
	}

	userOnRetire := pol.OnRetire
	pol.OnRetire = func(ev ipc.RetireEvent) {
		iso.mu.Lock()
		iso.lastEvt = ev
		iso.mu.Unlock()
		if userOnRetire != nil {
			userOnRetire(ev)
		}
	}

	wrappedFactory := func() (*exec.Cmd, error) {
		cmd, err := cfg.Factory()
		if err != nil || cmd == nil {
			return cmd, err
		}
		if root := currentModelRoot(); root != "" {
			if cmd.Env == nil {
				cmd.Env = os.Environ()
			}
			cmd.Env = setEnvKey(cmd.Env, EnvModelRoot, root)
		}
		return cmd, nil
	}

	sup, err := ipc.Supervise(ctx, wrappedFactory, pol)
	if err != nil {
		return err
	}
	iso.sup = sup

	isolationMu.Lock()
	prev := isolationPtr.Swap(iso)
	isolationMu.Unlock()
	if prev != nil {
		_ = prev.sup.Close()
	}
	return nil
}

// DisableIsolatedWorkers closes the active supervised worker (if any) and
// returns ojas to the default in-process *gusset.Handle mode.
func DisableIsolatedWorkers() error {
	isolationMu.Lock()
	prev := isolationPtr.Swap(nil)
	isolationMu.Unlock()
	if prev == nil {
		return nil
	}
	return prev.sup.Close()
}

// WorkerTelemetry returns the latest telemetry snapshot from the active
// supervised worker, or the local process telemetry when running in-process.
func WorkerTelemetry() ipc.Telemetry {
	if iso := activeIsolation(); iso != nil {
		return iso.sup.Telemetry()
	}
	return localMemoryTelemetry()
}

// SupervisorStats returns the active supervisor's stats (generation, restart
// counts, circuit breaker state, last telemetry), or zero if running in-process.
func SupervisorStats() ipc.SupervisorStats {
	if iso := activeIsolation(); iso != nil {
		return iso.sup.Stats()
	}
	return ipc.SupervisorStats{}
}

// RecycleWorker proactively retires and replaces the active supervised worker
// generation. Returns nil if running in-process.
func RecycleWorker(cause string) error {
	if iso := activeIsolation(); iso != nil {
		return iso.sup.Recycle(cause)
	}
	return nil
}

func isModelScopedOp(opcode uint32) bool {
	switch opcode {
	case opGenerate, opFree, opTrainOpen, opTrainStep, opSave, opTokenizer, opTokenize, opSample,
		opDecoderOpen, opDecoderStep, opDecoderLen, opDecoderTrunc, opDecoderReset, opDecoderClose:
		return true
	default:
		return false
	}
}

func (iso *isolatedRuntime) call(ctx context.Context, opcode uint32, payload []byte) ([]byte, error) {
	// For model-scoped operations, verify the model's worker generation has
	// not been recycled before dispatching.
	var (
		hasModelID bool
		modelID    uint64
		rec        sessionRecord
		recFound   bool
	)
	if isModelScopedOp(opcode) && len(payload) >= 8 {
		hasModelID = true
		modelID = binary.LittleEndian.Uint64(payload[:8])
		liveGen := iso.sup.Generation()
		iso.mu.Lock()
		rec, recFound = iso.sessions[modelID]
		lastEvt := iso.lastEvt
		iso.mu.Unlock()
		if recFound && liveGen != rec.generation {
			return nil, &SessionRecycledError{
				ModelID:              modelID,
				OldGeneration:        rec.generation,
				CurrentGeneration:    liveGen,
				Cause:                lastEvt.Cause,
				MustReloadCheckpoint: rec.training || rec.lastCheckpoint != "",
				LastCheckpoint:       rec.lastCheckpoint,
			}
		}
	}

	ctx = gusset.ContextWithOpcode(ctx, opcode)
	var (
		out []byte
		err error
	)
	if len(payload) <= inlineLimit {
		out, err = iso.sup.Call(ctx, payload)
	} else {
		out, err = iso.callBuffer(ctx, payload)
	}

	if err != nil {
		// If a worker died mid-call on a tracked session (and the supervisor
		// did not exhaust its restart budget), surface SessionRecycledError so
		// callers know whether to reload from a checkpoint.
		if hasModelID && recFound && errors.Is(err, gusset.ErrPoisoned) && !errors.Is(err, ipc.ErrBudgetExhausted) {
			iso.mu.Lock()
			lastEvt := iso.lastEvt
			iso.mu.Unlock()
			cause := lastEvt.Cause
			if cause == "" {
				cause = err.Error()
			}
			return nil, &SessionRecycledError{
				ModelID:              modelID,
				OldGeneration:        rec.generation,
				CurrentGeneration:    iso.sup.Generation(),
				Cause:                cause,
				MustReloadCheckpoint: rec.training || rec.lastCheckpoint != "",
				LastCheckpoint:       rec.lastCheckpoint,
			}
		}
		return nil, annotateEngineError(err)
	}

	// Update session recovery metadata on success.
	iso.recordSuccess(opcode, payload, out)
	return out, nil
}

func (iso *isolatedRuntime) callBuffer(ctx context.Context, payload []byte) ([]byte, error) {
	buf, err := iso.sup.NewBuffer(len(payload))
	if err != nil {
		return nil, err
	}
	defer func() { _ = buf.Free() }()
	dst := buf.Bytes()
	if len(dst) < len(payload) {
		return nil, errors.New("ojas: ipc buffer view is short")
	}
	copy(dst, payload)
	outBuf, err := iso.sup.CallBuffer(ctx, buf)
	if err != nil {
		return nil, err
	}
	defer func() { _ = outBuf.Free() }()
	view := outBuf.Bytes()
	copied := make([]byte, len(view))
	copy(copied, view)
	runtime.KeepAlive(outBuf)
	return copied, nil
}

func (iso *isolatedRuntime) recordSuccess(opcode uint32, payload, out []byte) {
	iso.mu.Lock()
	defer iso.mu.Unlock()
	switch opcode {
	case opLoad, opNew, opResume:
		if len(out) >= 8 {
			id := binary.LittleEndian.Uint64(out[:8])
			iso.sessions[id] = sessionRecord{
				generation: iso.sup.Generation(),
				training:   opcode == opResume,
			}
		}
	case opTrainOpen:
		if len(payload) >= 8 {
			id := binary.LittleEndian.Uint64(payload[:8])
			rec := iso.sessions[id]
			rec.training = true
			if rec.generation == 0 {
				rec.generation = iso.sup.Generation()
			}
			iso.sessions[id] = rec
		}
	case opSave:
		if len(payload) >= 8 {
			id := binary.LittleEndian.Uint64(payload[:8])
			rec := iso.sessions[id]
			rec.lastCheckpoint = string(payload[8:])
			iso.sessions[id] = rec
		}
	case opFree:
		if len(payload) >= 8 {
			id := binary.LittleEndian.Uint64(payload[:8])
			delete(iso.sessions, id)
		}
	}
}

func setEnvKey(env []string, key, value string) []string {
	out := make([]string, 0, len(env)+1)
	for _, e := range env {
		k, _, ok := strings.Cut(e, "=")
		if ok && k == key {
			continue
		}
		out = append(out, e)
	}
	return append(out, key+"="+value)
}
