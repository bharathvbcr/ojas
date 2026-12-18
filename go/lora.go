package ojas

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
)

// LoRA target projection bitmask flags (ojas-capi/src/lora.rs).
const (
	LoRATargetQ    uint32 = 1 << 0
	LoRATargetK    uint32 = 1 << 1
	LoRATargetV    uint32 = 1 << 2
	LoRATargetO    uint32 = 1 << 3
	LoRATargetGate uint32 = 1 << 4
	LoRATargetUp   uint32 = 1 << 5
	LoRATargetDown uint32 = 1 << 6
	LoRATargetAttn uint32 = LoRATargetQ | LoRATargetK | LoRATargetV | LoRATargetO
	LoRATargetAll  uint32 = LoRATargetAttn | LoRATargetGate | LoRATargetUp | LoRATargetDown
)

// LoRAConfig configures a session-bound LoRA adapter attached via LoRAAttach.
type LoRAConfig struct {
	// Rank is the low-rank bottleneck dimension (>= 1).
	Rank uint32
	// Alpha is the LoRA scaling numerator (scaling = Alpha / Rank, >= 0).
	Alpha float32
	// Dropout is optional dropout probability in [0, 1).
	Dropout float32
	// Targets is a bitmask of LoRATarget* flags (defaults to LoRATargetAttn when 0).
	Targets uint32
	// Seed initializes the deterministic Kaiming-uniform A matrices.
	Seed uint64
}

// LoRAAttach allocates and attaches a LoRA adapter to live session id on its
// device, returning the number of attached adapter tensors (2 per site).
func LoRAAttach(ctx context.Context, id uint64, cfg LoRAConfig) (uint32, error) {
	if ctx == nil {
		return 0, errors.New("ojas: nil context")
	}
	r := new(record)
	r.u32(tagLoRARank, cfg.Rank).f32(tagLoRAAlpha, cfg.Alpha)
	if cfg.Dropout != 0 {
		r.f32(tagLoRADropout, cfg.Dropout)
	}
	if cfg.Targets != 0 {
		r.u32(tagLoRATargets, cfg.Targets)
	}
	if cfg.Seed != 0 {
		r.u64(tagSeed, cfg.Seed)
	}
	payload := r.bytes(binary.LittleEndian.AppendUint64(nil, id))
	out, err := callEngine(ctx, opLoRAAttach, payload)
	if err != nil {
		return 0, err
	}
	if len(out) != 4 {
		return 0, fmt.Errorf("ojas: lora attach: unexpected %d-byte result", len(out))
	}
	return binary.LittleEndian.Uint32(out), nil
}

// LoRAToggle enables or disables session id's attached LoRA adapter without
// freeing its tensors (enabling single-model DPO reference passes).
func LoRAToggle(ctx context.Context, id uint64, enabled bool) (bool, error) {
	if ctx == nil {
		return false, errors.New("ojas: nil context")
	}
	payload := binary.LittleEndian.AppendUint64(nil, id)
	if enabled {
		payload = append(payload, 1)
	} else {
		payload = append(payload, 0)
	}
	out, err := callEngine(ctx, opLoRAToggle, payload)
	if err != nil {
		return false, err
	}
	if len(out) != 1 {
		return false, fmt.Errorf("ojas: lora toggle: unexpected %d-byte result", len(out))
	}
	return out[0] != 0, nil
}

// LoRASave writes session id's attached LoRA adapter weights to relPath (a
// safetensors file relative to SetModelRoot).
func LoRASave(ctx context.Context, id uint64, relPath string) error {
	if ctx == nil {
		return errors.New("ojas: nil context")
	}
	payload := binary.LittleEndian.AppendUint64(nil, id)
	payload = append(payload, []byte(relPath)...)
	_, err := callEngine(ctx, opLoRASave, payload)
	return err
}

// LoRADetach removes session id's attached LoRA adapter and returns its memory
// charge back to the session budget.
func LoRADetach(ctx context.Context, id uint64) error {
	if ctx == nil {
		return errors.New("ojas: nil context")
	}
	payload := binary.LittleEndian.AppendUint64(nil, id)
	_, err := callEngine(ctx, opLoRADetach, payload)
	return err
}
