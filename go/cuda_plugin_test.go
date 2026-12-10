//go:build !windows

package ojas

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func buildMockCUDAPlugin(t *testing.T, name string, abiVersion uint32, memBytes uint64) string {
	t.Helper()
	cc, err := exec.LookPath("cc")
	if err != nil {
		t.Skip("cc not available to compile mock CUDA plugin")
	}
	dir := t.TempDir()
	src := filepath.Join(dir, name+".c")
	so := filepath.Join(dir, "lib"+name+".so")
	code := fmt.Sprintf(`
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint8_t *ptr; size_t cap; size_t len; } ErrBuf;
typedef struct {
    void *ctx;
    int32_t (*try_reserve)(void *ctx, uint64_t bytes, uint64_t *out_token);
    void (*release)(void *ctx, uint64_t token);
    uint64_t (*cap_bytes)(void *ctx);
} BudgetCb;
typedef struct {
    uint8_t memory_known;
    uint8_t resident_known;
    uint8_t pool_cache_known;
    uint8_t architecture;
    uint32_t _pad;
    uint64_t memory_bytes;
    uint64_t resident_bytes;
    uint64_t pool_cache_bytes;
} MemProbe;
typedef struct {
    uint32_t dtype;
    uint32_t rank;
    size_t shape[8];
    size_t byte_len;
} TensorDesc;
typedef struct {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t backend_kind;
    uint32_t _reserved;
    int32_t (*open)(uint64_t, const BudgetCb *, void **, ErrBuf *);
    int32_t (*rebudget)(void *, uint64_t, const BudgetCb *, void **, ErrBuf *);
    void (*close)(void *);
    int32_t (*probe_memory)(void *, MemProbe *, ErrBuf *);
    int32_t (*sync)(void *, ErrBuf *);
    uint8_t (*bf16_operands)(void *);
    int32_t (*tensor_upload)(void *, const TensorDesc *, const uint8_t *, size_t, void **, ErrBuf *);
    int32_t (*tensor_read_bytes)(void *, void *, size_t, size_t, uint8_t *, ErrBuf *);
    void (*tensor_free)(void *, void *);
} VtablePrefix;

typedef struct { BudgetCb cb; uint64_t ws_token; } MockSession;
typedef struct { size_t len; uint8_t data[]; } MockTensor;

static int32_t mock_open(uint64_t cap, const BudgetCb *cb, void **out, ErrBuf *err) {
    (void)cap; (void)err;
    MockSession *s = (MockSession *)calloc(1, sizeof(MockSession));
    if (!s) return -1;
    if (cb) {
        s->cb = *cb;
        if (cb->try_reserve) {
            int32_t rc = cb->try_reserve(cb->ctx, 1024, &s->ws_token);
            if (rc != 0) { free(s); return rc; }
        }
    }
    *out = s;
    return 0;
}
static int32_t mock_rebudget(void *h, uint64_t cap, const BudgetCb *cb, void **out, ErrBuf *err) {
    (void)h;
    return mock_open(cap, cb, out, err);
}
static void mock_close(void *h) {
    MockSession *s = (MockSession *)h;
    if (!s) return;
    if (s->ws_token != 0 && s->cb.release) s->cb.release(s->cb.ctx, s->ws_token);
    free(s);
}
static int32_t mock_probe(void *h, MemProbe *out, ErrBuf *err) {
    (void)h; (void)err;
    out->memory_known = 1;
    out->resident_known = 1;
    out->pool_cache_known = 1;
    out->architecture = 2;
    out->_pad = 0;
    out->memory_bytes = %dULL;
    out->resident_bytes = 8192ULL;
    out->pool_cache_bytes = 2048ULL;
    return 0;
}
static int32_t mock_sync(void *h, ErrBuf *err) { (void)h; (void)err; return 0; }
static uint8_t mock_bf16(void *h) { (void)h; return 1; }
static int32_t mock_upload(void *h, const TensorDesc *d, const uint8_t *p, size_t n, void **out, ErrBuf *err) {
    (void)h; (void)d; (void)err;
    MockTensor *t = (MockTensor *)malloc(sizeof(MockTensor) + n);
    if (!t) return -1;
    t->len = n;
    if (n > 0 && p) memcpy(t->data, p, n);
    *out = t;
    return 0;
}
static int32_t mock_read(void *h, void *tensor, size_t off, size_t n, uint8_t *dst, ErrBuf *err) {
    (void)h; (void)err;
    MockTensor *t = (MockTensor *)tensor;
    if (!t || off + n > t->len) return -8;
    if (n > 0) memcpy(dst, t->data + off, n);
    return 0;
}
static void mock_free(void *h, void *tensor) { (void)h; free(tensor); }

int32_t ojas_backend_plugin_v1(VtablePrefix *out) {
    if (!out) return -13;
    out->abi_version = %dU;
    out->backend_kind = 5U;
    out->open = mock_open;
    out->rebudget = mock_rebudget;
    out->close = mock_close;
    out->probe_memory = mock_probe;
    out->sync = mock_sync;
    out->bf16_operands = mock_bf16;
    out->tensor_upload = mock_upload;
    out->tensor_read_bytes = mock_read;
    out->tensor_free = mock_free;
    return 0;
}
`, memBytes, abiVersion)
	if err := os.WriteFile(src, []byte(code), 0o600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(cc, "-shared", "-fPIC", "-O2", "-o", so, src)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("compile mock plugin: %v\n%s", err, out)
	}
	return so
}

func TestCUDAPluginLoadProfileAndModelCreation(t *testing.T) {
	harness(t)
	clearBackendPlugin()
	t.Cleanup(func() {
		clearBackendPlugin()
	})
	ctx := context.Background()

	// Without a loaded plugin, DeviceProfile(DeviceCUDA) refuses cleanly.
	if _, err := DeviceProfile(ctx, 0, DeviceCUDA); err == nil {
		t.Fatal("DeviceProfile(DeviceCUDA) succeeded without a plugin")
	}

	// Bare library names (implicit search path) are refused.
	if err := LoadBackendPlugin(ctx, "libojas_cuda.so"); err == nil || !strings.Contains(err.Error(), "directory separator") {
		t.Fatalf("expected implicit search path refusal, got: %v", err)
	}

	// Valid plugin loads and wires DeviceProfile(DeviceCUDA) and NewModel(DeviceCUDA).
	const mockVRAM = 16 << 30
	goodSO := buildMockCUDAPlugin(t, "go_mock_cuda", 1, mockVRAM)
	if err := LoadBackendPlugin(ctx, goodSO); err != nil {
		t.Fatalf("LoadBackendPlugin(good): %v", err)
	}

	// ABI mismatch fails and leaves the loaded plugin intact.
	badSO := buildMockCUDAPlugin(t, "go_mock_bad_abi", 99, 1<<30)
	if err := LoadBackendPlugin(ctx, badSO); err == nil || !strings.Contains(err.Error(), "ABI version mismatch") {
		t.Fatalf("expected ABI version mismatch, got: %v", err)
	}

	prof, err := DeviceProfile(ctx, 1<<30, DeviceCUDA)
	if err != nil {
		t.Fatalf("DeviceProfile(DeviceCUDA): %v", err)
	}
	if !prof.ProbeDevice.Known || prof.ProbeDevice.Value != uint64(DeviceCUDA) {
		t.Fatalf("ProbeDevice = %+v, want %d", prof.ProbeDevice, DeviceCUDA)
	}
	if !prof.DeviceMemoryBytes.Known || prof.DeviceMemoryBytes.Value != mockVRAM {
		t.Fatalf("DeviceMemoryBytes = %+v, want %d", prof.DeviceMemoryBytes, mockVRAM)
	}
	if !prof.DeviceResidentBytes.Known || prof.DeviceResidentBytes.Value != 8192 {
		t.Fatalf("DeviceResidentBytes = %+v, want 8192", prof.DeviceResidentBytes)
	}
	if !prof.DevicePoolCacheBytes.Known || prof.DevicePoolCacheBytes.Value != 2048 {
		t.Fatalf("DevicePoolCacheBytes = %+v, want 2048", prof.DevicePoolCacheBytes)
	}
	if !prof.DeviceSharesHost.Known || prof.DeviceSharesHost.Value != 0 {
		t.Fatalf("DeviceSharesHost = %+v, want 0 (discrete)", prof.DeviceSharesHost)
	}

	// NewModel on DeviceCUDA uploads weights through the plugin and frees cleanly.
	id, err := NewModel(ctx, nanoSpec(), 7, LoadOptions{Device: DeviceCUDA})
	if err != nil {
		t.Fatalf("NewModel(DeviceCUDA): %v", err)
	}
	if err := Free(ctx, id); err != nil {
		t.Fatalf("Free(DeviceCUDA): %v", err)
	}
}
