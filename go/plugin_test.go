package ojas

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func copyFile(t *testing.T, src, dst string) {
	t.Helper()
	in, err := os.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	if _, err := io.Copy(out, in); err != nil {
		t.Fatal(err)
	}
}

func TestCUDAPluginConfigAndFailClosed(t *testing.T) {
	ctx := context.Background()
	t.Cleanup(func() {
		_ = ClearCUDAPlugin(ctx)
	})
	if err := ClearCUDAPlugin(ctx); err != nil {
		t.Fatalf("ClearCUDAPlugin: %v", err)
	}

	dir := t.TempDir()
	if err := SetPluginRoot(ctx, dir); err != nil {
		t.Fatalf("SetPluginRoot(%q): %v", dir, err)
	}

	// Escape paths, absolute paths, and missing files are refused.
	if err := SetCUDAPlugin(ctx, "../libojas_cuda.so"); err == nil || !strings.Contains(err.Error(), "..") {
		t.Fatalf("expected '..' refusal, got: %v", err)
	}
	if err := SetCUDAPlugin(ctx, "/tmp/libojas_cuda.so"); err == nil || !strings.Contains(err.Error(), "relative") {
		t.Fatalf("expected relative path refusal, got: %v", err)
	}
	if err := SetCUDAPlugin(ctx, "does_not_exist.so"); err == nil {
		t.Fatalf("expected missing plugin error, got nil")
	}

	// Without a plugin configured, DeviceCUDA fails closed with the CUDA_REFUSED message.
	_, err := NewModel(ctx, nanoSpec(), 1, LoadOptions{
		Device:      DeviceCUDA,
		BudgetBytes: 128 << 20,
	})
	if err == nil || !strings.Contains(err.Error(), "device 5 (CUDA) is refused") {
		t.Fatalf("expected CUDA_REFUSED without plugin, got: %v", err)
	}

	// If sibling libojas_cuda.so is built, load it through SetCUDAPlugin,
	// confirm symlinks are refused, confirm ABI handshake succeeds, and
	// confirm DeviceCUDA routes into the plugin (failing closed with NoDevice
	// on a CPU-only host rather than CUDA_REFUSED).
	pluginSrc := os.Getenv("OJAS_TEST_CUDA_PLUGIN")
	if pluginSrc == "" {
		cand := filepath.Join("..", "..", "ojas-cuda", "target", "debug", "libojas_cuda.so")
		if info, statErr := os.Stat(cand); statErr == nil && !info.IsDir() {
			pluginSrc = cand
		}
	}
	if pluginSrc != "" {
		dst := filepath.Join(dir, "libojas_cuda.so")
		copyFile(t, pluginSrc, dst)
		link := filepath.Join(dir, "link_cuda.so")
		if err := os.Symlink(dst, link); err != nil {
			t.Fatal(err)
		}
		if err := SetCUDAPlugin(ctx, "link_cuda.so"); err == nil || !strings.Contains(err.Error(), "symbolic link") {
			t.Fatalf("expected symlink refusal, got: %v", err)
		}
		if err := SetCUDAPlugin(ctx, "libojas_cuda.so"); err != nil {
			t.Fatalf("SetCUDAPlugin(libojas_cuda.so): %v", err)
		}
		id, err := NewModel(ctx, nanoSpec(), 1, LoadOptions{
			Device:      DeviceCUDA,
			BudgetBytes: 128 << 20,
		})
		if err == nil {
			_ = Free(ctx, id)
			t.Log("CUDA device opened via dynamic plugin")
		} else if strings.Contains(err.Error(), "device 5 (CUDA) is refused") {
			t.Fatalf("expected DeviceCUDA to dispatch to loaded plugin, still got CUDA_REFUSED: %v", err)
		} else {
			t.Logf("CUDA plugin loaded and dispatched cleanly; CPU-only host failed closed as expected: %v", err)
		}

		// Clearing the plugin reverts DeviceCUDA to CUDA_REFUSED.
		if err := ClearCUDAPlugin(ctx); err != nil {
			t.Fatalf("ClearCUDAPlugin: %v", err)
		}
		_, err = NewModel(ctx, nanoSpec(), 1, LoadOptions{
			Device:      DeviceCUDA,
			BudgetBytes: 128 << 20,
		})
		if err == nil || !strings.Contains(err.Error(), "device 5 (CUDA) is refused") {
			t.Fatalf("expected CUDA_REFUSED after ClearCUDAPlugin, got: %v", err)
		}
	}
}
