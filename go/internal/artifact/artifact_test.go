package artifact

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func buildTestTarGz(t *testing.T, files map[string][]byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for name, content := range files {
		hdr := &tar.Header{
			Name: name,
			Mode: 0o644,
			Size: int64(len(content)),
		}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatalf("write tar header %s: %v", name, err)
		}
		if _, err := tw.Write(content); err != nil {
			t.Fatalf("write tar body %s: %v", name, err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatalf("close tar: %v", err)
	}
	if err := gz.Close(); err != nil {
		t.Fatalf("close gzip: %v", err)
	}
	return buf.Bytes()
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func TestResolveTarget(t *testing.T) {
	for _, tc := range []struct {
		goos, goarch string
		want         string
		wantErr      bool
	}{
		{"darwin", "arm64", "darwin-arm64", false},
		{"linux", "amd64", "linux-amd64", false},
		{"linux", "arm64", "linux-arm64", false},
		{"windows", "amd64", "", true},
		{"darwin", "amd64", "", true},
	} {
		got, err := ResolveTarget(tc.goos, tc.goarch)
		if tc.wantErr {
			if err == nil {
				t.Errorf("ResolveTarget(%q, %q) succeeded (%v), want error", tc.goos, tc.goarch, got)
			}
			continue
		}
		if err != nil {
			t.Errorf("ResolveTarget(%q, %q) error: %v", tc.goos, tc.goarch, err)
		}
		if got.String() != tc.want {
			t.Errorf("ResolveTarget(%q, %q) = %q, want %q", tc.goos, tc.goarch, got.String(), tc.want)
		}
	}
}

func TestParseSHA256Sums(t *testing.T) {
	validHex := strings.Repeat("a", 64)
	sums, err := ParseSHA256Sums(strings.NewReader("# comment\n\n" + validHex + "  *libgusset-v0.1.0-linux-amd64.tar.gz\n"))
	if err != nil {
		t.Fatalf("ParseSHA256Sums: %v", err)
	}
	if sums["libgusset-v0.1.0-linux-amd64.tar.gz"] != validHex {
		t.Fatalf("unexpected sum: %v", sums)
	}

	if _, err := ParseSHA256Sums(strings.NewReader("short  foo.tar.gz\n")); err == nil {
		t.Fatal("expected error for short checksum")
	}
	if _, err := ParseSHA256Sums(strings.NewReader("")); err == nil {
		t.Fatal("expected error for empty SHA256SUMS")
	}
}

func TestFetchHappyPathAndCache(t *testing.T) {
	target := Target{GOOS: "linux", GOARCH: "amd64"}
	abiJSON, err := json.Marshal(ABIMetadata{
		GussetABIVersion: ExpectedGussetABIVersion,
		GussetVersion:    "0.0.3",
		OjasVersion:      "0.1.0",
		Target:           target.String(),
		PanicMode:        "unwind",
		BitcodeStripped:  true,
	})
	if err != nil {
		t.Fatal(err)
	}
	archiveBytes := buildTestTarGz(t, map[string][]byte{
		"libgusset.a":           []byte("!<arch>\nfake-archive-bytes"),
		"abi.json":              abiJSON,
		"include/gusset.h":      []byte("#define FFI_OK 0\n"),
		"include/ojas_engine.h": []byte("int ojas_engine_init(void);\n"),
	})
	tarName := ArchiveName("v0.1.0", target)
	sumsBody := sha256Hex(archiveBytes) + "  " + tarName + "\n"

	hits := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits++
		switch r.URL.Path {
		case "/v0.1.0/SHA256SUMS":
			_, _ = w.Write([]byte(sumsBody))
		case "/v0.1.0/" + tarName:
			_, _ = w.Write(archiveBytes)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	cacheDir := t.TempDir()
	res, err := Fetch(context.Background(), FetchOptions{
		Version:    "v0.1.0",
		BaseURL:    srv.URL,
		CacheDir:   cacheDir,
		GOOS:       "linux",
		GOARCH:     "amd64",
		HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatalf("Fetch failed: %v", err)
	}
	if res.ABI.GussetABIVersion != ExpectedGussetABIVersion {
		t.Fatalf("unexpected ABI version: %d", res.ABI.GussetABIVersion)
	}
	pcBytes, err := os.ReadFile(res.PCFilePath)
	if err != nil {
		t.Fatalf("read gusset.pc: %v", err)
	}
	pcText := string(pcBytes)
	if !strings.Contains(pcText, "includedir=${prefix}/include") || !strings.Contains(pcText, "-lgusset") {
		t.Fatalf("unexpected gusset.pc:\n%s", pcText)
	}
	if _, err := os.Stat(filepath.Join(res.IncludeDir, "gusset.h")); err != nil {
		t.Fatalf("missing extracted gusset.h: %v", err)
	}

	// Second call should hit the local cache without any HTTP requests.
	prevHits := hits
	cachedRes, err := Fetch(context.Background(), FetchOptions{
		Version:    "v0.1.0",
		BaseURL:    srv.URL,
		CacheDir:   cacheDir,
		GOOS:       "linux",
		GOARCH:     "amd64",
		HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatalf("cached Fetch failed: %v", err)
	}
	if cachedRes == nil {
		t.Fatal("cached Fetch returned nil result")
	}
	if cachedRes.Dir != res.Dir || cachedRes.ArchivePath != res.ArchivePath || cachedRes.PCFilePath != res.PCFilePath || cachedRes.IncludeDir != res.IncludeDir {
		t.Fatalf("cached Fetch paths mismatch: got %+v, want %+v", cachedRes, res)
	}
	if hits != prevHits {
		t.Fatalf("expected cache hit with 0 new HTTP requests, got %d", hits-prevHits)
	}
}

func TestFetchRejectsChecksumAndABIViolations(t *testing.T) {
	target := Target{GOOS: "darwin", GOARCH: "arm64"}
	tarName := ArchiveName("v0.1.0", target)

	cases := []struct {
		name      string
		abi       ABIMetadata
		badSum    bool
		traversal bool
		wantErr   string
	}{
		{
			name: "checksum mismatch",
			abi: ABIMetadata{
				GussetABIVersion: ExpectedGussetABIVersion,
				PanicMode:        "unwind",
				BitcodeStripped:  true,
				Target:           target.String(),
			},
			badSum:  true,
			wantErr: "SHA-256 mismatch",
		},
		{
			name: "ABI version drift",
			abi: ABIMetadata{
				GussetABIVersion: 99,
				PanicMode:        "unwind",
				BitcodeStripped:  true,
				Target:           target.String(),
			},
			wantErr: "ABI version mismatch",
		},
		{
			name: "panic abort refused",
			abi: ABIMetadata{
				GussetABIVersion: ExpectedGussetABIVersion,
				PanicMode:        "abort",
				BitcodeStripped:  true,
				Target:           target.String(),
			},
			wantErr: "panic_mode",
		},
		{
			name: "unstripped bitcode refused",
			abi: ABIMetadata{
				GussetABIVersion: ExpectedGussetABIVersion,
				PanicMode:        "unwind",
				BitcodeStripped:  false,
				Target:           target.String(),
			},
			wantErr: "bitcode-stripped",
		},
		{
			name: "missing target metadata refused",
			abi: ABIMetadata{
				GussetABIVersion: ExpectedGussetABIVersion,
				PanicMode:        "unwind",
				BitcodeStripped:  true,
				Target:           "",
			},
			wantErr: "archive target",
		},
		{
			name: "tar path traversal refused",
			abi: ABIMetadata{
				GussetABIVersion: ExpectedGussetABIVersion,
				PanicMode:        "unwind",
				BitcodeStripped:  true,
				Target:           target.String(),
			},
			traversal: true,
			wantErr:   "unsafe tar entry",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			abiJSON, _ := json.Marshal(tc.abi)
			files := map[string][]byte{
				"libgusset.a": []byte("!<arch>\nfake"),
				"abi.json":    abiJSON,
			}
			if tc.traversal {
				files["../escape.txt"] = []byte("nope")
			}
			archiveBytes := buildTestTarGz(t, files)
			sum := sha256Hex(archiveBytes)
			if tc.badSum {
				sum = strings.Repeat("0", 64)
			}
			sumsBody := sum + "  " + tarName + "\n"

			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/v0.1.0/SHA256SUMS":
					_, _ = w.Write([]byte(sumsBody))
				case "/v0.1.0/" + tarName:
					_, _ = w.Write(archiveBytes)
				default:
					http.NotFound(w, r)
				}
			}))
			defer srv.Close()

			_, err := Fetch(context.Background(), FetchOptions{
				Version:    "v0.1.0",
				BaseURL:    srv.URL,
				CacheDir:   t.TempDir(),
				GOOS:       target.GOOS,
				GOARCH:     target.GOARCH,
				HTTPClient: srv.Client(),
			})
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error = %q, want substring %q", err.Error(), tc.wantErr)
			}
		})
	}
}

func TestValidateVersionRejectsTraversal(t *testing.T) {
	for _, bad := range []string{"../escape", "v0.1.0/../../x", "..", ".", "v0.1.0\\bad", "v0.1.0;rm"} {
		if err := ValidateVersion(bad); err == nil {
			t.Errorf("ValidateVersion(%q) succeeded, want error", bad)
		}
		if _, err := Fetch(context.Background(), FetchOptions{
			Version:  bad,
			CacheDir: t.TempDir(),
			GOOS:     "linux",
			GOARCH:   "amd64",
		}); err == nil {
			t.Errorf("Fetch with version %q succeeded, want error", bad)
		}
	}
	for _, good := range []string{"v0.1.0", "v1.2.3-rc.1", "v0.1.0+build.1"} {
		if err := ValidateVersion(good); err != nil {
			t.Errorf("ValidateVersion(%q) failed: %v", good, err)
		}
	}
}

func TestFetchRevalidatesCorruptedCachedArchive(t *testing.T) {
	target := Target{GOOS: "linux", GOARCH: "amd64"}
	abiJSON, err := json.Marshal(ABIMetadata{
		GussetABIVersion: ExpectedGussetABIVersion,
		GussetVersion:    "0.0.3",
		OjasVersion:      "0.1.0",
		Target:           target.String(),
		PanicMode:        "unwind",
		BitcodeStripped:  true,
	})
	if err != nil {
		t.Fatal(err)
	}
	origArchive := []byte("!<arch>\noriginal-verified-bytes")
	archiveBytes := buildTestTarGz(t, map[string][]byte{
		"libgusset.a":           origArchive,
		"abi.json":              abiJSON,
		"include/gusset.h":      []byte("#define FFI_OK 0\n"),
		"include/ojas_engine.h": []byte("int ojas_engine_init(void);\n"),
	})
	tarName := ArchiveName("v0.1.0", target)
	sumsBody := sha256Hex(archiveBytes) + "  " + tarName + "\n"

	hits := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits++
		switch r.URL.Path {
		case "/v0.1.0/SHA256SUMS":
			_, _ = w.Write([]byte(sumsBody))
		case "/v0.1.0/" + tarName:
			_, _ = w.Write(archiveBytes)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	opts := FetchOptions{
		Version:    "v0.1.0",
		BaseURL:    srv.URL,
		CacheDir:   t.TempDir(),
		GOOS:       target.GOOS,
		GOARCH:     target.GOARCH,
		HTTPClient: srv.Client(),
	}
	res, err := Fetch(context.Background(), opts)
	if err != nil {
		t.Fatalf("initial Fetch failed: %v", err)
	}
	hitsAfterFirst := hits

	// Corrupt the cached libgusset.a on disk.
	if err := os.WriteFile(res.ArchivePath, []byte("!<arch>\ncorrupted-bytes"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Next Fetch must detect the digest mismatch and re-download the clean archive.
	res2, err := Fetch(context.Background(), opts)
	if err != nil {
		t.Fatalf("Fetch after cache corruption failed: %v", err)
	}
	if hits <= hitsAfterFirst {
		t.Fatalf("expected re-download after cache corruption, but HTTP hits stayed at %d", hits)
	}
	gotBytes, err := os.ReadFile(res2.ArchivePath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(gotBytes, origArchive) {
		t.Fatalf("restored archive bytes = %q, want %q", gotBytes, origArchive)
	}
}
