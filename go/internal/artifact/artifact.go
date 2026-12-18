// Package artifact downloads, checksum-verifies, ABI-checks, and stages
// prebuilt libgusset.a release archives for github.com/bharathvbcr/ojas/go.
//
// This package is pure Go (no cgo) so it can be built and run without a Rust
// toolchain or an existing libgusset.a on disk.
package artifact

import (
	"archive/tar"
	"bufio"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

const (
	// DefaultVersion is the release tag of libgusset archives matched to this module.
	DefaultVersion = "v0.1.0"

	// DefaultBaseURL is the GitHub Releases download base URL for ojas.
	DefaultBaseURL = "https://github.com/bharathvbcr/ojas/releases/download"

	// ExpectedGussetABIVersion must match gusset's AbiLayout.version (R12).
	ExpectedGussetABIVersion uint32 = 2

	defaultHTTPTimeout = 5 * time.Minute
)

// Target identifies a supported prebuilt native archive platform.
type Target struct {
	GOOS   string
	GOARCH string
}

// String returns the canonical "<goos>-<goarch>" triple used in archive names.
func (t Target) String() string {
	return t.GOOS + "-" + t.GOARCH
}

// ResolveTarget validates goos/goarch against the supported prebuilt matrix
// (darwin/arm64, linux/amd64, linux/arm64). Empty values default to runtime.GOOS/GOARCH.
func ResolveTarget(goos, goarch string) (Target, error) {
	if goos == "" {
		goos = runtime.GOOS
	}
	if goarch == "" {
		goarch = runtime.GOARCH
	}
	t := Target{GOOS: goos, GOARCH: goarch}
	switch t.String() {
	case "darwin-arm64", "linux-amd64", "linux-arm64":
		return t, nil
	default:
		return Target{}, fmt.Errorf("ojas/artifact: unsupported target %s (supported: darwin-arm64, linux-amd64, linux-arm64)", t.String())
	}
}

// ArchiveName returns the release tarball filename for a version and target.
func ArchiveName(version string, t Target) string {
	return fmt.Sprintf("libgusset-%s-%s.tar.gz", version, t.String())
}

// ABIMetadata is embedded as abi.json inside every prebuilt libgusset tarball
// and verified before the archive is exposed to pkg-config / cgo.
type ABIMetadata struct {
	GussetABIVersion uint32 `json:"gusset_abi_version"`
	GussetVersion    string `json:"gusset_version"`
	OjasVersion      string `json:"ojas_version"`
	Target           string `json:"target"`
	PanicMode        string `json:"panic_mode"`
	BitcodeStripped  bool   `json:"bitcode_stripped"`
}

// Validate checks that the archive's ABI version, panic mode, bitcode stripping,
// and target match what github.com/bharathvbcr/ojas/go requires.
func (m ABIMetadata) Validate(t Target) error {
	if m.GussetABIVersion != ExpectedGussetABIVersion {
		return fmt.Errorf("ojas/artifact: gusset ABI version mismatch: archive has %d, expected %d", m.GussetABIVersion, ExpectedGussetABIVersion)
	}
	if m.PanicMode != "unwind" {
		return fmt.Errorf("ojas/artifact: archive panic_mode is %q, required \"unwind\" (gusset R2)", m.PanicMode)
	}
	if !m.BitcodeStripped {
		return errors.New("ojas/artifact: archive is not bitcode-stripped (required for Go 1.27 cgo flag checks)")
	}
	if m.Target != t.String() {
		return fmt.Errorf("ojas/artifact: archive target %q does not match requested target %q", m.Target, t.String())
	}
	return nil
}

// ValidateVersion checks that version is a safe single-segment release identifier
// without path separators or traversal components.
func ValidateVersion(version string) error {
	if version == "" || version == "." || version == ".." || strings.HasPrefix(version, ".") || strings.Contains(version, "..") {
		return fmt.Errorf("ojas/artifact: invalid version %q", version)
	}
	for i := 0; i < len(version); i++ {
		c := version[i]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_' || c == '+' {
			continue
		}
		return fmt.Errorf("ojas/artifact: invalid version %q", version)
	}
	return nil
}

// ParseSHA256Sums parses a standard SHA256SUMS file (`<hex>  <filename>`).
func ParseSHA256Sums(r io.Reader) (map[string]string, error) {
	sums := make(map[string]string)
	scanner := bufio.NewScanner(r)
	lineNo := 0
	for scanner.Scan() {
		lineNo++
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return nil, fmt.Errorf("ojas/artifact: malformed SHA256SUMS line %d", lineNo)
		}
		sum := strings.ToLower(fields[0])
		if len(sum) != 64 {
			return nil, fmt.Errorf("ojas/artifact: invalid SHA-256 length on line %d", lineNo)
		}
		if _, err := hex.DecodeString(sum); err != nil {
			return nil, fmt.Errorf("ojas/artifact: invalid SHA-256 hex on line %d: %w", lineNo, err)
		}
		name := strings.TrimPrefix(fields[1], "*")
		name = filepath.Base(name)
		sums[name] = sum
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if len(sums) == 0 {
		return nil, errors.New("ojas/artifact: SHA256SUMS contains no entries")
	}
	return sums, nil
}

// VerifySHA256 hashes path and compares it against expectedHex.
func VerifySHA256(path, expectedHex string) error {
	expected := strings.ToLower(strings.TrimSpace(expectedHex))
	if len(expected) != 64 {
		return fmt.Errorf("ojas/artifact: invalid expected SHA-256 %q", expectedHex)
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return err
	}
	got := hex.EncodeToString(h.Sum(nil))
	if got != expected {
		return fmt.Errorf("ojas/artifact: SHA-256 mismatch for %s: got %s, want %s", filepath.Base(path), got, expected)
	}
	return nil
}

// FetchOptions configures Fetch.
type FetchOptions struct {
	Version    string
	BaseURL    string
	CacheDir   string
	GOOS       string
	GOARCH     string
	HTTPClient *http.Client
	Force      bool
}

// FetchResult describes the verified, staged native library directory.
type FetchResult struct {
	Dir         string
	ArchivePath string
	PCFilePath  string
	IncludeDir  string
	SHA256      string
	ABI         ABIMetadata
}

// DefaultCacheDir returns the default user cache directory for libgusset archives.
func DefaultCacheDir() (string, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", fmt.Errorf("ojas/artifact: determine user cache dir: %w", err)
	}
	return filepath.Join(base, "ojas", "libgusset"), nil
}

// Fetch downloads, SHA-256 verifies, ABI-validates, and extracts the matching
// prebuilt libgusset archive, then writes a self-contained gusset.pc file.
func Fetch(ctx context.Context, opts FetchOptions) (*FetchResult, error) {
	if opts.Version == "" {
		opts.Version = DefaultVersion
	}
	if err := ValidateVersion(opts.Version); err != nil {
		return nil, err
	}
	if opts.BaseURL == "" {
		if env := os.Getenv("OJAS_ARTIFACT_BASE_URL"); env != "" {
			opts.BaseURL = env
		} else {
			opts.BaseURL = DefaultBaseURL
		}
	}
	if opts.CacheDir == "" {
		dir, err := DefaultCacheDir()
		if err != nil {
			return nil, err
		}
		opts.CacheDir = dir
	}
	if opts.HTTPClient == nil {
		opts.HTTPClient = &http.Client{Timeout: defaultHTTPTimeout}
	}

	target, err := ResolveTarget(opts.GOOS, opts.GOARCH)
	if err != nil {
		return nil, err
	}

	destDir := filepath.Join(opts.CacheDir, opts.Version, target.String())
	archivePath := filepath.Join(destDir, "libgusset.a")
	archiveSumPath := filepath.Join(destDir, "libgusset.a.sha256")
	pcPath := filepath.Join(destDir, "gusset.pc")
	abiPath := filepath.Join(destDir, "abi.json")
	includeDir := filepath.Join(destDir, "include")

	// Reuse a valid cached extraction unless Force is requested. Revalidate the
	// extracted libgusset.a against its recorded SHA-256 so corrupted or altered
	// cached archives are never silently reused.
	if !opts.Force {
		if abi, err := readAndValidateABI(abiPath, target); err == nil {
			if sumBytes, err := os.ReadFile(archiveSumPath); err == nil {
				cachedSum := strings.TrimSpace(string(sumBytes))
				if err := VerifySHA256(archivePath, cachedSum); err == nil {
					if _, err := os.Stat(pcPath); err == nil {
						return &FetchResult{
							Dir:         destDir,
							ArchivePath: archivePath,
							PCFilePath:  pcPath,
							IncludeDir:  includeDir,
							SHA256:      cachedSum,
							ABI:         abi,
						}, nil
					}
				}
			}
		}
	}

	base := strings.TrimRight(opts.BaseURL, "/")
	sumsURL := fmt.Sprintf("%s/%s/SHA256SUMS", base, opts.Version)
	sumsBytes, err := downloadBytes(ctx, opts.HTTPClient, sumsURL)
	if err != nil {
		return nil, fmt.Errorf("ojas/artifact: fetch SHA256SUMS from %s: %w", sumsURL, err)
	}
	sums, err := ParseSHA256Sums(strings.NewReader(string(sumsBytes)))
	if err != nil {
		return nil, err
	}

	tarName := ArchiveName(opts.Version, target)
	expectedSum, ok := sums[tarName]
	if !ok {
		return nil, fmt.Errorf("ojas/artifact: %s not listed in SHA256SUMS", tarName)
	}

	if err := os.MkdirAll(opts.CacheDir, 0o755); err != nil {
		return nil, err
	}
	tmpTar, err := os.CreateTemp(opts.CacheDir, "libgusset-*.tar.gz")
	if err != nil {
		return nil, err
	}
	tmpTarPath := tmpTar.Name()
	defer os.Remove(tmpTarPath)

	tarURL := fmt.Sprintf("%s/%s/%s", base, opts.Version, tarName)
	if err := downloadToWriter(ctx, opts.HTTPClient, tarURL, tmpTar); err != nil {
		tmpTar.Close()
		return nil, fmt.Errorf("ojas/artifact: download %s: %w", tarURL, err)
	}
	if err := tmpTar.Close(); err != nil {
		return nil, err
	}

	if err := VerifySHA256(tmpTarPath, expectedSum); err != nil {
		return nil, err
	}

	// Extract into a staging directory first so a failed validation never
	// leaves a broken cache entry behind.
	stageDir, err := os.MkdirTemp(opts.CacheDir, "stage-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(stageDir)

	if err := extractTarGz(tmpTarPath, stageDir); err != nil {
		return nil, err
	}

	abi, err := readAndValidateABI(filepath.Join(stageDir, "abi.json"), target)
	if err != nil {
		return nil, err
	}
	stagedArchive := filepath.Join(stageDir, "libgusset.a")
	st, err := os.Stat(stagedArchive)
	if err != nil || st.Size() == 0 {
		return nil, errors.New("ojas/artifact: archive missing non-empty libgusset.a")
	}
	libSum, err := hashFileSHA256(stagedArchive)
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(filepath.Join(stageDir, "libgusset.a.sha256"), []byte(libSum+"\n"), 0o644); err != nil {
		return nil, err
	}

	if _, err := WritePkgConfig(stageDir, target, abi.GussetVersion); err != nil {
		return nil, err
	}

	if err := os.MkdirAll(filepath.Dir(destDir), 0o755); err != nil {
		return nil, err
	}
	if err := os.RemoveAll(destDir); err != nil {
		return nil, err
	}
	if err := os.Rename(stageDir, destDir); err != nil {
		return nil, err
	}

	return &FetchResult{
		Dir:         destDir,
		ArchivePath: archivePath,
		PCFilePath:  pcPath,
		IncludeDir:  includeDir,
		SHA256:      expectedSum,
		ABI:         abi,
	}, nil
}

func hashFileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// WritePkgConfig writes a self-contained gusset.pc into dir for target,
// pointing includedir at ${prefix}/include.
func WritePkgConfig(dir string, t Target, gussetVersion string) (string, error) {
	return WritePkgConfigWithInclude(dir, "${prefix}/include", t, gussetVersion)
}

// WritePkgConfigWithInclude writes a self-contained gusset.pc into dir for
// target with an explicit includedir value.
func WritePkgConfigWithInclude(dir, includeDir string, t Target, gussetVersion string) (string, error) {
	if gussetVersion == "" {
		gussetVersion = "0.0.3"
	}
	if includeDir == "" {
		includeDir = "${prefix}/include"
	}
	var libs string
	switch t.GOOS {
	case "darwin":
		libs = "-L${libdir} -lgusset -lpthread -lm -ldl -lobjc -framework Metal -framework Foundation -framework QuartzCore -framework CoreFoundation -framework CoreGraphics -framework Accelerate -framework AudioToolbox -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework ImageIO -framework VideoToolbox"
	case "linux":
		libs = "-L${libdir} -lgusset -lgcc_s -lutil -lrt -lpthread -lm -ldl -lc"
	default:
		return "", fmt.Errorf("ojas/artifact: unsupported OS %q for pkg-config", t.GOOS)
	}

	content := fmt.Sprintf(`prefix=${pcfiledir}
libdir=${prefix}
includedir=%s

Name: gusset
Description: ojas umbrella staticlib (libgusset.a), prebuilt %s
Version: %s
Libs: %s
Cflags: -I${includedir}
`, includeDir, t.String(), gussetVersion, libs)

	pcPath := filepath.Join(dir, "gusset.pc")
	if err := os.WriteFile(pcPath, []byte(content), 0o644); err != nil {
		return "", err
	}
	return pcPath, nil
}

func readAndValidateABI(path string, t Target) (ABIMetadata, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return ABIMetadata{}, fmt.Errorf("ojas/artifact: read abi.json: %w", err)
	}
	var m ABIMetadata
	if err := json.Unmarshal(data, &m); err != nil {
		return ABIMetadata{}, fmt.Errorf("ojas/artifact: parse abi.json: %w", err)
	}
	if err := m.Validate(t); err != nil {
		return ABIMetadata{}, err
	}
	return m, nil
}

func downloadBytes(ctx context.Context, client *http.Client, rawURL string) ([]byte, error) {
	var buf strings.Builder
	if err := downloadToWriter(ctx, client, rawURL, &buf); err != nil {
		return nil, err
	}
	return []byte(buf.String()), nil
}

func downloadToWriter(ctx context.Context, client *http.Client, rawURL string, w io.Writer) error {
	u, err := url.Parse(rawURL)
	if err != nil {
		return err
	}
	if u.Scheme == "file" {
		f, err := os.Open(u.Path)
		if err != nil {
			return err
		}
		defer f.Close()
		_, err = io.Copy(w, f)
		return err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return err
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("HTTP %d from %s", resp.StatusCode, rawURL)
	}
	_, err = io.Copy(w, resp.Body)
	return err
}

func extractTarGz(tarPath, destDir string) error {
	f, err := os.Open(tarPath)
	if err != nil {
		return err
	}
	defer f.Close()

	gz, err := gzip.NewReader(f)
	if err != nil {
		return fmt.Errorf("ojas/artifact: gzip open: %w", err)
	}
	defer gz.Close()

	tr := tar.NewReader(gz)
	cleanDest := filepath.Clean(destDir)
	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return fmt.Errorf("ojas/artifact: tar read: %w", err)
		}

		cleanName := filepath.Clean(hdr.Name)
		if cleanName == "." || cleanName == "" {
			continue
		}
		if filepath.IsAbs(cleanName) || strings.HasPrefix(cleanName, ".."+string(filepath.Separator)) || cleanName == ".." {
			return fmt.Errorf("ojas/artifact: unsafe tar entry path %q", hdr.Name)
		}
		outPath := filepath.Join(cleanDest, cleanName)
		if !strings.HasPrefix(outPath, cleanDest+string(filepath.Separator)) {
			return fmt.Errorf("ojas/artifact: tar entry escapes destination: %q", hdr.Name)
		}

		switch hdr.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(outPath, 0o755); err != nil {
				return err
			}
		case tar.TypeReg:
			if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
				return err
			}
			out, err := os.OpenFile(outPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
			if err != nil {
				return err
			}
			if _, err := io.Copy(out, tr); err != nil {
				out.Close()
				return err
			}
			if err := out.Close(); err != nil {
				return err
			}
		default:
			return fmt.Errorf("ojas/artifact: unsupported tar entry type %d for %q", hdr.Typeflag, hdr.Name)
		}
	}
	return nil
}
