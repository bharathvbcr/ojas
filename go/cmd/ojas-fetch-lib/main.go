// Command ojas-fetch-lib downloads, checksum-verifies, and stages a prebuilt
// libgusset.a release archive for github.com/bharathvbcr/ojas/go so Go
// consumers can build and test without a Rust toolchain. Contributors with a
// local Rust checkout can pass -build-local to compile and strip libgusset.a
// from source instead.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/bharathvbcr/ojas/go/internal/artifact"
)

const fetchTimeout = 5 * time.Minute

func main() {
	var (
		version    = flag.String("version", artifact.DefaultVersion, "release version tag (e.g. v0.1.0)")
		baseURL    = flag.String("base-url", "", "override release download base URL (default: GitHub Releases or $OJAS_ARTIFACT_BASE_URL)")
		cacheDir   = flag.String("cache-dir", "", "cache directory for staged archives")
		goos       = flag.String("os", runtime.GOOS, "target GOOS (darwin, linux)")
		goarch     = flag.String("arch", runtime.GOARCH, "target GOARCH (arm64, amd64)")
		force      = flag.Bool("force", false, "re-download and re-verify even if cached")
		buildLocal = flag.Bool("build-local", false, "contributor fallback: build libgusset.a locally with cargo and strip LLVM bitcode")
		release    = flag.Bool("release", false, "with -build-local, build with --release profile")
		printPC    = flag.Bool("print-pkg-config-path", false, "print only the PKG_CONFIG_PATH directory to stdout")
	)
	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "usage: ojas-fetch-lib [flags] [-- command args...]\n\n")
		fmt.Fprintf(os.Stderr, "Fetches a checksum- and ABI-verified prebuilt libgusset.a archive (or builds\n")
		fmt.Fprintf(os.Stderr, "locally with -build-local), writes gusset.pc, and optionally executes a command\n")
		fmt.Fprintf(os.Stderr, "with PKG_CONFIG_PATH configured.\n\n")
		flag.PrintDefaults()
	}
	flag.Parse()

	args := flag.Args()
	var wrappedCmd *exec.Cmd
	if len(args) > 0 {
		var err error
		wrappedCmd, err = newWrappedCommand(args)
		if err != nil {
			fmt.Fprintf(os.Stderr, "ojas-fetch-lib: %v\n", err)
			os.Exit(1)
		}
	}

	var pcDir string
	if *buildLocal {
		var err error
		pcDir, err = buildLocalArchive(*release)
		if err != nil {
			fmt.Fprintf(os.Stderr, "ojas-fetch-lib: %v\n", err)
			os.Exit(1)
		}
	} else {
		ctx, cancel := context.WithTimeout(context.Background(), fetchTimeout)
		defer cancel()
		res, err := artifact.Fetch(ctx, artifact.FetchOptions{
			Version:  *version,
			BaseURL:  *baseURL,
			CacheDir: *cacheDir,
			GOOS:     *goos,
			GOARCH:   *goarch,
			Force:    *force,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "ojas-fetch-lib: %v\n", err)
			os.Exit(1)
		}
		pcDir = res.Dir
	}

	if wrappedCmd != nil {
		wrappedCmd.Stdin = os.Stdin
		wrappedCmd.Stdout = os.Stdout
		wrappedCmd.Stderr = os.Stderr
		wrappedCmd.Env = prependPkgConfigPath(os.Environ(), pcDir)
		if err := wrappedCmd.Run(); err != nil {
			if exitErr, ok := err.(*exec.ExitError); ok {
				os.Exit(exitErr.ExitCode())
			}
			fmt.Fprintf(os.Stderr, "ojas-fetch-lib: exec %s: %v\n", args[0], err)
			os.Exit(1)
		}
		return
	}

	if *printPC {
		fmt.Println(pcDir)
		return
	}
	fmt.Printf("PKG_CONFIG_PATH=%s\n", pcDir)
}

func buildLocalArchive(release bool) (string, error) {
	repoRoot, err := findRepoRoot()
	if err != nil {
		return "", err
	}
	cargoArgs := []string{"build", "-p", "ojas-gusset-engine"}
	profile := "debug"
	if release {
		cargoArgs = append(cargoArgs, "--release")
		profile = "release"
	}
	cargoCmd := exec.Command("cargo", cargoArgs...)
	cargoCmd.Dir = repoRoot
	cargoCmd.Stdout = os.Stderr
	cargoCmd.Stderr = os.Stderr
	if err := cargoCmd.Run(); err != nil {
		return "", fmt.Errorf("cargo %s: %w", strings.Join(cargoArgs, " "), err)
	}

	built := filepath.Join(repoRoot, "target", profile, "libgusset.a")
	stageDir := filepath.Join(repoRoot, "target", "gusset-stage", profile)
	staged := filepath.Join(stageDir, "libgusset.a")
	stripCmd := exec.Command("./scripts/strip_bitcode.sh", built, staged)
	stripCmd.Dir = repoRoot
	stripCmd.Stdout = os.Stderr
	stripCmd.Stderr = os.Stderr
	if err := stripCmd.Run(); err != nil {
		return "", fmt.Errorf("strip_bitcode.sh: %w", err)
	}

	target, err := artifact.ResolveTarget(runtime.GOOS, runtime.GOARCH)
	if err != nil {
		return "", err
	}
	includeDir := filepath.Join(repoRoot, "go", "include")
	if _, err := artifact.WritePkgConfigWithInclude(stageDir, includeDir, target, "0.0.3"); err != nil {
		return "", fmt.Errorf("write local gusset.pc: %w", err)
	}
	return stageDir, nil
}

func findRepoRoot() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "ojas-gusset-engine", "Cargo.toml")); err == nil {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("could not locate ojas repository root (ojas-gusset-engine/Cargo.toml) from working directory")
		}
		dir = parent
	}
}

func newWrappedCommand(args []string) (*exec.Cmd, error) {
	if len(args) == 0 {
		return nil, fmt.Errorf("no command specified")
	}
	switch args[0] {
	case "go":
		return exec.Command("go", args[1:]...), nil
	case "pkg-config":
		return exec.Command("pkg-config", args[1:]...), nil
	default:
		return nil, fmt.Errorf("unsupported command %q (allowed: go, pkg-config; use -print-pkg-config-path to wrap other commands)", args[0])
	}
}

func prependPkgConfigPath(env []string, dir string) []string {
	const prefix = "PKG_CONFIG_PATH="
	out := make([]string, 0, len(env)+1)
	found := false
	for _, kv := range env {
		if strings.HasPrefix(kv, prefix) {
			rest := strings.TrimPrefix(kv, prefix)
			if rest != "" {
				out = append(out, prefix+dir+string(os.PathListSeparator)+rest)
			} else {
				out = append(out, prefix+dir)
			}
			found = true
		} else {
			out = append(out, kv)
		}
	}
	if !found {
		out = append(out, prefix+dir)
	}
	return out
}
