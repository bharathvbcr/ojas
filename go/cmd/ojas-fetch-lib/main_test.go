package main

import (
	"os"
	"strings"
	"testing"
)

func TestNewWrappedCommandAllowlist(t *testing.T) {
	cmd, err := newWrappedCommand([]string{"go", "version"})
	if err != nil {
		t.Fatalf("newWrappedCommand(go) failed: %v", err)
	}
	if len(cmd.Args) != 2 || cmd.Args[0] != "go" || cmd.Args[1] != "version" {
		t.Fatalf("unexpected go cmd args: %v", cmd.Args)
	}

	pcCmd, err := newWrappedCommand([]string{"pkg-config", "--version"})
	if err != nil {
		t.Fatalf("newWrappedCommand(pkg-config) failed: %v", err)
	}
	if len(pcCmd.Args) != 2 || pcCmd.Args[0] != "pkg-config" || pcCmd.Args[1] != "--version" {
		t.Fatalf("unexpected pkg-config cmd args: %v", pcCmd.Args)
	}

	for _, bad := range [][]string{
		nil,
		{"sh", "-c", "echo pwn"},
		{"/bin/sh", "-c", "echo pwn"},
		{"bash", "-c", "echo pwn"},
		{"python3", "-c", "print(1)"},
	} {
		if _, err := newWrappedCommand(bad); err == nil {
			t.Errorf("newWrappedCommand(%v) succeeded, want error", bad)
		}
	}
}

func TestPrependPkgConfigPath(t *testing.T) {
	sep := string(os.PathListSeparator)

	env := prependPkgConfigPath([]string{"FOO=bar"}, "/cache/pc")
	found := false
	for _, kv := range env {
		if kv == "PKG_CONFIG_PATH=/cache/pc" {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected PKG_CONFIG_PATH=/cache/pc in %v", env)
	}

	env2 := prependPkgConfigPath([]string{"PKG_CONFIG_PATH=/existing"}, "/cache/pc")
	want := "PKG_CONFIG_PATH=/cache/pc" + sep + "/existing"
	if len(env2) != 1 || env2[0] != want {
		t.Fatalf("got %v, want [%s]", env2, want)
	}
	if !strings.HasPrefix(env2[0], "PKG_CONFIG_PATH=/cache/pc") {
		t.Fatalf("unexpected prefix: %s", env2[0])
	}
}
