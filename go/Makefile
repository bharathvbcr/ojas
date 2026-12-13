# Go module tasks for github.com/bharathvbcr/ojas/go.
#
#   make -C go test-prebuilt   Fetch checksum- & ABI-verified libgusset.a (no Rust needed) and run go test
#   make -C go engine          Contributor local build: cargo build -p ojas-gusset-engine + strip LLVM bitcode
#   make -C go test            Contributor local test: build + strip + go test
#   make -C go test-artifact   Pure-Go unit tests for the artifact fetcher (no cgo, no Rust)

SHELL := /bin/bash -o pipefail
GO    ?= go

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
  PC_DIR := $(CURDIR)/linux
else
  PC_DIR := $(CURDIR)
endif

.PHONY: engine test test-prebuilt test-artifact

engine:
	cd .. && cargo build -p ojas-gusset-engine
	../scripts/strip_bitcode.sh ../target/debug/libgusset.a ../target/gusset-stage/debug/libgusset.a

test: engine
	PKG_CONFIG_PATH="$(PC_DIR)" $(GO) test -a -tags gusset_pkgconfig -count=1 -timeout 20m ./...

test-prebuilt:
	$(GO) run ./cmd/ojas-fetch-lib -- $(GO) test -tags gusset_pkgconfig -count=1 -timeout 20m ./...

test-artifact:
	$(GO) test -count=1 -v ./internal/artifact/... ./cmd/ojas-fetch-lib/...
