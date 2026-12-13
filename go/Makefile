# Build the umbrella Rust staticlib (ojas-gusset-engine -> libgusset.a) and
# run the Go package checks and tests without PKG_CONFIG_PATH, -tags
# gusset_pkgconfig, or manual -a flags.
#
#   make -C go engine     build and stage libgusset.a (debug by default; PROFILE=release for release)
#   make -C go fmt-check  verify gofmt formatting
#   make -C go vet        build engine and run go vet ./...
#   make -C go test       build engine and run go test -count=1 ./...
#   make -C go clean      remove the staged archive
#
# Go's build cache keys a cgo package on the text of its flags and not on the
# bytes of the archive they name. Passing the staged archive's SHA-256 prefix
# in CGO_CFLAGS busts the cache automatically whenever libgusset.a changes.

SHELL      := /bin/bash -o pipefail

GO         ?= go
PROFILE    ?= debug
REPO       := ..
TARGET_DIR := $(or $(CARGO_TARGET_DIR),$(REPO)/target)
BUILT      := $(TARGET_DIR)/$(PROFILE)/libgusset.a
STAGE_DIR  := $(REPO)/target/gusset-stage
ARCHIVE    := $(STAGE_DIR)/libgusset.a
CARGO_FLAGS := $(if $(filter release,$(PROFILE)),--release,)
GO_TEST_TIMEOUT ?= 20m

# Evaluated by the shell at run time, after the archive is staged.
SHA256_CMD := if command -v shasum >/dev/null 2>&1; then shasum -a 256 $(ARCHIVE); else sha256sum $(ARCHIVE); fi
CGO        := CGO_CFLAGS="$${CGO_CFLAGS:+$$CGO_CFLAGS }-DOJAS_ENGINE_SHA=$$(($(SHA256_CMD)) | cut -c1-16)"

.PHONY: engine fmt-check vet test clean

engine:
	cargo build --locked $(CARGO_FLAGS) --manifest-path $(REPO)/Cargo.toml -p ojas-gusset-engine
	@if [ ! -f "$(ARCHIVE)" ] || [ "$(BUILT)" -nt "$(ARCHIVE)" ]; then \
		./stage_archive.sh "$(BUILT)" "$(ARCHIVE)"; \
	fi

fmt-check:
	@bad="$$(gofmt -l .)"; if [ -n "$$bad" ]; then echo "gofmt would change:" >&2; echo "$$bad" >&2; exit 1; fi

vet: engine
	$(CGO) $(GO) vet ./...

test: engine
	$(CGO) $(GO) test -count=1 -timeout $(GO_TEST_TIMEOUT) ./...

clean:
	rm -rf "$(STAGE_DIR)"
