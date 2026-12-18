# Build and test targets for the ojas Go binding.
#
#   make -C go pkgconfig          generate go/.pkgconfig/<os>-debug/gusset.pc
#   make -C go pkgconfig-release  generate go/.pkgconfig/<os>-release/gusset.pc
#   make -C go test               build libgusset.a (debug), generate gusset.pc, run go test
#   make -C go test-release       build libgusset.a (release), generate gusset.pc, run go test
#   make -C go check-parity       verify Go and Cargo gusset version parity
#   make -C go clean              remove generated pkg-config files

SHELL      := /bin/bash -o pipefail
GO         ?= go
PROFILE    ?= debug
UNAME_S    := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  TARGET_OS ?= darwin
else
  TARGET_OS ?= linux
endif
PC_ROOT    := $(CURDIR)/.pkgconfig
PC_DIR     ?= $(PC_ROOT)/$(TARGET_OS)-$(PROFILE)
REPO_ROOT  := $(abspath $(CURDIR)/..)

ifeq ($(PROFILE),release)
CARGO_PROFILE_FLAG := --release
else
CARGO_PROFILE_FLAG :=
endif

.PHONY: engine pkgconfig pkgconfig-release test test-release check-parity clean

engine:
	cargo build --manifest-path $(REPO_ROOT)/Cargo.toml -p ojas-gusset-engine $(CARGO_PROFILE_FLAG)

pkgconfig:
	./gen-pkgconfig.sh --os $(TARGET_OS) --profile $(PROFILE) --out "$(PC_DIR)"

pkgconfig-release:
	$(MAKE) PROFILE=release pkgconfig

test: engine pkgconfig
	PKG_CONFIG_PATH="$(PC_DIR)" $(GO) test -a -tags gusset_pkgconfig -v -count=1 ./...

test-release:
	$(MAKE) PROFILE=release test

check-parity:
	$(REPO_ROOT)/scripts/check_gusset_parity.sh

clean:
	rm -rf "$(PC_ROOT)"
