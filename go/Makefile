# Build and test targets for the ojas Go binding.
#
#   make -C go pkgconfig          generate go/.pkgconfig/gusset.pc (debug, host OS)
#   make -C go pkgconfig-release  generate go/.pkgconfig/gusset.pc (release, host OS)
#   make -C go test               build libgusset.a (debug), generate gusset.pc, run go test
#   make -C go test-release       build libgusset.a (release), generate gusset.pc, run go test
#   make -C go check-parity       verify Go and Cargo gusset version parity
#   make -C go clean              remove generated pkg-config files

SHELL      := /bin/bash -o pipefail
GO         ?= go
PROFILE    ?= debug
PC_DIR     ?= $(CURDIR)/.pkgconfig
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
	./gen-pkgconfig.sh --profile $(PROFILE) --out "$(PC_DIR)"

pkgconfig-release:
	./gen-pkgconfig.sh --profile release --out "$(PC_DIR)"

test: engine pkgconfig
	PKG_CONFIG_PATH="$(PC_DIR)" $(GO) test -a -tags gusset_pkgconfig -v -count=1 ./...

test-release:
	$(MAKE) PROFILE=release test

check-parity:
	$(REPO_ROOT)/scripts/check_gusset_parity.sh

clean:
	rm -rf "$(PC_DIR)"
