.PHONY: install-build install uninstall

PREFIX ?= $(shell if [ -w /usr/local ]; then echo /usr/local; else echo $(HOME)/.local; fi)
LIBDIR ?= $(PREFIX)/lib
PKGCONFIGDIR ?= $(LIBDIR)/pkgconfig
# Staging root for packagers. Every file lands under $(DESTDIR)<dir>; the
# generated gusset.pc names the final <dir>, never DESTDIR.
DESTDIR ?=

# Cargo build profile: debug or release.
PROFILE ?= release
ifneq ($(filter-out debug release,$(PROFILE)),)
$(error PROFILE must be 'debug' or 'release', got '$(PROFILE)')
endif

# Cargo's output directory, as cargo itself resolves it from the environment.
TARGET_DIR ?= $(if $(CARGO_TARGET_DIR),$(CARGO_TARGET_DIR),target)
CARGO_FLAGS ?=
CARGO_PROFILE_FLAG := $(if $(filter release,$(PROFILE)),--release,)

# The archive `install` strips and installs to $(DESTDIR)$(LIBDIR)/libgusset.a.
# Pass ARCHIVE=/path/to/libgusset.a to skip the cargo build and install an
# existing archive instead.
INSTALL_BUILD := $(if $(filter undefined,$(origin ARCHIVE)),install-build)
ARCHIVE ?= $(TARGET_DIR)/$(PROFILE)/libgusset.a

# Optional path to a prebuilt gussetseal binary. When empty, `install` runs
# `tools/gussetseal -strip-lto` from GUSSET_DIR (the sibling gusset checkout
# required to build ojas-gusset-engine) if present, or falls back to
# `go run github.com/bharathvbcr/gusset/tools/gussetseal@$(GUSSETSEAL_REF)`
# (v0.0.3 predates -strip-lto).
GUSSETSEAL ?=
GUSSET_DIR ?= ../../devtools/gusset
GUSSETSEAL_REF ?= 4bf426aeaa18a3f70908b87f7385835be553bd9a

UNAME_S ?= $(shell uname -s)

DARWIN_LIBS := -lpthread -lm -ldl -lobjc -framework Metal -framework Foundation -framework QuartzCore -framework CoreFoundation -framework CoreGraphics -framework Accelerate -framework AudioToolbox -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework ImageIO -framework VideoToolbox
LINUX_LIBS := -lgcc_s -lutil -lrt -lpthread -lm -ldl -lc

# Shell-quote a make value: 'it'\''s'.
shq = '$(subst ','\'',$(1))'

install-build:
	cargo build $(CARGO_FLAGS) -p ojas-gusset-engine $(CARGO_PROFILE_FLAG)

# gusset.pc is filled by awk reading values from the environment, so paths
# holding `|`, `&` or `\` are copied byte for byte. pkg-config splits Libs and
# Cflags on whitespace, so any install directory with whitespace is refused.
# LLVM bitcode sections are stripped via `gussetseal -strip-lto` before copying
# so both out-of-tree and local prefixes satisfy GO-2026-6853 (Go 1.26.11 / 1.27.4+).
install: $(INSTALL_BUILD)
	@set -e; \
	version=$$(awk '$$1 == "require" && $$2 == "github.com/bharathvbcr/gusset" { v = $$3; sub(/^v/, "", v); print v; exit } $$1 == "github.com/bharathvbcr/gusset" { v = $$2; sub(/^v/, "", v); print v; exit }' go/go.mod); \
	case "$$version" in [0-9]*.[0-9]*.[0-9]*) ;; \
		*) echo "install: cannot read gusset version from go/go.mod (got '$$version')" >&2; exit 1;; esac; \
	for d in $(call shq,$(PREFIX)) $(call shq,$(LIBDIR)) $(call shq,$(PKGCONFIGDIR)); do \
		case "$$d" in *[[:space:]]*) echo "install: '$$d' contains whitespace; pkg-config cannot use it" >&2; exit 1;; esac; \
	done; \
	case $(call shq,$(UNAME_S)) in \
		Darwin) pc_libs=$(call shq,$(DARWIN_LIBS)); pc_os="macOS" ;; \
		Linux) pc_libs=$(call shq,$(LINUX_LIBS)); pc_os="Linux" ;; \
		*) echo "install: unsupported OS '$(UNAME_S)' (supported: Darwin, Linux)" >&2; exit 1 ;; \
	esac; \
	src_archive=$(call shq,$(ARCHIVE)); \
	case "$$src_archive" in /*) ;; *) src_archive="$$PWD/$$src_archive" ;; esac; \
	[ -f "$$src_archive" ] || { echo "install: archive '$$src_archive' does not exist" >&2; exit 1; }; \
	pc_libdir=$(call shq,$(LIBDIR)); \
	case "$$pc_libdir" in /*) ;; *) pc_libdir="$$PWD/$$pc_libdir" ;; esac; \
	tmpdir=$$(mktemp -d "$${TMPDIR:-/tmp}/ojas-install.XXXXXX"); \
	trap 'rm -rf "$$tmpdir"' EXIT; \
	stripped="$$tmpdir/libgusset.a"; \
	if [ -n $(call shq,$(GUSSETSEAL)) ]; then \
		$(call shq,$(GUSSETSEAL)) -strip-lto -o "$$stripped" "$$src_archive"; \
	elif [ -d $(call shq,$(GUSSET_DIR))/tools/gussetseal ]; then \
		(cd $(call shq,$(GUSSET_DIR)) && go run ./tools/gussetseal -strip-lto -o "$$stripped" "$$src_archive"); \
	else \
		go run github.com/bharathvbcr/gusset/tools/gussetseal@$(GUSSETSEAL_REF) -strip-lto -o "$$stripped" "$$src_archive"; \
	fi; \
	install -d $(call shq,$(DESTDIR)$(LIBDIR)) $(call shq,$(DESTDIR)$(PKGCONFIGDIR)); \
	install -m 644 "$$stripped" $(call shq,$(DESTDIR)$(LIBDIR))/libgusset.a; \
	OJAS_PC_LIBDIR="$$pc_libdir" OJAS_PC_OS="$$pc_os" OJAS_PC_PROFILE=$(call shq,$(PROFILE)) \
	OJAS_PC_VERSION="$$version" OJAS_PC_LIBS="$$pc_libs" \
	awk 'function repl(s, from, to,   out, i) { out = ""; while ((i = index(s, from)) > 0) { out = out substr(s, 1, i - 1) to; s = substr(s, i + length(from)) } return out s } \
		{ $$0 = repl($$0, "@LIBDIR@", ENVIRON["OJAS_PC_LIBDIR"]); \
		  $$0 = repl($$0, "@OS@", ENVIRON["OJAS_PC_OS"]); \
		  $$0 = repl($$0, "@PROFILE@", ENVIRON["OJAS_PC_PROFILE"]); \
		  $$0 = repl($$0, "@VERSION@", ENVIRON["OJAS_PC_VERSION"]); \
		  $$0 = repl($$0, "@LIBS@", ENVIRON["OJAS_PC_LIBS"]); print }' gusset.pc.in \
		> $(call shq,$(DESTDIR)$(PKGCONFIGDIR))/gusset.pc; \
	chmod 644 $(call shq,$(DESTDIR)$(PKGCONFIGDIR))/gusset.pc; \
	echo "ojas libgusset.a ($(PROFILE), gusset $$version) installed to" $(call shq,$(DESTDIR)$(PREFIX))

uninstall:
	@rm -f $(call shq,$(DESTDIR)$(LIBDIR))/libgusset.a
	@rm -f $(call shq,$(DESTDIR)$(PKGCONFIGDIR))/gusset.pc
	@echo "ojas libgusset.a uninstalled from" $(call shq,$(DESTDIR)$(PREFIX))
