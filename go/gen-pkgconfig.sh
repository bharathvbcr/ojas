#!/usr/bin/env bash
# Generate gusset.pc for linking ojas's umbrella staticlib (libgusset.a) with cgo.
#
# Resolves the gusset version and gusset.h include directory from the Go module
# (go/go.mod via `go list -m`, which points to in-repo ffi/gusset) or from a
# `gusset/install.sh` prefix.
#
# Usage:
#   ./gen-pkgconfig.sh [--profile debug|release] [--os darwin|linux] [--out DIR] [--gusset-prefix PREFIX]
#
# Defaults:
#   --profile        debug
#   --os             auto-detected from `uname -s` (darwin or linux)
#   --out            <repo>/go/.pkgconfig/<os>-<profile>
#   --gusset-prefix  unset (resolved via `go list -m github.com/bharathvbcr/gusset`)
set -euo pipefail

GO_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$GO_DIR/.." && pwd)"

PROFILE="debug"
TARGET_OS=""
OUT_DIR=""
GUSSET_PREFIX="${GUSSET_PREFIX:-}"
GO_BIN="${GO:-go}"

usage() {
  cat <<'EOF'
Usage: gen-pkgconfig.sh [options]

Options:
  --profile debug|release   Cargo build profile for libgusset.a (default: debug)
  --os darwin|linux         Target OS for linker flags (default: auto-detected)
  --out DIR                 Output directory for gusset.pc (default: go/.pkgconfig/<os>-<profile>)
  --gusset-prefix PREFIX    Use gusset headers/version from an install.sh prefix
  -h, --help                Show this help message
EOF
}

abs_path() {
  local p="$1"
  local base="$2"
  case "$p" in
    /*) ;;
    *) p="$base/$p" ;;
  esac
  if [ -d "$p" ]; then
    (cd "$p" && pwd)
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c 'import os, sys; print(os.path.normpath(sys.argv[1]))' "$p"
  else
    printf '%s\n' "$p"
  fi
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --profile)
      [ "$#" -ge 2 ] || { echo "ERROR: --profile requires an argument" >&2; exit 2; }
      PROFILE="$2"
      shift 2
      ;;
    --os)
      [ "$#" -ge 2 ] || { echo "ERROR: --os requires an argument" >&2; exit 2; }
      TARGET_OS="$2"
      shift 2
      ;;
    --out)
      [ "$#" -ge 2 ] || { echo "ERROR: --out requires an argument" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --gusset-prefix)
      [ "$#" -ge 2 ] || { echo "ERROR: --gusset-prefix requires an argument" >&2; exit 2; }
      GUSSET_PREFIX="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$PROFILE" in
  debug|release) ;;
  *)
    echo "ERROR: unsupported --profile '$PROFILE' (expected debug or release)" >&2
    exit 2
    ;;
esac

if [ -z "$TARGET_OS" ]; then
  case "$(uname -s)" in
    Darwin) TARGET_OS="darwin" ;;
    Linux)  TARGET_OS="linux" ;;
    *)
      echo "ERROR: unsupported host OS '$(uname -s)' (supported: Darwin, Linux)" >&2
      exit 1
      ;;
  esac
fi

case "$TARGET_OS" in
  darwin)
    LIBS="-L\${libdir} -lgusset -lpthread -lm -ldl -lobjc -framework Metal -framework Foundation -framework QuartzCore -framework CoreFoundation -framework CoreGraphics -framework Accelerate -framework AudioToolbox -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework ImageIO -framework VideoToolbox"
    ;;
  linux)
    LIBS="-L\${libdir} -lgusset -lgcc_s -lutil -lrt -lpthread -lm -ldl -lc"
    ;;
  *)
    echo "ERROR: unsupported --os '$TARGET_OS' (expected darwin or linux)" >&2
    exit 2
    ;;
esac

if [ -z "$OUT_DIR" ]; then
  OUT_DIR="$GO_DIR/.pkgconfig/$TARGET_OS-$PROFILE"
fi

# Resolve Cargo's effective target directory to an absolute path so cgo
# (invoked from go/) always locates libgusset.a even when CARGO_TARGET_DIR or
# .cargo/config.toml build.target-dir is relative.
TARGET_DIR=""
if command -v cargo >/dev/null 2>&1; then
  TARGET_DIR="$(
    cd "$REPO_ROOT" && \
    cargo metadata --no-deps --offline --format-version 1 2>/dev/null | \
    sed -nE 's/.*"target_directory":"([^"]+)".*/\1/p' | head -n1
  )" || true
fi
if [ -z "$TARGET_DIR" ]; then
  TARGET_DIR="$(abs_path "${CARGO_TARGET_DIR:-$REPO_ROOT/target}" "$REPO_ROOT")"
else
  TARGET_DIR="$(abs_path "$TARGET_DIR" "$REPO_ROOT")"
fi
LIBDIR="$TARGET_DIR/$PROFILE"

if [ -n "$GUSSET_PREFIX" ]; then
  GUSSET_PREFIX="$(abs_path "$GUSSET_PREFIX" "$PWD")"
  INCLUDEDIR="$GUSSET_PREFIX/include"
  if [ ! -f "$INCLUDEDIR/gusset.h" ]; then
    echo "ERROR: gusset.h not found under --gusset-prefix '$GUSSET_PREFIX' ($INCLUDEDIR/gusset.h)" >&2
    exit 1
  fi
  VERSION=""
  if [ -f "$GUSSET_PREFIX/lib/pkgconfig/gusset.pc" ]; then
    VERSION="$(sed -nE 's/^Version:[[:space:]]*([^[:space:]]+).*/\1/p' "$GUSSET_PREFIX/lib/pkgconfig/gusset.pc" | head -n1)"
  fi
  if [ -z "$VERSION" ]; then
    VERSION="$(cd "$GO_DIR" && "$GO_BIN" list -m -f '{{.Version}}' github.com/bharathvbcr/gusset)"
    VERSION="${VERSION#v}"
  fi
else
  query_gusset_mod() {
    (
      cd "$GO_DIR"
      "$GO_BIN" list -m -f '{{if .Replace}}{{.Replace.Version}}{{else}}{{.Version}}{{end}}|{{if .Replace}}{{.Replace.Dir}}{{else}}{{.Dir}}{{end}}' github.com/bharathvbcr/gusset
    )
  }

  mod_info="$(query_gusset_mod)"
  mod_ver="${mod_info%%|*}"
  mod_dir="${mod_info#*|}"

  if [ -z "$mod_dir" ] || [ ! -d "$mod_dir" ]; then
    (cd "$GO_DIR" && "$GO_BIN" mod download github.com/bharathvbcr/gusset)
    mod_info="$(query_gusset_mod)"
    mod_ver="${mod_info%%|*}"
    mod_dir="${mod_info#*|}"
  fi

  if [ -z "$mod_dir" ] || [ ! -d "$mod_dir" ]; then
    echo "ERROR: could not resolve github.com/bharathvbcr/gusset module directory" >&2
    exit 1
  fi

  INCLUDEDIR="$mod_dir/internal/ffi"
  if [ ! -f "$INCLUDEDIR/gusset.h" ]; then
    echo "ERROR: gusset.h not found in resolved module directory ($INCLUDEDIR/gusset.h)" >&2
    exit 1
  fi

  if [ -n "$mod_ver" ]; then
    VERSION="${mod_ver#v}"
  elif [ -f "$mod_dir/crates/gusset/Cargo.toml" ]; then
    VERSION="$(sed -nE 's/^version[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "$mod_dir/crates/gusset/Cargo.toml" | head -n1)"
  else
    VERSION="$(cd "$GO_DIR" && "$GO_BIN" list -m -f '{{.Version}}' github.com/bharathvbcr/gusset)"
    VERSION="${VERSION#v}"
  fi
fi

if [ -z "$VERSION" ]; then
  echo "ERROR: could not determine gusset version" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
OUT_FILE="$OUT_DIR/gusset.pc"
TMP_FILE="$(mktemp "$OUT_DIR/.gusset.pc.XXXXXX")"
trap 'rm -f "$TMP_FILE"' EXIT

cat >"$TMP_FILE" <<EOF
prefix=$REPO_ROOT
libdir=$LIBDIR
includedir=$INCLUDEDIR

Name: gusset
Description: ojas umbrella staticlib (libgusset.a), $TARGET_OS, $PROFILE profile
Version: $VERSION
Libs: $LIBS
Cflags: -I\${includedir}
EOF

mv "$TMP_FILE" "$OUT_FILE"
trap - EXIT
echo "$OUT_FILE"
