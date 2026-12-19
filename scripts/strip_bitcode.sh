#!/usr/bin/env bash
# strip_bitcode.sh IN.a OUT.a
#
# Copies a Rust staticlib (libgusset.a) to OUT.a with every embedded LLVM
# bitcode section removed:
#   - macOS (Mach-O): __LLVM,__bitcode (relinked per member with `ld -r`,
#     repacked with `libtool -static`, verified with `otool -l`).
#   - Linux (ELF): .llvmbc and .llvmcmd (stripped with objcopy / llvm-objcopy /
#     rust-objcopy, verified with `readelf -S`).
#
# Go 1.26.11+ and 1.27.4+ (GO-2026-6853) refuse to link a cgo package whose -L
# directory holds any object carrying an LTO/bitcode section, and Rust's
# precompiled std/core/compiler_builtins rlibs always embed bitcode regardless
# of Cargo profile settings. Staging the stripped archive into a clean directory
# that holds nothing else guarantees Go's cgo flag check passes while preserving
# `panic = "unwind"` and all exported C-ABI symbols.
set -euo pipefail
export LC_ALL=C

in=${1:?usage: strip_bitcode.sh IN.a OUT.a}
out=${2:?usage: strip_bitcode.sh IN.a OUT.a}

case "$in" in -*) in=./$in ;; esac
case "$out" in -*) out=./$out ;; esac
[ -f "$in" ] || { echo "strip_bitcode: no such archive: $in" >&2; exit 1; }

absdir() { (cd "$(dirname "$1")" && pwd -P) || { echo "strip_bitcode: cannot enter directory of $1" >&2; return 1; }; }
mkdir -p "$(dirname "$out")"
in="$(absdir "$in")/$(basename "$in")"
out="$(absdir "$out")/$(basename "$out")"
[ -f "$in" ] || { echo "strip_bitcode: no such archive: $in" >&2; exit 1; }
[ "$in" != "$out" ] || { echo "strip_bitcode: IN and OUT are the same file: $in" >&2; exit 2; }

work=$(mktemp -d "${out}.work.XXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
rm -f "$out"

os="$(uname -s)"

if [ "$os" = "Darwin" ]; then
  arch="$(uname -m)"
  has_bitcode_macho() {
    local listing
    listing=$(otool -l "$1") || { echo "strip_bitcode: otool -l failed on $1" >&2; exit 1; }
    case $listing in *__bitcode*) return 0 ;; *) return 1 ;; esac
  }

  ar -t "$in" > "$work/members"
  mkdir "$work/in" "$work/clean"
  objects=0
  while IFS= read -r name; do
    case $name in
      __.SYMDEF*) ;;
      *.o) objects=$((objects + 1)) ;;
      *) echo "strip_bitcode: $in has non-object member: $name" >&2; exit 1 ;;
    esac
  done < "$work/members"

  sort "$work/members" | uniq -d > "$work/dups"
  if [ -s "$work/dups" ]; then
    echo "strip_bitcode: duplicate member names in $in: $(tr '\n' ' ' < "$work/dups")" >&2
    exit 1
  fi
  [ "$objects" -gt 0 ] || { echo "strip_bitcode: $in has no object members" >&2; exit 1; }

  (cd "$work/in" && ar x "$in")

  count=0
  : > "$work/filelist"
  while IFS= read -r name; do
    case $name in __.SYMDEF*) continue ;; esac
    [ -f "$work/in/$name" ] || { echo "strip_bitcode: missing extracted member $name" >&2; exit 1; }
    ld -r -arch "$arch" "$work/in/$name" -o "$work/clean/$name"
    if has_bitcode_macho "$work/clean/$name"; then
      echo "strip_bitcode: $name still has a bitcode section" >&2
      exit 1
    fi
    echo "$work/clean/$name" >> "$work/filelist"
    count=$((count + 1))
  done < "$work/members"
  [ "$count" -eq "$objects" ] || { echo "strip_bitcode: relinked $count objects, expected $objects" >&2; exit 1; }

  libtool -static -no_warning_for_no_symbols -filelist "$work/filelist" -o "$work/out.a"
  [ -s "$work/out.a" ] || { echo "strip_bitcode: libtool wrote no archive" >&2; exit 1; }
  if has_bitcode_macho "$work/out.a"; then
    echo "strip_bitcode: repacked archive still has a bitcode section" >&2
    exit 1
  fi
  mv "$work/out.a" "$out"
  echo "strip_bitcode: $out ($count Mach-O members, arch=$arch)"
else
  # Linux / ELF: remove .llvmbc and .llvmcmd sections from every archive member.
  pick_objcopy() {
    if [ -n "${OBJCOPY:-}" ] && command -v "$OBJCOPY" >/dev/null 2>&1; then
      printf '%s' "$OBJCOPY"
      return 0
    fi
    for tool in llvm-objcopy rust-objcopy objcopy; do
      if command -v "$tool" >/dev/null 2>&1; then
        printf '%s' "$tool"
        return 0
      fi
    done
    # Check rustc sysroot for llvm-tools rust-objcopy
    if command -v rustc >/dev/null 2>&1; then
      local sysroot host candidate
      sysroot="$(rustc --print sysroot)"
      host="$(rustc -vV | sed -n 's/^host: //p')"
      candidate="$sysroot/lib/rustlib/$host/bin/rust-objcopy"
      if [ -x "$candidate" ]; then
        printf '%s' "$candidate"
        return 0
      fi
    fi
    return 1
  }

  objcopy_bin="$(pick_objcopy)" || {
    echo "strip_bitcode: no objcopy found (tried \$OBJCOPY, llvm-objcopy, rust-objcopy, objcopy)" >&2
    exit 1
  }

  cp "$in" "$work/out.a"
  "$objcopy_bin" --remove-section=.llvmbc --remove-section=.llvmcmd "$work/out.a"

  if command -v readelf >/dev/null 2>&1; then
    if readelf -SW "$work/out.a" | grep -Eq '\.(llvmbc|llvmcmd)\b'; then
      echo "strip_bitcode: $work/out.a still contains .llvmbc or .llvmcmd sections" >&2
      exit 1
    fi
  fi

  mv "$work/out.a" "$out"
  echo "strip_bitcode: $out (ELF stripped via $objcopy_bin)"
fi
