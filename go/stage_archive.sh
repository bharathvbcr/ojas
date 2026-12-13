#!/usr/bin/env bash
# stage_archive.sh IN.a OUT.a
#
# Copies the umbrella Rust staticlib (libgusset.a) to a clean staging directory
# with embedded LLVM bitcode / LTO sections removed.
#
# Go 1.26.11 and Go 1.27.4+ (GO-2026-6853) walk every local -L directory named
# by #cgo LDFLAGS and refuse any archive or object carrying LTO IR sections
# (ELF .llvmbc / .llvmcmd on Linux, Mach-O __LLVM,__bitcode on macOS). Rust
# staticlibs always include precompiled std members that carry bitcode, and
# cargo's target/<profile> directory also contains build/ artifacts. Staging
# the stripped archive into its own directory gives cgo a clean -L path.
set -euo pipefail
export LC_ALL=C

in=${1:?usage: stage_archive.sh IN.a OUT.a}
out=${2:?usage: stage_archive.sh IN.a OUT.a}
case "$in" in -*) in=./$in ;; esac
case "$out" in -*) out=./$out ;; esac
[ -f "$in" ] || { echo "stage_archive: no such archive: $in" >&2; exit 1; }

absdir() { (cd "$(dirname "$1")" && pwd -P); }
mkdir -p "$(dirname "$out")"
in="$(absdir "$in")/$(basename "$in")"
out="$(absdir "$out")/$(basename "$out")"
[ "$in" != "$out" ] || { echo "stage_archive: IN and OUT are the same file: $in" >&2; exit 2; }

work=$(mktemp -d "${out}.work.XXXXXX")
trap 'rm -rf "$work"' EXIT
rm -f "$out"

case "$(uname -s)" in
  Linux)
    if command -v objcopy >/dev/null 2>&1; then
      objcopy --remove-section=.llvmbc --remove-section=.llvmcmd "$in" "$work/out.a"
    elif command -v llvm-objcopy >/dev/null 2>&1; then
      llvm-objcopy --remove-section=.llvmbc --remove-section=.llvmcmd "$in" "$work/out.a"
    else
      echo "stage_archive: objcopy (or llvm-objcopy) is required on Linux to strip LTO bitcode" >&2
      exit 1
    fi
    mv "$work/out.a" "$out"
    ;;
  Darwin)
    has_bitcode() {
      local listing
      listing=$(otool -l "$1") || { echo "stage_archive: otool -l failed on $1" >&2; exit 1; }
      case $listing in *__bitcode*) return 0 ;; *) return 1 ;; esac
    }
    arch="$(uname -m)"
    ar -t "$in" > "$work/members"
    mkdir "$work/in" "$work/clean"
    objects=0
    while IFS= read -r name; do
      case $name in
        __.SYMDEF*) ;;
        *.o) objects=$((objects + 1)) ;;
        *) echo "stage_archive: $in has non-object member: $name" >&2; exit 1 ;;
      esac
    done < "$work/members"
    [ "$objects" -gt 0 ] || { echo "stage_archive: $in has no object members" >&2; exit 1; }
    (cd "$work/in" && ar x "$in")
    : > "$work/filelist"
    count=0
    while IFS= read -r name; do
      case $name in __.SYMDEF*) continue ;; esac
      ld -r -arch "$arch" "$work/in/$name" -o "$work/clean/$name"
      if has_bitcode "$work/clean/$name"; then
        echo "stage_archive: $name still has a bitcode section" >&2
        exit 1
      fi
      echo "$work/clean/$name" >> "$work/filelist"
      count=$((count + 1))
    done < "$work/members"
    [ "$count" -eq "$objects" ] || { echo "stage_archive: relinked $count of $objects objects" >&2; exit 1; }
    libtool -static -no_warning_for_no_symbols -filelist "$work/filelist" -o "$work/out.a"
    if has_bitcode "$work/out.a"; then
      echo "stage_archive: repacked archive still has a bitcode section" >&2
      exit 1
    fi
    mv "$work/out.a" "$out"
    ;;
  *)
    echo "stage_archive: unsupported OS $(uname -s)" >&2
    exit 1
    ;;
esac
