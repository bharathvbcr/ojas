#!/usr/bin/env bash
# Merge canonical deny-baseline.toml with an optional repo-specific overlay TOML.
#
# Usage:
#   ci/merge_deny.sh --baseline ci/deny-baseline.toml \
#                    [--overlay deny-overlay.toml] \
#                    [--all-features true|false] \
#                    --output /tmp/deny.toml
#
# Security invariant:
#   Overlays are restricted to additive, scoped exception array-of-tables:
#     [[licenses.exceptions]]
#     [[licenses.clarify]]
#     [[bans.skip]]
#     [[bans.skip-tree]]
#   Any top-level key, [table] header, or non-allowlisted [[...]] header is
#   rejected so an overlay cannot weaken mandatory baseline policy settings
#   (such as sources.unknown-git, advisories.yanked, bans.wildcards, or
#   licenses.allow).

set -euo pipefail

baseline=""
overlay=""
output=""
all_features=""

usage() {
  cat >&2 <<'EOF'
Usage: merge_deny.sh --baseline <path> [--overlay <path>] [--all-features true|false] --output <path>
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --baseline)
      [[ $# -ge 2 ]] || { echo "error: --baseline requires a value" >&2; usage; exit 2; }
      baseline="$2"
      shift 2
      ;;
    --overlay)
      [[ $# -ge 2 ]] || { echo "error: --overlay requires a value" >&2; usage; exit 2; }
      overlay="$2"
      shift 2
      ;;
    --all-features)
      [[ $# -ge 2 ]] || { echo "error: --all-features requires a value" >&2; usage; exit 2; }
      all_features="$2"
      shift 2
      ;;
    --output)
      [[ $# -ge 2 ]] || { echo "error: --output requires a value" >&2; usage; exit 2; }
      output="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage
      exit 2
      ;;
  esac
done

if [[ -z "$baseline" || -z "$output" ]]; then
  echo "error: --baseline and --output are required" >&2
  usage
  exit 2
fi

if [[ ! -f "$baseline" ]]; then
  echo "error: baseline file not found: $baseline" >&2
  exit 2
fi

if [[ -n "$all_features" && "$all_features" != "true" && "$all_features" != "false" ]]; then
  echo "error: --all-features must be 'true' or 'false' (got '$all_features')" >&2
  exit 2
fi

if [[ -n "$overlay" && ! -f "$overlay" ]]; then
  echo "error: overlay file not found: $overlay" >&2
  exit 2
fi

# Validate overlay contains ONLY allowlisted additive [[...]] sections.
if [[ -n "$overlay" ]]; then
  awk '
    {
      line = $0
      sub(/\r$/, "", line)
      trimmed = line
      sub(/^[[:space:]]+/, "", trimmed)
      sub(/[[:space:]]+$/, "", trimmed)
      if (trimmed == "" || substr(trimmed, 1, 1) == "#") {
        next
      }
      if (substr(trimmed, 1, 1) == "[") {
        if (trimmed ~ /^\[\[(licenses\.exceptions|licenses\.clarify|bans\.skip|bans\.skip-tree)\]\]([[:space:]]*#.*)?$/) {
          in_allowed = 1
          next
        }
        printf("error: %s:%d: disallowed table header %s (only [[licenses.exceptions]], [[licenses.clarify]], [[bans.skip]], [[bans.skip-tree]] are permitted in overlays)\n", FILENAME, NR, trimmed) > "/dev/stderr"
        exit 1
      }
      if (!in_allowed) {
        printf("error: %s:%d: key outside allowlisted additive [[...]] section: %s\n", FILENAME, NR, trimmed) > "/dev/stderr"
        exit 1
      }
    }
  ' "$overlay"
fi

mkdir -p "$(dirname "$output")"
tmp_output="${output}.tmp.$$"
trap 'rm -f "$tmp_output"' EXIT

if [[ -n "$all_features" ]]; then
  awk -v af="$all_features" '
    BEGIN { in_graph = 0; updated = 0 }
    {
      line = $0
      sub(/\r$/, "", line)
      trimmed = line
      sub(/^[[:space:]]+/, "", trimmed)
      if (substr(trimmed, 1, 1) == "[") {
        in_graph = (trimmed ~ /^\[graph\]([[:space:]]*#.*)?$/)
      } else if (in_graph && trimmed ~ /^all-features[[:space:]]*=/) {
        print "all-features = " af
        updated = 1
        next
      }
      print line
    }
    END {
      if (!updated) {
        print "error: baseline is missing [graph] all-features setting" > "/dev/stderr"
        exit 1
      }
    }
  ' "$baseline" > "$tmp_output"
else
  awk '{ sub(/\r$/, ""); print }' "$baseline" > "$tmp_output"
fi

if [[ -n "$overlay" ]]; then
  {
    echo ""
    echo "# --- Repository overlay ($overlay) ---"
    awk '{ sub(/\r$/, ""); print }' "$overlay"
  } >> "$tmp_output"
fi

mv "$tmp_output" "$output"
trap - EXIT
