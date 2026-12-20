#!/usr/bin/env bash
# Fail-closed release-readiness gate for the ojas workspace.
#
# Verifies before tagging or creating a GitHub Release:
#   1. Clean git working tree (git status --porcelain, checking git's exit code).
#   2. [workspace.package] version in Cargo.toml is a valid X.Y.Z semver.
#   3. Every workspace member Cargo.toml inherits `version.workspace = true`.
#   4. Tag parity (when --tag vX.Y.Z is given or GITHUB_REF_TYPE=tag).
#   5. Cargo.lock (when present) records every workspace member at that version.
#   6. SECURITY.md exists and is non-empty.
#   7. CHANGELOG.md has a matching `## [X.Y.Z]` section with non-empty body,
#      a `[X.Y.Z]:` footer link, and no draft/merge-block markers such as
#      `DO-NOT-MERGE-BEFORE-AB:`.
#   8. MIGRATION.md (when present) breaking-change PR entries all appear in
#      CHANGELOG.md.
#
# Also supports `--extract-changelog <version>` to print the trimmed body of
# `## [<version>]` from CHANGELOG.md for GitHub Release notes.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG=""
EXTRACT_VERSION=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root)
      [[ $# -ge 2 ]] || { echo "error: --root requires a path" >&2; exit 2; }
      ROOT="$2"
      shift 2
      ;;
    --tag)
      [[ $# -ge 2 ]] || { echo "error: --tag requires a value" >&2; exit 2; }
      TAG="$2"
      shift 2
      ;;
    --extract-changelog)
      [[ $# -ge 2 ]] || { echo "error: --extract-changelog requires a version" >&2; exit 2; }
      EXTRACT_VERSION="$2"
      shift 2
      ;;
    -h|--help)
      cat <<'EOF'
Usage: scripts/check_release_ready.sh [--root <dir>] [--tag <vX.Y.Z>]
       scripts/check_release_ready.sh [--root <dir>] --extract-changelog <X.Y.Z>
EOF
      exit 0
      ;;
    *)
      echo "error: unknown argument '$1'" >&2
      exit 2
      ;;
  esac
done

cd "$ROOT"

if [[ -n "$EXTRACT_VERSION" ]]; then
  python3 - "$EXTRACT_VERSION" <<'PY'
import pathlib, re, sys

version = sys.argv[1]
path = pathlib.Path("CHANGELOG.md")
if not path.is_file():
    sys.exit("error: CHANGELOG.md not found")
text = path.read_text(encoding="utf-8")
pat = rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)"
m = re.search(pat, text, re.S | re.M)
if not m:
    sys.exit(f"error: CHANGELOG.md section for {version} not found")
body = m.group(1).strip()
if not body:
    sys.exit(f"error: CHANGELOG.md section for {version} is empty")
print(body)
PY
  exit 0
fi

# 1. Clean git working tree (fail closed if git itself fails).
git_rc=0
dirty="$(git status --porcelain)" || git_rc=$?
if [[ "$git_rc" -ne 0 ]]; then
  echo "error: 'git status --porcelain' failed (rc $git_rc) in $ROOT; cannot verify clean tree" >&2
  exit 1
fi
if [[ -n "$dirty" ]]; then
  echo "error: working tree is dirty; commit or stash before release" >&2
  echo "$dirty" >&2
  exit 1
fi

# Resolve tag from GitHub Actions environment if not explicitly passed.
if [[ -z "$TAG" && "${GITHUB_REF_TYPE:-}" == "tag" && -n "${GITHUB_REF_NAME:-}" ]]; then
  TAG="$GITHUB_REF_NAME"
fi

# 2-7. Manifest, member inheritance, tag parity, Cargo.lock, SECURITY.md, CHANGELOG.md.
python3 - "$TAG" <<'PY'
import pathlib, re, sys

try:
    import tomllib
except ImportError:
    sys.exit("error: Python 3.11+ with tomllib is required")

tag = sys.argv[1]
root = pathlib.Path(".")

cargo_path = root / "Cargo.toml"
if not cargo_path.is_file():
    sys.exit("error: Cargo.toml not found")
workspace_toml = tomllib.loads(cargo_path.read_text(encoding="utf-8"))

ws = workspace_toml.get("workspace", {})
ws_pkg = ws.get("package", {})
version = ws_pkg.get("version")
if not isinstance(version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
    sys.exit(f"error: [workspace.package] version is missing or invalid: {version!r}")

if tag:
    expected_tag = f"v{version}"
    if tag != expected_tag:
        sys.exit(f"error: tag '{tag}' does not match Cargo.toml workspace version '{version}' (expected '{expected_tag}')")

members = ws.get("members", [])
if not isinstance(members, list) or not members:
    sys.exit("error: [workspace] members is missing or empty")

member_names = []
for rel in members:
    # Independently versioned monorepo sub-projects (e.g. extensions/tessl,
    # ffi/gusset) keep their own semver cadence rather than lockstepping with
    # the ojas workspace version.
    if rel.startswith(("extensions/", "ffi/")):
        continue
    m_path = root / rel / "Cargo.toml"
    if not m_path.is_file():
        sys.exit(f"error: workspace member manifest missing: {m_path}")
    m_toml = tomllib.loads(m_path.read_text(encoding="utf-8"))
    pkg = m_toml.get("package", {})
    name = pkg.get("name")
    if not isinstance(name, str) or not name:
        sys.exit(f"error: {m_path} missing [package] name")
    pkg_ver = pkg.get("version")
    if not (isinstance(pkg_ver, dict) and pkg_ver.get("workspace") is True):
        sys.exit(
            f"error: {m_path} must inherit workspace version (`version.workspace = true`), found {pkg_ver!r}"
        )
    member_names.append(name)

lock_path = root / "Cargo.lock"
if lock_path.is_file():
    lock_text = lock_path.read_text(encoding="utf-8")
    for name in member_names:
        m = re.search(rf'^name = "{re.escape(name)}"\nversion = "([^"]+)"', lock_text, re.M)
        if m and m.group(1) != version:
            sys.exit(
                f"error: Cargo.lock has {name} {m.group(1)} but Cargo.toml workspace version is {version}"
            )

security_path = root / "SECURITY.md"
if not security_path.is_file() or not security_path.read_text(encoding="utf-8").strip():
    sys.exit("error: SECURITY.md is missing or empty")

changelog_path = root / "CHANGELOG.md"
if not changelog_path.is_file():
    sys.exit("error: CHANGELOG.md is missing")
changelog_text = changelog_path.read_text(encoding="utf-8")

draft_markers = [
    r"DO-NOT-MERGE-BEFORE-AB:",
    r"\bDO-NOT-MERGE\b",
    r"\bTODO\(release\)",
]
for marker in draft_markers:
    m = re.search(marker, changelog_text)
    if m:
        line_no = changelog_text[:m.start()].count("\n") + 1
        sys.exit(
            f"error: CHANGELOG.md contains draft/merge-block marker '{m.group(0)}' at line {line_no}"
        )

first_release = re.search(r"^## \[([0-9]+\.[0-9]+\.[0-9]+)\]", changelog_text, re.M)
if not first_release:
    sys.exit(f"error: CHANGELOG.md has no release section for {version}")
if first_release.group(1) != version:
    sys.exit(
        f"error: newest CHANGELOG.md release is '{first_release.group(1)}' but Cargo.toml is '{version}'"
    )

sec_pat = rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)"
sec_match = re.search(sec_pat, changelog_text, re.S | re.M)
if not sec_match or not sec_match.group(1).strip():
    sys.exit(f"error: CHANGELOG.md section for {version} is missing or empty")

if not re.search(rf"^\[{re.escape(version)}\]:\s+\S+", changelog_text, re.M):
    sys.exit(f"error: CHANGELOG.md missing footer link '[{version}]: ...'")

# 8. MIGRATION.md -> CHANGELOG.md PR-parity gate.
migration_path = root / "MIGRATION.md"
if migration_path.is_file():
    migration_text = migration_path.read_text(encoding="utf-8")
    migration_prs = []
    seen_prs = set()
    for heading in re.findall(r"^##\s+(.+)$", migration_text, re.M):
        for pr in re.findall(r"\bPR\s+`?#(\d+)`?", heading):
            if pr not in seen_prs:
                seen_prs.add(pr)
                migration_prs.append(pr)
    missing_prs = [
        f"#{pr}"
        for pr in migration_prs
        if not re.search(rf"(?<!\d)#{re.escape(pr)}(?!\d)", changelog_text)
    ]
    if missing_prs:
        sys.exit(
            "error: CHANGELOG.md is missing breaking-change PR entries documented in MIGRATION.md: "
            + ", ".join(missing_prs)
        )

print(f"release-ready: ojas {version} ({len(member_names)} workspace crates)")
PY
