#!/usr/bin/env bash
# Optional browser-backed WCAG 2.2 SC 1.4.11 non-text contrast audit.
# Degrades cleanly (exit 0) when Python Playwright or Chromium is unavailable;
# the static Go guardrail in scripts/sitegen/main_test.go always runs.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ ! -f "$ROOT/site/index.html" ]; then
  echo "==> site contrast (browser): skipped (site/index.html absent); static Go guardrail covers this"
  exit 0
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "==> site contrast (browser): skipped (python3 not found); static Go guardrail covers this"
  exit 0
fi

if ! python3 -c "import playwright" >/dev/null 2>&1; then
  echo "==> site contrast (browser): skipped (python playwright not installed); static Go guardrail covers this"
  exit 0
fi

chrome_found=0
for cand in "${OJAS_CHROME_BIN:-}" "$(command -v google-chrome 2>/dev/null || true)" "$(command -v chromium 2>/dev/null || true)" "$(command -v chromium-browser 2>/dev/null || true)"; do
  if [ -n "$cand" ] && [ -x "$cand" ]; then
    chrome_found=1
    break
  fi
done
if [ "$chrome_found" -eq 0 ] && [ ! -d "${HOME:-/nonexistent}/.cache/ms-playwright" ]; then
  echo "==> site contrast (browser): skipped (Chromium not found); static Go guardrail covers this"
  exit 0
fi

python3 "$ROOT/scripts/check_site_contrast.py"
