#!/usr/bin/env bash
# Post-deploy smoke test for the live ojas documentation site on Firebase Hosting.
# Verifies HTTP 200 (no redirects) on core routes and assets, asserts canonical
# URLs pointing to https://ojas.vbcr.dev/, verifies /assets/ojas.js is JavaScript
# rather than an HTML SPA fallback, and confirms missing assets return HTTP 404.
#
# Usage:
#   ./scripts/check_live_docs.sh [base_url]
#
# Environment overrides:
#   EXPECTED_CANONICAL_ORIGIN  Canonical origin to assert (default: https://ojas.vbcr.dev)
#   CHECK_RETRIES              Attempts per endpoint before failing (default: 5)
#   CHECK_RETRY_DELAY          Seconds between retries (default: 5)
#   CHECK_TIMEOUT              curl max-time in seconds (default: 15)
set -euo pipefail

BASE_URL="${1:-https://ojas.vbcr.dev}"
BASE_URL="${BASE_URL%/}"
EXPECTED_ORIGIN="${EXPECTED_CANONICAL_ORIGIN:-https://ojas.vbcr.dev}"
EXPECTED_ORIGIN="${EXPECTED_ORIGIN%/}"
RETRIES="${CHECK_RETRIES:-5}"
RETRY_DELAY="${CHECK_RETRY_DELAY:-5}"
TIMEOUT="${CHECK_TIMEOUT:-15}"

if [[ "$RETRIES" -lt 1 ]]; then
  echo "check_live_docs: CHECK_RETRIES must be >= 1 (got '$RETRIES')" >&2
  exit 2
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

fetch_with_status() {
  local url="$1"
  local out_file="$2"
  local http_code
  http_code="$(curl -sS --max-time "$TIMEOUT" -o "$out_file" -w '%{http_code}' "$url" 2>/dev/null || echo "000")"
  printf '%s' "$http_code"
}

check_html_endpoint() {
  local path="$1"
  local expected_canonical="$2"
  local url="${BASE_URL}${path}"
  local body_file="${TMP_DIR}/body.html"
  local attempt code

  for ((attempt = 1; attempt <= RETRIES; attempt++)); do
    code="$(fetch_with_status "$url" "$body_file")"
    if [[ "$code" == "200" ]]; then
      if grep -Fq "<link rel=\"canonical\" href=\"${expected_canonical}\">" "$body_file"; then
        echo "check_live_docs: ok ${path} (HTTP 200, canonical=${expected_canonical})"
        return 0
      fi
      if [[ "$attempt" -eq "$RETRIES" ]]; then
        actual_canonical="$(grep -Eo '<link rel="canonical" href="[^"]*">' "$body_file" | head -n 1 || true)"
        echo "check_live_docs: FAIL ${url}: HTTP 200 but missing expected canonical '${expected_canonical}' (found: ${actual_canonical:-none})" >&2
        return 1
      fi
    elif [[ "$attempt" -eq "$RETRIES" ]]; then
      echo "check_live_docs: FAIL ${url}: expected HTTP 200, got HTTP ${code}" >&2
      return 1
    fi
    if [[ "$RETRY_DELAY" -gt 0 ]]; then
      sleep "$RETRY_DELAY"
    fi
  done
}

check_js_asset() {
  local path="$1"
  local url="${BASE_URL}${path}"
  local body_file="${TMP_DIR}/asset.js"
  local attempt code

  for ((attempt = 1; attempt <= RETRIES; attempt++)); do
    code="$(fetch_with_status "$url" "$body_file")"
    if [[ "$code" == "200" ]]; then
      if [[ ! -s "$body_file" ]]; then
        if [[ "$attempt" -eq "$RETRIES" ]]; then
          echo "check_live_docs: FAIL ${url}: HTTP 200 but response body is empty" >&2
          return 1
        fi
      elif grep -Eiq '^[[:space:]]*<!doctype[[:space:]]+html|^[[:space:]]*<html' "$body_file"; then
        if [[ "$attempt" -eq "$RETRIES" ]]; then
          echo "check_live_docs: FAIL ${url}: HTTP 200 returned HTML instead of JavaScript (possible SPA fallback rewrite)" >&2
          return 1
        fi
      else
        echo "check_live_docs: ok ${path} (HTTP 200, non-HTML JS asset)"
        return 0
      fi
    elif [[ "$attempt" -eq "$RETRIES" ]]; then
      echo "check_live_docs: FAIL ${url}: expected HTTP 200, got HTTP ${code}" >&2
      return 1
    fi
    if [[ "$RETRY_DELAY" -gt 0 ]]; then
      sleep "$RETRY_DELAY"
    fi
  done
}

check_missing_asset_404() {
  local path="/assets/__ojas_missing_asset_check__.js"
  local url="${BASE_URL}${path}"
  local body_file="${TMP_DIR}/missing.out"
  local attempt code

  for ((attempt = 1; attempt <= RETRIES; attempt++)); do
    code="$(fetch_with_status "$url" "$body_file")"
    if [[ "$code" == "404" ]]; then
      echo "check_live_docs: ok ${path} (HTTP 404, no SPA fallback rewrite)"
      return 0
    elif [[ "$attempt" -eq "$RETRIES" ]]; then
      echo "check_live_docs: FAIL ${url}: expected HTTP 404 for missing asset, got HTTP ${code} (check for catch-all SPA rewrite)" >&2
      return 1
    fi
    if [[ "$RETRY_DELAY" -gt 0 ]]; then
      sleep "$RETRY_DELAY"
    fi
  done
}

check_html_endpoint "/" "${EXPECTED_ORIGIN}/"
check_html_endpoint "/reference/index.html" "${EXPECTED_ORIGIN}/reference/"
check_html_endpoint "/reference/handbook-getting-started.html" "${EXPECTED_ORIGIN}/reference/handbook-getting-started.html"
check_js_asset "/assets/ojas.js"
check_missing_asset_404

echo "check_live_docs: all checks passed for ${BASE_URL}"
