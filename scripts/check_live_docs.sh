#!/usr/bin/env bash
# Verify that a live (or locally served) ojas documentation host serves the
# expected generated site/ pages and assets rather than the personal portfolio
# SPA (bharath.vbcr.dev).
#
# Usage:
#   ./scripts/check_live_docs.sh [options]
#
# Options:
#   --base-url <url>          Base URL to check (default: https://ojas.vbcr.dev)
#   --expected-domain <host>  Expected canonical/sitemap host (default: ojas.vbcr.dev)
#   --attempts <n>            Number of attempts before failing (default: 1)
#   --retry-delay <seconds>   Seconds to sleep between retries (default: 5)
#   --timeout <seconds>       Per-request curl timeout in seconds (default: 15)
#   -h, --help                Show this help text
set -euo pipefail

BASE_URL="https://ojas.vbcr.dev"
EXPECTED_DOMAIN="ojas.vbcr.dev"
ATTEMPTS=1
RETRY_DELAY=5
TIMEOUT=15

usage() {
  sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url)
      [[ $# -ge 2 ]] || { echo "check_live_docs: --base-url requires a value" >&2; exit 2; }
      BASE_URL="$2"
      shift 2
      ;;
    --expected-domain)
      [[ $# -ge 2 ]] || { echo "check_live_docs: --expected-domain requires a value" >&2; exit 2; }
      EXPECTED_DOMAIN="$2"
      shift 2
      ;;
    --attempts)
      [[ $# -ge 2 ]] || { echo "check_live_docs: --attempts requires a value" >&2; exit 2; }
      ATTEMPTS="$2"
      shift 2
      ;;
    --retry-delay)
      [[ $# -ge 2 ]] || { echo "check_live_docs: --retry-delay requires a value" >&2; exit 2; }
      RETRY_DELAY="$2"
      shift 2
      ;;
    --timeout)
      [[ $# -ge 2 ]] || { echo "check_live_docs: --timeout requires a value" >&2; exit 2; }
      TIMEOUT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "check_live_docs: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! [[ "$ATTEMPTS" =~ ^[1-9][0-9]*$ ]]; then
  echo "check_live_docs: --attempts must be a positive integer, got '$ATTEMPTS'" >&2
  exit 2
fi
if ! [[ "$RETRY_DELAY" =~ ^[0-9]+$ ]]; then
  echo "check_live_docs: --retry-delay must be a non-negative integer, got '$RETRY_DELAY'" >&2
  exit 2
fi
if ! [[ "$TIMEOUT" =~ ^[1-9][0-9]*$ ]]; then
  echo "check_live_docs: --timeout must be a positive integer, got '$TIMEOUT'" >&2
  exit 2
fi

BASE_URL="${BASE_URL%/}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

fetch_and_check_200() {
  local path="$1"
  local out_file="$2"
  local url="${BASE_URL}${path}"
  local http_code=""

  if ! http_code="$(curl -sS --max-time "$TIMEOUT" -o "$out_file" -w '%{http_code}' "$url")"; then
    echo "check_live_docs: request failed for ${url}" >&2
    return 1
  fi

  if [[ "$http_code" != "200" ]]; then
    echo "check_live_docs: expected HTTP 200 for ${url}, got HTTP ${http_code}" >&2
    return 1
  fi

  if [[ ! -s "$out_file" ]]; then
    echo "check_live_docs: empty response body for ${url}" >&2
    return 1
  fi

  return 0
}

check_html_metadata() {
  local html_file="$1"
  local expected_canonical="$2"
  local route_label="$3"

  python3 - "$html_file" "$expected_canonical" "$route_label" <<'PY'
import sys
from html.parser import HTMLParser


class MetaParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_title = False
        self.title_parts = []
        self.canonicals = []
        self.og_urls = []

    def handle_starttag(self, tag, attrs):
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag_l == "title":
            self.in_title = True
        elif tag_l == "link":
            rel_tokens = attr_map.get("rel", "").lower().split()
            if "canonical" in rel_tokens:
                self.canonicals.append(attr_map.get("href", "").strip())
        elif tag_l == "meta":
            prop = attr_map.get("property", "").lower().strip()
            if prop == "og:url":
                self.og_urls.append(attr_map.get("content", "").strip())

    def handle_endtag(self, tag):
        if tag.lower() == "title":
            self.in_title = False

    def handle_data(self, data):
        if self.in_title:
            self.title_parts.append(data)


html_path, expected_canonical, route_label = sys.argv[1], sys.argv[2], sys.argv[3]
content = open(html_path, "r", encoding="utf-8", errors="replace").read()

parser = MetaParser()
parser.feed(content)

title = " ".join("".join(parser.title_parts).split())
errors = []

if not parser.canonicals:
    errors.append(f"{route_label}: missing <link rel=\"canonical\"> tag")
else:
    for href in parser.canonicals:
        if "bharath.vbcr.dev" in href.lower():
            errors.append(
                f"{route_label}: canonical points to portfolio host ({href!r})"
            )
    if expected_canonical not in parser.canonicals:
        errors.append(
            f"{route_label}: expected canonical {expected_canonical!r}, got {parser.canonicals!r}"
        )

for og_url in parser.og_urls:
    if "bharath.vbcr.dev" in og_url.lower():
        errors.append(f"{route_label}: og:url points to portfolio host ({og_url!r})")

if not title:
    errors.append(f"{route_label}: missing <title> tag")
else:
    title_l = title.lower()
    if "ojas" not in title_l:
        errors.append(f"{route_label}: <title> does not mention 'ojas': {title!r}")
    for forbidden in ("portfolio", "bharath chandra", "bharath.vbcr.dev"):
        if forbidden in title_l:
            errors.append(
                f"{route_label}: <title> appears to be the personal portfolio: {title!r}"
            )

if errors:
    for err in errors:
        print(f"check_live_docs: {err}", file=sys.stderr)
    sys.exit(1)
PY
}

check_robots_txt() {
  local robots_file="$1"
  local expected_sitemap="Sitemap: https://${EXPECTED_DOMAIN}/sitemap.xml"

  python3 - "$robots_file" "$expected_sitemap" <<'PY'
import re
import sys

robots_path, expected_sitemap = sys.argv[1], sys.argv[2]
lines = [line.rstrip("\r\n") for line in open(robots_path, "r", encoding="utf-8", errors="replace")]

errors = []
if not any(line.strip() == expected_sitemap for line in lines):
    errors.append(f"/robots.txt: missing expected directive {expected_sitemap!r}")

for line in lines:
    if re.match(r"^\s*host\s*:\s*.*bharath\.vbcr\.dev", line, re.IGNORECASE):
        errors.append(f"/robots.txt: contains portfolio host directive {line.strip()!r}")

if errors:
    for err in errors:
        print(f"check_live_docs: {err}", file=sys.stderr)
    sys.exit(1)
PY
}

check_sitemap_xml() {
  local sitemap_file="$1"
  local expected_url="https://${EXPECTED_DOMAIN}/"

  python3 - "$sitemap_file" "$expected_url" <<'PY'
import sys

sitemap_path, expected_url = sys.argv[1], sys.argv[2]
content = open(sitemap_path, "r", encoding="utf-8", errors="replace").read()

errors = []
if "<urlset" not in content:
    errors.append("/sitemap.xml: missing <urlset> root element")
if f"<loc>{expected_url}</loc>" not in content:
    errors.append(f"/sitemap.xml: missing <loc>{expected_url}</loc>")
if "bharath.vbcr.dev" in content.lower():
    errors.append("/sitemap.xml: contains portfolio host 'bharath.vbcr.dev'")

if errors:
    for err in errors:
        print(f"check_live_docs: {err}", file=sys.stderr)
    sys.exit(1)
PY
}

run_once() {
  local root_html="$TMP_DIR/root.html"
  local ref_index_html="$TMP_DIR/ref-index.html"
  local handbook_html="$TMP_DIR/handbook.html"
  local ojas_js="$TMP_DIR/ojas.js"
  local robots_txt="$TMP_DIR/robots.txt"
  local sitemap_xml="$TMP_DIR/sitemap.xml"

  fetch_and_check_200 "/" "$root_html" || return 1
  fetch_and_check_200 "/reference/index.html" "$ref_index_html" || return 1
  fetch_and_check_200 "/reference/handbook-getting-started.html" "$handbook_html" || return 1
  fetch_and_check_200 "/assets/ojas.js" "$ojas_js" || return 1
  fetch_and_check_200 "/robots.txt" "$robots_txt" || return 1
  fetch_and_check_200 "/sitemap.xml" "$sitemap_xml" || return 1

  check_html_metadata "$root_html" "https://${EXPECTED_DOMAIN}/" "/" || return 1
  check_html_metadata "$ref_index_html" "https://${EXPECTED_DOMAIN}/reference/" "/reference/index.html" || return 1
  check_html_metadata "$handbook_html" "https://${EXPECTED_DOMAIN}/reference/handbook-getting-started.html" "/reference/handbook-getting-started.html" || return 1
  check_robots_txt "$robots_txt" || return 1
  check_sitemap_xml "$sitemap_xml" || return 1

  return 0
}

attempt=1
while [[ "$attempt" -le "$ATTEMPTS" ]]; do
  if run_once; then
    echo "check_live_docs: ok (${BASE_URL}, expected_domain=${EXPECTED_DOMAIN}, attempt=${attempt}/${ATTEMPTS})"
    exit 0
  fi
  if [[ "$attempt" -lt "$ATTEMPTS" ]]; then
    echo "check_live_docs: attempt ${attempt}/${ATTEMPTS} failed; retrying in ${RETRY_DELAY}s..." >&2
    sleep "$RETRY_DELAY"
  fi
  attempt=$((attempt + 1))
done

echo "check_live_docs: FAILED after ${ATTEMPTS} attempt(s) against ${BASE_URL}" >&2
exit 1
