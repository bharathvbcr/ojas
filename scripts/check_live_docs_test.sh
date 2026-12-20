#!/usr/bin/env bash
# Self-test for scripts/check_live_docs.sh.
# Verifies that check_live_docs.sh:
#   1. Passes against the real generated site/ directory served over local HTTP.
#   2. Fails against a mock personal portfolio SPA response (bharath.vbcr.dev).
#   3. Fails on individual regressions (missing /assets/ojas.js, wrong canonical,
#      portfolio title, wrong /robots.txt, wrong /sitemap.xml).
#   4. Succeeds with bounded retries when an initial request returns HTTP 503.
#
# Invoke: ./scripts/check_live_docs_test.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd -P)"
ROOT="$(cd "$HERE/.." && pwd -P)"
SCRIPT="$HERE/check_live_docs.sh"

TMP_DIR="$(mktemp -d)"
SERVER_PIDS=()

cleanup() {
  for pid in "${SERVER_PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

fail() {
  echo "check_live_docs_test: FAIL: $1" >&2
  exit 1
}

LAST_PORT=""

start_static_server() {
  local serve_dir="$1"
  local fail_first_n="${2:-0}"
  local port_file="$TMP_DIR/port.$$.$RANDOM"

  python3 - "$serve_dir" "$port_file" "$fail_first_n" >/dev/null 2>&1 <<'PY' &
import functools
import http.server
import socketserver
import sys

serve_dir = sys.argv[1]
port_file = sys.argv[2]
fail_first_n = int(sys.argv[3])
state = {"count": 0}


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path == "/" and state["count"] < fail_first_n:
            state["count"] += 1
            self.send_response(503)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"Service Unavailable")
            return
        super().do_GET()


handler_cls = functools.partial(Handler, directory=serve_dir)
with socketserver.TCPServer(("127.0.0.1", 0), handler_cls) as httpd:
    port = httpd.server_address[1]
    with open(port_file, "w", encoding="utf-8") as f:
        f.write(str(port))
    httpd.serve_forever()
PY
  local pid=$!
  SERVER_PIDS+=("$pid")

  local i=0
  while [[ ! -s "$port_file" ]]; do
    i=$((i + 1))
    if [[ "$i" -gt 100 ]]; then
      fail "timed out waiting for local HTTP server for $serve_dir"
    fi
    sleep 0.05
  done
  LAST_PORT="$(cat "$port_file")"
}

make_valid_copy() {
  local dst="$1"
  mkdir -p "$dst/reference" "$dst/assets"
  cp "$ROOT/site/index.html" "$dst/index.html"
  cp "$ROOT/site/reference/index.html" "$dst/reference/index.html"
  cp "$ROOT/site/reference/handbook-getting-started.html" "$dst/reference/handbook-getting-started.html"
  cp "$ROOT/site/assets/ojas.js" "$dst/assets/ojas.js"
  cp "$ROOT/site/robots.txt" "$dst/robots.txt"
  cp "$ROOT/site/sitemap.xml" "$dst/sitemap.xml"
}

# 1. Pass against the real local site/ output
start_static_server "$ROOT/site"
if ! "$SCRIPT" --base-url "http://127.0.0.1:${LAST_PORT}" --expected-domain "ojas.vbcr.dev" --attempts 1 >/dev/null 2>&1; then
  fail "real site/ directory was rejected"
fi

# 2. Fail against a mock portfolio SPA (Firebase Hosting misroute)
portfolio_dir="$TMP_DIR/portfolio"
mkdir -p "$portfolio_dir/reference"
cat >"$portfolio_dir/index.html" <<'EOF'
<!DOCTYPE html>
<html lang="en">
<head>
  <title>Bharath Chandra Vaddaram — Portfolio</title>
  <link rel="canonical" href="https://bharath.vbcr.dev/">
  <meta property="og:url" content="https://bharath.vbcr.dev/">
</head>
<body>Personal portfolio SPA</body>
</html>
EOF
cp "$portfolio_dir/index.html" "$portfolio_dir/reference/index.html"
cp "$portfolio_dir/index.html" "$portfolio_dir/reference/handbook-getting-started.html"
cat >"$portfolio_dir/robots.txt" <<'EOF'
User-agent: *
Allow: /
Host: bharath.vbcr.dev
Sitemap: https://bharath.vbcr.dev/sitemap.xml
EOF
cat >"$portfolio_dir/sitemap.xml" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>https://bharath.vbcr.dev/</loc></url>
</urlset>
EOF

start_static_server "$portfolio_dir"
if "$SCRIPT" --base-url "http://127.0.0.1:${LAST_PORT}" --expected-domain "ojas.vbcr.dev" --attempts 1 >/dev/null 2>&1; then
  fail "mock portfolio SPA was accepted"
fi

# 3. Fail when /assets/ojas.js returns HTTP 404
missing_js_dir="$TMP_DIR/missing_js"
make_valid_copy "$missing_js_dir"
rm -f "$missing_js_dir/assets/ojas.js"
start_static_server "$missing_js_dir"
if "$SCRIPT" --base-url "http://127.0.0.1:${LAST_PORT}" --expected-domain "ojas.vbcr.dev" --attempts 1 >/dev/null 2>&1; then
  fail "missing /assets/ojas.js was accepted"
fi

# 4. Fail when / has bharath.vbcr.dev canonical metadata
bad_canonical_dir="$TMP_DIR/bad_canonical"
make_valid_copy "$bad_canonical_dir"
python3 - "$bad_canonical_dir/index.html" <<'PY'
import sys
p = sys.argv[1]
text = open(p, "r", encoding="utf-8").read()
text = text.replace(
    '<link rel="canonical" href="https://ojas.vbcr.dev/">',
    '<link rel="canonical" href="https://bharath.vbcr.dev/">',
)
open(p, "w", encoding="utf-8").write(text)
PY
start_static_server "$bad_canonical_dir"
if "$SCRIPT" --base-url "http://127.0.0.1:${LAST_PORT}" --expected-domain "ojas.vbcr.dev" --attempts 1 >/dev/null 2>&1; then
  fail "bharath.vbcr.dev canonical on / was accepted"
fi

# 5. Fail when / has a portfolio title
bad_title_dir="$TMP_DIR/bad_title"
make_valid_copy "$bad_title_dir"
python3 - "$bad_title_dir/index.html" <<'PY'
import sys
p = sys.argv[1]
text = open(p, "r", encoding="utf-8").read()
text = text.replace(
    "<title>ojas — Deterministic Rust Deep Learning Engine &amp; Framework</title>",
    "<title>Bharath Chandra Vaddaram — Portfolio</title>",
)
open(p, "w", encoding="utf-8").write(text)
PY
start_static_server "$bad_title_dir"
if "$SCRIPT" --base-url "http://127.0.0.1:${LAST_PORT}" --expected-domain "ojas.vbcr.dev" --attempts 1 >/dev/null 2>&1; then
  fail "portfolio title on / was accepted"
fi

# 6. Fail when /robots.txt declares Host: bharath.vbcr.dev
bad_robots_dir="$TMP_DIR/bad_robots"
make_valid_copy "$bad_robots_dir"
cat >"$bad_robots_dir/robots.txt" <<'EOF'
User-agent: *
Allow: /
Host: bharath.vbcr.dev
Sitemap: https://ojas.vbcr.dev/sitemap.xml
EOF
start_static_server "$bad_robots_dir"
if "$SCRIPT" --base-url "http://127.0.0.1:${LAST_PORT}" --expected-domain "ojas.vbcr.dev" --attempts 1 >/dev/null 2>&1; then
  fail "/robots.txt with Host: bharath.vbcr.dev was accepted"
fi

# 7. Fail when /sitemap.xml points to bharath.vbcr.dev
bad_sitemap_dir="$TMP_DIR/bad_sitemap"
make_valid_copy "$bad_sitemap_dir"
cat >"$bad_sitemap_dir/sitemap.xml" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>https://bharath.vbcr.dev/</loc></url>
</urlset>
EOF
start_static_server "$bad_sitemap_dir"
if "$SCRIPT" --base-url "http://127.0.0.1:${LAST_PORT}" --expected-domain "ojas.vbcr.dev" --attempts 1 >/dev/null 2>&1; then
  fail "/sitemap.xml with bharath.vbcr.dev was accepted"
fi

# 8. Bounded retry: fails on attempt 1 (HTTP 503), succeeds on attempt 2
start_static_server "$ROOT/site" 1
if "$SCRIPT" --base-url "http://127.0.0.1:${LAST_PORT}" --expected-domain "ojas.vbcr.dev" --attempts 1 --retry-delay 0 >/dev/null 2>&1; then
  fail "expected 503 on first attempt to fail with --attempts 1"
fi

start_static_server "$ROOT/site" 1
if ! "$SCRIPT" --base-url "http://127.0.0.1:${LAST_PORT}" --expected-domain "ojas.vbcr.dev" --attempts 3 --retry-delay 0 >/dev/null 2>&1; then
  fail "expected transient 503 to succeed with --attempts 3"
fi

echo "check_live_docs_test: ok"
