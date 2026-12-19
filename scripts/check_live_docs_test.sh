#!/usr/bin/env bash
# Unit tests for scripts/check_live_docs.sh.
# Spins up local HTTP test servers to verify:
#   1. Serving the real repository site/ directory passes all checks.
#   2. Portfolio SPA fallback (wrong canonical + 404 /assets/ojas.js) fails.
#   3. HTML SPA fallback served with HTTP 200 at /assets/ojas.js fails.
#   4. Missing /reference/handbook-getting-started.html (HTTP 404) fails.
#   5. Catch-all SPA rewrite returning HTTP 200 for missing assets fails.
#   6. Mismatched canonical URL on / fails.
#
# Invoke: ./scripts/check_live_docs_test.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
SCRIPT="$HERE/check_live_docs.sh"

TMP_DIR="$(mktemp -d)"
SERVER_PID=""
SERVER_PORT=""

cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" >/dev/null 2>&1 || true
    wait "$SERVER_PID" >/dev/null 2>&1 || true
  fi
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

fail() {
  echo "check_live_docs_test: FAIL: $1" >&2
  exit 1
}

start_mock_server() {
  local mode="$1"
  local port_file="$TMP_DIR/port_${mode}"
  rm -f "$port_file"
  SERVER_PORT=""

  python3 - "$mode" "$ROOT/site" "$port_file" <<'PY' >/dev/null 2>&1 &
import http.server
import os
import pathlib
import sys

mode = sys.argv[1]
site_dir = pathlib.Path(sys.argv[2])
port_file = pathlib.Path(sys.argv[3])


class MockHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send(self, code: int, body: bytes, content_type: str = "text/html; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]

        if mode == "real_site":
            rel = "index.html" if path == "/" else path.lstrip("/")
            target = (site_dir / rel).resolve()
            if not str(target).startswith(str(site_dir.resolve())) or not target.is_file():
                self._send(404, b"Not Found", "text/plain")
                return
            ctype = "application/javascript" if target.suffix == ".js" else "text/html; charset=utf-8"
            self._send(200, target.read_bytes(), ctype)
            return

        if mode == "portfolio_spa":
            if path == "/assets/ojas.js":
                self._send(404, b"Not Found", "text/plain")
                return
            html = b'<!DOCTYPE html><html><head><link rel="canonical" href="https://bharath.vbcr.dev/"></head><body>Portfolio</body></html>'
            self._send(200, html)
            return

        valid_pages = {
            "/": b'<!DOCTYPE html><html><head><link rel="canonical" href="https://ojas.vbcr.dev/"></head><body>ojas</body></html>',
            "/reference/index.html": b'<!DOCTYPE html><html><head><link rel="canonical" href="https://ojas.vbcr.dev/reference/"></head><body>ref</body></html>',
            "/reference/handbook-getting-started.html": b'<!DOCTYPE html><html><head><link rel="canonical" href="https://ojas.vbcr.dev/reference/handbook-getting-started.html"></head><body>guide</body></html>',
        }

        if mode == "html_for_js":
            if path in valid_pages:
                self._send(200, valid_pages[path])
                return
            if path == "/assets/ojas.js":
                self._send(200, b"<!DOCTYPE html><html><body>SPA fallback</body></html>")
                return
            self._send(404, b"Not Found", "text/plain")
            return

        if mode == "missing_guide":
            if path == "/reference/handbook-getting-started.html":
                self._send(404, b"Not Found", "text/plain")
                return
            if path in valid_pages:
                self._send(200, valid_pages[path])
                return
            if path == "/assets/ojas.js":
                self._send(200, b"function ok() { return true; }\n", "application/javascript")
                return
            self._send(404, b"Not Found", "text/plain")
            return

        if mode == "spa_catchall_missing":
            if path in valid_pages:
                self._send(200, valid_pages[path])
                return
            if path == "/assets/ojas.js":
                self._send(200, b"function ok() { return true; }\n", "application/javascript")
                return
            # Buggy SPA catch-all returns HTTP 200 for nonexistent assets.
            self._send(200, valid_pages["/"])
            return

        if mode == "wrong_canonical":
            if path == "/":
                self._send(200, b'<!DOCTYPE html><html><head><link rel="canonical" href="https://bharath.vbcr.dev/"></head><body>wrong</body></html>')
                return
            if path in valid_pages:
                self._send(200, valid_pages[path])
                return
            if path == "/assets/ojas.js":
                self._send(200, b"function ok() { return true; }\n", "application/javascript")
                return
            self._send(404, b"Not Found", "text/plain")
            return

        self._send(500, b"unknown mode", "text/plain")


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
port_file.write_text(str(server.server_address[1]), encoding="utf-8")
server.serve_forever()
PY
  SERVER_PID=$!

  local i
  for ((i = 0; i < 50; i++)); do
    if [[ -s "$port_file" ]]; then
      SERVER_PORT="$(cat "$port_file")"
      return 0
    fi
    sleep 0.05
  done
  fail "timed out waiting for mock server ($mode) to start"
}

stop_mock_server() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" >/dev/null 2>&1 || true
    wait "$SERVER_PID" >/dev/null 2>&1 || true
    SERVER_PID=""
  fi
}

run_case() {
  local mode="$1"
  local expected_rc="$2"
  local expected_substr="${3:-}"
  local out rc

  start_mock_server "$mode"
  set +e
  out="$(CHECK_RETRIES=1 CHECK_RETRY_DELAY=0 CHECK_TIMEOUT=5 "$SCRIPT" "http://127.0.0.1:${SERVER_PORT}" 2>&1)"
  rc=$?
  set -e
  stop_mock_server

  if [[ "$rc" -ne "$expected_rc" ]]; then
    fail "${mode}: expected exit code ${expected_rc}, got ${rc}. Output:\n${out}"
  fi
  if [[ -n "$expected_substr" ]] && ! printf '%s' "$out" | grep -Fq "$expected_substr"; then
    fail "${mode}: expected output containing '${expected_substr}', got:\n${out}"
  fi
}

# 1. Real generated site/ directory must pass
run_case "real_site" 0 "all checks passed"

# 2. Portfolio SPA fallback bug (wrong canonical + 404 /assets/ojas.js) must fail
run_case "portfolio_spa" 1 "missing expected canonical"

# 3. HTML returned with HTTP 200 at /assets/ojas.js must fail
run_case "html_for_js" 1 "returned HTML instead of JavaScript"

# 4. Missing /reference/handbook-getting-started.html must fail
run_case "missing_guide" 1 "expected HTTP 200, got HTTP 404"

# 5. Catch-all SPA rewrite returning HTTP 200 for missing asset must fail
run_case "spa_catchall_missing" 1 "expected HTTP 404 for missing asset"

# 6. Wrong canonical URL on / must fail
run_case "wrong_canonical" 1 "missing expected canonical"

echo "check_live_docs_test: ok"
