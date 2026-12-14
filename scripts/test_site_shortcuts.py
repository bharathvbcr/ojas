#!/usr/bin/env python3
"""Browser regression test for landing page keyboard shortcuts (WCAG 2.2 SC 2.1.4).

Verifies that:
- Pressing bare '/' on a navigation link, #cmdBtn, or body keeps #cmdModal hidden
  and preserves document.activeElement.
- Cmd+K (Meta+k), Ctrl+K (Control+k), and clicking #cmdBtn open #cmdModal and
  move focus to #cmdInput.
- Escape closes #cmdModal and restores focus to the previously focused element.
"""

from __future__ import annotations

import functools
import http.server
import pathlib
import socketserver
import sys
import threading

from playwright.sync_api import sync_playwright

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SITE_DIR = REPO_ROOT / "site"


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


def _start_server() -> tuple[socketserver.TCPServer, str]:
    handler = functools.partial(_QuietHandler, directory=str(SITE_DIR))
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://127.0.0.1:{port}/"


def _modal_is_hidden(page) -> bool:
    return page.locator("#cmdModal").evaluate("el => el.classList.contains('hidden')")


def _active_info(page) -> dict[str, str]:
    return page.evaluate(
        """() => {
            const el = document.activeElement;
            return {
                tag: el ? el.tagName : '',
                id: el ? el.id : '',
                href: el && el.getAttribute ? (el.getAttribute('href') || '') : '',
            };
        }"""
    )


def run_tests() -> None:
    httpd, url = _start_server()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()
            page.goto(url, wait_until="domcontentloaded")

            assert _modal_is_hidden(page), "#cmdModal should be hidden on initial load"

            # 1. Bare '/' on a navigation link must not open #cmdModal or move focus.
            nav_link = page.locator('nav[aria-label="Site"] a').first
            nav_link.focus()
            before = _active_info(page)
            assert before["tag"] == "A", f"Expected focus on nav link, got {before}"
            page.keyboard.press("/")
            assert _modal_is_hidden(page), "Pressing '/' on a nav link opened #cmdModal"
            after = _active_info(page)
            assert after == before, f"Pressing '/' on a nav link moved focus: {before} -> {after}"

            # 2. Bare '/' on #cmdBtn must not open #cmdModal or move focus.
            cmd_btn = page.locator("#cmdBtn")
            cmd_btn.focus()
            before = _active_info(page)
            assert before["id"] == "cmdBtn", f"Expected focus on #cmdBtn, got {before}"
            page.keyboard.press("/")
            assert _modal_is_hidden(page), "Pressing '/' on #cmdBtn opened #cmdModal"
            after = _active_info(page)
            assert after == before, f"Pressing '/' on #cmdBtn moved focus: {before} -> {after}"

            # 3. Bare '/' on body must not open #cmdModal or move focus.
            page.evaluate("() => { if (document.activeElement) document.activeElement.blur(); }")
            before = _active_info(page)
            assert before["tag"] == "BODY", f"Expected focus on BODY, got {before}"
            page.keyboard.press("/")
            assert _modal_is_hidden(page), "Pressing '/' on body opened #cmdModal"
            after = _active_info(page)
            assert after == before, f"Pressing '/' on body moved focus: {before} -> {after}"

            # 4. Ctrl+K opens #cmdModal and focuses #cmdInput; Escape closes and restores focus.
            cmd_btn.focus()
            page.keyboard.press("Control+k")
            assert not _modal_is_hidden(page), "Pressing Control+k did not open #cmdModal"
            assert _active_info(page)["id"] == "cmdInput", "Control+k did not focus #cmdInput"
            page.keyboard.press("Escape")
            assert _modal_is_hidden(page), "Pressing Escape did not close #cmdModal"
            assert _active_info(page)["id"] == "cmdBtn", "Escape did not restore focus to #cmdBtn"

            # 5. Cmd+K (Meta+k) opens #cmdModal and focuses #cmdInput; Escape closes and restores focus.
            nav_link.focus()
            before = _active_info(page)
            page.keyboard.press("Meta+k")
            assert not _modal_is_hidden(page), "Pressing Meta+k did not open #cmdModal"
            assert _active_info(page)["id"] == "cmdInput", "Meta+k did not focus #cmdInput"
            page.keyboard.press("Escape")
            assert _modal_is_hidden(page), "Pressing Escape did not close #cmdModal after Meta+k"
            assert _active_info(page) == before, "Escape did not restore focus to nav link"

            # 6. Clicking #cmdBtn opens #cmdModal; Escape closes it.
            cmd_btn.click()
            assert not _modal_is_hidden(page), "Clicking #cmdBtn did not open #cmdModal"
            assert _active_info(page)["id"] == "cmdInput", "Clicking #cmdBtn did not focus #cmdInput"
            page.keyboard.press("Escape")
            assert _modal_is_hidden(page), "Pressing Escape did not close #cmdModal after click"

            browser.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    run_tests()
    print("PASS: landing page shortcut regression tests passed")
