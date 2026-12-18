#!/usr/bin/env python3
"""Headless Chromium contrast audit for the ojas site (WCAG 2.2 SC 1.4.3 & 1.4.11).

Verifies that:
  1. All interactive buttons, card links, pill links, .ref-card links, and .copy
     buttons on /, /reference/, and /reference/handbook-getting-started.html
     achieve >= 3.0:1 boundary or fill contrast against their effective background.
  2. Updated interactive controls maintain >= 4.5:1 text contrast and a 2px
     :focus-visible outline.
  3. The #announcement gradient banner maintains >= 4.5:1 text contrast across
     all gradient stops (including alpha-composited child fills) on desktop and
     narrow responsive viewports (320px, 375px, 1440px).
  4. Plain text links (header nav, footer text bar, .prose-ojas paragraphs,
     inline underlined links) remain borderless.
"""

from __future__ import annotations

import functools
import http.server
import os
import shutil
import socketserver
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = ROOT / "site"

AUDIT_JS = r"""
() => {
  function parseColor(str) {
    if (!str || str === 'transparent') return [0, 0, 0, 0];
    const m = str.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:[,/\s]+([\d.]+))?\s*\)/);
    if (!m) return null;
    return [parseFloat(m[1]), parseFloat(m[2]), parseFloat(m[3]), m[4] === undefined ? 1 : parseFloat(m[4])];
  }

  function composite(fg, bg) {
    const a = fg[3];
    return [
      fg[0] * a + bg[0] * (1 - a),
      fg[1] * a + bg[1] * (1 - a),
      fg[2] * a + bg[2] * (1 - a),
      1,
    ];
  }

  function luminance(rgb) {
    const [r, g, b] = rgb.slice(0, 3).map((v) => {
      const s = v / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }

  function contrast(c1, c2) {
    const l1 = luminance(c1);
    const l2 = luminance(c2);
    const hi = Math.max(l1, l2);
    const lo = Math.min(l1, l2);
    return (hi + 0.05) / (lo + 0.05);
  }

  function parseGradientStops(bgImage) {
    if (!bgImage || !bgImage.includes('gradient(')) return [];
    const stops = [];
    const re = /rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:[,/\s]+([\d.]+))?\s*\)/g;
    let m;
    while ((m = re.exec(bgImage)) !== null) {
      stops.push([
        parseFloat(m[1]),
        parseFloat(m[2]),
        parseFloat(m[3]),
        m[4] === undefined ? 1 : parseFloat(m[4]),
      ]);
    }
    return stops;
  }

  function childBgChain(el, stopAt) {
    const chain = [];
    let cur = el;
    while (cur && cur.nodeType === 1 && cur !== stopAt) {
      const c = parseColor(getComputedStyle(cur).backgroundColor);
      if (c && c[3] > 0) chain.push(c);
      cur = cur.parentElement;
    }
    return chain;
  }

  function effectiveBg(el, includeSelf) {
    const chain = [];
    let cur = includeSelf ? el : el.parentElement;
    while (cur && cur.nodeType === 1) {
      const c = parseColor(getComputedStyle(cur).backgroundColor);
      if (c && c[3] > 0) chain.push(c);
      cur = cur.parentElement;
    }
    let acc = [8, 8, 10, 1]; // #08080a body fallback
    for (let i = chain.length - 1; i >= 0; i--) {
      acc = composite(chain[i], acc);
    }
    return acc;
  }

  function isVisible(el) {
    const style = getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity) === 0) return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  }

  function describe(el) {
    const tag = el.tagName.toLowerCase();
    const id = el.id ? '#' + el.id : '';
    const text = (el.getAttribute('aria-label') || el.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 48);
    return `${tag}${id} "${text}"`;
  }

  return {
    auditControls(selectors) {
      const failures = [];
      let checked = 0;
      const seen = new Set();
      for (const sel of selectors) {
        for (const el of document.querySelectorAll(sel)) {
          if (seen.has(el) || !isVisible(el)) continue;
          seen.add(el);
          checked++;
          const cs = getComputedStyle(el);
          const parentBg = effectiveBg(el, false);
          const selfBg = effectiveBg(el, true);
          const bw = parseFloat(cs.borderTopWidth) || 0;
          const bc = parseColor(cs.borderTopColor);
          let borderRatio = 1.0;
          if (bw > 0 && bc && bc[3] > 0) {
            const compBorder = composite(bc, parentBg);
            borderRatio = contrast(compBorder, parentBg);
          }
          const fillRatio = contrast(selfBg, parentBg);
          const bestNonText = Math.max(borderRatio, fillRatio);
          if (bestNonText < 3.0) {
            failures.push({
              kind: 'non-text',
              selector: sel,
              el: describe(el),
              borderRatio: +borderRatio.toFixed(2),
              fillRatio: +fillRatio.toFixed(2),
            });
          }
          // Check text contrast if element has direct visible text
          const txt = (el.textContent || '').trim();
          if (txt.length > 0 && !el.querySelector('h3, p')) {
            const fg = parseColor(cs.color);
            if (fg) {
              const textRatio = contrast(composite(fg, selfBg), selfBg);
              if (textRatio < 4.5) {
                failures.push({
                  kind: 'text',
                  selector: sel,
                  el: describe(el),
                  textRatio: +textRatio.toFixed(2),
                });
              }
            }
          }
        }
      }
      return { checked, failures };
    },
    auditAnnouncement() {
      const failures = [];
      const banner = document.getElementById('announcement');
      if (!banner || !isVisible(banner)) {
        return {
          checked: 0,
          stops: 0,
          failures: [{ kind: 'visibility', el: '#announcement', reason: 'not visible' }],
        };
      }
      const parentBg = effectiveBg(banner, false);
      const bgImage = getComputedStyle(banner).backgroundImage;
      const stops = parseGradientStops(bgImage).map((s) => composite(s, parentBg));
      if (stops.length === 0) {
        return {
          checked: 0,
          stops: 0,
          failures: [{ kind: 'gradient', el: '#announcement', reason: `no gradient stops in ${bgImage}` }],
        };
      }

      const targets = [];
      const spans = Array.from(banner.querySelectorAll('span'));
      const badge = spans.find((s) => (s.textContent || '').trim() === 'Verified');
      if (badge) {
        targets.push({ label: 'Verified badge', el: badge });
      } else {
        failures.push({ kind: 'missing', el: '#announcement Verified badge' });
      }

      const copy = spans.find((s) => s !== badge && (s.textContent || '').trim().length > 0);
      if (copy) {
        targets.push({ label: 'banner copy', el: copy });
      } else {
        failures.push({ kind: 'missing', el: '#announcement banner copy' });
      }

      const link = banner.querySelector('a');
      if (link) {
        targets.push({ label: 'banner link', el: link });
      }

      const dismiss = document.getElementById('dismissAnnounce');
      if (dismiss) {
        targets.push({ label: '#dismissAnnounce', el: dismiss });
      } else {
        failures.push({ kind: 'missing', el: '#dismissAnnounce' });
      }

      let checked = 0;
      for (const { label, el } of targets) {
        if (!isVisible(el)) {
          failures.push({ kind: 'visibility', el: `${label} (${describe(el)})`, reason: 'not visible' });
          continue;
        }
        checked++;
        const fg = parseColor(getComputedStyle(el).color);
        if (!fg) {
          failures.push({ kind: 'color', el: `${label} (${describe(el)})`, reason: 'unparseable color' });
          continue;
        }
        const chain = childBgChain(el, banner);
        let minRatio = Infinity;
        let worstStop = stops[0];
        for (const stop of stops) {
          let bg = stop;
          for (let i = chain.length - 1; i >= 0; i--) {
            bg = composite(chain[i], bg);
          }
          const ratio = contrast(composite(fg, bg), bg);
          if (ratio < minRatio) {
            minRatio = ratio;
            worstStop = stop;
          }
        }
        if (minRatio < 4.5) {
          failures.push({
            kind: 'text',
            el: `${label} (${describe(el)})`,
            textRatio: +minRatio.toFixed(2),
            worstStop: `rgb(${worstStop.slice(0, 3).map((v) => Math.round(v)).join(', ')})`,
          });
        }
      }
      return { checked, stops: stops.length, failures };
    },
    auditBorderless(selectors) {
      const failures = [];
      let checked = 0;
      for (const sel of selectors) {
        for (const el of document.querySelectorAll(sel)) {
          if (!isVisible(el)) continue;
          checked++;
          const cs = getComputedStyle(el);
          const bw = Math.max(
            parseFloat(cs.borderTopWidth) || 0,
            parseFloat(cs.borderRightWidth) || 0,
            parseFloat(cs.borderBottomWidth) || 0,
            parseFloat(cs.borderLeftWidth) || 0,
          );
          if (bw > 0) {
            failures.push({ selector: sel, el: describe(el), borderWidth: bw });
          }
        }
      }
      return { checked, failures };
    },
  };
}
"""


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


def start_server() -> tuple[socketserver.TCPServer, str]:
    handler = functools.partial(QuietHandler, directory=str(SITE_DIR))
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://127.0.0.1:{port}"


def find_chrome() -> str | None:
    for cand in (
        os.environ.get("OJAS_CHROME_BIN"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        "/usr/bin/google-chrome",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def main() -> int:
    if not (SITE_DIR / "index.html").is_file():
        print("ERROR: site/index.html not found", file=sys.stderr)
        return 1

    httpd, base_url = start_server()
    failures: list[str] = []
    try:
        with sync_playwright() as p:
            launch_kwargs: dict[str, object] = {"headless": True}
            chrome = find_chrome()
            if chrome:
                launch_kwargs["executable_path"] = chrome
                launch_kwargs["args"] = ["--no-sandbox"]
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": 1440, "height": 900})

            # 1. Landing page /
            page.goto(f"{base_url}/", wait_until="domcontentloaded")
            page.wait_for_timeout(300)

            # Audit #announcement gradient text contrast across desktop and narrow viewports
            # before any dismissal interaction so #announcement remains visible.
            for width, height in ((1440, 900), (375, 812), (320, 800)):
                page.set_viewport_size({"width": width, "height": height})
                page.wait_for_timeout(100)
                res_ann = page.evaluate(f"({AUDIT_JS})().auditAnnouncement()")
                if res_ann["checked"] < 3:
                    failures.append(
                        f"/ ({width}x{height}) #announcement expected >= 3 text elements, checked {res_ann['checked']}"
                    )
                for f in res_ann["failures"]:
                    failures.append(f"/ ({width}x{height}) #announcement {f}")

            page.set_viewport_size({"width": 1440, "height": 900})
            page.wait_for_timeout(100)

            landing_selectors = [
                'header a[href="#doc-quickstart"]',
                'header a[aria-label="ojas on GitHub"]',
                '#determinism a[href="#roadmap"]',
                '#bOversize',
                '.p-act[data-act="panic"]',
                'a.glass-card',
                'nav[aria-label="Guide"] a',
                '#guide .glass-card a:not(.underline)',
                'footer nav[aria-label="Related projects"] a',
                '#cmdModal button[onclick]',
                '.ojas-control',
                '.lab-tab',
                '.seg-btn',
            ]

            res = page.evaluate(f"({AUDIT_JS})().auditControls({landing_selectors!r})")
            for f in res["failures"]:
                failures.append(f"/ {f}")

            # Switch to Panic lab tab so .p-act[data-act="panic"] is visible and audited.
            page.click('#tab-panic')
            page.wait_for_timeout(100)
            res_panic = page.evaluate(f"({AUDIT_JS})().auditControls(['#panel-panic button.p-act'])")
            if res_panic["checked"] < 4:
                failures.append(f"/ #panel-panic expected >= 4 buttons, checked {res_panic['checked']}")
            for f in res_panic["failures"]:
                failures.append(f"/ (panic tab) {f}")

            # Open command modal so #cmdModal button[onclick] is visible and audited.
            page.click('#cmdBtn')
            page.wait_for_timeout(100)
            res_modal = page.evaluate(f"({AUDIT_JS})().auditControls(['#cmdModal button[onclick]'])")
            if res_modal["checked"] < 1:
                failures.append("/ #cmdModal close button not visible when modal opened")
            for f in res_modal["failures"]:
                failures.append(f"/ (cmdModal) {f}")
            page.keyboard.press("Escape")
            page.wait_for_timeout(100)

            # Verify plain text links remain borderless on /
            borderless_landing = [
                'header nav[aria-label="Site"] a',
                'footer > div a',
                '#guide .glass-card a.underline',
            ]
            bl = page.evaluate(f"({AUDIT_JS})().auditBorderless({borderless_landing!r})")
            for f in bl["failures"]:
                failures.append(f"/ borderless violation: {f}")

            # Verify :focus-visible 2px outline via keyboard focus on a sampled control
            page.locator('header a[href="#doc-quickstart"]').first.focus()
            page.keyboard.press("Tab")
            outline_w = page.evaluate("""() => {
              const el = document.activeElement;
              if (!el) return 0;
              return parseFloat(getComputedStyle(el).outlineWidth) || 0;
            }""")
            if outline_w < 2.0:
                failures.append(f"/ :focus-visible outline width = {outline_w}px, want >= 2px")

            # 2. Reference index /reference/
            page.goto(f"{base_url}/reference/", wait_until="domcontentloaded")
            page.wait_for_timeout(300)
            res_ref = page.evaluate(f"({AUDIT_JS})().auditControls(['.ref-card'])")
            if res_ref["checked"] < 50:
                failures.append(f"/reference/ expected >= 50 .ref-card elements, checked {res_ref['checked']}")
            for f in res_ref["failures"]:
                failures.append(f"/reference/ {f}")

            # 3. Reference handbook page /reference/handbook-getting-started.html
            page.goto(f"{base_url}/reference/handbook-getting-started.html", wait_until="domcontentloaded")
            page.wait_for_timeout(300)
            res_doc = page.evaluate(f"({AUDIT_JS})().auditControls(['.prose-ojas .copy', '.ref-pager a'])")
            if res_doc["checked"] < 1:
                failures.append("/reference/handbook-getting-started.html checked 0 controls")
            for f in res_doc["failures"]:
                failures.append(f"/reference/handbook-getting-started.html {f}")

            bl_doc = page.evaluate(f"({AUDIT_JS})().auditBorderless(['.prose-ojas p a'])")
            for f in bl_doc["failures"]:
                failures.append(f"/reference/handbook-getting-started.html borderless violation: {f}")

            browser.close()
    finally:
        httpd.shutdown()

    if failures:
        print(f"site contrast audit FAILED ({len(failures)} issue(s)):", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print("site contrast audit OK (0 failing interactive controls on /, /reference/, /reference/handbook-getting-started.html)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
