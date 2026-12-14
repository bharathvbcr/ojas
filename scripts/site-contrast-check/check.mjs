#!/usr/bin/env node
/**
 * Headless Chromium WCAG 2.2 contrast guard for rendered Mermaid SVGs.
 *
 * Serves `site/` over an ephemeral localhost HTTP server, loads reference pages
 * containing Mermaid diagrams, waits for Mermaid to render every `<pre class="mermaid">`,
 * and verifies:
 *   - WCAG 2.2 SC 1.4.11 Non-text Contrast (Level AA, >= 3.0:1) & Technique G209:
 *     - Every visible stroked graphical object has >= 3.0:1 stroke contrast against
 *       the diagram canvas (#0d0d11) and, when filled, against its own interior fill.
 *     - Every visible borderless filled graphical object has >= 3.0:1 fill contrast
 *       against its adjacent background.
 *   - WCAG 2.2 SC 1.4.3 Contrast (Minimum, Level AA, >= 4.5:1):
 *     - Every visible text label (SVG <text>/<tspan> and <foreignObject> text) has
 *       >= 4.5:1 contrast against its effective background.
 *
 * Usage:
 *   node check.mjs              # checks the 5 representative pages covering all 4 diagram types
 *   node check.mjs --all        # checks all Mermaid-bearing pages in site/reference/
 *   node check.mjs page1.html   # checks specific page(s) in site/reference/
 */

import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../..');
const SITE_DIR = path.join(REPO_ROOT, 'site');
const REF_DIR = path.join(SITE_DIR, 'reference');

const DEFAULT_PAGES = [
  'architecture.html',
  'status.html',
  'crate-ojas-core.html',
  'crate-ojas-capi.html',
  'crate-ojas-simd.html',
];

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.ico': 'image/x-icon',
  '.woff2': 'font/woff2',
};

function startStaticServer(rootDir) {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const urlPath = decodeURIComponent((req.url || '/').split('?')[0]);
      const rel = urlPath.replace(/^\/+/, '');
      const fullPath = path.resolve(rootDir, rel || 'index.html');
      if (!fullPath.startsWith(rootDir + path.sep) && fullPath !== rootDir) {
        res.writeHead(403);
        res.end('Forbidden');
        return;
      }
      fs.stat(fullPath, (err, stat) => {
        if (err || !stat.isFile()) {
          res.writeHead(404);
          res.end('Not Found');
          return;
        }
        const ext = path.extname(fullPath).toLowerCase();
        res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
        fs.createReadStream(fullPath).pipe(res);
      });
    });
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, baseUrl: `http://127.0.0.1:${addr.port}` });
    });
  });
}

function findChromiumExecutable() {
  if (process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH) {
    return process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
  }
  const candidates = [
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  return undefined;
}

async function launchBrowser() {
  const launchOpts = {
    headless: true,
    args: ['--no-sandbox', '--disable-setuid-sandbox'],
  };
  if (process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH) {
    return chromium.launch({
      ...launchOpts,
      executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,
    });
  }
  try {
    return await chromium.launch(launchOpts);
  } catch (err) {
    const fallback = findChromiumExecutable();
    if (fallback) {
      return chromium.launch({ ...launchOpts, executablePath: fallback });
    }
    throw err;
  }
}

function discoverPages(args) {
  if (args.includes('--all')) {
    return fs
      .readdirSync(REF_DIR)
      .filter((f) => f.endsWith('.html'))
      .filter((f) => fs.readFileSync(path.join(REF_DIR, f), 'utf8').includes('class="mermaid"'))
      .sort();
  }
  const explicit = args.filter((a) => !a.startsWith('--'));
  return explicit.length ? explicit : DEFAULT_PAGES;
}

async function auditPage(page, baseUrl, pageFile) {
  const url = `${baseUrl}/reference/${pageFile}`;
  const consoleErrors = [];
  const onError = (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  };
  page.on('console', onError);

  await page.goto(url, { waitUntil: 'networkidle', timeout: 45000 });

  const diagramCount = await page.locator('pre.mermaid').count();
  if (diagramCount === 0) {
    page.off('console', onError);
    return { pageFile, diagramCount: 0, shapesChecked: 0, labelsChecked: 0, violations: [], consoleErrors };
  }

  // Wait until every pre.mermaid has been replaced/populated with an <svg>
  await page.waitForFunction(
    () => {
      const pres = document.querySelectorAll('pre.mermaid');
      if (!pres.length) return false;
      return Array.from(pres).every((p) => p.querySelector('svg') !== null);
    },
    { timeout: 30000 }
  );

  // Give Mermaid/layout one animation frame to settle styles
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));

  const result = await page.evaluate(() => {
    const GRAPHICAL_MIN = 3.0;
    const TEXT_MIN = 4.5;

    // Resolve any CSS color string (hex, rgb, rgba, hsl, named) into { r, g, b, a }
    const probeCanvas = document.createElement('canvas');
    probeCanvas.width = 1;
    probeCanvas.height = 1;
    const probeCtx = probeCanvas.getContext('2d', { willReadFrequently: true });

    function parseColor(str) {
      if (!str || str === 'none' || str === 'transparent') {
        return { r: 0, g: 0, b: 0, a: 0 };
      }
      if (str.startsWith('url(')) {
        return null;
      }
      const m = str.match(
        /^rgba?\(\s*([\d.]+)\s*[,\s]\s*([\d.]+)\s*[,\s]\s*([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)$/i
      );
      if (m) {
        let a = 1;
        if (m[4] !== undefined) {
          a = m[4].endsWith('%') ? parseFloat(m[4]) / 100 : parseFloat(m[4]);
        }
        return { r: Number(m[1]), g: Number(m[2]), b: Number(m[3]), a };
      }
      probeCtx.clearRect(0, 0, 1, 1);
      probeCtx.fillStyle = '#000000';
      probeCtx.fillStyle = str;
      const normalized = probeCtx.fillStyle;
      if (normalized.startsWith('#')) {
        const hex = normalized.slice(1);
        const r = parseInt(hex.slice(0, 2), 16);
        const g = parseInt(hex.slice(2, 4), 16);
        const b = parseInt(hex.slice(4, 6), 16);
        return { r, g, b, a: 1 };
      }
      const m2 = normalized.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?\)/);
      if (m2) {
        return {
          r: Number(m2[1]),
          g: Number(m2[2]),
          b: Number(m2[3]),
          a: m2[4] !== undefined ? Number(m2[4]) : 1,
        };
      }
      return null;
    }

    function composite(fg, bg) {
      const a = Math.max(0, Math.min(1, fg.a));
      return {
        r: Math.round(fg.r * a + bg.r * (1 - a)),
        g: Math.round(fg.g * a + bg.g * (1 - a)),
        b: Math.round(fg.b * a + bg.b * (1 - a)),
        a: 1,
      };
    }

    function toHex(c) {
      return (
        '#' +
        [c.r, c.g, c.b]
          .map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0'))
          .join('')
      );
    }

    function relativeLuminance(c) {
      const lin = [c.r, c.g, c.b].map((v) => {
        const s = v / 255;
        return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
      });
      return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
    }

    function contrastRatio(c1, c2) {
      const l1 = relativeLuminance(c1);
      const l2 = relativeLuminance(c2);
      const lighter = Math.max(l1, l2);
      const darker = Math.min(l1, l2);
      return (lighter + 0.05) / (darker + 0.05);
    }

    function effectiveOpacity(el, stopAt) {
      let op = 1;
      let cur = el;
      while (cur && cur !== stopAt && cur.nodeType === 1) {
        const cs = getComputedStyle(cur);
        if (cs.display === 'none' || cs.visibility === 'hidden') return 0;
        const o = parseFloat(cs.opacity);
        if (!Number.isNaN(o)) op *= o;
        cur = cur.parentElement;
      }
      return op;
    }

    function describeEl(el) {
      const tag = el.tagName.toLowerCase();
      const cls =
        typeof el.className === 'string'
          ? el.className.trim()
          : el.className && el.className.baseVal
            ? el.className.baseVal.trim()
            : '';
      const parent = el.parentElement;
      const pTag = parent ? parent.tagName.toLowerCase() : '';
      const pCls =
        parent && parent.className
          ? typeof parent.className === 'string'
            ? parent.className.trim()
            : parent.className.baseVal
              ? parent.className.baseVal.trim()
              : ''
          : '';
      const pPart = pTag ? `${pTag}${pCls ? '.' + pCls.split(/\s+/).join('.') : ''} > ` : '';
      return `${pPart}${tag}${cls ? '.' + cls.split(/\s+/).join('.') : ''}`;
    }

    function isEdgeLabelBackdrop(el) {
      // Mermaid renders a borderless background rect inside .edgeLabel to mask connector lines
      // behind edge label text; its contrast is governed by the label text (SC 1.4.3).
      if (el.tagName.toLowerCase() === 'rect' && el.closest('.edgeLabel')) return true;
      return false;
    }

    function sameColor(c1, c2) {
      return c1 && c2 && c1.r === c2.r && c1.g === c2.g && c1.b === c2.b;
    }

    function hasSiblingStroke(el, svg, canvasColor) {
      // Mermaid v11 renders class/state boxes as two sibling <path> elements inside the same
      // <g class="... outer-path">: one borderless fill path and one stroked outline path.
      const parent = el.parentElement;
      if (!parent || parent === svg) return null;
      const box = el.getBoundingClientRect();
      for (const sib of parent.children) {
        if (sib === el) continue;
        if (!/^(path|rect|polygon|circle|ellipse)$/i.test(sib.tagName)) continue;
        const sbox = sib.getBoundingClientRect();
        if (Math.abs(sbox.width - box.width) > 4 || Math.abs(sbox.height - box.height) > 4) continue;
        const scs = getComputedStyle(sib);
        const sStroke = parseColor(scs.stroke);
        const sOp = Number.isNaN(parseFloat(scs.strokeOpacity)) ? 1 : parseFloat(scs.strokeOpacity);
        const sw = parseFloat(scs.strokeWidth) || 0;
        const eop = effectiveOpacity(sib, svg);
        const alpha = sStroke && sw > 0 ? sStroke.a * sOp * eop : 0;
        if (alpha > 0.01) {
          return composite({ ...sStroke, a: alpha }, canvasColor);
        }
      }
      return null;
    }

    function findEffectiveBackground(el, svg, canvasColor) {
      // 0. Sequence numbers sit inside the circular #...-sequencenumber SVG marker.
      if (el.classList && el.classList.contains('sequenceNumber')) {
        const markerCircle = svg.querySelector('marker[id*="sequencenumber"] circle');
        if (markerCircle) {
          const mcs = getComputedStyle(markerCircle);
          const mFill = parseColor(mcs.fill);
          if (mFill && mFill.a > 0.05) {
            return composite(mFill, canvasColor);
          }
        }
      }

      // 1. Check CSS background-color on ancestors (for foreignObject HTML labels)
      let cur = el;
      while (cur && cur !== svg && cur.nodeType === 1) {
        const cs = getComputedStyle(cur);
        const bg = parseColor(cs.backgroundColor);
        if (bg && bg.a > 0.05) {
          return composite(bg, canvasColor);
        }
        cur = cur.parentElement;
      }

      // 2. For SVG labels inside a labeled group (node, cluster, note, actor, state, class, edgeLabel),
      //    check the bounding shape in the nearest enclosing <g> or sibling shape that contains the label.
      const rect = el.getBoundingClientRect();
      const cx = rect.left + rect.width / 2;
      const cy = rect.top + rect.height / 2;

      let g = el.closest('g');
      while (g && g !== svg) {
        const shapes = g.querySelectorAll(':scope > rect, :scope > polygon, :scope > path, :scope > circle, :scope > ellipse');
        for (const s of shapes) {
          if (s.contains(el)) continue;
          const sr = s.getBoundingClientRect();
          if (sr.width <= 0 || sr.height <= 0) continue;
          if (cx >= sr.left - 2 && cx <= sr.right + 2 && cy >= sr.top - 2 && cy <= sr.bottom + 2) {
            const scs = getComputedStyle(s);
            const fill = parseColor(scs.fill);
            const fop = parseFloat(scs.fillOpacity);
            const op = effectiveOpacity(s, svg);
            const a = (fill ? fill.a : 0) * (Number.isNaN(fop) ? 1 : fop) * op;
            if (fill && a > 0.05) {
              return composite({ ...fill, a }, canvasColor);
            }
          }
        }
        g = g.parentElement ? g.parentElement.closest('g') : null;
      }

      // 3. Fallback: check any filled shape in the SVG visually behind the label center
      const allShapes = Array.from(svg.querySelectorAll('rect, polygon, path, circle, ellipse'));
      for (let i = allShapes.length - 1; i >= 0; i--) {
        const s = allShapes[i];
        if (s.closest('defs, clipPath, mask, pattern, marker')) continue;
        const sr = s.getBoundingClientRect();
        if (sr.width <= 0 || sr.height <= 0) continue;
        if (cx >= sr.left && cx <= sr.right && cy >= sr.top && cy <= sr.bottom) {
          const scs = getComputedStyle(s);
          const fill = parseColor(scs.fill);
          const fop = parseFloat(scs.fillOpacity);
          const op = effectiveOpacity(s, svg);
          const a = (fill ? fill.a : 0) * (Number.isNaN(fop) ? 1 : fop) * op;
          if (fill && a > 0.05) {
            return composite({ ...fill, a }, canvasColor);
          }
        }
      }

      return canvasColor;
    }

    const figures = Array.from(document.querySelectorAll('figure.diagram'));
    let shapesChecked = 0;
    let labelsChecked = 0;
    const violations = [];

    figures.forEach((fig, figIdx) => {
      const svg = fig.querySelector('svg');
      if (!svg) return;

      const figBg = parseColor(getComputedStyle(fig).backgroundColor) || { r: 13, g: 13, b: 17, a: 1 };
      const canvasColor = figBg.a > 0 ? composite(figBg, { r: 13, g: 13, b: 17, a: 1 }) : { r: 13, g: 13, b: 17, a: 1 };

      // 1. Check all visible graphical shapes (WCAG 2.2 SC 1.4.11 & Technique G209)
      const shapes = svg.querySelectorAll('rect, polygon, path, circle, ellipse, line, polyline');
      for (const el of shapes) {
        if (el.closest('defs, clipPath, mask, pattern, marker')) continue;
        const box = el.getBoundingClientRect();
        if (box.width <= 0 && box.height <= 0) continue;

        const op = effectiveOpacity(el, svg);
        if (op <= 0.01) continue;

        const tag = el.tagName.toLowerCase();
        const isLineOnly = tag === 'line' || tag === 'polyline';

        const cs = getComputedStyle(el);
        const rawFill = isLineOnly ? null : parseColor(cs.fill);
        const rawStroke = parseColor(cs.stroke);
        const fillOpacity = Number.isNaN(parseFloat(cs.fillOpacity)) ? 1 : parseFloat(cs.fillOpacity);
        const strokeOpacity = Number.isNaN(parseFloat(cs.strokeOpacity)) ? 1 : parseFloat(cs.strokeOpacity);
        const strokeWidth = parseFloat(cs.strokeWidth) || 0;

        const fillAlpha = rawFill ? rawFill.a * fillOpacity * op : 0;
        const strokeAlpha = rawStroke && strokeWidth > 0 ? rawStroke.a * strokeOpacity * op : 0;

        const hasVisibleFill = fillAlpha > 0.01;
        const hasVisibleStroke = strokeAlpha > 0.01;

        if (!hasVisibleFill && !hasVisibleStroke) continue;
        if (!hasVisibleStroke && isEdgeLabelBackdrop(el)) continue;

        shapesChecked++;

        const compositedFill = hasVisibleFill ? composite({ ...rawFill, a: fillAlpha }, canvasColor) : null;
        const compositedStroke = hasVisibleStroke ? composite({ ...rawStroke, a: strokeAlpha }, canvasColor) : null;

        if (hasVisibleStroke) {
          const vsCanvas = contrastRatio(compositedStroke, canvasColor);
          if (vsCanvas < GRAPHICAL_MIN) {
            violations.push({
              diagramIndex: figIdx + 1,
              criterion: '1.4.11',
              kind: 'stroke-vs-canvas',
              element: describeEl(el),
              fg: toHex(compositedStroke),
              bg: toHex(canvasColor),
              ratio: Number(vsCanvas.toFixed(2)),
              required: GRAPHICAL_MIN,
            });
          }
          if (hasVisibleFill && !sameColor(compositedStroke, compositedFill)) {
            // Technique G209: border separating interior fill from canvas must contrast with interior fill too.
            // (Solid filled shapes where stroke === fill, like circle.state-start, are verified against canvas above.)
            const vsFill = contrastRatio(compositedStroke, compositedFill);
            if (vsFill < GRAPHICAL_MIN) {
              violations.push({
                diagramIndex: figIdx + 1,
                criterion: '1.4.11',
                kind: 'stroke-vs-fill',
                element: describeEl(el),
                fg: toHex(compositedStroke),
                bg: toHex(compositedFill),
                ratio: Number(vsFill.toFixed(2)),
                required: GRAPHICAL_MIN,
              });
            }
          }
        } else if (hasVisibleFill) {
          // If a sibling path in the same group supplies the container border (Mermaid v11 split fill+stroke),
          // verify that sibling border contrasts with this fill (G209); otherwise this is a borderless filled
          // graphical object that must contrast directly against the canvas.
          const siblingStroke = hasSiblingStroke(el, svg, canvasColor);
          if (siblingStroke && !sameColor(siblingStroke, compositedFill)) {
            const vsFill = contrastRatio(siblingStroke, compositedFill);
            if (vsFill < GRAPHICAL_MIN) {
              violations.push({
                diagramIndex: figIdx + 1,
                criterion: '1.4.11',
                kind: 'sibling-stroke-vs-fill',
                element: describeEl(el),
                fg: toHex(siblingStroke),
                bg: toHex(compositedFill),
                ratio: Number(vsFill.toFixed(2)),
                required: GRAPHICAL_MIN,
              });
            }
          } else {
            const vsCanvas = contrastRatio(compositedFill, canvasColor);
            if (vsCanvas < GRAPHICAL_MIN) {
              violations.push({
                diagramIndex: figIdx + 1,
                criterion: '1.4.11',
                kind: 'fill-vs-canvas',
                element: describeEl(el),
                fg: toHex(compositedFill),
                bg: toHex(canvasColor),
                ratio: Number(vsCanvas.toFixed(2)),
                required: GRAPHICAL_MIN,
              });
            }
          }
        }
      }

      // 2. Check all visible text labels (WCAG 2.2 SC 1.4.3)
      // 2a. Native SVG <text> elements (checking <tspan> children when present, since Mermaid styles text.actor > tspan)
      const svgTexts = svg.querySelectorAll('text');
      for (const textEl of svgTexts) {
        if (textEl.closest('defs, clipPath, mask, pattern, marker')) continue;
        const tspans = Array.from(textEl.querySelectorAll('tspan')).filter((t) => (t.textContent || '').trim());
        const targets = tspans.length ? tspans : [textEl];
        for (const el of targets) {
          const txt = (el.textContent || '').trim();
          if (!txt) continue;
          const box = el.getBoundingClientRect();
          if (box.width <= 0 || box.height <= 0) continue;
          const op = effectiveOpacity(el, svg);
          if (op <= 0.01) continue;

          const cs = getComputedStyle(el);
          const rawFill = parseColor(cs.fill);
          const fillOpacity = Number.isNaN(parseFloat(cs.fillOpacity)) ? 1 : parseFloat(cs.fillOpacity);
          if (!rawFill) continue;

          const bg = findEffectiveBackground(textEl, svg, canvasColor);
          const fg = composite({ ...rawFill, a: rawFill.a * fillOpacity * op }, bg);
          const ratio = contrastRatio(fg, bg);
          labelsChecked++;

          if (ratio < TEXT_MIN) {
            violations.push({
              diagramIndex: figIdx + 1,
              criterion: '1.4.3',
              kind: 'svg-text',
              element: describeEl(el),
              text: txt.slice(0, 60),
              fg: toHex(fg),
              bg: toHex(bg),
              ratio: Number(ratio.toFixed(2)),
              required: TEXT_MIN,
            });
          }
        }
      }

      // 2b. <foreignObject> HTML text leaf elements
      const foreignObjects = svg.querySelectorAll('foreignObject');
      for (const fo of foreignObjects) {
        if (fo.closest('defs, clipPath, mask, pattern, marker')) continue;
        const op = effectiveOpacity(fo, svg);
        if (op <= 0.01) continue;

        const walker = document.createTreeWalker(fo, NodeFilter.SHOW_TEXT);
        const seenParents = new Set();
        let node;
        while ((node = walker.nextNode())) {
          const txt = (node.nodeValue || '').trim();
          if (!txt) continue;
          const parent = node.parentElement;
          if (!parent || seenParents.has(parent)) continue;
          seenParents.add(parent);

          const box = parent.getBoundingClientRect();
          if (box.width <= 0 || box.height <= 0) continue;
          const pop = effectiveOpacity(parent, svg);
          if (pop <= 0.01) continue;

          const cs = getComputedStyle(parent);
          const rawColor = parseColor(cs.color);
          if (!rawColor) continue;

          const bg = findEffectiveBackground(parent, svg, canvasColor);
          const fg = composite({ ...rawColor, a: rawColor.a * pop }, bg);
          const ratio = contrastRatio(fg, bg);
          labelsChecked++;

          if (ratio < TEXT_MIN) {
            violations.push({
              diagramIndex: figIdx + 1,
              criterion: '1.4.3',
              kind: 'html-label',
              element: describeEl(parent),
              text: txt.slice(0, 60),
              fg: toHex(fg),
              bg: toHex(bg),
              ratio: Number(ratio.toFixed(2)),
              required: TEXT_MIN,
            });
          }
        }
      }
    });

    return { shapesChecked, labelsChecked, violations };
  });

  page.off('console', onError);
  return { pageFile, diagramCount, ...result, consoleErrors };
}

async function main() {
  const args = process.argv.slice(2);
  const pages = discoverPages(args);
  if (!pages.length) {
    console.error('No Mermaid pages found to check.');
    process.exit(1);
  }

  const { server, baseUrl } = await startStaticServer(SITE_DIR);
  let browser;
  try {
    browser = await launchBrowser();
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await context.newPage();

    let totalDiagrams = 0;
    let totalShapes = 0;
    let totalLabels = 0;
    let totalViolations = 0;

    for (const pageFile of pages) {
      const res = await auditPage(page, baseUrl, pageFile);
      totalDiagrams += res.diagramCount;
      totalShapes += res.shapesChecked;
      totalLabels += res.labelsChecked;
      totalViolations += res.violations.length;

      const status = res.violations.length === 0 ? 'PASS' : 'FAIL';
      console.log(
        `[${status}] ${pageFile}: ${res.diagramCount} diagrams, ${res.shapesChecked} shapes, ${res.labelsChecked} labels, ${res.violations.length} violations`
      );
      if (res.violations.length > 0) {
        for (const v of res.violations.slice(0, 20)) {
          const textInfo = v.text ? ` text="${v.text}"` : '';
          console.log(
            `  - diagram #${v.diagramIndex} [SC ${v.criterion} ${v.kind}] ${v.element}${textInfo}: ${v.fg} on ${v.bg} = ${v.ratio}:1 (min ${v.required}:1)`
          );
        }
        if (res.violations.length > 20) {
          console.log(`  ... and ${res.violations.length - 20} more violations on ${pageFile}`);
        }
      }
    }

    console.log(
      `\nSummary: ${pages.length} pages, ${totalDiagrams} diagrams, ${totalShapes} shapes, ${totalLabels} labels, ${totalViolations} violations`
    );

    if (totalViolations > 0) {
      process.exitCode = 1;
    }
  } finally {
    if (browser) await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
