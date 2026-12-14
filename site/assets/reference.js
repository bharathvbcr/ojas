(function () {
  // Copy buttons on code blocks.
  var copyButtons = document.querySelectorAll('.code .copy');
  if (copyButtons.length) {
    var status = null;
    if (document.body) {
      status = document.createElement('div');
      status.className = 'sr-only';
      status.setAttribute('role', 'status');
      status.setAttribute('aria-live', 'polite');
      status.setAttribute('aria-atomic', 'true');
      document.body.appendChild(status);
    }
    var announceTimer = null;
    var announce = function (msg) {
      if (!status) return;
      if (announceTimer) {
        clearTimeout(announceTimer);
        announceTimer = null;
      }
      if (status.textContent) {
        status.textContent = '';
        announceTimer = setTimeout(function () {
          status.textContent = msg;
          announceTimer = null;
        }, 20);
      } else {
        status.textContent = msg;
      }
    };
    copyButtons.forEach(function (btn) {
      var resetTimer = null;
      var reset = function () {
        btn.textContent = 'Copy';
        btn.setAttribute('aria-label', 'Copy code');
        resetTimer = null;
      };
      var done = function () {
        if (resetTimer) clearTimeout(resetTimer);
        btn.textContent = 'Copied';
        btn.setAttribute('aria-label', 'Code copied');
        announce('Code copied to clipboard');
        resetTimer = setTimeout(reset, 1500);
      };
      var fail = function () {
        if (resetTimer) {
          clearTimeout(resetTimer);
          reset();
        }
        announce('Copy failed. Select the code and copy it manually.');
      };
      btn.addEventListener('click', function () {
        var code = btn.parentElement && btn.parentElement.querySelector('code');
        if (code && navigator.clipboard && typeof navigator.clipboard.writeText === 'function' && window.isSecureContext) {
          try {
            var p = navigator.clipboard.writeText(code.textContent);
            if (p && typeof p.then === 'function') {
              p.then(done, fail);
            } else {
              done();
            }
          } catch (e) {
            fail();
          }
        } else {
          fail();
        }
      });
    });
  }

  // Keyboard focusability for horizontally overflowing regions.
  var overflowSelector = '.prose-ojas .table-wrap, .prose-ojas .code pre, .prose-ojas details pre, .prose-ojas figure.diagram';
  var overflowCandidates = Array.prototype.slice.call(document.querySelectorAll(overflowSelector));
  var overflowManaged = typeof WeakMap === 'function' ? new WeakMap() : null;

  function cleanText(s) {
    return String(s || '').replace(/\s+/g, ' ').trim();
  }

  function headingText(h) {
    if (!h) return '';
    var clone = h.cloneNode(true);
    var anchors = clone.querySelectorAll('.anchor');
    for (var i = 0; i < anchors.length; i++) {
      if (anchors[i].parentNode) anchors[i].parentNode.removeChild(anchors[i]);
    }
    return cleanText(clone.textContent);
  }

  function deriveOverflowLabel(el) {
    var caption = el.querySelector('caption');
    if (caption) {
      var capText = cleanText(caption.textContent);
      if (capText) return capText;
    }
    var parent = el.parentElement;
    if (parent) {
      var codeLang = parent.querySelector('.code-lang');
      if (codeLang && codeLang.parentElement === parent) {
        var lang = cleanText(codeLang.textContent);
        if (lang) return lang + ' code';
      }
    }
    var ownHeading = el.querySelector('h1, h2, h3, h4, h5, h6');
    if (ownHeading) {
      var ownText = headingText(ownHeading);
      if (ownText) return ownText;
    }
    var cur = el;
    while (cur && cur !== document.body) {
      var prev = cur.previousElementSibling;
      while (prev) {
        if (/^H[1-6]$/.test(prev.tagName)) {
          var prevText = headingText(prev);
          if (prevText) return prevText;
        }
        var nested = prev.querySelectorAll('h1, h2, h3, h4, h5, h6');
        if (nested.length) {
          var nestedText = headingText(nested[nested.length - 1]);
          if (nestedText) return nestedText;
        }
        prev = prev.previousElementSibling;
      }
      if (/^(MAIN|ARTICLE|SECTION)$/.test(cur.tagName)) break;
      cur = cur.parentElement;
    }
    if (el.classList && el.classList.contains('diagram')) return 'Scrollable diagram';
    if (el.tagName === 'PRE' || el.querySelector('pre')) return 'Scrollable code';
    if ((el.classList && el.classList.contains('table-wrap')) || el.querySelector('table')) return 'Scrollable table';
    return 'Scrollable content';
  }

  function getOverflowState(el) {
    if (overflowManaged) {
      var st = overflowManaged.get(el);
      if (!st) {
        st = { addedTabindex: false, addedRole: false, addedLabel: false, blurBound: false };
        overflowManaged.set(el, st);
      }
      return st;
    }
    if (!el._ojasOverflowState) {
      el._ojasOverflowState = { addedTabindex: false, addedRole: false, addedLabel: false, blurBound: false };
    }
    return el._ojasOverflowState;
  }

  function syncOverflowElement(el, fromBlur) {
    var st = getOverflowState(el);
    var hiddenInDetails = typeof el.closest === 'function' && !!el.closest('details:not([open])');
    var overflowing = !hiddenInDetails && el.clientWidth > 0 && el.scrollWidth > el.clientWidth + 1;
    if (overflowing) {
      if (!el.hasAttribute('tabindex')) {
        el.setAttribute('tabindex', '0');
        st.addedTabindex = true;
      }
      if (!el.hasAttribute('role')) {
        el.setAttribute('role', 'region');
        st.addedRole = true;
      }
      if (!el.hasAttribute('aria-label') && !el.hasAttribute('aria-labelledby')) {
        el.setAttribute('aria-label', deriveOverflowLabel(el));
        st.addedLabel = true;
      }
      if (!st.blurBound) {
        st.blurBound = true;
        el.addEventListener('blur', function () { syncOverflowElement(el, true); });
      }
      return;
    }
    if (!fromBlur && document.activeElement === el) {
      return;
    }
    if (st.addedTabindex) {
      el.removeAttribute('tabindex');
      st.addedTabindex = false;
    }
    if (st.addedRole) {
      el.removeAttribute('role');
      st.addedRole = false;
    }
    if (st.addedLabel) {
      el.removeAttribute('aria-label');
      st.addedLabel = false;
    }
  }

  var overflowRaf = 0;
  function syncAllOverflow() {
    overflowRaf = 0;
    overflowCandidates.forEach(function (el) { syncOverflowElement(el, false); });
  }
  function scheduleOverflowSync() {
    if (typeof window.requestAnimationFrame === 'function') {
      if (!overflowRaf) overflowRaf = window.requestAnimationFrame(syncAllOverflow);
    } else {
      syncAllOverflow();
    }
  }

  if (overflowCandidates.length) {
    syncAllOverflow();
    if ('ResizeObserver' in window) {
      var overflowRO = new ResizeObserver(function (entries) {
        entries.forEach(function (entry) { syncOverflowElement(entry.target, false); });
      });
      overflowCandidates.forEach(function (el) { overflowRO.observe(el); });
    }
    window.addEventListener('resize', scheduleOverflowSync, { passive: true });
    window.addEventListener('load', syncAllOverflow);
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(syncAllOverflow, function () {});
    }
    document.querySelectorAll('.prose-ojas details').forEach(function (det) {
      det.addEventListener('toggle', scheduleOverflowSync);
    });
  }

  // Mermaid diagrams: loaded from cdnjs only on pages that have one. The pinned
  // version carries its SRI hash; if the script fails, the source text stays visible.
  var diagrams = document.querySelectorAll('pre.mermaid');
  if (diagrams.length) {
    var s = document.createElement('script');
    s.src = 'https://cdnjs.cloudflare.com/ajax/libs/mermaid/11.15.0/mermaid.min.js';
    s.integrity = 'sha512-HH52omhHpZF6RfVnGiQwYgYm4H/ya2xsZYLl5xJ4+tLfX+rN4+8zF7V/H/KLeicPrKZYi1g6iBmVkk2AhXTGlg==';
    s.crossOrigin = 'anonymous';
    s.referrerPolicy = 'no-referrer';
    s.onload = function () {
      if (!window.mermaid) return;
      var rootStyle = getComputedStyle(document.documentElement);
      var tok = function (name, fallback) {
        return rootStyle.getPropertyValue(name).trim() || fallback;
      };
      var canvas = tok('--ojas-diagram-canvas', '#0d0d11');
      var primaryFill = tok('--ojas-diagram-primary-fill', '#1e1e26');
      var secondaryFill = tok('--ojas-diagram-secondary-fill', '#16161d');
      var tertiaryFill = tok('--ojas-diagram-tertiary-fill', '#16161d');
      var border = tok('--ojas-diagram-border', '#94a3b8');
      var clusterBg = tok('--ojas-diagram-cluster-bg', secondaryFill);
      var clusterBorder = tok('--ojas-diagram-cluster-border', border);
      var noteBg = tok('--ojas-diagram-note-bg', '#1e1e26');
      var noteBorder = tok('--ojas-diagram-note-border', '#fbbf24');
      var line = tok('--ojas-diagram-line', '#cbd5e1');
      var text = tok('--ojas-diagram-text', '#f1f5f9');
      var edgeBg = tok('--ojas-diagram-edge-bg', primaryFill);
      var edgeText = tok('--ojas-diagram-edge-text', text);
      window.mermaid.initialize({
        startOnLoad: false,
        theme: 'base',
        securityLevel: 'strict',
        fontFamily: 'Plus Jakarta Sans, system-ui, sans-serif',
        themeVariables: {
          darkMode: true,
          background: canvas,
          mainBkg: primaryFill,
          primaryColor: primaryFill,
          primaryBorderColor: border,
          primaryTextColor: text,
          secondaryColor: secondaryFill,
          secondaryBorderColor: border,
          secondaryTextColor: text,
          tertiaryColor: tertiaryFill,
          tertiaryBorderColor: border,
          tertiaryTextColor: text,
          lineColor: line,
          nodeBorder: border,
          clusterBkg: clusterBg,
          clusterBorder: clusterBorder,
          noteBkgColor: noteBg,
          noteBorderColor: noteBorder,
          noteTextColor: text,
          actorBkg: primaryFill,
          actorBorder: border,
          actorTextColor: text,
          actorLineColor: border,
          signalColor: line,
          signalTextColor: text,
          labelBoxBkgColor: primaryFill,
          labelBoxBorderColor: border,
          labelTextColor: text,
          loopTextColor: text,
          activationBkgColor: primaryFill,
          activationBorderColor: border,
          sequenceNumberColor: canvas,
          edgeLabelBackground: edgeBg,
          textColor: text,
          titleColor: text,
          classText: text
        },
        themeCSS:
          '.edgeLabel .labelBkg, .edgeLabel span.edgeLabel, .edgeLabel p { background-color: ' + edgeBg + '; color: ' + edgeText + '; } ' +
          '.edgeLabel rect { fill: ' + edgeBg + '; opacity: 1; } ' +
          '.cluster rect { fill: ' + clusterBg + '; stroke: ' + clusterBorder + '; stroke-opacity: 1; stroke-width: 1.5px; } ' +
          'rect.note { fill: ' + noteBg + '; stroke: ' + noteBorder + '; stroke-opacity: 1; stroke-width: 1.5px; }'
      });
      window.mermaid.run({ nodes: Array.prototype.slice.call(diagrams) }).then(function () {
        document.querySelectorAll('figure.diagram').forEach(function (f) {
          f.classList.add('drawn');
          var svg = f.querySelector('svg');
          if (!svg) return;
          var caption = f.querySelector('figcaption');
          var label = caption ? caption.textContent.trim() : '';
          var titleEl = svg.querySelector('title');
          var descEl = svg.querySelector('desc');
          if (!svg.getAttribute('aria-labelledby')) {
            if (titleEl && titleEl.id) {
              svg.setAttribute('aria-labelledby', titleEl.id);
            } else if (caption && caption.id) {
              svg.setAttribute('aria-labelledby', caption.id);
            } else if (label) {
              svg.setAttribute('aria-label', label);
            }
          }
          if (!svg.getAttribute('aria-describedby')) {
            if (descEl && descEl.id) {
              svg.setAttribute('aria-describedby', descEl.id);
            } else if (!svg.getAttribute('aria-label') && label) {
              svg.setAttribute('aria-label', label);
            }
          }
        });
        syncAllOverflow();
        scheduleOverflowSync();
      }).catch(function () {});
    };
    document.head.appendChild(s);
  }

  // Sidebar: open on wide screens, collapsed on phones.
  var side = document.querySelector('.ref-side details');
  if (side && window.matchMedia('(max-width: 1023px)').matches) side.removeAttribute('open');

  // Mobile site navigation drawer (mirrors ojas.js behavior at the sm breakpoint).
  var menuBtn = document.getElementById('menuBtn');
  var mobileNav = document.getElementById('mobileNav');
  if (menuBtn && mobileNav) {
    var menuIconOpen = document.getElementById('menuIconOpen');
    var menuIconClose = document.getElementById('menuIconClose');
    var FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]), textarea:not([disabled]), select:not([disabled])';
    var trapRoots = null;
    var focusReturn = null;

    var visibleFocusable = function (root) {
      var found = [];
      if (root.matches && root.matches(FOCUSABLE)) found.push(root);
      root.querySelectorAll(FOCUSABLE).forEach(function (el) { found.push(el); });
      return found.filter(function (el) { return el.getClientRects().length > 0; });
    };

    var onTrapKey = function (e) {
      if (!trapRoots || e.key !== 'Tab') return;
      var list = [];
      trapRoots.forEach(function (root) { list = list.concat(visibleFocusable(root)); });
      if (!list.length) return;
      var first = list[0];
      var last = list[list.length - 1];
      var active = document.activeElement;
      if (e.shiftKey && (active === first || list.indexOf(active) === -1)) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && active === last) {
        e.preventDefault();
        first.focus();
      }
    };

    var beginTrap = function (roots, focusEl) {
      if (!focusReturn || focusReturn === document.body) {
        focusReturn = (document.activeElement && document.activeElement !== document.body) ? document.activeElement : menuBtn;
      }
      trapRoots = roots;
      document.removeEventListener('keydown', onTrapKey);
      document.addEventListener('keydown', onTrapKey);
      var list = [];
      roots.forEach(function (root) { list = list.concat(visibleFocusable(root)); });
      var target = focusEl || list[0];
      if (target) target.focus();
    };

    var endTrap = function (restore) {
      document.removeEventListener('keydown', onTrapKey);
      trapRoots = null;
      if (!restore) {
        focusReturn = null;
        return;
      }
      var back = focusReturn || menuBtn;
      focusReturn = null;
      if (back && typeof back.focus === 'function') back.focus();
    };

    var setMenuOpen = function (open, restore) {
      if (restore === undefined) restore = true;
      var was = menuBtn.getAttribute('aria-expanded') === 'true';
      mobileNav.classList.toggle('hidden', !open);
      menuBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
      menuBtn.setAttribute('aria-label', open ? 'Close menu' : 'Open menu');
      if (menuIconOpen) menuIconOpen.classList.toggle('hidden', open);
      if (menuIconClose) menuIconClose.classList.toggle('hidden', !open);
      if (open && !was) beginTrap([menuBtn, mobileNav], mobileNav.querySelector('a'));
      if (!open && was) endTrap(restore);
    };

    menuBtn.addEventListener('click', function () {
      setMenuOpen(menuBtn.getAttribute('aria-expanded') !== 'true');
    });
    mobileNav.querySelectorAll('a').forEach(function (link) {
      link.addEventListener('click', function () { setMenuOpen(false, false); });
    });
    window.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && menuBtn.getAttribute('aria-expanded') === 'true') {
        e.preventDefault();
        setMenuOpen(false, true);
      }
    });
    window.addEventListener('resize', function () {
      if (window.matchMedia('(min-width: 640px)').matches) setMenuOpen(false, false);
    });
  }

  // On-page TOC highlight.
  var links = Array.prototype.slice.call(document.querySelectorAll('.ref-toc a'));
  if (links.length && 'IntersectionObserver' in window) {
    var byId = {};
    links.forEach(function (a) { byId[a.getAttribute('href').slice(1)] = a; });
    var obs = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) {
          links.forEach(function (a) { a.classList.remove('active'); });
          if (byId[e.target.id]) byId[e.target.id].classList.add('active');
        }
      });
    }, { rootMargin: '-80px 0px -70% 0px' });
    Object.keys(byId).forEach(function (id) { var el = document.getElementById(id); if (el) obs.observe(el); });
  }

  // Index filter over title, description and section headings.
  var input = document.getElementById('refFilter');
  var data = document.getElementById('refIndex');
  if (input && data) {
    var entries = JSON.parse(data.textContent);
    var count = document.getElementById('refCount');
    var empty = document.getElementById('refEmpty');
    var items = {};
    document.querySelectorAll('[data-slug]').forEach(function (li) { items[li.dataset.slug] = li; });
    var apply = function () {
      var q = input.value.trim().toLowerCase();
      var shown = 0;
      entries.forEach(function (e) {
        var hay = (e.title + ' ' + e.desc + ' ' + e.heads.join(' ')).toLowerCase();
        var ok = !q || q.split(/\s+/).every(function (t) { return hay.indexOf(t) !== -1; });
        items[e.slug].hidden = !ok;
        if (ok) shown++;
      });
      document.querySelectorAll('.ref-cat').forEach(function (s) {
        s.hidden = !s.querySelector('[data-slug]:not([hidden])');
      });
      count.textContent = q ? shown + ' of ' + entries.length + ' pages match' : entries.length + ' pages';
      empty.classList.toggle('hidden', shown !== 0);
    };
    input.addEventListener('input', apply);
    apply();
  }
})();
