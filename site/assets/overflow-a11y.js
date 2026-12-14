(function (global) {
  'use strict';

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

  function init(options) {
    var opts = options || {};
    var selector = opts.selector || '';
    var candidates = selector ? Array.prototype.slice.call(document.querySelectorAll(selector)) : [];
    var managed = typeof WeakMap === 'function' ? new WeakMap() : null;

    function getState(el) {
      if (managed) {
        var st = managed.get(el);
        if (!st) {
          st = {
            addedTabindex: false,
            addedRole: false,
            addedLabel: false,
            baseLabel: '',
            blurBound: false
          };
          managed.set(el, st);
        }
        return st;
      }
      if (!el._ojasOverflowState) {
        el._ojasOverflowState = {
          addedTabindex: false,
          addedRole: false,
          addedLabel: false,
          baseLabel: '',
          blurBound: false
        };
      }
      return el._ojasOverflowState;
    }

    function isFigure(el) {
      return el && el.tagName === 'FIGURE';
    }

    function syncElementState(el, fromBlur) {
      var st = getState(el);
      var hiddenInDetails = typeof el.closest === 'function' && !!el.closest('details:not([open])');
      var overflowing = !hiddenInDetails && el.clientWidth > 0 && el.scrollWidth > el.clientWidth + 1;
      var figure = isFigure(el);

      if (overflowing) {
        if (!el.hasAttribute('tabindex')) {
          el.setAttribute('tabindex', '0');
          st.addedTabindex = true;
        }
        if (!figure) {
          if (!el.hasAttribute('role')) {
            el.setAttribute('role', 'region');
            st.addedRole = true;
          }
          if (st.addedLabel || (!el.hasAttribute('aria-label') && !el.hasAttribute('aria-labelledby'))) {
            st.baseLabel = deriveOverflowLabel(el);
            st.addedLabel = true;
          }
        }
        if (!st.blurBound) {
          st.blurBound = true;
          el.addEventListener('blur', function () { syncAll(el); });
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
        st.baseLabel = '';
      }
    }

    function deduplicateRegionLabels() {
      var managedRegions = [];
      var counts = Object.create(null);

      // Account for any non-managed regions with explicit aria-label so managed
      // labels do not collide with static regions on the page.
      var allRegions = document.querySelectorAll('[role="region"][aria-label]');
      for (var r = 0; r < allRegions.length; r++) {
        var reg = allRegions[r];
        var regState = managed ? managed.get(reg) : reg._ojasOverflowState;
        if (regState && regState.addedLabel) continue;
        var staticLabel = cleanText(reg.getAttribute('aria-label')).toLowerCase();
        if (staticLabel) {
          counts[staticLabel] = (counts[staticLabel] || 0) + 1;
        }
      }

      for (var i = 0; i < candidates.length; i++) {
        var el = candidates[i];
        var st = getState(el);
        if (!st.addedLabel || el.getAttribute('role') !== 'region') continue;
        var base = st.baseLabel || deriveOverflowLabel(el);
        st.baseLabel = base;
        var key = base.toLowerCase();
        counts[key] = (counts[key] || 0) + 1;
        managedRegions.push({ el: el, base: base, key: key });
      }

      var seen = Object.create(null);
      for (var j = 0; j < managedRegions.length; j++) {
        var item = managedRegions[j];
        if (counts[item.key] > 1) {
          seen[item.key] = (seen[item.key] || 0) + 1;
          item.el.setAttribute('aria-label', item.base + ' (' + seen[item.key] + ')');
        } else {
          item.el.setAttribute('aria-label', item.base);
        }
      }
    }

    var rafId = 0;
    function syncAll(blurredEl) {
      rafId = 0;
      for (var i = 0; i < candidates.length; i++) {
        syncElementState(candidates[i], candidates[i] === blurredEl);
      }
      deduplicateRegionLabels();
    }

    function scheduleSync() {
      if (typeof global.requestAnimationFrame === 'function') {
        if (!rafId) rafId = global.requestAnimationFrame(function () { syncAll(null); });
      } else {
        syncAll(null);
      }
    }

    if (candidates.length) {
      syncAll(null);
      if ('ResizeObserver' in global) {
        var ro = new global.ResizeObserver(function () {
          scheduleSync();
        });
        for (var i = 0; i < candidates.length; i++) {
          ro.observe(candidates[i]);
        }
      }
      global.addEventListener('resize', scheduleSync, { passive: true });
      global.addEventListener('load', function () { syncAll(null); });
      if (document.fonts && document.fonts.ready) {
        document.fonts.ready.then(function () { syncAll(null); }, function () {});
      }
      if (opts.detailsSelector) {
        var details = document.querySelectorAll(opts.detailsSelector);
        for (var d = 0; d < details.length; d++) {
          details[d].addEventListener('toggle', scheduleSync);
        }
      }
    }

    return {
      syncAll: function () { syncAll(null); },
      scheduleSync: scheduleSync
    };
  }

  global.OjasOverflowA11y = {
    deriveOverflowLabel: deriveOverflowLabel,
    init: init
  };
})(window);
