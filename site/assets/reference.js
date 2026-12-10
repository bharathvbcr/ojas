(function () {
  // Copy buttons on code blocks.
  document.querySelectorAll('.code .copy').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var code = btn.parentElement.querySelector('code');
      var done = function () { btn.textContent = 'Copied'; setTimeout(function () { btn.textContent = 'Copy'; }, 1500); };
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(code.textContent).then(done, function () {});
      }
    });
  });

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
      window.mermaid.initialize({ startOnLoad: false, theme: 'dark', securityLevel: 'strict', fontFamily: 'Plus Jakarta Sans, system-ui, sans-serif' });
      window.mermaid.run({ nodes: Array.prototype.slice.call(diagrams) }).then(function () {
        document.querySelectorAll('figure.diagram').forEach(function (f) { f.classList.add('drawn'); });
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
