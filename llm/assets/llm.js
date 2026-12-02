/* =========================================================
   LLM — Belajar Bertahap · helper bersama
   - sidebar aktif mengikuti scroll
   - toggle menu di layar kecil
   - helper kecil untuk visualisasi (softmax, bar chart)
   ========================================================= */
(function () {
  // Sidebar: tandai link aktif sesuai section yang sedang terlihat
  const links = Array.from(document.querySelectorAll('.sb-link[href^="#"]'));
  const targets = links
    .map(a => document.querySelector(a.getAttribute('href')))
    .filter(Boolean);
  if (targets.length && 'IntersectionObserver' in window) {
    const obs = new IntersectionObserver(entries => {
      entries.forEach(e => {
        if (!e.isIntersecting) return;
        links.forEach(a => a.classList.toggle('active', a.getAttribute('href') === '#' + e.target.id));
      });
    }, { rootMargin: '-35% 0px -60% 0px' });
    targets.forEach(t => obs.observe(t));
  }

  // Menu mobile
  const toggle = document.querySelector('.menu-toggle');
  const sidebar = document.querySelector('.sidebar');
  if (toggle && sidebar) {
    toggle.addEventListener('click', () => sidebar.classList.toggle('open'));
    sidebar.addEventListener('click', e => { if (e.target.closest('a')) sidebar.classList.remove('open'); });
  }
})();

window.LLM = {
  reducedMotion: window.matchMedia('(prefers-reduced-motion: reduce)').matches,

  softmax(logits, temperature = 1) {
    const t = Math.max(temperature, 1e-6);
    const scaled = logits.map(l => l / t);
    const m = Math.max(...scaled);
    const ex = scaled.map(s => Math.exp(s - m));
    const sum = ex.reduce((a, b) => a + b, 0);
    return ex.map(e => e / sum);
  },

  // Render / update bar chart horizontal.
  // items: [{label, p, cls}]  (p = 0..1)
  renderBars(container, items) {
    if (container.children.length !== items.length) {
      container.innerHTML = items.map(() =>
        '<div class="bar-row"><span class="lbl"></span><div class="track"><div class="fill" style="width:0"></div></div><span class="pct"></span></div>'
      ).join('');
    }
    const max = Math.max(...items.map(i => i.p), 1e-9);
    items.forEach((it, i) => {
      const row = container.children[i];
      row.className = 'bar-row' + (it.cls ? ' ' + it.cls : '');
      row.querySelector('.lbl').textContent = it.label;
      row.querySelector('.fill').style.width = (it.p / max * 100).toFixed(1) + '%';
      row.querySelector('.pct').textContent = (it.p * 100).toFixed(1) + '%';
    });
  },

  sample(probs) {
    let r = Math.random(), acc = 0;
    for (let i = 0; i < probs.length; i++) { acc += probs[i]; if (r <= acc) return i; }
    return probs.length - 1;
  },

  sleep(ms) { return new Promise(r => setTimeout(r, ms)); },

  // Render ikon Lucide (<i data-lucide="nama">). Panggil lagi setelah menyisipkan HTML baru.
  icons() { if (window.lucide) window.lucide.createIcons({ attrs: { 'aria-hidden': 'true' } }); }
};

LLM.icons();
