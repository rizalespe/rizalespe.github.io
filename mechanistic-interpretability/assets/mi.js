/* Helper kecil untuk visualisasi mechanistic interpretability */
window.MI = {
  $: id => document.getElementById(id),
  // angka gaya Indonesia: koma desimal, tanda minus tipografis
  fmt(n, d = 1) {
    const s = Math.abs(n).toFixed(d);
    return (n < 0 && +s !== 0 ? '\u2212' : '') + s.replace('.', ',');
  },
  on(ids, fn) { ids.forEach(i => document.getElementById(i).addEventListener('input', fn)); fn(); },
  line(el, x1, y1, x2, y2) { el.setAttribute('x1', x1); el.setAttribute('y1', y1); el.setAttribute('x2', x2); el.setAttribute('y2', y2); }
};
