// Charts as inline SVG, from numbers only.
import { h } from './lib.js';

const NS = 'http://www.w3.org/2000/svg';
function s(tag, attrs, ...children) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs ?? {})) el.setAttribute(k, v);
  el.append(...children);
  return el;
}

/** One bar a minute. max is shared by every row of a table, so the rows compare. */
export function requestBars(values, max) {
  const total = values.reduce((a, b) => a + (b ?? 0), 0), peak = Math.max(0, ...values.map(v => v ?? 0)), n = values.length;
  const title = `${total} requests in the last hour, at most ${peak} a minute`;
  const svg = s('svg', { class: 'bars', viewBox: `0 0 ${n * 3} 28`, preserveAspectRatio: 'none', role: 'img', 'aria-label': title }, Object.assign(s('title'), { textContent: title }),
    s('line', { x1: 0, x2: n * 3, y1: 27.5, y2: 27.5 }));
  values.forEach((v, i) => { if (v > 0) { const height = Math.max(1.5, 26 * v / Math.max(1, max)); svg.append(s('rect', { x: i * 3, y: 27 - height, width: 2.2, height })); } });
  return svg;
}

/** A share in use: green below half, amber to 85 %, red above. */
export function meter(value, plain) {
  if (value == null) return h('span', { class: 'muted' }, '–');
  const p = Math.min(100, Math.max(0, value)), bar = h('i');
  bar.style.width = p + '%';
  return h('span', { class: 'state-meter' }, h('span', { class: 'meter ' + (plain ? 'plain' : p >= 85 ? 'bad' : p >= 50 ? 'warn' : '') }, bar), Math.round(p) + '%');
}

/** A line over time, with the value under the pointer. show(values) draws it again; at(i) says when a point was; end names the last. */
export function lineChart({ max, format, at, end = 'now' }) {
  const W = 300, H = 100, path = s('path'), cursor = s('line', { class: 'at', y1: 0, y2: H, visibility: 'hidden' });
  const read = h('span', { class: 'read' }), left = h('span'), right = h('span');
  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: 'none', role: 'img' }, s('line', { x1: 0, x2: W, y1: H - .5, y2: H - .5 }), path, cursor);
  const el = h('div', { class: 'chart' }, read, svg, h('div', { class: 'ends' }, left, right));
  let values = [], hover = null;
  const x = i => values.length < 2 ? W : i * W / (values.length - 1);
  function draw() {
    const top = max ?? Math.max(1, ...values.map(v => v ?? 0)) * 1.08;
    let d = '', pen = false;
    values.forEach((v, i) => { if (v == null) { pen = false; return; } d += `${pen ? 'L' : 'M'}${x(i).toFixed(1)} ${(H - 1 - (H - 3) * Math.min(v, top) / top).toFixed(1)}`; pen = true; });
    path.setAttribute('d', d);
    const last = values.length - 1, i = hover == null ? last : Math.min(hover, last);
    cursor.setAttribute('visibility', hover == null || last < 0 ? 'hidden' : 'visible');
    if (last >= 0) { cursor.setAttribute('x1', x(i)); cursor.setAttribute('x2', x(i)); }
    read.textContent = last < 0 ? '' : (hover == null ? '' : at(i, values.length) + ': ') + (values[i] == null ? '–' : format(values[i]));
    left.textContent = values.length > 1 ? at(0, values.length) : ''; right.textContent = values.length ? end : '';
    svg.setAttribute('aria-label', read.textContent);
  }
  svg.addEventListener('pointermove', e => { const r = svg.getBoundingClientRect(); hover = Math.round((e.clientX - r.left) / r.width * Math.max(0, values.length - 1)); draw(); });
  svg.addEventListener('pointerleave', () => { hover = null; draw(); });
  el.show = v => { values = v; draw(); };
  return el;
}
