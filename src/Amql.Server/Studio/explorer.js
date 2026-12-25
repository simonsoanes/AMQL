// Explorer (docs/server.md, "Exploring a model"): what a container holds, read by the server from its own files, for a
// served model (/amql/models/{id}/explore) or a container of the store (/amql/containers/{name}/explore). The index,
// components and their layers, objects and edges, adapters, an object's tensors, and a window of a tensor's values
// with statistics over all of them.
import { h, table, num, bytes, message, problem, tile, qs } from './lib.js';

const short = t => typeof t === 'string' ? t.split('.').pop() : t ?? '–';
const value = v => v == null ? '–' : typeof v === 'object' ? JSON.stringify(v) : String(v);
const MaxRows = 256, MaxCols = 64;

export async function explorerView(root, server, base, { signal }) {
  let x;
  try { x = await server.get(base, { signal }); } catch (e) { if (!signal.aborted) root.append(problem(e)); return; }
  const i = x.index ?? {}, tensors = h('div');
  root.append(
    h('div', { class: 'card' }, h('h2', null, 'Index'), h('div', { class: 'tiles' },
      tile('Model', h('span', { class: 'wrap' }, i.model ?? '–')), tile('Hidden size', num(i.hidden_size)), tile('Layers', num(i.num_layers)),
      tile('Authority', i.authority ?? '–', i.derived_from ? `derived from ${i.derived_from}` : null), tile('Representations', num(i.representations)), tile('Payload', bytes(i.payload_bytes))),
      x.path ? h('p', { class: 'muted small wrap' }, `Read from ${x.path} on ${server.label}.`) : ''),
    h('div', { class: 'card' }, h('h2', null, 'Components'), components(x.components ?? [])),
    h('div', { class: 'card' }, h('h2', null, 'Objects'), table(['Object', 'Kind', 'Component', 'Representations', 'Sources', '#Tensors', '#Size', ''], (x.objects ?? []).map(o => [
      h('span', { class: 'wrap' }, h('b', null, o.id)), o.kind ?? '–', o.component ?? '–', h('span', { class: 'wrap' }, (o.representations ?? []).join(', ') || '–'), h('span', { class: 'wrap small' }, (o.sources ?? []).join('; ') || '–'),
      num(o.tensors), bytes(o.bytes), o.tensors ? h('button', { onclick: () => openObject(o.id) }, 'Tensors') : '']), 'No objects.')),
    tensors,
    h('div', { class: 'card' }, h('h2', null, 'Edges'), edges(x.edges ?? [])),
    h('div', { class: 'card' }, h('h2', null, 'Adapters in the container'), adapters(x.adapters ?? [])),
    x.running ? h('div', { class: 'card' }, h('h2', null, 'Adapters it runs'), running(x.running)) : '');

  async function openObject(id) {
    const said = message(), list = h('div', null, h('p', { class: 'muted small' }, 'Reading…')), values = h('div');
    tensors.replaceChildren(h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', { class: 'wrap' }, `Tensors of ${id}`), said), list, values));
    tensors.scrollIntoView({ block: 'start' });
    try {
      const t = await server.get(`${base}/tensors${qs({ object: id })}`, { signal });
      list.replaceChildren(table(['Tensor', 'Type', 'Shape', '#Size', ''], t.tensors.map(n => [h('span', { class: 'wrap' }, n.name), n.dtype, (n.shape ?? []).join(' × ') || 'scalar', bytes(n.bytes),
        h('button', { onclick: () => window_(values, id, n) }, 'Values')]), 'No tensors.'));
    } catch (e) { if (!signal.aborted) list.replaceChildren(problem(e)); }
  }

  function window_(el, object, t) {
    const vector = (t.shape?.length ?? 0) < 2;
    const rows = h('input', { id: 'ex-rows', inputmode: 'numeric', value: vector ? '1' : '16' }), cols = h('input', { id: 'ex-cols', inputmode: 'numeric', value: '16' });
    const go = h('button', { class: 'primary', type: 'submit' }, 'Show'), said = message(), out = h('div');
    const form = h('form', { class: 'row', onsubmit: e => { e.preventDefault(); load(); } }, h('label', { for: 'ex-rows' }, 'Rows'), rows, h('label', { for: 'ex-cols' }, vector ? 'Values a row' : 'Columns'), cols, go, said);
    el.replaceChildren(h('h3', { class: 'wrap' }, t.name), h('p', { class: 'muted small' }, `The first rows and columns, widened to f32 (at most ${MaxRows} × ${MaxCols} here). The statistics are over every value of the tensor.`), form, out);
    async function load() {
      const r = Math.min(MaxRows, Math.max(1, Number(rows.value) || 1)), c = Math.min(MaxCols, Math.max(1, Number(cols.value) || 1));
      rows.value = r; cols.value = c;
      const w = await said.run('Reading…', () => server.get(`${base}/tensor${qs({ object, name: t.name, rows: r, cols: c })}`, { signal }), '');
      if (!w) return;
      const s = w.stats ?? {}, [wr, wc] = w.window?.length === 2 ? w.window : [Math.ceil((w.values?.length ?? 0) / c), c];
      const grid = [];
      for (let y = 0; y < wr; y++) grid.push([String(y), ...Array.from({ length: wc }, (_, k) => { const v = w.values?.[y * wc + k]; return v === undefined ? '' : v === null ? 'NaN/∞' : Number(v).toPrecision(4); })]);
      out.replaceChildren(h('div', { class: 'tiles gap-top' }, tile('Values', num(s.count)), tile('Min', fmt(s.min)), tile('Max', fmt(s.max)), tile('Mean', fmt(s.mean)), tile('Std', fmt(s.std)),
        tile('Not finite', num(s.non_finite)), tile('Shape', (w.shape ?? []).join(' × ') || 'scalar', w.dtype)),
        table(['#', ...Array.from({ length: wc }, (_, k) => '#' + k)], grid, 'No values.'));
    }
    load();
  }
}

const fmt = v => v == null ? '–' : Number(v).toPrecision(5);

function components(list) {
  if (!list.length) return h('p', { class: 'muted' }, 'No components.');
  return list.map(c => h('div', { class: 'gap-top' }, h('h3', { class: 'wrap' }, `${c.id}`, h('span', { class: 'muted small' }, ` ${c.role ?? ''}${c.source ? ' · from ' + c.source : ''}`)),
    h('p', { class: 'small' }, `Hidden size ${num(c.hidden_size)}, ${num(c.num_layers)} layers.`),
    c.layers?.length ? h('details', null, h('summary', null, 'Layers'), table(['#Layer', 'Operator', 'Span', '#Window', 'Position', '#KV heads', '#Head size'], c.layers.map((l, k) => [
      String(k), l.operator ?? '–', l.span ?? '–', l.window == null ? '–' : num(l.window), short(l.position), num(l.kv_heads), num(l.head_dim)]), '')) : ''));
}

function edges(list) {
  if (!list.length) return h('p', { class: 'muted' }, 'No edges.');
  const keys = [...new Set(list.flatMap(e => Object.keys(e)))];
  return table(keys.map(k => k.replace(/_/g, ' ')), list.map(e => keys.map(k => h('span', { class: 'wrap' }, value(e[k])))), '');
}

function adapters(list) {
  if (!list.length) return h('p', { class: 'muted' }, 'The container carries no adapters.');
  return table(['Adapter', 'Kind', '#Files', '#Size', 'Program', 'Tokenizer'], list.map(a => [h('span', { class: 'wrap' }, h('b', null, a.name ?? '–')), a.kind ?? '–',
    num(Array.isArray(a.files) ? a.files.length : a.files), bytes(a.bytes), h('span', { class: 'wrap small' }, [a.program, a.form, a.output_kinds?.join?.(', ')].filter(Boolean).join(' · ') || '–'),
    a.tokenizer_matches == null ? '–' : a.tokenizer_matches ? 'matches' : h('span', { class: 'bad' }, 'another tokenizer')]), '');
}

function running(r) {
  const rows = [...(r.entail ?? []).map(a => ['Entail', a]), ...(r.lora ?? []).map(a => ['LoRA', a])];
  return h('div', null, r.fingerprint ? h('p', { class: 'muted small wrap' }, `State fingerprint ${r.fingerprint}.`) : '',
    rows.length ? table(['Adapter', 'Kind', '#Weight', 'Described'], rows.map(([k, a]) => [h('span', { class: 'wrap' }, h('b', null, a.name ?? '–')), k, a.weight == null ? '–' : num(a.weight, 3),
      h('span', { class: 'wrap small' }, a.config ? Object.entries(a.config).filter(([, v]) => typeof v !== 'object').slice(0, 6).map(([k2, v]) => `${k2} ${v}`).join(', ') : [a.program, a.form].filter(Boolean).join(' · ') || '–')]), '')
      : h('p', { class: 'muted' }, 'It runs no adapters.'));
}
