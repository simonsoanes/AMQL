// Micromodels (docs/micromodels.md, "Server API"): the list, New micromodel, and one micromodel's page, polled each
// second, over the JSON routes. The live weights are each server's own; versions and promotion repeat on its peers.
import { h, poll, update, table, num, ago, state, message, confirm, problem, peerResults, tile, qs, typing } from '../lib.js';
import { lineChart } from '../charts.js';

const at = k => '/amql/micromodels/' + encodeURIComponent(k);
export const badge = () => h('span', { class: 'badge micro', title: 'A micromodel: a small network that learns while it serves' }, 'Micro');

export default async function (root, ctx) {
  if (ctx.query.get('id')) return one(root, ctx, ctx.query.get('id'));
  const { server, signal } = ctx, can = server.canManage, list = h('div'), said = message();
  root.append(h('h1', null, 'Micromodels'), h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, 'On this server'), said), list), create(server, k => { location.hash = '#micro?id=' + encodeURIComponent(k); }));
  async function refresh() {
    try {
      const r = await server.get('/amql/micromodels', { signal });
      update(list, r.data.map(m => [m.key, m.live?.state, m.live?.observed, m.versions?.length, m.promoted]), () => table(['Micromodel', 'Shape', 'State', '#Observed', '#Versions', 'Promoted'], r.data.map(m => [
        h('div', { class: 'wrap' }, h('a', { href: '#micro?id=' + encodeURIComponent(m.key) }, h('b', null, m.key)), ' ', badge()),
        `${m.features.length} → ${m.outputs?.length ?? '?'} ${m.kind.replace('_', ' ')}`, state(m.live?.state), num(m.live?.observed), num(m.versions?.length), m.promoted ?? '–']),
        'No micromodels yet. Make one below; it is kept in the model store.'));
    } catch (e) { if (!signal.aborted) update(list, { failed: e.message }, () => problem(e)); }
  }
  await poll(signal, 3000, refresh);
}

// ── New micromodel ──────────────────────────────────────────────────────────

function create(server, made) {
  const can = server.canManage, said = message();
  const f = (id, label, input, help) => [h('label', { for: 'mm-' + id }, label), Object.assign(input, { id: 'mm-' + id }), help ? h('div', { class: 'help' }, help) : null];
  const key = h('input', { autocomplete: 'off', placeholder: 'game.npc.dodge' }), features = h('input', { autocomplete: 'off', placeholder: 'dx, dy, speed' }), outputs = h('input', { autocomplete: 'off', placeholder: 'left, right (empty: one output)' });
  const kind = h('select', null, h('option', { value: 'continuous' }, 'Continuous'), h('option', { value: 'binary_gate' }, 'Binary gate'), h('option', { value: 'scores' }, 'Scores'));
  const hidden = h('input', { value: '32', inputmode: 'numeric' }), activation = h('select', null, ['relu', 'tanh', 'sigmoid', 'linear'].map(a => h('option', null, a)));
  const device = h('select', null, h('option', { value: 'auto' }, 'Automatic'), h('option', { value: 'cpu' }, 'CPU'), h('option', { value: 'gpu' }, 'GPU'));
  const threshold = h('input', { value: '0.5', inputmode: 'decimal' }), stale = h('input', { value: '24', inputmode: 'decimal' });
  const lr = h('input', { value: '0.001', inputmode: 'decimal' }), batch = h('input', { value: '32', inputmode: 'numeric' }), replay = h('input', { value: '4096', inputmode: 'numeric' }), steps = h('input', { value: '1', inputmode: 'numeric' }), seed = h('input', { value: '1', inputmode: 'numeric' });
  const grow = h('input', { type: 'checkbox' }), go = h('button', { class: 'primary', disabled: !can }, 'Make it');
  const names = t => t.split(',').map(s => s.trim()).filter(Boolean), number = t => t.trim() === '' ? undefined : Number(t);
  go.addEventListener('click', async () => {
    const body = { key: key.value.trim(), features: names(features.value), kind: kind.value, hidden: names(hidden.value).map(Number), hidden_activation: activation.value, device: device.value,
      max_staleness_hours: number(stale.value), learning: { optimizer: 'adam', learning_rate: number(lr.value), batch_size: number(batch.value), replay_capacity: number(replay.value), steps_per_tick: number(steps.value), seed: number(seed.value) } };
    if (outputs.value.trim()) body.outputs = names(outputs.value);
    if (kind.value === 'binary_gate') body.decision_threshold = number(threshold.value);
    if (grow.checked) body.learning.growth = { high_error: 0.5, max_hidden_layers: 4, neurons: 32, check_every: 200, min_steps_between: 1000, mode: 'preserve' };
    go.disabled = true;
    const r = await said.run(`Making ${body.key || 'it'}…`, () => server.call('POST', '/amql/micromodels', body), m => `${m.key} is made and loaded.`);   // the server checks every field
    go.disabled = !can;
    if (r) made(r.key);
  });
  return h('div', { class: 'card' }, h('h2', null, 'New micromodel'), h('p', { class: 'muted small' }, 'An empty one, made in the model store and loaded. It learns from what it is shown.'),
    h('div', { class: 'form' }, f('key', 'Name', key, 'Letters, digits, ".", "_" and "-".'), f('features', 'Features', features, 'The inputs, in order, separated by commas.'), f('outputs', 'Outputs', outputs),
      f('kind', 'Kind', kind), f('threshold', 'Decision threshold', threshold, 'A binary gate\'s, from 0 to 1.'), f('hidden', 'Hidden layers', hidden, 'Widths, separated by commas.'), f('act', 'Hidden activation', activation),
      f('device', 'Device', device), f('stale', 'Cache for (hours)', stale, 'How long a client may use a cached version.'), f('lr', 'Learning rate', lr), f('batch', 'Batch size', batch), f('replay', 'Replay buffer', replay),
      f('steps', 'Steps a tick', steps), f('seed', 'Seed', seed), f('grow', 'Grow when the error stays high', grow)),
    h('div', { class: 'row gap-top' }, go, said));
}

// ── one micromodel ──────────────────────────────────────────────────────────

async function one(root, { server, signal }, key) {
  const can = server.canManage, said = message(), tiles = h('div', { class: 'tiles' }), versions = h('div'), peers = h('div'), shape = h('p', { class: 'muted small wrap' });
  const losses = lineChart({ format: v => v.toPrecision(4), at: (i, n) => `${n - 1 - i} s ago` });
  const here = h('input', { type: 'checkbox', id: 'mm-here' });
  const act = async (doing, work, done) => { const r = await said.run(doing, work, done); peers.replaceChildren(r?.peers?.length ? peerResults(r.peers) : ''); versions._shown = null; return r; };
  const button = (text, run, cls) => h('button', { class: cls, disabled: !can, onclick: run }, text);
  const p = () => here.checked ? qs({ peers: 'none' }) : '';
  root.append(h('p', { class: 'small' }, h('a', { href: '#micro' }, '← Micromodels')), h('div', { class: 'head' }, h('h1', null, key), badge()), shape,
    h('div', { class: 'card row' }, button('Snapshot', () => act('Freezing a version…', () => server.call('POST', at(key) + '/snapshot' + p(), {}), v => `Version ${v.version} is frozen.`)),
      button('Snapshot and promote', async () => { if (await confirm(`Freeze ${key}'s live weights on ${server.label} and promote them? Clients asking for the promoted version get it${here.checked ? '' : ', on the peers too'}.`, 'Snapshot and promote', false)) act('Freezing and promoting…', () => server.call('POST', at(key) + '/snapshot' + p(), { promote: true }), v => `Version ${v.version} is promoted.`); }),
      button('Checkpoint', () => act('Writing the live weights into the container…', () => server.call('POST', at(key) + '/checkpoint'), 'Written.')),
      button('Sync to peers', () => act('Syncing…', () => server.call('POST', at(key) + '/sync'), r => r.peers?.length ? 'Synced.' : 'This server has no peers.')),
      button('Delete…', async () => { if (await confirm(`Delete ${key} from ${server.label}, its container and every version${here.checked ? '' : ', and from its peers'}? This cannot be undone.`, 'Delete')) { if (await act('Deleting…', () => server.call('DELETE', at(key) + p()), 'Deleted.')) location.hash = '#micro'; } }, 'danger'),
      h('label', { class: 'small' }, here, ' This server only'), said),
    peers, tiles, h('div', { class: 'pair' }, h('div', { class: 'card' }, h('h2', null, 'Loss'), losses), train(server, key)),
    h('div', { class: 'card' }, h('h2', null, 'Versions'), h('p', { class: 'muted small' }, 'Versions and which is promoted are repeated on the peers. The live weights are each server\'s own: Roll back gives the version\'s weights to the live model here and on each peer, and from then on each learns from what it is shown.'), versions),
    teach(server, key, () => d?.schema_hash), tryIt(server, key, () => d));

  let d = null, last = null, lossHistory = [];
  const rate = (now, before, field, s) => before && s > 0 ? Math.max(0, (now.live[field] - before.live[field]) / s) : null;
  async function refresh() {
    try {
      d = await server.get(at(key), { signal });
      const now = performance.now(), s = last ? (now - last.at) / 1000 : 0, L = d.live ?? {};
      shape.textContent = `${d.features.join(', ')} → ${(d.outputs ?? []).join(', ') || 'one output'} · ${d.kind.replace('_', ' ')} · layers ${(L.widths ?? []).join('×')} · ${L.device ?? d.device} · schema ${d.schema_hash}`;
      tiles.replaceChildren(tile('State', state(L.state), L.last_error ? h('span', { class: 'bad' }, L.last_error) : null),
        tile('Ticks', num(L.ticks), last ? `${num(rate(d, last.d, 'ticks', s), 1)} a second` : null), tile('Training steps', num(L.steps), `${num(L.growths)} growths`),
        tile('Observed', num(L.observed), last ? `${num(rate(d, last.d, 'observed', s), 1)} a second` : null), tile('Predictions', num(L.predictions), last ? `${num(rate(d, last.d, 'predictions', s), 1)} a second` : null),
        tile('Replay buffer', num(L.buffered), `of ${num(d.learning?.replay_capacity)}`), tile('Loss', L.loss == null ? '–' : Number(L.loss).toPrecision(4), L.error_ema == null ? null : `average error ${Number(L.error_ema).toPrecision(4)}`),
        tile('Latency', L.latency_us ? `${num(L.latency_us.p50)} µs` : '–', L.latency_us ? `p99 ${num(L.latency_us.p99)} µs over ${num(L.latency_us.samples)}` : null));
      last = { at: now, d };
      lossHistory = [...lossHistory, L.loss ?? null].slice(-300); losses.show(lossHistory);
      update(versions, [d.versions, d.promoted], () => table(['Version', '#Steps', 'Made', 'Identity', ''], [...(d.versions ?? [])].reverse().map(v => [
        h('b', null, String(v.version), v.version === d.promoted ? h('span', { class: 'muted' }, ' promoted') : null), num(v.steps), ago(v.created), h('span', { class: 'mono', title: v.sha256 }, v.sha256.slice(0, 12)),
        h('div', { class: 'row' }, v.version === d.promoted ? null : button('Promote', async () => { if (await confirm(`Promote version ${v.version} of ${key} on ${server.label}${here.checked ? '' : ' and its peers'}? Clients asking for the promoted version get it.`, 'Promote', false)) act('Promoting…', () => server.call('POST', at(key) + '/promote' + p(), { version: v.version }), `Version ${v.version} is promoted.`); }),
          button('Roll back to it', async () => { if (await confirm(`Give ${key}'s live model on ${server.label} the weights of version ${v.version}? What it learnt since is lost unless it was frozen. ${here.checked ? '' : 'Each peer\'s live model takes them too.'}`, 'Roll back')) act('Rolling back…', () => server.call('POST', at(key) + '/rollback' + p(), { version: v.version }), `The live model has version ${v.version}'s weights.`); }))]),
        'No version yet: Snapshot freezes the live weights as one.'));
    } catch (e) { if (!signal.aborted) tiles.replaceChildren(problem(e)); }
  }
  await poll(signal, 1000, refresh);
}

function train(server, key) {
  const ticks = h('input', { id: 'mm-ticks', value: '100', inputmode: 'numeric' }), said = message();
  return h('div', { class: 'card' }, h('h2', null, 'Train'), h('p', { class: 'muted small' }, 'Runs training ticks on what the replay buffer holds.'),
    h('div', { class: 'row' }, h('label', { for: 'mm-ticks' }, 'Ticks'), ticks, h('button', { disabled: !server.canManage, onclick: () => said.run('Training…', () => server.call('POST', at(key) + '/train', { ticks: Number(ticks.value) }), 'Done.') }, 'Train')), said);
}

const parse = (text, what) => {
  const row = text.split(/[,\s]+/).filter(Boolean).map(Number);
  if (!row.length || row.some(x => !Number.isFinite(x))) throw new Error(`Give the ${what} as numbers separated by commas.`);
  return row;
};

function teach(server, key, schema) {
  const rows = h('textarea', { id: 'mm-rows', rows: 4, placeholder: 'features | targets, one row a line, e.g.\n1, 2 | 3' }), said = message();
  const go = h('button', { disabled: !server.canManage }, 'Show it these');
  go.addEventListener('click', () => said.run('Sending…', () => {
    const lines = rows.value.split('\n').map(l => l.trim()).filter(Boolean);
    if (!lines.length) throw new Error('Write a row first.');
    const features = [], targets = [];
    for (const l of lines) { const [x, y] = l.split('|'); if (y === undefined) throw new Error(`"${l}" has no "|" between its features and targets.`); features.push(parse(x, 'features')); targets.push(parse(y, 'targets')); }
    return server.call('POST', at(key) + '/observe', { features, targets, schema_hash: schema() });
  }, r => `Observed ${num(r.observed)} row(s); ${num(r.total)} in all.`));
  return h('div', { class: 'card' }, h('h2', null, 'Teach it'), h('label', { for: 'mm-rows', class: 'muted small' }, 'Rows to observe: the features, "|", then the targets.'), rows, h('div', { class: 'row gap-top' }, go, said));
}

function tryIt(server, key, get) {
  const features = h('input', { id: 'mm-try', autocomplete: 'off', placeholder: 'one row of features, e.g. 1, 2' });
  const version = h('select', { id: 'mm-version' }), out = h('div'), said = message();
  const fill = () => { const d = get(); if (!d || typing(version.parentElement)) return; const want = version.value; version.replaceChildren(h('option', { value: 'live' }, 'The live model'), d.promoted ? h('option', { value: 'promoted' }, `The promoted version (${d.promoted})`) : null, ...(d.versions ?? []).map(v => h('option', { value: String(v.version) }, `Version ${v.version}`))); if ([...version.options].some(o => o.value === want)) version.value = want; };
  version.addEventListener('focus', fill);
  const go = h('button', { class: 'primary' }, 'Predict');
  go.addEventListener('click', async () => {
    const d = get();
    const r = await said.run('Predicting…', () => server.call('POST', at(key) + '/predict', { features: [parse(features.value, 'features')], version: /^\d+$/.test(version.value) ? Number(version.value) : version.value || 'live', schema_hash: d?.schema_hash }), '');
    if (r) out.replaceChildren(table(['Output', '#Value'], r.outputs[0].map((v, i) => [d?.outputs?.[i] ?? `output ${i + 1}`, num(v, 6)]), ''));
  });
  setTimeout(fill, 1500);
  return h('div', { class: 'card' }, h('h2', null, 'Try it'), h('div', { class: 'form' }, h('label', { for: 'mm-try' }, 'Features'), features, h('label', { for: 'mm-version' }, 'With'), version), h('div', { class: 'row gap-top' }, go, said), out);
}
