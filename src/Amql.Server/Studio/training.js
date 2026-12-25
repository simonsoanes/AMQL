// What the training pages share: the kinds of run a server keeps (docs/remote-training.md, docs/server.md "Training
// runs" and "Adapter build runs", docs/corpus-validation.md "On a remote server"), following a run's log from where it
// was read to, sending files, fetching results with the key in a header, and the loss of a run as a chart.
import { h, qs, num, bytes, ApiError, dialog } from './lib.js';
import { lineChart } from './charts.js';

/** Each kind of run: its routes, how its list is read, and what it can do. */
export const kinds = {
  training: { title: 'Training', base: '/amql/training/runs', list: '/amql/training', rows: r => r.runs ?? [], log: 'train.log.jsonl', pause: true },
  adapter: { title: 'Adapter build', base: '/amql/adapter-runs', list: '/amql/adapter-runs', rows: r => r.data ?? [], log: 'run.log.jsonl' },
  validation: { title: 'Validation', base: '/amql/validation-runs', list: '/amql/validation-runs', rows: r => r.data ?? [], log: 'validate.log.jsonl' },
  persona: { title: 'Persona', base: '/amql/persona-runs', list: '/amql/persona-runs', rows: r => r.data ?? [] },
};

export const runAt = (kind, name) => kinds[kind].base + '/' + encodeURIComponent(name);
export const runLink = (kind, name) => '#run' + qs({ kind, name });
export const going = s => ['starting', 'running', 'pausing', 'stopping'].includes(s);

/** A run's state, coloured: going amber, ended well green, ended badly red. */
export function runState(s) {
  const cls = ['finished', 'done'].includes(s) ? 'good' : going(s) || ['paused', 'baking', 'waiting'].includes(s) ? 'warn' : ['failed', 'interrupted'].includes(s) ? 'bad' : '';
  return h('span', { class: 'state ' + cls }, s ?? 'unknown');
}

/** A name for a new run: the model and the time, in the letters a run's name may hold. */
export const newName = (model, what = '') => `${(model || 'run').replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^[.-]+/, '').slice(0, 36)}${what ? '-' + what : ''}-${new Date().toISOString().slice(0, 16).replace(/[-:]/g, '').replace('T', '-')}`;
export const nameProblem = n => /^[A-Za-z0-9._-]{1,64}$/.test(n) && !n.includes('..') && !n.startsWith('.') ? null : 'A run\'s name is 1 to 64 letters, digits, ".", "_" and "-", not starting with "." and without "..".';

/**
 * Follows a log route (…/log?from=N, bytes, X-Log-Length): each call reads only what was added since the last, and
 * answers the JSON lines that were completed by it. A log that has become shorter is read again from its start.
 */
export function logFollower(server, path) {
  let offset = 0, text = new TextDecoder(), tail = '';
  const follow = async signal => {
    const r = await server.fetch('GET', path + qs({ from: offset }), undefined, { signal });
    const length = Number(r.headers.get('X-Log-Length'));
    const body = new Uint8Array(await r.arrayBuffer());
    let restarted = false;
    if (Number.isFinite(length) && r.headers.has('X-Log-Length') && length < offset) { offset = 0; tail = ''; text = new TextDecoder(); restarted = true; }
    if (restarted) return { restarted, lines: [] };
    offset += body.length;
    tail += text.decode(body, { stream: true });
    const parts = tail.split('\n');
    tail = parts.pop();
    const lines = [];
    for (const p of parts) { if (!p.trim()) continue; try { lines.push(JSON.parse(p)); } catch { /* a line being written is skipped */ } }
    return { restarted, lines };
  };
  follow.offset = () => offset;
  return follow;
}

/**
 * Follows an output route (…/output?from=N, {next, lines}): the console lines since the last call. A new process (a
 * resume) counts its lines from 0 again, which the route does not say: it is known by its count going backwards, or by
 * the run's started time changing (process(started) is told it each time).
 */
export function outputFollower(server, path) {
  let next = 0, started;
  const follow = async signal => {
    let r = await server.get(path + qs({ from: next }), { signal });
    const restarted = r.next < next || follow.renewed;
    follow.renewed = false;
    // A new process (a resume) counts its lines from 0 again: read it from its start.
    if (restarted) r = await server.get(path + qs({ from: 0 }), { signal });
    next = r.next;
    return { restarted, lines: r.lines ?? [] };
  };
  follow.renewed = false;
  follow.process = s => { if (started !== undefined && s !== started && next > 0) { next = 0; follow.renewed = true; } started = s; };
  return follow;
}

/**
 * The devices and partners a run was started on from this browser, {tp} or {dp}, kept for its resume (no key or token
 * in them: the server joins partners with its own cluster key).
 */
const nodesSlot = (server, run) => `amql.nodes.${server.base || 'self'}.${run}`;
export const keepNodes = (server, run, tp) => { try { if (tp) localStorage.setItem(nodesSlot(server, run), JSON.stringify(tp)); else localStorage.removeItem(nodesSlot(server, run)); } catch { /* storage full or off */ } };
export const keptNodes = (server, run) => {
  try {
    const kept = JSON.parse(localStorage.getItem(nodesSlot(server, run)) ?? 'null');
    if (kept) return kept;
    const older = JSON.parse(localStorage.getItem(`amql.tp.${server.base || 'self'}.${run}`) ?? 'null');   // kept as a bare tp by an earlier build
    return older ? { tp: older } : null;
  } catch { return null; }
};

const listOf = t => t.split(/[\s,]+/).map(s => s.trim()).filter(Boolean);

/**
 * The fields of a run's nodes, as the desktop's remote Train page has them: devices on the server and cluster partners,
 * and whether they hold one model spread over them (tp: --tp-local, --tp) or a copy each (dp: --dp-local, --dp), with
 * how the copies are brought together. body() is {tp}, {dp} or {} for one device; it throws on a field it cannot read.
 */
export function nodesFields(pre) {
  const t = (placeholder, mode) => h('input', { autocomplete: 'off', placeholder, inputmode: mode });
  const split = h('select', { id: pre + '-split' }, h('option', { value: 'tp' }, 'One model spread over them'), h('option', { value: 'dp' }, 'A copy of the model on each (data parallel)'));
  const devices = t('0,1'), partners = t('host:port, host:port'), capacities = t('24, 24', 'decimal');
  const every = t('each step', 'numeric'), outer = h('select', null, h('option', { value: 'avg' }, 'Average'), h('option', { value: 'nesterov' }, 'Nesterov momentum'));
  const outerLr = t('1', 'decimal'), momentum = t('0.9', 'decimal'), wire = h('select', null, h('option', { value: 'f32' }, 'f32'), h('option', { value: 'bf16' }, 'bf16 (half the bytes)'));
  const capHelp = h('div', { class: 'help' });
  const f = (id, label, input, help) => [h('label', { for: `${pre}-${id}` }, label), Object.assign(input, { id: `${pre}-${id}` }), help ? (typeof help === 'string' ? h('div', { class: 'help' }, help) : help) : null];
  const dpOnly = [...f('every', 'Bring the copies together every', every, 'Steps each copy takes alone before they are averaged (--dp-sync every:K). Empty: every step.'),
    ...f('outer', 'Then', outer, 'How the averaged change is applied when they take steps alone.'), ...f('olr', 'Outer learning rate', outerLr), ...f('mom', 'Outer momentum', momentum, 'Nesterov only.'),
    ...f('wire', 'Sent between them as', wire)].filter(Boolean);
  const shape = () => {
    for (const el of dpOnly) el.hidden = split.value !== 'dp';
    const steps = Number(every.value) > 1;
    outer.disabled = outerLr.disabled = !steps; momentum.disabled = !steps || outer.value !== 'nesterov';
    capHelp.textContent = split.value === 'dp' ? 'Optional: how much of each batch each copy takes, the server\'s own first, then each device and partner.' : 'Optional, one per device or node.';
  };
  split.addEventListener('change', shape); every.addEventListener('input', shape); outer.addEventListener('change', shape);
  const el = h('div', { class: 'form' }, ...f('dev', 'Devices', devices, 'Device ordinals on the server, such as 0,1. Empty: one device.'),
    ...f('part', 'Cluster partners', partners, 'host:port of other nodes, reached with the server\'s own cluster key.'), ...f('split', 'They hold', split),
    ...f('cap', 'Capacities', capacities, capHelp), ...dpOnly);
  shape();
  function body() {
    const local = listOf(devices.value), nodes = listOf(partners.value), caps = listOf(capacities.value);
    if (!local.length && !nodes.length) return {};
    const capacitiesOf = caps.length ? caps.map(c => { const n = Number(c); if (!Number.isFinite(n) || n < 0) throw new ApiError(400, `Capacity ${c} is not a number.`); if (split.value === 'tp' && n === 0) throw new ApiError(400, 'A capacity is above 0.'); return n; }) : undefined;
    if (split.value === 'tp') return { tp: { local, nodes, capacities: capacitiesOf } };
    const dp = { local, nodes, capacities: capacitiesOf };
    const k = every.value.trim();
    if (k) {
      if (!/^\d+$/.test(k) || Number(k) < 1) throw new ApiError(400, 'Bring the copies together every 1 step or more.');
      dp.sync = 'every:' + Number(k);
      if (Number(k) > 1) {
        if (outer.value === 'nesterov') dp.outer = 'nesterov';
        const num = (input, what) => { const v = input.value.trim(); if (!v) return undefined; const n = Number(v); if (!Number.isFinite(n)) throw new ApiError(400, `${what} is not a number.`); return n; };
        dp.outerLr = num(outerLr, 'The outer learning rate');
        if (outer.value === 'nesterov') dp.outerMomentum = num(momentum, 'The outer momentum');
      }
    }
    if (wire.value === 'bf16') dp.wire = 'bf16';
    return { dp };
  }
  return { el, body, set: v => { const n = v?.tp ?? v?.dp; if (!n) return; split.value = v.dp ? 'dp' : 'tp'; devices.value = (n.local ?? []).join(','); partners.value = (n.nodes ?? []).join(', '); capacities.value = (n.capacities ?? []).join(', '); shape(); } };
}

/**
 * A persona spec's folder chosen on this computer: one *.persona.json at its top and the files it names. chosen() is
 * {files: [{path, file}]} or null; problem() says what is wrong with it, or null.
 */
export function specFolder(id) {
  const input = h('input', { type: 'file', webkitdirectory: true, multiple: true, id }), note = h('div', { class: 'help' }, 'None: no persona is held.');
  let chosen = null;
  const specs = () => chosen?.files.filter(f => !f.path.includes('/') && f.path.endsWith('.persona.json')) ?? [];
  input.addEventListener('change', () => {
    const list = input.files;
    chosen = list.length ? { files: Array.from(list, file => ({ path: file.webkitRelativePath.split('/').slice(1).join('/'), file })) } : null;
    const s = specs();
    note.textContent = !chosen ? 'None: no persona is held.' : s.length === 1 ? `${chosen.files.length} files; the spec is ${s[0].path}.` : s.length ? 'More than one *.persona.json at its top: choose a folder with one.' : 'No *.persona.json at its top.';
  });
  const el = h('div', null, input, note);
  // The server takes a path of letters, digits, ".", "_" and "-" segments, at most six deep (TrainingRoutes.InputPath).
  const badPath = () => chosen?.files.find(f => { const parts = f.path.split('/'); return parts.length > 6 || parts.some(x => !/^[A-Za-z0-9._-]+$/.test(x) || x === '.' || x === '..'); });
  const problem = () => {
    if (!chosen) return null;
    if (specs().length !== 1) return 'The persona folder needs exactly one *.persona.json at its top.';
    const bad = badPath();
    return bad ? `The persona folder holds ${bad.path}: the server takes names of letters, digits, ".", "_" and "-", at most six folders deep. Take it out, or choose a folder with the spec and the files it names only.` : null;
  };
  return { el, chosen: () => chosen, problem, clear: () => { input.value = ''; chosen = null; note.textContent = 'None: no persona is held.'; } };
}

/**
 * Runs work one at a time: a call while one runs waits for it, then runs once more for every caller that came meanwhile,
 * so two refreshes never read a log from the same offset.
 */
export function oneAtATime(work) {
  let running = null, again = false;
  return function run() {
    if (running) { again = true; return running; }
    running = (async () => { do { again = false; await work(); } while (again); })().finally(() => { running = null; });
    return running;
  };
}

/** A console's lines in a pre, the newest kept in view unless someone has scrolled up to read. */
export function consoleView(keep = 600) {
  const pre = h('pre', { class: 'log', tabindex: 0, 'aria-label': 'What amql-cli printed' });
  let lines = [];
  pre.add = (more, restarted) => {
    if (restarted) lines = [];
    if (!more.length && !restarted) return;
    const atEnd = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 24;
    lines = lines.concat(more).slice(-keep);
    pre.textContent = lines.join('\n');
    pre.hidden = !lines.length;
    if (atEnd) pre.scrollTop = pre.scrollHeight;
  };
  pre.hidden = true;
  return pre;
}

/** Sends one file as a request's body: no form, the bytes as they are. */
export const sendFile = (server, path, file, signal) => server.call('PUT', path, file, { raw: true, signal });

/** The extension a server reads a data file by, from its name: jsonl.gz and the like kept whole. */
export function extension(name, allowed) {
  const lower = name.toLowerCase();
  const double = lower.match(/\.([a-z0-9]+\.gz)$/)?.[1];
  if (double && allowed.includes(double)) return double;
  const one = lower.match(/\.([a-z0-9]+)$/)?.[1];
  // A name with no extension is plain text; any other extension the server does not read is refused, never sent as text.
  return allowed.includes(one) ? one : !one && allowed.includes('txt') ? 'txt' : null;
}

/** A Hugging Face dataset as a server takes it: hf://datasets/owner/name… or its huggingface.co address. */
export const datasetProblem = t => /^(hf:\/\/datasets\/|https:\/\/huggingface\.co\/datasets\/)[^/\s]+\/[^\s]+$/.test(t.trim()) ? null : 'A dataset is hf://datasets/owner/name (with @rev, /files or ?config=…&split=… if wanted), or its huggingface.co address.';

const Large = 256 << 20;

/**
 * Saves a file of a run with the key in a header, never in the address. Where the browser can write to a file it
 * chose, the bytes go straight there; otherwise a file up to 256 MiB is kept in memory and saved, and a larger one is
 * refused with where to get it instead.
 */
export async function download(server, path, name, size) {
  const leaf = name.split('/').pop();
  if (window.showSaveFilePicker) {
    let handle;
    try { handle = await window.showSaveFilePicker({ suggestedName: leaf }); } catch (e) { if (e.name === 'AbortError') return false; throw e; }
    const r = await server.fetch('GET', path);
    const out = await handle.createWritable();
    try { await r.body.pipeTo(out); } catch (e) { await out.abort?.().catch(() => {}); throw e; }
    return true;
  }
  if (size > Large) throw new ApiError(0, `${leaf} is ${Math.round(size / (1 << 20))} MiB: this browser cannot save a file that large from a page. Use the desktop app, or the API (GET ${path}).`);
  const r = await server.fetch('GET', path), blob = await r.blob(), url = URL.createObjectURL(blob);
  const a = h('a', { href: url, download: leaf, hidden: true });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
  return true;
}

/** A result file's text, at most limit bytes of it (a Range), and whether it was cut there. */
export async function readText(server, path, limit = 32 << 20, signal) {
  const r = await fetchRange(server, path, limit, signal);
  const text = await r.text();
  const cut = r.status === 206 && Number(r.headers.get('Content-Range')?.split('/')[1]) > limit;
  return { text, cut };
}

async function fetchRange(server, path, limit, signal) {
  // Server.fetch sets no Range; a plain fetch here carries the key the same way.
  const headers = { Range: `bytes=0-${limit - 1}` };
  if (server.key) headers.Authorization = 'Bearer ' + server.key;
  let r;
  try { r = await fetch(server.base + path, { headers, signal }); } catch (e) { throw e.name === 'AbortError' ? e : new ApiError(0, `${server.label} cannot be reached`); }
  if (r.ok) return r;
  if (r.status === 401) return server.fetch('GET', path, undefined, { signal });   // asks for the key, then reads it whole
  let error; try { error = JSON.parse(await r.text())?.error; } catch { /* not JSON */ }
  throw new ApiError(r.status, error?.message ?? `${r.status} ${r.statusText}`, error?.code);
}

/** The JSON lines of a text, those that parse. */
export const jsonLines = text => text.split('\n').flatMap(l => { if (!l.trim()) return []; try { return [JSON.parse(l)]; } catch { return []; } });

/**
 * The losses of a training log (its step and eval lines) as two charts, training and held-out, by step. add(lines)
 * takes lines as they come; stats() says the latest numbers.
 */
export function lossCharts() {
  const train = [], held = [];
  let trainShown = [], heldShown = [];
  const trainChart = lineChart({ format: v => v.toFixed(4), at: i => 'step ' + num(trainShown[i]?.step), end: 'latest' });
  const heldChart = lineChart({ format: v => v.toFixed(4), at: i => 'step ' + num(heldShown[i]?.step), end: 'latest' });
  const stats = { step: null, steps: null, loss: null, eval: null, bestEval: null, bestStep: null, tokensPerSecond: null, secondsPerStep: null, end: null, start: null };
  const recent = [];
  const addHeld = (step, v) => { if (held.length && held[held.length - 1].step === step) held[held.length - 1].v = v; else held.push({ step, v }); stats.eval = v; };
  const heldCard = h('div', { class: 'card', hidden: true }, h('h2', null, 'Held-out loss'), heldChart);
  const el = h('div', { class: 'pair' }, h('div', { class: 'card' }, h('h2', null, 'Training loss'), trainChart), heldCard);
  el.add = (lines, restarted) => {
    if (restarted) { train.length = 0; held.length = 0; recent.length = 0; stats.bestEval = null; }
    let changed = restarted;
    for (const l of lines) {
      if (l.kind === 'start') {
        stats.steps = l.steps ?? stats.steps; stats.start = l; stats.end = null;
        // A resume goes on from its checkpoint, and the log keeps the steps after it that were thrown away: drop them.
        if (Number.isFinite(l.step)) { const keep = p => p.step <= l.step; cut(train, keep); cut(held, keep); cut(recent, keep); stats.step = l.step; stats.loss = train.at(-1)?.v ?? null; stats.eval = held.at(-1)?.v ?? null; changed = true; }
      }
      else if (l.kind === 'step' && Number.isFinite(l.loss)) {
        train.push({ step: l.step, v: l.loss }); stats.step = l.step; stats.loss = l.loss; changed = true;
        recent.push(l); if (recent.length > 50) recent.shift();
        if (Number.isFinite(l.eval)) addHeld(l.step, l.eval);
      } else if (l.kind === 'eval' && Number.isFinite(l.loss)) { addHeld(l.step, l.loss); changed = true; }
      else if (['finished', 'paused', 'stopped'].includes(l.kind)) stats.end = l;
    }
    stats.bestEval = null;
    for (const p of held) if (stats.bestEval == null || p.v < stats.bestEval) { stats.bestEval = p.v; stats.bestStep = p.step; }
    const seconds = recent.reduce((a, l) => a + (l.seconds ?? 0), 0), tokens = recent.reduce((a, l) => a + (l.tokens ?? 0), 0);
    stats.secondsPerStep = recent.length ? seconds / recent.length : null;
    stats.tokensPerSecond = seconds > 0 ? tokens / seconds : null;
    if (changed) { trainShown = thin(train); heldShown = thin(held); trainChart.show(trainShown.map(p => p.v)); heldChart.show(heldShown.map(p => p.v)); heldCard.hidden = !held.length; }
  };
  const cut = (list, keep) => { const kept = list.filter(keep); list.length = 0; list.push(...kept); };
  // At most 600 points drawn: every k-th of a long run, the last always.
  const thin = list => { const k = Math.ceil(list.length / 600); return k <= 1 ? list.slice() : list.filter((_, i) => i % k === 0 || i === list.length - 1); };
  el.stats = stats;
  el.hasHeld = () => held.length > 0;
  return el;
}

// ── choosing data ───────────────────────────────────────────────────────────

/** Says what a data file is (prompt and completion, text, messages, plain text) and how many lines it has. */
export async function describe(file) {
  if (/\.parquet$/i.test(file.name)) return 'Parquet';
  if (/\.gz$/i.test(file.name)) return 'gzip';
  const head = await file.slice(0, 65536).text();
  const first = head.split('\n').find(l => l.trim());
  let what = 'plain text';
  try {
    const o = JSON.parse(first ?? '');
    what = o && typeof o === 'object' ? 'prompt' in o && 'completion' in o ? 'prompt and completion' : 'messages' in o ? 'messages' : 'text' in o ? 'text' : 'JSON lines' : what;
  } catch { if (/\.(csv|tsv)$/i.test(file.name)) what = file.name.toLowerCase().endsWith('.csv') ? 'CSV' : 'TSV'; }
  if (file.size > Large) return `${what}, ${Math.round(file.size / (1 << 20))} MiB`;
  let lines = 0;
  const reader = file.stream().getReader();
  for (;;) { const { value, done } = await reader.read(); if (done) break; for (let i = 0; i < value.length; i++) if (value[i] === 10) lines++; }
  if (file.size && !head.endsWith('\n') && file.size <= 65536) lines++;
  return `${what}, ${num(lines)} ${what === 'plain text' ? 'lines' : 'rows'}`;
}

/**
 * A list of data: files from this computer and Hugging Face datasets, in order (Add, Dataset, Remove, Up, Down).
 * items() is the list as [{file}|{dataset}]. One keeps it to a single item.
 */
export function dataList({ id, exts, one = false, datasets = true, empty = 'None chosen.' }) {
  const items = [], body = h('div'), picker = h('input', { type: 'file', multiple: !one, hidden: true, accept: exts.map(e => '.' + e).join(',') });
  const draw = () => body.replaceChildren(items.length ? h('ol', { class: 'files' }, items.map((it, i) => h('li', null,
    h('span', { class: 'wrap' }, h('b', null, it.file ? it.file.name : it.dataset), ' ', h('span', { class: 'muted small' }, it.file ? `${bytes(it.file.size)}${it.what ? ' · ' + it.what : ''}` : 'streamed from the Hub by the server')),
    h('span', { class: 'row' }, !one && i > 0 ? h('button', { type: 'button', 'aria-label': 'Up', title: 'Up', onclick: () => { items.splice(i - 1, 0, items.splice(i, 1)[0]); draw(); } }, '↑') : '',
      !one && i < items.length - 1 ? h('button', { type: 'button', 'aria-label': 'Down', title: 'Down', onclick: () => { items.splice(i + 1, 0, items.splice(i, 1)[0]); draw(); } }, '↓') : '',
      h('button', { type: 'button', onclick: () => { items.splice(i, 1); draw(); } }, 'Remove'))))) : h('p', { class: 'muted small' }, empty));
  picker.addEventListener('change', () => {
    for (const file of picker.files) {
      const it = { file };
      if (one) items.length = 0;
      items.push(it);
      describe(file).then(w => { it.what = w; draw(); }, () => {});
    }
    picker.value = '';
    draw();
  });
  const add = h('button', { type: 'button', id, onclick: () => picker.click() }, one ? 'Choose a file…' : 'Add files…');
  const hub = datasets ? h('button', { type: 'button', onclick: async () => {
    const d = await askDataset();
    if (d) { if (one) items.length = 0; items.push({ dataset: d }); draw(); }
  } }, 'Dataset…') : '';
  draw();
  const el = h('div', null, body, h('div', { class: 'row' }, add, hub, picker));
  el.items = () => items.slice();
  el.clear = () => { items.length = 0; draw(); };
  return el;
}

async function askDataset() {
  return dialog(close => {
    const t = h('input', { autocomplete: 'off', placeholder: 'hf://datasets/owner/name', 'aria-label': 'Dataset' }), said = h('p', { class: 'bad small' });
    return h('form', { onsubmit: e => { e.preventDefault(); const p = datasetProblem(t.value); if (p) { said.textContent = p; return; } close(t.value.trim()); } },
      h('h2', null, 'A Hugging Face dataset'), h('p', { class: 'muted small' }, 'The server looks it up now and streams its files as the run reads them; nothing of it is sent from here. Add @revision, /files, or ?config=…&split=… to choose.'),
      t, said, h('div', { class: 'row' }, h('button', { type: 'button', onclick: () => close(null) }, 'Cancel'), h('button', { class: 'primary' }, 'Add')));
  });
}

/** Sends a list's items to their places: file(i, ext) and dataset(i) give the routes. Answers what each was. */
export async function sendData(server, items, { file, dataset, exts }, say, signal) {
  const answers = [];
  for (const [i, it] of items.entries()) {
    if (it.file) {
      const ext = extension(it.file.name, exts);
      if (!ext) throw new ApiError(400, `${it.file.name}: the server reads ${exts.join(', ')}`);
      say?.(`Sending ${it.file.name} (${bytes(it.file.size)})…`);
      answers.push(await sendFile(server, file(i, ext), it.file, signal));
    } else {
      say?.(`Looking up ${it.dataset}…`);
      answers.push(await server.call('PUT', dataset(i), { dataset: it.dataset, hfToken: server.hfToken ?? undefined }, { signal }));
    }
  }
  return answers;
}

/** Whether a Hugging Face token is kept for this server, and setting or forgetting one. The token is never shown. */
export function hubToken(server) {
  const el = h('div', { class: 'row' });
  const draw = () => el.replaceChildren(h('span', { class: 'muted small' }, server.hfToken ? 'A Hugging Face token is kept for this server and sent with a dataset.' : 'No Hugging Face token: the server uses its own for datasets.'),
    h('button', { type: 'button', onclick: async () => {
      const r = await dialog(close => {
        const t = h('input', { type: 'password', autocomplete: 'off', 'aria-label': 'Hugging Face token' }), keep = h('input', { type: 'checkbox' });
        return h('form', { onsubmit: e => { e.preventDefault(); if (t.value.trim()) close({ token: t.value.trim(), keep: keep.checked }); } },
          h('p', null, `A Hugging Face token for the datasets ${server.label} streams. It goes to the server only with a dataset, and reaches the run alone.`), t,
          h('label', null, keep, ' Remember it on this browser'), h('div', { class: 'row' }, h('button', { type: 'button', onclick: () => close(null) }, 'Cancel'), h('button', { class: 'primary' }, 'Keep it')));
      });
      if (r) { server.setHfToken(r.token, r.keep); draw(); }
    } }, server.hfToken ? 'Change…' : 'Set a token…'),
    server.hfToken ? h('button', { type: 'button', onclick: () => { server.setHfToken(null); draw(); } }, 'Forget it') : '');
  draw();
  return el;
}
