// What every page uses: elements, numbers as text, the API client, dialogs and polling.
// Text from a server (model ids, prompts, replies, errors) only ever becomes a text node: h() has no way to take HTML.

export function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props ?? {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k in el && typeof v !== 'string') el[k] = v;
    else if (k === 'value') el.value = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  el.append(...children.flat(Infinity).filter(c => c !== null && c !== undefined && c !== false).map(c => c instanceof Node ? c : String(c)));
  return el;
}

/** Puts new children in an element only when what they show has changed, so a poll does not take a button from under a click. */
export function update(el, shown, build) {
  const key = JSON.stringify(shown);
  if (el._shown === key) return;
  el._shown = key;
  el.replaceChildren(...[build()].flat(Infinity).filter(c => c instanceof Node || typeof c === 'string'));
}

export const bytes = b => b == null ? '–' : b >= 1 << 30 ? (b / (1 << 30)).toFixed(1) + ' GiB' : b >= 1 << 20 ? (b / (1 << 20)).toFixed(0) + ' MiB' : Math.ceil(b / 1024) + ' KiB';
export const num = (n, digits = 0) => n == null ? '–' : Number(n).toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: 0 });
export const percent = p => p == null ? '–' : Math.round(p) + '%';
export const duration = s => s == null ? '–' : s < 90 ? Math.round(s) + ' s' : s < 5400 ? Math.round(s / 60) + ' min' : s < 172800 ? (s / 3600).toFixed(1) + ' h' : Math.round(s / 86400) + ' days';
/** 1.0.0+d5b76a888263… as 1.0.0+d5b76a88. */
export const build = b => b?.replace(/(\+[0-9a-f]{8})[0-9a-f]+/, '$1') ?? '–';
export const ago = iso => iso ? duration(Math.max(0, (Date.now() - Date.parse(iso)) / 1000)) + ' ago' : '–';

const Good = ['loaded', 'ready'], Warn = ['loading', 'unloading', 'waiting', 'forming'], Bad = ['failed', 'lost', 'unreachable', 'refused'];
export const state = (s, label) => h('span', { class: 'state ' + (Good.includes(s) ? 'good' : Warn.includes(s) ? 'warn' : Bad.includes(s) ? 'bad' : '') }, label ?? s ?? 'unknown');
export const tile = (k, v, d) => h('div', { class: 'tile' }, h('div', { class: 'k' }, k), h('div', { class: 'v' }, v), d ? h('div', { class: 'd' }, d) : null);

/** A table; on a phone each row becomes a card, its cells labelled by their headings. A heading starting '#' is a number. */
export function table(heads, rows, empty) {
  if (!rows.length) return h('p', { class: 'muted' }, empty);
  const numeric = heads.map(t => t.startsWith('#')), names = heads.map(t => t.replace(/^#/, ''));
  return h('div', { class: 'scroll' }, h('table', { class: 'cards' },
    h('thead', null, h('tr', null, names.map((t, i) => h('th', { class: numeric[i] ? 'num' : null }, t)))),
    h('tbody', null, rows.map(r => h('tr', null, r.map((c, i) => h('td', { class: numeric[i] ? 'num' : null, 'data-label': names[i] || null }, c)))))));
}

// ── servers and their keys ──────────────────────────────────────────────────

export class ApiError extends Error {
  constructor(status, message, code) { super(message); this.status = status; this.code = code; }
}

const store = { get: k => sessionStorage.getItem(k) ?? localStorage.getItem(k) };

/** One amql-server: this page's own (base '') or one of --studio-origins. */
export class Server {
  constructor(base, config) { this.base = base; this.config = config ?? {}; this.refused = false; }
  get slot() { return 'amql.key.' + (this.base || 'self'); }
  get key() { return store.get(this.slot); }
  get label() { return this.config.host ?? this.base.replace(/^https?:\/\//, ''); }
  get canManage() { return this.config.can_manage !== false; }
  /** A Hugging Face token for the datasets this server streams: kept as the key is, sent only with a dataset, never shown. */
  get hfToken() { return store.get('amql.hf.' + (this.base || 'self')); }
  setHfToken(token, remember) {
    const slot = 'amql.hf.' + (this.base || 'self');
    sessionStorage.removeItem(slot); localStorage.removeItem(slot);
    if (token) (remember ? localStorage : sessionStorage).setItem(slot, token);
  }
  setKey(key, remember) {
    sessionStorage.removeItem(this.slot); localStorage.removeItem(this.slot);
    if (key) (remember ? localStorage : sessionStorage).setItem(this.slot, key);
    this.refused = false;
  }

  async loadConfig(signal) {
    const r = await fetch(this.base + '/studio/config.json', { signal });
    if (r.ok) this.config = await r.json();
  }

  /** The response, or an ApiError in the server's words. A server that wants a key is asked for one, once. */
  async fetch(method, path, body, { signal, raw } = {}) {
    for (;;) {
      const headers = {}, sent = this.key;
      if (sent) headers.Authorization = 'Bearer ' + sent;
      if (body !== undefined && !raw) headers['Content-Type'] = 'application/json';
      let r;
      try { r = await fetch(this.base + path, { method, headers, signal, body: body === undefined ? undefined : raw ? body : JSON.stringify(body) }); }
      catch (e) { throw e.name === 'AbortError' ? e : new ApiError(0, `${this.label} cannot be reached`); }
      if (r.ok) return r;
      const text = await r.text();
      let error; try { error = JSON.parse(text)?.error; } catch { /* not JSON */ }
      if (r.status === 401) {
        if (this.key !== sent) continue;           // another request has asked meanwhile
        if (!this.refused && await askKey(this, !!sent)) continue;
        this.refused = true;
        throw new ApiError(401, 'This server needs its API key.', 'invalid_api_key');
      }
      throw new ApiError(r.status, error?.message ?? (typeof error === 'string' ? error : text.slice(0, 300) || `${r.status} ${r.statusText}`), error?.code);
    }
  }
  async call(method, path, body, options) { const r = await this.fetch(method, path, body, options); const t = await r.text(); return t ? JSON.parse(t) : null; }
  get(path, options) { return this.call('GET', path, undefined, options); }
}

/** The data of each event of a text/event-stream answer. */
export async function* events(response) {
  const reader = response.body.getReader(), text = new TextDecoder();
  let buffer = '';
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return;
      buffer += text.decode(value, { stream: true });
      let end;
      while ((end = buffer.search(/\r?\n\r?\n/)) >= 0) {
        const data = buffer.slice(0, end).split(/\r?\n/).filter(l => l.startsWith('data:')).map(l => l.slice(5).trimStart()).join('\n');
        buffer = buffer.slice(end).replace(/^\r?\n\r?\n/, '');
        if (data) yield data;
      }
    }
  } finally { reader.cancel().catch(() => {}); }
}

// ── dialogs ─────────────────────────────────────────────────────────────────

export function dialog(build) {
  return new Promise(resolve => {
    const d = h('dialog', { onclose: () => { resolve(d.answer ?? null); d.remove(); } });
    d.append(build(answer => { d.answer = answer; d.close(); }));
    document.body.append(d);
    d.showModal();
  });
}

export const confirm = (text, action, danger = true) => dialog(close => h('div', null, h('p', null, text),
  h('div', { class: 'row' }, h('button', { onclick: () => close(null) }, 'Cancel'), h('button', { class: danger ? 'danger' : 'primary', onclick: () => close(true) }, action))));

const asking = new Map();
export function askKey(server, wrong) {
  if (!asking.has(server)) {
    asking.set(server, dialog(close => {
      const key = h('input', { type: 'password', autocomplete: 'off', 'aria-label': 'API key', placeholder: 'API key' });
      const remember = h('input', { type: 'checkbox' });
      const submit = e => { e.preventDefault(); const k = key.value.trim(); if (!k) return; server.setKey(k, remember.checked); close(true); };
      return h('form', { onsubmit: submit },
        h('p', null, wrong ? `${server.label} did not take that API key.` : `${server.label} needs its API key (the one amql-server was started with).`),
        key, h('label', null, remember, ' Remember it on this browser'),
        h('div', { class: 'row' }, h('button', { type: 'button', onclick: () => close(null) }, 'Cancel'), h('button', { class: 'primary' }, 'Use key')));
    }).finally(() => asking.delete(server)));
  }
  return asking.get(server);
}

// ── polling ─────────────────────────────────────────────────────────────────

export const sleep = (ms, signal) => new Promise(resolve => {
  if (signal?.aborted) return resolve();
  const t = setTimeout(done, ms);
  function done() { clearTimeout(t); signal?.removeEventListener('abort', done); resolve(); }
  signal?.addEventListener('abort', done);
});

/** Runs work every ms until the page is left, one at a time, and not while nobody can see it. */
export async function poll(signal, ms, work) {
  while (!signal.aborted) {
    if (!document.hidden) await work();
    await sleep(ms, signal);
  }
}

/** Where a page says what an action did. */
export function message() {
  const el = h('span', { role: 'status' });
  el.say = (text, bad) => { el.className = bad ? 'bad' : 'muted'; el.textContent = text; };
  el.run = async (doing, work, done) => {
    el.say(doing);
    try { const r = await work(); el.say(typeof done === 'function' ? done(r) : done ?? 'Done.'); return r; }
    catch (e) { el.say(e.message, true); return undefined; }
  };
  return el;
}

export const problem = e => h('div', { class: 'card bad' }, e.message);

/** Tabs whose panes are built the first time each is shown: [[title, build(pane)]]. pick(i) shows one. */
export function tabs(entries, first = 0, onpick) {
  const built = new Set(), panes = entries.map(() => h('div', { role: 'tabpanel', hidden: true }));
  const buttons = entries.map(([title], i) => h('button', { role: 'tab', type: 'button', onclick: () => pick(i) }, title));
  function pick(i) {
    buttons.forEach((b, k) => b.setAttribute('aria-selected', k === i)); panes.forEach((p, k) => { p.hidden = k !== i; });
    if (!built.has(i)) { built.add(i); Promise.resolve(entries[i][1](panes[i])).catch(e => { if (e?.name !== 'AbortError') panes[i].append(problem(e)); }); }
    onpick?.(i);
  }
  const bar = h('div', { class: 'tabs', role: 'tablist' }, buttons);
  bar.addEventListener('keydown', e => {
    const i = buttons.indexOf(document.activeElement), n = buttons.length;
    if (i < 0 || !['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
    const j = (i + (e.key === 'ArrowRight' ? 1 : n - 1)) % n; buttons[j].focus(); pick(j);
  });
  pick(Math.min(Math.max(0, first), entries.length - 1));
  return { bar, panes, pick };
}

/** Whether someone is typing in a field inside el: a poll then leaves it be. */
export const typing = el => el.contains(document.activeElement) && /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);

/** A query string from an object, leaving out what is null or ''. */
export const qs = o => { const p = new URLSearchParams(); for (const [k, v] of Object.entries(o)) if (v != null && v !== '') p.set(k, v); const t = p.toString(); return t ? '?' + t : ''; };

/** What each peer did with a change the server repeated on it ({address, model, state, detail}). */
export function peerResults(peers) {
  if (!peers?.length) return null;
  return table(['Peer', 'Model', 'Result'], peers.map(p => [h('span', { class: 'wrap' }, p.address ?? p.url ?? '–'), p.model ?? '–',
    h('div', { class: 'wrap' }, state(p.state === 'changed' || p.state === 'unchanged' ? 'ready' : p.state === 'no_model' ? 'idle' : 'failed', p.state), p.detail ? h('div', { class: 'muted small' }, p.detail) : null)]), '');
}
