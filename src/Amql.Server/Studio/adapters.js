// A model's adapters while it serves (docs/server.md, "Adapters at run time", "Adapters on every peer") and its dynamic
// adapters ("Dynamic adapters"). Dynamic adapters are shown as the server gives them: prefixes and tools by hash and
// counts. Nothing here asks for, or shows, a prompt's text.
import { h, poll, update, table, num, bytes, ago, state, message, confirm, problem, peerResults, qs, typing, sleep } from './lib.js';
import { lineChart } from './charts.js';
import { fromInput, fromDrop } from './upload.js';
import { zipFolder } from './zip.js';

const short = hash => hash ? String(hash).slice(0, 12) : '–';

export async function adaptersView(root, server, id, { signal }) {
  const can = server.canManage, at = '/v1/models/' + encodeURIComponent(id) + '/adapters';
  const list = h('div'), said = message(), peers = h('div');
  const sync = h('button', { disabled: !can, title: 'Make every peer serving this container run exactly these adapters' }, 'Sync to peers');
  root.append(h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, 'Adapters'), h('span', { class: 'grow' }), sync, said), list, peers));

  // ── add or replace ──
  const name = h('input', { id: 'ad-name', autocomplete: 'off', placeholder: "the adapter's name" });
  const kind = h('select', { id: 'ad-kind' }, h('option', { value: '' }, 'Decide from its files'), h('option', { value: 'entail' }, 'Entail'), h('option', { value: 'lora' }, 'LoRA'));
  const weight = h('input', { id: 'ad-weight', inputmode: 'decimal', value: '1' });
  const from = h('select', { id: 'ad-from' }, h('option', { value: 'upload' }, 'A folder on this computer'), h('option', { value: 'store' }, 'A folder in the model store'), h('option', { value: 'path' }, "A folder on the server's disk"));
  const pick = h('input', { type: 'file', webkitdirectory: '', multiple: true, hidden: true });
  const chosenText = h('span', { class: 'muted small' }), choose = h('button', { type: 'button', onclick: () => pick.click() }, 'Choose a folder…');
  const store = h('select', { id: 'ad-store' }), where = h('input', { id: 'ad-path', autocomplete: 'off', placeholder: 'D:/adapters/stop-circling' });
  const idle = h('input', { type: 'checkbox', id: 'ad-idle' }), within = h('input', { id: 'ad-within', inputmode: 'numeric', value: '30', 'aria-label': 'Seconds to wait for an idle moment' });
  const here = h('input', { type: 'checkbox', id: 'ad-here' }), go = h('button', { class: 'primary', disabled: !can }, 'Add'), addSaid = message(), addPeers = h('div');
  const uploadRow = h('div', { class: 'row' }, choose, chosenText, pick), storeRow = store, pathRow = where;
  const form = h('div', { class: 'form' },
    h('label', { for: 'ad-from' }, 'From'), from,
    h('label', null, 'Folder'), h('div', null, uploadRow, storeRow, pathRow),
    h('label', { for: 'ad-name' }, 'Name'), name,
    h('label', { for: 'ad-kind' }, 'Kind'), kind,
    h('label', { for: 'ad-weight' }, 'Weight (a LoRA)'), weight,
    h('label', { for: 'ad-idle' }, 'Between replies'), h('div', { class: 'row' }, idle, h('span', { class: 'small muted' }, 'wait up to'), within, h('span', { class: 'small muted' }, 's for no reply to be running')),
    h('label', { for: 'ad-here' }, 'This server only'), here);
  within.style.width = '5em';
  root.append(h('div', { class: 'card' }, h('h2', null, 'Add or replace an adapter'), form, h('div', { class: 'row gap-top' }, go, addSaid), addPeers));

  let folder = null;
  const showFrom = () => { uploadRow.hidden = from.value !== 'upload'; storeRow.hidden = from.value !== 'store'; pathRow.hidden = from.value !== 'path'; };
  from.addEventListener('change', showFrom); showFrom();
  const chosen = c => { folder = c; chosenText.textContent = c ? `${c.folder}: ${c.files.length} files, ${bytes(c.files.reduce((a, f) => a + f.file.size, 0))}` : ''; if (c && !name.value) name.value = c.folder; };
  pick.addEventListener('change', () => { if (pick.files.length) chosen(fromInput(pick.files)); });
  form.addEventListener('dragover', e => e.preventDefault());
  form.addEventListener('drop', async e => { e.preventDefault(); const c = await fromDrop(e.dataTransfer.items).catch(() => null); if (c) { from.value = 'upload'; showFrom(); chosen(c); } });
  store.addEventListener('change', () => { if (!name.value) name.value = store.value; });
  server.get('/amql/containers', { signal }).then(s => store.replaceChildren(...s.data.map(c => h('option', { value: c.name }, c.name)))).catch(() => store.replaceChildren(h('option', { value: '' }, 'no model store')));

  let shown = null;
  async function refresh() {
    try {
      const a = await server.get(at, { signal });
      shown = a;
      go.disabled = !can || !!(a.entail_fixed && a.lora_fixed);
      go.title = a.entail_fixed && a.lora_fixed ? 'Neither kind can change while it serves (above)' : '';
      const all = [...a.entail.map(x => ({ ...x, kind: 'entail' })), ...a.lora.map(x => ({ ...x, kind: 'lora' }))];
      update(list, a, () => [
        h('p', { class: 'muted small wrap' }, `Fingerprint ${a.fingerprint ?? '–'}`, a.loaded === false ? ' · not loaded: it loads for a change' : ''),
        a.entail_fixed ? h('p', { class: 'small note' }, `Entail adapters cannot change while it serves: ${a.entail_fixed}.`) : null,
        a.lora_fixed ? h('p', { class: 'small note' }, `LoRA adapters cannot change while it serves: ${a.lora_fixed}.`) : null,
        table(['Name', 'Kind', '#Weight', 'Identity', 'Revision', ''], all.map(x => [
          h('div', { class: 'wrap' }, h('b', null, x.name), x.path ? h('div', { class: 'muted small' }, x.path) : null),
          x.kind === 'lora' ? 'LoRA' : 'Entail', x.kind === 'lora' ? num(x.weight, 3) : '',
          h('span', { class: 'mono', title: x.sha256 ?? '' }, short(x.sha256)),
          x.revision ? h('span', { class: 'small wrap' }, Object.entries(x.revision).slice(0, 4).map(([k, v]) => `${k}: ${typeof v === 'object' ? JSON.stringify(v) : v}`).join(' · ')) : h('span', { class: 'muted' }, '–'),
          h('div', { class: 'row' }, h('button', { class: 'danger', disabled: !can || !!(x.kind === 'lora' ? a.lora_fixed : a.entail_fixed), onclick: () => remove(x, all) }, 'Remove'))]),
          'It runs no adapters.')]);
    } catch (e) { if (!signal.aborted) update(list, { failed: e.message }, () => problem(e)); }
  }

  const when = () => idle.checked ? { when: 'idle', within_s: within.value.trim() || 30 } : {};
  async function remove(x, all) {
    const twin = all.filter(y => y.name === x.name).length > 1;
    if (!await confirm(`Take ${x.name} (${x.kind === 'lora' ? 'LoRA' : 'Entail'}) off ${id} on ${server.label}?${here.checked ? '' : ' Its peers serving the same container lose it too.'}`, 'Remove')) return;
    const done = await said.run(`Removing ${x.name}…`, () => server.call('DELETE', `${at}/${encodeURIComponent(x.name)}${qs({ kind: twin ? x.kind : null, ...when(), peers: here.checked ? 'none' : null })}`), `${x.name} is removed.`);
    peers.replaceChildren(done?.peers?.length ? peerResults(done.peers) : '');
    list._shown = null; refresh();
  }

  go.addEventListener('click', async () => {
    const n = name.value.trim();
    if (!n) return addSaid.say('Give the adapter a name: a later load goes by it.', true);
    const w = Number(weight.value.trim() || 1);
    if (!Number.isFinite(w)) return addSaid.say('The weight is a number.', true);
    const exists = shown && [...shown.entail, ...shown.lora].some(x => x.name === n);
    if (exists && !await confirm(`${id} on ${server.label} already runs an adapter named ${n}. Replace it?`, 'Replace')) return;
    const query = { ...when(), peers: here.checked ? 'none' : null };
    let body, raw = false;
    go.disabled = true;
    try {
      if (from.value === 'upload') {
        if (!folder) return addSaid.say('Choose the adapter\'s folder first.', true);
        addSaid.say('Packing the folder…');
        body = await zipFolder(folder.files); raw = true;
        Object.assign(query, { kind: kind.value || null, weight: w });
      } else if (from.value === 'store') {
        if (!store.value) return addSaid.say('The model store has nothing to choose.', true);
        body = { store: store.value, kind: kind.value || undefined, weight: w };
      } else {
        if (!where.value.trim()) return addSaid.say('Name a folder on the server.', true);
        body = { path: where.value.trim(), kind: kind.value || undefined, weight: w };
      }
      const done = await addSaid.run(exists ? `Replacing ${n}…` : `Adding ${n}…`, () => server.call('PUT', `${at}/${encodeURIComponent(n)}${qs(query)}`, body, { raw }),
        r => `${n} is ${r?.changed?.[0]?.added === false || exists ? 'replaced' : 'added'}.` + (r?.changed?.[0]?.weights?.mode ? ` Weights ${r.changed[0].weights.mode}.` : ''));
      addPeers.replaceChildren(done?.peers?.length ? peerResults(done.peers) : '');
      list._shown = null; refresh();
    } catch (e) { addSaid.say(e.message, true); }
    finally { go.disabled = !can || !!(shown?.entail_fixed && shown?.lora_fixed); }
  });

  sync.addEventListener('click', async () => {
    if (!await confirm(`Make every peer of ${server.label} that serves ${id}'s container run exactly its adapters? What they have that ${id} does not is removed.`, 'Sync')) return;
    const done = await said.run('Syncing…', () => server.call('POST', at + '/sync'), r => r.peers?.length ? 'Synced.' : 'This server has no peers.');
    peers.replaceChildren(done?.peers?.length ? peerResults(done.peers) : '');
  });
  await poll(signal, 5000, refresh);
}

// ── dynamic adapters ────────────────────────────────────────────────────────

export async function dynamicView(root, server, id, { signal }) {
  const can = server.canManage, at = '/v1/models/' + encodeURIComponent(id) + '/dynamic-adapters';
  const head = h('div'), prefixes = h('div'), said = message(), peers = h('div'), bake = h('div');
  const refreshBtn = h('button', { disabled: !can, title: 'Read the registry now and serve what it names' }, 'Refresh'), sync = h('button', { disabled: !can }, 'Sync to peers');
  root.append(h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, 'Dynamic adapters'), h('span', { class: 'grow' }), refreshBtn, sync, said), head, peers),
    h('div', { class: 'card' }, h('h2', null, 'Prefixes'), h('p', { class: 'muted small' }, 'A prefix is a system prompt with its tools, known here by its hash. Its text is never shown or asked for.'), prefixes), bake);

  let status = null;
  const act = async (doing, work, done) => { const r = await said.run(doing, work, done); if (r) { peers.replaceChildren(r.peers?.length ? peerResults(r.peers) : ''); if (r.prefixes || r.mode) draw(r); } return r; };

  function draw(s) {
    status = s;
    refusal.textContent = s.bake?.refusal ? `A bake cannot run here: ${s.bake.refusal}.` : '';
    if (!following) start.disabled = !can || !!s.bake?.refusal;
    update(head, [s.mode, s.serving, s.serving_refusal, s.candidates, s.candidate_bytes, s.control, s.stats, s.limits, s.loaded, s.purged], () => [
      h('div', { class: 'tiles' }, h('div', { class: 'tile' }, h('div', { class: 'k' }, 'Mode'), h('div', { class: 'v' }, s.mode ?? '–'), h('div', { class: 'd' }, s.serving ? 'serving versions' : s.serving_refusal ? 'not serving: ' + s.serving_refusal : 'not serving')),
        s.candidates ? h('div', { class: 'tile' }, h('div', { class: 'k' }, 'Candidates kept'), h('div', { class: 'v' }, s.candidates), h('div', { class: 'd' }, bytes(s.candidate_bytes))) : null,
        s.stats ? h('div', { class: 'tile' }, h('div', { class: 'k' }, 'Recorded'), h('div', { class: 'v' }, num(s.stats.recorded)), h('div', { class: 'd' }, `${num(s.stats.adapted)} served adapted, ${num(s.stats.control)} control`)) : null,
        s.stats ? h('div', { class: 'tile' }, h('div', { class: 'k' }, 'Prompt tokens saved'), h('div', { class: 'v' }, num(s.stats.saved_tokens)), h('div', { class: 'd' }, `${num(s.stats.loaded_loras)} on the device${s.stats.unloading_loras ? `, ${s.stats.unloading_loras} leaving` : ''}`)) : null),
      s.mode === 'off' || s.loaded === false ? h('p', { class: 'muted small' }, s.loaded === false ? 'The model is not loaded.' : 'They are turned on where the server is started: --dynamic-adapters, or "dynamic_adapters" in the model\'s entry of its --config.') : null,
      s.stats?.skipped && Object.keys(s.stats.skipped).length ? h('p', { class: 'muted small' }, 'Not recorded: ' + Object.entries(s.stats.skipped).map(([k, v]) => `${k.replace(/_/g, ' ')} ${num(v)}`).join(', ')) : null,
      s.purged?.length ? h('p', { class: 'muted small' }, 'Purged: ' + s.purged.map(p => `${short(p.hash)} (${ago(p.at)})`).join(', ')) : null]);
    const list = s.prefixes ?? [];
    if (typing(prefixes)) return;
    update(prefixes, list, () => table(['Prefix', '#Seen', 'Collecting', 'Active', 'Versions', ''], list.map(p => {
      const ph = encodeURIComponent(p.hash);
      return [h('div', null, h('span', { class: 'mono', title: p.hash }, short(p.hash)), h('div', { class: 'muted small' }, 'last ' + ago(p.last_seen))),
        num(p.seen), p.collecting ? `yes${p.candidates_held != null ? `, ${num(p.candidates_held)} held` : ''}` : 'no',
        p.active ? h('div', { class: 'small' }, h('b', null, p.active.version), p.active.loaded ? ' loaded' : ' not loaded', p.active.error ? h('div', { class: 'bad' }, p.active.error) : null, p.active.saved_tokens ? h('div', { class: 'muted' }, `saves ${num(p.active.saved_tokens)} tokens`) : null) : h('span', { class: 'muted' }, 'none'),
        h('div', { class: 'small' }, (p.versions ?? []).map(v => h('div', { class: 'row' }, h('span', { class: 'mono' }, v.version), state(v.state === 'active' ? 'ready' : v.state === 'rejected' ? 'failed' : 'idle', v.state),
          v.gate ? h('span', { class: 'muted' }, typeof v.gate === 'object' ? (v.gate.passed ? 'gate passed' : 'gate failed') : String(v.gate)) : null,
          ['ready', 'previous'].includes(v.state) || (v.state === 'rejected' && v.forced) ? h('button', { disabled: !can, onclick: async () => {
            if (await confirm(`Serve ${v.version} for prefix ${short(p.hash)} of ${id} on ${server.label} from its next request? It is repeated on the peers.`, 'Activate', false))
              act(`Activating ${v.version}…`, () => server.call('POST', `${at}/${ph}/activate`, { version: v.version }), `${v.version} is served.`);
          } }, 'Activate') : null))),
        h('div', { class: 'row' },
          h('button', { disabled: !can, onclick: () => { bakeFor(p.hash); } }, 'Bake…'),
          p.active ? h('button', { disabled: !can, onclick: async () => { if (await confirm(`Stop serving a version for prefix ${short(p.hash)} of ${id} on ${server.label}? Its versions stay on disk.`, 'Stop serving')) act('Stopping…', () => server.call('DELETE', `${at}/${ph}`), 'Not served now.'); } }, 'Stop serving') : null,
          h('button', { class: 'danger', disabled: !can, onclick: async () => { if (await confirm(`Delete the candidates and counts of prefix ${short(p.hash)} of ${id} on ${server.label}? The active version stops being served too.`, 'Delete candidates')) act('Deleting…', () => server.call('DELETE', `${at}/${ph}${qs({ candidates: 'true' })}`), 'Deleted.'); } }, 'Delete candidates'),
          h('button', { class: 'danger', disabled: !can, onclick: async () => { if (await confirm(`Purge prefix ${short(p.hash)} of ${id} on ${server.label} and its peers: every version, candidate and count. This cannot be undone.`, 'Purge')) act('Purging…', () => server.call('DELETE', `${at}/${ph}${qs({ purge: 'true' })}`), 'Purged.'); } }, 'Purge'))];
    }), s.mode === 'off' ? '' : 'No prefix seen yet.'));
  }

  async function refresh() {
    try { draw(await server.get(at, { signal })); }
    catch (e) { if (!signal.aborted) update(head, { failed: e.message }, () => problem(e)); }
  }

  // ── a bake ──
  const prefix = h('select', { id: 'bk-prefix' });
  const opt = (key, value, label) => [h('label', { for: 'bk-' + key }, label), h('input', { id: 'bk-' + key, inputmode: 'decimal', value: String(value), 'data-key': key })];
  const flag = (key, label) => [h('label', { for: 'bk-' + key }, label), h('input', { type: 'checkbox', id: 'bk-' + key, 'data-key': key })];
  const options = h('div', { class: 'form' }, h('label', { for: 'bk-prefix' }, 'Prefix'), prefix,
    opt('steps', 60, 'Steps'), opt('rank', 8, 'Rank'), opt('alpha', 16, 'Alpha'), opt('lr', 0.002, 'Learning rate'), opt('min_seen', 20, 'Calls seen at least'),
    opt('holdout', 0.2, 'Held out'), opt('min_pass', 0.9, 'Pass rate to keep'), flag('activate', 'Serve it if it passes'), flag('force', 'Keep it even if the gate fails'), flag('dry_run', 'Only say what it would do'));
  const start = h('button', { class: 'primary', disabled: !can }, 'Start the bake'), cancel = h('button', { class: 'danger', disabled: !can, hidden: true }, 'Cancel the bake'), bakeSaid = message();
  const refusal = h('p', { class: 'note small' }), job = h('div'), log = h('pre', { class: 'log' }), losses = lineChart({ format: v => v.toFixed(4), at: (i) => `step ${i + 1}` });
  bake.append(h('div', { class: 'card' }, h('h2', null, 'Bake a version on the server'), h('p', { class: 'muted small' }, 'Trains a small LoRA for one prefix from the replies held for it, checks it on held-out ones, and keeps it as ready.'),
    options, refusal, h('div', { class: 'row gap-top' }, start, cancel, bakeSaid), job, losses, log));
  losses.hidden = true; log.hidden = true;

  function bakeFor(hash, show = true) {
    const list = status?.prefixes ?? [];
    bake.hidden = !list.length && !following;
    prefix.replaceChildren(...list.map(p => h('option', { value: p.hash }, `${short(p.hash)} · seen ${num(p.seen)}`)));
    prefix.value = hash;
    if (show) { prefix.focus(); prefix.scrollIntoView({ block: 'center' }); }
  }
  let next = 0, following = false;
  async function follow() {
    if (following) return; following = true;
    try {
      while (!signal.aborted) {
        let j;
        try { j = await server.get(`${at}/bake${qs({ since: next })}`, { signal }); }
        catch (e) { if (e.status === 404) { job.replaceChildren(h('p', { class: 'muted small' }, 'No bake since the model was loaded.')); return; } throw e; }
        bake.hidden = false;
        if (j.log?.length) { log.hidden = false; log.textContent += j.log.join('\n') + '\n'; log.scrollTop = log.scrollHeight; }
        next = j.log_next ?? next;
        if (j.losses?.length) { losses.hidden = false; losses.show(j.losses); }
        const running = ['queued', 'running'].includes(j.state);
        cancel.hidden = !running; start.disabled = !can || running || !!status?.bake?.refusal;
        job.replaceChildren(h('p', null, state(running ? 'loading' : ['ready', 'activated', 'dry_run'].includes(j.state) ? 'ready' : ['failed', 'rejected'].includes(j.state) ? 'failed' : 'idle', j.state),
          j.phase ? ` · ${j.phase}` : '', j.steps ? ` · step ${num(j.step)} of ${num(j.steps)}` : '', j.prefix ? ` · prefix ${short(j.prefix)}` : '', j.version ? ` · ${j.version}` : '',
          j.saved_tokens_per_request ? ` · saves ${num(j.saved_tokens_per_request)} tokens a request` : '', j.seconds?.total ? ` · ${num(j.seconds.total, 1)} s` : ''),
          j.error ? h('p', { class: 'bad' }, j.error) : '', j.peers?.length ? peerResults(j.peers) : '');
        if (!running) { refresh(); return; }
        await sleep(1000, signal);
      }
    } catch (e) { if (!signal.aborted) bakeSaid.say(e.message, true); }
    finally { following = false; }
  }

  start.addEventListener('click', async () => {
    if (!prefix.value) return bakeSaid.say('Choose a prefix (Bake… beside one).', true);
    const body = { prefix: prefix.value };
    for (const el of options.querySelectorAll('[data-key]')) {
      if (el.type === 'checkbox') { if (el.checked) body[el.dataset.key] = true; }
      else if (el.value.trim() !== '') { const v = Number(el.value.trim()); if (!Number.isFinite(v)) return bakeSaid.say(`${el.dataset.key} is a number.`, true); body[el.dataset.key] = v; }
    }
    if (!await confirm(`Start a bake of prefix ${short(prefix.value)} on ${server.label}? It takes a share of the device while requests run.`, 'Start', false)) return;
    next = 0; log.textContent = '';
    if (await bakeSaid.run('Starting…', () => server.call('POST', at + '/bake', body), 'Started.')) follow();
  });
  cancel.addEventListener('click', async () => { if (await confirm(`Cancel the bake running on ${server.label}?`, 'Cancel the bake')) bakeSaid.run('Cancelling…', () => server.call('DELETE', at + '/bake'), 'Cancelled.'); });
  refreshBtn.addEventListener('click', () => act('Reading the registry…', () => server.call('POST', at + '/refresh'), 'Read.'));
  sync.addEventListener('click', async () => { if (await confirm(`Send ${id}'s finished versions on ${server.label} to every peer serving its container, and make them match?`, 'Sync')) act('Syncing…', () => server.call('POST', at + '/sync'), r => r.peers?.length ? 'Synced.' : 'This server has no peers.'); });

  await refresh();
  bakeFor(status?.prefixes?.[0]?.hash ?? '', false);
  follow().then(() => { if (log.textContent) bake.hidden = false; });
  await poll(signal, 4000, refresh);
}
