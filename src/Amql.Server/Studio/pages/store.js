import { h, poll, update, table, bytes, num, message, confirm, problem } from '../lib.js';
import { meter } from '../charts.js';
import { uploads, changed, send, fromInput, fromDrop, nameProblem, travels, foldedIn } from '../upload.js';
import { updateResult } from './container.js';
import { badge } from './micro.js';

export default async function (root, { server, signal }) {
  const can = server.canManage, list = h('div'), where = h('span', { class: 'muted small wrap' }), said = message(), sending = h('div'), chosenText = h('span', { class: 'muted' }), sendSaid = message();
  const name = h('input', { id: 's-name', placeholder: "the folder's name" }), drops = h('div', { class: 'small' }), go = h('button', { class: 'primary', disabled: true }, 'Send');
  const pick = h('input', { type: 'file', webkitdirectory: '', multiple: true, hidden: true, disabled: !can });
  const mode = h('select', { id: 's-mode' }, h('option', { value: 'new' }, 'Refuse: send it under a new name'), h('option', { value: 'replace' }, 'Replace it (not one that is served)'), h('option', { value: 'update' }, 'Update the served container'));
  const drop = h('div', { class: 'drop' }, h('p', null, 'Drop a container folder here, or ', h('button', { disabled: !can, onclick: () => pick.click() }, 'Choose a folder…')), chosenText, pick);
  root.append(h('h1', null, 'Store'), h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, 'Containers'), where, h('span', { class: 'grow' }), said), list),
    h('div', { class: 'card' }, h('h2', null, 'Send a container from this computer'), drop,
      h('div', { class: 'form' }, h('label', { for: 's-name' }, 'Name in the store'), name, h('label', { for: 's-mode' }, 'If the store has it'), mode,
        h('div', { class: 'help', id: 's-mode-help' }), h('label', { hidden: true, id: 's-drops-l' }, 'Folded adapters to drop'), drops),
      h('div', { class: 'row' }, go, sendSaid), sending));
  root.querySelector('.form').style.margin = '12px 0';
  const help = root.querySelector('#s-mode-help'), dropsLabel = root.querySelector('#s-drops-l');

  let chosen = null, store = [];
  const helps = { new: 'A container of that name already in the store is left as it is, and the send is refused.', replace: 'The one in the store is replaced. One a model serves is refused: update it instead.',
    update: 'A new version of the container in the store: only the 16 MiB blocks that differ from it are sent, and the models served from it take the new files up, swapping weights in place where only they changed.' };
  async function showMode() {
    help.textContent = helps[mode.value];
    drops.replaceChildren(); dropsLabel.hidden = true;
    if (mode.value !== 'update' || !chosen) return;
    const folded = await foldedIn(chosen), c = store.find(x => x.name === name.value.trim());
    if (!folded.length || !c?.models.length) return;
    const running = new Set();
    for (const m of c.models) try { const a = await server.get(`/v1/models/${encodeURIComponent(m)}/adapters`); [...a.entail, ...a.lora].forEach(x => running.add(x.name)); } catch { /* not readable: offer none */ }
    const offer = folded.filter(n => running.has(n));
    if (!offer.length) return;
    dropsLabel.hidden = false;
    drops.replaceChildren(h('div', { class: 'muted' }, 'These are folded into the update and still run beside it: drop them in the same step so they do not count twice.'),
      ...offer.map(n => h('label', { class: 'row' }, h('input', { type: 'checkbox', checked: true, value: n }), n)));
  }
  mode.addEventListener('change', showMode); name.addEventListener('change', showMode); showMode();
  function choose(c) {
    if (!c) return sendSaid.say('Drop one folder.', true);
    if (!c.files.some(f => f.path === 'index.json')) { chosen = null; go.disabled = true; chosenText.textContent = ''; return sendSaid.say(`${c.folder} is not a container: it has no index.json.`, true); }
    const files = c.files.filter(f => travels(f.path));
    chosen = files; go.disabled = !can; sendSaid.say('');
    chosenText.textContent = `${c.folder}: ${num(files.length)} files, ${bytes(files.reduce((a, f) => a + f.file.size, 0))}`;
    name.value = c.folder.replace(/[^A-Za-z0-9._\-+]/g, '-').replace(/^\.+/, '').slice(0, 128);
    const known = store.find(x => x.name === name.value);
    if (known && mode.value === 'new') mode.value = known.models.length ? 'update' : 'replace';
    showMode();
  }
  pick.addEventListener('change', () => { if (pick.files.length) choose(fromInput(pick.files)); });
  drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', async e => { e.preventDefault(); drop.classList.remove('over'); if (can) try { choose(await fromDrop(e.dataTransfer.items)); } catch (x) { sendSaid.say(x.message ?? 'The folder could not be read.', true); } });
  go.addEventListener('click', async () => {
    const n = name.value.trim(), wrong = nameProblem(n);
    if (wrong) return sendSaid.say(wrong, true);
    if (uploads.some(u => u.running && u.server === server && u.name === n)) return sendSaid.say('That one is being sent already.', true);
    const known = store.find(x => x.name === n), dropped = [...drops.querySelectorAll('input:checked')].map(i => i.value);
    if (mode.value === 'replace' && known && !await confirm(`Replace ${n} (${bytes(known.bytes)}) in the store of ${server.label} with this folder?`, 'Replace')) return;
    if (mode.value === 'update' && known?.models.length && !await confirm(`Update ${n} on ${server.label} while it serves ${known.models.join(', ')}? They take the new files up as soon as it is checked: requests wait, or the weights are swapped between two steps.${dropped.length ? ` ${dropped.join(', ')} leave their adapters in the same step.` : ''}`, 'Update', false)) return;
    sendSaid.say('');
    send(server, n, chosen, mode.value === 'replace', { update: mode.value === 'update', dropAdapters: dropped });
  });

  function showSending() {
    const mine = uploads.filter(u => u.server === server);
    sending.replaceChildren(mine.length ? table(['Container', 'Progress', ''], mine.map(u => [h('b', null, u.name),
      u.error ? h('span', { class: 'bad wrap' }, u.error) : h('div', { class: 'wrap' }, meter(u.total ? 100 * u.done / u.total : 100, true), h('div', { class: 'muted small' }, u.phase + (u.running && u.sent ? ` · ${bytes(u.sent / ((performance.now() - u.began) / 1000))}/s` : '')),
        u.skipped ? h('div', { class: 'muted small' }, `${bytes(u.skipped)} did not have to be sent${u.compared ? ' (the same as the server\'s blocks)' : ' (it had arrived before)'}`) : null, u.result && u.update ? updateResult(u.result) : null),
      u.running ? h('div', { class: 'row' }, h('button', { onclick: u.stop }, 'Stop')) : u.error ? '' : h('a', { href: '#models?add=' + encodeURIComponent(u.name) }, 'Add as a model…')]), '') : '');
  }
  changed.addEventListener('change', () => { showSending(); if (!uploads[0]?.running) refresh(); }, { signal });
  showSending();

  const at = n => '/amql/containers/' + encodeURIComponent(n);
  async function refresh() {
    try {
      const s = await server.get('/amql/containers', { signal });
      store = s.data;
      where.textContent = `${s.store} · ${bytes(s.free_bytes)} free`;
      update(list, [s.data, s.incoming], () => [table(['Container', '#Size', '#Files', 'Served as', ''], s.data.map(c => [
        h('div', { class: 'wrap' }, h('a', { href: '#container?name=' + encodeURIComponent(c.name) }, h('b', null, c.name)), c.kind === 'micromodel' ? [' ', badge()] : null, c.versions?.length > 1 ? h('div', { class: 'muted small' }, `${c.versions.length} versions kept`) : null),
        bytes(c.bytes), num(c.files), h('span', { class: 'wrap' }, c.models.join(', ')),
        h('div', { class: 'row' }, h('a', { href: '#models?add=' + encodeURIComponent(c.name) }, 'Add as a model…'),
          h('button', { class: 'danger', disabled: !can || c.models.length > 0, title: c.models.length ? 'A model is served from it: remove the model first' : null, onclick: async () => {
            if (await confirm(`Delete ${c.name} (${bytes(c.bytes)}) from this server's disk?\nThis cannot be undone.`, 'Delete')) said.run(`Deleting ${c.name}…`, () => server.call('DELETE', at(c.name)), `${c.name} is deleted.`).then(refresh);
          } }, 'Delete'))]), 'The store is empty.'),
        ...(s.incoming.length ? [h('h2', null, 'Arriving'), table(['Container', 'Received', ''], s.incoming.map(u => [u.name, `${bytes(u.received)} of ${bytes(u.bytes)}`,
          h('div', { class: 'row' }, h('button', { class: 'danger', disabled: !can, onclick: async () => {
            if (await confirm(`Discard what has arrived of ${u.name}? A send that is still going fails.`, 'Discard')) said.run('Discarding…', () => server.call('DELETE', at(u.name) + '/upload'), 'Discarded.').then(refresh);
          } }, 'Discard'))]), '')] : [])]);
    } catch (e) { if (!signal.aborted) update(list, { failed: e.message }, () => problem(e)); }
  }
  await poll(signal, 4000, refresh);
}
