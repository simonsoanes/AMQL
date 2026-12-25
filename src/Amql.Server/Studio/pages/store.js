import { h, poll, update, table, bytes, num, message, confirm, problem } from '../lib.js';
import { meter } from '../charts.js';
import { uploads, changed, send, fromInput, fromDrop, nameProblem, travels } from '../upload.js';

export default async function (root, { server, signal }) {
  const can = server.canManage, list = h('div'), where = h('span', { class: 'muted small wrap' }), said = message(), sending = h('div'), chosenText = h('span', { class: 'muted' }), sendSaid = message();
  const name = h('input', { id: 's-name', placeholder: "the folder's name" }), replace = h('input', { id: 's-replace', type: 'checkbox' }), go = h('button', { class: 'primary', disabled: true }, 'Send');
  const pick = h('input', { type: 'file', webkitdirectory: '', multiple: true, hidden: true, disabled: !can });
  const drop = h('div', { class: 'drop' }, h('p', null, 'Drop a container folder here, or ', h('button', { disabled: !can, onclick: () => pick.click() }, 'Choose a folder…')), chosenText, pick);
  root.append(h('h1', null, 'Store'), h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, 'Containers'), where, h('span', { class: 'grow' }), said), list),
    h('div', { class: 'card' }, h('h2', null, 'Send a container from this computer'), drop,
      h('div', { class: 'form' }, h('label', { for: 's-name' }, 'Name in the store'), name, h('label', { for: 's-replace' }, 'Replace one of the same name'), replace),
      h('div', { class: 'row' }, go, sendSaid), sending));
  root.querySelector('.form').style.margin = '12px 0';

  let chosen = null;
  function choose(c) {
    if (!c) return sendSaid.say('Drop one folder.', true);
    if (!c.files.some(f => f.path === 'index.json')) { chosen = null; go.disabled = true; chosenText.textContent = ''; return sendSaid.say(`${c.folder} is not a container: it has no index.json.`, true); }
    const files = c.files.filter(f => travels(f.path));
    chosen = files; go.disabled = !can; sendSaid.say('');
    chosenText.textContent = `${c.folder}: ${num(files.length)} files, ${bytes(files.reduce((a, f) => a + f.file.size, 0))}`;
    name.value = c.folder.replace(/[^A-Za-z0-9._\-+]/g, '-').replace(/^\.+/, '').slice(0, 128);
  }
  pick.addEventListener('change', () => { if (pick.files.length) choose(fromInput(pick.files)); });
  drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', async e => { e.preventDefault(); drop.classList.remove('over'); if (can) try { choose(await fromDrop(e.dataTransfer.items)); } catch (x) { sendSaid.say(x.message ?? 'The folder could not be read.', true); } });
  go.addEventListener('click', () => {
    const wrong = nameProblem(name.value.trim());
    if (wrong) return sendSaid.say(wrong, true);
    if (uploads.some(u => u.running && u.server === server && u.name === name.value.trim())) return sendSaid.say('That one is being sent already.', true);
    sendSaid.say('');
    send(server, name.value.trim(), chosen, replace.checked);
  });

  function showSending() {
    const mine = uploads.filter(u => u.server === server);
    sending.replaceChildren(mine.length ? table(['Container', 'Progress', ''], mine.map(u => [h('b', null, u.name),
      u.error ? h('span', { class: 'bad' }, u.error) : h('div', { class: 'wrap' }, meter(u.total ? 100 * u.done / u.total : 100, true), h('div', { class: 'muted small' }, u.phase + (u.running && u.sent ? ` · ${bytes(u.sent / ((performance.now() - u.began) / 1000))}/s` : ''))),
      u.running ? h('div', { class: 'row' }, h('button', { onclick: u.stop }, 'Stop')) : u.error ? '' : h('a', { href: '#models?add=' + encodeURIComponent(u.name) }, 'Add as a model…')]), '') : '');
  }
  changed.addEventListener('change', () => { showSending(); if (!uploads[0]?.running) refresh(); }, { signal });
  showSending();

  const at = n => '/amql/containers/' + encodeURIComponent(n);
  async function refresh() {
    try {
      const s = await server.get('/amql/containers', { signal });
      where.textContent = `${s.store} · ${bytes(s.free_bytes)} free`;
      update(list, [s.data, s.incoming], () => [table(['Container', '#Size', '#Files', 'Served as', ''], s.data.map(c => [
        h('div', { class: 'wrap' }, h('b', null, c.name), c.kind === 'micromodel' ? h('span', { class: 'muted' }, ' micromodel') : null, c.versions?.length > 1 ? h('div', { class: 'muted small' }, `${c.versions.length} versions kept`) : null),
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
