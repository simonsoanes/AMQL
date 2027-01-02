// One container of the model store: its settings, its versions (kept, released, gone back to) and folding a model's
// adapters into it (docs/server.md, "Folding adapters into the container", "Keeping an old version").
import { h, tabs, table, bytes, num, message, confirm, problem, update, poll } from '../lib.js';
import { settingsView } from '../settings.js';
import { explorerView } from '../explorer.js';

const at = n => '/amql/containers/' + encodeURIComponent(n);

/** What a commit of an update or a revert did to the models served from the container. */
export function updateResult(r) {
  if (!r) return '';
  const swapped = r.swapped ?? [], reloaded = r.reloaded ?? [];
  return h('div', { class: 'small' },
    swapped.length ? h('p', null, 'Weights swapped in place: ' + swapped.map(s => `${s.model} (${s.mode}${s.held_ms != null ? `, held ${num(s.held_ms)} ms` : ''})`).join(', ') + '.') : null,
    reloaded.length ? h('p', null, 'Loaded again: ' + reloaded.join(', ') + '.') : null,
    r.outage_ms != null ? h('p', null, `Requests were held for at most ${num(r.outage_ms)} ms.`) : null,
    r.dropped_adapters?.length ? h('p', null, 'Adapters dropped: ' + r.dropped_adapters.map(d => typeof d === 'string' ? d : d.name ?? JSON.stringify(d)).join(', ') + '.') : null,
    r.effective_weights_unchanged != null ? h('p', null, r.effective_weights_unchanged ? 'The weights each model computes with are unchanged.' : 'The weights the models compute with have changed.') : null,
    r.model_states?.some(s => s.state !== 'changed') ? h('p', { class: 'bad' }, r.model_states.filter(s => s.state !== 'changed').map(s => `${s.model}: ${s.state}${s.detail ? ' (' + s.detail + ')' : ''}`).join('; ')) : null);
}

export default async function (root, { server, signal, query }) {
  const name = query.get('name');
  if (!name) { root.append(h('h1', null, 'Container'), h('p', { class: 'muted' }, 'Choose a container on the Store page.')); return; }
  root.append(h('p', { class: 'small' }, h('a', { href: '#store' }, '← Store')), h('h1', null, name));
  const entries = [
    ['Settings', pane => settingsView(pane, server, at(name), { signal })],
    ['Versions', pane => versions(pane, server, name, signal)],
    ['Fold adapters', pane => fold(pane, server, name, signal)],
    ['Add an expert', pane => addExpert(pane, server, name, signal)],
    ['Explorer', pane => explorerView(pane, server, at(name) + '/explore', { signal })],
  ];
  const names = entries.map(e => e[0].toLowerCase().replace(/\s+/g, '-'));
  const t = tabs(entries, Math.max(0, names.indexOf(query.get('tab'))), i => history.replaceState(null, '', `#container?name=${encodeURIComponent(name)}&tab=${names[i]}`));
  root.append(t.bar, ...t.panes);
}

async function versions(root, server, name, signal) {
  const can = server.canManage, list = h('div'), said = message(), result = h('div');
  root.append(h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, 'Versions'), said), h('p', { class: 'muted small' },
    'An update of a served container is a new version beside the old. A version nothing serves is deleted at the next listing unless it is the newest or kept.'), list, result));
  async function refresh() {
    try {
      const s = await server.get('/amql/containers', { signal });
      const c = s.data.find(x => x.name === name);
      if (!c) return update(list, 'gone', () => h('p', { class: 'muted' }, 'The store has no container of this name.'));
      const newest = Math.max(...(c.versions ?? []).map(v => v.version));
      const served = c.models.length > 0;
      update(list, c.versions, () => table(['Version', 'Served by', 'Kept until', ''], (c.versions ?? []).map(v => {
        const until = h('input', { type: 'datetime-local', 'aria-label': `Keep version ${v.version} until`, disabled: !can });
        const d = new Date(Date.now() + 7 * 86400000); d.setSeconds(0, 0);
        until.value = new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
        return [h('div', null, h('b', null, v.version === 1 ? '1 (the plain folder)' : String(v.version)), v.version === newest ? h('div', { class: 'muted small' }, 'newest') : null),
          v.models.join(', ') || h('span', { class: 'muted' }, 'nothing'),
          v.retained_until ? new Date(v.retained_until).toLocaleString() : h('span', { class: 'muted' }, '–'),
          h('div', { class: 'row' }, until,
            h('button', { disabled: !can, onclick: () => {
              if (!until.value) return said.say('Choose when to keep it until.', true);
              said.run(`Keeping version ${v.version}…`, () => server.call('POST', `${at(name)}/versions/${v.version}/retain`, { until: new Date(until.value).toISOString() }), `Version ${v.version} is kept.`).then(() => { list._shown = null; refresh(); });
            } }, 'Keep'),
            v.retained_until ? h('button', { disabled: !can, onclick: async () => {
              if (await confirm(`Keep version ${v.version} of ${name} on ${server.label} no longer? It is deleted at once unless it is the newest or served.`, 'Release')) said.run('Releasing…', () => server.call('DELETE', `${at(name)}/versions/${v.version}/retain`), r => r?.deleted ? `Version ${v.version} is deleted.` : `Version ${v.version} is no longer kept.`).then(() => { list._shown = null; refresh(); });
            } }, 'Release') : null,
            served && v.models.length === 0 ? h('button', { class: 'danger', disabled: !can, onclick: async () => {
              if (!await confirm(`Put every model served from ${name} on ${server.label} (${c.models.join(', ')}) onto version ${v.version}? Each keeps its own adapters. Weights are swapped in place where they can be, else the models load again.`, 'Go back')) return;
              const r = await said.run(`Going back to version ${v.version}…`, () => server.call('POST', `${at(name)}/commit`, { update: true, revert_to: v.version }), `The models serve version ${v.version}.`);
              result.replaceChildren(updateResult(r)); list._shown = null; refresh();
            } }, 'Go back to it') : null)];
      }), 'No versions.'));
    } catch (e) { if (!signal.aborted) update(list, { failed: e.message }, () => problem(e)); }
  }
  await poll(signal, 5000, refresh);
}

async function fold(root, server, name, signal) {
  const can = server.canManage, said = message(), result = h('div');
  const model = h('select', { id: 'f-model' }), adapters = h('div'), as = h('input', { id: 'f-as', autocomplete: 'off', placeholder: `empty: an update of ${name}` });
  const trained = h('input', { type: 'checkbox', id: 'f-trained' }), go = h('button', { class: 'primary', disabled: true }, 'Fold');
  root.append(h('div', { class: 'card' }, h('h2', null, 'Fold adapters into the container'), h('p', { class: 'muted small' },
    'Writes the container with some of a loaded model\'s adapters made part of it: LoRAs added into the stored matrices at the weight they are served at, Entail adapters attached. Staged as an update of this container (commit it below, which drops the folded adapters from the models in the same step) or written as a new container.'),
  h('div', { class: 'form' }, h('label', { for: 'f-model' }, 'Model'), model, h('label', null, 'Adapters'), adapters,
    h('label', { for: 'f-trained' }, 'Its trained weights too'), trained, h('label', { for: 'f-as' }, 'As a new container'), as),
  h('div', { class: 'row gap-top' }, go, said), result));

  let c;
  try { c = (await server.get('/amql/containers', { signal })).data.find(x => x.name === name); }
  catch (e) { if (!signal.aborted) said.say(e.message, true); return; }
  if (!c?.models.length) { said.say('No model is served from this container, so there is nothing to fold.'); return; }
  model.replaceChildren(...c.models.map(m => h('option', null, m)));
  let running = [];
  async function choose() {
    adapters.replaceChildren(h('span', { class: 'muted small' }, 'Reading…'));
    try {
      const a = await server.get(`/v1/models/${encodeURIComponent(model.value)}/adapters`, { signal });
      running = [...a.lora.map(x => ({ ...x, kind: 'LoRA' })), ...a.entail.map(x => ({ ...x, kind: 'Entail' }))];
      adapters.replaceChildren(running.length ? h('div', null, running.map((x, i) => h('label', { class: 'row small' }, h('input', { type: 'checkbox', 'data-i': i }), `${x.name} (${x.kind}${x.kind === 'LoRA' ? `, weight ${x.weight}` : ''})`)))
        : h('span', { class: 'muted small' }, `${model.value} runs no adapters.`));
      go.disabled = !can;
    } catch (e) { adapters.replaceChildren(h('span', { class: 'bad small' }, e.message)); }
  }
  model.addEventListener('change', choose); await choose();

  go.addEventListener('click', async () => {
    const names = [...adapters.querySelectorAll('input:checked')].map(i => running[i.dataset.i].name);
    if (!names.length && !trained.checked) return said.say('Choose the adapters to fold, or its trained weights.', true);
    const newName = as.value.trim() || null;
    if (!await confirm(`Fold ${[...names, trained.checked ? 'the trained weights' : null].filter(Boolean).join(', ')} of ${model.value} into ${newName ? 'a new container ' + newName : 'an update of ' + name} on ${server.label}?`, 'Fold', false)) return;
    go.disabled = true;
    const r = await said.run('Folding (the answer comes when it is written)…', () => server.call('POST', at(name) + '/fold', { model: model.value, adapters: names, as: newName ?? undefined, trained: trained.checked || undefined }),
      r => r.staged ? 'Written and staged as an update. Commit it to serve it.' : `Written as ${r.name}.`);
    go.disabled = !can;
    if (!r) return;
    const commit = h('button', { class: 'primary', disabled: !can }), commitSaid = message(), after = h('div');
    commit.textContent = 'Commit the update';
    result.replaceChildren(h('div', { class: 'gap-top' }, h('p', { class: 'small' }, `${num(r.tensors?.length ?? r.tensors ?? 0)} tensors changed.`, r.notes?.length ? ' ' + r.notes.join(' ') : ''),
      r.staged ? h('div', { class: 'row' }, commit, commitSaid) : h('a', { href: '#container?name=' + encodeURIComponent(r.name) }, `Open ${r.name}`), after));
    commit.addEventListener('click', async () => {
      if (!await confirm(`Serve the folded ${name} on ${server.label}? ${names.length ? `${names.join(', ')} leave the models' adapter lists in the same step.` : ''}`, 'Commit', false)) return;
      commit.disabled = true;
      const done = await commitSaid.run('Committing…', () => server.call('POST', at(name) + '/commit', { update: true, files: r.files.map(f => ({ path: f.path, sha256: f.sha256 })), drop_adapters: names }), 'Committed.');
      after.replaceChildren(updateResult(done));
      if (!done) commit.disabled = false; else choose();
    });
  });
}

// A new named expert in every routed layer (docs/expert-training.md, "Adding an expert"): each layer's a copy of a concept's
// strongest expert there, with its router row; staged as an update of this container (committed below) or a new container.
async function addExpert(root, server, name, signal) {
  const can = server.canManage, said = message(), result = h('div'), added = h('div');
  const expert = h('input', { id: 'x-name', autocomplete: 'off', placeholder: 'e.g. python-plus' }), from = h('select', { id: 'x-from' });
  const sources = h('input', { id: 'x-sources', autocomplete: 'off', placeholder: 'optional: 12:3, 20:117' }), as = h('input', { id: 'x-as', autocomplete: 'off', placeholder: `empty: an update of ${name}` });
  const go = h('button', { class: 'primary', disabled: !can }, 'Add the expert');
  root.append(h('div', { class: 'card' }, h('h2', null, 'Add an expert'), h('p', { class: 'muted small' },
    'Adds a new expert, named, to every routed layer: each layer\'s starts as a copy of the concept\'s strongest expert there, with its row of the router, so it routes as that expert does until it is trained. ' +
    'Then train it (the Train link below, or Train with What to train: Chosen experts, the new name, and Their router rows too) so it learns the topic and the router learns to send the topic to it. ' +
    'A new expert changes the model\'s shapes: the models served from this container are loaded again when the update is committed.'),
  h('div', { class: 'form' }, h('label', { for: 'x-name' }, 'Name'), expert, h('label', { for: 'x-from' }, 'Copied from'), from,
    h('label', { for: 'x-sources' }, 'Sources in its place'), sources, h('label', { for: 'x-as' }, 'As a new container'), as),
  h('div', { class: 'row gap-top' }, go, said), result, added));

  let map = null;
  try {
    const x = await server.get(at(name) + '/explore', { signal });
    map = x.experts && !x.experts.error ? x.experts : null;
    const had = await server.get(at(name) + '/experts', { signal });
    if (had.added?.length) added.replaceChildren(h('h3', null, 'Experts added before'), table(['Name', '#Index', 'From'], had.added.map(a => [a.name, num(a.index), a.concept ?? 'named experts']), 'None.'));
  } catch (e) { if (!signal.aborted) said.say(e.message, true); }
  from.append(h('option', { value: '' }, map ? 'named experts only (below)' : 'the model has no expert map: name the sources below'),
    ...(map?.concepts ?? []).map(c => h('option', { value: c.name }, c.name)),
    ...Object.keys(map?.groups ?? {}).filter(g => !(map.concepts ?? []).some(c => c.name === g)).map(g => h('option', { value: g }, `${g} (group)`)));

  go.addEventListener('click', async () => {
    const n = expert.value.trim(), list = sources.value.split(',').map(x => x.trim()).filter(Boolean), newName = as.value.trim() || null;
    if (!n) return said.say('Name the new expert.', true);
    if (!from.value && !list.length) return said.say('Choose a concept to copy from, or name a source expert (layer:expert) for every routed layer.', true);
    if (!await confirm(`Add expert ${n} to every routed layer of ${newName ? 'a new container ' + newName : 'an update of ' + name} on ${server.label}?`, 'Add', false)) return;
    go.disabled = true;
    const r = await said.run('Writing the container (the answer comes when it is written)…',
      () => server.call('POST', at(name) + '/experts', { name: n, from: from.value || undefined, from_experts: list.length ? list : undefined, as: newName ?? undefined }),
      r => `${r.expert} is expert ${r.index} of every routed layer (${r.experts} now). ` + (r.staged ? 'Staged as an update: commit it to serve it.' : `Written as ${r.name}.`));
    go.disabled = !can;
    if (!r) return;
    const commit = h('button', { class: 'primary', disabled: !can }, 'Commit the update'), commitSaid = message(), after = h('div');
    result.replaceChildren(h('div', { class: 'gap-top' }, r.notes?.length ? h('p', { class: 'small' }, r.notes.join(' ')) : '',
      r.staged ? h('div', { class: 'row' }, commit, commitSaid) : h('div', { class: 'row' }, h('a', { href: '#container?name=' + encodeURIComponent(r.name) }, `Open ${r.name}`),
        h('a', { href: '#train?' + new URLSearchParams({ container: r.name, experts: `${r.expert}:${r.routed_layers}`, routes: '1' }) }, `Train ${r.expert}`)), after));
    commit.addEventListener('click', async () => {
      if (!await confirm(`Serve ${name} with expert ${r.expert} on ${server.label}? The models served from it are loaded again.`, 'Commit', false)) return;
      commit.disabled = true;
      const done = await commitSaid.run('Committing…', () => server.call('POST', at(name) + '/commit', { update: true, files: r.files.map(f => ({ path: f.path, sha256: f.sha256 })) }), 'Committed.');
      after.replaceChildren(updateResult(done));
      if (!done) commit.disabled = false;
    });
  });
}
