import { badge } from './micro.js';
import { h, poll, update, table, num, state, message, confirm, problem } from '../lib.js';

export default async function (root, { server, signal, query }) {
  const list = h('div'), said = message(), can = server.canManage;
  const container = h('select'), id = h('input', { placeholder: "the container's name" }), load = h('input', { type: 'checkbox', checked: true }), added = message();
  const add = h('button', { class: 'primary', disabled: !can }, 'Add model');
  root.append(h('h1', null, 'Models'), h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, 'On this server'), said), list),
    h('div', { class: 'card' }, h('h2', null, 'Add a model from the store'), h('div', { class: 'form' },
      h('label', { for: 'm-container' }, 'Container'), Object.assign(container, { id: 'm-container' }),
      h('label', { for: 'm-id' }, 'Name requests use'), Object.assign(id, { id: 'm-id' }),
      h('label', { for: 'm-load' }, 'Load it now'), Object.assign(load, { id: 'm-load' })),
      h('div', { class: 'row' }, add, added)));
  add.style.marginTop = '10px';

  let store = [];
  try {
    store = (await server.get('/amql/containers', { signal })).data;
    container.replaceChildren(...store.map(c => h('option', { value: c.path }, c.name + (c.models.length ? ` (serves ${c.models.join(', ')})` : ''))));
    const wanted = store.findIndex(c => c.name === query.get('add'));
    if (wanted >= 0) container.selectedIndex = wanted;
    add.disabled ||= !store.length;
    if (!store.length) added.say('The store is empty. Send a container to it on the Store page.');
  } catch (e) { if (signal.aborted) return; add.disabled = true; added.say(e.message, e.code !== 'no_model_store' && e.code !== 'management_needs_api_key'); }

  const path = m => '/v1/models/' + encodeURIComponent(m);
  async function refresh() {
    try {
      const { data } = await server.get('/v1/models', { signal });
      const rows = data.map(m => ({ id: m.id, state: m.state, error: m.error, busy: m.in_flight, does: m.kind === 'micromodel' ? ['micromodel'] : m.capabilities.filter(c => c !== 'responses').map(c => c === 'chat.completions' ? 'chat' : c),
        images: m.images, thinking: m.thinking, tools: m.tools, context: m.context_length, adapters: m.adapters ?? [], cluster: m.cluster && { state: m.cluster.state, nodes: m.cluster.nodes?.length } }));
      update(list, rows, () => table(['Model', 'State', 'Does', '#Context', 'Adapters', 'Across servers', ''], rows.map(m => {
        const loaded = m.state === 'loaded', moving = ['loading', 'unloading'].includes(m.state);
        const act = (doing, work, done) => said.run(`${doing} ${m.id}…`, work, `${m.id} ${done}.`).then(refresh);
        return [h('div', { class: 'wrap' }, h('a', { href: (m.does.includes('micromodel') ? '#micro?id=' : '#model?id=') + encodeURIComponent(m.id) }, h('b', null, m.id)), m.does.includes('micromodel') ? [' ', badge()] : null, m.error ? h('div', { class: 'bad small' }, m.error) : null),
          h('div', null, state(m.state), m.busy ? h('div', { class: 'muted small' }, `${m.busy} in flight`) : null),
          [...m.does, m.images && 'images', m.tools && 'tools', m.thinking && 'thinking'].filter(Boolean).join(', ') || h('span', { class: 'muted' }, 'known once loaded'),
          num(m.context), h('span', { class: 'wrap' }, m.adapters.join(', ')),
          m.cluster ? h('a', { href: '#cluster?model=' + encodeURIComponent(m.id) }, state(m.cluster.state)) : m.does.some(d => d.startsWith('chat')) ? h('a', { href: '#cluster?model=' + encodeURIComponent(m.id) }, 'Set up…') : '',
          h('div', { class: 'row' },
            loaded || m.state === 'waiting' ? h('button', { disabled: !can, onclick: async () => { if (!m.busy || await confirm(`${m.id} has ${m.busy} requests in flight. It unloads once they finish.`, 'Unload', false)) act('Unloading', () => server.call('POST', path(m.id) + '/unload'), 'is unloaded'); } }, 'Unload')
              : h('button', { disabled: !can || moving, onclick: () => act('Loading', () => server.call('POST', path(m.id) + '/load'), 'is loaded') }, 'Load'),
            h('button', { class: 'danger', disabled: !can || moving, onclick: async () => { if (await confirm(`Take ${m.id} off this server's list? Its container stays on disk.`, 'Remove')) act('Removing', () => server.call('DELETE', path(m.id)), 'is removed'); } }, 'Remove'))];
      }), 'This server has no models.'));
    } catch (e) { if (!signal.aborted) update(list, { failed: e.message }, () => problem(e)); }
  }

  add.addEventListener('click', async () => {
    const c = store[container.selectedIndex], name = id.value.trim() || c.name;
    add.disabled = true;
    try {
      const listed = (await server.get('/v1/models')).data.some(m => m.id === name);
      if (listed && !await confirm(`This server already has a model named ${name}. Replace its settings with this container and the defaults?`, 'Replace')) return;
      await added.run(load.checked ? `Adding and loading ${name}…` : `Adding ${name}…`, () => server.call('PUT', path(name), { path: c.path, load: load.checked }), `${name} is added${load.checked ? ' and loaded' : ''}.`);
      refresh();
    } catch (e) { added.say(e.message, true); }
    finally { add.disabled = false; }
  });
  await poll(signal, 2000, refresh);
}
