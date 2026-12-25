import { h, build, poll, update, table, bytes, num, duration, ago, state, message, confirm, problem } from '../lib.js';

const model = m => '/v1/models/' + encodeURIComponent(m);

export default async function (root, { server, signal, query }) {
  root.append(h('h1', null, 'Cluster'));
  peers(root, server, signal);
  const card = h('div'); root.append(card);
  let info;
  try { info = await server.get('/v1/cluster', { signal }); }
  catch (e) {
    if (signal.aborted) return;
    card.append(h('div', { class: 'card' }, h('h2', null, 'Models across servers'), h('p', { class: e.status === 501 ? 'muted' : 'bad' }, e.message)));
    return;
  }
  const can = server.canManage;
  const host = h('div'), across = h('div'), said = message(), hostSaid = message();
  card.append(h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, 'Models across servers'), said), across), runner(server, signal, query.get('model'), () => refresh()),
    h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, "This server's part"), hostSaid), host, server.config.loopback ? keyForm(server, hostSaid, () => refresh()) : h('p', { class: 'muted small' }, 'Its cluster key is set only from its own machine.')));

  async function refresh() {
    try {
      const [now, listed] = await Promise.all([server.get('/v1/cluster', { signal }), server.get('/v1/models', { signal })]);
      const spread = listed.data.filter(m => m.cluster);
      // next_attempt_in_s falls every second, which is not worth taking the buttons away for.
      update(across, spread.map(m => [m.id, m.state, m.cluster.state, m.cluster.last_error, m.cluster.nodes, m.cluster.refused]), () => table(['Model', 'State', 'Servers', ''], spread.map(m => {
        const c = m.cluster, act = (doing, work, done) => said.run(`${doing} ${m.id}…`, work, done).then(refresh);
        return [h('div', { class: 'wrap' }, h('b', null, m.id), c.context ? h('div', { class: 'muted small' }, `planned for ${num(c.context)} tokens`) : null),
          h('div', { class: 'wrap' }, state(c.state), c.last_error ? h('div', { class: 'bad small' }, c.last_error) : null, c.refused ? h('div', { class: 'small' }, 'A server must be fixed first; waiting will not help.')
            : c.next_attempt_in_s != null ? h('div', { class: 'muted small' }, `tried again within ${duration(Math.max(1, c.next_attempt_in_s))}`) : null),
          h('div', { class: 'wrap' }, (c.nodes ?? []).map(n => h('div', { class: 'small' }, n.state ? state(n.state) : null, ` ${n.address}${n.bytes ? ', holds ' + bytes(n.bytes) : ''}`, n.error ? h('div', { class: 'bad' }, n.error) : null))),
          h('div', { class: 'row' },
            c.state === 'waiting' || c.state === 'failed' ? h('button', { disabled: !can, onclick: () => act('Trying', () => server.call('POST', model(m.id) + '/cluster/retry'), 'Trying now.') }, 'Retry now') : null,
            ['loaded', 'waiting'].includes(m.state) ? h('button', { disabled: !can, onclick: () => act('Unloading', () => server.call('POST', model(m.id) + '/unload'), 'Unloaded.') }, 'Unload')
              : h('button', { disabled: !can || c.state === 'forming', onclick: () => act('Loading', () => server.call('POST', model(m.id) + '/load'), 'Loaded.') }, 'Load'),
            h('button', { disabled: !can, onclick: async () => { if (await confirm(`Run ${m.id} on this server alone? It is unloaded now, and its shares on the other servers are freed.`, 'Run here alone', false)) act('Changing', () => server.call('DELETE', model(m.id) + '/cluster'), `${m.id} loads here alone next time.`); } }, 'Run here alone'))];
      }), 'No model runs across servers.'));
      update(host, [now.listening, now.keys, now.memberships], () => [h('p', null, now.listening ? `Other servers can join it at ${now.listening}.` : 'It accepts no joins (start it with --cluster-listen). It can still coordinate its own models.', ` Keys: ${now.keys.join(', ') || 'none'}.`),
        now.memberships.length ? table(['Holds a share for', 'Model', '#Held', 'Since', ''], now.memberships.map(x => [h('span', { class: 'wrap' }, x.coordinator ?? '–'), x.model, bytes(x.bytes_held), ago(x.since),
          h('div', { class: 'row' }, h('button', { class: 'danger', disabled: !can, onclick: async () => { if (await confirm(`Leave the cluster of ${x.model}? It ends for every server in it, and may ask this one to join again.`, 'Leave')) hostSaid.run('Leaving…', () => server.call('DELETE', '/v1/cluster/memberships/' + encodeURIComponent(x.id)), 'Left.').then(refresh); } }, 'Leave'))]), '') : null]);
    } catch (e) { if (!signal.aborted) said.say(e.message, true); }
  }
  await poll(signal, 2000, refresh);
}

function keyForm(server, said, done) {
  const key = h('input', { type: 'password', autocomplete: 'off', placeholder: 'the same secret on every server', 'aria-label': 'Cluster key' });
  return h('form', { class: 'row', onsubmit: e => { e.preventDefault(); if (key.value) said.run('Setting the key…', () => server.call('PUT', '/v1/cluster/key', { key: key.value }), 'The key is set until this server stops.').then(() => { key.value = ''; done(); }); } }, h('label', { class: 'row' }, 'Cluster key', key), h('button', null, 'Set'));
}

// Peers repeat adapter changes, updates and the like, and are the dashboard's other rows. They are not the nodes a model is spread over.
function peers(root, server, signal) {
  const list = h('div'), said = message(), url = h('input', { placeholder: 'http://10.0.0.2:8000', 'aria-label': "A peer's address" }), add = h('form', { class: 'row', hidden: true }, url, h('button', null, 'Add'));
  root.append(h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, 'Peers'), said), h('p', { class: 'muted small' }, 'Servers that repeat this one’s adapter changes and updates, and that its Dashboard shows.'), list, add));
  let now = [];
  const put = (urls, text) => said.run('Saving…', () => server.call('PUT', '/amql/peers', { peers: urls }), text).then(r => { if (r) show(r); return r; });
  function show(p) {
    now = p.peers.map(x => x.url);
    add.hidden = !p.can_change;
    update(list, [p.peers, p.can_change], () => [table(['Peer', 'Answers', 'Build', 'Models', ''], p.peers.map(x => [h('span', { class: 'wrap' }, x.url), x.reachable === undefined ? '–' : x.reachable ? state('ready') : h('span', { class: 'bad wrap' }, x.error),
      h('span', { class: x.build && x.build !== p.self.build ? 'bad' : null }, build(x.build)), h('span', { class: 'wrap' }, (x.models ?? []).join(', ')),
      p.can_change ? h('div', { class: 'row' }, h('button', { onclick: async () => { if (await confirm(`Take ${x.url} off this server's peers? Nothing on it changes.`, 'Remove')) put(now.filter(u => u !== x.url), 'Removed.'); } }, 'Remove')) : '']), 'No peers.'),
      p.can_change ? null : h('p', { class: 'muted small' }, p.reason)]);
  }
  add.addEventListener('submit', async e => { e.preventDefault(); if (url.value.trim() && await put([...now, url.value.trim()], 'Added.')) url.value = ''; });
  poll(signal, 10000, async () => { try { show(await server.get('/amql/peers', { signal })); } catch (e) { if (!signal.aborted) update(list, { failed: e.message }, () => h('p', { class: e.code === 'management_needs_api_key' ? 'muted' : 'bad' }, e.message)); } });
}

function runner(server, signal, wanted, done) {
  const can = server.canManage, which = h('select', { id: 'c-model' }), nodes = h('textarea', { id: 'c-nodes', rows: 3, class: 'mono', placeholder: '10.0.0.2:7100\n10.0.0.3:7100 12GiB' });
  const own = h('input', { id: 'c-own', placeholder: 'its default, such as 8GiB' }), context = h('input', { id: 'c-context', type: 'number', min: 1, placeholder: "the model's" }), out = h('div'), said = message();
  server.get('/v1/models', { signal }).then(l => {
    which.replaceChildren(...l.data.filter(m => m.kind !== 'micromodel' && (!m.capabilities.length || m.capabilities.includes('chat.completions'))).map(m => h('option', { value: m.id }, m.id)));
    if (wanted) which.value = wanted;
    const set = l.data.find(m => m.id === which.value)?.cluster;
    if (set) nodes.value = set.nodes.map(n => n.address).join('\n');
  }, () => {});
  const spec = () => {
    const list = nodes.value.split(/\n/).map(l => l.trim().split(/\s+/)).filter(l => l[0]).map(([address, ...size]) => size.length ? { address, capacity: size.join('') } : address);
    if (!list.length) throw new Error('Name at least one other server, one a line.');
    return { nodes: list, ...(own.value.trim() ? { capacity: own.value.trim() } : {}), ...(context.value ? { context: Number(context.value) } : {}) };
  };
  const probes = p => table(['Server', 'State', 'Device', '#Free', '#Offers', 'Has the model'], p.nodes.map(n => [n.address, h('div', { class: 'wrap' }, state(n.state), n.error ? h('div', { class: 'bad small' }, n.error) : null), n.device ?? '–', bytes(n.free_bytes), bytes(n.capacity), n.has_container == null ? '–' : n.has_container ? 'yes' : 'no']), '');
  const probe = () => said.run('Asking the servers…', async () => { const s = spec(), p = await server.call('POST', '/v1/cluster/probe', { nodes: s.nodes.map(n => n.address ?? n), container: which.value }); out.replaceChildren(probes(p)); }, '');
  const plan = () => said.run('Planning…', async () => {
    const p = await server.call('POST', model(which.value) + '/cluster/plan', spec());
    out.replaceChildren(p.error ? h('p', { class: 'bad' }, p.error) : '', table(['Server', '#Would hold', '#Of', 'Problem'], (p.nodes ?? []).map(n => [n.address === 'coordinator' ? 'this server' : n.address, bytes(n.bytes), bytes(n.capacity), h('span', { class: 'bad wrap' }, n.error ?? '')]), ''),
      p.plan_text ? h('details', null, h('summary', null, 'The plan, layer by layer'), h('pre', null, p.plan_text)) : '');
  }, 'Nothing has been changed.');
  const apply = async () => {
    let s; try { s = spec(); } catch (e) { return said.say(e.message, true); }
    if (!await confirm(`Spread ${which.value} over this server and ${s.nodes.length} more, and load it? If it is loaded now it is unloaded first.`, 'Apply and load', false)) return;
    await said.run('Forming the cluster; this can take minutes…', () => server.call('PUT', model(which.value) + '/cluster', { ...s, load: true }), 'It runs across the servers.');
    done();
  };
  return h('div', { class: 'card' }, h('h2', null, 'Run a model across servers'), h('div', { class: 'form' }, h('label', { for: 'c-model' }, 'Model'), which, h('label', { for: 'c-nodes' }, 'Other servers'), nodes,
    h('div', { class: 'help' }, 'One a line: the address each accepts joins at (its --cluster-listen) and, if it should not give its default, how much. Each needs the same container, build and cluster key.'),
    h('label', { for: 'c-own' }, 'This server gives'), own, h('label', { for: 'c-context' }, 'Context to plan for'), context),
    h('br'), h('div', { class: 'row' }, h('button', { disabled: !can, onclick: probe }, 'Probe'), h('button', { disabled: !can, onclick: plan }, 'Preview'), h('button', { class: 'primary', disabled: !can, onclick: apply }, 'Apply and load'), said), h('br'), out);
}
