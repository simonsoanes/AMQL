// One model of the server: its settings, adapters, dynamic adapters, the weights trained into it here, and what its container holds.
import { h, tabs, state, problem } from '../lib.js';
import { settingsView } from '../settings.js';
import { adaptersView, dynamicView } from '../adapters.js';
import { trainedView } from '../trained.js';
import { explorerView } from '../explorer.js';

export default async function (root, { server, signal, query }) {
  const id = query.get('id');
  if (!id) { root.append(h('h1', null, 'Model'), h('p', { class: 'muted' }, 'Choose a model on the Models page.')); return; }
  const path = '/v1/models/' + encodeURIComponent(id), title = h('div', { class: 'head' }, h('h1', null, id));
  root.append(h('p', { class: 'small' }, h('a', { href: '#models' }, '← Models')), title);
  let m;
  try { m = await server.get(path, { signal }); }
  catch (e) { if (!signal.aborted) root.append(problem(e)); return; }
  title.append(state(m.state));
  const ctx = { signal, model: m };
  const entries = m.kind === 'micromodel' ? [] : [
    ['Settings', pane => settingsView(pane, server, path, { signal, model: id })],
    ['Adapters', pane => adaptersView(pane, server, id, ctx)],
    ['Dynamic adapters', pane => dynamicView(pane, server, id, ctx)],
    ['Trained', pane => trainedView(pane, server, id, ctx)],
    ['Explorer', pane => explorerView(pane, server, '/amql/models/' + encodeURIComponent(id) + '/explore', ctx)],
  ];
  if (!entries.length) { root.append(h('p', { class: 'muted' }, 'A micromodel has its own page.')); return; }
  const names = entries.map(e => e[0].toLowerCase().replace(/\s+/g, '-'));
  const t = tabs(entries, Math.max(0, names.indexOf(query.get('tab'))), i => history.replaceState(null, '', `#model?id=${encodeURIComponent(id)}&tab=${names[i]}`));
  root.append(t.bar, ...t.panes);
}
