// The frame: which server, which page, and its key.
import { h, Server, askKey, problem } from './lib.js';

// The navigation, in groups; then the pages reached from others (a model, a container), which it does not list.
const groups = [
  ['Servers', [['dashboard', 'Dashboard'], ['monitor', 'Monitor'], ['cluster', 'Cluster'], ['server', 'Server']]],
  ['Models', [['models', 'Models'], ['store', 'Store'], ['micro', 'Micromodels'], ['playground', 'Playground']]],
  ['Training', [['runs', 'Runs'], ['train', 'Train'], ['validate', 'Validate'], ['drafter', 'Drafter'], ['pipelines', 'Pipelines'], ['builds', 'Builds']]],
];
const inner = [['model', 'Model'], ['container', 'Container'], ['run', 'Run']];
const pages = [...groups.flatMap(g => g[1]), ...inner];
const $ = id => document.getElementById(id);
const self = new Server('');
let servers = [self], current = self, leave = null;

function route() {
  const [name, query] = location.hash.slice(1).split('?');
  return { name: pages.some(p => p[0] === name) ? name : 'dashboard', query: new URLSearchParams(query) };
}

function frame(name) {
  const under = { model: 'models', container: 'store', run: 'runs' }[name] ?? name;
  $('links').replaceChildren(...groups.map(([group, list]) => h('div', { class: 'group', role: 'group', 'aria-label': group }, h('div', { class: 'group-title' }, group),
    list.map(([key, title]) => h('a', { href: '#' + key, 'aria-current': key === under ? 'page' : null }, title)))));
  $('host').textContent = current.label;
  document.title = `${pages.find(p => p[0] === name)[1]} · ${current.label} · AMQL Studio`;
  $('key').hidden = !current.config.needs_key && !current.key;
  $('notice').textContent = current.canManage ? '' : 'Watching only: with no API key set, this server is changed only from its own machine.';
}

async function show() {
  leave?.abort();
  const { signal } = leave = new AbortController();
  const { name, query } = route();
  frame(name);
  const main = $('main'), root = h('div');
  main.replaceChildren(root);
  try {
    const page = await import(`./pages/${name}.js`);
    if (!signal.aborted) await page.default(root, { server: current, servers, signal, query });
  } catch (e) {
    if (!signal.aborted && e.name !== 'AbortError') { console.error(e); root.append(problem(e)); }
  }
}

$('servers').addEventListener('change', e => { current = servers[e.target.selectedIndex]; show(); });
$('key').addEventListener('click', async () => { if (await askKey(current, false)) show(); });
addEventListener('hashchange', show);

await self.loadConfig().catch(() => {});
show();
if (self.config.origins?.length) {
  servers = [self, ...self.config.origins.filter(o => o !== location.origin).map(o => new Server(o))];
  await Promise.all(servers.slice(1).map(s => s.loadConfig(AbortSignal.timeout(4000)).catch(() => {})));
  $('servers').replaceChildren(...servers.map(s => h('option', null, s.base ? `${s.label} (${new URL(s.base).host})` : s.label)));
  $('target').hidden = servers.length < 2;
  if (route().name === 'dashboard') show();   // its rows are the servers
}
