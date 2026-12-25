// Pipelines (docs/remote-training.md "Pipelines"): a series of training runs that a server starts one after another,
// baking and committing each result, with this page closed. The runs' data is sent first (Train, Send the data only);
// a step names its server, its run there, how to start it and what to make of it. The keys of the servers the steps
// train on go in the request and stay in the orchestrating server's memory; this page keeps none of them.
import { h, poll, update, table, num, ago, message, confirm, problem } from '../lib.js';
import { runState, runLink, nameProblem } from '../training.js';

const at = n => '/amql/pipelines/' + encodeURIComponent(n);

export default async function (root, { server, servers, signal }) {
  const can = server.canManage, list = h('div'), said = message();
  root.append(h('div', { class: 'head' }, h('h1', null, 'Pipelines'), h('a', { class: 'button', href: '#runs' }, 'Runs')),
    h('p', { class: 'muted small' }, `${server.label} starts each step's run when the one before has finished, bakes it, commits the result into its model store and goes on, with this page closed. A run that fails, is stopped or pauses ends the series there.`),
    h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, 'On this server'), said), list), build(server, servers, signal));

  async function refresh() {
    try {
      const r = await server.get('/amql/pipelines', { signal });
      const ps = (r.pipelines ?? []).sort((a, b) => (Date.parse(b.updated ?? b.created ?? 0) || 0) - (Date.parse(a.updated ?? a.created ?? 0) || 0));
      update(list, ps, () => ps.length ? ps.map(p => pipeline(p)) : h('p', { class: 'muted' }, 'No pipelines yet. Build one below.'));
    } catch (e) { if (!signal.aborted) update(list, { failed: e.message }, () => problem(e)); }
  }
  const going = s => ['running', 'pausing'].includes(s);
  function pipeline(p) {
    const act = (doing, method, path, done) => said.run(doing, () => server.call(method, path), done).then(r => { list._shown = null; refresh(); return r; });
    const button = (text, run, cls) => h('button', { class: cls, disabled: !can, title: can ? null : 'This server is changed only with its API key.', onclick: run }, text);
    return h('div', { class: 'card inner' }, h('div', { class: 'head' }, h('h3', { class: 'wrap' }, p.name, ' ', runState(p.state)),
      h('div', { class: 'row' },
        going(p.state) && p.state !== 'pausing' ? button('Pause', () => act('Asking it to pause…', 'POST', at(p.name) + '/pause', 'The step going is followed to its end and baked; no more start.')) : '',
        going(p.state) ? button('Stop…', async () => { if (await confirm(`Stop the pipeline ${p.name} on ${server.label}? The run going is stopped at its server without saving, and no more start.`, 'Stop')) act('Stopping…', 'POST', at(p.name) + '/stop', 'Stopped.'); }, 'danger') : '',
        !going(p.state) ? button('Delete…', async () => { if (await confirm(`Forget the pipeline ${p.name} on ${server.label}? Its runs and models are kept.`, 'Delete')) act('Deleting…', 'DELETE', at(p.name), 'Deleted.'); }, 'danger') : '')),
      p.message ? h('p', { class: p.state === 'failed' ? 'bad small' : 'muted small' }, p.message) : '',
      table(['Step', 'Run', 'Server', 'State', 'Progress', 'Made', 'Ended'], (p.steps ?? []).map(s => {
        const here = sameServer(server, s.url);
        return [h('span', { class: 'wrap' }, s.title || s.id), here ? h('a', { class: 'wrap', href: runLink('training', s.run) }, s.run) : h('span', { class: 'wrap' }, s.run), h('span', { class: 'wrap' }, host(s.url)),
          h('div', null, runState(s.state), s.message ? h('div', { class: 'muted small wrap' }, s.message) : ''), s.totalSteps ? `step ${num(s.step)} of ${num(s.totalSteps)}` : s.step ? `step ${num(s.step)}` : '–', s.model ?? '–', s.ended ? ago(s.ended) : '–'];
      }), 'No steps.'), h('p', { class: 'muted small' }, `Started ${ago(p.created)}, last changed ${ago(p.updated)}.`));
  }
  await poll(signal, 3000, refresh);
}

const host = url => { try { return new URL(url).host; } catch { return url ?? '–'; } };
const addressOf = s => s.base || location.origin;
const sameServer = (server, url) => { try { return new URL(url).origin === new URL(addressOf(server)).origin; } catch { return false; } };

// ── building one ────────────────────────────────────────────────────────────

function build(server, servers, signal) {
  const can = server.canManage, said = message(), steps = h('div'), name = h('input', { id: 'pl-name', autocomplete: 'off', placeholder: 'pre-train-then-tune' });
  const rows = [];
  const add = h('button', { type: 'button' }, 'Add a step'), go = h('button', { class: 'primary', disabled: !can, title: can ? null : 'This server is changed only with its API key.' }, 'Start the pipeline');
  add.addEventListener('click', () => { rows.push(step(rows.length)); draw(); rows[rows.length - 1].focus(); });

  function draw() { steps.replaceChildren(...rows.map((r, i) => { r.number(i + 1, i > 0, i < rows.length - 1); return r.el; })); if (!rows.length) steps.append(h('p', { class: 'muted small' }, 'No steps yet.')); }

  function step() {
    const self = {};
    const title = h('input', { autocomplete: 'off', placeholder: 'Pre-train', 'aria-label': 'Title' });
    const where = h('select', { 'aria-label': 'Server' }, servers.map((s, i) => h('option', { value: i }, s.base ? s.label : `${s.label} (this page's)`)));
    where.value = String(Math.max(0, servers.indexOf(server)));
    const run = h('select', { 'aria-label': 'Run' }), container = h('select', { 'aria-label': 'Container' }), args = h('input', { autocomplete: 'off', placeholder: '--epochs 3 --lr 1e-5 --seq-len 512', 'aria-label': 'Arguments' });
    const result = h('select', { 'aria-label': 'Result' }, h('option', { value: 'update' }, 'Update the model it trained'), h('option', { value: 'new' }, 'Make a new model'), h('option', { value: 'none' }, 'Nothing: keep the run'));
    const as = h('input', { autocomplete: 'off', placeholder: 'name of the new model', 'aria-label': 'New model', disabled: true }), best = h('input', { type: 'checkbox', 'aria-label': 'Bake the best held-out weights' }), note = h('span', { class: 'muted small' });
    result.addEventListener('change', () => { as.disabled = result.value !== 'new'; });
    const number = h('b'), up = h('button', { type: 'button', 'aria-label': 'Up' }, '↑'), down = h('button', { type: 'button', 'aria-label': 'Down' }, '↓'), remove = h('button', { type: 'button' }, 'Remove');
    const move = d => { const i = rows.indexOf(self); rows.splice(i + d, 0, rows.splice(i, 1)[0]); draw(); };
    up.addEventListener('click', () => move(-1)); down.addEventListener('click', () => move(1)); remove.addEventListener('click', () => { rows.splice(rows.indexOf(self), 1); draw(); });
    let loading = 0;
    async function load() {
      const s = servers[Number(where.value)], mine = ++loading;   // a later choice of server wins over an earlier answer
      run.replaceChildren(h('option', { value: '' }, 'Reading…')); container.replaceChildren();
      try {
        const [t, c] = await Promise.all([s.get('/amql/training', { signal }), s.get('/amql/containers', { signal }).catch(() => ({ data: [] }))]);
        if (mine !== loading) return;
        const ready = (t.runs ?? []).filter(r => r.state === 'new');
        run.replaceChildren(...(ready.length ? ready.map(r => h('option', { value: r.name }, r.name)) : [h('option', { value: '' }, 'No run with its data sent and not started')]));
        const models = c.data.filter(x => x.kind !== 'micromodel');
        container.replaceChildren(h('option', { value: '' }, 'The model the steps before make'), ...models.map(x => h('option', { value: x.name }, x.name)));
        if (models.length) container.value = models[0].name;
        note.textContent = s.key ? '' : s.config?.needs_key ? 'This server needs its key: set it from the Server list first.' : '';
      } catch (e) { if (mine === loading) run.replaceChildren(h('option', { value: '' }, e.message)); }
    }
    where.addEventListener('change', load);
    load();
    self.number = (n, canUp, canDown) => { number.textContent = `Step ${n}`; up.disabled = !canUp; down.disabled = !canDown; };
    self.focus = () => title.focus();
    self.value = i => {
      const s = servers[Number(where.value)];
      if (!run.value) throw new Error(`Step ${i + 1}: choose a run whose data has been sent (Train, Send the data only).`);
      const start = { container: container.value || (rows[i - 1]?.madeName() || ''), arguments: (args.value.match(/"[^"]*"|\S+/g) ?? []).map(t => t.replace(/^"|"$/g, '')) };
      if (!start.container) throw new Error(`Step ${i + 1}: choose the container it trains.`);
      if (result.value === 'new' && !as.value.trim()) throw new Error(`Step ${i + 1}: name the new model.`);
      return { id: 's' + (i + 1), title: title.value.trim() || undefined, url: addressOf(s), key: s.key ?? undefined, run: run.value, start, container: start.container, result: result.value, as: result.value === 'new' ? as.value.trim() : undefined, best: best.checked || undefined };
    };
    // What this step leaves for the next: a new model's name, else the model it trained (from the steps before, where it names none).
    self.madeName = () => result.value === 'new' ? as.value.trim() : container.value || rows[rows.indexOf(self) - 1]?.madeName() || '';
    self.el = h('div', { class: 'card inner' }, h('div', { class: 'head' }, number, h('div', { class: 'row' }, up, down, remove)),
      h('div', { class: 'form' }, h('label', null, 'Title'), title, h('label', null, 'Server'), where, h('label', null, 'Run'), run, h('label', null, 'Container'), container,
        h('label', null, 'Arguments'), args, h('div', { class: 'help' }, 'The options of the Train page, from the server\'s allow-list.'), h('label', null, 'Then'), result, h('label', null, 'New model'), as,
        h('label', null, 'Bake the best held-out weights'), best), note);
    return self;
  }

  go.addEventListener('click', async () => {
    const n = name.value.trim(), bad = nameProblem(n);
    if (bad) return said.say(bad.replace("A run's name", "A pipeline's name"), true);
    let list;
    try { if (!rows.length) throw new Error('Add a step.'); list = rows.map((r, i) => r.value(i)); } catch (e) { return said.say(e.message, true); }
    if (!await confirm(`Start the pipeline ${n} on ${server.label}: ${list.length} step${list.length === 1 ? '' : 's'}, each run baked and committed as it says? The keys of the servers the steps train on go to ${server.label} with this request, held in its memory only.`, 'Start', false)) return;
    go.disabled = true;
    const r = await said.run('Starting…', () => server.call('PUT', at(n), { steps: list }, { signal }), p => `Started (${p.state}).`);
    go.disabled = !can;
    if (r) { rows.length = 0; draw(); name.value = ''; }
  });
  draw();
  return h('div', { class: 'card' }, h('h2', null, 'Build one'),
    h('p', { class: 'muted small' }, 'Send each run\'s data first from Train (Send the data only), on the server it is to train on. A step that trains a model an earlier step makes takes it from the store of that server.'),
    h('div', { class: 'form' }, h('label', { for: 'pl-name' }, 'Name'), name), steps, h('div', { class: 'row gap-top' }, add, go, said));
}
