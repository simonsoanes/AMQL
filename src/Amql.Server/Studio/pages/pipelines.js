// Pipelines (docs/remote-training.md "Pipelines"): a series of training runs that a server starts one after another,
// baking and committing each result, with this page closed. A step may be a drafter run instead (kind "drafter"): it is
// started, followed and measured, and promoted only when the step asks and the gate passes. The runs' data is sent first (Train, Send the data only);
// a step names its server, its run there, how to start it and what to make of it. The keys of the servers the steps
// train on go in the request and stay in the orchestrating server's memory; this page keeps none of them.
import { h, poll, update, table, num, ago, message, confirm, problem, dialog } from '../lib.js';
import { runState, runLink, nameProblem, runAt, nodesFields, keepNodes, newName } from '../training.js';
import { at as drafterAt, busy as drafterBusy, drafterState, requestFields, loadedModels, noteView, gateView, promotionView, figuresLine, speedText } from '../drafter.js';

const at = n => '/amql/pipelines/' + encodeURIComponent(n);

// A pipeline this browser started is kept here without its secrets (servers' keys, the dataset token, classifier keys),
// so the rest of it can be handed over again after it stops, as the desktop hands its remaining stages over again.
const keptSlot = (server, n) => `amql.pipeline.${server.base || 'self'}.${n}`;
const keepKept = (server, n, kept) => { try { localStorage.setItem(keptSlot(server, n), JSON.stringify(kept)); } catch { /* storage full or off */ } };
const forgetPipeline = (server, n) => { try { localStorage.removeItem(keptSlot(server, n)); } catch { /* storage off */ } };
// Each step's nodes are kept under its run on its server too, so Resume on the run's page sends them again, as the
// desktop writes a handed-over stage's tp or dp into the run's link.
function keepPipeline(server, servers, n, steps, kept = steps.map(withoutSecrets)) {
  keepKept(server, n, kept);
  for (const st of steps) {
    const there = servers.find(x => sameServer(x, st.url));
    if (there && (st.start.tp || st.start.dp)) keepNodes(there, st.run, st.start.tp ? { tp: st.start.tp } : { dp: st.start.dp });
  }
}
const keptPipeline = (server, n) => { try { return JSON.parse(localStorage.getItem(keptSlot(server, n)) ?? 'null'); } catch { return null; } };
function withoutSecrets(step) {
  const { key, ...rest } = step, start = { ...step.start };
  const token = 'hfToken' in start, classifierKey = !!start.validate?.classifyKey;
  delete start.hfToken;
  if (start.validate) { start.validate = { ...start.validate }; delete start.validate.classifyKey; if (!Object.keys(start.validate).length) delete start.validate; }
  return { ...rest, start, token, classifierKey };
}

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
        !going(p.state) && p.state !== 'finished' ? button('Run the rest again…', () => again(p)) : '',
        !going(p.state) ? button('Delete…', async () => { if (await confirm(`Forget the pipeline ${p.name} on ${server.label}? Its runs and models are kept.`, 'Delete')) { const r = await act('Deleting…', 'DELETE', at(p.name), 'Deleted.'); if (r !== undefined) forgetPipeline(server, p.name); } }, 'danger') : '')),
      p.message ? h('p', { class: p.state === 'failed' ? 'bad small' : 'muted small' }, p.message) : '',
      table(['Step', 'Run', 'Server', 'State', 'Progress', 'Made', 'Ended'], (p.steps ?? []).map(s => {
        const here = sameServer(server, s.url), drafter = s.kind === 'drafter', d = s.drafter;
        return [h('span', { class: 'wrap' }, s.title || s.id, drafter ? h('span', { class: 'muted small' }, ' (drafter)') : ''),
          here ? h('a', { class: 'wrap', href: drafter ? '#drafter?name=' + encodeURIComponent(s.run) : runLink('training', s.run) }, s.run) : h('span', { class: 'wrap' }, s.run), h('span', { class: 'wrap' }, host(s.url)),
          h('div', null, runState(s.state), s.message ? h('div', { class: 'muted small wrap' }, s.message) : ''),
          drafter ? (d ? `${num(d.tokens_seen)} of ${num(d.tokens_budget)} tokens` : '–') : s.totalSteps ? `step ${num(s.step)} of ${num(s.totalSteps)}` : s.step ? `step ${num(s.step)}` : '–', s.model ?? '–', s.ended ? ago(s.ended) : '–'];
      }), 'No steps.'), drafterSteps(p.steps ?? []), h('p', { class: 'muted small' }, `Started ${ago(p.created)}, last changed ${ago(p.updated)}.`));
  }
  // A drafter step's figures as its server last gave them: the run's state, tokens and held-out scores, the two sides'
  // speeds, the measure's gate table and the promotion, with the server's note on the known agreement problem.
  function drafterSteps(steps) {
    const ds = steps.filter(s => s.kind === 'drafter');
    if (!ds.length) return '';
    return [noteView(ds.find(s => s.drafter?.note)?.drafter.note), ds.map(s => {
      const d = s.drafter;
      return h('div', { class: 'card inner' }, h('div', { class: 'head' }, h('h3', { class: 'wrap' }, `${s.title || s.id}: drafter run ${s.run}`), d ? drafterState(d.state) : runState(s.state)),
        d ? [h('p', { class: 'small' }, figuresLine(d)), h('p', { class: 'muted small' }, speedText(d.speed)), gateView(d.measure),
          d.promotion?.promoted || d.measure ? promotionView(d.promotion, s.run) : ''] : h('p', { class: 'muted small' }, 'Not started yet.'));
    })];
  }
  // The steps whose runs never started, handed over again as a new pipeline, with the keys and secrets put back or asked
  // for again. A step whose run started and did not finish is resumed from its run's page, as the desktop resumes it
  // from its stage; one that finished outside the pipeline was not baked by it, so the steps after it are not started
  // on a model it may not have made (the desktop marks such a stage failed and blocks the stages that read its model).
  async function again(p) {
    const kept = keptPipeline(server, p.name);
    if (!kept) return said.say(`This browser did not start ${p.name}, so it does not hold its steps (keys and tokens are kept nowhere): build the rest below.`, true);
    const byId = new Map((p.steps ?? []).map(s => [s.id, s])), rest = [], skipped = [];
    const named = k => k.title || 'Step ' + k.id;
    for (const k of kept) {
      const s = byId.get(k.id);
      if (!s || s.run !== k.run || !sameUrl(s.url, k.url)) return said.say(`The steps this browser kept for ${p.name} are not the ones ${server.label} has (another start of that name?): build the rest below.`, true);
      if (s.state === 'done') continue;
      const there = servers.find(x => sameServer(x, k.url));
      if (!there) return said.say(`${named(k)} trains on ${host(k.url)}, which is not in the Server list: add it with --studio-origins, or build the rest below.`, true);
      if (!there.key && there.config?.needs_key) return said.say(`${named(k)} trains on ${there.label}, which needs its key: set it from the Server list first.`, true);
      if (k.kind === 'drafter') {
        // A drafter step's run is made by the step's own start: one its server does not have was never started.
        let d;
        try { d = await there.get(drafterAt(k.run), { signal }); } catch (e) { if (signal.aborted) return; if (e.status !== 404) return said.say(`${named(k)}: its drafter run ${k.run} on ${there.label} could not be read: ${e.message}`, true); }
        if (!d) { rest.push({ k, there }); continue; }
        if (drafterBusy(d.state)) return said.say(`${named(k)}: its drafter run ${k.run} is still going (${d.state}): wait for it to end.`, true);
        if (['paused', 'interrupted', 'stopped', 'failed'].includes(d.state)) return said.say(`${named(k)}: its drafter run ${k.run} has started and not finished (${d.state}): resume it from the Drafter page, then run the rest again.`, true);
        skipped.push(`${named(k)} (drafter run ${k.run} is ${d.state}: measure or promote it from the Drafter page)`);
        continue;
      }
      let run;
      try { run = await there.get(runAt('training', k.run), { signal }); } catch (e) { if (signal.aborted) return; return said.say(`${named(k)}: its run ${k.run} on ${there.label} could not be read: ${e.message}`, true); }
      if (run.state === 'new') { rest.push({ k, there }); continue; }
      if (run.state === 'finished' && k.result === 'none') { skipped.push(`${named(k)} (${k.run} finished outside the pipeline; it made nothing for the steps after it)`); continue; }
      if (run.state === 'finished') return said.say(`${named(k)}: its run ${k.run} has finished outside the pipeline, which did not bake it. Bake and commit it from its run's page, then build the steps after it below.`, true);
      if (['running', 'starting', 'pausing', 'stopping'].includes(run.state)) return said.say(`${named(k)}: its run ${k.run} is still going (${run.state}): wait for it to end.`, true);
      return said.say(`${named(k)}: its run ${k.run} has started and not finished (${run.state}): resume it from its run's page, then run the rest again.`, true);
    }
    if (!rest.length) return said.say(`${p.name} has no step left to run.`, true);
    let taken;
    try { taken = new Set(((await server.get('/amql/pipelines', { signal })).pipelines ?? []).map(x => x.name)); } catch (e) { if (signal.aborted) return; return said.say(e.message, true); }
    const stem = (p.name.replace(/-rest\d*$/, '') + '-rest').slice(0, 60);
    let proposed = stem;
    for (let i = 2; taken.has(proposed); i++) proposed = stem + i;
    const answer = await dialog(close => {
      const keys = rest.map(({ k }) => k.classifierKey ? h('input', { type: 'password', autocomplete: 'off', required: true, 'aria-label': `Classifier key for ${named(k)}` }) : null);
      const n = h('input', { id: 'pl-again', autocomplete: 'off', value: proposed }), why = h('div', { class: 'help', role: 'status' });
      const lines = rest.map(({ k, there }, i) => h('li', null, `${named(k)}: ${k.run} on ${there.label}`, k.token && !there.hfToken ? h('span', { class: 'bad small' }, ` (it read a dataset with a token: set one for ${there.label} first)`) : '',
        keys[i] ? h('div', { class: 'row' }, h('span', { class: 'small' }, 'Classifier key'), keys[i]) : ''));
      return h('form', { onsubmit: e => {
        e.preventDefault();
        const name = n.value.trim(), bad = nameProblem(name);
        if (bad || taken.has(name)) { why.textContent = bad ? bad.replace("A run's name", "A pipeline's name") : `${server.label} has a pipeline named ${name}: choose another name.`; return n.focus(); }
        close({ name, keys: keys.map(x => x?.value ?? '') });
      } },
        h('h2', null, `Run the rest of ${p.name} again`), h('ol', { class: 'files' }, lines), skipped.length ? h('p', { class: 'muted small' }, 'Left out: ' + skipped.join('; ') + '.') : '',
        h('div', { class: 'form' }, h('label', { for: 'pl-again' }, 'New pipeline\'s name'), n, why),
        h('p', { class: 'muted small' }, `On ${server.label}. The keys of these servers, and the dataset tokens this browser keeps for them, go with the request and stay in ${server.label}'s memory only.`),
        h('div', { class: 'row' }, h('button', { type: 'button', onclick: () => close(null) }, 'Cancel'), h('button', { class: 'primary' }, 'Hand them over')));
    });
    if (!answer) return;
    const steps = rest.map(({ k, there }, i) => {
      const { token, classifierKey, ...step } = k, start = { ...k.start };
      if (token && there.hfToken) start.hfToken = there.hfToken;
      if (classifierKey && answer.keys[i]) start.validate = { ...(start.validate ?? {}), classifyKey: answer.keys[i] };
      return { ...step, key: there.key ?? undefined, start };
    });
    const r = await said.run('Handing them over…', () => server.call('PUT', at(answer.name), { steps }, { signal }), q => `${q.name} started (${q.state}).`);
    // The kept copy keeps the steps' own needs (a token, a classifier key), whether or not this hand-over had them.
    if (r) { keepPipeline(server, servers, answer.name, steps, steps.map((st, i) => ({ ...withoutSecrets(st), token: rest[i].k.token, classifierKey: rest[i].k.classifierKey }))); list._shown = null; refresh(); }
  }

  await poll(signal, 3000, refresh);
}

const host = url => { try { return new URL(url).host; } catch { return url ?? '–'; } };
const addressOf = s => s.base || location.origin;
const sameServer = (server, url) => { try { return new URL(url).origin === new URL(addressOf(server)).origin; } catch { return false; } };
const sameUrl = (a, b) => { try { return new URL(a).origin === new URL(b).origin; } catch { return a === b; } };

// ── building one ────────────────────────────────────────────────────────────

let stepIds = 0;

function build(server, servers, signal) {
  const can = server.canManage, said = message(), steps = h('div'), name = h('input', { id: 'pl-name', autocomplete: 'off', placeholder: 'pre-train-then-tune' });
  const rows = [];
  const add = h('button', { type: 'button' }, 'Add a step'), go = h('button', { class: 'primary', disabled: !can, title: can ? null : 'This server is changed only with its API key.' }, 'Start the pipeline');
  add.addEventListener('click', () => { rows.push(step(rows.length)); draw(); rows[rows.length - 1].focus(); });

  function draw() { steps.replaceChildren(...rows.map((r, i) => { r.number(i + 1, i > 0, i < rows.length - 1); return r.el; })); if (!rows.length) steps.append(h('p', { class: 'muted small' }, 'No steps yet.')); }

  function step() {
    const self = {};
    // What the step runs: a training run whose data was sent, or a drafter run its start makes on the step's server.
    // A loop adapter step (amql-cli train-loop, docs/loop-adapter-training.md) is shown but cannot be chosen: the server's
    // pipelines take training and drafter steps only; desktop Studio's Train loop adapter stage runs the command.
    const kind = h('select', { 'aria-label': 'Kind' }, h('option', { value: 'training' }, 'Training run'), h('option', { value: 'drafter' }, 'Drafter run'),
      h('option', { value: 'loop', disabled: true, title: 'A server pipeline does not run amql-cli train-loop yet: use the Train loop adapter stage in Studio on the desktop (docs/loop-adapter-training.md).' }, 'Loop adapter run (desktop Studio only)'));
    const title = h('input', { autocomplete: 'off', placeholder: 'Pre-train', 'aria-label': 'Title' });
    const where = h('select', { 'aria-label': 'Server' }, servers.map((s, i) => h('option', { value: i }, s.base ? s.label : `${s.label} (this page's)`)));
    where.value = String(Math.max(0, servers.indexOf(server)));
    const run = h('select', { 'aria-label': 'Run' }), container = h('select', { 'aria-label': 'Container' }), args = h('input', { autocomplete: 'off', placeholder: '--epochs 3 --lr 1e-5 --seq-len 512', 'aria-label': 'Arguments' });
    const result = h('select', { 'aria-label': 'Result' }, h('option', { value: 'update' }, 'Update the model it trained'), h('option', { value: 'new' }, 'Make a new model'), h('option', { value: 'none' }, 'Nothing: keep the run'));
    const as = h('input', { autocomplete: 'off', placeholder: 'name of the new model', 'aria-label': 'New model', disabled: true }), best = h('input', { type: 'checkbox', 'aria-label': 'Bake the best held-out weights' }), note = h('span', { class: 'muted small' });
    // What the desktop's stage sends in its start beside the arguments: nodes, the dataset token, the validation
    // classifier's server and key, and the persona sent with the run's data.
    const uid = 'pl-s' + (++stepIds), drafter = requestFields(uid + '-d'), drafterRun = h('input', { autocomplete: 'off', 'aria-label': 'Drafter run' });
    const promote = h('input', { type: 'checkbox', 'aria-label': 'Promote if the gate passes' });
    let drafterNamed = false;
    drafterRun.addEventListener('input', () => { drafterNamed = true; });
    const drafterName = () => { if (!drafterNamed) drafterRun.value = newName(drafter.model.value, 'drafter'); };
    drafter.model.addEventListener('change', drafterName);
    const nodes = nodesFields(uid), useToken = h('input', { type: 'checkbox', 'aria-label': 'Read datasets with the dataset token kept for its server' });
    const classifyServer = h('input', { autocomplete: 'off', placeholder: 'the rules file\'s own', 'aria-label': 'Classifier server' }), classifyKey = h('input', { type: 'password', autocomplete: 'off', 'aria-label': 'Classifier key' });
    const holdPersona = h('input', { type: 'checkbox', 'aria-label': 'Hold the persona sent with the run' }), tokenNote = h('span', { class: 'muted small' });
    result.addEventListener('change', () => { as.disabled = result.value !== 'new'; });
    const number = h('b'), up = h('button', { type: 'button', 'aria-label': 'Up' }, '↑'), down = h('button', { type: 'button', 'aria-label': 'Down' }, '↓'), remove = h('button', { type: 'button' }, 'Remove');
    const move = d => { const i = rows.indexOf(self); rows.splice(i + d, 0, rows.splice(i, 1)[0]); draw(); };
    up.addEventListener('click', () => move(-1)); down.addEventListener('click', () => move(1)); remove.addEventListener('click', () => { rows.splice(rows.indexOf(self), 1); draw(); });
    let loading = 0;
    async function load() {
      const s = servers[Number(where.value)], mine = ++loading;   // a later choice of server wins over an earlier answer
      run.replaceChildren(h('option', { value: '' }, 'Reading…')); container.replaceChildren();
      try {
        const [t, c, loaded] = await Promise.all([s.get('/amql/training', { signal }), s.get('/amql/containers', { signal }).catch(() => ({ data: [] })), loadedModels(s, signal).catch(() => [])]);
        if (mine !== loading) return;
        drafter.models(loaded); drafterName();
        const ready = (t.runs ?? []).filter(r => r.state === 'new');
        run.replaceChildren(...(ready.length ? ready.map(r => h('option', { value: r.name }, r.name)) : [h('option', { value: '' }, 'No run with its data sent and not started')]));
        const models = c.data.filter(x => x.kind !== 'micromodel');
        container.replaceChildren(h('option', { value: '' }, 'The model the steps before make'), ...models.map(x => h('option', { value: x.name }, x.name)));
        if (models.length) container.value = models[0].name;
        note.textContent = s.key ? '' : s.config?.needs_key ? 'This server needs its key: set it from the Server list first.' : '';
        useToken.disabled = !s.hfToken; if (!s.hfToken) useToken.checked = false;
        tokenNote.textContent = s.hfToken ? '' : ` No token is kept for ${s.label}: set one on its Train page.`;
      } catch (e) { if (mine === loading) run.replaceChildren(h('option', { value: '' }, e.message)); }
    }
    where.addEventListener('change', load);
    load();
    self.number = (n, canUp, canDown) => { number.textContent = `Step ${n}`; up.disabled = !canUp; down.disabled = !canDown; };
    self.focus = () => title.focus();
    self.value = i => {
      const s = servers[Number(where.value)];
      if (kind.value === 'drafter') {
        const n = drafterRun.value.trim(), bad = nameProblem(n);
        if (bad) throw new Error(`Step ${i + 1}: ${bad}`);
        let start;
        try { start = drafter.body(); } catch (e) { throw new Error(`Step ${i + 1}: ${e.message}`); }
        // The server makes the run's own promote "never": the step promotes, after a passing measure, when it asks to.
        return { id: 's' + (i + 1), title: title.value.trim() || undefined, url: addressOf(s), key: s.key ?? undefined, run: n, kind: 'drafter', start, result: promote.checked ? 'promote' : 'none' };
      }
      if (!run.value) throw new Error(`Step ${i + 1}: choose a run whose data has been sent (Train, Send the data only).`);
      const start = { container: container.value || (rows[i - 1]?.madeName() || ''), arguments: (args.value.match(/"[^"]*"|\S+/g) ?? []).map(t => t.replace(/^"|"$/g, '')) };
      if (!start.container) throw new Error(`Step ${i + 1}: choose the container it trains.`);
      if (result.value === 'new' && !as.value.trim()) throw new Error(`Step ${i + 1}: name the new model.`);
      try { Object.assign(start, nodes.body()); } catch (e) { throw new Error(`Step ${i + 1}: ${e.message}`); }
      if (useToken.checked && s.hfToken) start.hfToken = s.hfToken;
      if (classifyServer.value.trim() || classifyKey.value) start.validate = { classifyServer: classifyServer.value.trim() || undefined, classifyKey: classifyKey.value || undefined };
      if (holdPersona.checked) start.persona = true;
      return { id: 's' + (i + 1), title: title.value.trim() || undefined, url: addressOf(s), key: s.key ?? undefined, run: run.value, start, container: start.container, result: result.value, as: result.value === 'new' ? as.value.trim() : undefined, best: best.checked || undefined };
    };
    // What this step leaves for the next: a new model's name, else the model it trained (from the steps before, where it names none).
    self.madeName = () => kind.value === 'drafter' ? rows[rows.indexOf(self) - 1]?.madeName() || '' : result.value === 'new' ? as.value.trim() : container.value || rows[rows.indexOf(self) - 1]?.madeName() || '';
    const drafterPart = h('div', { hidden: true }, h('div', { class: 'form' }, h('label', null, 'Drafter run'), drafterRun, h('div', { class: 'help' }, 'A new run\'s name: the step\'s start makes it on its server.')),
      h('div', { class: 'gap-top' }, drafter.el),
      h('div', { class: 'form gap-top' }, h('label', null, 'Then'), h('label', { class: 'small' }, promote, ' Promote if the gate passes'),
        h('div', { class: 'help' }, 'Off: the run is measured and its drafter stays in its run folder on that server; installing it is a separate step from the Drafter page. On: a passing measure promotes it into the model on that server only.')));
    const trainingPart = h('div');
    kind.addEventListener('change', () => { const d = kind.value === 'drafter'; drafterPart.hidden = !d; trainingPart.hidden = d; });
    self.el = h('div', { class: 'card inner' }, h('div', { class: 'head' }, number, h('div', { class: 'row' }, up, down, remove)),
      h('div', { class: 'form' }, h('label', null, 'Kind'), kind, h('label', null, 'Title'), title, h('label', null, 'Server'), where), drafterPart, trainingPart);
    trainingPart.append(
      h('div', { class: 'form' }, h('label', null, 'Run'), run, h('label', null, 'Container'), container,
        h('label', null, 'Arguments'), args, h('div', { class: 'help' }, 'The options of the Train page, from the server\'s allow-list.'), h('label', null, 'Then'), result, h('label', null, 'New model'), as,
        h('label', null, 'Bake the best held-out weights'), best), note,
      h('details', { class: 'gap-top' }, h('summary', null, 'Nodes, dataset token, classifier, persona'), nodes.el,
        h('div', { class: 'form gap-top' }, h('label', null, 'Dataset token'), h('div', null, h('label', { class: 'small' }, useToken, ' Read its datasets with the token kept for its server'), tokenNote),
          h('label', null, 'Classifier server'), classifyServer, h('label', null, 'Classifier key'), classifyKey, h('div', { class: 'help' }, 'For validation rules sent with the run; the key goes in the request only.'),
          h('label', null, 'Persona'), h('label', { class: 'small' }, holdPersona, ' Hold the persona sent with the run\'s data'))));
    self.clearSecrets = () => { classifyKey.value = ''; drafter.clearSecrets(); };
    return self;
  }

  go.addEventListener('click', async () => {
    const n = name.value.trim(), bad = nameProblem(n);
    if (bad) return said.say(bad.replace("A run's name", "A pipeline's name"), true);
    let list;
    try { if (!rows.length) throw new Error('Add a step.'); list = rows.map((r, i) => r.value(i)); } catch (e) { return said.say(e.message, true); }
    if (!await confirm(`Start the pipeline ${n} on ${server.label}: ${list.length} step${list.length === 1 ? '' : 's'}, each run baked and committed as it says? The keys of the servers the steps train on, and any dataset token or classifier key in them, go to ${server.label} with this request, held in its memory only.`, 'Start', false)) return;
    go.disabled = true;
    const r = await said.run('Starting…', () => server.call('PUT', at(n), { steps: list }, { signal }), p => `Started (${p.state}).`);
    go.disabled = !can;
    if (r) { keepPipeline(server, servers, n, list); for (const row of rows) row.clearSecrets(); rows.length = 0; draw(); name.value = ''; }
  });
  draw();
  return h('div', { class: 'card' }, h('h2', null, 'Build one'),
    h('p', { class: 'muted small' }, 'Send each run\'s data first from Train (Send the data only), on the server it is to train on. A step that trains a model an earlier step makes takes it from the store of that server.'),
    h('div', { class: 'form' }, h('label', { for: 'pl-name' }, 'Name'), name), steps, h('div', { class: 'row gap-top' }, add, go, said));
}
