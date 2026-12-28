// Drafter (/amql/drafter-runs): trains a block drafter for a loaded model from the engine that serves it, on streamed
// data, then measures it against the gate (agreement, lossless replies, speed). The list of runs, one run's figures
// and its actions, a start, and rolling a model's drafter back. A run never promotes itself: Promote is its own,
// confirmed step, refused by the server unless the last measure passed its gate.
import { h, num, ago, update, table, tile, message, confirm, problem, sleep, qs } from '../lib.js';
import { lineChart, meter } from '../charts.js';
import { newName, nameProblem, outputFollower, consoleView, oneAtATime } from '../training.js';
import { at, training, busy, drafterState, share, lossText, requestFields, loadedModels, noteView, gateView, promotionView, rowsView, memoryView, speedText } from '../drafter.js';

export default async function (root, { server, signal, query }) {
  const can = server.canManage, unmanaged = 'This server is changed only with its API key.';
  const button = (text, run, cls, title) => h('button', { type: 'button', class: cls, disabled: !can, title: can ? title : unmanaged, onclick: run }, text);
  const said = message(), list = h('div'), note = h('div'), detail = h('div', { class: 'card', hidden: true });
  let selected = query.get('name'), runs = [], models = [];

  // ── starting one ──
  const fields = requestFields('dr');
  const name = h('input', { id: 'dr-name', autocomplete: 'off' }), startSaid = message();
  let named = false;
  name.addEventListener('input', () => { named = true; });
  const rename = () => { if (!named) name.value = newName(fields.model.value, 'drafter'); };
  fields.model.addEventListener('change', rename);
  const go = h('button', { class: 'primary', disabled: !can, title: can ? null : unmanaged }, 'Start');
  go.addEventListener('click', async () => {
    const n = name.value.trim(), bad = nameProblem(n);
    if (bad) return startSaid.say(bad, true);
    let body;
    try { body = fields.body(); } catch (e) { return startSaid.say(e.message, true); }
    go.disabled = true;
    const r = await startSaid.run('Starting…', () => server.call('POST', at(n), body, { signal }), i => `Started (${i.state}).`);
    go.disabled = !can;
    if (r) { fields.clearSecrets(); named = false; rename(); pick(n); }
  });

  // ── rolling back ──
  const backModel = h('select', { id: 'dr-back', 'aria-label': 'Model' }), backSaid = message();
  const back = button('Roll back drafter…', async () => {
    const m = backModel.value;
    if (!m) return backSaid.say('Choose a loaded model.', true);
    if (!await confirm(`Roll back the drafter of ${m} on ${server.label}? The model store goes back to the version before the last promotion, and ${m} is reloaded: its requests wait for the reload. This node only.`, 'Roll back')) return;
    await backSaid.run('Rolling back…', () => server.call('POST', `/amql/models/${encodeURIComponent(m)}/drafter/rollback`, {}, { signal }), r => `Rolled back: version ${r?.version ?? '–'}.`);
  });

  root.append(h('div', { class: 'head' }, h('h1', null, 'Drafter'), h('a', { class: 'button', href: '#pipelines' }, 'Pipelines')),
    h('p', { class: 'muted small' }, `Trains a block drafter for a model ${server.label} serves, from its own engine, on streamed data; then measures it against the gate. Promoting it is a separate step you confirm; it changes this node only.`),
    note,
    h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, 'Drafter runs'), said), list),
    detail,
    h('div', { class: 'card' }, h('h2', null, 'Start a drafter run'), h('div', { class: 'form' }, h('label', { for: 'dr-name' }, 'Name'), name, h('div', { class: 'help' }, 'The run\'s folder on the server.')),
      h('div', { class: 'gap-top' }, fields.el), h('p', { class: 'muted small' }, 'The run never promotes what it trains: when it ends, Measure, then Promote if the gate passes.'),
      h('div', { class: 'row gap-top' }, go, startSaid)),
    h('div', { class: 'card' }, h('h2', null, 'Roll back a model\'s drafter'), h('p', { class: 'muted small' }, 'Puts back the version of the model\'s container from before its last drafter promotion on this node.'),
      h('div', { class: 'row' }, backModel, back, backSaid)));

  // ── one run ──
  const head = h('div', { class: 'head' }), actions = h('div', { class: 'row' }), runSaid = message(), message_ = h('div'), tiles = h('div', { class: 'tiles' });
  const keptChart = lineChart({ max: 1, format: share, at: i => num(evalsShown[i]?.tokens) + ' tokens', end: 'latest' });
  const lossChart = lineChart({ format: lossText, at: i => num(evalsShown[i]?.tokens) + ' tokens', end: 'latest' });
  const charts = h('div', { class: 'pair' }, h('div', null, h('p', { class: 'chart-title' }, 'Kept a block, held out'), keptChart), h('div', null, h('p', { class: 'chart-title' }, 'Held-out loss'), lossChart));
  const rows = h('div'), memory = h('div'), gate = h('div'), promotion = h('div'), out = consoleView();
  let evalsShown = [], output = null, shownName = null;
  detail.append(head, h('div', { class: 'row' }, actions, runSaid), message_, tiles, charts,
    h('div', { class: 'pair gap-top' }, h('div', null, h('h3', null, 'Per row, at the last held-out score'), rows), h('div', null, h('h3', null, 'Memory'), memory)),
    h('h3', null, 'Measure: the gate'), gate, h('h3', null, 'Promotion'), promotion,
    h('h3', null, 'What it printed'), out);

  function pick(n) {
    selected = n;
    history.replaceState(null, '', '#drafter' + qs({ name: n }));
    list._shown = null;
    refresh();
  }

  const act = async (doing, method, path, body, done) => { const r = await runSaid.run(doing, () => server.call(method, path, body, { signal }), done); await refresh(); return r; };
  function drawActions(i) {
    const s = i.state, n = i.name, list = [];
    if (training(s) && s !== 'pausing') list.push(button('Pause', () => act('Asking it to pause…', 'POST', at(n) + '/pause', undefined, 'It pauses at the end of its step, its state saved.')));
    if (['paused', 'interrupted', 'stopped', 'failed'].includes(s)) list.push(button('Resume', () => {
      const token = fields.token();
      return act('Resuming…', 'POST', at(n) + '/resume', token ? { hfToken: token } : {}, 'Resumed.');
    }, 'primary', 'Goes on from its saved state. A Hugging Face token typed in the start form below goes with it.'));
    if (busy(s)) list.push(button('Stop…', async () => {
      if (await confirm(`Stop ${n} on ${server.label}? ${s === 'measuring' ? 'The measure ends without a verdict.' : 'The steps since its last save are lost.'}`, 'Stop')) act('Stopping…', 'POST', at(n) + '/stop', undefined, 'Asked to stop.');
    }, 'danger'));
    if (!busy(s) && s !== 'new') list.push(button('Measure', () => act('Starting the measure…', 'POST', at(n) + '/measure', undefined, 'Measuring: agreement, lossless replies, speed.'), null,
      'Measures the saved drafter against the gate. It needs the model loaded and the GPU for a while.'));
    if (s === 'measured') list.push(button('Promote…', async () => {
      if (!await confirm(`Promote ${n}'s drafter into ${i.model} on ${server.label}? It makes a new model-store version of the served container and reloads ${i.model}: its requests wait for the reload, and its kept conversations are not carried over (each one's next turn reads its prompt again). This node only: peers keep the drafter they serve.`, 'Promote', false)) return;
      act('Promoting…', 'POST', at(n) + '/promote', undefined, r => `Promoted: ${r?.container ?? i.model} version ${r?.to_version ?? '–'}, this node only.`);
    }, 'primary', 'Only after a measure whose gate passed, and nothing trained since.'));
    if (!busy(s)) list.push(button('Delete…', async () => {
      if (!await confirm(`Delete the drafter run ${n} and its folder from ${server.label}? This cannot be undone. A promoted drafter stays in the model it went into.`, 'Delete')) return;
      const r = await runSaid.run('Deleting…', () => server.call('DELETE', at(n), undefined, { signal }), 'Deleted.');
      if (r) { selected = null; history.replaceState(null, '', '#drafter'); await refresh(); }
    }, 'danger'));
    update(actions, [s, n, can], () => list);
  }

  function drawRun(i) {
    detail.hidden = false;
    if (shownName !== i.name) { shownName = i.name; output = outputFollower(server, at(i.name) + '/output'); out.add([], true); }
    update(head, [i.name, i.state, i.model, i.start], () => [h('h2', { class: 'wrap' }, i.name), drafterState(i.state), h('span', { class: 'muted small' }, `${i.model} · start ${i.start ?? '–'}`)]);
    drawActions(i);
    update(message_, [i.message, i.state], () => i.message && !busy(i.state) ? h('p', { class: i.state === 'failed' ? 'bad small' : 'muted small' }, i.message) : '');
    const e = i.held_out, sp = i.speed;
    update(tiles, [i.tokens_seen, i.tokens_budget, i.anchors_trained, i.step, e, sp, i.state], () => [
      tile('Progress', meter(100 * (i.progress ?? 0), true), `${num(i.tokens_seen)} of ${num(i.tokens_budget)} tokens`),
      tile('Anchors trained', num(i.anchors_trained), `step ${num(i.step)}`),
      tile('Held-out loss', lossText(e?.loss), e ? `at ${num(e.tokens)} tokens` : 'no score yet'),
      tile('Drafts kept a block', share(e?.kept_a_block), e ? `${num(e.anchors)} anchors held out` : null),
      tile('Trainer', sp?.trainer_anchors_per_second == null ? '–' : num(sp.trainer_anchors_per_second, 1) + ' anchors/s', sp?.note ?? null),
      tile('Making', sp?.making_tokens_per_second == null ? '–' : num(sp.making_tokens_per_second, 1) + ' tokens/s', 'the engine making the data, timed apart')]);
    const evals = i.evals ?? [];
    evalsShown = evals;
    charts.hidden = evals.length < 2;
    keptChart.show(evals.map(x => x.kept_a_block)); lossChart.show(evals.map(x => x.loss));
    update(rows, e, () => rowsView(e));
    update(memory, i.memory, () => memoryView(i.memory));
    update(gate, i.measure, () => gateView(i.measure));
    update(promotion, [i.promotion, i.name, i.folder], () => promotionView(i.promotion, i.name, i.folder));
  }

  async function refreshOnce() {
    try {
      const [r, loaded] = await Promise.all([server.get('/amql/drafter-runs', { signal }), loadedModels(server, signal).catch(() => models)]);
      runs = r.data ?? [];
      if (JSON.stringify(loaded) !== JSON.stringify(models)) {
        models = loaded; fields.models(models); rename();
        const was = backModel.value;
        backModel.replaceChildren(...(models.length ? models.map(m => h('option', { value: m }, m)) : [h('option', { value: '' }, 'No model is loaded')]));
        if (models.includes(was)) backModel.value = was;
      }
      update(note, runs[0]?.note ?? null, () => noteView(runs[0]?.note));
      update(list, [runs, selected], () => table(['Run', 'State', 'Model', '#Tokens', '#Kept a block', ''], runs.map(x => [
        h('a', { class: 'wrap', href: '#drafter' + qs({ name: x.name }), onclick: ev => { ev.preventDefault(); pick(x.name); } }, x.name === selected ? h('b', null, x.name) : x.name),
        drafterState(x.state), h('span', { class: 'wrap' }, x.model ?? '–'), `${num(x.tokens_seen)} of ${num(x.tokens_budget)}`, share(x.held_out?.kept_a_block),
        x.message && !busy(x.state) ? h('span', { class: 'muted small wrap' }, x.message) : '']), 'No drafter runs yet. Start one below.'));
      if (selected && runs.some(x => x.name === selected)) {
        const info = await server.get(at(selected), { signal });
        drawRun(info);
        if (output) { const o = await output(signal).catch(() => null); if (o) out.add(o.lines, o.restarted); }
      } else { detail.hidden = true; shownName = null; }
    } catch (e) { if (!signal.aborted) update(list, { failed: e.message }, () => problem(e)); }
  }
  const refresh = oneAtATime(refreshOnce);

  // Quickly while a run is going or measuring, slowly otherwise; never while nobody can see the page; not after it is left.
  while (!signal.aborted) {
    if (!document.hidden) await refresh();
    await sleep(runs.some(x => busy(x.state)) ? 3000 : 15000, signal);
  }
}
