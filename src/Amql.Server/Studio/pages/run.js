// One run (#run?kind=&name=): its state and progress, its loss (followed from the log where it was read to), what
// amql-cli printed, its files, and pause, resume, stop, bake and delete. Validation runs show their report, adapter
// builds theirs and can be added to the model they were built over.
import { h, poll, update, table, num, bytes, ago, duration, message, confirm, problem, tile, sleep, dialog } from '../lib.js';
import { kinds, runAt, going, runState, logFollower, outputFollower, consoleView, download, lossCharts, oneAtATime, keptNodes } from '../training.js';
import { reportView, trainingValidation } from '../validation.js';
import { updateResult } from './container.js';
import { personaResults } from '../persona.js';
import { progress } from './runs.js';

const filePath = p => p.split('/').map(encodeURIComponent).join('/');
/** A container's store name: a version folder name@n is the container name. */
const stored = c => c?.replace(/@\d+$/, '');

export default async function (root, { server, signal, query }) {
  const kind = query.get('kind') ?? 'training', name = query.get('name'), k = kinds[kind];
  if (!k || !name) return root.append(problem(new Error('No run was named.')));
  const can = server.canManage, at = runAt(kind, name), said = message();
  const head = h('span'), tiles = h('div', { class: 'tiles' }), actions = h('div', { class: 'row' }), extra = h('div'), files = h('div'), after = h('div');
  const charts = kind === 'training' ? lossCharts() : null;
  const validation = kind === 'training' ? trainingValidation() : null;
  const out = consoleView();
  root.append(h('p', { class: 'small' }, h('a', { href: '#runs' }, '← Runs')), h('div', { class: 'head' }, h('h1', { class: 'wrap' }, name), head),
    h('div', { class: 'card' }, h('div', { class: 'row' }, actions, said), after), tiles, charts ?? '', validation ?? '', extra,
    h('div', { class: 'card' }, h('h2', null, 'What amql-cli printed'), out, h('p', { class: 'muted small', hidden: true }, 'Nothing yet.')),
    h('div', { class: 'card' }, h('h2', null, 'Files'), h('p', { class: 'muted small' }, kind === 'training' ? 'The results a client may fetch (never the optimiser\'s moments, which stay on the server for a resume).' : 'The results a client may fetch.'), files));

  const log = charts ? logFollower(server, at + '/log') : null, output = outputFollower(server, at + '/output');
  let info = null, lastState = null, shownResult = null, filesAt = 0, offered = false, gone = false;
  const then = ['update', 'new'].includes(query.get('then')) ? query.get('then') : null;

  const act = async (doing, work, done) => { const r = await said.run(doing, work, done); if (r) await refresh(); return r; };
  const unmanaged = 'This server is changed only with its API key.';
  const button = (text, run, cls, title) => h('button', { class: cls, disabled: !can, title: can ? title : unmanaged, onclick: run }, text);
  // What Stop costs, by kind: a training run loses the steps since its checkpoint; a validation stops after the batch in
  // hand and reports the rows it scored; an adapter build or persona run ends without a result.
  const stopCost = { training: 'At most the steps since its last checkpoint are lost.', validation: 'It stops after the batch in hand and reports the rows it has scored.',
    adapter: 'It ends without an adapter.', persona: 'It ends without its result.' };

  function drawActions() {
    const s = info.state, ended = !going(s) && s !== 'new';
    const list = [];
    if (k.pause && going(s)) list.push(button('Pause', () => act('Asking it to pause at the end of the step…', () => server.call('POST', at + '/pause'), 'It pauses at the end of the step and saves.'), null, 'Stops at the end of the current step and saves; Resume continues exactly there.'));
    if (kind === 'training' && ['paused', 'interrupted', 'stopped', 'failed'].includes(s) && info.checkpointStep != null)
      list.push(button('Resume', () => act('Resuming…', () => server.call('POST', at + '/resume', resumeBody()), `Resumed from step ${num(info.checkpointStep)}.`), 'primary',
        'Continues from its latest checkpoint with its options, on the devices it was started on from this browser, with the kept dataset token.'));
    if (going(s)) list.push(button('Stop…', async () => {
      if (await confirm(`Stop ${name} on ${server.label} now${kind === 'training' ? ', without saving' : ''}? ${stopCost[kind]}`, 'Stop')) act('Stopping…', () => server.call('POST', at + '/stop'), 'Asked to stop.');
    }, 'danger'));
    if (kind === 'validation' && going(s)) list.push(button('End now…', async () => {
      if (await confirm(`End ${name} on ${server.label} at once? Its process is ended and it reports nothing.`, 'End it')) act('Ending…', () => server.call('POST', at + '/stop?force=true'), 'Ended.');
    }, 'danger', 'For a validation that does not stop: still building its set, say.'));
    if (kind === 'training' && ended && info.checkpointStep != null && !info.over) list.push(button('Bake…', () => bake()));
    if (!going(s)) list.push(button('Delete…', async () => {
      if (await confirm(`Delete the run ${name} and every file of it from ${server.label}? This cannot be undone.`, 'Delete')) { if (await said.run('Deleting…', () => server.call('DELETE', at), 'Deleted.')) location.hash = '#runs'; }
    }, 'danger'));
    update(actions, [s, info.checkpointStep, can], () => list);
  }

  function drawTiles() {
    const s = charts?.stats, i = info, list = [tile('State', runState(i.state), i.message && !going(i.state) && i.state !== 'finished' ? h('span', { class: 'wrap' }, i.message) : null)];
    if (kind === 'training') {
      list.push(tile('Step', i.totalSteps ? `${num(i.step)} of ${num(i.totalSteps)}` : num(i.step), i.checkpointStep != null ? `saved at step ${num(i.checkpointStep)}` : 'no checkpoint yet'));
      list.push(tile('Model', h('span', { class: 'wrap' }, i.over ? `${i.over} (loaded)` : stored(i.container) ?? '–'), i.over ? `container ${i.container ?? '–'}` : i.container?.includes('@') ? `version ${i.container.split('@').pop()}` : null));
      if (s?.loss != null) list.push(tile('Training loss', s.loss.toFixed(4)));
      if (s?.eval != null) list.push(tile('Held-out loss', s.eval.toFixed(4), s.bestEval != null ? `best ${s.bestEval.toFixed(4)} at step ${num(s.bestStep)}` : null));
      if (going(i.state) && s?.tokensPerSecond) list.push(tile('Speed', num(s.tokensPerSecond) + ' tok/s', s.secondsPerStep ? `${s.secondsPerStep.toFixed(3)} s a step` : null));
      if (going(i.state) && s?.secondsPerStep && i.totalSteps > i.step) list.push(tile('Time left', duration((i.totalSteps - i.step) * s.secondsPerStep)));
      if (i.nodes?.length) list.push(tile('Nodes', h('span', { class: 'wrap' }, i.nodes.join(', '))));
    } else if (kind === 'validation') {
      list.push(tile('Rows', i.rowsOf ? `${num(i.rowsDone)} of ${num(i.rowsOf)}` : '–'), tile('Model', h('span', { class: 'wrap' }, i.container ?? '–'), i.run ? `run ${i.run}, ${i.weights ?? 'latest'} weights` : null));
      if (i.baseline) list.push(tile('Baseline', i.baseline));
    } else if (kind === 'adapter') {
      list.push(tile('Kind', i.kind === 'lora' ? 'LoRA' : 'Entail'), tile('Progress', progress(kind, i)), tile('Over', h('span', { class: 'wrap' }, i.over ?? '–'), i.over_fingerprint ? 'model state ' + String(i.over_fingerprint).slice(0, 12) : null));
    } else {
      list.push(tile('Command', i.command ?? '–'), tile('Model', h('span', { class: 'wrap' }, i.container ?? '–')), i.judge ? tile('Judge', h('span', { class: 'wrap' }, i.judge)) : '');
    }
    list.push(tile('Started', ago(i.started)));
    update(tiles, [i, s?.loss, s?.eval, s?.tokensPerSecond], () => list);
    update(head, [i.state], () => h('span', { class: 'muted' }, k.title));
  }

  async function drawFiles() {
    const list = await server.get(at + '/files', { signal });
    update(files, list.map(f => [f.path, f.bytes]), () => table(['File', '#Size', ''], list.map(f => [h('span', { class: 'wrap' }, f.path), bytes(f.bytes),
      h('button', { onclick: async e => { const b = e.target; b.disabled = true; try { await download(server, `${at}/files/${filePath(f.path)}`, f.path, f.bytes); } catch (x) { said.say(x.message, true); } b.disabled = false; } }, 'Save…')]), 'No result files yet.'));
    return list;
  }

  async function drawResult(list) {
    if (shownResult === info.state) return;
    const state = info.state;
    if (kind === 'validation' && list.some(f => f.path === 'result/report.json')) {
      extra.replaceChildren(h('div', { class: 'row gap-top' }, h('a', { class: 'button', href: '#validate?baseline=' + encodeURIComponent(name) }, 'Validate again with this as the baseline')));
      extra.prepend(await reportView(server, name, signal, info.baseline));
    } else if (kind === 'adapter' && list.some(f => f.path === 'report.json')) {
      extra.replaceChildren(await adapterReport(server, at, info, list));
    } else if (kind === 'persona' && info.state === 'finished') {
      const view = await personaResults(server, at, list, signal);
      if (view) extra.replaceChildren(view);
    } else if (kind === 'training' && info.applied) {
      extra.replaceChildren(h('div', { class: 'card' }, h('h2', null, 'Into the served weights'), applied(info)));
    }
    shownResult = state;   // only once shown: a report that could not be read is asked for again
  }

  // The devices a resume runs on are not kept by the server: they are sent again, as the desktop does, from what this
  // browser started the run with. The dataset token goes again too, where one is kept.
  function resumeBody() {
    const body = {}, kept = keptNodes(server, name);
    if (kept?.tp) body.tp = kept.tp;
    if (kept?.dp) body.dp = kept.dp;
    if (server.hfToken) body.hfToken = server.hfToken;
    return body;
  }

  const refresh = oneAtATime(refreshOnce);
  async function refreshOnce() {
    if (gone) return;
    try {
      info = await server.get(at, { signal });
      output.process(info.started);
      if (log) { const r = await log(signal); charts.add(r.lines, r.restarted); validation.add(r.lines, r.restarted); charts.hidden = charts.stats.step == null; }
      const o = await output(signal); out.add(o.lines, o.restarted);
      out.nextElementSibling.hidden = !out.hidden;
      drawActions(); drawTiles();
      const changed = info.state !== lastState;
      if (changed || Date.now() - filesAt > 10000) { filesAt = Date.now(); const list = await drawFiles(); if (!going(info.state)) await drawResult(list); }
      if (then && info.state === 'finished' && info.checkpointStep != null && !offered) {
        offered = true;
        after.replaceChildren(h('div', { class: 'gap-top' }, h('p', null, then === 'new' ? `It has finished. It was started to make a new model${query.get('as') ? ', ' + query.get('as') : ''}, from what it learned.` : `It has finished. It was started to update ${stored(info.container) ?? 'its model'} with what it learned.`),
          h('button', { class: 'primary', disabled: !can, title: can ? null : unmanaged, onclick: () => bake({ into: then, as: query.get('as') }) }, 'Bake…')));
      }
      lastState = info.state;
    } catch (e) {
      if (signal.aborted) return;
      if (e.status === 404) { gone = true; root.replaceChildren(h('p', { class: 'small' }, h('a', { href: '#runs' }, '← Runs')), problem(e)); return; }
      said.say(e.message, true);
    }
  }

  // Bake: the latest (or best) weights into the container it trained (staged, then committed) or a new one.
  async function bake(preset = {}) {
    const hasBest = (await server.get(at + '/files', { signal })).some(f => f.path.startsWith('best/'));
    const answer = await dialog(close => {
      const best = h('select', { id: 'bk-best' }, h('option', { value: 'latest' }, `The latest checkpoint (step ${num(info.checkpointStep)})`), hasBest ? h('option', { value: 'best' }, 'The best held-out weights') : null);
      const into = h('select', { id: 'bk-into' }, h('option', { value: 'update' }, `Update ${stored(info.container) ?? 'the model it trained'} with them`), h('option', { value: 'new' }, 'Make a new model'));
      const as = h('input', { id: 'bk-as', autocomplete: 'off', placeholder: `${stored(info.container) ?? 'model'}-trained`, disabled: true });
      into.addEventListener('change', () => { as.disabled = into.value !== 'new'; if (!as.disabled) as.focus(); });
      if (hasBest) best.value = 'best';
      if (preset.into) { into.value = preset.into; as.disabled = preset.into !== 'new'; as.value = preset.as ?? ''; }
      return h('form', { onsubmit: e => { e.preventDefault(); if (into.value === 'new' && !as.value.trim()) return as.focus(); close({ best: best.value === 'best', as: into.value === 'new' ? as.value.trim() : undefined }); } },
        h('h2', null, `Bake ${name}`), h('div', { class: 'form' }, h('label', { for: 'bk-best' }, 'Weights'), best, h('label', { for: 'bk-into' }, 'Into'), into, h('label', { for: 'bk-as' }, 'New model\'s name'), as),
        h('p', { class: 'muted small' }, `On ${server.label}. An update is staged first and goes in when you commit it; the models served from the container then get the weights. A new model leaves the trained one as it was.`),
        h('div', { class: 'row' }, h('button', { type: 'button', onclick: () => close(null) }, 'Cancel'), h('button', { class: 'primary' }, 'Bake')));
    });
    if (!answer) return;
    const r = await said.run('Baking: amql-cli writes the model…', () => server.call('POST', at + '/bake', answer), r => r.staged ? `An update of ${r.name} is staged.` : `${r.name} is made in the model store.`);
    if (!r) return;
    const commit = h('button', { class: 'primary', disabled: !can, title: can ? null : unmanaged }, `Commit the update of ${r.name}`), commitSaid = message(), done = h('div');
    commit.addEventListener('click', async () => {
      if (!await confirm(`Put the trained weights into ${r.name} on ${server.label}? The models served from it are given them; its old version is kept.`, 'Commit', false)) return;
      commit.disabled = true;
      const c = await commitSaid.run('Committing…', () => server.call('POST', '/amql/containers/' + encodeURIComponent(r.name) + '/commit', { update: true, files: r.files.map(f => ({ path: f.path, sha256: f.sha256 })) }), 'Committed.');
      if (c) done.replaceChildren(updateResult(c)); else commit.disabled = false;
    });
    after.replaceChildren(h('div', { class: 'gap-top' }, r.staged ? h('div', { class: 'row' }, commit, commitSaid) : h('a', { href: '#container?name=' + encodeURIComponent(r.name) }, `Open ${r.name}`), done,
      r.output?.length ? h('details', null, h('summary', null, 'What amql-cli printed'), h('pre', { class: 'log' }, r.output.join('\n'))) : ''));
  }

  await refresh();
  while (!signal.aborted && !gone) { await sleep(info && going(info.state) ? 1500 : 8000, signal); if (!document.hidden && !signal.aborted) await refresh(); }
}

function applied(i) {
  const a = i.applied;
  return h('div', null, h('p', null, a.applied ? `Applied to ${i.over} (${a.mode}${a.held_ms != null ? `, requests held ${num(a.held_ms)} ms` : ''}).` : `Not applied to ${i.over}: ${a.reason ?? 'no reason given'}${a.code ? ` (${a.code})` : ''}.`),
    h('p', { class: 'small' }, h('a', { href: '#model?tab=trained&id=' + encodeURIComponent(i.over) }, `${i.over}'s trained weights`)));
}

// An adapter build's report.json, and its adapter added to the model it was built over.
async function adapterReport(server, at, info, list) {
  const report = await server.get(at + '/files/report.json');
  const card = h('div', { class: 'card' }, h('h2', null, 'Report'));
  if (info.kind === 'entail' || report.compiled !== undefined) {
    if (report.compiled === false) card.append(h('p', { class: 'bad' }, `It did not compile${report.error?.line ? ` (line ${report.error.line})` : ''}: ${report.error?.message ?? ''}`));
    else card.append(h('div', { class: 'tiles' }, tile('Right', report.of ? `${num(report.right)} of ${num(report.of)}` : '–'), tile('Fired when it should be silent', num(report.fired_when_silent_expected)),
      tile('Conflicts', num(report.conflicts)), report.silence ? tile('Silence', `${num(report.silence.spoke)} spoke, ${num(report.silence.narrowed)} narrowed`, `of ${num(report.silence.positions)} positions`) : '',
      report.ms_per_token != null ? tile('Cost', num(report.ms_per_token, 2) + ' ms a token') : ''),
      table(['Case', 'Right', 'Fired', 'Reply'], (report.cases ?? []).map(c => [c.id ?? '–', c.right ? 'yes' : 'no', c.fired ? 'yes' : 'no', h('span', { class: 'wrap' }, c.output ?? '')]), 'No cases.'));
  } else {
    card.append(h('div', { class: 'tiles' }, tile('Loss', `${report.initialLoss?.toFixed(4) ?? '–'} → ${report.finalLoss?.toFixed(4) ?? '–'}`), tile('Steps', num(report.steps)), tile('Rank', num(report.rank)),
      tile('Layers', h('span', { class: 'wrap' }, Array.isArray(report.layers) ? report.layers.join(', ') : report.layers ?? '–')),
      report.anchors ? tile('Anchors', `${num(report.anchors.drifted)} drifted`, `of ${num(report.anchors.measured ?? report.anchors.of)}`) : ''));
  }
  if (!list.some(f => f.path === 'adapter.zip') || !info.over) return card;
  const n = h('input', { id: 'ad-name', autocomplete: 'off', value: at.split('/').pop() }), go = h('button', { class: 'primary', disabled: !server.canManage }, `Add to ${info.over}`), said = message();
  go.addEventListener('click', async () => {
    const name = n.value.trim();
    if (!/^[A-Za-z0-9._-]{1,64}$/.test(name)) return said.say('An adapter\'s name is letters, digits, ".", "_" and "-".', true);
    const now = await server.get('/v1/models/' + encodeURIComponent(info.over) + '/adapters').catch(() => null);
    const changed = now?.fingerprint && info.over_fingerprint && now.fingerprint !== info.over_fingerprint;
    if (!await confirm(`Add the adapter ${name} to ${info.over} on ${server.label}${changed ? ' (the model has changed since this was built over it)' : ''}? An adapter of that name is replaced.`, 'Add', false)) return;
    go.disabled = true;
    await said.run('Adding…', async () => {
      const zip = await (await server.fetch('GET', at + '/files/adapter.zip')).blob();
      return server.call('PUT', `/v1/models/${encodeURIComponent(info.over)}/adapters/${encodeURIComponent(name)}?kind=${info.kind}`, new Blob([zip], { type: 'application/zip' }), { raw: true });
    }, `${name} is added to ${info.over}.`);
    go.disabled = !server.canManage;
  });
  card.append(h('h3', null, 'Use it'), h('div', { class: 'form' }, h('label', { for: 'ad-name' }, 'Name'), n), h('div', { class: 'row gap-top' }, go, said));
  return card;
}
