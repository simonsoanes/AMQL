// Builds (#builds): what the desktop runs over a server besides training. An adapter built over what a served model
// runs now (docs/server.md "Adapter build runs"), an optimisation of a container (docs/optimise.md "Server"), and the
// persona commands that run on a server (docs/remote-training.md, persona runs). Each is followed on #run.
import { h, message, tabs, confirm, ApiError, problem } from '../lib.js';
import { runAt, runLink, newName, nameProblem, sendFile, datasetProblem, hubToken } from '../training.js';
import { fromInput } from '../upload.js';

export default async function (root, { server, signal, query }) {
  const pick = ['adapter', 'optimise', 'persona'].indexOf(query.get('tab'));
  const t = tabs([['Adapter build', pane => adapterBuild(pane, server, signal)], ['Optimise', pane => optimise(pane, server, signal)], ['Persona', pane => persona(pane, server, signal)]], Math.max(0, pick),
    i => history.replaceState(null, '', '#builds?tab=' + ['adapter', 'optimise', 'persona'][i]));
  root.append(h('div', { class: 'head' }, h('h1', null, 'Builds'), h('a', { class: 'button', href: '#runs' }, 'Runs')), t.bar, ...t.panes);
}

// The label points at the control itself: a file input's wrapper (input() below) passes the id on to its file input.
const field = (pre, id, label, input, help) => [h('label', { for: `${pre}-${id}` }, label), (input.control ? (input.control.id = `${pre}-${id}`, input) : Object.assign(input, { id: `${pre}-${id}` })), help ? h('div', { class: 'help' }, help) : null];
const text = (value = '', placeholder = '', mode) => h('input', { value, placeholder, autocomplete: 'off', inputmode: mode });
const words = t => (t.match(/"[^"]*"|\S+/g) ?? []).map(x => x.replace(/^"|"$/g, ''));
/** The extension a file is read by on the server (.jsonl, .jsonl.gz, .txt…), kept when it is renamed for its role. */
const extOf = n => n.toLowerCase().match(/(\.[a-z0-9]+(\.gz)?)$/)?.[1] ?? '';
const deny = server => server.canManage ? null : 'This server is changed only with its API key.';

/** A file input, or a dataset typed in its place when hub is true. value() is {file} or {dataset} or null. */
function input(id, accept, hub) {
  const file = h('input', { type: 'file', accept }), dataset = hub ? text('', 'or hf://datasets/owner/name') : null;
  const el = h('div', { class: 'row' }, file, dataset ? Object.assign(dataset, { 'aria-label': 'or a Hugging Face dataset' }) : '');
  el.control = file;
  el.value = () => file.files[0] ? { file: file.files[0] } : dataset?.value.trim() ? { dataset: dataset.value.trim() } : null;
  return el;
}

/**
 * Puts a run's input file on the server under its role's name (data.jsonl, eval.jsonl…, its own extension kept), so two
 * files of the same name never land on one another, and answers that name (a dataset is named in the body instead).
 */
async function put(server, at, v, role, say, signal) {
  if (!v) return undefined;
  if (v.dataset) { const p = datasetProblem(v.dataset); if (p) throw new ApiError(400, p); return v.dataset; }
  const n = role + extOf(v.file.name);
  say(`Sending ${v.file.name}…`);
  await sendFile(server, `${at}/input/${encodeURIComponent(n)}`, v.file, signal);
  return n;
}

async function freeName(server, kind, n, said, signal) {
  const bad = nameProblem(n);
  if (bad) { said.say(bad, true); return false; }
  const existing = await server.get(runAt(kind, n), { signal }).catch(e => e.status === 404 ? null : (said.say(e.message, true), false));
  if (existing === false) return false;
  if (existing && existing.state !== 'new') { said.say(`${server.label} already has a run named ${n}: choose another name.`, true); return false; }
  if (existing && !await confirm(`${server.label} has a run named ${n} that was set up but never started. Delete it and send everything again?`, 'Delete and send')) return false;
  if (existing) { try { await server.call('DELETE', runAt(kind, n), undefined, { signal }); } catch (e) { said.say(e.message, true); return false; } }
  return true;
}

/** The specs at the top of a chosen folder: the server reads the one *.persona.json at the top of the run's inputs. */
const topSpecs = chosen => chosen?.files.filter(f => !f.path.includes('/') && f.path.endsWith('.persona.json')) ?? [];

// A tab whose lists could not be read shows the server's answer in place of a form that could not work.
function failed(pane, e, signal) { if (!signal.aborted) pane.append(problem(e)); return null; }

// ── an adapter built over a served model ──

async function adapterBuild(pane, server, signal) {
  const said = message(), can = server.canManage;
  const models = await server.get('/v1/models', { signal }).then(m => m.data.filter(x => x.state === 'loaded' && x.kind !== 'micromodel' && x.capabilities?.includes('chat.completions')), e => failed(pane, e, signal));
  if (!models) return;
  const over = h('select', null, models.length ? models.map(m => h('option', { value: m.id }, m.id)) : h('option', { value: '' }, 'No model is loaded'));
  const kind = h('select', null, h('option', { value: 'entail' }, 'Entail: a program, compiled'), h('option', { value: 'lora' }, 'LoRA: trained'));
  const name = text(), program = input('ab-program', '.txt,.entail'), cases = input('ab-cases', '.jsonl', true), silence = input('ab-silence', '.txt,.jsonl', true);
  const constants = h('textarea', { rows: 3, placeholder: 'BUDGET=4096' }), chat = h('input', { type: 'checkbox', checked: true });
  const think = h('select', null, h('option', { value: '' }, 'The model\'s default'), h('option', { value: 'true' }, 'On'), h('option', { value: 'false' }, 'Off')), maxTokens = text('64', '', 'numeric');
  const data = input('ab-data', '.jsonl', true), evalFile = input('ab-eval', '.jsonl', true), anchors = input('ab-anchors', '.jsonl', true), args = text('', '--rank 8 --steps 60 --keep-best'), hot = h('input', { type: 'checkbox' });
  const go = h('button', { class: 'primary', disabled: !can || !models.length, title: deny(server) }, 'Build');
  let named = false;
  name.addEventListener('input', () => { named = true; });
  const entailOnly = h('div', { class: 'form' }, field('ab', 'program', 'Program', program, 'The Entail program, compiled against the model\'s tokenizer.'), field('ab', 'cases', 'Cases', cases, 'Optional JSONL: {"id", "prompt" or "messages", "expect", "must_fire"?}. Answered beside everything the model runs.'),
    field('ab', 'silence', 'Silence', silence, 'Optional text the program should stay silent on.'), field('ab', 'const', 'Constants', constants, 'NAME=value, one a line.'), field('ab', 'chat', 'Render prompts as a chat', chat),
    field('ab', 'think', 'Thinking', think), field('ab', 'max', 'Tokens a case at most', maxTokens));
  const loraOnly = h('div', { class: 'form' }, field('ab', 'data', 'Data', data, 'JSONL of {"prompt", "completion"} or {"messages", "completion"}.'), field('ab', 'eval', 'Held-out', evalFile), field('ab', 'anchors', 'Anchors', anchors, 'Replies the model should keep writing.'),
    field('ab', 'args', 'Arguments', args, '--layers --rank --alpha --lr --steps --eval-every --clip --weight-decay --target-loss --seed --anchor-tokens --anchor-weight --batch --keep-best --no-decode'),
    field('ab', 'hot', 'Train on the serving engine', hot, 'Hot: on the served engine itself, where the server can (a GPU with the batch scheduler).'));
  const shape = () => { entailOnly.hidden = kind.value !== 'entail'; loraOnly.hidden = kind.value !== 'lora'; if (!named) name.value = newName(over.value, kind.value); };
  kind.addEventListener('change', shape); over.addEventListener('change', shape);
  pane.append(h('div', { class: 'card' }, h('p', { class: 'muted small' }, `Builds an adapter over what a model on ${server.label} runs now, in a child process on the CPU, and records the model's state so a result built over another can be told. Its result is added to the model from the run's page.`),
    h('div', { class: 'form' }, field('ab', 'over', 'Over', over), field('ab', 'kind', 'Kind', kind), field('ab', 'name', 'Run name', name)), h('div', { class: 'gap-top' }, entailOnly, loraOnly), h('div', { class: 'gap-top' }, hubToken(server))),
    h('div', { class: 'row' }, go, said));
  shape();
  go.addEventListener('click', async () => {
    const n = name.value.trim(), at = runAt('adapter', n);
    if (kind.value === 'entail' && !program.value()?.file) return said.say('Choose the program.', true);
    if (kind.value === 'lora' && !data.value()) return said.say('Choose the data.', true);
    const consts = {};
    for (const line of constants.value.split('\n').map(l => l.trim()).filter(Boolean)) { const i = line.indexOf('='); if (i < 1) return said.say(`"${line}" is not NAME=value.`, true); consts[line.slice(0, i).trim()] = line.slice(i + 1).trim(); }
    go.disabled = true;
    if (!await freeName(server, 'adapter', n, said, signal)) { go.disabled = !can; return; }
    const r = await said.run('Sending…', async () => {
      const say = t => said.say(t), body = { kind: kind.value, over: over.value };
      if (kind.value === 'entail') {
        Object.assign(body, { program: await put(server, at, program.value(), 'program', say, signal), cases: await put(server, at, cases.value(), 'cases', say, signal), silence: await put(server, at, silence.value(), 'silence', say, signal), chat: chat.checked, max_tokens: Number(maxTokens.value) || undefined });
        if (Object.keys(consts).length) body.constants = consts;
        if (think.value) body.think = think.value === 'true';
      } else {
        Object.assign(body, { data: await put(server, at, data.value(), 'data', say, signal), eval: await put(server, at, evalFile.value(), 'eval', say, signal), anchors: await put(server, at, anchors.value(), 'anchors', say, signal), arguments: words(args.value), hot: hot.checked || undefined });
      }
      if (server.hfToken && [cases, silence, data, evalFile, anchors].some(x => x.value()?.dataset)) body.hfToken = server.hfToken;
      say('Starting…');
      return server.call('POST', at, body, { signal });
    }, x => `Started (${x.state}).`);
    go.disabled = !can;
    if (r) location.hash = runLink('adapter', n);
  });
}

// ── optimise ──

async function optimise(pane, server, signal) {
  const said = message(), can = server.canManage;
  const [store, runs] = await Promise.all([server.get('/amql/containers', { signal }).then(s => s.data.filter(c => c.kind !== 'micromodel'), e => failed(pane, e, signal)),
    server.get('/amql/training', { signal }).then(r => (r.runs ?? []).filter(x => x.name.startsWith('optimise-') && x.state === 'finished'), () => [])]);
  if (!store) return;
  const container = h('select', null, store.map(c => h('option', { value: c.name }, c.name)));
  const mode = h('select', null, h('option', { value: 'suite' }, 'Optimise it with a suite'), h('option', { value: 'from' }, 'Export what an earlier optimisation found'));
  const judgeKind = h('select', null, h('option', { value: 'judge' }, 'A judge'), h('option', { value: 'decision' }, 'A decision or classifier container'));
  const judge = h('select', null, h('option', { value: 'self' }, 'The model itself'), store.map(c => h('option', { value: c.name }, c.name)));
  const suite = h('textarea', { rows: 8, spellcheck: false }, JSON.stringify({ cases: [{ prompt: 'Write a haiku about snow.' }], chat: true, minLayers: 4 }, null, 2));
  const calibration = h('input', { type: 'file', accept: '.txt' }), exportIt = h('input', { type: 'checkbox' });
  const from = h('select', null, runs.length ? runs.map(r => h('option', { value: r.name }, r.name)) : h('option', { value: '' }, 'No finished optimisation'));
  const go = h('button', { class: 'primary', disabled: !can || !store.length, title: deny(server) }, 'Start');
  const suiteOnly = h('div', { class: 'form' }, field('op', 'jk', 'Scored by', judgeKind), field('op', 'judge', 'Which', judge), field('op', 'suite', 'Suite', suite, 'JSON: the cases, and a convert object to trial conversion (no paths in it).'),
    field('op', 'cal', 'Calibration text', calibration, 'For a convert suite: a text file, at most 16 MiB, sent in the request.'), field('op', 'export', 'Export at once', exportIt));
  const fromOnly = h('div', { class: 'form' }, field('op', 'from', 'Earlier run', from));
  const shape = () => { suiteOnly.hidden = mode.value !== 'suite'; fromOnly.hidden = mode.value !== 'from'; };
  mode.addEventListener('change', shape);
  pane.append(h('div', { class: 'card' }, h('p', { class: 'muted small' }, 'Tries ways to make a container cheaper to run and scores each against the suite. Its export stays in the run\'s folder and replaces no served model.'),
    h('div', { class: 'form' }, field('op', 'c', 'Container', container), field('op', 'mode', 'What', mode)), h('div', { class: 'gap-top' }, suiteOnly, fromOnly)), h('div', { class: 'row' }, go, said));
  shape();
  go.addEventListener('click', async () => {
    const body = { container: container.value };
    if (mode.value === 'from') { if (!from.value) return said.say('There is no finished optimisation to export.', true); body.fromRun = from.value; }
    else {
      try { body.suite = JSON.parse(suite.value); } catch (e) { return said.say('The suite is not JSON: ' + e.message, true); }
      body[judgeKind.value] = judge.value === 'self' && judgeKind.value === 'decision' ? undefined : judge.value;
      if (judgeKind.value === 'decision' && judge.value === 'self') return said.say('A decision container is one of the store\'s.', true);
      if (exportIt.checked) body.export = true;
      if (calibration.files[0]) { if (calibration.files[0].size > 16 << 20) return said.say('The calibration text is at most 16 MiB.', true); body.calibration = await calibration.files[0].text(); }
    }
    go.disabled = true;
    const r = await said.run('Starting…', () => server.call('POST', '/amql/optimise', body, { signal }), x => `Started as ${x.name}.`);
    go.disabled = !can;
    if (r) location.hash = runLink('training', r.name);
  });
}

// ── persona ──

async function persona(pane, server, signal) {
  const said = message(), can = server.canManage;
  const store = await server.get('/amql/containers', { signal }).then(s => s.data.filter(c => c.kind !== 'micromodel'), e => failed(pane, e, signal));
  if (!store) return;
  const command = h('select', null, h('option', { value: 'profile' }, 'Profile: where the model sits on the traits'), h('option', { value: 'measure' }, 'Measure: the model against a spec'),
    h('option', { value: 'bake' }, 'Bake: the persona into weights'), h('option', { value: 'flag' }, 'Flag: rows of data that move a trait'));
  const container = h('select', null, store.map(c => h('option', { value: c.name }, c.name)));
  const folder = h('input', { type: 'file', webkitdirectory: true, multiple: true }), folderNote = h('div', { class: 'help' }, 'The spec\'s folder: its *.persona.json and every file it names, inside the folder.');
  const data = input('pe-data', '.jsonl', true), judge = text('', 'http://host:port[:model]'), judgeKey = h('input', { type: 'password', autocomplete: 'off' }), args = text('', '--quick'), name = text();
  const go = h('button', { class: 'primary', disabled: !can || !store.length, title: deny(server) }, 'Start');
  let chosen = null, named = false;
  name.addEventListener('input', () => { named = true; });
  folder.addEventListener('change', () => {
    chosen = folder.files.length ? fromInput(folder.files) : null;
    const specs = topSpecs(chosen);
    folderNote.textContent = !chosen ? 'The spec\'s folder.' : specs.length === 1 ? `${chosen.files.length} files; the spec is ${specs[0].path}.` : specs.length ? `More than one spec in it (${specs.map(s => s.path).join(', ')}): choose a folder with one.` : 'No *.persona.json in it.';
  });
  const specRow = h('div', { class: 'form' }, field('pe', 'folder', 'Spec folder', folder), folderNote);
  const dataRow = h('div', { class: 'form' }, field('pe', 'data', 'Data', data, 'Flag\'s rows: JSONL, or a dataset streamed by the server.'));
  const shape = () => { specRow.hidden = command.value === 'profile'; dataRow.hidden = command.value !== 'flag'; if (!named) name.value = newName(container.value, command.value); };
  command.addEventListener('change', shape); container.addEventListener('change', shape);
  pane.append(h('div', { class: 'card' }, h('p', { class: 'muted small' }, 'The persona commands that run on a server. Extract, Generate and Check run in the desktop app; training with a persona held is on the Train page.'),
    h('div', { class: 'form' }, field('pe', 'cmd', 'Command', command), field('pe', 'c', 'Model', container), field('pe', 'name', 'Run name', name)), h('div', { class: 'gap-top' }, specRow, dataRow),
    h('div', { class: 'form gap-top' }, field('pe', 'judge', 'Judge', judge, 'A server the run asks to judge replies; its host must be one the server\'s --judge-hosts allows. Empty: none.'),
      field('pe', 'jk', 'Judge key', judgeKey, 'Sent with the start, reaches the run alone, and is kept nowhere.'), field('pe', 'args', 'Arguments', args, 'The options the server allows for the command.')),
    h('div', { class: 'gap-top' }, hubToken(server))), h('div', { class: 'row' }, go, said));
  shape();
  go.addEventListener('click', async () => {
    const n = name.value.trim(), at = runAt('persona', n), cmd = command.value;
    if (cmd !== 'profile' && (!chosen || topSpecs(chosen).length !== 1)) return said.say('Choose the spec\'s folder, with one *.persona.json in it.', true);
    if (cmd === 'flag' && !data.value()) return said.say('Choose the rows to flag.', true);
    go.disabled = true;
    if (!await freeName(server, 'persona', n, said, signal)) { go.disabled = !can; return; }
    const r = await said.run('Sending…', async () => {
      // A profile needs no spec: the run's folder is made by a marker, as the desktop does.
      if (cmd === 'profile') await sendFile(server, `${at}/input/profile.txt`, new Blob(['profile\n'], { type: 'text/plain' }), signal);
      else for (const f of chosen.files) { said.say(`Sending ${f.path}…`); await sendFile(server, `${at}/input/${f.path.split('/').map(encodeURIComponent).join('/')}`, f.file, signal); }
      const d = cmd === 'flag' ? data.value() : null;
      if (d?.file) { said.say('Sending the data…'); await sendFile(server, `${at}/input/${/\.gz$/i.test(d.file.name) ? 'data.jsonl.gz' : 'data.jsonl'}`, d.file, signal); }
      if (d?.dataset) { const p = datasetProblem(d.dataset); if (p) throw new ApiError(400, p); await server.call('PUT', `${at}/dataset`, { dataset: d.dataset, hfToken: server.hfToken ?? undefined }, { signal }); }
      const body = { command: cmd, container: container.value, arguments: words(args.value), judge: judge.value.trim() || undefined, judgeKey: judgeKey.value || undefined };
      if (d?.dataset && server.hfToken) body.hfToken = server.hfToken;
      said.say('Starting…');
      return server.call('POST', at, body, { signal });
    }, x => `Started (${x.state}).`);
    go.disabled = !can;
    if (r) { judgeKey.value = ''; location.hash = runLink('persona', n); }
  });
}
