// Validate (docs/amql-studio.md "Validate", docs/corpus-validation.md "On a remote server"): scores a model on files of
// text without training it, by class and by file. The files go up (a dataset is named), then the start; the run and
// its report are on #run. Earlier validations are listed, to open or to compare with.
import { h, num, ago, table, message, problem, confirm } from '../lib.js';
import { runAt, runLink, runState, newName, nameProblem, dataList, sendData, sendFile, hubToken } from '../training.js';

const Exts = ['jsonl', 'jsonl.gz', 'json', 'ndjson', 'parquet', 'csv', 'csv.gz', 'tsv', 'tsv.gz', 'txt'];

export default async function (root, { server, signal, query }) {
  const can = server.canManage, said = message();
  const field = (id, label, input, help) => [h('label', { for: 'va-' + id }, label), Object.assign(input, { id: 'va-' + id }), help ? h('div', { class: 'help' }, help) : null];
  const text = (value = '', placeholder = '', mode) => h('input', { value, placeholder, autocomplete: 'off', inputmode: mode });
  const [store, runs, earlier] = await Promise.all([
    server.get('/amql/containers', { signal }).then(s => s.data.filter(c => c.kind !== 'micromodel'), () => []),
    server.get('/amql/training', { signal }).then(r => (r.runs ?? []).filter(x => x.checkpointStep != null), () => []),
    server.get('/amql/validation-runs', { signal }).then(r => r.data, e => ({ error: e }))]);
  if (earlier.error) return root.append(h('h1', null, 'Validate'), problem(earlier.error));

  const container = h('select', null, h('option', { value: '' }, runs.length ? 'The training run\'s own' : '—'), store.map(c => h('option', { value: c.name }, c.name)));
  const run = h('select', null, h('option', { value: '' }, 'None: the container\'s own weights'), runs.map(r => h('option', { value: r.name }, `${r.name} (${r.container ?? '?'}, step ${num(r.checkpointStep)})`)));
  const weights = h('select', { disabled: true }, h('option', { value: 'latest' }, 'Its latest checkpoint'), h('option', { value: 'best' }, 'Its best held-out weights'), h('option', { value: 'pick' }, 'A checkpoint by name'));
  const checkpoint = text('', 'step-0000200');
  checkpoint.disabled = true;
  if (store.length) container.value = store[0].name;
  run.addEventListener('change', () => { weights.disabled = !run.value; checkpoint.disabled = !run.value || weights.value !== 'pick'; if (run.value) container.value = ''; else if (!container.value && store.length) container.value = store[0].name; rename(); });
  weights.addEventListener('change', () => { checkpoint.disabled = weights.value !== 'pick'; });
  container.addEventListener('change', rename);

  const files = dataList({ id: 'va-files', exts: Exts, empty: 'No files yet: JSONL, JSON, Parquet, CSV or TSV (plain or gzip), or plain text.' });
  const textField = text('', 'text'), classField = text('', 'class, then label'), eos = h('input', { type: 'checkbox' });
  const rules = h('input', { type: 'file', accept: '.json' }), classByLabel = h('input', { type: 'checkbox' }), classifyServer = text('', 'the rules file\'s own'), classifyKey = h('input', { type: 'password', autocomplete: 'off' }), classifyModel = text();
  const finished = earlier.filter(v => v.state === 'finished' || v.state === 'stopped');
  const baseline = h('select', null, h('option', { value: '' }, 'None'), finished.map(v => h('option', { value: v.name }, `${v.name} (${v.container ?? '?'})`)));
  if (query.get('baseline')) baseline.value = query.get('baseline');
  const failAbove = text('', 'none', 'decimal'), seqLen = text('', '512', 'numeric'), batch = text('', 'amql-cli\'s default', 'numeric'), limit = text('', 'all rows', 'numeric');
  const device = text('', 'automatic'), gpuMemory = text('', 'amql-cli\'s default'), threads = text('', 'every core', 'numeric');
  const name = text();
  let named = false;
  name.addEventListener('input', () => { named = true; });
  function rename() { if (!named) name.value = newName(run.value || container.value, 'validate'); }
  rename();
  const go = h('button', { class: 'primary', disabled: !can, title: can ? null : 'This server is changed only with its API key.' }, 'Validate');

  root.append(h('div', { class: 'head' }, h('h1', null, 'Validate'), h('a', { class: 'button', href: '#runs' }, 'Runs')),
    h('p', { class: 'muted small' }, `Scores a model on files of text with amql-cli validate on ${server.label}, without training it: how well it fits each class and each file.`),
    h('div', { class: 'card' }, h('h2', null, 'Model and weights'), h('div', { class: 'form' }, field('run', 'Training run', run, 'Optional: score one of this server\'s training runs instead of the container\'s weights.'),
      field('w', 'Which weights', weights), field('ck', 'Checkpoint', checkpoint), field('c', 'Container', container, 'A training run is scored over the container it trained on.'), field('name', 'Name', name, 'The validation\'s folder on the server.'))),
    h('div', { class: 'card' }, h('h2', null, 'Text to validate'), files, h('div', { class: 'form gap-top' }, field('tf', 'Text field', textField), field('cf', 'Class field', classField), field('eos', 'End each row with the end token', eos)),
      h('div', { class: 'gap-top' }, hubToken(server))),
    h('details', { class: 'card' }, h('summary', null, h('b', null, 'Classes from a classifier'), h('span', { class: 'muted small' }, ' (optional)')),
      h('div', { class: 'form gap-top' }, field('rules', 'Rules file', rules), field('label', 'Class by its label', classByLabel, '--class-by label'), field('cs', 'Classifier server', classifyServer, 'Its host must be one the server\'s --judge-hosts allows.'),
        field('ckey', 'Classifier key', classifyKey, 'Sent with the start, reaches the run alone, and is kept nowhere.'), field('cm', 'Classifier model', classifyModel))),
    h('div', { class: 'card' }, h('h2', null, 'Scoring'), h('div', { class: 'form' }, field('base', 'Baseline', baseline, 'An earlier validation to compare with.'), field('fa', 'Fail above (loss)', failAbove),
      field('seq', 'Sequence length', seqLen), field('batch', 'Batch', batch), field('limit', 'Rows at most', limit), field('dev', 'Device', device), field('gpu', 'GPU memory', gpuMemory), field('th', 'Threads', threads))),
    h('div', { class: 'row' }, go, said),
    h('div', { class: 'card gap-top' }, h('h2', null, 'Earlier validations'), table(['Validation', 'Model', 'State', 'Rows', 'Started', ''], earlier.slice().sort((a, b) => (Date.parse(b.started ?? 0) || 0) - (Date.parse(a.started ?? 0) || 0)).map(v => [
      h('a', { class: 'wrap', href: runLink('validation', v.name) }, h('b', null, v.name)), h('span', { class: 'wrap' }, v.run ? `${v.run} (${v.weights})` : v.container ?? '–'), runState(v.state),
      v.rowsOf ? `${num(v.rowsDone)} of ${num(v.rowsOf)}` : '–', ago(v.started),
      v.state === 'finished' || v.state === 'stopped' ? h('button', { onclick: () => { baseline.value = v.name; baseline.focus(); } }, 'Use as baseline') : '']), 'None yet.')));

  go.addEventListener('click', async () => {
    const n = name.value.trim(), bad = nameProblem(n);
    if (bad) return said.say(bad, true);
    if (!run.value && !container.value) return said.say('Choose a container or a training run.', true);
    if (!files.items().length) return said.say('Add the text to validate.', true);
    if (run.value && weights.value === 'pick' && !/^step-\d+$/.test(checkpoint.value.trim())) return said.say('A checkpoint is named like step-0000200.', true);
    const args = [], put = (o, v) => { if (String(v ?? '').trim()) args.push(o, String(v).trim()); };
    put('--text-field', textField.value); put('--class-field', classField.value); put('--fail-above', failAbove.value); put('--seq-len', seqLen.value); put('--batch', batch.value);
    put('--limit', limit.value); put('--device', device.value); put('--gpu-memory', gpuMemory.value); put('--threads', threads.value); put('--classify-model', rules.files[0] ? classifyModel.value : '');
    if (eos.checked) args.push('--eos');
    if (classByLabel.checked) args.push('--class-by', 'label');
    const at = runAt('validation', n);
    go.disabled = true;   // before anything is asked: a second click sends nothing twice
    const free = () => { go.disabled = !can; };
    const existing = await server.get(at, { signal }).catch(e => { if (e.status === 404) return null; said.say(e.message, true); return false; });
    if (existing === false) return free();
    if (existing && existing.state !== 'new') { free(); return said.say(`${server.label} already has a validation named ${n}: choose another name.`, true); }
    if (existing && !await confirm(`${server.label} has a validation named ${n} that was set up but never started. Delete it and send everything again?`, 'Delete and send')) return free();
    const ok = await said.run('Sending…', async () => {
      if (existing) await server.call('DELETE', at, undefined, { signal });
      await sendData(server, files.items(), { file: (i, ext) => `${at}/data?index=${i}&ext=${ext}`, dataset: i => `${at}/dataset?index=${i}`, exts: Exts }, t => said.say(t), signal);
      if (rules.files[0]) { said.say('Sending the rules…'); await sendFile(server, `${at}/rules`, rules.files[0], signal); }
      const body = { arguments: args, container: container.value || undefined, run: run.value || undefined, baseline: baseline.value || undefined };
      if (run.value) body.weights = weights.value === 'pick' ? checkpoint.value.trim() : weights.value;
      if (rules.files[0]) { if (classifyServer.value.trim()) body.classifyServer = classifyServer.value.trim(); if (classifyKey.value) body.classifyKey = classifyKey.value; }
      if (server.hfToken && files.items().some(i => i.dataset)) body.hfToken = server.hfToken;
      said.say('Starting…');
      return server.call('POST', at, body, { signal });
    }, r => `Started (${r.state}).`);
    go.disabled = !can;
    if (ok) { classifyKey.value = ''; location.hash = runLink('validation', n); }
  });
}
