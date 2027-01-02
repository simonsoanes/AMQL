// Train (docs/amql-studio.md "Train", docs/remote-training.md): a run of amql-cli train on the server, over a container
// of its model store or a model it has loaded. The data goes up first, a file at a time (a Hugging Face dataset is
// named, never sent); then the start, with the options from the allow-list as arguments. The run is followed on #run.
import { h, bytes, message, problem, confirm, ApiError } from '../lib.js';
import { runAt, newName, nameProblem, dataList, sendData, sendFile, hubToken, keepNodes, nodesFields, specFolder } from '../training.js';

const DataExts = ['jsonl', 'txt', 'parquet'];
const ValidateExts = ['jsonl', 'jsonl.gz', 'json', 'ndjson', 'parquet', 'csv', 'csv.gz', 'tsv', 'tsv.gz', 'txt'];

export default async function (root, { server, signal, query }) {
  const can = server.canManage, said = message();
  const field = (id, label, input, help) => [h('label', { for: 'tr-' + id }, label), Object.assign(input, { id: 'tr-' + id }), help ? h('div', { class: 'help' }, help) : null];
  const text = (value = '', placeholder = '', mode) => h('input', { value, placeholder, autocomplete: 'off', inputmode: mode });

  // ── the model ──
  const model = h('select'), runName = text(), modelNote = h('p', { class: 'muted small' });
  const [store, loaded, system] = await Promise.all([
    server.get('/amql/containers', { signal }).then(s => s.data.filter(c => c.kind !== 'micromodel'), () => []),
    server.get('/v1/models', { signal }).then(m => m.data.filter(x => x.state === 'loaded' && x.kind !== 'micromodel' && x.capabilities?.includes('chat.completions')), () => []),
    server.get('/amql/system', { signal }).catch(() => null)]);
  const training = await server.get('/amql/training', { signal }).catch(e => ({ error: e }));
  if (training.error) return root.append(h('h1', null, 'Train'), problem(training.error));
  model.append(h('optgroup', { label: 'In the model store' }, store.map(c => h('option', { value: 'c:' + c.name }, c.name))),
    loaded.length ? h('optgroup', { label: 'Loaded here (trained in place, while it serves)' }, loaded.map(m => h('option', { value: 'o:' + m.id }, m.id))) : '');
  const want = query.get('container') ? 'c:' + query.get('container') : query.get('over') ? 'o:' + query.get('over') : null;
  if (want && [...model.options].some(o => o.value === want)) model.value = want;
  let named = false;
  runName.addEventListener('input', () => { named = true; });
  const over = () => model.value.startsWith('o:');
  const modelName = () => model.value.slice(2);

  // ── data ──
  const data = dataList({ id: 'tr-data', exts: DataExts, empty: 'No data yet: add JSONL of {"prompt", "completion"} or {"text"}, plain text, or Parquet.' });
  const held = dataList({ id: 'tr-eval', exts: DataExts, one: true, empty: 'None: no held-out loss, and the latest weights are the result.' });
  const mix = h('input', { type: 'checkbox' });

  // ── validation ──
  const vfiles = dataList({ id: 'tr-vfiles', exts: ValidateExts, empty: 'None: the run validates nothing.' });
  const rules = h('input', { type: 'file', accept: '.json' }), classField = text('', 'class, then label'), textField = text('', 'text'), classifyServer = text('', 'the rules file\'s own'), classifyKey = h('input', { type: 'password', autocomplete: 'off' });
  const classifyModel = text(), validateEvery = text('', 'as often as the held-out loss', 'numeric'), failAbove = text('', 'none', 'decimal'), validateLimit = text('', 'all rows', 'numeric');

  // ── how to train ──
  const length = h('select', null, h('option', { value: 'epochs' }, 'Epochs'), h('option', { value: 'steps' }, 'Steps')), howLong = text('3', '', 'numeric');
  const lr = text('1e-5', '', 'decimal'), seqLen = text('512', '', 'numeric'), batch = text('', 'amql-cli\'s default', 'numeric'), accumulate = text('', 'amql-cli\'s default', 'numeric');
  const what = h('select', null, h('option', { value: 'all' }, 'Everything'), h('option', { value: 'noembed' }, 'Everything but the token embedding'), h('option', { value: 'pattern' }, 'Weights chosen by pattern'),
    h('option', { value: 'experts' }, 'Chosen experts (a model with routed experts)'));
  const pattern = text('', 'e.g. layers.20-23.*', '');
  pattern.disabled = true;
  // The kind of fine-tuning (docs/prompt-prefix-tuning.md): the weights, or virtual tokens with the model frozen, which end
  // with a prompt- or prefix-tuning adapter instead of a weight patch.
  const tune = h('select', null, h('option', { value: 'full' }, 'The weights (full fine-tuning)'), h('option', { value: 'prompt' }, 'Prompt tuning: learned rows before the prompt'),
    h('option', { value: 'prefix' }, 'Prefix tuning: learned keys and values in every attention layer'));
  const vtokens = text('', '20', 'numeric'), vinit = text('', 'rows of tokens drawn from the data');
  function showTune() {
    const v = tune.value !== 'full';
    vtokens.disabled = vinit.disabled = !v;
    what.disabled = v;
    if (v) { pattern.disabled = true; for (const el of [experts, routes, topic, topicCount, addTopic]) el.disabled = true; } else showWhat();
    end.disabled = v; newModel.disabled = v || end.value !== 'new';   // a prompt or prefix run ends with an adapter, not a patch
    if (v && lr.value === '1e-5') lr.value = '1e-2';
    if (!v && lr.value === '1e-2') lr.value = '1e-5';
  }
  tune.addEventListener('change', showTune);
  // Chosen experts (docs/expert-training.md): layer:expert, or a concept of the model's expert map and how many of its strongest.
  const experts = text('', 'e.g. python:4, 12:3'), routes = h('input', { type: 'checkbox' }), topic = h('select'), topicCount = text('1', '', 'numeric'), addTopic = h('button', { type: 'button' }, 'Add'), topicNote = h('div', { class: 'help' });
  const expertsRow = h('div', { class: 'row' }, topic, Object.assign(topicCount, { size: 3, 'aria-label': 'How many of its strongest experts' }), addTopic);
  let expertMap = null;
  function showWhat() {
    pattern.disabled = what.value !== 'pattern';
    for (const el of [experts, routes, topic, topicCount, addTopic]) el.disabled = what.value !== 'experts';
  }
  what.addEventListener('change', showWhat);
  function describeTopic() {
    const c = expertMap?.concepts?.find(x => x.name === topic.value), n = Math.max(1, parseInt(topicCount.value, 10) || 1);
    topicNote.textContent = !expertMap ? 'This model has no expert map: name experts as layer:expert, or measure a map first (amql-cli expert-map).'
      : !c ? '' : c.top?.length ? `Its strongest: ${c.top.slice(0, n).map(t => `layer ${t.layer} expert ${t.expert}`).join(', ')}${n > c.top.length ? ` (only ${c.top.length} listed here)` : ''}.` : 'The map has no expert it uses more than usual.';
  }
  async function loadMap() {
    expertMap = null; topic.replaceChildren(); describeTopic();
    const m = modelName();
    if (!m) return;
    const at = over() ? `/amql/models/${encodeURIComponent(m)}/explore` : `/amql/containers/${encodeURIComponent(m)}/explore`;
    const d = await server.get(at, { signal }).catch(() => null);
    if (m !== modelName()) return;   // chosen again meanwhile
    expertMap = d?.experts && !d.experts.error ? d.experts : null;
    topic.append(...(expertMap?.concepts ?? []).map(c => h('option', { value: c.name }, c.aliases?.length ? `${c.name} (${c.aliases.join(', ')})` : c.name)));
    describeTopic();
  }
  topic.addEventListener('change', describeTopic);
  topicCount.addEventListener('input', describeTopic);
  addTopic.addEventListener('click', () => {
    if (!topic.value) return;
    const n = Math.max(1, parseInt(topicCount.value, 10) || 1), item = n === 1 ? topic.value : `${topic.value}:${n}`;
    experts.value = [...experts.value.split(',').map(x => x.trim()).filter(Boolean), item].join(', ');
  });
  const adv = {
    device: text('', 'automatic'), warmup: text('', '2% of the steps', 'numeric'), schedule: h('select', null, h('option', { value: '' }, 'amql-cli\'s default'), ['cosine', 'linear', 'constant'].map(s => h('option', null, s))),
    'min-lr': text('', 'a tenth of the rate', 'decimal'), 'weight-decay': text('', '0.1', 'decimal'), clip: text('', 'amql-cli\'s default', 'decimal'), 'eval-every': text('', 'amql-cli\'s default', 'numeric'),
    'save-every': text('', 'amql-cli\'s default', 'numeric'), 'save-minutes': text('', 'none', 'decimal'), keep: text('', 'amql-cli\'s default', 'numeric'), seed: text('', 'amql-cli\'s default', 'numeric'),
    'max-minutes': text('', 'no limit', 'decimal'), threads: text('', 'every core', 'numeric'),
  };
  const tf32 = h('input', { type: 'checkbox' }), eos = h('input', { type: 'checkbox' }), extra = text('', '--optimizer sven --sven-rank 4');

  // ── nodes: one model spread over them (tp) or a copy on each (dp) ──
  const nodes = nodesFields('tr');

  // ── a persona held while it trains (docs/persona-vectors.md, section 5) ──
  const persona = specFolder('tr-persona'), personaArgs = text('', '--persona-mode pin --persona-lambda 0.1');

  // ── at the end ──
  const end = h('select'), newModel = text('', 'name of the new model'), apply = h('select', null, h('option', { value: 'memory' }, 'Put the trained weights into the served model'), h('option', { value: 'none' }, 'Keep them in the run only'));
  const reload = h('input', { type: 'checkbox' });
  const start = h('button', { class: 'primary', disabled: !can, title: can ? null : 'This server is changed only with its API key.' }, 'Start training');
  const sendOnly = h('button', { disabled: !can, title: 'Sends the data and starts nothing: a pipeline can start the run.' }, 'Send the data only');

  const overOnly = [], containerOnly = [];
  const mark = (list, ...els) => { list.push(...els.filter(Boolean)); return els; };
  function shape() {
    const o = over();
    if (!named) runName.value = newName(modelName());
    const chosen = end.value;
    end.replaceChildren(h('option', { value: 'update' }, `Update ${modelName() || 'the model'} with what it learned`), h('option', { value: 'new' }, 'Make a new model'), h('option', { value: 'none' }, 'Keep only the weight patch'));
    if (chosen) end.value = chosen;
    newModel.disabled = end.value !== 'new';
    for (const el of overOnly) el.hidden = !o;
    for (const el of containerOnly) el.hidden = o;
    modelNote.textContent = o ? `${modelName()} is trained inside ${server.label}, from the weights it serves, and goes on serving meanwhile; requests are slower while it trains. Validation takes classes from a field only (no rules).`
      : model.value ? `Training never changes ${modelName()} until you bake the result into it. The run reads its newest version.` : 'The model store is empty: send a model to it from the Store page.';
  }
  model.addEventListener('change', shape);
  model.addEventListener('change', loadMap);
  end.addEventListener('change', () => { newModel.disabled = end.value !== 'new'; if (!newModel.disabled) newModel.focus(); });

  const gpus = system?.gpus?.length ? h('p', { class: 'muted small' }, 'GPUs: ' + system.gpus.map(g => `${g.index} ${g.name} (${bytes(g.memory_used_bytes)} of ${bytes(g.memory_total_bytes)} in use)`).join('; ') + '. A served model shares the GPU with the run.')
    : h('p', { class: 'muted small' }, `${server.label} reports no GPU: the run is on its CPU.`);

  root.append(h('div', { class: 'head' }, h('h1', null, 'Train'), h('a', { class: 'button', href: '#runs' }, 'Runs')),
    training.enabled === false ? h('div', { class: 'card note' }, `Training is turned off on ${server.label} (--no-train).`) : '',
    training.cli ? '' : h('div', { class: 'card note' }, `${server.label} cannot find amql-cli, so a run cannot start.`),
    h('div', { class: 'card' }, h('h2', null, 'Model and data'), h('div', { class: 'form' }, field('model', 'Model', model), field('name', 'Run name', runName, 'Letters, digits, ".", "_" and "-". The run\'s folder on the server.')), modelNote,
      h('h3', null, 'Training data'), h('p', { class: 'muted small' }, 'Each epoch trains the files in this order, each shuffled within itself. JSONL of {"prompt", "completion"} learns the completion only (render the prompt with the model\'s chat template first); {"text"} and plain text learn everything.'),
      data, h('label', { class: 'small' }, mix, ' Mix the files: shuffle them all together instead (--data-mix)'),
      h('h3', null, 'Held-out data'), h('p', { class: 'muted small' }, 'Optional: a file the model is not trained on. Its loss is scored as the run goes, and the weights that scored best are kept.'), held,
      h('div', { class: 'gap-top' }, hubToken(server))),
    h('details', { class: 'card' }, h('summary', null, h('b', null, 'Validation'), h('span', { class: 'muted small' }, ' (optional) scores a corpus as the run goes, by class and by file')),
      h('div', { class: 'gap-top' }, vfiles),
      h('div', { class: 'form gap-top' }, field('cf', 'Class field', classField, 'Empty: class, then label.'), field('tf', 'Text field', textField),
        ...mark(containerOnly, ...field('rules', 'Rules file', rules, 'Optional: a classifier\'s rules sort the rows into classes once.')),
        ...mark(containerOnly, ...field('cs', 'Classifier server', classifyServer, 'Its host must be one the server\'s --judge-hosts allows.')),
        ...mark(containerOnly, ...field('ck', 'Classifier key', classifyKey, 'Sent with the start, reaches the run alone, and is kept nowhere.')),
        ...mark(containerOnly, ...field('cm', 'Classifier model', classifyModel)),
        field('ve', 'How often (steps)', validateEvery), field('fa', 'Fail above (loss)', failAbove), field('vl', 'Rows at most', validateLimit))),
    h('div', { class: 'card' }, h('h2', null, 'How to train'),
      h('div', { class: 'form' }, h('label', { for: 'tr-len' }, 'How long'), h('div', { class: 'row' }, Object.assign(howLong, { id: 'tr-len', 'aria-label': 'How long' }), length),
        field('tune', 'Kind of fine-tuning', tune, 'Prompt and prefix tuning train only a few vectors, with every weight of the model fixed (Rowan by default), and end with an adapter the server runs beside the model, chosen per request; nothing is baked into the model unless you bake it (amql-cli virtual-tokens bake). Not over a loaded model.'),
        field('vt', 'Virtual tokens', vtokens, 'How many learned rows (--virtual-tokens).'), field('vi', 'Start from text', vinit, 'Optional: the virtual tokens start as the rows of this text\'s tokens (--virtual-init).'),
        field('lr', 'Learning rate', lr), field('seq', 'Sequence length', seqLen, 'Tokens a sequence.'), field('what', 'What to train', what), field('pat', 'Pattern', pattern, 'Weights by name; several separated by spaces.'),
        field('experts', 'Experts', experts, 'layer:expert, or a concept of the expert map: its strongest expert, or name:N for its N strongest. Only these learn (with Rowan unless More arguments say otherwise); the router and every other weight stay as they are.'),
        field('routes', 'Their router rows too', routes, 'Each chosen expert\'s row of its layer\'s router learns as well, so the router learns to send the topic to it; every other row stays as it is (--train-expert-routes). Needed for an added expert to part from the one it was copied from.'),
        h('label', { for: 'tr-topic' }, 'Experts for a topic'), h('div', null, Object.assign(expertsRow, { id: 'tr-topic' }), topicNote),
        field('batch', 'Batch', batch), field('acc', 'Accumulation', accumulate, 'Each step learns from batch × accumulation sequences however that is split; the split changes the memory used, not the result.')),
      h('details', { class: 'gap-top' }, h('summary', null, 'Advanced'), h('div', { class: 'form gap-top' }, Object.entries(adv).flatMap(([k, el]) => field('a-' + k, '--' + k, el)),
        field('tf32', 'TF32', tf32, 'Faster matrix products on a GPU, a little less exact.'), field('eos', 'End each example with the end token', eos), field('extra', 'More arguments', extra, 'Options from the server\'s allow-list, separated by spaces; nothing that names a path.')))),
    ...mark(containerOnly, h('details', { class: 'card' }, h('summary', null, h('b', null, 'Nodes'), h('span', { class: 'muted small' }, ' (optional) more than one device, or cluster partners')), gpus, nodes.el)),
    ...mark(containerOnly, h('details', { class: 'card' }, h('summary', null, h('b', null, 'Persona'), h('span', { class: 'muted small' }, ' (optional) hold a persona while it trains')),
      h('p', { class: 'muted small' }, 'The spec\'s folder: one *.persona.json at its top and every file it names. The run creates the persona and holds it; the options below go to amql-cli train.'),
      h('div', { class: 'form' }, h('label', { for: 'tr-persona' }, 'Spec folder'), persona.el, field('pa', 'Persona options', personaArgs, 'Such as --persona-mode, --persona-lambda, --persona-hold; nothing that names a path.')))),
    h('div', { class: 'card' }, h('h2', null, 'When it finishes'),
      h('div', { class: 'form' }, ...mark(containerOnly, ...field('end', 'Then', end, 'The run keeps a weight patch; the run\'s page bakes it into the model (staged, then committed) or into a new model when you say.')),
        ...mark(containerOnly, ...field('as', 'New model', newModel)), ...mark(overOnly, ...field('apply', 'Then', apply)),
        ...mark(overOnly, ...field('reload', 'Load it again if it must be', reload, 'Where the trained weights cannot go in while it serves (some 4-bit weights on a GPU), the model is loaded again: an outage, and more memory.')))),
    h('div', { class: 'row' }, start, ...mark(containerOnly, sendOnly), said));
  if (query.get('experts')) { what.value = 'experts'; experts.value = query.get('experts'); routes.checked = query.get('routes') === '1'; }
  shape();
  showWhat();
  showTune();
  loadMap();

  const list = t => t.split(/[\s,]+/).map(s => s.trim()).filter(Boolean);
  function argumentsOf() {
    const a = [], put = (o, v) => { if (v != null && String(v).trim() !== '') a.push(o, String(v).trim()); };
    put('--' + length.value, howLong.value); put('--lr', lr.value); put('--seq-len', seqLen.value); put('--batch', batch.value); put('--accumulate', accumulate.value);
    const virtual = tune.value !== 'full';
    if (virtual) { a.push('--tune', tune.value); put('--virtual-tokens', vtokens.value); put('--virtual-init', vinit.value); }
    if (!virtual && what.value === 'noembed') a.push('--freeze', 'embedding');
    if (!virtual && what.value === 'pattern') { if (!pattern.value.trim()) throw new ApiError(400, 'Name the weights to train, or choose another What to train.'); for (const p of list(pattern.value)) a.push('--train-only', p); }
    if (!virtual && what.value === 'experts') { const e = list(experts.value); if (!e.length) throw new ApiError(400, 'Name the experts to train (layer:expert or a concept), or choose another What to train.'); a.push('--train-experts', e.join(',')); if (routes.checked) a.push('--train-expert-routes'); }
    for (const [k, el] of Object.entries(adv)) put('--' + k, el.value);
    if (tf32.checked) a.push('--tf32');
    if (eos.checked) a.push('--eos');
    if (mix.checked) a.push('--data-mix');
    if (vfiles.items().length) { put('--validate-every', validateEvery.value); put('--validate-fail-above', failAbove.value); put('--validate-limit', validateLimit.value); put('--validate-class-field', classField.value); put('--validate-text-field', textField.value); if (!over()) put('--validate-classify-model', classifyModel.value); }
    a.push(...(extra.value.match(/"[^"]*"|\S+/g) ?? []).map(t => t.replace(/^"|"$/g, '')));
    if (!over() && persona.chosen()) a.push(...(personaArgs.value.match(/"[^"]*"|\S+/g) ?? []).map(t => t.replace(/^"|"$/g, '')));
    return a;
  }

  start.addEventListener('click', () => go(true));
  sendOnly.addEventListener('click', () => go(false));
  async function go(startIt) {
    const name = runName.value.trim(), m = modelName();
    if (!m) return said.say('Choose a model.', true);
    const bad = nameProblem(name);
    if (bad) return said.say(bad, true);
    if (!data.items().length) return said.say('Add the training data.', true);
    if (!over() && end.value === 'new' && !newModel.value.trim()) return said.say('Name the new model.', true);
    if (!over() && classifyModel.value.trim() && !rules.files[0]) return said.say('A classifier model is used with a rules file: choose one, or clear Classifier model.', true);
    if (!over() && persona.problem()) return said.say(persona.problem(), true);
    if (tune.value !== 'full' && over()) return said.say('Prompt and prefix tuning train an adapter beside the model: choose the model from the store, not a loaded one.', true);
    let split;
    try { split = over() ? {} : nodes.body(); } catch (e) { return said.say(e.message, true); }
    let args;
    try { args = argumentsOf(); } catch (e) { return said.say(e.message, true); }
    const at = runAt('training', name);
    start.disabled = sendOnly.disabled = true;
    const existing = await server.get(at, { signal }).catch(e => { if (e.status === 404) return null; said.say(e.message, true); return false; });
    const free = () => { start.disabled = sendOnly.disabled = !can; };
    if (existing === false) return free();
    if (existing && existing.state !== 'new') { free(); return said.say(`${server.label} already has a run named ${name}: choose another name.`, true); }
    if (existing && !await confirm(`${server.label} has a run named ${name} that was set up but never started (a send that stopped part-way, or data sent for a pipeline). Delete it and send everything again?`, 'Delete and send')) return free();
    const ok = await said.run('Sending…', async () => {
      if (existing) await server.call('DELETE', at, undefined, { signal });
      const say = t => said.say(t);
      await sendData(server, data.items(), { file: (i, ext) => `${at}/data/data?index=${i}&ext=${ext}`, dataset: i => `${at}/dataset/data?index=${i}`, exts: DataExts }, say, signal);
      await sendData(server, held.items(), { file: (i, ext) => `${at}/data/eval?ext=${ext}`, dataset: () => `${at}/dataset/eval`, exts: DataExts }, say, signal);
      await sendData(server, vfiles.items(), { file: (i, ext) => `${at}/data/validate?index=${i}&ext=${ext}`, dataset: i => `${at}/dataset/validate?index=${i}`, exts: ValidateExts }, say, signal);
      if (!over() && rules.files[0]) { say('Sending the rules…'); await sendFile(server, `${at}/validate-rules`, rules.files[0], signal); }
      if (!over() && persona.chosen()) for (const f of persona.chosen().files) { say(`Sending ${f.path}…`); await sendFile(server, `${at}/persona/${f.path.split('/').map(encodeURIComponent).join('/')}`, f.file, signal); }
      const body = { arguments: args };
      if (over()) Object.assign(body, { over: m, apply: apply.value, reload: reload.checked || undefined });
      else {
        body.container = m;
        Object.assign(body, split);
        if (persona.chosen()) body.persona = true;
        if (rules.files[0] && (classifyServer.value.trim() || classifyKey.value)) body.validate = { classifyServer: classifyServer.value.trim() || undefined, classifyKey: classifyKey.value || undefined };
      }
      if (server.hfToken && [...data.items(), ...held.items(), ...vfiles.items()].some(i => i.dataset)) body.hfToken = server.hfToken;
      if (!startIt) return { sentOnly: true };
      say('Starting…');
      return server.call('POST', at, body, { signal });
    }, r => r.sentOnly ? `The data of ${name} is on ${server.label}. Build a pipeline to start it: the step gives its arguments, devices, dataset token and classifier key; the settings typed here are not kept.` : `Started (${r.state}).`);
    free();
    if (ok?.sentOnly) return;
    if (ok) {
      classifyKey.value = '';
      keepNodes(server, name, over() || !(split.tp || split.dp) ? null : split);
      const then = over() || tune.value !== 'full' ? null : end.value === 'new' ? { then: 'new', as: newModel.value.trim() } : end.value === 'update' ? { then: 'update' } : null;
      location.hash = '#run?' + new URLSearchParams({ kind: 'training', name, ...(then ?? {}) });
    }
  }
}

