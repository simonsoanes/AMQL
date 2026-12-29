// What the Drafter page and a pipeline's drafter step share: the fields of a drafter run's request (/amql/drafter-runs),
// a run's state coloured, and the figures a run reports: held-out scores, per-row rates, the two sides' speeds,
// memory, the measure's gate table and the promotion record. A run never promotes itself: promotion is an explicit,
// confirmed step of its own (the Drafter page's Promote, or a pipeline stage that asks for it).
import { h, num, bytes, ago, table } from './lib.js';
import { datasetProblem } from './training.js';

export const at = n => '/amql/drafter-runs/' + encodeURIComponent(n);
export const DefaultData = 'hf://datasets/allenai/tulu-3-sft-mixture';

/** A run that is training or about to: Pause and Stop apply. */
export const training = s => ['starting', 'preparing', 'held-out', 'running', 'pausing'].includes(s);
/** A run the server is working on in any way: the page polls quickly while one is. */
export const busy = s => training(s) || s === 'measuring';

/** A drafter run's state, coloured: going amber, measured or promoted green, rejected or failed red. */
export function drafterState(s) {
  const cls = ['finished', 'measured', 'promoted', 'done'].includes(s) ? 'good' : busy(s) || ['paused', 'waiting', 'promoting'].includes(s) ? 'warn'
    : ['failed', 'interrupted', 'rejected'].includes(s) ? 'bad' : '';
  return h('span', { class: 'state ' + cls }, s ?? 'unknown');
}

export const share = v => v == null ? '–' : (100 * v).toFixed(1) + '%';
const loss = v => v == null ? '–' : Number(v).toFixed(4);

/**
 * The fields of a drafter run's request, ids under pre. models(list) gives the loaded models to choose from. body()
 * answers the request (snake_case, as the server takes it) or throws naming what is wrong; the token typed is sent as
 * hfToken and kept nowhere. There is no promote field: a run never promotes itself.
 */
export function requestFields(pre) {
  const id = k => `${pre}-${k}`;
  const text = (k, value = '', placeholder = '', mode) => h('input', { id: id(k), value, placeholder, autocomplete: 'off', inputmode: mode });
  const field = (k, label, input, help) => [h('label', { for: id(k) }, label), input, help ? h('div', { class: 'help' }, help) : null];
  const choice = (k, options, value) => { const s = h('select', { id: id(k) }, options.map(([v, t]) => h('option', { value: v }, t))); s.value = value; return s; };
  const model = h('select', { id: id('model') }, h('option', { value: '' }, 'Reading…'));
  const data = text('data', DefaultData), token = h('input', { id: id('token'), type: 'password', autocomplete: 'off' });
  const tokens = text('tokens', '5000000', '5000000', 'numeric');
  const start = choice('start', [['mtp', 'mtp: from the model\'s one-token drafter'], ['plain', 'plain: fresh'], ['current', 'current: the block drafter it serves']], 'mtp');
  const held = text('held', '', 'the first user turns of the data');
  const rank = text('rank', '', '0', 'numeric'), layers = text('layers', '', '3', 'numeric'), window = text('window', '', '2048', 'numeric');
  const anchorShare = text('anchor', '', '0.25', 'decimal'), lr = text('lr', '', '3e-4', 'decimal');
  const weighting = choice('weighting', [['', 'decay (the default)'], ['dpace', 'dpace'], ['dpace-cumulative', 'dpace-cumulative'], ['dpace-continuation', 'dpace-continuation']], '');
  const tokenLoss = choice('loss', [['', 'ce (the default)'], ['kl', 'kl'], ['tv', 'tv'], ['lk', 'lk'], ['lk-alpha', 'lk-alpha'], ['renyi', 'renyi']], '');

  const el = h('div', null, h('div', { class: 'form' },
    field('model', 'Model', model, 'A loaded model: the run reads the engine that serves it, and trains a drafter for it.'),
    field('data', 'Data', data, 'Hugging Face datasets (hf://datasets/owner/name), streamed so nothing is downloaded first, or files under the server\'s training folder; several split by spaces.'),
    field('token', 'Hugging Face token', token, 'Optional, for a gated dataset: sent with this start as hfToken and kept nowhere, not even in this browser.'),
    field('tokens', 'Token budget', tokens, 'How many tokens of the data the run reads.'),
    field('start', 'Start', start),
    field('held', 'Held-out prompts', held, 'Optional: a file under the training folder, a prompt a line.')),
    h('details', { class: 'gap-top' }, h('summary', null, 'Advanced'), h('div', { class: 'form gap-top' },
      field('rank', 'Selector rank', rank), field('layers', 'Layers', layers), field('window', 'Window', window),
      field('anchor', 'Anchor share', anchorShare), field('weighting', 'Weighting', weighting), field('loss', 'Token loss', tokenLoss), field('lr', 'Learning rate', lr),
      h('div', { class: 'help' }, 'Empty fields take the server\'s defaults.'))));

  function body() {
    if (!model.value) throw new Error('Choose a loaded model.');
    const sources = data.value.split(/[\s,]+/).filter(Boolean);
    for (const s of sources) if (/^(hf:|https:\/\/huggingface\.co)/.test(s)) { const bad = datasetProblem(s); if (bad) throw new Error(bad); }
    const b = { model: model.value, start: start.value };
    if (sources.length) b.data = sources;
    const whole = (input, key, name) => { const t = input.value.trim(); if (!t) return; const n = Number(t); if (!Number.isInteger(n) || n < 0) throw new Error(`${name} is a whole number.`); b[key] = n; };
    const real = (input, key, name) => { const t = input.value.trim(); if (!t) return; const n = Number(t); if (!Number.isFinite(n) || n <= 0) throw new Error(`${name} is a number above 0.`); b[key] = n; };
    whole(tokens, 'tokens', 'The token budget'); whole(rank, 'selector_rank', 'Selector rank'); whole(layers, 'layers', 'Layers'); whole(window, 'window', 'Window');
    real(anchorShare, 'anchor_share', 'Anchor share'); real(lr, 'lr', 'The learning rate');
    if (weighting.value) b.weighting = weighting.value;
    if (tokenLoss.value) b.token_loss = tokenLoss.value;
    if (held.value.trim()) b.held_out = held.value.trim();
    if (token.value.trim()) b.hfToken = token.value.trim();
    return b;
  }
  /** The loaded models to choose from; the one chosen is kept where it is still there. */
  function models(list) {
    const was = model.value;
    model.replaceChildren(...(list.length ? list.map(m => h('option', { value: m }, m)) : [h('option', { value: '' }, 'No model is loaded')]));
    if (list.includes(was)) model.value = was;
  }
  return { el, body, models, model, clearSecrets: () => { token.value = ''; }, token: () => token.value.trim() };
}

/** The models a server has loaded (micromodels left out): a drafter run reads the engine serving one. */
export async function loadedModels(server, signal) {
  const { data } = await server.get('/v1/models', { signal });
  return (data ?? []).filter(m => m.state === 'loaded' && m.kind !== 'micromodel').map(m => m.id);
}

/** The known agreement problem the server states in every run's note: shown wherever a run or step is. */
export const noteView = note => note ? h('div', { class: 'card banner' }, h('p', { class: 'small flush' }, note)) : '';

/** A figure's value: agreement as a share, the rest as numbers. */
const figureValue = f => f.value == null ? '–' : f.name === 'agreement' ? share(f.value) : num(f.value, 2);

/** The measure's gate table: each figure, its value, the bar it must reach, whether it did, and why. */
export function gateView(m) {
  if (!m) return h('p', { class: 'muted small' }, 'Not measured yet.');
  const verdict = m.passed ? h('span', { class: 'state good' }, 'gate passed') : h('span', { class: 'state bad' }, 'gate not passed');
  const b = m.bench, a = m.agreement;
  return h('div', null, h('p', { class: 'small' }, verdict, ` · measured ${ago(m.measured)}`),
    table(['Figure', '#Value', 'Bar', 'Pass', 'Detail'], (m.figures ?? []).map(f => [f.name, figureValue(f), h('span', { class: 'wrap' }, f.bar ?? '–'),
      f.pass == null ? h('span', { class: 'muted' }, 'no bar') : f.pass ? h('span', { class: 'state good' }, 'pass') : h('span', { class: 'state bad' }, 'fail'),
      h('span', { class: 'wrap small' }, f.detail ?? '')]), 'No figures.'),
    a ? h('p', { class: 'muted small' }, `Agreement: ${num(a.same)} of ${num(a.all)} drafts the same (${num(a.whole_blocks)} of ${num(a.blocks)} whole blocks); kept a block, engine ${share(a.engine_kept_a_block)}, trainer ${share(a.trainer_kept_a_block)}.${a.taps_apart == null ? '' : ` Both drafted from the engine's taps at each anchor; taps from one prompt pass of the whole sequence (training's with taps "whole") are ${share(a.taps_apart)} apart from them (shown, not gated).`}`) : '',
    b ? h('p', { class: 'muted small' }, `Bench: ${num(b.replies)} replies, ${num(b.mismatches)} unlike plain decode; plain ${num(b.plain_tok_s, 1)} tok/s, candidate ${num(b.candidate_tok_s, 1)} tok/s (${num(b.tokens_a_step, 2)} tokens a step), in service ${b.in_service_tok_s == null ? 'no drafter' : num(b.in_service_tok_s, 1) + ' tok/s'}.`) : '');
}

/**
 * The promotion record, or where the drafter is when there is none: a run's drafter stays in its run folder on the
 * server until it is installed, which is a separate, explicit step.
 */
export function promotionView(p, name, folder) {
  const where = folder ? `in ${folder} on the server` : `in its run folder on the server (${name ? '.drafter-runs/' + name : 'under .drafter-runs'} in the training folder)`;
  if (!p || p.promoted !== true) return h('div', null,
    p?.error ? h('p', { class: 'bad small' }, 'The last promotion failed: ' + p.error) : '',
    h('p', { class: 'muted small' }, `Not promoted. The drafter is ${where}; the model keeps serving the drafter it had. Installing it is a separate, explicit step: Promote, after a measure whose gate passes.`));
  return h('div', null, table(['', ''], [
    ['Container', h('span', { class: 'wrap' }, p.container ?? '–')], ['Version', `${p.from_version ?? '–'} → ${p.to_version ?? '–'}`],
    ['Model', h('span', { class: 'wrap' }, p.model ?? '–')], ['When', ago(p.at)], ['Peers', h('span', { class: 'wrap' }, p.peers ?? '–')]], ''),
    h('p', { class: 'small' }, 'This changed this node only: a peer keeps the drafter it serves. Roll back drafter puts the version before back.'));
}

/** The per-row rates of a held-out score: kept, and kept given the row before was. */
export function rowsView(e) {
  const kept = e?.rows_kept ?? [], given = e?.rows_given_previous ?? [];
  const n = Math.max(kept.length, given.length);
  return table(['#Row', '#Kept', '#Kept given the row before'], Array.from({ length: n }, (_, i) => [i + 1, share(kept[i]), share(given[i])]), 'No held-out score yet.');
}

/** Memory as the run reports it: bytes as sizes, counts as numbers. */
export function memoryView(m) {
  if (!m) return h('p', { class: 'muted small' }, 'Not reported (the run has not reached its trainer).');
  return table(['', '#'], Object.entries(m).map(([k, v]) => [k.replace(/_bytes$/, '').replace(/_/g, ' '), typeof v === 'number' && k.endsWith('_bytes') ? bytes(v) : typeof v === 'number' ? num(v) : String(v ?? '–')]), '');
}

/** The two sides' speeds, shown apart: they run in turns, so neither is the run's speed. */
export const speedText = s => s ? `trainer ${num(s.trainer_anchors_per_second, 1)} anchors/s · making ${num(s.making_tokens_per_second, 1)} tokens/s` : '–';

/** A drafter step's or run's figures in a line: tokens, anchors, held-out loss and kept a block. */
export function figuresLine(d) {
  const e = d?.held_out;
  return `${num(d?.tokens_seen)} of ${num(d?.tokens_budget)} tokens · ${num(d?.anchors_trained)} anchors · held-out loss ${loss(e?.loss)} · kept a block ${share(e?.kept_a_block)}`;
}
export { loss as lossText };
