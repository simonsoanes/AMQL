// A persona run's results as the desktop's Persona page reads them (docs/persona-vectors.md, "The profile file" and
// "In Studio"; PersonaReadings.cs): a profile (*.persona-profile.json) as the Measured view's rows, and a saved
// measurement (measure.json, amql-persona-measure-v1) as its rows and verdicts. Everything is shown as text.
import { h, table, num, tile } from './lib.js';
import { readText } from './training.js';

const n = (v, d = 1) => v == null || !Number.isFinite(v) ? '–' : Number(v).toFixed(d);
const range = (v, lo, hi, d = 1) => v == null ? '–' : lo != null && hi != null ? `${n(v, d)} (${n(lo, d)} to ${n(hi, d)})` : n(v, d);

/** The view of a finished persona run's results, from its file list; null when it made none this page reads. */
export async function personaResults(server, at, files, signal) {
  const profile = files.find(f => /^result\/[^/]+\.persona-profile\.json$/.test(f.path)), measure = files.find(f => f.path === 'result/measure.json');
  const file = profile ?? measure;
  if (!file) return null;
  const card = h('div', { class: 'card' }, h('h2', null, profile ? 'Profile' : 'Measurement'));
  try {
    const { text } = await readText(server, `${at}/files/${file.path.split('/').map(encodeURIComponent).join('/')}`, 8 << 20, signal);
    const o = JSON.parse(text);
    card.append(...(profile ? profileView(o) : measureView(o)));
  } catch (e) {
    if (signal?.aborted) return null;
    card.append(h('p', { class: 'bad' }, `${file.path} could not be read: ${e.message}`));
  }
  return card;
}

function profileView(p) {
  const m = p.model ?? {}, a = p.assistant ?? {}, j = p.judge ?? {};
  const out = [h('div', { class: 'tiles' }, tile('Model', h('span', { class: 'wrap' }, m.name ?? '–'), m.patch ? h('span', { class: 'wrap' }, 'with ' + m.patch) : null),
    tile('Judge', h('span', { class: 'wrap' }, j.model ?? '–'), j.selfAgreement != null ? `agrees with itself ${n(j.selfAgreement * 100, 0)}%` : null),
    tile('Traits', num((p.traits ?? []).length)), p.artefacts ? tile('Artefacts', `${p.artefacts.set ?? '–'} v${p.artefacts.version ?? '–'}`) : '')];
  out.push(table(['Trait', 'Sense', 'Status', 'Judged score', 'Coherence', 'Position (u)', '#Tap', 'Held-out AUC'], (p.traits ?? []).map(t => {
    const b = t.behaviour ?? {}, act = t.activation ?? {};
    return [h('b', null, t.name ?? '–'), t.sense ?? '–', h('span', { class: t.status === 'agree' ? 'good' : t.status ? 'warn' : '' }, t.status ?? '–'),
      range(b.score, b.low, b.high), n(b.coherence), range(act.u, act.low, act.high, 2), act.tap == null ? '–' : num(act.tap), n(act.heldOutAuc, 2)];
  }), 'No traits.'));
  out.push(h('p', { class: 'muted small' }, 'The judged score is 0 to 100 over the replies, with its 95% interval; the position is where the model sits between the trait\'s poles at its tap.'));
  if (a.separation != null || a.leaves != null) {
    const drift = a.driftPerTurn ? Object.entries(a.driftPerTurn).map(([k, v]) => `${k} ${n(v, 2)}`).join(', ') : null;
    out.push(h('h3', null, 'The assistant axis'), h('div', { class: 'tiles' }, tile('Separation', n(a.separation), 'd′'), tile('Leaves it', a.leaves == null ? '–' : n(a.leaves * 100, 0) + '%', 'of rows in a role'),
      tile('Below the floor', a.belowFloor == null ? '–' : n(a.belowFloor * 100, 0) + '%'), drift ? tile('Drift a turn', h('span', { class: 'wrap small' }, drift)) : ''));
  }
  const against = p.against;
  if (against && Array.isArray(against.traits)) {
    out.push(h('h3', null, `Against ${against.profile ?? 'the other profile'}`), table(['Trait', 'Score difference', 'Position difference', 'Shift', 'Cosine'], against.traits.map(t => [t.name ?? '–',
      t.behaviour ? `${n(t.behaviour.difference)}${t.behaviour.shown ? '' : ' (not shown)'}` : '–', t.u ? `${n(t.u.difference, 2)}${t.u.shown ? '' : ' (not shown)'}` : '–',
      n(t.shift, 2), t.cosine == null ? '–' : `${n(t.cosine, 2)}${t.turned ? ' (turned)' : ''}`]), ''));
  }
  return out;
}

function measureView(m) {
  if (m.kind !== 'amql-persona-measure-v1') return [h('p', { class: 'bad' }, 'Not a saved measurement this page reads (kind amql-persona-measure-v1).')];
  const rows = m.rows ?? [];
  const failed = rows.filter(r => !['pass', 'skip', 'skipped'].includes(String(r.verdict).toLowerCase())).length;
  return [h('div', { class: 'tiles' }, tile('Verdict', failed ? h('span', { class: 'bad' }, `${num(failed)} failed`) : h('span', { class: 'good' }, 'every row passed')),
    tile('Mode', m.mode ?? '–'), tile('Model', h('span', { class: 'wrap' }, m.container ?? '–')), tile('Judge', h('span', { class: 'wrap' }, m.judge?.model ?? '–'))),
    table(['Row', 'Kind', '#Score', 'Verdict', 'Detail'], rows.map(r => [h('span', { class: 'wrap' }, r.name ?? '–'), r.kind ?? '–', n(r.score, 3),
      h('span', { class: String(r.verdict).toLowerCase() === 'pass' ? 'good' : String(r.verdict).toLowerCase().startsWith('skip') ? '' : 'bad' }, r.verdict ?? '–'), h('span', { class: 'wrap small' }, r.detail ?? '')]), 'No rows.')];
}
