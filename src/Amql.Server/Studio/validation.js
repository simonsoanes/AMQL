// Corpus validation's numbers (docs/corpus-validation.md): a report's groups by class or by file, the worst rows, and
// the validate lines of a training run's log, whose change is measured against step 0.
import { h, table, num } from './lib.js';
import { readText, jsonLines, runAt } from './training.js';

const signed = v => v == null ? '–' : (v > 0 ? '+' : '') + v.toFixed(4);

/** A report's groups as a table, one row per class (or file) and the whole set. */
export function groupTable(report, by = 'classes', start) {
  const groups = [...(report[by] ?? []), report.all && { ...report.all, name: 'All' }].filter(Boolean);
  const withChange = groups.some(g => g.change != null), withFailing = groups.some(g => g.failing != null);
  const heads = [by === 'files' ? 'File' : 'Class', '#Rows', ...(start ? ['#' + start.title] : []), '#Loss', '#Bits per byte', '#Perplexity', '#Median row', '#90th row', ...(withChange ? ['#Change'] : []), ...(withFailing ? ['#Failing'] : [])];
  return table(heads, groups.map(g => [h('span', { class: 'wrap' }, g.name === 'All' ? h('b', null, 'All') : g.name), num(g.rows), ...(start ? [start.of(by, g.name)?.toFixed(4) ?? '–'] : []), g.loss?.toFixed(4) ?? '–', g.bitsPerByte?.toFixed(4) ?? '–',
    g.perplexity == null ? '–' : num(g.perplexity, 2), g.rowLossMedian?.toFixed(4) ?? '–', g.rowLossP90?.toFixed(4) ?? '–', ...(withChange ? [signed(g.change)] : []), ...(withFailing ? [num(g.failing)] : [])]),
    by === 'files' ? 'No files.' : 'No classes: the rows had no class field.');
}

/** A table that switches between classes and files. */
export function groupsCard(title, report, note, start) {
  let by = (report.classes?.length ? 'classes' : 'files');
  const body = h('div'), classes = h('button', { type: 'button' }, 'Classes'), files = h('button', { type: 'button' }, 'Files');
  const draw = () => { classes.setAttribute('aria-pressed', by === 'classes'); files.setAttribute('aria-pressed', by === 'files'); body.replaceChildren(groupTable(report, by, start)); };
  classes.addEventListener('click', () => { by = 'classes'; draw(); }); files.addEventListener('click', () => { by = 'files'; draw(); });
  draw();
  return h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, title), h('div', { class: 'row' }, classes, files)), note ? h('p', { class: 'muted small' }, note) : null, body);
}

/** A finished validation run's report, from its result files: the whole set, the groups, the worst rows. */
export async function reportView(server, name, signal, baselineName) {
  const at = runAt('validation', name) + '/files/result/';
  const report = JSON.parse((await readText(server, at + 'report.json', 64 << 20, signal)).text);
  const all = report.all ?? {};
  const tiles = h('div', { class: 'tiles' },
    tileOf('Loss', all.loss?.toFixed(4), 'nats a token'), tileOf('Bits per byte', all.bitsPerByte?.toFixed(4)), tileOf('Perplexity', all.perplexity == null ? '–' : num(all.perplexity, 2)),
    tileOf('Rows', num(report.rows), [report.unusable ? `${num(report.unusable)} unusable` : null, report.unclassified ? `${num(report.unclassified)} without a class` : null].filter(Boolean).join(', ') || null),
    all.failing != null ? tileOf('Failing rows', num(all.failing), report.failAbove != null ? `loss above ${report.failAbove}` : null) : null,
    all.change != null ? tileOf('Change', signed(all.change), baselineName ? 'against ' + baselineName : 'against the baseline') : null,
    report.complete === false ? tileOf('Stopped', 'part', 'only the rows scored before it stopped') : null);
  const worst = h('div', null, h('p', { class: 'muted small' }, 'Reading the rows…'));
  readText(server, at + 'rows.jsonl', 32 << 20, signal).then(({ text, cut }) => {
    const rows = jsonLines(text).sort((a, b) => (b.loss ?? 0) - (a.loss ?? 0)).slice(0, 50);
    worst.replaceChildren(cut ? h('p', { class: 'muted small' }, 'The rows file is large: the worst of its first 32 MiB are shown.') : '',
      table(['#Loss', 'Class', 'File', 'Text'], rows.map(r => [r.loss?.toFixed(4) ?? '–', r.class ?? '–', h('span', { class: 'wrap' }, `${r.file ?? ''}${r.ordinal != null ? ' #' + r.ordinal : ''}`), h('span', { class: 'wrap' }, r.preview ?? '')]), 'No rows.'));
  }, e => { if (e.name !== 'AbortError') worst.replaceChildren(h('p', { class: 'bad' }, e.message)); });
  return h('div', null, h('div', { class: 'card' }, h('h2', null, 'The whole set'), tiles),
    groupsCard(report.baseline ? `By class or file, against ${baselineName ?? 'the baseline'}` : 'By class or file', report),
    h('div', { class: 'card' }, h('h2', null, 'The 50 worst rows'), worst));
}

const tileOf = (k, v, d) => h('div', { class: 'tile' }, h('div', { class: 'k' }, k), h('div', { class: 'v' }, v ?? '–'), d ? h('div', { class: 'd' }, d) : null);

/** The validate lines of a training log: the first (step 0) and the latest, as a table of the latest with its change. */
export function trainingValidation() {
  const el = h('div', { hidden: true });
  let first = null, latest = null;
  el.add = (lines, restarted) => {
    if (restarted) { first = latest = null; }
    let changed = restarted;
    for (const l of lines) {
      if (l.kind === 'validate') { first ??= l; latest = l; changed = true; }
      // A resume goes on from its checkpoint: a validation of the steps thrown away no longer counts.
      else if (l.kind === 'start' && Number.isFinite(l.step)) {
        if (latest && latest.step > l.step) { latest = null; changed = true; }
        if (first && first.step > l.step) first = null;
      }
    }
    latest ??= first;
    if (!changed) return;
    el.hidden = !latest;
    if (!latest) return el.replaceChildren();
    const f = first, start = { title: `At step ${num(f.step)}`, of: (by, name) => (name === 'All' ? f.all : (f[by] ?? []).find(g => g.name === name))?.loss };
    el.replaceChildren(groupsCard(`Validation at step ${num(latest.step)}`, latest, `The change is against step ${num(f.step)}.`, start));
  };
  return el;
}
