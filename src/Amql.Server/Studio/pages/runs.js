// Every run the server keeps, of every kind: training (optimise runs among them), adapter builds, validations and
// persona runs, each with its state; a run's own page is #run.
import { h, poll, update, table, num, ago, problem } from '../lib.js';
import { kinds, runLink, runState } from '../training.js';

export default async function (root, { server, signal }) {
  const list = h('div'), notes = h('div'), pick = h('select', { 'aria-label': 'Which runs' }, h('option', { value: '' }, 'Every kind'), Object.entries(kinds).map(([k, v]) => h('option', { value: k }, v.title)));
  pick.addEventListener('change', () => { list._shown = null; refresh(); });
  root.append(h('div', { class: 'head' }, h('h1', null, 'Runs'), h('div', { class: 'row' }, h('a', { class: 'button', href: '#train' }, 'Train…'), h('a', { class: 'button', href: '#validate' }, 'Validate…'))),
    h('p', { class: 'muted small' }, `What ${server.label} runs in its training runs folder, one at a time, at below-normal priority. Open a run for its progress, log and files.`),
    notes, h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, 'On this server'), pick), list));

  async function refresh() {
    const answers = await Promise.allSettled(Object.entries(kinds).map(async ([kind, k]) => ({ kind, r: await server.get(k.list, { signal }) })));
    if (signal.aborted) return;
    const failed = answers.filter(a => a.status === 'rejected').map(a => a.reason);
    const off = answers.find(a => a.status === 'fulfilled' && a.value.kind === 'training' && a.value.r.enabled === false);
    const rows = answers.filter(a => a.status === 'fulfilled').flatMap(a => kinds[a.value.kind].rows(a.value.r).map(run => ({ kind: a.value.kind, run })))
      .filter(x => !pick.value || x.kind === pick.value)
      .sort((a, b) => (Date.parse(b.run.started ?? 0) || 0) - (Date.parse(a.run.started ?? 0) || 0));
    update(notes, [failed.map(e => e.message), !!off], () => [
      off ? h('div', { class: 'card note' }, `Training is turned off on ${server.label} (it was started with --no-train).`) : null,
      failed.length && failed.length === answers.length ? problem(failed[0]) : failed.length ? h('p', { class: 'muted small' }, 'Some kinds could not be read: ' + [...new Set(failed.map(e => e.message))].join('; ')) : null]);
    update(list, rows.map(x => [x.kind, x.run.name, x.run.state, x.run.step ?? x.run.rowsDone, x.run.message]), () => table(['Run', 'Kind', 'State', 'Model', 'Progress', 'Started'], rows.map(({ kind, run }) => [
      h('a', { class: 'wrap', href: runLink(kind, run.name) }, h('b', null, run.name)),
      kinds[kind].title + (kind === 'persona' && run.command ? ` (${run.command})` : kind === 'adapter' && run.kind ? ` (${run.kind === 'lora' ? 'LoRA' : 'Entail'})` : ''),
      h('div', null, runState(run.state), run.message && run.state === 'failed' ? h('div', { class: 'muted small wrap' }, run.message) : null),
      h('span', { class: 'wrap' }, run.over ?? run.container ?? '–'),
      progress(kind, run), ago(run.started)]), 'No runs yet. Start one from Train or Validate.'));
  }
  await poll(signal, 4000, refresh);
}

export function progress(kind, r) {
  if (kind === 'validation') return r.rowsOf ? `${num(r.rowsDone)} of ${num(r.rowsOf)} rows` : '–';
  const step = r.step, of = r.totalSteps ?? r.total_steps;
  return step != null && of ? `step ${num(step)} of ${num(of)}` : step ? `step ${num(step)}` : '–';
}
