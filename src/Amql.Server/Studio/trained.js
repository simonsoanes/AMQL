// The weights a loaded model was trained to in this server and serves without having saved them
// (docs/remote-training.md, "Training the loaded model", "Rollback"): see them, go back to the generation before,
// take them out, or save them into the container (its Fold tab, with "Its trained weights too").
import { h, poll, update, table, num, message, confirm, problem, qs } from './lib.js';
import { runLink } from './training.js';

export async function trainedView(root, server, id, { signal, model }) {
  const can = server.canManage, at = '/amql/models/' + encodeURIComponent(id) + '/trained', said = message(), body = h('div');
  const reload = h('input', { type: 'checkbox', id: 'tw-reload' });
  const stored = await server.get('/amql/containers', { signal }).then(s => s.data.find(c => c.models?.includes(id))?.name, () => null);
  root.append(h('div', { class: 'card' }, h('p', { class: 'muted small' }, `A run over ${id} (Train, a model loaded here) puts what it learned into the served weights. They stay until the server restarts, the container is updated, or they are taken out here. To keep them, fold them into the container.`), body,
    h('div', { class: 'row gap-top' }, h('label', { class: 'small', for: 'tw-reload' }, reload, ' Load the model again if it must be (an outage, and more memory)'), said)));

  const act = async (doing, work, done) => { const r = await said.run(doing, work, done); if (r) { body._shown = null; await refresh(); } return r; };
  async function refresh() {
    try {
      const t = await server.get(at, { signal });
      update(body, t, () => [
        t.trained ? h('div', null, h('p', null, `${id} serves weights trained by `, h('a', { href: runLink('training', t.trained.run) }, t.trained.run), `: ${num(t.trained.tensors.length)} tensors.`),
          h('details', null, h('summary', null, 'Which tensors'), table(['Tensor'], t.trained.tensors.map(x => [h('span', { class: 'wrap' }, x)]), ''))) : h('p', null, `${id} serves its container's weights${model?.adapters?.length ? ' and its adapters' : ''}: nothing trained here.`),
        t.training ? h('p', { class: 'note' }, 'A run is training it now.') : '',
        h('p', { class: 'muted small' }, `Generation ${t.generation ?? '–'}${t.previous_generation != null ? `; the one before (${t.previous_generation}) is kept and can be gone back to` : '; none before it is kept'}.`),
        h('div', { class: 'row' },
          h('button', { disabled: !can || t.previous_generation == null, title: t.previous_generation == null ? 'No earlier generation is kept.' : null, onclick: async () => {
            if (await confirm(`Exchange ${id}'s weights on ${server.label} with the generation before (${t.previous_generation})?`, 'Go back', false)) act('Going back…', () => server.call('POST', at + '/rollback' + qs({ reload: reload.checked ? 'true' : null })), r => `Generation ${r.generation} now${r.mode ? ` (${r.mode})` : ''}.`);
          } }, 'Go back a generation'),
          h('button', { class: 'danger', disabled: !can || !t.trained, onclick: async () => {
            if (await confirm(`Take the weights run ${t.trained.run} trained out of ${id} on ${server.label}? It serves its container's weights again; the run keeps its patch.`, 'Take them out')) act('Taking them out…', () => server.call('DELETE', at + qs({ reload: reload.checked ? 'true' : null })), r => `Taken out${r.mode ? ` (${r.mode})` : ''}.`);
          } }, 'Take them out…'),
          stored && t.trained ? h('a', { class: 'button', href: '#container?tab=fold-adapters&name=' + encodeURIComponent(stored) }, `Save into ${stored}…`) : '')]);
    } catch (e) { if (!signal.aborted) update(body, { failed: e.message }, () => problem(e)); }
  }
  await poll(signal, 5000, refresh);
}
