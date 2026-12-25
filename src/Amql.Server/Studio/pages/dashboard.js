import { h, poll, update, table, bytes, num, duration, percent, build } from '../lib.js';
import { requestBars, meter } from '../charts.js';

const mean = a => { const v = (a ?? []).filter(x => x != null); return v.length ? v.reduce((x, y) => x + y, 0) / v.length : null; };

export default async function (root, { server, servers, signal }) {
  const body = h('div'), note = h('p', { class: 'muted small' });
  root.append(h('h1', null, 'Dashboard'), h('div', { class: 'card' }, body), note);

  await poll(signal, 5000, async () => {
    // The chosen server answers for its peers; the others this page may call answer for themselves.
    const others = servers.filter(s => s !== server);
    const answers = await Promise.all([server.get('/amql/nodes', { signal }).catch(e => ({ failed: e })),
      ...others.map(s => s.get('/amql/nodes?peers=false', { signal }).then(a => ({ ...a, from: s })).catch(e => ({ failed: e, from: s })))]);
    if (signal.aborted) return;
    const nodes = answers.flatMap(a => a.failed ? [{ reachable: false, url: a.from?.base ?? server.label, error: a.failed.message }]
      : a.nodes.map(n => a.from ? { ...n, self: false, url: a.from.base } : n));
    // A server that is both a peer and one of --studio-origins has one row.
    const rows = nodes.filter((n, i) => n.self || !nodes.slice(0, i).some(m => m.url && m.url === n.url));
    const max = Math.max(1, ...rows.flatMap(n => n.history?.requests ?? []));
    update(body, rows, () => table(['Server', 'In use', 'Last hour', '#Generating', '#tok/s', 'Requests a minute', 'GPU memory', 'Models'], rows.map(n => {
      const name = h('div', { class: 'wrap' }, h('b', null, n.host ?? n.url), n.self ? h('span', { class: 'muted' }, ' this server') : null,
        h('div', { class: 'muted small' }, n.reachable && n.url ? h('div', null, n.url) : null, n.reachable ? `up ${duration(n.uptime_seconds)}${n.build ? ' · ' + build(n.build) : ''}` : null));
      if (!n.reachable) return [name, h('span', { class: 'bad' }, n.error), '', '', '', '', '', ''];
      const gpus = n.gpus ?? [], total = gpus.reduce((a, g) => a + (g.memory_total_bytes ?? 0), 0), used = gpus.reduce((a, g) => a + (g.memory_used_bytes ?? 0), 0);
      const loaded = n.models.filter(m => m.state === 'loaded');
      return [name,
        h('div', null, meter(n.gpu_percent ?? n.cpu_percent), h('div', { class: 'muted small' }, n.gpu_percent == null ? 'CPU' : 'GPU')),
        percent(mean(n.gpu_percent == null ? n.history?.cpu_percent : n.history?.gpu_percent)),
        num(n.generating), num(n.tokens_per_second, 1),
        n.history ? requestBars(n.history.requests, max) : h('span', { class: 'muted' }, 'not reported by its build'),
        total ? h('div', null, meter(100 * used / total, true), h('div', { class: 'muted small' }, `${bytes(used)} of ${bytes(total)}${gpus.some(g => g.unified) ? ', shared' : ''}`)) : '–',
        h('div', { class: 'wrap' }, loaded.map(m => m.id).join(', ') || h('span', { class: 'muted' }, 'none loaded'),
          n.models.length > loaded.length ? h('div', { class: 'muted small' }, `${n.models.length - loaded.length} more not loaded`) : null)];
    }), 'No servers.'));
    const hidden = answers[0].peers_hidden;
    note.textContent = hidden ? `${hidden} peers are not shown: with no API key set, they are listed only to this server's own machine.`
      : rows.length === 1 ? 'The servers named with --peers, or on the Cluster page, are listed here too.' : '';
  });
}
