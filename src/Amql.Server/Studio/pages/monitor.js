import { h, poll, sleep, update, table, tile, bytes, num, duration, percent, state, events, problem } from '../lib.js';
import { lineChart, meter } from '../charts.js';

const Kept = 300;   // seconds of the live charts
const promptSpeed = r => r.prefill_tps == null ? '–' : num(r.prefill_tps) + ' tok/s';

export default async function (root, { server, signal }) {
  const tiles = h('div', { class: 'tiles' }), error = h('div'), models = h('div'), active = h('div'), recent = h('div');
  const seconds = (i, n) => i === n - 1 ? 'now' : duration(n - 1 - i) + ' ago', minutes = (i, n) => i === n - 1 ? 'this minute' : `${n - 1 - i} min ago`;
  const speed = lineChart({ format: v => num(v, 1) + ' tok/s', at: seconds }), load = lineChart({ max: 100, format: percent, at: seconds });
  const reading = lineChart({ format: v => num(v) + ' tok/s', at: seconds });
  const hourTokens = lineChart({ format: v => num(v) + ' tokens', at: minutes }), hourLoad = lineChart({ max: 100, format: percent, at: minutes });
  const loadTitle = h('h2', null, 'GPU use'), hourTitle = h('h2', null, 'GPU use, last hour');
  root.append(h('h1', null, 'Monitor'), error, tiles,
    h('div', { class: 'pair three' }, h('div', { class: 'card' }, h('h2', null, 'Output speed'), speed), h('div', { class: 'card' }, h('h2', null, 'Prompt speed'), reading), h('div', { class: 'card' }, loadTitle, load)),
    h('div', { class: 'pair' }, h('div', { class: 'card' }, h('h2', null, 'Tokens written a minute, last hour'), hourTokens), h('div', { class: 'card' }, hourTitle, hourLoad)),
    h('div', { class: 'card' }, h('h2', null, 'Models'), models), h('div', { class: 'card' }, h('h2', null, 'In progress'), active), h('div', { class: 'card' }, h('h2', null, 'Recent requests'), recent));

  const speeds = [], reads = [], loads = [];
  let before = null;   // the prompt tokens read at the last status, and when
  let system = null;
  const push = (a, v) => { a.push(v); if (a.length > Kept) a.shift(); };
  const gpuUse = s => { const g = (s?.gpus ?? []).map(x => x.utilization_percent).filter(x => x != null); return g.length ? g.reduce((a, b) => a + b, 0) / g.length : null; };

  function show(d) {
    error.replaceChildren();
    const now = d.active.reduce((a, r) => a + (r.decode_tps ?? 0), 0), gpu = gpuUse(system), onGpu = (system?.gpus ?? []).length > 0, t = d.totals;
    const total = t.prompt_tokens_read, clock = performance.now();
    const read = total == null || before == null ? null : Math.max(0, total - before.total) / Math.max(.2, (clock - before.clock) / 1000);
    before = total == null ? null : { total, clock };
    push(speeds, now); push(reads, read); push(loads, onGpu ? gpu : system?.cpu_percent ?? null);
    speed.show(speeds); reading.show(reads); load.show(loads);
    loadTitle.textContent = onGpu ? 'GPU use' : 'CPU use'; hourTitle.textContent = loadTitle.textContent + ', last hour';
    if (d.history) { hourTokens.show(d.history.completion_tokens); hourLoad.show(onGpu ? d.history.gpu_percent : d.history.cpu_percent); }
    const generating = d.models.filter(m => m.active).map(m => `${m.id}: ${m.active}`).join(', ');
    tiles.replaceChildren(
      tile('Generating', num(d.active.length), generating || 'idle'),
      tile('Output speed', num(now, 1) + ' tok/s', `${num(t.completion_tokens_last_minute / 60, 1)} over the last minute`),
      tile('Prompt speed', read == null ? '–' : num(read) + ' tok/s', total == null ? 'not reported by its build' : t.prefill_tps_last_minute == null ? 'nothing read in the last minute' : `${num(t.prefill_tps_last_minute)} tok/s while reading`),
      tile('Requests', num(t.requests), `${num(t.requests_last_minute)} in the last minute${t.failures ? `, ${t.failures} failed` : ''}`),
      tile('Server memory', bytes(d.process.working_set_bytes), `up ${duration(d.uptime_seconds)}`),
      ...(system?.gpus ?? []).map(g => tile(`GPU ${g.index}`, meter(g.utilization_percent), [g.name, `${bytes(g.memory_used_bytes)} of ${bytes(g.memory_total_bytes)}${g.unified ? ' (shared)' : ''}`,
        g.temperature_c != null ? g.temperature_c + ' °C' : null, g.power_watts != null ? Math.round(g.power_watts) + ' W' : null].filter(Boolean).join(' · '))),
      system ? tile('Host', meter(system.cpu_percent), `${system.host} · ${bytes(system.memory?.available_bytes)} of ${bytes(system.memory?.total_bytes)} free`) : '');
    update(models, d.models, () => table(['Model', 'State', '#Requests', '#Tokens in', '#Tokens out', '#Decode', '#Prefill', '#Prompt reuse', '#Context'], d.models.map(m => [
      h('div', { class: 'wrap' }, m.id, m.error ? h('div', { class: 'bad small' }, m.error) : null, m.notes?.length ? h('details', { class: 'small muted' }, h('summary', null, 'Load notes'), m.notes.map(n => h('div', null, n))) : null),
      state(m.state), num(m.requests) + (m.errors ? ` (${m.errors} failed)` : ''), num(m.prompt_tokens), num(m.completion_tokens), m.mean_decode_tps == null ? '–' : num(m.mean_decode_tps, 1) + ' tok/s',
      m.mean_prefill_tps == null ? '–' : num(m.mean_prefill_tps) + ' tok/s', m.cache_prompt_tokens ? percent(100 * m.cached_tokens / m.cache_prompt_tokens) : '–', num(m.context_length)]), 'No models.'));
    update(active, d.active, () => table(['Request', 'Model', '#Elapsed', '#Prompt', '#Prompt speed', '#Reply', '#First token', '#Speed'], d.active.map(r => [
      h('span', { class: 'mono wrap' }, r.path), r.model ?? '–', num(r.seconds, 1) + ' s',
      r.ttft_seconds == null && r.prompt_length ? `${num((r.prompt_read ?? 0) + (r.cached_tokens ?? 0))} of ${num(r.prompt_length)}` : num(r.prompt_length ?? r.prompt_tokens), promptSpeed(r),
      num(r.completion_tokens), r.ttft_seconds == null ? '–' : num(r.ttft_seconds, 2) + ' s', r.decode_tps == null ? '–' : num(r.decode_tps, 1) + ' tok/s']), 'Nothing is running.'));
    update(recent, d.recent.map(r => r.id), () => table(['Request', 'Model', 'Result', '#Prompt', '#Prompt speed', '#Reply', '#First token', '#Speed', '#Time'], d.recent.map(r => [
      h('span', { class: 'mono wrap' }, r.path), r.model ?? '–', h('span', { class: r.status >= 400 ? 'bad' : null }, r.status + (r.finish_reason ? ' ' + r.finish_reason : '')),
      num(r.prompt_tokens) + (r.cached_tokens ? ` (${num(r.cached_tokens)} reused)` : ''), promptSpeed(r), num(r.completion_tokens), r.ttft_seconds == null ? '–' : num(r.ttft_seconds, 2) + ' s',
      r.decode_tps == null ? '–' : num(r.decode_tps, 1) + ' tok/s', num(r.seconds, 1) + ' s']), 'No requests yet.'));
  }

  poll(signal, 2000, async () => { try { system = await server.get('/amql/system', { signal }); } catch { /* the status says what is wrong */ } });

  // One stream; a server without it is polled. Dropped (a restart, an update), it is asked again.
  let streams = true;
  while (!signal.aborted) {
    try {
      if (streams && !document.hidden) {
        const stream = new AbortController(), stop = () => { if (signal.aborted || document.hidden) stream.abort(); };
        signal.addEventListener('abort', stop); document.addEventListener('visibilitychange', stop);
        try { for await (const data of events(await server.fetch('GET', '/amql/status/stream', undefined, { signal: stream.signal }))) show(JSON.parse(data)); }
        finally { signal.removeEventListener('abort', stop); document.removeEventListener('visibilitychange', stop); }
      } else if (!document.hidden) show(await server.get('/amql/status', { signal }));
    } catch (e) {
      if (signal.aborted) return;
      if (e.status === 404) streams = false;
      else if (e.name !== 'AbortError') error.replaceChildren(problem(e));
    }
    await sleep(1000, signal);
  }
}
