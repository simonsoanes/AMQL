// The server itself (docs/cluster-update.md): its build, a check for newer commits, an update of it and its peers followed
// through its restart, and the machine it runs on (GET /amql/system).
import { h, poll, update, table, bytes, num, percent, duration, ago, state, message, confirm, problem, tile, sleep } from '../lib.js';
import { meter } from '../charts.js';

const when = iso => iso ? new Date(iso).toLocaleString() : '–';
const commitsTable = commits => table(['Commit', 'When', 'What'], commits.map(c => [h('span', { class: 'mono' }, c.commit.slice(0, 7)), c.date ? when(c.date) : '–', h('span', { class: 'wrap' }, c.subject)]), '');

export function checkSummary(c) {
  const branch = `origin/${c.ref ?? 'main'}`, short = x => x ? String(x).slice(0, 7) : '?';
  if (c.behind != null) {
    let t = c.behind === 0 ? `Up to date with ${branch}.` : `${c.behind} newer commit${c.behind === 1 ? '' : 's'} on ${branch} (${short(c.latest)}).`;
    if (c.ahead > 0) t += ` This build has ${c.ahead} commit${c.ahead === 1 ? '' : 's'} ${branch} does not.`;
    return t + (c.error ? ` ${c.error}` : '');
  }
  if (c.available) return `${branch} is at ${short(c.latest)}, not this build's ${short(c.current)}.` + (c.error ? ` (${c.error})` : '');
  return c.error ?? `Checked ${branch}.`;
}

export default async function (root, { server, signal }) {
  const can = server.canManage, build = h('div'), found = h('div'), said = message(), follow = h('div'), machine = h('div');
  const check = h('button', { disabled: !can }, 'Check for updates'), go = h('button', { class: 'primary', hidden: true, disabled: !can }, 'Update now…');
  root.append(h('h1', null, 'Server'), h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, 'This build'), h('span', { class: 'grow' }), check, go), build, h('div', { class: 'row' }, said), found, follow),
    h('div', { class: 'card' }, h('h2', null, 'The machine'), machine));

  let version = null, following = false;
  async function readVersion() {
    try {
      version = await server.get('/amql/version', { signal });
      const u = version.update ?? {};
      update(build, version, () => [h('div', { class: 'tiles' }, tile('Version', version.version, version.commit_short ? `commit ${version.commit_short}` : null), tile('Built', version.built ? ago(version.built) : '–', when(version.built)),
        tile('Started', ago(version.started), when(version.started)), tile('Runs on', version.os ?? '–', `${version.runtime ?? ''} ${version.architecture ?? ''}`)),
        h('p', { class: 'small muted wrap' }, u.repo ? `Updates from ${u.repo}, branch ${u.ref ?? 'main'}.` : 'It knows no checkout to update from.', u.phase && u.phase !== 'idle' ? ` Update: ${u.phase}.` : ''),
        u.can_update ? null : h('p', { class: 'small note' }, `It cannot update itself: ${u.reason ?? 'no reason given'}.`)]);
      check.disabled = !can || u.can_check === false;
      if (u.last_check && !found.childNodes.length) showCheck(u.last_check);
      if (u.phase && !['idle', 'done', 'failed'].includes(u.phase) && !following) watch(version.started);
    } catch (e) { if (!signal.aborted) update(build, { failed: e.message }, () => problem(e)); }
  }

  function showCheck(c) {
    found.replaceChildren(h('p', { class: c.error && c.behind == null ? 'bad' : '' }, checkSummary(c), c.checked ? h('span', { class: 'muted small' }, ` Checked ${ago(c.checked)}.`) : ''), c.commits?.length ? commitsTable(c.commits) : '');
    go.hidden = !(version?.update?.can_update && (c.behind > 0 || (c.behind == null && c.available)));
  }

  check.addEventListener('click', async () => {
    check.disabled = true;
    const c = await said.run('Fetching the branch and comparing…', () => server.call('POST', '/amql/update/check', {}), '');
    check.disabled = !can;
    if (c) showCheck(c);
  });

  go.addEventListener('click', async () => {
    let peers = [];
    try { peers = (await server.get('/amql/peers?probe=false')).peers.map(p => p.url); }
    catch (e) { if (!await confirm(`The peers of ${server.label} could not be read (${e.message}). Update anyway? Any peers it has restart first.`, 'Go on', false)) return; }
    const order = [...peers, `${server.label} (this server, last)`];
    if (!await confirm(`Build the newer commits and restart, one at a time, in this order:\n\n${order.map((x, i) => `${i + 1}. ${x}`).join('\n')}\n\nEach waits for its requests in flight to finish first.${server.base === '' ? ' This page loses its server for a moment at the end.' : ''}`, 'Update now')) return;
    const before = version?.started;
    const r = await said.run('Starting the update…', () => server.call('POST', '/amql/update', { mode: 'full' }), 'The update has started.');
    if (r) watch(before);
  });

  // Follows GET /amql/update until a server started after the request answers. The connection drops as it restarts.
  async function watch(before) {
    if (following) return;
    following = true; go.disabled = true; check.disabled = true;
    const phase = h('p'), nodes = h('div'), log = h('pre', { class: 'log' }), end = h('div', { class: 'row' });
    follow.replaceChildren(h('h3', null, 'Updating'), phase, nodes, log, end);
    let shown = 0, lost = null, finished = false;
    const Patience = 15 * 60 * 1000;
    const done = text => {
      finished = true; phase.replaceChildren(state('ready', text));
      end.replaceChildren(server.base === '' ? h('button', { class: 'primary', onclick: () => location.reload() }, 'Reload the page') : h('span', { class: 'muted small' }, 'Its page has new files too.'),
        server.base === '' ? h('span', { class: 'muted small' }, 'Its files are new too.') : '');
    };
    try {
      while (!signal.aborted && !finished) {
        let run = null;
        try { run = await server.get('/amql/update', { signal }); lost = null; }
        catch (e) {
          if (e.name === 'AbortError') return;
          if (e.status && e.status !== 502 && e.status !== 503) throw e;
          lost ??= Date.now();
          if (Date.now() - lost > Patience) {
            phase.replaceChildren(state('failed', `${server.label} has not come back in ${duration(Patience / 1000)}.`));
            end.replaceChildren(h('span', { class: 'small' }, 'Look at its log on the machine. '), h('button', { onclick: () => { lost = Date.now(); phase.textContent = 'Waiting again…'; end.replaceChildren(); } }, 'Keep waiting'));
          } else phase.replaceChildren(state('loading', `Waiting for ${server.label} to come back… (${duration((Date.now() - lost) / 1000)})`));
          await sleep(2000, signal);
          continue;
        }
        const lines = run.log ?? [];
        if (lines.length < shown) shown = 0;   // a new process: its own log
        if (lines.length > shown) { log.textContent += lines.slice(shown).join('\n') + '\n'; shown = lines.length; log.scrollTop = log.scrollHeight; }
        nodes.replaceChildren(run.nodes?.length ? table(['Server', 'State'], run.nodes.map(n => [h('span', { class: 'wrap' }, n.address), h('div', null, state(n.state === 'done' ? 'ready' : n.state === 'failed' ? 'failed' : n.state === 'pending' ? 'idle' : 'loading', n.state), n.error ? h('div', { class: 'bad small' }, n.error) : null)]), '') : '');
        if (run.phase === 'failed') {
          phase.replaceChildren(state('failed', `The update failed: ${run.error ?? 'no reason given'}`), h('div', { class: 'small muted' }, 'This server goes on with its old build.'));
          break;
        }
        if (['done', 'idle'].includes(run.phase)) {
          // "done" from the old process, about to stop, or "idle" from its successor: done only once a new one answers.
          const v = await server.get('/amql/version', { signal }).catch(() => null);
          if (v && (!before || v.started !== before)) { version = null; build._shown = null; await readVersion(); done(`Updated: now ${v.version}${v.commit_short ? ' · commit ' + v.commit_short : ''}, started ${ago(v.started)}.`); break; }
          phase.replaceChildren(state('loading', run.phase === 'done' ? 'Built and handed over: waiting for the new server to start…' : 'Waiting for the new server…'));
        } else {
          phase.replaceChildren(state('loading', `Updating: ${run.phase}`), run.in_flight ? h('span', { class: 'muted small' }, ` · ${num(run.in_flight)} requests still in flight`) : '', run.target_build ? h('span', { class: 'muted small' }, ` · to ${run.target_build}`) : '');
        }
        await sleep(2000, signal);
      }
    } catch (e) { if (!signal.aborted) phase.replaceChildren(h('span', { class: 'bad' }, e.message)); }
    finally { following = false; go.disabled = !can; check.disabled = !can; }
  }

  async function readMachine() {
    try {
      const s = await server.get('/amql/system', { signal }), m = s.memory ?? {};
      const used = m.total_bytes ? 100 * (1 - m.available_bytes / m.total_bytes) : null;
      update(machine, s, () => [h('div', { class: 'tiles' }, tile('Host', s.host ?? '–', `${s.os ?? ''} · ${s.architecture ?? ''}`), tile('Processors', num(s.processors), h('span', null, meter(s.cpu_percent), ' in use')),
        tile('Memory', bytes(m.total_bytes), h('span', null, meter(used), ` ${bytes(m.available_bytes)} free`)), tile('Server process', bytes(s.process?.working_set_bytes), `pid ${s.process?.pid ?? '–'} · up ${duration(s.uptime_seconds)}`),
        s.store ? tile('Model store', bytes(s.store.free_bytes) + ' free', h('span', { class: 'wrap' }, s.store.path)) : null,
        s.gpu_governor ? tile('GPU governor', s.gpu_governor.condition ?? '–', `training share ${percent(100 * (s.gpu_governor.training_share ?? 0))}`) : null),
        s.gpus?.length ? table(['GPU', 'Memory', 'In use', '#Power', '#Temperature'], s.gpus.map(g => [h('span', { class: 'wrap' }, `${g.index}: ${g.name}${g.unified ? ' (unified memory)' : ''}`),
          h('span', null, meter(g.memory_total_bytes ? 100 * g.memory_used_bytes / g.memory_total_bytes : null), ` ${bytes(g.memory_used_bytes)} of ${bytes(g.memory_total_bytes)}`), meter(g.utilization_percent),
          g.power_watts == null ? '–' : `${num(g.power_watts)} W`, g.temperature_c == null ? '–' : `${num(g.temperature_c)} °C`]), '') : h('p', { class: 'muted' }, 'No GPU.')]);
    } catch (e) { if (!signal.aborted) update(machine, { failed: e.message }, () => problem(e)); }
  }

  await readVersion();
  await poll(signal, 3000, async () => { await readMachine(); if (!following) await readVersion(); });
}
