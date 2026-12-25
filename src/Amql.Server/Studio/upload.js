// Sends a container's folder to a server's store: the pieces AMQL Studio's desktop app sends (docs/server.md, "The model
// store"), so a send that was broken off, by either, carries on from what arrived. It outlives the page that began it.
import { sleep } from './lib.js';

const Piece = 16 << 20, Retries = [1000, 3000, 10000, 30000];

export const uploads = [];
export const changed = new EventTarget();
const tell = () => changed.dispatchEvent(new Event('change'));
addEventListener('beforeunload', e => { if (uploads.some(u => u.running)) e.preventDefault(); });

export const nameProblem = n => /^[A-Za-z0-9_\-+][A-Za-z0-9._\-+]{0,127}$/.test(n) ? null : "Use one folder name of letters, digits, '.', '_', '-' and '+', not starting with '.'";

/** Whether a file goes with its container (Amql.Vindex3.ContainerState.Travels): not saved prompt state, nor what
 *  dynamic adapters recorded of requests and replies, nor half-written files. */
export function travels(path) {
  const p = path.toLowerCase().split('/'), last = p[p.length - 1];
  if (p[0] === 'kv-cache') return false;
  if (p[0] !== 'adapters' || p[1] !== 'models') return true;
  if (p.some(x => /\.(unpacked|partial)$/.test(x)) || /\.(tmp|zip)$/.test(last)) return false;
  return p.length < 5 || p[3] !== 'dynamic-adapters' || !(['candidates', 'rejected-runs', 'counts'].includes(p[4]) || last === 'prefix.json' || last.endsWith('.jsonl'));
}

/** [{path, file}] of a chosen folder: paths inside it. */
export const fromInput = list => ({ folder: list[0]?.webkitRelativePath.split('/')[0], files: Array.from(list, file => ({ path: file.webkitRelativePath.split('/').slice(1).join('/'), file })) });

/** The same of a dropped one. */
export async function fromDrop(items) {
  const root = Array.from(items, i => i.webkitGetAsEntry?.()).find(e => e?.isDirectory);
  if (!root) return null;
  const files = [];
  async function walk(dir, prefix) {
    const reader = dir.createReader();
    for (;;) {
      const some = await new Promise((ok, no) => reader.readEntries(ok, no));   // a hundred at a time
      if (!some.length) return;
      for (const e of some) {
        if (e.isDirectory) await walk(e, prefix + e.name + '/');
        else files.push({ path: prefix + e.name, file: await new Promise((ok, no) => e.file(ok, no)) });
      }
    }
  }
  await walk(root, '');
  return { folder: root.name, files };
}

export function send(server, name, chosen, replace) {
  const files = chosen.filter(f => travels(f.path)).sort((a, b) => a.path < b.path ? -1 : 1);
  const stop = new AbortController();
  const u = { server, name, total: files.reduce((a, f) => a + f.file.size, 0), done: 0, sent: 0, began: performance.now(), phase: 'Starting', running: true, error: null, stop: () => stop.abort() };
  uploads.unshift(u);
  tell();
  run(u, files, replace, stop.signal).then(() => { u.phase = 'In the store'; }, e => {
    u.error = e.name === 'AbortError' ? 'Stopped. Send the same folder again to carry on.' : e.message;
  }).finally(() => { u.running = false; tell(); });
  return u;
}

async function run(u, files, replace, signal) {
  const at = '/amql/containers/' + encodeURIComponent(u.name), { server } = u;
  const begun = await server.call('POST', at + '/upload', { files: files.map(f => ({ path: f.path, bytes: f.file.size })), replace }, { signal });
  const received = new Map(begun.files.map(f => [f.path, f.received ?? 0]));
  const worker = new Worker(new URL('sha256.js', import.meta.url), { type: 'module' });
  const ask = (data, transfer) => new Promise((ok, no) => { worker.onmessage = e => ok(e.data); worker.onerror = () => no(new Error('the files could not be hashed')); worker.postMessage(data, transfer ?? []); });
  const sums = [];
  try {
    for (const { path, file } of files) {
      const have = Math.min(received.get(path) ?? 0, file.size);
      u.phase = path;
      for (let offset = 0; offset < file.size || (offset === 0 && file.size === 0); offset += Piece) {
        const piece = file.slice(offset, offset + Piece), end = offset + piece.size;
        const hashed = piece.arrayBuffer().catch(() => { throw new Error(`${path} could not be read`); }).then(b => ask(b, [b]));
        // What arrived before is read again only for its hash.
        const put = end <= have && file.size > 0 ? null : putPiece(server, `${at}/files?path=${encodeURIComponent(path)}&offset=${offset}`, piece, signal).then(() => { u.sent += piece.size; });
        await Promise.all([hashed, put]);
        signal.throwIfAborted();
        u.done += piece.size;
        tell();
        if (file.size === 0) break;
      }
      sums.push({ path, sha256: await ask('end') });
    }
  } finally { worker.terminate(); }
  u.phase = 'Checking on the server';
  tell();
  await server.call('POST', at + '/commit', { files: sums, replace }, { signal });
}

async function putPiece(server, path, piece, signal) {
  for (let tries = 0; ; tries++) {
    try { return await server.call('PUT', path, piece, { signal, raw: true }); }
    catch (e) {
      // The network or a server restarting: the same piece again (it replaces itself). Anything the server refuses is final.
      if (e.name === 'AbortError' || (e.status && e.status < 500) || e.status === 507 || tries >= Retries.length) throw e;
      await sleep(Retries[tries], signal);
      signal.throwIfAborted();
    }
  }
}
