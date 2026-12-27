// Sends a container's folder to a server's store: the pieces AMQL Studio's desktop app sends (docs/server.md, "The model
// store"), so a send that was broken off, by either, carries on from what arrived. It outlives the page that began it.
import { sleep } from './lib.js';

const HashFile = 'file-hashes.json';   // a container's record of its files' hashes (Amql.Vindex3.ContainerHashes)
const Piece = 16 << 20, Retries = [1000, 3000, 10000, 30000];

export const uploads = [];
export const changed = new EventTarget();
const tell = () => changed.dispatchEvent(new Event('change'));
addEventListener('beforeunload', e => { if (uploads.some(u => u.running)) e.preventDefault(); });

export const nameProblem = n => /^[A-Za-z0-9_\-+][A-Za-z0-9._\-+]{0,127}$/.test(n) ? null : "Use one folder name of letters, digits, '.', '_', '-' and '+', not starting with '.'";

/** Whether a file goes with its container (Amql.Vindex3.ContainerState.Travels): not saved prompt state or file hashes, nor what
 *  dynamic adapters recorded of requests and replies, nor half-written files. */
export function travels(path) {
  const p = path.toLowerCase().split('/'), last = p[p.length - 1];
  if (p[0] === 'kv-cache' || (p.length === 1 && last.startsWith(HashFile))) return false;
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

export function send(server, name, chosen, replace, { update = false, dropAdapters = [] } = {}) {
  const files = chosen.filter(f => travels(f.path)).sort((a, b) => a.path < b.path ? -1 : 1);
  const stop = new AbortController();
  const u = { server, name, update, total: files.reduce((a, f) => a + f.file.size, 0), done: 0, sent: 0, skipped: 0, began: performance.now(), phase: 'Starting', running: true, error: null, result: null, stop: () => stop.abort() };
  uploads.unshift(u);
  tell();
  run(u, files, replace || update, stop.signal, update, dropAdapters, chosen).then(r => { u.result = r; u.phase = update ? 'Served' : 'In the store'; }, e => {
    u.error = e.name === 'AbortError' ? 'Stopped. Send the same folder again to carry on.'
      : e.code === 'update_failed' ? `${e.message.replace(/[.\s]*$/, '.')} The old version is still serving, and what was sent is kept: mend it and send the update again.` : e.message;
  }).finally(() => { u.running = false; tell(); });
  return u;
}

/** The hashes the container keeps of its files: path => {sha256, blocks} while the file has the size and time they were taken at. */
async function keptHashes(chosen) {
  let record;
  try { record = JSON.parse(await chosen.find(f => f.path === HashFile).file.text()); } catch { return () => null; }
  if (record?.format !== 'amql-file-hashes-v1' || record.block_bytes !== Piece) return () => null;
  return (path, file) => {
    const h = record.files?.[path];
    return h && h.bytes === file.size && Math.abs(Date.parse(h.modified) - file.lastModified) <= 1 ? h : null;
  };
}

async function run(u, files, replace, signal, update, dropAdapters, chosen) {
  const at = '/amql/containers/' + encodeURIComponent(u.name), { server } = u;
  const begun = await server.call('POST', at + '/upload', { files: files.map(f => ({ path: f.path, bytes: f.file.size })), replace, update: update || undefined }, { signal });
  const received = new Map(begun.files.map(f => [f.path, f.received ?? 0])), base = new Set(begun.files.filter(f => f.base).map(f => f.path));
  u.compared = base.size > 0;
  const kept = await keptHashes(chosen);
  const worker = hasher(), blocks = base.size ? hasher() : null;
  const sums = [];
  try {
    for (const { path, file } of files) {
      u.phase = path;
      tell();
      // An update's file the server already has: seed it from the served copy, then send only the blocks that differ.
      const seeded = base.has(path) ? await server.call('POST', `${at}/files/base?path=${encodeURIComponent(path)}`, undefined, { signal }) : null;
      const theirs = seeded?.seeded ? seeded.blocks : null, have = theirs ? 0 : Math.min(received.get(path) ?? 0, file.size);
      const piece = theirs ? seeded.block_bytes : Piece;
      const known = kept(path, file), compared = theirs && known && seeded.block_bytes === Piece ? known.blocks : null;
      for (let offset = 0; offset < file.size || (offset === 0 && file.size === 0); offset += piece) {
        const part = file.slice(offset, offset + piece), end = offset + part.size;
        if (known && (compared ? compared[offset / piece] === theirs[offset / piece] : !theirs && end <= have && file.size > 0)) {
          u.skipped += part.size;   // the server has it and its hash is known: not read at all
          u.done += part.size;
          tell();
          continue;
        }
        const bytes = await part.arrayBuffer().catch(() => { throw new Error(`${path} could not be read`); });
        let put = null, same = false;
        if (theirs) {
          same = !compared && await blocks.ask(bytes.slice(0), true) === theirs[offset / piece];
          if (!same) put = putPiece(server, `${at}/files?path=${encodeURIComponent(path)}&offset=${offset}&patch=1`, part, signal);
        } else if (!(end <= have && file.size > 0)) {
          // What arrived before is read again only for its hash.
          put = putPiece(server, `${at}/files?path=${encodeURIComponent(path)}&offset=${offset}`, part, signal);
        } else same = true;
        await Promise.all([known ? null : worker.ask(bytes), put]);
        signal.throwIfAborted();
        if (put) u.sent += part.size; else if (same) u.skipped += part.size;
        u.done += part.size;
        tell();
        if (file.size === 0) break;
      }
      sums.push({ path, sha256: known ? known.sha256 : await worker.end() });
    }
  } finally { worker.stop(); blocks?.stop(); }
  u.phase = update ? 'Checking on the server, then serving it' : 'Checking on the server';
  tell();
  return server.call('POST', at + '/commit', { files: sums, replace, update: update || undefined, drop_adapters: update && dropAdapters.length ? dropAdapters : undefined }, { signal });
}

/** The page's SHA-256 in a worker: ask(buffer) takes a piece (end it with true for that piece's own digest), end() the whole. */
function hasher() {
  const worker = new Worker(new URL('sha256.js', import.meta.url), { type: 'module' });
  let queue = Promise.resolve();
  const post = data => new Promise((ok, no) => { worker.onmessage = e => ok(e.data); worker.onerror = () => no(new Error('the files could not be hashed')); worker.postMessage(data, data instanceof ArrayBuffer ? [data] : []); });
  const turn = work => (queue = queue.then(work, work));
  return {
    ask: (buffer, alone) => turn(async () => { await post(buffer); return alone ? post('end') : null; }),
    end: () => turn(() => post('end')),
    stop: () => worker.terminate(),
  };
}

/** The adapters an update's index.json says were folded into it, by name. */
export async function foldedIn(chosen) {
  const index = chosen.find(f => f.path === 'index.json');
  try {
    const folded = JSON.parse(await index.file.text()).folded ?? [];
    return [...new Set(folded.flatMap(f => [...(f.loras ?? []), ...(f.entail ?? [])].map(a => a.name)).filter(Boolean))];
  } catch { return []; }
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
