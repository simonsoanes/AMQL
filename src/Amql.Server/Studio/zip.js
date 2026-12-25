// A folder as a zip archive, stored (not compressed), for the routes that take an adapter's folder as a zip. Each file
// is read once for its CRC-32 and then put in the archive as the File itself, so the archive is never held in memory.

const table = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });

async function crc32(file) {
  let c = 0xffffffff;
  for (let at = 0; at < file.size; at += 8 << 20) {
    const bytes = new Uint8Array(await file.slice(at, at + (8 << 20)).arrayBuffer());
    for (let i = 0; i < bytes.length; i++) c = table[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

/** files: [{path, file}] with '/'-separated paths inside the folder. A Blob of type application/zip. */
export async function zipFolder(files) {
  const parts = [], central = [], text = new TextEncoder();
  let offset = 0;
  for (const { path, file } of files) {
    if (file.size >= 0xffffffff || offset >= 0xffffffff) throw new Error('The folder is too large to send from the browser (4 GiB): use a folder on the server or the API.');
    const name = text.encode(path), crc = await crc32(file);
    const local = new DataView(new ArrayBuffer(30));
    local.setUint32(0, 0x04034b50, true); local.setUint16(4, 20, true); local.setUint16(6, 0x0800, true);   // UTF-8 names
    local.setUint32(14, crc, true); local.setUint32(18, file.size, true); local.setUint32(22, file.size, true); local.setUint16(26, name.length, true);
    const entry = new DataView(new ArrayBuffer(46));
    entry.setUint32(0, 0x02014b50, true); entry.setUint16(4, 20, true); entry.setUint16(6, 20, true); entry.setUint16(8, 0x0800, true);
    entry.setUint32(16, crc, true); entry.setUint32(20, file.size, true); entry.setUint32(24, file.size, true); entry.setUint16(28, name.length, true); entry.setUint32(42, offset, true);
    parts.push(local, name, file);
    central.push(entry, name);
    offset += 30 + name.length + file.size;
  }
  const size = central.reduce((a, p) => a + p.byteLength, 0), end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true); end.setUint32(12, size, true); end.setUint32(16, offset, true);
  return new Blob([...parts, ...central, end], { type: 'application/zip' });
}
