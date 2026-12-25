// SHA-256 of a file read in pieces, in a worker. The browser's own (crypto.subtle) wants the whole file in memory and
// is not there at all on a page served over plain http from another machine, which is how this one usually is.
const K = new Uint32Array(64), Start = new Uint32Array(8);
{
  const root = (n, e) => { const r = Math.pow(n, e); return ((r - Math.floor(r)) * 0x100000000) >>> 0; };
  for (let n = 2, i = 0; i < 64; n++) {
    let prime = true;
    for (let d = 2; d * d <= n; d++) if (n % d === 0) { prime = false; break; }
    if (prime) { if (i < 8) Start[i] = root(n, 1 / 2); K[i++] = root(n, 1 / 3); }
  }
}

export class Sha256 {
  constructor() { this.h = Start.slice(); this.w = new Int32Array(64); this.rest = new Uint8Array(64); this.held = 0; this.length = 0; }

  update(data) {
    this.length += data.length;
    let at = 0;
    if (this.held) {
      at = Math.min(64 - this.held, data.length);
      this.rest.set(data.subarray(0, at), this.held);
      this.held += at;
      if (this.held < 64) return this;
      this.blocks(this.rest, 0, 64);
      this.held = 0;
    }
    const whole = at + ((data.length - at) & ~63);
    this.blocks(data, at, whole);
    this.rest.set(data.subarray(whole));
    this.held = data.length - whole;
    return this;
  }

  blocks(d, from, to) {
    const { w, h } = this;
    let [a0, b0, c0, d0, e0, f0, g0, h0] = h;
    for (let p = from; p < to; p += 64) {
      for (let i = 0, j = p; i < 16; i++, j += 4) w[i] = d[j] << 24 | d[j + 1] << 16 | d[j + 2] << 8 | d[j + 3];
      for (let i = 16; i < 64; i++) {
        const x = w[i - 15], y = w[i - 2];
        w[i] = w[i - 16] + w[i - 7] + ((x >>> 7 | x << 25) ^ (x >>> 18 | x << 14) ^ x >>> 3) + ((y >>> 17 | y << 15) ^ (y >>> 19 | y << 13) ^ y >>> 10) | 0;
      }
      let a = a0 | 0, b = b0 | 0, c = c0 | 0, dd = d0 | 0, e = e0 | 0, f = f0 | 0, g = g0 | 0, hh = h0 | 0;
      for (let i = 0; i < 64; i++) {
        const t = hh + ((e >>> 6 | e << 26) ^ (e >>> 11 | e << 21) ^ (e >>> 25 | e << 7)) + (e & f ^ ~e & g) + K[i] + w[i] | 0;
        const u = ((a >>> 2 | a << 30) ^ (a >>> 13 | a << 19) ^ (a >>> 22 | a << 10)) + (a & b ^ a & c ^ b & c) | 0;
        hh = g; g = f; f = e; e = dd + t | 0; dd = c; c = b; b = a; a = t + u | 0;
      }
      a0 = a0 + a | 0; b0 = b0 + b | 0; c0 = c0 + c | 0; d0 = d0 + dd | 0; e0 = e0 + e | 0; f0 = f0 + f | 0; g0 = g0 + g | 0; h0 = h0 + hh | 0;
    }
    h.set([a0, b0, c0, d0, e0, f0, g0, h0]);
  }

  hex() {
    const bits = this.length * 8, tail = new Uint8Array((this.held < 56 ? 64 : 128) - this.held), view = new DataView(tail.buffer);
    tail[0] = 0x80;
    view.setUint32(tail.length - 8, Math.floor(bits / 0x100000000)); view.setUint32(tail.length - 4, bits >>> 0);
    this.update(tail);
    return Array.from(this.h, x => x.toString(16).padStart(8, '0')).join('');
  }
}

// As a worker: buffers in, each answered when it has been read, then 'end' for the digest.
if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
  let hash = new Sha256();
  self.onmessage = ({ data }) => {
    if (data === 'end') { self.postMessage(hash.hex()); hash = new Sha256(); }
    else { hash.update(new Uint8Array(data)); self.postMessage(null); }
  };
}
