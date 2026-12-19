"""Builds tests/Amql.Tests/fixtures/audio: WAV files of every sample format AudioFile reads
(written here byte by byte, so headers are exactly as wanted: extensible, RF64, streaming sizes,
odd chunks), FLAC files written by libsndfile (libFLAC: real LPC and stereo coding), and FLAC
files made by the small encoder below, for what libFLAC never writes: variable block sizes,
escape partitions, Rice2, wasted bits, LPC of order 32, every header code. Each hand-made file
is read back through libsndfile (libFLAC's decoder) to show it is valid.

golden.json gives, for each file, its rate, channels and the SHA-256 of what the decoder must
give: the interleaved samples as little-endian float32, integers scaled by 2^-(bits-1).

Regenerate with (needs numpy and soundfile, golden-only tools):
    python make_audio_fixtures.py
"""
import hashlib, json, os, struct
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "audio")
os.makedirs(OUT, exist_ok=True)
golden = []


def signal(frames, channels, rate, bits, seed):
    """Tones, a sweep and noise, as integers of `bits` bits, frames x channels."""
    r = np.random.default_rng(seed)
    t = np.arange(frames) / rate
    out = []
    for c in range(channels):
        x = 0.45 * np.sin(2 * np.pi * (440 + 110 * c) * t) + 0.2 * np.sin(2 * np.pi * (rate / 7) * t + c)
        x += 0.15 * np.sin(2 * np.pi * (50 + rate / 8 * t / max(t[-1], 1e-9)) * t)
        x += 0.08 * r.standard_normal(frames)
        out.append(x)
    x = np.clip(np.stack(out, axis=1), -0.999, 0.999)
    full = 2 ** (bits - 1)
    return np.clip(np.round(x * full), -full, full - 1).astype(np.int64)


def record(name, rate, channels, expected):
    """expected: float32 frames x channels, as the decoder must give them."""
    e = np.ascontiguousarray(expected, dtype="<f4").reshape(-1)
    golden.append({"file": name, "rate": rate, "channels": channels, "frames": len(e) // channels,
                   "sha256": hashlib.sha256(e.tobytes()).hexdigest(), "head": [float(v) for v in e[:8]]})


def scaled(ints, bits):
    return (ints.astype(np.float64) * 2.0 ** -(bits - 1)).astype(np.float32)


# ── WAV ───────────────────────────────────────────────────────────────

def wav_bytes(fmt_tag, channels, rate, bits, data, container=None, extensible=False, valid=None,
              riff_size=None, data_size=None, extra_chunks=b"", rf64=False):
    container = container or bits
    align = channels * container // 8
    fmt = struct.pack("<HHIIHH", 0xFFFE if extensible else fmt_tag, channels, rate, rate * align, align, container)
    if extensible:
        guid = struct.pack("<H", fmt_tag) + bytes.fromhex("000000001000800000AA00389B71")
        fmt += struct.pack("<HHI", 22, valid or bits, (1 << channels) - 1) + guid
    elif fmt_tag == 3:
        fmt += struct.pack("<H", 0)
    body = b"fmt " + struct.pack("<I", len(fmt)) + fmt + extra_chunks
    size = len(data) if data_size is None else data_size
    if rf64:
        ds64 = struct.pack("<QQQI", 4 + 8 + 28 + len(body) + 8 + len(data), len(data), len(data) // align, 0)
        return b"RF64" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE" + b"ds64" + struct.pack("<I", len(ds64)) + ds64 \
            + body + b"data" + struct.pack("<I", 0xFFFFFFFF) + data
    total = 4 + len(body) + 8 + len(data) + (len(data) & 1)
    return b"RIFF" + struct.pack("<I", total if riff_size is None else riff_size) + b"WAVE" + body \
        + b"data" + struct.pack("<I", size) + data + (b"\0" if len(data) & 1 else b"")


def pack_int(ints, nbytes):
    v = ints.reshape(-1).astype(np.int64)
    if nbytes == 1:
        return (v + 128).astype(np.uint8).tobytes()
    u = (v & ((1 << (8 * nbytes)) - 1)).astype("<u8")
    return u.view(np.uint8).reshape(-1, 8)[:, :nbytes].tobytes()


def wav(name, channels, rate, bits, frames, seed, **kw):
    ints = signal(frames, channels, rate, bits, seed)
    container = kw.pop("container", bits)
    stored = ints << (container - bits)
    data = pack_int(stored, container // 8)
    open(os.path.join(OUT, name), "wb").write(wav_bytes(1, channels, rate, bits, data, container=container, **kw))
    record(name, rate, channels, scaled(stored, container))
    return name


def wav_float(name, channels, rate, nbytes, frames, seed, **kw):
    x = signal(frames, channels, rate, 24, seed).astype(np.float64) / 2 ** 23 * 1.3   # past full scale is kept
    data = x.astype("<f4" if nbytes == 4 else "<f8").tobytes()
    open(os.path.join(OUT, name), "wb").write(wav_bytes(3, channels, rate, 8 * nbytes, data, **kw))
    record(name, rate, channels, x.astype(np.float32 if nbytes == 4 else np.float64).astype(np.float32))
    return name


wavs = [
    wav("pcm_u8_mono_8000.wav", 1, 8000, 8, 401, 1),
    wav("pcm_s16_stereo_16000.wav", 2, 16000, 16, 800, 2),
    wav("pcm_s24_mono_22050.wav", 1, 22050, 24, 701, 3),
    wav("pcm_s32_mono_48000.wav", 1, 48000, 32, 600, 4),
    wav_float("float32_stereo_44100.wav", 2, 44100, 4, 500, 5),
    wav_float("float64_mono_16000.wav", 1, 16000, 8, 400, 6),
    wav("ext_s24in32_3ch_96000.wav", 3, 96000, 24, 300, 7, container=32, extensible=True, valid=24),
    wav_float("ext_float32_mono_24000.wav", 1, 24000, 4, 333, 8, extensible=True),
    # A streaming writer's sizes, with an odd-sized chunk (and its pad byte) before the data.
    wav("stream_ffff_s16_mono_11025.wav", 1, 11025, 16, 555, 9, riff_size=0xFFFFFFFF, data_size=0xFFFFFFFF,
        extra_chunks=b"LIST" + struct.pack("<I", 3) + b"abc\0"),
    wav("stream_zero_s16_stereo_16000.wav", 2, 16000, 16, 321, 10, riff_size=0, data_size=0,
        extra_chunks=b"junk" + struct.pack("<I", 5) + b"12345\0" + b"bext" + struct.pack("<I", 2) + b"zz"),
    wav("rf64_s16_mono_16000.wav", 1, 16000, 16, 400, 11, rf64=True),
]
for name in wavs:
    if not name.startswith("stream"):
        sf.read(os.path.join(OUT, name))   # libsndfile reads them too


# ── FLAC by libsndfile ────────────────────────────────────────────────

def flac_sf(name, channels, rate, bits, frames, seed, correlated=False):
    ints = signal(frames, channels, rate, bits, seed)
    if correlated and channels == 2:
        ints[:, 1] = np.clip(ints[:, 0] * 3 // 4 + ints[:, 1] // 8, -2 ** (bits - 1), 2 ** (bits - 1) - 1)
    path = os.path.join(OUT, name)
    sub = {8: "PCM_S8", 16: "PCM_16", 24: "PCM_24"}[bits]
    with sf.SoundFile(path, "w", rate, channels, sub, format="FLAC", compression_level=1.0) as f:
        f.write((ints << (32 - bits)).astype(np.int32))
    back, _ = sf.read(path, dtype="int32", always_2d=True)
    assert np.array_equal(back.astype(np.int64) >> (32 - bits), ints), name
    record(name, rate, channels, scaled(ints, bits))


flac_sf("sf_s16_mono_16000.flac", 1, 16000, 16, 6001, 21)
flac_sf("sf_s16_stereo_44100.flac", 2, 44100, 16, 5003, 22, correlated=True)
flac_sf("sf_s24_stereo_48000.flac", 2, 48000, 24, 4801, 23, correlated=True)
flac_sf("sf_s8_mono_8000.flac", 1, 8000, 8, 1500, 24)


# ── FLAC by hand ──────────────────────────────────────────────────────

class Bits:
    def __init__(self):
        self.parts, self.n = [], 0

    def u(self, v, n):
        if n:
            assert 0 <= v < 1 << n, (v, n)
            self.parts.append(format(v, f"0{n}b"))
            self.n += n

    def s(self, v, n):
        assert -(1 << (n - 1)) <= v < 1 << (n - 1), (v, n)
        self.u(v & ((1 << n) - 1), n)

    def unary(self, q):
        self.parts.append("0" * q + "1")
        self.n += q + 1

    def align(self):
        self.u(0, -self.n % 8)

    def bytes(self):
        s = "".join(self.parts)
        assert len(s) % 8 == 0
        return int(s, 2).to_bytes(len(s) // 8, "big") if s else b""


def crc8(b):
    c = 0
    for x in b:
        c ^= x
        for _ in range(8):
            c = (c << 1 ^ 0x07) & 0xFF if c & 0x80 else c << 1 & 0xFF
    return c


def crc16(b):
    c = 0
    for x in b:
        c ^= x << 8
        for _ in range(8):
            c = (c << 1 ^ 0x8005) & 0xFFFF if c & 0x8000 else c << 1 & 0xFFFF
    return c


def utf8(v):
    if v < 0x80:
        return bytes([v])
    for n in range(2, 8):
        cap = 6 * (n - 1) + (7 - n) if n < 7 else 36
        if v < 1 << cap:
            tail = []
            for _ in range(n - 1):
                tail.append(0x80 | v & 0x3F)
                v >>= 6
            return bytes([(0xFF << (8 - n)) & 0xFF | v] + tail[::-1])
    raise ValueError


def rice(bw, res, order, n, porder, rice2, escapes):
    bw.u(1 if rice2 else 0, 2)
    bw.u(porder, 4)
    escape = 31 if rice2 else 15
    at = 0
    for p in range(1 << porder):
        count = (n >> porder) - (order if p == 0 else 0)
        part = res[at:at + count]
        at += count
        if p in escapes:
            width = max([max(v.bit_length() + 1 for v in part)] if part else [0])
            width = 0 if all(v == 0 for v in part) else width
            bw.u(escape, 5 if rice2 else 4)
            bw.u(width, 5)
            for v in part:
                if width:
                    bw.s(v, width)
            continue
        z = [2 * v if v >= 0 else -2 * v - 1 for v in part]
        best = min(range(escape), key=lambda k: sum(u >> k for u in z) + len(z) * (k + 1))
        bw.u(best, 5 if rice2 else 4)
        for u in z:
            bw.unary(u >> best)
            bw.u(u & ((1 << best) - 1), best)


def subframe(bw, x, bps, kind, order=0, porder=0, rice2=False, escapes=(), precision=12):
    x = [int(v) for v in x]
    acc = 0
    for v in x:
        acc |= v
    wasted = (acc & -acc).bit_length() - 1 if acc else 0
    wasted = min(wasted, bps - 1)
    x = [v >> wasted for v in x]
    bps -= wasted
    code = {"constant": 0, "verbatim": 1, "fixed": 8 + order, "lpc": 32 + order - 1}[kind]
    bw.u(0, 1)
    bw.u(code, 6)
    if wasted:
        bw.u(1, 1)
        bw.unary(wasted - 1)
    else:
        bw.u(0, 1)
    if kind == "constant":
        assert all(v == x[0] for v in x)
        bw.s(x[0], bps)
        return
    if kind == "verbatim":
        for v in x:
            bw.s(v, bps)
        return
    for v in x[:order]:
        bw.s(v, bps)
    if kind == "fixed":
        k = [[], [1], [2, -1], [3, -3, 1], [4, -6, 4, -1]][order]
        res = [x[i] - sum(k[j] * x[i - 1 - j] for j in range(order)) for i in range(order, len(x))]
    else:
        a = np.array(x, dtype=np.float64)
        rows = np.stack([a[order - 1 - j:len(a) - 1 - j] for j in range(order)], axis=1)
        c = np.linalg.lstsq(rows, a[order:], rcond=None)[0]
        top = max(1e-9, np.abs(c).max())
        shift = max(0, min(15, precision - 2 - int(np.ceil(np.log2(top)))))
        q = [int(v) for v in np.clip(np.round(c * 2 ** shift), -(1 << precision - 1), (1 << precision - 1) - 1)]
        bw.u(precision - 1, 4)
        bw.s(shift, 5)
        for v in q:
            bw.s(v, precision)
        res = [x[i] - (sum(q[j] * x[i - 1 - j] for j in range(order)) >> shift) for i in range(order, len(x))]
    rice(bw, res, order, len(x), porder, rice2, escapes)


RATE_CODES = {88200: 1, 176400: 2, 192000: 3, 8000: 4, 16000: 5, 22050: 6, 24000: 7, 32000: 8, 44100: 9, 48000: 10, 96000: 11}
BPS_CODES = {8: 1, 12: 2, 16: 4, 20: 5, 24: 6, 32: 7}


def frame(chans, bps, rate, number, variable, mode, subs, rate_how="info", bps_explicit=False):
    """chans: per channel python ints for one block. mode: None (independent), 8, 9 or 10."""
    n = len(chans[0])
    h = Bits()
    h.u(0x3FFE, 14)
    h.u(0, 1)
    h.u(variable, 1)
    if n == 192:
        bcode, bextra = 1, None
    elif n in (576, 1152, 2304, 4608):
        bcode, bextra = 2 + [576, 1152, 2304, 4608].index(n), None
    elif n in [256 << k for k in range(8)]:
        bcode, bextra = 8 + [256 << k for k in range(8)].index(n), None
    elif n <= 256:
        bcode, bextra = 6, (n - 1, 8)
    else:
        bcode, bextra = 7, (n - 1, 16)
    rextra = None
    if rate_how == "info":
        rcode = 0
    elif rate_how == "code":
        rcode = RATE_CODES[rate]
    elif rate_how == "khz":
        rcode, rextra = 12, (rate // 1000, 8)
    elif rate_how == "hz":
        rcode, rextra = 13, (rate, 16)
    else:
        rcode, rextra = 14, (rate // 10, 16)
    h.u(bcode, 4)
    h.u(rcode, 4)
    h.u(len(chans) - 1 if mode is None else mode, 4)
    h.u(BPS_CODES[bps] if bps_explicit else 0, 3)
    h.u(0, 1)
    head = h.bytes() + utf8(number)
    t = Bits()
    for extra in (bextra, rextra):
        if extra:
            t.u(*extra)
    head += t.bytes()
    head += bytes([crc8(head)])
    if mode is not None:
        L, R = chans
        S = [l - r for l, r in zip(L, R)]
        chans = {8: [L, S], 9: [S, R], 10: [[(l + r) >> 1 for l, r in zip(L, R)], S]}[mode]
        widths = {8: [bps, bps + 1], 9: [bps + 1, bps], 10: [bps, bps + 1]}[mode]
    else:
        widths = [bps] * len(chans)
    bw = Bits()
    for x, w, sub in zip(chans, widths, subs):
        subframe(bw, x, w, **sub)
    bw.align()
    body = head + bw.bytes()
    return body + struct.pack(">H", crc16(body))


def flac_hand(name, rate, bps, chans, blocks, variable, metadata_extra=b"", id3=False):
    """chans: frames x channels ints; blocks: list of (size, mode, subs, header options)."""
    channels = chans.shape[1]
    sizes = [b[0] for b in blocks]
    assert sum(sizes) == len(chans)
    frames, at = [], 0
    for i, (size, mode, subs, opts) in enumerate(blocks):
        block = [[int(v) for v in chans[at:at + size, c]] for c in range(channels)]
        frames.append(frame(block, bps, rate, at if variable else i, variable, mode, subs, **opts))
        at += size
    nbytes = (bps + 7) // 8
    md5 = hashlib.md5(pack_int(chans, nbytes)).digest()
    fsizes = [len(f) for f in frames]
    info = Bits()
    inner = sizes[:-1] or sizes
    info.u(min(inner) if variable else sizes[0], 16)
    info.u(max(sizes), 16)
    info.u(min(fsizes), 24)
    info.u(max(fsizes), 24)
    info.u(rate, 20)
    info.u(channels - 1, 3)
    info.u(bps - 1, 5)
    info.u(len(chans), 36)
    streaminfo = info.bytes() + md5
    comment = struct.pack("<I", 4) + b"amql" + struct.pack("<I", 1) + struct.pack("<I", 10) + b"TITLE=hand"
    blocks_meta = [(0, streaminfo), (4, comment)] + ([(1, metadata_extra)] if metadata_extra else [])
    meta = b""
    for j, (kind, body) in enumerate(blocks_meta):
        meta += bytes([(0x80 if j == len(blocks_meta) - 1 else 0) | kind]) + len(body).to_bytes(3, "big") + body
    data = b"fLaC" + meta + b"".join(frames)
    if id3:
        tag = b"TIT2" + struct.pack(">I", 6) + b"\0\0" + b"\x03hand\0"
        size = len(tag) + 20
        syncsafe = bytes([(size >> 21) & 0x7F, (size >> 14) & 0x7F, (size >> 7) & 0x7F, size & 0x7F])
        data = b"ID3\x03\x00\x00" + syncsafe + tag + b"\0" * 20 + data
    path = os.path.join(OUT, name)
    open(path, "wb").write(data)
    back, r = sf.read(path, dtype="int32", always_2d=True)
    assert r == rate and back.shape == chans.shape, (name, back.shape)
    assert np.array_equal(back.astype(np.int64) >> (32 - bps), chans), name
    record(name, rate, channels, scaled(chans, bps))


def sub(kind, **kw):
    return dict(kind=kind, **kw)


# 16-bit stereo, variable blocking: every block size and rate code, every stereo coding,
# every subframe type, Rice and Rice2, escape partitions, wasted bits, LPC orders up to 32.
sizes = [17, 192, 576, 255, 1000, 256, 333, 2048, 513, 1152, 64, 1]
x = signal(sum(sizes), 2, 44100, 16, 31)
x[:, 1] = np.clip(x[:, 0] // 2 + x[:, 1] // 3, -32768, 32767)
starts = np.cumsum([0] + sizes)
x[starts[4]:starts[5], 0] &= ~7                        # wasted bits on the left channel
x[starts[5]:starts[6], 1] = 1234                       # a constant channel
x[starts[10]:starts[11], :] = 0                        # silence
blocks = [
    (17, None, [sub("verbatim"), sub("fixed", order=0)], dict(rate_how="code", bps_explicit=True)),
    (192, 8, [sub("fixed", order=1), sub("fixed", order=2, porder=2)], dict()),
    (576, 9, [sub("fixed", order=3, porder=3, escapes=(1, 4)), sub("fixed", order=4, rice2=True)], dict(rate_how="hz")),
    (255, 10, [sub("lpc", order=1), sub("lpc", order=7, precision=15)], dict(rate_how="tens")),
    (1000, 8, [sub("lpc", order=12, porder=3), sub("lpc", order=32, porder=1, rice2=True, escapes=(1,))], dict(bps_explicit=True)),
    (256, None, [sub("lpc", order=8, porder=4), sub("constant")], dict()),
    (333, 10, [sub("lpc", order=20, precision=5), sub("fixed", order=2, escapes=(0,))], dict(rate_how="code")),
    (2048, 9, [sub("lpc", order=32, porder=5, precision=14), sub("lpc", order=16, porder=6, rice2=True)], dict()),
    (513, None, [sub("fixed", order=4), sub("lpc", order=3, precision=2)], dict()),
    (1152, 10, [sub("lpc", order=10, porder=6, escapes=(0, 5, 63)), sub("fixed", order=1, porder=5, rice2=True)], dict()),
    (64, 8, [sub("constant"), sub("constant")], dict()),
    (1, None, [sub("verbatim"), sub("constant")], dict()),
]
flac_hand("hand_variable_s16_stereo_44100.flac", 44100, 16, x, blocks, variable=1, metadata_extra=b"\0" * 37)

# 24-bit mono at 16 kHz, fixed blocking with a short last block, an ID3v2 tag before it,
# the rate in kHz in some headers, wasted bits, large Rice2 parameters and wide escapes.
sizes = [1152, 1152, 1152, 500]
y = signal(sum(sizes), 1, 16000, 24, 41)
y[1152:2304, 0] &= ~0xFF
y[2304:3456, 0] = np.clip(y[2304:3456, 0] * 8, -2 ** 23, 2 ** 23 - 1)
blocks = [
    (1152, None, [sub("lpc", order=32, porder=4, rice2=True, precision=15)], dict(rate_how="khz")),
    (1152, None, [sub("lpc", order=6, porder=2, escapes=(0, 1, 2, 3))], dict(rate_how="code", bps_explicit=True)),
    (1152, None, [sub("fixed", order=2, porder=0, rice2=True)], dict()),
    (500, None, [sub("lpc", order=4, porder=2, rice2=True, escapes=(2,))], dict(rate_how="khz")),
]
flac_hand("hand_fixed_s24_mono_16000.flac", 16000, 24, y, blocks, variable=0, id3=True)

json.dump({"files": golden}, open(os.path.join(OUT, "golden.json"), "w"), indent=1)
total = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
print("wrote", len(golden), "files,", total, "bytes")
