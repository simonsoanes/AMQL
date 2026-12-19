"""Builds tests/Amql.Tests/fixtures/mp3: MP3 files written by LAME (through libsndfile) and, for each,
what mpg123 (libsndfile's MP3 decoder) makes of it, as a 16-bit FLAC file beside it (<name>.ref.flac).
The decoder in Amql.Inference.Audio.Mp3Decoder must match each reference to within one 16-bit step.

The files cover MPEG-1, MPEG-2 and MPEG-2.5 rates, mono and joint (mid/side) stereo, short blocks
(the test signal has bursts, so LAME switches block types), constant and variable bitrate (Xing),
LAME's encoder delay and padding (gapless trimming), ID3v2 at the start and APEv2 and ID3v1 at the end.
LAME never writes plain stereo, intensity stereo, mixed blocks or CRCs. Plain and intensity stereo are
made by changing the mode bits of LAME's frames (both decoders then read the same changed stream; the
source has nothing above 12 kHz, since mpg123, unlike the standard and FFmpeg, applies intensity to
the top short band even when that band holds right-channel lines). Mixed blocks, MPEG-2 intensity
stereo and CRC-protected frames come from the small bitstream writer below: random but valid
granules of every block type, coded with Huffman table 1 and count1 table B.

Regenerate with (needs numpy and soundfile >= 0.13 with libsndfile's MP3 support; golden-only tools):
    python make_mp3_fixtures.py
"""
import json, os
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "mp3")
os.makedirs(OUT, exist_ok=True)
SECONDS = 0.3
golden = []


def signal(rate, channels, seed, lowpass=None):
    """Two tones and noise with bursts every quarter second (so LAME uses short blocks)."""
    r = np.random.default_rng(seed)
    n = int(rate * SECONDS)
    t = np.arange(n) / rate
    env = np.where((t * 4) % 1 < 0.08, 1.0, 0.35)
    out = []
    for c in range(channels):
        x = 0.25 * np.sin(2 * np.pi * (440 + 220 * c) * t) + 0.1 * np.sin(2 * np.pi * min(3150, rate / 5) * t + c)
        x += 0.06 * r.standard_normal(n)
        out.append(x * env)
    x = np.stack(out, axis=1)
    if lowpass:
        spec = np.fft.rfft(x, axis=0)
        spec[np.fft.rfftfreq(n, 1 / rate) > lowpass] = 0
        x = np.fft.irfft(spec, n, axis=0)
    return x


def lame(path, x, rate, mode="CONSTANT", level=0.5):
    sf.write(path, x, rate, format="MP3", subtype="MPEG_LAYER_III", bitrate_mode=mode, compression_level=level)


def reference(name, note, same_as=None):
    """Decodes with libsndfile (mpg123) and stores the result as 16-bit FLAC (or checks it equals another's)."""
    path = os.path.join(OUT, name)
    y, rate = sf.read(path, dtype="float32", always_2d=True)
    q = np.clip(np.round(y.astype(np.float64) * 32768), -32768, 32767).astype(np.int16)
    ref = (same_as or name)[:-4] + ".ref.flac"
    if same_as:
        assert np.array_equal(sf.read(os.path.join(OUT, ref), dtype="int16", always_2d=True)[0], q)
    else:
        sf.write(os.path.join(OUT, ref), q, rate, format="FLAC", subtype="PCM_16")
    golden.append({"file": name, "reference": ref, "rate": rate, "channels": y.shape[1], "frames": y.shape[0], "note": note})


def frames(data):
    """(offset, length, header) of each frame; the stream must start at a frame."""
    out, pos = [], 0
    while pos + 4 <= len(data) and data[pos] == 0xFF and data[pos + 1] & 0xE0 == 0xE0:
        h = data[pos:pos + 4]
        version = (h[1] >> 3) & 3            # 3: MPEG-1, 2: MPEG-2, 0: MPEG-2.5
        lsf = version != 3
        rates = {3: [44100, 48000, 32000], 2: [22050, 24000, 16000], 0: [11025, 12000, 8000]}[version]
        kbps = ([0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160] if lsf else
                [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320])[h[2] >> 4]
        length = (72 if lsf else 144) * kbps * 1000 // rates[(h[2] >> 2) & 3] + ((h[2] >> 1) & 1)
        out.append((pos, length, h))
        pos += length
    return out


def mutate(source, name, note, header):
    """Copies a MPEG-1 stereo LAME file, changing every audio frame's mode bits."""
    data = bytearray(open(os.path.join(OUT, source), "rb").read())
    for i, (pos, _, _) in enumerate(frames(data)):
        if i == 0:
            continue                        # the Info frame
        mode, ext = header
        data[pos + 3] = (data[pos + 3] & 0x0F) | mode << 6 | ext << 4
    open(os.path.join(OUT, name), "wb").write(bytes(data))
    reference(name, note)


class Bits:
    def __init__(self):
        self.bits = []

    def put(self, value, width):
        self.bits += [(value >> (width - 1 - i)) & 1 for i in range(width)]

    def bytes(self):
        b = self.bits + [0] * (-len(self.bits) % 8)
        return bytes(int("".join(map(str, b[i:i + 8])), 2) for i in range(0, len(b), 8))


LONG_48 = [0, 4, 8, 12, 16, 20, 24, 30, 36, 42, 50, 60, 72, 88, 106, 128, 156, 190, 230, 276, 330, 384, 576]
LONG_24 = [0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 114, 136, 162, 194, 232, 278, 332, 394, 464, 540, 576]
SLEN1 = [0, 0, 0, 0, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4]
SLEN2 = [0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3]
LSF_COUNTS = {0: [[6, 5, 5, 5], [9, 9, 9, 9], [6, 9, 9, 9]], 3: [[7, 7, 7, 0], [12, 12, 12, 0], [6, 15, 12, 0]]}


def crc16(bits):
    crc = 0xFFFF
    for b in bits:
        top = (crc >> 15) & 1
        crc = (crc << 1) & 0xFFFF
        if top ^ b:
            crc ^= 0x8005
    return crc


def synthetic(name, lsf, mode_ext, crc, seed, note, count=12, mixed=True):
    """Frames of random, valid granules: 48 kHz MPEG-1 at 128 kbit/s or 24 kHz MPEG-2 at 64 kbit/s, joint stereo
    (mode extension as given), no bit reservoir. Block types cycle long, start, short, stop, long, start,
    mixed, stop. With intensity, the right channel holds only a few low lines and its scale factors are positions."""
    r = np.random.default_rng(seed)
    rate_bits, kbps_index, length, long_edges = (1, 8, 192, LONG_24) if lsf else (1, 9, 384, LONG_48)
    granules = 1 if lsf else 2
    side_bytes = 17 if lsf else 32
    kinds = [(0, 0), (1, 0), (2, 0), (3, 0), (0, 0), (1, 0), (2, 1 if mixed else 0), (3, 0)]
    out = b""
    step = 0
    for _ in range(count):
        side, main = Bits(), Bits()
        side.put(0, 8 if lsf else 9)                  # main_data_begin
        side.put(0, 2 if lsf else 3)
        if not lsf:
            side.put(0, 8)                            # scfsi
        for gr in range(granules):
            block, mixed = kinds[step % len(kinds)]
            step += 1
            for ch in range(2):
                right_is = mode_ext & 1 and ch == 1
                start = len(main.bits)
                # Scale factors.
                if not lsf:
                    sfc = 13 if right_is else int(r.integers(0, 16))   # positions 0..7, 7 illegal
                    s1, s2 = SLEN1[sfc], SLEN2[sfc]
                    if block == 2:
                        widths = ([s1] * 8 + [s1] * 9 + [s2] * 18) if mixed else ([s1] * 18 + [s2] * 18)
                    else:
                        widths = [s1] * 11 + [s2] * 10
                    for w in widths:
                        main.put(int(r.integers(0, 1 << w)) if w else 0, w)
                else:
                    kind = 0 if block != 2 else 2 if mixed else 1
                    if right_is:
                        sl = [int(x) for x in r.integers(1, 4, 3)] + [0]
                        sfc = (36 * sl[0] + 6 * sl[1] + sl[2]) * 2 + int(r.integers(0, 2))
                        counts = LSF_COUNTS[3][kind]
                    else:
                        sl = [int(r.integers(0, 5)), int(r.integers(0, 5)), int(r.integers(0, 4)), int(r.integers(0, 4))]
                        sfc = ((sl[0] * 5 + sl[1]) << 4) | (sl[2] << 2) | sl[3]
                        counts = LSF_COUNTS[0][kind]
                    for g in range(4):
                        for _ in range(counts[g]):
                            # Intensity positions below the largest: the standard makes the largest illegal,
                            # mpg123 makes 7 illegal instead; below both, every decoder agrees.
                            top = (1 << sl[g]) - 1 if right_is else 1 << sl[g]
                            main.put(int(r.integers(0, top)) if sl[g] and top > 0 else 0, sl[g])
                # Values: big values with table 1, then count1 quads with table B.
                pairs = int(r.integers(5, 15)) if right_is else int(r.integers(30, 70))
                quads = 0 if right_is else int(r.integers(0, 15))
                for _ in range(pairs):
                    x, y = (int(v) for v in r.choice([-1, 0, 0, 1], 2))
                    code, size = [(1, 1), (1, 3), (1, 2), (0, 3)][abs(x) * 2 + abs(y)]
                    main.put(code, size)
                    for v in (x, y):
                        if v:
                            main.put(1 if v < 0 else 0, 1)
                for _ in range(quads):
                    q = [int(v) for v in r.choice([-1, 0, 0, 1], 4)]
                    value = abs(q[0]) << 3 | abs(q[1]) << 2 | abs(q[2]) << 1 | abs(q[3])
                    main.put(15 - value, 4)
                    for v in q:
                        if v:
                            main.put(1 if v < 0 else 0, 1)
                part23 = len(main.bits) - start
                side.put(part23, 12)
                side.put(pairs, 9)
                side.put(int(r.integers(175, 195)), 8)
                side.put(sfc, 9 if lsf else 4)
                if block == 0:
                    side.put(0, 1)
                    side.put(1, 5); side.put(1, 5); side.put(1, 5)
                    side.put(int(r.integers(0, 8)), 4); side.put(int(r.integers(0, 4)), 3)
                else:
                    side.put(1, 1)
                    side.put(block, 2); side.put(mixed, 1)
                    side.put(1, 5); side.put(1, 5)
                    for _ in range(3):
                        side.put(int(r.integers(0, 3)), 3)
                if not lsf:
                    side.put(int(r.integers(0, 2)), 1)        # preflag
                side.put(int(r.integers(0, 2)), 1)            # scalefac_scale
                side.put(1, 1)                                # count1 table B
        head = Bits()
        head.put(0x7FF, 11); head.put(2 if lsf else 3, 2); head.put(1, 2); head.put(0 if crc else 1, 1)
        head.put(kbps_index, 4); head.put(rate_bits, 2); head.put(0, 1); head.put(0, 1)
        head.put(1, 2); head.put(mode_ext, 2); head.put(0, 4)
        frame = head.bytes()
        if crc:
            check = crc16(head.bits[16:] + side.bits)
            frame += bytes([check >> 8, check & 0xFF])
        frame += side.bytes() + main.bytes()
        capacity = length - (2 if crc else 0)
        assert len(side.bytes()) == side_bytes and len(frame) <= length, (len(frame), capacity)
        out += frame + b"\x00" * (length - len(frame))
    open(os.path.join(OUT, name), "wb").write(out)
    reference(name, note)


def id3v2(text):
    frame = b"TIT2" + (len(text) + 1).to_bytes(4, "big") + b"\x00\x00" + b"\x00" + text
    pad = b"\x00" * 300                     # tags often carry padding
    body = frame + pad
    n = len(body)
    return b"ID3\x03\x00\x00" + bytes([(n >> 21) & 127, (n >> 14) & 127, (n >> 7) & 127, n & 127]) + body


def ape():
    item = (5).to_bytes(4, "little") + (0).to_bytes(4, "little") + b"Title\x00" + b"hello"
    size = len(item) + 32
    def block(header):
        flags = 0x80000000 | (0x20000000 if header else 0) | 0x40000000
        return b"APETAGEX" + (2000).to_bytes(4, "little") + size.to_bytes(4, "little") + (1).to_bytes(4, "little") + \
            flags.to_bytes(4, "little") + b"\x00" * 8
    return block(True) + item + block(False)


def id3v1():
    return b"TAG" + b"A title".ljust(30, b"\x00") + b"\x00" * 30 * 2 + b"2026" + b"\x00" * 30 + b"\xff"


def main():
    cases = [
        ("mpeg1_44100_joint.mp3", 44100, 2, "CONSTANT", 0.5, "MPEG-1 44.1 kHz joint (mid/side) stereo, CBR, short blocks"),
        ("mpeg1_48000_mono.mp3", 48000, 1, "CONSTANT", 0.5, "MPEG-1 48 kHz mono, CBR"),
        ("mpeg1_32000_vbr.mp3", 32000, 2, "VARIABLE", 0.3, "MPEG-1 32 kHz joint stereo, VBR with a Xing frame"),
        ("mpeg2_22050_joint.mp3", 22050, 2, "CONSTANT", 0.5, "MPEG-2 22.05 kHz joint stereo, CBR"),
        ("mpeg2_24000_mono.mp3", 24000, 1, "CONSTANT", 0.5, "MPEG-2 24 kHz mono, CBR"),
        ("mpeg2_16000_mono_vbr.mp3", 16000, 1, "VARIABLE", 0.5, "MPEG-2 16 kHz mono, VBR"),
        ("mpeg25_8000_mono.mp3", 8000, 1, "CONSTANT", 0.5, "MPEG-2.5 8 kHz mono, CBR (short blocks switch tables at line 72)"),
        ("mpeg25_11025_joint.mp3", 11025, 2, "CONSTANT", 0.5, "MPEG-2.5 11.025 kHz joint stereo"),
    ]
    for i, (name, rate, channels, mode, level, note) in enumerate(cases):
        lame(os.path.join(OUT, name), signal(rate, channels, i), rate, mode, level)
        reference(name, note)

    # Tags around a file: ID3v2 before, APEv2 and ID3v1 after.
    plain = open(os.path.join(OUT, "mpeg2_24000_mono.mp3"), "rb").read()
    open(os.path.join(OUT, "tagged_24000_mono.mp3"), "wb").write(id3v2(b"A test") + plain + ape() + id3v1())
    reference("tagged_24000_mono.mp3", "ID3v2 + MPEG-2 24 kHz mono + APEv2 + ID3v1", same_as="mpeg2_24000_mono.mp3")

    # Stereo modes LAME does not write, from a source with nothing above 12 kHz.
    base = os.path.join(OUT, "base_44100.mp3")
    lame(base, signal(44100, 2, 99, lowpass=12000), 44100)
    mutate("base_44100.mp3", "mpeg1_44100_stereo.mp3", "plain left/right stereo (mode bits changed)", header=(0, 0))
    mutate("base_44100.mp3", "mpeg1_44100_intensity.mp3", "intensity stereo (mode extension changed)", header=(1, 1))
    mutate("base_44100.mp3", "mpeg1_44100_intensity_ms.mp3", "intensity and mid/side stereo", header=(1, 3))
    synthetic("synthetic_mpeg1_48000.mp3", lsf=False, mode_ext=0, crc=True, seed=1,
              note="written here: MPEG-1 48 kHz stereo, every block type and mixed blocks, CRC")
    synthetic("synthetic_mpeg1_48000_intensity.mp3", lsf=False, mode_ext=3, crc=False, seed=2,
              note="written here: MPEG-1 intensity + mid/side stereo with mixed and short blocks, illegal positions")
    synthetic("synthetic_mpeg2_24000_intensity.mp3", lsf=True, mode_ext=1, crc=False, seed=3,
              note="written here: MPEG-2 intensity stereo (its own scale factor partitions), short and mixed blocks")
    synthetic("synthetic_mpeg2_24000_mixed.mp3", lsf=True, mode_ext=2, crc=True, seed=4,
              note="written here: MPEG-2 mid/side stereo, every block type and mixed blocks, CRC")
    os.remove(base)

    with open(os.path.join(OUT, "golden.json"), "w") as f:
        json.dump({"files": golden}, f, indent=1)
    total = sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT))
    print(f"{len(golden)} files, {total / 1024:.0f} KB")


if __name__ == "__main__":
    main()
