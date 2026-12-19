"""Builds tests/Amql.Tests/fixtures/log-mel: clips of 16 kHz audio (as 16-bit PCM)
and the log-mel features a reference feature extractor (transformers'
Qwen3ASRFeatureExtractor, CPU torch) makes of them. AMQL's front end, on the
CPU and on CUDA, is tested against these.

Each clip is <name>.pcm16 (little-endian int16, /32768 gives the samples) and
<name>.mel.f32 (little-endian float32, [bins x frames], frames up to the end
of the last 100-frame chunk that holds a valid frame). golden.json lists them
with the frame counts and the valid frames.

Regenerate with (needs numpy, torch and transformers >= 5.24, CPU only):
    python make_log_mel_golden.py
"""
import json, os
import numpy as np
from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import Qwen3ASRFeatureExtractor

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "log-mel")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261219)
fe = Qwen3ASRFeatureExtractor()  # the values Qwen3-ASR's preprocessor_config.json states


def clip(seconds):
    n = int(round(seconds * 16000))
    t = np.arange(n) / 16000.0
    x = np.zeros(n)
    for f in rng.uniform(80, 4000, 6):  # tones with a syllable-rate envelope
        x += rng.uniform(0.05, 0.2) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
    x *= 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2, 6) * t)
    x += 0.02 * rng.standard_normal(n)
    return np.clip(np.round(x * 12000), -32768, 32767).astype(np.int16)


clips = {"short": 0.3, "plain": 2.05, "edge": 1.6, "uneven": 3.2187}
entries = []
for name, seconds in clips.items():
    pcm = clip(seconds)
    if name == "edge":
        pcm[: len(pcm) // 3] = 0  # leading silence
    samples = pcm.astype(np.float32) / 32768.0
    out = fe(samples, sampling_rate=16000, return_attention_mask=True, return_tensors="np")
    feats = out["input_features"][0]
    mask = out["attention_mask"][0]
    valid = int(mask.sum())
    keep = ((valid + 99) // 100) * 100
    feats = np.ascontiguousarray(feats[:, :keep]).astype("<f4")
    pcm.astype("<i2").tofile(os.path.join(OUT, name + ".pcm16"))
    feats.tofile(os.path.join(OUT, name + ".mel.f32"))
    entries.append({"name": name, "samples": int(len(pcm)), "bins": int(feats.shape[0]),
                    "frames": int(keep), "valid_frames": valid})

json.dump({"extractor": {"feature_size": fe.feature_size, "sampling_rate": fe.sampling_rate,
                         "hop_length": fe.hop_length, "n_fft": fe.n_fft, "n_samples": fe.n_samples,
                         "min_length": fe.min_length, "n_window": fe.n_window},
           "clips": entries}, open(os.path.join(OUT, "golden.json"), "w"), indent=1)
print(json.dumps(entries, indent=1))
