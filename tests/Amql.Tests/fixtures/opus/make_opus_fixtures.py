"""Ogg Opus fixtures for OpusDecoderTests, made by libopus through libsndfile (soundfile), with
libsndfile's own decode of each beside it as FLAC (at the file's input rate, which is the rate
libsndfile decodes at). Run with the voice venv:

    D:\\Models\\Voice\\venv-tts\\Scripts\\python.exe -I make_opus_fixtures.py <speech.wav>

The speech is any 24 kHz mono recording; the synthetic stereo clip needs no input.
"""
import sys
import numpy as np
import soundfile as sf
from math import gcd
from scipy.signal import resample_poly

speech, rate = sf.read(sys.argv[1], dtype='float32')
if speech.ndim > 1:
    speech = speech.mean(axis=1)

def at(x, r):
    g = gcd(rate, r)
    return resample_poly(x, r // g, rate // g).astype('float32')

clips = {}
clips['speech_48000_mono'] = (at(speech[rate:rate * 5 // 2], 48000), 48000)
clips['speech_16000_mono'] = (at(speech[rate * 3:rate * 9 // 2], 16000), 16000)
t = np.arange(24000) / 48000.0
left = 0.3 * np.sin(2 * np.pi * 440 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) + 0.005 * np.random.default_rng(1).standard_normal(t.size)
right = 0.25 * np.sin(2 * np.pi * 660 * t + 1.0) + 0.2 * np.sign(np.sin(2 * np.pi * 110 * t)) * (t > 0.25)
clips['synth_48000_stereo'] = (np.stack([left, right], axis=1).astype('float32'), 48000)

for name, (x, r) in clips.items():
    sf.write(f'{name}.opus', x, r, format='OGG', subtype='OPUS')
    y, rr = sf.read(f'{name}.opus', dtype='float32')
    assert rr == r
    sf.write(f'{name}.ref.flac', y, r, format='FLAC', subtype='PCM_16')
    print(name, r, y.shape)
