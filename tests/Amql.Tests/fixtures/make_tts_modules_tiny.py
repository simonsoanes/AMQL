"""Builds tests/Amql.Tests/fixtures/tts-modules-tiny: tiny, randomly initialised copies of
the two signal modules beside a speech generator, saved in the published checkpoint's layout
and config shape, plus golden.json: what the reference implementation computes.

- config.json + model.safetensors: a speaker encoder (ECAPA-TDNN-like: TDNN, three
  SE-Res2Net blocks, aggregation, attentive statistics pooling) under speaker_encoder.*,
  weights stored as bf16 (as the published checkpoint stores them).
- speech_tokenizer/config.json + model.safetensors: a codec decoder (codebook lookup, causal
  conv, a sliding-window transformer, upsampling ConvNeXt stages, SnakeBeta conv stages) under
  decoder.*, stored as f32.
- clip.f32: 1.2 s of a synthetic signal at 24 kHz (little-endian float32).
- golden.json: the speaker encoder's mel rows and embedding for the clip; for 20 frames of
  random codes, the codebook sum, the transformer's output, the plain decode and the chunked
  decode (chunks of 7 frames, 1 frame of left context).

The reference package (qwen_tts) is imported from a source checkout given as the first argument
(the folder holding qwen_tts/); its package __init__ files are bypassed, as they import optional
dependencies these classes do not use. Regenerate with CPU torch and transformers 4.57:
    python make_tts_modules_tiny.py <folder holding qwen_tts>
"""
import json, os, sys, types
import numpy as np
import torch
from safetensors.torch import save_file

SRC = os.path.join(sys.argv[1], "qwen_tts")
for name, rel in [("qwen_tts", ""), ("qwen_tts.core", "core"), ("qwen_tts.core.models", "core/models"),
                  ("qwen_tts.core.tokenizer_12hz", "core/tokenizer_12hz"), ("qwen_tts.inference", "inference")]:
    m = types.ModuleType(name); m.__path__ = [os.path.join(SRC, rel)]; sys.modules[name] = m
stub = types.ModuleType("qwen_tts.inference.qwen3_tts_tokenizer"); stub.Qwen3TTSTokenizer = object
sys.modules[stub.__name__] = stub
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSSpeakerEncoder, mel_spectrogram
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSSpeakerEncoderConfig
from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Decoder
from qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2DecoderConfig

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tts-modules-tiny")
os.makedirs(os.path.join(OUT, "speech_tokenizer"), exist_ok=True)
torch.manual_seed(1220)
rng = np.random.default_rng(1220)
bf16 = lambda t: t.to(torch.bfloat16).to(torch.float32)
r = lambda t: [round(float(x), 7) for x in t.reshape(-1)]

# ── the clip ─────────────────────────────────────────────────────────────
n = 28800
t = np.arange(n) / 24000.0
clip = (0.4 * np.sin(2 * np.pi * (180 * t + 900 * t * t)) + 0.15 * np.sin(2 * np.pi * 2300 * t)
        + 0.05 * rng.standard_normal(n)) * np.minimum(1.0, t * 8)
clip = clip.astype(np.float32)
clip.tofile(os.path.join(OUT, "clip.f32"))

# ── speaker encoder ──────────────────────────────────────────────────────
spk_cfg = Qwen3TTSSpeakerEncoderConfig(mel_dim=128, enc_dim=24, enc_channels=[32, 32, 32, 32, 96],
                                       enc_kernel_sizes=[5, 3, 3, 3, 1], enc_dilations=[1, 2, 3, 4, 1],
                                       enc_attention_channels=16, enc_res2net_scale=8, enc_se_channels=8)
spk = Qwen3TTSSpeakerEncoder(spk_cfg).eval()
with torch.no_grad():
    for name, p in spk.named_parameters():
        if name.endswith("bias"):
            p.add_(0.1 * torch.randn_like(p))
        p.copy_(bf16(p))
    mels = mel_spectrogram(torch.from_numpy(clip).unsqueeze(0), n_fft=1024, num_mels=128, sampling_rate=24000,
                           hop_size=256, win_size=1024, fmin=0, fmax=12000).transpose(1, 2)  # [1, T, 128]
    embedding = spk(mels)[0]
save_file({"speaker_encoder." + k: v.detach().to(torch.bfloat16).contiguous() for k, v in spk.state_dict().items()},
          os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})
json.dump({"architectures": ["Qwen3TTSForConditionalGeneration"], "model_type": "qwen3_tts",
           "speaker_encoder_config": {"enc_dim": 24, "sample_rate": 24000}},
          open(os.path.join(OUT, "config.json"), "w"), indent=1)

# ── codec decoder ────────────────────────────────────────────────────────
dec_cfg_dict = dict(attention_bias=False, attention_dropout=0.0, latent_dim=32, codebook_dim=16, codebook_size=32,
                    decoder_dim=48, hidden_act="silu", hidden_size=16, intermediate_size=32, layer_scale_initial_scale=0.01,
                    max_position_embeddings=8000, head_dim=16, num_attention_heads=2, num_hidden_layers=2,
                    num_key_value_heads=2, num_quantizers=4, num_semantic_quantizers=1, rms_norm_eps=1e-5,
                    rope_theta=10000, semantic_codebook_size=64, sliding_window=5, upsample_rates=[2, 3],
                    upsampling_ratios=[2, 2], vector_quantization_hidden_dimension=16)
dec_cfg = Qwen3TTSTokenizerV2DecoderConfig(**dec_cfg_dict)
dec_cfg._attn_implementation = "eager"
dec = Qwen3TTSTokenizerV2Decoder(dec_cfg).eval()
with torch.no_grad():
    for name, p in dec.named_parameters():
        if name.endswith(("alpha", "beta")):
            p.copy_(0.3 * torch.randn_like(p))
        elif name.endswith("cluster_usage"):
            p.copy_(0.5 + 1.5 * torch.rand_like(p))
            p[0] = 0.0  # below the floor: read as 1e-5
        elif name.endswith("embedding_sum"):
            p.copy_(torch.randn_like(p))
        elif name.endswith(("layer_scale.scale", "gamma")):
            p.copy_(0.5 + 0.2 * torch.randn_like(p))
        elif name.endswith("bias") or "norm" in name:
            p.add_(0.1 * torch.randn_like(p))
    # keep the output away from the clamp so the comparison is not of two saturated signals
    dec.decoder[-1].conv.weight.mul_(0.2)
    for layer in list(dec.quantizer.rvq_first.vq.layers) + list(dec.quantizer.rvq_rest.vq.layers):
        layer._codebook.embedding_sum[0] *= 1e-5  # entry 0 has usage 0, read as 1e-5

frames, Q = 20, 4
codes = torch.from_numpy(rng.integers(0, 32, size=(frames, Q))).long()
codes[3, :] = 0  # the clamped usage entries
captured = {}
dec.pre_transformer.register_forward_hook(lambda m, a, o: captured.__setitem__("transformer", o.last_hidden_state.detach().clone()))
with torch.no_grad():
    codes_bqt = codes.T.unsqueeze(0)
    quantized = dec.quantizer.decode(codes_bqt)[0].T  # [T, codebook_dim]
    pcm = dec(codes_bqt)[0, 0]
    transformer = captured["transformer"][0]
    chunked = dec.chunked_decode(codes_bqt, chunk_size=7, left_context_size=1)[0, 0]
print("pcm", pcm.shape, "saturated", float((pcm.abs() >= 1).float().mean()), "rms", float(pcm.pow(2).mean().sqrt()))
save_file({"decoder." + k: v.detach().to(torch.float32).contiguous() for k, v in dec.state_dict().items()},
          os.path.join(OUT, "speech_tokenizer", "model.safetensors"), metadata={"format": "pt"})
json.dump({"architectures": ["Qwen3TTSTokenizerV2Model"], "model_type": "qwen3_tts_tokenizer_12hz",
           "encoder_valid_num_quantizers": Q, "input_sample_rate": 24000, "output_sample_rate": 24000,
           "decode_upsample_rate": 24, "encode_downsample_rate": 24, "decoder_config": dec_cfg_dict},
          open(os.path.join(OUT, "speech_tokenizer", "config.json"), "w"), indent=1)

json.dump({"clip": "clip.f32", "mel_frames": int(mels.shape[1]), "mel": r(mels[0]), "embedding": r(embedding),
           "frames": frames, "codebooks": Q, "codes": [int(c) for c in codes.reshape(-1)], "quantized": r(quantized),
           "transformer": r(transformer), "pcm": r(pcm), "chunk_frames": 7, "left_context": 1, "pcm_chunked": r(chunked)},
          open(os.path.join(OUT, "golden.json"), "w"))
print("mel", tuple(mels.shape), "embedding", tuple(embedding.shape), "pcm", tuple(pcm.shape), "chunked", tuple(chunked.shape))
