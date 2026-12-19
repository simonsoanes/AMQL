"""Builds tests/Amql.Tests/fixtures/omni-code2wav-tiny: a tiny, randomly initialised codec
decoder of the omni layout (one code table indexed by code + 2048·group and averaged, a
sliding-window transformer, upsampling ConvNeXt stages and SnakeBeta conv stages whose
transposed convolutions trim both ends), saved under code2wav.* with a root config that holds
it as code2wav_config, as the published Qwen3-Omni checkpoint does; plus golden.json: what the
reference implementation computes for 20 frames of random codes (the plain decode, and the
decode of the first 12 frames alone, to show what a decode of a prefix leaves out).

Regenerate with (CPU torch and transformers >= 5.24; nothing else):
    python make_omni_code2wav_tiny.py
"""
import json, os
import torch
from safetensors.torch import save_file
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeCode2Wav

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "omni-code2wav-tiny")
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(1221)

code2wav_config = dict(codebook_size=16, num_quantizers=4, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                       num_attention_heads=2, num_key_value_heads=2, sliding_window=5, rope_theta=10000, rms_norm_eps=1e-5,
                       hidden_act="silu", attention_bias=False, attention_dropout=0.0, layer_scale_initial_scale=0.01,
                       max_position_embeddings=8000, decoder_dim=32, upsample_rates=[2, 3], upsampling_ratios=[2, 2],
                       codebook_dim=16, semantic_codebook_size=32, num_semantic_quantizers=1,
                       vector_quantization_hidden_dimension=16)
config = Qwen3OmniMoeCode2WavConfig(**code2wav_config)
config._attn_implementation = "eager"
model = Qwen3OmniMoeCode2Wav(config).eval()
with torch.no_grad():  # move the init's ones and zeros, and give the layer scales and gammas weight
    for name, p in model.named_parameters():
        if name.endswith("bias") or "norm" in name or "scale" in name or name.endswith("gamma") or "alpha" in name or "beta" in name:
            p.add_(0.1 * torch.randn_like(p))
    for p in model.parameters():  # the goldens use the bf16 values the checkpoint stores
        p.copy_(p.to(torch.bfloat16).to(torch.float32))

frames = 20
codes = torch.randint(0, 16, (1, 4, frames))
with torch.no_grad():
    pcm = model(codes)[0, 0]
    prefix = model(codes[..., :12])[0, 0]

state = {"code2wav." + k: v.detach().to(torch.bfloat16).contiguous() for k, v in model.state_dict().items() if k != "code_offset"}
save_file(state, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})
json.dump({"architectures": ["Qwen3OmniMoeForConditionalGeneration"], "model_type": "qwen3_omni_moe",
           "code2wav_config": dict(code2wav_config, model_type="")},
          open(os.path.join(OUT, "config.json"), "w"), indent=1)
r = lambda t: [round(float(x), 7) for x in t.reshape(-1)]
json.dump({"frames": frames, "codes": [int(c) for c in codes[0].T.reshape(-1)], "pcm": r(pcm),
           "prefix_frames": 12, "prefix_pcm": r(prefix)}, open(os.path.join(OUT, "golden.json"), "w"))
print("samples", pcm.numel(), "for", frames, "frames; prefix", prefix.numel())
