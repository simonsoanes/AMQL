"""Goldens for a speech generator's main decoder, depth decoder and text track on a tiny random model.

Run with the reference package's environment (torch CPU, transformers 4.57.3; the qwen_tts sources on
the path, passed as the first argument):

    python make_tts_lm_tiny.py <dir holding qwen_tts>

Writes fixtures/tts-lm-tiny/: config.json and generation_config.json in the checkpoint's own layout,
model.safetensors
under the checkpoint's own tensor names (weights rounded to bf16), and golden.json: the prompt ids, the
speaker row, the prompt rows the reference built, the first logits, and the greedy frames.
"""
import json, os, sys

sys.path.insert(0, sys.argv[1])
import types


class _Absent(types.ModuleType):
    """A module the 25 Hz tokenizer imports and nothing here uses."""
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (), {})


import importlib.machinery

for _name in ("qwen_tts.core.tokenizer_25hz.modeling_qwen3_tts_tokenizer_v1",):
    _module = _Absent(_name)
    _module.__spec__ = importlib.machinery.ModuleSpec(_name, None)
    sys.modules.setdefault(_name, _module)
import torch
from safetensors.torch import save_file
from qwen_tts.core.models import Qwen3TTSConfig, Qwen3TTSForConditionalGeneration

torch.manual_seed(7)
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tts-lm-tiny")
os.makedirs(here, exist_ok=True)

# Real special text ids, so the text vocabulary must reach them; a narrow text embedding keeps it small.
TEXT_VOCAB = 151680
codes = 32           # codebook size (the depth decoder's vocabulary)
vocab = codes + 1024 # the main decoder's: the reference suppresses its top 1024 ids but the end
ids = dict(codec_pad_id=40, codec_bos_id=41, codec_eos_token_id=42, codec_think_id=43, codec_nothink_id=44,
           codec_think_bos_id=45, codec_think_eos_id=46)
talker = dict(
    hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    vocab_size=vocab, text_hidden_size=16, text_vocab_size=TEXT_VOCAB, num_code_groups=4, rms_norm_eps=1e-6,
    rope_theta=1000000, rope_scaling={"interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default", "type": "default"},
    max_position_embeddings=512, hidden_act="silu", codec_language_id={"english": 50, "german": 51}, spk_id={}, spk_is_dialect={},
    code_predictor_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                               num_key_value_heads=2, head_dim=8, vocab_size=codes, num_code_groups=4, rms_norm_eps=1e-6,
                               rope_theta=1000000, max_position_embeddings=64, layer_types=["full_attention"] * 2),
    **ids)
config = Qwen3TTSConfig(talker_config=talker, speaker_encoder_config=dict(enc_dim=32, sample_rate=24000),
                        tokenizer_type="qwen3_tts_tokenizer_12hz", tts_model_size="tiny", tts_model_type="base",
                        im_start_token_id=151644, im_end_token_id=151645, tts_pad_token_id=151671, tts_bos_token_id=151672,
                        tts_eos_token_id=151673, assistant_token_id=77091)
model = Qwen3TTSForConditionalGeneration(config).eval()
with torch.no_grad():
    for p in model.parameters():
        p.normal_(0, 0.5)
        p.copy_(p.to(torch.bfloat16).to(torch.float32))
    # Norm weights near one, as trained ones are.
    for name, p in model.named_parameters():
        if name.endswith("norm.weight"):
            p.copy_((1 + 0.1 * torch.randn_like(p)).to(torch.bfloat16).to(torch.float32))

# The checkpoint's layout: the root config with the talker's (and its depth module's) inside it.
cfg = json.loads(config.to_json_string())
cfg["model_type"] = "qwen3_tts"
json.dump(cfg, open(os.path.join(here, "config.json"), "w"), indent=1)
json.dump({"do_sample": True, "temperature": 0.9, "top_k": 50, "top_p": 1.0, "repetition_penalty": 1.05,
           "subtalker_dosample": True, "subtalker_temperature": 0.9, "subtalker_top_k": 50, "subtalker_top_p": 1.0,
           "max_new_tokens": 8192}, open(os.path.join(here, "generation_config.json"), "w"), indent=1)
state = {k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items() if k.startswith("talker.")}
save_file(state, os.path.join(here, "model.safetensors"))

# Prompt ids as the template tokenizes: role header, the words, the trailing template tokens.
prompt_ids = [151644, 77091, 198, 1000, 1001, 1002, 1003, 1004, 1005, 1006, 151645, 198, 151644, 77091, 198]
text = "seven words"
speaker = (torch.randn(32) * 0.5).to(torch.bfloat16).to(torch.float32)

out = {"text": text, "prompt_ids": prompt_ids, "speaker": speaker.tolist(), "runs": []}
for language in ["auto", "english"]:
    captured = {}
    talker_generate = model.talker.generate

    def capture(*a, **k):
        captured["rows"] = k["inputs_embeds"][0].tolist()
        captured["trailing"] = k["trailing_text_hidden"][0].tolist()
        return talker_generate(*a, **k)

    model.talker.generate = capture
    with torch.no_grad():
        frames, _ = model.generate(input_ids=[torch.tensor([prompt_ids])], languages=[language],
                                   voice_clone_prompt={"ref_spk_embedding": [speaker], "x_vector_only_mode": [True], "icl_mode": [False],
                                                       "ref_code": [None]},
                                   non_streaming_mode=False, max_new_tokens=24, do_sample=False, subtalker_dosample=False)
        rows = torch.tensor(captured["rows"])[None]
        h = model.talker.model(inputs_embeds=rows).last_hidden_state
        first_logits = model.talker.codec_head(h)[0, -1]
    model.talker.generate = talker_generate
    out["runs"].append({"language": language, "rows": captured["rows"], "trailing": captured["trailing"],
                        "first_logits": first_logits.tolist(), "frames": frames[0].tolist()})
    print(language, "frames", len(frames[0]), frames[0][:4].tolist())
json.dump(out, open(os.path.join(here, "golden.json"), "w"))
