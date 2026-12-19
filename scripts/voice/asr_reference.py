"""Reference transcriptions for a published speech-recognition checkpoint in the
Qwen3-ASR layout, from transformers' implementation on CPU torch: for each clip,
the prompt ids, the greedy tokens and the text. AMQL's own run is compared with
these token for token (docs/voice.md, milestone 2).

The published checkpoint keeps its original layout (thinker.audio_tower.*,
proj1/proj2, a thinker_config); transformers' class expects its own, so the
weights are renamed in memory. Nothing here is an AMQL dependency.

    python asr_reference.py <checkpoint dir> <clips dir with transcripts.jsonl> <out.json> [--limit N]
"""
import json, os, sys, time
import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3ASRConfig, Qwen3ASRForConditionalGeneration
from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import Qwen3ASRFeatureExtractor
from safetensors.torch import load_file
import soundfile as sf

torch.set_num_threads(int(os.environ.get("REF_THREADS", "8")))
ckpt, clips, out = sys.argv[1], sys.argv[2], sys.argv[3]
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None

cfg = json.load(open(os.path.join(ckpt, "config.json")))["thinker_config"]
audio = dict(cfg["audio_config"])
audio = {k: v for k, v in audio.items() if k in ("d_model", "encoder_attention_heads", "encoder_ffn_dim", "encoder_layers",
                                                  "num_mel_bins", "downsample_hidden_size", "output_dim", "n_window",
                                                  "n_window_infer", "activation_function", "scale_embedding")}
audio.update(model_type="qwen3_asr_encoder", max_position_embeddings=13)
text = {k: v for k, v in cfg["text_config"].items() if not k.startswith("_") and k not in ("architectures",)}
config = Qwen3ASRConfig(audio_config=audio, text_config=text, audio_token_id=cfg["audio_token_id"])
model = Qwen3ASRForConditionalGeneration(config).eval()
state = {}
for k, v in load_file(os.path.join(ckpt, "model.safetensors")).items():
    k = k.replace("thinker.audio_tower.proj1.", "model.multi_modal_projector.linear_1.")
    k = k.replace("thinker.audio_tower.proj2.", "model.multi_modal_projector.linear_2.")
    k = k.replace("thinker.audio_tower.", "model.audio_tower.").replace("thinker.model.", "model.language_model.")
    k = k.replace("thinker.lm_head.", "lm_head.")
    state[k] = v.float()
missing, unexpected = model.load_state_dict(state, strict=False)
missing = [m for m in missing if "positional_embedding" not in m]
assert not missing and not unexpected, (missing, unexpected)

tok = AutoTokenizer.from_pretrained(ckpt)
fe = Qwen3ASRFeatureExtractor()
AUDIO = cfg["audio_token_id"]
eos = {151643, 151645}

results = []
rows = [json.loads(l) for l in open(os.path.join(clips, "transcripts.jsonl"))][:limit]
for i, r in enumerate(rows):
    samples, rate = sf.read(os.path.join(clips, r["file"]), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    assert rate == 16000, rate
    feats = fe(samples, sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
    valid = int(feats["attention_mask"].sum())
    keep = ((valid + 99) // 100) * 100
    features, mask = feats["input_features"][:, :, :keep], feats["attention_mask"][:, :keep]
    with torch.no_grad():
        n = model.model.get_audio_features(features, mask, return_dict=True).pooler_output.shape[0]
    prompt = ("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>" + "<|audio_pad|>" * n +
              "<|audio_end|><|im_end|>\n<|im_start|>assistant\n")
    ids = tok(prompt, return_tensors="pt").input_ids
    t0 = time.time()
    with torch.no_grad():
        gen = model.generate(input_ids=ids, input_features=features, input_features_mask=mask, max_new_tokens=256,
                             do_sample=False, eos_token_id=list(eos), pad_token_id=151643)
    new = gen[0, ids.shape[1]:].tolist()
    text_out = tok.decode([t for t in new if t not in eos])
    results.append({"file": r["file"], "reference": r["text"], "audio_rows": n, "prompt": ids[0].tolist(),
                    "tokens": new, "text": text_out})
    print(f"{i + 1}/{len(rows)} {time.time() - t0:.1f}s {text_out}", flush=True)
    json.dump(results, open(out, "w"), indent=0)
