"""Reference speech for a speech generator checkpoint, from the reference package on the CPU.

    python tts_reference.py <dir holding qwen_tts> <checkpoint dir> <speaker clip> <sentences.txt> <out dir> [--sample]

For each sentence (one per line) writes the prompt ids, the speaker embedding of the clip, the frames
said (sampled with the checkpoint's defaults and a fixed seed; greedy with --greedy, which the real
model may never end), the decoded audio (<n>.wav), and at every step the reference's own top code and
its margin over the second, so another implementation can be compared teacher-forced on the same
frames; reference.json lists them, for amql-cli speak --reference.
"""
import importlib.machinery, json, os, sys, time, types

sys.path.insert(0, sys.argv[1])


class _Absent(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (), {})


for _name in ("qwen_tts.core.tokenizer_25hz.modeling_qwen3_tts_tokenizer_v1",):
    _module = _Absent(_name)
    _module.__spec__ = importlib.machinery.ModuleSpec(_name, None)
    sys.modules.setdefault(_name, _module)

import numpy as np
import soundfile as sf
import torch
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

torch.set_num_threads(int(os.environ.get("THREADS", "6")))
checkpoint, clip, sentences, out = sys.argv[2:6]
sample = "--greedy" not in sys.argv
max_frames = 600
os.makedirs(out, exist_ok=True)
tts = Qwen3TTSModel.from_pretrained(checkpoint, device_map="cpu", dtype=torch.float32)
items = tts.create_voice_clone_prompt(ref_audio=clip, x_vector_only_mode=True)
prompt = tts._prompt_items_to_voice_clone_prompt(items)
speaker = items[0].ref_spk_embedding.float()
steps = []


def record(module, inputs, output):
    last = output[0, -1].float()
    top = torch.topk(last, 2)
    steps.append((int(top.indices[0]), float(top.values[0] - top.values[1])))


tts.model.talker.codec_head.register_forward_hook(record)
for head in tts.model.talker.code_predictor.lm_head:
    head.register_forward_hook(record)
results = []
for n, text in enumerate(l.strip() for l in open(sentences, encoding="utf-8") if l.strip()):
    ids = tts._tokenize_texts([tts._build_assistant_text(text)])[0]
    torch.manual_seed(1234 + n)
    steps.clear()
    start = time.time()
    with torch.no_grad():
        codes, _ = tts.model.generate(input_ids=[ids], languages=["Auto"], voice_clone_prompt=prompt, non_streaming_mode=False,
                                      max_new_tokens=max_frames, do_sample=sample, subtalker_dosample=sample)
        wavs, rate = tts.model.speech_tokenizer.decode([{"audio_codes": codes[0]}])
    seconds = time.time() - start
    sf.write(os.path.join(out, f"{n}.wav"), wavs[0], rate)
    results.append({"text": text, "prompt_ids": ids[0].tolist(), "frames": codes[0].tolist(), "wav": f"{n}.wav",
                    "top": [t for t, _ in steps], "margin": [m for _, m in steps],
                    "seconds": seconds, "audio_seconds": len(wavs[0]) / rate})
    print(n, len(codes[0]), "frames", f"{seconds:.1f}s", text[:60], flush=True)
json.dump({"speaker": speaker.tolist(), "clip": os.path.abspath(clip), "greedy": not sample, "sentences": results},
          open(os.path.join(out, "reference.json"), "w"))
