# Optimise a text container

Use **Studio → Tools → Slim Containers → optimise** beside Strip, or run the following commands. Choose a source with its tokenizer and a single decoder-stack representation. Use Strip first if you have multiple encodings. Keep the report outside the source.

```sh
amql-cli optimise ./model --suite cases.json --judge self --report trials.json
amql-cli optimise ./model --from-report trials.json --out ./compact
```

For a single run, add `--out ./compact` to the first command. Omit both output flags for a console preview. In Studio, select the generation suite, optional trial report filename and optional new export directory. Advanced options include the judge, reduction controls and saved report. To export a saved plan, clear the generation suite, search overrides, judge and old report destination, then select **Export saved plan** and enter a fresh output path.

## Generation suite

Save a file such as `cases.json`. Adapt the prompts, expected answers and functional checks to the model before a long run.

```json
{
  "cases": [
    { "prompt": "Answer with the number only. What is 17 + 25?", "contains": "42", "expected": "42" },
    { "prompt": "Return only JSON with one key named city for the capital of France.", "json": true, "contains": "Paris" },
    { "prompt": "Explain rainbows in two sentences.", "minChars": 40, "excludes": "I cannot" }
  ],
  "chat": true,
  "steps": 96,
  "margin": 0,
  "goal": "size",
  "minLayers": 4,
  "maxTrials": 48,
  "windows": [512, 128]
}
```

* Greedy decoding stops at EOS or `steps` (default 64). Enable `chat` only with a chat template. Include long prompts to test context beyond each proposed window. Keep a held-out set for final evaluation.
* All answers must be nonempty after trimming, contain no replacement character and pass the specified case-sensitive substring, minimum length and JSON syntax checks. Three consecutive copies of a sequence of one to eight words fail by default. Set `rejectLoops` to false on cases requiring repetition. A failure anywhere skips judging for that trial.
* Each reference is `expected` or the original generation. Trimmed exact matches pass. Differences require a positive verdict or count against the margin. A margin of 0.05 permits one unsuitable answer out of 20, including when validating the baseline against supplied references. Functional checks are mandatory even with a positive margin.
* Choose one judge. `--judge self` uses the unchanged original. `--judge ./teacher` uses another generative container with its own tokenizer. The judge must answer YES to suitability and NO to a separate question about loss, ignoring case and surrounding whitespace. Use explicit functional assertions to catch errors that a weak teacher might overlook. `--decision ./von` compares No and Yes logits. For a single-label classifier use `--decision ./classifier` and set `acceptLabel` in the suite to its positive label. A pair template gets the prompt plus reference and the candidate. Otherwise the classifier receives JSON with all three fields. Without a judge, differences count as unsuitable.
* Reports contain prompts and generated text. Treat them as potentially sensitive. Only replay trusted reports. Replay checks the source index hash, rebuilds the selected configuration, verifies segment integrity and requires identical generations before publishing the new directory. The source remains unchanged.

## Search controls

CLI options override the corresponding suite values. The search starts from the original and tries the largest cut first on each axis. Failed cuts shrink the upper bound. Passing cuts advance the lower bound. Each new axis starts from the strongest passing cut on the previous axis. Individual earlier layers are tested after the coarse searches. Non-monotonic quality can hide better combinations.

| Suite key | CLI | Meaning |
| --- | --- | --- |
| goal | --goal | `size` selects the smallest passing decoder tensor payload, preferring later ties. `speed` selects the highest observed generated tokens per second after a warm-up prefill. `structure` takes the last passing change. |
| margin | --margin | Unsuitable fraction in [0,1), default 0. |
| minLayers | --min-layers | Keep at least this many layers (default 1). Set to the full count to disable depth cuts. |
| maxTrials | --max-trials | Candidate budget excluding baseline and export replay (default 64). |
| mixer | --mixer | Optional `softmax` or `linear_attention`. Replace the other kind with the nearest donor's trained mixer and geometry. Requires compatible self_attn and linear_attn tensor conventions in a hybrid stack. |
| windows | --windows | Sliding attention widths for softmax layers, e.g. `512,128`. The search varies how many layers use each window. |
| widthPercent | --width-percent | Optional maximum extra percentage cut to the post-depth container byte budget, 0–99. Star-Elastic ranks dense FFN channels and grouped attention heads on the prompts and slices compatible weights. |

Depth trials remove a suffix from the execution plan. Mixer trials bind views of existing weights, keeping the target FFN. Window trials edit the in-memory policy. Width trials require temporary copies of the reduced stack and sliced container, so allow disk space for both. Axis settings are optional. The default searches depth only. Models with explicit depth dependencies such as loops or block residuals are unsupported. Test on a representative workload. Speed includes prefill and decoding, excludes judge time and is sensitive to cache state, output length and device load. Payload size excludes metadata and other segments.

## Server

Start the server with a model store, training runs enabled and amql-cli available. Use management authentication. POST JSON to `/amql/optimise` with model-store names, for example

```json
{
  "container": "original",
  "judge": "self",
  "suite": { "cases": [ { "prompt": "Write a haiku about snow." } ], "chat": true, "minLayers": 4 },
  "export": false
}
```

The response returns a run name. The job shares the training supervisor and its single-run limit. Use `decision` instead of `judge` for a decision or classifier container. Set `export` to true for immediate export, or POST `{"container":"original","fromRun":"optimise-…"}` to the same endpoint later.

* GET `/amql/training/runs/{name}` for state and `/amql/training/runs/{name}/output` for progress.
* GET `/amql/optimise/{name}/report` for the JSON report.
* GET `/amql/training/runs/{name}/files` and `/amql/training/runs/{name}/files/export/{path}` to list and retrieve exported files. Export stays under the run directory and does not replace a served model.
