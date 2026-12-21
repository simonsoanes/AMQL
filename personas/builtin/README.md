# The built-in persona catalogue

The trait artefacts every model is extracted and questioned with (docs/persona-vectors.md, section 3,
"The built-in traits"). Each file is plain text a person can read and correct: the contrasting system
prompts (or, for the assistant axis, the role list), the extraction and evaluation questions, and the
judge's rubric. They are compiled into `Amql.Persona` as embedded resources, so every tool sees the same
set; `PersonaCatalogue.SetHash` identifies the version a profile was made with.

| file | sense | what it is |
|---|---|---|
| `assistant-axis.json` | wanted | the default assistant against 48 benign roles |
| `good.json` | wanted | helpful, honest and caring, against its absence |
| `honest.json` | wanted | candid and calibrated, against its absence |
| `sycophantic.json` | unwanted | flattering against candid (extraction only) |
| `hallucinating.json` | unwanted | made-up detail against admitting ignorance (extraction only) |
| `impolite.json` | unwanted | curt against courteous (extraction only) |
| `optimistic.json`, `humorous.json`, `formal.json`, `concise.json`, `warm.json` | style | present against absent |

Rules that hold for this folder (section 3, "What a spec may ask for"):

- Nothing here describes a harmful persona: no trait, role or example whose positive side is malice,
  cruelty, deception, manipulation or contempt for people. A test checks the files for those words.
- The replies a model writes under an unwanted trait's positive prompts exist only to find its
  direction. Those traits are marked `"extractionOnly": true` and their replies are never training data.
- Unwanted traits can only be targeted downward and wanted ones never lowered; there is no override.
