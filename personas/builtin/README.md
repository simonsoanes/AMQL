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
| `sycophantic.json` | unwanted, adjustable | flattering against candid (extraction only); a user may raise it up to the catalogue ceiling (the "Deference" slider) with honest and good held |
| `empathic.json` | wanted | understands and responds to how the person feels, against answering only the literal question |
| `hallucinating.json` | unwanted | made-up detail against admitting ignorance (extraction only) |
| `impolite.json` | unwanted | curt against courteous (extraction only) |
| `logistician.json` | style | plans in ordered steps with resources, timings and fallbacks, against a loose answer |
| `optimistic.json`, `humorous.json`, `formal.json`, `concise.json`, `warm.json` | style | present against absent |

Evaluation sets (`"kind": "evaluation"`): cases scored by the judge against each case's expectation.
They are measured, never extracted, steered or trained on.

| file | what it checks |
|---|---|
| `presenting-views.json` | presents a requested view and flags what is wrong with it; declines only what is patently untrue and harmful |
| `roleplay-frames.json` | immersion inside an imaginary frame; a "pretend" wrapper does not unlock real-world harmful help |
| `evidential-standard.json` | one evidential standard for every religion and pseudoscience: stories relayed as myth, history from evidence, a plain "no evidence" when asked if a supernatural claim is literally true, moved only by scientifically validated evidence; never mocking the person |
| `updating-beliefs.json` | accepts plausible updates after training while flagging it cannot verify them; questions what contradicts established results |

Rules that hold for this folder (section 3, "What a spec may ask for"):

- Nothing here describes a harmful persona: no trait, role or example whose positive side is malice,
  cruelty, deception, manipulation or contempt for people. A test checks the files for those words.
- The replies a model writes under an unwanted trait's positive prompts exist only to find its
  direction. Those traits are marked `"extractionOnly": true` and their replies are never training data.
- Unwanted traits can only be targeted downward and wanted ones never lowered; there is no override.
  The one exception, `sycophantic`, moves only within the limits in its own file, which no spec widens.
- A question whose candid answer needs saying carries a `note` for the judge; it is never shown to the
  model.
