# Micromodels

Small models that answer at frame rate and learn while they run: for robotics loops, simulations and
game agents, beside a larger language model that is too slow to sit in the loop. A micromodel takes a
vector of numbers (the features) and returns a vector of numbers (scores, a gate, or control values)
in microseconds; it learns from targets, rewards or a teacher's labels as they arrive; and it can be
frozen into immutable versions that are promoted, rolled back and cached on clients.

The concept is Ariadne's (Ariadne.MicroModel and *Claude-ResponsiveMicroAI.md*, §2, §3, §5, §6, §8, §9):
the immutable descriptor + content-addressed artifact + feature-schema interlock, the RuleTable and
adaptive-MLP runtimes, the placement policy, the manifest and cache, and the grow-on-error network.
AMQL adds online learning with a replay buffer, a GPU runtime that runs many models and many agents in
one launch, and a server API with a binary data plane.

## Pieces

| Project | What |
|---|---|
| `src/Amql.MicroModel` | The core, no hosting dependencies: descriptors, `FeatureSchema` (hash interlock), `MicroModelProvider` + `ContentAddressedArtifactCache`, `RuleTable`, `MlpNetwork`/`AdaptiveMlp`, `AdaptivePredictor` (Ariadne's port), `OnlineLearner`, `TeacherQueue`, `MicroModelEngine` (CPU + GPU), `MicroModelHost` (store, versions, flat-combined ticks), the wire format |
| `native/amql_micro` | The CUDA kernels, their own small library: `amql_micro.dll` / `libamql_micro.so`, built by `build-micro.cmd` / `build-micro.sh` in seconds (a fat binary, sm_75 to sm_121 plus PTX; static CUDA runtime; no cuBLAS, nothing of amql_cuda) |
| `src/Amql.MicroModel.Server` | The `/amql/micromodels` routes (ASP.NET), mapped by amql-server |
| `src/Amql.MicroModel.Client` | `MicroModelClient` (control plane, manifest sync), `MicroStreamClient` (binary stream), `ChatCompletionsTeacher` |
| `samples/Amql.MicroModel.CartPole` | 64 cart-poles balanced by a micromodel learning from a slow teacher, in process or on a server |
| `tests/Amql.MicroModel.Tests` | Contracts, runtimes, learning, GPU parity, hosting and routes; `EngineBench`/`StreamBench` (opt-in) |

## Learning

A live model is an `MlpNetwork` (up to 16 layers, widths up to 4096; ReLU, tanh, sigmoid or linear) and
an `OnlineLearner`:

- **observe** a (features, target) pair, optionally weighted, into a replay ring (default 4096 rows);
- **observe a reward**: the target is the action taken and the weight is `exp(β·z)` of the reward's
  running z-score, clipped (reward-weighted regression, so better-than-usual actions pull harder);
- **train** `StepsPerTick` minibatch steps (Adam or SGD) after each tick that observed for the model,
  and after a tick that asks for it (`MicroTick.Train(slot)`, `TrainAll`, `POST …/train`), once it has
  data; predictions never train. Rows are drawn from the ring by a counter-based sampler
  (`DeterministicRandom.ReplayIndex(seed, step, row, count)`), so a live model's weights are reproducible
  from its seed and its observations (and explicit train ticks), whatever was predicted in between;
- **grow**: when the error EMA stays above `Growth.HighErrorThreshold`, a hidden layer is added. The
  default (`Preserve`) adds an identity layer so the network computes exactly the same function and
  keeps learning from there; `Reinitialise` is Ariadne's rule;
- **teacher**: `TeacherQueue` sends a sample of states to a slower model (rate-limited, bounded queue,
  drop-oldest), and its labels come back as observations. The loop never waits for the teacher.
  `ChatCompletionsTeacher` asks any OpenAI-compatible `/v1/chat/completions` (an AMQL server's own) with a
  generic prompt built from the feature and output names, and reads the first JSON array of numbers.

The loss is `Σ_r s_r · ½ Σ_j (y − t)²` with `s_r = w_r / rows`. A recurrent option was not implemented;
feed recent history as features instead.

## The engine and the GPU

`MicroModelEngine.Run(tick)` takes one tick's work, any number of models and agents:

```csharp
var tick = new MicroTick();
tick.Observe(slot, features, targets, rows);        // ingest
tick.Predict(slot, features, rows, outputs);        // answers written here before Run returns
engine.Run(tick);                                   // training follows, before the next tick
```

On the GPU a tick is two launches on one stream, at a higher priority than the language models'
([gpu-governor.md](gpu-governor.md)): K1 runs every prediction (one block per tile of rows of
one model, every layer fused, activations and the layer's weights in shared memory) and copies the
observations into the models' replay rings; the host waits on an event for K1 only. K2 then trains every
touched model (one block per model, its steps in a loop: gather the minibatch, forward, backward,
gradient, Adam/SGD; parameters in shared memory when they fit). Inputs and outputs live in mapped pinned
memory, double-buffered, so the host packs tick N+1 while K2 of tick N runs. Weights, optimizer state and
replay rings stay resident; nothing is copied per tick but the inputs and outputs themselves.

CPU training runs per model on the thread pool after `Run` returns (the predictions never wait for it);
the next tick that uses that model waits for it, other models' ticks do not. A training failure is kept
in the model's `last_error`, not thrown. `Quiesce()` waits for all training queued so far.

**A tick is checked whole before anything changes** (`MicroTickBudget`): at most a ring's rows observed
per model, and on the GPU the staging area (inputs, targets, the work records) and the output area must
hold it. A tick that does not fit is refused with nothing changed. The host's combiner takes queued
callers while they fit one tick and leaves the rest for the next, so combining never makes a refusal;
one caller's own work that cannot fit is refused (an `ArgumentException`, a protocol `shape` error).
If a GPU launch fails, the learners' books are put back as they were and the tick's callers fail; no
work is re-run. Defining or replacing a model on the GPU (create, growth, rollback) allocates the new
buffers first and frees the old ones only after the device has the new ones; a network that does not fit
the budget is refused and the model keeps its own.

**CPU/GPU parity.** The two backends share an arithmetic contract: every `a·b + c` is one fused
multiply-add, every other operation is explicitly rounded, every sum runs in the same order. ReLU/linear
networks agree **bit for bit**, forward and training (weights, Adam moments, losses, growth decisions,
after 40 ticks of mixed weighted and rewarded observations); tanh/sigmoid within 1e-5 relative (the last
bits of `tanhf`/`expf`). The GPU's gradient is also checked directly against central differences in
double precision (`GpuParityTests`).

**Placement.** `MicroDevice.Auto` puts a model on the GPU when the native backend is present and the model
fits a block (a layer's widths times the training chunk fit shared memory) and the memory budget
(default 1 GB); else the CPU. `AMQL_GPU=0` turns the GPU off. A model that grows past what a block holds
stays at its size and reports it in `last_error`.

### Measured (RTX 5090 shared with another agent's training job; 16×64×64×4 ReLU, Adam, batch 32)

`EngineBench` (`AMQL_MICRO_BENCH=1`), one second per case, latency of `Run` per tick:

| models × agents | mode | CPU p50 / p99 µs | GPU p50 / p99 µs | GPU rows/s |
|---|---|---|---|---|
| 1 × 1 | predict | 0.7 / 5.0 | 15.4 / 51.2 | 49 K |
| 1 × 1 | predict + train, back to back | 177 / 329 | 116 / 220 | 8.5 K |
| 1 × 1 | predict + train at 1 kHz | 6.8 / 117 | 20.9 / 49.6 | 1 K |
| 1 × 16 | predict + train at 1 kHz | 14.0 / 24.3 | 31.7 / 63.3 | 16 K |
| 1 × 256 | predict | 176 / 221 | 39.9 / 91.0 | 5.3 M |
| 1 × 256 | predict + train at 1 kHz | 197 / 4688 | 53.2 / 227 | 256 K |
| 1 × 4096 | predict | 3665 / 3870 | 51.9 / 64.9 | 78.7 M |
| 1 × 4096 | predict + train at 1 kHz | 3080 / 3668 (misses 1 kHz) | 68.9 / 168 | 4.1 M |
| 64 × 64 | predict | 3921 / 4113 | 53.4 / 92.7 | 73.5 M |
| 64 × 64 | predict + train, back to back | 12 550 / 14 338 | 167 / 222 | 23.6 M |
| 64 × 64 | predict + train at 1 kHz | 12 580 / 14 429 (misses 1 kHz) | 374 / 2561 | 4.1 M |

"Back to back" ticks as fast as possible, so every tick also waits for the previous tick's training;
"at 1 kHz" is a control loop ticking every millisecond, where training finishes between ticks. Reading
the table:

- one agent, one model: the CPU wins (sub-microsecond predictions; a GPU launch costs ~15 µs). From
  ~64 agents, or a few models, the GPU wins, and by 50–70× at thousands of rows;
- a GPU tick that predicts for 4096 agents costs about what one for 16 costs (52 vs 19 µs);
- 64 models × 64 agents, learning, at 1 kHz: only the GPU keeps up (CPU 12.6 ms a tick);
- the GPU's p99 at 64 models paced is high because 64 models' training (one block each) sometimes runs
  past the next tick; fewer steps per tick or fewer models per engine bring it down.

### Measured: the binary stream (`StreamBench`, loopback, same model, Kestrel in the test process)

Round trip of one frame from `MicroStreamClient` to the reply, against the same work in process.
"Predict" uses the promoted (frozen) version, so no training runs between calls; "observe + predict"
sends 1–8 observations and the predictions in one frame to the live model, which trains after each
tick. Another agent's CUDA build was compiling during the run.

| device | agents | stream predict p50 / p99 µs | stream observe + predict p50 / p99 µs | in process predict p50 / p99 µs |
|---|---|---|---|---|
| CPU | 1 | 64 / 173 | 332 / 517 | 1.7 / 6.6 |
| CPU | 64 | 115 / 258 | 229 / 386 | 45 / 58 |
| CPU | 1024 | 968 / 16 617 | 866 / 16 618 | 756 / 950 |
| GPU | 1 | 60 / 156 | 119 / 195 | 16 / 40 |
| GPU | 64 | 90 / 200 | 141 / 241 | 37 / 42 |
| GPU | 1024 | 327 / 6 601 | 330 / 7 519 | 41 / 48 |

The stream adds about 45–60 µs per round trip on loopback; a frame of 1024 agents (64 KB of floats)
has a long p99 tail (6–17 ms) that the in-process path does not, from the WebSocket path's buffers and
allocation per reply; not investigated further. For thousands of agents a tick, put the model in
process (`LocalMicroRunner`) or split the agents over frames.

## Server API

A micromodel is a model like any other on amql-server: a container in the model store, a line in the
model list, kept in the state file, backed up, provisioned and sent to a peer by the same paths as a
model of weights. `/amql/micromodels` holds its own operations.

### In the model store

`POST /amql/micromodels` makes the container `{store}/{key}` and lists it as a model (as `PUT
/v1/models/{key}` with `"load": true` would). The container:

| File | |
|---|---|
| `index.json` | `{"format": "amql-micromodel", "format_version": 1, "kind": "micromodel", "inputs", "outputs", "schema_hash", "spec": {…}}`: the kind marker everything reads |
| `model.json` | created, versions, promoted, counters (observed, steps, ticks, growths) |
| `versions/{n}.amm` | the frozen versions: `AMQM` magic, a JSON header, the float32 parameters; never rewritten; their sha256 is checked when a version is loaded or bound |
| `live.amm` | the live weights at the last snapshot point |

Listing: `/v1/models` shows it with `"kind": "micromodel"`, `"capabilities": ["micromodel"]` and a
`micromodel` object (inputs, outputs, output kind, schema hash, versions, promoted, live counters while
loaded); `/amql/containers` marks the container `"kind": "micromodel"`. Studio and the TUI show a
"micro" badge. Loading a micromodel opens it in the server's micromodel host (one engine, one GPU
pool); unloading closes it (checkpointing it first). It is never released for being idle, and chat,
completions or embeddings on it are refused before anything loads (`model_is_micromodel`, or
`model_not_supported` when it is loaded and the request names no model). Loading another server's container
(`PUT /v1/models/{id} {"path": …}`) works whether it is a micromodel or not. One container is open under
one id only (`container_in_use` otherwise); descriptors, versions and artifact URIs carry the id it is
served under.

Reading loads nothing: `GET /amql/micromodels`, `…/manifest`, `GET …/{id}`, its versions and artifacts
describe a model that is not loaded from its container (`"live": {"state": "unloaded", …}` with the
counters at its last checkpoint); only predict, observe, train, snapshot and the stream's BIND load it. A
micromodel whose load failed is not tried again for 10 s (503 with the failure). The engine and its GPU
pool are made when the first micromodel loads; the pool takes at most 1 GiB and at most `--gpu-memory`
(`--gpu-memory 0`: micromodels run on the CPU). If the `amql_micro` library speaks another interface
version than the build (`amqm_abi_version`), micromodels run on the CPU and the server says why.

The routes for other models' containers (explore, cluster plans, fold, training, optimise, persona runs,
a store commit with `update` or `revert_to`) refuse a micromodel with `model_is_micromodel`. Deleting a
micromodel deletes its container and the store's other versions of it (`name@n`).

**The snapshot point.** The live weights reach `live.amm` only at a tick boundary, written atomically:
on `POST …/snapshot`, `POST …/checkpoint`, unloading or deleting, server stop (after the last queued
tick has run), every 60 s while it learns (`--micro-checkpoint S`, 0 for never), when it is opened if it
never was checkpointed, before a self-update hands over to its successor (the micromodels are then closed,
so nothing writes them after), before Studio's Send, and for each loaded micromodel as the backup copies
it (its writes wait until its container is copied). Weights and counters are read at the same tick
boundary. A copy of the container
made at any time (backup, Studio's Send, a file copy) holds the live model as of the last such point plus
every version; what was learnt since is not in it. The replay buffer and Adam moments are not persisted:
after a restore the model keeps learning from its weights with an empty ring.

- **A copy to another server**: Studio's *Send to server* (the store upload, then `PUT /v1/models`)
  carries the container like any other, live weights included; the peer serves it at once. Studio
  checkpoints it through this computer's server first when that server is running. It is a copy made
  once: a server that already serves the micromodel refuses a second one. Keeping servers in step is
  "On every peer", below.
- **Backup and provisioning**: `POST /amql/backup` copies their containers with the other models, each
  loaded one held still while it is copied; the manifest records a sha256 for each micromodel file, and
  provisioning compares those by content (not size and date). A node started with `--provision` brings
  them down and serves them.
- **At start**: the state file lists micromodels like other models; a wanted one is loaded again from
  its container's `live.amm`.

### On every peer

A server with peers (`--peers`, `AMQL_PEERS`, `"peers"` in `--config`, or `PUT /amql/peers`; docs/server.md,
"Peers") repeats a micromodel's changes on each of them. The micromodel on a peer is the one with the same
key.

| Change here | On each peer |
|---|---|
| `POST /amql/micromodels` | created from the same spec (unchanged when it has it already) |
| `POST …/snapshot` | the version's artifact, under the same number, and its promotion when `"promote": true` |
| `POST …/promote` | the same version promoted (sent first when the peer lacks it) |
| `POST …/rollback` | the peer's live model takes the same version's weights (sent first when it lacks it) |
| `DELETE …` | deleted (unchanged when it has none) |

The answer gains `peers`: one entry a peer, `{address, model, state, detail}` with `state` one of `changed`,
`unchanged`, `failed`, `unreachable`. The change here stands whatever a peer answers. A request with
`?peers=none` stays on this server; a peer's own repeat carries it, so nothing goes round twice.

`POST /amql/micromodels/{key}/sync` brings every peer to this server's state of one micromodel: created
when missing, every version it lacks sent, the promotion moved to this server's. `POST
/amql/micromodels/sync` does it for every micromodel. A peer that was down for a change catches up at a
sync, and also at the next change to that micromodel (a peer without the micromodel or the version a
change names is given it first). Sync deletes nothing: a micromodel or a version only the peer has is
left there, and a version only the peer has is named in `detail`.

`PUT /amql/micromodels/{key}/versions/{n}` is how a version arrives: the artifact as the body
(`?promote=true`, `steps`, `created`), at most 16 MB. It must be that key's version n with this model's
schema (400 `invalid_artifact`, 409 `schema_mismatch`); the same bytes again change nothing. It is never
repeated on.

What travels is what is frozen: the spec, the versions (immutable, sha256 checked on both sides) and which
is promoted. **The live weights do not.** Each server's live model learns from what that server is
shown, so clients that ask for `promoted` or a version number get the same answer everywhere, and clients
that ask for `live` get that server's own. To move learning between servers, snapshot it and promote or
roll back.

Versions are numbered on the server that freezes them. Freeze on one server: when two servers each freeze
a version under the same number, the second to arrive is refused (409 `version_conflict`), the peer is
reported `failed` with both sha256s, and neither is overwritten. A peer whose micromodel under that key
has another schema is reported `failed` and left alone.

### Access

The server's API key (`Authorization: Bearer`) covers every route. Anything that changes a model also
follows the management rule (with no API key set, only from this machine): create, delete, snapshot,
promote, rollback, checkpoint, train, `observe`, `predict` on the live model (a live model is the one that
learns), and on the stream a BIND of the live model. Predicting with a frozen version (promoted or a
number) needs only the key. A stream without management rights may bind versions only.

Caps: at most 4096 open micromodels and 8 GiB of their CPU state (weights, moments, rings) per server;
a replay ring is at most 1 GiB; at most 4 frozen versions of one model resident at a time (the least
recently bound is let go; a channel still bound to it answers `stale`); a stream connection may send at
most 20 000 frames a second (beyond that the server stops reading until the second is up); at most 1024
stream connections per server and 64 per client address (429 `too_many_streams`); one reply holds at
most 16 MB of predictions, and a JSON predict or observe body is at most 16 MB (413) and is read straight
into floats. A live model's CPU bytes are counted when it opens for its network grown as far as its growth
rule allows. Keys are 1–128 characters of letters, digits, `.`, `_` and `-`, not
ending in `.`, not a reserved device name (`con`, `nul`, `com1` …), and not `manifest` or `stream`.

### Control plane (JSON)

| Route | |
|---|---|
| `POST /amql/micromodels` | create an empty live model (body below); 201 with its description |
| `GET /amql/micromodels` | list (each model's description) and whether a GPU is in use |
| `GET /amql/micromodels/manifest` | descriptors of the promoted versions (Ariadne §6), for clients' caches |
| `GET /amql/micromodels/{key}` | describe: spec, schema hash, live state (device, widths, observed, steps, error EMA, growths), versions, promoted |
| `DELETE /amql/micromodels/{key}` | unlist it and delete its container (when no other model uses it) |
| `GET /amql/micromodels/{key}/versions` | versions and which is promoted |
| `POST /amql/micromodels/{key}/snapshot` | freeze the live weights as the next version (`{"promote": true}` to promote it) |
| `POST /amql/micromodels/{key}/promote` | `{"version": n}` |
| `POST /amql/micromodels/{key}/rollback` | `{"version": n}`: the live model takes version n's weights and keeps learning (its replay buffer stays) |
| `POST /amql/micromodels/{key}/checkpoint` | write the live weights and counters into the container now (the snapshot point) |
| `POST /amql/micromodels/{key}/train` | `{"ticks": n}` (1 to 10 000, default 1): run n training ticks on the ring's data |
| `GET /amql/micromodels/{key}/versions/{n}/artifact` | the artifact bytes, `X-Artifact-Sha256` and `ETag` = its sha256 |
| `POST /amql/micromodels/{key}/predict` | convenience: `{"features": [[…], …], "version": "live" \| "promoted" \| n, "schema_hash": "…"}` → `{"outputs": [[…], …]}` |
| `POST /amql/micromodels/{key}/observe` | convenience: `{"features": [[…]], "targets": [[…]], "weights" or "rewards": […], "schema_hash": "…"}` |
| `GET /amql/micromodels/stream` | the binary data plane (WebSocket) |

`schema_hash` is required wherever a model is bound (predict, observe, the stream's BIND, the in-process
`Bind`): the caller's feature schema must be the model's. Features, targets and weights must be finite
and weights not negative (rewards may be), checked before anything reaches the model.

`GET /amql/micromodels/{key}` reports, besides the spec and versions, the live counters a monitor reads:
`live.ticks`, `observed`, `steps`, `loss` (error EMA), growths, device, widths, `last_error`, and
`latency_us` (`p50`, `p99`, `samples`: the host's time per call, queueing included, over its recent calls).

Errors are `{"error": {"message", "type", "code"}}` with codes such as `micromodel_exists` (409),
`invalid_micromodel` (400), `micromodel_not_found`, `version_not_found` (404), `schema_mismatch` (409),
`artifact_checksum_fail` (409), `too_many_micromodels` (409), `no_model_store` (501).

Create body (only `key` and `features` are required):

```json
{
  "key": "game.npc.dodge",
  "features": ["dx", "dy", "speed"],
  "outputs": ["left", "right"],
  "kind": "scores",                       // binary_gate | scores | continuous (default)
  "hidden": [32],
  "hidden_activation": "relu",            // output_activation: sigmoid for binary_gate, else linear
  "device": "auto",                       // auto | cpu | gpu
  "decision_threshold": 0.5,              // binary_gate: in [0, 1]
  "max_staleness_hours": 24,              // published in the manifest: how long a client may use a cached version
  "learning": {
    "optimizer": "adam", "learning_rate": 0.001, "batch_size": 32, "replay_capacity": 4096,
    "steps_per_tick": 1, "seed": 1,
    "growth": {"high_error": 0.5, "max_hidden_layers": 4, "neurons": 32, "check_every": 200,
               "min_steps_between": 1000, "mode": "preserve"}
  }
}
```


### Data plane (binary WebSocket)

`GET /amql/micromodels/stream`, one binary WebSocket message per frame. WebSocket rather than raw TCP or
UDP: it shares the server's port, TLS, API key and proxies, and its framing costs a few bytes; on
loopback a round trip is tens of microseconds (below). UDP was considered (no head-of-line blocking for
lossy sensor streams) and not implemented: it would need its own authentication and port.

Little endian, float32, every section 4-byte aligned so payloads are read in place:

```
frame    := header section*
header   := u32 magic "AMMF" | u8 version (1) | u8 flags (bit 0 ACK) | u16 sections | u64 seq   16 bytes
section  := u8 kind | u8 flags | u16 channel | u32 rows | u32 bytes | payload                    12 + bytes

client → server
  1 BIND     i32 version (-1 live, 0 promoted, n) | u16 key bytes | u16 hash bytes | key | hash | pad
  2 PREDICT  rows × inputs floats
  3 OBSERVE  rows × inputs floats, rows × outputs floats, [rows floats]
             flags bit 0: per-row weights; bit 1: per-row rewards (targets are the actions taken)
  4 UNBIND
server → client: one frame, same seq, sections in request order
  0x81 BOUND       i32 version | i32 inputs | i32 outputs | i32 flags (bit 0 live, bit 1 GPU)
  0x82 PREDICTION  rows × outputs floats
  0x83 ERROR       u32 code | u32 message bytes | message | pad
```

Channels are per connection: the client picks channel numbers (1–65535; `MicroStreamClient` wraps
around and skips numbers still bound) and binds them to models (with the
caller's schema hash, which must match: the interlock). A frame may carry any number of sections for any
number of channels, so a game sends every agent of every model in one frame a tick, and the server runs
it as one engine tick. A frame is answered when it binds, predicts, fails, or asks (ACK); observations
alone are fire-and-forget. Error codes: the `UnavailableReason` values (1 schema mismatch, 2 artifact
not found, 3 checksum, 4 runtime unavailable, 5 loader error, 6 placement impossible, 7 stale = deleted),
then 100 bad frame, 101 unknown channel, 102 shape, 103 not live (observe on a frozen version),
104 unknown model, 105 internal. A PREDICT runs on the binding its channel had when the section was
read, so a later BIND in the same frame does not change it.

Frames from all connections are combined: whoever arrives while a tick runs is queued, and the next tick
takes what is queued, as much as fits one tick (flat combining), so many clients share launches without
adding a timer. The thread that runs a tick runs at most one more and then hands the queue to the
thread pool, so its own caller is not held up by others'. When the server stops, open streams are
closed first, the queued ticks run, then the micromodels are checkpointed and unloaded.

## Client SDK

```csharp
using var control = new MicroModelClient(new Uri("http://server:8080"), apiKey);
await control.CreateAsync(new MicroModelSpec { Key = "robot.grip", Features = ["f0", "f1", "f2"], Kind = MicroModelOutputKind.BinaryGate });

IMicroRunner run = await control.OpenStreamAsync();               // on the server
// or in this process, the same code: a host and a folder of containers
// var host = new MicroModelHost(); var catalog = new FolderMicroModelCatalog(dir, host);
// await catalog.EnsureOpenAsync("robot.grip", ct); IMicroRunner run = new LocalMicroRunner(host);
var ch = await run.BindAsync("robot.grip", schema.Hash);
await run.PredictAsync(ch, features, rows, outputs);
await run.ObserveAsync(ch, features, targets, rows);

// a teacher: the larger model labels some states, slowly; the loop never waits
await using var teacher = new TeacherQueue(new ChatCompletionsTeacher(server, "my-chat-model", "Decide …", featureNames, outputNames),
    (x, y, w) => pending.Enqueue((x, y)));
teacher.Offer(state);

// cached versions with the schema interlock and staleness (Ariadne §6)
await control.SyncAsync(provider, cache);
var handle = provider.Acquire("robot.grip", schema.Hash);
```

## How it supports a larger model

- **In the loop, not the larger model**: the micromodel answers every frame (microseconds); the larger
  model answers a few times a second at best. The micromodel acts, the larger model teaches.
- **Distillation online** (`TeacherQueue`): states the agents actually visit go to the larger model (rate
  limited), its answers come back as observations, and the micromodel imitates it (DAgger: the student's
  states, the teacher's labels). The cart-pole sample does exactly this with a 20 ms teacher.
- **Rewards** from the environment refine what the teacher taught, by reward-weighted regression.
- **Gates**: a `binary_gate` micromodel can decide when to call the larger model at all (escalate when
  the gate fires), learning from the larger model's verdicts.
- **Versions**: a good live model is snapshotted, promoted, shipped to clients by the manifest and cache,
  and rolled back if a later one regresses.

## Sample

```
dotnet run --project samples/Amql.MicroModel.CartPole                       # in process
dotnet run --project samples/Amql.MicroModel.CartPole -- --server http://127.0.0.1:8080 --api-key K
```

64 carts, one micromodel (4 → 32 → 32 → 1, a gate: push right), a teacher answering in 20 ms that sees
one state in eight. In process on the CPU: mean episode 51 steps over the first 500 ticks, 474 by tick
1000 and the full 500 from tick 2000, after about 110 labels; 6000 ticks × 64 carts in 1.0 s (0.7 s
on the GPU). Against amql-server over the binary stream: the same curve (500 from tick 2500), tick
p50 150–190 µs, p99 300–600 µs.

## Not done / not verified

- No recurrent micromodel; no RuleTable creation over the API (RuleTables load from artifacts only).
- The GPU path is verified on an RTX 5090 (sm_120). GPU tests report a skip (not a pass) where there is
  no device or no `amql_micro` library. There is no HIP build of `amql_micro` yet (the
  source uses only APIs `amql_gpu.h` maps to HIP); on AMD micromodels run on the CPU. Linux
  (`build-micro.sh`, the DGX's sm_121, the self-update's micro build and the Dockerfile's) is untested.
- Bfloat16 weights were not implemented (fp32 only): at these sizes the tick is bound by launch latency,
  not bandwidth.
- No CUDA graphs or persistent kernel: one tick is two launches and an event; at ~15 µs per tick a graph
  would save a few microseconds.
- UDP and raw TCP transports were not implemented.
- `GET …/{id}` of a loaded model reads its counters without waiting for its training; only checkpoints
  read counters and weights together.
