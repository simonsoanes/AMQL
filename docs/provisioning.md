# Provisioning and backups

A server can save what it serves — its models' settings and their files — into a folder (a **backup**), and another
server can start from that folder or from a URL serving it (**provisioning**): it brings the files down, configures
the models and serves them. Together they stand up a working inference and training server from one URL and one key,
for example the Docker image on RunPod.

## The manifest

A backup folder holds `amql-manifest.json` beside the files:

```json
{
  "version": 1,
  "created": "2026-12-19T18:33:50Z",
  "server_args": ["--kv-format", "nvfp4"],
  "models": [{"id": "qwen", "path": "qwen4-35b", "think": true, "wanted": true}],
  "files": [{"path": "qwen4-35b/index.json", "size": 1342, "modified": "2026-12-05T15:32:56Z"}]
}
```

- `models` are `--config` entries (any setting `--config` takes) with paths relative to the manifest. A distribution's
  own key is never written; `kv_dir` is left out (a folder of the host).
- `server_args` are the backed-up server's own flags, less those that belong to its host: paths, secrets, hardware and
  the models themselves (`--model`, `--config`, `--state`, `--api-key`, `--cluster-key`, `--urls`, `--model-store`,
  `--gpu-device`, `--gpu-memory`, `--kv-dir`, …). A manifest whose `server_args` sets one of those is refused.
- `files` lists every file with its size and date. It is how a provisioning server knows what to fetch from a plain
  web server, which need not list folders.

## Models built from the Hugging Face Hub

A manifest written by hand may name a Hub model instead of files: give the model an `"hf"` block (a backup never
writes one).

```json
{"version": 1, "models": [
  {"id": "qwen", "path": "qwen3.5-0.8b", "hf": {"repo": "Qwen/Qwen3.5-0.8B"}},
  {"id": "qwen4", "path": "qwen4-35b-nvfp4", "format": "nvfp4",
   "hf": {"repo": "owner/name", "revision": "main", "encode_args": [],
          "quantise": {"format": "nvfp4", "args": ["--rounding", "gptq"]}}}]}
```

At start, with `amql-cli` (beside the server, `AMQL_CLI` or `PATH`; the Docker image has it):

1. `amql-cli download <repo>` into `.hf/<owner>-<name>` in the provisioning folder (resumable).
2. `amql-cli encode` into the model's `path`; with `"quantise"`, into `<path>.encoded` instead.
3. With `"quantise"`, `amql-cli quantise <path>.encoded --out <path> --format <format> <args>` (GPTQ by default,
   which needs the GPU).

`encode_args` and the quantise `args` are passed to those commands as they are. Each built container gets an
`.amql-provisioned` file, and a later start skips it. A gated repository needs `HF_TOKEN` in the environment. A step
that fails stops the start. The other settings (`format`, `think`, …) are `--config` settings as usual: `"format":
"nvfp4"` alone, without `"quantise"`, also gives a 4-bit model, rounded by the server the first time it loads it.

## Backup

```
POST /amql/backup        {"to": "/srv/backup"}      -> 202, runs in the background (one at a time)
GET  /amql/backup                                    -> {"state": "running" | "done" | "failed", "copied": …, "bytes_copied": …}
```

Each model's container is copied to the folder's top level, as a model store holds them, so the folder can also be
used as `--model-store` and containers already there are updated in place; an adapter or LoRA outside a container goes
under `adapters/` or `loras/`.
**Files are compared by size and date only, never hashed**: a file is copied when the copy is missing, a different
size, or older than the source (2 s slack), and its date is set to the source's. A second backup of unchanged models
copies nothing. Nothing in the folder is deleted; files the manifest no longer names stay. Each file is written to
`.part` and moved into place, and the manifest is written last, so a reader never sees a manifest naming files that are
not there yet. A container's adapters are copied with it, those
added over HTTP too; its `kv-cache` folder and the request and reply text a dynamic adapter store recorded are left out.

Both are management routes: the API key when one is set, else this machine only.

## Provisioning at start

```
amql-server --provision https://host/backup --provision-key KEY [--provision-dir /models]
```

or `AMQL_PROVISION_URL`, `AMQL_PROVISION_KEY`, `AMQL_PROVISION_DIR`. The source is a URL or a folder holding
`amql-manifest.json`, or the manifest's own URL. The key goes as `Authorization: Bearer KEY` on every request.

The server reads the manifest, brings each file into the provisioning folder (default: `--model-store`, else
`./provisioned`) by the same rule as a backup (missing, a different size, or older), resumes a broken download with a
range request, tries each file up to five times, and sets each file's date to the manifest's. It then writes
`amql-provisioned-config.json` there and starts as if given `<server_args> --config amql-provisioned-config.json
<your flags>`: your own flags come later, so they win. Models marked `"wanted": false` (unloaded on the backed-up
server) are listed but not loaded; `POST /v1/models/{id}/load` loads one. With `--state`, the state file's record wins. A restart with the folder kept fetches only what changed.

A failure (unreachable, 401, bad manifest) stops the start with exit code 2.

## Serving a backup from a server

`--provision-serve DIR` serves a backup folder at `/amql/provision/…` (with range requests), guarded by the server's
API key. So one server can back up into a folder and hand it out itself:

```
# the source:   amql-server --config models.json --api-key SECRET --provision-serve /srv/backup
curl -H "Authorization: Bearer SECRET" -d '{"to": "/srv/backup"}' http://source:8000/amql/backup
# a new node:   amql-server --provision http://source:8000/amql/provision --provision-key SECRET
```

Any static web server works the same way (nginx, a bucket behind a proxy that checks the bearer key).

## Docker and RunPod

The [Docker guide](docker.md) covers the image itself.

The image sets `AMQL_PROVISION_DIR=/models` and has no default command, so on RunPod it needs only environment
variables:

| Variable | Value |
| --- | --- |
| `AMQL_PROVISION_URL` | the backup URL (e.g. `https://models.example.com/backup`) |
| `AMQL_PROVISION_KEY` | its bearer key |
| `AMQL_API_KEY` | the key clients of the new server use |

Mount a volume at `/models` to keep the files across pod restarts: the next start then fetches only what changed.
Training runs are on by default (`/amql/training`).
