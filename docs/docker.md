# Docker image

`ghcr.io/simonsoanes/amqlinferenceserver` is `amql-server` with the CUDA backend, for inference and training.

| Platform | GPU |
| --- | --- |
| `linux/amd64` | RTX 50-series (`sm_120`) |
| `linux/arm64` | DGX Spark, GB10 (`sm_121`) |

The host needs an NVIDIA driver and the NVIDIA Container Toolkit. `main` is the latest build of the main branch and
`sha-<commit>` a fixed one; a `v*` release tag also gives its version and `latest`.

## Run it with a model on the host

```bash
docker run --gpus all -p 8000:8000 -v /path/to/models:/models -e AMQL_API_KEY=KEY \
  ghcr.io/simonsoanes/amqlinferenceserver:main --model /models/my-model
```

`my-model` is an AMQL container folder. Anything after the image name is passed to `amql-server`
([its options and endpoints](server.md)); `--urls http://0.0.0.0:8000` is already given. The server runs as the user
`amql` (uid 10001), which must be able to write to `/models` to receive models, add adapters or train.

## The API key

`AMQL_API_KEY` sets the key. Clients send it as a bearer token:

```bash
curl http://localhost:8000/v1/models -H "Authorization: Bearer KEY"
```

It guards `/v1/*`, `/api/*`, `/amql/*` and `/mcp`; `/health` is open. Without it, requests are not authenticated, so
set one whenever the port can be reached from elsewhere. Give it when the container starts, not with `ENV` in an
image: anyone who can pull the image can read its environment. `--env-file` keeps it out of the shell history.

## Build an image with a model in it

With the container folder `my-model` beside this `Dockerfile`:

```dockerfile
FROM ghcr.io/simonsoanes/amqlinferenceserver:main
COPY --chown=amql:amql my-model /opt/models/my-model
CMD ["--model", "/opt/models/my-model", "--model-store", "/models"]
```

```bash
docker build -t my-amql .
docker run --gpus all -p 8000:8000 -v amql-models:/models -e AMQL_API_KEY=KEY my-amql
```

The model goes in `/opt/models` because a volume mounted at `/models` would hide it there. `--model-store /models`
puts models sent to the server later, and training runs, on the volume.

## Download models on first start

A manifest, `amql-manifest.json`, lists the models and their files. Give the URL of the folder it is in:

```bash
docker run --gpus all -p 8000:8000 -v amql-models:/models \
  -e AMQL_API_KEY=KEY \
  -e AMQL_PROVISION_URL=https://models.example.com/backup \
  -e AMQL_PROVISION_KEY=DOWNLOAD_KEY \
  ghcr.io/simonsoanes/amqlinferenceserver:main
```

The server downloads the files into `/models` and serves the models. With the volume kept, later starts fetch only
what changed. `AMQL_PROVISION_KEY` is the key for the download, sent as a bearer token; leave it out if the source
needs none. A running AMQL server can write this folder and serve it
([backup](provisioning.md#backup)).

### From the Hugging Face Hub

A manifest can name Hub models instead, which are downloaded and converted on the first start:

```json
{"version": 1, "models": [
  {"id": "qwen", "path": "qwen3.5-0.8b", "hf": {"repo": "Qwen/Qwen3.5-0.8B"}}]}
```

`AMQL_PROVISION_URL` may also be a folder, so this manifest can go in an image of your own:

```dockerfile
FROM ghcr.io/simonsoanes/amqlinferenceserver:main
COPY amql-manifest.json /opt/provision/
ENV AMQL_PROVISION_URL=/opt/provision
```

Gated repositories need `HF_TOKEN` in the environment. [Provisioning](provisioning.md) describes the manifest in full.

## Settings

| Variable | Purpose |
| --- | --- |
| `AMQL_API_KEY` | the key clients must send |
| `AMQL_PROVISION_URL` | the URL or folder holding `amql-manifest.json`, or the manifest's own URL |
| `AMQL_PROVISION_KEY` | the bearer key for that URL |
| `AMQL_PROVISION_DIR` | where downloaded models go (the image sets `/models`) |
| `AMQL_MODEL_STORE` | the folder for models sent to the server; the same as `--model-store` |
| `HF_TOKEN` | for gated Hugging Face repositories |

## Build the image yourself

From the repository root:

```bash
docker build -t amql-inference-server .                                # RTX 50-series
docker build --build-arg CUDA_ARCH=sm_121 -t amql-inference-server .   # DGX Spark
```
