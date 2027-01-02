# AMQLInferenceServer: amql-server with the CUDA backend (libamql_cuda.so, and libamql_micro.so for micromodels).
#
#   docker build -t amql-inference-server .
#   docker build --build-arg CUDA_ARCH=sm_121 -t amql-inference-server .   # DGX Spark (GB10)
#
#   docker run --gpus all -p 8000:8000 -v /path/to/models:/models amql-inference-server \
#       --model /models/qwen3.5-4b
#
# The server listens on 0.0.0.0:8000 (--urls is already given; a later --urls wins).
# Model containers are mounted under /models, which is then the model store too (sent containers, adapters and training
# runs are written there); with no --model, give --model-store /models.
#
# Provisioned (docs/provisioning.md; e.g. on RunPod, with two environment variables and no command):
#   docker run --gpus all -p 8000:8000 -e AMQL_PROVISION_URL=https://host/backup -e AMQL_PROVISION_KEY=… \
#       -e AMQL_API_KEY=… amql-inference-server
# brings the manifest's models into /models (kept across restarts when /models is a volume) and serves them.
#
# The guide for the image's users, with how to extend it and set its key: docs/docker.md.

ARG CUDA_VERSION=13.3.0
ARG UBUNTU=ubuntu24.04

# ── Native backend ───────────────────────────────────────────────────
FROM nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU} AS native
ARG CUDA_ARCH=sm_120
WORKDIR /src/native/amql_cuda
COPY native/amql_cuda/*.cu native/amql_cuda/*.h native/amql_cuda/*.cuh native/amql_cuda/build-cuda.sh native/amql_cuda/build-objects.sh native/amql_cuda/binary-cache.sh ./
# No GPU at build time: the target comes from CUDA_ARCH, and the binary cache is skipped.
# sed: a Windows checkout gives the scripts CRLF line endings.
RUN sed -i 's/\r$//' build-cuda.sh build-objects.sh binary-cache.sh \
 && chmod +x build-cuda.sh build-objects.sh binary-cache.sh \
 && AMQL_CACHE=0 CUDA_ARCH=${CUDA_ARCH} ./build-cuda.sh
# The micromodel GPU library (its own small .so; includes amql_gpu.h from amql_cuda above).
WORKDIR /src/native/amql_micro
COPY native/amql_micro/amql_micro.cu native/amql_micro/build-micro.sh ./
RUN sed -i 's/\r$//' build-micro.sh && chmod +x build-micro.sh && CUDA_ARCH=${CUDA_ARCH} ./build-micro.sh

# ── Server (self-contained .NET publish) ─────────────────────────────
FROM ubuntu:24.04 AS server
ARG DOTNET_CHANNEL=11.0
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl libicu74 \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://dot.net/v1/dotnet-install.sh -o /tmp/dotnet-install.sh \
 && bash /tmp/dotnet-install.sh --channel ${DOTNET_CHANNEL} --install-dir /usr/share/dotnet \
 && ln -s /usr/share/dotnet/dotnet /usr/local/bin/dotnet
ENV DOTNET_NOLOGO=1 DOTNET_CLI_TELEMETRY_OPTOUT=1
WORKDIR /src
COPY . .
COPY --from=native /src/native/amql_cuda/bin/libamql_cuda.so native/amql_cuda/bin/
COPY --from=native /src/native/amql_micro/bin/libamql_micro.so native/amql_micro/bin/
RUN case "$(uname -m)" in x86_64) rid=linux-x64 ;; aarch64) rid=linux-arm64 ;; *) exit 1 ;; esac \
 && dotnet publish src/Amql.Cli/Amql.Cli.csproj -c Release -r $rid --self-contained true \
      -p:PublishSingleFile=false -o /app -nologo \
 && dotnet publish src/Amql.Server/Amql.Server.csproj -c Release -r $rid --self-contained true \
      -p:PublishSingleFile=false -o /app -nologo \
 && rm -f /app/amql_cuda.dll /app/amql_hip.dll /app/amql_micro.dll \
 && cp native/amql_cuda/bin/libamql_cuda.so native/amql_micro/bin/libamql_micro.so /app/

# ── Runtime ──────────────────────────────────────────────────────────
FROM nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU}
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates libicu74 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 amql \
 && mkdir -p /models /data && chown amql:amql /models /data
COPY --from=server /app /opt/amql
USER amql
WORKDIR /data
EXPOSE 8000
VOLUME ["/models", "/data"]
ENV AMQL_PROVISION_DIR=/models
ENTRYPOINT ["/opt/amql/amql-server", "--urls", "http://0.0.0.0:8000"]
# The description is shown on the package's page: at most 512 characters (GitHub's limit), on one line. container.yml
# reads these two lines for the multi-arch manifest's annotations. The guide itself is docs/docker.md.
LABEL org.opencontainers.image.description='AMQL inference and training server for NVIDIA GPUs, with OpenAI-compatible endpoints. Serves one or more models from a folder, an image of your own or a download on first start. Guide: https://github.com/simonsoanes/AMQL/blob/main/docs/docker.md'
LABEL org.opencontainers.image.documentation='https://github.com/simonsoanes/AMQL/blob/main/docs/docker.md'
# No default command: with AMQL_PROVISION_URL set the server provisions and starts; without, give --model or --help.
CMD []
