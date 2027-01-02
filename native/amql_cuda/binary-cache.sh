#!/usr/bin/env bash
# binary-cache.sh — prebuilt native binary cache for libamql_cuda / libamql_hip (Linux).
# The same layout and source hash as binary-cache.ps1 (read that for the details):
#
#   <root>/<os-cpu-backend-version-arch>/<sha256 of sources>/amql_<backend>.zip
#
# Usage: binary-cache.sh fetch|upload|key cuda|hip <arch> [version]
#   fetch   download into bin/ if present; exit 0 hit, 2 miss
#   upload  zip bin/libamql_<backend>.so into the share if it is mounted; never fails
#   key     print target/hash
#
# Where it fetches from and uploads to (any user can override either):
#   AMQL_CACHE_SOURCE  fetch root: an http(s) URL, a file:// URL or a plain path,
#                      e.g. a shared mount. Default https://static.nullify.net/AMQL
#   AMQL_CACHE_DEST    upload root: any writable path, e.g. a shared mount or a
#                      mount of \\hel-web1.nullify.net\Sites\static.nullify.net\AMQL.
#                      No default on Linux (unset or "none": no upload).
# A cluster sharing one folder sets both to that path.
# AMQL_CACHE=0 turns the cache off.

set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
action="${1:-key}"; backend="${2:-cuda}"; arch="${3:-}"; version="${4:-}"
tag="[amql-$backend-cache]"

if [ "${AMQL_CACHE:-1}" = "0" ] && [ "$action" != key ]; then echo "$tag AMQL_CACHE=0: off"; exit 2; fi
miss() { echo "$tag $1"; [ "$action" = fetch ] && exit 2; exit 0; }

# Keep in step with the build lines (and $Sources in binary-cache.ps1).
sources="amql_cuda.cu amql_depth.cu amql_engine.cu amql_graph.cu amql_hyper.cu amql_moe.cu amql_sparse.cu amql_train.cu amql_vision.cu amql_audio.cu amql_speech.cu amql_memory.cu amql_block_draft.cu amql_lora_train.cu amql_gdn.cu amql_streams.cu amql_branch.cu amql_window_memory.cu amql_ffn.cu amql_passes.cu amql_block_attention.cu amql_teacher.cu amql_engine.h amql_gpu.h amql_image.cuh amql_image_decoder.cuh"

source_hash() {
    local f
    for f in $(printf '%s\n' $sources | LC_ALL=C sort); do
        printf '%s  %s\n' "$(sed 's/\r$//' "$here/$f" | sha256sum | cut -d' ' -f1)" "$f"
    done | sha256sum | cut -d' ' -f1
}

if [ -z "$version" ]; then
    if [ "$backend" = cuda ]; then
        version="$("${CUDA_ROOT:-/usr/local/cuda}/bin/nvcc" --version 2>/dev/null | grep -o 'release [0-9]*\.[0-9]*' | cut -d' ' -f2)"
    else
        version="$("${ROCM_PATH:-/opt/rocm}/bin/hipconfig" --version 2>/dev/null | grep -o '^[0-9]*\.[0-9]*')"
    fi
fi
[ -n "$version" ] || miss "cannot tell the $backend toolkit version"
[ -n "$arch" ] || miss "no arch given"
case "$(uname -m)" in aarch64|arm64) cpu=arm64 ;; *) cpu=x64 ;; esac
arch_key="$(printf '%s\n' ${arch//[;,]/ } | LC_ALL=C sort -u | paste -sd+ -)"
target="$(echo "linux-$cpu-$backend$version-$arch_key" | tr 'A-Z' 'a-z')"
hash="$(source_hash)"
lib="libamql_$backend.so"; zip="amql_$backend.zip"
rel="$target/$hash/$zip"
src_root="${AMQL_CACHE_SOURCE:-https://static.nullify.net/AMQL}"; src_root="${src_root%/}"
case "$src_root" in file://*) src_root="${src_root#file://}" ;; esac

unzip_one() { python3 -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$1" "$2"; }
zip_one()   { python3 -c 'import sys,zipfile,os; z=zipfile.ZipFile(sys.argv[1],"w",zipfile.ZIP_DEFLATED); z.write(sys.argv[2],os.path.basename(sys.argv[2])); z.close()' "$1" "$2"; }

case "$action" in
key) echo "$target/$hash" ;;
fetch)
    tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
    case "$src_root" in
    http://*|https://*) curl -fsSL --max-time 300 -o "$tmp/$zip" "$src_root/$rel" 2>/dev/null ;;
    *) cp "$src_root/$rel" "$tmp/$zip" 2>/dev/null ;;
    esac || { echo "$tag no prebuilt binary at $src_root/$rel: building"; exit 2; }
    unzip_one "$tmp/$zip" "$tmp/x" || { echo "$tag bad zip: building"; exit 2; }
    [ -f "$tmp/x/$lib" ] || { echo "$tag $zip has no $lib: building"; exit 2; }
    mkdir -p "$here/bin"; cp "$tmp/x/$lib" "$here/bin/$lib"
    echo "$tag fetched prebuilt $lib from $src_root/$rel"
    ;;
upload)
    [ -f "$here/bin/$lib" ] || miss "no bin/$lib to upload"
    share="${AMQL_CACHE_DEST:-}"; share="${share%/}"
    { [ -n "$share" ] && [ "$share" != none ]; } || miss "AMQL_CACHE_DEST not set: not uploading"
    [ -d "$share" ] || miss "$share not reachable: not uploading"
    dest="$share/$rel"
    if [ -f "$dest" ] && [ "${AMQL_CACHE_FORCE:-0}" != 1 ]; then echo "$tag already on the server: $rel"; exit 0; fi
    tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
    if zip_one "$tmp/$zip" "$here/bin/$lib" && mkdir -p "$(dirname "$dest")" \
        && cp "$tmp/$zip" "$dest.partial" && mv -f "$dest.partial" "$dest"; then
        echo "$tag uploaded $dest"
    else
        echo "$tag upload failed"
    fi
    ;;
*) echo "usage: $0 fetch|upload|key cuda|hip <arch> [version]" >&2; exit 1 ;;
esac
exit 0
