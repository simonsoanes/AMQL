#!/usr/bin/env bash
# The local path must not change under tensor parallelism: run the same decode
# benchmarks with a build from before the change and one from after, and compare.
#   scripts/tp-local-path-check.sh <bin-dir> <label> [containers...]
# Writes <label>-<container>-{single,batch,profile}.txt in $OUT (default: .).
# Compare: identical checksums; tok/s within run-to-run noise; the per-step
# profile listing the same calls with the same times to noise.
set -euo pipefail
BIN="$1"; LABEL="$2"; shift 2
OUT="${OUT:-.}"
CONTAINERS=("$@")
if [ ${#CONTAINERS[@]} -eq 0 ]; then
  CONTAINERS=(D:/Dev/AMQL/containers/qwen3.5-0.8b D:/Dev/AMQL/containers/qwen3.5-4b)
fi
if tasklist | grep -qi icarus; then
  echo "Icarus is running: no GPU runs" >&2
  exit 2
fi
for c in "${CONTAINERS[@]}"; do
  name=$(basename "$c")
  cmd //c "start /low /b /wait $BIN/amql-cli.exe bench $c --prompt-tokens 64 --steps 256 --repeat 5" > "$OUT/$LABEL-$name-single.txt" 2>&1
  sleep 20
  cmd //c "start /low /b /wait $BIN/amql-cli.exe bench $c --prompt-tokens 64 --steps 256 --batch 8" > "$OUT/$LABEL-$name-batch.txt" 2>&1
  sleep 20
  cmd //c "start /low /b /wait $BIN/amql-cli.exe bench $c --prompt-tokens 64 --steps 64 --repeat 1 --profile" > "$OUT/$LABEL-$name-profile.txt" 2>&1
  sleep 20
done
