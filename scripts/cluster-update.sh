#!/usr/bin/env bash
# Trigger a rolling self-update of the AMQL cluster (docs/cluster-update.md).
#
# The coordinator (this machine, gx10-4385) fetches and compiles the latest code into a
# staging folder on the shared NAS, updates the other nodes first (one at a time, waiting
# for each to come back on the new build), then drains and replaces itself last.
#
#   scripts/cluster-update.sh [--ref main] [--stage /mnt/cluster/amql-new] [--drain 10]
#                             [--nodes "http://198.18.1.96:8010"] [--prep-only]
#
# With no --nodes, only this server updates itself. The API key is read from
# test-secret.txt beside the deployed server (or AMQL_API_KEY).
set -euo pipefail

REF="main"
STAGE="/mnt/cluster/amql-new"
DRAIN="10"
NODES="http://198.18.1.96:8010"
COORD="http://198.18.1.102:8010"
REPO="${AMQL_REPO_DIR:-$HOME/AMQL}"
DOTNET="${AMQL_DOTNET:-$HOME/.dotnet/dotnet}"
MODE="full"

while [ $# -gt 0 ]; do
  case "$1" in
    --ref) REF="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --drain) DRAIN="$2"; shift 2 ;;
    --nodes) NODES="$2"; shift 2 ;;
    --coord) COORD="$2"; shift 2 ;;
    --repo) REPO="$2"; shift 2 ;;
    --prep-only) MODE="prep"; shift ;;
    *) echo "unknown option '$1'" >&2; exit 2 ;;
  esac
done

KEY="${AMQL_API_KEY:-$(cat /mnt/cluster/amql/test-secret.txt)}"

# CUDA build cache on the shared cluster mount (reused across updates whose native
# tree is unchanged). The server's prep inherits these; build-cuda.sh defaults here too.
export AMQL_CACHE_SOURCE="${AMQL_CACHE_SOURCE:-/mnt/cluster/AMQL-cache}"
export AMQL_CACHE_DEST="${AMQL_CACHE_DEST:-/mnt/cluster/AMQL-cache}"
mkdir -p "$AMQL_CACHE_DEST"

# Build the nodes JSON array from the space-separated list.
NODES_JSON=$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1].split()))' "$NODES")

BODY=$(python3 -c '
import json, sys
mode, ref, repo, stage, drain, dotnet, nodes = sys.argv[1:8]
print(json.dumps({"mode": mode, "ref": ref, "repo": repo, "stage": stage,
                  "drain_minutes": float(drain), "dotnet": dotnet, "nodes": json.loads(nodes)}))
' "$MODE" "$REF" "$REPO" "$STAGE" "$DRAIN" "$DOTNET" "$NODES_JSON")

echo "Triggering $MODE update on $COORD (ref=$REF, stage=$STAGE, nodes=$NODES)"
curl -s -X POST "$COORD/amql/update" \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d "$BODY" | python3 -m json.tool

echo
echo "Watch progress with:"
echo "  curl -s $COORD/amql/update -H \"Authorization: Bearer \$KEY\" | python3 -m json.tool"
