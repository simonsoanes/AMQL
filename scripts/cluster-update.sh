#!/usr/bin/env bash
# Trigger a rolling self-update of an AMQL cluster (docs/cluster-update.md).
#
# The coordinator fetches and compiles the latest code into a staging folder on the
# shared mount, updates the other nodes first (one at a time, waiting for each to come
# back on the new build), then drains and replaces itself last.
#
#   scripts/cluster-update.sh [--ref main] [--stage <dir>] [--drain 10]
#                             [--nodes "http://<node>:8010 ..."] [--coord http://<coordinator>:8010]
#                             [--repo <dir>] [--config <file>] [--prep-only]
#
# The cluster's own addresses and paths are not kept in the repository. They are read
# from a local settings file (see scripts/cluster-update.env.example), the first found of:
#   --config <file>, $AMQL_CLUSTER_CONFIG, scripts/cluster-update.local.env (gitignored),
#   ~/.config/amql/cluster-update.env
# Options on the command line override the file.
set -euo pipefail

CONFIG="${AMQL_CLUSTER_CONFIG:-}"
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  if [ "${args[$i]}" = "--config" ]; then CONFIG="${args[$((i + 1))]:-}"; fi
done
if [ -z "$CONFIG" ]; then
  for c in "$(dirname "$0")/cluster-update.local.env" "$HOME/.config/amql/cluster-update.env"; do
    if [ -f "$c" ]; then CONFIG="$c"; break; fi
  done
fi
if [ -n "$CONFIG" ]; then
  [ -f "$CONFIG" ] || { echo "settings file '$CONFIG' not found" >&2; exit 2; }
  # shellcheck disable=SC1090
  . "$CONFIG"
fi

REF="${AMQL_UPDATE_REF:-main}"
STAGE="${AMQL_UPDATE_STAGE:-}"
DRAIN="${AMQL_UPDATE_DRAIN:-10}"
NODES="${AMQL_UPDATE_NODES:-}"
COORD="${AMQL_UPDATE_COORD:-http://127.0.0.1:8010}"
REPO="${AMQL_REPO_DIR:-$HOME/AMQL}"
DOTNET="${AMQL_DOTNET:-$HOME/.dotnet/dotnet}"
KEY_FILE="${AMQL_UPDATE_KEY_FILE:-}"
MODE="full"

while [ $# -gt 0 ]; do
  case "$1" in
    --ref) REF="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --drain) DRAIN="$2"; shift 2 ;;
    --nodes) NODES="$2"; shift 2 ;;
    --coord) COORD="$2"; shift 2 ;;
    --repo) REPO="$2"; shift 2 ;;
    --config) shift 2 ;;
    --prep-only) MODE="prep"; shift ;;
    *) echo "unknown option '$1'" >&2; exit 2 ;;
  esac
done

if [ -z "$STAGE" ]; then
  echo "no stage folder: pass --stage or set AMQL_UPDATE_STAGE in the settings file" >&2; exit 2
fi
if [ -n "${AMQL_API_KEY:-}" ]; then
  KEY="$AMQL_API_KEY"
elif [ -n "$KEY_FILE" ]; then
  KEY="$(cat "$KEY_FILE")"
else
  echo "no API key: set AMQL_API_KEY or AMQL_UPDATE_KEY_FILE" >&2; exit 2
fi

# CUDA build cache, reused across updates whose native tree is unchanged (normally a
# folder on the shared mount). The server's prep inherits these.
if [ -n "${AMQL_CACHE_DEST:-}" ]; then
  export AMQL_CACHE_SOURCE="${AMQL_CACHE_SOURCE:-$AMQL_CACHE_DEST}"
  export AMQL_CACHE_DEST
  mkdir -p "$AMQL_CACHE_DEST"
fi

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
