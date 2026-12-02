#!/usr/bin/env bash
# install-linux.sh — installs AMQL as a systemd service: amql-manager's supervisor, which
# runs the current version's manager and applies updates.
#
#   sudo scripts/service/install-linux.sh <amql-<version>-<rid>.tar.gz | published folder>
#
# Environment: ROOT (default /opt/amql), URLS (default http://127.0.0.1:8100), API_KEY
# (generated if unset), SERVICE (default amql), USER_NAME (default amql).
#
# Clusters (docs/manager.md, "Clusters"): CLUSTER_LISTEN=ip:port opens this host's cluster port.
# The key comes from CLUSTER_KEY_FILE (its first line), or is asked for without echo; it is written
# to $ROOT/cluster.key, mode 600, owned by the service user, and never printed or logged.
# CLUSTER_CAPACITY (e.g. 12GiB) is what this host gives a cluster that names none. The firewall
# rule the port needs is printed; ADD_FIREWALL_RULE=1 adds it (ufw or firewalld).
#
#   $ROOT/versions/<version>/   this install
#   $ROOT/current               the version run
#   $ROOT/supervisor/           the service's own copy of amql-manager (never replaced by an update)
#   $ROOT/manager.json          the manager's config (written once; add models to it)
#   $ROOT/data/                 logs, job output, which models were running
set -euo pipefail

SOURCE="${1:?give a release archive (amql-<version>-<rid>.tar.gz) or a published folder}"
ROOT="${ROOT:-/opt/amql}"
URLS="${URLS:-http://127.0.0.1:8100}"
SERVICE="${SERVICE:-amql}"
USER_NAME="${USER_NAME:-amql}"
CLUSTER_LISTEN="${CLUSTER_LISTEN:-}"
CLUSTER_KEY_FILE="${CLUSTER_KEY_FILE:-}"
CLUSTER_CAPACITY="${CLUSTER_CAPACITY:-}"
ADD_FIREWALL_RULE="${ADD_FIREWALL_RULE:-0}"
[ "$(id -u)" -eq 0 ] || { echo "run as root (it creates a user and a systemd unit)" >&2; exit 1; }
CLUSTER_PORT=""
if [ -n "$CLUSTER_LISTEN" ]; then
    CLUSTER_PORT="${CLUSTER_LISTEN##*:}"
    case "$CLUSTER_PORT" in
        ''|*[!0-9]*) echo "CLUSTER_LISTEN needs ip:port (e.g. 0.0.0.0:7100), not '$CLUSTER_LISTEN'" >&2; exit 1 ;;
    esac
    [ "$CLUSTER_PORT" -gt 0 ] && [ "$CLUSTER_PORT" -lt 65536 ] || { echo "CLUSTER_LISTEN: port out of range" >&2; exit 1; }
fi

work=""
if [ -f "$SOURCE" ]; then
    work="$(mktemp -d)"
    tar -xzf "$SOURCE" -C "$work"
    SOURCE="$work"
    [ "$(ls -A "$work" | wc -l)" -eq 1 ] && [ -d "$work/$(ls -A "$work")" ] && SOURCE="$work/$(ls -A "$work")"
fi
for exe in amql-manager amql-server amql-cli; do
    [ -f "$SOURCE/$exe" ] || { echo "$exe is not in $SOURCE" >&2; exit 1; }
    chmod +x "$SOURCE/$exe"
done
VERSION="$("$SOURCE/amql-manager" version | tr -d '[:space:]')"

id -u "$USER_NAME" >/dev/null 2>&1 || useradd --system --home-dir "$ROOT" --shell /usr/sbin/nologin "$USER_NAME"
# The GPU device nodes belong to the video/render groups on most distributions.
for g in video render; do getent group "$g" >/dev/null && usermod -aG "$g" "$USER_NAME"; done

mkdir -p "$ROOT/versions" "$ROOT/data" "$ROOT/containers"
rm -rf "$ROOT/versions/$VERSION"
cp -a "$SOURCE" "$ROOT/versions/$VERSION"
systemctl stop "$SERVICE" 2>/dev/null || true
rm -rf "$ROOT/supervisor"
cp -a "$SOURCE" "$ROOT/supervisor"
[ -f "$ROOT/current" ] && cp "$ROOT/current" "$ROOT/previous"
printf '%s' "$VERSION" > "$ROOT/current"

print_key=0
if [ ! -f "$ROOT/manager.json" ]; then
    if [ -z "${API_KEY:-}" ]; then
        API_KEY="amql-$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')"
        print_key=1
    fi
    cat > "$ROOT/manager.json" <<EOF
{
  "urls": "$URLS",
  "api_key": "$API_KEY",
  "containers_dir": "$ROOT/containers",
  "models": [],
  "update": { "enabled": true, "auto_apply": true, "interval_hours": 24 }
}
EOF
fi
if [ -n "$CLUSTER_LISTEN" ]; then
    # The key: written mode 600 (created that way, so it is never readable by others even for a moment).
    key_path="$ROOT/cluster.key"
    key=""
    if [ -n "$CLUSTER_KEY_FILE" ]; then
        IFS= read -r key < "$CLUSTER_KEY_FILE" || true
    elif [ ! -f "$key_path" ]; then
        [ -t 0 ] || { echo "CLUSTER_LISTEN needs the cluster key: CLUSTER_KEY_FILE, or run interactively to be asked" >&2; exit 1; }
        IFS= read -r -s -p "Cluster key (every node of a cluster holds the same one): " key; echo
    fi
    if [ -n "$key" ] || [ -n "$CLUSTER_KEY_FILE" ]; then
        [ -n "$key" ] || { echo "the cluster key is empty" >&2; exit 1; }
        ( umask 077; printf '%s\n' "$key" > "$key_path" )
    fi
    unset key
    cluster_block="{ \"listen\": \"$CLUSTER_LISTEN\", \"key_file\": \"$key_path\"$( [ -n "$CLUSTER_CAPACITY" ] && printf ', "capacity": "%s"' "$CLUSTER_CAPACITY" ) }"
    if command -v jq >/dev/null 2>&1 && jq -e . "$ROOT/manager.json" >/dev/null 2>&1; then
        tmp="$(mktemp "$ROOT/manager.json.XXXXXX")"
        jq --argjson c "$cluster_block" '.cluster = ((.cluster // {}) * $c | del(.key_env))' "$ROOT/manager.json" > "$tmp"
        chmod 600 "$tmp"
        mv "$tmp" "$ROOT/manager.json"
    elif ! grep -q '"cluster"' "$ROOT/manager.json"; then
        # No jq (or comments in the file): the block goes in after the opening brace.
        tmp="$(mktemp "$ROOT/manager.json.XXXXXX")"
        awk -v block="  \"cluster\": $cluster_block," 'NR==1 && /^\{/ { print; print block; next } { print }' "$ROOT/manager.json" > "$tmp"
        chmod 600 "$tmp"
        mv "$tmp" "$ROOT/manager.json"
    else
        echo "manager.json has a \"cluster\" section already and jq is not here to update it: set it to $cluster_block" >&2
    fi
fi

chown -R "$USER_NAME:$USER_NAME" "$ROOT"
chmod 600 "$ROOT/manager.json"
[ -f "$ROOT/cluster.key" ] && chmod 600 "$ROOT/cluster.key"

if [ -n "$CLUSTER_LISTEN" ]; then
    if [ "$ADD_FIREWALL_RULE" = "1" ]; then
        if command -v ufw >/dev/null 2>&1; then
            ufw allow "$CLUSTER_PORT/tcp" >/dev/null && echo "Firewall: ufw allows TCP $CLUSTER_PORT."
        elif command -v firewall-cmd >/dev/null 2>&1; then
            firewall-cmd --permanent --add-port="$CLUSTER_PORT/tcp" >/dev/null && firewall-cmd --reload >/dev/null &&
                echo "Firewall: firewalld allows TCP $CLUSTER_PORT."
        else
            echo "Firewall: neither ufw nor firewalld is here; allow inbound TCP $CLUSTER_PORT yourself." >&2
        fi
    else
        echo "The cluster port needs inbound TCP $CLUSTER_PORT (not added; rerun with ADD_FIREWALL_RULE=1, or run one of):"
        echo "  ufw allow $CLUSTER_PORT/tcp"
        echo "  firewall-cmd --permanent --add-port=$CLUSTER_PORT/tcp && firewall-cmd --reload"
    fi
fi

cat > "/etc/systemd/system/$SERVICE.service" <<EOF
[Unit]
Description=AMQL inference and model management (amql-manager)
After=network-online.target
Wants=network-online.target

[Service]
Type=notify
User=$USER_NAME
Group=$USER_NAME
WorkingDirectory=$ROOT
Environment=AMQL_ROOT=$ROOT
ExecStart=$ROOT/supervisor/amql-manager supervise --root $ROOT
Restart=always
RestartSec=5
TimeoutStopSec=60
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now "$SERVICE"
[ -n "$work" ] && rm -rf "$work"

echo "AMQL $VERSION installed in $ROOT and running as the '$SERVICE' service (journalctl -u $SERVICE)."
echo "Management API: $URLS (see docs/manager.md). Add models in $ROOT/manager.json, then systemctl restart $SERVICE."
[ "$print_key" -eq 1 ] && echo "API key (shown once, also in $ROOT/manager.json): $API_KEY"
[ -n "$CLUSTER_LISTEN" ] && echo "Cluster: this host listens on $CLUSTER_LISTEN; its key is in $ROOT/cluster.key (mode 600, $USER_NAME only)."
exit 0
