#!/usr/bin/env bash
# install-server-linux.sh — installs amql-server on its own as a systemd service, for a host that
# serves models without amql-manager (an inference node, a cluster node). For managed models,
# updates from releases and jobs, use install-linux.sh (amql-manager) instead; not both on one port.
#
#   sudo scripts/service/install-server-linux.sh <amql-<version>-<rid>.tar.gz | published folder>
#   sudo scripts/service/install-server-linux.sh --uninstall        # PURGE=1 also removes data and settings
#
# Run it again with a newer archive to upgrade: the binaries are replaced (the old ones kept in
# $ROOT/bin.previous), the settings and data are kept.
#
# Environment:
#   ROOT          the binaries (default /opt/amql-server; $ROOT/bin)
#   DATA          containers, state, training runs (default /var/lib/amql-server)
#   CONFIG_DIR    the settings file amql-server.env (default /etc/amql-server)
#   SERVICE       the unit's name (default amql-server)
#   USER_NAME     the service user (default amql; added to video and render for the GPU)
#   URLS          where it listens (default http://127.0.0.1:8000)
#   API_KEY       the key clients send (generated on first install and shown once; API_KEY=none: no key)
#   MODELS        containers served from the start, space-separated [id=]<dir> (the service user must
#                 be able to read them); without any the server starts empty and models are added
#                 with PUT /v1/models/{id}, which the state file keeps across restarts
#   SERVER_ARGS   any other amql-server arguments (amql-server --help), e.g. "--gpu-memory 20 --kv-disk"
#   START_TIMEOUT how long systemd waits for it to listen (default 30min: big models load first)
# MODELS and SERVER_ARGS are written on first install, and replace the old ones when given on a rerun.
# No spaces inside one path or argument: systemd splits them on spaces.
#
# Clusters (docs/server.md, "This host as a node"): CLUSTER_LISTEN=ip:port opens this host's cluster
# port. The key comes from CLUSTER_KEY_FILE (its first line), or is asked for without echo; it goes in
# the settings file (mode 600, root only: systemd reads it before dropping to the service user) and
# is never printed. CLUSTER_CAPACITY (GB) is what this host gives a cluster that names none. The
# firewall rule the port needs is printed; ADD_FIREWALL_RULE=1 adds it (ufw or firewalld).
#
#   $ROOT/bin/                    amql-server and its libraries (the whole release folder)
#   $CONFIG_DIR/amql-server.env   the settings (written once; edit, then systemctl restart $SERVICE)
#   $DATA/containers/             the model store (/amql/containers)
#   $DATA/state.json              models added and loaded at run time, applied at the next start
#   $DATA/containers/.train-runs/ training runs (/amql/training)
set -euo pipefail

ROOT="${ROOT:-/opt/amql-server}"
DATA="${DATA:-/var/lib/amql-server}"
CONFIG_DIR="${CONFIG_DIR:-/etc/amql-server}"
SERVICE="${SERVICE:-amql-server}"
USER_NAME="${USER_NAME:-amql}"
START_TIMEOUT="${START_TIMEOUT:-30min}"
CLUSTER_LISTEN="${CLUSTER_LISTEN:-}"
CLUSTER_KEY_FILE="${CLUSTER_KEY_FILE:-}"
CLUSTER_CAPACITY="${CLUSTER_CAPACITY:-}"
ADD_FIREWALL_RULE="${ADD_FIREWALL_RULE:-0}"
ENV_FILE="$CONFIG_DIR/amql-server.env"
UNIT="/etc/systemd/system/$SERVICE.service"

[ "$(id -u)" -eq 0 ] || { echo "run as root (it creates a user and a systemd unit)" >&2; exit 1; }
command -v systemctl >/dev/null 2>&1 || { echo "systemctl is not here: this host does not run systemd" >&2; exit 1; }

if [ "${1:-}" = "--uninstall" ]; then
    systemctl disable --now "$SERVICE" 2>/dev/null || true
    rm -f "$UNIT"
    systemctl daemon-reload
    rm -rf "$ROOT"
    # The builds self-updates copied in go with the binaries; the link to them too.
    rm -rf "$DATA/builds" "$DATA/current" "$DATA/current.new"
    if [ "${PURGE:-0}" = "1" ]; then
        rm -rf "$DATA" "$CONFIG_DIR"
        echo "Removed the '$SERVICE' service, $ROOT, $DATA and $CONFIG_DIR (the user '$USER_NAME' is kept)."
    else
        echo "Removed the '$SERVICE' service and $ROOT; kept $DATA and $CONFIG_DIR (PURGE=1 removes them)."
    fi
    exit 0
fi

SOURCE="${1:?give a release archive (amql-<version>-<rid>.tar.gz) or a published folder, or --uninstall}"

CLUSTER_PORT=""
if [ -n "$CLUSTER_LISTEN" ]; then
    CLUSTER_PORT="${CLUSTER_LISTEN##*:}"
    case "$CLUSTER_PORT" in
        ''|*[!0-9]*) echo "CLUSTER_LISTEN needs ip:port (e.g. 0.0.0.0:7100), not '$CLUSTER_LISTEN'" >&2; exit 1 ;;
    esac
    [ "$CLUSTER_PORT" -gt 0 ] && [ "$CLUSTER_PORT" -lt 65536 ] || { echo "CLUSTER_LISTEN: port out of range" >&2; exit 1; }
fi
case "$CLUSTER_CAPACITY" in
    ''|*[!0-9.]*) [ -z "$CLUSTER_CAPACITY" ] || { echo "CLUSTER_CAPACITY is a number of GB, not '$CLUSTER_CAPACITY'" >&2; exit 1; } ;;
esac

work=""
cleanup() { if [ -n "$work" ]; then rm -rf "$work"; fi; }
trap cleanup EXIT
if [ -f "$SOURCE" ]; then
    work="$(mktemp -d)"
    tar -xzf "$SOURCE" -C "$work"
    SOURCE="$work"
    [ "$(ls -A "$work" | wc -l)" -eq 1 ] && [ -d "$work/$(ls -A "$work")" ] && SOURCE="$work/$(ls -A "$work")"
fi
[ -d "$SOURCE" ] || { echo "$SOURCE is neither an archive nor a folder" >&2; exit 1; }
[ -f "$SOURCE/amql-server" ] || { echo "amql-server is not in $SOURCE" >&2; exit 1; }
# Windows' tar writes 0644: the executables get their execute bit here.
for exe in amql-server amql-cli amql-manager amql-gui; do
    [ -f "$SOURCE/$exe" ] && chmod 755 "$SOURCE/$exe"
done
ls "$SOURCE"/libamql_*.so >/dev/null 2>&1 ||
    echo "note: no libamql_cuda.so / libamql_hip.so in $SOURCE: the server runs on the CPU (native/amql_cuda/build-cuda.sh)" >&2

# ── user ────────────────────────────────────────────────────────────────────
id -u "$USER_NAME" >/dev/null 2>&1 || useradd --system --home-dir "$DATA" --shell /usr/sbin/nologin "$USER_NAME"
# The GPU device nodes belong to the video/render groups on most distributions.
for g in video render; do getent group "$g" >/dev/null && usermod -aG "$g" "$USER_NAME"; done

# ── binaries ────────────────────────────────────────────────────────────────
systemctl stop "$SERVICE" 2>/dev/null || true
mkdir -p "$ROOT"
rm -rf "$ROOT/bin.new"
# Not -a: from a network share (CIFS, NFS) preserving ACLs and owners fails and
# cp exits non-zero. Plain -R keeps the files, modes and symlinks; root owns them below.
cp -R "$SOURCE" "$ROOT/bin.new"
chown -R root:root "$ROOT/bin.new"
chmod -R go-w "$ROOT/bin.new"
if [ -d "$ROOT/bin" ]; then
    rm -rf "$ROOT/bin.previous"
    mv "$ROOT/bin" "$ROOT/bin.previous"
fi
mv "$ROOT/bin.new" "$ROOT/bin"

# ── data ────────────────────────────────────────────────────────────────────
mkdir -p "$DATA/containers" "$DATA/builds"
chown "$USER_NAME:$USER_NAME" "$DATA" "$DATA/containers" "$DATA/builds"
chmod 750 "$DATA"
# The service starts the server through $DATA/current, a link the service user owns. Installing points
# it at $ROOT/bin; a self-update (POST /amql/update) copies its build into $DATA/builds and, once the new
# server serves, points the link there, so a restart or a reboot keeps the update. Installing again
# (a release, or a rerun) points it back at $ROOT/bin.
ln -sfn "$ROOT/bin" "$DATA/current.new"
mv -Tf "$DATA/current.new" "$DATA/current"
chown -h "$USER_NAME:$USER_NAME" "$DATA/current"

# ── settings ────────────────────────────────────────────────────────────────
# Values are written in single quotes (systemd takes them literally); a value holding one is refused
# here, in this shell (quote runs in subshells, where exit would not stop the install).
check_value() {
    case "$2" in *"'"*|*$'\n'*) echo "$1 may not hold a single quote or a line break" >&2; exit 1 ;; esac
}
for v in URLS API_KEY MODELS SERVER_ARGS CLUSTER_LISTEN; do check_value "$v" "${!v:-}"; done
quote() { printf "'%s'" "$1"; }
# Sets NAME in the settings file, replacing its line (commented out or not) or adding one.
set_var() {
    local name="$1" line
    line="$name=$(quote "$2")"
    local tmp
    tmp="$(mktemp "$CONFIG_DIR/.amql-server.env.XXXXXX")"
    awk -v name="$name" -v line="$line" '
        !done && ($0 ~ "^" name "=" || $0 ~ "^# *" name "=") { print line; done = 1; next }
        { print }
        END { if (!done) print line }' "$ENV_FILE" > "$tmp"
    chmod 600 "$tmp"
    mv "$tmp" "$ENV_FILE"
}
model_args() {
    local out="" m
    for m in ${MODELS:-}; do out="$out --model $m"; done
    [ -n "${SERVER_ARGS:-}" ] && out="$out $SERVER_ARGS"
    printf '%s' "${out# }"
}

mkdir -p "$CONFIG_DIR"
chmod 755 "$CONFIG_DIR"
print_key=0
if [ ! -f "$ENV_FILE" ]; then
    if [ -z "${API_KEY:-}" ]; then
        API_KEY="amql-$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')"
        print_key=1
    fi
    ( umask 077; cat > "$ENV_FILE" <<EOF
# amql-server settings, read by systemd for the '$SERVICE' service (amql-server --help has them all).
# Edit, then: systemctl restart $SERVICE
# Values in single quotes are taken literally; AMQL_SERVER_ARGS and AMQL_CLUSTER_ARGS are split on spaces.

# Where it listens.
AMQL_URLS=$(quote "${URLS:-http://127.0.0.1:8000}")

# The key clients send (Authorization: Bearer …). Comment it out to serve without one: then only this
# machine may add or remove models.
AMQL_API_KEY=$(quote "$API_KEY")

# The models served from the start and any other arguments, e.g.
#   --model qwen=/srv/models/qwen3.5-4b --gpu-memory 20 --kv-disk
AMQL_SERVER_ARGS=$(quote "$(model_args)")

# This host as a cluster node: --cluster-listen ip:port [--cluster-capacity GB], and the key a coordinator
# must prove (with no key, joins are refused).
AMQL_CLUSTER_ARGS=''
# AMQL_CLUSTER_KEY=''

# Self-updates (POST /amql/update, docs/cluster-update.md): the checkout to build from, and the folder
# new builds are staged in when a request names none. Every node of a cluster must read the stage, so
# on a cluster give a shared mount.
# AMQL_REPO_DIR=''
# AMQL_UPDATE_STAGE_ROOT=''
EOF
    )
    [ "$API_KEY" = "none" ] && sed -i 's/^AMQL_API_KEY=/# AMQL_API_KEY=/' "$ENV_FILE"
else
    [ -n "${URLS:-}" ] && set_var AMQL_URLS "$URLS"
    if [ -n "${API_KEY:-}" ]; then
        if [ "$API_KEY" = "none" ]; then sed -i 's/^AMQL_API_KEY=/# AMQL_API_KEY=/' "$ENV_FILE"
        else set_var AMQL_API_KEY "$API_KEY"; fi
    fi
    if [ -n "${MODELS:-}" ] || [ -n "${SERVER_ARGS:-}" ]; then set_var AMQL_SERVER_ARGS "$(model_args)"; fi
fi

if [ -n "$CLUSTER_LISTEN" ]; then
    set_var AMQL_CLUSTER_ARGS "--cluster-listen $CLUSTER_LISTEN${CLUSTER_CAPACITY:+ --cluster-capacity $CLUSTER_CAPACITY}"
    key=""
    if [ -n "$CLUSTER_KEY_FILE" ]; then
        IFS= read -r key < "$CLUSTER_KEY_FILE" || true
        [ -n "$key" ] || { echo "the cluster key in $CLUSTER_KEY_FILE is empty" >&2; exit 1; }
    elif ! grep -q '^AMQL_CLUSTER_KEY=' "$ENV_FILE"; then
        [ -t 0 ] || { echo "CLUSTER_LISTEN needs the cluster key: CLUSTER_KEY_FILE, or run interactively to be asked" >&2; exit 1; }
        IFS= read -r -s -p "Cluster key (every node of a cluster holds the same one): " key; echo
        [ -n "$key" ] || { echo "the cluster key is empty" >&2; exit 1; }
    fi
    check_value "the cluster key" "$key"
    [ -n "$key" ] && set_var AMQL_CLUSTER_KEY "$key"
    unset key
fi
chown root:root "$ENV_FILE"
chmod 600 "$ENV_FILE"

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

# ── unit ────────────────────────────────────────────────────────────────────
# Type=notify: amql-server says READY=1 once it listens. A self-update (POST /amql/update) hands the
# service to its successor with MAINPID=, which NotifyAccess=main accepts from the current main process
# only; the old process's STOPPING=1 is then ignored and the service stays up. The new server points
# $DATA/current at its own build once it serves (AMQL_CURRENT_LINK), so a later restart runs it too.
cat > "$UNIT" <<EOF
[Unit]
Description=AMQL inference server (amql-server)
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
Type=notify
NotifyAccess=main
User=$USER_NAME
Group=$USER_NAME
EnvironmentFile=$ENV_FILE
Environment=AMQL_MODEL_STORE=$DATA/containers
Environment=AMQL_CURRENT_LINK=$DATA/current
Environment=DOTNET_CLI_TELEMETRY_OPTOUT=1
WorkingDirectory=$DATA
ExecStart=$DATA/current/amql-server --urls \${AMQL_URLS} --state $DATA/state.json --model-store $DATA/containers \$AMQL_SERVER_ARGS \$AMQL_CLUSTER_ARGS
Restart=on-failure
RestartSec=5
# Exit 2 is a refused start (bad arguments, an unusable setting): restarting will not help.
RestartPreventExitStatus=2
TimeoutStartSec=$START_TIMEOUT
TimeoutStopSec=120
# Pinned host memory (experts offloaded to the host) and RDMA registration lock pages.
LimitMEMLOCK=infinity
LimitNOFILE=65536
# Out of memory, the kernel (and earlyoom) take other processes first; see oom-guard-linux.sh.
OOMScoreAdjust=-500
NoNewPrivileges=yes
ProtectSystem=full
PrivateTmp=yes

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable "$SERVICE" >/dev/null 2>&1
systemctl start --no-block "$SERVICE"

urls="$(sed -n "s/^AMQL_URLS='\(.*\)'$/\1/p" "$ENV_FILE")"
echo "amql-server installed in $ROOT/bin and starting as the '$SERVICE' service (journalctl -u $SERVICE -f)."
echo "Listening on ${urls:-the URLs in $ENV_FILE}; settings in $ENV_FILE, data in $DATA (see docs/server.md)."
[ "$print_key" -eq 1 ] && echo "API key (shown once, also in $ENV_FILE): $API_KEY"
[ -n "$CLUSTER_LISTEN" ] && echo "Cluster: this host listens on $CLUSTER_LISTEN; its key is in $ENV_FILE (mode 600, root only)."
exit 0
