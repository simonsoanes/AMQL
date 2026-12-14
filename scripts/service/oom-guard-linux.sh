#!/usr/bin/env bash
# oom-guard-linux.sh — keep a node responsive when memory runs out, without
# losing the inference server: earlyoom kills benchmarks and tools first and
# the server last, and the kernel's own OOM killer is told the same.
#
#   sudo ./oom-guard-linux.sh            # configure, enable and (re)start earlyoom
#   sudo ./oom-guard-linux.sh --status   # show what is in force
#
# What it does:
#   - /etc/default/earlyoom (the old one kept as earlyoom.bak-<time>):
#       -m 4    act at 4% available memory (~5 GB of 128 GB), before the
#               box thrashes on page cache (mapped model files);
#       -s 100  ignore swap: earlyoom 1.7 needs RAM *and* swap low, and a
#               barely used swap file kept it from acting at all;
#       --prefer benchmarks and tools (amql-cli, nsys, python, other servers);
#       --avoid  amql-server, systemd, sshd and the other system daemons.
#   - a drop-in giving amql-server OOMScoreAdjust=-500 (the kernel's OOM
#     killer then picks others first too), applied to the running process.
#   - earlyoom enabled and restarted.
# Killed anyway, the server restarts (the unit's Restart=on-failure).
set -euo pipefail

SERVICE="${AMQL_SERVICE:-amql-server}"

if [ "${1:-}" = "--status" ]; then
    systemctl is-active earlyoom || true
    grep -v '^#' /etc/default/earlyoom 2>/dev/null || echo "no /etc/default/earlyoom"
    pid="$(systemctl show -p MainPID --value "$SERVICE" 2>/dev/null || echo 0)"
    [ "${pid:-0}" != 0 ] && echo "$SERVICE pid $pid oom_score_adj $(cat /proc/$pid/oom_score_adj)"
    exit 0
fi

[ "$(id -u)" = 0 ] || { echo "run as root (sudo)"; exit 1; }
command -v earlyoom >/dev/null || { echo "earlyoom is not installed (apt install earlyoom)"; exit 1; }

if [ -f /etc/default/earlyoom ]; then
    cp -p /etc/default/earlyoom "/etc/default/earlyoom.bak-$(date +%Y%m%d%H%M%S)"
fi
cat > /etc/default/earlyoom <<'EOF'
# Written by AMQL scripts/service/oom-guard-linux.sh.
# -m 4    : act at 4% available memory, before the box thrashes
# -s 100  : ignore swap (earlyoom 1.7 otherwise waits for RAM *and* swap to be low)
# --prefer: benchmarks, tools and other inference servers go first
# --avoid : the AMQL server and system daemons go last
EARLYOOM_ARGS="-m 4 -s 100 -r 3600 --prefer '(amql-cli|nsys|python3|python|vllm|VLLM|sglang|llama-server|llama-cli|trtllm|tritonserver|ray)' --avoid '(amql-server|systemd|sshd|dockerd|containerd|dbus-daemon|NetworkManager)'"
EOF

if systemctl cat "$SERVICE" >/dev/null 2>&1; then
    mkdir -p "/etc/systemd/system/$SERVICE.service.d"
    cat > "/etc/systemd/system/$SERVICE.service.d/oom.conf" <<'EOF'
# Written by AMQL scripts/service/oom-guard-linux.sh: the kernel's OOM killer
# (and earlyoom, which reads oom_score) take other processes first.
[Service]
OOMScoreAdjust=-500
EOF
    systemctl daemon-reload
    pid="$(systemctl show -p MainPID --value "$SERVICE")"
    if [ "${pid:-0}" != 0 ]; then
        echo -500 > "/proc/$pid/oom_score_adj"
        echo "$SERVICE (pid $pid): oom_score_adj -500"
    fi
fi

systemctl enable earlyoom >/dev/null 2>&1
systemctl restart earlyoom
sleep 1
systemctl is-active earlyoom
echo "earlyoom: $(grep '^EARLYOOM_ARGS' /etc/default/earlyoom)"
