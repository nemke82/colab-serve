#!/usr/bin/env bash
# Self-healing SSH port-forward 127.0.0.1:<LOCAL_PORT> -> Colab VM 127.0.0.1:8090.
# Usage: ./tunnel.sh [SESSION=llm] [LOCAL_PORT=18200] [fg|--bg]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="${1:-llm}"
LOCAL_PORT="${2:-18200}"
MODE="${3:-fg}"
REMOTE_PORT="${REMOTE_PORT:-8090}"
KEY="${COLAB_SSH_KEY:-$HOME/.ssh/id_ed25519_colab}"
COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"
BASE="/tmp/colab-serve-${SESSION}-${LOCAL_PORT}"
PIDFILE="$BASE.pid" LOGFILE="$BASE.log" METAFILE="$BASE.env"

MODEL_NAME="" MODEL_GPU="?" MODEL_CTX="?" MODEL_PROFILE="?"
# shellcheck disable=SC1090
[ -f "$METAFILE" ] && . "$METAFILE"

probe() { curl -sf -m 3 "http://127.0.0.1:${LOCAL_PORT}/v1/models" >/dev/null 2>&1; }

wait_ready() { # pid max_seconds
  local t0=$SECONDS
  while [ $((SECONDS - t0)) -lt "$2" ]; do
    kill -0 "$1" 2>/dev/null || return 2
    probe && return 0
    sleep 1
  done
  return 1
}

summary() {
  local name="${MODEL_NAME:-$(curl -s -m 3 "http://127.0.0.1:${LOCAL_PORT}/v1/models" | python3 -I -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || echo unknown)}"
  # Claude Code doesn't know these models and would assume a much larger context (1M in our test).
  # At 32K, its default reply reserve also makes it compact the chat over and over.
  local claude_ctx=""
  if [[ "$MODEL_CTX" =~ ^[0-9]+$ ]]; then
    claude_ctx="CLAUDE_CODE_MAX_CONTEXT_TOKENS=$MODEL_CTX "
    [ "$MODEL_CTX" -gt 32768 ] || claude_ctx+="CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096 "
  fi
  cat <<EOF

== READY: $name ($MODEL_PROFILE on Colab $MODEL_GPU, ctx $MODEL_CTX) — $1 ==
  OpenAI     http://127.0.0.1:${LOCAL_PORT}/v1   (key: any string, e.g. sk-local)
  Anthropic  http://127.0.0.1:${LOCAL_PORT}      (/v1/messages)
  Web UI     http://127.0.0.1:${LOCAL_PORT}/

  export OPENAI_BASE_URL=http://127.0.0.1:${LOCAL_PORT}/v1 OPENAI_API_KEY=sk-local OPENAI_MODEL=$name

  CLAUDE_CONFIG_DIR=~/.claude-colab ANTHROPIC_API_KEY= \\
  ANTHROPIC_BASE_URL=http://127.0.0.1:${LOCAL_PORT} ANTHROPIC_AUTH_TOKEN=sk-local \\
  ANTHROPIC_MODEL=$name ANTHROPIC_DEFAULT_HAIKU_MODEL=$name \\
  ${claude_ctx}claude --permission-mode manual

  STOP BILLING when done:  $SCRIPT_DIR/stop.sh $SESSION $LOCAL_PORT
EOF
}

SSH_PID=""
loop() {
  trap '[ -n "$SSH_PID" ] && kill "$SSH_PID" 2>/dev/null; rm -f "$PIDFILE"; echo "[tunnel] stopped (VM still running)"; exit 0' INT TERM
  local first=1
  while true; do
    ssh -N -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" -i "$KEY" \
      -o "ProxyCommand=${COLAB_BIN} ssh --proxy-mode -s ${SESSION} -i ${KEY}" \
      -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
      -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 \
      -o ConnectTimeout=20 root@colab < /dev/null &
    SSH_PID=$!
    if wait_ready "$SSH_PID" 60; then
      if [ "$first" = 1 ] && [ "${TUNNEL_QUIET:-0}" != 1 ]; then summary "foreground, Ctrl+C closes tunnel only"; fi
      [ "$first" = 0 ] && echo "[tunnel] reconnected $(date +%T)"
      first=0
    fi
    wait "$SSH_PID" || true
    SSH_PID=""
    echo "[tunnel] disconnected $(date +%T), reconnecting in 3s"
    sleep 3
  done
}

if [ "$MODE" = "--bg" ]; then
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    probe && summary "background, already running PID $(cat "$PIDFILE")" || echo "[tunnel] already running PID $(cat "$PIDFILE"), not answering yet (log $LOGFILE)"
    exit 0
  fi
  TUNNEL_QUIET=1 nohup "$0" "$SESSION" "$LOCAL_PORT" fg > "$LOGFILE" 2>&1 < /dev/null &
  echo $! > "$PIDFILE"
  rc=0; wait_ready "$(cat "$PIDFILE")" 60 || rc=$?
  case "$rc" in
    0) summary "background PID $(cat "$PIDFILE"), log $LOGFILE" ;;
    2) echo "[tunnel] background tunnel died:" >&2; cat "$LOGFILE" >&2; rm -f "$PIDFILE"; exit 1 ;;
    *) echo "[tunnel] started (PID $(cat "$PIDFILE")) but no 200 yet; see $LOGFILE" ;;
  esac
else
  loop
fi
