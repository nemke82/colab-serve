#!/usr/bin/env bash
# Boot a Colab GPU VM, serve a GGUF model with llama.cpp's llama-server, and tunnel it to
# http://127.0.0.1:<PORT> (OpenAI /v1 + Anthropic /v1/messages + web UI at /).
#
# Usage:
#   ./start.sh <profile> [--gpu T4|L4|A100|H100|G4] [--ctx N] [--port 18200]
#              [--session NAME] [--high-mem] [--bg] [--no-wait]
#   ./start.sh --list
#
# Examples:
#   ./start.sh qwen35b-l4 --bg       # default pick: 35B MoE uncensored on L4 (~2 CU/hr)
#   ./start.sh qwen9b-t4             # cheapest
#   ./start.sh qwen35b-l4 --ctx 65536
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"
KEY="${COLAB_SSH_KEY:-$HOME/.ssh/id_ed25519_colab}"
LLAMA_TAG="${LLAMA_TAG:-b12816}"   # pinned llama.cpp release; override to upgrade
MAYA_COMMIT="${MAYA_COMMIT:-38f1b77fdf4230abe6cffd8d6ea2a4b59ec01dda}"   # pinned Project Maya v1.1.86; full commit hash
REMOTE_PORT=8090

PROFILE=""
LOCAL_PORT="18200"
SESSION="llm"
TUNNEL_MODE="fg"
WAIT_FOR_GPU="1"
HIGH_MEM=""
OV_GPU="" OV_CTX=""

list_profiles() {
  printf '%-16s %-5s %s\n' PROFILE GPU DESCRIPTION
  for f in "$SCRIPT_DIR"/profiles/*.env; do
    ( DESC="" GPU=""; # shellcheck disable=SC1090
      . "$f"; printf '%-16s %-5s %s\n' "$(basename "$f" .env)" "$GPU" "$DESC" )
  done
}

while [ $# -gt 0 ]; do
  case "$1" in
    --list|-l)   list_profiles; exit 0 ;;
    --gpu)       OV_GPU="${2:?}"; shift 2 ;;
    --ctx)       OV_CTX="${2:?}"; shift 2 ;;
    --port)      LOCAL_PORT="${2:?}"; shift 2 ;;
    --session|-s) SESSION="${2:?}"; shift 2 ;;
    --high-mem)  HIGH_MEM="--high-mem"; shift ;;
    --bg)        TUNNEL_MODE="--bg"; shift ;;
    --no-wait)   WAIT_FOR_GPU="0"; shift ;;
    -h|--help)   sed -n '2,15p' "$0"; exit 0 ;;
    -*)          echo "Unknown arg: $1" >&2; exit 1 ;;
    *)           PROFILE="$1"; shift ;;
  esac
done

[ -n "$PROFILE" ] || { echo "Pick a profile:" >&2; list_profiles >&2; exit 1; }
PFILE="$SCRIPT_DIR/profiles/${PROFILE}.env"
[ -f "$PFILE" ] || { echo "No such profile: $PROFILE" >&2; list_profiles >&2; exit 1; }

DESC="" GPU="" HF_REPO="" HF_FILE="" MODEL_NAME="" CTX="" MMPROJ_FILE="" EXTRA_ARGS=""
ENGINE="llama" MODEL_DIR="" SPEC_MIN_P="" TIER=""
# shellcheck disable=SC1090
. "$PFILE"
[ -n "$OV_GPU" ] && GPU="$OV_GPU"
[ -n "$OV_CTX" ] && CTX="$OV_CTX"
case "$ENGINE" in
  llama) REQ="GPU HF_REPO HF_FILE MODEL_NAME CTX" ;;
  maya)  [[ "$MAYA_COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "MAYA_COMMIT must be a full 40-character commit hash" >&2; exit 1; }
         REQ="GPU HF_REPO MODEL_DIR MODEL_NAME CTX SPEC_MIN_P TIER"
         # Maya is built for sm_120 only and the weights need ~98 GiB: G4 or nothing.
         [ "$GPU" = "G4" ] || { echo "ENGINE=maya profiles only run on G4 (got --gpu $GPU)" >&2; exit 1; } ;;
  *)     echo "Profile $PROFILE has unknown ENGINE=$ENGINE" >&2; exit 1 ;;
esac
for v in $REQ; do
  [ -n "${!v}" ] || { echo "Profile $PROFILE is missing $v" >&2; exit 1; }
done

[ -x "$COLAB_BIN" ] || command -v "$COLAB_BIN" >/dev/null 2>&1 || {
  echo "[start] colab CLI not found at $COLAB_BIN (uv tool install google-colab-cli, or set COLAB_BIN)" >&2; exit 1; }

if [ ! -f "$KEY" ]; then
  echo "[start] Generating SSH key $KEY"
  mkdir -p "$(dirname "$KEY")"
  ssh-keygen -q -t ed25519 -N "" -C "colab-cli" -f "$KEY"
fi

echo "== colab-serve =="
printf '  %-10s %s\n' Profile "$PROFILE" Engine "$ENGINE" Model "$HF_REPO${HF_FILE:+/$HF_FILE}" Alias "$MODEL_NAME" \
  GPU "$GPU" Context "$CTX" Session "$SESSION" Port "127.0.0.1:$LOCAL_PORT"

session_alive() {
  local out rc=0
  out="$("$COLAB_BIN" status -s "$SESSION" 2>&1)" || rc=$?
  [ "$rc" -eq 0 ] && ! grep -qiE "not found|no active sessions|does not exist" <<<"$out"
}

create_session() {
  local attempt=1 delays=(30 45 60 90 120) max_attempts="${COLAB_MAX_ATTEMPTS:-0}"
  echo
  echo "[start] Requesting Colab $GPU session '$SESSION'..."
  while true; do
    local out rc=0 clean
    # shellcheck disable=SC2086
    out="$(COLAB_CLI_ASSIGN_RETRIES=0 "$COLAB_BIN" new -s "$SESSION" --gpu "$GPU" $HIGH_MEM 2>&1)" || rc=$?
    if [ "$rc" -eq 0 ] && ! grep -qiE "Error:|Traceback|Service Unavailable|Allocation refused|Backend rejected" <<<"$out"; then
      echo "[start] $GPU allocated (attempt #$attempt)"
      return 0
    fi
    # Drop Rich traceback box lines so source code in the trace doesn't fool the classifier.
    clean="$(sed -E '/^[╭│╰]/d' <<<"$out" | tr '\n' ' ' | tr -s ' ')"
    if grep -qiE "Allocation refused|precondition failed|Backend rejected|TooManyAssignmentsError|Too Many Requests|Unauthorized|Forbidden|not entitled|no quota|insufficient|invalid_grant|token.*expired|HTTP[^0-9]*(401|403|429)" <<<"$clean"; then
      echo "[start] Colab refused (hard stop, not retrying):" >&2; echo "$out" >&2
      return 1
    fi
    if [ "$WAIT_FOR_GPU" = "1" ] && grep -qiE "Service[[:space:]]*Unavailable|503|502|504|ReadTimeout|timed out|Temporary|capacity|Resource[[:space:]]*Exhausted" <<<"$clean"; then
      if [ "$max_attempts" -gt 0 ] && [ "$attempt" -ge "$max_attempts" ]; then
        echo "[start] No $GPU after $attempt attempts." >&2; return 1
      fi
      local i=$((attempt - 1)); [ "$i" -ge ${#delays[@]} ] && i=$((${#delays[@]} - 1))
      local d=$(( delays[i] + (RANDOM % 9) - 4 ))
      attempt=$((attempt + 1))
      echo "[start] $GPU busy (503). Retry #$attempt in ${d}s (Ctrl+C to give up; check '$COLAB_BIN sessions' after aborting)"
      sleep "$d"
      continue
    fi
    echo "[start] Failed to create session:" >&2; echo "$out" >&2
    return 1
  done
}

session_alive || create_session
"$COLAB_BIN" status -s "$SESSION" 2>&1 | sed 's/^/  /' || true
"$COLAB_BIN" usage 2>&1 | sed 's/^/  /' || true

ssh_colab() {
  ssh -i "$KEY" \
    -o "ProxyCommand=${COLAB_BIN} ssh --proxy-mode -s ${SESSION} -i ${KEY}" \
    -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
    -o ServerAliveInterval=20 -o ServerAliveCountMax=6 -o ConnectTimeout=25 \
    root@colab "$@"
}

provision() {
  local try=1 rc
  while [ "$try" -le 4 ]; do
    rc=0
    if [ "$ENGINE" = maya ]; then
      ssh_colab "NO_COLOR=1 bash -s -- $(printf '%q ' "$HF_REPO" "$MODEL_DIR" "$CTX" "$SPEC_MIN_P" "$TIER" 0 "$MAYA_COMMIT")" \
        < "$SCRIPT_DIR/remote/provision-maya.sh" || rc=$?
    else
      ssh_colab "bash -s -- $(printf '%q ' "$HF_REPO" "$HF_FILE" "$MODEL_NAME" "$CTX" "$LLAMA_TAG" "$MMPROJ_FILE" "$EXTRA_ARGS" "$REMOTE_PORT")" \
        < "$SCRIPT_DIR/remote/provision.sh" || rc=$?
    fi
    [ "$rc" -eq 0 ] && return 0
    [ "$rc" -eq 42 ] || [ "$rc" -eq 130 ] && return "$rc"
    if ! session_alive; then
      echo "[start] Session '$SESSION' is gone." >&2
      [ "$WAIT_FOR_GPU" = "1" ] && { create_session; try=$((try + 1)); continue; }
      return 1
    fi
    echo "[start] SSH dropped (rc=$rc), retry $try/4 in $((try * 5))s..." >&2
    sleep $((try * 5))
    try=$((try + 1))
  done
  return 1
}

if ! provision; then
  echo "[start] Provisioning failed. The VM may still be billing: $SCRIPT_DIR/stop.sh $SESSION $LOCAL_PORT" >&2
  exit 1
fi

cat > "/tmp/colab-serve-${SESSION}-${LOCAL_PORT}.env" <<EOF
MODEL_NAME="${MODEL_NAME}"
MODEL_GPU="${GPU}"
MODEL_CTX="${CTX}"
MODEL_PROFILE="${PROFILE}"
EOF
exec "$SCRIPT_DIR/tunnel.sh" "$SESSION" "$LOCAL_PORT" "$TUNNEL_MODE"
