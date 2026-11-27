#!/usr/bin/env bash
# Close the local tunnel AND stop the billable Colab session, then check for leaked assignments.
# Usage: ./stop.sh [SESSION=llm] [LOCAL_PORT=18200]
set -uo pipefail

SESSION="${1:-llm}"
LOCAL_PORT="${2:-18200}"
COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"
BASE="/tmp/colab-serve-${SESSION}-${LOCAL_PORT}"

if [ -f "$BASE.pid" ]; then
  pid="$(cat "$BASE.pid")"
  kill -0 "$pid" 2>/dev/null && { echo "[stop] tunnel PID $pid"; kill "$pid"; }
fi
rm -f "$BASE.pid" "$BASE.env"
# Leftover forwards for this port (pattern built from parts so it never matches our own argv)
pat="127.0.0.1:${LOCAL_PORT}"; pat="-L ${pat}:"
pkill -f -- "$pat" 2>/dev/null || true

echo "[stop] colab stop -s $SESSION"
"$COLAB_BIN" stop -s "$SESSION" || true
echo; "$COLAB_BIN" sessions || true
echo; "$COLAB_BIN" usage || true

# Colab 503 retries can leak an assignment that `colab stop` doesn't know about. Show them.
"$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/orphans.sh" || true
