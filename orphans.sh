#!/usr/bin/env bash
# List every Colab assignment on the account (including ones `colab sessions` doesn't track,
# which a 503'd `colab new` can leak). With --kill ENDPOINT, unassign that one.
# Usage: ./orphans.sh            # list
#        ./orphans.sh --kill <endpoint>
set -euo pipefail
PY="${COLAB_PY:-$HOME/.local/share/uv/tools/google-colab-cli/bin/python}"
[ -x "$PY" ] || { echo "[orphans] colab-cli python not found at $PY (set COLAB_PY)"; exit 0; }

"$PY" -I - "${1:-}" "${2:-}" <<'PY'
import sys
from colab_cli.common import State
mode, target = sys.argv[1], sys.argv[2]
s = State()
assigns = s.client.list_assignments()
if mode == "--kill":
    hit = [a for a in assigns if a.endpoint == target]
    if not hit:
        sys.exit(f"[orphans] no assignment {target}")
    s.client.unassign(target)
    print(f"[orphans] unassigned {target}")
    sys.exit(0)
if not assigns:
    print("[orphans] no assignments on the account (nothing billing)")
else:
    print(f"[orphans] {len(assigns)} assignment(s) on the account:")
    for a in assigns:
        acc = getattr(a, "accelerator", None) or getattr(a, "variant", "")
        print(f"  {a.endpoint}  {acc}")
    print("  kill a leaked one with: ./orphans.sh --kill <endpoint>")
PY
