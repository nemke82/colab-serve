#!/usr/bin/env bash
# Runs ON the Colab VM (piped over SSH by start.sh as `bash -s -- <args>`).
# Installs a prebuilt llama.cpp CUDA build, downloads one GGUF, starts llama-server on 127.0.0.1:8090.
# Everything lives under /content/llm so a warm re-run (same session) is mostly cached.
set -euo pipefail

HF_REPO="$1"
HF_FILE="$2"
MODEL_NAME="$3"
CTX="$4"
LLAMA_TAG="$5"
MMPROJ_FILE="${6:-}"
EXTRA_ARGS="${7:-}"
REMOTE_PORT="${8:-8090}"

ROOT=/content/llm
mkdir -p "$ROOT/bin" "$ROOT/models"
export PATH="/usr/local/cuda/bin:$PATH"

step() { printf '\n[%s/5] %s\n' "$1" "$2"; }
ok()   { printf '  ok: %s\n' "$1"; }
die()  { printf '  FAIL: %s\n' "$1" >&2; [ -n "${2:-}" ] && [ -f "$2" ] && tail -n 40 "$2" >&2; exit 42; }

step 1 "GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader || die "nvidia-smi failed (no GPU?)"

step 2 "llama.cpp ${LLAMA_TAG} (prebuilt ubuntu-cuda-12.8 + cudart, all archs)"
SERVER="$(find "$ROOT/bin" -name llama-server -type f 2>/dev/null | head -n1 || true)"
if [ -n "$SERVER" ] && [ -f "$ROOT/bin/.tag" ] && [ "$(cat "$ROOT/bin/.tag")" = "$LLAMA_TAG" ]; then
  ok "cached ($SERVER)"
else
  rm -rf "${ROOT:?}/bin"; mkdir -p "$ROOT/bin"
  base="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}"
  curl -fsSL "$base/llama-${LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz" | tar -xz -C "$ROOT/bin" \
    || die "download of llama.cpp ${LLAMA_TAG} failed"
  SERVER="$(find "$ROOT/bin" -name llama-server -type f | head -n1)"
  [ -n "$SERVER" ] || die "llama-server not found in release tarball"
  chmod +x "$SERVER"
  echo "$LLAMA_TAG" > "$ROOT/bin/.tag"
  ok "installed $SERVER"
fi
BIN_DIR="$(dirname "$SERVER")"
# Our own dir first so the bundled CUDA 12 runtime wins over the image's (Colab ships CUDA 13 now).
export LD_LIBRARY_PATH="$BIN_DIR:/usr/local/cuda/lib64:/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}"
# The CUDA backend is dlopen'ed: if libcudart/libcublas .so.12 are missing, llama-server silently
# runs on CPU. So check for a real CUDA device, and fetch the cudart 12.8 bundle if there is none.
has_cuda() { "$SERVER" --list-devices > "$ROOT/devices.log" 2>&1; grep -q 'CUDA0' "$ROOT/devices.log"; }
if ! has_cuda; then
  printf '  no CUDA device visible to llama.cpp, fetching cudart 12.8 bundle...\n'
  curl -fsSL "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/cudart-llama-${LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz" \
    | tar -xz -C "$BIN_DIR" --strip-components=1 || die "cudart download failed"
  has_cuda || die "llama.cpp still sees no CUDA device (refusing to run on CPU while paying for a GPU)" "$ROOT/devices.log"
fi
"$SERVER" --version 2>&1 | head -n 1 | sed 's/^/  /'
grep 'CUDA0' "$ROOT/devices.log" | sed 's/^ */  /'

step 3 "Download ${HF_REPO} / ${HF_FILE}"
python3 -c 'import huggingface_hub, hf_xet' 2>/dev/null || pip -q install -U huggingface_hub hf_xet >/dev/null 2>&1 \
  || pip -q install -U huggingface_hub >/dev/null
# Split GGUF: HF_FILE is the first shard (...-00001-of-0000N.gguf); fetch every shard, load from shard 1.
SHARD_PREFIX=""
if [[ "$HF_FILE" =~ ^(.*)-00001-of-[0-9]{5}\.gguf$ ]]; then SHARD_PREFIX="${BASH_REMATCH[1]}"; fi
# Keep disk free: drop model files from earlier runs that this profile doesn't use.
find "$ROOT/models" -name '*.gguf' -print0 | while IFS= read -r -d '' f; do
  rel="${f#"$ROOT/models/"}"
  [ "$rel" = "$HF_FILE" ] || [ "$rel" = "$MMPROJ_FILE" ] && continue
  [ -n "$SHARD_PREFIX" ] && [[ "$rel" == "$SHARD_PREFIX"-* ]] && continue
  rm -f "$f"
done
t0=$SECONDS
HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 python3 - "$HF_REPO" "$HF_FILE" "$ROOT/models" "$MMPROJ_FILE" "$SHARD_PREFIX" <<'PY'
import sys
from huggingface_hub import hf_hub_download, snapshot_download
repo, fname, dst, mmproj, prefix = sys.argv[1:6]
if prefix:
    snapshot_download(repo_id=repo, local_dir=dst, max_workers=8,
                      allow_patterns=[f"{prefix}-*-of-*.gguf"])
    print("  -> shards", prefix + "-*")
else:
    print("  ->", hf_hub_download(repo_id=repo, filename=fname, local_dir=dst))
if mmproj:
    print("  ->", hf_hub_download(repo_id=repo, filename=mmproj, local_dir=dst))
PY
[ -f "$ROOT/models/$HF_FILE" ] || die "expected $HF_FILE after download"
ok "model ready in $((SECONDS - t0))s ($(du -ch "$ROOT/models/${SHARD_PREFIX:-$HF_FILE}"* | tail -n1 | cut -f1))"

step 4 "Start llama-server (ctx ${CTX}, alias ${MODEL_NAME})"
pkill -f "$ROOT/bin/.*llama-server" 2>/dev/null || true
sleep 1
args=(-m "$ROOT/models/$HF_FILE" --alias "$MODEL_NAME"
      --host 127.0.0.1 --port "$REMOTE_PORT"
      -c "$CTX" -ngl 999 -np 1 --jinja
      --cache-type-k q8_0 --cache-type-v q8_0 --metrics)
[ -n "$MMPROJ_FILE" ] && args+=(--mmproj "$ROOT/models/$MMPROJ_FILE")
# shellcheck disable=SC2206
[ -n "$EXTRA_ARGS" ] && args+=($EXTRA_ARGS)
nohup "$SERVER" "${args[@]}" > "$ROOT/server.log" 2>&1 < /dev/null &
srv=$!

step 5 "Wait for model load"
t0=$SECONDS; last=0
while true; do
  kill -0 "$srv" 2>/dev/null || die "llama-server exited during load" "$ROOT/server.log"
  code="$(curl -s -o /dev/null -w '%{http_code}' -m 3 "http://127.0.0.1:${REMOTE_PORT}/health" || true)"
  [ "$code" = "200" ] && break
  el=$((SECONDS - t0))
  [ "$el" -ge 900 ] && die "not ready after 900s" "$ROOT/server.log"
  [ $((el / 30)) -gt "$last" ] && { last=$((el / 30)); printf '  still loading... %ss\n' "$el"; }
  sleep 2
done
ok "ready in $((SECONDS - t0))s"
used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1)"
printf '  VRAM used: %s MiB of %s MiB\n' "$used" "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)"
[ "${used:-0}" -gt 1024 ] || die "model loaded but VRAM is empty: running on CPU" "$ROOT/server.log"
