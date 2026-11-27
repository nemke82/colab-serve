# colab-llm

One command boots a Google Colab GPU VM (T4 / L4 / A100 / H100 / G4) and serves a GGUF model with
llama.cpp's `llama-server`. The model is tunnelled to your laptop at `http://127.0.0.1:18200` and
speaks both the OpenAI and Anthropic APIs, so Claude Code, OpenAI SDKs and curl all work against it.

It's a generalised version of [alesha-pro/tools `colab-g4-glm53`](https://github.com/alesha-pro/tools/tree/main/colab-g4-glm53)
(MIT), which only runs GLM-5.3-Flash on a G4. This repo has no build step: it uses the prebuilt
`ubuntu-cuda-12.8` llama.cpp release, which covers every Colab GPU from sm_75 (T4) to sm_120 (G4).
Each model is a small profile file.

## Profiles (abliterated / uncensored)

| profile | GPU | model | file | notes |
|---|---|---|---|---|
| `qwen9b-t4` | T4 16 GB | Huihui Qwen3.5-9B | Q6_K 7.4 GB | cheapest, 64K ctx |
| `glm46v-t4` | T4 16 GB | Huihui GLM-4.6V-Flash 9B | Q6_K 8.3 GB + mmproj | cheap, **vision** |
| **`qwen35b-l4`** | L4 24 GB | Huihui Qwen3.5-35B-A3B | i1-IQ4_XS 18.7 GB | **default pick**: MoE, 3B active, fast |
| **`glm47flash-l4`** | L4 24 GB | Huihui GLM-4.7-Flash 30B-A3B | i1-Q4_K_M 18.1 GB | GLM pick: MoE, tiny KV (MLA), good at tools |
| `gemma26b-l4` | L4 24 GB | Huihui Gemma-4-26B-A4B-it | UD-Q4_K_M 16.9 GB | alternative family |
| `qwen27b-l4` | L4 24 GB | Huihui Qwen3.5-27B | i1-Q4_K_S 15.6 GB | dense, slower |
| `qwen35b-a100` | A100 40 GB | Huihui Qwen3.5-35B-A3B | i1-Q6_K 28.5 GB | 128K ctx |
| `glm47flash-a100` | A100 40 GB | Huihui GLM-4.7-Flash | i1-Q6_K 24.6 GB | 128K ctx |
| `glm45air-h100` | H100 80 GB | Huihui GLM-4.5-Air 106B-A12B | Q3_K_M 57 GB (split) | big |
| `glm45air-g4` | G4 96 GB | Huihui GLM-4.5-Air 106B-A12B | Q4_K_M 73 GB (split) | big |
| `qwen122b-h100` | H100 80 GB | Qwen3.5-122B-A10B | i1-Q4_K_S 69.6 GB | big |
| `qwen122b-g4` | G4 96 GB | Qwen3.5-122B-A10B | i1-Q4_K_M 74.2 GB | big |

### GLM-5.3-Flash 321B (G4 only, `ENGINE=maya`)

| profile | quant | speed |
|---|---|---|
| `glm53-g4` | EXL3 2.51 bpw | ~102 tok/s |
| `glm53-g4-305` | EXL3 3.05 bpw | ~90 tok/s |
| `glm53-g4-405` | EXL3 4.05 bpw | ~72 tok/s, best quality |

These profiles don't use llama.cpp. The only uncensored GGUF of GLM-5.3 is a 1-bit IQ1_S, which is
too lossy. Instead they run `remote/provision-maya.sh`, a verbatim port of the remote half of
alesha-pro's `colab-g4-glm53`. It builds [Project Maya](https://github.com/mw00/project-maya) for
sm_120 and packs MikeRoz's abliterated EXL3 quant plus a DFlash2 speculative drafter. The weights are
about 98 GiB, so only a G4 can run them, and `start.sh` refuses any other `--gpu`. Expect a cold start of 10–12 min at ~10 CU/hr. G4s are often
503 at US midday. The 4.05 tier costs the same per hour as 2.51, but it starts slower and generates more slowly.

`./start.sh --list` prints the current set. Colab's CU/hr rate depends on the GPU, roughly
T4 < L4 << A100 < G4 ≈ H100. `start.sh` prints the live `colab usage` rate once a VM is allocated.

### Adding a model

Copy a file in `profiles/` and point it at any GGUF on Hugging Face (the default `ENGINE=llama`):

```bash
DESC="what it is"
GPU="L4"                       # T4 | L4 | A100 | H100 | G4
HF_REPO="user/repo-GGUF"
HF_FILE="model.Q4_K_M.gguf"    # weights + KV must fit in VRAM
MODEL_NAME="alias-clients-use"
CTX="32768"
# optional:
MMPROJ_FILE="mmproj-F16.gguf"  # vision projector from the same repo
EXTRA_ARGS="--temp 0.7"        # extra llama-server flags
```

For a split GGUF, set `HF_FILE` to the first shard (`...-00001-of-0000N.gguf`). All shards are then downloaded and loaded together.

## Requirements

- `colab` CLI ([googlecolab/google-colab-cli](https://github.com/googlecolab/google-colab-cli)): `uv tool install google-colab-cli`, then `colab login` in a real terminal.
- A Colab plan that offers the GPU you ask for (L4/A100/H100/G4 need Pro).
- `ssh` and `curl`. The SSH key `~/.ssh/id_ed25519_colab` is generated on first run.

## Usage

```bash
./start.sh qwen35b-l4 --bg          # allocate, provision, background tunnel, print endpoints
./start.sh qwen9b-t4 --ctx 32768    # override context
./start.sh gemma26b-l4 --gpu A100   # override GPU
./stop.sh                           # ALWAYS: closes tunnel + stops VM + checks for leaked assignments
./orphans.sh                        # list every assignment on the account
./tunnel.sh llm 18200 --bg          # re-open the tunnel to a running VM
```

Flags: `--port` (default 18200, so it won't clash with the GLM launcher's 18100), `--session`
(default `llm`), `--high-mem`, `--no-wait` (fail instead of retrying on 503), `LLAMA_TAG=bNNNNN`
to change the pinned llama.cpp release.

### Clients

```bash
# OpenAI-compatible
export OPENAI_BASE_URL=http://127.0.0.1:18200/v1 OPENAI_API_KEY=sk-local

# Claude Code (llama-server implements /v1/messages)
ANTHROPIC_BASE_URL=http://127.0.0.1:18200 ANTHROPIC_AUTH_TOKEN=sk-local \
ANTHROPIC_MODEL=qwen3.5-35b-a3b-abliterated ANTHROPIC_SMALL_FAST_MODEL=qwen3.5-35b-a3b-abliterated claude
```

## What happens

1. `colab new --gpu <GPU>`. On 503 it retries with 30→120 s backoff and jitter. On 401/403/429/quota it stops immediately.
2. `remote/provision.sh` is piped over SSH and does the rest under `/content/llm`. It downloads the pinned llama.cpp CUDA build, adding the cudart bundle only if the image lacks the libs. It fetches the GGUF with `huggingface_hub` + hf_xet, then starts `llama-server` with `-ngl 999 --jinja -np 1` and a q8_0 KV cache on `127.0.0.1:8090`, and waits for `/health`.
3. `tunnel.sh` forwards `127.0.0.1:18200 → VM:8090` and reconnects when the connection drops. The server is never exposed publicly.

## Billing caveats

- A VM bills until it is stopped. Run `./stop.sh` and check that `colab usage` shows `0.00/hr`.
- A 503 retry can leak an assignment that `colab sessions` doesn't show. `stop.sh` runs `orphans.sh`, and `./orphans.sh --kill <endpoint>` releases a leaked one.
- The disk is wiped on stop, so every cold start downloads the model again. Expect ~1–3 min for the 9B and ~5–10 min for the 122B.
