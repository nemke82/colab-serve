# colab-serve

**Rent a Google Colab GPU for an hour and use it as your own private LLM endpoint.**

[![colab-serve: no GPU? Borrow Google's.](docs/assets/colab-serve.jpg)](https://nemke82.github.io/colab-serve/)

https://github.com/user-attachments/assets/a4ca232f-390a-4726-b5e7-90ae430bc54d

**[Read the full guide on the website](https://nemke82.github.io/colab-serve/)**: what it is, the requirements,
how to let Claude Code, Codex or another coding agent set it all up for you, and every manual step.

One command allocates a Colab GPU (T4, L4, A100, H100 or G4) and downloads an open-weight model.
It starts an inference server and tunnels it to your laptop at `http://127.0.0.1:18200`. You get an
**OpenAI-compatible** API, an **Anthropic-compatible** API (so Claude Code works) and a chat web UI.
One more command shuts everything down and stops the billing.

```bash
./start.sh glm47flash-l4 --bg      # ~5 min later: http://127.0.0.1:18200/v1
./stop.sh                          # tunnel closed, VM released, billing back to 0.00/hr
```

The bundled profiles are **abliterated (uncensored)** builds of Qwen 3.5, GLM 4.x/5.3 and Gemma 4,
sized to fit each Colab GPU. Any other GGUF model on Hugging Face takes a six-line profile file.

> **Use it as the model behind your coding agent.** Claude Code talks to the Anthropic-compatible API,
> Codex to the Responses API, and opencode, aider and the rest to the OpenAI-compatible API. Your code
> goes to a GPU you rented for the hour, not to a model provider. Setup for each is under
> [Coding agents](#coding-agents). An L4 costs about **$0.15–0.17 an hour** in Colab compute units,
> roughly a third of the cheapest on-demand L4 we found elsewhere ([how the price compares](#how-the-price-compares)).

---

## Contents

- [Why](#why)
- [Prerequisites](#prerequisites)
- [Quick start](#quick-start)
- [Profiles](#profiles)
- [Using the endpoint](#using-the-endpoint)
- [Coding agents](#coding-agents): Claude Code, Codex, opencode
- [Workflows](#workflows)
- [Commands and options](#commands-and-options)
- [Adding your own model](#adding-your-own-model)
- [How it works](#how-it-works)
- [Cost and billing safety](#cost-and-billing-safety) and [how the price compares](#how-the-price-compares)
- [Troubleshooting](#troubleshooting)
- [Responsible use](#responsible-use)
- [Credits and license](#credits-and-license)

## Why

- **No hardware.** A 24 GB L4 or a 96 GB RTX PRO 6000 (Colab G4) is billed by the hour from your Colab compute units.
- **Private.** The server binds to `127.0.0.1` on the VM and is reached only through an SSH tunnel to `127.0.0.1` on your machine. Nothing is exposed publicly.
- **Drop-in.** Existing OpenAI and Anthropic clients just need a new base URL.
- **Made for coding agents.** Claude Code, Codex, opencode and aider each need only a base URL and a model name.
  Run them on a private model, with no per-token bill.
- **Cheap by the hour.** About $0.15–0.17/hr for an L4 and $0.90–1.00/hr for a 96 GB G4, against $0.44 and $1.69 for the cheapest
  on-demand equivalents we found. See [how the price compares](#how-the-price-compares), with its caveats.
- **No build step** for GGUF models. It uses llama.cpp's prebuilt CUDA 12.8 release, which covers every Colab GPU from sm_75 (T4) to sm_120 (G4).
- **Billing safety.** `stop.sh` ends the session and reports any assignment still billing, including assignments the Colab CLI itself doesn't track.

## Prerequisites

- A Google Colab account with Compute Units (Colab Pro, Google AI Pro or Google AI Ultra). L4, A100, H100 and G4 need a paid plan. T4 may also be available on lower tiers.
- [google-colab-cli](https://github.com/googlecolab/google-colab-cli) (`colab`), installed and authenticated on your machine. Scripts look for it at `~/.local/bin/colab` by default. Override with `COLAB_BIN=/path/to/colab`.
- Standard local tools: `bash`, `ssh`, `ssh-keygen`, `curl`, `python3` (Linux or macOS).

If you don't have an ed25519 key at `~/.ssh/id_ed25519_colab`, `start.sh` / `tunnel.sh` generates
one automatically. Override the path with `COLAB_SSH_KEY`.

Install and authenticate the Colab CLI:

```bash
uv tool install google-colab-cli     # or: pipx install google-colab-cli
colab login                          # run in a real interactive terminal (OAuth device flow)
colab usage                          # should print your compute-unit balance
```

## Quick start

```bash
git clone https://github.com/nemke82/colab-serve.git
cd colab-serve

./start.sh --list                 # see profiles
./start.sh qwen9b-t4 --bg         # cheapest smoke test
curl -s -m 10 http://127.0.0.1:18200/v1/models
./stop.sh
```

With `--bg` the tunnel runs in the background and the script returns once the endpoint answers
`200 OK`. Without it, the tunnel stays in the foreground: Ctrl+C closes the tunnel but **leaves the VM
running**, and `./tunnel.sh` reconnects to it.

## Profiles

All profiles are abliterated / uncensored community builds. Sizes are the weight files only, and
context length is the default (override it with `--ctx`).

### Light: T4 and L4

| profile | GPU | model | quant | ctx | notes |
|---|---|---|---|---|---|
| `qwen9b-t4` | T4 16 GB | Qwen3.5-9B (Huihui abliterated) | Q6_K, 7.4 GB | 64K | cheapest |
| `glm46v-t4` | T4 16 GB | GLM-4.6V-Flash 9B (Huihui abliterated) | Q6_K, 8.3 GB + mmproj | 32K | **vision** input |
| `qwen35b-l4` | L4 24 GB | Qwen3.5-35B-A3B MoE (Huihui abliterated) | i1-IQ4_XS, 18.7 GB | 32K | fast, 3B active |
| `glm47flash-l4` | L4 24 GB | GLM-4.7-Flash 30B-A3B MoE (Huihui abliterated) | i1-Q4_K_M, 18.1 GB | 32K | **recommended start**: strong tool use, tiny KV cache |
| `gemma26b-l4` | L4 24 GB | Gemma-4-26B-A4B-it MoE (Huihui abliterated) | UD-Q4_K_M, 16.9 GB | 32K | different model family |
| `qwen27b-l4` | L4 24 GB | Qwen3.5-27B dense (Huihui abliterated) | i1-Q4_K_S, 15.6 GB | 32K | slower, dense |

### Mid: A100 and H100

| profile | GPU | model | quant | ctx |
|---|---|---|---|---|
| `qwen35b-a100` | A100 40 GB | Qwen3.5-35B-A3B | i1-Q6_K, 28.5 GB | 128K |
| `glm47flash-a100` | A100 40 GB | GLM-4.7-Flash | i1-Q6_K, 24.6 GB | 128K |
| `glm45air-h100` | H100 80 GB | GLM-4.5-Air 106B-A12B | Q3_K_M, 57 GB (split) | 64K |
| `qwen122b-h100` | H100 80 GB | Qwen3.5-122B-A10B | i1-Q4_K_S, 69.6 GB | 64K |

### Heavy: G4 (RTX PRO 6000 Blackwell, 96 GB)

| profile | model | quant | ctx | engine |
|---|---|---|---|---|
| `glm45air-g4` | GLM-4.5-Air 106B-A12B | Q4_K_M, 73 GB (split) | 64K | llama.cpp |
| `qwen122b-g4` | Qwen3.5-122B-A10B | i1-Q4_K_M, 74.2 GB | 128K | llama.cpp |
| `glm53-g4` | **GLM-5.3-Flash 321B-A18B** Uncensored | EXL3 2.51 bpw | 128K | Maya, ~102 tok/s |
| `glm53-g4-305` | GLM-5.3-Flash 321B-A18B Uncensored | EXL3 3.05 bpw | 128K | Maya, ~90 tok/s |
| `glm53-g4-405` | GLM-5.3-Flash 321B-A18B Uncensored | EXL3 4.05 bpw | 128K | Maya, ~72 tok/s |

The GLM-5.3 profiles don't use llama.cpp: the only uncensored GGUF of that model is a 1-bit quant
that is too lossy. They use **[Project Maya](https://github.com/mw00/project-maya)** with EXL3
weights and a DFlash2 speculative drafter instead. Maya is compiled for sm_120 and the weights take
about 98 GiB, so these profiles **only run on G4** (`start.sh` refuses other GPUs). A cold start takes
10–12 minutes. The KV cache is int8, and `--ctx 262144` also turns on KV streaming. The speeds above are from before the
switch to int8 and haven't been measured again. A higher bpw costs
the same per hour, but it starts slower and generates more slowly.

## Using the endpoint

| | |
|---|---|
| OpenAI base URL | `http://127.0.0.1:18200/v1` |
| Anthropic base URL | `http://127.0.0.1:18200` (`/v1/messages`) |
| Web UI | `http://127.0.0.1:18200/` |
| API key | any non-empty string, e.g. `sk-local` |
| Model name | the profile's `MODEL_NAME`, also returned by `/v1/models` |

**curl**

```bash
curl -s http://127.0.0.1:18200/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'Authorization: Bearer sk-local' \
  -d '{"model":"glm-4.7-flash-abliterated","messages":[{"role":"user","content":"Hello"}]}'
```

**OpenAI SDKs and tools** (Python/JS SDKs, aider, Open WebUI, LangChain …)

```bash
export OPENAI_BASE_URL=http://127.0.0.1:18200/v1
export OPENAI_API_KEY=sk-local
```

## Coding agents

Pick a model that's good at tool calls, such as `glm47flash-*`, `qwen35b-*` or `glm53-g4*`,
with at least 32K context. The 9B models will work, but they make more mistakes.

Each agent below runs with its own empty config folder (`~/.claude-colab`, `~/.codex-colab`), so your
normal memory, instructions and MCP servers aren't sent to the Colab VM, and your normal setup is untouched.

### Claude Code

This example is for `glm47flash-l4`, which has a **32K** context:

```bash
mkdir -p ~/colab-test && cd ~/colab-test

CLAUDE_CONFIG_DIR=~/.claude-colab \
ANTHROPIC_API_KEY= \
ANTHROPIC_BASE_URL=http://127.0.0.1:18200 \
ANTHROPIC_AUTH_TOKEN=sk-local \
ANTHROPIC_MODEL=glm-4.7-flash-abliterated \
ANTHROPIC_DEFAULT_HAIKU_MODEL=glm-4.7-flash-abliterated \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768 \
CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096 \
claude --permission-mode manual
```

The first start asks for a theme, shows security notes, then asks whether you trust the folder. **"No, exit" is selected
by default, so choose "Yes, I trust this folder".** The settings only apply to that run. Plain `claude` still uses your
normal account.

For another profile, change both model names and set `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to its context (the **ctx** column
under [Profiles](#profiles), or your `--ctx`): 32K = `32768`, 64K = `65536`, 128K = `131072`. **At 64K or more, remove the
`CLAUDE_CODE_MAX_OUTPUT_TOKENS` line.** When the tunnel opens, it prints this command with the right values.

| setting | why |
|---|---|
| `CLAUDE_CONFIG_DIR` | **Privacy.** Your normal Claude Code memory, instructions and MCP servers can hold private data, and Claude Code would send it to the Colab VM. This uses a separate config that starts empty. |
| `ANTHROPIC_API_KEY=` | keeps a real API key in your terminal from being used |
| `ANTHROPIC_DEFAULT_HAIKU_MODEL` | replaces the deprecated `ANTHROPIC_SMALL_FAST_MODEL`, used for background tasks |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | Claude Code doesn't know these models. In our test with an unknown model name, it assumed **1M tokens** without this. It must match the server, or long chats fail. |
| `CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096` | **32K profiles only.** Claude Code's own instructions took about 11K tokens in our test, and it reserves space for its reply. On a small task at a 32K setting, it compacted the chat 3 times by default and 0 times with this. It also means a single reply, including a file it writes, can't be longer than 4,096 tokens. |
| `--permission-mode manual` | A new config can start in **auto mode**, which approves low-risk actions by itself. With this server, the same uncensored model may be doing those safety checks. Check that the status line says "manual mode on". |

**This isn't a sandbox.** Claude Code has the same access to your files as you do, and whatever it reads goes to the Colab
VM. It can still load `CLAUDE.md` files and project settings from the current folder and the folders above it. Use an
empty folder or a project you're happy to share.

### Codex

Codex only speaks the OpenAI **Responses API** (`wire_api = "responses"`). The llama.cpp `llama-server` the
profiles use serves `/v1/responses`. The GLM-5.3 profiles run Project Maya instead, so check
`curl -s -m 10 http://127.0.0.1:18200/v1/responses -H 'Content-Type: application/json' -d '{"model":"x","input":"hi"}'`
before you rely on Codex there.

Codex reads custom providers only from the user config, so give it its own `CODEX_HOME`. Create
`~/.codex-colab/config.toml` (example for `glm47flash-l4`):

```toml
model = "glm-4.7-flash-abliterated"
model_provider = "colab"
model_context_window = 32768        # the profile's ctx

[model_providers.colab]
name = "colab-serve"
base_url = "http://127.0.0.1:18200/v1"
env_key = "COLAB_SERVE_API_KEY"
wire_api = "responses"
```

Then run it in an empty folder:

```bash
mkdir -p ~/colab-test && cd ~/colab-test
CODEX_HOME=~/.codex-colab COLAB_SERVE_API_KEY=sk-local codex
```

We checked this config with Codex 0.174: it sends `POST /v1/responses` with the key to the tunnel. Codex warns that it has no
metadata for the model name, which is expected. As with Claude Code, **this isn't a sandbox**: what Codex reads goes to the VM,
and it still loads `AGENTS.md` files from the folder you start it in.

### opencode

opencode takes a custom OpenAI-compatible provider. Put this in `opencode.json` in an empty project folder (or
`~/.config/opencode/opencode.json`). The syntax is from [opencode's provider docs](https://opencode.ai/docs/providers)
and we haven't tested it yet:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "colab/glm-4.7-flash-abliterated",
  "providers": {
    "colab": {
      "name": "colab-serve",
      "env": ["COLAB_SERVE_API_KEY"],
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:18200/v1" },
      "models": {
        "glm-4.7-flash-abliterated": {
          "name": "GLM-4.7-Flash (Colab)",
          "limit": { "context": 32768, "output": 4096 }
        }
      }
    }
  }
}
```

Run it with `COLAB_SERVE_API_KEY=sk-local opencode`.

### aider and other OpenAI-compatible agents

```bash
export OPENAI_API_BASE=http://127.0.0.1:18200/v1 OPENAI_API_KEY=sk-local
aider --model openai/glm-4.7-flash-abliterated
```

## Workflows

Some things it's good for. The server handles **one request at a time** (`-np 1`), so batch jobs run in sequence.

**A private coding agent for one session.** Start `glm47flash-l4` (about $0.16/hr), point Claude Code or Codex at it as
above, and work on code you'd rather not send to a model provider. For longer files and bigger repos, `glm47flash-a100`
and `qwen35b-a100` give 128K context.

**Batch extraction or summarizing over your own files.** With the endpoint up:

```python
# pip install openai
import pathlib
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18200/v1", api_key="sk-local")
for f in sorted(pathlib.Path("notes").glob("*.md")):
    r = client.chat.completions.create(
        model="glm-4.7-flash-abliterated",
        messages=[{"role": "user", "content": "Summarize in 3 bullet points:\n\n" + f.read_text()}],
    )
    print(f"## {f.name}\n{r.choices[0].message.content}\n")
```

**Screenshots, scans and charts.** `glm46v-t4` takes images on the cheapest GPU:

```python
import base64
img = base64.b64encode(open("screenshot.png", "rb").read()).decode()
r = client.chat.completions.create(
    model="glm-4.6v-flash-abliterated",
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "Transcribe the text in this image."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}},
    ]}],
)
```

**Try a 100B+ model before you buy hardware.** `qwen122b-g4` or `glm53-g4` give you a 122B or 321B model for about an hour
of G4 time, enough to judge whether it handles your tasks before you spend thousands on GPUs.

**Compare two models side by side.** Run two sessions on different ports and send the same prompts to both:

```bash
./start.sh glm47flash-l4 --bg
./start.sh qwen35b-l4 --bg --session llm2 --port 18201
# ... then stop both:
./stop.sh && ./stop.sh llm2 18201
```

**Work with your existing tools.** Open WebUI, LangChain, LlamaIndex and anything else that takes an OpenAI base URL work
unchanged with `OPENAI_BASE_URL` and `OPENAI_API_KEY` as above.

## Commands and options

| command | what it does |
|---|---|
| `./start.sh <profile> [options]` | allocate GPU → provision → tunnel |
| `./start.sh --list` | list profiles |
| `./stop.sh [SESSION] [PORT]` | close tunnel, stop VM, show sessions, usage and leaked assignments |
| `./tunnel.sh [SESSION] [PORT] [--bg]` | (re)open the tunnel to a running VM |
| `./orphans.sh` / `./orphans.sh --kill <endpoint>` | list every assignment on the account / release a leaked one |

`start.sh` options:

| option | default | |
|---|---|---|
| `--gpu T4\|L4\|A100\|H100\|G4` | from profile | run a profile on a different GPU (must fit) |
| `--ctx N` | from profile | context length |
| `--port N` | `18200` | local port |
| `--session NAME` | `llm` | Colab session name. Use different names and ports to run two models at once |
| `--high-mem` | off | request the high-RAM machine shape (T4/A100) |
| `--bg` | off | background tunnel |
| `--no-wait` | off | fail on 503 instead of waiting for capacity |

Environment variables:

| variable | default | |
|---|---|---|
| `LLAMA_TAG` | `b12816` | pinned llama.cpp release |
| `MAYA_COMMIT` | `38f1b77…` (v1.1.86) | pinned Project Maya version for the GLM-5.3 profiles. Must be a full 40-character commit hash |
| `COLAB_BIN` | `~/.local/bin/colab` | Colab CLI path |
| `COLAB_SSH_KEY` | `~/.ssh/id_ed25519_colab` | SSH key |
| `COLAB_MAX_ATTEMPTS` | `0` (unlimited) | give up after N capacity retries |
| `COLAB_PY` | uv tool venv python | Python interpreter of the colab-cli install, used by `orphans.sh` |

## Adding your own model

Create `profiles/<name>.env`:

```bash
DESC="Mistral Small 3.2 24B, Q4_K_M on L4"
GPU="L4"                               # T4 | L4 | A100 | H100 | G4
HF_REPO="bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF"
HF_FILE="mistralai_Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf"
MODEL_NAME="mistral-small-3.2"         # what clients send as "model"
CTX="32768"

# optional
MMPROJ_FILE="mmproj-F16.gguf"          # vision projector from the same repo
EXTRA_ARGS="--temp 0.7 --top-p 0.95"   # extra llama-server flags
```

- **Split GGUFs:** set `HF_FILE` to the first shard (`…-00001-of-0000N.gguf`) and all shards are downloaded.
- **Sizing:** the weights plus the KV cache must fit in VRAM. Leave about 15% headroom: T4 ≈ 15 GB usable, L4 ≈ 22 GB, A100 ≈ 39 GB, H100 ≈ 79 GB, G4 ≈ 95 GB. The KV cache is q8_0. If the model fails to load, lower `CTX` or pick a smaller quant.
- **Gated repos:** a gated Hugging Face repo isn't supported yet, because no HF token is sent to the VM.

## How it works

```
 laptop                                         Colab VM (GPU)
 ──────                                         ──────────────
 start.sh ── colab new --gpu L4 ──────────────▶ allocate
          ── ssh (colab proxy) bash -s ───────▶ remote/provision.sh
                                                  1 nvidia-smi
                                                  2 llama.cpp prebuilt CUDA (cached per VM)
                                                  3 GGUF from Hugging Face (hf_xet)
                                                  4 llama-server 127.0.0.1:8090
                                                    -ngl 999 --jinja -np 1, q8_0 KV
                                                  5 wait for /health
 tunnel.sh ── ssh -L 127.0.0.1:18200 ─────────▶ 127.0.0.1:8090
 client ───▶ 127.0.0.1:18200/v1 …
```

- **Capacity:** on 503 "no capacity", `start.sh` waits 30→120 s with jitter and retries indefinitely (Ctrl+C to give up). Errors such as 401, 403, 429, quota or too many sessions stop it immediately, so retries can't hammer the API.
- **Provisioning** runs inside one SSH session and retries up to 4 times if the connection drops. If the VM itself disappears, it requests a new one.
- **Tunnel:** it reconnects automatically every 3 s when the connection drops, using SSH keep-alives.
- **Engines:** `ENGINE=llama` (default) uses `remote/provision.sh`. `ENGINE=maya` uses `remote/provision-maya.sh` for the GLM-5.3 EXL3 profiles.
- **Caching:** files are cached under `/content` only for the life of the VM. Colab wipes the disk when the VM stops, so every cold start downloads the model again.

## Cost and billing safety

> **A Colab GPU bills from allocation until it is released, whether you use it or not.**
> Always finish with `./stop.sh` and check that it reports `Usage rate: 0.00/hr`.

- Each GPU type has its own hourly compute-unit rate, roughly T4 < L4 ≪ A100 < G4 ≈ H100, and rates change over time. `start.sh` prints your live `colab usage` once the VM is allocated. A G4 runs about 10 CU/hr.
- Cold-start time (download and load) is billed. Expect about 2–5 min for the T4/L4 profiles, 5–10 min for the 70–100 GB models and 10–12 min for GLM-5.3.
- **Leaked assignments:** a `colab new` that fails with 503 can occasionally still create a VM. `colab sessions` won't list it and `colab stop` can't stop it. `stop.sh` runs `orphans.sh` to show every assignment on the account. Release a leaked one with `./orphans.sh --kill <endpoint>`.
- Ctrl+C on a foreground tunnel only closes the tunnel. The VM keeps billing until `./stop.sh`.

### How the price compares

Prices checked on **5 December 2026**, on demand, per GPU-hour, before tax. All of them change often, so check before you decide.

| GPU | Colab CU/hr (measured) | Colab ≈ $/hr | RunPod Community / Secure | Lambda (1 GPU) |
|---|---|---|---|---|
| T4 16 GB | 1.1–1.2 | $0.11–0.12 | not offered | not offered |
| L4 24 GB | 1.5–1.7 | $0.15–0.17 | $0.44 / $0.69 | not offered |
| A100 40 GB | 5.3–5.4 | $0.53–0.54 | 80 GB only: $1.19 / $2.09 (PCIe) | $1.99 |
| H100 80 GB | ~18 | ~$1.80 | PCIe $1.99 / $2.89, SXM $2.69 / $4.39 | PCIe $3.79 |
| G4: RTX PRO 6000 96 GB | 8.7–10 | $0.87–1.00 | $1.69 / $2.69 | not offered |

- **Colab:** compute units cost about $0.10 each ($9.99 per 100 on [Pay As You Go](https://colab.research.google.com/signup)).
  Google doesn't publish the rate per GPU. The CU/hr figures are user measurements from March and July 2026, collected by
  [Fastero](https://fastero.com/blog/google-colab-gpu), plus our own G4 reading of about 10. Several users have reported
  higher rates since late October 2026. `start.sh` prints your live rate once the VM is allocated, and that's the figure to trust.
- **RunPod:** [runpod.io/pricing](https://www.runpod.io/pricing), updated 3 December 2026.
- **Lambda:** [lambda.com/instances](https://lambda.com/instances).

**What the lower price doesn't include.** Colab has no capacity guarantee: G4 and H100 are often busy, and they reportedly
need Colab Pro+. A VM can be reclaimed, and its disk is wiped, so every start downloads the model again, and you pay for
that time. RunPod and Lambda give you persistent disks, reservations and multi-GPU machines. Colab is the cheaper choice for
occasional sessions of an hour or a few on one GPU, most of all on the L4 and G4. On an H100 the gap is small. For an
endpoint that runs all day, a dedicated provider is the better fit.

## Troubleshooting

| symptom | fix |
|---|---|
| `G4 busy (503)` loops for a long time | G4/H100 capacity is scarce at US daytime. Try late night or early morning US time, or use a smaller GPU profile. |
| `colab login` fails or hangs | Run it in a real interactive terminal, not through a non-TTY wrapper. |
| `Colab refused (hard stop)` | Quota, entitlement (plan doesn't include that GPU) or rate limit. Check `colab usage`. |
| `llama-server exited during load` | Usually out of memory: lower `--ctx` or use a smaller quant. The VM's `/content/llm/server.log` tail is printed. |
| endpoint hangs | Always use `curl -m <seconds>`. Check `/tmp/colab-serve-<session>-<port>.log`, then `./tunnel.sh llm 18200 --bg`. |
| `Address already in use` on 18200 | Another tunnel is open: `./stop.sh`, or use `--port`. |
| `HTTP 429 Already-active SSH session` | Colab allows **one SSH connection per VM** and the tunnel holds it. Debug through the kernel instead: `colab exec -s llm -f script.py` (Python, use `subprocess`), or stop the tunnel first. |
| Debug on the VM (tunnel closed) | `ssh -i ~/.ssh/id_ed25519_colab -o "ProxyCommand=colab ssh --proxy-mode -s llm -i ~/.ssh/id_ed25519_colab" root@colab`, then `tail -f /content/llm/server.log` (Maya: `/content/maya-server.log`) |

## Responsible use

The bundled models are **abliterated**: community modifications with refusal behaviour removed.
They'll answer requests that the original models decline, and they have no safety tuning.
You're responsible for how you use them and for complying with the law, the model licenses and
[Google Colab's terms](https://research.google.com/colaboratory/faq.html). This project only automates
infrastructure. It doesn't host, modify or redistribute any model weights. Those are downloaded from
their Hugging Face authors, under their licenses.

## Credits and license

- [alesha-pro/tools `colab-g4-glm53`](https://github.com/alesha-pro/tools/tree/main/colab-g4-glm53) (MIT): the original single-model G4 launcher this project grew from. `remote/provision-maya.sh` is a port of its remote setup script with a pinned Maya version and two config changes (an int8 KV cache and `fit_max_tokens`), and the retry, tunnel and keep-alive design come from it.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server`, [Project Maya](https://github.com/mw00/project-maya), [google-colab-cli](https://github.com/googlecolab/google-colab-cli).
- Model builds by huihui-ai, mradermacher, MikeRoz, groxaxo, tachyphylaxis, and the Qwen, Zhipu (GLM) and Google (Gemma) teams.

MIT License: see [LICENSE](LICENSE).
