# Getting Started: dendrophis + omlx on a MacBook (fully local)

End-to-end walkthrough: install omlx, download a chat LLM (e.g. Qwen4-35B) and an embedding model, serve them, and wire dendrophis up — all local, no cloud API keys.

Tested on Apple Silicon (M-series). Models below are examples; pick sizes that fit your unified memory.

---

## 1. Install the tooling

```bash
# uv (Python package manager — required for dendrophis)
curl -LsSf https://astral.sh/uv/install.sh | sh

# omlx — OpenAI-compatible LLM server for Apple Silicon
brew install jundot/omlx/omlx        # formula lives in the jundot tap
omlx --version                       # verify

# dendrophis
uv tool install git+https://github.com/sp1d3rx/dendrophis
dendrophis --version
```

First run of `dendrophis` writes a default config to `~/.config/dendrophis/config.yaml`.

## 2. Start the omlx server

`omlx serve` is a **multi-model** server: it auto-discovers every model directory under `~/.omlx/models/` and serves all of them (chat and embedding) on one OpenAI-compatible endpoint.

```bash
omlx serve --port 8000 --api-key "$(openssl rand -hex 12)"
```

Notes:
- Default model dir is `~/.omlx/models` (override with `--model-dir`).
- `--api-key` is only required for non-loopback binds, but dendrophis sends one anyway — generate and keep it.
- Models load lazily with LRU memory management; you don't need to preload.
- Alternative: `omlx start` runs it as a managed background server (the macOS app flow).
- Keep the server running in a terminal/tab; dendrophis expects it to be up.

## 3. Download models

omlx discovers models from subdirectories, each with `config.json` + `*.safetensors`. Two easy ways to get them:

**Option A — huggingface-cli (any MLX model):**

```bash
uv tool install "huggingface_hub[cli]"

mkdir -p ~/.omlx/models
hf download mlx-community/Qwen3-4B-MLX-8bit \
  --local-dir ~/.omlx/models/Qwen3-4B-MLX-8bit

hf download mlx-community/Qwen3-Embedding-0.6B-8bit \
  --local-dir ~/.omlx/models/Qwen3-Embedding-0.6B-8bit
```

**Option B — LM Studio:** download models in the LM Studio GUI (they land in `~/.lmstudio/models/...`), then either point omlx at that tree with `--model-dir` or copy/symlink the model folders into `~/.omlx/models/`.

**Model picks:**

| Role | Example | Size / RAM | Notes |
|---|---|---|---|
| Chat LLM (small) | `mlx-community/Qwen3-4B-MLX-8bit` | ~4 GB | fine on 16 GB machines |
| Chat LLM (big) | `Qwen4-35B-A3B-oQ6e-mtp` (MoE, ~4B active) | ~20-24 GB | needs 32 GB+; MTP variant is faster |
| Embeddings | `Qwen3-Embedding-0.6B-8bit` | ~0.6 GB | 1024-dim output |

Browse `mlx-community` on Hugging Face for more (search "MLX").

Restart `omlx serve` (or hit its model list) so it picks up new directories.

## 4. Verify the server

```bash
KEY="your-api-key-from-step-2"

# What's being served?
curl -s http://localhost:8000/v1/models -H "Authorization: Bearer $KEY" \
  | python3 -m json.tool

# Chat completion works?
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model": "Qwen3-4B-MLX-8bit", "messages": [{"role": "user", "content": "hi"}]}'

# Embeddings work? Note the dimension!
curl -s http://localhost:8000/v1/embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model": "Qwen3-Embedding-0.6B-8bit", "input": "hello"}' \
  | python3 -c 'import json,sys; print("dim:", len(json.load(sys.stdin)["data"][0]["embedding"]))'
```

Expected embedding output: `dim: 1024`. If your embedding model differs, note its real output width — dendrophis validates against `memory.dimension`.

## 5. Configure dendrophis

Edit `~/.config/dendrophis/config.yaml` (or copy `configs/omlx.yaml` from the repo as a starting point):

```yaml
llm:
  base_url: "http://127.0.0.1:8000/v1"
  api_key: "your-api-key-from-step-2"
  model: "Qwen3-4B-MLX-8bit"          # must match an id from /v1/models
  context_limit: 32768                # match the model's max_model_len
  tool_mode: auto                     # auto = XML tool format on localhost
  thinking_start_mode: "thinking"     # if the model emits reasoning tokens
  reasoning_effort: high              # or low/none for speed

memory:
  # Memory embeddings — same server, different model
  base_url: "http://localhost:8000/v1"
  api_key: ""                         # empty = falls back to llm.api_key
  model: "Qwen3-Embedding-0.6B-8bit"
  dimension: 1024                     # output width from the step-4 probe
```

## 6. Run

```bash
cd your-project
dendrophis
```

Memories now save with real vector embeddings, and `search_memory` does hybrid vector + ngram scoring against your local models.

## 7. Backfill memories from before (optional)

Older `~/.config/dendrophis/memory.db` rows saved while embeddings were failing have NULL vectors. From a checkout of the repo:

```bash
.venv/bin/python scripts/backfill_memory_embeddings.py --dry-run   # preview count
.venv/bin/python scripts/backfill_memory_embeddings.py             # embed them
```

Re-runnable any time you change the embedding model (it also re-embeds rows whose dimension no longer matches).

---

## Tips

- **Named configs**: drop provider configs in `~/.config/dendrophis/configs/` (e.g. `omlx.yaml`) and run `dendrophis --config omlx` — bare names resolve against the repo's `configs/` and your profile dir.
- **Env overrides**: `DENDROPHIS_API_KEY`, `DENDROPHIS_BASE_URL`, `DENDROPHIS_MODEL` override the `llm:` section without touching files.
- **Calibrate**: `dendrophis --calibrate MODEL` probes a model's real context window, tool calling, and reasoning support and recommends config values.
- **Dim mismatch is safe**: if stored vectors don't match the current embedder's dimension, search silently degrades to ngram scoring — nothing crashes. Change embedding models → re-run the backfill.
- **Memory pressure**: 35B-class models + embeddings on a 16 GB machine will thrash. omlx's `--memory-guard` flag (default on) protects against OOM; use smaller models or `--memory-guard aggressive` if needed.