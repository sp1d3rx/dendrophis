# Getting Started with Dendrophis + omlx on a MacBook

A quick path from zero to a fully local coding agent on Apple Silicon: omlx serves both the chat LLM and the memory embedding model, dendrophis talks to both over OpenAI-compatible HTTP.

## 1. Prerequisites

- Apple Silicon Mac with enough unified memory for your models (16 GB minimum for ~7-8B models, 32 GB+ comfortable for 26-35B)
- [uv](https://github.com/astral-sh/uv): `curl -LsSf https://astral.sh/uv/install.sh | sh`
- [omlx](https://github.com/ml-explore) (OpenAI-compatible MLX server): `uv tool install omlx` (or see omlx docs for your install method)

## 2. Install dendrophis

```bash
uv tool install git+https://github.com/sp1d3rx/dendrophis
```

On first run dendrophis writes a default config to `~/.config/dendrophis/config.yaml`.

## 3. Serve models with omlx

Grab a chat model and an embedding model, then serve them. omlx exposes an OpenAI-compatible API on port 8000:

```bash
# Chat model (example: a quantized Qwen — pick whatever fits your memory budget)
omlx serve --model Qwen4-35B-A3B-oQ6e-mtp --api-key "$OMLX_API_KEY" --port 8000
```

For embeddings, either serve a second omlx instance on another port or use omlx's embedding endpoint if your build supports multiple models. This guide assumes the same server also serves embeddings (verify with the probe in step 5).

Repo ships launch helpers in `scripts/servers/` (e.g. `launch_omlx_serve.sh`) you can copy and adapt.

Sanity-check the server:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $OMLX_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen4-35B-A3B-oQ6e-mtp", "messages": [{"role": "user", "content": "hi"}]}'
```

## 4. Configure dendrophis

Edit `~/.config/dendrophis/config.yaml` (or start from `configs/omlx.yaml` in the repo):

```yaml
llm:
  base_url: "http://127.0.0.1:8000/v1"
  api_key: "your-omlx-api-key"        # local servers accept any dummy string
  model: "Qwen4-35B-A3B-oQ6e-mtp"
  context_limit: 131072
  tool_mode: auto                      # auto = XML tool format for localhost
  reasoning_effort: high               # for thinking models; low/none for speed
  thinking_start_mode: "thinking"      # if the model emits reasoning tokens

memory:
  # Memory embedding model — any OpenAI-compatible embeddings endpoint
  base_url: "http://localhost:8000/v1"
  api_key: ""                          # empty = falls back to llm.api_key
  model: "Qwen3-Embedding-0.6B-8bit"
  dimension: 1024                      # output dim of the configured model
```

Only `model` names need to match what omlx serves. `dimension` must match the embedding model's true output width (1024 for Qwen3-Embedding-0.6B).

## 5. Verify embeddings

```bash
curl -s http://localhost:8000/v1/embeddings \
  -H "Authorization: Bearer $OMLX_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen3-Embedding-0.6B-8bit", "input": "hello"}' \
  | python3 -c 'import json,sys; print("dim:", len(json.load(sys.stdin)["data"][0]["embedding"]))'
```

Expected output: `dim: 1024`. If your server returns a different width, update `memory.dimension` to match — dendrophis validates the embedder against this value at startup.

## 6. Run

```bash
cd your-project
dendrophis
```

The TUI comes up with a sidebar showing model, tokens, speed, and context. Memories save automatically and now get real vector embeddings — `search_memory` uses hybrid vector + ngram scoring.

## 7. Backfill existing memories (optional)

If you have an older `~/.config/dendrophis/memory.db` whose rows were saved while embeddings were failing (NULL vectors), backfill them from a checkout of the repo:

```bash
.venv/bin/python scripts/backfill_memory_embeddings.py --dry-run   # preview
.venv/bin/python scripts/backfill_memory_embeddings.py             # run it
```

The script re-embeds any rows missing vectors (or with a stale dimension) using your `config.memory` settings.

## Tips

- **Named configs**: keep provider configs in `~/.config/dendrophis/configs/` (e.g. `omlx.yaml`) and launch with `dendrophis --config omlx` — bare names resolve against the repo's `configs/` and your profile dir.
- **Env overrides**: `DENDROPHIS_API_KEY`, `DENDROPHIS_BASE_URL`, `DENDROPHIS_MODEL` override the `llm:` section without editing files.
- **Calibration**: `dendrophis --calibrate MODEL` probes a model's real context window, tool calling, and reasoning support, and recommends config values.
- **Memory model mismatch is safe**: if a memory's stored vector dimension doesn't match the current embedder, search silently falls back to ngram scoring — no crash, no migration. Run the backfill script after changing embedding models.
- **Keep omlx running**: dendrophis expects the server to be up; if embeddings fail, tool calls still work but memory search degrades to ngram until the server returns.