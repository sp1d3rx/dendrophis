# dendrophis

A Python-native coding agent with a [Textual](https://textual.textualize.io/) TUI, scrollback-native ANSI REPL, and full browser-based Web Interface. Works with any OpenAI-compatible API endpoint.

![Python](https://img.shields.io/badge/python-3.13%2B-blue) [![License: MPL 2.0](https://img.shields.io/badge/License-MPL_2.0-brightgreen.svg)](LICENSE)

### Web Interface

![Dendrophis Web Chat Interface](screenshots/web_chat.png)

### Observability Dashboard & Web Settings

![Dendrophis Web Observability Dashboard](screenshots/web_dashboard.png)

![Dendrophis Web Settings & Permissions](screenshots/web_settings.png)

### Terminal UI (Textual TUI)

![Dendrophis TUI Interface](screenshots/main_chat.png)

![Dendrophis Settings & Permissions](screenshots/settings_permissions.png)

## Philosophy

Most coding assistants in the terminal are built on TypeScript and Node.js. We think that's backwards.

**Dendrophis is Python-native, for Pythonistas.** Built by Python developers, for Python developers. When your tools speak the same language as your projects, magic happens. No translation layers. No runtime mismatches. Just clean, importable, hackable Python that plays nicely with your virtual environments, your packages, and your way of working.

The terminal isn't a foreign land—it's home. And your coding assistant should feel like it belongs there.

## About

I worked on this project because I wanted a pure python CLI/TUI coding assistant, and now I have it. It has been architected for speed and hackability. Textual gives it its beauty, and color palettes etc. I have profiled this and given a lot of thought into the design, there may be some slow parts, but overall this should be pretty performant. Tested on my M1 MacBook Pro 16gb. If you have any suggestions for how you want it improved, either let me know, or fork it yourself and have a go at it. It is MPL licensed. If you don't know what that means, then please read the license. You can't just do whatever you want, you do have to contribute something back. This is probably not the perfect license for "corporate use" but I don't want to deal with that headache - it's meant for coders who can read python to use. If something blows up it's your own fault - no warranties. Don't save your backups on the same drives that this has access to, and don't just accept all and yolo everything. READ before you accept.

(Yes the below text was written by an LLM - no I don't care if you want to read it or not. I thought it needed a little flavor and this is what you get.)

In the quiet hum of the terminal, where code flows like rivers and commands echo like footsteps, a new companion stirred. Born from the intersection of terminal interfaces and large language models, **Dendrophis** is not just another CLI tool—it's a living, breathing ally for the modern developer.

True to its namesake—the agile tree snake—Dendrophis moves gracefully through your workflow. It listens to your prompts, anticipates your needs, and weaves together context, tools, and real-time feedback into a seamless experience. Beneath its sleek TUI lies a nervous system of event-driven architecture, pulsing with purpose. Panels track tokens, costs, and speed like a hawk's watch, while a modular tool registry expands its reach with every plugin you add.

Dendrophis doesn't just execute—it observes, adapts, and grows. Whether you're debugging at midnight, architecting systems, or simply exploring the edges of AI-assisted development, it's here to guide you through the terminal's dark canopy.

Step into the canopy. Let Dendrophis help you code with clarity, speed, and a touch of wild elegance. 🐍🌿

## Features

- **Context-efficient**: avoids re-sending unchanged files into context, prunes old tool outputs and historical reasoning before compaction, and lets you control thinking retention (`preserve_reasoning`: `always`, `current`, or `never`)
- **Integrated memory system**: sqlite-based with tagging, searching, and auto-surfacing of relevant memories (`search_memory`, `save_memory`, `recall_memory`, `delete_memory`)
- **OpenAI-compatible**: works with DeepInfra, OpenRouter, OpenAI, Ollama, LM Studio, MLX/OMLX, Cloudflare Workers AI, or any OpenAI-compatible endpoint
- **MCP support**: connect stdio or HTTP Model Context Protocol servers; their tools appear alongside the builtins
- **Session save/load & forks**: sessions auto-save on exit (lzma-compressed) and resume by ID; fork a saved session into a new branch to explore alternatives
- **Project primer**: remembers your project across sessions — structure, key files, and understanding. Detects file changes on disk and flags stale entries
- **Model calibration & per-model settings**: `--calibrate MODEL` (with optional `--apply`, or **Recalibrate Model** in Settings) probes a model's real capabilities — context window, tool calling & `tool_mode`, `thinking_start_mode`, `reasoning_effort`, `preserve_reasoning`, prompt caching, `stop` tokens, OpenRouter Responses API, and VLM vision — and recommends config. Per-model LLM parameters (`top_k`, `top_p`, `temperature`, `context_limit`, `thinking_start_mode`, `tool_mode`, etc.) are automatically saved by model name and restored whenever you switch models
- **3-tier prompt caching**: system prompt + tool definitions, stable file blocks, project understanding — plus optional cache refresh on compaction
- **Tool use**: filesystem read/edit/write, sandboxed bash, Python execution, function-level surgical edits for Python files, todo tracking, subagents — all with configurable confirmation
- **Category-based bash permissions**: deny, require-confirmation, or auto-approve bash by operation category (e.g. always approve read-only filesystem ops)
- **Configurable sidebar**: live panels for model, status, primer, tokens, speed, context, temperature, cache, cost, sysinfo, reasoning effort, MCP server state, memory associations, skills, todos, and debug diagnostics — toggle panels and layout under **Settings (`Ctrl+T`) → UI & Panels**
- **Reasoning effort**: click the panel to cycle through reasoning levels for supported models; control whether thoughts persist in context under **Settings (`Ctrl+T`) → LLM → Preserve Reasoning in Context**
- **Built-in skills & themes**: activate prompt skills via slash commands (`/review`, `/py-style`, `/textual`, `/caveman`, `/seo-audit`, `/normal` to clear) and switch Textual color themes live with `/theme`
- **Three interface modes**: full-screen Textual TUI (default), lightweight scrollback-native ANSI mode (`--ansi`, or **Settings (`Ctrl+T`) → UI & Panels → Interface Mode**) with native terminal selection and zero alt-screen flicker, or browser-only headless mode (`--headless`)
- **Web interface & observability dashboard**: launch alongside any terminal mode (`--web`) or standalone (`--headless`) for live chat with slash commands, clipboard image paste & browser-native tool approvals, real-time activity telemetry, execution waterfall & subagent graph, semantic memory insights & tag nebula, workspace file/diff & todo inspector, live model/theme/session/primer pickers, and schema-driven settings (install with the `web` extra)
- **Visual VLM mode** (opt-in): render the system prompt, compacted history, large tool outputs, or user prompts as 8-bit grayscale PNG images for vision-language models (enable under **Settings (`Ctrl+T`) → LLM → Visual VLM Optimizations**)
- **Event-driven architecture**: decoupled event bus with Subscription classes for clean lifecycle management
- **Custom system prompt**: drop a `system.md` in your project root to override the default agent instructions

## Install

**One-liner** (requires [uv](https://github.com/astral-sh/uv)):

```bash
uv tool install git+https://github.com/sp1d3rx/dendrophis
```

With the web interface (`web` extra — FastAPI, Uvicorn, WebSockets):

```bash
uv tool install "dendrophis[web] @ git+https://github.com/sp1d3rx/dendrophis"
```

Or pass the dependencies explicitly:

```bash
uv tool install --with fastapi --with uvicorn --with websockets git+https://github.com/sp1d3rx/dendrophis
```

**Manual** (with [uv](https://github.com/astral-sh/uv)):

```bash
git clone https://github.com/sp1d3rx/dendrophis ~/.dendrophis
cd ~/.dendrophis
uv venv && uv pip install .
# or with the web interface:
uv pip install ".[web]"
# add ~/.dendrophis/.venv/bin to PATH, or symlink:
ln -s ~/.dendrophis/.venv/bin/dendrophis ~/.local/bin/dendrophis
```

## Configuration

On first run, dendrophis writes a default config to `~/.config/dendrophis/config.yaml` and prompts for an API key if none is set.

Press **`Ctrl+T`** anytime in the TUI to open **Settings** and change configuration live (save with **`Ctrl+S`**):

- **LLM** — Base URL, API key, model, subagent model overrides, **Recalibrate Model**, reasoning & tool format, context limit slider, sampling parameters, and Visual VLM toggles
- **UI & Panels** — Interface Mode (`tui` / `ansi`), sidebar position & width, panel checkboxes, and custom colors
- **Caching** — Prompt caching tiers, stable turn thresholds, and **Primer Feature Enabled**
- **General & Tools** — System prompt, memory DB & embeddings settings, session retention, and parallel tool execution
- **MCP Servers** — Add, edit, enable/disable, or delete stdio and HTTP MCP servers
- **Permissions** — Per-tool and per-bash-category allow / confirm / deny rules
- **Advanced (YAML)** — Direct YAML editor with validation and revert, plus a config file switcher at the top

If you prefer configuring via file (or use `--ansi` / `--config`), the YAML structure looks like:

```yaml
llm:
  base_url: "https://api.deepinfra.com/v1/openai"
  api_key: ""           # or set DENDROPHIS_API_KEY env var
  timeout: 120.0
  model: "meta-llama/Meta-Llama-3.1-70B-Instruct"
  code_writer_model: null   # dedicated subagent model (null = same as main)
  code_reviewer_model: null # dedicated code-reviewer model (null = same as main)
  context_limit: 128000
  compaction_threshold: 0.85
  max_tokens: 4096
  temperature: 0.2
  top_k: null
  top_p: 0.95
  reasoning_effort: null    # low / medium / high / none for thinking models
  thinking_start_mode: null # "text", "thinking", or null = auto
  preserve_reasoning: "always"  # always / current / never
  tool_mode: "auto"         # auto (XML for local) / native / xml
```

A full annotated template is in `dendrophis/config/defaults.py`, and ready-made provider examples live in `configs/` (cloudflare, codestral, gemma, lithos, llama, lmstudio, splash).

You can also pass `--config path/to/config.yaml` or `--model model-name` at runtime.

### Provider examples

**OpenRouter** (access to hundreds of models, including free ones):
```yaml
llm:
  base_url: "https://openrouter.ai/api/v1"
  api_key: "sk-or-..."
  model: "openai/gpt-4o-mini"
  context_limit: 128000
```

**Local (OMLX / MLX / LM Studio)**:
```yaml
llm:
  base_url: "http://127.0.0.1:8000/v1"
  api_key: "none"         # local servers accept any dummy string
  model: "your-local-model"
  context_limit: 262144
  thinking_start_mode: "thinking"   # for reasoning models
```

**Ollama** (local):
```yaml
llm:
  base_url: "http://localhost:11434/v1"
  api_key: "ollama"
  model: "llama3.2"
  context_limit: 128000
```

**Cloudflare Workers AI** (see `configs/cloudflare.yaml` for a full example):
```yaml
llm:
  base_url: "https://api.cloudflare.com/client/v4/accounts/YOUR_ACCOUNT_ID/ai/v1"
  api_key: ""   # set DENDROPHIS_API_KEY
  model: "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
  context_limit: 32768
```

### MCP servers

Add and toggle Model Context Protocol servers under **Settings (`Ctrl+T`) → MCP Servers** (`+ Add MCP Server`), or declare them in YAML under `mcp_servers`. Each entry is either a stdio server (`command` + `args`) or an HTTP server (`url`):

```yaml
mcp_servers:
  filesystem:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-filesystem", "/path/to/dir"]
  my-http-server:
    url: "https://example.com/mcp"
```

Connected servers' tools appear alongside the builtins, and the `mcp_status` sidebar panel shows connection health.

## Usage

```
dendrophis [--config PATH] [--model MODEL] [--session ID_OR_PATH] [--fork ID_OR_NAME]

# List saved sessions or forks
dendrophis --list-sessions
dendrophis --list-forks

# Resume a previous session by short ID, full ID, fork name, or file path
dendrophis --session a3f2b1c9

# Fork a saved session into a new branch
dendrophis --fork a3f2b1c9

# Model discovery & calibration
dendrophis --list-models
dendrophis --calibrate MODEL          # probe real capabilities
dendrophis --calibrate MODEL --apply  # probe & write recommendations to active config
dendrophis --model-info MODEL         # show calibrated capabilities
dendrophis --model-config MODEL       # show recommended config
dendrophis --calibrate MODEL --force  # re-calibrate

# Diagnostics & interface modes
dendrophis --doctor                   # check config, LLM, embeddings, and memory DB
dendrophis --ansi                     # lightweight scrollback-native ANSI REPL
dendrophis --tui                      # force full-screen Textual TUI
dendrophis --headless                 # browser-only web UI (no terminal frontend; needs web extra)
dendrophis --debug                    # debug mode + verbose tool execution logging
dendrophis --log                      # verbose tool execution logging
dendrophis --no-parallel-tools        # run tools sequentially
dendrophis --web --web-port 9320      # attach web UI alongside TUI/ANSI (needs web extra)
dendrophis --version
```

Sessions are saved automatically on exit to `~/.config/dendrophis/sessions/` as lzma-compressed JSON (`.json.xz`). The session ID is printed after quitting. Resuming a session restores the full conversation context — the LLM picks up exactly where you left off.

### Project Primer

Dendrophis can remember your project across sessions. The feature is off by default — toggle **Primer Feature Enabled** under **Settings (`Ctrl+T`) → Caching** and save (`Ctrl+S`). Once enabled, the primer auto-saves on the first file mutation in a session, tracking the referenced/modified files and kicking off a background "scout" refresh that generates per-file summaries and a short project narrative. Re-saving is idempotent — unchanged files are not re-scouted.

On subsequent sessions, the primer loads automatically — you'll see a manifest of tracked files with their summaries (full file contents are read on demand). Click the **Primer** sidebar panel in the TUI to inspect or manage tracked files and trigger a refresh, or use `/fresh` to start a chat without injecting the primer.

Primers are stored in `~/.config/dendrophis/primers/` and use content hashing to detect file edits made outside Dendrophis. Stale files are re-scouted automatically on the next primer save.

## License

[Mozilla Public License 2.0](LICENSE)
