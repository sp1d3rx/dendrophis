"""LLM model metadata, message helpers, and model-capability heuristics."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from dendrophis.utils import _tool_log

# ---------------------------------------------------------------------------
# Model capability constants — single source of truth
# ---------------------------------------------------------------------------

_TOOL_FAMILIES: tuple[str, ...] = (
    "claude",
    "command-r",
    "deepseek-chat",
    "deepseek-coder",
    "deepseek-r1",
    "deepseek-v3",
    "dolphin",
    "fireworks/firefunction",
    "gemini-1.5",
    "gemini-2.0",
    "gemini-2.5",
    "gemma",
    "gpt-3.5",
    "gpt-4",
    "gpt-5",
    "kimi",
    "llama-3.1",
    "llama-3.2",
    "llama-3.3",
    "ministral",
    "mistral",
    "codestral",
    "nova",
    "o1",
    "o3",
    "o4",
    "olmo",
    "qwen",
)

_CACHING_SUPPORTED: tuple[str, ...] = (
    "claude-",
    "deepseek",
    "gpt-4",
    "gpt-5",
    "kimi",
    "moonshot",
    "mistral",
    "codestral",
    "gemma",
    "qwen",
)

_REASONING_EFFORT_FAMILIES: tuple[str, ...] = (
    "deepseek-r1",
    "deepseek-r2",
    "gemini",
    "gemma",
    "gpt-5",
    "kimi",
    "moonshot",
    "mistral",
    "codestral",
    "o1",
    "o3",
    "o4",
    "qwen",
)


def supports_tools_by_id(model_id: str) -> bool:
    """ID-only heuristic for tool-call support (no provider metadata)."""
    low = model_id.lower()
    if ":free" in low:
        return False
    if any(family in low for family in _TOOL_FAMILIES):
        return True
    if "instruct" in low or "chat" in low or "claude" in low or "glimmer" in low:
        return "llama-2" not in low and "mistral-7b" not in low
    return False


def supports_caching_by_id(model_id: str) -> bool:
    """ID-only heuristic for prompt-cache support."""
    low = model_id.lower()
    return any(pattern in low for pattern in _CACHING_SUPPORTED)


def supports_reasoning_effort_by_id(model_id: str) -> bool:
    """Return True if the model accepts the reasoning_effort parameter."""
    low = model_id.lower()
    return any(pattern in low for pattern in _REASONING_EFFORT_FAMILIES)


def supports_prompt_cache_key_by_id(model_id: str) -> bool:
    """Return True if the model accepts the prompt_cache_key parameter (Mistral/Kimi)."""
    low = model_id.lower()
    prompt_cache_families = ("mistral", "mixtral", "kimi", "moonshot")
    return any(pattern in low for pattern in prompt_cache_families)


def _safe_int(value: Any, default: int = 0) -> int:
    """Parse an integer metadata field safely, returning default for None or invalid values."""
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (ValueError, TypeError):
        return default


# ---------------------------------------------------------------------------
# ModelInfo — metadata for a single model returned by the /v1/models endpoint
# ---------------------------------------------------------------------------


@dataclass
class ModelInfo:
    """Metadata for a single model returned by the /v1/models endpoint."""

    id: str
    context_window: int = 0
    max_completion_tokens: int = 0
    owned_by: str = ""
    type: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_fallback(self) -> bool:
        """True for entries of the hardcoded WELL_KNOWN_MODELS fallback catalog."""
        return bool(self.extra.get("is_fallback"))

    @property
    def is_text_generation(self) -> bool:
        if self.context_window > 0:
            low_id = self.id.lower()
            exclude_patterns = (
                "sdxl",
                "sd-",
                "flux",
                "whisper",
                "tts",
                "embed",
                "stable-diffusion",
                "dall-e",
                "cogview",
                "multimodal",
                "vision",
                "blur_background",
                "expand",
                "crystal",
                "depth",
                "upscale",
                "outpaint",
                "inpainting",
            )
            return not any(pattern in low_id for pattern in exclude_patterns)

        metadata = self.extra.get("metadata") or {}
        raw_tags = metadata.get("tags") or []
        tags = [str(tag).lower() for tag in raw_tags] if isinstance(raw_tags, list) else []
        if any(tag in tags for tag in ("reasoning", "prompt_cache", "roleplay", "chat", "text")):
            return True

        model_type = str(self.type or self.extra.get("type", "")).lower()
        if model_type in ("text-generation", "chat", "text"):
            return True

        well_known = (
            "gpt",
            "claude",
            "llama",
            "qwen",
            "mistral",
            "mixtral",
            "deepseek",
            "nova",
            "olmo",
            "gemma",
            "phi",
            "devstral",
            "dolphin",
            "command",
            "grok",
            "nemotron",
            "smollm",
            "granite",
            "yi",
            "internlm",
            "falcon",
            "stablelm",
        )
        return any(pattern in self.id.lower() for pattern in well_known)

    def _pricing(self) -> dict[str, Any]:
        """Return the raw pricing dict from the /models endpoint (USD per token)."""
        metadata = self.extra.get("metadata") or {}
        pricing = metadata.get("pricing") or self.extra.get("pricing") or {}
        return pricing if isinstance(pricing, dict) else {}

    @staticmethod
    def _per_token(pricing: dict[str, Any], *keys: str) -> float:
        """Return the first positive numeric price among keys (USD per token).

        Invariant: all pricing values from /models endpoints are USD per token.
        This is the API convention — note that OpenRouter's *website* displays
        per-million prices while its API returns per-token. If a provider reports
        different units, normalize at the source before values reach ModelInfo;
        never guess units from value magnitude.
        """
        for key in keys:
            raw = pricing.get(key)
            if raw is None:
                continue
            try:
                value = float(raw)
            except (ValueError, TypeError):
                continue
            if value > 0:
                return value
        return 0.0

    @property
    def input_cost_per_token(self) -> float:
        """USD per uncached input/prompt token."""
        return self._per_token(self._pricing(), "prompt", "input", "input_tokens")

    @property
    def output_cost_per_token(self) -> float:
        """USD per output/completion token."""
        return self._per_token(self._pricing(), "completion", "output", "output_tokens")

    @property
    def cache_read_cost_per_token(self) -> float:
        """USD per cached (cache-read) input token. Falls back to the input price."""
        cache_read = self._per_token(self._pricing(), "input_cache_read", "cache_read", "cached")
        return cache_read if cache_read > 0 else self.input_cost_per_token

    @property
    def cost_per_1k(self) -> float:
        """Blended USD per 1k tokens (average of input/output), for display/back-compat."""
        input_val = self.input_cost_per_token
        output_val = self.output_cost_per_token
        if input_val <= 0 and output_val <= 0:
            return 0.0
        avg_per_token = (input_val + output_val) / 2
        return avg_per_token * 1000

    @property
    def cost_per_1m(self) -> float:
        return self.cost_per_1k * 1000

    @property
    def quant(self) -> str:
        low = self.id.lower()
        for quant_type in ("fp8", "fp16", "bf16", "awq", "gptq", "q8", "q4", "gguf", "int8", "int4"):
            if quant_type in low:
                return quant_type.upper()
        return ""

    @property
    def supports_tools(self) -> bool:
        if ":free" in self.id.lower():
            return False
        if supports_tools_by_id(self.id):
            return True
        metadata = self.extra.get("metadata") or {}
        supported_features = metadata.get("supported_features") or []
        supported_params = self.extra.get("supported_parameters") or []
        if isinstance(supported_features, list) and any(
            feature in supported_features for feature in ("tools", "tool_use", "function_calling")
        ):
            return True
        return isinstance(supported_params, list) and any(
            param_name in supported_params for param_name in ("tools", "tool_choice")
        )

    @property
    def supports_caching(self) -> bool:
        if supports_caching_by_id(self.id):
            return True
        metadata = self.extra.get("metadata") or {}
        raw_tags = metadata.get("tags") or []
        tags = [str(tag).lower() for tag in raw_tags] if isinstance(raw_tags, list) else []
        return "prompt_cache" in tags

    @property
    def supports_reasoning_effort(self) -> bool:
        return supports_reasoning_effort_by_id(self.id)

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> ModelInfo:
        metadata = data.get("metadata") or {}
        context_length = (
            data.get("context_length")
            or metadata.get("context_length")
            or data.get("context_window")
            or data.get("context_res")
            or data.get("max_position_embeddings")
            or data.get("max_context_length")
            or data.get("max_model_len")
            or 0
        )
        return cls(
            id=str(data.get("id") or ""),
            context_window=_safe_int(context_length, 0),
            max_completion_tokens=_safe_int(metadata.get("max_tokens"), 0),
            owned_by=str(data.get("owned_by") or ""),
            type=str(data.get("type") or ""),
            extra=data,
        )


# Fallback catalog used when the /models endpoint is unreachable. Entries carry
# ``is_fallback=True`` in extra so consumers (e.g. the model switcher) can tell
# these hardcoded defaults apart from models actually served by the API,
# without relying on the list's length.
WELL_KNOWN_MODELS = [
    ModelInfo(id="gpt-4o", context_window=128000, owned_by="openai", extra={"is_fallback": True}),
    ModelInfo(id="gpt-4o-mini", context_window=128000, owned_by="openai", extra={"is_fallback": True}),
    ModelInfo(
        id="claude-3-5-sonnet-20241022", context_window=200000, owned_by="anthropic", extra={"is_fallback": True}
    ),
    ModelInfo(
        id="meta-llama/Meta-Llama-3.1-405B-Instruct",
        context_window=128000,
        owned_by="meta",
        extra={"is_fallback": True},
    ),
    ModelInfo(
        id="meta-llama/Meta-Llama-3.1-70B-Instruct",
        context_window=128000,
        owned_by="meta",
        extra={"is_fallback": True},
    ),
    ModelInfo(
        id="meta-llama/Meta-Llama-3.1-8B-Instruct",
        context_window=128000,
        owned_by="meta",
        extra={"is_fallback": True},
    ),
]


def make_user_message(content: str, images: list[str] | tuple[str, ...] | None = None) -> dict[str, Any]:
    """Build an OpenAI-format user message dict with timestamp.

    ``images`` carries data-URI attachments; when present the message uses
    OpenAI multimodal content parts (a text block plus one image_url block
    per attachment). Without images the classic string content is kept.
    """
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M %Z").strip()
    text_content = f"[{timestamp_str}] {content}"
    if not images:
        return {"role": "user", "content": text_content}
    content_parts: list[dict[str, Any]] = [{"type": "text", "text": text_content}]
    content_parts.extend({"type": "image_url", "image_url": {"url": image_uri}} for image_uri in images)
    return {"role": "user", "content": content_parts}


def make_assistant_message(
    content: str | None,
    tool_calls: list[dict[str, Any]] | None = None,
    reasoning_content: str | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-format assistant message dict, optionally with tool calls or reasoning."""
    final_content = content
    if tool_calls and (not content or not content.strip()):
        final_content = None
    elif not final_content:
        final_content = ""

    msg: dict[str, Any] = {"role": "assistant", "content": final_content}
    if tool_calls:
        if os.environ.get("DENDROPHIS_TOOL_LOG") == "1":
            _tool_log("=== ASSISTANT MESSAGE WITH TOOL CALLS ===")
            content_preview = final_content[:50] if final_content else ""
            _tool_log(
                f"Assistant content: {content_preview}{'...' if final_content and len(final_content) > 50 else ''}"
            )
            _tool_log(f"Tool calls: {len(tool_calls)}")
            for call_idx, tool_call_entry in enumerate(tool_calls):
                func = tool_call_entry.get("function", {})
                _tool_log(f"  Tool {call_idx + 1}: {func.get('name')}")
                args = func.get("arguments", "")
                _tool_log(f"    Arguments: {args[:100]}{'...' if len(args) > 100 else ''}")

        for tool_call_entry in tool_calls:
            tc_name = tool_call_entry.get("function", {}).get("name", "")
            if len(tc_name) == 9 and all(hex_char in "0123456789abcdef" for hex_char in tc_name):
                raise ValueError(
                    f"Tool name cannot be hashed ID: {tc_name}. This indicates a bug in tool call processing."
                )
        msg["tool_calls"] = tool_calls
    if reasoning_content:
        msg["reasoning_content"] = reasoning_content
    return msg


def make_tool_result_message(tool_call_id: str, name: str, content: Any) -> dict[str, Any]:
    """Build an OpenAI-format tool result message dict."""
    if not isinstance(content, str):
        try:
            content = json.dumps(content)
        except (TypeError, ValueError):
            content = str(content)

    if len(name) == 9 and all(hex_char in "0123456789abcdef" for hex_char in name):
        raise ValueError(f"Tool name cannot be hashed ID: {name}. This indicates a bug in tool call processing.")

    return {"role": "tool", "tool_call_id": tool_call_id, "name": name, "content": content}
