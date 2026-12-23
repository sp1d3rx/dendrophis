"""Slash-command dispatch for the ANSI frontend.

Owns ``SlashCommandSpec``, the command table, the dispatcher, and every
``_cmd_*`` handler. ``AnsiApp`` mixes in :class:`AnsiCommands`; the specs and
lookup live here so dispatch metadata and handler implementations stay in one
module. ``AnsiApp`` re-exports ``SLASH_COMMAND_SPECS`` for existing importers.

The mixin relies on AnsiApp providing: ``_session``, ``_show_thoughts``,
``_debug_enabled``, ``_info``, ``_error``, ``_writeln``, ``_ensure_newline``,
and ``_safe_fetch_models``.
"""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from dendrophis.memory.search import MemorySearcher
from dendrophis.session.persister import scan_session_files
from dendrophis.ui.ansi.styles import BOLD, CYAN, DIM, RESET, YELLOW


@dataclass(frozen=True, slots=True)
class SlashCommandSpec:
    """Single source of truth for an ANSI slash command (dispatch, /help, completion)."""

    name: str
    usage: str
    description: str
    handler_name: str
    aliases: tuple[str, ...] = ()


SLASH_COMMAND_SPECS: tuple[SlashCommandSpec, ...] = (
    SlashCommandSpec("help", "/help", "Show this help message", "_cmd_help"),
    SlashCommandSpec(
        "status",
        "/status",
        "Show active model, context usage, tokens, cache, and cost",
        "_cmd_status",
    ),
    SlashCommandSpec("thoughts", "/thoughts [on|off]", "Toggle reasoning output", "_cmd_thoughts"),
    SlashCommandSpec(
        "model",
        "/model [id_or_filter]",
        "Switch to exact model ID or list matching text models (/fav to favorite without switching)",
        "_cmd_model",
    ),
    SlashCommandSpec(
        "fav",
        "/fav [id_or_filter]",
        "Toggle a model as favorite (favorites sort first in pickers)",
        "_cmd_fav",
        aliases=("favorite",),
    ),
    SlashCommandSpec("sessions", "/sessions", "List recent saved sessions", "_cmd_sessions"),
    SlashCommandSpec("memories", "/memories [query]", "List recent memories or search by query", "_cmd_memories"),
    SlashCommandSpec(
        "recall",
        "/recall [hint]",
        "Surface a memory association right now",
        "_cmd_recall",
    ),
    SlashCommandSpec("clear", "/clear", "Clear chat and reset context (re-injects primer)", "_cmd_clear"),
    SlashCommandSpec("fresh", "/fresh", "Clear chat without primer", "_cmd_fresh"),
    SlashCommandSpec("compact", "/compact", "Compact older conversation history", "_cmd_compact"),
    SlashCommandSpec("fork", "/fork [name]", "Fork current context into a new session branch", "_cmd_fork"),
    SlashCommandSpec("origin", "/origin", "Switch to the parent (origin) session of a fork", "_cmd_origin"),
    SlashCommandSpec("export", "/export", "Export conversation to a Markdown file", "_cmd_export"),
    SlashCommandSpec("set", "/set <text>", "Override the last assistant response", "_cmd_set"),
    SlashCommandSpec("normal", "/normal", "Deactivate active skills", "_cmd_normal", aliases=("stop",)),
    SlashCommandSpec("hello", "/hello", "Greeting from Dendrophis", "_cmd_hello"),
    SlashCommandSpec("debug", "/debug", "Toggle debug log lines", "_cmd_debug"),
    SlashCommandSpec("quit", "/quit", "Save session and exit (or Ctrl+D)", "_cmd_quit", aliases=("exit", "q")),
)

_COMMAND_LOOKUP: dict[str, SlashCommandSpec] = {
    alias_or_name: spec for spec in SLASH_COMMAND_SPECS for alias_or_name in (spec.name, *spec.aliases)
}


class AnsiCommands:
    async def _handle_slash_command(self, raw_command: str) -> None:
        parts = raw_command[1:].split(maxsplit=1)
        command_name = parts[0].lower() if parts else ""
        argument_text = parts[1].strip() if len(parts) > 1 else ""

        matched_spec = _COMMAND_LOOKUP.get(command_name)
        if matched_spec is not None:
            handler = getattr(self, matched_spec.handler_name)
            outcome = handler(argument_text)
            if inspect.isawaitable(outcome):
                await outcome
            return

        skill_mgr = self._session.skill_manager
        if skill_mgr is not None:
            skill_obj = skill_mgr.get_skill(command_name)
            if skill_obj is not None:
                skill_args = argument_text.split() if argument_text else []
                skill_mgr.activate(command_name, args=skill_args)
                instructions = skill_mgr.get_instructions()
                intensity_note = f" (intensity: {' '.join(skill_args)})" if skill_args else ""
                self._session.context.append_user(
                    f"[System: Skill '{skill_obj.name}' activated{intensity_note}]\n{instructions}"
                )
                first_desc_line = skill_obj.description.splitlines()[0] if skill_obj.description else ""
                self._info(f"Skill activated: /{skill_obj.name} — {first_desc_line}")
                return

        self._error(f"Unknown command: /{command_name} (try /help)")

    def _cmd_quit(self, _argument_text: str) -> None:
        self._should_exit = True

    def _cmd_help(self, _argument_text: str) -> None:
        thought_state = "full" if self._show_thoughts else "collapsed"
        help_lines = [f"{BOLD}Commands:{RESET}"]
        for spec in SLASH_COMMAND_SPECS:
            desc_text = (
                f"{spec.description} (currently: {thought_state})" if spec.name == "thoughts" else spec.description
            )
            help_lines.append(f"  {spec.usage:<22} {desc_text}")
        help_lines.append(
            f'{DIM}Tips: @path/to/file attaches file content; trailing \\ or """ starts multi-line input; '
            f"Ctrl+C interrupts streaming; Ctrl+C twice (or /quit) exits.{RESET}"
        )
        self._ensure_newline()
        self._writeln("\n".join(help_lines))

    def _cmd_hello(self, _argument_text: str) -> None:
        self._info("Hello! I'm Dendrophis, your coding assistant.")

    def _cmd_status(self, _argument_text: str) -> None:
        stats = self._session.stats
        ctx = self._session.context
        cache_pct = (stats.cached_tokens / stats.prompt_tokens * 100.0) if stats.prompt_tokens > 0 else 0.0
        thought_mode = "full" if self._show_thoughts else "collapsed"
        lines = [
            f"{BOLD}Session:{RESET} {self._session.session_id[:8]}  "
            f"{BOLD}Model:{RESET} {self._session.config.llm.model}  "
            f"{BOLD}Thoughts:{RESET} {thought_mode}",
            f"{BOLD}Context:{RESET} {ctx.token_count:,} / {self._session.config.llm.context_limit:,} "
            f"({ctx.token_pct * 100.0:.1f}%) · {ctx.get_turn_count()} turns",
            f"{BOLD}Tokens:{RESET}  {stats.prompt_tokens:,} in / {stats.completion_tokens:,} out · "
            f"cache {stats.cached_tokens:,} ({cache_pct:.1f}%) · "
            f"{stats.tokens_per_sec:.1f} tok/s · ${stats.total_cost_usd:.4f}",
        ]
        self._ensure_newline()
        self._writeln("\n".join(lines))

    def _cmd_thoughts(self, argument_text: str) -> None:
        lower_arg = argument_text.lower()
        if lower_arg in ("on", "full", "show", "true"):
            self._show_thoughts = True
        elif lower_arg in ("off", "collapse", "collapsed", "hide", "false"):
            self._show_thoughts = False
        else:
            self._show_thoughts = not self._show_thoughts
        mode_label = "full" if self._show_thoughts else "collapsed"
        self._info(f"Thought output: {mode_label}.")

    def _cmd_debug(self, _argument_text: str) -> None:
        self._debug_enabled = not self._debug_enabled
        state_str = "enabled" if self._debug_enabled else "disabled"
        self._info(f"Debug output {state_str}.")

    def _emit_reset_telemetry(self) -> None:
        """Publish updated context and stats snapshots so observers (e.g. WebBridge) stay synced."""
        from dendrophis.events import ContextUpdatedEvent, StatsUpdatedEvent

        self._event_bus.publish(
            ContextUpdatedEvent(
                token_count=self._session.context.token_count,
                token_pct=self._session.context.token_pct,
                turn_count=self._session.context.get_turn_count(),
                full_chat_restored=False,
            )
        )
        self._event_bus.publish(
            StatsUpdatedEvent(
                prompt_tokens=self._session.stats.prompt_tokens,
                completion_tokens=self._session.stats.completion_tokens,
                total_cost_usd=self._session.stats.total_cost_usd,
                tokens_per_sec=0.0,
                time_to_first_token=0.0,
                cached_tokens=self._session.stats.cached_tokens,
            )
        )

    def _cmd_clear(self, _argument_text: str) -> None:
        self._session.reset()
        injection_result = self._session.inject_primer_files()
        self._emit_reset_telemetry()
        suffix = " (primer manifest re-injected)" if injection_result.get("injected") else ""
        self._info(f"Context cleared{suffix}.")

    def _cmd_fresh(self, _argument_text: str) -> None:
        self._session.reset()
        self._emit_reset_telemetry()
        self._info("Context reset (fresh start without primer).")

    async def _cmd_compact(self, _argument_text: str) -> None:
        before_tokens = self._session.context.token_count
        self._info(f"Compacting context ({before_tokens:,} tokens)...")
        await self._session.compact()

    def _cmd_fork(self, argument_text: str) -> None:
        if not self._session.context.messages:
            self._error("Context is empty — send a message before forking.")
            return
        fork_name = argument_text or None
        new_id = self._session.fork(name=fork_name)
        label = f" ({fork_name})" if fork_name else ""
        self._info(f"Forked into new session branch {new_id[:8]}{label}.")

    def _cmd_origin(self, _argument_text: str) -> None:
        if not self._session.parent_session_id:
            self._error("This session is not a fork — no origin to jump to.")
            return
        origin_short_id = self._session.parent_session_id[:8]
        loaded_info = self._session.go_to_origin()
        if not loaded_info:
            self._error(f"Origin session {origin_short_id} not found on disk (may have been pruned).")
            return
        self._session.load_project_primer()
        self._session.inject_primer_files()
        from dendrophis.events import ContextUpdatedEvent

        self._event_bus.publish(
            ContextUpdatedEvent(
                token_count=self._session.context.token_count,
                token_pct=self._session.context.token_pct,
                turn_count=self._session.context.get_turn_count(),
                full_chat_restored=False,
            )
        )
        message_count = loaded_info.get("message_count", 0)
        self._info(f"Switched to origin session {self._session.session_id[:8]} ({message_count} messages).")

    def _cmd_export(self, _argument_text: str) -> None:
        self._export_markdown()

    def _cmd_set(self, argument_text: str) -> None:
        if not argument_text:
            self._info("Usage: /set <replacement_text>")
            return
        if self._session.context.replace_last_assistant(argument_text):
            self._info("Last assistant response overridden.")
        else:
            self._error("No text-only assistant message to override.")

    def _cmd_normal(self, _argument_text: str) -> None:
        skill_mgr = self._session.skill_manager
        if skill_mgr is not None:
            skill_mgr.clear_active()
        self._session.context.append_user("[System: Skills deactivated. Returning to normal mode.]")
        self._info("Skills deactivated.")

    async def _cmd_model(self, argument_text: str) -> None:
        if not self._session.models:
            await self._safe_fetch_models()

        text_models = [model_item for model_item in self._session.models if model_item.is_text_generation]
        favorite_ids = set(self._session.config.llm.favorite_models)
        text_models.sort(key=lambda model_item: (model_item.id not in favorite_ids, model_item.id))
        if not argument_text:
            self._writeln(f"{BOLD}Active model:{RESET} {CYAN}{self._session.config.llm.model}{RESET}")
            for model_item in text_models[:20]:
                marker = "*" if model_item.id == self._session.config.llm.model else " "
                favorite_marker = "\u2605 " if model_item.id in favorite_ids else ""
                ctx_label = f"{model_item.context_window // 1024}k" if model_item.context_window > 0 else "?"
                self._writeln(f"  {marker} {favorite_marker}{model_item.id} {DIM}({ctx_label} ctx){RESET}")
            if len(text_models) > 20:
                self._writeln(f"  {DIM}... {len(text_models) - 20} more (use /model <filter>){RESET}")
            return

        exact_match = next((model_item for model_item in text_models if model_item.id == argument_text), None)
        if exact_match is not None or "/" in argument_text or not text_models:
            self._session.switch_model(argument_text)
            return

        lower_filter = argument_text.lower()
        matches = [model_item for model_item in text_models if lower_filter in model_item.id.lower()]
        if len(matches) == 1:
            self._session.switch_model(matches[0].id)
            return
        if not matches:
            self._session.switch_model(argument_text)
            return

        self._writeln(f"{BOLD}Matching models ({len(matches)}):{RESET}")
        for model_item in matches[:25]:
            self._writeln(f"  - {model_item.id}")

    async def _cmd_fav(self, argument_text: str) -> None:
        favorite_ids = list(self._session.config.llm.favorite_models)
        if not argument_text:
            if not favorite_ids:
                self._info("No favorite models. Use /fav <id_or_filter> to add one.")
                return
            self._writeln(f"{BOLD}Favorite models ({len(favorite_ids)}):{RESET}")
            for favorite_id in favorite_ids:
                self._writeln(f"  \u2605 {favorite_id}")
            return

        if not self._session.models:
            await self._safe_fetch_models()
        text_models = [model_item for model_item in self._session.models if model_item.is_text_generation]
        exact_match = next((model_item for model_item in text_models if model_item.id == argument_text), None)
        if exact_match is not None:
            target_id = exact_match.id
        else:
            lower_filter = argument_text.lower()
            matches = [model_item for model_item in text_models if lower_filter in model_item.id.lower()]
            if not matches:
                self._error(f"No text models match '{argument_text}'.")
                return
            if len(matches) > 1:
                self._writeln(f"{BOLD}Matching models ({len(matches)}):{RESET}")
                for model_item in matches[:25]:
                    self._writeln(f"  - {model_item.id}")
                return
            target_id = matches[0].id

        is_favorite = self._session.toggle_favorite_model(target_id)
        verb = "Added" if is_favorite else "Removed"
        self._info(f"{verb} {target_id} {'to' if is_favorite else 'from'} favorites.")

    async def _cmd_sessions(self, _argument_text: str) -> None:
        sessions_dir = Path.home() / ".config" / "dendrophis" / "sessions"
        if not sessions_dir.exists():
            self._info("No saved sessions directory found.")
            return
        recent_sessions = await asyncio.to_thread(scan_session_files, sessions_dir)
        if not recent_sessions:
            self._info("No saved sessions found.")
            return
        self._writeln(f"{BOLD}Recent sessions:{RESET}")
        for session_entry in recent_sessions[:12]:
            short_id = session_entry["session_id"][:8]
            msg_count = session_entry["message_count"]
            preview_str = (session_entry["preview"] or "(empty)")[:55]
            self._writeln(f"  {CYAN}{short_id}{RESET}  {msg_count:>3} msgs  {DIM}{preview_str}{RESET}")

    async def _cmd_memories(self, query_text: str) -> None:
        memory_store = self._session.memory_store
        if not memory_store:
            self._error("Memory store is not available.")
            return
        if not query_text:
            entries = await asyncio.to_thread(memory_store.list_memories, 10)
            if not entries:
                self._info("No memories stored yet.")
                return
            self._writeln(f"{BOLD}Recent memories ({len(entries)}):{RESET}")
            for memory_entry in entries:
                snippet = " ".join(memory_entry.content.split())[:80]
                tags_str = f" [{', '.join(memory_entry.tags)}]" if memory_entry.tags else ""
                self._writeln(f"  {CYAN}{memory_entry.id[:8]}{RESET}{DIM}{tags_str}{RESET} {snippet}")
            return

        searcher = MemorySearcher(memory_store)
        results = await asyncio.to_thread(searcher.search, query_text, 10)
        if not results:
            self._info(f"No memories matching '{query_text}'.")
            return
        self._writeln(f"{BOLD}Memory matches ({len(results)}):{RESET}")
        for match_result in results:
            snippet = " ".join(match_result.memory.content.split())[:80]
            self._writeln(
                f"  {CYAN}{match_result.memory.id[:8]}{RESET} {YELLOW}({match_result.score:.2f}){RESET} {snippet}"
            )

    async def _cmd_recall(self, hint_text: str) -> None:
        """Force a memory association now instead of waiting for the turn interval."""
        if self._session.association_generator is None:
            self._error("Memory associations are not available (no memory store).")
            return
        # Association runs SQLite + embedding queries; keep the UI thread free.
        # Empty hint passes through raw; the orchestrator resolves it to the last user message.
        surfaced_association = await asyncio.to_thread(self._session.recall_memory, hint_text)
        if surfaced_association is None:
            self._info("No memories to surface right now.")
            return
        self._writeln(
            f"{DIM}this reminds me of{RESET} "
            f"{CYAN}{surfaced_association.memory_summary or surfaced_association.memory_content[:80]}{RESET}"
        )

    def _export_markdown(self) -> None:
        short_id = self._session.session_id[:8]
        timestamp_str = datetime.now().strftime("%Y-%m-%d.%H%M%S")
        export_path = Path(f"session-{short_id}.{timestamp_str}.md")
        markdown_parts = [
            f"# Dendrophis Session Export - {short_id}\n",
            f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
            f"**Model:** {self._session.config.llm.model}\n",
            "---\n",
        ]
        for message in self._session.context.transcript or self._session.context.messages:
            role_title = message.get("role", "unknown").capitalize()
            content_value = message.get("content", "")
            if isinstance(content_value, list):
                content_value = "\n".join(
                    part.get("text", "") for part in content_value if isinstance(part, dict) and part.get("text")
                )
            markdown_parts.append(f"### {role_title}\n")
            if content_value:
                markdown_parts.append(f"{content_value}\n")
            for tool_call in message.get("tool_calls", []):
                function_dict = tool_call.get("function", {})
                markdown_parts.append(f"> **Tool Call:** `{function_dict.get('name')}`\n")
                markdown_parts.append(f"> ```json\n> {function_dict.get('arguments')}\n> ```\n")
            markdown_parts.append("\n")

        try:
            export_path.write_text("\n".join(markdown_parts), encoding="utf-8")
            self._info(f"Session exported to {export_path}")
        except OSError as write_error:
            self._error(f"Export failed: {write_error}")
