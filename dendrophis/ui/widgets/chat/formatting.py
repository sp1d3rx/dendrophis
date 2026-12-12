"""Markup-safe formatting helpers for chat widget rendering."""

from __future__ import annotations

import json
from pathlib import Path


def _escape_markup_value(value: str) -> str:
    """Escape every square bracket so Textual renders the value as literal text.

    rich.markup.escape only escapes bracket runs that look like markup tags
    (``[dim]``, ``[#f00]``, ...). A raw ``[`` inside a JSON value (e.g.
    ``["a", "b"]``) derails Textual's markup parser, which then leaks a later
    closing tag (``[/cyan]``) as literal text. Escaping all brackets is safe
    for both rich and Textual (``\\[`` renders as a literal bracket).

    Textual parses ``\\[`` as an escaped literal bracket (there is no ``\\\\``
    unescape), so a value ending in a backslash would swallow whatever ``[``
    follows it — including the closing tag. A trailing space breaks the pair;
    it is invisible inside the styled span.
    """
    escaped = value.replace("[", "\\[").replace("]", "\\]")
    if escaped.endswith("\\"):
        escaped += " "
    return escaped


def _format_tool_args(tool_name: str, arguments: str, result_content: str = "") -> str:
    """Return a compact Rich-markup string of key arguments for a tool call."""
    try:
        if not arguments:
            return ""
        arguments_data = json.loads(arguments)
        if not isinstance(arguments_data, dict) or not arguments_data:
            return ""

        if tool_name == "bash":
            command_string = arguments_data.get("command", "")
            if len(command_string) > 60:
                command_string = command_string[:57] + "…"
            if command_string:
                return f" [cyan]{_escape_markup_value(command_string)}[/cyan]"

        if tool_name in ("glob", "ripgrep"):
            pattern_string = arguments_data.get("pattern", "")
            path_string = (
                arguments_data.get("path")
                or arguments_data.get("directory")
                or arguments_data.get("file_path")
                or arguments_data.get("search_path")
            )
            path_suffix = f" [dim]in {_escape_markup_value(str(path_string))}[/dim]" if path_string else ""
            if pattern_string:
                return f" [cyan]{_escape_markup_value(str(pattern_string))}[/cyan]{path_suffix}"

        if tool_name == "search_memory":
            query_input = arguments_data.get("query")
            tags_input = arguments_data.get("tags") or arguments_data.get("tag")
            project_identifier = arguments_data.get("project_id")
            limit_number = arguments_data.get("limit")

            tags_string = ""
            if isinstance(tags_input, list):
                tags_string = ", ".join(str(item) for item in tags_input if item)
            elif tags_input:
                tags_string = str(tags_input)

            parts_list = []
            if query_input:
                query_string = str(query_input)
                if len(query_string) > 60:
                    query_string = query_string[:57] + "…"
                parts_list.append(f"[cyan]{_escape_markup_value(query_string)}[/cyan]")

            if tags_string:
                parts_list.append(f"[dim]({_escape_markup_value(tags_string)})[/dim]")

            if not query_input and not tags_string:
                if project_identifier:
                    parts_list.append(f"[dim]project: {_escape_markup_value(str(project_identifier))}[/dim]")
                if limit_number is not None:
                    parts_list.append(f"[dim]limit: {limit_number}[/dim]")

            if parts_list:
                return " " + " ".join(parts_list)

        if tool_name in ("recall_memory", "delete_memory"):
            memory_identifier = (
                arguments_data.get("memory_id") or arguments_data.get("id") or arguments_data.get("query")
            )
            if memory_identifier:
                memory_string = str(memory_identifier)
                if len(memory_string) > 60:
                    memory_string = memory_string[:57] + "…"
                return f" [cyan]{_escape_markup_value(memory_string)}[/cyan]"

        if tool_name == "save_memory":
            content_input = arguments_data.get("content") or arguments_data.get("memory") or arguments_data.get("text")
            tags_input = arguments_data.get("tags") or arguments_data.get("tag")
            if content_input:
                content_string = str(content_input)
                if len(content_string) > 60:
                    content_string = content_string[:57] + "…"
                tags_suffix = ""
                if tags_input:
                    if isinstance(tags_input, list):
                        tags_string = ", ".join(str(item) for item in tags_input)
                    else:
                        tags_string = str(tags_input)
                    tags_suffix = f" [dim]({_escape_markup_value(tags_string)})[/dim]"
                return f" [cyan]{_escape_markup_value(content_string)}[/cyan]{tags_suffix}"

        if tool_name == "ask_multiple_choice":
            question_input = arguments_data.get("question") or arguments_data.get("prompt")
            if question_input:
                question_string = str(question_input)
                if len(question_string) > 60:
                    question_string = question_string[:57] + "…"
                return f" [cyan]{_escape_markup_value(question_string)}[/cyan]"

        if tool_name == "invoke_subagent":
            agent_name = (
                arguments_data.get("agent")
                or arguments_data.get("subagent")
                or arguments_data.get("role")
                or arguments_data.get("name", "")
            )
            task_description = (
                arguments_data.get("task") or arguments_data.get("prompt") or arguments_data.get("description", "")
            )
            task_string = str(task_description)
            if len(task_string) > 50:
                task_string = task_string[:47] + "…"
            escaped_agent = _escape_markup_value(str(agent_name))
            escaped_task = _escape_markup_value(task_string)
            return f" [cyan]{escaped_agent}[/cyan] [dim]{escaped_task}[/dim]"

        if tool_name in ("execute_code", "python_exec"):
            code_snippet = arguments_data.get("code") or arguments_data.get("script") or arguments_data.get("command")
            if code_snippet:
                code_string = str(code_snippet)
                if len(code_string) > 60:
                    code_string = code_string[:57] + "…"
                return f" [cyan]{_escape_markup_value(code_string)}[/cyan]"

        if tool_name == "todo":
            action_type = arguments_data.get("action", "")
            item_text = arguments_data.get("text") or arguments_data.get("todo_id", "")
            escaped_action = _escape_markup_value(str(action_type))
            escaped_item = _escape_markup_value(str(item_text))
            return f" [cyan]{escaped_action}[/cyan] [dim]{escaped_item}[/dim]"

        if tool_name == "compact_context":
            previous_tokens = arguments_data.get("previous_token_count")
            new_tokens = arguments_data.get("new_token_count")
            reclaimed_tokens = arguments_data.get("tokens_reclaimed")
            if previous_tokens is not None and new_tokens is not None:
                reclaimed_suffix = (
                    f" [green](-{int(reclaimed_tokens):,} reclaimed)[/green]" if reclaimed_tokens is not None else ""
                )
                return f" [cyan]{int(previous_tokens):,} → {int(new_tokens):,}[/cyan]{reclaimed_suffix}"
            original_tokens = arguments_data.get("tokens")
            if original_tokens is not None:
                return f" [dim]({int(original_tokens):,} tokens)[/dim]"
            failure_reason = arguments_data.get("reason")
            if failure_reason:
                return f" [dim]({_escape_markup_value(str(failure_reason))})[/dim]"

        if tool_name in (
            "read",
            "edit",
            "write",
            "analyze_functions",
            "get_function",
            "replace_function",
            "read_file",
            "write_file",
            "edit_function",
            "list_dir",
            "patch",
        ):
            file_path_input = (
                arguments_data.get("file_path")
                or arguments_data.get("path")
                or arguments_data.get("directory")
                or arguments_data.get("dir_path")
                or arguments_data.get("target_file")
            )
            if file_path_input is not None:
                file_path_string = str(file_path_input)
                try:
                    relative_path = str(Path(file_path_string).relative_to(Path.cwd()))
                except (ValueError, TypeError):
                    relative_path = file_path_string
                if len(relative_path) > 60:
                    relative_path = "…" + relative_path[-57:]

                suffix_text = ""
                if tool_name in ("read", "read_file"):
                    showing_lines = None
                    total_lines = None
                    if result_content:
                        try:
                            result_data = json.loads(result_content)
                            showing_lines = result_data.get("showing_lines")
                            total_lines = result_data.get("total_lines")
                        except (json.JSONDecodeError, AttributeError, TypeError):
                            # Result payload is not the expected JSON shape; skip the suffix.
                            pass

                    if showing_lines and total_lines is not None:
                        line_range = f"[{showing_lines}] ({total_lines} lines total)"
                    else:
                        offset_input = arguments_data.get("offset")
                        limit_input = arguments_data.get("limit")

                        if offset_input is None:
                            offset_input = 1
                        if limit_input is None:
                            limit_input = 2000

                        try:
                            offset_number = int(offset_input)
                            if str(limit_input).lower() == "all":
                                line_range = f"[{offset_number}:all]"
                            else:
                                limit_number = int(limit_input)
                                end_line_number = offset_number + limit_number - 1
                                line_range = f"[{offset_number}:{end_line_number}]"
                        except (ValueError, TypeError):
                            line_range = f"[{offset_input}:{limit_input}]"
                    suffix_text = f"[dim] {line_range}[/dim]"
                elif tool_name in ("edit", "edit_function"):
                    if result_content:
                        try:
                            result_data = json.loads(result_content)
                            changes_summary = result_data.get("changes", "")
                            if changes_summary:
                                changes_parts = changes_summary.split("/")
                                if len(changes_parts) == 2:
                                    suffix_text = f" [green]{changes_parts[0]}[/green]/[red]{changes_parts[1]}[/red]"
                                else:
                                    suffix_text = f" [green]{changes_summary}[/green]"
                        except (json.JSONDecodeError, AttributeError, TypeError):
                            # Changes payload is not the expected JSON shape; skip the suffix.
                            pass
                elif tool_name in ("get_function", "replace_function"):
                    function_name = arguments_data.get("function_name", "")
                    if function_name:
                        suffix_text = f" [dim]({function_name})[/dim]"

                return f" [cyan]{_escape_markup_value(relative_path)}[/cyan]{suffix_text}"

        # Fallback 1: check common primary keys
        common_keys = (
            "file_path",
            "path",
            "command",
            "pattern",
            "query",
            "memory_id",
            "agent",
            "question",
            "prompt",
            "code",
            "content",
            "text",
            "directory",
            "target_file",
        )
        for key_name in common_keys:
            value_data = arguments_data.get(key_name)
            if value_data is not None and value_data != "":
                value_string = str(value_data)
                if len(value_string) > 60:
                    value_string = value_string[:57] + "…"
                return f" [cyan]{_escape_markup_value(value_string)}[/cyan]"

        # Fallback 2: key-value summary for any other tool with arguments
        fallback_items = []
        for argument_key, argument_value in arguments_data.items():
            if argument_value is None or argument_value == "":
                continue
            if isinstance(argument_value, (dict, list)):
                value_string = json.dumps(argument_value)
            else:
                value_string = str(argument_value)
            if len(value_string) > 40:
                value_string = value_string[:37] + "…"
            fallback_items.append(
                f"[dim]{_escape_markup_value(str(argument_key))}=[/dim][cyan]{_escape_markup_value(value_string)}[/cyan]"
            )
            if len(fallback_items) >= 3:
                break

        if fallback_items:
            return " " + ", ".join(fallback_items)
    except (json.JSONDecodeError, AttributeError, TypeError):
        # Malformed or unexpected argument payload; render no suffix.
        pass
    return ""
