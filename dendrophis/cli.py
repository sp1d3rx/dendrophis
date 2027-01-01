"""CLI entry point."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import lzma
import os
import sys
from pathlib import Path
from typing import Any

from dendrophis import __version__
from dendrophis.utils import ensure_secure_dir, ensure_secure_file

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dendrophis",
        description="Python-native terminal coding agent",
    )
    parser.add_argument(
        "-c",
        "--config",
        metavar="PATH",
        help="Path to config.yaml (overrides default search)",
    )
    parser.add_argument(
        "-m",
        "--model",
        metavar="MODEL",
        help="Model to use (overrides config)",
    )
    session_group = parser.add_mutually_exclusive_group()
    session_group.add_argument(
        "-s",
        "--session",
        metavar="ID_OR_PATH",
        help="Session ID (short or full), fork name, or path to session file",
    )
    session_group.add_argument(
        "-f",
        "--fork",
        metavar="ID_OR_NAME",
        help="Fork context from a saved session or fork name into a new session branch",
    )
    oneshot_group = parser.add_mutually_exclusive_group()
    oneshot_group.add_argument(
        "-l",
        "--list-sessions",
        action="store_true",
        help="List available saved sessions and exit",
    )
    oneshot_group.add_argument(
        "-F",
        "--list-forks",
        action="store_true",
        help="List available saved forks and exit",
    )
    oneshot_group.add_argument(
        "-C",
        "--calibrate",
        metavar="MODEL",
        help="Calibrate a model: detect capabilities and test parameter support",
    )
    oneshot_group.add_argument(
        "-M",
        "--list-models",
        action="store_true",
        help="List available models from the configured provider",
    )
    oneshot_group.add_argument(
        "-I",
        "--model-info",
        metavar="MODEL",
        help="Show detailed capability info for a model (requires prior calibration)",
    )
    oneshot_group.add_argument(
        "-K",
        "--model-config",
        metavar="MODEL",
        help="Show recommended config for a model (requires prior calibration)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-calibration (use with --calibrate)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write calibrated LLM recommendations to the active config YAML (use with --calibrate)",
    )
    parser.add_argument(
        "-d",
        "--debug",
        action="store_true",
        help="Enable debug mode and detailed tool execution logging",
    )
    parser.add_argument(
        "-L",
        "--log",
        action="store_true",
        help="Enable detailed tool execution logging",
    )
    parser.add_argument(
        "--no-parallel-tools",
        action="store_true",
        help="Execute tools sequentially instead of in parallel",
    )
    ui_mode_group = parser.add_mutually_exclusive_group()
    ui_mode_group.add_argument(
        "-a",
        "--ansi",
        action="store_true",
        help="Use minimal scrollback-native ANSI terminal interface instead of full-screen TUI",
    )
    ui_mode_group.add_argument(
        "-t",
        "--tui",
        action="store_true",
        help="Use full-screen Textual TUI interface (overrides ui.mode: ansi in config)",
    )
    ui_mode_group.add_argument(
        "--headless",
        action="store_true",
        help="Run without a terminal frontend: web UI only, tool approvals prompted in the terminal",
    )
    ui_mode_group.add_argument(
        "--web-host",
        action="store_true",
        help="Same as --headless, but bind the web UI to 0.0.0.0 (all interfaces; use on trusted networks only)",
    )
    parser.add_argument(
        "--osc",
        action="store_true",
        help="Emit OSC 7501 program status (working/blocked/done/error) in headless mode",
    )
    parser.add_argument(
        "-w",
        "--web",
        action="store_true",
        help="Enable web observability interface",
    )
    parser.add_argument(
        "--web-port",
        type=int,
        default=9320,
        metavar="PORT",
        help="Port for web observability interface (default: 9320)",
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    oneshot_group.add_argument(
        "--doctor",
        action="store_true",
        help="Run setup health checks (config, LLM, embeddings, memory DB) and exit",
    )
    return parser


def _read_session_archive(session_file: Path) -> dict[str, Any]:
    """Read and parse a plain or LZMA-compressed session archive."""
    if session_file.suffix == ".xz":
        with lzma.open(session_file, "rb") as file_handle:
            return json.loads(file_handle.read().decode("utf-8"))
    return json.loads(session_file.read_text(encoding="utf-8"))


def _sorted_session_files(sessions_dir: Path) -> list[Path]:
    """Return saved session files ordered newest-first."""
    dated_files: list[tuple[float, Path]] = []
    for session_file in sessions_dir.glob("session-*.json*"):
        if not session_file.name.endswith((".json", ".json.xz")):
            continue
        try:
            dated_files.append((session_file.stat().st_mtime, session_file))
        except OSError:
            continue
    dated_files.sort(key=lambda entry: entry[0], reverse=True)
    return [session_file for _mtime, session_file in dated_files]


def _list_sessions() -> None:
    """List available saved sessions."""
    sessions_dir = Path.home() / ".config" / "dendrophis" / "sessions"
    if not sessions_dir.exists():
        print("No saved sessions found.")
        return

    session_files = _sorted_session_files(sessions_dir)
    if not session_files:
        print("No saved sessions found.")
        return

    print(f"{'Session ID':12} {'Fork Name':18} {'Date':20} {'Model':32} {'Messages':>8}")
    print("-" * 95)
    for session_file in session_files[:20]:
        try:
            archive_payload = _read_session_archive(session_file)
            session_id = archive_payload.get("session_id", "unknown")[:8]
            fork_name = (archive_payload.get("fork_name") or "")[:16]
            timestamp = archive_payload.get("timestamp", "unknown")[:19].replace("T", " ")
            model = archive_payload.get("model", "unknown")[:30]
            message_count = sum(1 for message in archive_payload.get("messages", []) if message.get("role") != "system")
            print(f"{session_id:12} {fork_name:18} {timestamp:20} {model:32} {message_count:>8}")
        except Exception as read_error:
            print(f"Warning: skipping unreadable session file {session_file.name}: {read_error}", file=sys.stderr)
            continue


def _list_forks() -> None:
    """List available saved forks."""
    sessions_dir = Path.home() / ".config" / "dendrophis" / "sessions"
    if not sessions_dir.exists():
        print("No saved forks found.")
        return

    session_files = _sorted_session_files(sessions_dir)
    if not session_files:
        print("No saved forks found.")
        return

    forks_found = False
    print(f"{'Fork Name':20} {'Session ID':12} {'Date':20} {'Model':30} {'Messages':>8}")
    print("-" * 95)
    for session_file in session_files:
        try:
            archive_payload = _read_session_archive(session_file)
            fork_name = archive_payload.get("fork_name")
            if not fork_name:
                continue

            forks_found = True
            session_id = archive_payload.get("session_id", "unknown")[:8]
            timestamp = archive_payload.get("timestamp", "unknown")[:19].replace("T", " ")
            model = archive_payload.get("model", "unknown")[:28]
            message_count = sum(1 for message in archive_payload.get("messages", []) if message.get("role") != "system")
            print(f"{fork_name[:20]:20} {session_id:12} {timestamp:20} {model:30} {message_count:>8}")
        except Exception as read_error:
            print(f"Warning: skipping unreadable session file {session_file.name}: {read_error}", file=sys.stderr)
            continue

    if not forks_found:
        print("No named forks found.")


def _resolve_session(id_or_path: str) -> str:
    """Resolve a session ID, fork name, or file path to an absolute path."""
    file_path = Path(id_or_path).expanduser()
    if file_path.exists():
        return str(file_path)

    sessions_dir = Path.home() / ".config" / "dendrophis" / "sessions"
    if not sessions_dir.exists():
        print(f"No session found for: {id_or_path}", file=sys.stderr)
        sys.exit(1)

    matches = sorted(
        sessions_dir.glob(f"session-{id_or_path}*.json*"),
        key=lambda session_file: session_file.stat().st_mtime,
        reverse=True,
    )
    if matches:
        return str(matches[0])

    for session_file in _sorted_session_files(sessions_dir):
        try:
            archive_payload = _read_session_archive(session_file)
            if archive_payload.get("fork_name") == id_or_path:
                return str(session_file)
            if archive_payload.get("session_id", "").startswith(id_or_path):
                return str(session_file)
        except Exception as read_error:
            print(f"Warning: skipping unreadable session file {session_file.name}: {read_error}", file=sys.stderr)
            continue

    print(f"No session found for: {id_or_path}", file=sys.stderr)
    sys.exit(1)


def _cmd_doctor(config_path: str | None = None) -> None:
    """Run setup health checks and report pass/fail for each."""
    import httpx

    from dendrophis.config.loader import ConfigLoader

    results: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append((name, ok, detail))

    # 1. Config file
    try:
        loader = ConfigLoader.load(config_path=config_path)
        config = loader.config
        path = loader._path
        try:
            display = f"~/{path.relative_to(Path.home())}"
        except ValueError:
            display = str(path)
        record("Config file", True, display)
    except Exception as config_error:
        record("Config file", False, str(config_error))
        _print_doctor_results(results)
        sys.exit(1)

    # 2. LLM endpoint
    llm_base = config.llm.base_url.rstrip("/")
    if not llm_base.endswith("/v1"):
        llm_base += "/v1"
    llm_key = config.llm.api_key or "dummy"
    try:
        resp = httpx.get(f"{llm_base}/models", headers={"Authorization": f"Bearer {llm_key}"}, timeout=5.0)
        resp.raise_for_status()
        models = [m.get("id", "?") for m in resp.json().get("data", [])]
        model_ok = config.llm.model in models if models else False
        if model_ok:
            record(
                "LLM endpoint",
                True,
                f"{config.llm.base_url} — model '{config.llm.model}' available ({len(models)} models)",
            )
        elif models:
            available = ", ".join(models[:5])
            record(
                "LLM endpoint",
                False,
                f"{config.llm.base_url} reachable but model '{config.llm.model}' not in list. Available: {available}",
            )
        else:
            record("LLM endpoint", True, f"{config.llm.base_url} reachable (no model list returned)")
    except Exception as llm_error:
        record("LLM endpoint", False, f"{config.llm.base_url} — {llm_error}")

    # 3. Embeddings endpoint
    mem_base = config.memory.base_url.rstrip("/")
    mem_key = config.memory.api_key or config.llm.api_key or "dummy"
    if not mem_base or not config.memory.model:
        record("Embeddings", False, "Not configured (memory.base_url / memory.model empty)")
    else:
        if not mem_base.endswith("/v1"):
            mem_base += "/v1"
        headers = {"Authorization": f"Bearer {mem_key}"}
        try:
            resp = httpx.get(f"{mem_base}/models", headers=headers, timeout=5.0)
            resp.raise_for_status()
            models = [m.get("id", "?") for m in resp.json().get("data", [])]
            if models and config.memory.model not in models:
                record(
                    "Embeddings",
                    False,
                    f"{config.memory.base_url} — model '{config.memory.model}' not found. "
                    f"Available: {', '.join(models[:5])}",
                )
            else:
                # A model in /models is not proof the endpoint can embed — send a real probe.
                probe = httpx.post(
                    f"{mem_base}/embeddings",
                    headers=headers,
                    json={"model": config.memory.model, "input": "dendrophis doctor probe"},
                    timeout=10.0,
                )
                probe.raise_for_status()
                vector = probe.json()["data"][0]["embedding"]
                record(
                    "Embeddings",
                    True,
                    f"{config.memory.base_url} — model '{config.memory.model}' embedded a probe "
                    f"({len(vector)}-dim vector)",
                )
        except Exception as embed_error:
            record("Embeddings", False, f"{config.memory.base_url} — {embed_error}")

    # 4. Memory DB
    db_path = Path(str(config.memory_db)).expanduser()
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        probe = db_path.parent / ".doctor_write_test"
        probe.write_text("")
        probe.unlink()
        if db_path.exists():
            size_kb = db_path.stat().st_size // 1024
            record("Memory DB", True, f"{db_path} ({size_kb} KB)")
        else:
            record("Memory DB", True, f"{db_path} (will be created on first use)")
    except OSError as db_error:
        record("Memory DB", False, f"{db_path} — {db_error}")

    _print_doctor_results(results)
    failures = sum(1 for _, ok, _ in results if not ok)
    sys.exit(1 if failures else 0)


def _print_doctor_results(results: list[tuple[str, bool, str]]) -> None:
    print()
    print("  Dendrophis Doctor")
    print("  " + "=" * 50)
    for name, ok, detail in results:
        status = "\u2713" if ok else "\u2717"
        print(f"  {status} {name:20} {detail}")
    print()
    failures = sum(1 for _, ok, _ in results if not ok)
    if failures:
        print(f"  {failures} check(s) failed. See above for details.")
    else:
        print("  All checks passed.")
    print()


def _cmd_calibrate(
    model_id: str,
    config_path: str | None = None,
    force: bool = False,
    apply_config: bool = False,
) -> None:
    """Calibrate a model, display results, and optionally update the active config YAML."""
    if config_path:
        os.environ["DENDROPHIS_CONFIG"] = config_path

    from dendrophis.config.loader import ConfigLoader
    from dendrophis.llm.calibration import (
        apply_recommended_config_to_loader,
        calibrate_model,
        format_yaml_scalar,
    )

    loader: ConfigLoader | None = None
    try:
        loader = ConfigLoader.load(config_path=config_path).loader
    except Exception as load_error:
        if config_path or apply_config:
            print(f"Error loading config: {load_error}", file=sys.stderr)
            sys.exit(1)

    async def run() -> None:
        try:
            capabilities = await calibrate_model(
                model_id=model_id,
                base_url=loader.config.llm.base_url if loader is not None else "",
                api_key=loader.config.llm.api_key if loader is not None else "",
                force=force,
            )
            print(capabilities)

            recommended = capabilities.get_recommended_config()
            if recommended:
                target_label = f" (target: {loader.path})" if loader is not None else ""
                print(f"\nRecommended llm overrides{target_label}:")
                for key, value in recommended.items():
                    if not key.startswith("_"):
                        print(f"  {key}: {format_yaml_scalar(value)}")

            if apply_config and loader is not None:
                from dendrophis.llm.calibration import diff_calibration_changes, format_calibration_changes

                if loader.config.llm.model != model_id:
                    loader.switch_model_profile(model_id, persist=False)
                raw_llm = loader._raw.get("llm") if isinstance(loader._raw.get("llm"), dict) else {}
                yaml_changes = diff_calibration_changes(capabilities, raw_llm)
                applied = apply_recommended_config_to_loader(capabilities, loader)
                if yaml_changes:
                    changes_text = format_calibration_changes(yaml_changes)
                    print(f"\nUpdated {loader.path} (model: {model_id}): {changes_text}")
                elif applied:
                    print(f"\n{loader.path} already matches calibrated settings for {model_id}")
                else:
                    print(f"\nNo settings needed updating in {loader.path}")
        except Exception as error:
            logger.error("Error calibrating model: %s", error, exc_info=True)
            print(f"Error: {error}", file=sys.stderr)
            sys.exit(1)

    asyncio.run(run())


def _cmd_list_models(config_path: str | None = None) -> None:
    """List available models from the provider."""
    if config_path:
        os.environ["DENDROPHIS_CONFIG"] = config_path

    from dendrophis.config.loader import ConfigLoader
    from dendrophis.llm.calibration import (
        ModelOverrideStore,
        format_model_list,
        list_available_models,
    )

    loader: ConfigLoader | None = None
    try:
        loader = ConfigLoader.load(config_path=config_path).loader
    except Exception as load_error:
        if config_path:
            print(f"Error loading config: {load_error}", file=sys.stderr)
            sys.exit(1)

    store = ModelOverrideStore()

    async def run() -> None:
        try:
            models = await list_available_models(
                base_url=loader.config.llm.base_url if loader is not None else "",
                api_key=loader.config.llm.api_key if loader is not None else "",
            )
            print(format_model_list(models, store))
        except Exception as error:
            logger.error("Error listing models: %s", error, exc_info=True)
            print(f"Error: {error}", file=sys.stderr)
            sys.exit(1)

    asyncio.run(run())


def _cmd_model_info(model_id: str, config_path: str | None = None) -> None:
    """Show detailed info for a calibrated model."""
    if config_path:
        os.environ["DENDROPHIS_CONFIG"] = config_path

    from dendrophis.llm.calibration import ModelOverrideStore, format_model_info

    store = ModelOverrideStore()
    print(format_model_info(model_id, store))


def _cmd_model_config(model_id: str, config_path: str | None = None) -> None:
    """Show recommended config for a model."""
    if config_path:
        os.environ["DENDROPHIS_CONFIG"] = config_path

    from dendrophis.llm.calibration import ModelOverrideStore, format_recommended_config

    store = ModelOverrideStore()
    print(format_recommended_config(model_id, store))


def _setup_exception_log() -> None:
    log_path = Path.home() / ".config" / "dendrophis" / "exceptions.log"
    try:
        ensure_secure_dir(log_path.parent)
        resolved_target = str(log_path.resolve())
        for existing_handler in logging.root.handlers:
            if (
                isinstance(existing_handler, logging.FileHandler)
                and getattr(existing_handler, "baseFilename", None) == resolved_target
            ):
                return
        handler = logging.FileHandler(log_path)
        handler.setLevel(logging.WARNING)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s\n%(message)s\n"))
        logging.root.addHandler(handler)
        logging.root.setLevel(logging.WARNING)
        ensure_secure_file(log_path)
    except OSError as log_error:
        logger.debug("Could not set up exception log at %s: %s", log_path, log_error)


def main() -> None:
    _setup_exception_log()
    parser = build_parser()
    args = parser.parse_args()

    if (args.force or args.apply) and not args.calibrate:
        parser.error("--force and --apply require --calibrate")

    if args.config:
        os.environ["DENDROPHIS_CONFIG"] = str(args.config)

    if args.doctor:
        _cmd_doctor(config_path=args.config)
        sys.exit(0)

    if args.calibrate:
        _cmd_calibrate(args.calibrate, config_path=args.config, force=args.force, apply_config=args.apply)
        sys.exit(0)

    if args.list_models:
        _cmd_list_models(config_path=args.config)
        sys.exit(0)

    if args.model_info:
        _cmd_model_info(args.model_info, config_path=args.config)
        sys.exit(0)

    if args.model_config:
        _cmd_model_config(args.model_config, config_path=args.config)
        sys.exit(0)

    if args.list_sessions:
        _list_sessions()
        sys.exit(0)

    if args.list_forks:
        _list_forks()
        sys.exit(0)

    from dendrophis.config.loader import ConfigLoader

    try:
        loader = ConfigLoader.load(config_path=args.config)
    except FileNotFoundError as config_error:
        logger.error("Error loading config: %s", config_error, exc_info=True)
        print(f"Error: {config_error}", file=sys.stderr)
        sys.exit(1)
    if args.model:
        loader.config.llm.model = args.model
        saved_model_profile = loader.config.llm.model_settings.get(args.model)
        if isinstance(saved_model_profile, dict) and saved_model_profile:
            loader.config.llm.apply_model_settings(saved_model_profile)

    if args.debug or args.log:
        os.environ["DENDROPHIS_TOOL_LOG"] = "1"
        if args.debug:
            logging.root.setLevel(logging.DEBUG)
        print("🔍 Tool execution logging enabled - check tool_log_<session_id>.txt")

    if args.no_parallel_tools:
        loader.config.tools.parallel_tools = False
        print("🔧 Parallel tool execution disabled")

    session_path = None
    as_fork = False
    if args.session:
        session_path = _resolve_session(args.session)
    elif args.fork:
        session_path = _resolve_session(args.fork)
        as_fork = True

    if args.osc and not (args.headless or args.web_host):
        print("--osc only applies to --headless / --web-host mode; ignoring.", file=sys.stderr)

    if args.headless or args.web_host:
        from dendrophis.headless import run_headless

        bind_host = "0.0.0.0" if args.web_host else "127.0.0.1"
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(
                run_headless(
                    loader,
                    session_path=session_path,
                    as_fork=as_fork,
                    web_port=args.web_port,
                    host=bind_host,
                    emit_osc=args.osc,
                )
            )
        sys.exit(0)

    use_ansi = args.ansi or (loader.config.ui.mode == "ansi" and not args.tui)
    if use_ansi:
        from dendrophis.ui.ansi import AnsiApp

        app: Any = AnsiApp(
            config_loader=loader,
            session_path=session_path,
            as_fork=as_fork,
            system_prompt_source=loader.system_prompt_source,
            enable_web=args.web,
            web_port=args.web_port,
        )
    else:
        from dendrophis.ui.app import DendrophisApp

        app = DendrophisApp(
            config_loader=loader,
            session_path=session_path,
            as_fork=as_fork,
            system_prompt_source=loader.system_prompt_source,
            enable_web=args.web,
            web_port=args.web_port,
        )
    try:
        app.run()
    finally:
        session = getattr(app, "_session", None)
        if session is not None:
            saved = None
            with contextlib.suppress(Exception):
                saved = session.save_session()
            if saved:
                print(f"Session: {session.session_id[:8]}")

    sys.exit(0)
