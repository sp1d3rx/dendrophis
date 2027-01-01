"""FastAPI and WebSocket server for Dendrophis Web Observability Interface."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import AsyncIterator, Callable
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from dendrophis import client_errors
from dendrophis.web.bridge import EventBridge

logger = logging.getLogger(__name__)

# How long to give uvicorn's graceful shutdown (should_exit) before force-cancelling.
_SHUTDOWN_TIMEOUT_S = 5.0

_THEME_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_THEME_NAME_RE = re.compile(r"/\*\s*@theme-name:\s*(.+?)\s*\*/")
_THEME_DESC_RE = re.compile(r"/\*\s*@theme-description:\s*(.+?)\s*\*/")
_THEME_SWATCH_RE = re.compile(r"/\*\s*@theme-swatches:\s*(.+?)\s*\*/")
_THEME_PRIORITY_ORDER = {"obsidian": 0, "dendrophis": 1}


def _default_user_themes_dir() -> Path:
    return Path.home() / ".config" / "dendrophis" / "web_themes"


def _parse_theme_metadata(theme_file: Path, theme_id: str, source: str) -> dict[str, Any]:
    """Read optional @theme-* header comments from a CSS theme file."""
    fallback_name = theme_id.replace("-", " ").replace("_", " ").title()
    theme_name = fallback_name
    theme_description = ""
    swatches: list[str] = []
    try:
        header_text = theme_file.read_text(encoding="utf-8", errors="replace")[:4096]
    except OSError:
        header_text = ""
    name_match = _THEME_NAME_RE.search(header_text)
    if name_match:
        theme_name = name_match.group(1).strip() or fallback_name
    desc_match = _THEME_DESC_RE.search(header_text)
    if desc_match:
        theme_description = desc_match.group(1).strip()
    swatch_match = _THEME_SWATCH_RE.search(header_text)
    if swatch_match:
        swatches = [entry.strip() for entry in swatch_match.group(1).split(",") if entry.strip()]
    return {
        "id": theme_id,
        "name": theme_name,
        "description": theme_description,
        "swatches": swatches,
        "source": source,
        "href": f"/api/themes/{theme_id}.css",
    }


def _discover_web_themes(
    static_dir: Path,
    user_themes_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Discover built-in and user-installed CSS themes."""
    discovered: dict[str, dict[str, Any]] = {}
    search_sources = [
        (static_dir / "themes", "builtin"),
        (user_themes_dir if user_themes_dir is not None else _default_user_themes_dir(), "user"),
    ]
    for theme_dir, source in search_sources:
        try:
            if not theme_dir.is_dir():
                continue
            css_files = sorted(theme_dir.glob("*.css"))
        except OSError:
            continue
        for css_file in css_files:
            if not css_file.is_file():
                continue
            theme_id = css_file.stem
            if not _THEME_ID_RE.fullmatch(theme_id):
                continue
            discovered[theme_id] = _parse_theme_metadata(css_file, theme_id, source)
    return sorted(
        discovered.values(),
        key=lambda entry: (
            _THEME_PRIORITY_ORDER.get(entry["id"], 99),
            entry["name"].lower(),
            entry["id"],
        ),
    )


def _resolve_web_theme_file(
    theme_id: str,
    static_dir: Path,
    user_themes_dir: Path | None = None,
) -> Path | None:
    """Resolve a validated theme ID to its CSS file path, preferring user themes."""
    if not _THEME_ID_RE.fullmatch(theme_id):
        return None
    candidate_dirs = [
        user_themes_dir if user_themes_dir is not None else _default_user_themes_dir(),
        static_dir / "themes",
    ]
    for theme_dir in candidate_dirs:
        try:
            resolved_dir = theme_dir.resolve()
            candidate_file = (resolved_dir / f"{theme_id}.css").resolve()
            if not candidate_file.is_relative_to(resolved_dir):
                continue
            if candidate_file.is_file():
                return candidate_file
        except OSError:
            continue
    return None


def _is_allowed_origin(origin: str | None, allowed_origins: set[str] | None = None) -> bool:
    """Validate WebSocket origin to prevent Cross-Site WebSocket Hijacking (CSWSH)."""
    if origin is None:
        # Non-browser clients (tests, CLI tools) typically omit the Origin header
        return True
    if allowed_origins and ("*" in allowed_origins or origin in allowed_origins):
        return True

    parsed_origin = urlparse(origin)
    # Allow connections originated from localhost or loopback interfaces
    return parsed_origin.hostname in ("localhost", "127.0.0.1", "::1")


def create_app(
    bridge: EventBridge,
    allowed_origins: list[str] | None = None,
    on_quit: Callable[[], None] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(title="Dendrophis Web Observability Interface")
    allowed_origins_set = set(allowed_origins) if allowed_origins else None

    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    async def get_index() -> FileResponse:
        index_file = static_dir / "index.html"
        return FileResponse(str(index_file), headers={"Cache-Control": "no-store"})

    @app.get("/api/snapshot")
    async def get_snapshot() -> JSONResponse:
        return JSONResponse(bridge.get_snapshot(), headers={"Cache-Control": "no-store"})

    @app.post("/api/chat")
    async def post_chat(request: Request) -> JSONResponse:
        """Non-WS fallback for submitting a chat message or slash command."""
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Expected a JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Expected a JSON object"}, status_code=400)
        text = str(body.get("text", ""))
        raw_images = body.get("images")
        chat_images = raw_images if isinstance(raw_images, list) else None
        if not text.strip() and not chat_images:
            return JSONResponse({"error": "Missing 'text'"}, status_code=400)
        if text.lstrip().startswith("/"):
            command_error = bridge.run_slash_command(text)
            if command_error:
                return JSONResponse({"error": command_error}, status_code=400)
            return JSONResponse({"status": "accepted", "kind": "command"})
        if not bridge.submit_chat(text, images=chat_images):
            return JSONResponse({"error": "Chat unavailable: no event bus attached"}, status_code=503)
        return JSONResponse({"status": "accepted", "kind": "chat"})

    @app.post("/api/approval")
    async def post_approval(request: Request) -> JSONResponse:
        """Non-WS fallback for answering an approval card ({type:'approval'})."""
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Expected a JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Expected a JSON object"}, status_code=400)
        approval_error = bridge.respond_to_approval(None, body)
        if approval_error:
            return JSONResponse({"error": approval_error}, status_code=400)
        return JSONResponse({"status": "accepted", "kind": "approval"})

    @app.post("/api/settings")
    async def post_settings(request: Request) -> JSONResponse:
        """Apply one settings-screen change (non-WS fallback for {type:'settings'})."""
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Expected a JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Expected a JSON object"}, status_code=400)
        settings_key = str(body.get("key", ""))
        settings_error = bridge.apply_settings(settings_key, body.get("value"))
        if settings_error:
            return JSONResponse({"error": settings_error}, status_code=400)
        return JSONResponse({"status": "accepted", "key": settings_key})

    @app.post("/api/settings-save")
    async def post_settings_save(request: Request) -> JSONResponse:
        """Full settings-screen save (non-WS fallback for {type:'settings_save'})."""
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Expected a JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Expected a JSON object"}, status_code=400)
        error = bridge.save_settings(body)
        if error:
            return JSONResponse({"error": error}, status_code=400)
        bridge.broadcast_settings_schema()
        return JSONResponse({"status": "saved"})

    @app.post("/api/settings-switch-config")
    async def post_settings_switch_config(request: Request) -> JSONResponse:
        """Switch the active config file (non-WS fallback for {type:'settings_switch_config'})."""
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Expected a JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Expected a JSON object"}, status_code=400)
        config_path = str(body.get("path", "")).strip()
        error = bridge.switch_config_file(config_path)
        if error:
            return JSONResponse({"error": error}, status_code=400)
        return JSONResponse({"status": "switched", "path": config_path})

    @app.post("/api/settings-calibrate")
    async def post_settings_calibrate(request: Request) -> JSONResponse:
        """Start background model calibration (non-WS fallback for {type:'settings_calibrate'})."""
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Expected a JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Expected a JSON object"}, status_code=400)
        error = bridge.start_calibration(body)
        if error:
            return JSONResponse({"error": error}, status_code=400)
        return JSONResponse({"status": "calibrating"})

    @app.post("/api/model-favorite")
    async def post_model_favorite(request: Request) -> JSONResponse:
        """Toggle a model id as favorite (TUI model picker parity)."""
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Expected a JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Expected a JSON object"}, status_code=400)
        model_id = str(body.get("id", ""))
        if not model_id:
            return JSONResponse({"error": "Missing 'id'"}, status_code=400)
        favorite_result = bridge.toggle_favorite(model_id)
        if favorite_result is None:
            return JSONResponse({"error": "Model catalog unavailable"}, status_code=503)
        is_favorite, favorites = favorite_result
        return JSONResponse({"status": "ok", "favorite": is_favorite, "favorites": favorites})

    @app.get("/api/sessions")
    async def get_sessions() -> JSONResponse:
        """Recent saved sessions for the resume picker (TUI session-picker parity)."""
        from dendrophis.session.persister import scan_session_files

        sessions_list = await asyncio.to_thread(scan_session_files, None, 50)
        return JSONResponse({"sessions": sessions_list})

    @app.post("/api/session-load")
    async def post_session_load(request: Request) -> JSONResponse:
        """Non-WS fallback for resuming/forking a session ({type:'session_load'})."""
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Expected a JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Expected a JSON object"}, status_code=400)
        load_error = bridge.load_session(str(body.get("path", "")), fork=bool(body.get("fork", False)))
        if load_error:
            return JSONResponse({"error": load_error}, status_code=400)
        return JSONResponse({"status": "accepted", "kind": "session_load"})

    @app.get("/api/memories")
    async def get_memories(query: str = "", limit: int = 50) -> JSONResponse:
        """Browse or search stored memories for the Memory Viewer modal."""
        bounded_limit = max(1, min(limit, 500))
        payload = await asyncio.to_thread(bridge.get_memories_payload, query, bounded_limit)
        return JSONResponse(payload)

    @app.get("/api/memories/{memory_id}")
    async def get_memory_endpoint(memory_id: str) -> JSONResponse:
        """Fetch a single full memory entry by id or unique prefix."""
        record = await asyncio.to_thread(bridge.get_memory_by_id, memory_id)
        if record is None:
            return JSONResponse({"error": "Memory not found"}, status_code=404)
        return JSONResponse({"available": True, "memory": record}, headers={"Cache-Control": "no-store"})

    @app.patch("/api/memories/{memory_id}")
    async def patch_memory_endpoint(memory_id: str, request: Request) -> JSONResponse:
        """Update a memory entry's content and/or tags."""
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Expected a JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Expected a JSON object"}, status_code=400)
        raw_content = body.get("content")
        raw_tags = body.get("tags")
        content_value = str(raw_content) if raw_content is not None else None
        tags_value: list[str] | None = None
        if raw_tags is not None:
            if not isinstance(raw_tags, list):
                return JSONResponse({"error": "Expected 'tags' to be a list of strings"}, status_code=400)
            tags_value = [str(item) for item in raw_tags]
        record, error_message = await asyncio.to_thread(
            bridge.update_memory,
            memory_id,
            content=content_value,
            tags=tags_value,
        )
        if error_message:
            status_code = 404 if error_message.startswith("Memory not found:") else 400
            return JSONResponse({"error": error_message}, status_code=status_code)
        return JSONResponse({"available": True, "memory": record}, headers={"Cache-Control": "no-store"})

    @app.delete("/api/memories/{memory_id}")
    async def delete_memory_endpoint(memory_id: str) -> JSONResponse:
        """Delete a memory entry by id."""
        error_message = await asyncio.to_thread(bridge.delete_memory, memory_id)
        if error_message:
            return JSONResponse({"error": error_message}, status_code=400)
        return JSONResponse({"status": "deleted", "id": memory_id})

    @app.get("/api/primer")
    async def get_primer() -> JSONResponse:
        """List tracked primer files for the Primer Manager modal."""
        payload = await asyncio.to_thread(bridge.get_primer_payload)
        return JSONResponse(payload)

    @app.post("/api/primer/track")
    async def post_primer_track(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Expected a JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Expected a JSON object"}, status_code=400)
        error_message = bridge.track_primer_file(str(body.get("path", "")))
        if error_message:
            return JSONResponse({"error": error_message}, status_code=400)
        return JSONResponse(bridge.get_primer_payload())

    @app.post("/api/primer/untrack")
    async def post_primer_untrack(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Expected a JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Expected a JSON object"}, status_code=400)
        error_message = bridge.untrack_primer_file(str(body.get("path", "")))
        if error_message:
            return JSONResponse({"error": error_message}, status_code=400)
        return JSONResponse(bridge.get_primer_payload())

    @app.get("/api/skills")
    async def get_skills() -> JSONResponse:
        payload = bridge.get_skills_payload()
        return JSONResponse(payload or {"skills": []})

    @app.get("/api/export")
    async def get_export() -> JSONResponse:
        filename, markdown_text = bridge.export_session_markdown()
        return JSONResponse({"filename": filename, "content": markdown_text})

    @app.get("/api/themes")
    async def get_themes() -> JSONResponse:
        """List built-in and user CSS themes available to the WebUI."""
        user_dir = _default_user_themes_dir()
        themes = await asyncio.to_thread(_discover_web_themes, static_dir, user_dir)
        return JSONResponse(
            {"themes": themes, "user_dir": str(user_dir)},
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/themes/{theme_id}.css")
    async def get_theme_stylesheet(theme_id: str):
        """Serve a discovered CSS theme stylesheet by validated ID."""
        if not _THEME_ID_RE.fullmatch(theme_id):
            return JSONResponse({"error": "Invalid theme id"}, status_code=400)
        theme_file = _resolve_web_theme_file(theme_id, static_dir)
        if theme_file is None:
            return JSONResponse({"error": f"Theme not found: {theme_id}"}, status_code=404)
        return FileResponse(
            str(theme_file),
            media_type="text/css",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/debug-log")
    async def get_debug_log(limit: int = 200) -> JSONResponse:
        bounded_limit = max(1, min(limit, 500))
        events = list(bridge.get_debug_log(bounded_limit))
        # Merge browser-reported console errors into the same debug stream so
        # the Debug Log panel shows them alongside server events.
        events.extend(
            {
                "type": "CLIENT_ERROR",
                "payload": error_entry,
                "timestamp": error_entry.get("timestamp", ""),
            }
            for error_entry in client_errors.recent_client_errors(limit=100)
        )
        events.sort(key=lambda event_entry: str(event_entry.get("timestamp", "")))
        return JSONResponse({"events": events})

    def _sample_sysinfo() -> dict[str, Any]:
        import platform

        import psutil

        try:
            cpu_usage = float(psutil.cpu_percent(interval=None))
            memory_info = psutil.virtual_memory()
            mem_avail_mb = round(memory_info.available / (1024 * 1024), 1)
            mem_avail_pct = round((memory_info.available / memory_info.total) * 100.0, 1) if memory_info.total else 0.0
            mem_used_pct = round(100.0 - mem_avail_pct, 1)
            return {
                "available": True,
                "system": platform.system(),
                "release": platform.release(),
                "cpu_pct": round(cpu_usage, 1),
                "mem_avail_mb": mem_avail_mb,
                "mem_avail_pct": mem_avail_pct,
                "mem_used_pct": mem_used_pct,
            }
        except Exception as sampling_error:
            return {"available": False, "error": str(sampling_error)}

    @app.get("/api/sysinfo")
    async def get_sysinfo() -> JSONResponse:
        """Return live CPU and memory metrics for the sidebar SysInfo panel."""
        payload = await asyncio.to_thread(_sample_sysinfo)
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.get("/api/files")
    async def get_files(prefix: str = "", limit: int = 20) -> JSONResponse:
        """List workspace files matching a prefix for @file autocomplete."""
        cleaned_prefix = prefix.strip().lstrip("./").lower()
        bounded_limit = max(1, min(limit, 50))

        def _scan_files() -> list[str]:
            root_path = Path.cwd()
            ignored_dirs = {".git", ".venv", "__pycache__", "node_modules", ".pytest_cache", ".ruff_cache"}
            matched_files: list[str] = []
            for candidate in sorted(root_path.rglob("*")):
                if len(matched_files) >= bounded_limit:
                    break
                if not candidate.is_file():
                    continue
                rel_parts = candidate.relative_to(root_path).parts
                if any(part in ignored_dirs for part in rel_parts):
                    continue
                rel_path = "/".join(rel_parts)
                if not cleaned_prefix or cleaned_prefix in rel_path.lower():
                    matched_files.append(rel_path)
            return matched_files

        files_list = await asyncio.to_thread(_scan_files)
        return JSONResponse({"files": files_list})

    @app.post("/api/quit")
    async def post_quit() -> JSONResponse:
        """Ask the host application to quit; the web server shuts down with it."""
        if on_quit is None:
            return JSONResponse({"error": "Quit handler not registered"}, status_code=503)
        on_quit()
        return JSONResponse({"status": "quitting"})

    @app.get("/events")
    async def sse_endpoint(request: Request) -> StreamingResponse:
        origin = request.headers.get("origin")
        if not _is_allowed_origin(origin, allowed_origins_set):
            return JSONResponse({"error": "Forbidden origin"}, status_code=403)

        sse_queue, initial_snapshot = bridge.register_sse_client()

        async def event_generator() -> AsyncIterator[str]:
            try:
                for snapshot_item in initial_snapshot:
                    yield f"data: {json.dumps(snapshot_item)}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        next_message = await asyncio.wait_for(sse_queue.get(), timeout=15.0)
                        if next_message is None:
                            break
                        yield f"data: {next_message}\n\n"
                    except TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                bridge.unregister_sse_client(sse_queue)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-store",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        origin = websocket.headers.get("origin")
        if not _is_allowed_origin(origin, allowed_origins_set):
            logger.warning("Rejected WebSocket connection with forbidden origin: %s", origin)
            await websocket.close(code=1008, reason="Forbidden origin")
            return

        await websocket.accept()
        # Register client with draining deferred so live broadcasts queue behind
        # the initial snapshot rather than racing websocket.send_text concurrently.
        initial_history = bridge.register_client(websocket, defer_drain=True)
        try:
            for item in initial_history:
                await websocket.send_text(json.dumps(item))
            bridge.resume_client(websocket)

            # Keep connection open and route inbound browser commands (chat,
            # slash commands, interrupt, clear, session switch, ping) through
            # the bridge, which forwards them to the EventBus or replies directly.
            while True:
                data = await websocket.receive_text()
                await bridge.handle_client_message(websocket, data)
        except WebSocketDisconnect:
            pass
        except Exception as err:
            logger.debug("WebSocket client disconnected with error: %s", err)
        finally:
            bridge.unregister_client(websocket)

    return app


class _ServerState(StrEnum):
    IDLE = "idle"
    STARTING = "starting"
    SERVING = "serving"
    STOPPING = "stopping"
    STOPPED = "stopped"


class WebObservabilityServer:
    """Manages the server process lifecycle."""

    def __init__(
        self,
        bridge: EventBridge,
        host: str = "127.0.0.1",
        port: int = 9320,
        allowed_origins: list[str] | None = None,
        on_quit: Callable[[], None] | None = None,
    ) -> None:
        self.bridge = bridge
        self.host = host
        self.port = port
        self.allowed_origins = allowed_origins
        self.app = create_app(bridge, allowed_origins=allowed_origins, on_quit=on_quit)
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task | None = None
        self._state: _ServerState = _ServerState.IDLE
        self._stop_requested: bool = False
        self._stopping_task: asyncio.Task | None = None

    async def start(self) -> None:
        """Start the uvicorn server asynchronously in the current event loop."""
        if self._stop_requested:
            self._state = _ServerState.STOPPED
            return
        config = uvicorn.Config(
            app=self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        server_instance = uvicorn.Server(config)
        self._server = server_instance
        if self._stop_requested:
            server_instance.should_exit = True
            self._state = _ServerState.STOPPED
            return
        self._state = _ServerState.SERVING
        logger.info("🌐 Dendrophis Web Observability interface running at http://%s:%s", self.host, self.port)
        try:
            await server_instance.serve()
        finally:
            self._state = _ServerState.STOPPED

    def start_background(self) -> asyncio.Task:
        """Launch the server in a background asyncio task.

        A done callback retrieves the task's result/exception so a start failure
        (e.g. the port is already in use) is logged rather than lost, even if
        stop() is never called.
        """
        if self._task is not None and not self._task.done():
            return self._task
        self._stop_requested = False
        self._stopping_task = None
        self._state = _ServerState.STARTING
        self._task = asyncio.create_task(self.start())
        self._task.add_done_callback(self._on_server_done)
        return self._task

    def _on_server_done(self, task: asyncio.Task) -> None:
        """Log a finished background server task so its exception isn't lost."""
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.warning("Web observability server failed: %s", exc)

    async def stop(self) -> None:
        """Shutdown the web server and wait for the background task to finish.

        Prefers uvicorn's graceful shutdown (should_exit) and awaits the task so the
        caller can rely on the server actually being stopped. If the graceful path
        stalls, a hard cancel is the fallback. The task's exception is always
        retrieved (see _on_server_done).
        """
        self._stop_requested = True
        self._state = _ServerState.STOPPING
        if self._server is not None:
            self._server.should_exit = True

        active_task = self._task or self._stopping_task
        if active_task is None or active_task.done():
            self._task = None
            self._stopping_task = None
            self._state = _ServerState.STOPPED
            return

        self._stopping_task = active_task
        try:
            _, pending = await asyncio.wait({active_task}, timeout=_SHUTDOWN_TIMEOUT_S)
            if active_task in pending:
                active_task.cancel()
                with contextlib.suppress(BaseException):
                    await active_task
        finally:
            if active_task.done():
                if self._task is active_task:
                    self._task = None
                if self._stopping_task is active_task:
                    self._stopping_task = None
                self._state = _ServerState.STOPPED
