"""Visual prompt renderer — encodes text/prompts into 8-bit Grayscale PNG Data URIs for VLM models.

Rendering backend is selected by the module-level flag DENDROPHIS_VISUAL_RENDERER:
  - "pillow"   (default) — Pillow ImageFont/ImageDraw rendering, kept for one release
                           as the rollback window while the freetype path dogfoods.
  - "freetype" — freetype-py glyph metrics/rendering + pypng PNG encoding, no Pillow.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import json
import logging
import os
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from typing import Any

from dendrophis.llm.calibration import ModelOverrideStore

logger = logging.getLogger(__name__)

# Debug scratch dir stored under ~/.config/dendrophis/scratch and written only when DENDROPHIS_DEBUG is set.
SCRATCH_DIR = Path.home() / ".config" / "dendrophis" / "scratch"

_MAX_RENDER_CACHE_ENTRIES = 128
_VISUAL_RENDER_CACHE: OrderedDict[str, str] = OrderedDict()

# Renderer backend flag (read once at import): "freetype" opts into the Pillow-free
# path; anything else keeps the Pillow renderer. Rollback = flip the env var back.
RENDERER_BACKEND = os.environ.get("DENDROPHIS_VISUAL_RENDERER", "pillow").strip().lower()

# PIL draws text with its origin one leading-gap above the first ink row; the
# freetype pen positions glyphs relative to the baseline. This leading gap (3 px
# for the reference Menlo face) is pinned here and golden-tested; the freetype
# baseline offset is cap_top + this constant.
_FREETYPE_TOP_LEADING = 3

# System font paths tried when the requested font_name is not directly loadable
# by freetype-py (unlike PIL, freetype has no font-name search path).
_FREETYPE_FONT_CANDIDATES = (
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
    "/System/Library/Fonts/Courier.dfont",
    "/Library/Fonts/Courier New.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
)


@functools.lru_cache(maxsize=16)
def _load_cached_font(font_name: str, font_size: int) -> tuple[Any, float, int]:
    """Load and cache the PIL font along with its monospace char width and line height."""
    from PIL import Image, ImageDraw, ImageFont

    font_object = None
    for candidate_font in (font_name, "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf", "Helvetica.ttc"):
        try:
            font_object = ImageFont.truetype(candidate_font, font_size)
            break
        except Exception:
            continue
    if font_object is None:
        try:
            font_object = ImageFont.load_default(size=font_size)
        except TypeError:
            font_object = ImageFont.load_default()

    dummy_image = Image.new("L", (1, 1))
    dummy_draw = ImageDraw.Draw(dummy_image)
    single_line_box = dummy_draw.textbbox((0, 0), "Ag", font=font_object)
    line_height = max(font_size + 4, int((single_line_box[3] - single_line_box[1]) * 1.35))
    try:
        char_width = float(font_object.getlength("M"))
    except AttributeError:
        sample_box = dummy_draw.textbbox((0, 0), "M", font=font_object)
        char_width = float(max(1, sample_box[2] - sample_box[0]))
    return font_object, max(char_width, 1.0), line_height


@functools.lru_cache(maxsize=16)
def _load_cached_font_freetype(font_name: str, font_size: int) -> tuple[Any, float, int, int]:
    """Load and cache a freetype face plus its monospace char width, line height, and baseline offset.

    Returns (face, char_width, line_height, baseline_offset). Unlike the Pillow
    path there is no load_default() equivalent: if no candidate font loads we
    raise, and render_text_to_1bit_data_uri degrades to None (logged at debug).
    """
    import freetype

    face = None
    for candidate_font in (font_name, *_FREETYPE_FONT_CANDIDATES):
        try:
            face = freetype.Face(candidate_font)
            face.set_char_size(font_size * 64)
            break
        except Exception:
            face = None
            continue
    if face is None:
        raise RuntimeError(f"no loadable font among candidates for {font_name!r} at size {font_size}")

    face.load_char(ord("M"), freetype.FT_LOAD_DEFAULT)
    char_width = face.glyph.advance.x / 64.0

    # Mirror the Pillow line-height formula: measure the "Ag" ink extent
    # (cap top above baseline + descender depth below) and scale by 1.35.
    face.load_char(ord("A"), freetype.FT_LOAD_RENDER)
    cap_top = face.glyph.bitmap_top
    face.load_char(ord("g"), freetype.FT_LOAD_RENDER)
    descender_depth = face.glyph.bitmap.rows - face.glyph.bitmap_top
    line_height = max(font_size + 4, int((cap_top + descender_depth) * 1.35))

    baseline_offset = cap_top + _FREETYPE_TOP_LEADING
    return face, max(char_width, 1.0), line_height, baseline_offset


def _wrap_text_lines(text_to_render: str, char_width: float, max_target_width: int) -> tuple[list[str], int]:
    """O(N) word wrapping using monospace column capacity. Returns (wrapped_lines, max_char_len)."""
    max_columns = max(1, int(max_target_width // char_width))
    lines = text_to_render.splitlines()
    wrapped_lines: list[str] = []
    max_char_len = 0

    for line in lines:
        if not line:
            wrapped_lines.append("")
            continue
        if len(line) <= max_columns:
            wrapped_lines.append(line)
            if len(line) > max_char_len:
                max_char_len = len(line)
            continue

        words = line.split(" ")
        current_words: list[str] = []
        current_len = 0
        for word in words:
            added_len = len(word) if not current_words else len(word) + 1
            if current_words and current_len + added_len > max_columns:
                joined_line = " ".join(current_words)
                wrapped_lines.append(joined_line)
                if len(joined_line) > max_char_len:
                    max_char_len = len(joined_line)
                current_words = [word]
                current_len = len(word)
            else:
                current_words.append(word)
                current_len += added_len
        if current_words:
            joined_line = " ".join(current_words)
            wrapped_lines.append(joined_line)
            if len(joined_line) > max_char_len:
                max_char_len = len(joined_line)

    return wrapped_lines, max_char_len


def _encode_png_greyscale(canvas: bytearray, image_width: int, image_height: int) -> bytes:
    """Encode a raw uint8 grayscale canvas into PNG bytes via pypng."""
    import png

    writer = png.Writer(width=image_width, height=image_height, greyscale=True, bitdepth=8)
    image_buffer = BytesIO()
    writer.write(image_buffer, (canvas[row * image_width : (row + 1) * image_width] for row in range(image_height)))
    return image_buffer.getvalue()


def _render_with_freetype(
    wrapped_lines: list[str],
    max_char_len: int,
    face: Any,
    char_width: float,
    line_height: int,
    baseline_offset: int,
    padding: int,
) -> bytes:
    """Render wrapped lines onto a uint8 canvas with freetype and encode via pypng."""
    import freetype

    # Measure only lines close to the widest line, mirroring the Pillow path:
    # sum the 26.6 advances and truncate, then add the same +1 pixel margin.
    max_measured_width = int(max_char_len * char_width)
    measure_threshold = max(1, max_char_len - 4)
    for wrapped_line in wrapped_lines:
        if len(wrapped_line) >= measure_threshold:
            total_advance = 0
            for character in wrapped_line:
                face.load_char(character, freetype.FT_LOAD_DEFAULT)
                total_advance += face.glyph.advance.x
            measured_width = (total_advance >> 6) + 1
            if measured_width > max_measured_width:
                max_measured_width = measured_width

    image_width = max_measured_width + padding * 2
    image_height = len(wrapped_lines) * line_height + padding * 2
    canvas = bytearray(image_width * image_height)

    current_y = padding
    for line_text in wrapped_lines:
        if line_text:
            pen_x = padding
            baseline_y = current_y + baseline_offset
            for character in line_text:
                face.load_char(character, freetype.FT_LOAD_RENDER)
                glyph = face.glyph
                bitmap = glyph.bitmap
                bitmap_width = bitmap.width
                bitmap_rows = bitmap.rows
                if bitmap_width and bitmap_rows:
                    start_x = pen_x + glyph.bitmap_left
                    start_y = baseline_y - glyph.bitmap_top
                    pitch = bitmap.pitch
                    buffer_data = bitmap.buffer
                    for row_index in range(bitmap_rows):
                        dest_y = start_y + row_index
                        if dest_y < 0 or dest_y >= image_height:
                            continue
                        row_base = row_index * pitch
                        canvas_row_base = dest_y * image_width
                        copy_start = max(0, start_x)
                        copy_end = min(image_width, start_x + bitmap_width)
                        for column in range(copy_start - start_x, copy_end - start_x):
                            value = buffer_data[row_base + column]
                            if value:
                                dest_index = canvas_row_base + start_x + column
                                if canvas[dest_index] < value:
                                    canvas[dest_index] = value
                pen_x += glyph.advance.x >> 6
        current_y += line_height

    return _encode_png_greyscale(canvas, image_width, image_height)


def _render_with_pillow(
    wrapped_lines: list[str],
    max_char_len: int,
    font_object: Any,
    char_width: float,
    line_height: int,
    padding: int,
) -> bytes:
    """Render wrapped lines with Pillow and encode as PNG bytes."""
    from PIL import Image, ImageDraw

    # Measure only lines close to the widest line to avoid per-line textbbox overhead.
    max_measured_width = int(max_char_len * char_width)
    measure_threshold = max(1, max_char_len - 4)
    get_length = getattr(font_object, "getlength", None)
    if get_length is not None:
        for wrapped_line in wrapped_lines:
            if len(wrapped_line) >= measure_threshold:
                measured_width = int(get_length(wrapped_line)) + 1
                if measured_width > max_measured_width:
                    max_measured_width = measured_width
    else:
        dummy_image = Image.new("L", (1, 1))
        dummy_draw = ImageDraw.Draw(dummy_image)
        for wrapped_line in wrapped_lines:
            if len(wrapped_line) >= measure_threshold:
                bbox = dummy_draw.textbbox((0, 0), wrapped_line, font=font_object)
                measured_width = bbox[2] - bbox[0]
                if measured_width > max_measured_width:
                    max_measured_width = measured_width

    image_width = max_measured_width + padding * 2
    image_height = len(wrapped_lines) * line_height + padding * 2

    canvas_image = Image.new("L", (image_width, image_height), color=0)
    draw_context = ImageDraw.Draw(canvas_image)

    current_y = padding
    for line_text in wrapped_lines:
        if line_text:
            draw_context.text((padding, current_y), line_text, font=font_object, fill=255)
        current_y += line_height

    image_buffer = BytesIO()
    canvas_image.save(image_buffer, format="PNG")
    return image_buffer.getvalue()


def is_vlm_model(model_name: str) -> bool:
    """Return True if the target model is detected or calibrated as a VLM / vision model."""
    if not model_name:
        return False

    try:
        store = ModelOverrideStore()
        capabilities = store.get(model_name)
        if capabilities is not None:
            return bool(capabilities.supports_vlm)
    except Exception as store_error:
        logger.debug("VLM calibration lookup failed for %s: %s", model_name, store_error)

    model_lower = model_name.lower()

    vlm_keywords = (
        "gemma-4",
        "claude-3-5",
        "claude-3",
        "gpt-4o",
        "gemini-1.5",
        "gemini-2.0",
        "gemini-2.5",
        "qwen2.5-vl",
        "llava",
        "vision",
        "vlm",
        "pixtral",
    )
    return any(keyword in model_lower for keyword in vlm_keywords)


def format_tool_output_for_visual_rendering(text_content: str) -> str:
    """Format raw JSON tool outputs (e.g. glob, list_dir, search) into clean, human-readable line-numbered text."""
    trimmed_text = text_content.strip()
    if not trimmed_text.startswith("{") or not trimmed_text.endswith("}"):
        return text_content

    try:
        parsed_json = json.loads(trimmed_text)
        if not isinstance(parsed_json, dict):
            return text_content

        if "files" in parsed_json and isinstance(parsed_json["files"], list):
            files_list = parsed_json["files"]
            formatted_lines = [f"=== GLOB SEARCH RESULTS ({len(files_list)} files) ==="]
            for index_num, file_path in enumerate(files_list, 1):
                formatted_lines.append(f"{index_num:2d}. {file_path}")
            return "\n".join(formatted_lines)

        if "path" in parsed_json and "entries" in parsed_json:
            directory_path = parsed_json.get("path", "")
            entries_list = parsed_json.get("entries", [])
            formatted_lines = [f"=== DIRECTORY CONTENTS: {directory_path} ({len(entries_list)} items) ==="]
            for index_num, item_name in enumerate(entries_list, 1):
                formatted_lines.append(f"{index_num:2d}. {item_name}")
            return "\n".join(formatted_lines)

        if "results" in parsed_json and isinstance(parsed_json["results"], list):
            results_list = parsed_json["results"]
            formatted_lines = [f"=== SEARCH RESULTS ({len(results_list)} items) ==="]
            for index_num, result_item in enumerate(results_list, 1):
                if isinstance(result_item, dict):
                    summary_text = result_item.get("summary") or result_item.get("snippet") or str(result_item)
                    tags_list = result_item.get("tags", [])
                    tag_str = f" [{', '.join(tags_list)}]" if tags_list else ""
                    record_id = result_item.get("memory_id") or result_item.get("id") or ""
                    id_str = f" id={record_id}" if record_id else ""
                    formatted_lines.append(f"[{index_num}]{id_str} {summary_text[:120]}{tag_str}")
                else:
                    formatted_lines.append(f"[{index_num}] {result_item}")
            return "\n".join(formatted_lines)

    except Exception as format_error:
        logger.debug("Visual JSON formatting skipped: %s", format_error)

    return text_content


def render_text_to_1bit_data_uri(
    text_content: str,
    font_name: str = "Menlo.ttc",
    font_size: int = 16,
    padding: int = 20,
    max_target_width: int = 900,
    save_prefix: str = "visual_render",
) -> str | None:
    """Render text_content into an 8-bit Grayscale PNG image and return as a Base64 Data URI."""
    if not text_content.strip():
        return None

    # Key the LRU cache on raw content BEFORE JSON formatting so cache hits skip json.loads().
    raw_hash = hashlib.sha256(text_content.encode("utf-8")).hexdigest()[:16]
    cache_key = f"{font_name}:{font_size}:{padding}:{max_target_width}:{raw_hash}"
    cached_uri = _VISUAL_RENDER_CACHE.get(cache_key)
    if cached_uri is not None:
        _VISUAL_RENDER_CACHE.move_to_end(cache_key)
        return cached_uri

    text_to_render = format_tool_output_for_visual_rendering(text_content)

    try:
        if RENDERER_BACKEND == "freetype":
            try:
                import freetype  # noqa: F401
            except ImportError:
                return None
            face, char_width, line_height, baseline_offset = _load_cached_font_freetype(font_name, font_size)
        else:
            try:
                from PIL import Image, ImageDraw  # noqa: F401
            except ImportError:
                return None
            font_object, char_width, line_height = _load_cached_font(font_name, font_size)

        wrapped_lines, max_char_len = _wrap_text_lines(text_to_render, char_width, max_target_width)

        if RENDERER_BACKEND == "freetype":
            raw_bytes = _render_with_freetype(
                wrapped_lines, max_char_len, face, char_width, line_height, baseline_offset, padding
            )
        else:
            raw_bytes = _render_with_pillow(wrapped_lines, max_char_len, font_object, char_width, line_height, padding)

        if os.environ.get("DENDROPHIS_DEBUG"):
            try:
                SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
                scratch_file_path = SCRATCH_DIR / f"{save_prefix}_{raw_hash}.png"
                if not scratch_file_path.exists():
                    scratch_file_path.write_bytes(raw_bytes)
            except OSError as scratch_error:
                logger.debug("Could not write debug visual prompt PNG: %s", scratch_error)

        encoded_base64 = base64.b64encode(raw_bytes).decode("utf-8")
        data_uri = f"data:image/png;base64,{encoded_base64}"

        _VISUAL_RENDER_CACHE[cache_key] = data_uri
        if len(_VISUAL_RENDER_CACHE) > _MAX_RENDER_CACHE_ENTRIES:
            _VISUAL_RENDER_CACHE.popitem(last=False)
        return data_uri

    except Exception as render_error:
        logger.debug("Visual prompt rendering failed: %s", render_error)
        return None