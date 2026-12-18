"""Web UI for i2bs.

It calls the same conversion code the CLI uses. By default it listens on
localhost only. To serve it publicly, put it behind a reverse proxy or tunnel
and tell it which header carries the visitor's address (--client-ip-header,
e.g. CF-Connecting-IP), so the per-visitor limits (see limits.py) apply to each
visitor rather than to the proxy. The limits: requests per minute per visitor,
a few CPU-heavy jobs at once (shared by everyone), a cap on image size in
pixels, and a memory budget for uploaded images, past which the least recently
used are dropped. There's no auth; uploads are decoded by Pillow (and
pillow-heif) with no sandboxing beyond theirs, so keep those up to date.
Saving uploads to disk is off by default; --keep-uploads N (or $I2BS_KEEP_UPLOADS)
keeps the N most recent, metadata included, in --archive-dir. HEIC, TIFF and WebP
uploads are saved as JPEG or PNG (see convert.py); everything else as received.
The shape-matched and closest-average modes and the real-banner preview read textures from your
own local Minecraft client jar, which is why this isn't a hosted service.

Flow: upload the image once (/api/upload), then the frontend re-requests
a live preview (/api/preview) every time a setting changes, without
re-uploading. Schematic files are only written on explicit request
(/api/generate), since that's a heavier, deliberate action.

Activity log: one line per page view, upload, preview, generate and download (and
per refused request), on the "i2bs.activity" logger, in key=value form. Visitors
appear as a short keyed hash of their address unless --log-ips is given; set
$I2BS_LOG_KEY to keep the hashes the same across restarts. --no-activity-log (or
$I2BS_ACTIVITY_LOG=0) turns it off.
Lines carry timings too: the server's per step (also sent as a Server-Timing
header), and the page's own, which it reports in batches to /api/metrics
(event=client-...): compressing, each request and its network share, decoding.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import hmac
import io
import logging
import math
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

from flask import Flask, Response, g, jsonify, render_template, request, send_from_directory, url_for
from PIL import Image
from werkzeug.exceptions import HTTPException

import numpy as np
import rcssmin
import rjsmin

from . import __version__
from .assets import JAR_ENV_VAR, BannerTextures, find_client_jar
from .colors import DYE_COLORS, MIXED_WOOD, WOOD_COLORS, WOOD_VARIANTS, parse_dye_names, parse_wood_names
from .convert import convert_upload
from .image_io import ImageTooLarge, open_image
from .limits import BusyLimiter, Limited, Rate, RateLimiter, client_key
from .image_map import (
    MAX_STRAIGHTEN, Cancelled, GridTooWide, attach_banner_tiles, orient_image, image_to_slot_grid, render_preview, shelf_faces,
)
from .litematic_writer import write_litematic
from .palette import (
    MAX_LAYERS, build_custom_palette, build_detailed_palette, build_shape_bank, dedupe_by_color, pattern_alphas,
    restrict_bank, restrict_palette,
)
from .schem_writer import write_schem
from .world_writer import write_world
from . import theme_assets
from .structure_writer import STRUCTURE_BLOCK_MAX_AXIS, write_structure

WORK_DIR = Path(tempfile.gettempdir()) / "i2bs_web"
WORK_DIR.mkdir(mode=0o700, exist_ok=True)

# Optionally, uploads that decode are also saved here. Kept apart from WORK_DIR,
# whose children get swept after SESSION_TTL_SECONDS.
ARCHIVE_ENV_VAR = "I2BS_ARCHIVE_DIR"
KEEP_ENV_VAR = "I2BS_KEEP_UPLOADS"
ARCHIVE_DIR = Path(os.environ.get(ARCHIVE_ENV_VAR) or Path.home() / ".i2bs" / "uploads")
KEEP_UPLOADS = 0  # newest uploads kept in ARCHIVE_DIR; 0 (the default) saves none
_archive_lock = threading.Lock()

MAX_HEIGHT_BLOCKS = 160
DEFAULT_LAYERS = 6  # pattern layers per banner, shape and color modes (up to MAX_LAYERS)
DEFAULT_HEIGHT = 64  # blocks, when a request leaves the size out (the page starts there too)
MAX_WIDTH_BLOCKS = 300
# The live preview is sent at full size (48 px per block, so banners stay sharp when it's
# zoomed into) up to this many pixels (4096 x 4096, which phones still decode); bigger
# builds get a scaled-down preview.
PREVIEW_MAX_PIXELS = 4096 * 4096
SESSION_TTL_SECONDS = 2 * 60 * 60  # stale uploads and generated files get swept on the next upload
MAX_IMAGE_PIXELS = 100_000_000  # refuse decompression-bomb images before decoding them
TOKEN_RE = re.compile(r"^[0-9a-f]{12}$")

log = logging.getLogger("i2bs")
activity_log = logging.getLogger("i2bs.activity")

# ---- activity log ----
ACTIVITY_LOG_ENV_VAR = "I2BS_ACTIVITY_LOG"
LOG_IPS_ENV_VAR = "I2BS_LOG_IPS"
LOG_KEY_ENV_VAR = "I2BS_LOG_KEY"
ACTIVITY_LOG_ON = True
LOG_IPS = False  # False: log a keyed hash of the visitor's address, not the address itself
_log_key = os.environ.get(LOG_KEY_ENV_VAR, "").encode() or secrets.token_bytes(16)
# Endpoints logged on every request; others only when refused (403, 429, 503).
_ACTIVITY_EVENTS = {
    "index": "page", "api_upload": "upload", "api_preview": "preview",
    "api_generate": "generate", "download": "download",
}
# What the page may report about its own timings (/api/metrics): the kinds of event,
# and the numbers each may carry (milliseconds, or bytes). Anything else is dropped.
CLIENT_EVENTS = ("page", "upload", "preview", "generate")
CLIENT_FIELDS = (
    "ttfb_ms", "dom_ms", "load_ms",  # page: first byte, DOM ready, fully loaded (from navigation start)
    "compress_ms",  # upload: compressing in the browser
    "request_ms",  # the request, from sending it to having the whole response
    "server_ms",  # of that, time in the server (from its Server-Timing header)
    "decode_ms",  # showing the result: decoding the preview image
    "total_ms",  # the whole step as the visitor sees it
    "bytes", "original_bytes", "status",
)
MAX_CLIENT_EVENTS = 50
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_LOGFMT_PLAIN = re.compile(r"^[A-Za-z0-9._:/,x+-]*$")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # bigger JPEGs and PNGs get shrunk in the browser first

# ---- limits for serving publicly (see limits.py) ----
CLIENT_IP_ENV_VAR = "I2BS_CLIENT_IP_HEADER"
RATE_LIMIT_ENV_VAR = "I2BS_RATE_LIMIT"
BUSY_SLOTS_ENV_VAR = "I2BS_BUSY_SLOTS"
SESSION_MEMORY_ENV_VAR = "I2BS_SESSION_MEMORY_MB"
# Header holding the visitor's address, set by a trusted proxy in front (e.g.
# CF-Connecting-IP, or X-Forwarded-For, whose last entry is used). None: the
# connection's own address. Only set it when every request comes through that
# proxy: anyone reaching the server directly could put any address in it.
CLIENT_IP_HEADER: str | None = None
RATE_LIMITS_ON = True
RATES = {  # per visitor: burst, then this many per second
    "request": Rate(240, 4.0),  # anything, page and assets included
    "upload": Rate(10, 1 / 20),
    "preview": Rate(120, 2.0),
    "generate": Rate(20, 1 / 6),
    "metrics": Rate(20, 0.5),  # the page's timing reports, sent in batches
    # Seconds spent on CPU-heavy work (a big shape-matched preview can take a
    # minute): up to 5 minutes at once, then 30 seconds a minute.
    "work": Rate(300, 0.5),
}
_RATE_MESSAGES = {
    "work": "You've used a lot of processing time. Wait a little, or try a smaller build.",
    "request": "Too many requests. Wait a moment and try again.",
    "upload": "Too many uploads. Wait a little before uploading another image.",
    "preview": "Too many previews. Wait a moment and try again.",
    "generate": "Too many schematics generated. Wait a little before generating another.",
    "metrics": "Too many timing reports.",
}
_RATE_LIMITED_ENDPOINTS = {"api_upload": "upload", "api_preview": "preview", "api_generate": "generate", "api_metrics": "metrics"}
rate_limiter = RateLimiter()
# Decoding uploads, previews and writing schematics: this many at once in all, a few per visitor.
busy = BusyLimiter(slots=min(4, os.cpu_count() or 1), per_client=2, wait=20)
# Uploaded images are kept decoded (RGB, 3 bytes a pixel) between requests; past
# this budget the least recently used are dropped (their pages ask for a re-upload).
SESSION_MEMORY_BYTES = 1024 * 1024 * 1024
MAX_SESSIONS = 2000

WAITRESS_THREADS = 16  # more than the busy slots, so pages and assets load while jobs wait

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def _client_ip() -> str | None:
    if CLIENT_IP_HEADER:
        value = request.headers.get(CLIENT_IP_HEADER, "").split(",")[-1].strip()
        if value:
            return value
    return request.remote_addr


@app.before_request
def _guard_request():
    g.client = client_key(_client_ip())
    g.started = time.monotonic()
    g.activity = {}
    g.timings = {}  # phase -> ms, for the log and the Server-Timing header
    # Every POST comes from the page itself; refuse ones another site's page sends.
    if request.method == "POST" and request.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
        return jsonify(error="Cross-site requests aren't allowed."), 403
    if RATE_LIMITS_ON:
        rate_limiter.check(g.client, "request", RATES["request"], _RATE_MESSAGES["request"])
        name = _RATE_LIMITED_ENDPOINTS.get(request.endpoint)
        if name:
            rate_limiter.check(g.client, name, RATES[name], _RATE_MESSAGES[name])
    return None


@contextmanager
def _heavy():
    """Hold one of the shared slots for CPU-heavy work, charging the visitor for the
    time it takes. Raises Limited if they're out of time or no slot frees up."""
    client = getattr(g, "client", "unknown")
    if RATE_LIMITS_ON:
        rate_limiter.check(client, "work", RATES["work"], _RATE_MESSAGES["work"], cost=0)
    queued = time.monotonic()
    try:
        with busy.slot(client):
            start = time.monotonic()
            _record_timing("wait", start - queued)
            try:
                yield
            finally:
                _record_timing("work", time.monotonic() - start)
                if RATE_LIMITS_ON:
                    rate_limiter.charge(client, "work", RATES["work"], time.monotonic() - start)
    except Limited:
        _record_timing("wait", time.monotonic() - queued)  # gave up waiting for a slot
        raise


def _record_timing(phase: str, seconds: float) -> None:
    timings = getattr(g, "timings", None)
    if timings is not None:
        timings[phase] = round(timings.get(phase, 0.0) + seconds * 1000, 1)


@contextmanager
def _phase(name: str):
    """Time one step of a request (decoding, rendering...) for the activity log and Server-Timing."""
    start = time.monotonic()
    try:
        yield
    finally:
        _record_timing(name, time.monotonic() - start)


@app.errorhandler(Cancelled)
def _cancelled(exc: Cancelled):
    # The page has already given up on this one (it aborts the request when it sends the next).
    return jsonify(error="Replaced by a newer preview."), 409


# Previews being made, by upload: the newest request for an upload replaces the ones
# before it, which stop at their next check (see _latest_preview).
_preview_newest: dict[str, int] = {}
_preview_running: dict[str, int] = {}
_preview_cv = threading.Condition()
PREVIEW_HANDOVER_SECONDS = 5.0


@contextmanager
def _latest_preview(token: str):
    """Make this the upload's newest preview, and yield a `superseded()` check for it.

    Settings change faster than big previews are made, and the page only shows the
    newest: anything older still being made is wasted work. So this tells older ones
    to stop, and waits (a moment at most) for them to, so they aren't holding the
    visitor's share of the busy slots."""
    with _preview_cv:
        mine = _preview_newest.get(token, 0) + 1
        _preview_newest[token] = mine
        _preview_cv.notify_all()
        _preview_cv.wait_for(
            lambda: not _preview_running.get(token) or _preview_newest.get(token) != mine,
            timeout=PREVIEW_HANDOVER_SECONDS,
        )
        if _preview_newest.get(token) != mine:  # an even newer one came in meanwhile
            raise Cancelled
        _preview_running[token] = _preview_running.get(token, 0) + 1
    try:
        yield lambda: _preview_newest.get(token) != mine
    finally:
        with _preview_cv:
            left = _preview_running[token] - 1
            if left:
                _preview_running[token] = left
            else:
                del _preview_running[token]
                if _preview_newest.get(token) == mine:
                    del _preview_newest[token]
            _preview_cv.notify_all()


@app.errorhandler(Limited)
def _limited(exc: Limited):
    res = jsonify(error=str(exc))
    res.status_code = exc.status
    res.headers["Retry-After"] = str(exc.retry_after)
    return res


def _note(**fields) -> None:
    """Add details to this request's activity log line."""
    activity = getattr(g, "activity", None)
    if activity is not None:
        activity.update(fields)


def _visitor_id(client: str) -> str:
    if LOG_IPS:
        return client
    return hmac.new(_log_key, client.encode(), hashlib.sha256).hexdigest()[:12]


def _logfmt(value) -> str:
    text = str(value)
    if _LOGFMT_PLAIN.match(text) and text:
        return text
    text = _CONTROL_CHARS.sub(" ", text)[:200]  # one line per entry, whatever a visitor sends
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _server_ms() -> float | None:
    return round((time.monotonic() - g.started) * 1000, 1) if "started" in g else None


@app.after_request
def _server_timing(response: Response) -> Response:
    """How long the server spent, in total and per step, for the page's own timing reports
    (and the browser's developer tools)."""
    if request.path.startswith("/api/") or request.endpoint in ("index", "download"):
        parts = [f"{name};dur={ms}" for name, ms in getattr(g, "timings", {}).items()]
        total = _server_ms()
        if total is not None:
            parts.append(f"total;dur={total}")
        if parts:
            response.headers["Server-Timing"] = ", ".join(parts)
    return response


@app.after_request
def _log_activity(response: Response) -> Response:
    if not ACTIVITY_LOG_ON:
        return response
    if request.endpoint == "api_metrics":
        return response  # it logs the page's own reports itself
    event = _ACTIVITY_EVENTS.get(request.endpoint)
    if event is None:
        if response.status_code not in (403, 429, 503):
            return response
        event = "refused"
    fields = {
        "event": event,
        "visitor": _visitor_id(getattr(g, "client", None) or "unknown"),
        "status": response.status_code,
        "ms": round(_server_ms()) if "started" in g else None,
    }
    if event == "refused":
        fields["path"] = request.path
    fields.update(getattr(g, "activity", {}))
    fields.update({f"{name}_ms": round(ms) for name, ms in getattr(g, "timings", {}).items()})
    if response.status_code >= 400 and response.is_json:
        error = (response.get_json(silent=True) or {}).get("error")
        if error:
            fields["error"] = error
    activity_log.info("%s", " ".join(f"{k}={_logfmt(v)}" for k, v in fields.items() if v is not None))
    return response


_PAGE_CSP = (
    "default-src 'self'; script-src 'self' 'nonce-{nonce}' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)
_OTHER_CSP = "default-src 'none'; frame-ancestors 'none'; sandbox"


@app.after_request
def _security_headers(response: Response) -> Response:
    h = response.headers
    nonce = getattr(g, "csp_nonce", None)
    h["Content-Security-Policy"] = _PAGE_CSP.format(nonce=nonce) if nonce else _OTHER_CSP
    h["X-Content-Type-Options"] = "nosniff"
    h["X-Frame-Options"] = "DENY"
    h["Referrer-Policy"] = "no-referrer"
    h["Cross-Origin-Opener-Policy"] = "same-origin"
    h["Cross-Origin-Resource-Policy"] = "same-origin"
    h["X-Permitted-Cross-Domain-Policies"] = "none"
    h["Permissions-Policy"] = "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
    if request.path.startswith(("/api/", "/download/")) or nonce:
        h["Cache-Control"] = "no-store"
    return response

_INLINE_STYLE = re.compile(r"(<style>)(.*?)(</style>)", re.S)
_INLINE_SCRIPT = re.compile(r"(<script>)(.*?)(</script>)", re.S)
_minified: dict[str, str] = {}
_cache_lock = threading.RLock()  # re-entrant: _pattern_alpha() calls get_textures() while holding it


def _minify_page(html: str) -> str:
    """Minify the page's inline CSS and JavaScript (cached: the page rarely changes between requests)."""
    key = html
    with _cache_lock:
        cached = _minified.get(key)
    if cached is not None:
        return cached
    out = _INLINE_STYLE.sub(lambda m: m[1] + rcssmin.cssmin(m[2]) + m[3], html)
    out = _INLINE_SCRIPT.sub(lambda m: m[1] + rjsmin.jsmin(m[2]) + m[3], out)
    with _cache_lock:
        if len(_minified) >= 8:
            _minified.clear()
        _minified[key] = out
    return out


_COMPRESSIBLE = {"text/html", "text/css", "text/javascript", "application/javascript", "image/svg+xml"}


@app.after_request
def _compress(response: Response) -> Response:
    """Gzip the page and other text assets (images, fonts and the preview JSON are left as they are)."""
    if (response.mimetype not in _COMPRESSIBLE or response.direct_passthrough or response.status_code != 200
            or "Content-Encoding" in response.headers or "gzip" not in request.headers.get("Accept-Encoding", "")):
        return response
    body = response.get_data()
    if len(body) < 1024:
        return response
    response.set_data(gzip.compress(body, compresslevel=6))
    response.headers["Content-Encoding"] = "gzip"
    response.headers["Vary"] = "Accept-Encoding"
    return response


class SettingsError(Exception):
    """The request's settings can't produce a build (reported to the user as a 400)."""


@app.errorhandler(SettingsError)
def _settings_error(exc: SettingsError):
    return jsonify(error=str(exc)), 400


@app.errorhandler(HTTPException)
def _http_error(exc: HTTPException):
    """The frontend always calls res.json(), so even framework errors (413, 404,
    405...) must come back as JSON rather than an HTML error page."""
    if exc.code == 413:
        return jsonify(error=f"That file is too large (the limit is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)."), 413
    return jsonify(error=exc.description or exc.name), exc.code


@app.errorhandler(Exception)
def _unexpected_error(exc: Exception):
    log.exception("Unhandled error")
    return jsonify(error="Something went wrong while processing that. Try different settings or another image."), 500

_detailed_palette_cache: list | None = None
_detailed_palette_error: str | None = None
# token -> {"image": PIL.Image, "name": str, "touched": float}
_sessions: dict[str, dict] = {}
_sessions_lock = threading.Lock()


def _session_bytes(session: dict) -> int:
    return session["image"].width * session["image"].height * 3


def _store_session(token: str, session: dict) -> None:
    """Keep a new upload, dropping the least recently used others past the memory budget."""
    with _sessions_lock:
        _sessions[token] = session
        total = sum(_session_bytes(s) for s in _sessions.values())
        for old in sorted(_sessions, key=lambda t: _sessions[t]["touched"]):
            if total <= SESSION_MEMORY_BYTES and len(_sessions) <= MAX_SESSIONS:
                break
            if old != token:
                total -= _session_bytes(_sessions.pop(old))


def _get_session(token) -> dict | None:
    with _sessions_lock:
        session = _sessions.get(token) if isinstance(token, str) else None
        if session is not None:
            session["touched"] = time.time()
        return session


_textures_cache = None


def get_textures():
    """Banner textures from the local client jar, loaded once per process."""
    global _textures_cache
    with _cache_lock:
        if _textures_cache is None:
            _textures_cache = BannerTextures(find_client_jar(None))
        return _textures_cache


_pattern_alpha_cache = None


def _pattern_alpha():
    """Pattern shapes from the client jar (for closest-average banners: their layers and their error)."""
    global _pattern_alpha_cache
    with _cache_lock:
        if _pattern_alpha_cache is None:
            _pattern_alpha_cache = pattern_alphas(get_textures())
        return _pattern_alpha_cache


def _attach_real_banner_tiles(grid) -> None:
    """Flat-palette modes: swap the flat per-slot colors in the preview for real
    banner renders (cloth shading + pattern). Silently keeps flat colors if no
    client jar is available."""
    if grid.shape_tiles is not None:
        return
    try:
        textures = get_textures()
    except FileNotFoundError:
        return
    attach_banner_tiles(grid, textures)


def _shelf_faces(woods) -> dict:
    """Shelf front faces for `woods`, from the client jar when there is one
    (flat stand-ins otherwise)."""
    try:
        textures = get_textures()
    except FileNotFoundError:
        textures = None
    return shelf_faces(textures, woods)


def _woods_used(grid, settings) -> list[str]:
    if grid.woods is None:
        return [settings["wood"]]
    return [w for w in WOOD_VARIANTS if any(w in row for row in grid.woods)]


def get_detailed_palette():
    """Every closest-average banner, not yet deduplicated (so it can be limited to some
    dyes first). Built once per server process -- the client jar's textures don't change."""
    global _detailed_palette_cache, _detailed_palette_error
    with _cache_lock:
        if _detailed_palette_cache is None and _detailed_palette_error is None:
            try:
                jar = find_client_jar(None)
                textures = BannerTextures(jar)
                _detailed_palette_cache = build_detailed_palette(textures)
            except FileNotFoundError as exc:
                _detailed_palette_error = str(exc)
        return _detailed_palette_cache


_color_palettes: dict[tuple[str, ...], list] = {}


def _color_palette(colors: tuple[str, ...]) -> list:
    """Closest-average palette limited to `colors`, deduplicated after limiting (cached per color set)."""
    raw = get_detailed_palette()
    if raw is None:
        raise FileNotFoundError(_detailed_palette_error)
    with _cache_lock:
        if colors not in _color_palettes:
            if len(_color_palettes) >= 8:
                _color_palettes.clear()
            _color_palettes[colors] = dedupe_by_color(restrict_palette(raw, colors))
        return _color_palettes[colors]


def build_palette(mode: str, colors: tuple[str, ...]):
    """Flat palette for the plain and closest-average modes, limited to `colors`."""
    if mode == "color":
        return _color_palette(colors)
    return build_custom_palette(colors)


_shape_bank_cache = None
_shape_bank_error: str | None = None


def get_shape_bank():
    """Built once per server process (needs the local client jar's textures)."""
    global _shape_bank_cache, _shape_bank_error
    with _cache_lock:
        if _shape_bank_cache is None and _shape_bank_error is None:
            try:
                _shape_bank_cache = build_shape_bank(BannerTextures(find_client_jar(None)))
            except FileNotFoundError as exc:
                _shape_bank_error = str(exc)
        if _shape_bank_cache is None:
            raise FileNotFoundError(_shape_bank_error)
        return _shape_bank_cache


def _too_wide(cols: int) -> SettingsError:
    return SettingsError(
        f"That build would be {cols} blocks wide (the limit is {MAX_WIDTH_BLOCKS}). "
        "Lower the height or unlock the aspect ratio."
    )


def _make_grid(image, settings, cancelled=None):
    """Returns (grid, candidate_count, flat_palette_or_None). `cancelled`: see image_to_slot_grid."""
    try:
        return _make_grid_unchecked(image, settings, cancelled)
    except GridTooWide as exc:  # auto-crop trimmed a frame, and that made it wider
        raise _too_wide(exc.cols) from None


def _make_grid_unchecked(image, settings, cancelled=None):
    # The width limit is checked by image_to_slot_grid (max_block_cols) as soon as it has
    # sized the grid -- after any auto-crop trim, which the page also sizes its sliders by --
    # and before any of the heavy work.
    color_map = settings["color_map"] if settings["mode"] == "plain" else "nearest"
    common = dict(
        dyes=settings["colors"],
        color_map=color_map,
        edge_amount=settings["edge_amount"], blocks_wide=settings["width"],
        auto_crop=settings["auto_crop"],
        auto_align=settings["auto_align"], crop_offset=settings["crop_offset"],
        crop_rect=settings["crop_rect"], max_block_cols=MAX_WIDTH_BLOCKS, cancelled=cancelled,
        perceptual=settings["perceptual"], auto_color=settings["auto_color"],
        wood_faces=_shelf_faces(settings["woods"]) if settings["wood"] == MIXED_WOOD else None,
    )
    if settings["mode"] == "shape":
        bank = restrict_bank(get_shape_bank(), settings["colors"])
        grid = image_to_slot_grid(
            image, settings["height"], None, shape_bank=bank,
            max_layers=settings["layers"], **common,
        )
        return grid, len(bank.entries), None
    palette = build_palette(settings["mode"], settings["colors"])
    # "Color range scaling" places every pixel by brightness, so there's no error to spread.
    dither = 0.0 if color_map == "scale" else settings["dither_strength"]
    grid = image_to_slot_grid(
        image, settings["height"], palette, dither_strength=dither,
        pattern_alpha=_pattern_alpha() if settings["mode"] == "color" else None,
        max_layers=settings["layers"] if settings["mode"] == "color" else 1, **common,
    )
    return grid, len(palette), palette


def _sweep_sessions():
    cutoff = time.time() - SESSION_TTL_SECONDS
    with _sessions_lock:
        for token in [t for t, s in _sessions.items() if s["touched"] < cutoff]:
            _sessions.pop(token, None)
    # Generated schematics live in WORK_DIR/<token>/ -- remove old ones too.
    for child in WORK_DIR.iterdir():
        try:
            if child.is_dir() and child.stat().st_mtime < cutoff:
                shutil.rmtree(child, ignore_errors=True)
        except OSError:
            continue


def _safe_stem(name: str) -> str:
    """Filename stem that is safe on every OS and in a Content-Disposition header."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("._-")
    return stem[:64] or "i2bs"


def _archive_upload(data: bytes, filename: str, token: str) -> None:
    """Save an upload (HEIC, TIFF and WebP converted to JPEG or PNG, everything else
    exactly as received), then drop all but the newest KEEP_UPLOADS.

    Names start with a nanosecond timestamp, so sorting them sorts by age. Failing
    to save is logged and otherwise ignored: the upload itself still works."""
    if KEEP_UPLOADS <= 0:
        return
    ext = Path(filename).suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,5}", ext):
        ext = ".bin"
    try:
        converted = convert_upload(data)
    except Exception as exc:  # keep the original rather than lose the upload
        log.warning("Couldn't convert the upload, saving it as received: %s", exc)
        converted = None
    if converted:
        data, ext = converted
    name = f"{time.time_ns()}_{token}_{_safe_stem(filename)}{ext}"
    try:
        with _archive_lock:
            ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
            (ARCHIVE_DIR / name).write_bytes(data)
            saved = sorted(p for p in ARCHIVE_DIR.iterdir() if p.is_file() and p.name[:1].isdigit())
            for old in saved[:-KEEP_UPLOADS]:
                old.unlink(missing_ok=True)
    except OSError as exc:
        log.warning("Couldn't save the upload to %s: %s", ARCHIVE_DIR, exc)


def _jar_status() -> dict:
    try:
        jar = find_client_jar(None)
    except FileNotFoundError as exc:
        return {"available": False, "message": str(exc)}
    return {"available": True, "jar": jar.parent.name}


MODES = ("shape", "color", "plain")
# Older names: "detailed" became Closest Average; "custom" and "all" became Plain Banners.
_MODE_ALIASES = {"detailed": "color", "custom": "plain", "all": "plain"}


def _finite_float(value, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _parse_settings(args) -> dict:
    mode = args.get("mode", "shape")
    all_colors = mode == "all"  # the old All Dyes mode: plain banners in every color
    mode = _MODE_ALIASES.get(mode, mode)
    if mode not in MODES:
        mode = "shape"
    edge_priority = _finite_float(args.get("edge_priority", 0), 0.0)
    edge_amount = max(0.0, min(1.0, edge_priority / 100))
    try:
        height = int(args.get("height", DEFAULT_HEIGHT))
    except (TypeError, ValueError):
        height = DEFAULT_HEIGHT
    height = max(1, min(height, MAX_HEIGHT_BLOCKS))

    lock_aspect = str(args.get("lock_aspect", "1")).lower() in ("1", "true", "on")
    width = None
    if not lock_aspect:
        try:
            width = int(args.get("width", DEFAULT_HEIGHT))
        except (TypeError, ValueError):
            width = DEFAULT_HEIGHT
        width = max(1, min(width, MAX_WIDTH_BLOCKS))

    fidelity = _finite_float(args.get("fidelity", 0), 0.0)
    dither_strength = max(0.0, min(1.0, fidelity / 100))

    wood = args.get("wood", "oak")
    if wood not in WOOD_VARIANTS and wood != MIXED_WOOD:
        wood = "oak"
    woods = parse_wood_names(args.get("woods", ",".join(WOOD_VARIANTS)), strict=False)
    if wood == MIXED_WOOD and not woods:
        raise SettingsError("Pick at least one wood for mixed wood.")

    try:
        layers = int(args.get("layers", DEFAULT_LAYERS))
    except (TypeError, ValueError):
        layers = DEFAULT_LAYERS
    layers = max(1, min(layers, MAX_LAYERS))
    auto_crop = str(args.get("auto_crop", "")).lower() in ("1", "true", "on")
    auto_align = str(args.get("auto_align", "")).lower() in ("1", "true", "on")
    perceptual = str(args.get("perceptual", "1")).lower() in ("1", "true", "on")  # Prioritize hue
    auto_color = str(args.get("auto_color", "1")).lower() in ("1", "true", "on")  # Auto balance
    try:
        turns = int(args.get("turns", 0)) % 4  # quarter turns clockwise
    except (TypeError, ValueError):
        turns = 0
    straighten = round(max(-MAX_STRAIGHTEN, min(MAX_STRAIGHTEN, _finite_float(args.get("straighten", 0), 0.0))), 1)
    crop_rect = None
    try:
        vals = [float(args[k]) for k in ("crop_l", "crop_t", "crop_r", "crop_b")]
        if all(math.isfinite(v) for v in vals):
            l, t, r, b = (max(0.0, min(1.0, v)) for v in vals)
            if r - l >= 0.001 and b - t >= 0.001:  # one shelf of a 160-block build is 0.6%
                crop_rect = (l, t, r, b)
    except (KeyError, TypeError, ValueError):
        pass
    crop_offset = []
    for key in ("crop_x", "crop_y"):
        v = _finite_float(args.get(key, 0.5), 0.5)
        crop_offset.append(max(0.0, min(1.0, v)))

    color_map = "scale" if args.get("color_map") == "scale" else "nearest"
    colors = tuple(DYE_COLORS) if all_colors else parse_dye_names(args.get("colors", ",".join(DYE_COLORS)), strict=False)
    if not colors:
        raise SettingsError("Pick at least one color.")
    return {
        "wood": wood, "woods": woods, "colors": colors, "color_map": color_map,
        "mode": mode, "height": height, "width": width, "lock_aspect": lock_aspect,
        "dither_strength": dither_strength, "edge_amount": edge_amount,
        "auto_crop": auto_crop,
        "auto_align": auto_align, "crop_offset": tuple(crop_offset), "crop_rect": crop_rect,
        "layers": layers, "perceptual": perceptual, "auto_color": auto_color,
        "turns": turns, "straighten": straighten,
    }


def _background_rgb(image: Image.Image) -> np.ndarray:
    """Median color of the image's outer edge, a good guess at its background.
    The shelf wood shows around every banner, so it should blend with that."""
    arr = np.asarray(image)  # uint8: only the edge strips become floats (a big photo would be gigabytes)
    h, w = arr.shape[:2]
    m = max(1, min(h, w) // 20)
    edge = np.concatenate([arr[:m].reshape(-1, 3), arr[-m:].reshape(-1, 3),
                           arr[:, :m].reshape(-1, 3), arr[:, -m:].reshape(-1, 3)])
    return np.median(edge.astype(np.float64), axis=0)


def _nearest_wood(avg_rgb) -> str:
    return min(
        WOOD_COLORS.items(),
        key=lambda kv: sum((float(avg_rgb[i]) - kv[1][i]) ** 2 for i in range(3)),
    )[0]


def _png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    # Level 6, not 1: a full-size wall repeats a lot, and compresses to well under half.
    img.save(buf, format="PNG", compress_level=6)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _thumb_data_url(img: Image.Image) -> str:
    # Only shown small, beside the build: quality 70 is plenty and about half the bytes of 85.
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _hex(rgb):
    return "#%02x%02x%02x" % rgb


def _token_for_log(token) -> str | None:
    return token if isinstance(token, str) and TOKEN_RE.match(token) else None


def _settings_for_log(settings: dict) -> dict:
    return {
        "mode": settings["mode"], "height": settings["height"], "width": settings["width"],
        "layers": settings["layers"], "wood": settings["wood"], "colors": len(settings["colors"]),
        "perceptual": int(settings["perceptual"]), "auto_color": int(settings["auto_color"]),
        **({"turns": settings["turns"]} if settings["turns"] else {}),
        **({"straighten": settings["straighten"]} if settings["straighten"] else {}),
    }


# The upload turned and straightened as the page asked (see orient_image), kept for the
# last few: every preview of a rotated image needs it, and redoing it costs as much as
# the rest of a small preview.
_oriented_cache: "OrderedDict[tuple, tuple[Image.Image, Image.Image]]" = OrderedDict()
_oriented_lock = threading.Lock()


def _oriented(session: dict, settings: dict) -> Image.Image:
    image, turns, degrees = session["image"], settings["turns"], settings["straighten"]
    if not turns and not degrees:
        return image
    key = (id(image), turns, degrees)
    with _oriented_lock:
        hit = _oriented_cache.get(key)
        if hit is not None and hit[0] is image:
            _oriented_cache.move_to_end(key)
            return hit[1]
    with _phase("orient"):
        out = orient_image(image, turns, degrees)
    with _oriented_lock:
        _oriented_cache[key] = (image, out)  # holding the source keeps its id from being reused
        while len(_oriented_cache) > 2:
            _oriented_cache.popitem(last=False)
    return out


@app.route("/", methods=["GET"])
def index():
    g.csp_nonce = secrets.token_urlsafe(16)  # only the page's own inline script may run
    page = _minify_page(render_template(
        "index.html",
        jar=_jar_status(),
        has_logo=theme_assets.has_logo(),
        logo_size=theme_assets.logo_size(),
        version=__version__,
        wood_variants=WOOD_VARIANTS,
        dye_hexes=[_hex(c) for c in DYE_COLORS.values()],
        default_colors=list(DYE_COLORS),
        dyes={name: _hex(c) for name, c in DYE_COLORS.items()},
        wood_hexes={name: _hex(c) for name, c in WOOD_COLORS.items()},
        max_upload=MAX_UPLOAD_BYTES,
        report_timings=ACTIVITY_LOG_ON,
    ))
    return page.replace("<script>", f'<script nonce="{g.csp_nonce}">')


@app.route("/theme-tex/<name>")
def theme_texture(name):
    """Background textures and the logo, from the user's own Minecraft install."""
    data = theme_assets.get(name)
    if data is None:
        return jsonify(error="Not available."), 404
    mimetype = "image/webp" if data[8:12] == b"WEBP" else "image/png"
    return Response(data, mimetype=mimetype, headers={"Cache-Control": "public, max-age=86400"})


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(jar=_jar_status())


@app.route("/api/upload", methods=["POST"])
def api_upload():
    _sweep_sessions()
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="Choose an image file first."), 400
    data = file.read()
    _note(name=_safe_stem(file.filename), bytes=len(data))
    with _heavy():
        try:
            with _phase("decode"):
                image = open_image(io.BytesIO(data), max_pixels=MAX_IMAGE_PIXELS).convert("RGB")
        except ImageTooLarge:
            return jsonify(error=f"That image has too many pixels (the limit is {MAX_IMAGE_PIXELS // 1_000_000} megapixels)."), 400
        except Exception:
            return jsonify(error="Couldn't read that as an image."), 400

        token = secrets.token_hex(6)
        _note(token=token, size=f"{image.width}x{image.height}")
        if KEEP_UPLOADS > 0:
            with _phase("archive"):
                _archive_upload(data, file.filename, token)
        _store_session(token, {"image": image, "name": _safe_stem(file.filename), "touched": time.time()})

        with _phase("thumb"):
            scale = min(1.0, 640 / max(image.width, image.height))
            tw, th = max(1, round(image.width * scale)), max(1, round(image.height * scale))
            thumb = image if (tw, th) == image.size else image.resize((tw, th), Image.Resampling.BILINEAR)
            thumbnail = _thumb_data_url(thumb)
            suggested_wood = _nearest_wood(_background_rgb(thumb))
        return jsonify(
            token=token,
            width=image.width,
            height=image.height,
            thumbnail=thumbnail,
            suggested_wood=suggested_wood,
        )


@app.route("/api/preview", methods=["GET"])
def api_preview():
    _note(token=_token_for_log(request.args.get("token")))
    session = _get_session(request.args.get("token", ""))
    if session is None:
        return jsonify(error="Upload an image first (session expired)."), 404

    settings = _parse_settings(request.args)
    _note(**_settings_for_log(settings))
    with _latest_preview(request.args.get("token", "")) as superseded, _heavy():
        def check():
            if superseded():
                _note(cancelled=1)
                raise Cancelled
        check()
        try:
            with _phase("grid"):
                grid, palette_size, palette = _make_grid(_oriented(session, settings), settings, cancelled=superseded)
        except FileNotFoundError as exc:
            return jsonify(error=f"This mode needs a local Minecraft client jar: {exc}"), 400
        except Cancelled:
            _note(cancelled=1)
            raise
        check()
        with _phase("render"):
            _attach_real_banner_tiles(grid)
            woods_used = _woods_used(grid, settings)
            preview_img = render_preview(grid, wood=settings["wood"], faces=_shelf_faces(woods_used), max_pixels=PREVIEW_MAX_PIXELS)
        check()
        with _phase("encode"):
            preview_url = _png_data_url(preview_img)
    _note(blocks=f"{grid.block_cols}x{grid.block_rows}")

    return jsonify(
        preview=preview_url,
        block_cols=grid.block_cols,
        block_rows=grid.block_rows,
        banner_cols=grid.block_cols * 3,
        palette_size=palette_size,
        banners_used=len({e for row in grid.entries for e in row}),
        mean_error=round(grid.mean_error, 1),
        max_error=441,
        crop_box=grid.crop_box,
        crop_slack=grid.crop_slack,
        grid_box=grid.grid_box,
        size_aspect=grid.size_aspect,
        woods_used=woods_used,
        exceeds_structure_limit=grid.block_cols > STRUCTURE_BLOCK_MAX_AXIS or grid.block_rows > STRUCTURE_BLOCK_MAX_AXIS,
    )


@app.route("/api/generate", methods=["POST"])
def api_generate():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
    _note(token=_token_for_log(data.get("token")))
    session = _get_session(data.get("token", ""))
    if session is None:
        return jsonify(error="Upload an image first (session expired)."), 404

    settings = _parse_settings(data)
    wood = settings["wood"]
    formats = data.get("formats")
    if not isinstance(formats, list):
        formats = []
    formats = list(dict.fromkeys(f for f in formats if f in ("schem", "litematic", "nbt", "world"))) or ["litematic"]
    _note(**_settings_for_log(settings), formats=",".join(formats))

    _sweep_sessions()  # generated files are swept too
    with _heavy():
        return _write_schematics(session, settings, wood, formats)


def _write_schematics(session, settings, wood, formats):
    try:
        with _phase("grid"):
            image = _oriented(session, settings)
        grid, palette_size, palette = _make_grid(image, settings)
    except FileNotFoundError as exc:
        return jsonify(error=f"This mode needs a local Minecraft client jar: {exc}"), 400

    out_token = secrets.token_hex(6)
    out_dir = WORK_DIR / out_token
    out_dir.mkdir(parents=True, exist_ok=True)

    _note(blocks=f"{grid.block_cols}x{grid.block_rows}", output=out_token)
    written = []
    warning = None
    with _phase("write"):
        for fmt in formats:
            if fmt == "schem":
                path = out_dir / f"{session['name']}.schem"
                write_schem(grid, wood, path)
            elif fmt == "litematic":
                path = out_dir / f"{session['name']}.litematic"
                write_litematic(grid, wood, path, name=session["name"])
            elif fmt == "nbt":
                path = out_dir / f"{session['name']}.nbt"
                write_structure(grid, wood, path)
                if grid.block_cols > STRUCTURE_BLOCK_MAX_AXIS or grid.block_rows > STRUCTURE_BLOCK_MAX_AXIS:
                    warning = (
                        f"{grid.block_cols}x{grid.block_rows} exceeds the vanilla structure "
                        f"block's {STRUCTURE_BLOCK_MAX_AXIS}-per-axis limit -- the .nbt file "
                        "was still written but a plain structure block won't load it. Use "
                        ".schem or .litematic instead, or lower the height."
                    )
            elif fmt == "world":
                path = out_dir / f"{session['name']}.zip"
                write_world(grid, wood, path, name=session["name"], icon=image)
            else:
                continue
            written.append({"format": fmt, "name": path.name, "url": url_for("download", token=out_token, filename=path.name)})

    return jsonify(
        files=written,
        block_cols=grid.block_cols,
        block_rows=grid.block_rows,
        palette_size=palette_size,
        warning=warning,
    )


@app.route("/api/metrics", methods=["POST"])
def api_metrics():
    """Timings the page measured on the visitor's side, logged one line per event as
    event=client-<kind>. net_ms is request_ms less server_ms: the network and any
    proxy in between."""
    data = request.get_json(silent=True, force=True)
    events = data.get("events") if isinstance(data, dict) else None
    if not ACTIVITY_LOG_ON or not isinstance(events, list):
        return "", 204
    visitor = _visitor_id(g.client)
    for event in events[:MAX_CLIENT_EVENTS]:
        if not isinstance(event, dict) or event.get("event") not in CLIENT_EVENTS:
            continue
        fields = {"event": "client-" + event["event"], "visitor": visitor, "token": _token_for_log(event.get("token"))}
        for key in CLIENT_FIELDS:
            value = event.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                fields[key] = max(0, min(round(value), 10**10))
        if "request_ms" in fields and "server_ms" in fields:
            fields["net_ms"] = max(0, fields["request_ms"] - fields["server_ms"])
        activity_log.info("%s", " ".join(f"{k}={_logfmt(v)}" for k, v in fields.items() if v is not None))
    return "", 204


@app.route("/download/<token>/<filename>")
def download(token, filename):
    # Tokens are always 12 hex chars; anything else (e.g. "..") must never reach the filesystem.
    _note(output=_token_for_log(token), file=filename[:100])
    out_dir = WORK_DIR / token
    if not TOKEN_RE.match(token) or not out_dir.is_dir():
        return jsonify(error="That download has expired. Generate the schematic again."), 404
    return send_from_directory(out_dir, filename, as_attachment=True)


def _env_int(parser, name: str, default: int) -> int:
    try:
        return int(os.environ.get(name) or default)
    except ValueError:
        parser.error(f"${name}: not a whole number: {os.environ[name]!r}")


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    return value not in ("0", "false", "off", "no")


def main(argv: list[str] | None = None) -> None:
    global ARCHIVE_DIR, KEEP_UPLOADS, CLIENT_IP_HEADER, RATE_LIMITS_ON, SESSION_MEMORY_BYTES, ACTIVITY_LOG_ON, LOG_IPS
    parser = argparse.ArgumentParser(prog="i2bs-web", description="Run the i2bs web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Interface to bind (default: 127.0.0.1). The app has no auth; to serve it publicly, put a reverse proxy or tunnel in front and set --client-ip-header.")
    parser.add_argument("--client-ip-header", default=None, metavar="HEADER", help=f"Header your proxy puts the visitor's IP address in, e.g. CF-Connecting-IP or X-Forwarded-For (default: ${CLIENT_IP_ENV_VAR}, else none: use the connection's address). Without it, everyone behind the proxy shares one set of rate limits. Only set it if the server can't be reached except through that proxy.")
    parser.add_argument("--no-rate-limit", action="store_true", help=f"Turn off the per-visitor request limits (or set ${RATE_LIMIT_ENV_VAR}=0)")
    parser.add_argument("--port", type=int, default=32689, help="Port (default: 32689)")
    parser.add_argument("--assets", default=None, metavar="JAR", help="Path to a Minecraft client jar (for shape/color modes and real banner previews); auto-detected from your Minecraft install (or $I2BS_JAR) if omitted")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--archive-dir", default=None, metavar="DIR", help=f"Where uploaded images are saved (default: ${ARCHIVE_ENV_VAR}, else ~/.i2bs/uploads)")
    parser.add_argument("--keep-uploads", type=int, default=None, metavar="N", help=f"Save uploads to disk, keeping the N most recent (default: ${KEEP_ENV_VAR}, else 0: save none)")
    parser.add_argument("--no-activity-log", action="store_true", help=f"Don't log visitor activity (uploads, previews, downloads...), or set ${ACTIVITY_LOG_ENV_VAR}=0")
    parser.add_argument("--log-ips", action="store_true", help=f"Put visitors' IP addresses in the activity log (or set ${LOG_IPS_ENV_VAR}=1). By default it shows a short hash of each address instead, keyed by ${LOG_KEY_ENV_VAR} (else a new key each run)")
    parser.add_argument("--open", action="store_true", help="Open the UI in your browser on start")
    parser.add_argument("--debug", action="store_true", help="Flask debug mode (auto-reload; never enable on an exposed host)")
    args = parser.parse_args(argv)
    if args.assets:
        jar = Path(args.assets).expanduser()
        if not jar.is_file():
            parser.error(f"--assets: not a file: {jar}")
        os.environ[JAR_ENV_VAR] = str(jar)
    if args.archive_dir:
        ARCHIVE_DIR = Path(args.archive_dir).expanduser()
    keep = args.keep_uploads
    if keep is None:
        keep = _env_int(parser, KEEP_ENV_VAR, 0)
    KEEP_UPLOADS = max(0, keep)
    CLIENT_IP_HEADER = (args.client_ip_header or os.environ.get(CLIENT_IP_ENV_VAR) or "").strip() or None
    RATE_LIMITS_ON = not args.no_rate_limit and os.environ.get(RATE_LIMIT_ENV_VAR, "1").strip().lower() not in ("0", "false", "off", "no")
    busy.configure(_env_int(parser, BUSY_SLOTS_ENV_VAR, busy.slots), busy.per_client, busy.wait)
    SESSION_MEMORY_BYTES = max(64, _env_int(parser, SESSION_MEMORY_ENV_VAR, SESSION_MEMORY_BYTES >> 20)) << 20

    ACTIVITY_LOG_ON = not args.no_activity_log and _env_flag(ACTIVITY_LOG_ENV_VAR, True)
    LOG_IPS = args.log_ips or _env_flag(LOG_IPS_ENV_VAR, False)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # Activity lines carry their own timestamp (the startup messages don't need one).
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%dT%H:%M:%S%z"))
    activity_log.addHandler(handler)
    activity_log.propagate = False
    status = _jar_status()
    url = f"http://{args.host}:{args.port}"
    log.info("i2bs running at %s", url)
    if status["available"]:
        log.info("Minecraft textures: %s", status["jar"])
    else:
        log.warning("No Minecraft client jar found -- shape-matched and closest-average modes are disabled. %s", status["message"])
    if KEEP_UPLOADS:
        log.info("Saving the %d most recent uploads to %s", KEEP_UPLOADS, ARCHIVE_DIR)
    log.info(
        "Rate limits %s; visitor address from %s; %d busy slot(s); %d MB for uploaded images",
        "on" if RATE_LIMITS_ON else "OFF", CLIENT_IP_HEADER or "the connection", busy.slots, SESSION_MEMORY_BYTES >> 20,
    )
    if ACTIVITY_LOG_ON:
        log.info("Activity log on; visitors shown by %s", "IP address" if LOG_IPS else "a hash of their address")
    if args.open:
        import threading, webbrowser
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    if args.debug:
        app.run(host=args.host, port=args.port, debug=True)
    else:
        from waitress import serve  # production WSGI server; no Werkzeug debugger or dev-server warning
        serve(
            app, host=args.host, port=args.port, threads=WAITRESS_THREADS,
            connection_limit=200, channel_timeout=60, asyncore_use_poll=True,
            # Refuse oversized bodies while reading them, before Flask sees them.
            max_request_body_size=MAX_UPLOAD_BYTES + 1024 * 1024, max_request_header_size=64 * 1024,
            ident="i2bs",
        )


if __name__ == "__main__":
    main()
