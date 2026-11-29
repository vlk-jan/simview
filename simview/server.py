"""FastAPI server that serves a scene to the browser viewer, plus its background-thread handle."""

import asyncio
import copy
import gzip
import hashlib
import html
import json
import logging
import os
import re
import secrets
import threading
import time
from collections import deque
from collections.abc import Sequence
from contextlib import asynccontextmanager
from importlib.resources import files
from pathlib import Path

import orjson
import uvicorn
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.datastructures import Headers
from starlette.middleware.gzip import GZipMiddleware
from starlette.types import Scope

from simview.columnar import columnarize_states, is_columnar, rewrite_blobs
from simview.preload import render_index
from simview.utils import (
    dialable_host,
    dumps_json,
    find_free_port,
    loads_json,
    read_maybe_gzipped_bytes,
)

logger = logging.getLogger("simview.server")

INDEX_HTML = str(files("simview").joinpath("templates", "index.html"))
STATIC = str(files("simview").joinpath("static"))

# Local-only viewer: CORS is restricted to localhost/127.0.0.1 on any port so a
# browser tab open on another local dev server can't be silently allowed, while
# still letting the bundled UI (served from the same host) talk to the API.
# The host list is shared with the /ws/states origin check (see
# _LOCAL_ORIGIN_RE below), so the two can't drift apart.
_LOCAL_HOSTS = r"(localhost|127\.0\.0\.1|\[::1\])"
_ALLOWED_ORIGIN_REGEX = rf"^https?://{_LOCAL_HOSTS}(:\d+)?$"

# The same host list, compiled, for the /ws/states origin check (see
# _ws_origin_allowed): CORS does not apply to WebSockets, so the endpoint has
# to check the browser's Origin header itself.
_LOCAL_ORIGIN_RE = re.compile(rf"^{_LOCAL_HOSTS}(:\d+)?$")
# A bare address (IPv4 or IPv6 literal, optionally bracketed) -- what a Host
# header holds when the browser dialed the server by address rather than by a
# (rebindable) name. Also used by that check.
_IP_LITERAL_RE = re.compile(r"^\[?[0-9A-Fa-f:.]+\]?$")

# Hosts run()/ViewerHandle bind to without a warning (see _warn_public_bind).
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# Hard cap on the declared size of any request body. /batch-names is the only
# endpoint that accepts one, and a scene's batch names are a handful of short
# strings, so 1 MiB is orders of magnitude above legitimate use while keeping a
# rogue POST (or a runaway client) from ballooning memory or the on-disk
# sidecar.
_MAX_REQUEST_BODY_BYTES = 1 << 20
# Per-name cap for POST /batch-names, same reasoning per string.
_MAX_BATCH_NAME_CHARS = 256

# Subdirectories of simview/static that hold vendored, version-pinned third-party
# libraries. These never change for a given release, so they get a long-lived,
# immutable cache header. Everything else under /static (our own JS/CSS/textures)
# gets a short revalidation window and relies on StaticFiles' ETag/Last-Modified
# instead (see the mount() call below).
_IMMUTABLE_STATIC_DIRS = ("lib/",)

# Live mode: how many recent frames to keep for replaying to viewers that
# connect mid-run. Bounded so an open-ended run (RL training, a long-running
# sim) doesn't grow the server's memory without limit; a viewer connecting
# after the cap is reached sees the most recent window rather than the whole
# run. The full run is still whatever the producer keeps in scene.states.
_LIVE_FRAME_BUFFER_MAXLEN = 10_000
# How many frames to put in one catch-up WebSocket message. The client feeds
# every message through the same processStatesChunk path (SimView.js), so
# slicing the replay costs nothing there and avoids serializing (and buffering
# in memory, twice) one multi-megabyte string for a long run.
_CATCHUP_CHUNK_SIZE = 500
# How long one client's send may stall before that client is dropped. Shorter
# than live.py's _BROADCAST_TIMEOUT, so a stalled tab is evicted before the
# sender gives up on the frame for everyone else.
_CLIENT_SEND_TIMEOUT = 2.0


class _RangeNotSatisfiable(Exception):
    """A well-formed Range that lies outside the blob -- answered with 416,
    as opposed to an absent/unusable one, which just serves the whole thing."""


def _parse_byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """Parse a `Range: bytes=start-end` header into an inclusive `(start, end)`.

    The only caller (WindowedField.js) only ever sends this one form, so
    that's the only one handled -- everything else (absent, a suffix or
    open-ended range, a non-bytes unit, multi-range, garbage) returns None,
    which RFC 9110 permits treating the same as "no range": serve the whole
    representation. Raises `_RangeNotSatisfiable` when the range is
    well-formed but lies outside the blob.
    """
    if not header or size == 0:
        return None
    unit, _, spec = header.partition("=")
    if unit.strip().lower() != "bytes":
        return None
    start_text, sep, end_text = spec.strip().partition("-")
    if not sep or not start_text or not end_text:
        return None

    try:
        start = int(start_text)
        end = int(end_text)
    except ValueError:
        return None

    if end < start:
        # RFC 9110 §14.1.1: last-pos < first-pos makes the whole Range header
        # invalid, to be ignored (full 200), not a 416.
        return None
    if start < 0 or start >= size:
        raise _RangeNotSatisfiable
    return start, min(end, size - 1)


def _not_found(what: str) -> JSONResponse:
    return JSONResponse({"message": f"{what} data not available"}, status_code=404)


def _warn_public_bind(host: str) -> None:
    """Warn when the server is bound where other machines can reach it.

    The server has no authentication: anyone who can connect can read the
    scene data and persist batch names to disk next to the scene file. That is
    fine on loopback (the default, and all a personal viewer needs) and a
    deliberate choice on e.g. an HPC login node -- hence a warning, not an
    error.
    """
    if host not in _LOOPBACK_HOSTS:
        logger.warning(
            "Serving on %s with NO authentication: anyone who can reach this "
            "address can read the scene data and write batch names. Only bind "
            "to a shared interface on networks you trust.",
            host,
        )


def _host_of(authority: str) -> str:
    """The host part of a Host-header-style `host[:port]` authority, keeping
    IPv6 brackets intact ('[::1]:5420' -> '[::1]')."""
    if authority.startswith("["):
        return authority.partition("]")[0] + "]"
    return authority.partition(":")[0]


def _ws_origin_allowed(websocket: WebSocket) -> bool:
    """Whether /ws/states should serve this connection.

    Browsers always send an Origin header on WebSocket connections, and CORS
    does not apply to them, so without this check any site open in the user's
    browser could connect to a running live viewer and read every pushed
    frame. Two origins are allowed:

    * a localhost one (the viewer itself, another local dev server, the
      Jupyter iframe), matching the CORS list above;
    * a same-origin one -- the Origin's host:port equals the Host header, i.e.
      a page this very server served, connecting back to the address it was
      loaded from. The Host must additionally name an address or 'localhost':
      a hostname that Origin and Host agree on is the DNS-rebinding signature,
      while an address the browser actually dialed is by construction this
      machine. (The trade-off: a live viewer reached by hostname over the LAN
      is refused -- reach it by address, e.g. http://10.0.0.5:5420.)

    A missing Origin (tests, non-browser tooling) is allowed; browsers never
    omit it.
    """
    origin = websocket.headers.get("origin")
    if origin is None:
        return True
    match = re.match(r"^https?://([^/?#]+)", origin)
    if not match:
        return False
    if _LOCAL_ORIGIN_RE.match(match.group(1)):
        return True
    host_header = websocket.headers.get("host", "")
    if match.group(1) != host_header:
        return False
    return _host_allowed(host_header)


def _host_allowed(host_header: str) -> bool:
    """Whether a Host header names 'localhost' or an address -- anything else
    may be an attacker's DNS-rebound name (see _ws_origin_allowed)."""
    host = _host_of(host_header)
    return host == "localhost" or _IP_LITERAL_RE.match(host) is not None


class _HostCheckMiddleware:
    """Rejects HTTP requests whose Host isn't 'localhost' or an address.

    The DNS-rebinding guard for the HTTP routes, the same Host rule
    _ws_origin_allowed applies: after a rebind an attacker's page is
    same-origin with the server, so CORS no longer stops it reading /model
    (which carries the blob token) or POSTing /batch-names. A request with no
    Host header (HTTP/1.0 tooling) is let through; browsers always send one.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope: Scope, receive, send):
        if scope["type"] == "http":
            host_header = Headers(scope=scope).get("host")
            if host_header is not None and not _host_allowed(host_header):
                response = JSONResponse(
                    {"message": "Invalid Host header"}, status_code=400
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


class _BodySizeLimitMiddleware:
    """Rejects requests whose declared body exceeds _MAX_REQUEST_BODY_BYTES.

    Checks Content-Length and answers 413 before FastAPI/uvicorn buffers and
    parses anything. A chunked request with no Content-Length slips past this
    -- acceptable for a local single-user tool, where the point is bounding
    what a casual or runaway client can push, not defeating a deliberate
    attacker with full protocol control.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope: Scope, receive, send):
        if scope["type"] == "http":
            length = Headers(scope=scope).get("content-length")
            if length is not None and length.isdigit():
                if int(length) > _MAX_REQUEST_BODY_BYTES:
                    response = JSONResponse(
                        {
                            "message": (
                                f"Request body exceeds {_MAX_REQUEST_BODY_BYTES} bytes"
                            )
                        },
                        status_code=413,
                    )
                    await response(scope, receive, send)
                    return
        await self.app(scope, receive, send)


class BatchNamesRequest(BaseModel):
    names: list[str]


class CacheControlStaticFiles(StaticFiles):
    """StaticFiles that adds a Cache-Control header based on the asset's path."""

    def file_response(
        self, full_path, stat_result, scope: Scope, status_code: int = 200
    ):
        response = super().file_response(full_path, stat_result, scope, status_code)
        # full_path is the absolute filesystem path of the matched file; check it
        # (rather than scope["path"]) since the latter is mount-relative and its
        # exact shape depends on how the StaticFiles app was mounted.
        # self.directory is set from the `directory=` kwarg we always pass to
        # StaticFiles.__init__ (see the mount() call below), so it's never None
        # here even though the base class types it as Optional for callers that
        # use `packages=` instead.
        assert self.directory is not None
        # Starlette hands us the realpath of the file; resolve our directory
        # the same way or a symlinked install (HPC homes, macOS /tmp, a
        # symlinked venv) makes relative_to raise and every asset 500.
        rel_path = (
            Path(full_path).relative_to(os.path.realpath(self.directory)).as_posix()
        )
        if rel_path.startswith(_IMMUTABLE_STATIC_DIRS):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        else:
            response.headers["Cache-Control"] = "public, max-age=60"
        return response


class SimViewServer:
    """Serve one scene's `model`/`states` (and their binary blobs) to the viewer.

    Built from a scene file (`sim_path`), an already-loaded `data` dict, or
    both (merged inputs keep their paths for the batch-names sidecar). With
    `live=True`, frames are pushed over `/ws/states` instead of served from
    `/states` -- see `simview.live.LiveViewer`.
    """

    def __init__(
        self,
        sim_path: str | Path | Sequence[str | Path] | None = None,
        data: dict | None = None,
        live: bool = False,
        frame_buffer_size: int = _LIVE_FRAME_BUFFER_MAXLEN,
        batch_selections: Sequence[str | Sequence[int] | None] | None = None,
    ):
        if sim_path is None and data is None:
            raise ValueError("Provide 'sim_path' and/or 'data'")
        # Live streaming mode (see simview.live.LiveViewer): /states reports
        # {"live": true} instead of serving a (possibly empty) states array,
        # and a /ws/states endpoint is registered to push frames as they're
        # produced. self.ws_clients is only ever mutated on self.loop (captured
        # by the lifespan hook below), the same loop broadcast_frame runs on,
        # so a broadcast never races a client connecting/disconnecting.
        self.live = live
        self.loop: asyncio.AbstractEventLoop | None = None
        self.ws_clients: set[WebSocket] = set()
        # Recent frames (live mode only), replayed as the catch-up messages to
        # a client connecting after the run started. Mirrors scene.states,
        # which LiveViewer.push_state also appends to via scene.add_state --
        # kept as a separate buffer here rather than reaching into the scene so
        # SimViewServer doesn't need a reference to it. Bounded: on a run
        # longer than the cap the oldest frames are forgotten, so a late viewer
        # replays the most recent window instead of the entire history.
        # Each entry is (absolute frame index, frame): the index rides with
        # the frame so a catch-up never has to reconstruct it from
        # `frames_pushed - len(buffer)`, whose two halves are updated by
        # different threads and could be read mid-update.
        self.frame_buffer: deque[tuple[int, dict]] = deque(maxlen=frame_buffer_size)
        # Absolute index (in the producer's scene.states) of the next frame to
        # enter frame_buffer. Maintained by push_frame on the producer's thread
        # and read there only (live.py); catch-up reads the indices stored in
        # the buffer instead.
        self.frames_pushed = 0
        self._batch_selections = (
            None if batch_selections is None else [str(s) for s in batch_selections]
        )
        if sim_path is None:
            self.sim_paths: list[Path] | None = None
        elif isinstance(sim_path, (str, Path)):
            self.sim_paths = [Path(sim_path)]
        else:
            self.sim_paths = [Path(p) for p in sim_path]
        if data is None and len(self.sim_paths or []) > 1:
            raise ValueError(
                "Several 'sim_path's need a merged 'data' -- use "
                "SimViewServer.start(), which merges them."
            )
        # Single-file convenience accessor, used by _load_data when nothing is preloaded.
        self.sim_path = self.sim_paths[0] if self.sim_paths else None
        self._preloaded_data = data
        self.model_data = None
        # Serializes model_data mutate+repack: the producer thread
        # (set_episodes) and the event loop (/batch-names) both repack, and
        # gzip releases the GIL, so an older snapshot could land last.
        self._model_lock = threading.Lock()

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            # Captured here (rather than e.g. in run()) because this runs on
            # the server thread's event loop once uvicorn starts serving --
            # LiveViewer's sender thread needs this exact loop object to
            # schedule broadcast_frame via asyncio.run_coroutine_threadsafe.
            self.loop = asyncio.get_running_loop()
            yield

        self.app = FastAPI(lifespan=lifespan)

        # Local viewer only: restrict cross-origin requests to localhost/127.0.0.1.
        # No allow_credentials: the API doesn't use cookies or auth headers, and
        # combining credentials with an any-localhost-port origin regex would let
        # any other local dev server read a scene's data with the user's session.
        self.app.add_middleware(
            CORSMiddleware,
            allow_origin_regex=_ALLOWED_ORIGIN_REGEX,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )
        # Body-size cap for the one endpoint with a request body. Added after
        # CORS above, so it wraps it and rejects oversized payloads before any
        # middleware or handler runs.
        self.app.add_middleware(_BodySizeLimitMiddleware)
        # Outermost: refuse DNS-rebound requests before anything else runs.
        self.app.add_middleware(_HostCheckMiddleware)

        # Mount static files. StaticFiles adds ETag/Last-Modified headers so
        # unchanged assets (vendored libs, textures, our own JS) are served
        # from cache; the Cache-Control subclass additionally marks vendored
        # libs as immutable and everything else short-lived (max-age=60), so
        # index.html's fixed ./static/... paths never need a cache-busting
        # query param.
        # Gzipped on the fly (three.js alone is ~1.1 MB raw, ~230 KB gzipped);
        # applied to /static only -- /blob is float data that barely
        # compresses and is served with Range support.
        self.app.mount(
            "/static",
            GZipMiddleware(
                CacheControlStaticFiles(directory=STATIC),
                minimum_size=1024,
                compresslevel=6,
            ),
            name="static",
        )

        # Pre-serialized, gzipped payloads for HTTP serving. The parsed dicts are
        # discarded after compression to avoid holding the simulation twice in memory.
        self.model_bytes = None
        self.states_bytes = None
        self._load_data()

        self.setup_routes()

    def _register_blob(self, raw: bytes) -> str:
        # Identical blobs (e.g. one point cloud's embedding repeated per
        # batch) are stored and served once; each reference is still fetched
        # into its own array by the client, so sharing a URL is safe.
        blob_id = self._blob_ids.setdefault(raw, len(self.blobs))
        if blob_id == len(self.blobs):
            self.blobs.append(raw)
        return f"/blob/{self._blob_token}/{blob_id}"

    def _rewrite_model_blobs(self, model_data: dict) -> None:
        # Free-form strings (metadata, names) are never blobs: a user
        # string that happens to start with __b64__ must survive as-is.
        keep = {
            k: model_data.pop(k) for k in ("metadata", "batchNames") if k in model_data
        }
        rewrite_blobs(model_data, self._register_blob)
        model_data.update(keep)

    def set_model(self, model: dict) -> None:
        """Replace the served model (live mode), e.g. after a body or state
        attribute appeared mid-run. Keeps batch names renamed via
        /batch-names. Already-open viewers only see it after a reload."""
        # rewrite_blobs mutates, and the scene shares structure with `model`.
        model = copy.deepcopy(model)
        self._rewrite_model_blobs(model)
        with self._model_lock:
            if self.model_data and "batchNames" in self.model_data:
                model["batchNames"] = self.model_data["batchNames"]
            self.model_data = model
            self._pack_model()

    def _pack_model(self) -> None:
        self.model_bytes = gzip.compress(orjson.dumps(self.model_data), compresslevel=1)

    def _names_sidecar_path(self) -> Path | None:
        """Where custom batch names get persisted, so they survive a server restart.

        Keyed by a hash of all input paths (not just the first) and their batch
        selections, so that merging the same file with different partners or
        different `#` subsets doesn't collide on one sidecar."""
        if not self.sim_paths:
            return None
        parts = [str(p.resolve()) for p in self.sim_paths]
        if self._batch_selections:
            parts.append("#".join(self._batch_selections))
        key = hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]
        return (
            self.sim_paths[0].parent
            / f".{self.sim_paths[0].stem}.{key}.batchnames.json"
        )

    def _source_fingerprint(self) -> dict[str, float] | None:
        """mtime of every source file, keyed by resolved path.

        Saved alongside custom batch names so a later load can tell whether the
        source file(s) were regenerated since the names were saved - if so, the
        names no longer necessarily describe the current batches and must not be
        applied."""
        if not self.sim_paths:
            return None
        return {str(p.resolve()): p.stat().st_mtime for p in self.sim_paths}

    def _load_data(self):
        data = self._preloaded_data
        preloaded = data is not None
        if preloaded:
            self._preloaded_data = None  # allow it to be garbage-collected
        else:
            # __init__ requires sim_path and/or data, and data is None here.
            assert self.sim_path is not None
            logger.info("Loading simulation data from %s...", self.sim_path)
            raw = read_maybe_gzipped_bytes(self.sim_path)
            data = loads_json(raw)

        model_data = data.get("model")
        states_data = data.get("states")

        # In-memory callers (SimulationScene.show, LiveViewer, SimViewLauncher)
        # hand over dicts that still share structure with the live scene --
        # SimViewBody.to_json() returns `shape` by reference, for example.
        # rewrite_blobs below rewrites `__b64__` strings in place, which would
        # otherwise corrupt the caller's scene (a later scene.save() would
        # write dead "/blob/..." URLs, and a second show() would serve stale
        # blob references). Deep-copying just the model is cheap: the big
        # payloads are immutable blob strings, which deepcopy shares rather
        # than duplicating. A columnar `states` doc gets the same treatment
        # below (rewrite_blobs rewrites its inline blobs in place too); the
        # legacy per-frame list is only ever read.
        if preloaded and model_data is not None:
            model_data = copy.deepcopy(model_data)
        if preloaded and is_columnar(states_data):
            states_data = copy.deepcopy(states_data)

        # Taken once, at load: the sidecar must describe the batches that were
        # actually loaded, not whatever the file is by the time of a rename.
        self._fingerprint = self._source_fingerprint()
        names_path = self._names_sidecar_path()
        if model_data is not None and names_path and names_path.is_file():
            try:
                payload = json.loads(names_path.read_text())
                # Sidecars wrap the names with the mtimes of the source file(s)
                # at save time, so a stale sidecar left over from a
                # since-regenerated file can be detected and ignored.
                saved_names = payload.get("names")
                saved_fingerprint = payload.get("source_mtime")

                sim_batches = int(model_data.get("simBatches", 1))
                stale = (
                    saved_fingerprint is not None
                    and saved_fingerprint != self._fingerprint
                )
                if stale:
                    logger.info(
                        "Ignoring batch names in %s: source file(s) changed since "
                        "they were saved.",
                        names_path,
                    )
                elif isinstance(saved_names, list) and len(saved_names) == sim_batches:
                    model_data["batchNames"] = saved_names
            except (OSError, ValueError, json.JSONDecodeError) as e:
                logger.warning("Failed to load batch names from %s: %s", names_path, e)

        self.blobs = []
        # Random per-load token folded into every blob URL so it's safe to cache
        # them forever: a later server restart serving a different scene on the
        # same port gets a different token, so it can never collide with a
        # stale cached response for blob id N from a previous load. It doubles
        # as the only thing gating /blob responses (the /model payload that
        # lists the URLs is CORS-restricted), so it is 128-bit rather than the
        # few bits a pure cache-buster would need.
        self._blob_token = secrets.token_hex(16)
        self._blob_ids: dict[bytes, int] = {}
        register_blob = self._register_blob

        self.model_data = model_data

        if model_data is not None:
            self._rewrite_model_blobs(model_data)

        if is_columnar(states_data):
            # The file is already columnar (SimulationScene.save's default) --
            # no repack at all, just rewrite its inline __b64__ blobs into
            # /blob/ URLs, which is exactly what rewrite_blobs does. This is
            # the cheap path the on-disk format exists for.
            rewrite_blobs(states_data, register_blob)
        elif isinstance(states_data, list) and states_data:
            # Legacy per-frame file: repack into whole-trajectory columnar
            # blobs so the viewer parses one lightweight JSON index plus raw
            # binary instead of thousands of tiny per-frame objects/base64
            # strings. Falls back to serving `states_data` unchanged if it
            # isn't strictly consistent across frames (see columnar.py).
            columnar = columnarize_states(states_data, model_data, register_blob)
            if columnar is not None:
                states_data = columnar
        # Discard the raw per-frame states list now that everything needed
        # from it (columnar or not) has been extracted -- it can be large
        # (the dominant memory user for a long simulation).
        del data

        # Pre-serialize and pre-compress once so HTTP endpoints never do work per request.
        # compresslevel=1 is fastest (still typically 5-10x smaller for JSON). model_data
        # itself is kept around (it's small, unlike states_data) so /batch-names can
        # patch and re-serialize it without re-reading the source file.
        if model_data is not None:
            self._pack_model()
        if self.live:
            # Live mode: frames arrive over /ws/states instead, so /states just
            # tells the client to open the socket (see loadData in SimView.js).
            self.states_bytes = gzip.compress(
                orjson.dumps({"live": True}), compresslevel=1
            )
        elif states_data is not None:
            self.states_bytes = gzip.compress(
                orjson.dumps(states_data), compresslevel=1
            )

        logger.info("Simulation data loaded successfully.")

    def setup_routes(self):
        @self.app.get("/")
        async def index():
            return HTMLResponse(render_index(INDEX_HTML, str(Path(STATIC).parent)))

        def gzipped_json(payload: bytes, request: Request) -> Response:
            # Stored gzipped; inflated only for the rare client (curl without
            # --compressed, scripts) that doesn't accept gzip.
            if "gzip" in request.headers.get("accept-encoding", ""):
                return Response(
                    content=payload,
                    media_type="application/json",
                    headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"},
                )
            return Response(
                content=gzip.decompress(payload),
                media_type="application/json",
                headers={"Vary": "Accept-Encoding"},
            )

        @self.app.get("/model")
        async def get_model(request: Request):
            logger.debug("HTTP: Client requested /model")
            if self.model_bytes is not None:
                return gzipped_json(self.model_bytes, request)
            return _not_found("Model")

        @self.app.get("/states")
        async def get_states(request: Request):
            logger.debug("HTTP: Client requested /states")
            if self.states_bytes is not None:
                return gzipped_json(self.states_bytes, request)
            return _not_found("States")

        @self.app.get("/blob/{token}/{blob_id}")
        async def get_blob(token: str, blob_id: int, request: Request):
            if token != self._blob_token or not (0 <= blob_id < len(self.blobs)):
                return Response(status_code=404)
            blob = self.blobs[blob_id]
            headers = {
                "Cache-Control": "public, max-age=31536000, immutable",
                # Advertised so the viewer knows it can window a long
                # trajectory's blobs instead of pulling whole (T, B, k) runs
                # into memory -- see static/js/utils/blobWindow.js.
                "Accept-Ranges": "bytes",
            }

            try:
                byte_range = _parse_byte_range(request.headers.get("range"), len(blob))
            except _RangeNotSatisfiable:
                return Response(
                    status_code=416,
                    headers={**headers, "Content-Range": f"bytes */{len(blob)}"},
                )
            if byte_range is not None:
                start, end = byte_range  # inclusive end, per RFC 9110
                return Response(
                    content=blob[start : end + 1],
                    status_code=206,
                    media_type="application/octet-stream",
                    headers={
                        **headers,
                        "Content-Range": f"bytes {start}-{end}/{len(blob)}",
                    },
                )
            return Response(
                content=blob,
                media_type="application/octet-stream",
                headers=headers,
            )

        # Plain `def`: FastAPI runs it in its threadpool, so the model repack
        # (orjson + gzip) and the sidecar write don't stall the event loop.
        @self.app.post("/batch-names")
        def set_batch_names(body: BatchNamesRequest):
            if self.model_data is None:
                return _not_found("Model")
            names = body.names
            sim_batches = int(self.model_data.get("simBatches", 1))
            if len(names) != sim_batches:
                return Response(
                    content=b'{"message":"Expected {\\"names\\": [str, ...]} matching simBatches"}',
                    media_type="application/json",
                    status_code=400,
                )
            if any(len(name) > _MAX_BATCH_NAME_CHARS for name in names):
                return Response(
                    content=json.dumps(
                        {
                            "message": (
                                "Batch names must each be at most "
                                f"{_MAX_BATCH_NAME_CHARS} characters"
                            )
                        }
                    ),
                    media_type="application/json",
                    status_code=400,
                )

            names_path = self._names_sidecar_path()
            persisted = False
            # One lock for memory and sidecar: this runs in a threadpool, so
            # two renames could otherwise land on disk in the other order.
            with self._model_lock:
                self.model_data["batchNames"] = names
                self._pack_model()
                if names_path:
                    try:
                        payload = {"names": names, "source_mtime": self._fingerprint}
                        names_path.write_text(json.dumps(payload))
                        persisted = True
                    except OSError as e:
                        logger.warning(
                            "Failed to persist batch names to %s: %s", names_path, e
                        )

            # persisted=False: in-memory scenes (show()/LiveViewer/SimViewLauncher)
            # have no file to key a sidecar on, so the rename lasts this server
            # only.
            return {"ok": True, "persisted": persisted}

        if self.live:
            # Only registered in live mode: LiveViewer's sender thread
            # broadcasts each pushed frame to every connected socket (see
            # broadcast_frame).
            # Frames buffered before this client connected are replayed first,
            # so a viewer opened mid-run still sees the recent timeline.
            @self.app.websocket("/ws/states")
            async def ws_states(websocket: WebSocket):
                if not _ws_origin_allowed(websocket):
                    # CORS doesn't apply to WebSockets, so the endpoint checks
                    # the browser's Origin itself (see _ws_origin_allowed).
                    # Rejected during the handshake, before any frame is sent.
                    # A warning, not info: the hostname case is a formerly
                    # working setup now refused, and this line is the only
                    # server-side clue.
                    logger.warning(
                        "Rejected /ws/states connection with Origin %r: only "
                        "localhost and same-origin pages may connect to the "
                        "live stream. A viewer opened by hostname must be "
                        "opened by its address instead (e.g. "
                        "http://10.0.0.5:5420).",
                        websocket.headers.get("origin"),
                    )
                    await websocket.close(code=1008)
                    return
                await websocket.accept()
                try:
                    await self._send_catchup(websocket)
                    while True:
                        # This endpoint is push-only; block here until the
                        # client disconnects (or the connection otherwise dies)
                        # so the `finally` below can discard it.
                        await websocket.receive_text()
                except WebSocketDisconnect:
                    pass
                finally:
                    self.ws_clients.discard(websocket)

    async def _send_catchup(self, websocket: WebSocket) -> None:
        """Replay the buffered history to a just-connected client, in slices.

        Registers the socket for live broadcasts only once the replay has
        caught up, so a frame pushed mid-replay can't overtake the history it
        belongs after. Because this runs on the server's event loop -- the same
        loop broadcast_frame runs on -- no frame can be appended between the
        final "nothing left to replay" check and the registration below.

        Frames pushed during the replay are picked up by the outer loop, by
        absolute frame index -- not by position, which a full (rotating)
        buffer shifts on every push. Episode boundaries are replayed the same
        way: `broadcast_episodes` only reaches registered clients, so any
        change since this client fetched /model is sent before registering.
        """
        next_index = 0
        sent_episodes = None
        while True:
            # list() copies the deque atomically; push_frame appends from the
            # producer thread.
            pending = [e for e in list(self.frame_buffer) if e[0] >= next_index]
            episodes = (self.model_data or {}).get("episodes")
            if not pending:
                if episodes is not None and episodes != sent_episodes:
                    sent_episodes = episodes
                    await websocket.send_text(dumps_json({"episodes": episodes}))
                    continue  # the send yielded; frames may have arrived
                self.ws_clients.add(websocket)
                return
            for start in range(0, len(pending), _CATCHUP_CHUNK_SIZE):
                chunk = pending[start : start + _CATCHUP_CHUNK_SIZE]
                await websocket.send_text(
                    dumps_json(
                        {
                            "states": [frame for _, frame in chunk],
                            "frameOffset": pending[start][0],
                        }
                    )
                )
            next_index = pending[-1][0] + 1

    def push_frame(self, frame: dict) -> None:
        """Record one new frame for catch-up (live mode). The caller
        broadcasts it separately via `broadcast_frame`."""
        self.frame_buffer.append((self.frames_pushed, frame))
        self.frames_pushed += 1

    def set_episodes(self, episodes: list[dict]) -> None:
        """Replace the served model's episode boundaries (live mode).

        Re-serializes `/model` so a viewer connecting later sees them; already
        connected viewers are told separately via `broadcast_episodes`.
        """
        if self.model_data is None:
            return
        with self._model_lock:
            self.model_data["episodes"] = episodes
            self._pack_model()

    async def broadcast_episodes(self, episodes: list[dict]) -> None:
        """Push updated episode boundaries to every connected /ws/states client.

        A separate message kind from the frame broadcasts -- episodes describe
        the model, not a frame, and arrive far more rarely. See the onmessage
        handler in SimView.js.
        """
        await self._broadcast_text(dumps_json({"episodes": episodes}))

    async def _broadcast_text(self, message: str) -> None:
        """Send one already-serialized message to every connected client.

        Clients are sent to concurrently, each with its own timeout, so one
        slow tab can't hold up the others. A client whose send fails or stalls
        is dropped and closed (a reload catches it up again from the buffer).
        """
        # Snapshot: a client connecting/disconnecting mid-broadcast mutates the set.
        await asyncio.gather(
            *(self._send_or_drop(client, message) for client in list(self.ws_clients))
        )

    async def _send_or_drop(self, client: WebSocket, message: str) -> None:
        try:
            await asyncio.wait_for(client.send_text(message), _CLIENT_SEND_TIMEOUT)
            return
        except TimeoutError:
            reason = f"stalled for over {_CLIENT_SEND_TIMEOUT:g}s"
        except Exception as e:
            reason = repr(e)
        self.ws_clients.discard(client)
        logger.warning(
            "Dropped live viewer %s (%s); reloading the tab resumes the stream.",
            client.client,
            reason,
        )
        try:
            # 1013 "try again later". Bounded: a stalled peer may never drain.
            await asyncio.wait_for(client.close(code=1013), _CLIENT_SEND_TIMEOUT)
        except Exception:
            pass  # already gone

    async def broadcast_frame(self, frame: dict, frame_index: int) -> None:
        """Send one newly-pushed frame to every connected /ws/states client.

        `frame_index` is the frame's absolute index (see `frames_pushed`).
        Must run on self.loop (the server thread's event loop) -- LiveViewer
        schedules this via asyncio.run_coroutine_threadsafe from its sender
        thread rather than calling it directly.
        """
        await self._broadcast_text(
            dumps_json({"states": [frame], "frameOffset": frame_index})
        )

    def run(
        self,
        host: str = "127.0.0.1",
        port: int = 5420,
        open_browser: bool = False,
    ):
        """Serve on `host:port`, blocking until the server stops."""
        _warn_public_bind(host)
        logger.info("SimView server running on http://%s:%s", host, port)
        if open_browser:
            import webbrowser

            # uvicorn.run() below blocks until the server stops, so the browser is
            # opened from a background timer instead of a startup hook (FastAPI's
            # on_event/lifespan hooks are more ceremony than this one-shot needs).
            # The short delay gives uvicorn a head start on binding the socket.
            threading.Timer(
                0.5, webbrowser.open, args=(f"http://{dialable_host(host)}:{port}",)
            ).start()

        # uvicorn's "auto" loop/http already prefer uvloop/httptools when present.
        uvicorn.run(self.app, host=host, port=port, log_level="info", access_log=False)

    @staticmethod
    def start(
        sim_path: str | Path | Sequence[str | Path],
        host: str = "127.0.0.1",
        preferred_port: int = 5420,
        open_browser: bool = False,
        batch_selections: Sequence[str | Sequence[int] | None] | None = None,
    ):
        """Load `sim_path` (one file or several to merge) and serve it, blocking.

        Several files, or any batch selection, are merged first via
        `simview.merge.merge_simulation_files`. Serves on `preferred_port`, or
        the next free port if that one is taken.
        """
        paths = (
            [Path(sim_path)]
            if isinstance(sim_path, (str, Path))
            else [Path(p) for p in sim_path]
        )
        for p in paths:
            if not p.is_file():
                raise FileNotFoundError(f"Simulation file '{p}' does not exist.")

        # A batch selection routes even a single file through the merge path:
        # subsetting a file's batches is the same operation as merging, minus
        # the concatenation (see merge_simulation_files).
        selected = batch_selections is not None and any(
            s is not None for s in batch_selections
        )
        if len(paths) > 1 or selected:
            from simview.merge import merge_simulation_files

            server = SimViewServer(
                data=merge_simulation_files(
                    paths, batch_selections, columnar_output=True
                ),
                sim_path=paths,
                batch_selections=batch_selections,
            )
        else:
            server = SimViewServer(sim_path=paths[0])
        server.run(
            host=host,
            port=find_free_port(host, preferred_port),
            open_browser=open_browser,
        )


# How long to poll uvicorn's Server.started flag for before giving up --
# binding a localhost socket and completing FastAPI startup is normally well
# under this, so a timeout almost always means something is wrong (bad host,
# port stolen after find_free_port checked it, ...).
_START_TIMEOUT = 10.0
_START_POLL_INTERVAL = 0.02


class ViewerHandle:
    """A SimViewServer's uvicorn app running on a background daemon thread.

    Returned by `SimulationScene.show`, and the shared non-blocking plumbing
    behind `LiveViewer` and `simview render`. `__init__` blocks until the
    socket is actually bound (or raises if startup fails/times out);
    `stop()` (also called on context-manager exit) shuts it down.
    `_repr_html_` lets Jupyter render the viewer inline in an iframe just by
    evaluating the handle in a cell.
    """

    def __init__(
        self,
        app,
        host: str = "127.0.0.1",
        preferred_port: int = 5420,
        thread_name: str = "simview-server",
        log_level: str = "info",
        view: str | None = None,
        iframe_height: int = 600,
    ) -> None:
        self.host = host
        self.port = find_free_port(host, preferred_port)
        self.view = view
        self.iframe_height = iframe_height
        _warn_public_bind(host)

        # uvicorn's modern sansio implementation (`websockets` is a required
        # dependency) -- "auto" still selects the legacy one, which emits
        # DeprecationWarnings.
        config = uvicorn.Config(
            app, host=host, port=self.port, log_level=log_level, ws="websockets-sansio"
        )
        self._uvicorn_server = uvicorn.Server(config)

        self._thread = threading.Thread(
            target=self._uvicorn_server.run, name=thread_name, daemon=True
        )
        self._thread.start()

        # Block until the socket is actually bound, so a caller's very first
        # action (push_state, an HTTP request, a browser opened right after
        # construction, ...) never races server startup.
        deadline = time.monotonic() + _START_TIMEOUT
        while not self._uvicorn_server.started:
            if not self._thread.is_alive():
                raise RuntimeError("SimView server thread died during startup.")
            if time.monotonic() > deadline:
                # Don't leave a server that may bind a moment later squatting
                # on the port for the rest of the process.
                self._uvicorn_server.should_exit = True
                raise TimeoutError(
                    f"SimView server did not start within {_START_TIMEOUT}s."
                )
            time.sleep(_START_POLL_INTERVAL)

    @property
    def url(self) -> str:
        """Base URL of the running viewer."""
        return f"http://{dialable_host(self.host)}:{self.port}"

    def url_for(self, view: str) -> str:
        """`url` with a view-link fragment (see `simview.view_hash`) appended."""
        return f"{self.url}/#{view.lstrip('#')}"

    def stop(self) -> None:
        """Signal the server to exit and wait for its thread to finish.

        Idempotent -- safe to call multiple times.
        """
        if not self._thread.is_alive():
            return
        self._uvicorn_server.should_exit = True
        self._thread.join(timeout=5.0)

    def _repr_html_(self) -> str:
        """Jupyter calls this automatically when the handle is the result of
        a cell, embedding the viewer inline without the user having to open a
        separate browser tab."""
        src = html.escape(self.url_for(self.view) if self.view else self.url)
        height = html.escape(str(self.iframe_height))
        return (
            f'<iframe src="{src}" width="100%" height="{height}" '
            f'style="border:none;" allow="fullscreen"></iframe>'
        )

    def __enter__(self) -> "ViewerHandle":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()
