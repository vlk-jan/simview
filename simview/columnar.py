"""The columnar ("v4") states layout: one binary blob per body per field
covering a whole trajectory, instead of thousands of small per-frame objects.

This is both a **wire** format (served by `simview/server.py`, consumed by
`static/js/components/StateStore.js`) and an
**on-disk** format (`SimulationScene.save(columnar=True)`). The two are the
same document; only how a blob is referenced differs:

- on disk, a blob is an inline ``__b64__``-prefixed base64 string, exactly
  like the per-frame binary fields the legacy layout already used;
- over HTTP, the server rewrites each of those into a ``/blob/{token}/{id}``
  URL the browser fetches in parallel as a `Float32Array`.

That symmetry is the whole point: a columnar file needs no repacking at all
to be served, and `columnar.rewrite_blobs` (shared by `server.py`) does the
rewriting for free.

Shape (see docs/dev/json-format.md for the authoritative spec)::

    {"version": 4,
     "times": [t0, t1, ...],                              # length T
     "bodies": [{"name": str | [str, ...],
                 "fields": {"bodyTransform": <blob>, ...},  # each (T, B, k) float32
                 "contacts": [...]}],                      # optional, length T
     "scalars": {"energy": <blob>, ...}}                   # each (T, B) float32

`columnarize_states` (numpy, writer side) and `expand_columnar_states`
(stdlib only, reader side) are inverses. Expansion is deliberately
dependency-free so the base install -- and the stdlib-only CLI tools
(`info.py`/`diff.py`/`terrain.py`) and `merge.py` -- can read columnar files
without numpy.
"""

import base64
import logging
import os
import struct
import sys
from array import array
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None

logger = logging.getLogger("simview.columnar")

COLUMNAR_VERSION = 4
BLOB_PREFIX = "__b64__"

# Per-body numeric state fields eligible for columnar (whole-trajectory)
# packing, with their trailing per-batch-row width. Same fields/widths
# SimViewBodyState/add_trajectory may binary-encode per frame (state.py,
# blobCodec.js); the columnar layout just packs a whole (T, B, k) run instead
# of one (B, k) blob per frame.
STATE_FIELD_WIDTHS = {
    "bodyTransform": 7,
    "velocity": 3,
    "angularVelocity": 3,
    "force": 3,
    "torque": 3,
}


class StatesShapeMismatch(Exception):
    """Raised internally by `columnarize_states` to bail out to the legacy
    per-frame layout -- caught in one place rather than threading a bunch of
    `if inconsistent: return None` checks through the nested loops below."""


def is_columnar(states_data: Any) -> bool:
    """True if `states_data` is a columnar states document rather than the
    legacy per-frame array."""
    return (
        isinstance(states_data, dict) and states_data.get("version") == COLUMNAR_VERSION
    )


def inline_blob(raw: bytes) -> str:
    """`register_blob` implementation for on-disk output: keep the bytes in the
    document itself as a ``__b64__`` string (what the server instead rewrites
    into a URL)."""
    return BLOB_PREFIX + base64.b64encode(raw).decode()


def blob_bytes(value: str) -> bytes:
    """Raw bytes of one inline ``__b64__`` blob string."""
    return base64.b64decode(value[len(BLOB_PREFIX) :])


def blob_floats(value: Any) -> list[float]:
    """Decode one ``__b64__`` blob (or pass through an already-plain nested
    list, flattened) into a flat list of floats, without numpy."""
    if isinstance(value, str):
        if not value.startswith(BLOB_PREFIX):
            raise ValueError(f"expected a {BLOB_PREFIX} blob, got {value[:32]!r}")
        raw = blob_bytes(value)
        if len(raw) % 4:
            raise ValueError(
                f"blob has {len(raw)} bytes, not a multiple of 4 (float32)"
            )
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))

    flat: list[float] = []

    def _flatten(x: Any) -> None:
        if isinstance(x, list):
            for item in x:
                _flatten(item)
        else:
            flat.append(float(x))

    _flatten(value)
    return flat


def is_blob(value: Any) -> bool:
    """True if `value` is an inline ``__b64__`` blob string."""
    return isinstance(value, str) and value.startswith(BLOB_PREFIX)


def encode_floats(flat) -> str:
    """Pack a flat float sequence as an inline little-endian float32 blob."""
    # array() packs in C; struct.pack(*flat) would first build a len(flat)
    # argument tuple (10x the memory, 100x slower on long trajectories).
    packed = array("f", flat)
    if sys.byteorder == "big":
        packed.byteswap()
    return inline_blob(packed.tobytes())


# A plain-JSON (float64) value whose float32 round trip moves it by more than
# this is warned about: e.g. UTM coordinates (~0.5 m steps near 5e6) or
# wall-clock scalars. Typical values (0.1, integers below 2**24) stay silent.
_FLOAT32_WARN_ABS_ERROR = 1e-3


def _to_float32(wide, what: str):
    """A whole stacked field as contiguous float32, warning when that loses
    more than _FLOAT32_WARN_ABS_ERROR -- the columnar layout is float32-only.
    Called once per field (not per frame: that tripled the repack time)."""
    assert np is not None
    narrow = np.ascontiguousarray(wide, dtype="<f4")
    if wide.dtype != narrow.dtype:  # float32 blob input can't lose anything
        finite = np.isfinite(wide)
        if finite.any():
            err = float(np.abs(narrow[finite] - wide[finite]).max())
            if err > _FLOAT32_WARN_ABS_ERROR:
                logger.warning(
                    "%s loses up to %.3g to float32 precision in the columnar "
                    "layout (max |value| %.6g); subtract an offset (e.g. a local "
                    "origin or start time) before saving to keep it.",
                    what,
                    err,
                    float(np.abs(wide[finite]).max()),
                )
    return narrow


def batch_rows(flat: list[float], per_row: int, batch_size: int) -> list | None:
    """Split a decoded blob into `batch_size` rows of `per_row` floats: either
    one row shared by every batch (replicated) or one row per batch. None if
    `flat` is neither length -- callers raise their own error."""
    if len(flat) == per_row:
        return [flat] * batch_size
    if len(flat) == batch_size * per_row:
        return [flat[i : i + per_row] for i in range(0, len(flat), per_row)]
    return None


def rewrite_blobs(obj: Any, register_blob) -> None:
    """Replace, in place, every inline ``__b64__`` blob string nested anywhere
    in `obj` with `register_blob(raw_bytes)`."""
    if not isinstance(obj, (dict, list)):
        return
    for k, v in obj.items() if isinstance(obj, dict) else enumerate(obj):
        if is_blob(v):
            obj[k] = register_blob(blob_bytes(v))
        else:
            rewrite_blobs(v, register_blob)


def decode_transform_row(value: Any, batch_size: int, batch_idx: int) -> list[float]:
    """Decode one state's `bodyTransform` field value for a single batch into
    a flat 7-element `[x, y, z, w, qx, qy, qz]` row, without numpy.

    Mirrors the shapes `_decode_state_field_rows` handles (blob = always
    batch_size rows; plain list = nested one-row-per-batch, or flat 7 floats
    when batch_size == 1)."""
    width = STATE_FIELD_WIDTHS["bodyTransform"]
    flat = blob_floats(value)
    if len(flat) == batch_size * width:
        start = batch_idx * width
        return flat[start : start + width]
    raise ValueError(
        f"bodyTransform has {len(flat)} floats; expected {width} "
        f"(batch_size=1, flat) or {batch_size * width} "
        f"({batch_size} batches x {width})"
    )


def _decode_state_field_rows(value, width: int, batch_size: int):
    """Decode one state's per-body field value (either a ``__b64__`` blob or a
    plain nested/flat JSON list) into a (batch_size, width) float32 array.

    Mirrors the shapes SimViewBodyState.to_json()/add_trajectory produce: a
    ``__b64__`` blob is always batch_size rows of `width` floats; a plain list
    is either already nested (one row per batch) or, for a single-batch scene,
    a flat list of `width` floats (see docs/dev/json-format.md "Authoring whole
    trajectories").
    """
    assert np is not None
    if isinstance(value, str):
        if not value.startswith(BLOB_PREFIX):
            raise StatesShapeMismatch(f"unexpected string value for field: {value!r}")
        flat = np.frombuffer(blob_bytes(value), dtype="<f4")
    else:
        try:
            # float64 for now: _to_float32 narrows the stacked field once.
            arr = np.asarray(value, dtype=np.float64)
        except (ValueError, TypeError) as e:
            # Ragged / non-numeric rows: not repackable, keep the legacy layout
            # (as documented) rather than crash the server at load.
            raise StatesShapeMismatch(f"field value is not a numeric array: {e}")
        if arr.ndim == 1:
            if batch_size != 1:
                raise StatesShapeMismatch(
                    "flat (non-nested) field value with batch size != 1"
                )
            arr = arr[None, :]
        flat = arr.reshape(-1)
    if flat.size != batch_size * width:
        raise StatesShapeMismatch(
            f"field has {flat.size} floats; expected {batch_size * width} "
            f"({batch_size} batches x {width})"
        )
    return flat.reshape(batch_size, width)


def body_key(name):
    """Hashable key for a body's `name` (a string, or a list of grouped names
    for bodies moving rigidly together -- see BodyTrajectory/SimViewBodyState).
    The original `name` value (str or list) is what actually gets emitted in
    the columnar payload; this is only used to identify "the same body slot"
    across frames."""
    return tuple(name) if isinstance(name, list) else name


def columnarize_states(states_data: list, model_data: dict | None, register_blob):
    """Repack a legacy per-frame `states` array into the columnar document, or
    return None if `states_data` doesn't meet the strict consistency
    requirements (in which case the caller keeps the legacy layout).

    `register_blob(bytes) -> str` decides how a whole-trajectory float32 blob
    is referenced: `inline_blob` for on-disk output, or the server's
    `/blob/{token}/{id}` registrar when serving over HTTP.

    Strict by design: this trades a bit of coverage (an inconsistent scene just
    doesn't get the win) for never risking a subtly wrong repack. The one
    deliberate exception is `contacts`, which may legitimately come and go per
    frame (see docs/dev/json-format.md) without disqualifying the rest of the scene.
    """
    if np is None or not states_data:
        return None
    if model_data is None:
        return None

    batch_size = int(model_data.get("simBatches", 1))

    try:
        times = []
        # Per body: ordered list of field names (first frame's order/set is
        # the contract every other frame must match), plus the accumulated
        # (T, B, k) rows for each field, and the original name value to emit.
        body_order: list = []
        body_fields: dict[object, list[str]] = {}
        body_name_value: dict[object, object] = {}
        body_rows: dict[object, dict[str, list]] = {}
        body_contacts: dict[object, list] = {}
        any_contacts: set = set()

        for state_idx, state in enumerate(states_data):
            if "time" not in state:
                raise StatesShapeMismatch(f"state {state_idx} is missing 'time'")
            times.append(state["time"])

            bodies = state.get("bodies") or []
            seen_keys = set()
            for body in bodies:
                if not isinstance(body, dict) or "name" not in body:
                    raise StatesShapeMismatch(
                        f"state {state_idx} has a body entry missing 'name'"
                    )
                name = body["name"]
                if not isinstance(name, (str, list)):
                    raise StatesShapeMismatch(
                        f"state {state_idx} has a non-string/list body name"
                    )
                key = body_key(name)
                if key in seen_keys:
                    raise StatesShapeMismatch(
                        f"state {state_idx} lists body '{name}' more than once"
                    )
                seen_keys.add(key)

                fields = sorted(k for k in body if k in STATE_FIELD_WIDTHS)
                if key not in body_fields:
                    if state_idx != 0:
                        # A body appearing for the first time after frame 0
                        # would leave earlier frames' rows undefined -- bail
                        # rather than guess a fill value.
                        raise StatesShapeMismatch(
                            f"body '{name}' first appears at state {state_idx}, "
                            "not state 0"
                        )
                    body_order.append(key)
                    body_fields[key] = fields
                    body_name_value[key] = name
                    body_rows[key] = {f: [] for f in fields}
                elif body_fields[key] != fields:
                    raise StatesShapeMismatch(
                        f"body '{name}' has inconsistent field set across frames"
                    )

                for field in fields:
                    width = STATE_FIELD_WIDTHS[field]
                    rows = _decode_state_field_rows(body[field], width, batch_size)
                    body_rows[key][field].append(rows)

                if "contacts" in body:
                    any_contacts.add(key)
                    body_contacts.setdefault(key, [None] * state_idx).append(
                        body["contacts"]
                    )
                elif key in any_contacts:
                    body_contacts[key].append(None)

            missing = set(body_order) - seen_keys
            if missing:
                raise StatesShapeMismatch(
                    f"state {state_idx} is missing bodies present in earlier "
                    f"frames: {sorted(str(m) for m in missing)}"
                )
            # A body with contacts not yet seen this frame (declared later than
            # its own first appearance) still needs a None placeholder so its
            # contacts list stays length == number of frames seen so far.
            for key in any_contacts:
                lst = body_contacts[key]
                if len(lst) < state_idx + 1:
                    lst.append(None)

            scalar_names = model_data.get("scalarNames") or []
            for name in scalar_names:
                if name not in state:
                    raise StatesShapeMismatch(
                        f"state {state_idx} is missing scalar '{name}'"
                    )

        T = len(states_data)

        # Stack everything first; register_blob only once nothing can still
        # bail out, so a late mismatch doesn't leave orphaned blobs behind in
        # the server (they're never referenced, never freed).
        body_blobs: list[tuple[object, dict[str, bytes]]] = []
        for key in body_order:
            raw_fields = {}
            for field, per_frame_rows in body_rows[key].items():
                if len(per_frame_rows) != T:
                    raise StatesShapeMismatch(
                        f"body '{body_name_value[key]}' field '{field}' is "
                        "missing from some frames"
                    )
                stacked = _to_float32(  # (T, B, k)
                    np.stack(per_frame_rows, axis=0),
                    f"'{body_name_value[key]}' {field}",
                )
                raw_fields[field] = stacked.tobytes()
            body_blobs.append((key, raw_fields))

        scalar_blobs: dict[str, bytes] = {}
        for name in model_data.get("scalarNames") or []:
            per_frame = []
            for state in states_data:
                try:
                    row = np.asarray(state[name], dtype=np.float64)
                except (ValueError, TypeError) as e:
                    raise StatesShapeMismatch(f"scalar '{name}' is not numeric: {e}")
                if row.ndim == 0:
                    row = row.reshape(1)
                if row.shape != (batch_size,):
                    raise StatesShapeMismatch(
                        f"scalar '{name}' has shape {row.shape}; expected "
                        f"({batch_size},)"
                    )
                per_frame.append(row)
            stacked = _to_float32(np.stack(per_frame, axis=0), f"scalar '{name}'")
            scalar_blobs[name] = stacked.tobytes()
    except StatesShapeMismatch as e:
        logger.warning(
            "States data is not columnar-repackable, keeping the legacy "
            "per-frame layout: %s",
            e,
        )
        return None

    bodies_payload = []
    for key, raw_fields in body_blobs:
        entry = {
            "name": body_name_value[key],
            "fields": {f: register_blob(raw) for f, raw in raw_fields.items()},
        }
        if key in any_contacts:
            entry["contacts"] = body_contacts[key]
        bodies_payload.append(entry)

    return {
        "version": COLUMNAR_VERSION,
        "times": times,
        "bodies": bodies_payload,
        "scalars": {n: register_blob(raw) for n, raw in scalar_blobs.items()},
    }


def expand_columnar_states(states_doc: Any, batch_size: int) -> list[dict]:
    """Inverse of `columnarize_states`: rebuild the legacy per-frame array.

    Stdlib only (no numpy), so every reader -- `SimulationScene.load`,
    `merge`, and the stdlib-only CLI tools -- can consume a columnar file.
    Per-body numeric fields come back out as per-frame ``__b64__`` blobs
    (byte-identical floats to what went in), so re-columnarizing a loaded
    scene reproduces the same blobs.

    Raises ValueError on a malformed/truncated document rather than emitting
    silently wrong frames.
    """
    if not is_columnar(states_doc):
        raise ValueError("not a columnar states document")

    times = states_doc.get("times")
    if not isinstance(times, list):
        raise ValueError("columnar states document has no 'times' list")
    T = len(times)
    B = max(1, int(batch_size))

    # Decode each blob once, then slice per frame.
    bodies_in = states_doc.get("bodies") or []
    decoded_bodies = []
    for body in bodies_in:
        name = body.get("name")
        if name is None:
            raise ValueError("columnar body entry is missing 'name'")
        fields = {}
        for field, blob in (body.get("fields") or {}).items():
            width = STATE_FIELD_WIDTHS.get(field)
            if width is None:
                raise ValueError(f"unknown columnar field '{field}' for body '{name}'")
            flat = blob_floats(blob)
            expected = T * B * width
            if len(flat) != expected:
                raise ValueError(
                    f"body '{name}' field '{field}' has {len(flat)} floats; "
                    f"expected {expected} (T={T} x B={B} x {width})"
                )
            fields[field] = (flat, width)
        decoded_bodies.append((name, fields, body.get("contacts")))

    decoded_scalars = {}
    for name, blob in (states_doc.get("scalars") or {}).items():
        flat = blob_floats(blob)
        if len(flat) != T * B:
            raise ValueError(
                f"scalar '{name}' has {len(flat)} floats; expected {T * B} "
                f"(T={T} x B={B})"
            )
        decoded_scalars[name] = flat

    states: list[dict] = []
    for t in range(T):
        body_states = []
        for name, fields, contacts in decoded_bodies:
            entry: dict = {"name": name}
            for field, (flat, width) in fields.items():
                start = t * B * width
                chunk = flat[start : start + B * width]
                entry[field] = encode_floats(chunk)
            if contacts is not None:
                value = contacts[t] if t < len(contacts) else None
                if value is not None:
                    entry["contacts"] = value
            body_states.append(entry)

        state: dict = {"time": times[t], "bodies": body_states}
        for name, flat in decoded_scalars.items():
            state[name] = flat[t * B : (t + 1) * B]
        states.append(state)

    return states


def write_static_bundle(data: dict, directory) -> None:
    """Write ``{"model": ..., "states": ...}`` (inline ``__b64__`` blobs) as a
    static bundle any file server can host for the viewer's static mode:
    ``model.json``, ``states.json`` and raw ``blob/<id>`` files, with blob
    references rewritten to ``/blob/<id>`` (the viewer maps these to
    ``<base>/blob/<id>``). Stdlib-only."""
    from pathlib import Path

    from simview.utils import dumps_json, sibling_tempfile

    out = Path(directory)
    blob_dir = out / "blob"
    blob_dir.mkdir(parents=True, exist_ok=True)
    # Number new blobs past every existing one, so republishing never
    # overwrites a blob the live model.json/states.json still reference.
    count = 1 + max(
        (int(p.name) for p in blob_dir.iterdir() if p.name.isdecimal()), default=-1
    )
    blobs: list[tuple[Path, bytes]] = []

    def write_blob(raw: bytes) -> str:
        nonlocal count
        blobs.append((blob_dir / str(count), raw))
        count += 1
        return f"/blob/{count - 1}"

    rewrite_blobs(data["model"], write_blob)
    # The viewer only resolves /blob/ URLs in the model and a columnar states
    # object; a legacy per-frame array's inline __b64__ fields are decoded
    # in place, so they must stay inline.
    if is_columnar(data["states"]):
        rewrite_blobs(data["states"], write_blob)
    files = blobs + [
        (out / f"{name}.json", dumps_json(data[name]).encode("utf-8"))
        for name in ("model", "states")
    ]
    staged: dict[Path, str] = {}
    try:
        for path, raw in files:
            fd, temporary = sibling_tempfile(path)
            staged[path] = temporary
            with os.fdopen(fd, "wb") as f:
                f.write(raw)

        for path in [path for path, _ in blobs]:
            os.replace(staged.pop(path), path)
        # Each JSON file only references blobs that exist and belong to it.
        # shortcut: an interruption between these two replaces still pairs the
        # new model with the old states; true atomicity needs one manifest file.
        for name in ("model", "states"):
            path = next(path for path in staged if path.name == f"{name}.json")
            os.replace(staged.pop(path), path)
        replaced = {path.name for path, _ in files}
        for path in blob_dir.iterdir():
            if path.name not in replaced and path.name.isdecimal():
                path.unlink(missing_ok=True)
    finally:
        for temporary in staged.values():
            path = Path(temporary)
            if path.exists():
                path.unlink()
