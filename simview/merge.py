"""Merge multiple SimView JSON simulation files into a single multi-batch scene.

Each input file contributes its `simBatches` as extra batches in the output
(e.g. a single-batch real-world recording plus a single-batch simulated rerun
become a 2-batch scene, viewable and comparable side by side). All files must
describe the same physical setup -- identical bodies and terrain grid -- since
that's what makes the batches comparable.

Files are not required to share a timeline: the first file's timestamps become
the merged timeline, and every other file is resampled onto it by nearest
timestamp (zero-order hold, no interpolation). Put the recording you care most
about matching frame-for-frame first.

Each file may contribute a *subset* of its own batches (see
`parse_batch_selection`), so comparing several methods that each shipped their
own copy of a shared ground truth doesn't mean merging that ground truth once
per file.
"""

import bisect
import logging
import re
import sys
from array import array
from pathlib import Path
from typing import Sequence

from .columnar import (
    COLUMNAR_VERSION,
    STATE_FIELD_WIDTHS,
    batch_rows,
    blob_bytes,
    blob_floats,
    body_key,
    columnarize_states,
    encode_floats,
    expand_columnar_states,
    inline_blob,
    is_blob,
    is_columnar,
)
from .utils import bodies_by_name, loads_json, read_maybe_gzipped_bytes

logger = logging.getLogger("simview.merge")


# Separates a file from the batches to take out of it in a CLI input spec
# ("scene.json#1,3"). Deliberately not ':', which already means "remote host"
# (see simview.remote).
_BATCH_SPEC_SEP = "#"
_INDEX_RE = re.compile(r"^-?\d+$")
_RANGE_RE = re.compile(r"^(\d+)-(\d+)$")


def split_batch_spec(spec: str) -> tuple[str, str | None]:
    """Split a CLI input like ``scene.json#1,3`` into ``("scene.json", "1,3")``,
    or return ``(spec, None)`` when it names no batch subset.

    Purely syntactic apart from one filesystem check: an existing local file
    wins over the selector reading (mirroring `remote.is_remote_spec`), so a
    file literally named ``odd#name.json`` still opens as itself.
    """
    if _BATCH_SPEC_SEP not in spec:
        return spec, None
    try:
        if Path(spec).exists():
            return spec, None
    except OSError:
        pass
    head, _, selector = spec.rpartition(_BATCH_SPEC_SEP)
    if not head or not selector:
        raise ValueError(
            f"Malformed batch selection '{spec}'; expected "
            f"'file{_BATCH_SPEC_SEP}<batches>', e.g. 'scene.json{_BATCH_SPEC_SEP}1' "
            f"or 'scene.json{_BATCH_SPEC_SEP}0,2-3'."
        )
    return head, selector


def parse_batch_selection(
    selector: str | Sequence[int],
    batch_size: int,
    batch_names: Sequence[str] | None,
    label: str,
) -> list[int]:
    """Resolve one file's batch selector to a list of that file's batch indices.

    `selector` is either an explicit sequence of indices or a comma-separated
    string whose entries are an index (``2``), a negative index counting from
    the end (``-1``), an inclusive range (``0-3``), or one of the file's own
    `batchNames`. Anything that parses as an index or a range is read as such,
    so a batch *named* "2" can only be selected by its index. The selected
    order is the merged order, and selecting the same batch twice is rejected
    as a typo rather than silently duplicating it.
    """
    if isinstance(selector, str):
        raw: list[int] = []
        for token in selector.split(","):
            token = token.strip()
            if not token:
                raise ValueError(
                    f"'{label}': empty entry in batch selection '{selector}'."
                )
            if _INDEX_RE.match(token):
                raw.append(int(token))
                continue
            span = _RANGE_RE.match(token)
            if span:
                start, end = int(span.group(1)), int(span.group(2))
                if end < start:
                    raise ValueError(
                        f"'{label}': batch range '{token}' ends before it starts."
                    )
                raw.extend(range(start, end + 1))
                continue
            names = list(batch_names or [])
            if token in names:
                if names.count(token) > 1:
                    raise ValueError(
                        f"'{label}': '{token}' names {names.count(token)} of its "
                        "batches; select one of them by index instead."
                    )
                raw.append(names.index(token))
                continue
            known = (
                f"one of its batch names ({', '.join(names)})"
                if names
                else "a batch name (this file declares no 'batchNames')"
            )
            raise ValueError(
                f"'{label}': '{token}' is not a batch index, an 'a-b' range, or "
                f"{known}."
            )
    else:
        raw = [int(i) for i in selector]

    resolved: list[int] = []
    for index in raw:
        # Negative indices count from the end, as in Python slicing, so '-1'
        # means "the last batch" without knowing the file's batch count.
        actual = index + batch_size if index < 0 else index
        if not 0 <= actual < batch_size:
            raise ValueError(
                f"'{label}': batch {index} is out of range; the file has "
                f"{batch_size} batch(es) (valid indices 0-{batch_size - 1})."
            )
        resolved.append(actual)
    if not resolved:
        raise ValueError(f"'{label}': batch selection is empty.")
    duplicates = sorted({i for i in resolved if resolved.count(i) > 1})
    if duplicates:
        raise ValueError(
            f"'{label}': batch(es) {', '.join(str(d) for d in duplicates)} "
            "selected more than once."
        )
    return resolved


def _select(rows: Sequence, selection: list[int] | None) -> list:
    """Pick `selection`'s rows out of an already fully expanded per-batch list
    (one row per batch of the source file). A None selection keeps every row,
    which is what every field does when no subset was asked for."""
    if selection is None:
        return list(rows)
    return [rows[i] for i in selection]


def _output_sizes(
    batch_sizes: list[int], selections: list[list[int] | None]
) -> list[int]:
    """How many batches each file contributes to the merged scene."""
    return [
        size if selection is None else len(selection)
        for size, selection in zip(batch_sizes, selections)
    ]


def _decode_state_field(value, width: int):
    """Expand a binary ``__b64__`` per-body state field to a list of per-batch
    rows. Plain lists pass through unchanged, so merged output is always JSON
    lists regardless of whether inputs used binary encoding."""
    if not is_blob(value):
        return value
    flat = blob_floats(value)
    return [list(flat[i : i + width]) for i in range(0, len(flat), width)]


def _decode_per_batch(
    value: list | str,
    batch_size: int,
    resolution: int,
    vector_width: int | None = None,
) -> list:
    """Normalize a terrain data field (heightData/normals/a named property's
    data) to a plain list of length `batch_size`, one entry per batch,
    regardless of whether it's a binary ``__b64__`` blob or an already-batched
    plain list. Used so that inputs mixing binary and plain-list encoding can
    still be concatenated -- each file's field is decoded independently rather
    than branching on a single file's encoding.

    A blob's row layout is resolved by its length against the known per-row
    size (`resolution * vector_width` floats): a singleton terrain ships one
    shared row (replicated out to `batch_size` here), while per-batch (or
    legacy broadcast-singleton) data holds `batch_size` rows. Decoded rows
    stay flat; the merged output is a flat blob again anyway."""
    if not is_blob(value):
        # The only `str` values these terrain fields ever take on are
        # `__b64__` blobs (see `_expand_batched`, which requires a `str` here
        # to start with that prefix) -- so a plain (non-b64) `value` is
        # always a `list` at this point.
        assert isinstance(value, list)
        return value
    flat = blob_floats(value)
    per_row = resolution * (vector_width or 1)
    chunks = batch_rows(flat, per_row, batch_size)
    if chunks is None:
        raise ValueError(
            f"terrain blob has {len(flat)} floats; expected {per_row} (one "
            f"shared row) or {batch_size * per_row} ({batch_size} batches "
            f"x {per_row})"
        )
    return chunks


def _load_json(path: Path) -> dict:
    # Columnar states stay packed: merge_simulation_files chooses the output
    # layout before expanding (expand_columnar_states is stdlib-only, so merge
    # stays usable on a base install).
    return loads_json(read_maybe_gzipped_bytes(path))


def _require(doc, key: str, expected_type: type | tuple[type, ...], label: str):
    """Look up a dotted `key` (e.g. "model.terrain.bounds") in `doc`, raising a
    clear ValueError naming `label` and the offending key if it's missing or
    has the wrong type. Returns the value on success."""
    node = doc
    parts = key.split(".")
    for i, part in enumerate(parts):
        if not isinstance(node, dict) or part not in node:
            raise ValueError(
                f"File '{label}' is missing '{key}' -- is it a valid SimView scene?"
            )
        node = node[part]
        is_last = i == len(parts) - 1
        if is_last and not isinstance(node, expected_type):
            type_names = (
                expected_type.__name__
                if isinstance(expected_type, type)
                else " or ".join(t.__name__ for t in expected_type)
            )
            raise ValueError(
                f"File '{label}' has '{key}' of type {type(node).__name__}; "
                f"expected {type_names} -- is it a valid SimView scene?"
            )
    return node


def _validate_columnar_states(states: dict, batch_size: int, label: str) -> None:
    times = states.get("times")
    if not isinstance(times, list) or not times:
        raise ValueError(f"'{label}' has no states")
    previous = None
    for idx, time in enumerate(times):
        if previous is not None and time < previous:
            raise ValueError(
                f"'{label}': state times are not non-decreasing (times[{idx}] "
                f"has time {time} after {previous})."
            )
        previous = time

    bodies = states.get("bodies")
    if not isinstance(bodies, list):
        raise ValueError(f"File '{label}' has a non-list columnar 'states.bodies'.")
    seen = set()
    for idx, body in enumerate(bodies):
        if not isinstance(body, dict) or "name" not in body:
            raise ValueError(
                f"File '{label}' has 'states.bodies[{idx}]' missing 'name'."
            )
        key = body_key(body["name"])
        if key in seen:
            raise ValueError(
                f"File '{label}' lists body '{body['name']}' more than once."
            )
        seen.add(key)
        fields = body.get("fields")
        if not isinstance(fields, dict):
            raise ValueError(
                f"File '{label}' has 'states.bodies[{idx}].fields' of type "
                f"{type(fields).__name__}; expected dict."
            )
        for field, value in fields.items():
            width = STATE_FIELD_WIDTHS.get(field)
            if width is None or not is_blob(value):
                raise ValueError(
                    f"File '{label}' has an invalid columnar field "
                    f"'states.bodies[{idx}].fields.{field}'."
                )
            raw = blob_bytes(value)
            expected = len(times) * batch_size * width
            if len(raw) % 4 or len(raw) // 4 != expected:
                raise ValueError(
                    f"File '{label}': body '{body['name']}' field '{field}' "
                    f"has {len(raw) // 4} floats; expected {expected}."
                )
        contacts = body.get("contacts")
        if contacts is not None and not isinstance(contacts, list):
            raise ValueError(
                f"File '{label}' has a non-list contacts array for body "
                f"'{body['name']}'."
            )

    scalars = states.get("scalars")
    if scalars is not None and not isinstance(scalars, dict):
        raise ValueError(f"File '{label}' has a non-dict columnar 'states.scalars'.")
    for name, value in (scalars or {}).items():
        if not is_blob(value):
            raise ValueError(f"File '{label}' has an invalid columnar scalar '{name}'.")
        raw = blob_bytes(value)
        expected = len(times) * batch_size
        if len(raw) % 4 or len(raw) // 4 != expected:
            raise ValueError(
                f"File '{label}': scalar '{name}' has {len(raw) // 4} floats; "
                f"expected {expected}."
            )


def _validate_doc(doc: dict, label: str) -> None:
    """Lightweight upfront structural check for a loaded SimView JSON document,
    so malformed input fails fast with a clear message instead of a deep
    KeyError once the merge logic starts walking nested fields."""
    if not isinstance(doc, dict):
        raise ValueError(
            f"File '{label}' does not contain a JSON object at the top level "
            "-- is it a valid SimView scene?"
        )
    _require(doc, "model", dict, label)
    _require(doc, "model.bodies", list, label)
    for idx, body in enumerate(doc["model"]["bodies"]):
        if not isinstance(body, dict) or "name" not in body:
            raise ValueError(
                f"File '{label}' has 'model.bodies[{idx}]' missing 'name' -- "
                "is it a valid SimView scene?"
            )
    _require(doc, "model.terrain", dict, label)
    _require(doc, "model.terrain.dimensions", dict, label)
    _require(doc, "model.terrain.bounds", dict, label)
    _require(doc, "model.terrain.heightData", (list, str), label)
    if doc["model"]["terrain"].get("normals") is not None:
        _require(doc, "model.terrain.normals", (list, str), label)
    states = doc.get("states")
    if isinstance(states, dict) and is_columnar(states):
        _validate_columnar_states(states, int(doc["model"].get("simBatches", 1)), label)
    else:
        _require(doc, "states", list, label)
        if not states:
            raise ValueError(f"'{label}' has no states")
        previous = None
        for idx, state in enumerate(states):
            if not isinstance(state, dict) or "time" not in state:
                raise ValueError(
                    f"File '{label}' has 'states[{idx}]' missing 'time' -- is it "
                    "a valid SimView scene?"
                )
            # Resampling bisects each file's times, so they must be sorted.
            if previous is not None and state["time"] < previous:
                raise ValueError(
                    f"'{label}': state times are not non-decreasing "
                    f"(states[{idx}] has time {state['time']} after {previous})."
                )
            previous = state["time"]


def _expand_batched(
    values: list | str, is_singleton: bool, batch_size: int, field: str, label: str
) -> list | str:
    """Broadcast a plain-list terrain field to `batch_size` rows.

    ``__b64__`` blobs pass through untouched: `_decode_per_batch` resolves
    their row layout by length (one shared row for a deduplicated singleton
    terrain, or `batch_size` rows for per-batch / legacy broadcast-singleton
    data) and replicates the shared case itself. Only plain lists, where the
    row count is directly observable, may need broadcasting here.
    """
    if is_blob(values):
        return values

    if values and not isinstance(values[0], list):
        # A flat grid is one batch (json-format.md: "a single flat array is
        # also accepted and treated as one batch").
        values = [values]
    if len(values) == batch_size:
        return values
    if is_singleton and len(values) == 1:
        return list(values) * batch_size
    raise ValueError(
        f"'{label}': '{field}' has {len(values)} entries; expected 1 (singleton) "
        f"or {batch_size} (simBatches)."
    )


def _normalize_per_batch(value: list, batch_size: int) -> list:
    """Normalize a body-state vector field that may be a flat single-batch
    vector or an already-batched list of vectors into a list of length
    batch_size."""
    if batch_size == 1 and value and not isinstance(value[0], list):
        return [value]
    return value


def _merge_bodies(models: list[dict], labels: list[str]) -> list[dict]:
    bodies = models[0].get("bodies", [])
    for model, label in zip(models[1:], labels[1:]):
        if model.get("bodies", []) != bodies:
            raise ValueError(
                f"'{label}' defines different bodies than '{labels[0]}'. All merged "
                "files must describe identical bodies (name, shape, availableAttributes) "
                "for batches to be comparable."
            )
    return bodies


def _merged_batch_names(
    paths: Sequence[Path],
    models: list[dict],
    batch_sizes: list[int],
    selections: list[list[int] | None],
) -> list[str]:
    """One name per output batch. A file's own `batchNames` are kept for the
    batches taken from it; otherwise the name is derived from the source file:
    single-batch files just use the file stem; multi-batch files get an index
    suffix so batches from the same file are still distinguishable. The suffix
    is the batch's index *in its source file*, so a selected subset stays
    traceable back to it (batch 2 of a 4-batch 'run.json' is 'run[2]', not
    'run[0]')."""
    names = []
    for path, model, batch_size, selection in zip(
        paths, models, batch_sizes, selections
    ):
        own = model.get("batchNames")
        indices = range(batch_size) if selection is None else selection
        if isinstance(own, list) and len(own) == batch_size:
            names.extend(str(own[j]) for j in indices)
        elif batch_size == 1:
            names.append(path.stem)
        else:
            names.extend(f"{path.stem}[{j}]" for j in indices)
    return names


def _merge_scalar_names(models: list[dict], labels: list[str]) -> list[str]:
    names = models[0].get("scalarNames") or []
    name_set = set(names)
    for model, label in zip(models[1:], labels[1:]):
        other = set(model.get("scalarNames") or [])
        if other != name_set:
            raise ValueError(
                f"'{label}' has scalarNames {sorted(other)}, expected {sorted(name_set)} "
                f"(from '{labels[0]}'). All merged files must define the same scalars."
            )
    return names


def _merge_static_objects(
    models: list[dict],
    batch_sizes: list[int],
    labels: list[str],
    selections: list[list[int] | None],
) -> list[dict]:
    first = models[0].get("staticObjects") or []
    names = [s["name"] for s in first]
    for model, label in zip(models[1:], labels[1:]):
        others = model.get("staticObjects") or []
        if [s["name"] for s in others] != names:
            raise ValueError(
                f"'{label}' defines different static objects than '{labels[0]}'."
            )
        for mine, other in zip(first, others):
            if other.get("isSingleton") != mine.get("isSingleton"):
                raise ValueError(
                    f"Static object '{mine['name']}' is "
                    f"{'singleton' if mine.get('isSingleton') else 'batched'} in "
                    f"'{labels[0]}' but not in '{label}'."
                )

    merged = []
    for idx, name in enumerate(names):
        is_singleton = first[idx]["isSingleton"]
        entry = {"name": name, "isSingleton": is_singleton}
        if first[idx].get("visibleRanges") is not None:
            entry["visibleRanges"] = first[idx]["visibleRanges"]
        if is_singleton:
            shape = first[idx]["shape"]
            for model, label in zip(models[1:], labels[1:]):
                if model["staticObjects"][idx]["shape"] != shape:
                    raise ValueError(
                        f"Singleton static object '{name}' differs between "
                        f"'{labels[0]}' and '{label}'."
                    )
            entry["shape"] = shape
        else:
            shapes = []
            for model, batch_size, label, selection in zip(
                models, batch_sizes, labels, selections
            ):
                shapes.extend(
                    _select(
                        _expand_batched(
                            model["staticObjects"][idx]["shapes"],
                            False,
                            batch_size,
                            "shapes",
                            label,
                        ),
                        selection,
                    )
                )
            entry["shapes"] = shapes
        merged.append(entry)
    return merged


def _merge_embedding(
    models: list[dict],
    batch_sizes: list[int],
    labels: list[str],
    resolution: int,
    selections: list[list[int] | None],
) -> list[list[float]] | None:
    """Concatenate the per-batch terrain `embeddingData` rows of every file
    (one flat `resolution * K` row per merged batch), or return None (dropping it with a warning, mirroring the
    all-or-nothing rule named properties use) when only some files have it or
    their per-cell widths (K) differ.

    K isn't shipped explicitly anywhere (the viewer infers it from the flat
    length), so each file's layout is resolved from its length: a per-batch
    blob holds `batch_size * resolution * K` floats; a singleton file may
    instead hold one shared `resolution * K` row (or, for files written
    before shared terrain stopped being broadcast, `batch_size` identical
    copies of it)."""
    values = [m["terrain"].get("embeddingData") for m in models]
    if all(v is None for v in values):
        return None
    if any(v is None for v in values):
        logger.warning(
            "Not all files provide terrain embeddingData; dropping it from "
            "the merged terrain."
        )
        return None

    per_file_rows: list[list[list[float]]] = []
    widths: list[int] = []
    for model, value, batch_size, label, selection in zip(
        models, values, batch_sizes, labels, selections
    ):
        if is_blob(value):
            flat = blob_floats(value)
        else:
            # Real producers always blob-encode embeddings; a plain list is
            # a flat single-batch array (see Terrain.js #initEmbeddingData).
            flat = [float(x) for x in value]
        if len(flat) % resolution != 0:
            raise ValueError(
                f"'{label}': embeddingData has {len(flat)} floats, not a "
                f"multiple of the terrain resolution ({resolution})."
            )
        singleton = model["terrain"].get("isSingleton", False)
        per_batch = len(flat) // batch_size if len(flat) % batch_size == 0 else None
        if singleton:
            if per_batch is None or per_batch % resolution != 0:
                # Genuinely one shared row that batch_size doesn't divide into.
                rows = [list(flat)] * batch_size
            else:
                # Ambiguous: could be one shared row or batch_size broadcast
                # copies (the pre-singleton-dedup format). Identical chunks
                # mean broadcast copies; otherwise the whole thing is one row.
                chunks = [
                    list(flat[i : i + per_batch])
                    for i in range(0, len(flat), per_batch)
                ]
                if all(c == chunks[0] for c in chunks):
                    rows = [chunks[0]] * batch_size
                else:
                    rows = [list(flat)] * batch_size
        else:
            if per_batch is None:
                raise ValueError(
                    f"'{label}': embeddingData has {len(flat)} floats; not "
                    f"divisible into {batch_size} batches."
                )
            rows = [
                list(flat[i : i + per_batch]) for i in range(0, len(flat), per_batch)
            ]
        rows = _select(rows, selection)
        per_file_rows.append(rows)
        widths.append(len(rows[0]) // resolution)

    if len(set(widths)) > 1:
        logger.warning(
            "Terrain embeddingData widths differ across files (%s); dropping "
            "it from the merged terrain.",
            dict(zip(labels, widths)),
        )
        return None

    return [row for rows in per_file_rows for row in rows]


def _merge_terrain(
    models: list[dict],
    batch_sizes: list[int],
    labels: list[str],
    selections: list[list[int] | None],
) -> dict:
    first_terrain = models[0]["terrain"]
    dims = first_terrain["dimensions"]
    # The x/y extent must match too, not just the grid resolution: two
    # terrains of the same size/resolution but different origins would merge
    # into spatially misaligned batches with no error anywhere. minZ/maxZ are
    # legitimately per-file (merged via min/max below), so only x/y bounds
    # are required to be identical.
    xy_bounds_keys = ("minX", "maxX", "minY", "maxY")
    first_xy = {k: first_terrain["bounds"][k] for k in xy_bounds_keys}
    for model, label in zip(models[1:], labels[1:]):
        other_dims = model["terrain"]["dimensions"]
        if other_dims != dims:
            raise ValueError(
                f"'{label}' terrain dimensions {other_dims} do not match "
                f"'{labels[0]}' dimensions {dims}."
            )
        other_xy = {k: model["terrain"]["bounds"][k] for k in xy_bounds_keys}
        if other_xy != first_xy:
            raise ValueError(
                f"'{label}' terrain x/y bounds {other_xy} do not match "
                f"'{labels[0]}' bounds {first_xy}."
            )

    # Union of property names across all files, in first-seen order. A property
    # present in every file is kept (concatenated + bounds merged); one present
    # in only some is dropped with a warning, same all-or-nothing rule as
    # heightData/normals require unconditionally.
    terrains = [model["terrain"] for model in models]
    per_file_props = [terrain.get("properties") or {} for terrain in terrains]
    kept_properties = []
    for name in dict.fromkeys(n for props in per_file_props for n in props):
        if all(name in props for props in per_file_props):
            kept_properties.append(name)
        else:
            logger.warning(
                "Not all files provide terrain property '%s'; dropping it "
                "from the merged terrain.",
                name,
            )

    resolution = int(dims["resolutionX"]) * int(dims["resolutionY"])

    def _concat_lists_or_b64(items: list[tuple], vector_width: int | None = None):
        # Each item is decoded independently, keyed by its own batch_size (not
        # branched on items[0]'s encoding), so a mix of binary and plain-list
        # inputs merges correctly instead of crashing -- or silently
        # corrupting shapes -- on a differently-encoded item.
        merged = []
        for value, batch_size, selection in items:
            merged.extend(
                _select(
                    _decode_per_batch(value, batch_size, resolution, vector_width),
                    selection,
                )
            )
        return merged

    height_data, normals = [], []
    property_data: dict[str, list] = {name: [] for name in kept_properties}
    for terrain, batch_size, label, selection in zip(
        terrains, batch_sizes, labels, selections
    ):
        singleton = terrain.get("isSingleton", False)

        def expand(value, field):
            return (
                _expand_batched(value, singleton, batch_size, field, label),
                batch_size,
                selection,
            )

        height_data.append(expand(terrain["heightData"], "heightData"))
        if terrain.get("normals") is not None:
            normals.append(expand(terrain["normals"], "normals"))
        for name in kept_properties:
            property_data[name].append(
                expand(terrain["properties"][name]["data"], name)
            )

    def _bound(name: str, key: str, pick) -> float | None:
        # A null bound means "unknown", and one unknown makes the merged
        # range unknown too.
        values = [t["properties"][name].get(key) for t in terrains]
        return None if any(v is None for v in values) else pick(values)

    height_rows = _concat_lists_or_b64(height_data)
    property_rows = {n: _concat_lists_or_b64(property_data[n]) for n in kept_properties}
    # Normals are optional (create_terrain(compute_normals=False)); the viewer
    # computes its own, so one input without them makes the merge go without.
    normal_rows = (
        _concat_lists_or_b64(normals, vector_width=3)
        if len(normals) == len(terrains)
        else None
    )
    embedding_rows = _merge_embedding(
        models, batch_sizes, labels, resolution, selections
    )
    all_rows = [height_rows, *property_rows.values(), normal_rows, embedding_rows]
    # A terrain every input shares (a 1-batch one trivially) stays one shared
    # row, not a copy per merged batch.
    singleton = all(
        t.get("isSingleton", False) or b == 1 for t, b in zip(terrains, batch_sizes)
    ) and all(
        all(row == rows[0] for row in rows) for rows in all_rows if rows is not None
    )

    def blob(rows: list) -> str:
        # Written as float32 blobs (json-format.md "Binary model fields"):
        # plain JSON lists of a merged grid are ~3x larger and slow to parse.
        rows = rows[:1] if singleton else rows
        # Blob-decoded rows are flat; plain-list normals rows hold [x, y, z]s.
        return encode_floats(
            [
                x
                for row in rows
                for v in row
                for x in (v if isinstance(v, list) else (v,))
            ]
        )

    merged = {
        "dimensions": dims,
        "bounds": {
            **first_xy,
            "minZ": min(t["bounds"]["minZ"] for t in terrains),
            "maxZ": max(t["bounds"]["maxZ"] for t in terrains),
        },
        "isSingleton": singleton,
        "heightData": blob(height_rows),
        "properties": {
            name: {
                "data": blob(property_rows[name]),
                "min": _bound(name, "min", min),
                "max": _bound(name, "max", max),
            }
            for name in kept_properties
        },
    }
    if normal_rows is not None:
        merged["normals"] = blob(normal_rows)
    if embedding_rows is not None:
        merged["embeddingData"] = blob(embedding_rows)
    return merged


def _nearest_index(sorted_times: list[float], t: float) -> int:
    i = bisect.bisect_left(sorted_times, t)
    if i == 0:
        return 0
    if i >= len(sorted_times):
        return len(sorted_times) - 1
    before, after = sorted_times[i - 1], sorted_times[i]
    return i - 1 if (t - before) <= (after - t) else i


def _merge_states(
    states_list: list[list[dict]],
    batch_sizes: list[int],
    bodies: list[dict],
    scalar_names: list[str],
    labels: list[str],
    selections: list[list[int] | None],
) -> list[dict]:
    """Build the merged per-frame states on the first file's timeline.

    Every other file contributes its nearest-in-time frame (zero-order hold).
    Per-body fields and scalars are concatenated in file order, keeping only
    each file's selected batches; rigidly attached bodies are skipped, since
    they never appear in states.
    """
    ref_times = [s["time"] for s in states_list[0]]
    times_by_file = [[s["time"] for s in states] for states in states_list]
    total_batches = sum(_output_sizes(batch_sizes, selections))
    lookup_cache: dict = {}

    merged_states = []
    for out_idx, t in enumerate(ref_times):
        state_idx_by_file = [
            out_idx if file_idx == 0 else _nearest_index(times_by_file[file_idx], t)
            for file_idx in range(len(states_list))
        ]

        merged_bodies = []
        for body in bodies:
            name = body["name"]
            if body.get("localTransform") is not None:
                # Rigidly-attached body: never appears in any state's `bodies[]`
                # (its pose is derived by the viewer from its parent + this
                # constant offset), so there's nothing to merge -- keep the
                # merged output just as compact by skipping it here too.
                continue
            available = set(body.get("availableAttributes") or [])
            # bodyTransform is always present; the other numeric fields only
            # when declared available.
            field_values = {
                field: []
                for field in STATE_FIELD_WIDTHS
                if field == "bodyTransform" or field in available
            }
            contacts = [] if "contacts" in available else None

            for file_idx, (states, batch_size, selection) in enumerate(
                zip(states_list, batch_sizes, selections)
            ):
                state_idx = state_idx_by_file[file_idx]
                lookup = lookup_cache.get((file_idx, state_idx))
                if lookup is None:
                    lookup = lookup_cache[(file_idx, state_idx)] = bodies_by_name(
                        states[state_idx].get("bodies")
                    )
                body_state = lookup.get(name)
                if body_state is None:
                    raise ValueError(
                        f"'{labels[file_idx]}' is missing body '{name}' at "
                        f"t={states[state_idx]['time']}."
                    )
                for field, values in field_values.items():
                    if field not in body_state:
                        raise ValueError(
                            f"'{labels[file_idx]}' body '{name}' is missing '{field}' "
                            f"at t={states[state_idx]['time']}."
                        )
                    values.extend(
                        _select(
                            _normalize_per_batch(
                                _decode_state_field(
                                    body_state[field], STATE_FIELD_WIDTHS[field]
                                ),
                                batch_size,
                            ),
                            selection,
                        )
                    )
                if contacts is not None:
                    # A frame may omit contacts (save/view treat that as none).
                    body_contacts = body_state.get("contacts")
                    if body_contacts is None:
                        body_contacts = [[] for _ in range(batch_size)]
                    contacts.extend(_select(body_contacts, selection))

            transform = field_values["bodyTransform"]
            if len(transform) != total_batches:
                raise ValueError(
                    f"Merged 'bodyTransform' for body '{name}' has {len(transform)} "
                    f"rows; expected {total_batches} (sum of the merged batch "
                    f"counts across {', '.join(repr(label) for label in labels)}). "
                    "Check that each file's per-body state rows match its "
                    "declared simBatches."
                )
            merged_body = {"name": name, **field_values}
            if contacts is not None:
                merged_body["contacts"] = contacts
            merged_bodies.append(merged_body)

        merged_state = {"time": t, "bodies": merged_bodies}
        for scalar_name in scalar_names:
            values = []
            for file_idx, (states, batch_size, selection) in enumerate(
                zip(states_list, batch_sizes, selections)
            ):
                state_idx = state_idx_by_file[file_idx]
                scalar_values = states[state_idx].get(scalar_name)
                if scalar_values is None:
                    raise ValueError(
                        f"'{labels[file_idx]}' is missing scalar '{scalar_name}' at "
                        f"t={states[state_idx]['time']}."
                    )
                values.extend(_select(scalar_values, selection))
            merged_state[scalar_name] = values
        merged_states.append(merged_state)

    return merged_states


def _columnar_array(value: str) -> array:
    """Decode an inline float32 blob as an array without expanding per frame."""
    values = array("f")
    values.frombytes(blob_bytes(value))
    if sys.byteorder == "big":
        values.byteswap()
    return values


def _merge_columnar_states(
    states_list: list[dict],
    batch_sizes: list[int],
    bodies: list[dict],
    scalar_names: list[str],
    labels: list[str],
    selections: list[list[int] | None],
) -> dict:
    """Merge columnar trajectories as flat arrays, never per-frame objects."""
    ref_times = states_list[0]["times"]
    times_by_file = [states["times"] for states in states_list]
    frame_indices = [
        [
            out_idx if file_idx == 0 else _nearest_index(times_by_file[file_idx], t)
            for out_idx, t in enumerate(ref_times)
        ]
        for file_idx in range(len(states_list))
    ]
    decoded_bodies = []
    decoded_scalars = []
    for states, batch_size in zip(states_list, batch_sizes):
        body_map = {}
        for body in states.get("bodies") or []:
            key = body_key(body["name"])
            body_map[key] = (
                body,
                {
                    field: _columnar_array(value)
                    for field, value in (body.get("fields") or {}).items()
                },
            )
        decoded_bodies.append(body_map)
        decoded_scalars.append(
            {
                name: _columnar_array(value)
                for name, value in (states.get("scalars") or {}).items()
            }
        )

    # Columnar blobs are time-major: every file's selected batches for one
    # output frame come before the next output frame.
    merged_bodies = []
    for body in bodies:
        if body.get("localTransform") is not None:
            continue
        key = body_key(body["name"])
        available = set(body.get("availableAttributes") or [])
        field_names = [
            field
            for field in STATE_FIELD_WIDTHS
            if field == "bodyTransform" or field in available
        ]
        merged_fields = {}
        contacts = [] if "contacts" in available else None

        for field in field_names:
            merged = array("f")
            width = STATE_FIELD_WIDTHS[field]
            for out_idx, _ in enumerate(ref_times):
                for file_idx, (body_map, batch_size, selection) in enumerate(
                    zip(decoded_bodies, batch_sizes, selections)
                ):
                    if key not in body_map or field not in body_map[key][1]:
                        raise ValueError(
                            f"'{labels[file_idx]}' body '{body['name']}' is missing "
                            f"'{field}'."
                        )
                    source = body_map[key][1][field]
                    frame_idx = frame_indices[file_idx][out_idx]
                    start = frame_idx * batch_size * width
                    selected = range(batch_size) if selection is None else selection
                    for batch_idx in selected:
                        merged.extend(
                            source[
                                start + batch_idx * width : start
                                + (batch_idx + 1) * width
                            ]
                        )
            merged_fields[field] = encode_floats(merged)

        if contacts is not None:
            for out_idx, _ in enumerate(ref_times):
                frame_contacts = []
                for file_idx, (body_map, batch_size, selection) in enumerate(
                    zip(decoded_bodies, batch_sizes, selections)
                ):
                    if key not in body_map:
                        raise ValueError(
                            f"'{labels[file_idx]}' is missing body '{body['name']}'."
                        )
                    source_body = body_map[key][0]
                    frame_idx = frame_indices[file_idx][out_idx]
                    source_contacts = source_body.get("contacts")
                    value = (
                        source_contacts[frame_idx]
                        if source_contacts is not None
                        and frame_idx < len(source_contacts)
                        else None
                    )
                    if value is None:
                        value = [[] for _ in range(batch_size)]
                    frame_contacts.extend(_select(value, selection))
                contacts.append(frame_contacts)

        merged_body = {"name": body["name"], "fields": merged_fields}
        if contacts is not None:
            merged_body["contacts"] = contacts
        merged_bodies.append(merged_body)

    merged_scalars = {}
    for scalar_name in scalar_names:
        merged = array("f")
        for out_idx, _ in enumerate(ref_times):
            for file_idx, (scalars, batch_size, selection) in enumerate(
                zip(decoded_scalars, batch_sizes, selections)
            ):
                if scalar_name not in scalars:
                    raise ValueError(
                        f"'{labels[file_idx]}' is missing scalar '{scalar_name}'."
                    )
                source = scalars[scalar_name]
                frame_idx = frame_indices[file_idx][out_idx]
                start = frame_idx * batch_size
                selected = range(batch_size) if selection is None else selection
                for batch_idx in selected:
                    merged.append(source[start + batch_idx])
        merged_scalars[scalar_name] = encode_floats(merged)

    return {
        "version": COLUMNAR_VERSION,
        "times": ref_times,
        "bodies": merged_bodies,
        "scalars": merged_scalars,
    }


def merge_simulation_files(
    paths: Sequence[str | Path],
    selections: Sequence[str | Sequence[int] | None] | None = None,
    *,
    columnar_output: bool = False,
) -> dict:
    """Load and merge `paths` into a single `{"model": ..., "states": ...}` dict
    where each file's batches are concatenated into the output's batch dimension.

    `selections`, if given, must be parallel to `paths`: each entry is None
    (contribute every batch of that file) or a batch selector -- a string like
    ``"1"``, ``"0,2"``, ``"1-3"``, ``"-1"`` or a batch name, or an explicit
    sequence of indices (see `parse_batch_selection`). Selecting a subset is
    what lets several files that each carry the same ground-truth batch be
    merged without duplicating it, and it is the one case where a single file
    is a valid merge input.

    `columnar_output=True` returns a columnar states document when every input
    is columnar or columnarizable. That is the fast path used by the CLI and
    server; the default keeps the historical per-frame list for direct Python
    callers.
    """
    resolved_paths = [Path(p) for p in paths]
    if selections is None:
        requested: list[str | Sequence[int] | None] = [None] * len(resolved_paths)
    else:
        requested = list(selections)
        if len(requested) != len(resolved_paths):
            raise ValueError(
                f"merge_simulation_files got {len(requested)} batch selection(s) "
                f"for {len(resolved_paths)} file(s); they must be parallel."
            )
    if len(resolved_paths) < 2 and all(s is None for s in requested):
        raise ValueError(
            "merge_simulation_files requires at least 2 files (or one file with "
            "a batch selection, to keep only some of its batches)"
        )

    labels = [p.name for p in resolved_paths]
    docs = [_load_json(p) for p in resolved_paths]
    for doc, label in zip(docs, labels):
        _validate_doc(doc, label)
    models = [doc["model"] for doc in docs]
    states_list = [doc["states"] for doc in docs]
    batch_sizes = [int(m.get("simBatches", 1)) for m in models]
    # Resolved here rather than at the call site because a selector may name a
    # batch by name or by a negative index, both of which need the file loaded.
    batch_selections: list[list[int] | None] = [
        None
        if selector is None
        else parse_batch_selection(selector, batch_size, model.get("batchNames"), label)
        for selector, batch_size, model, label in zip(
            requested, batch_sizes, models, labels
        )
    ]

    bodies = _merge_bodies(models, labels)
    scalar_names = _merge_scalar_names(models, labels)
    static_objects = _merge_static_objects(
        models, batch_sizes, labels, batch_selections
    )
    terrain = _merge_terrain(models, batch_sizes, labels, batch_selections)
    # Polylines are model-level (a per-frame blob is laid out per the first
    # file's batch count), so they only pass through unchanged when nothing
    # about the batch layout changes.
    polylines = models[0].get("polylines") or []
    if len(models) > 1 or any(sel is not None for sel in batch_selections):
        for model, label in zip(models, labels):
            if model.get("polylines"):
                raise ValueError(
                    f"'{label}' has polylines, which cannot be merged across "
                    "files or batch selections; drop them before merging."
                )
    all_columnar = False
    if columnar_output:
        all_columnar = all(is_columnar(states) for states in states_list)
        for doc in docs:
            if not is_columnar(doc["states"]):
                converted = columnarize_states(doc["states"], doc["model"], inline_blob)
                if converted is not None:
                    doc["states"] = converted
        states_list = [doc["states"] for doc in docs]
        all_columnar = all(is_columnar(states) for states in states_list)
    if columnar_output and all_columnar:
        merged_states = _merge_columnar_states(
            states_list, batch_sizes, bodies, scalar_names, labels, batch_selections
        )
    else:
        for doc in docs:
            if is_columnar(doc["states"]):
                doc["states"] = expand_columnar_states(
                    doc["states"], int(doc["model"].get("simBatches", 1))
                )
        states_list = [doc["states"] for doc in docs]
        merged_states = _merge_states(
            states_list, batch_sizes, bodies, scalar_names, labels, batch_selections
        )

    out_sizes = _output_sizes(batch_sizes, batch_selections)
    total_batches = sum(out_sizes)
    offsets = [sum(out_sizes[:i]) for i in range(len(out_sizes))]
    ranges = ", ".join(
        f"'{label}'"
        + (
            ""
            if selection is None
            else f" (source batches {', '.join(str(i) for i in selection)})"
        )
        + f" -> batches {offset}-{offset + size - 1}"
        for label, offset, size, selection in zip(
            labels, offsets, out_sizes, batch_selections
        )
    )
    logger.info(
        "Merged %d files into %d batches (%s)", len(paths), total_batches, ranges
    )

    merged_model = {
        "simBatches": total_batches,
        "batchNames": _merged_batch_names(
            resolved_paths, models, batch_sizes, batch_selections
        ),
        "scalarNames": scalar_names,
        "dt": models[0].get("dt"),
        "collapse": models[0].get("collapse", False),
        "terrain": terrain,
        "bodies": bodies,
        "staticObjects": static_objects,
    }
    # The viewer's initial UI state is one setting for the whole scene, so
    # only one file's can apply: the first's, like its timeline and episodes.
    if models[0].get("viewerDefaults") is not None:
        merged_model["viewerDefaults"] = models[0]["viewerDefaults"]
    if polylines:
        merged_model["polylines"] = polylines
    for model, label in zip(models[1:], labels[1:]):
        if model.get("viewerDefaults") is not None:
            logger.warning(
                "Ignoring viewerDefaults from '%s'; the merged scene uses '%s's.",
                label,
                labels[0],
            )
    # Keep every input's run provenance (engine, checkpoint, git commit, ...)
    # instead of silently dropping it -- namespaced per source file since the
    # inputs may come from entirely different runs.
    # Basenames can collide ('a/run.json', 'b/run.json'), so a duplicate is
    # keyed by its path as given, then also by input position.
    source_keys: list[str] = []
    for i, (path, label) in enumerate(zip(resolved_paths, labels)):
        key = label if labels.count(label) == 1 else str(path)
        source_keys.append(key if key not in source_keys else f"{key} [{i}]")
    source_metadata = {
        key: model["metadata"]
        for model, key in zip(models, source_keys)
        if model.get("metadata") is not None
    }
    if source_metadata:
        merged_model["metadata"] = {"sources": source_metadata}

    # Episode boundaries are indices into a specific timeline. The merged
    # timeline *is* the first file's (everything else is resampled onto it), so
    # only its episodes still mean anything -- the others' indices would point
    # at the wrong frames.
    if models[0].get("episodes"):
        merged_model["episodes"] = models[0]["episodes"]
    dropped = [
        label for model, label in zip(models[1:], labels[1:]) if model.get("episodes")
    ]
    if dropped:
        logger.warning(
            "Dropping episode boundaries from %s: they index their own "
            "timeline, and the merged scene uses '%s's timeline.",
            ", ".join(f"'{label}'" for label in dropped),
            labels[0],
        )

    return {"model": merged_model, "states": merged_states}
