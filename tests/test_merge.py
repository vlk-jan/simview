import base64
import json
import struct

import pytest

torch = pytest.importorskip("torch")

from conftest import build_scene

import simview.merge as merge_module
from simview.columnar import blob_floats, expand_columnar_states, is_columnar
from simview.merge import merge_simulation_files
from simview.model import SimViewStaticObject
from simview.scene import BodyShapeType, SimulationScene
from simview.state import BodyTrajectory, SimViewBodyState


def _decode_blob(value: str) -> list[float]:
    assert value.startswith("__b64__")
    raw = base64.b64decode(value[7:])
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def _decode_blob_per_batch(value: str, batch_size: int) -> list[list[float]]:
    """Decode a terrain __b64__ blob into the plain-list shape merge.py
    expects: one entry per batch, each a flat list of floats."""
    flat = _decode_blob(value)
    width = len(flat) // batch_size
    return [flat[i : i + width] for i in range(0, len(flat), width)]


def _terrain_rows(merged: dict, field: str, vec3: bool = False) -> list:
    """A merged terrain field (`heightData`, `normals` or a property name) as
    the viewer sees it: decoded, one row per batch (a singleton's shared row
    repeated), normals grouped into per-vertex vec3s."""
    terrain = merged["model"]["terrain"]
    props = terrain.get("properties") or {}
    value = props[field]["data"] if field in props else terrain[field]
    batches = merged["model"]["simBatches"]
    rows = _decode_blob_per_batch(value, 1 if terrain["isSingleton"] else batches)
    if terrain["isSingleton"]:
        rows = rows * batches
    if vec3:
        rows = [[row[i : i + 3] for i in range(0, len(row), 3)] for row in rows]
    return rows


def build_custom_scene(
    times: list[float], zs: list[float], dt: float = 0.1
) -> SimulationScene:
    """A single-batch scene whose Box body moves to z=zs[i] at time=times[i]."""
    scene = SimulationScene(batch_size=1, scalar_names=["energy"], dt=dt)

    resolution = 4
    heights = torch.zeros(resolution, resolution)
    normals = torch.zeros(3, resolution, resolution)
    normals[2] = 1.0
    scene.create_terrain(
        heightmap=heights, normals=normals, x_lim=(-5, 5), y_lim=(-5, 5)
    )
    scene.create_body(
        body_name="Box", shape_type=BodyShapeType.BOX, hx=0.5, hy=0.5, hz=0.5
    )

    for t, z in zip(times, zs):
        pos = torch.tensor([[0.0, 0.0, z]])
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        state = SimViewBodyState("Box", pos, quat)
        scene.add_state(time=t, body_states=[state], scalar_values={"energy": [z]})

    return scene


def test_merge_concatenates_batches(tmp_path):
    scene_a = build_scene(batch_size=1)
    scene_b = build_scene(batch_size=2)
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)

    merged = merge_simulation_files([path_a, path_b])

    assert merged["model"]["simBatches"] == 3
    assert len(merged["states"]) == 3  # matches file a's (reference) timeline
    for state in merged["states"]:
        box = state["bodies"][0]
        assert len(box["bodyTransform"]) == 3
        assert len(box["velocity"]) == 3
        assert len(state["energy"]) == 3


def test_merge_three_files_concatenates_batches_in_order(tmp_path):
    """3+ input files: batches must be concatenated in input order, with each
    file's rows landing at the correct offset (sum of preceding batch sizes)."""
    scene_a = build_scene(batch_size=1)
    scene_b = build_scene(batch_size=2)
    scene_c = build_scene(batch_size=3)
    path_a, path_b, path_c = (tmp_path / f"{n}.json" for n in "abc")
    scene_a.save(path_a)
    scene_b.save(path_b)
    scene_c.save(path_c)

    merged = merge_simulation_files([path_a, path_b, path_c])

    assert merged["model"]["simBatches"] == 6
    assert merged["model"]["batchNames"] == [
        "a",
        "b[0]",
        "b[1]",
        "c[0]",
        "c[1]",
        "c[2]",
    ]
    assert len(merged["states"]) == 3  # matches file a's (reference) timeline
    for state in merged["states"]:
        box = state["bodies"][0]
        assert len(box["bodyTransform"]) == 6
        assert len(box["velocity"]) == 6
        assert len(state["energy"]) == 6
    # Terrain batches are concatenated in the same file order/offsets as bodies.
    height = _terrain_rows(merged, "heightData")
    assert len(height) == 6


def test_merge_resamples_onto_first_file_timeline(tmp_path):
    # Reference file: 3 states at coarse dt.
    ref = build_custom_scene(times=[0.0, 0.1, 0.2], zs=[0.0, 1.0, 2.0], dt=0.1)
    # Other file: finer dt, distinguishable z per sample.
    other = build_custom_scene(
        times=[0.0, 0.05, 0.1, 0.15, 0.2], zs=[10.0, 11.0, 12.0, 13.0, 14.0], dt=0.05
    )
    path_ref, path_other = tmp_path / "ref.json", tmp_path / "other.json"
    ref.save(path_ref)
    other.save(path_other)

    merged = merge_simulation_files([path_ref, path_other])

    assert [s["time"] for s in merged["states"]] == [0.0, 0.1, 0.2]
    # batch 0 = ref, batch 1 = other (nearest-neighbor resampled)
    z_ref = [s["bodies"][0]["bodyTransform"][0][2] for s in merged["states"]]
    z_other = [s["bodies"][0]["bodyTransform"][1][2] for s in merged["states"]]
    assert z_ref == [0.0, 1.0, 2.0]
    assert z_other == [10.0, 12.0, 14.0]


def test_merge_columnar_files_without_expanding_per_frame_states(monkeypatch, tmp_path):
    ref = build_custom_scene(times=[0.0, 0.1, 0.2], zs=[0.0, 1.0, 2.0])
    other = build_custom_scene(
        times=[0.0, 0.05, 0.1, 0.15, 0.2], zs=[10.0, 11.0, 12.0, 13.0, 14.0], dt=0.05
    )
    path_ref, path_other = tmp_path / "ref.json", tmp_path / "other.json"
    ref.save(path_ref)
    other.save(path_other)

    original_expand = merge_module.expand_columnar_states
    calls = []

    def spy(*args, **kwargs):
        calls.append(args)
        return original_expand(*args, **kwargs)

    monkeypatch.setattr(merge_module, "expand_columnar_states", spy)
    merged = merge_simulation_files([path_ref, path_other], columnar_output=True)
    assert not calls
    assert is_columnar(merged["states"])

    states = original_expand(merged["states"], merged["model"]["simBatches"])
    assert [s["time"] for s in states] == [0.0, 0.1, 0.2]
    transforms = [blob_floats(s["bodies"][0]["bodyTransform"]) for s in states]
    assert [row[2] for row in transforms] == [0.0, 1.0, 2.0]
    assert [row[9] for row in transforms] == [10.0, 12.0, 14.0]


def build_grouped_name_scene(
    times: list[float], zs: list[float], dt: float = 0.1
) -> SimulationScene:
    """A single-batch scene with two bodies ("Box", "Box2") that move rigidly
    together, authored with one grouped-name state per frame instead of one
    state per body."""
    scene = SimulationScene(batch_size=1, scalar_names=["energy"], dt=dt)

    resolution = 4
    heights = torch.zeros(resolution, resolution)
    normals = torch.zeros(3, resolution, resolution)
    normals[2] = 1.0
    scene.create_terrain(
        heightmap=heights, normals=normals, x_lim=(-5, 5), y_lim=(-5, 5)
    )
    scene.create_body(
        body_name="Box", shape_type=BodyShapeType.BOX, hx=0.5, hy=0.5, hz=0.5
    )
    scene.create_body(
        body_name="Box2", shape_type=BodyShapeType.BOX, hx=0.5, hy=0.5, hz=0.5
    )

    for t, z in zip(times, zs):
        pos = torch.tensor([[0.0, 0.0, z]])
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        state = SimViewBodyState(["Box", "Box2"], pos, quat)
        scene.add_state(time=t, body_states=[state], scalar_values={"energy": [z]})

    return scene


def test_merge_resolves_grouped_body_names(tmp_path):
    """Merge must be able to look up bodies whose state entries were authored
    with a grouped (list) name, expanding back to one entry per model body."""
    scene_a = build_grouped_name_scene(times=[0.0, 0.1], zs=[0.0, 1.0])
    scene_b = build_grouped_name_scene(times=[0.0, 0.1], zs=[10.0, 11.0])
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)

    merged = merge_simulation_files([path_a, path_b])

    assert merged["model"]["simBatches"] == 2
    for state in merged["states"]:
        names = [b["name"] for b in state["bodies"]]
        assert names == ["Box", "Box2"]
        for body in state["bodies"]:
            assert len(body["bodyTransform"]) == 2


def build_rigid_child_scene(
    times: list[float], zs: list[float], dt: float = 0.1
) -> SimulationScene:
    """A single-batch scene with a "Box" chassis (moves per-frame, absolute)
    plus a "wheel" rigidly attached to it (constant local_transform, never
    given add_state data)."""
    scene = SimulationScene(batch_size=1, scalar_names=["energy"], dt=dt)

    resolution = 4
    heights = torch.zeros(resolution, resolution)
    normals = torch.zeros(3, resolution, resolution)
    normals[2] = 1.0
    scene.create_terrain(
        heightmap=heights, normals=normals, x_lim=(-5, 5), y_lim=(-5, 5)
    )
    scene.create_body(
        body_name="Box", shape_type=BodyShapeType.BOX, hx=0.5, hy=0.5, hz=0.5
    )
    scene.create_body(
        body_name="wheel",
        shape_type=BodyShapeType.CYLINDER,
        radius=0.1,
        height=0.05,
        parent="Box",
        local_transform=[0.4, 0.52, 0.0, 1.0, 0.0, 0.0, 0.0],
    )

    for t, z in zip(times, zs):
        pos = torch.tensor([[0.0, 0.0, z]])
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        state = SimViewBodyState("Box", pos, quat)
        scene.add_state(time=t, body_states=[state], scalar_values={"energy": [z]})

    return scene


def test_merge_skips_purely_rigid_body_in_states(tmp_path):
    scene_a = build_rigid_child_scene(times=[0.0, 0.1], zs=[0.0, 1.0])
    scene_b = build_rigid_child_scene(times=[0.0, 0.1], zs=[10.0, 11.0])
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)

    merged = merge_simulation_files([path_a, path_b])

    # model.bodies still carries the rigid body's definition (parent/localTransform).
    merged_bodies_by_name = {b["name"]: b for b in merged["model"]["bodies"]}
    assert merged_bodies_by_name["wheel"]["parent"] == "Box"
    assert merged_bodies_by_name["wheel"]["localTransform"] == [
        0.4,
        0.52,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
    ]
    # ...but every merged state excludes it -- no "missing body" error, and
    # the merged output stays just as compact as the inputs.
    for state in merged["states"]:
        names = [b["name"] for b in state["bodies"]]
        assert names == ["Box"]


def test_merge_mismatched_local_transform_raises(tmp_path):
    scene_a = build_rigid_child_scene(times=[0.0], zs=[0.0])
    scene_b = build_rigid_child_scene(times=[0.0], zs=[0.0])
    scene_b.model.bodies["wheel"].local_transform = [0.4, 0.52, 0.0, 0.0, 1.0, 0.0, 0.0]
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)

    with pytest.raises(ValueError, match="defines different bodies"):
        merge_simulation_files([path_a, path_b])


def test_merge_requires_at_least_two_files(tmp_path):
    scene = build_scene(batch_size=1)
    path = tmp_path / "a.json"
    scene.save(path)
    with pytest.raises(ValueError, match="at least 2 files"):
        merge_simulation_files([path])


def test_merge_mismatched_bodies_raises(tmp_path):
    scene_a = build_scene(batch_size=1)
    scene_b = build_custom_scene(times=[0.0, 0.1, 0.2], zs=[0.0, 1.0, 2.0])
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)

    with pytest.raises(ValueError, match="different bodies"):
        merge_simulation_files([path_a, path_b])


def test_merge_mismatched_terrain_dims_raises(tmp_path):
    scene_a = build_scene(batch_size=1)
    path_a = tmp_path / "a.json"
    scene_a.save(path_a)

    data = json.loads(path_a.read_text())
    data["model"]["terrain"]["dimensions"]["resolutionX"] = 999
    path_b = tmp_path / "b.json"
    path_b.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="terrain dimensions"):
        merge_simulation_files([path_a, path_b])


def test_merge_mismatched_scalar_names_raises(tmp_path):
    scene_a = build_scene(batch_size=1)
    path_a = tmp_path / "a.json"
    # Legacy layout: this test rewrites per-frame scalar keys by hand.
    scene_a.save(path_a, columnar=False)

    data = json.loads(path_a.read_text())
    data["model"]["scalarNames"] = ["other_scalar"]
    for state in data["states"]:
        state["other_scalar"] = state.pop("energy")
    path_b = tmp_path / "b.json"
    path_b.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="scalarNames"):
        merge_simulation_files([path_a, path_b])


def test_merge_missing_model_bodies_raises_clear_error(tmp_path):
    scene_a = build_scene(batch_size=1)
    path_a = tmp_path / "a.json"
    scene_a.save(path_a)

    data = json.loads(path_a.read_text())
    del data["model"]["bodies"]
    path_b = tmp_path / "malformed.json"
    path_b.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=r"'malformed\.json'.*'model\.bodies'"):
        merge_simulation_files([path_a, path_b])


def test_merge_missing_terrain_raises_clear_error(tmp_path):
    scene_a = build_scene(batch_size=1)
    path_a = tmp_path / "a.json"
    scene_a.save(path_a)

    data = json.loads(path_a.read_text())
    del data["model"]["terrain"]
    path_b = tmp_path / "no_terrain.json"
    path_b.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=r"'no_terrain\.json'.*'model\.terrain'"):
        merge_simulation_files([path_a, path_b])


def test_merge_wrong_type_field_raises_clear_error(tmp_path):
    scene_a = build_scene(batch_size=1)
    path_a = tmp_path / "a.json"
    scene_a.save(path_a)

    data = json.loads(path_a.read_text())
    data["model"]["bodies"] = "not-a-list"
    path_b = tmp_path / "bad_type.json"
    path_b.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=r"'bad_type\.json'.*'model\.bodies'.*str"):
        merge_simulation_files([path_a, path_b])


def test_merge_missing_states_raises_clear_error(tmp_path):
    scene_a = build_scene(batch_size=1)
    path_a = tmp_path / "a.json"
    scene_a.save(path_a)

    data = json.loads(path_a.read_text())
    del data["states"]
    path_b = tmp_path / "no_states.json"
    path_b.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=r"'no_states\.json'.*'states'"):
        merge_simulation_files([path_a, path_b])


def test_merge_empty_states_raises_clear_error(tmp_path):
    scene_a = build_scene(batch_size=1)
    path_a = tmp_path / "a.json"
    scene_a.save(path_a)

    data = json.loads(path_a.read_text())
    data["states"] = []
    path_b = tmp_path / "empty_states.json"
    path_b.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=r"no states"):
        merge_simulation_files([path_a, path_b])


def test_merge_mixed_binary_and_plain_state_fields(tmp_path):
    """B5: one file's per-body state fields are __b64__-encoded, the other's
    are plain JSON lists. Both must merge correctly regardless of order."""
    torch.manual_seed(0)
    T, B = 3, 1
    pos = torch.randn(T, B, 3)
    quat = torch.randn(T, B, 4)
    quat = quat / quat.norm(dim=-1, keepdim=True)

    def build(tag, binary):
        scene = SimulationScene(batch_size=B, scalar_names=[], dt=0.1)
        resolution = 4
        heights = torch.zeros(resolution, resolution)
        normals = torch.zeros(3, resolution, resolution)
        normals[2] = 1.0
        scene.create_terrain(
            heightmap=heights, normals=normals, x_lim=(-5, 5), y_lim=(-5, 5)
        )
        scene.create_body(
            body_name="Box", shape_type=BodyShapeType.BOX, hx=0.5, hy=0.5, hz=0.5
        )
        scene.add_trajectory(
            [0.0, 0.1, 0.2], [BodyTrajectory("Box", pos + tag, quat)], binary=binary
        )
        path = tmp_path / f"{tag}_{binary}.json"
        scene.save(path, columnar=False)
        return path

    path_bin = build(0.0, binary=True)
    path_plain = build(1.0, binary=False)

    # Sanity check the fixtures actually use different encodings on disk
    # (a per-frame distinction, so these are saved in the legacy layout).
    bin_data = json.loads(path_bin.read_text())
    plain_data = json.loads(path_plain.read_text())
    assert isinstance(bin_data["states"][0]["bodies"][0]["bodyTransform"], str)
    assert isinstance(plain_data["states"][0]["bodies"][0]["bodyTransform"], list)

    for first, second in [(path_bin, path_plain), (path_plain, path_bin)]:
        merged = merge_simulation_files([first, second])
        assert merged["model"]["simBatches"] == 2
        transform = merged["states"][0]["bodies"][0]["bodyTransform"]
        assert isinstance(transform, list) and len(transform) == 2
        for row in transform:
            assert isinstance(row, list) and len(row) == 7


def test_merge_gzipped_and_plain_file(tmp_path):
    """Gameplan item 16: merge.py must transparently decompress a gzip-compressed
    input alongside a plain-JSON one."""
    scene_a = build_scene(batch_size=1)
    scene_b = build_scene(batch_size=2)
    path_a = tmp_path / "a.json.gz"
    path_b = tmp_path / "b.json"
    scene_a.save(path_a, compress=True)
    scene_b.save(path_b)

    with open(path_a, "rb") as f:
        assert f.read(2) == b"\x1f\x8b"  # sanity check: actually gzipped

    merged = merge_simulation_files([path_a, path_b])

    assert merged["model"]["simBatches"] == 3
    assert len(merged["states"]) == 3
    for state in merged["states"]:
        box = state["bodies"][0]
        assert len(box["bodyTransform"]) == 3


def test_merge_mixed_binary_and_plain_terrain_data(tmp_path):
    """B5 (terrain variant): one file's terrain heightData/normals are
    __b64__-encoded, the other's are plain JSON lists. Use batch_size=1 so
    each file contributes exactly one (unambiguous) row, independent of the
    singleton-broadcast branch in `_expand_batched`."""
    batch_size = 1
    scene_a = build_scene(batch_size=batch_size)
    path_a = tmp_path / "a.json"
    scene_a.save(path_a)

    data_a = json.loads(path_a.read_text())
    terrain_a = data_a["model"]["terrain"]
    assert isinstance(terrain_a["heightData"], str)  # b64-encoded by default
    expected_row = _decode_blob_per_batch(terrain_a["heightData"], batch_size)[0]

    # Build a second file identical except terrain data is plain JSON lists
    # (one entry per batch, matching what merge.py expects for plain lists).
    data_b = json.loads(json.dumps(data_a))
    terrain_b = data_b["model"]["terrain"]
    terrain_b["heightData"] = _decode_blob_per_batch(
        terrain_b["heightData"], batch_size
    )
    terrain_b["normals"] = _decode_blob_per_batch(terrain_b["normals"], batch_size)
    path_b = tmp_path / "b.json"
    path_b.write_text(json.dumps(data_b))

    merged = merge_simulation_files([path_a, path_b])
    height = _terrain_rows(merged, "heightData")
    normals = _terrain_rows(merged, "normals", vec3=True)
    # One row per merged batch (2 total), whatever each input's encoding.
    assert isinstance(height, list) and len(height) == 2
    assert all(isinstance(row, list) for row in height)
    assert isinstance(normals, list) and len(normals) == 2

    # File A (binary) and file B (plain, same content) should round-trip
    # identically -- this is the crash/corruption this test guards against.
    assert height[0] == pytest.approx(expected_row)
    assert height[1] == pytest.approx(expected_row)


def test_merge_binary_normals_grouped_into_vec3_per_batch(tmp_path):
    """Regression test: `_decode_per_batch` used to treat normals like a
    per-vertex scalar field (heightData/a named property's data), decoding
    each merged batch's b64 blob into one long flat float list instead of
    grouping it into width-3 [x, y, z] vectors. On the JS side that flat
    per-batch list is indistinguishable from a single unbatched list of
    vectors (Terrain.js's #normalizeVectorField), which crashed
    #createNormalVectors with "undefined is not iterable" past the first
    `batch_size` vertices. Use per-vertex, per-batch-distinct values so a
    wrong reshape shows up as scrambled values, not just a wrong length."""
    resolution = 2
    num_vertices = resolution * resolution

    def build(batch_size: int, batch_offset: float) -> SimulationScene:
        scene = SimulationScene(batch_size=batch_size, scalar_names=[], dt=0.1)
        # Per-batch varying heightmap forces isSingleton=False, matching the
        # non-singleton terrains that triggered the original bug.
        heightmap = torch.stack(
            [torch.full((resolution, resolution), float(b)) for b in range(batch_size)]
        )
        normals = torch.zeros(batch_size, 3, resolution, resolution)
        for b in range(batch_size):
            for v in range(num_vertices):
                row, col = divmod(v, resolution)
                # x-channel encodes the vertex index, y-channel encodes a
                # value unique to this (file, batch) -- a wrong reshape (e.g.
                # mixing the batch dim into the vertex dim) scrambles these.
                normals[b, 0, row, col] = v
                normals[b, 1, row, col] = batch_offset + b
            normals[b, 2] = 1.0
        scene.create_terrain(
            heightmap=heightmap, normals=normals, x_lim=(-2, 2), y_lim=(-2, 2)
        )
        scene.create_body(
            body_name="Box", shape_type=BodyShapeType.BOX, hx=0.5, hy=0.5, hz=0.5
        )
        pos = torch.tensor([[0.0, 0.0, 0.0]] * batch_size)
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * batch_size)
        scene.add_state(time=0.0, body_states=[SimViewBodyState("Box", pos, quat)])
        return scene

    scene_a = build(batch_size=2, batch_offset=0.0)
    scene_b = build(batch_size=2, batch_offset=10.0)
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)

    data_a = json.loads(path_a.read_text())
    assert data_a["model"]["terrain"]["isSingleton"] is False
    assert isinstance(data_a["model"]["terrain"]["normals"], str)  # b64 by default

    merged = merge_simulation_files([path_a, path_b])
    normals = _terrain_rows(merged, "normals", vec3=True)

    assert merged["model"]["simBatches"] == 4
    assert isinstance(normals, list) and len(normals) == 4
    for batch_idx, batch_offset in enumerate([0.0, 0.0, 10.0, 10.0]):
        batch_normals = normals[batch_idx]
        assert len(batch_normals) == num_vertices
        for v in range(num_vertices):
            vertex_normal = batch_normals[v]
            assert len(vertex_normal) == 3
            assert vertex_normal[0] == pytest.approx(v)
            assert vertex_normal[1] == pytest.approx(batch_offset + batch_idx % 2)
            assert vertex_normal[2] == pytest.approx(1.0)


def _tile_blob(value: str, copies: int) -> str:
    """Re-encode a __b64__ blob with its payload repeated `copies` times, to
    forge the legacy broadcast-singleton on-disk layout (files written before
    shared terrain data was deduplicated)."""
    flat = _decode_blob(value) * copies
    return "__b64__" + base64.b64encode(struct.pack(f"<{len(flat)}f", *flat)).decode()


def test_merge_terrain_legacy_broadcast_singleton(tmp_path):
    """Files written before shared (singleton) terrain was deduplicated hold
    batch_size identical copies of every field with isSingleton=True. Merge
    must recognize them as batch_size rows (not one giant shared row) and not
    re-broadcast. Cover both b64 and plain-list encoding of that shape."""
    resolution = 4
    row_width = resolution * resolution

    scene_a = build_scene(batch_size=1)
    path_a = tmp_path / "a.json"
    scene_a.save(path_a)
    expected_row = _decode_blob_per_batch(
        json.loads(path_a.read_text())["model"]["terrain"]["heightData"], 1
    )[0]

    # Forge the legacy layout: take a modern (single-copy) singleton file and
    # tile every terrain blob out to 2 identical copies.
    scene_b = build_scene(batch_size=2)
    path_b_bin = tmp_path / "b_bin.json"
    scene_b.save(path_b_bin)
    data_b_bin = json.loads(path_b_bin.read_text())
    terrain_b_bin = data_b_bin["model"]["terrain"]
    assert terrain_b_bin["isSingleton"] is True
    terrain_b_bin["heightData"] = _tile_blob(terrain_b_bin["heightData"], 2)
    terrain_b_bin["normals"] = _tile_blob(terrain_b_bin["normals"], 2)
    for prop in terrain_b_bin["properties"].values():
        prop["data"] = _tile_blob(prop["data"], 2)
    assert len(_decode_blob(terrain_b_bin["heightData"])) == 2 * row_width
    path_b_bin.write_text(json.dumps(data_b_bin))

    # Same shape, but re-saved with plain-list encoding instead of b64.
    data_b_plain = json.loads(json.dumps(data_b_bin))
    terrain_b_plain = data_b_plain["model"]["terrain"]
    terrain_b_plain["heightData"] = _decode_blob_per_batch(
        terrain_b_plain["heightData"], 2
    )
    terrain_b_plain["normals"] = _decode_blob_per_batch(terrain_b_plain["normals"], 2)
    path_b_plain = tmp_path / "b_plain.json"
    path_b_plain.write_text(json.dumps(data_b_plain))

    for path_b in (path_b_bin, path_b_plain):
        merged = merge_simulation_files([path_a, path_b])
        assert merged["model"]["simBatches"] == 3
        height = _terrain_rows(merged, "heightData")
        assert len(height) == 3
        for row in height:
            assert len(row) == row_width
        assert height[0] == pytest.approx(expected_row)
        assert height[1] == pytest.approx(expected_row)
        assert height[2] == pytest.approx(expected_row)


def test_merge_terrain_deduplicated_singleton(tmp_path):
    """A modern singleton file ships exactly one shared copy of each terrain
    field; merge must replicate that row out to the file's batch count."""
    resolution = 4
    row_width = resolution * resolution

    scene_a = build_scene(batch_size=1)
    path_a = tmp_path / "a.json"
    scene_a.save(path_a)
    expected_row = _decode_blob_per_batch(
        json.loads(path_a.read_text())["model"]["terrain"]["heightData"], 1
    )[0]

    scene_b = build_scene(batch_size=2)
    path_b = tmp_path / "b.json"
    scene_b.save(path_b)
    terrain_b = json.loads(path_b.read_text())["model"]["terrain"]
    assert terrain_b["isSingleton"] is True
    # One shared copy on disk, not batch_size copies.
    assert len(_decode_blob(terrain_b["heightData"])) == row_width

    merged = merge_simulation_files([path_a, path_b])

    assert merged["model"]["simBatches"] == 3
    # Every input shares one terrain, so the merge keeps a single shared row
    # (as a blob) instead of writing it once per merged batch.
    assert merged["model"]["terrain"]["isSingleton"] is True
    assert len(_decode_blob(merged["model"]["terrain"]["heightData"])) == row_width
    height = _terrain_rows(merged, "heightData")
    assert len(height) == 3
    for row in height:
        assert row == pytest.approx(expected_row)
    normals = _terrain_rows(merged, "normals", vec3=True)
    assert len(normals) == 3
    for batch in normals:
        assert len(batch) == row_width  # grouped into per-vertex vec3s
        assert all(len(vec) == 3 for vec in batch)
    friction = _terrain_rows(merged, "friction")
    assert len(friction) == 3
    assert all(len(row) == row_width for row in friction)


def _build_embedding_scene(batch_size: int, k: int, fill: float) -> SimulationScene:
    """A scene whose terrain carries a K-wide per-cell embedding map filled
    with `fill` (distinguishable per file in the merged output)."""
    scene = build_scene(batch_size=batch_size)
    scene.model.terrain = (
        None  # replace build_scene's terrain with one that has an embedding
    )
    resolution = 4
    heights = torch.zeros(resolution, resolution)
    friction = torch.full((resolution, resolution), 0.5)
    stiffness = torch.full((resolution, resolution), 250000.0)
    scene.create_terrain(
        heightmap=heights,
        x_lim=(-5, 5),
        y_lim=(-5, 5),
        properties={"friction": friction, "stiffness": stiffness},
        embedding_map=torch.full((k, resolution, resolution), fill),
    )
    return scene


def test_merge_concatenates_embedding_data(tmp_path):
    resolution = 4
    k = 2
    scene_a = _build_embedding_scene(batch_size=1, k=k, fill=1.0)
    scene_b = _build_embedding_scene(batch_size=1, k=k, fill=2.0)
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)

    merged = merge_simulation_files([path_a, path_b])

    embedding = merged["model"]["terrain"]["embeddingData"]
    flat = _decode_blob(embedding)
    per_batch = resolution * resolution * k
    assert len(flat) == 2 * per_batch
    assert all(v == pytest.approx(1.0) for v in flat[:per_batch])
    assert all(v == pytest.approx(2.0) for v in flat[per_batch:])


def test_merge_drops_embedding_when_not_in_all_files(tmp_path, caplog):
    scene_a = _build_embedding_scene(batch_size=1, k=2, fill=1.0)
    scene_b = build_scene(batch_size=1)  # no embedding
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)

    with caplog.at_level("WARNING", logger="simview.merge"):
        merged = merge_simulation_files([path_a, path_b])

    assert "embeddingData" not in merged["model"]["terrain"]
    assert any("embeddingData" in r.message for r in caplog.records)


def test_merge_drops_embedding_on_width_mismatch(tmp_path, caplog):
    scene_a = _build_embedding_scene(batch_size=1, k=2, fill=1.0)
    scene_b = _build_embedding_scene(batch_size=1, k=3, fill=2.0)
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)

    with caplog.at_level("WARNING", logger="simview.merge"):
        merged = merge_simulation_files([path_a, path_b])

    assert "embeddingData" not in merged["model"]["terrain"]
    assert any("widths differ" in r.message for r in caplog.records)


def test_merge_carries_metadata_per_source(tmp_path):
    scene_a = build_scene(batch_size=1)
    scene_a.model.metadata = {"engine": "real", "run": 1}
    scene_b = build_scene(batch_size=1)  # no metadata
    scene_c = build_scene(batch_size=1)
    scene_c.model.metadata = {"engine": "sim"}
    path_a, path_b, path_c = (tmp_path / f"{n}.json" for n in "abc")
    scene_a.save(path_a)
    scene_b.save(path_b)
    scene_c.save(path_c)

    merged = merge_simulation_files([path_a, path_b, path_c])

    assert merged["model"]["metadata"] == {
        "sources": {"a.json": {"engine": "real", "run": 1}, "c.json": {"engine": "sim"}}
    }


def test_merge_no_metadata_key_when_no_source_has_any(tmp_path):
    scene_a = build_scene(batch_size=1)
    scene_b = build_scene(batch_size=1)
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)

    merged = merge_simulation_files([path_a, path_b])

    assert "metadata" not in merged["model"]


def test_merge_mismatched_terrain_xy_bounds_raises(tmp_path):
    """Same grid resolution/size but a different origin must be rejected --
    it would merge into spatially misaligned batches otherwise."""
    scene_a = build_scene(batch_size=1)
    path_a = tmp_path / "a.json"
    scene_a.save(path_a)

    data = json.loads(path_a.read_text())
    data["model"]["terrain"]["bounds"]["minX"] += 3.0
    data["model"]["terrain"]["bounds"]["maxX"] += 3.0
    path_b = tmp_path / "b.json"
    path_b.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="x/y bounds"):
        merge_simulation_files([path_a, path_b])


def build_distinguishable_scene(
    batch_size: int, offset: float, batch_names: list[str] | None = None
) -> SimulationScene:
    """A multi-batch scene where every per-batch field encodes its batch index:
    batch b sits at z=offset+b, has energy offset+b, terrain height offset+b and
    friction offset+b. That makes it visible in the merged output *which* source
    batch each merged batch came from, not just how many survived."""
    scene = SimulationScene(
        batch_size=batch_size,
        scalar_names=["energy"],
        dt=0.1,
        batch_names=batch_names,
    )

    resolution = 4
    per_batch = torch.tensor([offset + b for b in range(batch_size)])
    heights = per_batch.view(batch_size, 1, 1).expand(
        batch_size, resolution, resolution
    )
    normals = torch.zeros(batch_size, 3, resolution, resolution)
    normals[:, 2] = 1.0
    scene.create_terrain(
        heightmap=heights.clone(),
        normals=normals,
        x_lim=(-5, 5),
        y_lim=(-5, 5),
        properties={"friction": heights.clone()},
    )
    scene.create_body(
        body_name="Box",
        shape_type=BodyShapeType.BOX,
        available_attributes=["velocity"],
        hx=0.5,
        hy=0.5,
        hz=0.5,
    )

    for t in range(3):
        pos = torch.stack(
            [torch.zeros(batch_size), torch.zeros(batch_size), per_batch], dim=1
        )
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * batch_size)
        vel = per_batch.view(batch_size, 1).expand(batch_size, 3).clone()
        state = SimViewBodyState("Box", pos, quat, {"velocity": vel})
        scene.add_state(
            time=t * 0.1,
            body_states=[state],
            scalar_values={"energy": per_batch.tolist()},
        )

    return scene


def _merged_zs(merged: dict) -> list[float]:
    return [row[2] for row in merged["states"][0]["bodies"][0]["bodyTransform"]]


def test_merge_selects_subset_of_each_files_batches(tmp_path):
    """The headline case: a ground truth shared by several files is merged once,
    and only the method batch is taken out of each of the others."""
    gt = build_distinguishable_scene(batch_size=1, offset=0.0)
    run_a = build_distinguishable_scene(batch_size=2, offset=10.0)
    run_b = build_distinguishable_scene(batch_size=3, offset=20.0)
    path_gt, path_a, path_b = (tmp_path / f"{n}.json" for n in ("gt", "a", "b"))
    gt.save(path_gt)
    run_a.save(path_a)
    run_b.save(path_b)

    merged = merge_simulation_files([path_gt, path_a, path_b], [None, "1", "2"])

    assert merged["model"]["simBatches"] == 3
    # Suffixes are the source file's own batch indices, so a selected batch
    # stays traceable back to the file it was taken from.
    assert merged["model"]["batchNames"] == ["gt", "a[1]", "b[2]"]
    assert _merged_zs(merged) == [0.0, 11.0, 22.0]
    for state in merged["states"]:
        box = state["bodies"][0]
        assert [row[0] for row in box["velocity"]] == [0.0, 11.0, 22.0]
        assert state["energy"] == [0.0, 11.0, 22.0]
    # Terrain rows follow the same selection as the body/scalar rows.
    height = _terrain_rows(merged, "heightData")
    assert [row[0] for row in height] == [0.0, 11.0, 22.0]
    friction = _terrain_rows(merged, "friction")
    assert [row[0] for row in friction] == [0.0, 11.0, 22.0]
    assert len(_terrain_rows(merged, "normals", vec3=True)) == 3
    assert (
        len(_terrain_rows(merged, "normals", vec3=True)[0]) == 16
    )  # (vectors, not floats)


def test_merge_selection_accepts_ranges_negative_indices_and_names(tmp_path):
    gt = build_distinguishable_scene(batch_size=1, offset=0.0)
    run = build_distinguishable_scene(
        batch_size=4, offset=10.0, batch_names=["p", "q", "r", "s"]
    )
    path_gt, path_run = tmp_path / "gt.json", tmp_path / "run.json"
    gt.save(path_gt)
    run.save(path_run)

    assert _merged_zs(merge_simulation_files([path_gt, path_run], [None, "1-2"])) == [
        0.0,
        11.0,
        12.0,
    ]
    assert _merged_zs(merge_simulation_files([path_gt, path_run], [None, "-1"])) == [
        0.0,
        13.0,
    ]
    assert _merged_zs(merge_simulation_files([path_gt, path_run], [None, "r"])) == [
        0.0,
        12.0,
    ]
    # Explicit index sequences work too, and the selected order is the merged order.
    assert _merged_zs(merge_simulation_files([path_gt, path_run], [None, [3, 0]])) == [
        0.0,
        13.0,
        10.0,
    ]


def test_merge_selection_subsets_a_single_file(tmp_path):
    """One file plus a selection is a valid merge input: it's the same
    operation, minus the concatenation."""
    run = build_distinguishable_scene(batch_size=3, offset=10.0)
    path = tmp_path / "run.json"
    run.save(path)

    merged = merge_simulation_files([path], ["0,2"])

    assert merged["model"]["simBatches"] == 2
    assert merged["model"]["batchNames"] == ["run[0]", "run[2]"]
    assert _merged_zs(merged) == [10.0, 12.0]
    assert len(_terrain_rows(merged, "heightData")) == 2


def test_merge_selection_keeps_shared_terrain_and_static_objects_aligned(tmp_path):
    """A singleton (shared) terrain is broadcast per batch before selection, so
    subsetting must not change the row count it contributes."""
    scene_a = build_scene(batch_size=1)
    scene_b = build_scene(batch_size=3)
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)

    merged = merge_simulation_files([path_a, path_b], [None, "1"])

    assert merged["model"]["simBatches"] == 2
    assert len(_terrain_rows(merged, "heightData")) == 2
    assert len(_terrain_rows(merged, "normals", vec3=True)) == 2
    for state in merged["states"]:
        assert len(state["bodies"][0]["bodyTransform"]) == 2
        assert len(state["energy"]) == 2


def test_merge_selection_errors(tmp_path):
    gt = build_distinguishable_scene(batch_size=1, offset=0.0)
    run = build_distinguishable_scene(batch_size=2, offset=10.0)
    path_gt, path_run = tmp_path / "gt.json", tmp_path / "run.json"
    gt.save(path_gt)
    run.save(path_run)

    with pytest.raises(ValueError, match="out of range"):
        merge_simulation_files([path_gt, path_run], [None, "5"])
    with pytest.raises(ValueError, match="out of range"):
        merge_simulation_files([path_gt, path_run], [None, "-3"])
    with pytest.raises(ValueError, match="selected more than once"):
        merge_simulation_files([path_gt, path_run], [None, "1,1"])
    with pytest.raises(ValueError, match="ends before it starts"):
        merge_simulation_files([path_gt, path_run], [None, "1-0"])
    with pytest.raises(ValueError, match="declares no 'batchNames'"):
        merge_simulation_files([path_gt, path_run], [None, "nope"])
    with pytest.raises(ValueError, match="empty entry"):
        merge_simulation_files([path_gt, path_run], [None, "0,"])
    with pytest.raises(ValueError, match="must be parallel"):
        merge_simulation_files([path_gt, path_run], ["0"])


def test_merge_selection_error_lists_available_batch_names(tmp_path):
    gt = build_distinguishable_scene(batch_size=1, offset=0.0)
    run = build_distinguishable_scene(
        batch_size=2, offset=10.0, batch_names=["gt", "ours"]
    )
    path_gt, path_run = tmp_path / "gt.json", tmp_path / "run.json"
    gt.save(path_gt)
    run.save(path_run)

    with pytest.raises(ValueError, match=r"batch names \(gt, ours\)"):
        merge_simulation_files([path_gt, path_run], [None, "theirs"])


def test_merge_selection_carries_terrain_embedding(tmp_path):
    """embeddingData is merged from its own decode path, so it needs the same
    selection applied as heightData."""
    scenes = []
    for offset in (0.0, 10.0):
        scene = SimulationScene(batch_size=2, scalar_names=["energy"], dt=0.1)
        resolution = 4
        per_batch = torch.tensor([offset, offset + 1.0])
        heights = per_batch.view(2, 1, 1).expand(2, resolution, resolution)
        normals = torch.zeros(2, 3, resolution, resolution)
        normals[:, 2] = 1.0
        embedding = per_batch.view(2, 1, 1, 1).expand(2, 3, resolution, resolution)
        scene.create_terrain(
            heightmap=heights.clone(),
            normals=normals,
            x_lim=(-5, 5),
            y_lim=(-5, 5),
            embedding_map=embedding.clone(),
        )
        scene.create_body(
            body_name="Box", shape_type=BodyShapeType.BOX, hx=0.5, hy=0.5, hz=0.5
        )
        pos = torch.zeros(2, 3)
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2)
        scene.add_state(
            time=0.0,
            body_states=[SimViewBodyState("Box", pos, quat)],
            scalar_values={"energy": [0.0, 0.0]},
        )
        scenes.append(scene)
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scenes[0].save(path_a)
    scenes[1].save(path_b)

    merged = merge_simulation_files([path_a, path_b], ["1", "0"])

    flat = _decode_blob(merged["model"]["terrain"]["embeddingData"])
    per_batch_rows = [flat[: len(flat) // 2], flat[len(flat) // 2 :]]
    assert {v for v in per_batch_rows[0]} == {1.0}
    assert {v for v in per_batch_rows[1]} == {10.0}


# --- Regressions ---------------------------------------------------------------


def _save_json(scene, path, edit=None):
    scene.save(path)
    doc = json.loads(path.read_text())
    if edit:
        edit(doc)
    path.write_text(json.dumps(doc))


def test_merge_treats_a_null_property_bound_as_unknown(tmp_path):
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    _save_json(build_scene(1), path_a)

    def null_min(doc):
        doc["model"]["terrain"]["properties"]["friction"]["min"] = None

    _save_json(build_scene(1), path_b, null_min)

    friction = merge_simulation_files([path_a, path_b])["model"]["terrain"][
        "properties"
    ]["friction"]
    assert friction["min"] is None
    assert friction["max"] == pytest.approx(0.5)


def test_merge_singleton_vs_batched_static_object_raises(tmp_path):
    from simview.model import BodyShapeType, SimViewStaticObject

    scene_a, scene_b = build_scene(1), build_scene(1)
    scene_a.model.add_static_object(
        SimViewStaticObject.create_singleton(
            "Wall", BodyShapeType.BOX, hx=1, hy=1, hz=1
        )
    )
    scene_b.model.add_static_object(
        SimViewStaticObject.create_batched(
            "Wall", BodyShapeType.BOX, [{"hx": 1, "hy": 1, "hz": 1}]
        )
    )
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)
    with pytest.raises(ValueError, match="'Wall' is singleton in 'a.json'"):
        merge_simulation_files([path_a, path_b])


def test_merge_rejects_unsorted_state_times(tmp_path):
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    _save_json(build_scene(1), path_a)
    scene_b = build_custom_scene(times=[0.2, 0.0, 0.1], zs=[20.0, 0.0, 10.0])
    scene_b.save(path_b, columnar=False)
    with pytest.raises(ValueError, match="not non-decreasing"):
        merge_simulation_files([path_a, path_b])


def test_merge_accepts_a_flat_plain_height_grid(tmp_path):
    """json-format.md: 'a single flat array is also accepted and treated as
    one batch'; terrain queries already did, merge rejected it."""
    paths = [tmp_path / "a.json", tmp_path / "b.json"]

    def flatten(doc):
        doc["model"]["terrain"]["heightData"] = [0.0] * 16

    for path in paths:
        _save_json(build_scene(1), path, flatten)

    merged = merge_simulation_files(paths)
    assert _terrain_rows(merged, "heightData") == [[0.0] * 16, [0.0] * 16]


def test_merge_keeps_input_batch_names_and_first_viewer_defaults(tmp_path, caplog):
    scene_a = build_scene(2)
    scene_a.model.batch_names = ["gt", "sim"]
    scene_a.model.viewer_defaults = {"ui": {"trailsVisible": True}}
    scene_b = build_scene(1)
    scene_b.model.viewer_defaults = {"ui": {"trailsVisible": False}}
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)

    with caplog.at_level("WARNING", logger="simview.merge"):
        merged = merge_simulation_files([path_a, path_b], ["1", None])

    assert merged["model"]["batchNames"] == ["sim", "b"]
    assert merged["model"]["viewerDefaults"] == {"ui": {"trailsVisible": True}}
    assert "Ignoring viewerDefaults from 'b.json'" in caplog.text


def test_merge_keeps_visible_ranges_and_rejects_polylines(tmp_path):
    scene_a = build_scene(1)
    scene_a.model.bodies["Box"].visible_ranges = [[0.0, 0.1]]
    scene_a.model.add_static_object(
        SimViewStaticObject.create_singleton(
            "flag", BodyShapeType.BOX, hx=1, hy=1, hz=1, visible_ranges=[[0.1, 0.2]]
        )
    )
    scene_b = build_scene(1)
    scene_b.model.bodies["Box"].visible_ranges = [[0.0, 0.1]]
    scene_b.model.add_static_object(
        SimViewStaticObject.create_singleton(
            "flag", BodyShapeType.BOX, hx=1, hy=1, hz=1
        )
    )
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)
    merged = merge_simulation_files([path_a, path_b])
    assert merged["model"]["bodies"][0]["visibleRanges"] == [[0.0, 0.1]]
    assert merged["model"]["staticObjects"][0]["visibleRanges"] == [[0.1, 0.2]]

    scene_a.create_polyline("route", torch.zeros(2, 3))
    scene_a.save(path_a)
    with pytest.raises(ValueError, match="polylines"):
        merge_simulation_files([path_a, path_b])


def test_merge_rejects_polylines_in_a_later_file(tmp_path):
    scene_a, scene_b = build_scene(1), build_scene(1)
    scene_b.create_polyline("route", torch.zeros(2, 3))
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)
    with pytest.raises(ValueError, match="'b.json' has polylines"):
        merge_simulation_files([path_a, path_b])


def test_merge_treats_a_frame_without_contacts_as_empty(tmp_path):
    scene_a = build_scene(batch_size=2)
    scene_b = build_scene(batch_size=1)
    for scene in (scene_a, scene_b):
        for i, state in enumerate(scene.states):
            if i != 1:
                state["bodies"][0]["contacts"] = [[0]] * scene.model.batch_size
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)

    merged = merge_simulation_files([path_a, path_b], ["1", None])

    assert merged["states"][0]["bodies"][0]["contacts"] == [[0], [0]]
    assert merged["states"][1]["bodies"][0]["contacts"] == [[], []]


def test_merge_columnar_output_keeps_one_contacts_entry_per_frame(tmp_path):
    scene_a = build_scene(batch_size=2)
    scene_b = build_scene(batch_size=3)
    for tag, scene in ((10, scene_a), (20, scene_b)):
        for i, state in enumerate(scene.states):
            state["bodies"][0]["contacts"] = [
                [tag + i * 3 + b] for b in range(scene.model.batch_size)
            ]
    path_a, path_b = tmp_path / "a.json", tmp_path / "b.json"
    scene_a.save(path_a)
    scene_b.save(path_b)

    legacy = merge_simulation_files([path_a, path_b], [None, "0,2"])
    merged = merge_simulation_files(
        [path_a, path_b], [None, "0,2"], columnar_output=True
    )

    assert is_columnar(merged["states"])
    assert len(merged["states"]["bodies"][0]["contacts"]) == 3
    states = expand_columnar_states(merged["states"], merged["model"]["simBatches"])
    assert [s["bodies"][0]["contacts"] for s in states] == [
        s["bodies"][0]["contacts"] for s in legacy["states"]
    ]
    assert states[1]["bodies"][0]["contacts"] == [[13], [14], [23], [25]]


def test_merge_metadata_keys_stay_unique_for_same_basenames(tmp_path):
    paths = []
    for d in ("a", "b"):
        scene = build_scene(batch_size=1)
        scene.model.metadata = {"run": d}
        (tmp_path / d).mkdir()
        paths.append(tmp_path / d / "run.json")
        scene.save(paths[-1])

    merged = merge_simulation_files(paths)

    assert merged["model"]["metadata"]["sources"] == {
        str(paths[0]): {"run": "a"},
        str(paths[1]): {"run": "b"},
    }
