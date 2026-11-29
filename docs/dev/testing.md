# Testing

SimView has three independent test suites: Python (pytest), JS unit tests (vitest),
and Playwright end-to-end tests.

## Python tests (`tests/`)

```bash
uv run pytest -q                                    # full suite
uv run pytest tests/test_scene.py -q                # one file
uv run pytest tests/test_scene.py::test_name -q     # one test
uv run pytest --cov=simview --cov-report=term-missing --cov-fail-under=83 -q
```

Tests requiring `torch` call `pytest.importorskip("torch")` at module level before
their torch-dependent imports (`tests/conftest.py` itself guards its torch imports with
a `try`/`except` that sets `HAS_TORCH`, so it still loads on a base install), which
pushes those imports below a statement — hence the `tests/*.py` ruff `E402` ignore in `pyproject.toml`. Follow the
same pattern for new torch-dependent test modules so they skip cleanly on a base
install (no `authoring` extra).

`tests/conftest.py`'s `build_scene()` (a plain helper, imported with
`from conftest import build_scene`) is the shared builder for a small
representative scene (shared terrain + one box, a few states with an `"energy"`
scalar) — prefer it over hand-rolling scenes in new tests.

Test files are grouped roughly by area:

- **Core authoring**: `test_scene.py`, `test_trajectory.py`, `test_roundtrip.py`,
  `test_contacts.py`, `test_episodes.py`, `test_pointcloud_features.py`,
  `test_columnar_states.py`, `test_columnar_ondisk.py`, `test_embed_defaults.py`
  (per-body visuals, `viewerDefaults`)
- **CLI-backed queries**: `test_terrain.py`, `test_terrain_query.py`, `test_diff.py`,
  `test_info.py`, `test_cli.py`
- **Server/viewer lifecycle**: `test_server.py`, `test_live.py`, `test_launcher.py`,
  `test_show.py`
- **Multi-file workflows**: `test_merge.py`, `test_batch_selection.py`
- **Shared helpers**: `test_utils.py`, `test_remote.py`, `test_view.py` (`view_hash`,
  kept in sync with `viewState.js`)

## JS unit tests (`tests/js/`)

```bash
npm test                                             # vitest run
npx vitest run tests/js/blobCodec.test.js            # one file
```

Target pure logic in `utils/` and a few `components/`/`objects/`/`ui/` classes — no
DOM/browser needed, run under Node. One `*.test.js` per module covered: `blobCodec`,
`blobWindow`, `bodyTransforms`, `interpolate`, `errorMath`, `csv`, `viewState`,
`liveFollow`, `episodes`, `terrainSample`, `batchPresets`, `batchVisibility`,
`cameraRange`, `chartControls`, `colormap`, `similarity`, `objectsUtils`, `html`,
`keyboard`, `scalarSeries`, `viewerDefaults`, `visibleRanges`, `AnimationController`,
`StateStore`, `BatchManager`, `WindowedField`, `InteractionController`, `Body`,
`Polyline`, `Terrain`, `TerrainFeatures`.

## End-to-end tests (`tests/e2e/`)

```bash
npx playwright install chromium        # once, fetches the browser
uv run python example.py --no-launch   # writes example_sim.json first
npx playwright test                     # auto-starts the servers
npx playwright test tests/e2e/smoke.spec.js   # one spec
```

`tests/e2e/smoke.spec.js` is a tripwire for wiring-level regressions (bad imports,
server 500s), not a substitute for unit coverage — see the comment in
`playwright.config.js`. Alongside it, `batchVisibility`, `episodes`, `scalarChart`,
`windowedFields` and `embed` cover behavior that only shows up in a real browser
(per-batch objects built lazily, episode navigation, a chart actually painting its
data, range requests for a long trajectory's fields, and the embedding contract: a
static bundle under `#data=`, `#ui=0`, `simview:ready`/`simview:frame` events), and
`pointcloud` checks GPU resources on a DRIFT-like scene (point clouds share one geometry
per body; `renderer.info.memory` stays flat while switching batches and color modes),
and `live` streams from a real `LiveViewer` over uvicorn's WebSocket (frames arrive, a
reload catches up). `playwright.config.js` starts a server per scene: `example_sim.json`,
the scenes `make_episodic_scene.py`, `make_static_scene.py` and `make_pointcloud_scene.py`
generate, and `run_live_scene.py`'s live stream.

## CI

`.github/workflows/ci.yml` runs four independent jobs on every push/PR:

1. **Python** (matrix 3.12/3.13/3.14) — lint (`ruff check`), format check
   (`ruff format --check`), type check (`pyright`), and `pytest` with coverage,
   installed via `uv sync --extra authoring`.
2. **JS unit tests** — `npm test`.
3. **Playwright e2e** — generates `example_sim.json`, then runs the e2e specs.
4. **Base-install-only** — `uv sync` (no `authoring` extra), confirms `import simview`
   and the test suite still work without torch/numpy. A change that only works
   with `torch` installed will pass every other job but fail this one.
