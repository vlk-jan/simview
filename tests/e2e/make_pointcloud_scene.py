"""Generates the DRIFT-like point-cloud scene the pointcloud e2e test runs against.

Many batches, a few large point-cloud bodies with per-point features and a
static color, each body parked out of sight in every batch but its own, over
a non-flat terrain with one property layer. That is the shape that used to
copy every cloud once per batch (see Body.js #ensurePointsForBatch).

Run by playwright.config.js's pointcloud webServer before serving the file.
"""

from pathlib import Path

import torch

from simview import BodyTrajectory, SimulationScene

OUT = Path(__file__).parent / ".pointcloud_sim.json"

BATCHES = 12
BODIES = 4
POINTS = 20_000
FEATURES = 32
FRAMES = 10
PARKED_Z = -100.0  # below the terrain, where DRIFT parks a body it isn't showing


def main() -> None:
    torch.manual_seed(0)
    scene = SimulationScene(batch_size=BATCHES, scalar_names=[], dt=0.1)

    resolution = 48
    axis = torch.linspace(-5, 5, resolution)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    heights = 0.3 * torch.sin(xx) * torch.cos(yy)
    friction = 0.5 + 0.4 * torch.sin(0.5 * xx + yy)
    scene.create_terrain(
        heightmap=heights,
        x_lim=(-5, 5),
        y_lim=(-5, 5),
        properties={"friction": friction},
    )

    trajectories = []
    for k in range(BODIES):
        name = f"cloud{k}"
        points = torch.rand(POINTS, 3) * torch.tensor([2.0, 2.0, 1.0]) - torch.tensor(
            [1.0, 1.0, 0.0]
        )
        scene.create_pointcloud(
            name,
            points,
            color=torch.rand(POINTS, 3),
            embedding=torch.randn(POINTS, FEATURES),
            color_layers={"label": (points[:, :1] > 0).float().repeat(1, 3)},
        )
        pos = torch.zeros(FRAMES, BATCHES, 3)
        pos[..., 2] = PARKED_Z
        own = [b for b in range(BATCHES) if b % BODIES == k]
        pos[:, own, 0] = torch.linspace(-1, 1, FRAMES)[:, None]
        pos[:, own, 2] = 0.5
        quat = torch.zeros(FRAMES, BATCHES, 4)
        quat[..., 0] = 1.0
        trajectories.append(BodyTrajectory(name, pos, quat))

    scene.add_trajectory(times=torch.arange(FRAMES) * 0.1, trajectories=trajectories)
    scene.save(OUT)
    print(f"Wrote {OUT} ({BODIES} clouds x {POINTS} points, {BATCHES} batches)")


if __name__ == "__main__":
    main()
