"""Streams a small scene through a real LiveViewer for the live e2e test.

Run by playwright.config.js's live webServer; pushes a frame every 50 ms
(marking an episode every 100 frames) until Playwright stops it.
"""

import math
import time

import torch

from simview import BodyShapeType, LiveViewer, SimulationScene
from simview.state import SimViewBodyState

PORT = 5595


def main() -> None:
    scene = SimulationScene(batch_size=2, scalar_names=["energy"], dt=0.05)
    normals = torch.zeros(3, 8, 8)
    normals[2] = 1.0
    scene.create_terrain(
        heightmap=torch.zeros(8, 8), normals=normals, x_lim=(-3, 3), y_lim=(-3, 3)
    )
    scene.create_body(
        body_name="Box", shape_type=BodyShapeType.BOX, hx=0.3, hy=0.3, hz=0.3
    )
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2)
    with LiveViewer(scene, preferred_port=PORT) as live:
        assert live.port == PORT, f"port {PORT} is taken"
        step = 0
        while True:
            if step % 100 == 0:
                live.mark_episode(label=f"episode {step // 100 + 1}")
            x = math.sin(step * 0.05)
            pos = torch.tensor([[x, 0.0, 0.5], [x, 1.0, 0.5]])
            live.push_state(
                step * 0.05,
                [SimViewBodyState("Box", pos, quat)],
                {"energy": [float(step), float(-step)]},
            )
            step += 1
            time.sleep(0.05)


if __name__ == "__main__":
    main()
