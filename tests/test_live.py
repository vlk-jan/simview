"""Tests for live streaming mode (simview.live.LiveViewer, and the live-mode
additions to SimViewServer: /states reporting {"live": true} and the
/ws/states broadcast endpoint).

Protocol-level tests drive a live-mode SimViewServer directly via
fastapi.testclient.TestClient (an in-process ASGI transport -- no real socket
needed, so no dependency on a running server thread). The integration test
exercises the real thing: a background-thread LiveViewer, a real bound TCP
port, and a real `websockets` client -- verifying the caller -> sender thread
-> server-loop bridge that push_state and _sender_loop implement between them.
The backpressure tests at the end cover the guarantee that matters most for
long runs: push_state never waits on the browser.
"""

import asyncio
import json
import threading
import time
from typing import Any

import pytest

pytest.importorskip("torch")

import torch
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from simview.live import LiveViewer
from simview.scene import BodyShapeType, SimulationScene
from simview.server import _CATCHUP_CHUNK_SIZE, SimViewServer
from simview.state import SimViewBodyState


def _minimal_model_data():
    """A bare-bones but complete model dict, enough for SimViewServer's
    live-mode routes (which don't need real terrain/body content)."""
    return {
        "simBatches": 1,
        "scalarNames": [],
        "dt": 0.1,
        "collapse": False,
        "bodies": {},
        "staticObjects": {},
        "terrain": None,
    }


@pytest.fixture
def live_client():
    server = SimViewServer(
        data={"model": _minimal_model_data(), "states": []}, live=True
    )
    with TestClient(server.app) as client:
        yield server, client


def test_states_endpoint_reports_live(live_client):
    _server, client = live_client
    resp = client.get("/states")
    assert resp.status_code == 200
    assert resp.json() == {"live": True}
    # Same gzip-Content-Encoding contract as the static /states payload.
    assert resp.headers["content-encoding"] == "gzip"


def test_websocket_catchup_replays_buffered_frames(live_client):
    server, client = live_client
    server.push_frame({"time": 0.0, "bodies": []})
    server.push_frame({"time": 0.1, "bodies": []})

    with client.websocket_connect("/ws/states") as ws:
        message = json.loads(ws.receive_text())
        assert message == {
            "states": [
                {"time": 0.0, "bodies": []},
                {"time": 0.1, "bodies": []},
            ],
            "frameOffset": 0,
        }


def test_websocket_catchup_offsets_frames_once_the_buffer_has_wrapped():
    """Episode startIndex values are absolute; a late viewer only gets the
    buffered tail, so each chunk says where in the full run it starts."""
    server = SimViewServer(
        data={"model": _minimal_model_data(), "states": []},
        live=True,
        frame_buffer_size=3,
    )
    for i in range(10):
        server.push_frame({"time": float(i), "bodies": []})

    with TestClient(server.app) as client, client.websocket_connect("/ws/states") as ws:
        message = json.loads(ws.receive_text())
    assert message["frameOffset"] == 7
    assert [f["time"] for f in message["states"]] == [7.0, 8.0, 9.0]


def test_websocket_catchup_is_chunked_for_long_histories(live_client):
    """A long backlog must arrive as several messages, not one giant string."""
    server, client = live_client
    total = _CATCHUP_CHUNK_SIZE * 2 + 7
    for i in range(total):
        server.push_frame({"time": i * 0.1, "bodies": []})

    with client.websocket_connect("/ws/states") as ws:
        received = []
        messages = 0
        while len(received) < total:
            received.extend(json.loads(ws.receive_text())["states"])
            messages += 1

    # Split across messages rather than serialized as one giant string...
    assert messages == 3
    # ...but the same frames, in the same order.
    assert len(received) == total
    assert [frame["time"] for frame in received] == [i * 0.1 for i in range(total)]


def test_frame_buffer_is_bounded():
    server = SimViewServer(
        data={"model": _minimal_model_data(), "states": []},
        live=True,
        frame_buffer_size=3,
    )
    for i in range(10):
        server.push_frame({"time": float(i), "bodies": []})

    # Oldest frames are forgotten rather than growing without limit.
    assert [frame["time"] for _, frame in server.frame_buffer] == [7.0, 8.0, 9.0]


def test_websocket_receives_frame_pushed_after_connect(live_client):
    server, client = live_client

    with client.websocket_connect("/ws/states") as ws:
        frame = {"time": 0.2, "bodies": []}
        server.push_frame(frame)
        future = asyncio.run_coroutine_threadsafe(
            server.broadcast_frame(frame, 0), server.loop
        )
        future.result(timeout=5.0)

        message = json.loads(ws.receive_text())
        assert message == {"states": [frame], "frameOffset": 0}


# --- /ws/states origin check --------------------------------------------------
#
# CORS does not apply to WebSockets, so the endpoint checks the browser's
# Origin header itself (see _ws_origin_allowed in server.py): a site open in
# the user's browser must not be able to connect and read the live stream.
# The existing tests above double as the "no Origin header" (non-browser
# client) case, which stays allowed.


def test_websocket_rejects_cross_origin(live_client):
    _server, client = live_client
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/ws/states", headers={"origin": "http://evil.example"}
        ):
            pass


def test_websocket_rejects_same_origin_hostname_host(live_client):
    # The DNS-rebinding signature: Origin and Host agree, but on a hostname a
    # browser could have re-resolved to loopback. Only an address (or
    # 'localhost') is trusted there.
    _server, client = live_client
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/ws/states",
            headers={
                "origin": "http://evil.example:5420",
                "host": "evil.example:5420",
            },
        ):
            pass


def test_websocket_accepts_localhost_origin(live_client):
    server, client = live_client
    server.push_frame({"time": 0.0, "bodies": []})

    with client.websocket_connect(
        "/ws/states", headers={"origin": "http://localhost:3000"}
    ) as ws:
        message = json.loads(ws.receive_text())
        assert message["states"] == [{"time": 0.0, "bodies": []}]


def test_websocket_accepts_same_origin_address_host(live_client):
    # A page this server served, reached by address over the LAN (Host is an
    # IP literal matching the Origin) -- same-origin, so allowed.
    server, client = live_client
    server.push_frame({"time": 0.0, "bodies": []})

    with client.websocket_connect(
        "/ws/states",
        headers={"origin": "http://10.0.0.5:5420", "host": "10.0.0.5:5420"},
    ) as ws:
        message = json.loads(ws.receive_text())
        assert message["states"] == [{"time": 0.0, "bodies": []}]


def test_broadcast_drops_dead_connection_without_raising(live_client):
    server, _client = live_client

    class _DeadSocket:
        client = ("test", 0)

        async def send_text(self, _msg):
            raise RuntimeError("connection is closed")

    dead = _DeadSocket()
    server.ws_clients.add(dead)

    async def _run():
        await server.broadcast_frame({"time": 0.0, "bodies": []}, 0)

    asyncio.run(_run())

    assert dead not in server.ws_clients


def test_broadcast_survives_clients_joining_and_leaving_mid_send(live_client):
    """send_text yields; a connect/disconnect meanwhile must not break the
    iteration and drop the frame for the clients not yet reached."""
    server, _client = live_client
    received = []

    class _Socket:
        def __init__(self, on_send=None):
            self.on_send = on_send

        async def send_text(self, _msg):
            await asyncio.sleep(0)
            if self.on_send:
                self.on_send()
            received.append(self)

    leaver = _Socket()
    mutator = _Socket(
        on_send=lambda: (
            server.ws_clients.discard(leaver),
            server.ws_clients.add(_Socket()),
        )
    )
    sockets = [mutator, _Socket(), _Socket(), _Socket()]
    server.ws_clients.update(sockets)
    server.ws_clients.add(leaver)

    asyncio.run(server.broadcast_frame({"time": 0.0, "bodies": []}, 0))

    assert set(sockets) <= set(received)


def test_broadcast_timeout_cancels_the_stalled_send(monkeypatch):
    """A broadcast that outlives its timeout is cancelled, so it can't keep
    running and interleave with the next frame's."""
    from concurrent.futures import Future

    from simview import live as live_module

    viewer = LiveViewer.__new__(LiveViewer)
    viewer.server = SimViewServer(
        data={"model": _minimal_model_data(), "states": []}, live=True
    )
    loop = asyncio.new_event_loop()
    viewer.server.loop = loop
    stalled = Future()
    monkeypatch.setattr(live_module, "_BROADCAST_TIMEOUT", 0.01)
    monkeypatch.setattr(
        live_module.asyncio,
        "run_coroutine_threadsafe",
        lambda coro, loop: (coro.close(), stalled)[1],
    )

    viewer._broadcast(0, {"time": 0.0, "bodies": []})
    loop.close()

    assert stalled.cancelled()


# --- Full integration: real background thread + real socket -----------------


def build_minimal_scene() -> SimulationScene:
    scene = SimulationScene(batch_size=1, scalar_names=[], dt=0.1)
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
    return scene


def test_live_viewer_end_to_end_with_real_websocket_client():
    websockets_sync = pytest.importorskip("websockets.sync.client")

    scene = build_minimal_scene()
    with LiveViewer(scene, preferred_port=5998, open_browser=False) as live:
        pos = torch.tensor([[0.0, 0.0, 1.0]])
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        # Pushed before any client connects: only buffered, delivered as
        # catch-up once the socket below connects.
        live.push_state(0.0, [SimViewBodyState("Box", pos, quat)])

        with websockets_sync.connect(f"ws://127.0.0.1:{live.port}/ws/states") as ws:
            catchup = json.loads(ws.recv(timeout=5.0))
            assert len(catchup["states"]) == 1
            assert catchup["states"][0]["time"] == 0.0
            assert catchup["states"][0]["bodies"][0]["name"] == "Box"

            # Pushed after connect: delivered as its own live message.
            live.push_state(0.1, [SimViewBodyState("Box", pos, quat)])
            pushed = json.loads(ws.recv(timeout=5.0))
            assert pushed["states"][0]["time"] == 0.1
            assert pushed["states"][0]["bodies"][0]["name"] == "Box"

        # Both frames also landed in the scene itself, so save() still works.
        assert len(scene.states) == 2


def test_live_viewer_stop_is_idempotent():
    scene = build_minimal_scene()
    live = LiveViewer(scene, preferred_port=5997, open_browser=False)
    live.stop()
    live.stop()  # must not raise


# --- Backpressure: the caller's loop must never wait on the browser ---------


def test_push_state_does_not_block_on_a_stalled_broadcast():
    """A wedged broadcast must cost the caller nothing.

    The old implementation waited on the broadcast future for every frame, so
    a hung client stalled the simulation loop by up to 5s *per frame*.
    """
    scene = build_minimal_scene()
    pos = torch.tensor([[0.0, 0.0, 1.0]])
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

    with LiveViewer(scene, preferred_port=5996, open_browser=False) as live:
        release = threading.Event()
        first_broadcast = threading.Event()

        # Wedge the sender thread inside its very first broadcast.
        def _stalled_broadcast(index: int, frame: dict) -> None:
            first_broadcast.set()
            release.wait(timeout=10.0)

        live._broadcast = _stalled_broadcast

        live.push_state(0.0, [SimViewBodyState("Box", pos, quat)])
        assert first_broadcast.wait(timeout=5.0), "sender never started"

        started = time.monotonic()
        for i in range(1, 20):
            live.push_state(i * 0.1, [SimViewBodyState("Box", pos, quat)])
        elapsed = time.monotonic() - started

        # Generously above any plausible add_state cost, far below the 5s per
        # frame the blocking implementation would have charged.
        assert elapsed < 2.0, f"push_state blocked on the stalled sender ({elapsed}s)"
        # Every frame is still recorded regardless of the wedged stream.
        assert len(scene.states) == 20

        release.set()


def test_full_queue_drops_oldest_frames_but_keeps_recording():
    scene = build_minimal_scene()
    pos = torch.tensor([[0.0, 0.0, 1.0]])
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

    with LiveViewer(
        scene, preferred_port=5995, open_browser=False, queue_size=4
    ) as live:
        release = threading.Event()
        first_broadcast = threading.Event()

        def _stalled_broadcast(index: int, frame: dict) -> None:
            first_broadcast.set()
            release.wait(timeout=10.0)

        live._broadcast = _stalled_broadcast

        live.push_state(0.0, [SimViewBodyState("Box", pos, quat)])
        assert first_broadcast.wait(timeout=5.0), "sender never started"

        for i in range(1, 16):
            live.push_state(i * 0.1, [SimViewBodyState("Box", pos, quat)])

        # The queue is capped at 4, so the surplus was decimated off the wire.
        assert live.dropped_frames > 0
        # ...but neither the scene nor the catch-up buffer lost anything.
        assert len(scene.states) == 16
        assert len(live.server.frame_buffer) == 16

        release.set()


def test_stop_flushes_queued_frames_before_shutting_down():
    scene = build_minimal_scene()
    pos = torch.tensor([[0.0, 0.0, 1.0]])
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

    live = LiveViewer(scene, preferred_port=5994, open_browser=False)
    sent: list[dict] = []

    def _record(index: int, frame: dict) -> None:
        sent.append(frame)

    live._broadcast = _record

    for i in range(5):
        live.push_state(i * 0.1, [SimViewBodyState("Box", pos, quat)])
    live.stop()

    assert len(sent) == 5


# --- Catch-up/broadcast regressions -------------------------------------------


class _RecordingSocket:
    """Fake WebSocket recording every message; `on_send` runs after each."""

    client = ("test", 0)

    def __init__(self, on_send=None):
        self.messages = []
        self.on_send = on_send

    async def send_text(self, msg):
        self.messages.append(json.loads(msg))
        if self.on_send:
            self.on_send()
        await asyncio.sleep(0)


def test_catchup_keeps_frames_pushed_mid_replay_once_the_buffer_is_full():
    """A full deque rotates on every push, so the replay must follow
    absolute frame indices rather than positions in the buffer."""
    server = SimViewServer(
        data={"model": _minimal_model_data(), "states": []},
        live=True,
        frame_buffer_size=5,
    )
    for i in range(10):
        server.push_frame({"time": i * 0.1, "bodies": []})
    pushes = iter(range(10, 13))
    socket: Any = _RecordingSocket(
        on_send=lambda: (
            next(pushes, None) is not None
            and server.push_frame({"time": 0.0, "bodies": []})
        )
    )

    asyncio.run(server._send_catchup(socket))

    indices = [
        m["frameOffset"] + k for m in socket.messages for k in range(len(m["states"]))
    ]
    assert indices == list(range(5, 13))
    assert socket in server.ws_clients


def test_catchup_sends_episodes_marked_after_the_model_fetch():
    server = SimViewServer(
        data={"model": _minimal_model_data(), "states": []}, live=True
    )
    server.push_frame({"time": 0.0, "bodies": []})
    episodes = [{"startIndex": 0, "label": "ep 1"}]
    socket: Any = _RecordingSocket(on_send=lambda: server.set_episodes(episodes))

    asyncio.run(server._send_catchup(socket))

    assert socket.messages[-1] == {"episodes": episodes}
    assert socket in server.ws_clients


def test_a_stalled_client_is_dropped_without_holding_up_the_others(monkeypatch):
    from simview import server as server_module

    monkeypatch.setattr(server_module, "_CLIENT_SEND_TIMEOUT", 0.05)
    server = SimViewServer(
        data={"model": _minimal_model_data(), "states": []}, live=True
    )

    class _StalledSocket:
        client = ("stalled", 0)

        async def send_text(self, _msg):
            await asyncio.sleep(3600)

        async def close(self, code):
            await asyncio.sleep(3600)

    stalled: Any = _StalledSocket()
    healthy: Any = _RecordingSocket()
    server.ws_clients.update({stalled, healthy})

    async def _run():
        start = time.monotonic()
        await server.broadcast_frame({"time": 0.0, "bodies": []}, 0)
        await server.broadcast_frame({"time": 0.1, "bodies": []}, 1)
        return time.monotonic() - start

    elapsed = asyncio.run(_run())

    assert [m["frameOffset"] for m in healthy.messages] == [0, 1]
    assert stalled not in server.ws_clients
    # Only the first broadcast waited on the stalled client (send + close).
    assert elapsed < 0.5


def test_a_real_client_that_stops_reading_is_evicted():
    """Real uvicorn + socket: once the peer stops reading, sends must block on
    transport backpressure (uvicorn>=0.45) and time out, instead of buffering
    frames in server memory without limit."""
    websockets_sync = pytest.importorskip("websockets.sync.client")
    batches = 4096  # ~150 KB per frame, so a few MB fill the socket buffers
    scene = SimulationScene(batch_size=batches, scalar_names=[], dt=0.1)
    normals = torch.zeros(3, 4, 4)
    normals[2] = 1.0
    scene.create_terrain(
        heightmap=torch.zeros(4, 4), normals=normals, x_lim=(-5, 5), y_lim=(-5, 5)
    )
    scene.create_body(
        body_name="Box", shape_type=BodyShapeType.BOX, hx=0.5, hy=0.5, hz=0.5
    )
    pos = torch.rand(batches, 3)
    quat = torch.zeros(batches, 4)
    quat[:, 0] = 1.0
    with LiveViewer(scene, preferred_port=5993, open_browser=False) as live:
        with websockets_sync.connect(
            # Short close_timeout: the server never answers a peer it evicted
            # for not reading (uvicorn's keepalive reaps that connection).
            f"ws://127.0.0.1:{live.port}/ws/states",
            max_queue=1,
            close_timeout=0.5,
        ):
            deadline = time.monotonic() + 5
            while not live.server.ws_clients and time.monotonic() < deadline:
                time.sleep(0.01)
            assert live.server.ws_clients  # registered after (empty) catch-up
            for i in range(400):  # ~60 MB, never read
                live.push_state(i * 0.1, [SimViewBodyState("Box", pos, quat)])
            deadline = time.monotonic() + 20
            while live.server.ws_clients and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not live.server.ws_clients


def test_an_attribute_first_pushed_mid_run_is_added_to_the_served_model(caplog):
    scene = build_minimal_scene()
    pos = torch.tensor([[0.0, 0.0, 1.0]])
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    with LiveViewer(scene, preferred_port=5992, open_browser=False) as live:
        live.push_state(0.0, [SimViewBodyState("Box", pos, quat)])
        assert "Live model changed" not in caplog.text
        live.push_state(
            0.1,
            [SimViewBodyState("Box", pos, quat, optional_attributes={"velocity": pos})],
        )
        assert "Live model changed" in caplog.text
        with TestClient(live.server.app) as client:
            bodies = client.get("/model").json()["bodies"]
        (box,) = [b for b in bodies if b["name"] == "Box"]
        assert box["availableAttributes"] == ["velocity"]


def test_a_mid_run_refresh_keeps_attributes_declared_up_front():
    """Contacts declared before the first collision must survive a refresh
    triggered by a different new attribute."""
    scene = build_minimal_scene()
    scene.model.bodies["Box"].set_available_attributes(["contacts"])
    pos = torch.tensor([[0.0, 0.0, 1.0]])
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    with LiveViewer(scene, preferred_port=5991, open_browser=False) as live:
        live.push_state(
            0.0,
            [SimViewBodyState("Box", pos, quat, optional_attributes={"force": pos})],
        )
        with TestClient(live.server.app) as client:
            bodies = client.get("/model").json()["bodies"]
        (box,) = [b for b in bodies if b["name"] == "Box"]
        assert box["availableAttributes"] == ["contacts", "force"]
