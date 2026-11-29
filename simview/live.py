"""Stream a running simulation to the browser viewer over WebSocket."""

import asyncio
import logging
import queue
import threading

from simview.model import OptionalBodyStateAttribute
from simview.scene import SimulationScene
from simview.server import SimViewServer, ViewerHandle
from simview.utils import iter_names

logger = logging.getLogger("simview.live")

# Frames queued for the sender thread but not yet broadcast. Bounded so a hung
# browser tab costs a fixed amount of memory instead of growing without limit;
# see LiveViewer._enqueue for what happens once it fills up.
_SEND_QUEUE_MAXSIZE = 256
# How long the sender thread waits for one broadcast to complete. Only the
# sender blocks on this -- never the caller's simulation loop.
_BROADCAST_TIMEOUT = 5.0
# How long stop() waits for the queued backlog to drain before giving up.
_SENDER_JOIN_TIMEOUT = 5.0
# Log every Nth dropped frame (plus always the first), so a persistently slow
# client produces a steady trickle of warnings rather than one per frame.
_DROP_LOG_INTERVAL = 100

# Optional per-body state fields the model declares per body.
_OPTIONAL_ATTRS = {a.value for a in OptionalBodyStateAttribute}

# Queued by stop() to tell the sender thread to exit once it has drained
# everything pushed before it.
_STOP_SENTINEL = object()


class LiveViewer:
    """Streams a running simulation to an already-open browser tab over
    WebSocket, instead of the usual save-then-view flow.

    ``scene`` should already have its complete model (terrain, bodies, ...) --
    states are pushed incrementally afterwards via `push_state`, using the
    same validation/encoding as `SimulationScene.add_state`. Because
    `push_state` appends to `scene.states` exactly like `add_state` would, the
    scene can still be `save()`d normally once streaming is done.

    Broadcasting happens on a dedicated sender thread fed by a bounded queue,
    so the simulation loop calling `push_state` is never blocked by a slow or
    hung browser tab -- see `_enqueue` for the backpressure policy.
    """

    def __init__(
        self,
        scene: SimulationScene,
        host: str = "127.0.0.1",
        preferred_port: int = 5420,
        open_browser: bool = False,
        queue_size: int = _SEND_QUEUE_MAXSIZE,
    ) -> None:
        if not scene.model.is_complete:
            raise ValueError(
                "Cannot start LiveViewer: the scene's model is not complete "
                "(e.g. terrain might be missing)."
            )
        self.scene = scene
        scene.reconcile_available_attributes()
        self.server = SimViewServer(
            data={"model": scene.model.to_json(), "states": []}, live=True
        )
        # Frames already in the scene are neither served nor buffered, but
        # episode startIndex values index the full scene.states, so the live
        # frame indices must start after them.
        self.server.frames_pushed = len(scene.states)
        self._served_attrs = self._declared_attrs()

        self._threaded = ViewerHandle(
            self.server.app,
            host=host,
            preferred_port=preferred_port,
            thread_name="simview-live-server",
        )
        self.host = host
        self.port = self._threaded.port

        self._send_queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stopping = threading.Event()
        self._dropped_frames = 0
        self._sender_thread = threading.Thread(
            target=self._sender_loop, name="simview-live-sender", daemon=True
        )
        self._sender_thread.start()

        logger.info("SimView live server running on %s", self._threaded.url)
        if open_browser:
            import webbrowser

            webbrowser.open(self._threaded.url)

    @property
    def url(self) -> str:
        """Base URL of the live viewer."""
        return self._threaded.url

    def push_state(self, time, body_states, scalar_values=None) -> None:
        """Append one frame and hand it to the sender thread for broadcast.

        Runs on the caller's thread, but never blocks on the network: it
        delegates to `scene.add_state` for the same validation/encoding
        `SimulationScene` normally does (the frame also lands in
        `self.scene.states`, so `scene.save()` still works after streaming),
        records the frame for catch-up, and returns as soon as the frame is
        queued. Safe to call before any client has connected -- the frame is
        simply buffered for the next connection's catch-up message.
        """
        before = len(self.scene.states)
        self.scene.add_state(time, body_states, scalar_values=scalar_values)
        frame = self.scene.states[before]

        if self._model_outdated(frame):
            self._refresh_model(frame)

        index = self.server.frames_pushed
        self.server.push_frame(frame)
        self._enqueue((index, frame))

    def _declared_attrs(self) -> dict[str, set[str]]:
        """Each model body's declared optional attributes, as served."""
        return {
            name: {a.value for a in body.available_attributes or []}
            for name, body in self.scene.model.bodies.items()
        }

    def _model_outdated(self, frame: dict) -> bool:
        """Does `frame` carry a body or attribute the served model lacks? The
        viewer ignores both (no markers/arrows for undeclared attributes, no
        objects for unknown bodies)."""
        for body in frame.get("bodies", []):
            keys = set(body) & _OPTIONAL_ATTRS
            for name in iter_names(body.get("name")):
                served = self._served_attrs.get(name)
                if served is None or not keys <= served:
                    return True
        return False

    def _refresh_model(self, frame: dict) -> None:
        # Merged into what's declared, not reconciled from the history: that
        # would rescan every frame and drop attributes declared up front but
        # not pushed yet (e.g. contacts before the first collision).
        for body in frame.get("bodies", []):
            keys = set(body) & _OPTIONAL_ATTRS
            for name in iter_names(body.get("name")):
                model_body = self.scene.model.bodies[name]
                have = {a.value for a in model_body.available_attributes or []}
                model_body.available_attributes = [
                    a for a in OptionalBodyStateAttribute if a.value in have | keys
                ] or None
        self.server.set_model(self.scene.model.to_json())
        self._served_attrs = self._declared_attrs()
        logger.warning(
            "Live model changed mid-run (new body or state attribute); "
            "reload open viewer tabs to show it. Declare it before starting "
            "the LiveViewer (create_body / available_attributes=) to avoid this."
        )

    def mark_episode(self, label: str | None = None, start_index: int | None = None):
        """Mark the start of an episode at the current point in the stream.

        The episodic counterpart to `push_state`: call it on each reset, before
        pushing that episode's first frame. Connected viewers update their
        playback bar immediately; a viewer that connects later picks the
        boundaries up from `/model`. Returns the created `SimViewEpisode`.

        Like `push_state`, this never blocks the caller on the network.
        """
        episode = self.scene.mark_episode(label=label, start_index=start_index)
        episodes = [e.to_json() for e in (self.scene.model.episodes or [])]
        self.server.set_episodes(episodes)

        loop = self.server.loop
        if loop is not None:
            # Fire-and-forget: episode markers are rare (once per reset), so
            # unlike frames they don't need the sender thread's queue and its
            # backpressure -- scheduling one coroutine per episode can't pile
            # up. The callback exists only so a failure isn't swallowed as an
            # unretrieved-future warning.
            future = asyncio.run_coroutine_threadsafe(
                self.server.broadcast_episodes(episodes), loop
            )
            future.add_done_callback(self._log_broadcast_failure)
        return episode

    @staticmethod
    def _log_broadcast_failure(future) -> None:
        try:
            future.result()
        except Exception:
            logger.exception("Error broadcasting live episode update")

    @property
    def dropped_frames(self) -> int:
        """How many frames were skipped on the wire because the viewer could
        not keep up. Purely a live-streaming statistic: dropped frames are
        still recorded in `scene.states` and in the server's catch-up buffer.
        """
        return self._dropped_frames

    def _enqueue(self, frame: tuple[int, dict]) -> None:
        """Queue one frame for the sender thread, decimating under backpressure.

        When the queue is full (a slow or hung browser tab), the *oldest*
        pending frame is discarded to make room for the newest one, so what a
        live viewer shows keeps tracking the simulation instead of falling
        further and further behind. Nothing is lost from the recording -- the
        frame is already in `scene.states` and `server.frame_buffer`.
        """
        if self._stopping.is_set():
            # Shutting down: the stop sentinel is already (or about to be) in
            # the queue and must stay the last item, so drop rather than push.
            return
        while True:
            try:
                self._send_queue.put_nowait(frame)
                return
            except queue.Full:
                try:
                    self._send_queue.get_nowait()
                except queue.Empty:
                    # The sender drained it between our put and get; retry.
                    continue
                self._dropped_frames += 1
                if (
                    self._dropped_frames == 1
                    or self._dropped_frames % _DROP_LOG_INTERVAL == 0
                ):
                    logger.warning(
                        "SimView live viewer cannot keep up; dropped %s frame(s) "
                        "from the stream so far (the full run is still recorded).",
                        self._dropped_frames,
                    )

    def _sender_loop(self) -> None:
        """Drain the queue, broadcasting each frame on the server's event loop.

        Runs on its own daemon thread: this is where the wait for a slow client
        happens, instead of in the caller's simulation loop.
        """
        while True:
            item = self._send_queue.get()
            if item is _STOP_SENTINEL:
                return
            self._broadcast(*item)

    def _broadcast(self, index: int, frame: dict) -> None:
        loop = self.server.loop
        if loop is None:
            # Startup blocks until uvicorn's Server.started is set, which
            # happens after the lifespan startup hook that captures
            # server.loop -- so in practice this is unreachable, but avoid
            # killing the sender thread if it somehow occurs.
            logger.warning(
                "SimView live server loop not ready yet; frame buffered only."
            )
            return

        future = asyncio.run_coroutine_threadsafe(
            self.server.broadcast_frame(frame, index), loop
        )
        try:
            future.result(timeout=_BROADCAST_TIMEOUT)
        except TimeoutError:
            # Cancel it, or the stalled broadcast keeps running on the loop and
            # interleaves with the next frame's (out-of-order delivery).
            future.cancel()
            logger.warning("Timed out broadcasting live state frame; skipped.")
        except Exception:
            logger.exception("Error broadcasting live state frame")

    def stop(self) -> None:
        """Flush queued frames, then signal the server to exit and wait for it.

        Idempotent -- safe to call multiple times (e.g. once explicitly and
        once more via __exit__).
        """
        if not self._stopping.is_set():
            self._stopping.set()
            try:
                # Bounded: producers have stopped enqueuing (self._stopping is
                # set) and the sender keeps draining, so a slot frees up unless
                # the sender thread is already gone -- in which case there is
                # nothing left to flush anyway.
                self._send_queue.put(_STOP_SENTINEL, timeout=_SENDER_JOIN_TIMEOUT)
                self._sender_thread.join(timeout=_SENDER_JOIN_TIMEOUT)
            except queue.Full:
                logger.warning("SimView live sender did not drain before shutdown.")
            if self._dropped_frames:
                logger.info(
                    "SimView live stream dropped %s frame(s) in total.",
                    self._dropped_frames,
                )
        self._threaded.stop()

    def __enter__(self) -> "LiveViewer":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()
