import { PlaybackControls } from "../ui/PlaybackControls.js";
import { isVisibleAt } from "../utils/visibleRanges.js";
import { resolveStateBodies } from "../utils/bodyTransforms.js";
import { interpolateTransformRows, lerpVectorRows } from "../utils/interpolate.js";
import { downloadBlob } from "../utils/csv.js";

// Optional per-batch 3-vector attributes that get lerp'd alongside
// bodyTransform on the interpolated path. Everything else (contacts, and any
// other ragged/non-numeric field) snaps to the nearest frame instead.
const INTERPOLATED_VECTOR_ATTRS = ["velocity", "angularVelocity", "force", "torque"];

// A field as per-batch rows (a single row means batch 0).
const rows = (field) => (Array.isArray(field[0]) ? field : [field]);

// Candidate MediaRecorder mimeTypes for the "webm" recording format, in
// preference order (VP9 first for better quality/size, VP8 as the widely
// supported fallback). Picked at runtime via MediaRecorder.isTypeSupported
// since browser support varies -- see pickSupportedMimeType().
const WEBM_MIME_CANDIDATES = [
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
];

// Some Chromium builds support recording directly to MP4 (H.264); when
// available it's exposed as an extra "mp4" option in the format dropdown
// (see PlaybackControls.js), purely as a nicety -- webm is always the
// fallback and works everywhere MediaRecorder does.
const MP4_MIME_CANDIDATES = ["video/mp4;codecs=avc1", "video/mp4"];

function pickSupportedMimeType(candidates) {
    if (typeof MediaRecorder === "undefined" || !MediaRecorder.isTypeSupported) {
        return null;
    }
    return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || null;
}

// Exported so PlaybackControls can decide whether to offer "mp4" in the
// format dropdown without duplicating the MediaRecorder feature-detection.
export function isMp4RecordingSupported() {
    return pickSupportedMimeType(MP4_MIME_CANDIDATES) !== null;
}

function extensionForMimeType(mimeType) {
    return mimeType.startsWith("video/mp4") ? "mp4" : "webm";
}

export class AnimationController {
    constructor(app, simulationTimestep) {
        this.app = app;
        this.playbackControls = null;
        this.store = null;
        this.isPlaying = false;
        this.playbackSpeed = 1;
        this.isRecording = false;
        this.startTime = null;
        this.recordingFormat = "webm"; // Default recording format
        // Screenshot image type ("png" | "jpeg" | "webp"); picked in the
        // playback bar's format select on a static scene.
        this.screenshotFormat = "png";

        // WEBM/MP4 recording state (native MediaRecorder path -- see
        // startRecording/stopRecording/captureFrame below). null when not
        // recording a video.
        this._mediaRecorder = null;
        this._captureTrack = null; // CanvasCaptureMediaStreamTrack, for requestFrame()
        this._recordedChunks = null;
        this._recordingMimeType = null;
        this._recordingStopped = null; // Promise resolved once the MediaRecorder actually stops

        this.currentStateIndex = 0;
        // Timeline runs [firstTime, firstTime + totalTime]: a recording need
        // not start at t=0 (sliced/merged files, producers using wall time).
        // currentTime is absolute (a store timestamp), totalTime a duration.
        this.firstTime = 0;
        this.totalTime = 0;
        this.currentTime = 0;
        // Content seconds played since recording started; the recording stops
        // once this reaches totalTime (one loop), whatever the playback speed.
        this._recordedSeconds = 0;
        this._capturedFrames = 0; // captureFrame() calls since recording started
        this.simulationTimestep = simulationTimestep; // Simulation timestep
        this.lastUpdateTime = null;

        // Memoizes the two resolveStateBodies() results bracketing the
        // current interpolation interval, keyed by their (lo, hi) state
        // indices -- consecutive RAF ticks (or scrubs) landing in the same
        // interval reuse both resolved frames instead of re-resolving.
        this._resolvedCache = { lo: -1, hi: -1, frameLo: null, frameHi: null };
        // Per-body rows interpolateBodyState writes into, reused every tick.
        this._interpScratch = new Map();
    }

    loadAnimation(store) {
        if (!store || store.length === 0) {
            console.warn("No states received for animation.");
            return;
        }
        this.store = store;
        this._syncTimeline();

        // Infer simulation timestep if not provided or invalid
        if ((!this.simulationTimestep || isNaN(this.simulationTimestep)) && this.store.length > 1) {
            const dt = this.store.timeAt(1) - this.store.timeAt(0);
            if (dt > 0) {
                console.log(`Inferred simulation timestep from states: ${dt}`);
                this.simulationTimestep = dt;
            } else {
                console.warn("Could not infer valid timestep from states, defaulting to 1/60");
                this.simulationTimestep = 1 / 60;
            }
        } else if (!this.simulationTimestep) {
            console.warn("No timestep provided and not enough states to infer. Defaulting to 1/60");
            this.simulationTimestep = 1 / 60;
        }

        this.playbackControls = new PlaybackControls(this);
        this.goToTime(this.firstTime);
    }

    _syncTimeline() {
        this.firstTime = this.store.timeAt(0);
        this.totalTime = this.store.lastTime() - this.firstTime;
    }

    onStatesAppended() {
        if (this.store && this.store.length > 0) {
            this._syncTimeline();
        }
        if (this.playbackControls) {
            // The timeline just got longer, so every episode tick's position
            // changed -- re-place them before redrawing.
            this.playbackControls.refreshEpisodes();
            this.playbackControls.updateElements();
        }
    }

    play() {
        if (!this.isPlaying) {
            this.isPlaying = true;
            this.lastUpdateTime = performance.now();
        }
    }

    pause() {
        this.isPlaying = false;
    }

    setSpeed(speed) {
        // Every caller (dropdown, view-link hash, embedding API) routes through
        // here; a non-positive speed would park playback on frame 0 forever.
        if (!Number.isFinite(speed) || speed <= 0) {
            console.warn(`Ignoring invalid playback speed ${speed}`);
            return;
        }
        this.playbackSpeed = speed;
        // Keep the playback bar's dropdown in step with programmatic callers.
        if (this.playbackControls && this.playbackControls.speedSelect) {
            this.playbackControls.speedSelect.value = String(speed);
        }
    }

    setRecordingFormat(format) {
        if (format !== "webm" && format !== "mp4") return; // ignore unknown formats
        this.recordingFormat = format;
    }

    forceRedrawStaticElements() {
        this.playbackControls.updateElements();
        this.app.bodyStateWindow.forceRedraw();
    }

    // Index of the frame whose time is nearest targetTime (timestamps need not
    // be uniformly spaced -- adaptive-step simulations).
    getStateIndexForTime(targetTime) {
        const { lo, hi, alpha } = this.getBracketingIndices(targetTime);
        return alpha <= 0.5 ? lo : hi;
    }

    // Binary search for the bracketing pair (lo, hi = lo+1 clamped) around
    // targetTime, plus alpha in [0, 1] for interpolating between them (or the
    // boundary pair if targetTime is outside the timeline).
    getBracketingIndices(targetTime) {
        const store = this.store;
        const last = store.length - 1;
        let lo = 0;
        let hi = last;
        if (targetTime <= store.timeAt(lo)) {
            return { lo, hi: Math.min(lo + 1, last), alpha: 0 };
        }
        if (targetTime >= store.timeAt(hi)) {
            return { lo: Math.max(hi - 1, 0), hi, alpha: 1 };
        }
        while (lo < hi - 1) {
            const mid = (lo + hi) >> 1;
            if (store.timeAt(mid) <= targetTime) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const tLo = store.timeAt(lo);
        const tHi = store.timeAt(hi);
        const span = tHi - tLo;
        const alpha = span > 0 ? (targetTime - tLo) / span : 0; // guard duplicate timestamps
        return { lo, hi, alpha };
    }

    seekToIndex(index) {
        this.currentStateIndex = index;
        this.currentTime = this.store.timeAt(index);
        this.updateScene();
    }

    stepForward() {
        if (this.isPlaying) return; // Ignore if playing
        const newIndex = (this.currentStateIndex + 1) % this.store.length;
        this.seekToIndex(newIndex);
        this.forceRedrawStaticElements();
    }

    stepBackward() {
        if (this.isPlaying) return; // Ignore if playing
        const newIndex =
            (this.currentStateIndex - 1 + this.store.length) % this.store.length;
        this.seekToIndex(newIndex);
        this.forceRedrawStaticElements();
    }

    goToTime(time) {
        // Clamp to the timeline's [first, last] timestamps.
        time = Math.min(Math.max(time, this.firstTime), this.firstTime + this.totalTime);
        if (this.app.uiState?.smoothInterpolation) {
            // Keep the exact scrubbed time (not snapped to the nearest frame) so
            // the interpolated path in updateScene() can render in-between poses;
            // currentStateIndex still tracks the nearest frame for index-snapped
            // consumers (BodyStateWindow, ScalarPlotter, ErrorMetrics, trails).
            this.currentTime = time;
            this.currentStateIndex = this.getStateIndexForTime(time);
            this.updateScene();
        } else {
            const index = this.getStateIndexForTime(time);
            this.seekToIndex(index);
        }
        if (!this.isPlaying) {
            this.forceRedrawStaticElements();
        }
    }

    // Returns true once recording has actually started, false if the browser
    // can't record (so the UI doesn't flip to "STOP" for nothing).
    startRecording() {
        if (this.isRecording) return false;

        // Reset animation to start; the recording always captures exactly one
        // full loop of content from the first frame, at whatever playback
        // speed is set (see captureFrame's auto-stop below).
        this.seekToIndex(0);

        if (!this.#startVideoRecording()) return false;

        this.isRecording = true;
        this.startTime = performance.now();
        this._recordedSeconds = 0;
        this._capturedFrames = 0;
        if (!this.isPlaying) {
            this.play();
        }
        return true;
    }

    // Sets up canvas.captureStream() + MediaRecorder for the webm/mp4 format.
    // Returns false (and leaves no half-initialized state behind) if the
    // browser lacks the needed APIs.
    #startVideoRecording() {
        const canvas = this.app.scene.renderer.domElement;
        if (typeof canvas.captureStream !== "function") {
            console.error("This browser does not support canvas.captureStream(); cannot record video.");
            return false;
        }

        const mimeType =
            this.recordingFormat === "mp4"
                ? pickSupportedMimeType(MP4_MIME_CANDIDATES)
                : pickSupportedMimeType(WEBM_MIME_CANDIDATES);
        if (!mimeType || typeof MediaRecorder === "undefined") {
            console.error("This browser does not support MediaRecorder; cannot record video.");
            return false;
        }

        // captureStream(0) puts the track in "manual" mode: it only produces a
        // new frame when track.requestFrame() is called, which captureFrame()
        // below does once per actually-rendered frame -- deterministic
        // frame-for-frame capture instead of a realtime capture racing the
        // simulation's own timestep. Fall back to a realtime 60fps stream if
        // requestFrame isn't supported (older browsers).
        const stream = canvas.captureStream(0);
        const [track] = stream.getVideoTracks();
        if (!track || typeof track.requestFrame !== "function") {
            this._captureTrack = null;
            stream.getTracks().forEach((t) => t.stop());
            this._mediaRecorder = new MediaRecorder(canvas.captureStream(60), { mimeType });
        } else {
            this._captureTrack = track;
            this._mediaRecorder = new MediaRecorder(stream, { mimeType });
        }

        this._recordingMimeType = mimeType;
        this._recordedChunks = [];
        this._mediaRecorder.ondataavailable = (event) => {
            if (event.data && event.data.size > 0) {
                this._recordedChunks.push(event.data);
            }
        };
        this._recordingStopped = new Promise((resolve) => {
            this._mediaRecorder.onstop = resolve;
        });
        this._mediaRecorder.start();
        return true;
    }

    // A windowed field (see WindowedField.js) just landed. While playing the
    // next tick picks it up anyway; paused, nothing would re-render the frame
    // the user scrubbed to, so redo it now (dropping the interpolation memo,
    // which was resolved without that field).
    onWindowLanded() {
        if (this.isPlaying || !this.store) return;
        this._resolvedCache = { lo: -1, hi: -1, frameLo: null, frameHi: null };
        this.updateScene();
    }

    stopRecording() {
        if (!this.isRecording) return;
        this.isRecording = false;
        this.startTime = null;

        this.#stopVideoRecording();
    }

    async #stopVideoRecording() {
        const recorder = this._mediaRecorder;
        if (!recorder) return;
        const stopped = this._recordingStopped;
        if (recorder.state !== "inactive") {
            recorder.stop();
        }
        await stopped;

        const chunks = this._recordedChunks || [];
        const mimeType = this._recordingMimeType || "video/webm";
        const blob = new Blob(chunks, { type: mimeType });
        downloadBlob(blob, `simview-recording.${extensionForMimeType(mimeType)}`);
        this.#clearVideoRecording();
    }

    #clearVideoRecording() {
        if (this._captureTrack) {
            this._captureTrack.stop();
        }
        this._mediaRecorder = null;
        this._captureTrack = null;
        this._recordedChunks = null;
        this._recordingMimeType = null;
        this._recordingStopped = null;
    }

    animate(now) {
        if (!this.isPlaying || !this.store) return;
        if (this.lastUpdateTime === null) {
            this.lastUpdateTime = now;
        }
        const dt = (now - this.lastUpdateTime) / 1000;
        this.lastUpdateTime = now;
        const advance = dt * this.playbackSpeed;
        if (this.isRecording) this._recordedSeconds += advance;
        if (this.totalTime > 0) {
            // Wrap within [firstTime, firstTime + totalTime).
            const elapsed = (this.currentTime - this.firstTime + advance) % this.totalTime;
            this.currentTime = this.firstTime + elapsed;
        } else {
            this.currentTime = this.firstTime; // Single-state scene: % would be NaN
        }
        const newStateIndex = this.getStateIndexForTime(this.currentTime);
        const indexChanged = newStateIndex !== this.currentStateIndex;
        this.currentStateIndex = newStateIndex;

        // The interpolated path renders every tick so bodies move smoothly
        // between states; index-snapped consumers (frame counter, body state
        // readouts) only refresh when the nearest frame actually changes.
        if (indexChanged || this.app.uiState?.smoothInterpolation) {
            this.updateScene();
        }
        if (indexChanged) {
            this.playbackControls?.animate(now);
            this.app.bodyStateWindow?.animate(now);
        }
    }

    captureFrame(now) {
        if (!this.isRecording) return;

        if (this._captureTrack) {
            // Manual-mode capture stream: see #startVideoRecording.
            this._captureTrack.requestFrame();
        }
        // Realtime (non-manual) MediaRecorder streams need no per-frame call
        // here -- the browser samples the canvas on its own timer.

        // Stop recording once one loop of content has played (content
        // seconds, not wall-clock, so 2x doesn't record two loops). Never on
        // the first captured tick: a single-frame scene (totalTime 0) would
        // stop before its frame landed, leaving an empty video.
        this._capturedFrames++;
        if (this._capturedFrames > 1 && this._recordedSeconds >= this.totalTime) {
            this.playbackControls.recordButton.click();
        }
    }

    // Single-frame screenshot (PlaybackControls camera button / "S" key) in
    // `screenshotFormat`, downloaded as `simview_t<currentTime>s.<ext>`. Re-renders synchronously
    // first so a capture between rAF ticks (e.g. right after a scrub) isn't
    // a stale frame.
    captureScreenshot() {
        const { scene, renderer } = this.app.scene;
        const camera = this.app.scene.camera;
        renderer.render(scene, camera);
        const canvas = renderer.domElement;
        canvas.toBlob((blob) => {
            if (!blob) {
                console.error("Screenshot capture failed: canvas.toBlob returned null.");
                return;
            }
            const time = this.currentTime.toFixed(3);
            // From the blob, not the request: a browser that can't encode
            // the type (e.g. WebP in older Safari) falls back to PNG.
            const ext = blob.type === "image/jpeg" ? "jpg" : blob.type.split("/")[1] || "png";
            downloadBlob(blob, `simview_t${time}s.${ext}`);
        }, `image/${this.screenshotFormat}`);
    }

    updateScene() {
        if (!this.app.bodies || this.currentStateIndex >= this.store.length) return;
        if (this.app.uiState?.smoothInterpolation && this.store.length > 1) {
            this.updateSceneInterpolated();
        } else {
            this.updateSceneSnapped();
        }
        this.app.polylines?.forEach((p) => p.update(this.currentStateIndex));
        this.applyTimeVisibility();
        if (this.app.scalarPlotter) {
            this.app.scalarPlotter.setEndIndex(this.currentStateIndex);
        }
    }

    // Time-ranged visibility (`visibleRanges` on bodies, static objects and
    // polylines): evaluated on currentTime so it also works while
    // interpolating between frames. Objects without ranges are left alone.
    applyTimeVisibility() {
        const t = this.currentTime;
        const apply = (obj) => {
            if (obj.visibleRanges) obj.setTimeVisible(isVisibleAt(obj.visibleRanges, t));
        };
        this.app.bodies?.forEach(apply);
        this.app.staticObjects?.forEach(apply);
        this.app.polylines?.forEach(apply);
    }

    // Renders the nearest recorded frame, no interpolation. Used whenever
    // smooth interpolation is turned off.
    updateSceneSnapped() {
        const state = this.store.getFrame(this.currentStateIndex);
        // Resolve parent-relative (rigid/articulated) transforms and expand
        // grouped names into ordinary absolute-world transforms, then update
        // each body.
        const resolved = resolveStateBodies(
            this.app.bodyMeta,
            this.app.bodyTopoOrder,
            this.app.batchManager.simBatches,
            state.bodies
        );
        resolved.forEach((resolvedBodyState, name) => {
            const body = this.app.bodies.get(name);
            if (body) {
                // Update the body state - this handles both batched and non-batched formats
                body.updateState(resolvedBodyState);
            }
        });
    }

    // Resolves the two frames bracketing this.currentTime (memoized by (lo, hi)
    // so consecutive ticks/scrubs within the same interval don't re-resolve),
    // then linearly interpolates position/vector attributes and slerps
    // orientation between them before handing each body its blended state.
    updateSceneInterpolated() {
        const { lo, hi, alpha } = this.getBracketingIndices(this.currentTime);

        let { frameLo, frameHi, names, snap } = this._resolvedCache;
        if (this._resolvedCache.lo !== lo || this._resolvedCache.hi !== hi || !names) {
            const simBatches = this.app.batchManager.simBatches;
            frameLo = resolveStateBodies(
                this.app.bodyMeta,
                this.app.bodyTopoOrder,
                simBatches,
                this.store.getFrame(lo).bodies
            );
            frameHi =
                hi === lo
                    ? frameLo
                    : resolveStateBodies(
                          this.app.bodyMeta,
                          this.app.bodyTopoOrder,
                          simBatches,
                          this.store.getFrame(hi).bodies
                      );
            // Union of body names resolved in either bracketing frame -- a
            // body only present in one (e.g. just appeared/disappeared this
            // frame) falls back to a nearest-frame snap for that body instead
            // of being dropped.
            names = new Set([...frameLo.keys(), ...frameHi.keys()]);
            // An episode starting at `hi` means `lo` belongs to the previous
            // run: blending across the reset would sweep bodies through
            // poses neither episode had, so snap instead.
            snap = hi > lo && (this.playbackControls?.episodes ?? []).some((e) => e.startIndex === hi);
            this._resolvedCache = { lo, hi, frameLo, frameHi, names, snap };
        }

        for (const name of names) {
            const body = this.app.bodies.get(name);
            if (!body) continue;

            const a = frameLo.get(name);
            const b = frameHi.get(name);
            if (!a || !b) {
                // Present in only one bracketing frame: nothing sensible to
                // interpolate against, snap to whichever exists.
                body.updateState(a || b);
                continue;
            }
            if (snap) {
                body.updateState(alpha <= 0.5 ? a : b); // same pick as getStateIndexForTime
                continue;
            }

            let scratch = this._interpScratch.get(name);
            if (!scratch) this._interpScratch.set(name, (scratch = {}));
            body.updateState(this.interpolateBodyState(a, b, alpha, scratch));
        }
    }

    // Blends two resolved bodyState entries (same shape resolveStateBodies
    // produces) into one interpolated bodyState: bodyTransform position lerp +
    // quaternion slerp (shortest path), optional vector attributes lerp'd,
    // everything else (contacts, and any other ragged field) snaps to
    // whichever frame alpha is closer to. `scratch` (a per-body object),
    // when given, holds rows reused across calls instead of new ones; the
    // result is then only valid until the next call with the same scratch.
    interpolateBodyState(a, b, alpha, scratch = null) {
        const out = { ...(alpha < 0.5 ? a : b) };

        if (a.bodyTransform && b.bodyTransform) {
            out.bodyTransform = interpolateTransformRows(
                rows(a.bodyTransform),
                rows(b.bodyTransform),
                alpha,
                scratch && (scratch.bodyTransform ??= [])
            );
        }

        for (const attr of INTERPOLATED_VECTOR_ATTRS) {
            if (!a[attr] || !b[attr]) continue;
            out[attr] = lerpVectorRows(rows(a[attr]), rows(b[attr]), alpha, scratch && (scratch[attr] ??= []));
        }

        return out;
    }

    dispose() {
        if (this.playbackControls) {
            this.playbackControls.dispose();
            this.playbackControls = null;
        }
        if (this.isRecording) {
            this.isRecording = false;
            // Stop without downloading: the viewer is being torn down.
            if (this._mediaRecorder && this._mediaRecorder.state !== "inactive") {
                this._mediaRecorder.stop();
            }
            this.#clearVideoRecording();
        }
    }
}
