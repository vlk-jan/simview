import {
    MAX_RESIDENT_WINDOWS,
    bytesPerFrame,
    framesPerWindow,
    windowByteRange,
    windowIndexFor,
    windowsToEvict,
    windowsToPrefetch,
} from "../utils/blobWindow.js";

// A failed window isn't refetched for this long: rowsAt runs every frame, so
// without it a dead URL (e.g. a blob token invalidated by a server restart)
// would be hit ~60 times a second.
export const RETRY_BACKOFF_MS = 5000;

// One columnar field fetched in windows around the playhead instead of whole,
// for long trajectories where the full (T, B, k) blob would be hundreds of
// megabytes. See utils/blobWindow.js for which fields qualify and why, and
// server.py's /blob endpoint for the Range support this relies on.
//
// `rowsAt(frameIndex)` is deliberately synchronous and may return null: the
// playback loop can't await, and every windowable field is an *optional*
// per-body attribute the viewer already tolerates missing from a frame (see
// Body.updateState). A miss therefore just means the arrow keeps its previous
// value for the frame or two until the window lands, rather than an error --
// while playing. Paused (a scrub into a non-resident window), nothing would
// re-render, so `onLanded` is called whenever a window arrives.
export class WindowedField {
    constructor(url, { totalFrames, batchCount, width, fetchImpl = null, onLanded = null }) {
        this.url = url;
        this.totalFrames = totalFrames;
        this.batchCount = batchCount;
        this.width = width;
        this.onLanded = onLanded;
        // Wrapped rather than stored bare: calling a plain `fetch` reference
        // as a method would invoke it with `this` set to this object, which
        // browsers reject outright ("Illegal invocation").
        this._fetch = fetchImpl ?? ((...args) => globalThis.fetch(...args));

        this.bytesPerFrame = bytesPerFrame(batchCount, width);
        this.windowFrames = framesPerWindow(this.bytesPerFrame);

        // windowIndex -> Float32Array covering that window's frames.
        this._windows = new Map();
        // windowIndex -> in-flight promise, so a window is only fetched once.
        this._pending = new Map();
        // windowIndex -> AbortController of its in-flight fetch.
        this._controllers = new Map();
        // Set once the server reports a blob of the wrong size: nothing in it
        // can be trusted, so the field stops fetching (see _fetchWindow).
        this._broken = false;
        // windowIndex -> Date.now() of its last failed fetch (see RETRY_BACKOFF_MS).
        this._failedAt = new Map();
        // windowIndex list, least recently used first.
        this._accessOrder = [];
        this._targetWindow = 0;
        this.fetchCount = 0;
    }

    // Per-batch rows for this frame (e.g. [[vx, vy, vz], ...]), or null when
    // the covering window isn't resident yet -- in which case the fetch is
    // started and the caller simply goes without this field for now.
    rowsAt(frameIndex) {
        if (frameIndex < 0 || frameIndex >= this.totalFrames) return null;
        this.ensureWindowsFor(frameIndex);

        const windowIndex = windowIndexFor(frameIndex, this.windowFrames);
        const data = this._windows.get(windowIndex);
        if (!data) return null;
        this._touch(windowIndex);

        const offset = (frameIndex - windowIndex * this.windowFrames) * this.batchCount;
        const rows = new Array(this.batchCount);
        for (let b = 0; b < this.batchCount; b++) {
            const base = (offset + b) * this.width;
            const row = new Array(this.width);
            for (let c = 0; c < this.width; c++) row[c] = data[base + c];
            rows[b] = row;
        }
        return rows;
    }

    // Kicks off fetches for the window containing `frameIndex` and the one
    // after it, so ordinary forward playback crosses a boundary into something
    // already loaded.
    ensureWindowsFor(frameIndex) {
        const wanted = windowsToPrefetch(
            frameIndex,
            this.windowFrames,
            this.totalFrames
        );
        this._targetWindow = wanted[0];
        this._abortSuperseded();
        for (const windowIndex of wanted) {
            this._fetchWindow(windowIndex);
        }
    }

    _touch(windowIndex) {
        const at = this._accessOrder.indexOf(windowIndex);
        if (at !== -1) this._accessOrder.splice(at, 1);
        this._accessOrder.push(windowIndex);
    }

    // Scrubbing starts a fetch for every window it passes over; without this
    // the window the playhead stopped on queues behind all of them. Keeps
    // target-1..target+2, which covers both bracketing frames' windows (and
    // their prefetches) when smooth playback reads lo and hi in turn.
    _abortSuperseded() {
        const target = this._targetWindow;
        for (const [windowIndex, controller] of this._controllers) {
            if (windowIndex >= target - 1 && windowIndex <= target + 2) continue;
            controller.abort();
            this._controllers.delete(windowIndex);
            this._pending.delete(windowIndex);
        }
    }

    _fetchWindow(windowIndex) {
        if (this._broken) return Promise.resolve();
        if (this._windows.has(windowIndex) || this._pending.has(windowIndex)) {
            return this._pending.get(windowIndex) ?? Promise.resolve();
        }
        const range = windowByteRange(
            windowIndex,
            this.windowFrames,
            this.totalFrames,
            this.bytesPerFrame
        );
        if (!range) return Promise.resolve();
        if (Date.now() - (this._failedAt.get(windowIndex) ?? -Infinity) < RETRY_BACKOFF_MS) {
            return Promise.resolve();
        }

        this.fetchCount++;
        const controller = new AbortController();
        const { signal } = controller;
        const promise = this._fetch(this.url, {
            headers: { Range: `bytes=${range.start}-${range.end}` },
            signal,
        })
            .then((response) => {
                if (!response.ok) {
                    throw new Error(
                        `Failed to fetch window ${windowIndex} of ${this.url}: ` +
                            `${response.status} ${response.statusText}`
                    );
                }
                // A 200 means something between us and the server (a proxy,
                // a static host) ignored the Range header and sent the whole
                // blob -- reading it as the window would show frames from the
                // start of the trajectory for every window but the first.
                if (response.status !== 206) {
                    throw new Error(
                        `Server ignored the Range request for window ${windowIndex} of ${this.url} ` +
                            `(status ${response.status}, expected 206)`
                    );
                }
                // "bytes start-end/total": the same length check
                // StateStore.validateColumnar does for a fully-fetched blob.
                const total = Number(response.headers?.get?.("Content-Range")?.split("/")[1]);
                const expectedTotal = this.totalFrames * this.bytesPerFrame;
                if (Number.isFinite(total) && total !== expectedTotal) {
                    this._broken = true;
                    throw new Error(
                        `Windowed field ${this.url} is ${total} bytes; expected ${expectedTotal} ` +
                            `(${this.totalFrames} frames x ${this.batchCount} batches x ${this.width} float32)`
                    );
                }
                return response.arrayBuffer();
            })
            .then((buffer) => {
                if (signal.aborted) return; // superseded while the body arrived
                const expectedBytes = range.end - range.start + 1;
                if (buffer.byteLength !== expectedBytes) {
                    throw new Error(
                        `Short Range response for window ${windowIndex} of ${this.url} ` +
                            `(received ${buffer.byteLength} bytes, expected ${expectedBytes})`
                    );
                }
                this._windows.set(windowIndex, new Float32Array(buffer)); // little-endian "<f4"
                this._failedAt.delete(windowIndex);
                this._touch(windowIndex);
                this._evict();
                if (this.onLanded) this.onLanded();
            })
            .catch((error) => {
                if (signal.aborted) return; // superseded, not failed: no backoff
                // Non-fatal by design: the field is optional per frame, so a
                // failed window degrades to "no arrow" rather than a broken
                // viewer. Logged so it isn't silent.
                console.error(error);
                this._failedAt.set(windowIndex, Date.now());
            })
            .finally(() => {
                // An aborted fetch's entries may already belong to a refetch.
                if (this._pending.get(windowIndex) === promise) this._pending.delete(windowIndex);
                if (this._controllers.get(windowIndex) === controller) this._controllers.delete(windowIndex);
            });

        this._pending.set(windowIndex, promise);
        this._controllers.set(windowIndex, controller);
        return promise;
    }

    // Drops least-recently-used windows beyond MAX_RESIDENT_WINDOWS, never the
    // playhead's window or the one prefetched after it.
    _evict() {
        const keep = windowsToPrefetch(
            this._targetWindow * this.windowFrames,
            this.windowFrames,
            this.totalFrames
        );
        for (const windowIndex of windowsToEvict(
            this._accessOrder,
            keep,
            MAX_RESIDENT_WINDOWS
        )) {
            this._windows.delete(windowIndex);
            const at = this._accessOrder.indexOf(windowIndex);
            if (at !== -1) this._accessOrder.splice(at, 1);
        }
    }

    // How much of the field is actually in memory, for tests and debugging.
    get residentWindows() {
        return this._windows.size;
    }
}
