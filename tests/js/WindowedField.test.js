import { describe, expect, it, vi } from "vitest";
import { RETRY_BACKOFF_MS, WindowedField } from "../../simview/static/js/components/WindowedField.js";

// A fake blob server: serves float32 data from an in-memory buffer, honoring
// the Range header the way simview/server.py's /blob endpoint does, and
// recording every range it was asked for.
function fakeBlobServer(totalFrames, batchCount, width) {
    const values = new Float32Array(totalFrames * batchCount * width);
    for (let i = 0; i < values.length; i++) values[i] = i;
    const bytes = new Uint8Array(values.buffer);
    const requests = [];

    const fetchImpl = (url, options) => {
        const header = options?.headers?.Range ?? "";
        const [startText, endText] = header.replace("bytes=", "").split("-");
        const start = Number(startText);
        const end = Number(endText);
        requests.push({ start, end });
        const slice = bytes.slice(start, end + 1);
        return Promise.resolve({
            ok: true,
            status: 206,
            statusText: "Partial Content",
            arrayBuffer: () => Promise.resolve(slice.buffer),
        });
    };
    return { values, requests, fetchImpl };
}

// Enough frames that the field spans several windows at this width: at
// 8 batches x 3 floats = 96 bytes/frame, a window holds the 8192-frame cap.
const TOTAL_FRAMES = 30000;
const BATCHES = 8;
const WIDTH = 3;

function makeField(overrides = {}) {
    const server = fakeBlobServer(TOTAL_FRAMES, BATCHES, WIDTH);
    const field = new WindowedField("/blob/tok/0", {
        totalFrames: TOTAL_FRAMES,
        batchCount: BATCHES,
        width: WIDTH,
        fetchImpl: server.fetchImpl,
        ...overrides,
    });
    return { field, server };
}

// The value the fake server holds for (frame, batch, component).
function expectedValue(frame, batch, component) {
    return (frame * BATCHES + batch) * WIDTH + component;
}

describe("WindowedField", () => {
    it("returns null on the first read and fetches the covering window", async () => {
        const { field, server } = makeField();

        expect(field.rowsAt(0)).toBe(null);
        expect(server.requests.length).toBeGreaterThan(0);
        expect(server.requests[0].start).toBe(0);
    });

    it("serves correct rows once the window has landed", async () => {
        const { field } = makeField();
        field.rowsAt(0);
        await field.ensureWindowsFor(0);
        await new Promise((resolve) => setTimeout(resolve, 0));

        const rows = field.rowsAt(3);
        expect(rows).toHaveLength(BATCHES);
        expect(rows[0]).toEqual([
            expectedValue(3, 0, 0),
            expectedValue(3, 0, 1),
            expectedValue(3, 0, 2),
        ]);
        expect(rows[BATCHES - 1][2]).toBe(expectedValue(3, BATCHES - 1, 2));
    });

    it("serves rows from a later window with the right frame offset", async () => {
        const { field } = makeField();
        const frame = field.windowFrames + 5; // second window
        field.rowsAt(frame);
        await new Promise((resolve) => setTimeout(resolve, 0));

        const rows = field.rowsAt(frame);
        expect(rows[1]).toEqual([
            expectedValue(frame, 1, 0),
            expectedValue(frame, 1, 1),
            expectedValue(frame, 1, 2),
        ]);
    });

    it("fetches each window only once, however often it is read", async () => {
        const { field, server } = makeField();
        field.rowsAt(0);
        await new Promise((resolve) => setTimeout(resolve, 0));
        const afterFirst = server.requests.length;

        for (let i = 0; i < 50; i++) field.rowsAt(i);
        await new Promise((resolve) => setTimeout(resolve, 0));

        expect(server.requests.length).toBe(afterFirst);
    });

    it("prefetches the next window so playback doesn't stall at the boundary", async () => {
        const { field, server } = makeField();
        field.rowsAt(0);
        await new Promise((resolve) => setTimeout(resolve, 0));

        // Window 0 and window 1 both requested up front.
        const starts = server.requests.map((r) => r.start).sort((a, b) => a - b);
        expect(starts).toContain(0);
        expect(starts).toContain(field.windowFrames * field.bytesPerFrame);

        // So the first frame of window 1 is already available.
        expect(field.rowsAt(field.windowFrames)).not.toBe(null);
    });

    it("evicts old windows instead of accumulating the whole trajectory", async () => {
        const { field } = makeField();
        // Walk far enough to touch many windows.
        for (let w = 0; w < 4; w++) {
            field.rowsAt(w * field.windowFrames);
            await new Promise((resolve) => setTimeout(resolve, 0));
        }
        expect(field.residentWindows).toBeLessThanOrEqual(3);
    });

    it("bounds the cache when an old window lands after a scrub", async () => {
        const server = fakeBlobServer(TOTAL_FRAMES, BATCHES, WIDTH);
        const release = [];
        const fetchImpl = (url, options) =>
            new Promise((resolve) => {
                release.push(() =>
                    resolve(server.fetchImpl(url, options))
                );
            });
        const field = new WindowedField("/blob/tok/0", {
            totalFrames: TOTAL_FRAMES,
            batchCount: BATCHES,
            width: WIDTH,
            fetchImpl,
        });

        field.rowsAt(0);
        field.rowsAt(20 * field.windowFrames);
        const old = release.splice(0, 2);
        for (const resolve of release.splice(0, 2)) resolve();
        await new Promise((resolve) => setTimeout(resolve, 0));
        for (const resolve of old) resolve();
        await new Promise((resolve) => setTimeout(resolve, 0));

        expect(field.residentWindows).toBeLessThanOrEqual(3);
    });

    it("returns null outside the trajectory rather than reading past the end", () => {
        const { field } = makeField();
        expect(field.rowsAt(-1)).toBe(null);
        expect(field.rowsAt(TOTAL_FRAMES)).toBe(null);
    });

    it("clamps the last window's range to the end of the blob", async () => {
        const { field, server } = makeField();
        field.rowsAt(TOTAL_FRAMES - 1);
        await new Promise((resolve) => setTimeout(resolve, 0));

        const totalBytes = TOTAL_FRAMES * field.bytesPerFrame;
        for (const request of server.requests) {
            expect(request.end).toBeLessThan(totalBytes);
        }
        expect(field.rowsAt(TOTAL_FRAMES - 1)).not.toBe(null);
    });

    it("survives a failed window fetch without throwing", async () => {
        const failing = () =>
            Promise.resolve({ ok: false, status: 500, statusText: "Boom" });
        const field = new WindowedField("/blob/tok/0", {
            totalFrames: TOTAL_FRAMES,
            batchCount: BATCHES,
            width: WIDTH,
            fetchImpl: failing,
        });

        expect(() => field.rowsAt(0)).not.toThrow();
        await new Promise((resolve) => setTimeout(resolve, 0));
        // Still null -- the field is optional per frame, so the viewer just
        // goes without it rather than breaking.
        expect(field.rowsAt(0)).toBe(null);
    });

    it("backs off after a failed window instead of refetching every frame", async () => {
        let calls = 0;
        const failing = () => {
            calls++;
            return Promise.resolve({ ok: false, status: 404, statusText: "Gone" });
        };
        const originalError = console.error;
        console.error = () => {};
        vi.useFakeTimers({ toFake: ["Date"] });
        try {
            const field = new WindowedField("/blob/tok/0", {
                totalFrames: TOTAL_FRAMES,
                batchCount: BATCHES,
                width: WIDTH,
                fetchImpl: failing,
            });
            field.rowsAt(0); // current window + prefetched next
            await new Promise((resolve) => setTimeout(resolve, 0));
            expect(calls).toBe(2);
            for (let i = 0; i < 10; i++) field.rowsAt(0);
            await new Promise((resolve) => setTimeout(resolve, 0));
            expect(calls).toBe(2);
            vi.advanceTimersByTime(RETRY_BACKOFF_MS);
            field.rowsAt(0);
            expect(calls).toBe(4);
        } finally {
            vi.useRealTimers();
            console.error = originalError;
        }
    });
});

describe("WindowedField Range handling", () => {
    it("rejects a short 206 response instead of padding it with undefined values", async () => {
        const fetchImpl = () =>
            Promise.resolve({
                ok: true,
                status: 206,
                statusText: "Partial Content",
                arrayBuffer: () => Promise.resolve(new ArrayBuffer(4)),
            });
        const errors = [];
        const originalError = console.error;
        console.error = (e) => errors.push(e);
        try {
            const field = new WindowedField("/blob/tok/0", {
                totalFrames: TOTAL_FRAMES,
                batchCount: BATCHES,
                width: WIDTH,
                fetchImpl,
            });
            field.rowsAt(0);
            await new Promise((resolve) => setTimeout(resolve, 0));
            expect(field.rowsAt(0)).toBe(null);
            expect(String(errors[0])).toMatch(/Short Range response/);
        } finally {
            console.error = originalError;
        }
    });

    it("rejects a 200 response (server ignored Range) instead of using it as the window", async () => {
        const server = fakeBlobServer(TOTAL_FRAMES, BATCHES, WIDTH);
        const fetchImpl = (url, options) =>
            server.fetchImpl(url, options).then((r) => ({ ...r, status: 200, statusText: "OK" }));
        const errors = [];
        const originalError = console.error;
        console.error = (e) => errors.push(e);
        try {
            const field = new WindowedField("/blob/tok/0", {
                totalFrames: TOTAL_FRAMES,
                batchCount: BATCHES,
                width: WIDTH,
                fetchImpl,
            });
            field.rowsAt(0);
            await new Promise((resolve) => setTimeout(resolve, 0));
            expect(field.rowsAt(0)).toBe(null);
            expect(String(errors[0])).toMatch(/ignored the Range/);
        } finally {
            console.error = originalError;
        }
    });

    it("calls onLanded once a window arrives", async () => {
        const server = fakeBlobServer(TOTAL_FRAMES, BATCHES, WIDTH);
        let landed = 0;
        const field = new WindowedField("/blob/tok/0", {
            totalFrames: TOTAL_FRAMES,
            batchCount: BATCHES,
            width: WIDTH,
            fetchImpl: server.fetchImpl,
            onLanded: () => landed++,
        });
        field.rowsAt(0); // prefetches the current window and the next
        await new Promise((resolve) => setTimeout(resolve, 0));
        expect(landed).toBe(2);
        expect(field.rowsAt(0)).not.toBe(null);
    });
});

describe("WindowedField superseded fetches", () => {
    it("aborts in-flight windows a scrub has moved away from, without backing them off", async () => {
        const signals = new Map();
        const fetchImpl = (url, options) => {
            const start = Number(options.headers.Range.replace("bytes=", "").split("-")[0]);
            signals.set(start, options.signal);
            // Like a real fetch, an abort rejects; otherwise it never settles here.
            return new Promise((_, reject) =>
                options.signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")))
            );
        };
        const field = new WindowedField("/blob/tok/0", {
            totalFrames: TOTAL_FRAMES,
            batchCount: BATCHES,
            width: WIDTH,
            fetchImpl,
        });
        const startOf = (w) => w * field.windowFrames * field.bytesPerFrame;

        field.rowsAt(0); // windows 0, 1
        field.rowsAt(3 * field.windowFrames); // scrub to the last window: 0 is out of range
        await new Promise((resolve) => setTimeout(resolve, 0));
        expect(signals.get(startOf(0)).aborted).toBe(true);
        expect(signals.get(startOf(3)).aborted).toBe(false);
        // Window 2 (target - 1) is kept for the interpolated read of the previous frame.
        expect(field._pending.has(0)).toBe(false);
        expect(field._failedAt.size).toBe(0);
        // Coming back refetches it at once.
        const before = field.fetchCount;
        field.rowsAt(0);
        expect(field.fetchCount).toBeGreaterThan(before);
    });

    it("drops a superseded window's data even if its body still arrives", async () => {
        const server = fakeBlobServer(TOTAL_FRAMES, BATCHES, WIDTH);
        const release = [];
        const fetchImpl = (url, options) => new Promise((resolve) => release.push(() => resolve(server.fetchImpl(url, options))));
        const field = new WindowedField("/blob/tok/0", {
            totalFrames: TOTAL_FRAMES,
            batchCount: BATCHES,
            width: WIDTH,
            fetchImpl,
        });
        field.rowsAt(0);
        field.rowsAt(3 * field.windowFrames);
        release.forEach((resolve) => resolve());
        await new Promise((resolve) => setTimeout(resolve, 0));
        expect(field._windows.has(0)).toBe(false);
        expect(field.rowsAt(3 * field.windowFrames)).not.toBe(null);
    });

    it("disables itself when the server reports a blob of the wrong size", async () => {
        const server = fakeBlobServer(TOTAL_FRAMES, BATCHES, WIDTH);
        const fetchImpl = (url, options) =>
            server.fetchImpl(url, options).then((r) => ({ ...r, headers: { get: () => "bytes 0-1/12" } }));
        const errors = [];
        const originalError = console.error;
        console.error = (e) => errors.push(e);
        try {
            const field = new WindowedField("/blob/tok/0", {
                totalFrames: TOTAL_FRAMES,
                batchCount: BATCHES,
                width: WIDTH,
                fetchImpl,
            });
            field.rowsAt(0);
            await new Promise((resolve) => setTimeout(resolve, 0));
            expect(String(errors[0])).toMatch(/is 12 bytes; expected/);
            const count = field.fetchCount;
            field.rowsAt(5 * field.windowFrames);
            expect(field.fetchCount).toBe(count);
            expect(field.rowsAt(0)).toBe(null);
        } finally {
            console.error = originalError;
        }
    });
});
