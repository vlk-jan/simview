// Abstraction over the two wire shapes `/states` can come back as (see
// columnar.py::columnarize_states and docs/dev/json-format.md):
//
//  - legacy: a plain JSON array of per-frame state objects, used for scenes
//    the server can't safely columnarize.
//  - columnar (wire format v4): `{times, bodies, scalars}` where each body's
//    numeric fields and each scalar are a single whole-trajectory Float32Array
//    (shape (T, B, k) / (T, B), row-major) fetched from a `/blob/...` URL.
//
// Consumers (AnimationController, SimView, ScalarPlotter, ...) only ever see
// this common API, so the rest of the viewer doesn't need to know which wire
// shape the current scene used.

// Per-body numeric fields packed as whole-trajectory (T, B, k) blobs, with
// their trailing per-batch-row width. Matches STATE_FIELD_WIDTHS in
// blobCodec.js (the per-frame equivalent) and in columnar.py.
const COLUMNAR_FIELD_WIDTHS = {
    bodyTransform: 7,
    velocity: 3,
    angularVelocity: 3,
    force: 3,
    torque: 3,
};

// Index of the first frame whose time is below the previous frame's, or -1.
// States are specified as time-ordered; nothing on the Python side enforces
// it, and an unsorted timeline silently breaks the playback binary search.
export function firstNonMonotonicIndex(timeAt, length, from = 1) {
    for (let i = Math.max(1, from); i < length; i++) {
        if (timeAt(i) < timeAt(i - 1)) return i;
    }
    return -1;
}

function warnIfNonMonotonic(store, from) {
    if (store._warnedOrder) return;
    const i = firstNonMonotonicIndex((k) => store.timeAt(k), store.length, from);
    if (i < 0) return;
    store._warnedOrder = true;
    console.warn(
        `State times are not monotonic (frame ${i}: ${store.timeAt(i)} < ${store.timeAt(i - 1)}); ` +
            "playback and plots assume time-ordered states."
    );
}

// A server serves an on-disk columnar file as-is, so the blobs are validated
// here (the way Python's expand_columnar_states does) instead of reading
// `undefined` past the end and rendering NaN poses.
function validateColumnar(times, bodies, scalars, simBatches) {
    const T = times.length;
    const B = simBatches;
    for (const body of bodies) {
        for (const field in body.fields) {
            const value = body.fields[field];
            const width = COLUMNAR_FIELD_WIDTHS[field];
            if (!width) {
                throw new Error(`Unknown columnar state field "${field}" on body "${body.name}"`);
            }
            // A WindowedField's blob isn't here to measure (it checks the
            // size the server reports on its first range response); its
            // declared shape still has to match this store's.
            if (value && typeof value.rowsAt === "function") {
                if (value.totalFrames !== T || value.batchCount !== B || value.width !== width) {
                    throw new Error(
                        `Windowed field "${field}" of body "${body.name}" is shaped ` +
                            `${value.totalFrames} x ${value.batchCount} x ${value.width}; ` +
                            `expected ${T} frames x ${B} batches x ${width}`
                    );
                }
                continue;
            }
            if (value.length !== T * B * width) {
                throw new Error(
                    `Columnar field "${field}" of body "${body.name}" has ${value.length} floats; ` +
                        `expected ${T * B * width} (${T} frames x ${B} batches x ${width})`
                );
            }
        }
    }
    for (const name in scalars) {
        if (scalars[name].length !== T * B) {
            throw new Error(
                `Columnar scalar "${name}" has ${scalars[name].length} floats; ` +
                    `expected ${T * B} (${T} frames x ${B} batches)`
            );
        }
    }
}

export class ColumnarStateStore {
    // `bodies`: [{name, fields: {fieldName: Float32Array}, contacts?}], each
    // fields Float32Array already reshaped to flat (T * B * k) row-major.
    // `scalars`: {scalarName: Float32Array}, each flat (T * B) row-major.
    constructor({ times, bodies, scalars }, simBatches) {
        validateColumnar(times, bodies, scalars, simBatches);
        this.times = times;
        this._bodies = bodies;
        this._scalars = scalars;
        this.simBatches = simBatches;
        warnIfNonMonotonic(this, 1);
        // Single-frame memo: playback only ever touches one frame at a time,
        // so materializing the whole timeline into legacy-shaped objects up
        // front would defeat the point of storing it columnar in the first place.
        this._memoIndex = -1;
        this._memoFrame = null;
    }

    get length() {
        return this.times.length;
    }

    timeAt(i) {
        return this.times[i];
    }

    lastTime() {
        return this.times[this.times.length - 1];
    }

    // Slices one body's field at frame `i` into an array of per-batch rows,
    // e.g. bodyTransform -> [[x,y,z,w,qx,qy,qz], ...] (one row per batch).
    _sliceField(flatArray, width, i) {
        const B = this.simBatches;
        const base = i * B * width;
        const rows = new Array(B);
        for (let b = 0; b < B; b++) {
            const rowBase = base + b * width;
            const row = new Array(width);
            for (let c = 0; c < width; c++) row[c] = flatArray[rowBase + c];
            rows[b] = row;
        }
        return rows;
    }

    getFrame(i) {
        if (i === this._memoIndex) return this._memoFrame;

        const state = { time: this.times[i], bodies: [] };
        // Set when a windowed field wasn't resident yet, so this frame isn't
        // memoized -- otherwise coming back to it after the window landed
        // would keep serving the incomplete version.
        let incomplete = false;
        for (const body of this._bodies) {
            const bodyState = { name: body.name };
            for (const field in body.fields) {
                const value = body.fields[field];
                // A windowed field (see WindowedField.js) returns its rows
                // directly, or null while the covering window is still in
                // flight -- in which case the key is left off entirely, which
                // consumers already treat as "not provided this frame".
                if (value && typeof value.rowsAt === "function") {
                    const rows = value.rowsAt(i);
                    if (rows) bodyState[field] = rows;
                    else incomplete = true;
                    continue;
                }
                bodyState[field] = this._sliceField(
                    value,
                    COLUMNAR_FIELD_WIDTHS[field],
                    i
                );
            }
            if (body.contacts) {
                bodyState.contacts = body.contacts[i] ?? null;
            }
            state.bodies.push(bodyState);
        }
        for (const name in this._scalars) {
            const flat = this._scalars[name];
            const B = this.simBatches;
            const base = i * B;
            state[name] = Array.from(flat.subarray(base, base + B));
        }

        if (!incomplete) {
            this._memoIndex = i;
            this._memoFrame = state;
        }
        return state;
    }

    // Frame `i` carrying only each body's bodyTransform. For whole-run walks
    // (trail/error-metric histories) that never read the windowed fields:
    // getFrame() would start a Range fetch for every window of every one.
    getTransformFrame(i) {
        const bodies = [];
        for (const body of this._bodies) {
            const value = body.fields.bodyTransform;
            const entry = { name: body.name };
            if (value && typeof value.rowsAt === "function") {
                const rows = value.rowsAt(i);
                if (rows) entry.bodyTransform = rows;
            } else if (value) {
                entry.bodyTransform = this._sliceField(value, COLUMNAR_FIELD_WIDTHS.bodyTransform, i);
            }
            bodies.push(entry);
        }
        return { time: this.times[i], bodies };
    }

    // Per-batch series for the scalar plotter: one per-frame value array per
    // batch, indexed like `times`.
    // `simBatches` is accepted (and ignored) for API parity with
    // LegacyStateStore.getScalarSeries -- the columnar store already knows
    // its own batch count.
    getScalarSeries(name, _simBatches) {
        const flat = this._scalars[name];
        const B = this.simBatches;
        const series = new Array(B).fill().map(() => new Array(this.length));
        for (let i = 0; i < this.length; i++) {
            const base = i * B;
            for (let b = 0; b < B; b++) {
                series[b][i] = flat[base + b];
            }
        }
        return series;
    }
}

export class LegacyStateStore {
    // `statesArray`: the classic array of per-frame state objects (already
    // decoded -- __b64__ fields expanded via decodeStatesChunk).
    constructor(statesArray) {
        this._states = statesArray;
        warnIfNonMonotonic(this, 1);
    }

    get length() {
        return this._states.length;
    }

    // Recomputed on every access rather than cached, since `append()` can grow
    // `_states` after this store is already in use (live streaming) -- plain
    // arrays are cheap enough here that a stale cache isn't worth the risk.
    get times() {
        return this._states.map((s) => s.time);
    }

    timeAt(i) {
        return this._states[i].time;
    }

    lastTime() {
        return this._states[this._states.length - 1].time;
    }

    getFrame(i) {
        return this._states[i];
    }

    getTransformFrame(i) {
        return this._states[i];
    }

    // `simBatches` is passed explicitly: the legacy shape records no batch
    // count of its own (callers use app.batchManager.simBatches).
    getScalarSeries(name, simBatches) {
        // A frame missing the scalar (or a batch's value) is a NaN gap, as
        // in the columnar store and the live path (utils/scalarSeries.js).
        const series = new Array(simBatches).fill().map(() => []);
        for (const state of this._states) {
            const values = state[name];
            for (let b = 0; b < simBatches; b++) {
                series[b].push(values?.[b] ?? NaN);
            }
        }
        return series;
    }

    // Grows the store in place with an already-decoded chunk of new frames
    // (live-streaming support -- see SimView.processStatesChunk). Returns the
    // index of the first newly-appended frame.
    append(chunk) {
        const startIndex = this._states.length;
        this._states.push(...chunk);
        warnIfNonMonotonic(this, startIndex);
        return startIndex;
    }
}
