import * as THREE from "three";

// Pure helpers for smooth interpolated playback (see AnimationController.js).
// Every function here takes two arrays of per-batch rows (row shape depends
// on the field -- 7-wide [x,y,z,w,qx,qy,qz] for bodyTransform, 3-wide for
// plain vector attributes like velocity) plus alpha in [0, 1], and returns a
// new array of interpolated rows. Row counts of `rowsA`/`rowsB` may differ
// (e.g. a body only present in one of the two bracketing frames); rows
// beyond the shorter array's length pass through unchanged from the longer
// one, matching how the rest of the viewer already clamps batch indices.

const _qa = new THREE.Quaternion();
const _qb = new THREE.Quaternion();

// Linearly interpolates a single 3-vector row: [x, y, z]. Writes into `out`
// when given (the smooth-playback hot path reuses its rows), else a new array.
export function lerpVector3Row(a, b, alpha, out = new Array(3)) {
    out[0] = a[0] + (b[0] - a[0]) * alpha;
    out[1] = a[1] + (b[1] - a[1]) * alpha;
    out[2] = a[2] + (b[2] - a[2]) * alpha;
    return out;
}

// Applies `rowFn` across per-batch rows. With `out` (an array this module
// owns -- every row in it is a scratch row), rows are written in place and
// extra rows are copied rather than referenced, so the next call can reuse
// them without overwriting the caller's input.
function mapRows(rowsA, rowsB, alpha, out, rowFn) {
    if (!rowsA || !rowsB) return rowsA || rowsB;
    const n = Math.min(rowsA.length, rowsB.length);
    const len = Math.max(rowsA.length, rowsB.length);
    const result = out ?? new Array(len);
    result.length = len;
    for (let i = 0; i < n; i++) {
        result[i] = rowFn(rowsA[i], rowsB[i], alpha, out ? (result[i] ??= []) : undefined);
    }
    for (let i = n; i < len; i++) {
        const src = rowsA[i] ?? rowsB[i];
        if (!out) {
            result[i] = src;
            continue;
        }
        const row = (result[i] ??= []);
        row.length = src.length;
        for (let k = 0; k < src.length; k++) row[k] = src[k];
    }
    return result;
}

// Interpolates an array of 3-vector rows (one per batch) by plain lerp.
export function lerpVectorRows(rowsA, rowsB, alpha, out = null) {
    return mapRows(rowsA, rowsB, alpha, out, lerpVector3Row);
}

// Interpolates a single bodyTransform row [x, y, z, w, qx, qy, qz]: position
// lerp, quaternion slerp with shortest-path handling (negate one quaternion
// when the dot product is negative, since q and -q represent the same
// rotation but naive slerp between them takes the long way around).
export function interpolateTransformRow(a, b, alpha, out = new Array(7)) {
    const px = a[0] + (b[0] - a[0]) * alpha;
    const py = a[1] + (b[1] - a[1]) * alpha;
    const pz = a[2] + (b[2] - a[2]) * alpha;

    _qa.set(a[4], a[5], a[6], a[3]); // THREE.Quaternion.set(x, y, z, w)
    _qb.set(b[4], b[5], b[6], b[3]);
    if (_qa.dot(_qb) < 0) {
        _qb.set(-b[4], -b[5], -b[6], -b[3]);
    }
    _qa.slerp(_qb, alpha);

    out[0] = px;
    out[1] = py;
    out[2] = pz;
    out[3] = _qa.w;
    out[4] = _qa.x;
    out[5] = _qa.y;
    out[6] = _qa.z;
    return out;
}

// Interpolates an array of bodyTransform rows (one per batch).
export function interpolateTransformRows(rowsA, rowsB, alpha, out = null) {
    return mapRows(rowsA, rowsB, alpha, out, interpolateTransformRow);
}
