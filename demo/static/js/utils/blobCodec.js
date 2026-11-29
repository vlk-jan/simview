// Decodes the inline `__b64__`-prefixed base64 float32 strings that
// add_trajectory(binary=True) embeds in per-body state fields, so huge
// float arrays don't travel as JSON text (see simview/columnar.py).
// Standalone `/blob/...` buffers are fetched by SimView.fetchBlobs instead.

// Per-body state fields that add_trajectory(binary=True) packs as float32
// `__b64__` blobs, with the trailing width used to reshape into per-batch rows.
export const STATE_FIELD_WIDTHS = {
    bodyTransform: 7,
    velocity: 3,
    angularVelocity: 3,
    force: 3,
    torque: 3,
};

// Decode a base64 float32 state field (little-endian, matching Python's "<f4";
// browsers only run on little-endian platforms) into an array of per-batch
// rows, e.g. [[x,y,z,w,qx,qy,qz], ...].
export function decodeStateField(str, width) {
    const bytes = Uint8Array.from(atob(str.slice(7)), (c) => c.charCodeAt(0)); // strip "__b64__"
    const floats = new Float32Array(bytes.buffer);
    if (floats.length % width !== 0) {
        // Mirrors Python's _decode_state_field_rows: a partial trailing row
        // means a corrupt/mis-sized field, not something to silently truncate.
        throw new Error(
            `Binary state field has ${floats.length} floats, not a multiple of width ${width}`
        );
    }
    return Array.from({ length: floats.length / width }, (_, r) =>
        Array.from(floats.subarray(r * width, (r + 1) * width))
    );
}

// JSON has no NaN, so a NaN pose written as a plain list arrives as null --
// which reads as 0 and would put the body at the origin. Restores the NaN a
// float32 blob carries, which Body.js hides.
function nullPoseToNaN(bodyTransform) {
    for (const row of Array.isArray(bodyTransform[0]) ? bodyTransform : [bodyTransform]) {
        if (!Array.isArray(row)) continue;
        for (let k = 0; k < row.length; k++) if (row[k] === null) row[k] = NaN;
    }
}

// Expand any binary-encoded per-body fields in a states chunk in place, so all
// downstream consumers see the same nested-array shape as plain JSON states.
export function decodeStatesChunk(chunk) {
    const widths = STATE_FIELD_WIDTHS;
    for (const state of chunk) {
        if (!state.bodies) continue;
        for (const bodyState of state.bodies) {
            for (const field in widths) {
                const v = bodyState[field];
                if (typeof v === "string" && v.startsWith("__b64__")) {
                    bodyState[field] = decodeStateField(v, widths[field]);
                }
            }
            if (Array.isArray(bodyState.bodyTransform)) nullPoseToNaN(bodyState.bodyTransform);
        }
    }
}
