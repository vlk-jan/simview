import { beforeEach, describe, expect, it } from "vitest";

// config.js reads window.devicePixelRatio at module load time (same stub
// Terrain.test.js/AnimationController.test.js use). Body.js's points
// representation always requests a texture (BODY_CONFIG.points.texture in
// config.js), so THREE.TextureLoader().load() needs a minimal `document`
// too -- it only calls createElementNS('img') + add/removeEventListener,
// never actually resolves the image, which is fine: tests here don't need
// real texture pixels, just a Body that constructs without throwing.
globalThis.window ??= { devicePixelRatio: 1 };
globalThis.document ??= {
    createElementNS: () => ({
        addEventListener() {},
        removeEventListener() {},
    }),
};
const { Body } = await import("../../simview/static/js/objects/Body.js");
const { getCallableFromColorMapName } = await import("../../simview/static/js/objects/colormap.js");

function fakeApp(simBatches = 1) {
    return {
        batchManager: {
            simBatches,
            getBatchOffset: () => ({ x: 0, y: 0, z: 0 }),
        },
        uiState: {
            bodyVisualizationMode: "points",
            axesVisible: false,
            attributeVisible: {},
        },
        animationController: null,
    };
}

// 4 points in a line, embedding chosen so points 0/1 are near-identical
// vectors (cosine ~1) and points 2/3 point the opposite way (cosine ~-1),
// giving recolorBySimilarity something unambiguous to distinguish.
const N = 4;
const K = 3;
const POINTS = new Float32Array([0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0]);
const COLORS = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0]);
const EMBEDDING = new Float32Array([
    1, 0, 0, // point 0
    2, 0, 0, // point 1 -- same direction as 0, cosine sim = 1
    0, 1, 0, // point 2 -- orthogonal to 0, cosine sim = 0
    -1, 0, 0, // point 3 -- opposite of 0, cosine sim = -1
]);

function makePointcloudBodyData(overrides = {}) {
    return {
        name: "wi_features",
        shape: {
            type: "pointcloud",
            points: POINTS,
            ...overrides,
        },
    };
}

describe("Body pointcloud color/embedding", () => {
    it("constructs cleanly under Node for a plain pointcloud body (no color/embedding)", () => {
        const body = new Body(makePointcloudBodyData(), fakeApp());
        expect(body.pointCount).toBe(N);
        expect(body.pointColors).toBeNull();
        expect(body.pointEmbedding).toBeNull();
        expect(body.embeddingDim).toBe(0);
    });

    it("hasPose: a static point cloud has none until it gets per-frame states", () => {
        const body = new Body(makePointcloudBodyData(), fakeApp());
        expect(body.hasPose).toBe(false);
        body.validStates = 3;
        expect(body.hasPose).toBe(true);
    });

    it("decodes shape.color/shape.embedding and infers embeddingDim from flat length", () => {
        const body = new Body(
            makePointcloudBodyData({ color: COLORS, embedding: EMBEDDING }),
            fakeApp()
        );
        expect(body.pointColors).toEqual(COLORS);
        expect(body.pointEmbedding).toEqual(EMBEDDING);
        expect(body.embeddingDim).toBe(K);
    });

    it("applies the static color as the initial per-point color buffer", () => {
        const body = new Body(
            makePointcloudBodyData({ color: COLORS }),
            fakeApp()
        );
        const points = body.representations.points[0];
        expect(points.material.vertexColors).toBe(true);
        const attr = points.geometry.getAttribute("color");
        expect(Array.from(attr.array)).toEqual(Array.from(COLORS));
    });

    it("tags each batch's points object with bodyName/batchIndex for raycast resolution", () => {
        const body = new Body(makePointcloudBodyData(), fakeApp(2));
        for (let i = 0; i < 2; i++) {
            const points = body.representations.points[i];
            expect(points.userData.bodyName).toBe("wi_features");
            expect(points.userData.batchIndex).toBe(i);
        }
    });

    describe("recolorBySimilarity / resetPointColors", () => {
        let body;
        beforeEach(() => {
            body = new Body(
                makePointcloudBodyData({ color: COLORS, embedding: EMBEDDING }),
                fakeApp()
            );
        });

        it("does nothing (no throw) when there's no embedding", () => {
            const bodyNoEmbed = new Body(
                makePointcloudBodyData({ color: COLORS }),
                fakeApp()
            );
            expect(() => bodyNoEmbed.recolorBySimilarity(0)).not.toThrow();
        });

        it("colors the query point itself at the top of the colormap (cosine = 1)", () => {
            body.recolorBySimilarity(0, "grayscale");
            const attr = body.representations.points[0].geometry.getAttribute("color");
            // grayscale colormap: value -> (value, value, value); cosine=1 -> value=1
            expect(attr.array[0]).toBeCloseTo(1, 5);
            expect(attr.array[1]).toBeCloseTo(1, 5);
            expect(attr.array[2]).toBeCloseTo(1, 5);
        });

        it("colors a same-direction point identically to the query (point 1, cosine ~1)", () => {
            body.recolorBySimilarity(0, "grayscale");
            const attr = body.representations.points[0].geometry.getAttribute("color");
            const qColor = [attr.array[0], attr.array[1], attr.array[2]];
            const p1Color = [attr.array[3], attr.array[4], attr.array[5]];
            expect(p1Color[0]).toBeCloseTo(qColor[0], 5);
        });

        it("colors the opposite-direction point at the bottom of the colormap (point 3, cosine = -1)", () => {
            body.recolorBySimilarity(0, "grayscale");
            const attr = body.representations.points[0].geometry.getAttribute("color");
            // cosine=-1 -> value=0 -> grayscale (0,0,0)
            expect(attr.array[9]).toBeCloseTo(0, 5);
            expect(attr.array[10]).toBeCloseTo(0, 5);
            expect(attr.array[11]).toBeCloseTo(0, 5);
        });

        it("maps an orthogonal point (cosine = 0) to the middle of the colormap", () => {
            body.recolorBySimilarity(0, "grayscale");
            const attr = body.representations.points[0].geometry.getAttribute("color");
            // Sampled from a lookup table, so within a step of the exact colormap.
            expect(attr.array[6]).toBeCloseTo(getCallableFromColorMapName("grayscale")(0.5).r, 2);
        });

        it("sets selectedPointIndex to the queried point", () => {
            body.recolorBySimilarity(2);
            expect(body.selectedPointIndex).toBe(2);
        });

        it("resetPointColors restores the original static color and clears selection", () => {
            body.recolorBySimilarity(0);
            body.resetPointColors();
            const attr = body.representations.points[0].geometry.getAttribute("color");
            expect(Array.from(attr.array)).toEqual(Array.from(COLORS));
            expect(body.selectedPointIndex).toBeNull();
        });

        it("resetPointColors drops similarity coloring on a body without static colors", () => {
            const plain = new Body(makePointcloudBodyData({ embedding: EMBEDDING }), fakeApp());
            plain.recolorBySimilarity(0);
            plain.resetPointColors();
            const points = plain.representations.points[0];
            // The color attribute is kept for the next recolor (deleting it
            // would orphan its GPU buffer); vertexColors off ignores it.
            expect(points.material.vertexColors).toBe(false);
            expect(plain.shownPointColors).toBeNull();
        });

        it("recolors every batch's points object, not just batch 0", () => {
            const multiBatchBody = new Body(
                makePointcloudBodyData({ color: COLORS, embedding: EMBEDDING }),
                fakeApp(3)
            );
            multiBatchBody.recolorBySimilarity(0, "grayscale");
            for (let i = 0; i < 3; i++) {
                const attr = multiBatchBody.representations.points[i].geometry.getAttribute("color");
                expect(attr.array[0]).toBeCloseTo(1, 5);
            }
        });
    });

    describe("showColorLayer", () => {
        const LAYER = new Float32Array([0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0]);
        let body;
        beforeEach(() => {
            body = new Body(
                makePointcloudBodyData({ color: COLORS, colorLayers: { class: LAYER } }),
                fakeApp(2)
            );
        });

        it("shows the named layer on every batch", () => {
            body.showColorLayer("class");
            for (let i = 0; i < 2; i++) {
                const attr = body.representations.points[i].geometry.getAttribute("color");
                expect(Array.from(attr.array)).toEqual(Array.from(LAYER));
            }
        });

        it("falls back to the static color for a layer this body lacks", () => {
            body.showColorLayer("class");
            body.showColorLayer("session");
            const attr = body.representations.points[0].geometry.getAttribute("color");
            expect(Array.from(attr.array)).toEqual(Array.from(COLORS));
        });
    });

    describe("recolorBySimilarity / resetPointColors sync the GUI dropdown and legend", () => {
        // Fake lil-gui controller: just enough surface (getValue/setValue) for
        // Body.js to drive it the same way Terrain.setFeatureQueryAt does.
        function fakeController(initial = "pca") {
            return {
                value: initial,
                getValue() {
                    return this.value;
                },
                setValue(v) {
                    this.value = v;
                },
            };
        }

        it("recolorBySimilarity switches the 'pointColorMode' controller to 'similarity'", () => {
            const controller = fakeController("pca");
            const app = fakeApp();
            app.uiControls = { findController: (name) => (name === "pointColorMode" ? controller : null) };
            const body = new Body(makePointcloudBodyData({ color: COLORS, embedding: EMBEDDING }), app);

            body.recolorBySimilarity(0);

            expect(controller.getValue()).toBe("similarity");
        });

        it("recolorBySimilarity does not touch the controller if it's already 'similarity'", () => {
            const controller = fakeController("similarity");
            let setValueCalls = 0;
            controller.setValue = function (v) {
                setValueCalls++;
                this.value = v;
            };
            const app = fakeApp();
            app.uiControls = { findController: () => controller };
            const body = new Body(makePointcloudBodyData({ color: COLORS, embedding: EMBEDDING }), app);

            body.recolorBySimilarity(0);

            expect(setValueCalls).toBe(0);
        });

        it("recolorBySimilarity tolerates a missing uiControls (e.g. no GUI at all)", () => {
            const app = fakeApp(); // no uiControls
            const body = new Body(makePointcloudBodyData({ color: COLORS, embedding: EMBEDDING }), app);
            expect(() => body.recolorBySimilarity(0)).not.toThrow();
        });

        it("recolorBySimilarity calls legend.update() when a legend exists", () => {
            let updateCalls = 0;
            const app = fakeApp();
            app.legend = { update: () => updateCalls++ };
            const body = new Body(makePointcloudBodyData({ color: COLORS, embedding: EMBEDDING }), app);

            body.recolorBySimilarity(0);

            expect(updateCalls).toBe(1);
        });

        it("resetPointColors calls legend.update() too", () => {
            let updateCalls = 0;
            const app = fakeApp();
            app.legend = { update: () => updateCalls++ };
            const body = new Body(makePointcloudBodyData({ color: COLORS, embedding: EMBEDDING }), app);
            body.recolorBySimilarity(0);
            updateCalls = 0; // reset after the recolor's own call

            body.resetPointColors();

            expect(updateCalls).toBe(1);
        });

        it("resetPointColors tolerates a missing legend", () => {
            const app = fakeApp(); // no legend
            const body = new Body(makePointcloudBodyData({ color: COLORS, embedding: EMBEDDING }), app);
            expect(() => body.resetPointColors()).not.toThrow();
        });
    });
});

// --- Trails --------------------------------------------------------------
//
// finalizeTrails() runs once per loaded chunk, which in live streaming means
// once per pushed frame. It used to dispose and reallocate the whole trail
// geometry every time, making a long live run O(T^2); these tests pin the
// append-only behavior that replaced it.

function trailApp(simBatches = 1, offset = { x: 0, y: 0, z: 0 }) {
    const app = fakeApp(simBatches);
    app.batchManager.getBatchOffset = () => offset;
    app.batchManager.getColorForBatch = () => 0xffffff;
    app.uiState.trailsVisible = true;
    return app;
}

function pushFrame(body, stateIndex, x) {
    body.appendHistoryPointAt(stateIndex, {
        // (x, y, z, qw, qx, qy, qz)
        bodyTransform: [[x, 2 * x, 3 * x, 1, 0, 0, 0]],
    });
    body.finalizeTrails();
}

describe("Body trails", () => {
    it("appends into the existing geometry instead of rebuilding per chunk", () => {
        const body = new Body(makePointcloudBodyData(), trailApp());

        pushFrame(body, 0, 0);
        pushFrame(body, 1, 1);
        const geometry = body.trails[0].geometry;
        const positions = geometry.getAttribute("position").array;

        // 98 more frames, all within the initial 100-point history allocation.
        for (let s = 2; s < 100; s++) pushFrame(body, s, s);

        // Same geometry and same backing buffer throughout: no dispose/realloc.
        expect(body.trails[0].geometry).toBe(geometry);
        expect(body.trails[0].geometry.getAttribute("position").array).toBe(positions);
    });

    it("writes correct world positions for every appended point", () => {
        const offset = { x: 10, y: 20, z: 30 };
        const body = new Body(makePointcloudBodyData(), trailApp(1, offset));

        for (let s = 0; s < 5; s++) pushFrame(body, s, s);

        const positions = body.trails[0].geometry.getAttribute("position").array;
        for (let s = 0; s < 5; s++) {
            expect(positions[s * 3]).toBeCloseTo(s + offset.x);
            expect(positions[s * 3 + 1]).toBeCloseTo(2 * s + offset.y);
            expect(positions[s * 3 + 2]).toBeCloseTo(3 * s + offset.z);
        }
    });

    it("preserves earlier points when the buffer has to grow", () => {
        const body = new Body(makePointcloudBodyData(), trailApp());

        // Cross the initial 100-state allocation, forcing exactly one regrow.
        for (let s = 0; s < 150; s++) pushFrame(body, s, s);

        const positions = body.trails[0].geometry.getAttribute("position").array;
        expect(body.trails[0].geometry.getAttribute("position").count).toBeGreaterThanOrEqual(150);
        for (const s of [0, 42, 99, 100, 149]) {
            expect(positions[s * 3]).toBeCloseTo(s);
            expect(positions[s * 3 + 1]).toBeCloseTo(2 * s);
            expect(positions[s * 3 + 2]).toBeCloseTo(3 * s);
        }
    });

    it("marks only the appended slice for re-upload", () => {
        const body = new Body(makePointcloudBodyData(), trailApp());
        for (let s = 0; s < 5; s++) pushFrame(body, s, s);

        const attribute = body.trails[0].geometry.getAttribute("position");
        attribute.clearUpdateRanges();
        const versionBefore = attribute.version;
        pushFrame(body, 5, 5);

        // `needsUpdate` is write-only in THREE -- setting it bumps `version`.
        expect(attribute.version).toBeGreaterThan(versionBefore);
        expect(attribute.updateRanges).toEqual([{ start: 5 * 3, count: 3 }]);
    });

    it("does nothing until there are at least two points to draw", () => {
        const body = new Body(makePointcloudBodyData(), trailApp());
        pushFrame(body, 0, 0);
        expect(body.trails.length).toBe(0);
    });
});

// --- Per-batch visibility in focused render mode ---------------------------

function focusedApp(simBatches, visibleBatches) {
    const app = trailApp(simBatches);
    app.batchManager.isBatchVisible = (i) => visibleBatches.has(i);
    app.batchManager.getColorForBatch = () => 0xffffff;
    return app;
}

describe("Body per-batch visibility", () => {
    it("toggleContactPoints keeps a hidden batch's markers hidden", () => {
        const visible = new Set([0, 1]);
        const app = focusedApp(2, visible);
        const body = new Body(
            { ...makePointcloudBodyData(), availableAttributes: ["contacts"] },
            app
        );
        expect(body.contactPoints[1]).toBeDefined();

        visible.delete(1); // focus moved away from batch 1
        body.refreshBatchVisibility();
        body.toggleContactPoints(true);

        expect(body.contactPoints[0].visible).toBe(true);
        expect(body.contactPoints[1].visible).toBe(false);
    });

    it("draws trails only for visible batches", () => {
        const visible = new Set([0]);
        const body = new Body(makePointcloudBodyData(), focusedApp(2, visible));
        for (let s = 0; s < 3; s++) {
            body.appendHistoryPointAt(s, { bodyTransform: [[s, 0, 0, 1, 0, 0, 0], [s, 1, 0, 1, 0, 0, 0]] });
            body.finalizeTrails();
        }
        expect(body.trails[0].visible).toBe(true);
        expect(body.trails[1].visible).toBe(false);

        body.toggleTrails(true);
        expect(body.trails[1].visible).toBe(false);

        visible.add(1);
        body.refreshBatchVisibility();
        expect(body.trails[1].visible).toBe(true);
    });
});

describe("Body state robustness", () => {
    it("treats a NaN vector like a zero one instead of propagating NaN into the arrow", () => {
        const app = fakeApp(1);
        app.uiState.attributeVisible = { velocity: true };
        const body = new Body(
            { ...makePointcloudBodyData(), availableAttributes: ["velocity"] },
            app
        );
        const arrow = body.bodyVectors[0].get("velocity");
        body.updateAttribute("velocity", [NaN, 0, 0], 0);
        expect(Number.isFinite(arrow.line.scale.y)).toBe(true);
        expect(Number.isFinite(arrow.quaternion.x)).toBe(true);
    });

    it("clears the previous frame's contact markers on a frame without contacts", () => {
        const body = new Body(
            { ...makePointcloudBodyData(), availableAttributes: ["contacts"] },
            fakeApp(1)
        );
        body.updateState({ contacts: [[0, 2]] });
        expect(Array.from(body.contactPointSizes[0]).filter((s) => s > 0)).toHaveLength(2);

        body.updateState({ contacts: null }); // columnar store's "none this frame"
        expect(Array.from(body.contactPointSizes[0]).every((s) => s === 0)).toBe(true);

        body.updateState({ contacts: [[1]] });
        body.updateState({}); // legacy store omits the key entirely
        expect(Array.from(body.contactPointSizes[0]).every((s) => s === 0)).toBe(true);
    });

    it("clears batches beyond a short or empty contacts array", () => {
        const body = new Body(
            { ...makePointcloudBodyData(), availableAttributes: ["contacts"] },
            fakeApp(2)
        );
        const lit = (b) => Array.from(body.contactPointSizes[b]).filter((s) => s > 0).length;
        body.updateState({ contacts: [[0], [1, 2]] });
        expect([lit(0), lit(1)]).toEqual([1, 2]);

        body.updateState({ contacts: [[3]] }); // batch 1 absent
        expect([lit(0), lit(1)]).toEqual([1, 0]);

        body.updateState({ contacts: [] }); // Python's empty contacts list
        expect([lit(0), lit(1)]).toEqual([0, 0]);
    });
});

describe("Body history with omitted frames", () => {
    it("holds the last pose (or backfills the first) instead of the origin", () => {
        const body = new Body(makePointcloudBodyData(), trailApp());
        // Body absent at frame 0, at x=1 in frame 1, absent at 2, x=4 at 3.
        body.appendHistoryPointAt(1, { bodyTransform: [[1, 2, 3, 1, 0, 0, 0]] });
        body.appendHistoryPointAt(3, { bodyTransform: [[4, 5, 6, 1, 0, 0, 0]] });
        expect(body.validStates).toBe(4);
        expect(Array.from(body.positionHistory[0].slice(0, 12))).toEqual([
            1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 5, 6,
        ]);
        // Quaternions stored (x, y, z, w): identity everywhere, none zeroed.
        expect(body.quaternionHistory[0][3]).toBe(1);
        expect(body.quaternionHistory[0][11]).toBe(1);
    });
});

describe("Body shared point-cloud geometry", () => {
    it("gives every batch its own Points but one shared geometry and material", () => {
        const body = new Body(makePointcloudBodyData({ color: COLORS, embedding: EMBEDDING }), fakeApp(12));
        const points = body.representations.points;
        expect(points).toHaveLength(12);
        expect(new Set(points.map((p) => p.geometry)).size).toBe(1);
        expect(new Set(points.map((p) => p.material)).size).toBe(1);
        expect(points.map((p) => p.userData.batchIndex)).toEqual([...Array(12).keys()]);
    });

    it("a batch built later (focus moved) joins the shared geometry with the current colors", () => {
        const visible = new Set([0]);
        const body = new Body(makePointcloudBodyData({ color: COLORS, embedding: EMBEDDING }), focusedApp(3, visible));
        body.recolorBySimilarity(0, "grayscale");
        visible.add(2);
        body.refreshBatchVisibility();
        const [first, , late] = body.representations.points;
        expect(late.geometry).toBe(first.geometry);
        expect(late.material.vertexColors).toBe(true);
    });

    it("dispose frees each shared geometry/material and every InstancedMesh exactly once", async () => {
        const THREE = await import("three");
        const app = fakeApp(3);
        const pcBody = new Body(makePointcloudBodyData(), app);
        const boxBody = new Body({ name: "box", shape: { type: "box", hx: 1, hy: 1, hz: 1 } }, app);
        for (const body of [pcBody, boxBody]) {
            const parent = new THREE.Group();
            parent.add(body.group);
            const targets = new Set();
            body.group.traverse((child) => {
                if (child.geometry) targets.add(child.geometry);
                if (child.isInstancedMesh) targets.add(child);
            });
            const counts = new Map();
            for (const obj of targets) {
                obj.addEventListener("dispose", () => counts.set(obj, (counts.get(obj) ?? 0) + 1));
            }
            body.dispose();
            expect(counts.size).toBe(targets.size);
            expect([...counts.values()].every((n) => n === 1)).toBe(true);
        }
    });
});

describe("Body point colors without static colors", () => {
    it("keeps (and reuses) the color attribute across reset/recolor cycles", () => {
        const body = new Body(makePointcloudBodyData({ embedding: EMBEDDING }), fakeApp(2));
        body.recolorBySimilarity(0);
        const attr = body.representations.points[0].geometry.getAttribute("color");
        body.resetPointColors();
        expect(body.representations.points[0].material.vertexColors).toBe(false);
        body.recolorBySimilarity(1);
        expect(body.representations.points[0].geometry.getAttribute("color")).toBe(attr);
        expect(body.representations.points[0].material.vertexColors).toBe(true);
    });
});

describe("Body per-frame work", () => {
    it("re-uploads contact sizes only when a batch's contacts change, and only the changed span", () => {
        const body = new Body({ ...makePointcloudBodyData(), availableAttributes: ["contacts"] }, fakeApp(1));
        const size = body.contactPoints[0].geometry.getAttribute("size");
        body.updateState({ contacts: [[1, 2]] });
        const version = size.version;
        size.clearUpdateRanges();
        body.updateState({ contacts: [[1, 2]] });
        expect(size.version).toBe(version);
        body.updateState({ contacts: [[2, 3]] });
        expect(size.version).toBeGreaterThan(version);
        expect(size.updateRanges).toEqual([{ start: 1, count: 3 }]);
        expect(Array.from(body.contactPointSizes[0]).map((s) => s > 0)).toEqual([false, false, true, true]);
    });

    it("collapses a batch with a NaN pose instead of drawing it at the origin", async () => {
        const THREE = await import("three");
        const body = new Body({ name: "box", shape: { type: "box", hx: 1, hy: 1, hz: 1 } }, fakeApp(2));
        body.updateState({ bodyTransform: [[1, 2, 3, 1, 0, 0, 0], [NaN, NaN, NaN, NaN, NaN, NaN, NaN]] });
        const m = new THREE.Matrix4();
        body.representations.mesh.getMatrixAt(1, m);
        expect(new THREE.Vector3().setFromMatrixScale(m).toArray()).toEqual([0, 0, 0]);
        expect(m.elements.every(Number.isFinite)).toBe(true);
        body.representations.mesh.computeBoundingSphere();
        expect(Number.isFinite(body.representations.mesh.boundingSphere.radius)).toBe(true);
        body.representations.mesh.getMatrixAt(0, m);
        expect(new THREE.Vector3().setFromMatrixPosition(m).toArray()).toEqual([1, 2, 3]);
    });

    it("skips hidden batches' matrices per frame, and catches them up when shown", async () => {
        const THREE = await import("three");
        const visible = new Set([0]);
        const body = new Body({ name: "box", shape: { type: "box", hx: 1, hy: 1, hz: 1 } }, focusedApp(2, visible));
        body.updateState({ bodyTransform: [[1, 0, 0, 1, 0, 0, 0], [5, 0, 0, 1, 0, 0, 0]] });
        const m = new THREE.Matrix4();
        body.representations.mesh.getMatrixAt(1, m);
        expect(new THREE.Vector3().setFromMatrixScale(m).x).toBe(0);
        visible.add(1);
        body.refreshBatchVisibility();
        body.representations.mesh.getMatrixAt(1, m);
        expect(new THREE.Vector3().setFromMatrixPosition(m).x).toBe(5);
    });
});
