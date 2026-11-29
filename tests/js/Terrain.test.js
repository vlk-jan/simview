import { beforeEach, describe, expect, it } from "vitest";

// Terrain.js pulls in config.js, which reads `window.devicePixelRatio` at
// module load time (same stub the AnimationController suite
// uses) -- js-colormaps.js (the other sibling import) is pure data/functions
// with no module-load DOM access, so no other stubbing is needed to
// construct a real Terrain instance under Node.
globalThis.window ??= { devicePixelRatio: 1 };
const { Terrain } = await import("../../simview/static/js/objects/Terrain.js");

// 2x2 grid (resolutionX=resolutionY=2), extent [0,1]x[0,1], row-major
// (row=y, col=x): index 0=(x0,y0), 1=(x1,y0), 2=(x0,y1), 3=(x1,y1).
const RESOLUTION = 2;
const HEIGHT_A = [0, 1, 2, 3];
const HEIGHT_B = [0, 1, 2, 3]; // identical height -- only friction differs
const FRICTION_A = [0.3, 0.3, 0.3, 0.3];
const FRICTION_B = [0.3, 0.3, 0.9, 0.3]; // cell index 2 (x0,y1) bumped

function fakeApp(simBatches = 2) {
    const app = {
        uiState: {
            terrainColorMap: "viridis",
            terrainColorMode: "height",
            terrainVisualizationModes: { surface: true, wireframe: true, normals: false },
        },
        batchManager: {
            simBatches,
            // Lay batches out 10 units apart in world X, like the real
            // BatchManager does, so a naive "reuse the same world point for
            // every batch" bug (re-deriving local coords per batch from an
            // already-batch-offset-corrected point) would show up as wrong
            // grid cells for batch 1 in the tests below.
            getBatchOffset: (i) => ({ x: i * 10, y: 0, z: 0 }),
        },
    };
    return app;
}

function makeTerrainData(isSingleton = false) {
    // The legacy broadcast singleton layout (the same values repeated per batch),
    // so a singleton fixture uses identical per-batch chunks -- unlike the
    // non-singleton fixture, which deliberately differs so diff/probe math
    // has something to detect. The single-copy layout is tested below.
    const frictionB = isSingleton ? FRICTION_A : FRICTION_B;
    return {
        bounds: { minX: 0, maxX: 1, minY: 0, maxY: 1, minZ: 0, maxZ: 3 },
        dimensions: { sizeX: 1, sizeY: 1, resolutionX: RESOLUTION, resolutionY: RESOLUTION },
        heightData: new Float32Array([...HEIGHT_A, ...HEIGHT_B]),
        properties: {
            friction: {
                data: new Float32Array([...FRICTION_A, ...frictionB]),
                min: 0.3,
                max: 0.9,
            },
        },
        normals: new Float32Array(
            Array(RESOLUTION * RESOLUTION * 2 * 3)
                .fill(0)
                .map((_, i) => (i % 3 === 2 ? 1 : 0))
        ),
        isSingleton,
    };
}

describe("Terrain.getPropertiesAt / getPropertiesAtAllBatches", () => {
    let app, terrain;

    beforeEach(() => {
        app = fakeApp(2);
        terrain = new Terrain(makeTerrainData(false), app);
    });

    it("getPropertiesAt reads the hovered batch's own data at its world offset", () => {
        // World point (10, 1) is local (0, 1) on batch 1's patch (offset by
        // x=10) -- grid cell index 2 -> friction 0.9 for batch 1.
        const props = terrain.getPropertiesAt(10, 1, 1);
        expect(props.friction).toBeCloseTo(0.9);
    });

    it("getPropertiesAt on batch 0 at the equivalent local cell sees the unmodified value", () => {
        const props = terrain.getPropertiesAt(0, 1, 0);
        expect(props.friction).toBeCloseTo(0.3);
    });

    it("getPropertiesAtAllBatches resolves the grid cell once (via the hovered batch's offset) and reads every batch at that same cell", () => {
        // Hover on batch 1's patch (world x=10 -> local x=0), at local y=1.
        const all = terrain.getPropertiesAtAllBatches(10, 1, 1);
        expect(all).not.toBeNull();
        expect(all.get(0).friction).toBeCloseTo(0.3);
        expect(all.get(1).friction).toBeCloseTo(0.9);
    });

    it("getPropertiesAtAllBatches called via batch 0's own patch resolves the same shared cell", () => {
        // Hover on batch 0's patch (world x=0, no offset), same local cell.
        const all = terrain.getPropertiesAtAllBatches(0, 1, 0);
        expect(all.get(0).friction).toBeCloseTo(0.3);
        expect(all.get(1).friction).toBeCloseTo(0.9);
    });

    it("returns null outside the terrain extent", () => {
        expect(terrain.getPropertiesAtAllBatches(999, 999, 0)).toBeNull();
        expect(terrain.getPropertiesAt(999, 999, 0)).toBeNull();
    });
});

describe("Terrain singleton data layouts", () => {
    it("splits a deduplicated singleton terrain (one shared copy) into a single batch entry", () => {
        // Modern singleton wire format: exactly one resolution-sized copy of
        // every field, isSingleton=true (see SimulationScene.create_terrain in scene.py).
        const data = {
            bounds: { minX: 0, maxX: 1, minY: 0, maxY: 1, minZ: 0, maxZ: 3 },
            dimensions: { sizeX: 1, sizeY: 1, resolutionX: RESOLUTION, resolutionY: RESOLUTION },
            heightData: new Float32Array(HEIGHT_A),
            properties: {
                friction: { data: new Float32Array(FRICTION_A), min: 0.3, max: 0.9 },
            },
            normals: new Float32Array(
                Array(RESOLUTION * RESOLUTION * 3)
                    .fill(0)
                    .map((_, i) => (i % 3 === 2 ? 1 : 0))
            ),
            isSingleton: true,
        };
        const terrain = new Terrain(data, fakeApp(2));

        expect(terrain.heightData.length).toBe(1);
        expect(terrain.properties.get("friction").length).toBe(1);
        // Every batch's probe reads the one shared copy.
        const all = terrain.getPropertiesAtAllBatches(10, 1, 1);
        expect(all.get(0).friction).toBeCloseTo(0.3);
        expect(all.get(1).friction).toBeCloseTo(0.3);
        expect(all.get(1).height).toBeCloseTo(2);
    });

    it("still splits a legacy broadcast singleton (simBatches identical copies) per batch", () => {
        const terrain = new Terrain(makeTerrainData(true), fakeApp(2));
        expect(terrain.heightData.length).toBe(2);
        const all = terrain.getPropertiesAtAllBatches(10, 1, 1);
        expect(all.get(0).friction).toBeCloseTo(0.3);
        expect(all.get(1).friction).toBeCloseTo(0.3);
    });
});

describe("Terrain diff overlay helpers", () => {
    it("getAvailableColorModes includes 'diff' only with 2+ batches", () => {
        const single = new Terrain(makeTerrainData(false), fakeApp(1));
        expect(single.getAvailableColorModes()).not.toContain("diff");

        const multi = new Terrain(makeTerrainData(false), fakeApp(2));
        expect(multi.getAvailableColorModes()).toContain("diff");
    });

    it("getDiffMaxAbsDelta reflects the configured diff layer/batch pair", () => {
        const app = fakeApp(2);
        app.uiState.terrainDiffLayer = "friction";
        app.uiState.terrainDiffBatchA = 0;
        app.uiState.terrainDiffBatchB = 1;
        const terrain = new Terrain(makeTerrainData(false), app);
        // Only cell index 2 differs: |0.9 - 0.3| = 0.6.
        expect(terrain.getDiffMaxAbsDelta()).toBeCloseTo(0.6);
    });

    it("getDiffMaxAbsDelta is 0 for a singleton terrain (same data every batch)", () => {
        const app = fakeApp(2);
        app.uiState.terrainDiffLayer = "friction";
        app.uiState.terrainDiffBatchA = 0;
        app.uiState.terrainDiffBatchB = 1;
        const terrain = new Terrain(makeTerrainData(true), app);
        expect(terrain.getDiffMaxAbsDelta()).toBe(0);
    });
});

describe("Terrain surface shading normals", () => {
    function dataWithNormals(normals) {
        const data = makeTerrainData(false);
        data.normals = normals;
        return data;
    }

    it("writes the supplied normals (normalized, row-inverted like the heights) into the geometry", () => {
        // Per-cell normal (dataIndex, 0, 1), deliberately unnormalized.
        const perBatch = [];
        for (let d = 0; d < RESOLUTION * RESOLUTION; d++) perBatch.push(d, 0, 1);
        const terrain = new Terrain(
            dataWithNormals(new Float32Array([...perBatch, ...perBatch])),
            fakeApp(2)
        );
        const normal = terrain.group.getObjectByName("batch0").getObjectByName("surface")
            .geometry.attributes.normal;
        // Vertex 0 is the top-left of the plane, i.e. data row 1, col 0 -> dataIndex 2.
        const len = Math.hypot(2, 0, 1);
        expect(normal.getX(0)).toBeCloseTo(2 / len);
        expect(normal.getZ(0)).toBeCloseTo(1 / len);
        // Vertex 2 is data row 0, col 0 -> dataIndex 0 -> (0, 0, 1).
        expect(normal.getX(2)).toBeCloseTo(0);
        expect(normal.getZ(2)).toBeCloseTo(1);
    });

    it("computes normals from the heightfield when none are supplied", () => {
        const data = makeTerrainData(false);
        delete data.normals;
        const terrain = new Terrain(data, fakeApp(2));
        const normal = terrain.group.getObjectByName("batch0").getObjectByName("surface")
            .geometry.attributes.normal;
        // Heights ramp 0..3 across the 1x1 extent, so a flat (0, 0, 1)
        // normal -- PlaneGeometry's default -- would mean nothing was computed.
        expect(Math.abs(normal.getZ(0))).toBeLessThan(0.99);
    });

    it("draws the normal arrows from the computed normals when none are supplied", async () => {
        const THREE = await import("three");
        const data = makeTerrainData(false);
        delete data.normals;
        const terrain = new Terrain(data, fakeApp(2));
        terrain.toggleVisualization("normals", true);
        const batch0 = terrain.group.getObjectByName("batch0");
        // One LineSegments of shafts plus one InstancedMesh of heads.
        const [shafts, heads] = batch0.getObjectByName("normals").children;
        expect(shafts.isLineSegments).toBe(true);
        expect(heads.isInstancedMesh).toBe(true);
        expect(heads.count).toBe(RESOLUTION * RESOLUTION);
        expect(shafts.geometry.attributes.position.count).toBe(2 * RESOLUTION * RESOLUTION);
        // Arrow 0 sits on data cell 0 (row 0, col 0), which is vertex 2.
        const normal = batch0.getObjectByName("surface").geometry.attributes.normal;
        const p = shafts.geometry.attributes.position;
        const dir = new THREE.Vector3(p.getX(1) - p.getX(0), p.getY(1) - p.getY(0), p.getZ(1) - p.getZ(0)).normalize();
        const m = new THREE.Matrix4();
        heads.getMatrixAt(0, m);
        const headDir = new THREE.Vector3(0, 1, 0).applyQuaternion(new THREE.Quaternion().setFromRotationMatrix(m.extractRotation(m)));
        expect(headDir.dot(dir)).toBeCloseTo(1);
        expect(dir.x).toBeCloseTo(normal.getX(2));
        expect(dir.z).toBeCloseTo(normal.getZ(2));
    });
});

describe("Terrain surface geometry", () => {
    it("matches a bounds-centred THREE.PlaneGeometry, heights row-inverted", async () => {
        const THREE = await import("three");
        const [rx, ry, sizeX, sizeY] = [3, 4, 2, 6];
        const bounds = { minX: 5, maxX: 7, minY: -1, maxY: 5, minZ: 0, maxZ: 12 };
        const heights = Float32Array.from({ length: rx * ry }, (_, i) => i);
        const terrain = new Terrain(
            {
                bounds,
                dimensions: { sizeX, sizeY, resolutionX: rx, resolutionY: ry },
                heightData: heights,
            },
            fakeApp(1)
        );
        const geometry = terrain.group.getObjectByName("batch0").getObjectByName("surface").geometry;
        const plane = new THREE.PlaneGeometry(sizeX, sizeY, rx - 1, ry - 1).translate(6, 2, 0);

        expect(Array.from(geometry.index.array)).toEqual(Array.from(plane.index.array));
        const pos = geometry.attributes.position;
        for (let i = 0; i < pos.count; i++) {
            expect(pos.getX(i)).toBeCloseTo(plane.attributes.position.getX(i));
            expect(pos.getY(i)).toBeCloseTo(plane.attributes.position.getY(i));
            const row = ry - Math.floor(i / rx) - 1;
            expect(pos.getZ(i)).toBe(heights[row * rx + (i % rx)]);
        }
    });

    it("draws each surface triangle edge exactly once as the wireframe, without raycasting it", () => {
        const [rx, ry] = [4, 3];
        const terrain = new Terrain(
            {
                bounds: { minX: 0, maxX: 3, minY: 0, maxY: 2, minZ: 0, maxZ: 1 },
                dimensions: { sizeX: 3, sizeY: 2, resolutionX: rx, resolutionY: ry },
                heightData: new Float32Array(rx * ry),
            },
            fakeApp(1)
        );
        const batch = terrain.group.getObjectByName("batch0");
        const surface = batch.getObjectByName("surface").geometry;
        const wireframe = batch.getObjectByName("wireframe");
        const key = (a, b) => `${Math.min(a, b)}-${Math.max(a, b)}`;

        const triangleEdges = new Set();
        const tri = surface.index.array;
        for (let i = 0; i < tri.length; i += 3) {
            triangleEdges.add(key(tri[i], tri[i + 1]));
            triangleEdges.add(key(tri[i + 1], tri[i + 2]));
            triangleEdges.add(key(tri[i + 2], tri[i]));
        }
        const lines = wireframe.geometry.index.array;
        const lineEdges = [];
        for (let i = 0; i < lines.length; i += 2) lineEdges.push(key(lines[i], lines[i + 1]));

        expect(lineEdges.length).toBe(new Set(lineEdges).size);
        expect(new Set(lineEdges)).toEqual(triangleEdges);
        expect(wireframe.geometry.attributes.position).toBe(surface.attributes.position);
        const hits = [];
        wireframe.raycast({}, hits);
        expect(hits).toEqual([]);
    });
});

describe("Terrain robustness", () => {
    it("colours a NaN property cell neutral grey without hitting js-colormaps' alert()", () => {
        globalThis.alert = () => {
            throw new Error("alert() must not fire");
        };
        try {
            const data = makeTerrainData(false);
            data.properties.friction.data = new Float32Array([0.3, NaN, 0.3, 0.3, ...FRICTION_B]);
            const app = fakeApp(2);
            app.uiState.terrainColorMode = "friction";
            const terrain = new Terrain(data, app);
            const color = terrain.group.getObjectByName("batch0").getObjectByName("surface")
                .geometry.attributes.color;
            // dataIndex 1 (row 0, col 1) is vertex 3 after the row inversion.
            expect(color.getX(3)).toBeCloseTo(0.5);
            expect(color.getY(3)).toBeCloseTo(0.5);
            expect(color.getZ(3)).toBeCloseTo(0.5);
        } finally {
            delete globalThis.alert;
        }
    });

    it("accepts hand-authored embeddingData as a per-batch nested list", () => {
        const data = makeTerrainData(false);
        const K = 2;
        const perBatch = Array.from({ length: RESOLUTION * RESOLUTION * K }, (_, i) => i);
        data.embeddingData = [perBatch, perBatch.map((v) => -v)];
        const terrain = new Terrain(data, fakeApp(2));
        expect(terrain.embeddingDim).toBe(K);
        expect(terrain.embeddingData.length).toBe(2);
        expect(terrain.getAvailableColorModes()).toContain("features");
    });

    it("dispose removes the terrain group from its parent", () => {
        const terrain = new Terrain(makeTerrainData(false), fakeApp(2));
        const parent = { children: [], remove(o) { this.removed = o; } };
        terrain.group.parent = parent;
        terrain.dispose();
        expect(parent.removed).toBeDefined();
        expect(terrain.group).toBeNull();
    });
});

describe("Terrain deferred property layers", () => {
    function deferredTerrain(app) {
        const data = makeTerrainData(false);
        const blob = data.properties.friction.data;
        let fetches = 0;
        data.properties.friction.data = { load: async () => (fetches++, blob) };
        return { terrain: new Terrain(data, app), fetches: () => fetches };
    }

    it("lists the layer as a mode without fetching it", () => {
        const { terrain, fetches } = deferredTerrain(fakeApp(2));
        expect(terrain.getAvailableColorModes()).toContain("friction");
        expect(terrain.isPropertyPending("friction")).toBe(true);
        expect(fetches()).toBe(0);
    });

    it("fetches once on first pick, then recolors with the data", async () => {
        const app = fakeApp(2);
        app.uiState.terrainDiffLayer = "friction";
        app.uiState.terrainColorMode = "diff";
        const { terrain, fetches } = deferredTerrain(app);
        terrain.setColorMode("diff");
        terrain.setColorMode("diff");
        await terrain.propertyLoadsSettled();
        expect(fetches()).toBe(1);
        expect(terrain.isPropertyPending("friction")).toBe(false);
        expect(terrain.getDiffMaxAbsDelta()).toBeCloseTo(0.6);
    });

    it("hovering fetches the layers so the tooltip fills in", async () => {
        const { terrain } = deferredTerrain(fakeApp(2));
        expect(terrain.getPropertiesAt(0, 1, 0).friction).toBeUndefined();
        await terrain.propertyLoadsSettled();
        expect(terrain.getPropertiesAt(0, 1, 0).friction).toBeCloseTo(0.3);
    });
});

describe("Terrain recolor and normals cost", () => {
    function focusedTerrainApp(visible) {
        const app = fakeApp(2);
        app.batchManager.isBatchVisible = (i) => visible.has(i);
        return app;
    }

    it("recolors only drawn batches, and a hidden one once it is shown", () => {
        const visible = new Set([0]);
        const app = focusedTerrainApp(visible);
        const terrain = new Terrain(makeTerrainData(false), app);
        const color = (i) => terrain.group.children[i].getObjectByName("surface").geometry.attributes.color;
        const before = [color(0).version, color(1).version];
        app.uiState.terrainColorMode = "friction";
        terrain.setColorMode("friction");
        expect(color(0).version).toBeGreaterThan(before[0]);
        expect(color(1).version).toBe(before[1]);

        visible.add(1);
        terrain.refreshBatchVisibility();
        expect(color(1).version).toBeGreaterThan(before[1]);
        // Same colors a full recolor would have given batch 1.
        const shown = Array.from(color(1).array);
        const direct = new Terrain(makeTerrainData(false), fakeApp(2));
        direct.app.uiState.terrainColorMode = "friction";
        direct.setColorMode("friction");
        expect(shown).toEqual(Array.from(direct.group.children[1].getObjectByName("surface").geometry.attributes.color.array));
    });

    it("draws each batch's normals as two objects, disposed once", async () => {
        const terrain = new Terrain(makeTerrainData(true), fakeApp(2));
        terrain.toggleVisualization("normals", true);
        const normals = terrain.group.children.map((g) => g.getObjectByName("normals"));
        expect(normals.map((n) => n.children.length)).toEqual([2, 2]);
        // A singleton shares one shaft geometry and the cone geometry/materials across batches.
        expect(normals[0].children[0].geometry).toBe(normals[1].children[0].geometry);
        expect(normals[0].children[1].material).toBe(normals[1].children[1].material);

        let headDisposals = 0;
        normals.forEach((n) => n.children[1].addEventListener("dispose", () => headDisposals++));
        let coneDisposals = 0;
        normals[0].children[1].geometry.addEventListener("dispose", () => coneDisposals++);
        terrain.dispose();
        expect(headDisposals).toBe(2);
        expect(coneDisposals).toBe(1);
    });
});
