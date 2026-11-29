import * as THREE from "three";
import { TERRAIN_CONFIG, THEME } from "../config.js";
import { colormapLUT, getCallableFromColorMapName } from "./colormap.js";
import { toFlatFloat32Array } from "./utils.js";

export class Terrain {
    // Per-batch normals field and the built-once arrow template of a
    // singleton terrain; the arrows themselves are built lazily, see
    // #ensureNormals.
    #normals = null;
    #singletonNormals = null;
    // Property layers still on the server (name -> loader, see
    // SimView.deferTerrainPropertyBlobs) and their in-flight/settled fetches.
    #propertyLoaders = new Map();
    #propertyLoads = new Map();
    // Hidden batches a recolor skipped; recolored once shown (#recolor).
    #staleColors = new Set();
    // Shared by every batch's normal arrows (#createNormalVectors).
    #normalParts = null;

    constructor(terrainData, app) {
        this.app = app; // Store reference to app for accessing batch manager
        this.bounds = terrainData.bounds;
        this.dimensions = terrainData.dimensions;
        this.group = null;

        // Set before any field is normalized: #initEmbeddingData needs it to
        // resolve the shared-vs-per-batch layout of a singleton terrain.
        this.isSingleton = terrainData.isSingleton;
        this.heightData = this.#normalizeScalarField(terrainData.heightData, true);
        this.#initProperties(terrainData.properties);
        this.#initEmbeddingData(terrainData.embeddingData);

        const normals = this.#normalizeVectorField(terrainData.normals, 3);
        this.#normals = normals;

        this.#createVisualRepresentations(this.heightData, normals);
    }

    // Reserved color-mode names a property can't be named after -- picking
    // one of these would make getAvailableColorModes/#updateSurfaceColor
    // ambiguous between the built-in mode and the named property.
    static #RESERVED_MODE_NAMES = new Set(["height", "diff", "features"]);

    // Populates this.properties (name -> per-batch data) and
    // this.propertyBounds (name -> {min, max}) from the server's arbitrary
    // named `properties` bag (see SimViewTerrain.properties/TerrainProperty
    // in model.py). Any number of properties (e.g. friction, stiffness, or
    // any custom name) become selectable terrain color modes automatically,
    // with no viewer code changes.
    #initProperties(propertiesData) {
        this.properties = new Map();
        this.propertyBounds = new Map();
        for (const [name, prop] of Object.entries(propertiesData || {})) {
            if (Terrain.#RESERVED_MODE_NAMES.has(name)) {
                console.warn(
                    `Terrain property '${name}' collides with a reserved color mode name and will be ignored.`
                );
                continue;
            }
            if (typeof prop.data?.load === "function") {
                this.#propertyLoaders.set(name, prop.data.load);
            } else {
                this.properties.set(name, this.#normalizeScalarField(prop.data));
            }
            this.propertyBounds.set(name, { min: prop.min, max: prop.max });
        }
    }

    // Per-cell K-wide feature vector (e.g. a reduced-dim PCA projection of a
    // learned backbone's features), enabling the "features" click-to-
    // similarity color mode. Unlike normals (fixed width=3), K is
    // data-driven -- inferred from the flat blob length, the same implicit-
    // width convention Body.js uses for point embeddings -- rather than
    // shipped explicitly. Blob-encoded data arrives as one flat Float32Array;
    // hand-authored JSON as the per-batch nested list json-format.md
    // documents (`array[array[float]]`, each batch's cells flattened).
    #initEmbeddingData(embeddingData) {
        const resolution = this.dimensions.resolutionX * this.dimensions.resolutionY;
        if (embeddingData instanceof Float32Array) {
            const batchCount = this.#embeddingBatchCount(embeddingData, resolution);
            this.embeddingDim = embeddingData.length / (batchCount * resolution);
            this.embeddingData = this.#splitIntoBatches(embeddingData, this.embeddingDim);
        } else if (
            Array.isArray(embeddingData) &&
            embeddingData.length > 0 &&
            typeof embeddingData[0] === "number"
        ) {
            this.embeddingDim = embeddingData.length / resolution;
            this.embeddingData = [embeddingData]; // flat number array => single batch
        } else if (
            Array.isArray(embeddingData) &&
            embeddingData.length > 0 &&
            Array.isArray(embeddingData[0])
        ) {
            const batches = embeddingData.map(toFlatFloat32Array);
            this.embeddingDim = batches[0].length / resolution;
            this.embeddingData = batches;
        } else {
            this.embeddingDim = 0;
            this.embeddingData = null;
        }
    }

    // Reshapes a flat Float32Array of concatenated per-vertex records
    // (`width` floats each) into one subarray view per batch. The batch
    // count is inferred from the data length rather than taken from
    // simBatches: a singleton terrain ships exactly one shared copy
    // (resolution-sized), while per-batch (or legacy broadcast-singleton)
    // data holds simBatches copies -- both split correctly this way.
    #splitIntoBatches(flatArray, width) {
        const resolution = this.dimensions.resolutionX * this.dimensions.resolutionY;
        const perBatch = resolution * width;
        const count = Math.max(1, Math.round(flatArray.length / perBatch));
        const batches = [];
        for (let i = 0; i < count; i++) {
            batches.push(flatArray.subarray(i * perBatch, (i + 1) * perBatch));
        }
        return batches;
    }

    // How many batches an embedding blob spans. Unlike heightData/normals,
    // the per-cell width K isn't known up front (it's inferred from the flat
    // length), so a singleton blob whose total length happens to divide by
    // simBatches is ambiguous between one shared row (K wide) and simBatches
    // legacy broadcast copies (K/simBatches wide each). Identical chunks
    // mean broadcast copies; any difference means one shared row.
    #embeddingBatchCount(flat, resolution) {
        const simBatches = this.app.batchManager.simBatches;
        if (!this.isSingleton) return simBatches;
        if (flat.length % (simBatches * resolution) !== 0) return 1;
        const perBatch = flat.length / simBatches;
        for (let b = 1; b < simBatches; b++) {
            for (let i = 0; i < perBatch; i++) {
                if (flat[i] !== flat[b * perBatch + i]) return 1;
            }
        }
        return simBatches;
    }

    // Normalizes a per-vertex scalar terrain field (heightData, or a named
    // property's data) to an array of one entry per batch. Passes through
    // unchanged if already batched, or if absent (named properties are
    // optional).
    #normalizeScalarField(data, logNormalization = false) {
        if (data instanceof Float32Array) {
            return this.#splitIntoBatches(data, 1);
        }
        if (Array.isArray(data) && data.length > 0 && typeof data[0] === "number") {
            if (logNormalization) {
                console.debug("Normalizing flat heightData to single batch");
            }
            return [data];
        }
        return data;
    }

    // Normalizes a per-vertex width-wide vector field (normals: width=3;
    // embedding: width=K, see #initEmbeddingData) to an array of one batch
    // of vectors.
    #normalizeVectorField(data, width) {
        if (data instanceof Float32Array) {
            return this.#splitIntoBatches(data, width);
        }
        if (Array.isArray(data) && data.length > 0) {
            if (typeof data[0] === "number") {
                // Case: Flat array [x, y, z, x, y, z...]
                console.debug(
                    `Normalizing flat vector field (width=${width}) to single batch of vectors`
                );
                const vectors = [];
                for (let i = 0; i < data.length; i += width) {
                    vectors.push(data.slice(i, i + width));
                }
                return [vectors];
            }
            if (
                Array.isArray(data[0]) &&
                data[0].length > 0 &&
                typeof data[0][0] === "number"
            ) {
                // Case: Array of vectors [[x,y,z], ...] -> Wrap in batch
                console.debug("Normalizing list of vectors to single batch");
                return [data];
            }
        }
        return data;
    }

    #createMaterials() {
        // Create materials for the surface and wireframe
        const surfaceMaterial = new THREE.MeshPhongMaterial({
            vertexColors: true,
            side: THREE.DoubleSide,
            flatShading: false,
            shininess: 10,
        });

        // Each grid edge is drawn once (see #createWireframeGeometry), where
        // a `wireframe: true` mesh drew every interior edge twice at 0.2;
        // 0.36 = 1 - (1 - 0.2)^2 keeps the same look.
        const wireframeMaterial = new THREE.LineBasicMaterial({
            color: 0xffffff,
            opacity: 0.36,
            transparent: true,
        });

        return { surfaceMaterial, wireframeMaterial };
    }

    #createVisualRepresentations(heightData, normals) {
        console.debug(
            `Creating terrain geometry: ${this.dimensions.sizeX}x${this.dimensions.sizeY} m, resolution: ${this.dimensions.resolutionX}x${this.dimensions.resolutionY}`
        );
        const { surfaceMaterial, wireframeMaterial } = this.#createMaterials();

        let singletonSurfaceGeometry = null;
        let singletonWireframeGeometry = null;

        if (this.isSingleton) {
            singletonSurfaceGeometry = this.#createSurfaceGeometryFromHeightData(
                heightData[0],
                0,
                normals?.[0]
            );
            singletonWireframeGeometry = this.#createWireframeGeometry(singletonSurfaceGeometry);
        }

        // Create geometry for each batch
        this.group = new THREE.Group();
        for (let i = 0; i < this.app.batchManager.simBatches; i++) {
            const batchGroup = new THREE.Group();
            batchGroup.name = `batch${i}`;

            const surfaceGeometry = this.isSingleton
                ? singletonSurfaceGeometry
                : this.#createSurfaceGeometryFromHeightData(heightData[i], i, normals?.[i]);

            const surfaceMesh = new THREE.Mesh(surfaceGeometry, surfaceMaterial);
            surfaceMesh.name = "surface";
            surfaceMesh.receiveShadow = true;
            surfaceMesh.castShadow = true;
            batchGroup.add(surfaceMesh);

            const wireframeMesh = new THREE.LineSegments(
                this.isSingleton
                    ? singletonWireframeGeometry
                    : this.#createWireframeGeometry(surfaceGeometry),
                wireframeMaterial
            );
            wireframeMesh.name = "wireframe";
            // The probe only uses "surface" hits; raycasting millions of
            // segments here just cost every click ~0.5 s.
            wireframeMesh.raycast = () => {};
            batchGroup.add(wireframeMesh);

            // Filled on first use (#ensureNormals): even batched, 512 envs'
            // worth of arrows nobody has asked for are wasted work.
            const surfaceNormals = new THREE.Group();
            surfaceNormals.name = "normals";
            surfaceNormals.visible =
                this.app.uiState.terrainVisualizationModes.normals || false;
            batchGroup.add(surfaceNormals);

            for (const [key, value] of Object.entries(
                this.app.uiState.terrainVisualizationModes
            )) {
                const obj = batchGroup.getObjectByName(key);
                if (obj) obj.visible = value;
            }
            // translate by the batch offset
            const batch_offset = this.app.batchManager.getBatchOffset(i);
            batchGroup.position.set(batch_offset.x, batch_offset.y, batch_offset.z);
            this.group.add(batchGroup);
        }
        this.refreshBatchVisibility();
    }

    // Hides the batches BatchManager isn't rendering (see
    // utils/batchVisibility.js), so a scene with hundreds of envs doesn't pay
    // for hundreds of heightfield meshes every frame. Unlike Body's per-batch
    // objects these are still *built* up front -- the geometry is shared for a
    // singleton terrain, and a per-batch terrain needs its heightfield decoded
    // anyway for the terrain-query tooling.
    refreshBatchVisibility() {
        const batchManager = this.app.batchManager;
        if (!batchManager?.isBatchVisible || !this.group) return;
        const showNormals = this.app.uiState.terrainVisualizationModes?.normals;
        for (let i = 0; i < batchManager.simBatches; i++) {
            // group.children[i] is batch i (built in order); getObjectByName
            // searched every earlier batch's whole subtree, O(n^2) overall.
            const batchGroup = this.group.children[i];
            if (!batchGroup) continue;
            batchGroup.visible = batchManager.isBatchVisible(i);
            if (showNormals && batchGroup.visible) this.#ensureNormals(i);
            if (batchGroup.visible && this.#staleColors.has(i)) {
                this.#recolorBatch(i, getCallableFromColorMapName(this.app.uiState.terrainColorMap));
            }
        }
    }

    // Builds batch i's normal arrows the first time they're wanted. Without
    // shipped normals (compute_normals=False) they're read off the surface's
    // computed vertex normals instead.
    #ensureNormals(i) {
        const batchGroup = this.group.children[i];
        const target = batchGroup?.getObjectByName("normals");
        if (!target || target.userData.built) return;
        target.userData.built = true;
        const b = this.isSingleton ? 0 : i;
        const build = () =>
            this.#normals?.[b]
                ? this.#createNormalVectors(this.heightData[b], this.#normals[b])
                : this.#createNormalVectors(
                      this.heightData[b],
                      this.group.children[b].getObjectByName("surface")?.geometry.attributes.normal
                          ?.array,
                      true
                  );
        const source = this.isSingleton
            ? (this.#singletonNormals ??= build()).clone()
            : build();
        if (source.children.length) target.add(...source.children);
    }

    // Normalize a value into [0, 1] against an explicit [min, max] range.
    // Falls back to [0, 1] clamping when the range is missing or degenerate.
    #normalizeToRange(value, min, max) {
        if (
            typeof min !== "number" ||
            typeof max !== "number" ||
            max - min === 0
        ) {
            return Math.max(0, Math.min(1, value));
        }
        const normalized = (value - min) / (max - min);
        return Math.max(0, Math.min(1, normalized));
    }

    calculateNormalizedHeight(height) {
        var normalizedHeight =
            (height - this.bounds.minZ) / (this.bounds.maxZ - this.bounds.minZ);
        normalizedHeight = Number.isFinite(normalizedHeight) ? normalizedHeight : 0;
        normalizedHeight = Math.max(0, Math.min(1, normalizedHeight));
        return normalizedHeight;
    }

    // Reads normal `dataIndex` of a per-batch normals field, which is either
    // a flat Float32Array (blob) or a nested list of [x, y, z].
    static #normalAt(normals, dataIndex) {
        if (ArrayBuffer.isView(normals)) {
            const base = dataIndex * 3;
            return [normals[base], normals[base + 1], normals[base + 2]];
        }
        return normals[dataIndex];
    }

    // Builds one batch's surface geometry from its flattened heightData.
    // `normals` (this batch's, flat or nested, see #normalAt) are used when
    // present and the right length; otherwise normals are computed.
    #createSurfaceGeometryFromHeightData(heightData, batchIndex, normals) {
        const { sizeX, sizeY, resolutionX, resolutionY } = this.dimensions;
        const { minX, minY, maxX, maxY } = this.bounds;
        const count = resolutionX * resolutionY;
        // Same vertices and triangles as THREE.PlaneGeometry(sizeX, sizeY,
        // resolutionX - 1, resolutionY - 1) centred on the bounds -- rows run
        // top (max Y) to bottom, so vertex row r is data row resolutionY - r - 1
        // -- but written straight into typed arrays: PlaneGeometry's JS-array
        // build is ~10x slower on a 1.6M-vertex heightfield.
        const left = (minX + maxX) / 2 - sizeX / 2;
        const top = (minY + maxY) / 2 + sizeY / 2;
        const stepX = sizeX / (resolutionX - 1);
        const stepY = sizeY / (resolutionY - 1);

        // Supplied normals aren't guaranteed unit length (scene.py writes
        // (-dz/dx, -dz/dy, 1) as-is); without any, they're computed below so
        // slopes still get a shading cue.
        const flatNormals = ArrayBuffer.isView(normals);
        const normalCount = flatNormals ? normals.length / 3 : normals?.length ?? 0;
        const useSuppliedNormals = normalCount === count;

        const positions = new Float32Array(count * 3);
        const normalArray = useSuppliedNormals ? new Float32Array(count * 3) : null;
        for (let r = 0, i = 0; r < resolutionY; r++) {
            const y = top - r * stepY;
            const rowStart = (resolutionY - r - 1) * resolutionX;
            for (let col = 0; col < resolutionX; col++, i += 3) {
                const dataIndex = rowStart + col;
                positions[i] = left + col * stepX;
                positions[i + 1] = y;
                positions[i + 2] = heightData[dataIndex];
                if (!normalArray) continue;
                let nx, ny, nz;
                if (flatNormals) {
                    const base = dataIndex * 3;
                    nx = normals[base];
                    ny = normals[base + 1];
                    nz = normals[base + 2];
                } else {
                    [nx, ny, nz] = normals[dataIndex];
                }
                const inv = 1 / (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1);
                nx *= inv;
                ny *= inv;
                nz *= inv;
                if (!Number.isFinite(nx + ny + nz)) {
                    nx = 0;
                    ny = 0;
                    nz = 1;
                }
                normalArray[i] = nx;
                normalArray[i + 1] = ny;
                normalArray[i + 2] = nz;
            }
        }

        const indices = new (count > 65535 ? Uint32Array : Uint16Array)(
            (resolutionX - 1) * (resolutionY - 1) * 6
        );
        for (let r = 0, k = 0; r < resolutionY - 1; r++) {
            for (let col = 0; col < resolutionX - 1; col++) {
                const a = r * resolutionX + col;
                const b = a + resolutionX;
                indices[k++] = a;
                indices[k++] = b;
                indices[k++] = a + 1;
                indices[k++] = b;
                indices[k++] = b + 1;
                indices[k++] = a + 1;
            }
        }

        const geometry = new THREE.BufferGeometry();
        geometry.setIndex(new THREE.BufferAttribute(indices, 1));
        geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
        geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(count * 3), 3));
        if (normalArray) geometry.setAttribute("normal", new THREE.BufferAttribute(normalArray, 3));
        else geometry.computeVertexNormals();

        const callableColormap = getCallableFromColorMapName(
            this.app.uiState.terrainColorMap
        );

        // Apply colors
        this.#updateSurfaceColor(batchIndex, geometry, callableColormap);
        return geometry;
    }

    // The surface's triangle edges as line segments, each edge once:
    // horizontal, vertical, and the diagonal the two triangles of a cell
    // share. Shares the surface's position buffer, so only the index is new --
    // three's `wireframe: true` instead builds a JS array of every triangle's
    // three edges (interior ones twice), ~10x slower on a 1.6M-vertex grid.
    #createWireframeGeometry(surfaceGeometry) {
        const { resolutionX, resolutionY } = this.dimensions;
        const count = resolutionX * resolutionY;
        const indices = new (count > 65535 ? Uint32Array : Uint16Array)(
            2 *
                ((resolutionX - 1) * resolutionY +
                    resolutionX * (resolutionY - 1) +
                    (resolutionX - 1) * (resolutionY - 1))
        );
        for (let r = 0, k = 0; r < resolutionY; r++) {
            for (let col = 0; col < resolutionX; col++) {
                const a = r * resolutionX + col;
                const right = col < resolutionX - 1;
                const down = r < resolutionY - 1;
                if (right) {
                    indices[k++] = a;
                    indices[k++] = a + 1;
                }
                if (down) {
                    indices[k++] = a;
                    indices[k++] = a + resolutionX;
                }
                if (right && down) {
                    indices[k++] = a + 1;
                    indices[k++] = a + resolutionX;
                }
            }
        }
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute("position", surfaceGeometry.attributes.position);
        geometry.setIndex(new THREE.BufferAttribute(indices, 1));
        return geometry;
    }

    // Returns a THREE.Group of normal arrows sampling `normals` (flat or
    // nested, see #normalAt) across the grid; empty when none were shipped.
    // Drawn like ArrowHelpers, but batched: one LineSegments for every shaft
    // and one InstancedMesh for every head, instead of two objects (and two
    // materials) per arrow.
    // `vertexOrder`: `normals` is a surface geometry's flat normal attribute,
    // whose rows run opposite to the data's (see #createSurfaceGeometryFromHeightData).
    #createNormalVectors(heightData, normals, vertexOrder = false) {
        const { sizeX, sizeY, resolutionX, resolutionY } = this.dimensions;
        const { minX, minY } = this.bounds;

        const normalVectors = new THREE.Group();
        normalVectors.visible =
            this.app.uiState.terrainVisualizationModes.normals || false;

        const length = TERRAIN_CONFIG.normalLength;
        // ArrowHelper's default head proportions.
        const headLength = length * 0.2;
        const headWidth = headLength * 0.2;
        const skipFactor = Math.max(
            1,
            Math.floor(resolutionX / TERRAIN_CONFIG.skipNormalCells)
        ); // Adaptive skip factor based on resolution

        if (!normals) return normalVectors; // nothing shipped: no arrows to draw

        const shafts = [];
        const heads = [];
        const origin = new THREE.Vector3();
        const direction = new THREE.Vector3();
        const tip = new THREE.Vector3();
        const up = new THREE.Vector3(0, 1, 0);
        const rotation = new THREE.Quaternion();
        const headScale = new THREE.Vector3(headWidth, headLength, headWidth);
        const matrix = new THREE.Matrix4();
        for (let row = 0; row < resolutionY; row += skipFactor) {
            for (let col = 0; col < resolutionX; col += skipFactor) {
                const dataIndex = row * resolutionX + col;
                if (dataIndex >= heightData.length) continue;
                origin.set(
                    minX + col * (sizeX / (resolutionX - 1)),
                    minY + row * (sizeY / (resolutionY - 1)),
                    heightData[dataIndex]
                );
                const [nx, ny, nz] = Terrain.#normalAt(
                    normals,
                    vertexOrder ? (resolutionY - row - 1) * resolutionX + col : dataIndex
                );
                direction.set(nx, ny, nz).normalize();
                if (!(direction.lengthSq() > 0)) direction.set(0, 0, 1);

                tip.copy(direction).multiplyScalar(length - headLength).add(origin);
                shafts.push(origin.x, origin.y, origin.z, tip.x, tip.y, tip.z);
                tip.copy(direction).multiplyScalar(length).add(origin);
                matrix.compose(tip, rotation.setFromUnitVectors(up, direction), headScale);
                heads.push(...matrix.elements);
            }
        }

        this.#normalParts ??= {
            line: new THREE.LineBasicMaterial({ color: THEME.red, toneMapped: false }),
            head: new THREE.MeshBasicMaterial({ color: THEME.red, toneMapped: false }),
            // ArrowHelper's cone: tip at the origin, pointing along +Y.
            cone: new THREE.CylinderGeometry(0, 0.5, 1, 5, 1).translate(0, -0.5, 0),
        };
        const shaftGeometry = new THREE.BufferGeometry();
        shaftGeometry.setAttribute("position", new THREE.Float32BufferAttribute(shafts, 3));
        const shaftLines = new THREE.LineSegments(shaftGeometry, this.#normalParts.line);
        const headMeshes = new THREE.InstancedMesh(
            this.#normalParts.cone,
            this.#normalParts.head,
            heads.length / 16
        );
        headMeshes.instanceMatrix.array.set(heads);
        // The probe only uses "surface" hits (see the wireframe's).
        shaftLines.raycast = headMeshes.raycast = () => {};
        normalVectors.add(shaftLines, headMeshes);
        return normalVectors;
    }

    // Shows/hides a named sub-object (surface/wireframe/normals) in every batch group.
    toggleVisualization(type, visible) {
        const batchManager = this.app.batchManager;
        this.group.children.forEach((batchGroup, i) => {
            const object = batchGroup.getObjectByName(type);
            if (!object) return;
            object.visible = visible;
            if (type === "normals" && visible && (batchManager?.isBatchVisible?.(i) ?? true)) {
                this.#ensureNormals(i);
            }
        });
    }

    // True while a property layer's data hasn't arrived yet (see loadProperty).
    isPropertyPending(name) {
        return this.#propertyLoaders.has(name) && !this.properties.has(name);
    }

    // Fetches a deferred property layer into this.properties, once; resolves
    // when it's there. A failed fetch is logged and stays failed (no retry
    // storm from the hover tooltip asking on every mouse move).
    loadProperty(name) {
        if (!this.isPropertyPending(name)) return Promise.resolve();
        let load = this.#propertyLoads.get(name);
        if (!load) {
            load = this.#propertyLoaders
                .get(name)()
                .then((data) => {
                    this.properties.set(name, this.#normalizeScalarField(data));
                });
            load.catch((error) => console.error(`Terrain property '${name}' failed to load:`, error));
            this.#propertyLoads.set(name, load);
        }
        return load;
    }

    // Resolves once every property fetch started so far has settled -- for
    // render.py, so a screenshot doesn't catch a layer before it's colored.
    propertyLoadsSettled() {
        return Promise.allSettled(this.#propertyLoads.values());
    }

    #loadAllProperties() {
        for (const name of this.#propertyLoaders.keys()) this.loadProperty(name);
    }

    // Returns the per-batch data array for a diff layer name ("height", or
    // any named property).
    #diffLayerData(layer) {
        if (layer === "height") return this.heightData;
        return this.properties.get(layer);
    }

    // Largest absolute (batchB - batchA) delta over the whole grid for a
    // diff layer, used to scale the diverging colormap so it's centered on
    // zero. Returns 0 (rather than dividing by zero downstream) if the data
    // is missing or the two batches are identical -- callers treat 0 as "no
    // delta to show".
    #maxAbsDelta(layer, batchA, batchB) {
        const data = this.#diffLayerData(layer);
        const a = data && data[batchA];
        const b = data && data[batchB];
        if (!a || !b) return 0;
        let max = 0;
        for (let i = 0; i < a.length; i++) {
            const abs = Math.abs(b[i] - a[i]);
            if (abs > max) max = abs;
        }
        return max;
    }

    // Recolors one batch's surface by uiState.terrainColorMode: "height", a
    // named property (normalized to its shipped range), "diff" (signed
    // batchB - batchA delta) or "features" (cosine similarity to the clicked
    // cell). Data rows run opposite to vertex rows, hence the row inversion.
    #updateSurfaceColor(batchIndex, geometry, callableColormap) {
        if (!geometry) return;
        const position = geometry.attributes.position;
        const colorAttribute = geometry.attributes.color;
        if (!position || !colorAttribute) return;

        const { resolutionX, resolutionY } = this.dimensions;
        const mode = this.app.uiState.terrainColorMode || "height";

        let diffLayer, diffBatchA, diffBatchB, diffLayerData, maxAbsDelta;
        if (mode === "diff") {
            // Diff mode always renders with a fixed diverging colormap
            // (centered on zero), independent of the sequential "Color Map"
            // picker used by height/named properties -- see Legend.js's
            // matching "diff" branch.
            callableColormap = getCallableFromColorMapName("coolwarm");
            diffLayer =
                this.app.uiState.terrainDiffLayer || this.getAvailableDiffLayers()[0];
            diffBatchA = this.app.uiState.terrainDiffBatchA ?? 0;
            diffBatchB =
                this.app.uiState.terrainDiffBatchB ??
                Math.min(1, this.app.batchManager.simBatches - 1);
            diffLayerData = this.#diffLayerData(diffLayer);
            maxAbsDelta = this.#maxAbsDelta(diffLayer, diffBatchA, diffBatchB);
        }

        // "features" mode: cosine similarity of every cell's own embedding
        // (this batch's data -- read below per-vertex, same convention named
        // properties use) to a single fixed query vector, from
        // wherever the user last clicked (any batch/cell). Also forces a
        // fixed diverging colormap, like "diff", since similarity is always
        // a signed [-1, 1] quantity.
        let featureQueryVec, featureQueryNorm;
        if (mode === "features") {
            callableColormap = getCallableFromColorMapName("coolwarm");
            const K = this.embeddingDim;
            const queryIndex = this.app.uiState.terrainFeatureQueryIndex;
            const queryBatch = this.app.uiState.terrainFeatureQueryBatch ?? 0;
            const queryDataBatchIndex = this.isSingleton ? 0 : queryBatch;
            const queryEmbData = this.embeddingData && this.embeddingData[queryDataBatchIndex];
            if (queryEmbData != null && queryIndex != null && K > 0) {
                const qBase = queryIndex * K;
                featureQueryVec = queryEmbData.slice(qBase, qBase + K);
                let qNorm = 0;
                for (let k = 0; k < K; k++) qNorm += featureQueryVec[k] * featureQueryVec[k];
                featureQueryNorm = Math.sqrt(qNorm);
            }
        }

        // Update all colors based on the new colormap
        const lut = colormapLUT(callableColormap);
        const lutLast = lut.length / 3 - 1;
        const colors = colorAttribute.array;
        for (let i = 0; i < position.count; i++) {
            let value;
            if (mode === "diff") {
                const col = i % resolutionX;
                const invertedRow = Math.floor(i / resolutionX);
                const row = resolutionY - invertedRow - 1;
                const dataIndex = row * resolutionX + col;

                const a = diffLayerData && diffLayerData[diffBatchA];
                const b = diffLayerData && diffLayerData[diffBatchB];
                if (a && b && maxAbsDelta > 0) {
                    const delta = b[dataIndex] - a[dataIndex];
                    value = 0.5 + 0.5 * Math.max(-1, Math.min(1, delta / maxAbsDelta));
                } else {
                    value = 0.5; // no delta (or missing data): render as the center color
                }
            } else if (mode === "height") {
                value = this.calculateNormalizedHeight(position.getZ(i));
            } else {
                const col = i % resolutionX;
                const invertedRow = Math.floor(i / resolutionX);
                const row = resolutionY - invertedRow - 1;
                const dataIndex = row * resolutionX + col;

                const propData = this.properties.get(mode);
                if (propData && propData[batchIndex]) {
                    // Normalize against the data range shipped with the property
                    // (falls back to [0, 1]).
                    const propBounds = this.propertyBounds.get(mode) || {};
                    value = this.#normalizeToRange(
                        propData[batchIndex][dataIndex],
                        propBounds.min,
                        propBounds.max
                    );
                } else if (mode === "features") {
                    const K = this.embeddingDim;
                    const dataBatchIndex = this.isSingleton ? 0 : batchIndex;
                    const cellEmbData = this.embeddingData && this.embeddingData[dataBatchIndex];
                    if (featureQueryVec && cellEmbData && K > 0) {
                        const base = dataIndex * K;
                        let dot = 0;
                        let norm = 0;
                        for (let k = 0; k < K; k++) {
                            dot += cellEmbData[base + k] * featureQueryVec[k];
                            norm += cellEmbData[base + k] * cellEmbData[base + k];
                        }
                        norm = Math.sqrt(norm);
                        const cos =
                            norm > 0 && featureQueryNorm > 0
                                ? dot / (norm * featureQueryNorm)
                                : 0;
                        value = 0.5 + 0.5 * Math.max(-1, Math.min(1, cos));
                    } else {
                        value = 0.5; // no query yet (nothing clicked): render as the center color
                    }
                } else {
                    value = this.calculateNormalizedHeight(position.getZ(i));
                }
            }
            if (Number.isFinite(value)) {
                const k = Math.round(Math.max(0, Math.min(1, value)) * lutLast) * 3;
                colors[i * 3] = lut[k];
                colors[i * 3 + 1] = lut[k + 1];
                colors[i * 3 + 2] = lut[k + 2];
            } else {
                // No data: the callable's neutral grey, not a colormap end.
                const color = callableColormap(value);
                colorAttribute.setXYZ(i, color.r, color.g, color.b);
            }
        }
        // Update the buffer
        colorAttribute.needsUpdate = true;
    }

    // Max |delta| for the currently-configured diff layer/batch pair, for
    // Legend.js to label the diverging colorbar's endpoints.
    getDiffMaxAbsDelta() {
        const layer = this.app.uiState.terrainDiffLayer || this.getAvailableDiffLayers()[0];
        const batchA = this.app.uiState.terrainDiffBatchA ?? 0;
        const batchB =
            this.app.uiState.terrainDiffBatchB ??
            Math.min(1, this.app.batchManager.simBatches - 1);
        return this.#maxAbsDelta(layer, batchA, batchB);
    }

    // Recolors the drawn batches' surfaces (a singleton's one shared
    // geometry is batch 0's); hidden batches are marked stale and recolored
    // by refreshBatchVisibility once shown, from the then-current uiState.
    #recolor(callableColormap) {
        const batchManager = this.app.batchManager;
        const batchesToUpdate = this.isSingleton ? 1 : batchManager.simBatches;
        for (let i = 0; i < batchesToUpdate; i++) {
            if (!this.isSingleton && batchManager.isBatchVisible && !batchManager.isBatchVisible(i)) {
                this.#staleColors.add(i);
                continue;
            }
            this.#recolorBatch(i, callableColormap);
        }
    }

    #recolorBatch(i, callableColormap) {
        this.#staleColors.delete(i);
        const surfaceMesh = this.group.children[i].getObjectByName("surface");
        this.#updateSurfaceColor(i, surfaceMesh.geometry, callableColormap);
    }

    // Update terrain colors with current colormap
    setColorMap(colormapName) {
        this.#recolor(getCallableFromColorMapName(colormapName));
    }

    // Update terrain colors with current mode
    setColorMode(mode) {
        // A property layer not fetched yet: color with what's here now (the
        // height fallback, or diff's center color) and again once it lands.
        const layer =
            mode === "diff"
                ? this.app.uiState.terrainDiffLayer || this.getAvailableDiffLayers()[0]
                : mode;
        if (this.isPropertyPending(layer)) {
            this.loadProperty(layer).then(() => {
                this.setColorMode(this.app.uiState.terrainColorMode);
                this.app.legend?.update();
            }, () => {});
        }
        this.#recolor(getCallableFromColorMapName(this.app.uiState.terrainColorMap));
    }

    getAvailableColorModes() {
        const modes = [];
        if (this.heightData && this.heightData.length > 0) {
            modes.push("height");
        }
        for (const name of this.propertyBounds.keys()) {
            const data = this.properties.get(name);
            if ((data && data.length > 0) || this.#propertyLoaders.has(name)) modes.push(name);
        }
        if (this.app.batchManager.simBatches >= 2) {
            modes.push("diff");
        }
        if (this.embeddingData && this.embeddingData.length > 0) {
            modes.push("features");
        }
        return modes;
    }

    // Layer names ("height", or any named property) with per-batch data
    // present, for the diff mode's layer picker in Controls.js. "features"
    // isn't a scalar layer (it's a K-dim embedding) so it can't be a diff
    // target either, same reason "diff" itself is excluded.
    getAvailableDiffLayers() {
        return this.getAvailableColorModes().filter(
            (mode) => mode !== "diff" && mode !== "features"
        );
    }

    // Resolves a world-space (x, y) point -- clicked/hovered on
    // `spatialBatchIndex`'s own terrain patch, hence that batch's world
    // offset is what maps it back to local grid coordinates -- to a grid
    // (col, row) index. Returns `null` if the point falls outside the
    // terrain extent (or off the grid after rounding).
    #resolveGridIndex(x, y, spatialBatchIndex) {
        const batchOffset = this.app.batchManager.getBatchOffset(spatialBatchIndex);
        const localX = x - batchOffset.x;
        const localY = y - batchOffset.y;

        const { sizeX, sizeY, resolutionX, resolutionY } = this.dimensions;
        const { minX, minY, maxX, maxY } = this.bounds;

        if (localX < minX || localX > maxX || localY < minY || localY > maxY) {
            return null;
        }

        const col = Math.round(((localX - minX) / sizeX) * (resolutionX - 1));
        const row = Math.round(((localY - minY) / sizeY) * (resolutionY - 1));
        if (col < 0 || col >= resolutionX || row < 0 || row >= resolutionY) return null;

        return row * this.dimensions.resolutionX + col;
    }

    // Reads height and every named property for `dataBatchIndex` at an
    // already-resolved flat grid index (see #resolveGridIndex). Shared by
    // getPropertiesAt and getPropertiesAtAllBatches so both look up data the
    // same way.
    #propsAtIndex(dataIndex, dataBatchIndex) {
        const props = {};
        if (this.heightData && this.heightData[dataBatchIndex]) {
            props.height = this.heightData[dataBatchIndex][dataIndex];
        } else {
            return null;
        }
        for (const [name, data] of this.properties) {
            if (data && data[dataBatchIndex]) {
                props[name] = data[dataBatchIndex][dataIndex];
            }
        }
        return props;
    }

    // Hovering the terrain is what asks for every property's value, so it's
    // what fetches the deferred layers; they show up on a later mouse move.
    getPropertiesAt(x, y, batchIndex) {
        this.#loadAllProperties();
        const dataIndex = this.#resolveGridIndex(x, y, batchIndex);
        if (dataIndex === null) return null;
        const dataBatchIndex = this.isSingleton ? 0 : batchIndex;
        return this.#propsAtIndex(dataIndex, dataBatchIndex);
    }

    // Like getPropertiesAt, but returns every batch's properties at the same
    // grid cell -- the world point `(x, y)` was clicked/hovered on
    // `hoveredBatchIndex`'s terrain patch (batches are laid out side by side
    // in world space, each at its own offset), so that's the one used to
    // resolve the point to a grid cell; every other batch's value at that
    // *same* cell is then read directly, without re-applying its own world
    // offset to the original point (which would incorrectly re-project it
    // onto a different patch entirely). Returns `null` if the point is
    // outside the terrain extent; otherwise a `Map<batchIndex, props>`
    // (batches whose data lookup fails, e.g. a missing field, are omitted).
    getPropertiesAtAllBatches(x, y, hoveredBatchIndex) {
        this.#loadAllProperties();
        const dataIndex = this.#resolveGridIndex(x, y, hoveredBatchIndex);
        if (dataIndex === null) return null;

        const simBatches = this.app.batchManager.simBatches;
        const result = new Map();
        for (let i = 0; i < simBatches; i++) {
            const dataBatchIndex = this.isSingleton ? 0 : i;
            const props = this.#propsAtIndex(dataIndex, dataBatchIndex);
            if (props) result.set(i, props);
        }
        return result;
    }

    // Sets the click-to-similarity query cell/batch and switches to
    // "features" color mode -- the terrain-click analog of
    // Body.recolorBySimilarity. `(x, y)` was clicked on `batchIndex`'s own
    // terrain patch, resolved to a grid cell the same way getPropertiesAt
    // does. Returns false (no query set) if the click missed the terrain extent.
    setFeatureQueryAt(x, y, batchIndex) {
        const dataIndex = this.#resolveGridIndex(x, y, batchIndex);
        if (dataIndex === null) return false;
        this.app.uiState.terrainFeatureQueryIndex = dataIndex;
        this.app.uiState.terrainFeatureQueryBatch = batchIndex;

        // Route through the lil-gui "colorMode" controller when one exists,
        // so its onChange (Controls.js::updateTerrainColorMode) handles the
        // mode switch + legend refresh + dropdown sync in one place, exactly
        // like applyViewState does for view-state restores (see
        // Controls.js::findController's docs -- setValue() both updates
        // uiState via onChange and refreshes the widget's display). Falls
        // back to updating the color mode directly when there's no UI
        // (tests, or any headless embedding of Terrain).
        const controller = this.app.uiControls?.findController?.("colorMode");
        if (controller) {
            controller.setValue("features");
        } else {
            this.app.uiState.terrainColorMode = "features";
            this.setColorMode("features");
        }
        return true;
    }

    // Get THREE.js group containing all visualizations
    getObject3D() {
        return this.group;
    }

    // Clean up resources when terrain is no longer needed
    dispose() {
        const geometries = new Set();
        const materials = new Set();

        for (const batchGroup of this.group.children) {
            batchGroup.traverse((child) => {
                if (child.isInstancedMesh) child.dispose(); // frees its instanceMatrix buffer
                if (child.geometry) geometries.add(child.geometry);
                if (child.material) {
                    if (Array.isArray(child.material)) {
                        child.material.forEach((m) => materials.add(m));
                    } else {
                        materials.add(child.material);
                    }
                }
            });
        }
        // this.group is what SimView added to the scene.
        this.group.parent?.remove(this.group);

        geometries.forEach((g) => g.dispose());
        materials.forEach((m) => m.dispose());
        this.group = null;
    }
}
