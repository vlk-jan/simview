import * as THREE from "three";
import { BODY_CONFIG, BODY_VECTOR_CONFIG, TRAIL_CONFIG } from "../config.js";
import {
    createGeometry,
    createMesh,
    createPoints,
    createContactPoints,
    disposeMaterial,
    createArrow,
    toFlatFloat32Array,
} from "./utils.js";
import { colormapLUT, getCallableFromColorMapName, NO_DATA_COLOR } from "./colormap.js";
import { cosineSimilarityToQuery } from "./similarity.js";

// Optional per-batch 3-vector state fields (see updateState).
const VECTOR_ATTRS = ["velocity", "angularVelocity", "force", "torque"];

function sameIndices(a, b) {
    if (a.length !== b.length) return false;
    for (let k = 0; k < a.length; k++) if (a[k] !== b[k]) return false;
    return true;
}

export class Body {
    constructor(bodyData, app) {
        this.app = app;
        this.name = bodyData.name;
        this.simBatches = app.batchManager.simBatches;

        // Mandatory attributes
        this.positions = Array(this.simBatches)
            .fill()
            .map(() => new THREE.Vector3());
        this.quaternions = Array(this.simBatches)
            .fill()
            .map(() => new THREE.Quaternion());
        this.rotations = Array(this.simBatches)
            .fill()
            .map(() => new THREE.Euler()); // For debugging/display

        // Initialize pose from bodyTransform if available
        if (bodyData.bodyTransform) {
            const transforms = Array.isArray(bodyData.bodyTransform[0]) ? bodyData.bodyTransform : [bodyData.bodyTransform];
            for (let i = 0; i < Math.min(this.simBatches, transforms.length); i++) {
                const t = transforms[i];
                if (t.length >= 7) {
                    this.positions[i].set(t[0], t[1], t[2]);
                    // bodyTransform is [x, y, z, w, qx, qy, qz] (docs/dev/json-format.md);
                    // Three.js set() takes (x, y, z, w)
                    this.quaternions[i].set(t[4], t[5], t[6], t[3]);
                    this.rotations[i].setFromQuaternion(this.quaternions[i]);
                }
            }
        }

        // Optional attributes management: only what the JSON actually declares as
        // available is exposed to the UI, so options for missing data stay hidden.
        this.availableAttributes = new Set();
        if (bodyData.availableAttributes) {
            bodyData.availableAttributes.forEach(attr => this.availableAttributes.add(attr));
        }

        // Storage/updaters are always set up so state updates can be applied if
        // data arrives, independent of whether the attribute is UI-visible.
        this.attributeStorage = new Map();
        this.attributeUpdaters = new Map();

        VECTOR_ATTRS.forEach(attr => {
            this.attributeStorage.set(attr, Array(this.simBatches).fill().map(() => new THREE.Vector3()));
            this.attributeUpdaters.set(attr, (data, batchIndex) => this.updateBodyVector(attr, data, batchIndex));
        });

        this.attributeStorage.set("contacts", Array(this.simBatches).fill().map(() => []));
        this.attributeUpdaters.set("contacts", (data, batchIndex) => this.updateContactPointsVisibility(data, batchIndex));

        this.hasContacts = this.availableAttributes.has("contacts");

        // Reusable temporaries for hot-path matrix updates (avoid per-frame allocations)
        this._worldPos = new THREE.Vector3();
        this._unitScale = new THREE.Vector3(1, 1, 1);
        // Used to hide an instanced batch, which has no per-instance visibility.
        this._zeroScale = new THREE.Vector3(0, 0, 0);
        this._matrix = new THREE.Matrix4();
        this._normalizedVec = new THREE.Vector3();

        // Scene setup
        this.group = new THREE.Group();
        this.group.name = this.name;
        this.batchGroups = [];
        this.bodyVectors = [];
        this.contactPoints = [];
        this.contactPointSizes = [];
        // Per batch, the contact indices currently lit (see updateContactPointsVisibility).
        this._litContacts = [];
        // A point cloud is its own kind of object rather than a body drawn
        // "as points", so it stays out of Body Visualization Mode entirely --
        // "none" included -- and follows setPointCloudsVisible instead.
        this.isPointCloud = bodyData.shape?.type === "pointcloud";
        this.representations = { mesh: [], wireframe: [], points: [] };
        this.createBatchGroups(bodyData);
        // Model-level initial visibility, ANDed with the time-ranged pass
        // (AnimationController.updateScene / utils/visibleRanges.js).
        this.userVisible = bodyData.visible !== false;
        this.visibleRanges = bodyData.visibleRanges ?? null;
        this.group.visible = this.userVisible;

        // Position/orientation history across all loaded states, per batch. Local
        // (un-offset) coordinates, shared by trail rendering and error metrics.
        this.validStates = 0;
        this.positionHistory = [];
        this.quaternionHistory = [];
        this.trails = [];
        this._trailStateIndex = -1;
        // Capacity of the trail position buffers, and how much of it has
        // actually been written -- see finalizeTrails.
        this._trailCapacity = 0;
        this._trailFilledCount = 0;
    }

    setTimeVisible(flag) {
        this.group.visible = flag && this.userVisible;
    }

    // --- History (position/orientation over all states) ---

    allocateHistory(numStates) {
        this.allocatedStates = numStates;
        this.validStates = numStates;
        this.positionHistory = Array(this.simBatches)
            .fill()
            .map(() => new Float32Array(numStates * 3));
        this.quaternionHistory = Array(this.simBatches)
            .fill()
            .map(() => new Float32Array(numStates * 4));
    }

    setHistoryPointAt(stateIndex, bodyState) {
        if (!bodyState.bodyTransform) return;
        const transformData = bodyState.bodyTransform;
        const transforms = Array.isArray(transformData[0])
            ? transformData
            : [transformData];
        for (let i = 0; i < Math.min(this.simBatches, transforms.length); i++) {
            const t = transforms[i];
            if (t.length < 7) continue;
            const pBase = stateIndex * 3;
            this.positionHistory[i][pBase] = t[0];
            this.positionHistory[i][pBase + 1] = t[1];
            this.positionHistory[i][pBase + 2] = t[2];
            const qBase = stateIndex * 4;
            // Stored as (x, y, z, w) to match THREE.Quaternion's convention.
            this.quaternionHistory[i][qBase] = t[4];
            this.quaternionHistory[i][qBase + 1] = t[5];
            this.quaternionHistory[i][qBase + 2] = t[6];
            this.quaternionHistory[i][qBase + 3] = t[3];
        }
    }

    appendHistoryPointAt(stateIndex, bodyState) {
        if (!this.positionHistory || this.positionHistory.length === 0) {
            this.allocateHistory(100);
            this.validStates = 0;
        }
        if (stateIndex >= this.allocatedStates) {
            const newNumStates = Math.max(stateIndex + 1, this.allocatedStates * 2 || 100);
            for(let i=0; i<this.simBatches; i++) {
                const newPos = new Float32Array(newNumStates * 3);
                newPos.set(this.positionHistory[i]);
                this.positionHistory[i] = newPos;
                const newQuat = new Float32Array(newNumStates * 4);
                newQuat.set(this.quaternionHistory[i]);
                this.quaternionHistory[i] = newQuat;
            }
            this.allocatedStates = newNumStates;
        }
        this.setHistoryPointAt(stateIndex, bodyState);
        // Frames this body was omitted from would otherwise read as the origin:
        // hold the last known pose (or, before its first frame, this one).
        const filled = this.validStates || 0;
        const source = filled > 0 ? filled - 1 : stateIndex;
        for (let s = filled; s < stateIndex; s++) {
            for (let i = 0; i < this.simBatches; i++) {
                this.positionHistory[i].copyWithin(s * 3, source * 3, source * 3 + 3);
                this.quaternionHistory[i].copyWithin(s * 4, source * 4, source * 4 + 4);
            }
        }
        this.validStates = Math.max(filled, stateIndex + 1);
    }

    // A point cloud with no per-frame data is a static prop, not a body with
    // a pose worth reading, tracking or profiling terrain under. One that
    // does move (validStates > 0) counts like any other body. Only settled
    // once the store's histories are appended (SimView.onStoreReady).
    get hasPose() {
        return !this.isPointCloud || this.validStates > 0;
    }

    // --- Trails ---

    // Brings the trail lines up to date with `validStates`. Called once per
    // loaded chunk, which in live mode means once per pushed frame -- so it
    // must not do work proportional to the whole run each time, or a long live
    // stream costs O(T^2) overall. It appends only the newly-recorded points
    // into the existing buffers, and reallocates just when the geometry has
    // none yet or is out of capacity (amortized O(1) per point, since the
    // capacity follows positionHistory's doubling growth).
    finalizeTrails() {
        const count = this.validStates || 0;
        if (count < 2) return;
        if (this.trails.length !== this.simBatches || this._trailCapacity < count) {
            this._rebuildTrails(count);
        } else {
            this._appendTrailPoints(count);
        }
        this._trailStateIndex = -1;
        const currentIndex = this.app.animationController
            ? this.app.animationController.currentStateIndex
            : 0;
        this.updateTrails(currentIndex);
    }

    _batchOffset(batchIndex) {
        return this.app.batchManager
            ? this.app.batchManager.getBatchOffset(batchIndex)
            : { x: 0, y: 0, z: 0 };
    }

    // Writes local history points [from, to) into a batch's world-space trail
    // buffer. Batch offsets are fixed once BatchManager._initialize has run, so
    // points written in an earlier pass stay valid.
    _writeTrailPoints(worldPositions, batchIndex, from, to) {
        const offset = this._batchOffset(batchIndex);
        const localPositions = this.positionHistory[batchIndex];
        for (let s = from; s < to; s++) {
            const base = s * 3;
            worldPositions[base] = localPositions[base] + offset.x;
            worldPositions[base + 1] = localPositions[base + 1] + offset.y;
            worldPositions[base + 2] = localPositions[base + 2] + offset.z;
        }
    }

    _rebuildTrails(count) {
        this.disposeTrails();
        // Match positionHistory's allocation so the trail buffer only has to be
        // rebuilt when that one grows (i.e. O(log T) times over a live run).
        const capacity = Math.max(this.allocatedStates || 0, count);
        for (let i = 0; i < this.simBatches; i++) {
            const worldPositions = new Float32Array(capacity * 3);
            this._writeTrailPoints(worldPositions, i, 0, count);
            const geometry = new THREE.BufferGeometry();
            const attribute = new THREE.BufferAttribute(worldPositions, 3);
            attribute.setUsage(THREE.DynamicDrawUsage);
            geometry.setAttribute("position", attribute);
            geometry.setDrawRange(0, 1);
            const color = this.app.batchManager
                ? this.app.batchManager.getColorForBatch(i)
                : 0xffffff;
            const material = new THREE.LineBasicMaterial({
                color,
                transparent: true,
                opacity: TRAIL_CONFIG.opacity,
            });
            const line = new THREE.Line(geometry, material);
            line.frustumCulled = false;
            line.visible = this.#trailVisible(i);
            this.group.add(line);
            this.trails[i] = line;
        }
        this._trailCapacity = capacity;
        this._trailFilledCount = count;
    }

    _appendTrailPoints(count) {
        const from = this._trailFilledCount || 0;
        if (count <= from) return;
        for (let i = 0; i < this.simBatches; i++) {
            const line = this.trails[i];
            if (!line) continue;
            const attribute = line.geometry.getAttribute("position");
            this._writeTrailPoints(attribute.array, i, from, count);
            // Re-upload only the appended slice rather than the whole buffer.
            attribute.addUpdateRange(from * 3, (count - from) * 3);
            attribute.needsUpdate = true;
        }
        this._trailFilledCount = count;
    }

    updateTrails(stateIndex) {
        if (this._trailStateIndex === stateIndex || this.trails.length === 0) return;
        this._trailStateIndex = stateIndex;
        const count = Math.max(1, Math.min(stateIndex + 1, this.validStates || 1));
        for (const line of this.trails) {
            if (line) line.geometry.setDrawRange(0, count);
        }
    }

    toggleTrails(visible) {
        this.trails.forEach(
            (line, i) => line && (line.visible = visible && this.#isBatchVisible(i))
        );
    }

    // A trail is drawn only for a batch that's drawn: in focused mode the
    // other batches' grid cells are empty, so their trails would float
    // across nothing.
    #trailVisible(batchIndex) {
        return (this.app.uiState.trailsVisible || false) && this.#isBatchVisible(batchIndex);
    }

    disposeTrails() {
        for (const line of this.trails) {
            if (line) {
                this.group.remove(line);
                line.geometry.dispose();
                line.material.dispose();
            }
        }
        this.trails = [];
        this._trailCapacity = 0;
        this._trailFilledCount = 0;
    }

    createBatchGroups(bodyData) {
        const shape = bodyData.shape;

        // Per-point static color (shape.color) and similarity embedding
        // (shape.embedding), both optional -- see SimViewBody.create_pointcloud.
        // embeddingDim is inferred from the flat length (same implicit-width
        // convention Terrain.js uses for its per-cell embedding channel)
        // rather than shipped explicitly.
        this.pointCount = 0;
        this.pointColors = null;
        this.pointEmbedding = null;
        this.embeddingDim = 0;
        this.pointColorLayers = new Map(); // name -> flat RGB, see showColorLayer
        this.selectedPointIndex = null;

        // Initialize instanced representations
        if (shape.points && shape.points.length > 0) {
            this.pointCount = toFlatFloat32Array(shape.points).length / 3;
            if (shape.color) {
                this.pointColors = toFlatFloat32Array(shape.color);
            }
            for (const [layer, rgb] of Object.entries(shape.colorLayers || {})) {
                this.pointColorLayers.set(layer, toFlatFloat32Array(rgb));
            }
            if (shape.embedding) {
                this.pointEmbedding = toFlatFloat32Array(shape.embedding);
                this.embeddingDim = this.pointCount
                    ? this.pointEmbedding.length / this.pointCount
                    : 0;
            }
            this.representations["points"] = this.createInstancedRepresentation(
                "points",
                shape.points,
                BODY_CONFIG.points,
                bodyData
            );
        }

        if (shape.type !== "pointcloud") {
            const geometry = createGeometry(shape, BODY_CONFIG.geometry);
            if (geometry) {
                this.representations["mesh"] = this.createInstancedRepresentation(
                    "mesh",
                    geometry,
                    {},
                    bodyData
                );
                this.representations["wireframe"] = this.createInstancedRepresentation(
                    "wireframe",
                    geometry,
                    BODY_CONFIG.wireframe,
                    bodyData
                );
            }
        }

        // Initialize contact points
        if (
            this.hasContacts &&
            (shape.type === "pointcloud" || shape.type === "mesh" || shape.points || shape.vertices)
        ) {
            const points = shape.points || shape.vertices;
            this.initializeInstancedContactPoints(points);
        }

        // Per-batch groups (axes, arrows) and per-batch point clouds are built
        // lazily, one batch at a time -- with hundreds of RL envs, eagerly
        // constructing them all is both the startup cost and the memory
        // footprint, and in focused mode most are never looked at.
        this.refreshBatchVisibility();

        // Initial update of instances
        this.updateAllInstances();
    }

    // Ensures the per-batch scene objects exist for every currently-visible
    // batch, and hides the rest. Called at construction and again whenever
    // BatchManager's visible set changes (focus moved, render mode toggled).
    refreshBatchVisibility() {
        for (let i = 0; i < this.simBatches; i++) {
            const visible = this.#isBatchVisible(i);
            if (visible) this.#ensureBatchObjects(i);

            if (this.batchGroups[i]) this.batchGroups[i].visible = visible;
            const pointsRep = this.representations["points"];
            if (Array.isArray(pointsRep) && pointsRep[i]) {
                pointsRep[i].visible = visible && this.#pointsVisible();
            }
            if (this.contactPoints[i]) {
                this.contactPoints[i].visible =
                    visible && (this.app.uiState.attributeVisible.contacts || false);
            }
            // (this.trails isn't set yet on the construction-time call.)
            if (this.trails?.[i]) this.trails[i].visible = this.#trailVisible(i);
        }
        // Hidden batches' instances collapse to zero scale (see updateInstanceMatrix).
        this.updateAllInstances();
    }

    // Should this body's points be on screen right now? A point-cloud body
    // answers to its own "Show Point Clouds" toggle; every other body's
    // points are one of its visualization modes, like mesh and wireframe.
    #pointsVisible() {
        return this.isPointCloud
            ? this.app.uiState.pointCloudsVisible !== false
            : this.app.uiState.bodyVisualizationMode === "points";
    }

    // Applies the "Show Point Clouds" toggle. A no-op on bodies that aren't
    // point clouds -- their points belong to the visualization mode instead.
    setPointCloudsVisible(visible) {
        if (!this.isPointCloud) return;
        const pointsRep = this.representations["points"];
        if (!Array.isArray(pointsRep)) return;
        pointsRep.forEach((points, i) => {
            if (points) points.visible = visible && this.#isBatchVisible(i);
        });
    }

    #isBatchVisible(batchIndex) {
        const batchManager = this.app.batchManager;
        return batchManager?.isBatchVisible
            ? batchManager.isBatchVisible(batchIndex)
            : true;
    }

    #ensureBatchObjects(batchIndex) {
        if (this.batchGroups[batchIndex]) return;

        const batchGroup = new THREE.Group();
        batchGroup.name = `${this.name}_batch_${batchIndex}`;
        this.group.add(batchGroup);
        this.batchGroups[batchIndex] = batchGroup;

        // Debug axes helper, one per batch (not instanced).
        const axes = new THREE.AxesHelper(1);
        axes.visible = this.app.uiState.axesVisible;
        batchGroup.add(axes);

        // Body vectors (arrows), one set per batch (not instanced).
        this.initializeBodyVectors(batchGroup, BODY_VECTOR_CONFIG, batchIndex);

        this.#ensurePointsForBatch(batchIndex);
        this.#ensureContactPointsForBatch(batchIndex);
        this.updateInstanceMatrix(batchIndex);
    }

    // Builds this batch's point cloud, if the body has one and it hasn't been
    // built yet. Every batch shows the same points in the same colors, so all
    // batches share one geometry and material; each batch still gets its own
    // THREE.Points for its pose, visibility and raycast userData.
    #ensurePointsForBatch(batchIndex) {
        const pointsRep = this.representations["points"];
        if (!Array.isArray(pointsRep) || pointsRep[batchIndex]) return;
        const source = this._pointsSource;
        if (!source) return;

        const shared = pointsRep.find(Boolean);
        const points = shared
            ? new THREE.Points(shared.geometry, shared.material)
            : createPoints(
                  source.geometry,
                  source.config,
                  true,
                  // Built after a recolor (layer, similarity) it matches that.
                  this.shownPointColors ?? this.pointColors
              );
        if (!points) return;
        points.visible = this.#pointsVisible();
        // Lets InteractionController resolve a raycast hit back to this
        // body/batch without a reverse lookup.
        points.userData.bodyName = this.name;
        points.userData.batchIndex = batchIndex;
        this.group.add(points);
        pointsRep[batchIndex] = points;
    }

    #ensureContactPointsForBatch(batchIndex) {
        const source = this._contactPointsSource;
        if (!source || this.contactPoints[batchIndex]) return;

        const contactPoints = createContactPoints(source, BODY_CONFIG.contactPoints);
        if (!contactPoints) return;
        const sizeAttribute = new THREE.Float32BufferAttribute(
            new Float32Array(contactPoints.geometry.getAttribute("position").count),
            1
        );
        contactPoints.geometry.setAttribute("size", sizeAttribute);
        // The attribute's own array, so updates write straight into it.
        this.contactPointSizes[batchIndex] = sizeAttribute.array;
        this._litContacts[batchIndex] = [];
        contactPoints.visible = this.app.uiState.attributeVisible.contacts || false;
        this.group.add(contactPoints);
        this.contactPoints[batchIndex] = contactPoints;
        // Light whatever this batch's current frame already has.
        this.updateContactPointsVisibility(this.attributeStorage.get("contacts")[batchIndex], batchIndex);
    }

    // Returns [] for "points" (the per-batch Points objects are built lazily
    // by #ensurePointsForBatch) and one InstancedMesh covering every batch
    // for "mesh"/"wireframe".
    createInstancedRepresentation(type, source, config, bodyData) {
        if (type === "points") {
            // The per-batch Points objects themselves are built on demand by
            // #ensurePointsForBatch; keep what they're built from.
            this._pointsSource = { geometry: source, config };
            return [];
        } else {
            let material;
            if (type === "mesh") {
                material = createMesh(source, config).material;
                // Per-body look declared at authoring time (SimViewBody.color/opacity).
                if (bodyData.color) material.color.setRGB(...bodyData.color);
                if (bodyData.opacity != null) {
                    material.transparent = true;
                    material.opacity = bodyData.opacity;
                    material.depthWrite = false;
                }
            } else if (type === "wireframe") {
                // InstancedMesh only works with Mesh primitives, so we use a Mesh material with wireframe: true
                material = new THREE.MeshBasicMaterial({
                    color: config.color || 0x4080ff,
                    wireframe: true,
                    transparent: config.transparent || false,
                    opacity: config.opacity || 1.0
                });
            }

            const instancedMesh = new THREE.InstancedMesh(source, material, this.simBatches);
            instancedMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
            // Instances are placed by setMatrixAt (see updateInstanceMatrix),
            // which leaves this object's own matrixWorld at identity. THREE
            // computes an InstancedMesh's bounding sphere lazily on the first
            // frustum test and then caches it forever -- instanceMatrix.needsUpdate
            // does not invalidate it -- so bodies that travel away from wherever
            // they started get culled wholesale once that stale sphere leaves the
            // frustum. Skip the test rather than recomputing the sphere every
            // frame across every batch; trails do the same for the same reason.
            instancedMesh.frustumCulled = false;
            instancedMesh.visible = this.app.uiState.bodyVisualizationMode === type;
            instancedMesh.castShadow = (type === "mesh");
            instancedMesh.receiveShadow = (type === "mesh");
            this.group.add(instancedMesh);
            return instancedMesh;
        }
    }

    initializeInstancedContactPoints(points) {
        if (!points?.length) return;
        // Same lazy treatment as the point clouds: remember the source, build
        // each batch's object in #ensureContactPointsForBatch on demand.
        this._contactPointsSource = points;
    }

    // `visibleOnly`: per-frame updates skip hidden batches, whose instances
    // stay collapsed until refreshBatchVisibility recomposes them all.
    updateAllInstances(visibleOnly = false) {
        for (let i = 0; i < this.simBatches; i++) {
            if (visibleOnly && !this.#isBatchVisible(i)) continue;
            this.updateInstanceMatrix(i);
        }
        // Set needsUpdate only once after all matrices are updated
        if (this.representations["mesh"] instanceof THREE.InstancedMesh) {
            this.representations["mesh"].instanceMatrix.needsUpdate = true;
        }
        if (this.representations["wireframe"] instanceof THREE.InstancedMesh) {
            this.representations["wireframe"].instanceMatrix.needsUpdate = true;
        }
    }

    updateInstanceMatrix(batchIndex) {
        if (batchIndex >= this.simBatches) return;

        const position = this.positions[batchIndex];
        const quaternion = this.quaternions[batchIndex];

        if (!position || !quaternion) {
            console.warn(`Position or quaternion missing for batch ${batchIndex}`);
            return;
        }

        const offset = this.app.batchManager
            ? this.app.batchManager.getBatchOffset(batchIndex)
            : { x: 0, y: 0, z: 0 };

        this._worldPos.set(
            position.x + offset.x,
            position.y + offset.y,
            position.z + offset.z
        );

        // One InstancedMesh covers every batch in a single draw call, so a
        // hidden batch is collapsed to zero scale (there's no per-instance
        // visibility flag) rather than being removed. So is a non-finite
        // (NaN) pose, at the origin: a NaN matrix would also poison the
        // bounding sphere every batch's raycast is tested against.
        if (!this.#poseFinite(batchIndex)) {
            this._matrix.makeScale(0, 0, 0);
        } else {
            const scale = this.#isBatchVisible(batchIndex)
                ? this._unitScale
                : this._zeroScale;
            this._matrix.compose(this._worldPos, quaternion, scale);
        }

        // Update InstancedMesh instances without setting needsUpdate yet
        if (this.representations["mesh"] instanceof THREE.InstancedMesh) {
            this.representations["mesh"].setMatrixAt(batchIndex, this._matrix);
        }
        if (this.representations["wireframe"] instanceof THREE.InstancedMesh) {
            this.representations["wireframe"].setMatrixAt(batchIndex, this._matrix);
        }
        // Everything below positions real objects, which are simply hidden
        // when the batch isn't visible -- so recompose at unit scale.
        this._matrix.compose(this._worldPos, quaternion, this._unitScale);

        // Update non-instanced representations with strict index checks
        const pointsRep = this.representations["points"];
        if (Array.isArray(pointsRep) && pointsRep[batchIndex]) {
            pointsRep[batchIndex].position.copy(this._worldPos);
            pointsRep[batchIndex].quaternion.copy(quaternion);
        }

        if (Array.isArray(this.contactPoints) && this.contactPoints[batchIndex]) {
            this.contactPoints[batchIndex].position.copy(this._worldPos);
            this.contactPoints[batchIndex].quaternion.copy(quaternion);
        }

        if (Array.isArray(this.batchGroups) && this.batchGroups[batchIndex]) {
            this.batchGroups[batchIndex].position.copy(this._worldPos);
            this.batchGroups[batchIndex].quaternion.copy(quaternion);
        }
    }

    #poseFinite(batchIndex) {
        const p = this.positions[batchIndex];
        const q = this.quaternions[batchIndex];
        return Number.isFinite(p.x + p.y + p.z + q.x + q.y + q.z + q.w);
    }

    updateAttribute(attr, data, batchIndex) {
        if (!this.attributeStorage.has(attr) || batchIndex >= this.simBatches)
            return;
        const storage = this.attributeStorage.get(attr);
        if (attr === "contacts") {
            storage[batchIndex] = Array.isArray(data) ? data : [];
        } else {
            storage[batchIndex].fromArray(data.length >= 3 ? data : [0, 0, 0]);
        }
        const updater = this.attributeUpdaters.get(attr);
        if (updater) updater(storage[batchIndex], batchIndex);
    }

    // Applies one resolved frame. Each field is either per-batch rows
    // ([[...], ...]) or a single row applied to batch 0.
    updateState(bodyState) {
        // Update from bodyTransform (combined position + orientation [w,x,y,z])
        if (bodyState.bodyTransform) {
            const transformData = bodyState.bodyTransform;
            if (Array.isArray(transformData[0])) {
                for (let i = 0; i < Math.min(this.simBatches, transformData.length); i++) {
                    this.#applyTransform(transformData[i], i);
                }
            } else {
                this.#applyTransform(transformData, 0);
            }
        }

        // Update vector attributes (velocity, angularVelocity, force, torque). Each
        // is provided directly under its own key, batched or single like bodyTransform.
        for (const attr of VECTOR_ATTRS) {
            const data = bodyState[attr];
            if (!data) continue;
            if (Array.isArray(data[0])) {
                for (let i = 0; i < Math.min(this.simBatches, data.length); i++) {
                    this.updateAttribute(attr, data[i], i);
                }
            } else {
                this.updateAttribute(attr, data, 0);
            }
        }

        // Batches with no contacts this frame (columnar `null`, absent key, or
        // beyond a short/empty array) are cleared, otherwise the previous
        // frame's markers stay lit until the next frame that has contacts.
        const contactsData = Array.isArray(bodyState.contacts) ? bodyState.contacts : [];
        const storage = this.attributeStorage.get("contacts");
        for (let i = 0; i < this.simBatches; i++) {
            if (i < contactsData.length) this.updateAttribute("contacts", contactsData[i], i);
            else if (storage[i].length) this.updateAttribute("contacts", [], i);
        }

        // Finally update the drawn batches' instance matrices in one go
        this.updateAllInstances(true);

        if (this.trails.length > 0 && this.app.animationController) {
            this.updateTrails(this.app.animationController.currentStateIndex);
        }
    }

    #applyTransform(t, i) {
        if (t.length < 7) return;
        this.positions[i].set(t[0], t[1], t[2]);
        // Three.js set() takes (x, y, z, w)
        this.quaternions[i].set(t[4], t[5], t[6], t[3]);
        this.rotations[i].setFromQuaternion(this.quaternions[i]);
    }

    initializeBodyVectors(batchGroup, vectorConfigs, batchIndex) {
        if (!this.bodyVectors[batchIndex]) {
            this.bodyVectors[batchIndex] = new Map();
        }
        for (const attr of this.availableAttributes) {
            if (attr !== "contacts" && vectorConfigs[attr]) {
                const config = vectorConfigs[attr];
                const vector = createArrow(
                    new THREE.Vector3(),
                    new THREE.Vector3(0, 1, 0),
                    config
                );
                vector.visible = this.app.uiState.attributeVisible[attr] || false;
                batchGroup.add(vector);
                this.bodyVectors[batchIndex].set(attr, vector);
            }
        }
    }

    updateBodyVector(type, vector, batchIndex) {
        const arrow = this.bodyVectors[batchIndex]?.get(type);
        if (!arrow) return;
        const length = vector.length();
        // Written as !(>=) so a NaN vector is treated like a zero one instead
        // of feeding NaN into setDirection/setLength.
        if (!(length >= 1e-6)) {
            arrow.setLength(0);
            return;
        }
        this._normalizedVec.copy(vector).normalize();
        arrow.setDirection(this._normalizedVec);
        const headLength = Math.min(length * 0.2, 0.5);
        const headWidth = Math.min(length * 0.1, 0.25);
        arrow.setLength(length, headLength, headWidth);
    }

    // Lights this batch's contact markers. Runs every frame, so it touches
    // (and re-uploads) only the markers that changed since the last call.
    updateContactPointsVisibility(contactIndices, batchIndex) {
        const sizes = this.contactPointSizes[batchIndex];
        if (!this.contactPoints[batchIndex] || !sizes) return;
        const next = Array.isArray(contactIndices) ? contactIndices : [];
        const prev = this._litContacts[batchIndex];
        if (sameIndices(prev, next)) return;

        let lo = Infinity;
        let hi = -Infinity;
        const set = (index, size) => {
            if (!(index >= 0 && index < sizes.length)) return;
            sizes[index] = size;
            lo = Math.min(lo, index);
            hi = Math.max(hi, index);
        };
        for (const index of prev) set(index, 0);
        for (const index of next) set(index, BODY_CONFIG.contactPoints.size);
        this._litContacts[batchIndex] = next.slice();
        if (hi < lo) return;
        const sizeAttribute = this.contactPoints[batchIndex].geometry.getAttribute("size");
        sizeAttribute.addUpdateRange(lo, hi - lo + 1);
        sizeAttribute.needsUpdate = true;
    }

    updateVisualizationMode(mode) {
        for (const [type, obj] of Object.entries(this.representations)) {
            // A point cloud isn't one of the modes, so nothing the mode
            // switch does -- including "none" -- should touch it.
            if (type === "points" && this.isPointCloud) continue;
            if (obj instanceof THREE.InstancedMesh) {
                obj.visible = type === mode;
            } else if (Array.isArray(obj)) {
                // Per-batch objects sit directly in this.group, so a hidden
                // batch has to be respected here, not by a parent group.
                obj.forEach((o, i) => (o.visible = type === mode && this.#isBatchVisible(i)));
            }
        }
    }

    // Pushes a flat (N*3) RGB array into the points geometry every batch
    // shares (see #ensurePointsForBatch), allocating the "color"
    // BufferAttribute on first use and enabling vertexColors -- mirrors
    // Terrain.js's per-vertex color update pattern, just targeting
    // THREE.Points/PointsMaterial instead of Mesh/MeshPhongMaterial.
    setPointColors(colorsFlat) {
        this.shownPointColors = colorsFlat;
        const points = this.representations.points?.find?.(Boolean);
        if (!points) return;
        let attr = points.geometry.getAttribute("color");
        if (!attr) {
            attr = new THREE.Float32BufferAttribute(new Float32Array(colorsFlat.length), 3);
            points.geometry.setAttribute("color", attr);
        }
        if (!points.material.vertexColors) {
            points.material.vertexColors = true;
            points.material.needsUpdate = true;
        }
        attr.array.set(colorsFlat);
        attr.needsUpdate = true;
    }

    // Recolors every point by cosine similarity (in the shipped top-K
    // embedding space) to `queryIndex`'s embedding. O(N*K); for N~15-20k
    // points and K~50 that's ~1M flops, trivial to redo on every click.
    // Cosine [-1,1] -> [0,1] -> colormap, same convention Terrain's "diff"
    // mode already uses for a signed value.
    recolorBySimilarity(queryIndex, cmapName = "coolwarm") {
        if (!this.pointEmbedding || !this.embeddingDim) return;
        const similarities = cosineSimilarityToQuery(
            this.pointEmbedding,
            queryIndex,
            this.embeddingDim,
            this.pointCount
        );

        // A lookup table, not a colormap call per point (which allocates a
        // THREE.Color each: ~60% of the recolor time at 200k points).
        const lut = colormapLUT(getCallableFromColorMapName(cmapName));
        const last = lut.length / 3 - 1;
        const colors = new Float32Array(this.pointCount * 3);
        for (let i = 0; i < this.pointCount; i++) {
            const sim = similarities[i];
            if (Number.isFinite(sim)) {
                const k = Math.round((0.5 + 0.5 * Math.max(-1, Math.min(1, sim))) * last) * 3;
                colors[i * 3] = lut[k];
                colors[i * 3 + 1] = lut[k + 1];
                colors[i * 3 + 2] = lut[k + 2];
            } else {
                colors[i * 3] = NO_DATA_COLOR.r;
                colors[i * 3 + 1] = NO_DATA_COLOR.g;
                colors[i * 3 + 2] = NO_DATA_COLOR.b;
            }
        }
        this.setPointColors(colors);
        this.selectedPointIndex = queryIndex;

        // Sync the lil-gui "pointColorMode" dropdown so the mode is visible
        // (as Terrain.setFeatureQueryAt does); guarded so repeated clicks
        // don't re-trigger onChange.
        const controller = this.app.uiControls?.findController?.("pointColorMode");
        if (controller && controller.getValue() !== "similarity") {
            controller.setValue("similarity");
        }
        if (this.app.legend) this.app.legend.update();
    }

    // Shows the named per-point color layer (shape.colorLayers), or the
    // static coloring if this body ships no layer of that name.
    showColorLayer(name) {
        const rgb = this.pointColorLayers.get(name);
        if (!rgb) return this.resetPointColors();
        this.setPointColors(rgb);
        this.selectedPointIndex = null;
        if (this.app.legend) this.app.legend.update();
    }

    // Restores the static PCA-RGB coloring (or clears to no color data if
    // this body never had any), undoing recolorBySimilarity.
    resetPointColors() {
        if (this.pointColors) {
            this.setPointColors(this.pointColors);
        } else {
            // Back to uncolored points. The color attribute stays for the
            // next recolor: deleting it would orphan its GPU buffer.
            this.shownPointColors = null;
            const points = this.representations.points?.find?.(Boolean);
            if (points?.material.vertexColors) {
                points.material.vertexColors = false;
                points.material.needsUpdate = true;
            }
        }
        this.selectedPointIndex = null;
        if (this.app.legend) this.app.legend.update();
    }

    toggleContactPoints(visible) {
        this.contactPoints.forEach(
            (cp, i) => cp && (cp.visible = visible && this.#isBatchVisible(i))
        );
    }

    toggleAxes(visible) {
        this.batchGroups.forEach((group) => {
            const axes = group.children.find(
                (child) => child instanceof THREE.AxesHelper
            );
            if (axes) axes.visible = visible;
        });
    }

    toggleBodyVector(type, visible) {
        if (!this.availableAttributes.has(type)) return;
        this.bodyVectors.forEach((map) => {
            const vector = map.get(type);
            if (vector) vector.visible = visible;
        });
    }

    getObject3D() {
        return this.group;
    }

    // Which of the mesh/wireframe/points representations this body actually has,
    // so the UI can only offer visualization modes that will show something.
    // A point-cloud body reports none: its cloud is the object itself, not a
    // way of drawing it, and it has its own toggle (see #pointsVisible). That
    // keeps "points" out of the dropdown unless some body really does carry
    // body-points, which is what made selecting it blank out every mesh body.
    getAvailableVisualizationModes() {
        if (this.isPointCloud) return [];
        const modes = [];
        for (const type of ["mesh", "wireframe", "points"]) {
            const rep = this.representations[type];
            if (
                rep instanceof THREE.InstancedMesh ||
                (Array.isArray(rep) && rep.length > 0)
            ) {
                modes.push(type);
            }
        }
        return modes;
    }

    dispose() {
        if (this.group && this.group.parent) {
            this.group.parent.remove(this.group);
            // Mesh/wireframe share one geometry, and every batch's points one
            // geometry and material, so dedupe before disposing.
            const geometries = new Set();
            const materials = new Set();
            this.group.traverse((child) => {
                if (child.isInstancedMesh) child.dispose(); // frees its instanceMatrix buffer
                if (child.geometry) geometries.add(child.geometry);
                if (child.material) {
                    (Array.isArray(child.material) ? child.material : [child.material]).forEach(
                        (m) => materials.add(m)
                    );
                }
            });
            geometries.forEach((g) => g.dispose());
            materials.forEach(disposeMaterial);
        }
        this.group = null;
        this.batchGroups = [];
        this.bodyVectors = [];
        this.contactPoints = [];
        this.contactPointSizes = [];
        this.trails = [];
    }
}
