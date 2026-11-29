import { expect, test } from "@playwright/test";

// GPU-resource tripwire for a DRIFT-like scene (tests/e2e/make_pointcloud_scene.py):
// 12 batches, 4 point clouds of 20k points with features, a property-layer
// terrain. The sharing and no-reallocation rules are unit-tested
// (tests/js/Body.test.js, Polyline.test.js, Terrain.test.js); what needs a real
// browser is that renderer.info.memory -- what actually got uploaded -- stays
// flat while batches, colormaps and point color modes are switched.

const POINTCLOUD_URL = "http://127.0.0.1:5596/";
const BATCHES = 12;
const CLOUDS = 4;

async function load(page) {
    const errors = [];
    page.on("console", (msg) => {
        if (msg.type() === "error") errors.push(msg.text());
    });
    page.on("pageerror", (err) => errors.push(`pageerror: ${err.message}`));
    await page.goto(POINTCLOUD_URL);
    await page.waitForSelector("#loading-splash", { state: "detached", timeout: 30_000 });
    return errors;
}

// Renders synchronously and reports what the renderer holds.
function renderedMemory(page) {
    return page.evaluate(() => {
        const { scene } = window.simview;
        scene.renderer.render(scene.scene, scene.camera);
        return { ...scene.renderer.info.memory };
    });
}

test("point clouds share one geometry per body across batches", async ({ page }) => {
    const errors = await load(page);
    const counts = await page.evaluate(() => {
        const app = window.simview;
        const geometries = new Set();
        let points = 0;
        app.scene.scene.traverse((o) => {
            if (o.isPoints && o.userData.bodyName) {
                points++;
                geometries.add(o.geometry.uuid);
            }
        });
        return { points, geometries: geometries.size };
    });
    expect(counts.points).toBe(CLOUDS * BATCHES);
    expect(counts.geometries).toBe(CLOUDS);
    expect(errors).toEqual([]);
});

test("cycling the focused batch doesn't keep allocating GPU resources", async ({ page }) => {
    const errors = await load(page);
    await page.evaluate(() => window.simview.batchManager.setRenderMode("focused"));

    const cycle = async () => {
        for (let b = 0; b < BATCHES; b++) {
            await page.evaluate((i) => window.simview.batchManager.setActiveBatch(i), b);
            await renderedMemory(page);
        }
        return renderedMemory(page);
    };
    const first = await cycle();
    await cycle();
    const third = await cycle();
    expect(third.geometries).toBeLessThanOrEqual(first.geometries);
    expect(third.textures).toBeLessThanOrEqual(first.textures);
    expect(errors).toEqual([]);
});

test("switching terrain and point color modes doesn't allocate geometries", async ({ page }) => {
    const errors = await load(page);
    const setValue = (name, value) =>
        page.evaluate(([n, v]) => window.simview.uiControls.findController(n).setValue(v), [name, value]);

    const round = async () => {
        await setValue("colorMode", "friction");
        // The friction layer is fetched on first pick; let it land and recolor.
        await page.evaluate(() => window.simview.terrain.propertyLoadsSettled());
        await setValue("colorMap", "viridis");
        await setValue("colorMode", "height");
        await setValue("colorMap", "magma");
        for (const mode of ["label", "pca", "similarity", "pca"]) await setValue("pointColorMode", mode);
        return renderedMemory(page);
    };
    const first = await round();
    await round();
    const third = await round();
    expect(third.geometries).toBeLessThanOrEqual(first.geometries);
    expect(errors).toEqual([]);
});

test("a click on a point recolors the cloud by similarity", async ({ page }) => {
    const errors = await load(page);
    await page.evaluate(() => {
        const app = window.simview;
        app.batchManager.setRenderMode("focused");
        app.batchManager.setActiveBatch(0);
        app.uiControls.findController("pointColorMode").setValue("similarity");
    });

    // Aim the camera at batch 0's cloud and find a point near the screen center.
    const target = await page.evaluate(() => {
        const app = window.simview;
        const body = app.bodies.get("cloud0");
        const points = body.representations.points[0];
        const { camera, controls } = app.scene;
        points.updateMatrixWorld();
        points.geometry.computeBoundingSphere();
        const center = points.localToWorld(points.geometry.boundingSphere.center.clone());
        camera.position.set(center.x + 2, center.y + 2, center.z + 2);
        controls.target.copy(center);
        controls.update();
        camera.updateMatrixWorld();
        app.scene.renderer.render(app.scene.scene, camera);

        const position = points.geometry.getAttribute("position");
        const v = new center.constructor();
        let best = null;
        for (let i = 0; i < position.count; i += 7) {
            v.fromBufferAttribute(position, i);
            points.localToWorld(v).project(camera);
            const d = v.x * v.x + v.y * v.y;
            if (v.z < 1 && (!best || d < best.d)) best = { d, x: v.x, y: v.y };
        }
        return {
            x: ((best.x + 1) / 2) * window.innerWidth,
            y: ((1 - best.y) / 2) * window.innerHeight,
            colorVersion: points.geometry.getAttribute("color").version,
        };
    });

    await page.mouse.click(target.x, target.y);
    const after = await page.evaluate(() => {
        const body = window.simview.bodies.get("cloud0");
        return {
            selected: body.selectedPointIndex,
            colorVersion: body.representations.points[0].geometry.getAttribute("color").version,
        };
    });
    expect(after.selected).not.toBeNull();
    expect(after.colorVersion).toBeGreaterThan(target.colorVersion);
    expect(errors).toEqual([]);
});
