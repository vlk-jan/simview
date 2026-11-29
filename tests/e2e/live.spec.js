import { expect, test } from "@playwright/test";

// A real LiveViewer (tests/e2e/run_live_scene.py) streaming over a real
// uvicorn WebSocket -- the path the Python suite's TestClient can't exercise
// (uvicorn's WebSocket implementation, backpressure, catch-up on reload).
const LIVE_URL = "http://127.0.0.1:5595/";

async function openLive(page) {
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("console", (msg) => {
        if (msg.type() === "error") errors.push(msg.text());
    });
    await page.goto(LIVE_URL);
    await page.waitForSelector("#loading-splash", { state: "detached", timeout: 20_000 });
    return errors;
}

const frameCount = (page) => page.evaluate(() => window.simview.store.length);

test("live frames stream in and the LIVE badge shows", async ({ page }) => {
    const errors = await openLive(page);
    await expect(page.locator(".sv-live-badge")).toBeVisible();
    const first = await frameCount(page);
    expect(first).toBeGreaterThan(0);
    await expect.poll(() => frameCount(page), { timeout: 5_000 }).toBeGreaterThan(first + 5);
    expect(errors).toEqual([]);
});

test("a reload catches up on the history and keeps streaming", async ({ page }) => {
    await openLive(page);
    await expect.poll(() => frameCount(page)).toBeGreaterThan(10);
    const before = await frameCount(page);

    const errors = await openLive(page); // reload: catch-up replay, then live
    expect(await frameCount(page)).toBeGreaterThanOrEqual(before);
    await expect.poll(() => frameCount(page), { timeout: 5_000 }).toBeGreaterThan(before + 5);
    // Episodes marked before this tab connected still arrive.
    await expect.poll(() => page.evaluate(() => window.simview.episodes.length)).toBeGreaterThan(0);
    expect(errors).toEqual([]);
});
