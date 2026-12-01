// Structural regression checks; these do not replace browser layout testing.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import path from "node:path";
import vm from "node:vm";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const read = name => readFileSync(path.join(root, name), "utf8");
const css = read("preview.css");

test("US unmasked panel is opt-in and toggles without fetching or inference", () => {
  const html = read("index.html");
  const input = html.match(/<input id="show-unmasked"[^>]*>/)?.[0];
  assert.ok(input);
  assert.match(input, /type="checkbox"/);
  assert.doesNotMatch(input, /\bchecked\b/);
  assert.match(html, /<figure id="current-unmasked-panel" hidden>/);
  const source = read("app.js");
  const definition = source.match(/function renderUnmaskedPreview\(\) \{[\s\S]*?\n\}/)?.[0];
  assert.ok(definition);
  const elements = { showUnmasked: { checked: false }, currentUnmaskedPanel: {}, currentUnmaskedCanvas: {} };
  const state = { current: {} };
  let draws = 0;
  const render = vm.runInNewContext(`(${definition})`, {
    elements, state, renderToCanvas: () => { draws += 1; },
  });
  render();
  assert.equal(elements.currentUnmaskedPanel.hidden, true);
  assert.equal(draws, 0);
  elements.showUnmasked.checked = true;
  render();
  assert.equal(elements.currentUnmaskedPanel.hidden, false);
  assert.equal(draws, 1);
  elements.showUnmasked.checked = false;
  render();
  assert.equal(elements.currentUnmaskedPanel.hidden, true);
  assert.equal(draws, 1);
  state.current = null;
  elements.showUnmasked.checked = true;
  render();
  assert.equal(draws, 1);
  assert.match(source, /elements.showUnmasked.addEventListener\("change", renderUnmaskedPreview\)/);
});

test("US unmasked preview preserves cloudy reflectance without changing masked views or data", () => {
  const source = read("app.js");
  const definition = source.match(/function falseColor\(raster, index, maskUnclear = true\) \{[\s\S]*?\n\}/)?.[0];
  assert.ok(definition);
  const color = vm.runInNewContext(`(${definition})`, { REFLECTANCE_SCALE: 5000 });
  const raster = { clear: [0, 1, 0], bands: [[5000, 5000, 0], [2500, 2500, 0], [0, 0, 0]] };
  const before = JSON.stringify(raster);
  assert.deepEqual(Array.from(color(raster, 0)), [104, 110, 108, 255]);
  const raw = Array.from(color(raster, 0, false));
  assert.equal(raw[0], 255);
  assert.ok(raw[1] > 0 && raw[1] < 255);
  assert.equal(raw[2], 0);
  assert.deepEqual(raw, Array.from(color(raster, 1)));
  assert.deepEqual(Array.from(color(raster, 2, false)), [0, 0, 0]);
  assert.equal(JSON.stringify(raster), before);
  assert.match(read("index.html"), /<canvas id="current-unmasked-canvas"><\/canvas>/);
  assert.match(source, /currentUnmaskedCanvas: document.querySelector\("#current-unmasked-canvas"\)/);
  assert.match(source, /renderToCanvas\(elements.currentUnmaskedCanvas, index => falseColor\(state.current, index, false\)\)/);
  assert.match(source, /if \(!state.current.clear\[index\]\) return \[155, 155, 155, 255\]/);
});

test("shared preview styles fill panels without changing the raster", () => {
  const shell = css.match(/\.results \.canvas-shell\s*\{([^}]+)\}/)?.[1];
  const canvas = css.match(/\.results \.canvas-shell canvas\s*\{([^}]+)\}/)?.[1];
  assert.match(shell, /position:\s*relative/);
  assert.match(shell, /aspect-ratio:\s*1\s*;/);
  assert.match(canvas, /position:\s*absolute/);
  assert.match(canvas, /width:\s*100%/);
  assert.match(canvas, /height:\s*100%/);
  assert.match(canvas, /object-fit:\s*contain/);
});

for (const prefix of ["", "ca/"]) {
  test(`${prefix || "US/"} uses the shared preview styles with fresh cache keys`, () => {
    const relative = prefix ? "../" : "./";
    assert.ok(read(`${prefix}style.css`).includes(`@import url("${relative}preview.css?v=20261126-1");`));
    assert.ok(read(`${prefix}index.html`).includes(`./style.css?v=${prefix ? "8" : "20261126-1"}`));
  });

  test(`${prefix || "US/"} keeps native small-ROI preview pixels unchanged`, () => {
    const source = read(`${prefix}app.js`);
    const definition = source.match(/function previewGeometry\(width, height\) \{[\s\S]*?\n\}/)?.[0];
    assert.ok(definition);
    const preview = vm.runInNewContext(`(${definition})`);
    for (const width of [1, 50, 100, 250, 500, 900, 2500]) {
      const result = preview(width, width);
      assert.equal(result.width, Math.min(width, 900));
      assert.equal(result.height, result.width);
    }
    const rectangle = preview(200, 100);
    assert.equal(rectangle.width / rectangle.height, 2);
  });
}
