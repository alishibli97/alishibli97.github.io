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
