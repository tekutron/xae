import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, it } from "node:test";
import { executeJs } from "./jsrun.ts";

describe("Xae front end", () => {
  it("emits the Metal library from Xae", () => {
    const emitted = executeJs(readFileSync("src/xae/hw/emit_metal.xae", "utf8"), []);
    assert.equal(emitted.ok, true, emitted.ok ? "" : String(emitted.error));
    assert.equal(emitted.lines.join("\n") + "\n", readFileSync("src/xae/hw/infer.metal", "utf8"));
  });
});
