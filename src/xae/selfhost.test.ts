import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { compilerSource, emitSelf, selfhostError } from "./selfhost.ts";
import { compileMachine } from "./hw/machine.ts";
import { runtimeAsm } from "./hw/runtime.ts";

describe("self-hosted compiler", () => {
  it("bootstraps from assembly and emits assembly with no C in the path", { timeout: 120_000 }, () => {
    const boot = compileMachine(compilerSource(), { box: false });
    assert.equal(boot.ok, true, boot.ok ? "" : boot.reason);
    if (boot.ok) {
      assert.equal(boot.asm.includes(".c"), false);
      assert.match(boot.asm, /\.globl main/);
    }
    const asm = emitSelf("say 1 + 1\n");
    assert.ok(asm, selfhostError());
    assert.match(asm ?? "", /addq/);
    assert.equal((asm ?? "").includes("#include"), false);
    const dir = mkdtempSync(join(tmpdir(), "xae-self-asm-"));
    writeFileSync(join(dir, "prog.s"), asm ?? "");
    execFileSync("gcc", ["-o", join(dir, "prog"), join(dir, "prog.s")], { stdio: "pipe" });
    const ran = spawnSync(join(dir, "prog"), { encoding: "utf8" });
    assert.equal(ran.status, 0, ran.stderr);
    assert.equal(ran.stdout, "2\n");
    const again = emitSelf("n = 20\nsay n + 22\n");
    assert.ok(again, selfhostError());
    writeFileSync(join(dir, "add.s"), again ?? "");
    execFileSync("gcc", ["-o", join(dir, "add"), join(dir, "add.s")], { stdio: "pipe" });
    const added = spawnSync(join(dir, "add"), { encoding: "utf8" });
    assert.equal(added.status, 0, added.stderr);
    assert.equal(added.stdout, "42\n");
    const branch = emitSelf("if 1 < 2 { say 1 } else { say 0 }\n");
    assert.ok(branch, selfhostError());
    writeFileSync(join(dir, "if.s"), branch ?? "");
    execFileSync("gcc", ["-o", join(dir, "if"), join(dir, "if.s")], { stdio: "pipe" });
    assert.equal(spawnSync(join(dir, "if"), { encoding: "utf8" }).stdout, "1\n");
    const summed = emitSelf("sum(n) {\n  s = 0\n  i = 0\n  while i < n {\n    s = s + i\n    i = i + 1\n  }\n  s\n}\nsay sum(10)\n");
    assert.ok(summed, selfhostError());
    writeFileSync(join(dir, "sum.s"), summed ?? "");
    execFileSync("gcc", ["-o", join(dir, "sum"), join(dir, "sum.s")], { stdio: "pipe" });
    assert.equal(spawnSync(join(dir, "sum"), { encoding: "utf8" }).stdout, "45\n");
    assert.equal(emitSelf("say 1.5\n"), null);
    assert.equal(runtimeAsm().includes("#include"), false);
    assert.equal(readFileSync("src/xae/selfhost.xae", "utf8").includes("realpath"), false);
  });
});
