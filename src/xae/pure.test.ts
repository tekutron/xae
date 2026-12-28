import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { executeJs } from "./jsrun.ts";
import { compileMachine } from "./hw/machine.ts";
import { runtimeAsm } from "./hw/runtime.ts";

const load = readFileSync(join(process.cwd(), "src/xae/hw/load.xae"), "utf8");
const kernels = readFileSync(join(process.cwd(), "src/xae/hw/kernels.xae"), "utf8");
const GiB = 1024 * 1024 * 1024;
const params = (24 * GiB) / 2;

describe("pure Xae layer modules", () => {
  it("chooses a load on x86-64 and AArch64", () => {
    const cases: [number, number, number][] = [
      [8, 3, 2],
      [16, 3, 1],
      [24, 3, 1],
      [32, 2, 1],
      [64, 1, 1],
      [128, 1, 1],
    ];
    const runtime = runtimeAsm();
    const runtimeArm = runtimeAsm("arm64");
    for (const [gb, kind, strategy] of cases) {
      const source = `${load}\nsay choose_kind(${gb * GiB}, ${params})\nsay choose_strategy(${gb * GiB}, ${params})\n`;
      for (const target of [undefined, "arm64"] as const) {
        const compiled = compileMachine(source, { box: false, target });
        assert.equal(compiled.ok, true, compiled.ok ? "" : compiled.reason);
        if (!compiled.ok) continue;
        const dir = mkdtempSync(join(tmpdir(), "xae-load-"));
        writeFileSync(join(dir, "prog.s"), compiled.asm);
        writeFileSync(join(dir, "rt.s"), target === "arm64" ? runtimeArm : runtime);
        const bin = join(dir, "prog");
        if (target === "arm64") {
          execFileSync("aarch64-linux-gnu-gcc", ["-static", "-o", bin, join(dir, "prog.s"), join(dir, "rt.s")], { stdio: "pipe" });
          const ran = spawnSync("qemu-aarch64-static", [bin], { encoding: "utf8" });
          assert.equal(ran.status, 0, ran.stderr);
          assert.deepEqual((ran.stdout ?? "").trim().split("\n"), [String(kind), String(strategy)]);
        } else {
          execFileSync("gcc", ["-o", bin, join(dir, "prog.s"), join(dir, "rt.s")], { stdio: "pipe" });
          const ran = spawnSync(bin, { encoding: "utf8" });
          assert.equal(ran.status, 0, ran.stderr);
          assert.deepEqual((ran.stdout ?? "").trim().split("\n"), [String(kind), String(strategy)]);
        }
      }
    }
  });

  it("runs the CPU kernels and the backend pick", () => {
    const gemm = executeJs(`${kernels}\nsay gemm([1, 2, 3, 4], [5, 6, 7, 8], 2, 2, 2)\n`, []);
    assert.equal(gemm.ok, true, String(gemm.error));
    assert.deepEqual(gemm.lines, ["[19, 22, 43, 50]"]);
    const pick = executeJs(`${kernels}\nsay backend(true)\nsay backend(false)\n`, []);
    assert.equal(pick.ok, true, String(pick.error));
    assert.deepEqual(pick.lines, ["1", "0"]);
    const rms = executeJs(`${kernels}\nsay rmsnorm([3, 4], [1, 1], 0.00001)\n`, []);
    assert.equal(rms.ok, true, String(rms.error));
  });
});
