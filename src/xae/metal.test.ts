import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { compileMachine, runKernel } from "./hw/machine.ts";
import { runtimeAsm } from "./hw/runtime.ts";
import { checkMsl, inferenceLibrary } from "./hw/metal.ts";
import { jsGemmF32, jsGelu, jsRmsnorm, jsSilu, jsSoftmax } from "./numeric.ts";

function inferBin(): string {
  const dir = mkdtempSync(join(tmpdir(), "xae-metal-"));
  const bin = join(dir, "xae-infer");
  const source = readFileSync(join(process.cwd(), "src/xae/hw/infer.xae"), "utf8");
  const compiled = compileMachine(source, { box: false });
  if (!compiled.ok) throw new Error(compiled.reason);
  const asm = join(dir, "infer.s");
  const runtime = join(dir, "runtime.s");
  writeFileSync(asm, compiled.asm);
  writeFileSync(runtime, runtimeAsm());
  execFileSync("gcc", ["-O2", "-o", bin, asm, runtime, "-lm"], { stdio: "pipe" });
  return bin;
}

describe("metal kernels", () => {
  it("matches the numeric reference on the CPU and checks the MSL text", () => {
    const bin = inferBin();
    const ran = execFileSync(bin, { encoding: "utf8" }).trim().split("\n").map(Number);
    const want = jsGemmF32(new Float32Array([1, 2, 3, 4]), new Float32Array([5, 6, 7, 8]), 2, 2, 2);
    want.forEach((value, i) => assert.ok(Math.abs(ran[i] - value) < 1e-5));
    assert.equal(ran[4], 10);
    assert.equal(ran[5], 10);
    const rmsWant = jsRmsnorm(new Float64Array([3, 4]), new Float64Array([1, 1]), 1e-5);
    rmsWant.forEach((value, i) => assert.ok(Math.abs(ran[6 + i] - value) < 1e-4));
    const softWant = jsSoftmax(new Float64Array([1, 1]));
    softWant.forEach((value, i) => assert.ok(Math.abs(ran[8 + i] - value) < 1e-5));
    assert.equal(ran[12], jsSilu(new Float64Array([0]))[0]);
    assert.ok(Math.abs(ran[13] - jsGelu(new Float64Array([0]))[0]) < 1e-6);
    assert.deepEqual(ran.slice(14, 18), [3, 4, 3, 4]);
    assert.equal(ran[18], 0);
    const armDir = mkdtempSync(join(tmpdir(), "xae-infer-arm-"));
    const armAsm = join(armDir, "infer.s");
    const armRuntime = join(armDir, "runtime.s");
    const armBin = join(armDir, "infer");
    const armCompiled = compileMachine(readFileSync(join(process.cwd(), "src/xae/hw/infer.xae"), "utf8"), { box: false, target: "arm64" });
    if (!armCompiled.ok) throw new Error(armCompiled.reason);
    writeFileSync(armAsm, armCompiled.asm);
    writeFileSync(armRuntime, runtimeAsm("arm64"));
    execFileSync("aarch64-linux-gnu-gcc", ["-static", "-o", armBin, armAsm, armRuntime, "-lm"], { stdio: "pipe" });
    const armRan = execFileSync("qemu-aarch64-static", [armBin], { encoding: "utf8" }).trim().split("\n").map(Number);
    assert.deepEqual(armRan, ran);
    assert.equal(checkMsl(inferenceLibrary()), null);
  });

  it("lowers an integer kernel to MSL and runs it on the CPU", () => {
    const source = "fn add(a, b) {\n  return a + b\n}\n";
    const compiled = compileMachine(source, { target: "metal", box: false });
    assert.equal(compiled.ok, true);
    if (!compiled.ok) return;
    assert.match(compiled.asm, /kernel void xae_add/);
    assert.match(compiled.asm, /rax = rax \+ slot\[/);
    assert.equal(checkMsl(`${compiled.asm}\n${inferenceLibrary()}`), null);
    const cpu = runKernel(source, "add", [2n, 3n]);
    const metal = runKernel(source, "add", [2n, 3n], { target: "metal" });
    assert.deepEqual(metal, cpu);
    assert.deepEqual(metal, { value: 5n });
    const calling = compileMachine("fn inc(n) {\n  return n + 1\n}\nfn use(n) {\n  return inc(n)\n}\n", { target: "metal", box: false });
    assert.equal(calling.ok, true);
    if (!calling.ok) return;
    assert.match(calling.asm, /CPU/);
  });
});
