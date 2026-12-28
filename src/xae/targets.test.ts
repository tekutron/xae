import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { compileMachine, reference } from "./hw/machine.ts";
import { runtimeAsm } from "./hw/runtime.ts";

describe("target matrix", () => {
  it("runs RISC-V and wasm32, and assembles Windows, macOS Intel, and SPIR-V", () => {
    const dir = mkdtempSync(join(tmpdir(), "xae-targets-"));
    const rv = compileMachine("say 1 + 1\nsay 1.5 + 2.25\n", { box: false, target: "riscv64-linux" });
    assert.equal(rv.ok, true);
    if (!rv.ok) return;
    writeFileSync(join(dir, "rv.s"), rv.asm);
    execFileSync("riscv64-linux-gnu-gcc", ["-static", "-o", join(dir, "rv"), join(dir, "rv.s"), "-lm"]);
    assert.equal(execFileSync("qemu-riscv64-static", [join(dir, "rv")], { encoding: "utf8" }), "2\n3.75\n");

    const infer = readFileSync("src/xae/hw/infer.xae", "utf8");
    const want = reference(infer);
    assert.ok("lines" in want);
    const compiled = compileMachine(infer, { box: false, target: "riscv64-linux" });
    assert.equal(compiled.ok, true);
    if (!compiled.ok || !("lines" in want)) return;
    writeFileSync(join(dir, "infer.s"), compiled.asm);
    writeFileSync(join(dir, "rt.s"), runtimeAsm("riscv64-linux"));
    execFileSync("riscv64-linux-gnu-gcc", ["-static", "-o", join(dir, "infer"), join(dir, "infer.s"), join(dir, "rt.s"), "-lm"]);
    assert.deepEqual(execFileSync("qemu-riscv64-static", [join(dir, "infer")], { encoding: "utf8" }).trim().split("\n"), want.lines);

    const win = compileMachine("say 1 + 1\n", { box: false, target: "x86_64-windows" });
    assert.equal(win.ok, true);
    if (!win.ok) return;
    writeFileSync(join(dir, "win.s"), win.asm);
    execFileSync("x86_64-w64-mingw32-gcc", ["-o", join(dir, "win.exe"), join(dir, "win.s")]);

    const mac = compileMachine("say 1 + 1\n", { box: false, target: "x86_64-macos" });
    assert.equal(mac.ok, true);
    if (!mac.ok) return;
    writeFileSync(join(dir, "mac.s"), mac.asm);
    execFileSync("clang", ["--target=x86_64-apple-macos12", "-c", join(dir, "mac.s"), "-o", join(dir, "mac.o")]);
    assert.match(execFileSync("file", [join(dir, "mac.o")], { encoding: "utf8" }), /Mach-O 64-bit x86_64/);

    const wasm = compileMachine("say 1 + 1\n", { box: false, target: "wasm32" });
    assert.equal(wasm.ok, true);
    if (!wasm.ok || !wasm.wasm) return;
    const lines: string[] = [];
    const inst = new WebAssembly.Instance(new WebAssembly.Module(wasm.wasm as BufferSource), { xae: { say(v: bigint) { lines.push(String(v)); }, fsay() {}, sqrt(v: bigint) { return v; }, exp(v: bigint) { return v; }, log(v: bigint) { return v; }, tanh(v: bigint) { return v; }, xload() { return 0n; }, xstore() {}, xloadi() { return 0n; }, xrate() { return 0n; } } });
    (inst.exports.main as () => void)();
    assert.deepEqual(lines, ["2"]);

    const spirv = compileMachine("add(a, b) {\n  return a + b\n}\n", { box: false, target: "spirv" });
    assert.equal(spirv.ok, true);
    if (!spirv.ok) return;
    assert.match(spirv.asm, /OpEntryPoint GLCompute/);
    assert.match(spirv.asm, /GlobalInvocationId/);
    assert.match(spirv.asm, /OpLoopMerge/);
    assert.match(spirv.asm, /OpFMul/);
    writeFileSync(join(dir, "k.spv.txt"), spirv.asm);
    execFileSync("spirv-as", [join(dir, "k.spv.txt"), "-o", join(dir, "k.spv")]);
    execFileSync("spirv-val", [join(dir, "k.spv")]);

    const winLayer = compileMachine(readFileSync("src/xae/hw/kernels.xae", "utf8") + "\ng = gemm([1.0, 2.0], [3.0, 4.0], 1, 2, 1)\nsay g[0]\n", { box: false, target: "x86_64-windows" });
    assert.equal(winLayer.ok, true);
    if (!winLayer.ok) return;
    writeFileSync(join(dir, "winlayer.s"), winLayer.asm);
    writeFileSync(join(dir, "winrt.s"), runtimeAsm("x86_64-windows"));
    execFileSync("x86_64-w64-mingw32-gcc", ["-o", join(dir, "winlayer.exe"), join(dir, "winlayer.s"), join(dir, "winrt.s"), "-lm"]);
    assert.match(execFileSync("file", [join(dir, "winlayer.exe")], { encoding: "utf8" }), /PE32\+/);
  });
});
