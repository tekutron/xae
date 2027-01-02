import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { readdirSync, readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { executeJs } from "./jsrun.ts";
import { compileMachine, showFloat } from "./hw/machine.ts";
import { runtimeAsm } from "./hw/runtime.ts";
import { FALSE_REF, TRUE_REF } from "./hw/data.ts";

const runtimeDir = mkdtempSync(join(tmpdir(), "xae-diff-rt-"));
const runtimes = {
  x64: join(runtimeDir, "x64.s"),
  arm64: join(runtimeDir, "arm.s"),
  riscv: join(runtimeDir, "rv.s"),
};
writeFileSync(runtimes.x64, runtimeAsm());
writeFileSync(runtimes.arm64, runtimeAsm("arm64"));
writeFileSync(runtimes.riscv, runtimeAsm("riscv64-linux"));

function linesOf(text: string): string[] {
  if (!text) return [];
  const lines = text.split("\n");
  if (lines[lines.length - 1] === "") lines.pop();
  return lines;
}

function bodyOf(file: string): string {
  return readFileSync(file, "utf8")
    .split("\n")
    .filter((line) => !line.startsWith("#"))
    .join("\n");
}

function corpus(): { name: string; source: string }[] {
  const out: { name: string; source: string }[] = [];
  for (const dir of ["examples/hw", "examples/lang", "examples/errors"]) {
    for (const name of readdirSync(dir).filter((file) => file.endsWith(".xae")).sort()) {
      out.push({ name: `${dir}/${name}`, source: bodyOf(join(dir, name)) });
    }
  }
  out.push({ name: "list-return", source: "id(xs) {\n  return xs\n}\nys = id([1, 2, 3])\nsay ys[0]\nsay len(ys)\n" });
  out.push({ name: "guard-zero", source: "go() {\n  guard 0\n  return 7\n}\nsay go()\n" });
  out.push({ name: "truth", source: "say 1 == 2\nsay false\nsay true\nsay not 0\nif 0 { say 1 } else { say 2 }\n" });
  out.push({ name: "two-lets", source: "s = 0\ni = 1\nsay s\nsay i\n" });
  out.push({ name: "nested-list", source: "xs = [[1, 2], [3]]\nsay xs[0][1]\nsay xs\n" });
  out.push({ name: "float-div0", source: "say 1.0 / 0.0\n" });
  out.push({ name: "float-nan", source: "say sqrt(0.0 - 1.0)\n" });
  out.push({ name: "float-neg0", source: "say 0.0 * (0.0 - 1.0)\n" });
  out.push({ name: "shield-trap", source: "say 9007199254740991 + 1\n" });
  out.push({ name: "empty-list", source: "xs = []\nsay len(xs)\n" });
  out.push({ name: "closure-int", source: "inc(n) { return n + 1 }\nf = fn(x) { return inc(x) }\nsay f(41)\n" });
  out.push({ name: "index-concat", source: "xs = [\"a\", \"b\"]\nsay xs[0] + xs[1]\nr = seal { s: \"hi\" }\nsay r.s + r.s\n" });
  out.push({ name: "flist-eq", source: "say [1.0] == [1.0]\nsay [1] == [1.0]\nsay [1.0]\n" });
  out.push({ name: "mixed-ops", source: "say \"ab\" < \"ac\"\nsay 2.0 + \"ab\"\nsay 1 + true\nsay true < false\nsay 2.0 == \"ab\"\nxs = [3]\nsay xs[0] - 1\n" });
  out.push({ name: "float-div", source: "say 20 / 3\nsay (0 - 7) / 2\nsay div(0 - 7, 2)\nsay 4 / 2\n" });
  return out;
}

function runNative(asm: string, target: "x64" | "arm64" | "riscv64-linux"): { status: number | null; stdout: string; stderr: string } {
  const dir = mkdtempSync(join(tmpdir(), "xae-diff-"));
  writeFileSync(join(dir, "prog.s"), asm);
  const bin = join(dir, "prog");
  const rt = target === "arm64" ? runtimes.arm64 : target === "riscv64-linux" ? runtimes.riscv : runtimes.x64;
  const gcc = target === "arm64" ? "aarch64-linux-gnu-gcc" : target === "riscv64-linux" ? "riscv64-linux-gnu-gcc" : "gcc";
  const args = target === "x64" ? ["-o", bin, join(dir, "prog.s"), rt, "-lm"] : ["-static", "-o", bin, join(dir, "prog.s"), rt, "-lm"];
  execFileSync(gcc, args, { stdio: "pipe" });
  const ran = target === "arm64" ? spawnSync("qemu-aarch64-static", [bin], { encoding: "utf8" }) : target === "riscv64-linux" ? spawnSync("qemu-riscv64-static", [bin], { encoding: "utf8" }) : spawnSync(bin, { encoding: "utf8" });
  return { status: ran.status, stdout: ran.stdout ?? "", stderr: ran.stderr ?? "" };
}

function floatFromBits(v: bigint): string {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setBigInt64(0, v, true);
  return showFloat(new DataView(buf).getFloat64(0, true));
}

function runWasm(wasm: Uint8Array): { status: number; stdout: string } {
  const lines: string[] = [];
  const say = (v: bigint) => {
    if (v === TRUE_REF) lines.push("true");
    else if (v === FALSE_REF) lines.push("false");
    else lines.push(String(v));
  };
  const inst = new WebAssembly.Instance(new WebAssembly.Module(wasm as BufferSource), {
    xae: {
      say,
      fsay(v: bigint) {
        lines.push(floatFromBits(v));
      },
      sqrt(v: bigint) {
        return floatBits(Math.sqrt(floatNum(v)));
      },
      exp(v: bigint) {
        return floatBits(Math.exp(floatNum(v)));
      },
      log(v: bigint) {
        return floatBits(Math.log(floatNum(v)));
      },
      tanh(v: bigint) {
        return floatBits(Math.tanh(floatNum(v)));
      },
      xload() {
        return 0n;
      },
      xstore() {},
      xloadi() {
        return 0n;
      },
      xrate() {
        return 0n;
      },
    },
  });
  try {
    (inst.exports.main as () => void)();
    return { status: 0, stdout: lines.join("\n") + (lines.length ? "\n" : "") };
  } catch {
    return { status: 1, stdout: lines.join("\n") };
  }
}

function floatNum(v: bigint): number {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setBigInt64(0, v, true);
  return new DataView(buf).getFloat64(0, true);
}

function floatBits(n: number): bigint {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, n, true);
  return new DataView(buf).getBigInt64(0, true);
}

function same(fullTrap: boolean, fullLines: string[], trap: boolean, nativeLines: string[]): boolean {
  if (trap !== fullTrap) return false;
  if (trap) return true;
  return nativeLines.join("\n") === fullLines.join("\n");
}

describe("native and full-language differential", () => {
  it("matches outputs and traps across runnable targets", { timeout: 180_000 }, () => {
    const mismatches: string[] = [];
    for (const item of corpus()) {
      const full = executeJs(item.source, []);
      const fullTrap = !full.ok;
      const fullLines = full.lines ?? [];
      for (const target of ["x64", "arm64", "riscv64-linux", "wasm32"] as const) {
        const compiled = compileMachine(item.source, { box: false, target: target === "x64" ? undefined : target });
        if (!compiled.ok) continue;
        if (target === "wasm32") {
          if (!compiled.wasm) {
            mismatches.push(`${item.name} wasm32 missing module`);
            continue;
          }
          let ran: { status: number; stdout: string };
          try {
            ran = runWasm(compiled.wasm);
          } catch (err) {
            mismatches.push(`${item.name} wasm32 ${err instanceof Error ? err.message : "wasm failed"}`);
            continue;
          }
          const trap = ran.status !== 0;
          if (!same(fullTrap, fullLines, trap, linesOf(ran.stdout))) {
            mismatches.push(`${item.name} wasm32 full=${fullTrap ? "trap" : fullLines.join("|")} native=${trap ? "trap" : linesOf(ran.stdout).join("|")}`);
          }
          continue;
        }
        let ran: { status: number | null; stdout: string; stderr: string };
        try {
          ran = runNative(compiled.asm, target);
        } catch (err) {
          mismatches.push(`${item.name} ${target} assemble ${err instanceof Error ? err.message : "failed"}`);
          continue;
        }
        const trap = ran.status !== 0;
        if (!same(fullTrap, fullLines, trap, linesOf(ran.stdout))) {
          mismatches.push(`${item.name} ${target} full=${fullTrap ? "trap" : fullLines.join("|")} native=${trap ? "trap" : linesOf(ran.stdout).join("|")}`);
        }
      }
    }
    assert.deepEqual(mismatches, []);
  });
});
