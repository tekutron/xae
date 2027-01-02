import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { compileMachine } from "./hw/machine.ts";
import { runtimeAsm } from "./hw/runtime.ts";
import { emitNativeSeed } from "./nemit.ts";

const here = dirname(fileURLToPath(import.meta.url));
export const COMPILER_SOURCE_PATH = join(here, "selfhost.xae");
export const PRELUDE_PATH = join(here, "selfhost-prelude.txt");

export function compilerSource(): string {
  return readFileSync(COMPILER_SOURCE_PATH, "utf8");
}

let lastError = "";

export function selfhostError(): string {
  return lastError;
}

function stage1(): string | null {
  const dir = join(tmpdir(), "xae-selfhost-asm");
  const bin = join(dir, "cc");
  if (existsSync(bin)) return bin;
  const compiled = compileMachine(compilerSource(), { box: false });
  if (!compiled.ok) {
    lastError = compiled.reason;
    return null;
  }
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, "cc.s"), compiled.asm);
  writeFileSync(join(dir, "rt.s"), runtimeAsm());
  try {
    execFileSync("gcc", ["-o", bin, join(dir, "cc.s"), join(dir, "rt.s"), "-lm"], { stdio: "pipe" });
  } catch (err) {
    lastError = err instanceof Error ? err.message : "bootstrap assemble failed";
    return null;
  }
  return bin;
}

export function emitSelf(source: string): string | null {
  const bin = stage1();
  if (!bin) return null;
  const dir = mkdtempSync(join(tmpdir(), "xae-cc-"));
  writeFileSync(join(dir, "input.xae"), source.endsWith("\n") ? source : source + "\n");
  const ran = spawnSync(bin, [], { encoding: "utf8", cwd: dir });
  if (ran.status !== 0) {
    lastError = (ran.stderr ?? "").trim() || "the self-hosted compiler rejected the program";
    return null;
  }
  try {
    return readFileSync(join(dir, "out.s"), "utf8");
  } catch (err) {
    lastError = err instanceof Error ? err.message : "the self-hosted compiler wrote no assembly";
    return null;
  }
}

export function emitNative(source: string): string | null {
  return emitNativeSeed(source);
}

export { emitNativeSeed };
