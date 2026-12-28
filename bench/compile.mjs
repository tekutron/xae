import { readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { compileMachine } from "../src/xae/hw/machine.ts";

const root = dirname(fileURLToPath(import.meta.url));
const out = join(root, "out");
mkdirSync(out, { recursive: true });
for (const name of ["sum", "primes", "fib"]) {
  const source = readFileSync(join(root, `${name}.xae`), "utf8");
  const compiled = compileMachine(source);
  const plain = compileMachine(source, { box: false });
  if (!compiled.ok || !plain.ok) {
    console.error(name, compiled.ok ? plain.reason : compiled.reason);
    process.exit(1);
  }
  writeFileSync(join(out, `${name}.s`), compiled.asm);
  writeFileSync(join(out, `${name}-off.s`), plain.asm);
  const commits = compiled.trace.filter((row) => row.path === "committed").length;
  const rolled = compiled.trace.filter((row) => row.path === "rolled-back").length;
  console.log(`${name}: commits ${commits}, rollbacks ${rolled}`);
}
