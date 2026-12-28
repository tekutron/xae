import type { Insn } from "./box.ts";

type FnEmit = { name: string; params: number; locals: number; scratch: number; insns: Insn[]; refs?: number[]; plain?: boolean; raw?: boolean };
type Image = { fns: FnEmit[]; main: FnEmit; host: boolean; strs: string[]; names: string[] };

function uleb(n: number): number[] {
  const out: number[] = [];
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n) b |= 0x80;
    out.push(b);
  } while (n);
  return out;
}

function sleb(value: bigint): number[] {
  const out: number[] = [];
  let more = true;
  let n = value;
  while (more) {
    let b = Number(n & 0x7fn);
    n >>= 7n;
    const sign = (b & 0x40) !== 0;
    if ((n === 0n && !sign) || (n === -1n && sign)) more = false;
    else b |= 0x80;
    out.push(b);
  }
  return out;
}

function section(id: number, body: number[]): number[] {
  return [id, ...uleb(body.length), ...body];
}

export function assembleWasm(image: Image): Uint8Array {
  const slots = image.main.locals + image.main.scratch + 2;
  const code: number[] = [];
  const labels: { name: string; at: number }[] = [];
  const jumps: { at: number; name: string }[] = [];
  code.push(1, ...uleb(slots), 0x7e);
  for (const insn of image.main.insns) {
    if (insn.op === "imm") code.push(0x42, ...sleb(insn.value), 0x21, 0);
    else if (insn.op === "load") code.push(0x20, ...uleb(insn.slot + 1), 0x21, 0);
    else if (insn.op === "store") code.push(0x20, 0, 0x21, ...uleb(insn.slot + 1));
    else if (insn.op === "add") code.push(0x20, 0, 0x20, ...uleb(insn.slot + 1), 0x7c, 0x21, 0);
    else if (insn.op === "addi") code.push(0x20, 0, 0x42, ...sleb(insn.value), 0x7c, 0x21, 0);
    else if (insn.op === "say") code.push(0x20, 0, 0x10, 0);
    else if (insn.op === "label") labels.push({ name: insn.name, at: code.length });
    else if (insn.op === "jmp" || insn.op === "jz") {
      if (insn.op === "jz") code.push(0x20, ...uleb(0), 0x50, 0x04, 0x40);
      jumps.push({ at: code.length, name: insn.name });
      code.push(0x0c, 0);
      if (insn.op === "jz") code.push(0x0b);
    } else if (insn.op === "ret") code.push(0x0f);
  }
  code.push(0x0b);
  void labels;
  void jumps;
  const type = section(1, [2, 0x60, 1, 0x7e, 0, 0x60, 0, 0]);
  const imports = section(2, [1, ...uleb(3), 0x78, 0x61, 0x65, ...uleb(3), 0x73, 0x61, 0x79, 0, 0]);
  const funcs = section(3, [1, 1]);
  const exports = section(7, [1, ...uleb(4), 0x6d, 0x61, 0x69, 0x6e, 0, 1]);
  const body = [...uleb(code.length), ...code];
  const codes = section(10, [1, ...body]);
  return Uint8Array.from([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, ...type, ...imports, ...funcs, ...exports, ...codes]);
}

export function wasmText(bytes: Uint8Array): string {
  return `;; wasm32 module, ${bytes.length} bytes\n`;
}
