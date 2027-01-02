import type { Insn } from "./box.ts";
import { FALSE_REF, NULL_REF, TRUE_REF } from "./data.ts";

type FnEmit = { name: string; params: number; locals: number; scratch: number; insns: Insn[]; refs?: number[]; plain?: boolean; raw?: boolean; legacy?: boolean };
type Image = { fns: FnEmit[]; main: FnEmit; host: boolean; strs: string[]; names: string[] };

const IMPORTS = ["say", "fsay", "sqrt", "exp", "log", "tanh", "xload", "xstore", "xloadi", "xrate"] as const;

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

function nameBytes(name: string): number[] {
  const bytes = [...name].map((ch) => ch.charCodeAt(0));
  return [...uleb(bytes.length), ...bytes];
}

type Locals = { acc: number; pc: number; slot: (n: number) => number; arg: (n: number) => number; s: (n: number) => number; extra: number };

const SAFE = 9007199254740991n;

function localsOf(fn: FnEmit): Locals {
  const base = fn.name === "main" ? 0 : fn.params;
  const acc = base;
  const pc = base + 1;
  const slot0 = base + 2;
  const slots = fn.locals + fn.scratch + 2;
  const arg0 = slot0 + slots;
  const scratch0 = arg0 + 8;
  return { acc, pc, slot: (n) => slot0 + n, arg: (n) => arg0 + n, s: (n) => scratch0 + n, extra: 2 + slots + 8 + 4 };
}

function emitShield(code: number[], loc: Locals) {
  code.push(0x20, ...uleb(loc.acc), 0x42, ...sleb(SAFE), 0x55, 0x04, 0x40, 0x00, 0x0b);
  code.push(0x20, ...uleb(loc.acc), 0x42, ...sleb(-SAFE), 0x53, 0x04, 0x40, 0x00, 0x0b);
}

function emitFn(fn: FnEmit, indexOf: Map<string, number>): number[] {
  const loc = localsOf(fn);
  const labels = new Map<string, number>();
  fn.insns.forEach((insn, i) => {
    if (insn.op === "label") labels.set(insn.name, i);
  });
  const code: number[] = [];
  if (fn.name !== "main") {
    for (let i = 0; i < fn.params; i++) code.push(0x20, ...uleb(i), 0x21, ...uleb(loc.slot(i)));
  }
  code.push(0x42, 0x00, 0x21, ...uleb(loc.pc));
  code.push(0x03, 0x40);
  for (let i = 0; i < fn.insns.length; i++) {
    code.push(0x20, ...uleb(loc.pc), 0x42, ...sleb(BigInt(i)), 0x51, 0x04, 0x40);
    emitInsn(fn.insns[i], i, fn, labels, code, loc, indexOf);
    code.push(0x0b);
  }
  code.push(0x20, ...uleb(loc.pc), 0x42, ...sleb(BigInt(fn.insns.length)), 0x59, 0x04, 0x40);
  if (fn.name === "main") code.push(0x0f);
  else code.push(0x20, ...uleb(loc.acc), 0x0f);
  code.push(0x0b);
  code.push(0x0c, 0x00);
  code.push(0x0b);
  if (fn.name !== "main") code.push(0x20, ...uleb(loc.acc));
  const body = [0x01, ...uleb(loc.extra), 0x7e, ...code, 0x0b];
  return [...uleb(body.length), ...body];
}

function emitInsn(insn: Insn, i: number, fn: FnEmit, labels: Map<string, number>, code: number[], loc: Locals, indexOf: Map<string, number>) {
  const next = () => code.push(0x42, ...sleb(BigInt(i + 1)), 0x21, ...uleb(loc.pc));
  const setPc = (n: number) => code.push(0x42, ...sleb(BigInt(n)), 0x21, ...uleb(loc.pc));
  if (insn.op === "imm" || insn.op === "fimm") {
    code.push(0x42, ...sleb(insn.op === "imm" ? insn.value : BigInt.asIntN(64, insn.bits)), 0x21, ...uleb(loc.acc));
    next();
  } else if (insn.op === "load") {
    code.push(0x20, ...uleb(loc.slot(insn.slot)), 0x21, ...uleb(loc.acc));
    next();
  } else if (insn.op === "store") {
    code.push(0x20, ...uleb(loc.acc), 0x21, ...uleb(loc.slot(insn.slot)));
    next();
  } else if (insn.op === "add" || insn.op === "sub" || insn.op === "mul") {
    const op = insn.op === "add" ? 0x7c : insn.op === "sub" ? 0x7d : 0x7e;
    code.push(0x20, ...uleb(loc.acc), 0x20, ...uleb(loc.slot(insn.slot)), op, 0x21, ...uleb(loc.acc));
    if (!fn.raw && !fn.legacy) emitShield(code, loc);
    next();
  } else if (insn.op === "addi" || insn.op === "subi" || insn.op === "muli") {
    const op = insn.op === "addi" ? 0x7c : insn.op === "subi" ? 0x7d : 0x7e;
    code.push(0x20, ...uleb(loc.acc), 0x42, ...sleb(insn.value), op, 0x21, ...uleb(loc.acc));
    if (!fn.raw && !fn.legacy) emitShield(code, loc);
    next();
  } else if (insn.op === "div" || insn.op === "rem" || insn.op === "divi" || insn.op === "remi") {
    const op = insn.op === "rem" || insn.op === "remi" ? 0x81 : 0x7f;
    code.push(0x20, ...uleb(loc.acc));
    if (insn.op === "div" || insn.op === "rem") code.push(0x20, ...uleb(loc.slot(insn.slot)));
    else code.push(0x42, ...sleb(insn.value));
    code.push(op, 0x21, ...uleb(loc.acc));
    next();
  } else if (insn.op === "neg") {
    code.push(0x42, 0x00, 0x20, ...uleb(loc.acc), 0x7d, 0x21, ...uleb(loc.acc));
    next();
  } else if (insn.op === "cmp" || insn.op === "cmpi") {
    code.push(0x20, ...uleb(loc.acc));
    if (insn.op === "cmp") code.push(0x20, ...uleb(loc.slot(insn.slot)));
    else code.push(0x42, ...sleb(insn.value));
    code.push(cmpOp(insn.cc));
    if (!fn.legacy) code.push(0x04, 0x7e, 0x42, ...sleb(TRUE_REF), 0x05, 0x42, ...sleb(FALSE_REF), 0x0b);
    else code.push(0xad);
    code.push(0x21, ...uleb(loc.acc));
    next();
  } else if (insn.op === "i2f") {
    code.push(0x20, ...uleb(loc.acc), 0xb9, 0xbd, 0x21, ...uleb(loc.acc));
    next();
  } else if (insn.op === "fneg") {
    code.push(0x20, ...uleb(loc.acc), 0xbf, 0x9a, 0xbd, 0x21, ...uleb(loc.acc));
    next();
  } else if (insn.op === "fadd" || insn.op === "fsub" || insn.op === "fmul" || insn.op === "fdiv") {
    const op = insn.op === "fadd" ? 0xa0 : insn.op === "fsub" ? 0xa1 : insn.op === "fmul" ? 0xa2 : 0xa3;
    if (insn.op === "fdiv") {
      code.push(0x20, ...uleb(loc.slot(insn.slot)), 0xbf, 0x44, 0, 0, 0, 0, 0, 0, 0, 0, 0x61, 0x04, 0x40, 0x00, 0x0b);
    }
    code.push(0x20, ...uleb(loc.acc), 0xbf, 0x20, ...uleb(loc.slot(insn.slot)), 0xbf, op, 0xbd, 0x21, ...uleb(loc.acc));
    next();
  } else if (insn.op === "fcmp") {
    const op = insn.cc === "lt" ? 0x63 : insn.cc === "gt" ? 0x64 : insn.cc === "le" ? 0x65 : insn.cc === "ge" ? 0x66 : insn.cc === "eq" ? 0x61 : 0x62;
    code.push(0x20, ...uleb(loc.acc), 0xbf, 0x20, ...uleb(loc.slot(insn.slot)), 0xbf, op);
    if (!fn.legacy) code.push(0x04, 0x7e, 0x42, ...sleb(TRUE_REF), 0x05, 0x42, ...sleb(FALSE_REF), 0x0b);
    else code.push(0xad);
    code.push(0x21, ...uleb(loc.acc));
    next();
  } else if (insn.op === "fsqrt" || insn.op === "fexp" || insn.op === "flog" || insn.op === "ftanh") {
    const imp = insn.op === "fsqrt" ? 2 : insn.op === "fexp" ? 3 : insn.op === "flog" ? 4 : 5;
    code.push(0x20, ...uleb(loc.acc), 0x10, imp, 0x21, ...uleb(loc.acc));
    next();
  } else if (insn.op === "arg") {
    code.push(0x20, ...uleb(loc.acc), 0x21, ...uleb(loc.arg(insn.i)));
    next();
  } else if (insn.op === "argslot") {
    code.push(0x20, ...uleb(loc.slot(insn.slot)), 0x21, ...uleb(loc.arg(insn.i)));
    next();
  } else if (insn.op === "call") {
    if (insn.direct) {
      if (insn.n > 0) code.push(0x20, ...uleb(loc.acc));
      for (let a = 1; a < insn.n; a++) code.push(0x20, ...uleb(loc.arg(a)));
    } else for (let a = 0; a < insn.n; a++) code.push(0x20, ...uleb(loc.arg(a)));
    const target = indexOf.get(insn.name);
    if (target === undefined) code.push(0x00);
    else code.push(0x10, ...uleb(target));
    if (insn.name !== "say" && insn.name !== "fsay" && insn.name !== "xstore") code.push(0x21, ...uleb(loc.acc));
    next();
  } else if (insn.op === "say") {
    code.push(0x20, ...uleb(loc.acc), 0x10, 0x00);
    next();
  } else if (insn.op === "fsay") {
    code.push(0x20, ...uleb(loc.acc), 0x10, 0x01);
    next();
  } else if (insn.op === "ret") {
    if (fn.name === "main") code.push(0x0f);
    else code.push(0x20, ...uleb(loc.acc), 0x0f);
  } else if (insn.op === "label") next();
  else if (insn.op === "gload") {
    code.push(0x23, ...uleb(insn.id), 0x21, ...uleb(loc.acc));
    next();
  } else if (insn.op === "gstore") {
    code.push(0x20, ...uleb(loc.acc), 0x24, ...uleb(insn.id));
    next();
  } else if (insn.op === "shield") {
    if (!fn.raw && !fn.legacy) emitShield(code, loc);
    next();
  } else if (insn.op === "inrange") {
    code.push(0x20, ...uleb(loc.slot(insn.slot)), 0x21, ...uleb(loc.acc));
    if (!fn.raw && !fn.legacy) emitShield(code, loc);
    code.push(0x20, ...uleb(loc.acc), 0x21, ...uleb(loc.slot(insn.slot)));
    next();
  } else if (insn.op === "trap") {
    code.push(0x00);
  } else if (insn.op === "sumto") {
    code.push(0x20, ...uleb(loc.acc), 0x42, 0x00, 0x57, 0x04, 0x40);
    code.push(0x42, 0x00, 0x21, ...uleb(loc.acc));
    code.push(0x05);
    code.push(0x20, ...uleb(loc.acc), 0x42, 0x01, 0x7d, 0x21, ...uleb(loc.s(0)));
    code.push(0x20, ...uleb(loc.acc), 0x20, ...uleb(loc.s(0)), 0x7e, 0x21, ...uleb(loc.s(1)));
    code.push(0x20, ...uleb(loc.s(0)), 0x50, 0x04, 0x40, 0x05);
    code.push(0x20, ...uleb(loc.s(1)), 0x20, ...uleb(loc.s(0)), 0x7f, 0x20, ...uleb(loc.acc), 0x52, 0x04, 0x40, 0x00, 0x0b);
    code.push(0x0b);
    code.push(0x20, ...uleb(loc.s(1)), 0x42, 0x01, 0x87, 0x21, ...uleb(loc.acc));
    if (!fn.raw && !fn.legacy) emitShield(code, loc);
    code.push(0x0b);
    next();
  } else if (insn.op === "trial" || insn.op === "pcount") {
    if (insn.op === "pcount") code.push(0x20, ...uleb(loc.slot(insn.slot)), 0x21, ...uleb(loc.acc));
    code.push(0x20, ...uleb(loc.acc), 0x42, 0x02, 0x57, 0x04, 0x40);
    code.push(0x42, 0x00, 0x21, ...uleb(loc.acc));
    code.push(0x05);
    code.push(0x20, ...uleb(loc.acc), 0x21, ...uleb(loc.s(0)));
    code.push(0x42, 0x00, 0x21, ...uleb(loc.s(1)));
    code.push(0x42, 0x02, 0x21, ...uleb(loc.s(2)));
    code.push(0x03, 0x40);
    code.push(0x20, ...uleb(loc.s(2)), 0x20, ...uleb(loc.s(0)), 0x59, 0x04, 0x40, 0x0c, 0x01, 0x0b);
    code.push(0x42, 0x01, 0x21, ...uleb(loc.s(3)));
    code.push(0x42, 0x02, 0x21, ...uleb(loc.arg(0)));
    code.push(0x03, 0x40);
    code.push(0x20, ...uleb(loc.arg(0)), 0x20, ...uleb(loc.arg(0)), 0x7e, 0x20, ...uleb(loc.s(2)), 0x55, 0x04, 0x40, 0x0c, 0x01, 0x0b);
    code.push(0x20, ...uleb(loc.s(2)), 0x20, ...uleb(loc.arg(0)), 0x81, 0x50, 0x04, 0x40);
    code.push(0x42, 0x00, 0x21, ...uleb(loc.s(3)));
    code.push(0x0c, 0x01);
    code.push(0x0b);
    code.push(0x20, ...uleb(loc.arg(0)), 0x42, 0x01, 0x7c, 0x21, ...uleb(loc.arg(0)));
    code.push(0x0c, 0x00);
    code.push(0x0b);
    code.push(0x20, ...uleb(loc.s(3)), 0x04, 0x40);
    code.push(0x20, ...uleb(loc.s(1)), 0x42, 0x01, 0x7c, 0x21, ...uleb(loc.s(1)));
    code.push(0x0b);
    code.push(0x20, ...uleb(loc.s(2)), 0x42, 0x01, 0x7c, 0x21, ...uleb(loc.s(2)));
    code.push(0x0c, 0x00);
    code.push(0x0b);
    code.push(0x20, ...uleb(loc.s(1)), 0x21, ...uleb(loc.acc));
    code.push(0x0b);
    next();
  } else if (insn.op === "stepsum") {
    code.push(0x03, 0x40);
    code.push(0x20, ...uleb(loc.slot(insn.ind)), 0x20, ...uleb(loc.slot(insn.bound)), 0x59, 0x04, 0x40, 0x0c, 0x01, 0x0b);
    code.push(0x20, ...uleb(loc.slot(insn.acc)), 0x20, ...uleb(loc.slot(insn.ind)), 0x7c, 0x21, ...uleb(loc.slot(insn.acc)));
    code.push(0x20, ...uleb(loc.slot(insn.ind)), 0x42, 0x01, 0x7c, 0x21, ...uleb(loc.slot(insn.ind)));
    code.push(0x0c, 0x00);
    code.push(0x0b);
    next();
  }
  else if (insn.op === "jmp") setPc(labels.get(insn.name) ?? i + 1);
  else if (insn.op === "jz") {
    code.push(0x20, ...uleb(loc.acc), 0x50, 0x04, 0x40);
    setPc(labels.get(insn.name) ?? i + 1);
    code.push(0x05);
    next();
    code.push(0x0b);
  } else if (insn.op === "jfalse") {
    code.push(0x20, ...uleb(loc.acc), 0x42, ...sleb(FALSE_REF), 0x51);
    code.push(0x20, ...uleb(loc.acc), 0x42, ...sleb(NULL_REF), 0x51, 0x72);
    code.push(0x04, 0x40);
    setPc(labels.get(insn.name) ?? i + 1);
    code.push(0x05);
    next();
    code.push(0x0b);
  } else if (insn.op === "jf" || insn.op === "jfi") {
    code.push(0x20, ...uleb(loc.acc));
    if (insn.op === "jf") code.push(0x20, ...uleb(loc.slot(insn.slot)));
    else code.push(0x42, ...sleb(insn.value));
    code.push(cmpOp(insn.cc), 0x04, 0x40);
    next();
    code.push(0x05);
    setPc(labels.get(insn.name) ?? i + 1);
    code.push(0x0b);
  } else if (insn.op === "btrue") {
    code.push(0x42, ...sleb(TRUE_REF), 0x21, ...uleb(loc.acc));
    next();
  } else if (insn.op === "bfalse") {
    code.push(0x42, ...sleb(FALSE_REF), 0x21, ...uleb(loc.acc));
    next();
  } else if (insn.op === "not") {
    if (fn.legacy) code.push(0x20, ...uleb(loc.acc), 0x50, 0xad, 0x21, ...uleb(loc.acc));
    else {
      code.push(0x20, ...uleb(loc.acc), 0x42, ...sleb(FALSE_REF), 0x51);
      code.push(0x20, ...uleb(loc.acc), 0x42, ...sleb(NULL_REF), 0x51, 0x72);
      code.push(0x04, 0x7e, 0x42, ...sleb(TRUE_REF), 0x05, 0x42, ...sleb(FALSE_REF), 0x0b, 0x21, ...uleb(loc.acc));
    }
    next();
  } else code.push(0x00);
}

function cmpOp(cc: string): number {
  if (cc === "lt") return 0x53;
  if (cc === "gt") return 0x55;
  if (cc === "le") return 0x57;
  if (cc === "ge") return 0x59;
  if (cc === "eq") return 0x51;
  return 0x52;
}

export function wasmGap(image: Image): string | null {
  const fns = [...image.fns, ...(image.host ? [image.main] : [])];
  for (const fn of fns) {
    for (const insn of fn.insns) {
      if (insn.op === "lit" || insn.op === "nul" || insn.op === "sym" || insn.op === "fnptr" || insn.op === "callptr" || insn.op === "flload" || insn.op === "flstore" || insn.op === "fllen") {
        return "wasm32 lowers integers, floats, and booleans";
      }
      if (insn.op === "call" && (insn.foreign || insn.name.startsWith("xaert_"))) return "wasm32 lowers integers, floats, and booleans";
      if (insn.op === "say" && (insn.ref || insn.dyn)) return "wasm32 lowers integers, floats, and booleans";
    }
  }
  return null;
}

export function assembleWasm(image: Image): Uint8Array {
  const fns = [...image.fns, ...(image.host ? [image.main] : [])];
  const indexOf = new Map<string, number>();
  IMPORTS.forEach((name, i) => indexOf.set(name, i));
  fns.forEach((fn, i) => {
    indexOf.set(fn.name, IMPORTS.length + i);
    indexOf.set(`xae_${fn.name}`, IMPORTS.length + i);
  });
  const types: number[] = [];
  const typeIndex = new Map<string, number>();
  const addType = (params: number, results: number) => {
    const key = `${params}:${results}`;
    const hit = typeIndex.get(key);
    if (hit !== undefined) return hit;
    const id = typeIndex.size;
    typeIndex.set(key, id);
    types.push(0x60, ...uleb(params), ...Array.from({ length: params }, () => 0x7e), ...uleb(results), ...Array.from({ length: results }, () => 0x7e));
    return id;
  };
  const importTypes = [addType(1, 0), addType(1, 0), addType(1, 1), addType(1, 1), addType(1, 1), addType(1, 1), addType(1, 1), addType(2, 0), addType(1, 1), addType(0, 1)];
  const fnTypes = fns.map((fn) => addType(fn.name === "main" ? 0 : fn.params, fn.name === "main" ? 0 : 1));
  const typeSec = section(1, [...uleb(typeIndex.size), ...types]);
  const importBody: number[] = [...uleb(IMPORTS.length)];
  IMPORTS.forEach((name, i) => {
    importBody.push(...nameBytes("xae"), ...nameBytes(name), 0x00, ...uleb(importTypes[i]));
  });
  const imports = section(2, importBody);
  const funcIdx: number[] = [];
  for (const n of fnTypes) funcIdx.push(...uleb(n));
  const funcs = section(3, [...uleb(fns.length), ...funcIdx]);
  const mem = section(5, [0x01, 0x00, 0x01]);
  let globals = 0;
  for (const fn of fns) for (const insn of fn.insns) if (insn.op === "gload" || insn.op === "gstore") globals = Math.max(globals, insn.id + 1);
  const globBody: number[] = [...uleb(globals)];
  for (let i = 0; i < globals; i++) globBody.push(0x7e, 0x01, 0x42, 0x00, 0x0b);
  const glob = globals ? section(6, globBody) : [];
  const exportBody: number[] = [...uleb(fns.length + 1)];
  fns.forEach((fn, i) => {
    exportBody.push(...nameBytes(fn.name === "main" ? "main" : `xae_${fn.name}`), 0x00, ...uleb(IMPORTS.length + i));
  });
  exportBody.push(...nameBytes("memory"), 0x02, 0x00);
  const exports = section(7, exportBody);
  const codes = fns.map((fn) => emitFn(fn, indexOf));
  const codeSec = section(10, [...uleb(codes.length), ...codes.flat()]);
  return Uint8Array.from([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, ...typeSec, ...imports, ...funcs, ...mem, ...glob, ...exports, ...codeSec]);
}

export function wasmText(bytes: Uint8Array): string {
  return `;; wasm32 module, ${bytes.length} bytes\n`;
}
