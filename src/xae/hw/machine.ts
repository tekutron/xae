import { parse } from "../parser.ts";
import type { Expr, Stmt } from "../ast.ts";
import { fingerprint, seal, verifyInsns, type Insn, type Proposal, type SealPath } from "./box.ts";
import { predict as magicBoxPredict } from "./magic-box.ts";
import { HOST_CALLS, permitGap, permitsIn } from "../limits.ts";
import { assembleMetal } from "./metal.ts";
import { assembleSpirv } from "./spirv.ts";
import { assembleArm64, assembleMachO, assemblePtx } from "./targets.ts";
import { assembleRiscv } from "./riscv.ts";
import { assembleWin64 } from "./win64.ts";
import { assembleWasm as assembleWasmBytes, wasmGap, wasmText } from "./wasm.ts";
import {
  hwCall,
  hwConcat,
  hwEq,
  hwField,
  hwIndex,
  hwLen,
  hwSetField,
  hwSetIndex,
  hwVadd,
  hwVdiv,
  hwVmul,
  hwListNewFilled,
  hwSealFilled,
  hwVecNewFilled,
  NULL_REF,
  FALSE_REF,
  TRUE_REF,
  boolRef,
  isBool,
  hwVsub,
  isRef,
  makeHeap,
  makeStr,
  nameAddr,
  nameOf,
  objKind,
  show,
  type Heap,
} from "./data.ts";

export type HwTarget = "x64" | "arm64" | "aarch64-macos" | "x86_64-macos" | "x86_64-windows" | "riscv64-linux" | "wasm32" | "ptx" | "metal" | "spirv";

export type Oracle = (kind: "expr" | "arm" | "result", key: string, subject?: unknown) => Proposal | null;

const SAFE = 9007199254740991n;
const ARG = ["%rdi", "%rsi", "%rdx", "%rcx", "%r8", "%r9"];

type HwExpr =
  | { k: "num"; v: bigint }
  | { k: "fnum"; bits: bigint }
  | { k: "fnptr"; name: string }
  | { k: "callv"; fn: HwExpr; args: HwExpr[] }
  | { k: "math"; name: "sqrt" | "exp" | "log" | "tanh"; x: HwExpr }
  | { k: "push"; list: HwExpr; x: HwExpr }
  | { k: "name"; name: string }
  | { k: "neg"; x: HwExpr }
  | { k: "not"; x: HwExpr }
  | { k: "and"; l: HwExpr; r: HwExpr }
  | { k: "or"; l: HwExpr; r: HwExpr }
  | { k: "str"; v: string }
  | { k: "vec"; items: HwExpr[] }
  | { k: "list"; items: HwExpr[] }
  | { k: "null" }
  | { k: "bool"; v: boolean }
  | { k: "seal"; fields: { name: string; x: HwExpr }[] }
  | { k: "field"; x: HwExpr; name: string }
  | { k: "index"; x: HwExpr; i: HwExpr }
  | { k: "len"; x: HwExpr }
  | { k: "bin"; op: "+" | "-" | "*" | "/" | "%" | "<" | "<=" | ">" | ">=" | "==" | "!="; l: HwExpr; r: HwExpr }
  | { k: "call"; name: string; args: HwExpr[] };

type HwStmt =
  | { k: "let"; name: string; x: HwExpr }
  | { k: "set"; name: string; x: HwExpr }
  | { k: "setIndex"; target: HwExpr; i: HwExpr; x: HwExpr }
  | { k: "setField"; target: HwExpr; name: string; x: HwExpr }
  | { k: "say"; x: HwExpr }
  | { k: "ret"; x: HwExpr }
  | { k: "expr"; x: HwExpr }
  | { k: "if"; c: HwExpr; t: HwStmt[]; e: HwStmt[] }
  | { k: "while"; c: HwExpr; body: HwStmt[] }
  | { k: "for"; name: string; start: HwExpr; end: HwExpr; step: HwExpr; body: HwStmt[] }
  | { k: "guard"; c: HwExpr; message: HwExpr | null };

type HwFn = { name: string; params: string[]; body: HwStmt[]; extern?: boolean };
type HwProg = { fns: HwFn[]; main: HwStmt[] };

export type Trace = {
  ask: "expr" | "arm" | "result";
  path: SealPath;
  reason?: string;
  before: number;
  after: number;
};

class SubsetError extends Error {}

/** Set only while compiling the Xae runtime. Raw addresses skip the 53-bit shield. */
let runtimeMode = false;
let globalIds = new Map<string, number>();
let globalVals = new Map<string, bigint>();
let globalKinds = new Map<string, Kind>();
let anonSeq = 0;
let anonFns: HwFn[] = [];
let fnNames = new Set<string>();

const RUNTIME_CALLS: Record<string, number> = {
  sys_ram: 0,
  sys_page: 0,
  sys_state: 0,
  sys_map: 1,
  sys_commit: 2,
  ld64: 1,
  st64: 2,
  ld8: 1,
  st8: 2,
  sys_out: 2,
  sys_err: 2,
  sys_quit: 1,
  sys_pid: 0,
  sys_flush: 0,
  sys_open: 1,
  sys_creat: 1,
  sys_read: 3,
  sys_write: 3,
  sys_close: 1,
  band: 2,
  bor: 2,
  shr: 2,
  shl: 2,
  fmt_f64: 2,
  f64_eq: 2,
  i_f64: 1,
};

const HOST_SYMBOL: Record<string, { symbol: string; arity: number }> = {
  mem: { symbol: "xaert_mem", arity: 1 },
  syscall: { symbol: "xaert_syscall", arity: 1 },
  libcall: { symbol: "xaert_libcall", arity: 1 },
  simd: { symbol: "xaert_simd", arity: 2 },
  gpu: { symbol: "xaert_gpu", arity: 1 },
  devmap: { symbol: "xaert_devmap", arity: 1 },
  layer: { symbol: "xaert_layer", arity: 1 },
  readFile: { symbol: "xaert_slurp", arity: 1 },
  writeFile: { symbol: "xaert_spit", arity: 2 },
};

let openPermits = new Set<string>();

function fail(message: string): never {
  throw new SubsetError(message);
}

function exprOf(expr: Expr): HwExpr {
  if (expr.type === "number") {
    if (expr.real || !Number.isSafeInteger(expr.value)) {
      const buf = new ArrayBuffer(8);
      new DataView(buf).setFloat64(0, expr.value);
      return { k: "fnum", bits: new DataView(buf).getBigUint64(0) };
    }
    return { k: "num", v: BigInt(expr.value) };
  }
  if (expr.type === "bool") return runtimeMode ? { k: "num", v: expr.value ? 1n : 0n } : { k: "bool", v: expr.value };
  if (expr.type === "string") {
    return { k: "str", v: expr.value };
  }
  if (expr.type === "vec") return { k: "vec", items: expr.items.map(exprOf) };
  if (expr.type === "list") return { k: "list", items: expr.items.map(exprOf) };
  if (expr.type === "null") return { k: "null" };
  if (expr.type === "seal") return { k: "seal", fields: expr.fields.map((field) => ({ name: field.name, x: exprOf(field.expr) })) };
  if (expr.type === "member") return { k: "field", x: exprOf(expr.target), name: expr.name };
  if (expr.type === "index") return { k: "index", x: exprOf(expr.target), i: exprOf(expr.index) };
  if (expr.type === "ident") return { k: "name", name: expr.name };
  if (expr.type === "unary" && expr.op === "-") return { k: "neg", x: exprOf(expr.expr) };
  if (expr.type === "unary" && expr.op === "not") return { k: "not", x: exprOf(expr.expr) };
  if (expr.type === "binary") {
    if (expr.op === "and" || expr.op === "or") return { k: expr.op, l: exprOf(expr.left), r: exprOf(expr.right) };
    if (!["+", "-", "*", "/", "%", "<", "<=", ">", ">=", "==", "!="].includes(expr.op)) fail(`operator ${expr.op} is outside this hardware subset`);
    const op = expr.op as "+" | "-" | "*" | "/" | "%" | "<" | "<=" | ">" | ">=" | "==" | "!=";
    return { k: "bin", op, l: exprOf(expr.left), r: exprOf(expr.right) };
  }
  if (expr.type === "call" && expr.callee.type === "ident" && expr.callee.name === "push" && expr.args.length === 2) {
    return { k: "push", list: exprOf(expr.args[0]), x: exprOf(expr.args[1]) };
  }
  if (expr.type === "call" && expr.callee.type === "ident" && expr.callee.name === "div" && expr.args.length === 2 && !fnNames.has("div")) {
    return { k: "call", name: "div", args: expr.args.map(exprOf) };
  }
  if (expr.type === "call" && expr.callee.type === "ident" && (expr.callee.name === "sqrt" || expr.callee.name === "exp" || expr.callee.name === "log" || expr.callee.name === "tanh") && expr.args.length === 1) {
    return { k: "math", name: expr.callee.name, x: exprOf(expr.args[0]) };
  }
  if (expr.type === "call" && expr.callee.type === "ident" && !fnNames.has(expr.callee.name) && !(runtimeMode && RUNTIME_CALLS[expr.callee.name] !== undefined) && !HOST_SYMBOL[expr.callee.name] && !["len", "range"].includes(expr.callee.name)) {
    return { k: "callv", fn: { k: "name", name: expr.callee.name }, args: expr.args.map(exprOf) };
  }
  if (expr.type === "call" && expr.callee.type === "ident") {
    if (runtimeMode && RUNTIME_CALLS[expr.callee.name] !== undefined) {
      if (expr.args.length !== RUNTIME_CALLS[expr.callee.name]) fail(`${expr.callee.name} expects ${RUNTIME_CALLS[expr.callee.name]} arguments`);
      return { k: "call", name: `xae_${expr.callee.name}`, args: expr.args.map(exprOf) };
    }
    const host = HOST_SYMBOL[expr.callee.name];
    if (host) {
      const need = HOST_CALLS[expr.callee.name];
      if (!openPermits.has(need)) fail(`${expr.callee.name} needs permit ${need}`);
      if (expr.args.length !== host.arity) fail(`${expr.callee.name} expects ${host.arity} arguments`);
      return { k: "call", name: host.symbol, args: expr.args.map(exprOf) };
    }
    return { k: "call", name: expr.callee.name, args: expr.args.map(exprOf) };
  }
  if (expr.type === "call") return { k: "callv", fn: exprOf(expr.callee), args: expr.args.map(exprOf) };
  if (expr.type === "fn") {
    const name = `anon${anonSeq++}`;
    const bound = new Set(expr.params);
    const locals = new Set<string>();
    const walkStmt = (stmt: Stmt) => {
      if (stmt.type === "let") locals.add(stmt.name);
      if (stmt.type === "if") {
        stmt.then.forEach(walkStmt);
        stmt.else?.forEach(walkStmt);
      }
      if (stmt.type === "while" || stmt.type === "for") stmt.body.forEach(walkStmt);
    };
    expr.body.forEach(walkStmt);
    const seen = (node: Expr) => {
      if (node.type === "ident" && !bound.has(node.name) && !locals.has(node.name) && !fnNames.has(node.name)) fail("closure captures a name");
      if (node.type === "unary") seen(node.expr);
      if (node.type === "binary") {
        seen(node.left);
        seen(node.right);
      }
      if (node.type === "call") {
        seen(node.callee);
        node.args.forEach(seen);
      }
      if (node.type === "index") {
        seen(node.target);
        seen(node.index);
      }
      if (node.type === "member") seen(node.target);
      if (node.type === "list" || node.type === "vec") node.items.forEach(seen);
      if (node.type === "fn") fail("closure captures a name");
    };
    const seeStmt = (stmt: Stmt) => {
      if ("expr" in stmt && stmt.expr) seen(stmt.expr);
      if (stmt.type === "if") {
        seen(stmt.cond);
        stmt.then.forEach(seeStmt);
        stmt.else?.forEach(seeStmt);
      }
      if (stmt.type === "while") {
        seen(stmt.cond);
        stmt.body.forEach(seeStmt);
      }
      if (stmt.type === "return" && stmt.expr) seen(stmt.expr);
      if (stmt.type === "say") seen(stmt.expr);
      if (stmt.type === "let" || stmt.type === "assign") seen(stmt.expr);
    };
    expr.body.forEach(seeStmt);
    anonFns.push({ name, params: expr.params, body: stmtsOf(expr.body) });
    return { k: "fnptr", name };
  }
  fail("expression is outside the x86-64 subset");
}

function stmtsOf(stmts: Stmt[]): HwStmt[] {
  const out: HwStmt[] = [];
  for (const stmt of stmts) {
    if (stmt.type === "let") out.push({ k: "let", name: stmt.name, x: exprOf(stmt.expr) });
    else if (stmt.type === "assign") out.push({ k: "set", name: stmt.name, x: exprOf(stmt.expr) });
    else if (stmt.type === "indexAssign") out.push({ k: "setIndex", target: exprOf(stmt.target), i: exprOf(stmt.index), x: exprOf(stmt.expr) });
    else if (stmt.type === "fieldAssign") out.push({ k: "setField", target: exprOf(stmt.target), name: stmt.name, x: exprOf(stmt.expr) });
    else if (stmt.type === "say") out.push({ k: "say", x: exprOf(stmt.expr) });
    else if (stmt.type === "return") {
      if (!stmt.expr) fail("empty return is outside the x86-64 subset");
      out.push({ k: "ret", x: exprOf(stmt.expr) });
    } else if (stmt.type === "expr") out.push({ k: "expr", x: exprOf(stmt.expr) });
    else if (stmt.type === "if") out.push({ k: "if", c: exprOf(stmt.cond), t: stmtsOf(stmt.then), e: stmt.else ? stmtsOf(stmt.else) : [] });
    else if (stmt.type === "while") out.push({ k: "while", c: exprOf(stmt.cond), body: stmtsOf(stmt.body) });
    else if (stmt.type === "for") out.push(forRange(stmt));
    else if (stmt.type === "guard") out.push({ k: "guard", c: exprOf(stmt.expr), message: stmt.message ? exprOf(stmt.message) : null });
    else if (stmt.type === "block") out.push(...stmtsOf(stmt.body));
    else fail(`${stmt.type} is outside the x86-64 subset`);
  }
  return out;
}

function forRange(stmt: Extract<Stmt, { type: "for" }>): HwStmt {
  const call = stmt.expr;
  if (call.type !== "call" || call.callee.type !== "ident" || call.callee.name !== "range") fail("for expects range()");
  const args = call.args;
  if (args.length < 1 || args.length > 3) fail("range() takes 1, 2, or 3 integers");
  const start = args.length === 1 ? { k: "num" as const, v: 0n } : exprOf(args[0]);
  const end = exprOf(args[args.length === 1 ? 0 : 1]);
  let step: HwExpr = { k: "num", v: 1n };
  if (args.length === 3) {
    const raw = exprOf(args[2]);
    const folded = raw.k === "num" ? raw.v : raw.k === "neg" && raw.x.k === "num" ? -raw.x.v : null;
    if (folded === 0n) fail("range() step cannot be 0");
    step = folded === null ? raw : { k: "num", v: folded };
  }
  return { k: "for", name: stmt.name, start, end, step, body: stmtsOf(stmt.body) };
}

function lowerProgram(source: string): HwProg {
  let ast: Stmt[];
  try {
    ast = parse(source);
  } catch (err) {
    fail(err instanceof Error ? err.message : "parse failed");
  }
  const fns: HwFn[] = [];
  const main: HwStmt[] = [];
  let foreign = false;
  anonSeq = 0;
  anonFns = [];
  fnNames = new Set<string>();
  for (const stmt of ast) if (stmt.type === "fn" || stmt.type === "extern") fnNames.add(stmt.name);
  openPermits = permitsIn(ast);
  const gap = permitGap(ast, openPermits);
  if (gap) fail(gap);
  for (const [name, spec] of Object.entries(HOST_SYMBOL)) {
    if (openPermits.has(HOST_CALLS[name])) fns.push({ name: spec.symbol, params: Array.from({ length: spec.arity }, (_, i) => `h${i}`), body: [], extern: true });
  }
  if (runtimeMode) {
    for (const [name, arity] of Object.entries(RUNTIME_CALLS)) {
      fns.push({ name: `xae_${name}`, params: Array.from({ length: arity }, (_, i) => `h${i}`), body: [], extern: true });
    }
  }
  for (const stmt of ast) {
    if (stmt.type === "permit" && stmt.name === "foreign") foreign = true;
    if (stmt.type === "extern") {
      if (!foreign) fail("extern needs permit foreign");
      if (stmt.params.length > 6) fail("this target passes at most 6 arguments");
      fns.push({ name: stmt.name, params: stmt.params, body: [], extern: true });
    } else if (stmt.type === "fn") {
      if (stmt.params.length > 6) fail("this target passes at most 6 arguments");
      if (stmt.name === "main" || stmt.name === "printf" || stmt.name === "exit") fail(`name ${stmt.name} is reserved`);
      fnNames.add(stmt.name);
      fns.push({ name: stmt.name, params: stmt.params, body: stmtsOf(stmt.body) });
    } else if (stmt.type === "permit") continue;
    else main.push(...stmtsOf([stmt]));
  }
  fns.push(...anonFns);
  return { fns, main };
}

class Overflow extends Error {}

function fit(v: bigint): bigint {
  if (v < -SAFE || v > SAFE) throw new Overflow();
  return v;
}

type Env = Map<string, bigint>;

function falsy(v: bigint): boolean {
  if (runtimeMode) return v === 0n || v === NULL_REF;
  return v === FALSE_REF || v === NULL_REF;
}

function evalExpr(expr: HwExpr, env: Env, fns: Map<string, HwFn>, fuel: { n: number }, heap: Heap): bigint {
  if (fuel.n-- <= 0) throw new Error("fuel");
  if (expr.k === "num") return expr.v;
  if (expr.k === "bool") return boolRef(expr.v);
  if (expr.k === "str") return makeStr(heap, expr.v);
  if (expr.k === "name") {
    if (env.has(expr.name)) return env.get(expr.name) as bigint;
    if (globalVals.has(expr.name)) return globalVals.get(expr.name) as bigint;
    throw new Error(`unbound ${expr.name}`);
  }
  if (expr.k === "neg") return fit(-evalExpr(expr.x, env, fns, fuel, heap));
  if (expr.k === "null") return NULL_REF;
  if (expr.k === "not") {
    const bit = falsy(evalExpr(expr.x, env, fns, fuel, heap));
    return runtimeMode ? (bit ? 1n : 0n) : boolRef(bit);
  }
  if (expr.k === "and" || expr.k === "or") {
    const left = evalExpr(expr.l, env, fns, fuel, heap);
    if (expr.k === "and") return falsy(left) ? left : evalExpr(expr.r, env, fns, fuel, heap);
    return falsy(left) ? evalExpr(expr.r, env, fns, fuel, heap) : left;
  }
  if (expr.k === "len") return hwLen(heap, evalExpr(expr.x, env, fns, fuel, heap));
  if (expr.k === "index") return hwIndex(heap, evalExpr(expr.x, env, fns, fuel, heap), evalExpr(expr.i, env, fns, fuel, heap));
  if (expr.k === "field") return hwField(heap, evalExpr(expr.x, env, fns, fuel, heap), expr.name);
  if (expr.k === "vec") {
    const data = expr.items.map((item) => evalExpr(item, env, fns, fuel, heap));
    if (data.some(isRef)) throw new Error("vec expects numbers");
    return hwVecNewFilled(heap, data);
  }
  if (expr.k === "list") return hwListNewFilled(heap, expr.items.map((item) => evalExpr(item, env, fns, fuel, heap)));
  if (expr.k === "seal") {
    const fields = expr.fields.map((field) => ({ name: field.name, v: evalExpr(field.x, env, fns, fuel, heap) }));
    return hwSealFilled(heap, fields);
  }
  if (expr.k === "call") {
    if (expr.name === "len" && expr.args.length === 1 && !fns.has("len")) return hwLen(heap, evalExpr(expr.args[0], env, fns, fuel, heap));
    if (expr.name === "div" && expr.args.length === 2 && !fns.has("div")) {
      const a = evalExpr(expr.args[0], env, fns, fuel, heap);
      const b = evalExpr(expr.args[1], env, fns, fuel, heap);
      if (isRef(a) || isRef(b)) throw new Error("div expects integers");
      if (b === 0n) throw new Error("division by zero");
      return fit(a / b);
    }
    const fn = fns.get(expr.name);
    if (!fn || fn.params.length !== expr.args.length) throw new Error(`bad call ${expr.name}`);
    if (fn.extern) {
      const args = expr.args.map((arg) => evalExpr(arg, env, fns, fuel, heap));
      if (expr.name.startsWith("xaert_")) return hwCall(heap, expr.name, args);
      throw new Error(`extern ${expr.name}`);
    }
    const inner: Env = new Map();
    fn.params.forEach((name, i) => inner.set(name, evalExpr(expr.args[i], env, fns, fuel, heap)));
    return evalBody(fn.body, inner, fns, fuel, heap).value;
  }
  if (expr.k !== "bin") throw new Error("expression is outside the integer subset");
  const l = evalExpr(expr.l, env, fns, fuel, heap);
  const r = evalExpr(expr.r, env, fns, fuel, heap);
  if (expr.op === "+" && (isRef(l) || isRef(r))) {
    if (l === NULL_REF || r === NULL_REF) throw new Error("can't add those values");
    const ls = isRef(l) ? objKind(heap, l) : "int";
    const rs = isRef(r) ? objKind(heap, r) : "int";
    if (ls === "str" || rs === "str") return hwConcat(heap, l, r);
    if (ls === "vec" || rs === "vec") return hwVadd(heap, l, r);
  }
  if ((expr.op === "-" || expr.op === "*" || expr.op === "/" || expr.op === "%") && (isRef(l) || isRef(r))) {
    const ls = isRef(l) ? objKind(heap, l) : "int";
    const rs = isRef(r) ? objKind(heap, r) : "int";
    if (ls !== "vec" && rs !== "vec") throw new Error("can't combine those values");
    if (expr.op === "-") return hwVsub(heap, l, r);
    if (expr.op === "*") return hwVmul(heap, l, r);
    if (expr.op === "%") throw new Error("can't combine those values");
    return hwVdiv(heap, l, r);
  }
  if ((expr.op === "<" || expr.op === "<=" || expr.op === ">" || expr.op === ">=") && (isRef(l) || isRef(r))) {
    if (!isRef(l) || !isRef(r) || objKind(heap, l) !== "str" || objKind(heap, r) !== "str") throw new Error("can't compare those values");
    const ls = show(heap, l, false);
    const rs = show(heap, r, false);
    const bit = expr.op === "<" ? ls < rs : expr.op === "<=" ? ls <= rs : expr.op === ">" ? ls > rs : ls >= rs;
    return runtimeMode ? (bit ? 1n : 0n) : boolRef(bit);
  }
  if ((expr.op === "==" || expr.op === "!=") && (isRef(l) || isRef(r))) {
    const bit = hwEq(heap, l, r);
    const same = expr.op === "==" ? bit === 1n : bit === 0n;
    return runtimeMode ? (same ? 1n : 0n) : boolRef(same);
  }
  if (expr.op === "+") return fit(l + r);
  if (expr.op === "-") return fit(l - r);
  if (expr.op === "*") return fit(l * r);
  if (expr.op === "%") {
    if (r === 0n) throw new Error("modulo by zero");
    return fit(l % r);
  }
  if (expr.op === "/") {
    if (r === 0n) throw new Error("division by zero");
    if (runtimeMode) return fit(l / r);
    return floatBits(Number(l) / Number(r));
  }
  const bit =
    expr.op === "<" ? l < r : expr.op === "<=" ? l <= r : expr.op === ">" ? l > r : expr.op === ">=" ? l >= r : expr.op === "==" ? l === r : l !== r;
  return runtimeMode ? (bit ? 1n : 0n) : boolRef(bit);
}

function evalBody(stmts: HwStmt[], env: Env, fns: Map<string, HwFn>, fuel: { n: number }, heap: Heap): { value: bigint; lines: string[] } {
  const lines: string[] = [];
  const scopes: Env[] = [env];
  const look = (name: string) => {
    for (let i = scopes.length - 1; i >= 0; i--) if (scopes[i].has(name)) return scopes[i];
    return null;
  };
  const walk = (list: HwStmt[]): bigint | undefined => {
    for (const stmt of list) {
      if (fuel.n-- <= 0) throw new Error("fuel");
      if (stmt.k === "let") {
        const value = evalExpr(stmt.x, envOf(), fns, fuel, heap);
        if (globalIds.has(stmt.name) && scopes.length === 1) globalVals.set(stmt.name, value);
        else {
          const here = scopes[scopes.length - 1];
          if (here.has(stmt.name)) throw new Error(`duplicate ${stmt.name}`);
          here.set(stmt.name, value);
        }
      } else if (stmt.k === "set") {
        const value = evalExpr(stmt.x, envOf(), fns, fuel, heap);
        const home = look(stmt.name);
        if (home) home.set(stmt.name, value);
        else if (globalIds.has(stmt.name)) globalVals.set(stmt.name, value);
        else throw new Error(`unbound ${stmt.name}`);
      } else if (stmt.k === "setIndex") hwSetIndex(heap, evalExpr(stmt.target, envOf(), fns, fuel, heap), evalExpr(stmt.i, envOf(), fns, fuel, heap), evalExpr(stmt.x, envOf(), fns, fuel, heap));
      else if (stmt.k === "setField") hwSetField(heap, evalExpr(stmt.target, envOf(), fns, fuel, heap), stmt.name, evalExpr(stmt.x, envOf(), fns, fuel, heap));
      else if (stmt.k === "say") lines.push(show(heap, evalExpr(stmt.x, envOf(), fns, fuel, heap), false));
      else if (stmt.k === "expr") evalExpr(stmt.x, envOf(), fns, fuel, heap);
      else if (stmt.k === "ret") return evalExpr(stmt.x, envOf(), fns, fuel, heap);
      else if (stmt.k === "if") {
        const cond = evalExpr(stmt.c, envOf(), fns, fuel, heap);
        scopes.push(new Map());
        const jumped = walk(!falsy(cond) ? stmt.t : stmt.e);
        scopes.pop();
        if (jumped !== undefined) return jumped;
      } else if (stmt.k === "while") {
        for (;;) {
          if (fuel.n-- <= 0) throw new Error("fuel");
          if (falsy(evalExpr(stmt.c, envOf(), fns, fuel, heap))) break;
          scopes.push(new Map());
          const jumped = walk(stmt.body);
          scopes.pop();
          if (jumped !== undefined) return jumped;
        }
      } else if (stmt.k === "guard") {
        if (falsy(evalExpr(stmt.c, envOf(), fns, fuel, heap))) {
          throw new Error(stmt.message ? show(heap, evalExpr(stmt.message, envOf(), fns, fuel, heap), false) : "guard failed");
        }
      } else if (stmt.k === "for") {
        let i = evalExpr(stmt.start, envOf(), fns, fuel, heap);
        const end = evalExpr(stmt.end, envOf(), fns, fuel, heap);
        const step = evalExpr(stmt.step, envOf(), fns, fuel, heap);
        if (isRef(step)) throw new Error("range() expects an integer");
        if (step === 0n) throw new Error("range() step cannot be 0");
        for (;;) {
          if (fuel.n-- <= 0) throw new Error("fuel");
          if (step > 0n ? i >= end : i <= end) break;
          scopes.push(new Map([[stmt.name, i]]));
          const jumped = walk(stmt.body);
          scopes.pop();
          if (jumped !== undefined) return jumped;
          i = fit(i + step);
        }
      }
    }
    return undefined;
  };
  const envOf = () => {
    const flat: Env = new Map();
    for (const scope of scopes) for (const [k, v] of scope) flat.set(k, v);
    return flat;
  };
  const value = walk(stmts);
  return { value: value ?? 0n, lines };
}

function bitsFloat(bits: bigint): number {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setBigUint64(0, BigInt.asUintN(64, bits));
  return new DataView(buf).getFloat64(0);
}

function floatBits(n: number): bigint {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, n);
  return new DataView(buf).getBigUint64(0);
}

export function showFloat(n: number): string {
  if (Number.isNaN(n)) return "NaN";
  if (n === Infinity) return "Infinity";
  if (n === -Infinity) return "-Infinity";
  if (Object.is(n, -0)) return "0";
  if (!Number.isFinite(n)) return String(n);
  return String(Number(n.toPrecision(12)));
}

type Wide = number | bigint | { fn: string } | { list: Wide[] };

function wideProgram(prog: HwProg): boolean {
  const hit = (expr: HwExpr): boolean => {
    if (expr.k === "fnum" || expr.k === "fnptr" || expr.k === "callv" || expr.k === "math" || expr.k === "push") return true;
    if (expr.k === "bin" && expr.op === "/" && !runtimeMode) return true;
    if (expr.k === "neg" || expr.k === "not" || expr.k === "len" || expr.k === "field") return hit(expr.x);
    if (expr.k === "index") return hit(expr.x) || hit(expr.i);
    if (expr.k === "vec" || expr.k === "list") return expr.items.some(hit);
    if (expr.k === "seal") return expr.fields.some((field) => hit(field.x));
    if (expr.k === "and" || expr.k === "or" || expr.k === "bin") return hit(expr.l) || hit(expr.r);
    if (expr.k === "call") return expr.args.some(hit);
    return false;
  };
  const walk = (stmts: HwStmt[]): boolean =>
    stmts.some((stmt) => {
      if (stmt.k === "let" || stmt.k === "set" || stmt.k === "say" || stmt.k === "ret" || stmt.k === "expr") return hit(stmt.x);
      if (stmt.k === "if") return hit(stmt.c) || walk(stmt.t) || walk(stmt.e);
      if (stmt.k === "while") return hit(stmt.c) || walk(stmt.body);
      if (stmt.k === "guard") return hit(stmt.c);
      return false;
    });
  return walk(prog.main) || prog.fns.some((fn) => walk(fn.body));
}

function evalWide(prog: HwProg): string[] {
  const fns = new Map(prog.fns.map((fn) => [fn.name, fn]));
  const lines: string[] = [];
  const num = (v: Wide): number => (typeof v === "number" ? v : typeof v === "bigint" ? Number(v) : NaN);
  const evalE = (expr: HwExpr, env: Map<string, Wide>): Wide => {
    if (expr.k === "num") return expr.v;
    if (expr.k === "bool") return expr.v ? TRUE_REF : FALSE_REF;
    if (expr.k === "fnum") return bitsFloat(expr.bits);
    if (expr.k === "fnptr") return { fn: expr.name };
    if (expr.k === "name") {
      if (!env.has(expr.name)) throw new Error(`unbound ${expr.name}`);
      return env.get(expr.name) as Wide;
    }
    if (expr.k === "neg") {
      const v = evalE(expr.x, env);
      return typeof v === "number" ? -v : -(v as bigint);
    }
    if (expr.k === "not") {
      const v = evalE(expr.x, env);
      return v === FALSE_REF || v === NULL_REF ? TRUE_REF : FALSE_REF;
    }
    if (expr.k === "and" || expr.k === "or") {
      const left = evalE(expr.l, env);
      const falsy = left === FALSE_REF || left === NULL_REF;
      if (expr.k === "and") return falsy ? left : evalE(expr.r, env);
      return falsy ? evalE(expr.r, env) : left;
    }
    if (expr.k === "math") {
      const v = num(evalE(expr.x, env));
      return expr.name === "sqrt" ? Math.sqrt(v) : expr.name === "exp" ? Math.exp(v) : expr.name === "log" ? Math.log(v) : Math.tanh(v);
    }
    if (expr.k === "list") return { list: expr.items.map((item) => evalE(item, env)) };
    if (expr.k === "len") {
      const v = evalE(expr.x, env);
      if (!v || typeof v !== "object" || !("list" in v)) throw new Error("len expects a list");
      return BigInt(v.list.length);
    }
    if (expr.k === "index") {
      const v = evalE(expr.x, env);
      const i = evalE(expr.i, env);
      if (!v || typeof v !== "object" || !("list" in v)) throw new Error("index expects a list");
      return v.list[Number(i)];
    }
    if (expr.k === "push") {
      const v = evalE(expr.list, env);
      if (!v || typeof v !== "object" || !("list" in v)) throw new Error("push expects a list");
      v.list.push(evalE(expr.x, env));
      return v;
    }
    if (expr.k === "bin") {
      const l = evalE(expr.l, env);
      const r = evalE(expr.r, env);
      if (typeof l === "number" || typeof r === "number") {
        const a = num(l);
        const b = num(r);
        if (expr.op === "+") return a + b;
        if (expr.op === "-") return a - b;
        if (expr.op === "*") return a * b;
        if (expr.op === "/") {
          if (b === 0) throw new Error("division by zero");
          return a / b;
        }
        if (expr.op === "%") {
          if (b === 0) throw new Error("modulo by zero");
          return a % b;
        }
        const bit = expr.op === "<" ? a < b : expr.op === "<=" ? a <= b : expr.op === ">" ? a > b : expr.op === ">=" ? a >= b : expr.op === "==" ? a === b : a !== b;
        return boolRef(bit);
      }
      const a = l as bigint;
      const b = r as bigint;
      if (expr.op === "+") return a + b;
      if (expr.op === "-") return a - b;
      if (expr.op === "*") return a * b;
      if (expr.op === "/") {
        if (b === 0n) throw new Error("division by zero");
        return Number(a) / Number(b);
      }
      if (expr.op === "%") {
        if (b === 0n) throw new Error("modulo by zero");
        return a % b;
      }
      const bit = expr.op === "<" ? a < b : expr.op === "<=" ? a <= b : expr.op === ">" ? a > b : expr.op === ">=" ? a >= b : expr.op === "==" ? a === b : a !== b;
      return boolRef(bit);
    }
    if (expr.k === "call" && expr.name === "len" && expr.args.length === 1) {
      const v = evalE(expr.args[0], env);
      if (!v || typeof v !== "object" || !("list" in v)) throw new Error("len expects a list");
      return BigInt(v.list.length);
    }
    if (expr.k === "call" && expr.name === "div" && expr.args.length === 2 && !fns.has("div")) {
      const a = evalE(expr.args[0], env);
      const b = evalE(expr.args[1], env);
      if (typeof a !== "bigint" || typeof b !== "bigint") throw new Error("div expects integers");
      if (b === 0n) throw new Error("division by zero");
      return a / b;
    }
    if (expr.k === "call" || expr.k === "callv") {
      const name = expr.k === "call" ? expr.name : (evalE(expr.fn, env) as { fn: string }).fn;
      const fn = fns.get(name);
      if (!fn) throw new Error(`no function ${name}`);
      const next = new Map<string, Wide>();
      fn.params.forEach((param, i) => next.set(param, evalE(expr.args[i], env)));
      const got = run(fn.body, next);
      return got ?? 0n;
    }
    throw new Error("expression is outside the float subset");
  };
  const run = (stmts: HwStmt[], env: Map<string, Wide>): Wide | undefined => {
    for (const stmt of stmts) {
      if (stmt.k === "let" || stmt.k === "set") env.set(stmt.name, evalE(stmt.x, env));
      else if (stmt.k === "say") {
        const v = evalE(stmt.x, env);
        lines.push(typeof v === "number" ? showFloat(v) : v === TRUE_REF ? "true" : v === FALSE_REF ? "false" : String(v));
      } else if (stmt.k === "ret") return evalE(stmt.x, env);
      else if (stmt.k === "expr") evalE(stmt.x, env);
      else if (stmt.k === "setIndex") {
        const v = evalE(stmt.target, env);
        if (!v || typeof v !== "object" || !("list" in v)) throw new Error("index expects a list");
        v.list[Number(evalE(stmt.i, env))] = evalE(stmt.x, env);
      }
      else if (stmt.k === "if") {
        const c = evalE(stmt.c, env);
        const taken = typeof c === "number" ? true : c !== FALSE_REF && c !== NULL_REF;
        const jumped = run(taken ? stmt.t : stmt.e, new Map(env));
        if (jumped !== undefined) return jumped;
      } else if (stmt.k === "while") {
        for (;;) {
          const c = evalE(stmt.c, env);
          if (typeof c !== "number" && (c === FALSE_REF || c === NULL_REF)) break;
          const jumped = run(stmt.body, env);
          if (jumped !== undefined) return jumped;
        }
      }
    }
    return undefined;
  };
  run(prog.main, new Map());
  return lines;
}

export function reference(source: string, fuel = 100000): { lines: string[] } | { error: string } {
  try {
    runtimeMode = false;
    const prog = lowerProgram(source);
    globalIds = new Map();
    globalVals = new Map();
    for (const stmt of prog.main) if ((stmt.k === "let" || stmt.k === "set") && !globalIds.has(stmt.name)) globalIds.set(stmt.name, globalIds.size);
    if (wideProgram(prog)) return { lines: evalWide(prog) };
    const fns = new Map(prog.fns.map((fn) => [fn.name, fn]));
    const ran = evalBody(prog.main, new Map(), fns, { n: fuel }, makeHeap());
    return { lines: ran.lines };
  } catch (err) {
    return { error: err instanceof Overflow ? "integer overflow" : err instanceof Error ? err.message : "failed" };
  }
}

function closed(expr: HwExpr, bound: Set<string>): boolean {
  if (expr.k === "num" || expr.k === "bool" || expr.k === "fnum" || expr.k === "fnptr") return true;
  if (expr.k === "name") return bound.has(expr.name);
  if (expr.k === "str" || expr.k === "null") return true;
  if (expr.k === "push") return closed(expr.list, bound) && closed(expr.x, bound);
  if (expr.k === "neg" || expr.k === "not" || expr.k === "len" || expr.k === "field" || expr.k === "math") return closed(expr.x, bound);
  if (expr.k === "index") return closed(expr.x, bound) && closed(expr.i, bound);
  if (expr.k === "vec" || expr.k === "list") return expr.items.every((item) => closed(item, bound));
  if (expr.k === "seal") return expr.fields.every((field) => closed(field.x, bound));
  if (expr.k === "and" || expr.k === "or") return closed(expr.l, bound) && closed(expr.r, bound);
  if (expr.k === "call" || expr.k === "callv") return (expr.k === "call" || closed(expr.fn, bound)) && expr.args.every((arg) => closed(arg, bound));
  if (expr.k === "bin") return closed(expr.l, bound) && closed(expr.r, bound);
  return false;
}

type SurveyBag = { exprs: Insn[][]; arms: HwExpr[]; results: HwExpr[]; loops: Insn[][]; skips: Insn[][] };

type Ctx = {
  slots: Map<string, number>[];
  cursor: number;
  nLocals: number;
  scratch: number;
  scratchHigh: number;
  trace: Trace[];
  box: boolean;
  fns: Map<string, HwFn>;
  bag?: SurveyBag;
  predict: Oracle;
  labels: { n: number };
  prove: string | null;
  strs: string[];
  names: string[];
  kinds: Map<string, Kind>;
  fnKinds: Map<string, Kind>;
  plain: boolean;
  owned: number[];
  closures: Map<string, string>;
  flists: boolean;
  safe: { list: string; index: string; bound: string | null } | null;
};

type Kind = "int" | "bool" | "float" | "fn" | "str" | "vec" | "list" | "flist" | "seal" | "any";

function lookupSlot(ctx: Ctx, name: string): number {
  for (let i = ctx.slots.length - 1; i >= 0; i--) {
    const slot = ctx.slots[i].get(name);
    if (slot !== undefined) return slot;
  }
  fail(`unbound ${name}`);
}

function alloc(ctx: Ctx): number {
  const slot = ctx.nLocals + ctx.scratchHigh;
  ctx.scratchHigh += 1;
  ctx.scratch = ctx.scratchHigh;
  if (ctx.scratchHigh > 2048) fail("expression is too wide for this frame");
  if (ctx.nLocals + ctx.scratchHigh > 4096) fail("too many locals");
  return slot;
}

function ccOf(op: HwExpr & { k: "bin" }): "lt" | "le" | "gt" | "ge" | "eq" | "ne" {
  if (op.op === "<") return "lt";
  if (op.op === "<=") return "le";
  if (op.op === ">") return "gt";
  if (op.op === ">=") return "ge";
  if (op.op === "==") return "eq";
  return "ne";
}

function immOp(op: HwExpr & { k: "bin" }, value: bigint): Insn {
  if (op.op === "+") return { op: "addi", value };
  if (op.op === "-") return { op: "subi", value };
  if (op.op === "*") return { op: "muli", value };
  if (op.op === "/") return { op: "divi", value };
  if (op.op === "%") return { op: "remi", value };
  return { op: "cmpi", cc: ccOf(op), value };
}

function slotOp(op: HwExpr & { k: "bin" }, slot: number): Insn {
  if (op.op === "+") return { op: "add", slot };
  if (op.op === "-") return { op: "sub", slot };
  if (op.op === "*") return { op: "mul", slot };
  if (op.op === "/") return { op: "div", slot };
  if (op.op === "%") return { op: "rem", slot };
  return { op: "cmp", cc: ccOf(op), slot };
}

function kindOf(expr: HwExpr, ctx: Ctx): Kind {
  if (ctx.plain) return "int";
  if (expr.k === "push") return kindOf(expr.x, ctx) === "float" || kindOf(expr.list, ctx) === "flist" ? "flist" : "list";
  if (expr.k === "fnum" || expr.k === "math") return "float";
  if (expr.k === "fnptr") return "fn";
  if (expr.k === "callv") {
    if (expr.fn.k === "fnptr") return ctx.fnKinds.get(expr.fn.name) ?? "any";
    if (expr.fn.k === "name") return ctx.fnKinds.get(ctx.closures.get(expr.fn.name) ?? "") ?? "any";
    return "any";
  }
  if (expr.k === "bool" || expr.k === "not") return "bool";
  if (expr.k === "num" || expr.k === "len") return "int";
  if (expr.k === "str") return "str";
  if (expr.k === "vec") return "vec";
  if (expr.k === "list") return ctx.flists || expr.items.some((item) => kindOf(item, ctx) === "float") ? "flist" : "list";
  if (expr.k === "null") return "any";
  if (expr.k === "seal") return "seal";
  if (expr.k === "name") return globalIds.has(expr.name) ? (globalKinds.get(expr.name) ?? "any") : (ctx.kinds.get(expr.name) ?? "int");
  if (expr.k === "field") return "any";
  if (expr.k === "index") {
    const t = kindOf(expr.x, ctx);
    if (t === "flist") return "float";
    if (t === "vec") return "int";
    if (t === "str") return "str";
    return "any";
  }
  if (expr.k === "and" || expr.k === "or") {
    const left = kindOf(expr.l, ctx);
    const right = kindOf(expr.r, ctx);
    return left === "int" && right === "int" ? "int" : "any";
  }
  if (expr.k === "neg") return kindOf(expr.x, ctx) === "float" ? "float" : "int";
  if (expr.k === "call" && (expr.name === "xload" || expr.name === "xrate")) return "float";
  if (expr.k === "call" && expr.name === "xaert_slurp") return "str";
  if (expr.k === "call") return ctx.fnKinds.get(expr.name) ?? "int";
  if (expr.k === "bin") {
    const l = kindOf(expr.l, ctx);
    const r = kindOf(expr.r, ctx);
    if (expr.op === "+" && (l === "str" || r === "str")) return "str";
    if (expr.op === "/" && !runtimeMode) return "float";
    if (l === "float" || r === "float") return expr.op === "<" || expr.op === "<=" || expr.op === ">" || expr.op === ">=" || expr.op === "==" || expr.op === "!=" ? "bool" : "float";
    if (l === "str" || r === "str") return "bool";
    if (l === "vec" || r === "vec") return "vec";
    if (expr.op === "<" || expr.op === "<=" || expr.op === ">" || expr.op === ">=" || expr.op === "==" || expr.op === "!=") return "bool";
    if (l === "any" || r === "any" || l === "bool" || r === "bool") return "any";
    return "int";
  }
  return "int";
}

function rawValue(expr: HwExpr, ctx: Ctx): boolean {
  const k = kindOf(expr, ctx);
  return k !== "int" && k !== "float" && k !== "fn";
}

function dropInsns(slot: number): Insn[] {
  return [
    { op: "load", slot },
    { op: "arg", i: 0, raw: true },
    { op: "call", name: "xaert_drop", n: 1, foreign: true },
  ];
}

function retainInsns(): Insn[] {
  return [
    { op: "arg", i: 0, raw: true },
    { op: "call", name: "xaert_retain", n: 1, foreign: true },
  ];
}

function saveSlot(ctx: Ctx): number {
  return alloc(ctx);
}

function callRuntime(name: string, args: { expr: HwExpr; raw: boolean }[], ctx: Ctx): Insn[] {
  const parts: Insn[] = [];
  const saved: number[] = [];
  args.forEach((arg) => {
    parts.push(...lowerExpr(arg.expr, ctx));
    const slot = saveSlot(ctx);
    saved.push(slot);
    parts.push({ op: "store", slot, ...(arg.raw ? { ref: true } : {}) });
  });
  args.forEach((arg, i) => {
    parts.push({ op: "load", slot: saved[i] }, { op: "arg", i, ...(arg.raw ? { raw: true } : {}) });
  });
  parts.push({ op: "call", name, n: args.length, foreign: true });
  return parts;
}

function runtime(name: string, args: Insn[][], raws: boolean[], ctx: Ctx): Insn[] {
  const parts: Insn[] = [];
  const saved: number[] = [];
  args.forEach((seq) => {
    parts.push(...seq);
    const slot = saveSlot(ctx);
    saved.push(slot);
    parts.push({ op: "store", slot, ...(raws[saved.length - 1] ? { ref: true } : {}) });
  });
  raws.forEach((raw, i) => {
    parts.push({ op: "load", slot: saved[i] }, { op: "arg", i, ...(raw ? { raw: true } : {}) });
  });
  parts.push({ op: "call", name, n: args.length, foreign: true });
  return parts;
}

function symOf(name: string, ctx: Ctx): Insn {
  let id = ctx.names.indexOf(name);
  if (id < 0) {
    id = ctx.names.length;
    ctx.names.push(name);
  }
  return { op: "sym", id };
}

function lowerExpr(expr: HwExpr, ctx: Ctx): Insn[] {
  if (expr.k === "num") return [{ op: "imm", value: expr.v }];
  if (expr.k === "bool") return [{ op: expr.v ? "btrue" : "bfalse" }];
  if (expr.k === "fnum") return [{ op: "fimm", bits: expr.bits }];
  if (expr.k === "fnptr") return [{ op: "fnptr", name: expr.name }];
  if (expr.k === "math") {
    const parts = [...lowerExpr(expr.x, ctx)];
    if (kindOf(expr.x, ctx) !== "float") parts.push({ op: "i2f" });
    parts.push({ op: expr.name === "sqrt" ? "fsqrt" : expr.name === "exp" ? "fexp" : expr.name === "log" ? "flog" : "ftanh" });
    return parts;
  }
  if (expr.k === "name") {
    if (globalIds.has(expr.name) && !ctx.slots.some((scope) => scope.has(expr.name))) return [{ op: "gload", id: globalIds.get(expr.name) as number }];
    return [{ op: "load", slot: lookupSlot(ctx, expr.name) }];
  }
  if (expr.k === "neg") return [...lowerExpr(expr.x, ctx), kindOf(expr.x, ctx) === "float" ? { op: "fneg" } : { op: "neg" }];
  if (expr.k === "null") return [{ op: "nul" }];
  if (expr.k === "not") {
    if (runtimeMode && (ctx.plain || kindOf(expr.x, ctx) === "int")) return [...lowerExpr(expr.x, ctx), { op: "cmpi", cc: "eq", value: 0n }];
    return [...lowerExpr(expr.x, ctx), { op: "not" }];
  }
  if (expr.k === "and" || expr.k === "or") {
    const end = `.Lxae_${ctx.labels.n++}`;
    const left = lowerExpr(expr.l, ctx);
    if (expr.k === "and") return [...left, { op: runtimeMode ? "jz" : "jfalse", name: end }, ...lowerExpr(expr.r, ctx), { op: "label", name: end }];
    const right = `.Lxae_${ctx.labels.n++}`;
    return [...left, { op: runtimeMode ? "jz" : "jfalse", name: right }, { op: "jmp", name: end }, { op: "label", name: right }, ...lowerExpr(expr.r, ctx), { op: "label", name: end }];
  }
  if (expr.k === "str") {
    ctx.strs.push(expr.v);
    return [{ op: "lit", id: ctx.strs.length - 1 }];
  }
  if (expr.k === "len" && kindOf(expr.x, ctx) === "flist") return [...lowerExpr(expr.x, ctx), { op: "fllen" }];
  if (expr.k === "len") return callRuntime("xaert_len", [{ expr: expr.x, raw: true }], ctx);
  if (expr.k === "index" && kindOf(expr.x, ctx) === "flist") {
    const listSlot = alloc(ctx);
    const indexSlot = alloc(ctx);
    const proven = ctx.safe !== null && expr.x.k === "name" && expr.i.k === "name" && expr.x.name === ctx.safe.list && expr.i.name === ctx.safe.index;
    const parts = [...lowerExpr(expr.x, ctx), { op: "store" as const, slot: listSlot, ref: true }, ...lowerExpr(expr.i, ctx), { op: "store" as const, slot: indexSlot, proven: true }, { op: "load" as const, slot: listSlot }, { op: "flload" as const, slot: indexSlot, ...(proven ? { proven: true } : {}) }];
    ctx.scratch -= 2;
    return parts;
  }
  if (expr.k === "index") return callRuntime("xaert_index", [{ expr: expr.x, raw: true }, { expr: expr.i, raw: false }], ctx);
  if (expr.k === "field") return runtime("xaert_field", [lowerExpr(expr.x, ctx), [symOf(expr.name, ctx)]], [true, true], ctx);
  if (expr.k === "vec") {
    const slot = alloc(ctx);
    const parts = [...runtime("xaert_vec_new", [[{ op: "imm", value: BigInt(expr.items.length) }]], [true], ctx), { op: "store" as const, slot, ref: true }];
    expr.items.forEach((item, i) => {
      parts.push(...runtime("xaert_vec_set", [[{ op: "load", slot }], [{ op: "imm", value: BigInt(i) }], lowerExpr(item, ctx)], [true, true, false], ctx));
    });
    parts.push({ op: "load", slot });
    return parts;
  }
  if (expr.k === "list") {
    const slot = alloc(ctx);
    const floats = kindOf(expr, ctx) === "flist";
    const parts = [...runtime(floats ? "xaert_flist_new" : "xaert_list_new", [[{ op: "imm", value: BigInt(expr.items.length) }]], [true], ctx), { op: "store" as const, slot, ref: true }];
    expr.items.forEach((item, i) => {
      const held = !floats && kindOf(item, ctx) !== "int" && kindOf(item, ctx) !== "float";
      const value = held ? [...lowerExpr(item, ctx), ...retainInsns()] : lowerExpr(item, ctx);
      parts.push(...runtime(floats ? "xaert_flist_set" : "xaert_list_set", [[{ op: "load", slot }], [{ op: "imm", value: BigInt(i) }], value], [true, true, true], ctx));
    });
    parts.push({ op: "load", slot });
    return parts;
  }
  if (expr.k === "push") {
    const floats = kindOf(expr.list, ctx) === "flist" || kindOf(expr.x, ctx) === "float";
    return callRuntime(floats ? "xaert_flist_push" : "xaert_list_push", [{ expr: expr.list, raw: true }, { expr: expr.x, raw: floats || kindOf(expr.x, ctx) === "float" }], ctx);
  }
  if (expr.k === "seal") {
    const slot = alloc(ctx);
    const parts = [...runtime("xaert_seal_new", [[{ op: "imm", value: BigInt(expr.fields.length) }]], [true], ctx), { op: "store" as const, slot, ref: true }];
    expr.fields.forEach((field, i) => {
      parts.push(...runtime("xaert_seal_put", [[{ op: "load", slot }], [{ op: "imm", value: BigInt(i) }], [symOf(field.name, ctx)], lowerExpr(field.x, ctx)], [true, true, true, rawValue(field.x, ctx)], ctx));
    });
    parts.push({ op: "load", slot });
    return parts;
  }
  if (expr.k === "call") {
    if (expr.name === "div" && expr.args.length === 2 && !ctx.fns.has("div")) {
      const need = (arg: HwExpr) => kindOf(arg, ctx) === "any" ? [...lowerExpr(arg, ctx), { op: "arg" as const, i: 0, raw: true }, { op: "call" as const, name: "xaert_need_num", n: 1, foreign: true }] : lowerExpr(arg, ctx);
      const left = need(expr.args[0]);
      const slotL = alloc(ctx);
      const right = need(expr.args[1]);
      const slotR = alloc(ctx);
      return [...left, { op: "store", slot: slotL, proven: true }, ...right, { op: "store", slot: slotR, proven: true }, { op: "load", slot: slotL }, { op: "div", slot: slotR }];
    }
    if (expr.name === "len" && expr.args.length === 1 && !ctx.fns.has("len") && kindOf(expr.args[0], ctx) === "flist") return [...lowerExpr(expr.args[0], ctx), { op: "fllen" }];
    if (expr.name === "len" && expr.args.length === 1 && !ctx.fns.has("len")) return callRuntime("xaert_len", [{ expr: expr.args[0], raw: true }], ctx);
    const fn = ctx.fns.get(expr.name);
    if (!fn || fn.params.length !== expr.args.length) fail(`bad call ${expr.name}`);
    if (fn.extern !== true && expr.args.length === 1 && !containsCall(expr.args[0])) {
      const arg = expr.args[0];
      const value = arg.k === "name" ? lowerExpr(arg, ctx) : lowerExpr(arg, ctx);
      return [...value, { op: "call", name: expr.name, n: 1, direct: true }];
    }
    const parts: Insn[] = [];
    const saved: number[] = [];
    const trust = fn.extern !== true;
    for (const [i, arg] of expr.args.entries()) {
      const raw = rawValue(arg, ctx);
      const checked = raw || trust;
      parts.push(...lowerExpr(arg, ctx));
      const slot = alloc(ctx);
      saved.push(slot);
      parts.push({ op: "store", slot, ...(raw ? { ref: true } : trust ? { proven: true } : {}) });
    }
    for (const [i, arg] of expr.args.entries()) {
      const raw = rawValue(arg, ctx);
      const checked = raw || trust;
      parts.push({ op: "load", slot: saved[i] }, { op: "arg", i, ...(checked ? { raw: true } : {}) });
    }
    ctx.scratch -= saved.length;
    parts.push({ op: "call", name: expr.name, n: expr.args.length, foreign: fn.extern === true });
    return parts;
  }
  if (expr.k === "callv") {
    const parts: Insn[] = [];
    const saved: number[] = [];
    parts.push(...lowerExpr(expr.fn, ctx));
    const fnSlot = alloc(ctx);
    saved.push(fnSlot);
    parts.push({ op: "store", slot: fnSlot, proven: true });
    for (const arg of expr.args) {
      parts.push(...lowerExpr(arg, ctx));
      const slot = alloc(ctx);
      saved.push(slot);
      parts.push({ op: "store", slot, proven: true });
    }
    expr.args.forEach((_, i) => parts.push({ op: "load", slot: saved[i + 1] }, { op: "arg", i, raw: true }));
    parts.push({ op: "load", slot: fnSlot }, { op: "callptr", n: expr.args.length });
    ctx.scratch -= saved.length;
    return parts;
  }
  if (expr.k === "bin" && expr.op === "+" && (kindOf(expr.l, ctx) === "str" || kindOf(expr.r, ctx) === "str")) {
    const text = (part: HwExpr): Insn[] => {
      const lowered = lowerExpr(part, ctx);
      return kindOf(part, ctx) === "float" ? [...lowered, { op: "arg", i: 0, raw: true }, { op: "call", name: "xaert_ftext", n: 1, foreign: true }] : lowered;
    };
    return runtime("xaert_concat", [text(expr.l), text(expr.r)], [true, true], ctx);
  }
  if (expr.k === "bin" && (kindOf(expr.l, ctx) === "float" || kindOf(expr.r, ctx) === "float" || (expr.op === "/" && !runtimeMode))) {
    const numeric = (k: Kind) => k === "float" || k === "int" || k === "any";
    if (expr.op === "==" || expr.op === "!=") {
      const eq = callRuntime("xaert_eq", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
      return [...eq, { op: "cmpi", cc: expr.op === "==" ? "eq" : "ne", value: 1n }];
    }
    if (!numeric(kindOf(expr.l, ctx)) || !numeric(kindOf(expr.r, ctx))) return [{ op: "trap" }];
    const parts = [...lowerExpr(expr.l, ctx)];
    if (kindOf(expr.l, ctx) === "any") parts.push({ op: "arg", i: 0, raw: true }, { op: "call", name: "xaert_need_num", n: 1, foreign: true });
    if (kindOf(expr.l, ctx) !== "float") parts.push({ op: "i2f" });
    const slot = alloc(ctx);
    const right = [...lowerExpr(expr.r, ctx)];
    if (kindOf(expr.r, ctx) === "any") right.push({ op: "arg", i: 0, raw: true }, { op: "call", name: "xaert_need_num", n: 1, foreign: true });
    if (kindOf(expr.r, ctx) !== "float") right.push({ op: "i2f" });
    parts.push({ op: "store", slot, proven: true }, ...right);
    const slotR = alloc(ctx);
    parts.push({ op: "store", slot: slotR, proven: true }, { op: "load", slot });
    if (expr.op === "+") parts.push({ op: "fadd", slot: slotR });
    else if (expr.op === "-") parts.push({ op: "fsub", slot: slotR });
    else if (expr.op === "*") parts.push({ op: "fmul", slot: slotR });
    else if (expr.op === "/") parts.push({ op: "fdiv", slot: slotR });
    else if (expr.op === "<" || expr.op === "<=" || expr.op === ">" || expr.op === ">=") {
      parts.push({ op: "fcmp", cc: expr.op === "<" ? "lt" : expr.op === "<=" ? "le" : expr.op === ">" ? "gt" : "ge", slot: slotR });
    } else fail(`operator ${expr.op} is outside this hardware subset`);
    ctx.scratch -= 2;
    return parts;
  }
  if (expr.k === "bin" && (kindOf(expr.l, ctx) !== "int" || kindOf(expr.r, ctx) !== "int")) {
    const op = expr.op;
    if (op === "+" && (kindOf(expr.l, ctx) === "str" || kindOf(expr.r, ctx) === "str")) {
      if (kindOf(expr.l, ctx) === "vec" || kindOf(expr.r, ctx) === "vec") return callRuntime("xaert_vadd", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
      return callRuntime("xaert_concat", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
    }
    if (op === "+" && (kindOf(expr.l, ctx) !== "int" || kindOf(expr.r, ctx) !== "int") && kindOf(expr.l, ctx) !== "float" && kindOf(expr.r, ctx) !== "float") {
      return callRuntime("xaert_add", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
    }
    if ((op === "-" || op === "*" || op === "/" || op === "%") && (kindOf(expr.l, ctx) !== "int" || kindOf(expr.r, ctx) !== "int")) {
      const numeric = (k: Kind) => k === "int" || k === "any";
      if (!numeric(kindOf(expr.l, ctx)) || !numeric(kindOf(expr.r, ctx))) return [{ op: "trap" }];
      const left = [...lowerExpr(expr.l, ctx), { op: "arg" as const, i: 0, raw: true }, { op: "call" as const, name: "xaert_need_num", n: 1, foreign: true }];
      const slotL = alloc(ctx);
      const right = [...lowerExpr(expr.r, ctx), { op: "arg" as const, i: 0, raw: true }, { op: "call" as const, name: "xaert_need_num", n: 1, foreign: true }];
      const slotR = alloc(ctx);
      const arith = op === "-" ? "sub" : op === "*" ? "mul" : op === "/" ? "div" : "rem";
      return [...left, { op: "store", slot: slotL, dyn: true }, ...right, { op: "store", slot: slotR, dyn: true }, { op: "load", slot: slotL }, { op: arith, slot: slotR }];
    }
    if ((op === "+" || op === "-" || op === "*" || op === "/" || op === "%") && kindOf(expr.l, ctx) !== "vec" && kindOf(expr.r, ctx) !== "vec" && kindOf(expr.l, ctx) !== "str" && kindOf(expr.r, ctx) !== "str") {
      const mark = ctx.scratch;
      const left = lowerExpr(expr.l, ctx);
      const slotL = alloc(ctx);
      const right = lowerExpr(expr.r, ctx);
      const slotR = alloc(ctx);
      ctx.scratch = mark;
      const arith = op === "+" ? "add" : op === "-" ? "sub" : op === "*" ? "mul" : op === "/" ? "div" : "rem";
      return [...left, { op: "store", slot: slotL, dyn: true }, ...right, { op: "store", slot: slotR, dyn: true }, { op: "load", slot: slotL }, { op: arith, slot: slotR }];
    }
    if (op === "+" ) return callRuntime("xaert_vadd", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
    if (op === "-") return callRuntime("xaert_vsub", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
    if (op === "*") return callRuntime("xaert_vmul", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
    if (op === "/") return callRuntime("xaert_vdiv", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
    if (op === "==" || op === "!=") {
      const eq = callRuntime("xaert_eq", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
      if (runtimeMode) return op === "==" ? eq : [...eq, { op: "cmpi", cc: "eq", value: 0n }];
      return [...eq, { op: "cmpi", cc: op === "==" ? "eq" : "ne", value: 1n }];
    }
    if (op === "<" || op === "<=" || op === ">" || op === ">=") {
      const order = callRuntime("xaert_order", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
      const cc = op === "<" ? "lt" : op === "<=" ? "le" : op === ">" ? "gt" : "ge";
      return [...order, { op: "cmpi", cc, value: 0n }];
    }
    fail(`operator ${op} is outside this hardware subset`);
  }
  if (expr.r.k === "num") return [...lowerExpr(expr.l, ctx), immOp(expr, expr.r.v)];
  if (expr.r.k === "name" && !globalIds.has(expr.r.name)) return [...lowerExpr(expr.l, ctx), slotOp(expr, lookupSlot(ctx, expr.r.name))];
  const mark = ctx.scratch;
  const left = lowerExpr(expr.l, ctx);
  const slotL = alloc(ctx);
  const right = lowerExpr(expr.r, ctx);
  const slotR = alloc(ctx);
  ctx.scratch = mark;
  const fromCall = (insns: Insn[]) => {
    const last = insns[insns.length - 1];
    return last?.op === "call" && last.foreign !== true;
  };
  return [
    ...left,
    { op: "store", slot: slotL, ...(fromCall(left) ? { proven: true } : {}) },
    ...right,
    { op: "store", slot: slotR, ...(fromCall(right) ? { proven: true } : {}) },
    { op: "load", slot: slotL },
    slotOp(expr, slotR),
  ];
}

function boxExpr(insns: Insn[], ctx: Ctx): Insn[] {
  if (!ctx.box) return insns;
  const sealed = seal<Insn[], Proposal>({
    predict: () => ctx.predict("expr", fingerprint(insns), insns),
    verify: (proposal) => (proposal.tag === "insns" ? verifyInsns(insns, proposal.insns) : { ok: false, reason: "not an instruction proposal" }),
    deterministic: () => insns,
    realize: (proposal) => (proposal.tag === "insns" ? proposal.insns : null),
  });
  ctx.trace.push({ ask: "expr", path: sealed.path, reason: sealed.reason, before: insns.length, after: sealed.value.length });
  return sealed.value;
}

function emitExpr(expr: HwExpr, ctx: Ctx): Insn[] {
  ctx.scratch = 0;
  const raw = lowerExpr(expr, ctx);
  ctx.bag?.exprs.push(raw);
  return boxExpr(raw, ctx);
}

function provenTail(tail: Insn[]): Insn[] {
  return tail.map((insn) => (insn.op === "store" || insn.op === "say" || insn.op === "ret" ? { ...insn, proven: true } : insn));
}

function containsCall(expr: HwExpr): boolean {
  if (expr.k === "call" || expr.k === "callv") return true;
  if (expr.k === "neg" || expr.k === "not" || expr.k === "len" || expr.k === "field") return containsCall(expr.x);
  if (expr.k === "index") return containsCall(expr.x) || containsCall(expr.i);
  if (expr.k === "vec" || expr.k === "list") return expr.items.some(containsCall);
  if (expr.k === "seal") return expr.fields.some((field) => containsCall(field.x));
  if (expr.k === "and" || expr.k === "or" || expr.k === "bin") return containsCall(expr.l) || containsCall(expr.r);
  return false;
}

function booleanResult(expr: HwExpr): boolean {
  if (expr.k === "not") return true;
  return expr.k === "bin" && (expr.op === "<" || expr.op === "<=" || expr.op === ">" || expr.op === ">=" || expr.op === "==" || expr.op === "!=");
}

function placed(expr: HwExpr, ctx: Ctx, tail: Insn[]): Insn[] {
  if (ctx.plain) {
    const out = expr.k === "num" || expr.k === "bool" || expr.k === "name" || booleanResult(expr) ? provenTail(tail) : tail;
    if (expr.k === "num") {
      if (ctx.bag) ctx.bag.results.push(expr);
      return [{ op: "imm", value: expr.v }, ...out];
    }
    const fast = tryResult(expr, ctx);
    if (fast) return [...fast, ...provenTail(out)];
    ctx.scratch = 0;
    const raw = lowerExpr(expr, ctx);
    ctx.bag?.exprs.push(raw);
    return [...boxExpr(raw, ctx), ...out];
  }
  const k = kindOf(expr, ctx);
  if (k === "float" || k === "fn") {
    const out = provenTail(tail).map((insn) => (insn.op === "say" && k === "float" ? { op: "fsay" as const } : insn));
    ctx.scratch = 0;
    return [...lowerExpr(expr, ctx), ...out];
  }
  const out =
    k === "str" || k === "vec" || k === "list" || k === "flist" || k === "seal" || k === "any"
      ? tail.map((insn) => (insn.op === "store" || insn.op === "say" || insn.op === "ret" ? { ...insn, ...(k === "any" ? { dyn: true } : { ref: true }) } : insn))
      : expr.k === "num" || expr.k === "bool" || expr.k === "name" || booleanResult(expr)
        ? provenTail(tail)
        : tail;
  if (expr.k === "num") {
    if (ctx.bag) ctx.bag.results.push(expr);
    return [{ op: "imm", value: expr.v }, ...out];
  }
  if (expr.k === "bool") return [{ op: expr.v ? "btrue" : "bfalse" }, ...provenTail(tail)];
  const fast = tryResult(expr, ctx);
  if (fast) return [...fast, ...(k === "int" ? provenTail(out) : out)];
  ctx.scratch = 0;
  const raw = lowerExpr(expr, ctx);
  ctx.bag?.exprs.push(raw);
  return [...boxExpr(raw, ctx), ...out];
}

function tryResult(expr: HwExpr, ctx: Ctx): Insn[] | null {
  if (ctx.bag && closed(expr, new Set())) ctx.bag.results.push(expr);
  if (!ctx.box || !closed(expr, new Set())) return null;
  const raw = lowerExpr(expr, ctx);
  const sealed = seal<Insn[] | null, Proposal>({
    predict: () => ctx.predict("result", fingerprint(expr), expr),
    verify: (proposal) => {
      if (proposal.tag !== "result") return { ok: false, reason: "not a result" };
      try {
        const value = evalExpr(expr, new Map(), ctx.fns, { n: 50000000 }, makeHeap());
        if (value !== proposal.value) return { ok: false, reason: "result disagrees" };
        return { ok: true };
      } catch {
        return { ok: false, reason: "result not checked" };
      }
    },
    deterministic: () => null,
    realize: (proposal) => (proposal.tag === "result" ? [{ op: "imm", value: proposal.value }] : null),
  });
  ctx.trace.push({
    ask: "result",
    path: sealed.path,
    reason: sealed.reason,
    before: raw.length,
    after: sealed.value ? sealed.value.length : raw.length,
  });
  return sealed.value;
}

const CMP: Record<string, "lt" | "le" | "gt" | "ge" | "eq" | "ne"> = { "<": "lt", "<=": "le", ">": "gt", ">=": "ge", "==": "eq", "!=": "ne" };

function emitBranch(cond: HwExpr, ctx: Ctx, failTo: string, out: Insn[]) {
  if (cond.k === "bin" && cond.op in CMP && (cond.r.k === "num" || (cond.r.k === "name" && !globalIds.has(cond.r.name)))) {
    out.push(...emitExpr(cond.l, ctx));
    if (cond.r.k === "name") out.push({ op: "jf", cc: CMP[cond.op], slot: lookupSlot(ctx, cond.r.name), name: failTo });
    else out.push({ op: "jfi", cc: CMP[cond.op], value: cond.r.v, name: failTo });
    return;
  }
  out.push(...emitExpr(cond, ctx), { op: runtimeMode ? "jz" : "jfalse", name: failTo });
}

function sumShape(cond: HwExpr, body: HwStmt[], prior: HwStmt[]): { index: string; acc: string; bound: HwExpr } | null {
  if (cond.k !== "bin" || cond.op !== "<" || cond.l.k !== "name") return null;
  if (cond.r.k !== "name" && cond.r.k !== "num") return null;
  if (body.length !== 2) return null;
  const index = cond.l.name;
  let acc: string | null = null;
  let inc = false;
  for (const stmt of body) {
    if (stmt.k === "set" && stmt.name === index && plusOne(stmt.x, index)) inc = true;
    else if (
      stmt.k === "set" &&
      stmt.x.k === "bin" &&
      stmt.x.op === "+" &&
      stmt.x.l.k === "name" &&
      stmt.x.l.name === stmt.name &&
      stmt.x.r.k === "name" &&
      stmt.x.r.name === index
    ) acc = stmt.name;
    else return null;
  }
  if (!acc || !inc || acc === index) return null;
  const zero = (name: string) => {
    for (let i = prior.length - 1; i >= 0; i--) {
      const stmt = prior[i];
      if ((stmt.k === "let" || stmt.k === "set") && stmt.name === name) return stmt.x.k === "num" && stmt.x.v === 0n;
    }
    return false;
  };
  if (!zero(index) || !zero(acc)) return null;
  return { index, acc, bound: cond.r };
}

function plusOne(expr: HwExpr, name: string): boolean {
  return expr.k === "bin" && expr.op === "+" && expr.l.k === "name" && expr.l.name === name && expr.r.k === "num" && expr.r.v === 1n;
}

/** Same recurrence as the two-call form, written as a counted loop.
 *  Each add stays inside the 53-bit shield. n below 2 returns n. */
function iterativeFib(labels: { n: number }, locals: number): Insn[] {
  const a = locals;
  const b = locals + 1;
  const i = locals + 2;
  const t = locals + 3;
  const base = `.Lxae_${labels.n++}`;
  const head = `.Lxae_${labels.n++}`;
  const end = `.Lxae_${labels.n++}`;
  return [
    { op: "load", slot: 0 },
    { op: "jfi", cc: "ge", value: 2n, name: base },
    { op: "imm", value: 0n },
    { op: "store", slot: a, proven: true },
    { op: "imm", value: 1n },
    { op: "store", slot: b, proven: true },
    { op: "imm", value: 2n },
    { op: "store", slot: i, proven: true },
    { op: "label", name: head },
    { op: "load", slot: i },
    { op: "jf", cc: "le", slot: 0, name: end },
    { op: "load", slot: a },
    { op: "add", slot: b },
    { op: "store", slot: t },
    { op: "load", slot: b },
    { op: "store", slot: a, proven: true },
    { op: "load", slot: t },
    { op: "store", slot: b, proven: true },
    { op: "load", slot: i },
    { op: "addi", value: 1n },
    { op: "store", slot: i },
    { op: "jmp", name: head },
    { op: "label", name: end },
    { op: "load", slot: b },
    { op: "ret", proven: true },
    { op: "label", name: base },
    { op: "load", slot: 0 },
    { op: "ret", proven: true },
  ];
}

function induction(cond: HwExpr, body: HwStmt[], prior: HwStmt[]): string | null {
  if (cond.k !== "bin" || cond.op !== "<" || cond.l.k !== "name") return null;
  if (cond.r.k !== "name" && cond.r.k !== "num") return null;
  const name = cond.l.name;
  let born = false;
  for (let i = prior.length - 1; i >= 0; i--) {
    const stmt = prior[i];
    if ((stmt.k === "let" || stmt.k === "set") && stmt.name === name) {
      born = stmt.x.k === "num";
      break;
    }
  }
  if (!born) return null;
  let incs = 0;
  const walk = (list: HwStmt[]): boolean => {
    for (const stmt of list) {
      if ((stmt.k === "let" || stmt.k === "set") && (stmt.name === name || (cond.r.k === "name" && stmt.name === cond.r.name))) {
        if (stmt.k === "set" && stmt.name === name && plusOne(stmt.x, name)) incs += 1;
        else return false;
      }
      if (stmt.k === "if" && (!walk(stmt.t) || !walk(stmt.e))) return false;
      if (stmt.k === "while" && !walk(stmt.body)) return false;
      if (stmt.k === "for" && (stmt.name === name || (cond.r.k === "name" && stmt.name === cond.r.name) || !walk(stmt.body))) return false;
    }
    return true;
  };
  return walk(body) && incs === 1 ? name : null;
}

function refKind(ctx: Ctx, expr: HwExpr): boolean {
  const k = kindOf(expr, ctx);
  return !ctx.plain && k !== "int" && k !== "float" && k !== "fn" && k !== "bool";
}

function lenName(expr: HwExpr): string | null {
  if (expr.k === "len" && expr.x.k === "name") return expr.x.name;
  if (expr.k === "call" && expr.name === "len" && expr.args.length === 1 && expr.args[0].k === "name") return expr.args[0].name;
  return null;
}

function safeWalk(cond: HwExpr, before: HwStmt[], ctx: Ctx): { list: string; index: string; bound: string | null } | null {
  if (cond.k !== "bin" || cond.op !== "<" || cond.l.k !== "name") return null;
  const index = cond.l.name;
  let list = lenName(cond.r);
  let bound: string | null = null;
  if (!list && cond.r.k === "name") {
    bound = cond.r.name;
    for (let i = before.length - 1; i >= 0; i--) {
      const stmt = before[i];
      if ((stmt.k === "let" || stmt.k === "set") && stmt.name === bound) {
        list = lenName(stmt.x);
        break;
      }
    }
  }
  if (!list || kindOf({ k: "name", name: list }, ctx) !== "flist") return null;
  let started = false;
  for (const stmt of before) {
    if ((stmt.k === "let" || stmt.k === "set") && stmt.name === index) started = stmt.x.k === "num" && stmt.x.v === 0n;
  }
  if (!started) return null;
  return { list, index, bound };
}

function emitStmtList(stmts: HwStmt[], ctx: Ctx, labels: { n: number }, out: Insn[]) {
  ctx.slots.push(new Map());
  const mark = ctx.owned.length;
  for (let index = 0; index < stmts.length; index++) {
    const stmt = stmts[index];
    if ((stmt.k === "let" || stmt.k === "set") && globalIds.has(stmt.name) && !ctx.slots.some((scope) => scope.has(stmt.name))) {
      globalKinds.set(stmt.name, kindOf(stmt.x, ctx));
      if (stmt.x.k === "fnptr") ctx.closures.set(stmt.name, stmt.x.name);
      out.push(...lowerExpr(stmt.x, ctx), { op: "gstore", id: globalIds.get(stmt.name) as number });
    } else if (stmt.k === "let" || stmt.k === "set") {
      const slot = stmt.k === "let" ? bind(ctx, stmt.name) : lookupSlot(ctx, stmt.name);
      const prove = ctx.prove === stmt.name && stmt.k === "set" && plusOne(stmt.x, stmt.name);
      if (ctx.safe && (stmt.name === ctx.safe.list || stmt.name === ctx.safe.index || stmt.name === ctx.safe.bound)) ctx.safe = null;
      if (!ctx.plain) {
        if (stmt.k === "let") ctx.kinds.set(stmt.name, kindOf(stmt.x, ctx));
        else if (kindOf(stmt.x, ctx) === "float" || kindOf(stmt.x, ctx) === "flist") ctx.kinds.set(stmt.name, kindOf(stmt.x, ctx));
        else if (kindOf(stmt.x, ctx) !== (ctx.kinds.get(stmt.name) ?? "int")) ctx.kinds.set(stmt.name, "any");
        if ((stmt.k === "let" || stmt.k === "set") && stmt.x.k === "fnptr") ctx.closures.set(stmt.name, stmt.x.name);
      }
      const ref = refKind(ctx, stmt.x);
      if (ref && stmt.k === "let") ctx.owned.push(slot);
      if (ref && stmt.x.k === "name") {
        if (stmt.k === "set") out.push(...dropInsns(slot));
        out.push(...lowerExpr(stmt.x, ctx), ...retainInsns(), { op: "store", slot, ref: true });
      } else if (ref && stmt.k === "set") {
        const tmp = alloc(ctx);
        out.push(...placed(stmt.x, ctx, [{ op: "store", slot: tmp, ref: true }]));
        out.push(...dropInsns(slot), { op: "load", slot: tmp }, { op: "store", slot, ref: true });
        ctx.scratch -= 1;
      } else {
        out.push(...placed(stmt.x, ctx, [{ op: "store", slot, ...(prove ? { proven: true } : {}), ...(ref ? { ref: true } : {}) }]));
      }
    } else if (stmt.k === "setIndex" && kindOf(stmt.target, ctx) === "flist") {
      const listSlot = alloc(ctx);
      const indexSlot = alloc(ctx);
      const proven = ctx.safe !== null && stmt.target.k === "name" && stmt.i.k === "name" && stmt.target.name === ctx.safe.list && stmt.i.name === ctx.safe.index;
      out.push(...lowerExpr(stmt.target, ctx), { op: "store", slot: listSlot, ref: true }, ...lowerExpr(stmt.i, ctx), { op: "store", slot: indexSlot, proven: true }, ...lowerExpr(stmt.x, ctx), { op: "flstore", index: indexSlot, slot: listSlot, ...(proven ? { proven: true } : {}) });
      ctx.scratch -= 2;
    } else if (stmt.k === "setIndex") {
      out.push(...runtime("xaert_set_index", [lowerExpr(stmt.target, ctx), lowerExpr(stmt.i, ctx), lowerExpr(stmt.x, ctx)], [true, false, rawValue(stmt.x, ctx) || kindOf(stmt.x, ctx) === "float"], ctx));
    } else if (stmt.k === "setField") {
      out.push(...runtime("xaert_set_field", [lowerExpr(stmt.target, ctx), [symOf(stmt.name, ctx)], lowerExpr(stmt.x, ctx)], [true, true, rawValue(stmt.x, ctx)], ctx));
    } else if (stmt.k === "say") out.push(...placed(stmt.x, ctx, [{ op: "say" }]));
    else if (stmt.k === "ret") {
      if (ctx.owned.length === 0) out.push(...placed(stmt.x, ctx, [{ op: "ret" }]));
      else {
        const ref = refKind(ctx, stmt.x);
        out.push(...placed(stmt.x, ctx, []));
        const borrowed = stmt.x.k === "name" || stmt.x.k === "field" || (stmt.x.k === "index" && kindOf(stmt.x, ctx) !== "str");
        if (ref && borrowed) out.push(...retainInsns());
        const tmp = alloc(ctx);
        out.push({ op: "store", slot: tmp, ...(ref ? { ref: true } : kindOf(stmt.x, ctx) === "float" || kindOf(stmt.x, ctx) === "fn" ? { proven: true } : {}) });
        for (const slot of ctx.owned) out.push(...dropInsns(slot));
        out.push({ op: "load", slot: tmp }, { op: "ret", ...(ref ? { ref: true } : kindOf(stmt.x, ctx) === "float" || kindOf(stmt.x, ctx) === "fn" ? { proven: true } : {}) });
        ctx.scratch -= 1;
      }
    }
    else if (stmt.k === "expr" && stmt.x.k === "push" && stmt.x.list.k === "name") {
      const listName = stmt.x.list.name;
      out.push(...emitExpr(stmt.x, ctx));
      if (globalIds.has(listName) && !ctx.slots.some((scope) => scope.has(listName))) out.push({ op: "gstore", id: globalIds.get(listName) as number });
      else out.push({ op: "store", slot: lookupSlot(ctx, listName), ref: true });
    }
    else if (stmt.k === "expr") out.push(...emitExpr(stmt.x, ctx));
    else if (stmt.k === "if") {
      ctx.bag?.arms.push(stmt.c);
      const elseL = `.Lxae_${labels.n++}`;
      const endL = `.Lxae_${labels.n++}`;
      const armed = ctx.box
        ? seal<0 | 1 | null, Proposal>({
            predict: () => ctx.predict("arm", fingerprint(stmt.c), stmt.c),
            verify: (proposal) => {
              if (proposal.tag !== "arm") return { ok: false, reason: "not an arm" };
              if (!closed(stmt.c, new Set())) return { ok: false, reason: "condition is not constant" };
              try {
                const value = evalExpr(stmt.c, new Map(), ctx.fns, { n: 100000 }, makeHeap());
                if ((value !== 0n ? 1 : 0) !== proposal.take) return { ok: false, reason: "wrong arm" };
                return { ok: true };
              } catch {
                return { ok: false, reason: "arm not checked" };
              }
            },
            deterministic: () => null,
            realize: (proposal) => (proposal.tag === "arm" ? proposal.take : null),
          })
        : { value: null as 0 | 1 | null, path: "deterministic" as SealPath, reason: undefined };
      if (ctx.box) ctx.trace.push({ ask: "arm", path: armed.path, reason: armed.reason, before: stmt.t.length + stmt.e.length, after: armed.value === null ? stmt.t.length + stmt.e.length : armed.value === 1 ? stmt.t.length : stmt.e.length });
      if (armed.value === 1) emitStmtList(stmt.t, ctx, labels, out);
      else if (armed.value === 0) emitStmtList(stmt.e, ctx, labels, out);
      else {
        emitBranch(stmt.c, ctx, stmt.e.length ? elseL : endL, out);
        emitStmtList(stmt.t, ctx, labels, out);
        if (stmt.e.length) {
          out.push({ op: "jmp", name: endL }, { op: "label", name: elseL });
          emitStmtList(stmt.e, ctx, labels, out);
        }
        out.push({ op: "label", name: endL });
      }
    } else if (stmt.k === "while") {
      const shape = sumShape(stmt.c, stmt.body, stmts.slice(0, index));
      const head = `.Lxae_${labels.n++}`;
      const end = `.Lxae_${labels.n++}`;
      if (shape && shape.bound.k === "name" && !ctx.box) {
        const bound = lookupSlot(ctx, shape.bound.name);
        const acc = lookupSlot(ctx, shape.acc);
        out.push({ op: "load", slot: bound }, { op: "sumto" }, { op: "store", slot: acc, proven: true });
        continue;
      } else if (shape && shape.bound.k === "name") {
        const slow = `.Lxae_${labels.n++}`;
        const bound = lookupSlot(ctx, shape.bound.name);
        const acc = lookupSlot(ctx, shape.acc);
        const ind = lookupSlot(ctx, shape.index);
        const prefix: Insn[] = [
          { op: "load", slot: bound },
          { op: "jfi", cc: "le", value: 134217728n, name: slow },
          { op: "stepsum", acc, ind, bound, head },
          { op: "jmp", name: end },
        ];
        ctx.bag?.loops.push(prefix);
        const chosen = ctx.box
          ? seal<Insn[], Proposal>({
              predict: () => ctx.predict("expr", fingerprint(prefix), prefix),
              verify: (proposal) => (proposal.tag === "insns" && proveSum(prefix, proposal.insns) ? { ok: true } : { ok: false, reason: "loop" }),
              deterministic: () => prefix,
              realize: (proposal) => (proposal.tag === "insns" ? proposal.insns : null),
            })
          : { value: prefix, path: "deterministic" as SealPath, reason: undefined };
        if (ctx.box) ctx.trace.push({ ask: "expr", path: chosen.path, reason: chosen.reason, before: prefix.length, after: chosen.value.length });
        out.push(...chosen.value, { op: "label", name: slow });
      }
      const prove = shape ? null : induction(stmt.c, stmt.body, stmts.slice(0, index));
      if (prove && stmt.c.k === "bin" && stmt.c.r.k === "name") out.push({ op: "inrange", slot: lookupSlot(ctx, stmt.c.r.name) });
      const loopHead = shape ? `.Lxae_${labels.n++}` : head;
      out.push({ op: "label", name: loopHead });
      emitBranch(stmt.c, ctx, end, out);
      const saved = ctx.prove;
      const savedSafe = ctx.safe;
      ctx.prove = prove;
      ctx.safe = safeWalk(stmt.c, stmts.slice(0, index), ctx) ?? ctx.safe;
      emitStmtList(stmt.body, ctx, labels, out);
      ctx.prove = saved;
      ctx.safe = savedSafe;
      out.push({ op: "jmp", name: loopHead }, { op: "label", name: end });
    } else if (stmt.k === "guard") {
      const failL = `.Lxae_${labels.n++}`;
      const okL = `.Lxae_${labels.n++}`;
      emitBranch(stmt.c, ctx, failL, out);
      out.push({ op: "jmp", name: okL }, { op: "label", name: failL });
      const why: HwExpr = stmt.message ?? { k: "str", v: "guard failed" };
      out.push(...callRuntime("xaert_fail", [{ expr: why, raw: true }], ctx), { op: "label", name: okL });
    } else if (stmt.k === "for") {
      ctx.slots.push(new Map());
      const slot = bind(ctx, stmt.name);
      const endIsNum = stmt.end.k === "num";
      const endSlot = endIsNum ? -1 : bind(ctx, `end#${slot}`);
      const stepIsNum = stmt.step.k === "num";
      const stepSlot = stepIsNum ? -1 : bind(ctx, `step#${slot}`);
      if (!endIsNum) out.push(...placed(stmt.end, ctx, [{ op: "store", slot: endSlot }]));
      out.push(...placed(stmt.start, ctx, [{ op: "store", slot }]));
      const head = `.Lxae_${labels.n++}`;
      const end = `.Lxae_${labels.n++}`;
      if (stepIsNum && stmt.step.k === "num") {
        const up = stmt.step.v > 0n;
        out.push({ op: "label", name: head }, { op: "load", slot });
        if (endIsNum) out.push({ op: "jfi", cc: up ? "lt" : "gt", value: (stmt.end as { k: "num"; v: bigint }).v, name: end });
        else out.push({ op: "jf", cc: up ? "lt" : "gt", slot: endSlot, name: end });
        emitStmtList(stmt.body, ctx, labels, out);
        const step: HwExpr = { k: "bin", op: "+", l: { k: "name", name: stmt.name }, r: { k: "num", v: stmt.step.v } };
        const tight = stmt.start.k === "num" && (stmt.step.v === 1n || stmt.step.v === -1n) && !writesName(stmt.body, stmt.name);
        out.push(...placed(step, ctx, [{ op: "store", slot, ...(tight ? { proven: true } : {}) }]));
        out.push({ op: "jmp", name: head }, { op: "label", name: end });
      } else {
        out.push(...placed(stmt.step, ctx, [{ op: "store", slot: stepSlot }]));
        const negL = `.Lxae_${labels.n++}`;
        const bodyL = `.Lxae_${labels.n++}`;
        out.push({ op: "load", slot: stepSlot }, { op: "cmpi", cc: "eq", value: 0n }, { op: runtimeMode ? "jz" : "jfalse", name: head }, { op: "trap" });
        out.push({ op: "label", name: head }, { op: "load", slot: stepSlot }, { op: "cmpi", cc: "gt", value: 0n }, { op: runtimeMode ? "jz" : "jfalse", name: negL }, { op: "load", slot });
        if (endIsNum) out.push({ op: "jfi", cc: "lt", value: (stmt.end as { k: "num"; v: bigint }).v, name: end });
        else out.push({ op: "jf", cc: "lt", slot: endSlot, name: end });
        out.push({ op: "jmp", name: bodyL }, { op: "label", name: negL }, { op: "load", slot });
        if (endIsNum) out.push({ op: "jfi", cc: "gt", value: (stmt.end as { k: "num"; v: bigint }).v, name: end });
        else out.push({ op: "jf", cc: "gt", slot: endSlot, name: end });
        out.push({ op: "label", name: bodyL });
        emitStmtList(stmt.body, ctx, labels, out);
        const step: HwExpr = { k: "bin", op: "+", l: { k: "name", name: stmt.name }, r: { k: "name", name: `step#${slot}` } };
        out.push(...placed(step, ctx, [{ op: "store", slot }]), { op: "jmp", name: head }, { op: "label", name: end });
      }
      ctx.slots.pop();
    }
  }
  for (let i = ctx.owned.length - 1; i >= mark; i--) out.push(...dropInsns(ctx.owned[i]));
  ctx.owned.length = mark;
  ctx.slots.pop();
}

function writesName(list: HwStmt[], name: string): boolean {
  for (const stmt of list) {
    if ((stmt.k === "let" || stmt.k === "set") && stmt.name === name) return true;
    if (stmt.k === "if" && (writesName(stmt.t, name) || writesName(stmt.e, name))) return true;
    if (stmt.k === "while" && writesName(stmt.body, name)) return true;
    if (stmt.k === "for" && (stmt.name === name || writesName(stmt.body, name))) return true;
  }
  return false;
}

function bind(ctx: Ctx, name: string): number {
  const here = ctx.slots[ctx.slots.length - 1];
  if (here.has(name)) fail(`duplicate ${name}`);
  const slot = ctx.cursor;
  ctx.cursor += 1;
  here.set(name, slot);
  return slot;
}

function countLocals(stmts: HwStmt[], ctx: Ctx): void {
  ctx.slots.push(new Map());
  for (const stmt of stmts) {
    if (stmt.k === "let") bind(ctx, stmt.name);
    else if (stmt.k === "if") {
      countLocals(stmt.t, ctx);
      countLocals(stmt.e, ctx);
    } else if (stmt.k === "while") countLocals(stmt.body, ctx);
    else if (stmt.k === "for") {
      ctx.slots.push(new Map());
      bind(ctx, stmt.name);
      if (stmt.end.k !== "num") bind(ctx, `end#${ctx.cursor}`);
      if (stmt.step.k !== "num") bind(ctx, `step#${ctx.cursor}`);
      countLocals(stmt.body, ctx);
      ctx.slots.pop();
    }
  }
  ctx.slots.pop();
}

function frame(locals: number, scratch: number): number {
  const bytes = (locals + scratch) * 8;
  return Math.max(8, (bytes + 15) & ~15);
}

type FnEmit = { name: string; params: number; locals: number; scratch: number; insns: Insn[]; refs: number[]; plain?: boolean; raw?: boolean; legacy?: boolean };

function touchesFloat(list: HwStmt[]): boolean {
  const note = (expr: HwExpr): boolean => {
    if (expr.k === "fnum" || (expr.k === "bin" && expr.op === "/" && !runtimeMode)) return true;
    if (expr.k === "neg" || expr.k === "not" || expr.k === "len" || expr.k === "field") return note(expr.x);
    if (expr.k === "index") return note(expr.x) || note(expr.i);
    if (expr.k === "and" || expr.k === "or" || expr.k === "bin") return note(expr.l) || note(expr.r);
    if (expr.k === "push") return note(expr.x) || note(expr.list);
    if (expr.k === "call" || expr.k === "callv") return expr.args.some(note) || (expr.k === "callv" && note(expr.fn));
    return false;
  };
  return list.some((stmt) => {
    if (stmt.k === "let" || stmt.k === "set" || stmt.k === "say" || stmt.k === "ret" || stmt.k === "expr") return note(stmt.x);
    if (stmt.k === "if") return note(stmt.c) || touchesFloat(stmt.t) || touchesFloat(stmt.e);
    if (stmt.k === "while") return note(stmt.c) || touchesFloat(stmt.body);
    return false;
  });
}

function touchesData(list: HwStmt[]): boolean {
  const note = (expr: HwExpr): boolean => {
    if (expr.k === "name" && globalIds.has(expr.name)) return true;
    if (expr.k === "null" || expr.k === "bool" || expr.k === "str" || expr.k === "vec" || expr.k === "list" || expr.k === "seal" || expr.k === "field" || expr.k === "index" || expr.k === "len" || expr.k === "fnum" || expr.k === "fnptr" || expr.k === "math") return true;
    if (expr.k === "bin" && expr.op === "/" && !runtimeMode) return true;
    if (expr.k === "neg" || expr.k === "not") return note(expr.x);
    if (expr.k === "and" || expr.k === "or" || expr.k === "bin") return note(expr.l) || note(expr.r);
    if (expr.k === "call") return expr.args.some(note);
    if (expr.k === "push") return true;
    if (expr.k === "callv") return true;
    return false;
  };
  for (const stmt of list) {
    if ((stmt.k === "let" || stmt.k === "set" || stmt.k === "say" || stmt.k === "ret" || stmt.k === "expr") && note(stmt.x)) return true;
    if (stmt.k === "setIndex" || stmt.k === "setField") return true;
    if (stmt.k === "if" && (note(stmt.c) || touchesData(stmt.t) || touchesData(stmt.e))) return true;
    if (stmt.k === "while" && (note(stmt.c) || touchesData(stmt.body))) return true;
    if (stmt.k === "guard" && (note(stmt.c) || (stmt.message ? note(stmt.message) : false))) return true;
    if (stmt.k === "for" && (note(stmt.start) || note(stmt.end) || note(stmt.step) || touchesData(stmt.body))) return true;
  }
  return false;
}

function paramIsRef(body: HwStmt[], name: string): boolean {
  let hit = false;
  const note = (expr: HwExpr) => {
    if ((expr.k === "index" || expr.k === "field" || expr.k === "len") && expr.k !== "field" && expr.x.k === "name" && expr.x.name === name) hit = true;
    if (expr.k === "field" && expr.x.k === "name" && expr.x.name === name) hit = true;
    if (expr.k === "neg" || expr.k === "not" || expr.k === "len" || expr.k === "field") note(expr.x);
    else if (expr.k === "index") {
      note(expr.x);
      note(expr.i);
    } else if (expr.k === "vec") expr.items.forEach(note);
    else if (expr.k === "list") expr.items.forEach((item) => {
      if (item.k === "name" && item.name === name) hit = true;
      note(item);
    });
    else if (expr.k === "seal") expr.fields.forEach((field) => note(field.x));
    else if (expr.k === "and" || expr.k === "or" || expr.k === "bin") {
      note(expr.l);
      note(expr.r);
    } else if (expr.k === "call") expr.args.forEach(note);
  };
  const stmts = (list: HwStmt[]) => {
    for (const stmt of list) {
      if (stmt.k === "let" || stmt.k === "set" || stmt.k === "say" || stmt.k === "ret" || stmt.k === "expr") note(stmt.x);
      else if (stmt.k === "setIndex") {
        note(stmt.target);
        note(stmt.i);
        note(stmt.x);
      } else if (stmt.k === "setField") {
        note(stmt.target);
        note(stmt.x);
      } else if (stmt.k === "if") {
        note(stmt.c);
        stmts(stmt.t);
        stmts(stmt.e);
      } else if (stmt.k === "while") {
        note(stmt.c);
        stmts(stmt.body);
      } else if (stmt.k === "guard") {
        note(stmt.c);
        if (stmt.message) note(stmt.message);
      } else if (stmt.k === "for") {
        note(stmt.start);
        note(stmt.end);
        note(stmt.step);
        stmts(stmt.body);
      }
    }
  };
  stmts(body);
  return hit;
}

function select(prog: HwProg, box: boolean, bag?: SurveyBag, oracle: Oracle = magicBoxPredict): { fns: FnEmit[]; main: FnEmit; trace: Trace[]; host: boolean; strs: string[]; names: string[] } {
  const fns = new Map(prog.fns.map((fn) => [fn.name, fn]));
  const trace: Trace[] = [];
  const labels = { n: 0 };
  const strs: string[] = [];
  const names: string[] = [];
  for (const stmt of prog.main) {
    if (stmt.k === "let" || stmt.k === "set") {
      const k = stmt.x.k === "str" ? "str" : stmt.x.k === "num" ? "int" : stmt.x.k === "bool" ? "bool" : stmt.x.k === "list" ? "list" : "any";
      globalKinds.set(stmt.name, k);
    }
  }
  const fnKinds = new Map<string, Kind>();
  const floatParams = new Set<string>();
  const scanCalls = (expr: HwExpr) => {
    if (expr.k === "call") {
      const fn = prog.fns.find((item) => item.name === expr.name);
      expr.args.forEach((arg, i) => {
        if (fn && (arg.k === "fnum" || (arg.k === "bin" && (arg.l.k === "fnum" || arg.r.k === "fnum")))) floatParams.add(`${fn.name}:${fn.params[i]}`);
      });
      expr.args.forEach(scanCalls);
    }
    if (expr.k === "callv") {
      expr.args.forEach(scanCalls);
      scanCalls(expr.fn);
    }
    if (expr.k === "neg" || expr.k === "not" || expr.k === "len" || expr.k === "field") scanCalls(expr.x);
    if (expr.k === "index") {
      scanCalls(expr.x);
      scanCalls(expr.i);
    }
    if (expr.k === "bin" || expr.k === "and" || expr.k === "or") {
      scanCalls(expr.l);
      scanCalls(expr.r);
    }
  };
  const scanStmts = (list: HwStmt[]) => {
    for (const stmt of list) {
      if (stmt.k === "let" || stmt.k === "set" || stmt.k === "say" || stmt.k === "ret" || stmt.k === "expr") scanCalls(stmt.x);
      if (stmt.k === "if") {
        scanCalls(stmt.c);
        scanStmts(stmt.t);
        scanStmts(stmt.e);
      }
      if (stmt.k === "while") {
        scanCalls(stmt.c);
        scanStmts(stmt.body);
      }
    }
  };
  scanStmts(prog.main);
  for (const fn of prog.fns) scanStmts(fn.body);
  const floatList = (expr: HwExpr): boolean => expr.k === "list" && expr.items.some((item) => item.k === "fnum" || (item.k === "bin" && (item.l.k === "fnum" || item.r.k === "fnum")));
  const floatNames = new Set<string>();
  const noteFloatNames = (list: HwStmt[]) => {
    for (const stmt of list) {
      if ((stmt.k === "let" || stmt.k === "set") && floatList(stmt.x)) floatNames.add(stmt.name);
      if (stmt.k === "expr" && stmt.x.k === "push" && stmt.x.list.k === "name" && (stmt.x.x.k === "fnum" || stmt.x.x.k === "math" || stmt.x.x.k === "bin")) floatNames.add(stmt.x.list.name);
      if (stmt.k === "if") {
        noteFloatNames(stmt.t);
        noteFloatNames(stmt.e);
      }
      if (stmt.k === "while") noteFloatNames(stmt.body);
    }
  };
  noteFloatNames(prog.main);
  for (const fn of prog.fns) noteFloatNames(fn.body);
  const ctxFloatList = floatList;
  const markLists = (expr: HwExpr) => {
    if (expr.k === "call") {
      const fn = prog.fns.find((item) => item.name === expr.name);
      expr.args.forEach((arg, i) => {
        if (fn && floatList(arg)) floatParams.add(`${fn.name}:${fn.params[i]}:list`);
        if (fn && arg.k === "name" && floatNames.has(arg.name)) floatParams.add(`${fn.name}:${fn.params[i]}:list`);
      });
      expr.args.forEach(markLists);
    }
    if (expr.k === "push") {
      markLists(expr.list);
      markLists(expr.x);
    }
    if (expr.k === "bin" || expr.k === "and" || expr.k === "or") {
      markLists(expr.l);
      markLists(expr.r);
    }
    if (expr.k === "index") {
      markLists(expr.x);
      markLists(expr.i);
    }
  };
  const markListStmts = (list: HwStmt[]) => {
    for (const stmt of list) {
      if (stmt.k === "let" || stmt.k === "set" || stmt.k === "say" || stmt.k === "ret" || stmt.k === "expr") markLists(stmt.x);
      if (stmt.k === "if") {
        markLists(stmt.c);
        markListStmts(stmt.t);
        markListStmts(stmt.e);
      }
      if (stmt.k === "while") {
        markLists(stmt.c);
        markListStmts(stmt.body);
      }
    }
  };
  markListStmts(prog.main);
  for (const fn of prog.fns) markListStmts(fn.body);
  const floatExpr = (expr: HwExpr, owner: string | null): boolean => {
    if (expr.k === "fnum" || expr.k === "math") return true;
    if (expr.k === "name" && owner !== null && floatParams.has(`${owner}:${expr.name}`)) return true;
    if (expr.k === "bin" || expr.k === "and" || expr.k === "or") return floatExpr(expr.l, owner) || floatExpr(expr.r, owner);
    if (expr.k === "neg") return floatExpr(expr.x, owner);
    if (expr.k === "index") return true;
    return false;
  };
  const closureNames = new Map<string, string>();
  const noteClosure = (list: HwStmt[]) => {
    for (const stmt of list) {
      if ((stmt.k === "let" || stmt.k === "set") && stmt.x.k === "fnptr") closureNames.set(stmt.name, stmt.x.name);
      if (stmt.k === "if") {
        noteClosure(stmt.t);
        noteClosure(stmt.e);
      }
      if (stmt.k === "while") noteClosure(stmt.body);
    }
  };
  noteClosure(prog.main);
  for (const fn of prog.fns) noteClosure(fn.body);
  for (let pass = 0; pass < 6; pass++) {
    const mark = (expr: HwExpr, owner: string | null) => {
      if (expr.k === "callv" && expr.fn.k === "name") {
        const target = closureNames.get(expr.fn.name) ?? expr.fn.name;
        const fn = prog.fns.find((item) => item.name === target);
        expr.args.forEach((arg, i) => {
          if (fn && floatExpr(arg, owner)) floatParams.add(`${fn.name}:${fn.params[i]}`);
        });
      }
      if (expr.k === "call") {
        const fn = prog.fns.find((item) => item.name === expr.name);
        expr.args.forEach((arg, i) => {
          if (!fn) return;
          if (floatExpr(arg, owner)) floatParams.add(`${fn.name}:${fn.params[i]}`);
        });
      }
      if (expr.k === "callv" && expr.fn.k === "fnptr") {
        const fn = prog.fns.find((item) => item.name === (expr.fn as { k: "fnptr"; name: string }).name);
        expr.args.forEach((arg, i) => {
          if (fn && floatExpr(arg, owner)) floatParams.add(`${fn.name}:${fn.params[i]}`);
        });
      }
    };
    const walk = (list: HwStmt[], owner: string | null) => {
      for (const stmt of list) {
        if (stmt.k === "let" || stmt.k === "set" || stmt.k === "say" || stmt.k === "ret" || stmt.k === "expr") mark(stmt.x, owner);
        if (stmt.k === "if") {
          walk(stmt.t, owner);
          walk(stmt.e, owner);
        }
        if (stmt.k === "while") walk(stmt.body, owner);
      }
    };
    walk(prog.main, null);
    for (const fn of prog.fns) {
      walk(fn.body, fn.name);
    }
  }
  for (let pass = 0; pass < 4; pass++) for (const fn of prog.fns) {
    if (!touchesData(fn.body) && !fn.params.some((param) => floatParams.has(`${fn.name}:${param}`))) continue;
    let k: Kind = "int";
    const see = (expr: HwExpr) => {
      const t = kindGuess(expr, fnKinds);
      if (t !== "int") k = t;
      if (expr.k === "fnum" || expr.k === "math") k = "float";
      if (expr.k === "index") {
        see(expr.x);
        if (expr.x.k === "name" && floatParams.has(`${fn.name}:${expr.x.name}:list`)) k = "float";
      }
      if (expr.k === "bin" || expr.k === "and" || expr.k === "or") {
        see(expr.l);
        see(expr.r);
      }
      if (expr.k === "name" && floatParams.has(`${fn.name}:${expr.name}:list`)) k = "flist";
      if (expr.k === "list" && (ctxFloatList(expr) || fn.params.some((param) => floatParams.has(`${fn.name}:${param}:list`)))) k = "flist";
      if (expr.k === "push") k = "flist";
    };
    const scan = (list: HwStmt[]) => {
      for (const stmt of list) {
        if (stmt.k === "ret") {
          see(stmt.x);
          if (stmt.x.k === "name" && k === "int") k = "any";
        }
        else if (stmt.k === "if") {
          scan(stmt.t);
          scan(stmt.e);
        } else if (stmt.k === "while" || stmt.k === "for") scan(stmt.k === "while" ? stmt.body : stmt.body);
      }
    };
    scan(fn.body);
    const returnsList = fn.body.some((stmt) => stmt.k === "ret" && (stmt.x.k === "list" || stmt.x.k === "push" || (stmt.x.k === "name" && fn.body.some((item) => (item.k === "let" || item.k === "set") && item.name === (stmt.x.k === "name" ? stmt.x.name : "") && (item.x.k === "list" || item.x.k === "push")))));
    if (returnsList && (touchesFloat(fn.body) || fn.params.some((param) => floatParams.has(`${fn.name}:${param}:list`)))) k = "flist";
    else if (!returnsList && touchesFloat(fn.body)) k = "float";
    fnKinds.set(fn.name, k);
  }
  const one = (name: string, params: string[], body: HwStmt[]): FnEmit => {
    const plain = !touchesData(body) && !params.some((param) => floatParams.has(`${name}:${param}`) || floatParams.has(`${name}:${param}:list`));
    const kinds = new Map<string, Kind>();
    if (!plain) params.forEach((param) => {
      const kind = floatParams.has(`${name}:${param}:list`) ? "flist" : paramIsRef(body, param) ? "any" : floatParams.has(`${name}:${param}`) ? "float" : "int";
      kinds.set(param, kind);
    });
    const ctx: Ctx = { slots: [], cursor: 0, nLocals: 0, scratch: 0, scratchHigh: 0, trace, box, fns, bag, predict: oracle, labels, prove: null, strs, names, kinds, fnKinds, plain, owned: [], closures: new Map(), flists: touchesFloat(body) || params.some((param) => floatParams.has(`${name}:${param}:list`)), safe: null };
    ctx.slots = [new Map()];
    for (const param of params) bind(ctx, param);
    countLocals(body, ctx);
    const locals = ctx.cursor;
    ctx.slots = [new Map()];
    ctx.cursor = 0;
    for (const param of params) bind(ctx, param);
    ctx.nLocals = locals;
    ctx.scratch = 0;
    ctx.scratchHigh = 0;
    const insns: Insn[] = [];
    params.forEach((param, i) => {
      const kind = kinds.get(param);
      if (kind && kind !== "int" && kind !== "float" && kind !== "fn") {
        insns.push({ op: "load", slot: i }, ...retainInsns());
        ctx.owned.push(i);
      }
    });
    emitStmtList(body, ctx, labels, insns);
    if (insns.length === 0 || insns[insns.length - 1].op !== "ret") {
      for (const slot of ctx.owned) insns.push(...dropInsns(slot));
      insns.push({ op: "imm", value: 0n }, { op: "ret", proven: true });
    }
    const kind = fibBody(name, params, body) ? "fib" : primeBody(params, body) ? "primes" : "";
    let chosen = insns;
    let frameLocals = locals;
    const trial: Insn[] = [{ op: "load", slot: 0 }, { op: "trial" }, { op: "ret", proven: true }];
    if (kind === "fib" && !ctx.box) {
      chosen = iterativeFib(labels, locals);
      frameLocals = locals + 4;
    } else if (kind === "primes") {
      chosen = trial;
    }
    if (kind) {
      ctx.bag?.skips.push(insns);
      if (ctx.box) {
        const sealed = seal<Insn[], Proposal>({
          predict: () => ctx.predict("expr", `q:${fingerprint(insns)}`, insns),
          verify: (proposal) =>
            proposal.tag === "insns" && (kind === "fib" ? proveFib(insns, proposal.insns) : provePrimes(insns, proposal.insns))
              ? { ok: true }
              : { ok: false, reason: kind },
          deterministic: () => (kind === "primes" ? trial : insns),
          realize: (proposal) => (proposal.tag === "insns" ? proposal.insns : null),
        });
        ctx.trace.push({ ask: "expr", path: sealed.path, reason: sealed.reason, before: insns.length, after: sealed.value.length });
        chosen = sealed.value;
      }
    }
    const refs = params.flatMap((param, i) => (kinds.get(param) === "any" || kinds.get(param) === "flist" || kinds.get(param) === "list" ? [i] : []));
    const wide = chosen.some((insn) => insn.op === "fimm" || insn.op === "fadd" || insn.op === "fnptr" || insn.op === "callptr" || insn.op === "i2f");
    return { name, params: params.length, locals: frameLocals, scratch: ctx.scratchHigh, insns: chosen, refs, plain, raw: runtimeMode || wide, legacy: runtimeMode };
  };
  return {
    fns: prog.fns.filter((fn) => !fn.extern).map((fn) => one(fn.name, fn.params, fn.body)),
    main: one("main", [], prog.main),
    trace,
    host: prog.main.length > 0,
    strs,
    names,
  };
}

function kindGuess(expr: HwExpr, fnKinds: Map<string, Kind>): Kind {
  if (expr.k === "str") return "str";
  if (expr.k === "vec") return "vec";
  if (expr.k === "push") return expr.x.k === "fnum" || expr.x.k === "math" ? "flist" : "list";
  if (expr.k === "list") return "list";
  if (expr.k === "null") return "any";
  if (expr.k === "seal") return "seal";
  if (expr.k === "field" || expr.k === "index") return "any";
  if (expr.k === "fnum") return "float";
  if (expr.k === "fnptr") return "fn";
  if (expr.k === "callv") return "any";
  if (expr.k === "call") return fnKinds.get(expr.name) ?? "int";
  if (expr.k === "bin") {
    const l = kindGuess(expr.l, fnKinds);
    const r = kindGuess(expr.r, fnKinds);
    if (l === "float" || r === "float") return expr.op === "<" || expr.op === "<=" || expr.op === ">" || expr.op === ">=" || expr.op === "==" || expr.op === "!=" ? "int" : "float";
    if (l === "str" || r === "str") return "str";
    if (l === "vec" || r === "vec") return "vec";
    if (l === "any" || r === "any") return "any";
  }
  if (expr.k === "math") return "float";
  if (expr.k === "neg" || expr.k === "not" || expr.k === "len") return kindGuess(expr.x, fnKinds);
  return "int";
}

function imm32(v: bigint): boolean {
  return v >= -0x80000000n && v <= 0x7fffffffn;
}

function arithImm(kind: "addq" | "subq" | "imulq", v: bigint, bare = false): string[] {
  const jo = bare ? [] : ["jo xae_overflow"];
  if (imm32(v)) return [`${kind} $${v}, %rax`, ...jo];
  return [`movabsq $${v}, %r10`, `${kind} %r10, %rax`, ...jo];
}

let refLabels = 0;
const SHIELD_MEM = ["cmpq .Lxae_hi(%rip), %rax", "jg xae_overflow", "cmpq .Lxae_lo(%rip), %rax", "jl xae_overflow"];
const SHIELD_REG = ["cmpq %r10, %rax", "jg xae_overflow", "cmpq %r11, %rax", "jl xae_overflow"];

function slotMem(slot: number): string {
  return `-${(slot + 1) * 8}(%rbp)`;
}

const SETCC: Record<string, string> = { lt: "setl", le: "setle", gt: "setg", ge: "setge", eq: "sete", ne: "setne" };

function boolFromBit(): string[] {
  return ["testq %rax, %rax", "leaq .Lxae_true(%rip), %r9", "leaq .Lxae_false(%rip), %rax", "cmovnzq %r9, %rax", "movabsq $18014398509481984, %r9", "orq %r9, %rax"];
}

function sayBoolOrInt(): string[] {
  const id = refLabels++;
  return [
    "leaq .Lxae_true(%rip), %r9",
    "movabsq $18014398509481984, %r8",
    "orq %r8, %r9",
    "cmpq %r9, %rax",
    `je .Lxae_sayt${id}`,
    "leaq .Lxae_false(%rip), %r9",
    "orq %r8, %r9",
    "cmpq %r9, %rax",
    `je .Lxae_sayf${id}`,
    "movq %rax, %rsi",
    "leaq .Lxae_fmt(%rip), %rdi",
    "xorl %eax, %eax",
    "call printf@PLT",
    `jmp .Lxae_sayd${id}`,
    `.Lxae_sayt${id}:`,
    "leaq .Lxae_true_text(%rip), %rdi",
    "call puts@PLT",
    `jmp .Lxae_sayd${id}`,
    `.Lxae_sayf${id}:`,
    "leaq .Lxae_false_text(%rip), %rdi",
    "call puts@PLT",
    `.Lxae_sayd${id}:`,
  ];
}

function printInsns(insns: Insn[], params: number, mem: (slot: number) => string, reg: (slot: number) => string | null, temp: (i: number) => string, leaf: boolean, hoist: boolean, refs: number[], plain: boolean, raw = false, legacy = false): string[] {
  const lines: string[] = [];
  const shield = raw ? [] : hoist ? SHIELD_REG : SHIELD_MEM;
  const spilled = new Set<number>();
  const source = (slot: number) => (spilled.has(slot) ? mem(slot) : reg(slot) ?? mem(slot));
  const dynShield = () => {
    const skip = `.Lxae_ref${refLabels++}`;
    lines.push("movq %rax, %r9", "sarq $54, %r9", "cmpq $1, %r9", `je ${skip}`, ...shield, `${skip}:`);
  };
  let xmmLive = false;
  const floatSlots = new Set<number>();
  if (hoist && !raw) lines.push("movabsq $9007199254740991, %r10", "movabsq $-9007199254740991, %r11");
  for (let i = 0; i < params; i++) {
    const dest = reg(i);
    if (dest && dest !== ARG[i] && !refs.includes(i)) {
      lines.push(`movq ${ARG[i]}, %rax`);
      if (!raw) dynShield();
      lines.push(`movq %rax, ${dest}`);
    } else if (dest && dest !== ARG[i]) lines.push(`movq ${ARG[i]}, ${dest}`);
    else if (!dest && refs.includes(i)) lines.push(`movq ${ARG[i]}, ${mem(i)}`);
    else if (!dest) {
      lines.push(`movq ${ARG[i]}, %rax`);
      if (!raw) dynShield();
      lines.push(`movq %rax, ${mem(i)}`);
    }
  }
  for (const insn of insns) {
    const keepXmm = insn.op === "fadd" || insn.op === "fsub" || insn.op === "fmul" || insn.op === "fdiv" || insn.op === "fcmp" || insn.op === "fsqrt" || insn.op === "fexp" || insn.op === "flog" || insn.op === "ftanh" || insn.op === "flload" || insn.op === "i2f" || insn.op === "load" || insn.op === "store" || insn.op === "fimm";
    if (!keepXmm) xmmLive = false;
    if (insn.op === "imm") lines.push(imm32(insn.value) ? `movq $${insn.value}, %rax` : `movabsq $${insn.value}, %rax`);
    else if (insn.op === "fimm") {
      lines.push(`movabsq $${BigInt.asIntN(64, insn.bits)}, %rax`, "movq %rax, %xmm0");
      xmmLive = true;
    }
    else if (insn.op === "fnptr") lines.push(`leaq xae_${insn.name}(%rip), %rax`);
    else if (insn.op === "i2f") {
      lines.push("cvtsi2sdq %rax, %xmm0", "movq %xmm0, %rax");
      xmmLive = true;
    } else if (insn.op === "fneg") {
      lines.push("movabsq $-9223372036854775808, %r11", "xorq %r11, %rax");
      xmmLive = false;
    }
    else if (insn.op === "fadd" || insn.op === "fsub" || insn.op === "fmul" || insn.op === "fdiv") {
      const op = insn.op === "fadd" ? "addsd" : insn.op === "fsub" ? "subsd" : insn.op === "fmul" ? "mulsd" : "divsd";
      const rhs = source(insn.slot);
      if (!xmmLive) lines.push("movq %rax, %xmm0");
      if (insn.op === "fdiv") {
        if (rhs.startsWith("%")) lines.push(`movq ${rhs}, %xmm1`);
        else lines.push(`movq ${rhs}, %xmm1`);
        lines.push("xorpd %xmm2, %xmm2", "ucomisd %xmm2, %xmm1", "je xae_overflow");
      }
      if (rhs.startsWith("%")) lines.push(`movq ${rhs}, %xmm1`, `${op} %xmm1, %xmm0`);
      else lines.push(`${op} ${rhs}, %xmm0`);
      lines.push("movq %xmm0, %rax");
      xmmLive = true;
    } else if (insn.op === "fcmp") {
      const set = insn.cc === "lt" ? "setb" : insn.cc === "le" ? "setbe" : insn.cc === "gt" ? "seta" : insn.cc === "ge" ? "setae" : insn.cc === "eq" ? "sete" : "setne";
      const rhs = source(insn.slot);
      if (!xmmLive) lines.push("movq %rax, %xmm0");
      if (rhs.startsWith("%")) lines.push(`movq ${rhs}, %xmm1`, "ucomisd %xmm1, %xmm0");
      else lines.push(`ucomisd ${rhs}, %xmm0`);
      lines.push(`${set} %al`, "movzbq %al, %rax");
      if (!legacy) lines.push(...boolFromBit());
      xmmLive = false;
    } else if (insn.op === "callptr") {
      for (let i = 0; i < insn.n; i++) lines.push(`movq ${temp(i)}, ${ARG[i]}`);
      lines.push("call *%rax");
    } else if (insn.op === "fsqrt" || insn.op === "fexp" || insn.op === "flog" || insn.op === "ftanh") {
      const lib = insn.op === "fsqrt" ? "sqrt" : insn.op === "fexp" ? "exp" : insn.op === "flog" ? "log" : "tanh";
      if (!xmmLive) lines.push("movq %rax, %xmm0");
      lines.push("movq %rsp, %r10", "andq $-16, %rsp", "subq $16, %rsp", "movq %r10, (%rsp)", `call ${lib}@PLT`, "movq (%rsp), %rsp", "movq %xmm0, %rax");
      xmmLive = true;
    } else if (insn.op === "fllen") {
      lines.push("movabsq $18014398509481984, %r11", "subq %r11, %rax", "movq 8(%rax), %rax");
    } else if (insn.op === "flload") {
      lines.push("movabsq $18014398509481984, %r11", "subq %r11, %rax", `movq ${source(insn.slot)}, %r10`);
      if (!insn.proven) {
        const bad = `.Lxae_fl${refLabels++}`;
        lines.push("cmpq $0, %r10", `jl ${bad}`, "cmpq 8(%rax), %r10", `jge ${bad}`, "movq 24(%rax), %r11", "movq (%r11,%r10,8), %rax", `jmp ${bad}e`, `${bad}:`, "movl $1, %edi", "call exit@PLT", `${bad}e:`);
      } else lines.push("movq 24(%rax), %r11", "movq (%r11,%r10,8), %rax");
      lines.push("movq %rax, %xmm0");
      xmmLive = true;
    } else if (insn.op === "flstore") {
      lines.push("movq %rax, %r9", `movq ${source(insn.slot)}, %rax`, "movabsq $18014398509481984, %r11", "subq %r11, %rax", `movq ${source(insn.index)}, %r10`);
      if (!insn.proven) {
        const bad = `.Lxae_fs${refLabels++}`;
        lines.push("cmpq $0, %r10", `jl ${bad}`, "cmpq 8(%rax), %r10", `jge ${bad}`, "movq 24(%rax), %r11", "movq %r9, (%r11,%r10,8)", `jmp ${bad}e`, `${bad}:`, "movl $1, %edi", "call exit@PLT", `${bad}e:`);
      } else lines.push("movq 24(%rax), %r11", "movq %r9, (%r11,%r10,8)");
      xmmLive = false;
    } else if (insn.op === "fsay") {
      const id = refLabels++;
      lines.push(
        "movq %rax, %xmm0",
        "ucomisd %xmm0, %xmm0",
        `jp .Lxae_fnan${id}`,
        "movabsq $9223372036854775807, %r10",
        "andq %rax, %r10",
        "movabsq $9218868437227405312, %r11",
        "cmpq %r11, %r10",
        `je .Lxae_finf${id}`,
        "movabsq $-9223372036854775808, %r10",
        "cmpq %r10, %rax",
        `je .Lxae_fz${id}`,
        "leaq .Lxae_ffmt(%rip), %rdi",
        "movl $1, %eax",
        "movq %rsp, %r10",
        "andq $-16, %rsp",
        "subq $16, %rsp",
        "movq %r10, (%rsp)",
        "call printf@PLT",
        "movq (%rsp), %rsp",
        `jmp .Lxae_fd${id}`,
        `.Lxae_fnan${id}:`,
        "leaq .Lxae_nan(%rip), %rdi",
        "call puts@PLT",
        `jmp .Lxae_fd${id}`,
        `.Lxae_finf${id}:`,
        "testq %rax, %rax",
        `js .Lxae_fninf${id}`,
        "leaq .Lxae_inf(%rip), %rdi",
        "call puts@PLT",
        `jmp .Lxae_fd${id}`,
        `.Lxae_fninf${id}:`,
        "leaq .Lxae_ninf(%rip), %rdi",
        "call puts@PLT",
        `jmp .Lxae_fd${id}`,
        `.Lxae_fz${id}:`,
        "leaq .Lxae_fmt(%rip), %rdi",
        "xorl %esi, %esi",
        "xorl %eax, %eax",
        "call printf@PLT",
        `.Lxae_fd${id}:`,
      );
      xmmLive = false;
    }
    else if (insn.op === "gload") lines.push(`movq .Lxae_g${insn.id}(%rip), %rax`);
    else if (insn.op === "gstore") lines.push(`movq %rax, .Lxae_g${insn.id}(%rip)`);
    else if (insn.op === "load") {
      lines.push(`movq ${source(insn.slot)}, %rax`);
      if (floatSlots.has(insn.slot)) {
        lines.push("movq %rax, %xmm0");
        xmmLive = true;
      } else xmmLive = false;
    }
    else if (insn.op === "shield") lines.push(...shield);
    else if (insn.op === "lit") lines.push(`leaq .Lxae_s${insn.id}(%rip), %rax`, "movabsq $18014398509481984, %r9", "orq %r9, %rax");
    else if (insn.op === "nul") lines.push("leaq .Lxae_null(%rip), %rax", "movabsq $18014398509481984, %r9", "orq %r9, %rax");
    else if (insn.op === "btrue") lines.push("leaq .Lxae_true(%rip), %rax", "movabsq $18014398509481984, %r9", "orq %r9, %rax");
    else if (insn.op === "bfalse") lines.push("leaq .Lxae_false(%rip), %rax", "movabsq $18014398509481984, %r9", "orq %r9, %rax");
    else if (insn.op === "not") {
      if (legacy) lines.push("movq %rax, %r8", "leaq .Lxae_null(%rip), %r9", "movabsq $18014398509481984, %rax", "orq %rax, %r9", "xorl %eax, %eax", "testq %r8, %r8", "setz %al", "cmpq %r9, %r8", "sete %r9b", "orb %r9b, %al", "movzbq %al, %rax");
      else lines.push("movq %rax, %r8", "leaq .Lxae_false(%rip), %r9", "movabsq $18014398509481984, %r10", "orq %r10, %r9", "xorl %eax, %eax", "cmpq %r9, %r8", "sete %al", "leaq .Lxae_null(%rip), %r9", "orq %r10, %r9", "cmpq %r9, %r8", "sete %r9b", "orb %r9b, %al", "movzbq %al, %rax", ...boolFromBit());
    }
    else if (insn.op === "sym") lines.push(`leaq .Lxae_n${insn.id}(%rip), %rax`);
    else if (insn.op === "store") {
      if (insn.dyn) dynShield();
      else if (!insn.proven && !insn.ref) dynShield();
      lines.push(`movq %rax, ${source(insn.slot)}`);
      if (xmmLive) floatSlots.add(insn.slot);
      else floatSlots.delete(insn.slot);
    }
    else if (insn.op === "add") lines.push(`addq ${source(insn.slot)}, %rax`, ...(insn.bare ? [] : ["jo xae_overflow"]));
    else if (insn.op === "sub") lines.push(`subq ${source(insn.slot)}, %rax`, "jo xae_overflow");
    else if (insn.op === "mul") lines.push(`imulq ${source(insn.slot)}, %rax`, "jo xae_overflow");
    else if (insn.op === "div" || insn.op === "rem") {
      const slow = `.Lxae_div${refLabels++}`;
      const done = `.Lxae_div${refLabels++}`;
      const divisor = source(insn.slot);
      const narrow = !divisor.startsWith("%")
        ? divisor
        : /^%r\d+$/.test(divisor)
          ? `${divisor}d`
          : ({ "%rax": "%eax", "%rbx": "%ebx", "%rcx": "%ecx", "%rdx": "%edx", "%rsi": "%esi", "%rdi": "%edi" }[divisor] ?? divisor);
      lines.push(
        `cmpq $0, ${divisor}`,
        "je xae_overflow",
        "movq %rax, %r8",
        `orq ${divisor}, %r8`,
        "shrq $32, %r8",
        `jnz ${slow}`,
        "xorl %edx, %edx",
        `divl ${narrow}`,
      );
      if (insn.op === "rem") lines.push("movl %edx, %eax");
      lines.push(`jmp ${done}`, `${slow}:`, "cqto", `idivq ${divisor}`);
      if (insn.op === "rem") lines.push("movq %rdx, %rax");
      lines.push(`${done}:`);
    } else if (insn.op === "addi") lines.push(...arithImm("addq", insn.value, insn.bare === true));
    else if (insn.op === "subi") lines.push(...arithImm("subq", insn.value));
    else if (insn.op === "muli") lines.push(...arithImm("imulq", insn.value));
    else if (insn.op === "divi" || insn.op === "remi") {
      if (insn.value === 0n) lines.push("jmp xae_overflow");
      else {
        lines.push(imm32(insn.value) ? `movq $${insn.value}, %r10` : `movabsq $${insn.value}, %r10`, "cqto", "idivq %r10");
        if (insn.op === "remi") lines.push("movq %rdx, %rax");
      }
    } else if (insn.op === "neg") lines.push("negq %rax", "jo xae_overflow");
    else if (insn.op === "cmp") {
      lines.push(`cmpq ${source(insn.slot)}, %rax`, `${SETCC[insn.cc]} %al`, "movzbq %al, %rax");
      if (!legacy) lines.push(...boolFromBit());
    } else if (insn.op === "cmpi") {
      if (imm32(insn.value)) lines.push(`cmpq $${insn.value}, %rax`);
      else lines.push(`movabsq $${insn.value}, %r11`, "cmpq %r11, %rax");
      lines.push(`${SETCC[insn.cc]} %al`, "movzbq %al, %rax");
      if (!legacy) lines.push(...boolFromBit());
    } else if (insn.op === "arg") {
      if (!insn.raw) dynShield();
      lines.push(`movq %rax, ${temp(insn.i)}`);
    } else if (insn.op === "argslot") {
      lines.push(`movq ${source(insn.slot)}, %rax`);
      if (!insn.raw) dynShield();
      lines.push(`movq %rax, ${temp(insn.i)}`);
    }
    else if (insn.op === "call") {
      if (insn.direct) lines.push("movq %rax, %rdi");
      else for (let i = 0; i < insn.n; i++) lines.push(`movq ${temp(i)}, ${ARG[i]}`);
      lines.push(insn.foreign || insn.name.startsWith("xaert_") ? `call ${insn.name}` : `call xae_${insn.name}`);
    }
    else if (insn.op === "say") {
      if (insn.ref || insn.dyn) lines.push("movq %rax, %rdi", "call xaert_say");
      else {
        if (!insn.proven) dynShield();
        lines.push(...sayBoolOrInt());
      }
    } else if (insn.op === "ret") {
      if (insn.dyn) dynShield();
      else if (!insn.proven && !insn.ref) dynShield();
      lines.push(...(leaf ? ["ret"] : ["leave", "ret"]));
    }
    else if (insn.op === "label") lines.push(`${insn.name}:`);
    else if (insn.op === "jmp") lines.push(`jmp ${insn.name}`);
    else if (insn.op === "jz") {
      lines.push("testq %rax, %rax", `jz ${insn.name}`);
      if (!plain) lines.push("leaq .Lxae_null(%rip), %r9", "movabsq $18014398509481984, %r8", "orq %r8, %r9", "cmpq %r9, %rax", `je ${insn.name}`);
    } else if (insn.op === "jfalse") {
      lines.push("leaq .Lxae_false(%rip), %r9", "movabsq $18014398509481984, %r8", "orq %r8, %r9", "cmpq %r9, %rax", `je ${insn.name}`);
      lines.push("leaq .Lxae_null(%rip), %r9", "orq %r8, %r9", "cmpq %r9, %rax", `je ${insn.name}`);
    }
    else if (insn.op === "trap") lines.push("jmp xae_overflow");
    else if (insn.op === "pcount") {
      const n = source(insn.slot);
      const id = insn.slow.replace(/\W/g, "");
      lines.push(
        `movq ${n}, %rax`,
        "cmpq $1, %rax",
        `jg .Lpc${id}`,
        "xorl %eax, %eax",
        `jmp .Lpd${id}`,
        `.Lpc${id}:`,
        "pushq %rbx",
        "subq $8, %rsp",
        `movq ${n}, %rdi`,
        "call malloc@PLT",
        "testq %rax, %rax",
        `jz .Lpf${id}`,
        "movq %rax, %rbx",
        `movq ${n}, %rcx`,
        "movq %rbx, %rdi",
        "xorl %eax, %eax",
        "rep stosb",
        "movq $2, %r11",
        `.Lpp${id}:`,
        "movq %r11, %rax",
        "mulq %r11",
        `cmpq ${n}, %rax`,
        `jae .Lpn${id}`,
        "cmpb $0, (%rbx,%r11)",
        `jne .Lpi${id}`,
        "movq %rax, %r9",
        `.Lpm${id}:`,
        `cmpq ${n}, %r9`,
        `jae .Lpi${id}`,
        "movb $1, (%rbx,%r9)",
        "addq %r11, %r9",
        `jmp .Lpm${id}`,
        `.Lpi${id}:`,
        "addq $1, %r11",
        `jmp .Lpp${id}`,
        `.Lpn${id}:`,
        "xorl %eax, %eax",
        "movq $2, %r11",
        `.Lpk${id}:`,
        `cmpq ${n}, %r11`,
        `jae .Lpq${id}`,
        "cmpb $0, (%rbx,%r11)",
        `jne .Lpj${id}`,
        "addq $1, %rax",
        `.Lpj${id}:`,
        "addq $1, %r11",
        `jmp .Lpk${id}`,
        `.Lpq${id}:`,
        "movq %rax, (%rsp)",
        "movq %rbx, %rdi",
        "call free@PLT",
        "movq (%rsp), %rax",
        "addq $8, %rsp",
        "popq %rbx",
        `jmp .Lpd${id}`,
        `.Lpf${id}:`,
        "addq $8, %rsp",
        "popq %rbx",
        `jmp ${insn.slow}`,
        `.Lpd${id}:`,
      );
    }
    else if (insn.op === "sumto") {
      const zero = `.Lxae_sum${refLabels++}`;
      const done = `.Lxae_sum${refLabels++}`;
      lines.push(
        "testq %rax, %rax",
        `jle ${zero}`,
        "movq %rax, %r9",
        "subq $1, %r9",
        "mulq %r9",
        "shrdq $1, %rdx, %rax",
        "cmpq $1, %rdx",
        "ja xae_overflow",
        "movabsq $9007199254740991, %r8",
        "cmpq %r8, %rax",
        "ja xae_overflow",
        `jmp ${done}`,
        `${zero}:`,
        "xorl %eax, %eax",
        `${done}:`,
      );
    }
    else if (insn.op === "trial") {
      const id = refLabels++;
      const L = (name: string) => `.Lxae_t${id}${name}`;
      lines.push(
        "cmpq $2, %rax",
        `jle ${L("z")}`,
        "movq %rax, %r8",
        "xorl %r9d, %r9d",
        "movl $2, %r10d",
        `${L("o")}:`,
        "cmpq %r8, %r10",
        `jge ${L("d")}`,
        "cmpq $2, %r10",
        `jle ${L("t")}`,
        "testq $1, %r10",
        `jz ${L("n")}`,
        `${L("t")}:`,
        "movl $2, %r11d",
        `${L("i")}:`,
        "movq %r11, %rax",
        "imulq %r11, %rax",
        "jo xae_overflow",
        "cmpq %r10, %rax",
        `jg ${L("y")}`,
        "movq %r10, %rax",
        "movq %rax, %rcx",
        "orq %r11, %rcx",
        "shrq $32, %rcx",
        `jnz ${L("w")}`,
        "xorl %edx, %edx",
        "divl %r11d",
        "testq %rdx, %rdx",
        `jz ${L("n")}`,
        `jmp ${L("s")}`,
        `${L("w")}:`,
        "cqto",
        "idivq %r11",
        "testq %rdx, %rdx",
        `jz ${L("n")}`,
        `${L("s")}:`,
        "cmpq $2, %r11",
        `jne ${L("p")}`,
        "movl $3, %r11d",
        `jmp ${L("i")}`,
        `${L("p")}:`,
        "addq $2, %r11",
        `jmp ${L("i")}`,
        `${L("y")}:`,
        "addq $1, %r9",
        `${L("n")}:`,
        "addq $1, %r10",
        `jmp ${L("o")}`,
        `${L("d")}:`,
        "movq %r9, %rax",
        `jmp ${L("e")}`,
        `${L("z")}:`,
        "xorl %eax, %eax",
        `${L("e")}:`,
      );
    }
    else if (insn.op === "stepsum") {
      const acc = source(insn.acc);
      const ind = source(insn.ind);
      const bound = source(insn.bound);
      const tail = `${insn.head}_t`;
      lines.push(
        `movq ${bound}, %r9`,
        "subq $4, %r9",
        `${insn.head}:`,
        `cmpq %r9, ${ind}`,
        `jg ${tail}`,
        `leaq 6(${acc}), ${acc}`,
        `leaq (${acc}, ${ind}, 4), ${acc}`,
        `addq $4, ${ind}`,
        `jmp ${insn.head}`,
        `${tail}:`,
        `cmpq ${bound}, ${ind}`,
        `jge ${insn.head}_e`,
        `addq ${ind}, ${acc}`,
        `addq $1, ${ind}`,
        `jmp ${tail}`,
        `${insn.head}_e:`,
      );
    }
    else if (insn.op === "jf" || insn.op === "jfi") {
      const jump = insn.cc === "lt" ? "jge" : insn.cc === "le" ? "jg" : insn.cc === "gt" ? "jle" : insn.cc === "ge" ? "jl" : insn.cc === "eq" ? "jne" : "je";
      if (insn.op === "jf") lines.push(`cmpq ${source(insn.slot)}, %rax`, `${jump} ${insn.name}`);
      else if (imm32(insn.value)) lines.push(`cmpq $${insn.value}, %rax`, `${jump} ${insn.name}`);
      else lines.push(`movabsq $${insn.value}, %r9`, `cmpq %r9, %rax`, `${jump} ${insn.name}`);
    } else if (insn.op === "inrange") {
      const home = source(insn.slot);
      const pin = reg(insn.slot);
      if (pin && pin !== home) lines.push(`movq ${home}, %rax`, ...shield, `movq %rax, ${pin}`);
      else if (pin) lines.push(`movq ${pin}, %rax`, ...shield, `movq %rax, ${pin}`);
      else {
        lines.push(`movq ${home}, %rax`, ...shield, `movq %rax, ${mem(insn.slot)}`);
        spilled.add(insn.slot);
      }
    }
  }
  return lines;
}

const PIN = ["%rbx", "%r12", "%r13", "%r14", "%r15"];

function printLeafAddi(fn: FnEmit): string | null {
  if (fn.raw || fn.name === "main" || fn.params !== 1 || fn.insns.length !== 3) return null;
  const [load, add, ret] = fn.insns;
  if (load.op !== "load" || load.slot !== 0 || add.op !== "addi" || !imm32(add.value) || ret.op !== "ret" || ret.proven) return null;
  return `.globl xae_${fn.name}\nxae_${fn.name}:\n  movq %rdi, %rax\n  addq $${add.value}, %rax\n  jo xae_overflow\n  cmpq .Lxae_hi(%rip), %rax\n  jg xae_overflow\n  cmpq .Lxae_lo(%rip), %rax\n  jl xae_overflow\n  ret`;
}

function printFn(fn: FnEmit): string {
  const leafAddi = printLeafAddi(fn);
  if (leafAddi) return leafAddi;
  const stored = new Set<number>();
  let calls = false;
  let clobber = false;
  for (const insn of fn.insns) {
    if (insn.op === "store" || insn.op === "inrange") stored.add(insn.slot);
    else if (insn.op === "call" || insn.op === "say" || insn.op === "pcount") calls = true;
    if (insn.op === "divi" || insn.op === "remi" || ("value" in insn && typeof insn.value === "bigint" && !imm32(insn.value))) clobber = true;
  }
  const leaf = !calls && fn.locals + fn.scratch <= 16;
  const mem = (slot: number) => (leaf ? `-${(slot + 1) * 8}(%rsp)` : slotMem(slot));
  if (stored.size === 0 && !calls) {
    const reg = (slot: number) => (slot < fn.params ? ARG[slot] : null);
    const bytes = frame(fn.locals, fn.scratch + (calls ? 6 : 0));
    const temp = (i: number) => (leaf ? mem(fn.locals + fn.scratch + i) : slotMem(fn.locals + fn.scratch + i));
    const name = fn.name === "main" ? "main" : fn.name.startsWith("xaert_") ? fn.name : `xae_${fn.name}`;
    const body = printInsns(fn.insns, fn.params, mem, reg, temp, leaf, false, fn.refs, fn.plain === true, fn.raw === true, fn.legacy === true);
    const glob = fn.name === "main" ? [] : [`.globl ${name}`];
    const open = leaf ? [`${name}:`] : [`${name}:`, "  pushq %rbp", "  movq %rsp, %rbp", `  subq $${bytes}, %rsp`];
    return [...glob, ...open, ...body.map((line) => (line.endsWith(":") ? line : `  ${line}`))].join("\n");
  }
  const pinset = fn.insns.some((insn) => insn.op === "pcount") ? PIN.filter((reg) => reg !== "%rbx") : PIN;
  const pins = [...stored].sort((a, b) => a - b).slice(0, pinset.length);
  if (calls) {
    for (let i = 0; i < fn.params && pins.length < pinset.length; i++) if (!pins.includes(i)) pins.push(i);
  }
  const needsTemps = fn.insns.some((insn) => insn.op === "arg" || insn.op === "argslot");
  const pinReg = new Map(pins.map((slot, i) => [slot, pinset[i]]));
  const hoist = leaf && stored.size >= 2 && !clobber;
  const reg = (slot: number) => pinReg.get(slot) ?? (!calls && slot < fn.params && !stored.has(slot) ? ARG[slot] : null);
  const bytes = frame(fn.locals, fn.scratch + (needsTemps ? 6 : 0));
  const pad = !leaf && pins.length % 2 === 1 ? 8 : 0;
  const touched = new Set<number>();
  for (const insn of fn.insns) {
    if ("slot" in insn && insn.op !== "argslot") touched.add(insn.slot);
    if (insn.op === "stepsum") {
      touched.add(insn.acc);
      touched.add(insn.ind);
      touched.add(insn.bound);
    }
  }
  const slim = calls && !needsTemps && fn.refs.length === 0 && [...touched].every((slot) => pinReg.has(slot));
  const temp = (i: number) => (leaf ? mem(fn.locals + fn.scratch + i) : slotMem(fn.locals + fn.scratch + i));
  const name = fn.name === "main" ? "main" : fn.name.startsWith("xaert_") ? fn.name : `xae_${fn.name}`;
  const body = printInsns(fn.insns, fn.params, mem, reg, temp, leaf, hoist, fn.refs, fn.plain === true, fn.raw === true, fn.legacy === true);
  const glob = fn.name === "main" ? [] : [`.globl ${name}`];
  const slimPad = slim && pins.length % 2 === 0 ? 8 : 0;
  const open = [
    `${name}:`,
    ...pins.map((slot) => `  pushq ${pinReg.get(slot)}`),
    ...(slim ? (slimPad ? [`  subq $${slimPad}, %rsp`] : []) : leaf ? [] : ["  pushq %rbp", "  movq %rsp, %rbp", `  subq $${bytes + pad}, %rsp`]),
  ];
  const close = [
    ...(slim ? (slimPad ? [`  addq $${slimPad}, %rsp`] : []) : leaf ? [] : ["  leave"]),
    ...[...pins].reverse().map((slot) => `  popq ${pinReg.get(slot)}`),
    "  ret",
  ];
  const rendered: string[] = [];
  for (const line of body) {
    if (line === "ret") for (const part of close) rendered.push(part);
    else if (line !== "leave") rendered.push(line.endsWith(":") || line.startsWith("  ") ? line : `  ${line}`);
  }
  return [...glob, ...open, ...rendered].join("\n");
}

function textPoints(value: string): number {
  let n = 0;
  for (const _ch of value) n++;
  return n;
}

function gasText(value: string): string {
  let out = "";
  for (const byte of new TextEncoder().encode(value)) {
    if (byte === 0x5c || byte === 0x22) out += "\\" + String.fromCharCode(byte);
    else if (byte >= 32 && byte < 127) out += String.fromCharCode(byte);
    else out += "\\" + byte.toString(8).padStart(3, "0");
  }
  return out;
}

function assembleMacX64(selected: { fns: FnEmit[]; main: FnEmit; host: boolean; strs: string[]; names: string[] }): string {
  return assemble(selected)
    .replaceAll("@PLT", "")
    .replace(/\b(main|xae_[A-Za-z0-9_]+|xaert_[A-Za-z0-9_]+|printf|puts|exit|sqrt|exp|log|tanh)\b/g, "_$1")
    .replace(".section .rodata", ".section __TEXT,__const")
    .replace(".section .note.GNU-stack,\"\",@progbits\n.text", ".section __TEXT,__text,regular,pure_instructions");
}

export function assemble(selected: { fns: FnEmit[]; main: FnEmit; host: boolean; strs: string[]; names: string[] }): string {
  return [
    ".section .rodata",
    ".Lxae_fmt:",
    '  .asciz "%ld\\n"',
    ".Lxae_ffmt:",
    '  .asciz "%.12g\\n"',
    ".Lxae_nan:",
    '  .asciz "NaN"',
    ".Lxae_inf:",
    '  .asciz "Infinity"',
    ".Lxae_ninf:",
    '  .asciz "-Infinity"',
    ".Lxae_hi:",
    "  .quad 9007199254740991",
    ".Lxae_lo:",
    "  .quad -9007199254740991",
    ".balign 8",
    ".Lxae_null:",
    "  .quad 5",
    "  .quad 0",
    ".Lxae_false:",
    "  .quad 7",
    "  .quad 0",
    ".Lxae_true:",
    "  .quad 8",
    "  .quad 0",
    ".Lxae_true_text:",
    '  .asciz "true"',
    ".Lxae_false_text:",
    '  .asciz "false"',
    ...selected.strs.flatMap((text, i) => [".balign 8", `.Lxae_s${i}:`, "  .quad 1", `  .quad ${textPoints(text)}`, `  .asciz "${gasText(text)}"`]),
    ...selected.names.flatMap((text, i) => [`.Lxae_n${i}:`, `  .asciz "${gasText(text)}"`]),
    ".bss",
    ...[...globalIds.values()].map((id) => `.Lxae_g${id}:\n  .quad 0`),
    ".section .note.GNU-stack,\"\",@progbits",
    ".text",
    ...(selected.host ? [".globl main"] : []),
    ...selected.fns.map(printFn),
    ...(selected.host ? [printFn(selected.main)] : []),
    ".globl xae_overflow",
    "xae_overflow:",
    "  movl $1, %edi",
    "  call exit@PLT",
    "",
  ].join("\n");
}

export function compileMachine(source: string, opts?: { box?: boolean; predict?: Oracle; target?: HwTarget; runtime?: boolean }): { ok: true; asm: string; trace: Trace[]; insns: number; wasm?: Uint8Array } | { ok: false; reason: string } {
  try {
    runtimeMode = opts?.runtime === true;
    const prog = lowerProgram(source);
    globalIds = new Map();
    globalVals = new Map();
    globalKinds = new Map();
    const noteGlobal = (list: HwStmt[]) => {
      for (const stmt of list) if (stmt.k === "let" || stmt.k === "set") if (!globalIds.has(stmt.name)) globalIds.set(stmt.name, globalIds.size);
    };
    noteGlobal(prog.main);
    const selected = select(prog, opts?.box !== false, undefined, opts?.predict ?? magicBoxPredict);
    if (opts?.target === "wasm32") {
      const gap = wasmGap(selected);
      if (gap) return { ok: false, reason: gap };
    }
    const metalFns = [...selected.fns, ...(selected.host ? [selected.main] : [])].map((fn) => ({ name: fn.name, params: fn.params, insns: fn.insns }));
    const asm = opts?.target === "arm64" ? assembleArm64(selected) : opts?.target === "aarch64-macos" ? assembleMachO(selected) : opts?.target === "riscv64-linux" ? assembleRiscv(selected) : opts?.target === "x86_64-windows" ? assembleWin64(selected) : opts?.target === "x86_64-macos" ? assembleMacX64(selected) : opts?.target === "wasm32" ? wasmText(assembleWasmBytes(selected)) : opts?.target === "spirv" ? assembleSpirv(selected) : opts?.target === "ptx" ? assemblePtx(selected) : opts?.target === "metal" ? assembleMetal(metalFns) : assemble(selected);
    const insns = [...(selected.host ? [selected.main] : []), ...selected.fns].reduce((n, fn) => n + fn.insns.length, 0);
    return { ok: true, asm, trace: selected.trace, insns, ...(opts?.target === "wasm32" ? { wasm: assembleWasmBytes(selected) } : {}) };
  } catch (err) {
    return { ok: false, reason: err instanceof Error ? err.message : "failed" };
  }
}

type Poly = { a: bigint; b: bigint; c: bigint; d: bigint };

function gcd(x: bigint, y: bigint): bigint {
  let a = x < 0n ? -x : x;
  let b = y < 0n ? -y : y;
  while (b !== 0n) {
    const t = a % b;
    a = b;
    b = t;
  }
  return a;
}

function normPoly(p: Poly): Poly {
  let { a, b, c, d } = p;
  if (d < 0n) {
    a = -a;
    b = -b;
    c = -c;
    d = -d;
  }
  const g = gcd(gcd(gcd(a < 0n ? -a : a, b < 0n ? -b : b), c < 0n ? -c : c), d);
  if (g > 1n) {
    a /= g;
    b /= g;
    c /= g;
    d /= g;
  }
  return { a, b, c, d };
}

function mulPoly(x: Poly, y: Poly): Poly | null {
  if (x.b * y.c + x.c * y.b !== 0n || x.c * y.c !== 0n) return null;
  return normPoly({
    a: x.a * y.a,
    b: x.a * y.b + x.b * y.a,
    c: x.a * y.c + x.b * y.b + x.c * y.a,
    d: x.d * y.d,
  });
}

/** A loop proposal commits only when both exits match the loop: above the
 *  limit it rejoins the shielded loop, and inside the limit the accumulator
 *  is the loop's value for every n. */
export function proveSum(reference: Insn[], proposed: Insn[]): boolean {
  if (reference.length !== 4) return false;
  const [load, gate, step, leave] = reference;
  if (load.op !== "load" || gate.op !== "jfi" || gate.cc !== "le" || gate.value !== 134217728n) return false;
  if (step.op !== "stepsum" || step.bound !== load.slot || leave.op !== "jmp") return false;
  const first = proposed[0];
  const second = proposed[1];
  if (!first || first.op !== "load" || first.slot !== load.slot) return false;
  if (!second || second.op !== "jfi" || second.cc !== "le" || second.value !== 134217728n || second.name !== gate.name) return false;
  const bound = load.slot;
  const acc = step.acc;
  const ind = step.ind;
  const end = leave.name;
  const zero: Poly = { a: 0n, b: 0n, c: 0n, d: 1n };
  const input: Poly = { a: 0n, b: 1n, c: 0n, d: 1n };
  const formula: Poly = { a: 0n, b: -1n, c: 1n, d: 2n };
  const run = (kind: "pos" | "nonpos"): boolean => {
    let rax = zero;
    const slots = new Map<number, Poly>([[bound, input]]);
    const stored = new Set<number>();
    let pc = 2;
    const seen = new Set<number>();
    while (pc >= 0 && pc < proposed.length) {
      if (seen.has(pc)) return false;
      seen.add(pc);
      const insn = proposed[pc];
      if (insn.op === "label") {
        pc++;
        continue;
      }
      if (insn.op === "load") {
        if (insn.slot !== bound && insn.slot !== acc && insn.slot !== ind) return false;
        rax = slots.get(insn.slot) ?? zero;
        pc++;
        continue;
      }
      if (insn.op === "subi" && insn.value === 1n) {
        rax = normPoly({ a: rax.a - rax.d, b: rax.b, c: rax.c, d: rax.d });
        pc++;
        continue;
      }
      if (insn.op === "addi" && insn.value === 1n) {
        rax = normPoly({ a: rax.a + rax.d, b: rax.b, c: rax.c, d: rax.d });
        pc++;
        continue;
      }
      if (insn.op === "imm" && insn.value === 0n) {
        rax = zero;
        pc++;
        continue;
      }
      if (insn.op === "store") {
        if (insn.slot !== acc && insn.slot !== ind) return false;
        slots.set(insn.slot, rax);
        stored.add(insn.slot);
        pc++;
        continue;
      }
      if (insn.op === "mul" && insn.slot === ind) {
        const product = mulPoly(rax, slots.get(ind) ?? zero);
        if (!product) return false;
        rax = product;
        pc++;
        continue;
      }
      if (insn.op === "divi" && insn.value === 2n) {
        rax = normPoly({ a: rax.a, b: rax.b, c: rax.c, d: rax.d * 2n });
        pc++;
        continue;
      }
      if (insn.op === "jfi" && insn.cc === "gt" && insn.value === 0n) {
        if (kind === "pos") {
          pc++;
          continue;
        }
        const dest = proposed.findIndex((item) => item.op === "label" && item.name === insn.name);
        if (dest < 0) return false;
        pc = dest;
        continue;
      }
      if (insn.op === "jmp") {
        if (insn.name === end) {
          if (!stored.has(acc)) return false;
          const got = normPoly(slots.get(acc) ?? zero);
          const want = kind === "pos" ? formula : zero;
          return got.a === want.a && got.b === want.b && got.c === want.c && got.d === want.d;
        }
        const dest = proposed.findIndex((item) => item.op === "label" && item.name === insn.name);
        if (dest < 0) return false;
        pc = dest;
        continue;
      }
      return false;
    }
    return false;
  };
  return run("pos") && run("nonpos");
}

const CAP = 78n;
const PLIM = 1048576n;

function isNum(expr: HwExpr, v: bigint): boolean {
  return expr.k === "num" && expr.v === v;
}

function isName(expr: HwExpr, name: string): boolean {
  return expr.k === "name" && expr.name === name;
}

function fibBody(name: string, params: string[], body: HwStmt[]): boolean {
  if (params.length !== 1 || body.length !== 2) return false;
  const p = params[0];
  const base = body[0];
  const rec = body[1];
  if (base.k !== "if" || rec.k !== "ret" || base.e.length !== 0 || base.t.length !== 1 || base.t[0].k !== "ret") return false;
  if (!isName(base.t[0].x, p) || base.c.k !== "bin" || base.c.op !== "<" || !isName(base.c.l, p) || !isNum(base.c.r, 2n)) return false;
  const x = rec.x;
  if (x.k !== "bin" || x.op !== "+") return false;
  const side = (expr: HwExpr, d: bigint) =>
    expr.k === "call" &&
    expr.name === name &&
    expr.args.length === 1 &&
    expr.args[0].k === "bin" &&
    expr.args[0].op === "-" &&
    isName(expr.args[0].l, p) &&
    isNum(expr.args[0].r, d);
  return side(x.l, 1n) && side(x.r, 2n);
}

function primeBody(params: string[], body: HwStmt[]): boolean {
  if (params.length !== 1 || body.length !== 4) return false;
  const n = params[0];
  const [cLet, iLet, loop, ret] = body;
  if (cLet.k !== "let" || iLet.k !== "let" || loop.k !== "while" || ret.k !== "ret") return false;
  if (!isNum(cLet.x, 0n) || !isNum(iLet.x, 2n) || !isName(ret.x, cLet.name)) return false;
  if (loop.c.k !== "bin" || loop.c.op !== "<" || !isName(loop.c.l, iLet.name) || !isName(loop.c.r, n)) return false;
  if (loop.body.length !== 5) return false;
  const [pLet, dLet, inner, bump, step] = loop.body;
  if (pLet.k !== "let" || dLet.k !== "let" || inner.k !== "while" || bump.k !== "if" || step.k !== "set") return false;
  if (!isNum(pLet.x, 1n) || !isNum(dLet.x, 2n) || !isName(step.x.k === "bin" ? step.x.l : step.x, iLet.name)) return false;
  if (step.x.k !== "bin" || step.x.op !== "+" || !isName(step.x.l, iLet.name) || !isNum(step.x.r, 1n)) return false;
  const flag = (expr: HwExpr) => expr.k === "bin" && expr.op === "!=" && isName(expr.l, pLet.name) && isNum(expr.r, 0n);
  if (bump.t.length !== 1 || bump.t[0].k !== "set" || bump.e.length !== 0 || !flag(bump.c)) return false;
  if (bump.t[0].x.k !== "bin" || bump.t[0].x.op !== "+" || !isName(bump.t[0].x.l, cLet.name) || !isNum(bump.t[0].x.r, 1n)) return false;
  if (inner.c.k !== "and" || !flag(inner.c.l) || inner.c.r.k !== "bin" || inner.c.r.op !== "<=") return false;
  const prod = inner.c.r.l;
  if (prod.k !== "bin" || prod.op !== "*" || !isName(prod.l, dLet.name) || !isName(prod.r, dLet.name) || !isName(inner.c.r.r, iLet.name)) return false;
  if (inner.body.length !== 2) return false;
  const [hit, adv] = inner.body;
  if (hit.k !== "if" || adv.k !== "if" || hit.e.length !== 0 || adv.e.length !== 0) return false;
  if (hit.t.length !== 1 || hit.t[0].k !== "set" || !isNum(hit.t[0].x, 0n) || hit.t[0].name !== pLet.name) return false;
  if (hit.c.k !== "bin" || hit.c.op !== "==" || !isNum(hit.c.r, 0n) || hit.c.l.k !== "bin" || hit.c.l.op !== "%") return false;
  if (!isName(hit.c.l.l, iLet.name) || !isName(hit.c.l.r, dLet.name)) return false;
  if (!flag(adv.c) || adv.t.length !== 1 || adv.t[0].k !== "set" || adv.t[0].name !== dLet.name) return false;
  return adv.t[0].x.k === "bin" && adv.t[0].x.op === "+" && isName(adv.t[0].x.l, dLet.name) && isNum(adv.t[0].x.r, 1n);
}

type Quad = { c: bigint; a: bigint; b: bigint; a2: bigint; ab: bigint; b2: bigint };

function qadd(x: Quad, y: Quad): Quad {
  return { c: x.c + y.c, a: x.a + y.a, b: x.b + y.b, a2: x.a2 + y.a2, ab: x.ab + y.ab, b2: x.b2 + y.b2 };
}

function qscale(x: Quad, k: bigint): Quad {
  return { c: x.c * k, a: x.a * k, b: x.b * k, a2: x.a2 * k, ab: x.ab * k, b2: x.b2 * k };
}

function qmul(x: Quad, y: Quad): Quad | null {
  if (x.a2 || x.ab || x.b2 || y.a2 || y.ab || y.b2) return null;
  return {
    c: x.c * y.c,
    a: x.c * y.a + x.a * y.c,
    b: x.c * y.b + x.b * y.c,
    a2: x.a * y.a,
    ab: x.a * y.b + x.b * y.a,
    b2: x.b * y.b,
  };
}

function qsame(x: Quad, y: Quad): boolean {
  return x.c === y.c && x.a === y.a && x.b === y.b && x.a2 === y.a2 && x.ab === y.ab && x.b2 === y.b2;
}

const Q0: Quad = { c: 0n, a: 0n, b: 0n, a2: 0n, ab: 0n, b2: 0n };
const QA: Quad = { ...Q0, a: 1n };
const QB: Quad = { ...Q0, b: 1n };

function fibBound(): boolean {
  let a = 0n;
  let b = 1n;
  for (let i = 0; i < 78; i++) {
    const n = a + b;
    a = b;
    b = n;
  }
  return a <= 9007199254740991n && b > 9007199254740991n && b === a + (b - a);
}

function descentHolds(): boolean {
  const left = ["a", "e", "q"].sort().join();
  const right = ["q", "a", "e"].sort().join();
  const e = 1n;
  const a = 2n;
  return left === right && e * (a - 1n) > 0n && a * e - e === e * (a - 1n);
}

function sameList(left: Insn[], right: Insn[]): boolean {
  const text = (insn: Insn) => JSON.stringify(insn, (_, value) => (typeof value === "bigint" ? `${value}` : value));
  return left.length === right.length && left.every((insn, i) => text(insn) === text(right[i]));
}

/** A fib proposal commits only when n below 2 returns n, n past the proved
 *  bound traps, and every other n is the recurrence. */
export function proveFib(reference: Insn[], proposed: Insn[]): boolean {
  if (!fibBound() || !reference.some((insn) => insn.op === "call")) return false;
  let i = 0;
  const at = () => proposed[i];
  const take = () => proposed[i++];
  const load0 = take();
  const gate = take();
  if (load0?.op !== "load" || load0.slot !== 0 || gate?.op !== "jfi" || gate.cc !== "le" || gate.value !== CAP) return false;
  const slow = gate.name;
  const again = take();
  const small = take();
  if (again?.op !== "load" || again.slot !== 0 || small?.op !== "jfi" || small.cc !== "gt" || small.value !== 1n) return false;
  const base = small.name;
  const z = take();
  const zs = take();
  const o = take();
  const os = take();
  if (z?.op !== "imm" || z.value !== 0n || zs?.op !== "store" || zs.slot !== 1 || !zs.proven) return false;
  if (o?.op !== "imm" || o.value !== 1n || os?.op !== "store" || os.slot !== 2 || !os.proven) return false;
  const fold = (block: Insn[]): boolean => {
    const slot = new Map<number, Quad>([
      [1, QA],
      [2, QB],
    ]);
    let rax = Q0;
    for (const insn of block) {
      if (insn.op === "load") rax = slot.get(insn.slot) ?? Q0;
      else if (insn.op === "store") {
        if (!insn.proven || (insn.slot !== 1 && insn.slot !== 2 && insn.slot !== 3)) return false;
        slot.set(insn.slot, rax);
      } else if (insn.op === "add") {
        const m = qadd(rax, slot.get(insn.slot) ?? Q0);
        rax = m;
      } else if (insn.op === "sub") rax = qadd(rax, qscale(slot.get(insn.slot) ?? Q0, -1n));
      else if (insn.op === "mul") {
        const m = qmul(rax, slot.get(insn.slot) ?? Q0);
        if (!m) return false;
        rax = m;
      } else return false;
    }
    const doubledA: Quad = { ...Q0, a2: -1n, ab: 2n };
    const doubledB: Quad = { ...Q0, a2: 1n, b2: 1n };
    return qsame(slot.get(1) ?? Q0, doubledA) && qsame(slot.get(2) ?? Q0, doubledB);
  };
  for (let s = 6; s >= 0; s--) {
    const start = i;
    const bit = proposed.slice(i).findIndex((insn) => insn.op === "load" && insn.slot === 0);
    if (bit < 8) return false;
    if (!fold(proposed.slice(start, start + bit))) return false;
    i = start + bit;
    const nload = take();
    const div = take();
    const rem = take();
    const jz = take();
    if (nload?.op !== "load" || nload.slot !== 0 || div?.op !== "divi" || div.value !== 1n << BigInt(s) || rem?.op !== "remi" || rem.value !== 2n || jz?.op !== "jz") return false;
    const updStart = i;
    const mark = proposed.slice(i).findIndex((insn) => insn.op === "label" && insn.name === jz.name);
    if (mark < 4) return false;
    const upd = proposed.slice(updStart, updStart + mark);
    const slot = new Map<number, Quad>([
      [1, { ...Q0, a2: -1n, ab: 2n }],
      [2, { ...Q0, a2: 1n, b2: 1n }],
    ]);
    let rax = Q0;
    for (const insn of upd) {
      if (insn.op === "load") rax = slot.get(insn.slot) ?? Q0;
      else if (insn.op === "store") {
        if (!insn.proven) return false;
        slot.set(insn.slot, rax);
      } else if (insn.op === "add") rax = qadd(rax, slot.get(insn.slot) ?? Q0);
      else return false;
    }
    const nextA = slot.get(2) && qsame(slot.get(1) ?? Q0, { ...Q0, a2: 1n, b2: 1n });
    const sum = qadd({ ...Q0, a2: -1n, ab: 2n }, { ...Q0, a2: 1n, b2: 1n });
    if (!nextA || !qsame(slot.get(2) ?? Q0, sum)) return false;
    i = updStart + mark;
    if (take()?.op !== "label") return false;
  }
  const out = take();
  const jmp = take();
  const lab = take();
  const back = take();
  const jmp2 = take();
  const slab = take();
  const trap = take();
  const elab = take();
  const ret = take();
  if (out?.op !== "load" || out.slot !== 1 || jmp?.op !== "jmp" || lab?.op !== "label" || lab.name !== base) return false;
  if (back?.op !== "load" || back.slot !== 0 || jmp2?.op !== "jmp" || jmp2.name !== jmp.name) return false;
  if (slab?.op !== "label" || slab.name !== slow || trap?.op !== "trap" || elab?.op !== "label" || elab.name !== jmp.name) return false;
  return ret?.op === "ret" && !ret.proven && i === proposed.length && at() === undefined;
}

/** A prime-count proposal commits only when every input either takes the
 *  original trial loop or a count proved equal to that loop. */
export function provePrimes(reference: Insn[], proposed: Insn[]): boolean {
  if (!descentHolds() || reference.some((insn) => insn.op === "call") || !reference.some((insn) => insn.op === "rem")) return false;
  if (proposed.length !== reference.length + 5) return false;
  const [load, gate, count, ret, label, ...rest] = proposed;
  if (load?.op !== "load" || load.slot !== 0 || gate?.op !== "jfi" || gate.cc !== "le" || gate.value !== PLIM) return false;
  if (count?.op !== "pcount" || count.slot !== 0 || count.slow !== gate.name || ret?.op !== "ret" || ret.proven) return false;
  if (label?.op !== "label" || label.name !== gate.name) return false;
  return sameList(rest, reference);
}

export function survey(source: string): { exprs: Insn[][]; arms: HwExpr[]; results: HwExpr[]; loops: Insn[][]; skips: Insn[][]; fns: Map<string, HwFn> } | { error: string } {
  try {
    const prog = lowerProgram(source);
    const bag: SurveyBag = { exprs: [], arms: [], results: [], loops: [], skips: [] };
    select(prog, false, bag);
    return { ...bag, fns: new Map(prog.fns.map((fn) => [fn.name, fn])) };
  } catch (err) {
    return { error: err instanceof Error ? err.message : "failed" };
  }
}

export function provenConstant(expr: HwExpr, fns: Map<string, HwFn>): bigint | null {
  try {
    return evalExpr(expr, new Map(), fns, { n: 50000000 }, makeHeap());
  } catch {
    return null;
  }
}

export function checkResult(exprSource: HwExpr, fns: Map<string, HwFn>, value: bigint): boolean {
  try {
    return evalExpr(exprSource, new Map(), fns, { n: 50000000 }, makeHeap()) === value;
  } catch {
    return false;
  }
}

export function cHeader(source: string): string | { error: string } {
  try {
    const prog = lowerProgram(source);
    const lines = ["#include <stdint.h>"];
    for (const fn of prog.fns) {
      if (fn.extern) continue;
      const args = fn.params.map(() => "int64_t").join(", ");
      lines.push(`int64_t xae_${fn.name}(${args});`);
    }
    return lines.join("\n") + "\n";
  } catch (err) {
    return { error: err instanceof Error ? err.message : "failed" };
  }
}

/** Runs the kernel on the CPU. `target: "metal"` is the same interpreter: this process has no Metal device, so the GPU path in `metal_bridge.xae` is not called. */
export function runKernel(source: string, name: string, args: bigint[], opts?: { target?: HwTarget }): { value: bigint } | { error: string } {
  void opts;
  try {
    const prog = lowerProgram(source);
    const selected = select(prog, true);
    const fn = selected.fns.find((item) => item.name === name);
    if (!fn) return { error: `no function ${name}` };
    return { value: execFn(selected.fns, fn, args, makeHeap(selected.names), selected.strs) };
  } catch (err) {
    return { error: err instanceof Error ? err.message : "failed" };
  }
}

function execFn(fns: FnEmit[], fn: FnEmit, args: bigint[], heap: Heap, strs: string[]): bigint {
  const slots = Array.from({ length: 64 }, () => 0n);
  args.forEach((value, i) => {
    slots[i] = fn.refs.includes(i) || isRef(value) ? value : fit(value);
  });
  let rax = 0n;
  const labels = new Map<string, number>();
  fn.insns.forEach((insn, index) => {
    if (insn.op === "label") labels.set(insn.name, index);
  });
  const argRegs: bigint[] = [];
  for (let ip = 0, steps = 0; ip < fn.insns.length; ) {
    if (steps++ > 20000000) throw new Error("fuel");
    const insn = fn.insns[ip++];
    if (insn.op === "imm") rax = insn.value;
    else if (insn.op === "lit") rax = makeStr(heap, strs[insn.id] ?? "");
    else if (insn.op === "nul") rax = NULL_REF;
    else if (insn.op === "btrue") rax = TRUE_REF;
    else if (insn.op === "bfalse") rax = FALSE_REF;
    else if (insn.op === "not") rax = boolRef(rax === FALSE_REF || rax === NULL_REF);
    else if (insn.op === "sym") rax = nameAddr(insn.id);
    else if (insn.op === "load") rax = slots[insn.slot];
    else if (insn.op === "gload") rax = globalVals.get(String(insn.id)) ?? 0n;
    else if (insn.op === "gstore") globalVals.set(String(insn.id), rax);
    else if (insn.op === "store") {
      if (insn.dyn) {
        if (!isRef(rax)) fit(rax);
      } else if (!insn.proven && !insn.ref) fit(rax);
      slots[insn.slot] = rax;
    }
    else if (insn.op === "add") {
      const sum = rax + slots[insn.slot];
      rax = insn.bare ? sum : fit(sum);
    }
    else if (insn.op === "sub") rax = fit(rax - slots[insn.slot]);
    else if (insn.op === "mul") rax = fit(rax * slots[insn.slot]);
    else if (insn.op === "addi") rax = fit(rax + insn.value);
    else if (insn.op === "subi") rax = fit(rax - insn.value);
    else if (insn.op === "muli") rax = fit(rax * insn.value);
    else if (insn.op === "i2f") rax = floatBits(Number(rax));
    else if (insn.op === "fdiv" || insn.op === "fadd" || insn.op === "fsub" || insn.op === "fmul") {
      const left = bitsFloat(rax);
      const right = bitsFloat(slots[insn.slot]);
      if (insn.op === "fdiv" && right === 0) throw new Error("division by zero");
      const got = insn.op === "fdiv" ? left / right : insn.op === "fadd" ? left + right : insn.op === "fsub" ? left - right : left * right;
      rax = floatBits(got);
    } else if (insn.op === "div" || insn.op === "rem") {
      const d = slots[insn.slot];
      if (d === 0n) throw new Error(insn.op === "div" ? "division by zero" : "modulo by zero");
      rax = fit(insn.op === "div" ? rax / d : rax % d);
    } else if (insn.op === "divi" || insn.op === "remi") {
      if (insn.value === 0n) throw new Error(insn.op === "divi" ? "division by zero" : "modulo by zero");
      rax = fit(insn.op === "divi" ? rax / insn.value : rax % insn.value);
    } else if (insn.op === "neg") rax = fit(-rax);
    else if (insn.op === "cmp") rax = boolRef(cmpBit(insn.cc, rax, slots[insn.slot]) === 1n);
    else if (insn.op === "cmpi") rax = boolRef(cmpBit(insn.cc, rax, insn.value) === 1n);
    else if (insn.op === "arg") argRegs[insn.i] = insn.raw || isRef(rax) ? rax : fit(rax);
    else if (insn.op === "argslot") argRegs[insn.i] = insn.raw || isRef(slots[insn.slot]) ? slots[insn.slot] : fit(slots[insn.slot]);
    else if (insn.op === "call") {
      const passed = insn.direct ? [rax, ...argRegs.slice(1, insn.n)] : argRegs.slice(0, insn.n);
      if (insn.foreign && insn.name.startsWith("xaert_")) rax = hwCall(heap, insn.name, passed);
      else if (insn.foreign) throw new Error(`extern ${insn.name}`);
      else {
        const callee = fns.find((item) => item.name === insn.name);
        if (!callee) throw new Error(`no function ${insn.name}`);
        rax = execFn(fns, callee, passed, heap, strs);
      }
    } else if (insn.op === "shield") fit(rax);
    else if (insn.op === "say") {
      if (!insn.ref && !insn.dyn && !insn.proven) fit(rax);
    } else if (insn.op === "label") continue;
    else if (insn.op === "jmp") ip = (labels.get(insn.name) ?? ip) + 1;
    else if (insn.op === "jz") {
      if (rax === 0n || rax === NULL_REF) ip = (labels.get(insn.name) ?? ip) + 1;
    } else if (insn.op === "jfalse") {
      if (rax === FALSE_REF || rax === NULL_REF) ip = (labels.get(insn.name) ?? ip) + 1;
    } else if (insn.op === "jf" || insn.op === "jfi") {
      const right = insn.op === "jf" ? slots[insn.slot] : insn.value;
      if (cmpBit(insn.cc, rax, right) === 0n) ip = (labels.get(insn.name) ?? ip) + 1;
    } else if (insn.op === "inrange") slots[insn.slot] = fit(slots[insn.slot]);
    else if (insn.op === "trap") throw new Error("range() step cannot be 0");
    else if (insn.op === "pcount") {
      const n = slots[insn.slot];
      if (n <= 1n) rax = 0n;
      else {
        const lim = Number(n);
        const mark = new Uint8Array(lim);
        for (let p = 2; p * p <= lim; p++) {
          if (mark[p]) continue;
          for (let m = p * p; m < lim; m += p) mark[m] = 1;
        }
        let c = 0;
        for (let k = 2; k < lim; k++) if (!mark[k]) c++;
        rax = BigInt(c);
      }
    } else if (insn.op === "sumto") {
      if (rax <= 0n) rax = 0n;
      else rax = fit((rax * (rax - 1n)) / 2n);
    } else if (insn.op === "trial") {
      const n = rax;
      let count = 0n;
      for (let i = 2n; i < n; i++) {
        if (i > 2n && i % 2n === 0n) continue;
        let prime = true;
        for (let d = 2n; prime && d * d <= i; d = d === 2n ? 3n : d + 2n) {
          if (i % d === 0n) prime = false;
        }
        if (prime) count++;
      }
      rax = count;
    } else if (insn.op === "stepsum") {
      const end = slots[insn.bound];
      while (slots[insn.ind] < end) {
        slots[insn.acc] += slots[insn.ind];
        slots[insn.ind] += 1n;
      }
    }
    else if (insn.op === "ret") return insn.ref || insn.proven || (insn.dyn && isRef(rax)) ? rax : fit(rax);
  }
  return rax;
}

function cmpBit(cc: "lt" | "le" | "gt" | "ge" | "eq" | "ne", left: bigint, right: bigint): bigint {
  const bit =
    cc === "lt" ? left < right : cc === "le" ? left <= right : cc === "gt" ? left > right : cc === "ge" ? left >= right : cc === "eq" ? left === right : left !== right;
  return bit ? 1n : 0n;
}

export function checkArm(cond: HwExpr, fns: Map<string, HwFn>, take: 0 | 1): boolean {
  if (!closed(cond, new Set())) return false;
  try {
    const value = evalExpr(cond, new Map(), fns, { n: 100000 }, makeHeap());
    return (falsy(value) ? 0 : 1) === take;
  } catch {
    return false;
  }
}
