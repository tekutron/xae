import { numericPortWasmBytes, numericWasmBytes } from "./port/numeric.wasm.ts";
import {
  jsAttention,
  jsDot,
  jsGelu,
  jsGemmF32,
  jsGemmPacked,
  jsRmsnorm,
  jsSilu,
  jsSoftmax,
  jsStep,
} from "./numeric.ts";

// Numeric port built from Xae. Durable weights live in one arena.
// Kernel calls read and write that arena through xload and xstore.

export type NumericPort = {
  readonly name: string;
  dot(left: Float64Array, right: Float64Array): number;
  gemm(left: Float64Array[], right: Float64Array[]): Float64Array[];
  gemmPacked(a: Float64Array, b: Float64Array, rows: number, inner: number, cols: number): Float64Array;
  silu(data: Float64Array): Float64Array;
  gelu(data: Float64Array): Float64Array;
  softmax(data: Float64Array): Float64Array;
  rmsnorm(data: Float64Array, weight: Float64Array, eps: number): Float64Array;
  attention(q: Float64Array, k: Float64Array, v: Float64Array, rows: number, keys: number, d: number): Float64Array;
  step(embed: Float64Array, out: Float64Array, ids: Int32Array, V: number, D: number, lr: number): number;
};

export const copyStats = {
  dot: 0,
  dotCopy: 0,
  gemm: 0,
  gemmCopy: 0,
  step: 0,
  stepCopy: 0,
  attention: 0,
  attentionCopy: 0,
};

type PortExports = {
  xae_dot(n: bigint): bigint;
  xae_gemm(rows: bigint, inner: bigint, cols: bigint): bigint;
  xae_rmsnorm(n: bigint, eps: bigint): bigint;
  xae_silu(n: bigint): bigint;
  xae_gelu(n: bigint): bigint;
  xae_softmax(n: bigint): bigint;
  xae_attention(rows: bigint, keys: bigint, d: bigint): bigint;
  xae_step(nIds: bigint, V: bigint, D: bigint, lr: bigint): bigint;
};

const ARENA = 1 << 20;
let arena: Float64Array | null = null;
let heap = new Float64Array(ARENA);
let durable = 0;
let rate = 0;
let exp: PortExports | null = null;

function bits(v: number): bigint {
  const raw = Buffer.alloc(8);
  raw.writeDoubleLE(v);
  return raw.readBigInt64LE();
}

function num(v: bigint): number {
  const raw = Buffer.alloc(8);
  raw.writeBigInt64LE(BigInt.asIntN(64, v));
  return raw.readDoubleLE();
}

function inArenaView(view: ArrayBufferView): boolean {
  return arena !== null && view.buffer === arena.buffer;
}

export function inArena(view: ArrayBufferView): boolean {
  if (!arena || view.buffer !== arena.buffer) return false;
  return view.byteOffset >= arena.byteOffset && view.byteOffset + view.byteLength <= arena.byteOffset + arena.byteLength;
}

export function allocDurableF64(n: number): Float64Array | null {
  if (!arena || n <= 0) return null;
  const rel = (durable + 7) & ~7;
  if (rel + n > arena.length) return null;
  durable = rel + n;
  return arena.subarray(rel, rel + n);
}

function place(dst: number, data: ArrayLike<number>): void {
  for (let i = 0; i < data.length; i++) heap[dst + i] = data[i];
}

const wasmImpl: NumericPort = {
  name: "wasm",
  dot(left, right) {
    copyStats.dot += 1;
    if (!inArenaView(left) || !inArenaView(right)) copyStats.dotCopy += 1;
    place(0, left);
    place(left.length, right);
    return num(exp!.xae_dot(BigInt(left.length)));
  },
  gemm(left, right) {
    const rows = left.length;
    const inner = left[0]?.length ?? 0;
    const cols = right[0]?.length ?? 0;
    const a = new Float64Array(rows * inner);
    const b = new Float64Array(inner * cols);
    for (let i = 0; i < rows; i++) a.set(left[i], i * inner);
    for (let i = 0; i < inner; i++) b.set(right[i], i * cols);
    const packed = this.gemmPacked(a, b, rows, inner, cols);
    const out: Float64Array[] = [];
    for (let r = 0; r < rows; r++) out.push(packed.slice(r * cols, (r + 1) * cols));
    return out;
  },
  gemmPacked(a, b, rows, inner, cols) {
    copyStats.gemm += 1;
    if (!inArenaView(a) || !inArenaView(b)) copyStats.gemmCopy += 1;
    place(0, a);
    place(rows * inner, b);
    exp!.xae_gemm(BigInt(rows), BigInt(inner), BigInt(cols));
    return heap.slice(rows * inner + inner * cols, rows * inner + inner * cols + rows * cols);
  },
  silu(data) {
    place(0, data);
    exp!.xae_silu(BigInt(data.length));
    return heap.slice(data.length, data.length * 2);
  },
  gelu(data) {
    place(0, data);
    exp!.xae_gelu(BigInt(data.length));
    return heap.slice(data.length, data.length * 2);
  },
  softmax(data) {
    place(0, data);
    exp!.xae_softmax(BigInt(data.length));
    return heap.slice(data.length, data.length * 2);
  },
  rmsnorm(data, weight, eps) {
    place(0, data);
    place(data.length, weight);
    heap[data.length * 3] = eps;
    exp!.xae_rmsnorm(BigInt(data.length), 0n);
    return heap.slice(data.length * 2, data.length * 3);
  },
  attention(q, k, v, rows, keys, d) {
    copyStats.attention += 1;
    if (!inArenaView(q) || !inArenaView(k) || !inArenaView(v)) copyStats.attentionCopy += 1;
    place(0, q);
    place(rows * d, k);
    place(rows * d + keys * d, v);
    exp!.xae_attention(BigInt(rows), BigInt(keys), BigInt(d));
    const outAt = rows * d + keys * d + keys * d + rows * keys;
    return heap.slice(outAt, outAt + rows * d);
  },
  step(embed, out, ids, V, D, lr) {
    copyStats.step += 1;
    if (!inArenaView(embed) || !inArenaView(out)) copyStats.stepCopy += 1;
    place(0, embed);
    place(V * D, out);
    for (let i = 0; i < ids.length; i++) heap[2 * V * D + i] = ids[i];
    rate = lr;
    const loss = num(exp!.xae_step(BigInt(ids.length), BigInt(V), BigInt(D), 0n));
    embed.set(heap.subarray(0, V * D));
    out.set(heap.subarray(V * D, 2 * V * D));
    return loss;
  },
};

export function cpuGemmF32(a: Float32Array, b: Float32Array, rows: number, inner: number, cols: number): Float32Array {
  if (!exp) return jsGemmF32(a, b, rows, inner, cols);
  const packed = wasmImpl.gemmPacked(Float64Array.from(a), Float64Array.from(b), rows, inner, cols);
  return Float32Array.from(packed);
}

function loadWasm(): NumericPort | null {
  try {
    const demo = numericWasmBytes();
    new WebAssembly.Module(demo as BufferSource);
    heap = new Float64Array(ARENA);
    const imports = {
      xae: {
        say() {},
        fsay() {},
        sqrt(v: bigint) { return bits(Math.sqrt(num(v))); },
        exp(v: bigint) { return bits(Math.exp(num(v))); },
        log(v: bigint) { return bits(Math.log(num(v))); },
        tanh(v: bigint) { return bits(Math.tanh(num(v))); },
        xload(i: bigint) { return bits(heap[Number(i)] ?? 0); },
        xloadi(i: bigint) { return BigInt(Math.round(heap[Number(i)] ?? 0)); },
        xstore(i: bigint, v: bigint) { heap[Number(i)] = num(v); },
        xrate() { return bits(rate); },
      },
    };
    const instance = new WebAssembly.Instance(new WebAssembly.Module(numericPortWasmBytes() as BufferSource), imports);
    const got = instance.exports as unknown as PortExports;
    if (typeof got.xae_dot !== "function" || typeof got.xae_step !== "function") return null;
    exp = got;
    arena = new Float64Array(ARENA);
    durable = 0;
    return wasmImpl;
  } catch {
    exp = null;
    arena = null;
    return null;
  }
}

export const jsPort: NumericPort = {
  name: "js",
  dot: jsDot,
  gemm(left, right) {
    const rows = left.length;
    const inner = left[0]?.length ?? 0;
    const cols = right[0]?.length ?? 0;
    const a = new Float64Array(rows * inner);
    const b = new Float64Array(inner * cols);
    for (let i = 0; i < rows; i++) a.set(left[i], i * inner);
    for (let i = 0; i < inner; i++) b.set(right[i], i * cols);
    const packed = jsGemmPacked(a, b, rows, inner, cols);
    const out: Float64Array[] = [];
    for (let r = 0; r < rows; r++) out.push(packed.slice(r * cols, (r + 1) * cols));
    return out;
  },
  gemmPacked: jsGemmPacked,
  silu: jsSilu,
  gelu: jsGelu,
  softmax: jsSoftmax,
  rmsnorm: jsRmsnorm,
  attention: jsAttention,
  step: jsStep,
};

export const wasmPort: NumericPort | null = loadWasm();

export function port(): NumericPort {
  return wasmPort ?? jsPort;
}

export function coreName(): string {
  return wasmPort ? "wasm" : "xae";
}

export function portsMatch(left: Float64Array, right: Float64Array): boolean {
  if (!wasmPort) return false;
  const a = jsPort.dot(left, right);
  const b = wasmPort.dot(left, right);
  return a === b || Math.abs(a - b) <= Math.abs(a) * 1e-12;
}

const MAX_SAFE = Number.MAX_SAFE_INTEGER;
export { MAX_SAFE };
