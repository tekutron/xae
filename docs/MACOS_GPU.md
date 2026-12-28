# Metal on Apple Silicon

`compileMachine(source, { target: "metal", box: false })` prints Metal Shading Language for an integer Xae function. The inference kernels (matmul, matvec, RMSNorm, softmax, RoPE, SiLU, GELU, quantized matvec, attention with a KV cache) live in `src/xae/hw/infer.metal`. A process with no Metal device runs the same math on the CPU through `src/xae/hw/infer.xae`. `runKernel(source, name, args, { target: "metal" })` is that CPU path inside Node.

This Linux tree compiled and ran the CPU kernels in `infer.xae`. It did not run `metal_bridge.xae` on a Metal device, and it did not load a 24 GB model. The commands under "On a Mac" are the ones that do.

`src/xae/hw/load.xae` is the same choice written in Xae. `choose_kind` returns 1 for `f16`, 2 for `q8`, and 3 for `q4`. `choose_strategy` returns 1 for `full`, 2 for `partial`, and 3 for `stream`. `src/xae/hw/kernels.xae` is the CPU math in Xae. `src/xae/hw/emit_metal.xae` prints `infer.metal`. `backend(true)` selects the Metal path; `backend(false)` selects the CPU path.

`chooseLoad({ ramBytes, params, metal: true })` picks `f16`, `q8`, or `q4` and `full`, `partial`, or `stream` so the weights fit in half of RAM for a full map, in RAM for a partial map, and otherwise streams Q4. On a Mac pass `metal: true`. Elsewhere the backend is `cpu` and the math is `infer.xae`. Pass `dtype` or `strategy` to override. A pick that does not fit is `{ ok: false, reason }`. The simulated sizes 8, 16, 24, 32, 64, and 128 GB are in `src/xae/load.test.ts`.

## What the CPU check measured

`compileMachine` builds `xae-infer` from `src/xae/hw/infer.xae`. The check prints a 2×2 matmul, Q8 and Q4 matvec results, RMSNorm, softmax, RoPE, SiLU, GELU, attention, and a KV-cache step. `src/xae/metal.test.ts` compares those numbers with `src/xae/numeric.ts`.

`xae-infer bench` on this machine ran 20 matvecs of a 256×256 f32 matrix on the CPU. One run printed `device cpu` and about 28000 steps per second. That number is one small CPU matvec, not tokens per second of a 24 GB model on a GPU.

The MSL in `infer.metal` was checked for balanced brackets and for the kernel names. No Metal compiler is installed here, so the shader was not compiled.

## Weight file

A mapped file is the pointer the kernel reads. There is no second copy.

```
uint32 rows
uint32 cols
float32 data[rows * cols]
```

The file must be a multiple of the page size before Metal will take it with `newBufferWithBytesNoCopy`. Page size on Apple Silicon is 16384.

```
xae-infer pad model.bin
```

opens the file read-write and extends it with zeros to the next page. The original bytes stay at the start. Do that once. `xae-infer bench model.bin` then maps it and multiplies a 256×256 matrix stored after the 8-byte header. The pointer printed by the tool is the mmap address. On a Mac, `metal_bridge.xae` is the path that registers that address as a shared Metal buffer. A pointer that was not mapped this way stays on the CPU, so a large model is not copied by accident.

Q8 and Q4 blocks are 32 values. Q8 is an fp16 scale and 32 int8 values. Q4 is an fp16 scale and 16 bytes of nibbles. The low nibble of byte `i` is element `i`, the high nibble is element `i + 16`, and the stored nibble is the signed value plus 8. The same layout is what `gemv_q8` and `gemv_q4` in `infer.metal` read.

KV cache layout is `[seq, heads, dim]`. `kv_attend` writes K and V at `pos` and attends over positions `0..pos`.

## On a Mac

From the repo root:

```
node --experimental-strip-types -e '
import { writeFileSync, readFileSync } from "node:fs";
import { compileMachine } from "./src/xae/hw/machine.ts";
const compiled = compileMachine(readFileSync("src/xae/hw/infer.xae", "utf8"), { box: false, target: "aarch64-macos" });
if (!compiled.ok) throw new Error(compiled.reason);
writeFileSync("infer.s", compiled.asm);
'
clang -arch arm64 -O2 -o xae-infer infer.s -lm
codesign -s - xae-infer
./xae-infer
```

`codesign -s -` is an ad-hoc signature. An unsigned arm64 binary is killed before `main`. Sign again after every relink. See `docs/MACOS.md` for the same rule on the Mach-O listing.

`xae-infer check` prints `device metal` when `MTLCreateSystemDefaultDevice` returns a device, and `device cpu` when it does not. The numeric lines must match the Linux check. That is the first real-hardware confirmation.

A small benchmark, still not a 24 GB model:

```
./xae-infer bench
```

prints `device metal` or `device cpu`, then `steps_per_s`. On Metal this is 20 launches of a 256×256 matvec. Use it to see that the device path runs. It is not the tokens/sec of a large model.

A page-aligned weight file:

```
python3 - << 'PY'
import struct, pathlib
rows, cols = 256, 256
data = struct.pack("<II", rows, cols) + struct.pack("<" + "f" * (rows * cols), *([0.001] * (rows * cols)))
page = 16384
if len(data) % page:
    data += bytes(page - (len(data) % page))
pathlib.Path("weights.bin").write_bytes(data)
PY
./xae-infer bench weights.bin
```

`metal_bridge.xae` is the Xae source for `MTLCreateSystemDefaultDevice` and `objc_msgSend`, behind `permit libsystem` and `permit metal`. This tree has not run that file on a Mac.

Set `XAE_METAL_LIB` if `infer.metal` is not at `src/xae/hw/infer.metal`:

```
XAE_METAL_LIB=src/xae/hw/infer.metal ./xae-infer bench weights.bin
```

For a ~24 GB model, pad the file to a page, map it with the same call, and dispatch `gemv_f16`, `gemv_q8`, or `gemv_q4` over the mapped pointer. Tokens per second is the reciprocal of one full decode step (the matvecs, norms, RoPE, attention, and the KV update for every layer). Measure that on the Mac after the weights are in this layout. This tree does not contain those weights and did not time them.

## Integer kernels

```
node --experimental-strip-types -e '
import { compileMachine, runKernel } from "./src/xae/hw/machine.ts";
const source = "fn add(a, b) {\n  return a + b\n}\n";
const compiled = compileMachine(source, { target: "metal", box: false });
console.log(compiled.ok && compiled.asm);
console.log(runKernel(source, "add", [2n, 3n], { target: "metal" }));
'
```

The listing is MSL. A function that calls another function, or that builds text or a list, is marked for the CPU interpreter. `runKernel` returns `{ value: 5n }` here because no Metal device is linked into Node.
