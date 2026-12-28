# Non-Xae files in the layers

The runtime for values is `src/xae/hw/runtime.xae`. A compiled program links that assembly, not a C heap. The machine helpers in `src/xae/hw/runtime.ts` are the bootstrap boundary: map, commit, load, store, and the host RAM read. They are emitted as assembly, not kept as a C file.

## Still outside Xae

| File | Language | Role |
| --- | --- | --- |
| `src/xae/*.ts`, `src/xae/hw/*.ts` | TypeScript | Seed compiler, parser, checker, printers, and the Node runner |
| `src/xae/hw/box.wasm` | WebAssembly | Sealed predictor artifact |
| `src/xae/hw/metal.m` | Objective-C | Metal device shim |
| `src/xae/hw/metal_cpu.c`, `metal_cpu.h`, `metal_fallback.c`, `metal_bench.c`, `metal_abi.h` | C | CPU inference used by the Metal tool |
| `src/xae/hw/infer.metal` | Metal | GPU kernels |
| `src/xae/port/numeric.c` | C | Numeric port |
| `bench/*.c`, `bench/*.rs`, `bench/*.go` | C, Rust, Go | Comparison programs, not part of the language |
| `src/xae/selfhost.xae` | Xae | Self-hosted compiler seed, still checked against the TypeScript emitter |

## Batch 2

1. Move the seed compiler from TypeScript into Xae, starting with the parser and the x86-64 printer.
2. Replace `metal_cpu.c` with `src/xae/hw/kernels.xae` on the native path once the native subset can hold floats.
3. Replace the Objective-C Metal shim with Xae calls behind `permit metal`.
4. Drop the C, Rust, and Go bench harnesses after the Xae programs can time themselves.
5. Native non-capturing closures. The full language already has closures. The native subset still rejects a function value.
