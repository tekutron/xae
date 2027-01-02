# Targets

`compileMachine(source, { target })` picks the machine. There is no command-line flag.

| `target` | Output | This tree |
| --- | --- | --- |
| omitted or `"x64"` | Linux x86-64 System V assembly | assembled with `gcc` and run |
| `"arm64"` | Linux AArch64 assembly | assembled with `aarch64-linux-gnu-gcc -static` and run under `qemu-aarch64-static` |
| `"riscv64-linux"` | Linux RISC-V 64 assembly, LP64D | assembled with `riscv64-linux-gnu-gcc -static` and run under `qemu-riscv64-static` |
| `"aarch64-macos"` | Apple arm64 Mach-O assembly | assembled here, not run |
| `"x86_64-macos"` | Apple x86-64 Mach-O assembly | assembled with `clang --target=x86_64-apple-macos12`, not run |
| `"x86_64-windows"` | Microsoft x64 assembly | Layer 1 runtime links with `x86_64-w64-mingw32-gcc`, not run |
| `"wasm32"` | WebAssembly module | run inside Node for the integer, float, and boolean subset, including `numeric.xae` |
| `"ptx"` | PTX for sm_75 | text only |
| `"metal"` | Metal Shading Language | text only |
| `"spirv"` | SPIR-V compute kernel | assembled with `spirv-as` and checked with `spirv-val` |

Host calls stay behind `permit`. `syscall` is the Linux path. `libcall` is the macOS and Windows library path. A program without the permit is rejected before any target is printed.

`runtimeAsm("riscv64-linux")` compiles `runtime.xae` and adds the RISC-V helpers: `sysinfo`, `mmap`, `mprotect`, and `ecall`.

`runtimeAsm("x86_64-windows")` adds the Win32 helpers: `GlobalMemoryStatusEx`, `GetSystemInfo`, and `VirtualAlloc` reserve and commit.

Float-list `len`, index load, and index store are emitted inline on x86-64, AArch64, and RISC-V 64. A loop `while i < len(xs)` that indexes `xs[i]` drops the per-element bounds check. An index outside the list still traps.

`target: "spirv"` prints a compute kernel with storage buffers, `GlobalInvocationId`, a matvec loop, and the arithmetic of the Xae function.

`examples/hw/riscv.xae` prints `2` and `3.75`.
