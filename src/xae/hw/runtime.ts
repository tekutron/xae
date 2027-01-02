import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { compileMachine } from "./machine.ts";

const here = dirname(fileURLToPath(import.meta.url));

/** Compile the Xae runtime for one target and append the machine helpers. */
export function runtimeAsm(target?: "arm64" | "aarch64-macos" | "riscv64-linux" | "x86_64-windows"): string {
  const source = readFileSync(join(here, "runtime.xae"), "utf8");
  const compiled = compileMachine(source, { box: false, runtime: true, target });
  if (!compiled.ok) throw new Error(compiled.reason);
  let body = stripRuntime(compiled.asm, target);
  if (target === "riscv64-linux") {
    body = body.replaceAll("beqz t1, xae_overflow", "bnez t1, .Lrt_ok_div\n  tail xae_overflow\n.Lrt_ok_div:");
    body = body.replace(/\b(j|beqz|bnez|bgez|bltz) ([^,\n]+, )?xae_overflow/g, (all) => all.replace("xae_overflow", ".Lrt_far_overflow"));
    body += "\n.Lrt_far_overflow:\n  tail xae_overflow\n";
  }
  if (target === "aarch64-macos") {
    body = body.replaceAll("_xae_overflow", "Lrt_overflow");
    body += "\nLrt_overflow:\n  mov w0, #1\n  bl _exit\n";
  }
  return `${body}\n${helpers(target)}\n`;
}

function stripRuntime(asm: string, target?: "arm64" | "aarch64-macos" | "riscv64-linux" | "x86_64-windows"): string {
  if (target === "aarch64-macos") {
    const cut = asm.indexOf(".globl _xae_overflow");
    return cut >= 0 ? asm.slice(0, cut) : asm;
  }
  const text = asm.indexOf(".text");
  const cut = asm.indexOf(".globl xae_overflow");
  const head = text >= 0 ? asm.slice(text) : asm;
  const end = head.indexOf(".globl xae_overflow");
  return end >= 0 ? head.slice(0, end) : cut >= 0 ? asm.slice(0, cut) : head;
}

function helpers(target?: "arm64" | "aarch64-macos" | "riscv64-linux" | "x86_64-windows"): string {
  if (target === "aarch64-macos") return MAC_HELPERS;
  if (target === "arm64") return ARM_HELPERS;
  if (target === "riscv64-linux") return RV_HELPERS;
  if (target === "x86_64-windows") return WIN_HELPERS;
  return X64_HELPERS;
}

const RV_HELPERS = `
.bss
.balign 8
.Lxae_rt_state:
  .skip 8192
.text
.globl xae_sys_state
xae_sys_state:
  lla a0, .Lxae_rt_state
  ret
.globl xae_sys_page
xae_sys_page:
  addi sp, sp, -16
  sd ra, 8(sp)
  li a0, 30
  call sysconf
  ld ra, 8(sp)
  addi sp, sp, 16
  ret
.globl xae_sys_ram
xae_sys_ram:
  addi sp, sp, -144
  sd ra, 136(sp)
  mv a0, sp
  call sysinfo
  ld t0, 32(sp)
  lw t1, 104(sp)
  mul a0, t0, t1
  ld ra, 136(sp)
  addi sp, sp, 144
  ret
.globl xae_sys_map
xae_sys_map:
  mv a1, a0
  li a0, 0
  li a2, 0
  li a3, 34
  li a4, -1
  li a5, 0
  li a7, 222
  ecall
  ret
.globl xae_sys_commit
xae_sys_commit:
  li a2, 3
  li a7, 226
  ecall
  ret
.globl xae_ld64
xae_ld64:
  ld a0, 0(a0)
  ret
.globl xae_st64
xae_st64:
  sd a1, 0(a0)
  li a0, 0
  ret
.globl xae_ld8
xae_ld8:
  lbu a0, 0(a0)
  ret
.globl xae_st8
xae_st8:
  sb a1, 0(a0)
  li a0, 0
  ret
.globl xae_sys_out
xae_sys_out:
  mv a2, a1
  mv a1, a0
  li a0, 1
  li a7, 64
  ecall
  ret
.globl xae_sys_err
xae_sys_err:
  mv a2, a1
  mv a1, a0
  li a0, 2
  li a7, 64
  ecall
  ret
.globl xae_sys_quit
xae_sys_quit:
  li a7, 93
  ecall
.globl xae_sys_flush
xae_sys_flush:
  addi sp, sp, -16
  sd ra, 8(sp)
  li a0, 0
  call fflush
  ld ra, 8(sp)
  addi sp, sp, 16
  ret
.globl xae_sys_pid
xae_sys_pid:
  li a7, 172
  ecall
  ret
.globl xae_sys_open
xae_sys_open:
  mv a1, a0
  li a0, -100
  li a2, 0
  li a3, 0
  li a7, 56
  ecall
  ret
.globl xae_sys_creat
xae_sys_creat:
  mv a1, a0
  li a0, -100
  li a2, 577
  li a3, 420
  li a7, 56
  ecall
  ret
.globl xae_sys_read
xae_sys_read:
  li a7, 63
  ecall
  ret
.globl xae_sys_write
xae_sys_write:
  li a7, 64
  ecall
  ret
.globl xae_sys_close
xae_sys_close:
  li a7, 57
  ecall
  ret
.globl xae_band
xae_band:
  and a0, a0, a1
  ret
.globl xae_bor
xae_bor:
  or a0, a0, a1
  ret
.globl xae_shr
xae_shr:
  srl a0, a0, a1
  ret
.globl xae_shl
xae_shl:
  sll a0, a0, a1
  ret
.globl xae_i_f64
xae_i_f64:
  fcvt.d.l ft0, a0
  fmv.x.d a0, ft0
  ret
.globl xae_f64_eq
xae_f64_eq:
  fmv.d.x ft0, a0
  fmv.d.x ft1, a1
  feq.d a0, ft0, ft1
  ret
.globl xae_fmt_f64
xae_fmt_f64:
  addi sp, sp, -32
  sd ra, 24(sp)
  sd s0, 16(sp)
  sd s1, 8(sp)
  mv s0, a0
  mv s1, a1
  fmv.d.x ft0, s0
  feq.d t0, ft0, ft0
  beqz t0, .Lxae_fmt_nan
  li t1, 0x7fffffffffffffff
  and t1, s0, t1
  li t2, 0x7ff0000000000000
  beq t1, t2, .Lxae_fmt_inf
  li t1, 0x8000000000000000
  beq s0, t1, .Lxae_fmt_zero
  mv a0, s1
  li a1, 64
  lla a2, .Lxae_gfmt
  mv a3, s0
  call snprintf
  ld ra, 24(sp)
  ld s0, 16(sp)
  ld s1, 8(sp)
  addi sp, sp, 32
  ret
.Lxae_fmt_nan:
  li t0, 0x4e614e
  sw t0, 0(s1)
  li a0, 3
  ld ra, 24(sp)
  ld s0, 16(sp)
  ld s1, 8(sp)
  addi sp, sp, 32
  ret
.Lxae_fmt_inf:
  bltz s0, .Lxae_fmt_ninf
  li t0, 0x7974696e69666e49
  sd t0, 0(s1)
  li a0, 8
  ld ra, 24(sp)
  ld s0, 16(sp)
  ld s1, 8(sp)
  addi sp, sp, 32
  ret
.Lxae_fmt_ninf:
  li t0, 45
  sb t0, 0(s1)
  li t0, 0x7974696e69666e49
  sd t0, 1(s1)
  li a0, 9
  ld ra, 24(sp)
  ld s0, 16(sp)
  ld s1, 8(sp)
  addi sp, sp, 32
  ret
.Lxae_fmt_zero:
  li t0, 48
  sb t0, 0(s1)
  li a0, 1
  ld ra, 24(sp)
  ld s0, 16(sp)
  ld s1, 8(sp)
  addi sp, sp, 32
  ret
.section .rodata
.Lxae_gfmt:
  .asciz "%.12g"
.text
`;

const WIN_HELPERS = `
.bss
.balign 8
.Lxae_rt_state:
  .skip 8192
.Lxae_written:
  .skip 8
.text
.globl xae_sys_state
xae_sys_state:
  leaq .Lxae_rt_state(%rip), %rax
  ret
.globl xae_sys_page
xae_sys_page:
  subq $72, %rsp
  leaq 32(%rsp), %rcx
  call GetSystemInfo
  movl 36(%rsp), %eax
  addq $72, %rsp
  ret
.globl xae_sys_ram
xae_sys_ram:
  subq $104, %rsp
  movl $64, 32(%rsp)
  leaq 32(%rsp), %rcx
  call GlobalMemoryStatusEx
  movq 40(%rsp), %rax
  addq $104, %rsp
  ret
.globl xae_sys_map
xae_sys_map:
  movq %rcx, %rdx
  xorl %ecx, %ecx
  movl $0x2000, %r8d
  movl $0x01, %r9d
  subq $40, %rsp
  call VirtualAlloc
  addq $40, %rsp
  testq %rax, %rax
  jnz .Lxae_map_ok
  movq $-1, %rax
.Lxae_map_ok:
  ret
.globl xae_sys_commit
xae_sys_commit:
  movl $0x1000, %r8d
  movl $0x04, %r9d
  subq $40, %rsp
  call VirtualAlloc
  addq $40, %rsp
  ret
.globl xae_ld64
xae_ld64:
  movq (%rcx), %rax
  ret
.globl xae_st64
xae_st64:
  movq %rdx, (%rcx)
  xorl %eax, %eax
  ret
.globl xae_ld8
xae_ld8:
  movzbq (%rcx), %rax
  ret
.globl xae_st8
xae_st8:
  movb %dl, (%rcx)
  xorl %eax, %eax
  ret
.globl xae_sys_out
xae_sys_out:
  movq %rdx, %r8
  movq %rcx, %rdx
  movq %r8, %r10
  subq $56, %rsp
  movq %rdx, 40(%rsp)
  movq %r10, 48(%rsp)
  movl $-11, %ecx
  call GetStdHandle
  movq %rax, %rcx
  movq 40(%rsp), %rdx
  movq 48(%rsp), %r8
  leaq .Lxae_written(%rip), %r9
  movq $0, 32(%rsp)
  call WriteFile
  addq $56, %rsp
  ret
.globl xae_sys_err
xae_sys_err:
  movq %rdx, %r8
  movq %rcx, %rdx
  movq %r8, %r10
  subq $56, %rsp
  movq %rdx, 40(%rsp)
  movq %r10, 48(%rsp)
  movl $-12, %ecx
  call GetStdHandle
  movq %rax, %rcx
  movq 40(%rsp), %rdx
  movq 48(%rsp), %r8
  leaq .Lxae_written(%rip), %r9
  movq $0, 32(%rsp)
  call WriteFile
  addq $56, %rsp
  ret
.globl xae_sys_quit
xae_sys_quit:
  movq %rcx, %r10
  subq $40, %rsp
  movq %r10, %rcx
  call ExitProcess
.globl xae_sys_flush
xae_sys_flush:
  xorl %eax, %eax
  ret
.globl xae_sys_pid
xae_sys_pid:
  subq $40, %rsp
  call GetCurrentProcessId
  addq $40, %rsp
  ret
.globl xae_sys_open
xae_sys_open:
  movq $-1, %rax
  ret
.globl xae_sys_creat
xae_sys_creat:
  movq $-1, %rax
  ret
.globl xae_sys_read
xae_sys_read:
  movq $-1, %rax
  ret
.globl xae_sys_write
xae_sys_write:
  movq $-1, %rax
  ret
.globl xae_sys_close
xae_sys_close:
  xorl %eax, %eax
  ret
.globl xae_band
xae_band:
  movq %rcx, %rax
  andq %rdx, %rax
  ret
.globl xae_bor
xae_bor:
  movq %rcx, %rax
  orq %rdx, %rax
  ret
.globl xae_shr
xae_shr:
  movq %rcx, %rax
  movq %rdx, %rcx
  shrq %cl, %rax
  ret
.globl xae_shl
xae_shl:
  movq %rcx, %rax
  movq %rdx, %rcx
  shlq %cl, %rax
  ret
.globl xae_i_f64
xae_i_f64:
  cvtsi2sdq %rcx, %xmm0
  movq %xmm0, %rax
  ret
.globl xae_f64_eq
xae_f64_eq:
  movq %rcx, %xmm0
  movq %rdx, %xmm1
  xorl %eax, %eax
  ucomisd %xmm1, %xmm0
  jp 1f
  jne 1f
  movl $1, %eax
1:
  ret
.globl xae_fmt_f64
xae_fmt_f64:
  pushq %rbp
  movq %rsp, %rbp
  pushq %rbx
  pushq %r12
  movq %rdx, %rbx
  movq %rcx, %r12
  movq %r12, %xmm0
  ucomisd %xmm0, %xmm0
  jp .Lxae_fmt_nan
  movq %r12, %rax
  movabsq $9223372036854775807, %rcx
  andq %rcx, %rax
  movabsq $9218868437227405312, %rcx
  cmpq %rcx, %rax
  je .Lxae_fmt_inf
  movabsq $-9223372036854775808, %rax
  cmpq %rax, %r12
  je .Lxae_fmt_zero
  subq $48, %rsp
  movq %rbx, %rcx
  movq $64, %rdx
  leaq .Lxae_gfmt(%rip), %r8
  movq %r12, %xmm3
  movq %r12, %r9
  call snprintf
  addq $48, %rsp
  popq %r12
  popq %rbx
  popq %rbp
  ret
.Lxae_fmt_nan:
  movl $0x4e614e, (%rbx)
  movl $3, %eax
  popq %r12
  popq %rbx
  popq %rbp
  ret
.Lxae_fmt_inf:
  testq %r12, %r12
  js .Lxae_fmt_ninf
  movabsq $8751735898823355977, %rax
  movq %rax, (%rbx)
  movl $8, %eax
  popq %r12
  popq %rbx
  popq %rbp
  ret
.Lxae_fmt_ninf:
  movb $45, (%rbx)
  movabsq $8751735898823355977, %rax
  movq %rax, 1(%rbx)
  movl $9, %eax
  popq %r12
  popq %rbx
  popq %rbp
  ret
.Lxae_fmt_zero:
  movb $48, (%rbx)
  movl $1, %eax
  popq %r12
  popq %rbx
  popq %rbp
  ret
.section .rodata
.Lxae_gfmt:
  .asciz "%.12g"
.text
`;

const X64_HELPERS = `
.bss
.balign 8
.Lxae_rt_state:
  .skip 8192
.text
.globl xae_sys_state
xae_sys_state:
  leaq .Lxae_rt_state(%rip), %rax
  ret
.globl xae_sys_page
xae_sys_page:
  movl $30, %edi
  call sysconf@PLT
  ret
.globl xae_sys_ram
xae_sys_ram:
  subq $128, %rsp
  movq %rsp, %rdi
  call sysinfo@PLT
  movq 32(%rsp), %rax
  movl 104(%rsp), %ecx
  imulq %rcx, %rax
  addq $128, %rsp
  ret
.globl xae_sys_map
xae_sys_map:
  movq %rdi, %rsi
  xorl %edi, %edi
  xorl %edx, %edx
  movq $34, %r10
  movq $-1, %r8
  xorl %r9d, %r9d
  movq $9, %rax
  syscall
  ret
.globl xae_sys_commit
xae_sys_commit:
  movq $3, %rdx
  movq $10, %rax
  syscall
  ret
.globl xae_ld64
xae_ld64:
  movq (%rdi), %rax
  ret
.globl xae_st64
xae_st64:
  movq %rsi, (%rdi)
  xorl %eax, %eax
  ret
.globl xae_ld8
xae_ld8:
  movzbq (%rdi), %rax
  ret
.globl xae_st8
xae_st8:
  movb %sil, (%rdi)
  xorl %eax, %eax
  ret
.globl xae_sys_out
xae_sys_out:
  movq %rsi, %rdx
  movq %rdi, %rsi
  movq $1, %rdi
  movq $1, %rax
  syscall
  ret
.globl xae_sys_err
xae_sys_err:
  movq %rsi, %rdx
  movq %rdi, %rsi
  movq $2, %rdi
  movq $1, %rax
  syscall
  ret
.globl xae_sys_quit
xae_sys_quit:
  movq $60, %rax
  syscall
.globl xae_sys_flush
xae_sys_flush:
  xorl %edi, %edi
  call fflush@PLT
  ret
.globl xae_sys_pid
xae_sys_pid:
  movq $39, %rax
  syscall
  ret
.globl xae_sys_open
xae_sys_open:
  movq %rdi, %r10
  movq $2, %rax
  movq %r10, %rdi
  xorl %esi, %esi
  syscall
  ret
.globl xae_sys_creat
xae_sys_creat:
  movq %rdi, %r10
  movq $2, %rax
  movq %r10, %rdi
  movq $577, %rsi
  movq $420, %rdx
  syscall
  ret
.globl xae_sys_read
xae_sys_read:
  movq %rdx, %r10
  movq %rsi, %r11
  movq %rdi, %r9
  movq $0, %rax
  movq %r9, %rdi
  movq %r11, %rsi
  movq %r10, %rdx
  syscall
  ret
.globl xae_sys_write
xae_sys_write:
  movq %rdx, %r10
  movq %rsi, %r11
  movq %rdi, %r9
  movq $1, %rax
  movq %r9, %rdi
  movq %r11, %rsi
  movq %r10, %rdx
  syscall
  ret
.globl xae_sys_close
xae_sys_close:
  movq $3, %rax
  syscall
  ret
.globl xae_band
xae_band:
  movq %rdi, %rax
  andq %rsi, %rax
  ret
.globl xae_bor
xae_bor:
  movq %rdi, %rax
  orq %rsi, %rax
  ret
.globl xae_shr
xae_shr:
  movq %rdi, %rax
  movq %rsi, %rcx
  shrq %cl, %rax
  ret
.globl xae_shl
xae_shl:
  movq %rdi, %rax
  movq %rsi, %rcx
  shlq %cl, %rax
  ret
.globl xae_i_f64
xae_i_f64:
  cvtsi2sdq %rdi, %xmm0
  movq %xmm0, %rax
  ret
.globl xae_f64_eq
xae_f64_eq:
  movq %rdi, %xmm0
  movq %rsi, %xmm1
  xorl %eax, %eax
  ucomisd %xmm1, %xmm0
  jp 1f
  jne 1f
  movl $1, %eax
1:
  ret
.globl xae_fmt_f64
xae_fmt_f64:
  pushq %rbp
  movq %rsp, %rbp
  pushq %rbx
  movq %rsi, %rbx
  movq %rdi, %xmm0
  ucomisd %xmm0, %xmm0
  jp .Lxae_fmt_nan
  movq %rdi, %rax
  movabsq $9223372036854775807, %rcx
  andq %rcx, %rax
  movabsq $9218868437227405312, %rcx
  cmpq %rcx, %rax
  je .Lxae_fmt_inf
  movabsq $-9223372036854775808, %rax
  cmpq %rax, %rdi
  je .Lxae_fmt_zero
  subq $24, %rsp
  movq %rbx, %rdi
  movq $64, %rsi
  leaq .Lxae_gfmt(%rip), %rdx
  movb $1, %al
  call snprintf@PLT
  addq $24, %rsp
  popq %rbx
  popq %rbp
  ret
.Lxae_fmt_nan:
  movl $0x4e614e, (%rbx)
  movl $3, %eax
  popq %rbx
  popq %rbp
  ret
.Lxae_fmt_inf:
  testq %rdi, %rdi
  js .Lxae_fmt_ninf
  movabsq $8751735898823355977, %rax
  movq %rax, (%rbx)
  movl $8, %eax
  popq %rbx
  popq %rbp
  ret
.Lxae_fmt_ninf:
  movb $45, (%rbx)
  movabsq $8751735898823355977, %rax
  movq %rax, 1(%rbx)
  movl $9, %eax
  popq %rbx
  popq %rbp
  ret
.Lxae_fmt_zero:
  movb $48, (%rbx)
  movl $1, %eax
  popq %rbx
  popq %rbp
  ret
.section .rodata
.Lxae_gfmt:
  .asciz "%.12g"
.text
`;

const ARM_HELPERS = `
.bss
.balign 8
.Lxae_rt_state:
  .skip 8192
.text
.globl xae_sys_state
xae_sys_state:
  adrp x0, .Lxae_rt_state
  add x0, x0, :lo12:.Lxae_rt_state
  ret
.globl xae_sys_page
xae_sys_page:
  stp x29, x30, [sp, #-16]!
  mov x0, #30
  bl sysconf
  ldp x29, x30, [sp], #16
  ret
.globl xae_sys_ram
xae_sys_ram:
  stp x29, x30, [sp, #-16]!
  sub sp, sp, #128
  mov x0, sp
  bl sysinfo
  ldr x1, [sp, #32]
  ldr w2, [sp, #104]
  mul x0, x1, x2
  add sp, sp, #128
  ldp x29, x30, [sp], #16
  ret
.globl xae_sys_map
xae_sys_map:
  mov x1, x0
  mov x0, #0
  mov x2, #0
  mov x3, #34
  mov x4, #-1
  mov x5, #0
  mov x8, #222
  svc #0
  ret
.globl xae_sys_commit
xae_sys_commit:
  mov x2, #3
  mov x8, #226
  svc #0
  ret
.globl xae_ld64
xae_ld64:
  ldr x0, [x0]
  ret
.globl xae_st64
xae_st64:
  str x1, [x0]
  mov x0, #0
  ret
.globl xae_ld8
xae_ld8:
  ldrb w0, [x0]
  ret
.globl xae_st8
xae_st8:
  strb w1, [x0]
  mov x0, #0
  ret
.globl xae_sys_out
xae_sys_out:
  mov x2, x1
  mov x1, x0
  mov x0, #1
  mov x8, #64
  svc #0
  ret
.globl xae_sys_err
xae_sys_err:
  mov x2, x1
  mov x1, x0
  mov x0, #2
  mov x8, #64
  svc #0
  ret
.globl xae_sys_quit
xae_sys_quit:
  mov x8, #93
  svc #0
.globl xae_sys_flush
xae_sys_flush:
  stp x29, x30, [sp, #-16]!
  mov x0, #0
  bl fflush
  ldp x29, x30, [sp], #16
  ret
.globl xae_sys_pid
xae_sys_pid:
  mov x8, #172
  svc #0
  ret
.globl xae_sys_open
xae_sys_open:
  mov x1, x0
  mov x0, #-100
  mov x2, #0
  mov x3, #0
  mov x8, #56
  svc #0
  ret
.globl xae_sys_creat
xae_sys_creat:
  mov x1, x0
  mov x0, #-100
  mov x2, #577
  mov x3, #420
  mov x8, #56
  svc #0
  ret
.globl xae_sys_read
xae_sys_read:
  mov x8, #63
  svc #0
  ret
.globl xae_sys_write
xae_sys_write:
  mov x8, #64
  svc #0
  ret
.globl xae_sys_close
xae_sys_close:
  mov x8, #57
  svc #0
  ret
.globl xae_band
xae_band:
  and x0, x0, x1
  ret
.globl xae_bor
xae_bor:
  orr x0, x0, x1
  ret
.globl xae_shr
xae_shr:
  lsr x0, x0, x1
  ret
.globl xae_shl
xae_shl:
  lsl x0, x0, x1
  ret
.globl xae_i_f64
xae_i_f64:
  scvtf d0, x0
  fmov x0, d0
  ret
.globl xae_f64_eq
xae_f64_eq:
  fmov d0, x0
  fmov d1, x1
  fcmp d0, d1
  cset x0, eq
  ret
.globl xae_fmt_f64
xae_fmt_f64:
  stp x29, x30, [sp, #-32]!
  stp x19, x20, [sp, #16]
  mov x19, x0
  mov x20, x1
  fmov d0, x19
  fcmp d0, d0
  b.vs .Lxae_fmt_nan
  mov x2, #0x7fffffffffffffff
  and x2, x19, x2
  mov x3, #0x7ff0000000000000
  cmp x2, x3
  b.eq .Lxae_fmt_inf
  mov x2, #0x8000000000000000
  cmp x19, x2
  b.eq .Lxae_fmt_zero
  mov x0, x20
  mov x1, #64
  adrp x2, .Lxae_gfmt
  add x2, x2, :lo12:.Lxae_gfmt
  bl snprintf
  ldp x19, x20, [sp, #16]
  ldp x29, x30, [sp], #32
  ret
.Lxae_fmt_nan:
  mov w2, #0x614e
  movk w2, #0x4e, lsl #16
  str w2, [x20]
  mov x0, #3
  ldp x19, x20, [sp, #16]
  ldp x29, x30, [sp], #32
  ret
.Lxae_fmt_inf:
  tbnz x19, #63, .Lxae_fmt_ninf
  mov x2, #0x6e49
  movk x2, #0x6966, lsl #16
  movk x2, #0x696e, lsl #32
  movk x2, #0x7974, lsl #48
  str x2, [x20]
  mov x0, #8
  ldp x19, x20, [sp, #16]
  ldp x29, x30, [sp], #32
  ret
.Lxae_fmt_ninf:
  mov w2, #45
  strb w2, [x20]
  mov x2, #0x6e49
  movk x2, #0x6966, lsl #16
  movk x2, #0x696e, lsl #32
  movk x2, #0x7974, lsl #48
  stur x2, [x20, #1]
  mov x0, #9
  ldp x19, x20, [sp, #16]
  ldp x29, x30, [sp], #32
  ret
.Lxae_fmt_zero:
  mov w2, #48
  strb w2, [x20]
  mov x0, #1
  ldp x19, x20, [sp, #16]
  ldp x29, x30, [sp], #32
  ret
.section .rodata
.Lxae_gfmt:
  .asciz "%.12g"
.text
`;

const MAC_HELPERS = `
.zerofill __DATA,__bss,.Lxae_rt_state,8192,3
.section __TEXT,__text,regular,pure_instructions
.globl _xae_sys_state
.p2align 2
_xae_sys_state:
  adrp x0, .Lxae_rt_state@PAGE
  add x0, x0, .Lxae_rt_state@PAGEOFF
  ret
.globl _xae_sys_page
_xae_sys_page:
  stp x29, x30, [sp, #-16]!
  mov x0, #29
  bl _sysconf
  ldp x29, x30, [sp], #16
  ret
.globl _xae_sys_ram
_xae_sys_ram:
  stp x29, x30, [sp, #-16]!
  sub sp, sp, #32
  adrp x0, Lxae_hw_memsize@PAGE
  add x0, x0, Lxae_hw_memsize@PAGEOFF
  add x1, sp, #16
  mov x2, #8
  str x2, [sp, #8]
  add x2, sp, #8
  mov x3, #0
  mov x4, #0
  bl _sysctlbyname
  ldr x0, [sp, #16]
  add sp, sp, #32
  ldp x29, x30, [sp], #16
  ret
.globl _xae_sys_map
_xae_sys_map:
  stp x29, x30, [sp, #-16]!
  mov x1, x0
  mov x0, #0
  mov x2, #0
  mov x3, #4098
  mov x4, #-1
  mov x5, #0
  bl _mmap
  ldp x29, x30, [sp], #16
  ret
.globl _xae_sys_commit
_xae_sys_commit:
  stp x29, x30, [sp, #-16]!
  mov x2, #3
  bl _mprotect
  ldp x29, x30, [sp], #16
  ret
.globl _xae_ld64
_xae_ld64:
  ldr x0, [x0]
  ret
.globl _xae_st64
_xae_st64:
  str x1, [x0]
  mov x0, #0
  ret
.globl _xae_ld8
_xae_ld8:
  ldrb w0, [x0]
  ret
.globl _xae_st8
_xae_st8:
  strb w1, [x0]
  mov x0, #0
  ret
.globl _xae_sys_out
_xae_sys_out:
  stp x29, x30, [sp, #-16]!
  mov x2, x1
  mov x1, x0
  mov x0, #1
  bl _write
  ldp x29, x30, [sp], #16
  ret
.globl _xae_sys_err
_xae_sys_err:
  stp x29, x30, [sp, #-16]!
  mov x2, x1
  mov x1, x0
  mov x0, #2
  bl _write
  ldp x29, x30, [sp], #16
  ret
.globl _xae_sys_quit
_xae_sys_quit:
  stp x29, x30, [sp, #-16]!
  bl _exit
.globl _xae_sys_flush
_xae_sys_flush:
  stp x29, x30, [sp, #-16]!
  mov x0, #0
  bl _fflush
  ldp x29, x30, [sp], #16
  ret
.globl _xae_sys_pid
_xae_sys_pid:
  stp x29, x30, [sp, #-16]!
  bl _getpid
  ldp x29, x30, [sp], #16
  ret
.globl _xae_sys_open
_xae_sys_open:
  mov x0, #-1
  ret
.globl _xae_sys_creat
_xae_sys_creat:
  mov x0, #-1
  ret
.globl _xae_sys_read
_xae_sys_read:
  mov x0, #-1
  ret
.globl _xae_sys_write
_xae_sys_write:
  mov x0, #-1
  ret
.globl _xae_sys_close
_xae_sys_close:
  mov x0, #0
  ret
.globl _xae_band
_xae_band:
  and x0, x0, x1
  ret
.globl _xae_bor
_xae_bor:
  orr x0, x0, x1
  ret
.globl _xae_shr
_xae_shr:
  lsr x0, x0, x1
  ret
.globl _xae_shl
_xae_shl:
  lsl x0, x0, x1
  ret
.globl _xae_i_f64
_xae_i_f64:
  scvtf d0, x0
  fmov x0, d0
  ret
.globl _xae_f64_eq
_xae_f64_eq:
  fmov d0, x0
  fmov d1, x1
  fcmp d0, d1
  cset x0, eq
  ret
.globl _xae_fmt_f64
_xae_fmt_f64:
  stp x29, x30, [sp, #-32]!
  stp x19, x20, [sp, #16]
  mov x19, x0
  mov x20, x1
  fmov d0, x19
  fcmp d0, d0
  b.vs .Lxae_fmt_nan
  mov x2, #0x7fffffffffffffff
  and x2, x19, x2
  mov x3, #0x7ff0000000000000
  cmp x2, x3
  b.eq .Lxae_fmt_inf
  mov x2, #0x8000000000000000
  cmp x19, x2
  b.eq .Lxae_fmt_zero
  mov x0, x20
  mov x1, #64
  adrp x2, Lxae_gfmt@PAGE
  add x2, x2, Lxae_gfmt@PAGEOFF
  bl _snprintf
  ldp x19, x20, [sp, #16]
  ldp x29, x30, [sp], #32
  ret
.Lxae_fmt_nan:
  mov w2, #0x614e
  movk w2, #0x4e, lsl #16
  str w2, [x20]
  mov x0, #3
  ldp x19, x20, [sp, #16]
  ldp x29, x30, [sp], #32
  ret
.Lxae_fmt_inf:
  tbnz x19, #63, .Lxae_fmt_ninf
  mov x2, #0x6e49
  movk x2, #0x6966, lsl #16
  movk x2, #0x696e, lsl #32
  movk x2, #0x7974, lsl #48
  str x2, [x20]
  mov x0, #8
  ldp x19, x20, [sp, #16]
  ldp x29, x30, [sp], #32
  ret
.Lxae_fmt_ninf:
  mov w2, #45
  strb w2, [x20]
  mov x2, #0x6e49
  movk x2, #0x6966, lsl #16
  movk x2, #0x696e, lsl #32
  movk x2, #0x7974, lsl #48
  stur x2, [x20, #1]
  mov x0, #9
  ldp x19, x20, [sp, #16]
  ldp x29, x30, [sp], #32
  ret
.Lxae_fmt_zero:
  mov w2, #48
  strb w2, [x20]
  mov x0, #1
  ldp x19, x20, [sp, #16]
  ldp x29, x30, [sp], #32
  ret
.section __TEXT,__const
Lxae_hw_memsize:
  .asciz "hw.memsize"
Lxae_gfmt:
  .asciz "%.12g"
`;
