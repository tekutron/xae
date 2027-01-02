import type { Insn } from "./box.ts";

type FnEmit = { name: string; params: number; locals: number; scratch: number; insns: Insn[]; refs?: number[]; plain?: boolean; raw?: boolean; legacy?: boolean };
type Image = { fns: FnEmit[]; main: FnEmit; host: boolean; strs: string[]; names: string[] };

const ARG = ["%rcx", "%rdx", "%r8", "%r9"];

function mem(slot: number): string {
  return `${-((slot + 1) * 8)}(%rbp)`;
}

function argHome(i: number): string {
  if (i < 4) return ARG[i];
  return `${48 + (i - 4) * 8}(%rbp)`;
}

function imm32(v: bigint): boolean {
  return v >= -0x80000000n && v <= 0x7fffffffn;
}

function immArith(kind: "addq" | "subq" | "imulq", v: bigint): string[] {
  if (imm32(v)) return [`${kind} $${v}, %rax`];
  return [`movabsq $${v}, %r10`, `${kind} %r10, %rax`];
}

function shield(): string[] {
  return ["movabsq $9007199254740991, %r10", "cmpq %r10, %rax", "jg xae_overflow", "movabsq $-9007199254740991, %r10", "cmpq %r10, %rax", "jl xae_overflow"];
}

let labels = 0;

function printFn(fn: FnEmit): string {
  const lines: string[] = [];
  const name = fn.name === "main" ? "main" : fn.name.startsWith("xaert_") || fn.name.startsWith("xae_") ? fn.name : `xae_${fn.name}`;
  const frame = Math.max(64, ((fn.locals + fn.scratch + 10) * 8 + 32 + 15) & ~15);
  lines.push(`.globl ${name}`, `${name}:`, "pushq %rbp", "movq %rsp, %rbp", `subq $${frame}, %rsp`);
  for (let i = 0; i < fn.params; i++) {
    lines.push(i < 4 ? `movq ${ARG[i]}, %rax` : `movq ${argHome(i)}, %rax`);
    if (!fn.refs?.includes(i) && !fn.raw) lines.push("movq %rax, %r10", "sarq $54, %r10", "cmpq $1, %r10", "je 1f", ...shield(), "1:");
    lines.push(`movq %rax, ${mem(i)}`);
  }
  const temp = (i: number) => mem(fn.locals + fn.scratch + i);
  for (const insn of fn.insns) {
    if (insn.op === "imm" || insn.op === "fimm") lines.push(`movabsq $${insn.op === "imm" ? insn.value : BigInt.asIntN(64, insn.bits)}, %rax`);
    else if (insn.op === "gload") lines.push(`movq .Lxae_g${insn.id}(%rip), %rax`);
    else if (insn.op === "gstore") lines.push(`movq %rax, .Lxae_g${insn.id}(%rip)`);
    else if (insn.op === "fnptr") lines.push(`leaq xae_${insn.name}(%rip), %rax`);
    else if (insn.op === "load") lines.push(`movq ${mem(insn.slot)}, %rax`);
    else if (insn.op === "store") {
      if (!insn.proven && !insn.ref && !fn.raw) lines.push("movq %rax, %r10", "sarq $54, %r10", "cmpq $1, %r10", "je 1f", ...shield(), "1:");
      lines.push(`movq %rax, ${mem(insn.slot)}`);
    } else if (insn.op === "add") lines.push(`addq ${mem(insn.slot)}, %rax`, "jo xae_overflow");
    else if (insn.op === "sub") lines.push(`subq ${mem(insn.slot)}, %rax`, "jo xae_overflow");
    else if (insn.op === "mul") lines.push(`imulq ${mem(insn.slot)}, %rax`, "jo xae_overflow");
    else if (insn.op === "addi") lines.push(...immArith("addq", insn.value), "jo xae_overflow");
    else if (insn.op === "subi") lines.push(...immArith("subq", insn.value), "jo xae_overflow");
    else if (insn.op === "muli") lines.push(...immArith("imulq", insn.value), "jo xae_overflow");
    else if (insn.op === "div" || insn.op === "rem") {
      lines.push(`movq ${mem(insn.slot)}, %r10`, "testq %r10, %r10", "jz xae_overflow", "cqto", "idivq %r10");
      if (insn.op === "rem") lines.push("movq %rdx, %rax");
    } else if (insn.op === "divi" || insn.op === "remi") {
      if (insn.value === 0n) lines.push("jmp xae_overflow");
      else {
        lines.push(`movabsq $${insn.value}, %r10`, "cqto", "idivq %r10");
        if (insn.op === "remi") lines.push("movq %rdx, %rax");
      }
    } else if (insn.op === "neg") lines.push("negq %rax", "jo xae_overflow");
    else if (insn.op === "cmp" || insn.op === "cmpi") {
      if (insn.op === "cmp") lines.push(`cmpq ${mem(insn.slot)}, %rax`);
      else if (imm32(insn.value)) lines.push(`cmpq $${insn.value}, %rax`);
      else lines.push(`movabsq $${insn.value}, %r11`, "cmpq %r11, %rax");
      const set = insn.cc === "lt" ? "setl" : insn.cc === "le" ? "setle" : insn.cc === "gt" ? "setg" : insn.cc === "ge" ? "setge" : insn.cc === "eq" ? "sete" : "setne";
      lines.push(`${set} %al`, "movzbq %al, %rax");
      if (!fn.legacy) lines.push("testq %rax, %rax", "leaq .Lxae_true(%rip), %r10", "leaq .Lxae_false(%rip), %rax", "cmovnzq %r10, %rax", "movabsq $18014398509481984, %r10", "orq %r10, %rax");
    } else if (insn.op === "i2f") lines.push("cvtsi2sdq %rax, %xmm0", "movq %xmm0, %rax");
    else if (insn.op === "fneg") lines.push("movabsq $-9223372036854775808, %r11", "xorq %r11, %rax");
    else if (insn.op === "fadd" || insn.op === "fsub" || insn.op === "fmul" || insn.op === "fdiv") {
      const op = insn.op === "fadd" ? "addsd" : insn.op === "fsub" ? "subsd" : insn.op === "fmul" ? "mulsd" : "divsd";
      lines.push("movq %rax, %xmm0");
      if (insn.op === "fdiv") lines.push(`movq ${mem(insn.slot)}, %xmm1`, "xorpd %xmm2, %xmm2", "ucomisd %xmm2, %xmm1", "je xae_overflow");
      lines.push(`${op} ${mem(insn.slot)}, %xmm0`, "movq %xmm0, %rax");
    } else if (insn.op === "fcmp") {
      const set = insn.cc === "lt" ? "setb" : insn.cc === "le" ? "setbe" : insn.cc === "gt" ? "seta" : insn.cc === "ge" ? "setae" : insn.cc === "eq" ? "sete" : "setne";
      lines.push("movq %rax, %xmm0", `ucomisd ${mem(insn.slot)}, %xmm0`, `${set} %al`, "movzbq %al, %rax");
      if (!fn.legacy) lines.push("testq %rax, %rax", "leaq .Lxae_true(%rip), %r10", "leaq .Lxae_false(%rip), %rax", "cmovnzq %r10, %rax", "movabsq $18014398509481984, %r10", "orq %r10, %rax");
    } else if (insn.op === "callptr") {
      lines.push("movq %rax, %r10");
      for (let i = 0; i < insn.n; i++) {
        if (i < 4) lines.push(`movq ${temp(i)}, ${ARG[i]}`);
        else lines.push(`movq ${temp(i)}, %rax`, `movq %rax, ${32 + (i - 4) * 8}(%rsp)`);
      }
      lines.push("call *%r10");
    } else if (insn.op === "fsqrt" || insn.op === "fexp" || insn.op === "flog" || insn.op === "ftanh") {
      const lib = insn.op === "fsqrt" ? "sqrt" : insn.op === "fexp" ? "exp" : insn.op === "flog" ? "log" : "tanh";
      lines.push("movq %rax, %xmm0", `call ${lib}`, "movq %xmm0, %rax");
    } else if (insn.op === "fllen") {
      lines.push("movabsq $18014398509481984, %r11", "subq %r11, %rax", "movq 8(%rax), %rax");
    } else if (insn.op === "flload") {
      lines.push("movabsq $18014398509481984, %r11", "subq %r11, %rax", `movq ${mem(insn.slot)}, %r10`);
      if (!insn.proven) {
        const bad = `.Lxae_fl${labels++}`;
        lines.push("cmpq $0, %r10", `jl ${bad}`, "cmpq 8(%rax), %r10", `jge ${bad}`, "movq 24(%rax), %r11", "movq (%r11,%r10,8), %rax", `jmp ${bad}e`, `${bad}:`, "movl $1, %ecx", "call exit", `${bad}e:`);
      } else lines.push("movq 24(%rax), %r11", "movq (%r11,%r10,8), %rax");
    } else if (insn.op === "flstore") {
      lines.push("movq %rax, %r9", `movq ${mem(insn.slot)}, %rax`, "movabsq $18014398509481984, %r11", "subq %r11, %rax", `movq ${mem(insn.index)}, %r10`);
      if (!insn.proven) {
        const bad = `.Lxae_fs${labels++}`;
        lines.push("cmpq $0, %r10", `jl ${bad}`, "cmpq 8(%rax), %r10", `jge ${bad}`, "movq 24(%rax), %r11", "movq %r9, (%r11,%r10,8)", `jmp ${bad}e`, `${bad}:`, "movl $1, %ecx", "call exit", `${bad}e:`);
      } else lines.push("movq 24(%rax), %r11", "movq %r9, (%r11,%r10,8)");
    } else if (insn.op === "arg") lines.push(`movq %rax, ${temp(insn.i)}`);
    else if (insn.op === "argslot") lines.push(`movq ${mem(insn.slot)}, %rax`, `movq %rax, ${temp(insn.i)}`);
    else if (insn.op === "call") {
      if (insn.direct) lines.push("movq %rax, %rcx");
      else for (let i = 0; i < insn.n; i++) {
        if (i < 4) lines.push(`movq ${temp(i)}, ${ARG[i]}`);
        else lines.push(`movq ${temp(i)}, %rax`, `movq %rax, ${32 + (i - 4) * 8}(%rsp)`);
      }
      const target = insn.foreign || insn.name.startsWith("xaert_") || insn.name.startsWith("xae_") ? insn.name : `xae_${insn.name}`;
      lines.push(`call ${target}`);
    } else if (insn.op === "say") {
      if (insn.ref || insn.dyn) lines.push("movq %rax, %rcx", "call xaert_say");
      else {
        if (!insn.proven && !fn.raw) lines.push("movq %rax, %r10", "sarq $54, %r10", "cmpq $1, %r10", "je 1f", ...shield(), "1:");
        const id = labels++;
        lines.push("movq %rax, %r8", "leaq .Lxae_true(%rip), %r10", "movabsq $18014398509481984, %r11", "orq %r11, %r10", "cmpq %r10, %r8", `je .Lxae_sayt${id}`);
        lines.push("leaq .Lxae_false(%rip), %r10", "orq %r11, %r10", "cmpq %r10, %r8", `je .Lxae_sayf${id}`);
        lines.push("movq %r8, %rdx", "leaq .Lxae_fmt(%rip), %rcx", "call printf", `jmp .Lxae_sayd${id}`);
        lines.push(`.Lxae_sayt${id}:`, "leaq .Lxae_true_text(%rip), %rcx", "call puts", `jmp .Lxae_sayd${id}`);
        lines.push(`.Lxae_sayf${id}:`, "leaq .Lxae_false_text(%rip), %rcx", "call puts", `.Lxae_sayd${id}:`);
      }
    } else if (insn.op === "fsay") {
      const id = labels++;
      lines.push("movq %rax, %xmm0", "ucomisd %xmm0, %xmm0", `jp .Lxae_fnan${id}`);
      lines.push("movabsq $9223372036854775807, %r10", "andq %rax, %r10", "movabsq $9218868437227405312, %r11", "cmpq %r11, %r10", `je .Lxae_finf${id}`);
      lines.push("movabsq $-9223372036854775808, %r10", "cmpq %r10, %rax", `je .Lxae_fz${id}`);
      lines.push("movq %rax, %xmm1", "movq %rax, %rdx", "leaq .Lxae_ffmt(%rip), %rcx", "call printf", `jmp .Lxae_fd${id}`);
      lines.push(`.Lxae_fnan${id}:`, "leaq .Lxae_nan(%rip), %rcx", "call puts", `jmp .Lxae_fd${id}`);
      lines.push(`.Lxae_finf${id}:`, "testq %rax, %rax", `js .Lxae_fninf${id}`, "leaq .Lxae_inf(%rip), %rcx", "call puts", `jmp .Lxae_fd${id}`);
      lines.push(`.Lxae_fninf${id}:`, "leaq .Lxae_ninf(%rip), %rcx", "call puts", `jmp .Lxae_fd${id}`);
      lines.push(`.Lxae_fz${id}:`, "leaq .Lxae_fmt(%rip), %rcx", "xorl %edx, %edx", "call printf", `.Lxae_fd${id}:`);
    } else if (insn.op === "ret") {
      if (!insn.proven && !insn.ref && !fn.raw) lines.push("movq %rax, %r10", "sarq $54, %r10", "cmpq $1, %r10", "je 1f", ...shield(), "1:");
      lines.push("leave", "ret");
    } else if (insn.op === "label") lines.push(`${insn.name}:`);
    else if (insn.op === "jmp") lines.push(`jmp ${insn.name}`);
    else if (insn.op === "jz") lines.push("testq %rax, %rax", `jz ${insn.name}`);
    else if (insn.op === "jfalse") lines.push("leaq .Lxae_false(%rip), %r10", "movabsq $18014398509481984, %r11", "orq %r11, %r10", "cmpq %r10, %rax", `je ${insn.name}`, "leaq .Lxae_null(%rip), %r10", "orq %r11, %r10", "cmpq %r10, %rax", `je ${insn.name}`);
    else if (insn.op === "jf" || insn.op === "jfi") {
      if (insn.op === "jf") lines.push(`cmpq ${mem(insn.slot)}, %rax`);
      else if (imm32(insn.value)) lines.push(`cmpq $${insn.value}, %rax`);
      else lines.push(`movabsq $${insn.value}, %r11`, "cmpq %r11, %rax");
      const jump = insn.cc === "lt" ? "jge" : insn.cc === "le" ? "jg" : insn.cc === "gt" ? "jle" : insn.cc === "ge" ? "jl" : insn.cc === "eq" ? "jne" : "je";
      lines.push(`${jump} ${insn.name}`);
    } else if (insn.op === "inrange") lines.push(`movq ${mem(insn.slot)}, %rax`, ...shield(), `movq %rax, ${mem(insn.slot)}`);
    else if (insn.op === "trap") lines.push("jmp xae_overflow");
    else if (insn.op === "sumto") {
      const id = labels++;
      lines.push("cmpq $0, %rax", `jle .Lxae_wz${id}`, "movq %rax, %r10", "subq $1, %r10", "mulq %r10", "shrdq $1, %rdx, %rax", "cmpq $1, %rdx", `ja xae_overflow`, "movabsq $9007199254740991, %r8", "cmpq %r8, %rax", `ja xae_overflow`, `jmp .Lxae_wd${id}`, `.Lxae_wz${id}:`, "xorl %eax, %eax", `.Lxae_wd${id}:`);
    } else if (insn.op === "trial" || insn.op === "pcount") {
      const id = labels++;
      if (insn.op === "pcount") lines.push(`movq ${mem(insn.slot)}, %rax`);
      lines.push(
        "cmpq $2, %rax",
        `jle .Lxae_wtz${id}`,
        "movq %rax, %r8",
        "xorl %r9d, %r9d",
        "movl $2, %r10d",
        `.Lxae_wto${id}:`,
        "cmpq %r8, %r10",
        `jge .Lxae_wtd${id}`,
        "movl $2, %r11d",
        `.Lxae_wti${id}:`,
        "movq %r11, %rax",
        "imulq %r11, %rax",
        "cmpq %r10, %rax",
        `jg .Lxae_wty${id}`,
        "movq %r10, %rax",
        "cqto",
        "idivq %r11",
        "testq %rdx, %rdx",
        `jz .Lxae_wtn${id}`,
        "addq $1, %r11",
        `jmp .Lxae_wti${id}`,
        `.Lxae_wty${id}:`,
        "addq $1, %r9",
        `.Lxae_wtn${id}:`,
        "addq $1, %r10",
        `jmp .Lxae_wto${id}`,
        `.Lxae_wtd${id}:`,
        "movq %r9, %rax",
        `jmp .Lxae_wte${id}`,
        `.Lxae_wtz${id}:`,
        "xorl %eax, %eax",
        `.Lxae_wte${id}:`,
      );
    } else if (insn.op === "stepsum") {
      const id = labels++;
      lines.push(
        `.Lxae_wss${id}:`,
        `movq ${mem(insn.ind)}, %r10`,
        `cmpq ${mem(insn.bound)}, %r10`,
        `jge .Lxae_wsse${id}`,
        `addq %r10, ${mem(insn.acc)}`,
        `addq $1, ${mem(insn.ind)}`,
        `jmp .Lxae_wss${id}`,
        `.Lxae_wsse${id}:`,
      );
    }
    else if (insn.op === "lit") lines.push(`leaq .Lxae_s${insn.id}(%rip), %rax`, "movabsq $18014398509481984, %r9", "orq %r9, %rax");
    else if (insn.op === "nul") lines.push("leaq .Lxae_null(%rip), %rax", "movabsq $18014398509481984, %r9", "orq %r9, %rax");
    else if (insn.op === "btrue") lines.push("leaq .Lxae_true(%rip), %rax", "movabsq $18014398509481984, %r9", "orq %r9, %rax");
    else if (insn.op === "bfalse") lines.push("leaq .Lxae_false(%rip), %rax", "movabsq $18014398509481984, %r9", "orq %r9, %rax");
    else if (insn.op === "not") {
      if (fn.legacy) lines.push("testq %rax, %rax", "sete %al", "movzbq %al, %rax");
      else lines.push("movq %rax, %r8", "leaq .Lxae_false(%rip), %r9", "movabsq $18014398509481984, %r10", "orq %r10, %r9", "xorl %eax, %eax", "cmpq %r9, %r8", "sete %al", "leaq .Lxae_null(%rip), %r9", "orq %r10, %r9", "cmpq %r9, %r8", "sete %r9b", "orb %r9b, %al", "movzbq %al, %rax", "testq %rax, %rax", "leaq .Lxae_true(%rip), %r10", "leaq .Lxae_false(%rip), %rax", "cmovnzq %r10, %rax", "movabsq $18014398509481984, %r10", "orq %r10, %rax");
    }
    else if (insn.op !== "shield") lines.push("ud2");
  }
  return lines.map((line) => (line.endsWith(":") ? line : `  ${line}`)).join("\n");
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

export function assembleWin64(image: Image): string {
  return [
    ".section .rodata",
    ".Lxae_fmt:",
    '  .asciz "%lld\\n"',
    ".Lxae_ffmt:",
    '  .asciz "%.16g\\n"',
    ".Lxae_nan:",
    '  .asciz "NaN"',
    ".Lxae_inf:",
    '  .asciz "Infinity"',
    ".Lxae_ninf:",
    '  .asciz "-Infinity"',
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
    ...image.strs.flatMap((text, i) => [".balign 8", `.Lxae_s${i}:`, "  .quad 1", `  .quad ${textPoints(text)}`, `  .asciz "${gasText(text)}"`]),
    ".bss",
    ...Array.from({ length: 64 }, (_, id) => `.Lxae_g${id}:\n  .quad 0`),
    ".text",
    ...image.fns.map(printFn),
    ...(image.host ? [printFn(image.main)] : []),
    ".globl xae_overflow",
    "xae_overflow:",
    "  subq $40, %rsp",
    "  movl $1, %ecx",
    "  call exit",
    "",
  ].join("\n");
}
