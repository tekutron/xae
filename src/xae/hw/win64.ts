import type { Insn } from "./box.ts";

type FnEmit = { name: string; params: number; locals: number; scratch: number; insns: Insn[]; refs?: number[]; plain?: boolean; raw?: boolean };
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
    if (!fn.refs?.includes(i) && !fn.raw) lines.push(...shield());
    lines.push(`movq %rax, ${mem(i)}`);
  }
  const temp = (i: number) => mem(fn.locals + fn.scratch + i);
  for (const insn of fn.insns) {
    if (insn.op === "imm" || insn.op === "fimm") lines.push(`movabsq $${insn.op === "imm" ? insn.value : BigInt.asIntN(64, insn.bits)}, %rax`);
    else if (insn.op === "load") lines.push(`movq ${mem(insn.slot)}, %rax`);
    else if (insn.op === "store") {
      if (!insn.proven && !insn.ref && !fn.raw) lines.push(...shield());
      lines.push(`movq %rax, ${mem(insn.slot)}`);
    } else if (insn.op === "add") lines.push(`addq ${mem(insn.slot)}, %rax`);
    else if (insn.op === "sub") lines.push(`subq ${mem(insn.slot)}, %rax`);
    else if (insn.op === "mul") lines.push(`imulq ${mem(insn.slot)}, %rax`);
    else if (insn.op === "addi") lines.push(...immArith("addq", insn.value));
    else if (insn.op === "subi") lines.push(...immArith("subq", insn.value));
    else if (insn.op === "muli") lines.push(...immArith("imulq", insn.value));
    else if (insn.op === "div" || insn.op === "rem") {
      lines.push(`movq ${mem(insn.slot)}, %r10`, "testq %r10, %r10", "jz xae_overflow", "cqto", "idivq %r10");
      if (insn.op === "rem") lines.push("movq %rdx, %rax");
    } else if (insn.op === "divi" || insn.op === "remi") {
      if (insn.value === 0n) lines.push("jmp xae_overflow");
      else {
        lines.push(`movabsq $${insn.value}, %r10`, "cqto", "idivq %r10");
        if (insn.op === "remi") lines.push("movq %rdx, %rax");
      }
    } else if (insn.op === "neg") lines.push("negq %rax");
    else if (insn.op === "cmp" || insn.op === "cmpi") {
      if (insn.op === "cmp") lines.push(`cmpq ${mem(insn.slot)}, %rax`);
      else if (imm32(insn.value)) lines.push(`cmpq $${insn.value}, %rax`);
      else lines.push(`movabsq $${insn.value}, %r11`, "cmpq %r11, %rax");
      const set = insn.cc === "lt" ? "setl" : insn.cc === "le" ? "setle" : insn.cc === "gt" ? "setg" : insn.cc === "ge" ? "setge" : insn.cc === "eq" ? "sete" : "setne";
      lines.push(`${set} %al`, "movzbq %al, %rax");
    } else if (insn.op === "i2f") lines.push("cvtsi2sdq %rax, %xmm0", "movq %xmm0, %rax");
    else if (insn.op === "fneg") lines.push("movabsq $-9223372036854775808, %r11", "xorq %r11, %rax");
    else if (insn.op === "fadd" || insn.op === "fsub" || insn.op === "fmul" || insn.op === "fdiv") {
      const op = insn.op === "fadd" ? "addsd" : insn.op === "fsub" ? "subsd" : insn.op === "fmul" ? "mulsd" : "divsd";
      lines.push("movq %rax, %xmm0", `${op} ${mem(insn.slot)}, %xmm0`, "movq %xmm0, %rax");
    } else if (insn.op === "fcmp") {
      const set = insn.cc === "lt" ? "setb" : insn.cc === "le" ? "setbe" : insn.cc === "gt" ? "seta" : insn.cc === "ge" ? "setae" : insn.cc === "eq" ? "sete" : "setne";
      lines.push("movq %rax, %xmm0", `ucomisd ${mem(insn.slot)}, %xmm0`, `${set} %al`, "movzbq %al, %rax");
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
      for (let i = 0; i < insn.n; i++) {
        if (i < 4) lines.push(`movq ${temp(i)}, ${ARG[i]}`);
        else lines.push(`movq ${temp(i)}, %rax`, `movq %rax, ${32 + (i - 4) * 8}(%rsp)`);
      }
      const target = insn.foreign || insn.name.startsWith("xaert_") || insn.name.startsWith("xae_") ? insn.name : `xae_${insn.name}`;
      lines.push(`call ${target}`);
    } else if (insn.op === "say") {
      if (insn.ref || insn.dyn) lines.push("movq %rax, %rcx", "call xaert_say");
      else lines.push("movq %rax, %rdx", "leaq .Lxae_fmt(%rip), %rcx", "call printf");
    } else if (insn.op === "fsay") {
      lines.push("movq %rax, %xmm1", "movq %rax, %rdx", "leaq .Lxae_ffmt(%rip), %rcx", "call printf");
    } else if (insn.op === "ret") {
      if (!insn.proven && !insn.ref && !fn.raw) lines.push(...shield());
      lines.push("leave", "ret");
    } else if (insn.op === "label") lines.push(`${insn.name}:`);
    else if (insn.op === "jmp") lines.push(`jmp ${insn.name}`);
    else if (insn.op === "jz") lines.push("testq %rax, %rax", `jz ${insn.name}`);
    else if (insn.op === "jf" || insn.op === "jfi") {
      if (insn.op === "jf") lines.push(`cmpq ${mem(insn.slot)}, %rax`);
      else if (imm32(insn.value)) lines.push(`cmpq $${insn.value}, %rax`);
      else lines.push(`movabsq $${insn.value}, %r11`, "cmpq %r11, %rax");
      const jump = insn.cc === "lt" ? "jge" : insn.cc === "le" ? "jg" : insn.cc === "gt" ? "jle" : insn.cc === "ge" ? "jl" : insn.cc === "eq" ? "jne" : "je";
      lines.push(`${jump} ${insn.name}`);
    } else if (insn.op === "inrange") lines.push(`movq ${mem(insn.slot)}, %rax`, ...shield(), `movq %rax, ${mem(insn.slot)}`);
    else if (insn.op === "trap") lines.push("jmp xae_overflow");
    else if (insn.op === "lit") lines.push(`leaq .Lxae_s${insn.id}(%rip), %rax`, "movabsq $18014398509481984, %r9", "orq %r9, %rax");
    else if (insn.op === "nul") lines.push("leaq .Lxae_null(%rip), %rax", "movabsq $18014398509481984, %r9", "orq %r9, %rax");
    else if (insn.op === "not") lines.push("testq %rax, %rax", "sete %al", "movzbq %al, %rax");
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
    ".balign 8",
    ".Lxae_null:",
    "  .quad 5",
    "  .quad 0",
    ...image.strs.flatMap((text, i) => [".balign 8", `.Lxae_s${i}:`, "  .quad 1", `  .quad ${textPoints(text)}`, `  .asciz "${gasText(text)}"`]),
    ".text",
    ...image.fns.map(printFn),
    ...(image.host ? [printFn(image.main)] : []),
    ".globl xae_overflow",
    "xae_overflow:",
    "  movl $1, %ecx",
    "  call exit",
    "",
  ].join("\n");
}
