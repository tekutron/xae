import type { Insn } from "./box.ts";

type FnEmit = { name: string; params: number; locals: number; scratch: number; insns: Insn[]; refs?: number[]; plain?: boolean; raw?: boolean };
type Image = { fns: FnEmit[]; main: FnEmit; host: boolean; strs: string[]; names: string[] };

const ARG = ["%rcx", "%rdx", "%r8", "%r9"];

function mem(slot: number): string {
  return `${-((slot + 1) * 8)}(%rbp)`;
}

function shield(): string[] {
  return ["movabsq $9007199254740991, %r10", "cmpq %r10, %rax", "jg xae_overflow", "movabsq $-9007199254740991, %r10", "cmpq %r10, %rax", "jl xae_overflow"];
}

function printFn(fn: FnEmit): string {
  const lines: string[] = [];
  const name = fn.name === "main" ? "main" : fn.name.startsWith("xaert_") ? fn.name : `xae_${fn.name}`;
  const frame = Math.max(48, ((fn.locals + fn.scratch + 8) * 8 + 32 + 15) & ~15);
  lines.push(`.globl ${name}`, `${name}:`, "pushq %rbp", "movq %rsp, %rbp", `subq $${frame}, %rsp`);
  for (let i = 0; i < fn.params; i++) {
    lines.push(`movq ${ARG[i]}, %rax`);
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
    else if (insn.op === "addi") lines.push(`addq $${insn.value}, %rax`);
    else if (insn.op === "subi") lines.push(`subq $${insn.value}, %rax`);
    else if (insn.op === "cmp" || insn.op === "cmpi") {
      lines.push(insn.op === "cmp" ? `cmpq ${mem(insn.slot)}, %rax` : `cmpq $${insn.value}, %rax`);
      const set = insn.cc === "lt" ? "setl" : insn.cc === "le" ? "setle" : insn.cc === "gt" ? "setg" : insn.cc === "ge" ? "setge" : insn.cc === "eq" ? "sete" : "setne";
      lines.push(`${set} %al`, "movzbq %al, %rax");
    } else if (insn.op === "i2f") lines.push("cvtsi2sdq %rax, %xmm0", "movq %xmm0, %rax");
    else if (insn.op === "fadd" || insn.op === "fsub" || insn.op === "fmul" || insn.op === "fdiv") {
      const op = insn.op === "fadd" ? "addsd" : insn.op === "fsub" ? "subsd" : insn.op === "fmul" ? "mulsd" : "divsd";
      lines.push("movq %rax, %xmm0", `${op} ${mem(insn.slot)}, %xmm0`, "movq %xmm0, %rax");
    } else if (insn.op === "arg") lines.push(`movq %rax, ${temp(insn.i)}`);
    else if (insn.op === "call") {
      for (let i = 0; i < insn.n; i++) lines.push(`movq ${temp(i)}, ${ARG[i]}`);
      lines.push(`call ${insn.foreign || insn.name.startsWith("xaert_") ? insn.name : `xae_${insn.name}`}`);
    } else if (insn.op === "say") {
      lines.push("movq %rax, %rdx", "leaq .Lxae_fmt(%rip), %rcx", "call printf");
    } else if (insn.op === "fsay") {
      lines.push("movq %rax, %xmm1", "leaq .Lxae_ffmt(%rip), %rcx", "call printf");
    } else if (insn.op === "ret") lines.push("leave", "ret");
    else if (insn.op === "label") lines.push(`${insn.name}:`);
    else if (insn.op === "jmp") lines.push(`jmp ${insn.name}`);
    else if (insn.op === "jz") lines.push("testq %rax, %rax", `jz ${insn.name}`);
    else if (insn.op === "jf" || insn.op === "jfi") {
      lines.push(insn.op === "jf" ? `cmpq ${mem(insn.slot)}, %rax` : `cmpq $${insn.value}, %rax`);
      const jump = insn.cc === "lt" ? "jge" : insn.cc === "le" ? "jg" : insn.cc === "gt" ? "jle" : insn.cc === "ge" ? "jl" : insn.cc === "eq" ? "jne" : "je";
      lines.push(`${jump} ${insn.name}`);
    } else if (insn.op !== "shield") lines.push("ud2");
  }
  return lines.map((line) => (line.endsWith(":") ? line : `  ${line}`)).join("\n");
}

export function assembleWin64(image: Image): string {
  return [
    ".section .rodata",
    ".Lxae_fmt:",
    '  .asciz "%lld\\n"',
    ".Lxae_ffmt:",
    '  .asciz "%.16g\\n"',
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
