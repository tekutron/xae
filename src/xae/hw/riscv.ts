import type { Insn } from "./box.ts";

type FnEmit = { name: string; params: number; locals: number; scratch: number; insns: Insn[]; refs?: number[]; plain?: boolean; raw?: boolean };
type Image = { fns: FnEmit[]; main: FnEmit; host: boolean; strs: string[]; names: string[] };

const ARG = ["a0", "a1", "a2", "a3", "a4", "a5"];
const CC: Record<string, string> = { lt: "lt", le: "le", gt: "gt", ge: "ge", eq: "eq", ne: "ne" };

function bytes(fn: FnEmit): number {
  const raw = (fn.locals + fn.scratch + 6) * 8;
  return Math.max(16, (raw + 15) & ~15);
}

function mem(slot: number): string {
  return `${-((slot + 1) * 8)}(s0)`;
}

function shield(): string[] {
  return [
    "li t0, 9007199254740991",
    "bgt a0, t0, xae_overflow",
    "li t0, -9007199254740991",
    "blt a0, t0, xae_overflow",
  ];
}

let serial = 0;

function printFn(fn: FnEmit): string {
  const lines: string[] = [];
  const name = fn.name === "main" ? "main" : fn.name.startsWith("xaert_") ? fn.name : `xae_${fn.name}`;
  const trap = "xae_overflow";
  lines.push(`.globl ${name}`, `${name}:`);
  lines.push("addi sp, sp, -16", "sd ra, 8(sp)", "sd s0, 0(sp)", "mv s0, sp", `addi sp, sp, -${bytes(fn)}`);
  for (let i = 0; i < fn.params; i++) {
    if (fn.refs?.includes(i)) lines.push(`sd ${ARG[i]}, ${mem(i)}`);
    else lines.push(`mv a0, ${ARG[i]}`, ...(fn.raw ? [] : shield()), `sd a0, ${mem(i)}`);
  }
  const temp = (i: number) => mem(fn.locals + fn.scratch + i);
  for (const insn of fn.insns) {
    if (insn.op === "imm" || insn.op === "fimm") lines.push(`li a0, ${insn.op === "imm" ? insn.value : BigInt.asIntN(64, insn.bits)}`);
    else if (insn.op === "fnptr") lines.push(`lla a0, xae_${insn.name}`);
    else if (insn.op === "i2f") lines.push("fcvt.d.l ft0, a0", "fmv.x.d a0, ft0");
    else if (insn.op === "fneg") lines.push("fmv.d.x ft0, a0", "fneg.d ft0, ft0", "fmv.x.d a0, ft0");
    else if (insn.op === "fadd" || insn.op === "fsub" || insn.op === "fmul" || insn.op === "fdiv") {
      const op = insn.op === "fadd" ? "fadd.d" : insn.op === "fsub" ? "fsub.d" : insn.op === "fmul" ? "fmul.d" : "fdiv.d";
      lines.push("fmv.d.x ft0, a0", `ld t1, ${mem(insn.slot)}`, "fmv.d.x ft1, t1", `${op} ft0, ft0, ft1`, "fmv.x.d a0, ft0");
    } else if (insn.op === "fcmp") {
      lines.push("fmv.d.x ft0, a0", `ld t1, ${mem(insn.slot)}`, "fmv.d.x ft1, t1");
      if (insn.cc === "lt") lines.push("flt.d a0, ft0, ft1");
      else if (insn.cc === "le") lines.push("fle.d a0, ft0, ft1");
      else if (insn.cc === "gt") lines.push("flt.d a0, ft1, ft0");
      else if (insn.cc === "ge") lines.push("fle.d a0, ft1, ft0");
      else if (insn.cc === "eq") lines.push("feq.d a0, ft0, ft1");
      else lines.push("feq.d a0, ft0, ft1", "xori a0, a0, 1");
    } else if (insn.op === "callptr") {
      lines.push("mv t6, a0");
      for (let i = 0; i < insn.n; i++) lines.push(`ld ${ARG[i]}, ${temp(i)}`);
      lines.push("jalr ra, t6, 0");
    } else if (insn.op === "fsqrt" || insn.op === "fexp" || insn.op === "flog" || insn.op === "ftanh") {
      const lib = insn.op === "fsqrt" ? "sqrt" : insn.op === "fexp" ? "exp" : insn.op === "flog" ? "log" : "tanh";
      lines.push("fmv.d.x fa0, a0", `call ${lib}`, "fmv.x.d a0, fa0");
    } else if (insn.op === "fllen") {
      lines.push("li t0, 18014398509481984", "sub a0, a0, t0", "ld a0, 8(a0)");
    } else if (insn.op === "flload") {
      lines.push("li t0, 18014398509481984", "sub a0, a0, t0", `ld t1, ${mem(insn.slot)}`);
      if (!insn.proven) {
        const bad = `.Lxae_fl${serial}`;
        const ok = `.Lxae_fle${serial++}`;
        lines.push("bltz t1, " + bad, "ld t2, 8(a0)", "bge t1, t2, " + bad, "ld t3, 24(a0)", "slli t1, t1, 3", "add t3, t3, t1", "ld a0, 0(t3)", "j " + ok, bad + ":", "li a0, 1", "call exit", ok + ":");
      } else lines.push("ld t3, 24(a0)", "slli t1, t1, 3", "add t3, t3, t1", "ld a0, 0(t3)");
      lines.push("fmv.d.x ft0, a0");
    } else if (insn.op === "flstore") {
      lines.push("mv t4, a0", `ld a0, ${mem(insn.slot)}`, "li t0, 18014398509481984", "sub a0, a0, t0", `ld t1, ${mem(insn.index)}`);
      if (!insn.proven) {
        const bad = `.Lxae_fs${serial}`;
        const ok = `.Lxae_fse${serial++}`;
        lines.push("bltz t1, " + bad, "ld t2, 8(a0)", "bge t1, t2, " + bad, "ld t3, 24(a0)", "slli t1, t1, 3", "add t3, t3, t1", "sd t4, 0(t3)", "j " + ok, bad + ":", "li a0, 1", "call exit", ok + ":");
      } else lines.push("ld t3, 24(a0)", "slli t1, t1, 3", "add t3, t3, t1", "sd t4, 0(t3)");
    } else if (insn.op === "fsay") {
      lines.push("mv a1, a0", "lla a0, .Lxae_ffmt", "call printf");
    } else if (insn.op === "load") lines.push(`ld a0, ${mem(insn.slot)}`);
    else if (insn.op === "shield") lines.push(...(fn.raw ? [] : shield()));
    else if (insn.op === "lit") lines.push(`lla a0, .Lxae_s${insn.id}`, "li t0, 18014398509481984", "or a0, a0, t0");
    else if (insn.op === "nul") lines.push("lla a0, .Lxae_null", "li t0, 18014398509481984", "or a0, a0, t0");
    else if (insn.op === "not") lines.push("seqz a0, a0");
    else if (insn.op === "sym") lines.push(`lla a0, .Lxae_n${insn.id}`);
    else if (insn.op === "store") {
      if (!insn.proven && !insn.ref && !fn.raw) lines.push(...shield());
      lines.push(`sd a0, ${mem(insn.slot)}`);
    } else if (insn.op === "add") lines.push(`ld t1, ${mem(insn.slot)}`, "add a0, a0, t1");
    else if (insn.op === "sub") lines.push(`ld t1, ${mem(insn.slot)}`, "sub a0, a0, t1");
    else if (insn.op === "mul") lines.push(`ld t1, ${mem(insn.slot)}`, "mul a0, a0, t1");
    else if (insn.op === "addi") lines.push(insn.value >= -2048n && insn.value <= 2047n ? `addi a0, a0, ${insn.value}` : `li t1, ${insn.value}`, ...(insn.value >= -2048n && insn.value <= 2047n ? [] : ["add a0, a0, t1"]));
    else if (insn.op === "subi") lines.push(-insn.value >= -2048n && -insn.value <= 2047n ? `addi a0, a0, ${-insn.value}` : `li t1, ${insn.value}`, ...(-insn.value >= -2048n && -insn.value <= 2047n ? [] : ["sub a0, a0, t1"]));
    else if (insn.op === "muli") lines.push(`li t1, ${insn.value}`, "mul a0, a0, t1");
    else if (insn.op === "div" || insn.op === "rem") {
      lines.push(`ld t1, ${mem(insn.slot)}`, `beqz t1, ${trap}`, insn.op === "div" ? "div a0, a0, t1" : "rem a0, a0, t1");
    } else if (insn.op === "divi" || insn.op === "remi") {
      if (insn.value === 0n) lines.push(`j ${trap}`);
      else lines.push(`li t1, ${insn.value}`, insn.op === "divi" ? "div a0, a0, t1" : "rem a0, a0, t1");
    } else if (insn.op === "neg") lines.push("neg a0, a0");
    else if (insn.op === "cmp") {
      lines.push(`ld t1, ${mem(insn.slot)}`);
      if (insn.cc === "lt") lines.push("slt a0, a0, t1");
      else if (insn.cc === "gt") lines.push("slt a0, t1, a0");
      else if (insn.cc === "eq") lines.push("sub a0, a0, t1", "seqz a0, a0");
      else if (insn.cc === "ne") lines.push("sub a0, a0, t1", "snez a0, a0");
      else if (insn.cc === "le") lines.push("slt a0, t1, a0", "xori a0, a0, 1");
      else lines.push("slt a0, a0, t1", "xori a0, a0, 1");
    } else if (insn.op === "cmpi") {
      lines.push(`li t1, ${insn.value}`);
      if (insn.cc === "lt") lines.push("slt a0, a0, t1");
      else if (insn.cc === "gt") lines.push("slt a0, t1, a0");
      else if (insn.cc === "eq") lines.push("sub a0, a0, t1", "seqz a0, a0");
      else if (insn.cc === "ne") lines.push("sub a0, a0, t1", "snez a0, a0");
      else if (insn.cc === "le") lines.push("slt a0, t1, a0", "xori a0, a0, 1");
      else lines.push("slt a0, a0, t1", "xori a0, a0, 1");
    } else if (insn.op === "arg") lines.push(...(insn.raw || fn.raw ? [] : shield()), `sd a0, ${temp(insn.i)}`);
    else if (insn.op === "argslot") lines.push(`ld a0, ${mem(insn.slot)}`, ...(insn.raw || fn.raw ? [] : shield()), `sd a0, ${temp(insn.i)}`);
    else if (insn.op === "call") {
      if (!insn.direct) for (let i = 0; i < insn.n; i++) lines.push(`ld ${ARG[i]}, ${temp(i)}`);
      else lines.push("mv a0, a0");
      lines.push(`call ${insn.foreign || insn.name.startsWith("xaert_") ? insn.name : `xae_${insn.name}`}`);
    } else if (insn.op === "say") {
      if (insn.ref || insn.dyn) lines.push("call xaert_say");
      else {
        if (!insn.proven && !fn.raw) lines.push(...shield());
        lines.push("mv a1, a0", "lla a0, .Lxae_fmt", "call printf");
      }
    } else if (insn.op === "ret") {
      if (!insn.proven && !insn.ref && !fn.raw) lines.push(...shield());
      lines.push("mv sp, s0", "ld ra, 8(sp)", "ld s0, 0(sp)", "addi sp, sp, 16", "ret");
    } else if (insn.op === "label") lines.push(`${insn.name}:`);
    else if (insn.op === "jmp") lines.push(`j ${insn.name}`);
    else if (insn.op === "jz") lines.push(`beqz a0, ${insn.name}`);
    else if (insn.op === "jf" || insn.op === "jfi") {
      lines.push(insn.op === "jf" ? `ld t1, ${mem(insn.slot)}` : `li t1, ${insn.value}`);
      const skip = insn.cc === "lt" ? "bge" : insn.cc === "le" ? "bgt" : insn.cc === "gt" ? "ble" : insn.cc === "ge" ? "blt" : insn.cc === "eq" ? "bne" : "beq";
      lines.push(`${skip} a0, t1, ${insn.name}`);
    } else if (insn.op === "inrange") lines.push(`ld a0, ${mem(insn.slot)}`, ...(fn.raw ? [] : shield()), `sd a0, ${mem(insn.slot)}`);
    else if (insn.op === "trap") lines.push(`j ${trap}`);
    else if (insn.op === "sumto") {
      const id = serial++;
      lines.push("blez a0, .Lrz" + id, "addi t0, a0, -1", "mul a0, a0, t0", "srli a0, a0, 1", "j .Lrd" + id, ".Lrz" + id + ":", "li a0, 0", ".Lrd" + id + ":");
    } else if (insn.op === "trial" || insn.op === "pcount" || insn.op === "stepsum") {
      lines.push(`j ${trap}`);
    }
  }
  if (fn.insns.length === 0 || fn.insns[fn.insns.length - 1].op !== "ret") {
    lines.push("li a0, 0", "mv sp, s0", "ld ra, 8(sp)", "ld s0, 0(sp)", "addi sp, sp, 16", "ret");
  }
  return lines.map((line) => (line.endsWith(":") || line.startsWith(".") ? line : `  ${line}`)).join("\n");
}

export function assembleRiscv(image: Image): string {
  return [
    ".section .rodata",
    ".Lxae_fmt:",
    '  .asciz "%ld\\n"',
    ".Lxae_ffmt:",
    '  .asciz "%.16g\\n"',
    ".balign 8",
    ".Lxae_null:",
    "  .quad 5",
    "  .quad 0",
    ...image.strs.flatMap((text, i) => [".balign 8", `.Lxae_s${i}:`, "  .quad 1", `  .quad ${text.length}`, `  .asciz "${text.replace(/\\/g, "\\\\").replace(/"/g, '\\"')}"`]),
    ...image.names.flatMap((text, i) => [`.Lxae_n${i}:`, `  .asciz "${text}"`]),
    ".text",
    ...image.fns.map(printFn),
    ...(image.host ? [printFn(image.main)] : []),
    ".globl xae_overflow",
    ".Lxae_overflow:",
    "xae_overflow:",
    "  li a0, 1",
    "  call exit",
    "",
  ].join("\n");
}
