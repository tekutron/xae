import type { Insn } from "./box.ts";

type FnEmit = { name: string; params: number; locals: number; scratch: number; insns: Insn[]; refs?: number[]; plain?: boolean; raw?: boolean; legacy?: boolean };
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

function rvBool(): string[] {
  const id = serial++;
  return [`beqz a0, .Lxae_bf${id}`, "lla a0, .Lxae_true", "li t0, 18014398509481984", "or a0, a0, t0", `j .Lxae_bd${id}`, `.Lxae_bf${id}:`, "lla a0, .Lxae_false", "li t0, 18014398509481984", "or a0, a0, t0", `.Lxae_bd${id}:`];
}

function printFn(fn: FnEmit): string {
  const lines: string[] = [];
  const name = fn.name === "main" ? "main" : fn.name.startsWith("xaert_") ? fn.name : `xae_${fn.name}`;
  const trap = "xae_overflow";
  lines.push(`.globl ${name}`, `${name}:`);
  lines.push("addi sp, sp, -16", "sd ra, 8(sp)", "sd s0, 0(sp)", "mv s0, sp", `addi sp, sp, -${bytes(fn)}`);
  for (let i = 0; i < fn.params; i++) {
    if (fn.refs?.includes(i)) lines.push(`sd ${ARG[i]}, ${mem(i)}`);
    else {
      lines.push(`mv a0, ${ARG[i]}`);
      if (!fn.raw) {
        const id = serial++;
        lines.push("srli t0, a0, 54", "li t1, 1", `beq t0, t1, .Lxae_ps${id}`, ...shield(), `.Lxae_ps${id}:`);
      }
      lines.push(`sd a0, ${mem(i)}`);
    }
  }
  const temp = (i: number) => mem(fn.locals + fn.scratch + i);
  for (const insn of fn.insns) {
    if (insn.op === "imm" || insn.op === "fimm") lines.push(`li a0, ${insn.op === "imm" ? insn.value : BigInt.asIntN(64, insn.bits)}`);
    else if (insn.op === "fnptr") lines.push(`lla a0, xae_${insn.name}`);
    else if (insn.op === "i2f") lines.push("fcvt.d.l ft0, a0", "fmv.x.d a0, ft0");
    else if (insn.op === "fneg") lines.push("fmv.d.x ft0, a0", "fneg.d ft0, ft0", "fmv.x.d a0, ft0");
    else if (insn.op === "fadd" || insn.op === "fsub" || insn.op === "fmul" || insn.op === "fdiv") {
      const op = insn.op === "fadd" ? "fadd.d" : insn.op === "fsub" ? "fsub.d" : insn.op === "fmul" ? "fmul.d" : "fdiv.d";
      lines.push("fmv.d.x ft0, a0", `ld t1, ${mem(insn.slot)}`, "fmv.d.x ft1, t1");
      if (insn.op === "fdiv") lines.push("fmv.d.x ft2, zero", "feq.d t2, ft1, ft2", `bnez t2, ${trap}`);
      lines.push(`${op} ft0, ft0, ft1`, "fmv.x.d a0, ft0");
    } else if (insn.op === "fcmp") {
      lines.push("fmv.d.x ft0, a0", `ld t1, ${mem(insn.slot)}`, "fmv.d.x ft1, t1");
      if (insn.cc === "lt") lines.push("flt.d a0, ft0, ft1");
      else if (insn.cc === "le") lines.push("fle.d a0, ft0, ft1");
      else if (insn.cc === "gt") lines.push("flt.d a0, ft1, ft0");
      else if (insn.cc === "ge") lines.push("fle.d a0, ft1, ft0");
      else if (insn.cc === "eq") lines.push("feq.d a0, ft0, ft1");
      else lines.push("feq.d a0, ft0, ft1", "xori a0, a0, 1");
      if (!fn.legacy) lines.push(...rvBool());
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
      const id = serial++;
      lines.push("fmv.d.x ft0, a0", "feq.d t0, ft0, ft0", `beqz t0, .Lxae_fnan${id}`);
      lines.push("li t1, 0x7fffffffffffffff", "and t1, a0, t1", "li t2, 0x7ff0000000000000", `beq t1, t2, .Lxae_finf${id}`);
      lines.push("li t1, 0x8000000000000000", `beq a0, t1, .Lxae_fz${id}`);
      lines.push("mv a1, a0", "lla a0, .Lxae_ffmt", "call printf", `j .Lxae_fd${id}`);
      lines.push(`.Lxae_fnan${id}:`, "lla a0, .Lxae_nan", "call puts", `j .Lxae_fd${id}`);
      lines.push(`.Lxae_finf${id}:`, `bltz a0, .Lxae_fninf${id}`, "lla a0, .Lxae_inf", "call puts", `j .Lxae_fd${id}`);
      lines.push(`.Lxae_fninf${id}:`, "lla a0, .Lxae_ninf", "call puts", `j .Lxae_fd${id}`);
      lines.push(`.Lxae_fz${id}:`, "lla a0, .Lxae_fmt", "li a1, 0", "call printf", `.Lxae_fd${id}:`);
    } else if (insn.op === "gload") lines.push(`lla t0, .Lxae_g${insn.id}`, "ld a0, 0(t0)");
    else if (insn.op === "gstore") lines.push(`lla t0, .Lxae_g${insn.id}`, "sd a0, 0(t0)");
    else if (insn.op === "load") lines.push(`ld a0, ${mem(insn.slot)}`);
    else if (insn.op === "shield") lines.push(...(fn.raw ? [] : shield()));
    else if (insn.op === "lit") lines.push(`lla a0, .Lxae_s${insn.id}`, "li t0, 18014398509481984", "or a0, a0, t0");
    else if (insn.op === "nul") lines.push("lla a0, .Lxae_null", "li t0, 18014398509481984", "or a0, a0, t0");
    else if (insn.op === "btrue") lines.push("lla a0, .Lxae_true", "li t0, 18014398509481984", "or a0, a0, t0");
    else if (insn.op === "bfalse") lines.push("lla a0, .Lxae_false", "li t0, 18014398509481984", "or a0, a0, t0");
    else if (insn.op === "not") {
      if (fn.legacy) lines.push("seqz a0, a0");
      else lines.push("mv t2, a0", "lla t0, .Lxae_false", "li t1, 18014398509481984", "or t0, t0, t1", "xor t3, t2, t0", "seqz t3, t3", "lla t0, .Lxae_null", "or t0, t0, t1", "xor t4, t2, t0", "seqz t4, t4", "or t3, t3, t4", "lla a0, .Lxae_true", "or a0, a0, t1", "lla t0, .Lxae_false", "or t0, t0, t1", "beqz t3, 1f", "j 2f", "1:", "mv a0, t0", "2:");
    }
    else if (insn.op === "sym") lines.push(`lla a0, .Lxae_n${insn.id}`);
    else if (insn.op === "store") {
      if (!insn.proven && !insn.ref && !fn.raw) {
        const id = serial++;
        lines.push("srli t0, a0, 54", "li t1, 1", `beq t0, t1, .Lxae_ss${id}`, ...shield(), `.Lxae_ss${id}:`);
      }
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
      if (!fn.legacy) lines.push(...rvBool());
    } else if (insn.op === "cmpi") {
      lines.push(`li t1, ${insn.value}`);
      if (insn.cc === "lt") lines.push("slt a0, a0, t1");
      else if (insn.cc === "gt") lines.push("slt a0, t1, a0");
      else if (insn.cc === "eq") lines.push("sub a0, a0, t1", "seqz a0, a0");
      else if (insn.cc === "ne") lines.push("sub a0, a0, t1", "snez a0, a0");
      else if (insn.cc === "le") lines.push("slt a0, t1, a0", "xori a0, a0, 1");
      else lines.push("slt a0, a0, t1", "xori a0, a0, 1");
      if (!fn.legacy) lines.push(...rvBool());
    }     else if (insn.op === "arg") {
      if (!insn.raw && !fn.raw) {
        const id = serial++;
        lines.push("srli t0, a0, 54", "li t1, 1", `beq t0, t1, .Lxae_as${id}`, ...shield(), `.Lxae_as${id}:`);
      }
      lines.push(`sd a0, ${temp(insn.i)}`);
    } else if (insn.op === "argslot") {
      lines.push(`ld a0, ${mem(insn.slot)}`);
      if (!insn.raw && !fn.raw) {
        const id = serial++;
        lines.push("srli t0, a0, 54", "li t1, 1", `beq t0, t1, .Lxae_as${id}`, ...shield(), `.Lxae_as${id}:`);
      }
      lines.push(`sd a0, ${temp(insn.i)}`);
    }
    else if (insn.op === "call") {
      if (!insn.direct) for (let i = 0; i < insn.n; i++) lines.push(`ld ${ARG[i]}, ${temp(i)}`);
      else lines.push("mv a0, a0");
      lines.push(`call ${insn.foreign || insn.name.startsWith("xaert_") ? insn.name : `xae_${insn.name}`}`);
    } else if (insn.op === "say") {
      if (insn.ref || insn.dyn) lines.push("call xaert_say");
      else {
        if (!insn.proven && !fn.raw) {
          const sid = serial++;
          lines.push("srli t0, a0, 54", "li t1, 1", `beq t0, t1, .Lxae_ys${sid}`, ...shield(), `.Lxae_ys${sid}:`);
        }
        const id = serial++;
        lines.push(`sd a0, ${mem(fn.locals + fn.scratch)}`, "lla t0, .Lxae_true", "li t1, 18014398509481984", "or t0, t0, t1", `beq a0, t0, .Lxae_sayt${id}`);
        lines.push("lla t0, .Lxae_false", "or t0, t0, t1", `beq a0, t0, .Lxae_sayf${id}`);
        lines.push(`ld a1, ${mem(fn.locals + fn.scratch)}`, "lla a0, .Lxae_fmt", "call printf", `j .Lxae_sayd${id}`);
        lines.push(`.Lxae_sayt${id}:`, "lla a0, .Lxae_true_text", "call puts", `j .Lxae_sayd${id}`);
        lines.push(`.Lxae_sayf${id}:`, "lla a0, .Lxae_false_text", "call puts", `.Lxae_sayd${id}:`);
      }
    } else if (insn.op === "ret") {
      if (!insn.proven && !insn.ref && !fn.raw) {
        const id = serial++;
        lines.push("srli t0, a0, 54", "li t1, 1", `beq t0, t1, .Lxae_rs${id}`, ...shield(), `.Lxae_rs${id}:`);
      }
      lines.push("mv sp, s0", "ld ra, 8(sp)", "ld s0, 0(sp)", "addi sp, sp, 16", "ret");
    } else if (insn.op === "label") lines.push(`${insn.name}:`);
    else if (insn.op === "jmp") lines.push(`j ${insn.name}`);
    else if (insn.op === "jz") lines.push(`beqz a0, ${insn.name}`);
    else if (insn.op === "jfalse") lines.push("lla t0, .Lxae_false", "li t1, 18014398509481984", "or t0, t0, t1", `beq a0, t0, ${insn.name}`, "lla t0, .Lxae_null", "or t0, t0, t1", `beq a0, t0, ${insn.name}`);
    else if (insn.op === "jf" || insn.op === "jfi") {
      lines.push(insn.op === "jf" ? `ld t1, ${mem(insn.slot)}` : `li t1, ${insn.value}`);
      const skip = insn.cc === "lt" ? "bge" : insn.cc === "le" ? "bgt" : insn.cc === "gt" ? "ble" : insn.cc === "ge" ? "blt" : insn.cc === "eq" ? "bne" : "beq";
      lines.push(`${skip} a0, t1, ${insn.name}`);
    } else if (insn.op === "inrange") lines.push(`ld a0, ${mem(insn.slot)}`, ...(fn.raw ? [] : shield()), `sd a0, ${mem(insn.slot)}`);
    else if (insn.op === "trap") lines.push(`j ${trap}`);
    else if (insn.op === "sumto") {
      const id = serial++;
      lines.push("blez a0, .Lrz" + id, "addi t0, a0, -1", "mul a0, a0, t0", "srli a0, a0, 1", "j .Lrd" + id, ".Lrz" + id + ":", "li a0, 0", ".Lrd" + id + ":");
    } else if (insn.op === "trial" || insn.op === "pcount") {
      const id = serial++;
      if (insn.op === "pcount") lines.push(`ld a0, ${mem(insn.slot)}`);
      lines.push(
        "li t0, 2",
        `ble a0, t0, .Lrvtz${id}`,
        "mv t1, a0",
        "li t2, 0",
        "li t3, 2",
        `.Lrvto${id}:`,
        `bge t3, t1, .Lrvtd${id}`,
        "li t4, 2",
        `.Lrvti${id}:`,
        "mul t5, t4, t4",
        `bgt t5, t3, .Lrvty${id}`,
        "rem t5, t3, t4",
        `beqz t5, .Lrvtn${id}`,
        "addi t4, t4, 1",
        `j .Lrvti${id}`,
        `.Lrvty${id}:`,
        "addi t2, t2, 1",
        `.Lrvtn${id}:`,
        "addi t3, t3, 1",
        `j .Lrvto${id}`,
        `.Lrvtd${id}:`,
        "mv a0, t2",
        `j .Lrvte${id}`,
        `.Lrvtz${id}:`,
        "li a0, 0",
        `.Lrvte${id}:`,
      );
    } else if (insn.op === "stepsum") {
      const id = serial++;
      lines.push(
        `.Lrvss${id}:`,
        `ld t0, ${mem(insn.ind)}`,
        `ld t1, ${mem(insn.bound)}`,
        `bge t0, t1, .Lrvsse${id}`,
        `ld t2, ${mem(insn.acc)}`,
        "add t2, t2, t0",
        `sd t2, ${mem(insn.acc)}`,
        "addi t0, t0, 1",
        `sd t0, ${mem(insn.ind)}`,
        `j .Lrvss${id}`,
        `.Lrvsse${id}:`,
      );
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
    '  .asciz "%.12g\\n"',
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
    ...image.strs.flatMap((text, i) => [".balign 8", `.Lxae_s${i}:`, "  .quad 1", `  .quad ${text.length}`, `  .asciz "${text.replace(/\\/g, "\\\\").replace(/"/g, '\\"')}"`]),
    ...image.names.flatMap((text, i) => [`.Lxae_n${i}:`, `  .asciz "${text}"`]),
    ".bss",
    ...Array.from({ length: 64 }, (_, id) => `.balign 8\n.Lxae_g${id}:\n  .zero 8`),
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
