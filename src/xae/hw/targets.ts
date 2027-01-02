import type { Insn } from "./box.ts";

type FnEmit = { name: string; params: number; locals: number; scratch: number; insns: Insn[]; refs?: number[]; plain?: boolean; raw?: boolean; legacy?: boolean };
type Image = { fns: FnEmit[]; main: FnEmit; host: boolean; strs: string[]; names: string[] };

const AARG = ["x0", "x1", "x2", "x3", "x4", "x5"];
const CC: Record<string, string> = { lt: "lt", le: "le", gt: "gt", ge: "ge", eq: "eq", ne: "ne" };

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

function bytes(fn: FnEmit): number {
  const raw = (fn.locals + fn.scratch + 6) * 8;
  return Math.max(16, (raw + 15) & ~15);
}

function amem(slot: number): string {
  return `[x29, #-${(slot + 1) * 8}]`;
}

function armLocal(name: string, macho: boolean): string {
  return macho && name.startsWith(".") ? name.slice(1) : name;
}

function armSym(name: string, macho: boolean): string {
  return macho ? `_${name}` : name;
}

function armPage(reg: string, name: string, macho: boolean): string[] {
  const label = armLocal(name, macho);
  return macho
    ? [`adrp ${reg}, ${label}@PAGE`, `add ${reg}, ${reg}, ${label}@PAGEOFF`]
    : [`adrp ${reg}, ${label}`, `add ${reg}, ${reg}, :lo12:${label}`];
}

function ashield(macho: boolean): string[] {
  const trap = armSym("xae_overflow", macho);
  return [
    ...armPage("x10", ".Lxae_hi", macho),
    "ldr x10, [x10]",
    "cmp x0, x10",
    `b.gt ${trap}`,
    ...armPage("x10", ".Lxae_lo", macho),
    "ldr x10, [x10]",
    "cmp x0, x10",
    `b.lt ${trap}`,
  ];
}

let armSum = 0;

function aprint(fn: FnEmit, macho = false): string {
  const lines: string[] = [];
  const name = fn.name === "main" ? "main" : fn.name.startsWith("xaert_") ? fn.name : `xae_${fn.name}`;
  const sym = (item: string) => armSym(item, macho);
  const shield = (machoFlag: boolean) => (fn.raw ? [] : ashield(machoFlag));
  const loc = (item: string) => armLocal(item, macho);
  const page = (reg: string, item: string) => armPage(reg, item, macho);
  const trap = sym("xae_overflow");
  if (macho) lines.push(".p2align 2");
  lines.push(`.globl ${sym(name)}`, `${sym(name)}:`);
  lines.push("stp x29, x30, [sp, #-16]!", "mov x29, sp", `sub sp, sp, #${bytes(fn)}`);
  for (let i = 0; i < fn.params; i++) {
    if (fn.refs?.includes(i)) lines.push(`str ${AARG[i]}, ${amem(i)}`);
    else {
      lines.push(`mov x0, ${AARG[i]}`);
      if (!fn.raw) lines.push("asr x10, x0, #54", "cmp x10, #1", "b.eq 1f", ...shield(macho), "1:");
      lines.push(`str x0, ${amem(i)}`);
    }
  }
  const temp = (i: number) => amem(fn.locals + fn.scratch + i);
  for (const insn of fn.insns) {
    if (insn.op === "imm") lines.push(`ldr x0, =${insn.value}`);
    else if (insn.op === "fimm") lines.push(`ldr x0, =${BigInt.asIntN(64, insn.bits)}`);
    else if (insn.op === "fnptr") lines.push(...page("x0", sym(`xae_${insn.name}`)));
    else if (insn.op === "i2f") lines.push("scvtf d0, x0", "fmov x0, d0");
    else if (insn.op === "fneg") lines.push("fmov d0, x0", "fneg d0, d0", "fmov x0, d0");
    else if (insn.op === "fadd" || insn.op === "fsub" || insn.op === "fmul" || insn.op === "fdiv") {
      const op = insn.op === "fadd" ? "fadd" : insn.op === "fsub" ? "fsub" : insn.op === "fmul" ? "fmul" : "fdiv";
      lines.push("fmov d0, x0", `ldr x11, ${amem(insn.slot)}`, "fmov d1, x11");
      if (insn.op === "fdiv") lines.push("fcmp d1, #0.0", `b.eq ${trap}`);
      lines.push(`${op} d0, d0, d1`, "fmov x0, d0");
    } else if (insn.op === "fcmp") {
      const cond = insn.cc === "lt" ? "mi" : insn.cc === "le" ? "ls" : insn.cc === "gt" ? "gt" : insn.cc === "ge" ? "ge" : insn.cc === "eq" ? "eq" : "ne";
      lines.push("fmov d0, x0", `ldr x11, ${amem(insn.slot)}`, "fmov d1, x11", "fcmp d0, d1", `cset x0, ${cond}`);
      if (!fn.legacy) lines.push("cmp x0, #0", ...page("x9", ".Lxae_true"), "ldr x10, =18014398509481984", "orr x9, x9, x10", ...page("x11", ".Lxae_false"), "orr x11, x11, x10", "csel x0, x9, x11, ne");
    } else if (insn.op === "callptr") {
      lines.push("mov x16, x0");
      for (let i = 0; i < insn.n; i++) lines.push(`ldr ${AARG[i]}, ${temp(i)}`);
      lines.push("blr x16");
    } else if (insn.op === "fsqrt" || insn.op === "fexp" || insn.op === "flog" || insn.op === "ftanh") {
      const lib = insn.op === "fsqrt" ? "sqrt" : insn.op === "fexp" ? "exp" : insn.op === "flog" ? "log" : "tanh";
      lines.push("fmov d0, x0", `bl ${sym(lib)}`, "fmov x0, d0");
    } else if (insn.op === "fllen") {
      lines.push("ldr x10, =18014398509481984", "sub x0, x0, x10", "ldr x0, [x0, #8]");
    } else if (insn.op === "flload") {
      lines.push("ldr x10, =18014398509481984", "sub x0, x0, x10", `ldr x11, ${amem(insn.slot)}`);
      if (!insn.proven) {
        const bad = loc(`.Lxae_fl${armSum}`);
        const ok = loc(`.Lxae_fle${armSum++}`);
        lines.push("cmp x11, #0", `b.lt ${bad}`, "ldr x12, [x0, #8]", "cmp x11, x12", `b.ge ${bad}`, "ldr x13, [x0, #24]", "ldr x0, [x13, x11, lsl #3]", `b ${ok}`, `${bad}:`, "mov w0, #1", `bl ${sym("exit")}`, `${ok}:`);
      } else lines.push("ldr x13, [x0, #24]", "ldr x0, [x13, x11, lsl #3]");
      lines.push("fmov d0, x0");
    } else if (insn.op === "flstore") {
      lines.push("mov x9, x0", `ldr x0, ${amem(insn.slot)}`, "ldr x10, =18014398509481984", "sub x0, x0, x10", `ldr x11, ${amem(insn.index)}`);
      if (!insn.proven) {
        const bad = loc(`.Lxae_fs${armSum}`);
        const ok = loc(`.Lxae_fse${armSum++}`);
        lines.push("cmp x11, #0", `b.lt ${bad}`, "ldr x12, [x0, #8]", "cmp x11, x12", `b.ge ${bad}`, "ldr x13, [x0, #24]", "str x9, [x13, x11, lsl #3]", `b ${ok}`, `${bad}:`, "mov w0, #1", `bl ${sym("exit")}`, `${ok}:`);
      } else lines.push("ldr x13, [x0, #24]", "str x9, [x13, x11, lsl #3]");
    } else if (insn.op === "fsay") {
      const id = armSum++;
      lines.push("fmov d0, x0", "fcmp d0, d0", `b.vs ${loc(`.Lxae_fnan${id}`)}`);
      lines.push("mov x10, #0x7fffffffffffffff", "and x10, x0, x10", "mov x11, #0x7ff0000000000000", "cmp x10, x11", `b.eq ${loc(`.Lxae_finf${id}`)}`);
      lines.push("mov x10, #0x8000000000000000", "cmp x0, x10", `b.eq ${loc(`.Lxae_fz${id}`)}`);
      if (macho) lines.push("sub sp, sp, #16", "str x0, [sp]", ...page("x0", ".Lxae_ffmt"), `bl ${sym("printf")}`, "add sp, sp, #16");
      else lines.push("fmov d0, x0", ...page("x0", ".Lxae_ffmt"), "bl printf");
      lines.push(`b ${loc(`.Lxae_fd${id}`)}`, `${loc(`.Lxae_fnan${id}`)}:`, ...page("x0", ".Lxae_nan"), `bl ${sym("puts")}`, `b ${loc(`.Lxae_fd${id}`)}`);
      lines.push(`${loc(`.Lxae_finf${id}`)}:`, "cmp x0, #0", `b.lt ${loc(`.Lxae_fninf${id}`)}`, ...page("x0", ".Lxae_inf"), `bl ${sym("puts")}`, `b ${loc(`.Lxae_fd${id}`)}`);
      lines.push(`${loc(`.Lxae_fninf${id}`)}:`, ...page("x0", ".Lxae_ninf"), `bl ${sym("puts")}`, `b ${loc(`.Lxae_fd${id}`)}`);
      lines.push(`${loc(`.Lxae_fz${id}`)}:`, ...page("x0", ".Lxae_fmt"), "mov x1, #0", `bl ${sym("printf")}`, `${loc(`.Lxae_fd${id}`)}:`);
    }
    else if (insn.op === "gload") lines.push(...page("x0", `.Lxae_g${insn.id}`), `ldr x0, [x0]`);
    else if (insn.op === "gstore") lines.push("mov x9, x0", ...page("x10", `.Lxae_g${insn.id}`), "str x9, [x10]");
    else if (insn.op === "load") lines.push(`ldr x0, ${amem(insn.slot)}`);
    else if (insn.op === "shield") lines.push(...shield(macho));
    else if (insn.op === "lit") lines.push(...page("x0", `.Lxae_s${insn.id}`), "ldr x10, =18014398509481984", "orr x0, x0, x10");
    else if (insn.op === "nul") lines.push(...page("x0", ".Lxae_null"), "ldr x10, =18014398509481984", "orr x0, x0, x10");
    else if (insn.op === "btrue") lines.push(...page("x0", ".Lxae_true"), "ldr x10, =18014398509481984", "orr x0, x0, x10");
    else if (insn.op === "bfalse") lines.push(...page("x0", ".Lxae_false"), "ldr x10, =18014398509481984", "orr x0, x0, x10");
    else if (insn.op === "not") {
      if (fn.legacy) lines.push("mov x8, x0", ...page("x9", ".Lxae_null"), "ldr x10, =18014398509481984", "orr x9, x9, x10", "cmp x8, #0", "cset x0, eq", "cmp x8, x9", "cset x9, eq", "orr x0, x0, x9");
      else lines.push("mov x8, x0", ...page("x9", ".Lxae_false"), "ldr x10, =18014398509481984", "orr x9, x9, x10", "cmp x8, x9", "cset x0, eq", ...page("x9", ".Lxae_null"), "orr x9, x9, x10", "cmp x8, x9", "cset x9, eq", "orr x0, x0, x9", "cmp x0, #0", ...page("x9", ".Lxae_true"), "orr x9, x9, x10", ...page("x11", ".Lxae_false"), "orr x11, x11, x10", "csel x0, x9, x11, ne");
    }
    else if (insn.op === "sym") lines.push(...page("x0", `.Lxae_n${insn.id}`));
    else if (insn.op === "store") {
      if (insn.dyn) lines.push("asr x10, x0, #54", "cmp x10, #1", "b.eq 1f", ...shield(macho), "1:");
      else if (!insn.proven && !insn.ref && !fn.raw) lines.push("asr x10, x0, #54", "cmp x10, #1", "b.eq 1f", ...shield(macho), "1:");
      lines.push(`str x0, ${amem(insn.slot)}`);
    }
    else if (insn.op === "add") lines.push(`ldr x11, ${amem(insn.slot)}`, ...(insn.bare ? ["add x0, x0, x11"] : ["adds x0, x0, x11", `b.vs ${trap}`]));
    else if (insn.op === "sub") lines.push(`ldr x11, ${amem(insn.slot)}`, "subs x0, x0, x11", `b.vs ${trap}`);
    else if (insn.op === "mul") lines.push(`ldr x11, ${amem(insn.slot)}`, "mul x0, x0, x11");
    else if (insn.op === "addi") lines.push(`ldr x11, =${insn.value}`, ...(insn.bare ? ["add x0, x0, x11"] : ["adds x0, x0, x11", `b.vs ${trap}`]));
    else if (insn.op === "subi") lines.push(`ldr x11, =${insn.value}`, "subs x0, x0, x11", `b.vs ${trap}`);
    else if (insn.op === "muli") lines.push(`ldr x11, =${insn.value}`, "mul x0, x0, x11");
    else if (insn.op === "div" || insn.op === "rem") {
      lines.push(`ldr x11, ${amem(insn.slot)}`, `cbz x11, ${trap}`, "sdiv x12, x0, x11");
      if (insn.op === "rem") lines.push("msub x0, x12, x11, x0");
      else lines.push("mov x0, x12");
    } else if (insn.op === "divi" || insn.op === "remi") {
      if (insn.value === 0n) lines.push(`b ${trap}`);
      else {
        lines.push(`ldr x11, =${insn.value}`, "sdiv x12, x0, x11");
        if (insn.op === "remi") lines.push("msub x0, x12, x11, x0");
        else lines.push("mov x0, x12");
      }
    } else if (insn.op === "neg") lines.push("negs x0, x0", `b.vs ${trap}`);
    else if (insn.op === "cmp") {
      lines.push(`ldr x11, ${amem(insn.slot)}`, "cmp x0, x11", `cset x0, ${CC[insn.cc]}`);
      if (!fn.legacy) lines.push("cmp x0, #0", ...page("x9", ".Lxae_true"), "ldr x10, =18014398509481984", "orr x9, x9, x10", ...page("x11", ".Lxae_false"), "orr x11, x11, x10", "csel x0, x9, x11, ne");
    } else if (insn.op === "cmpi") {
      lines.push(`ldr x11, =${insn.value}`, "cmp x0, x11", `cset x0, ${CC[insn.cc]}`);
      if (!fn.legacy) lines.push("cmp x0, #0", ...page("x9", ".Lxae_true"), "ldr x10, =18014398509481984", "orr x9, x9, x10", ...page("x11", ".Lxae_false"), "orr x11, x11, x10", "csel x0, x9, x11, ne");
    }
    else if (insn.op === "arg") {
      if (!insn.raw && !fn.raw) lines.push("asr x10, x0, #54", "cmp x10, #1", "b.eq 1f", ...shield(macho), "1:");
      lines.push(`str x0, ${temp(insn.i)}`);
    } else if (insn.op === "argslot") {
      lines.push(`ldr x0, ${amem(insn.slot)}`);
      if (!insn.raw && !fn.raw) lines.push("asr x10, x0, #54", "cmp x10, #1", "b.eq 1f", ...shield(macho), "1:");
      lines.push(`str x0, ${temp(insn.i)}`);
    }
    else if (insn.op === "call") {
      if (!insn.direct) for (let i = 0; i < insn.n; i++) lines.push(`ldr ${AARG[i]}, ${temp(i)}`);
      lines.push(`bl ${sym(insn.foreign || insn.name.startsWith("xaert_") ? insn.name : `xae_${insn.name}`)}`);
    }     else if (insn.op === "say") {
      if (insn.ref || insn.dyn) lines.push(`bl ${sym("xaert_say")}`);
      else {
        if (!insn.proven && !fn.raw) lines.push("asr x10, x0, #54", "cmp x10, #1", "b.eq 1f", ...shield(macho), "1:");
        const sayId = armSum++;
        lines.push("mov x8, x0", ...page("x9", ".Lxae_true"), "ldr x10, =18014398509481984", "orr x9, x9, x10", "cmp x8, x9", `b.eq ${loc(`.Lxae_sayt${sayId}`)}`);
        lines.push(...page("x9", ".Lxae_false"), "orr x9, x9, x10", "cmp x8, x9", `b.eq ${loc(`.Lxae_sayf${sayId}`)}`);
        if (macho) lines.push("sub sp, sp, #16", "str x8, [sp]", ...page("x0", ".Lxae_fmt"), `bl ${sym("printf")}`, "add sp, sp, #16");
        else lines.push("mov x1, x8", ...page("x0", ".Lxae_fmt"), "bl printf");
        lines.push(`b ${loc(`.Lxae_sayd${sayId}`)}`, `${loc(`.Lxae_sayt${sayId}`)}:`, ...page("x0", ".Lxae_true_text"), `bl ${sym("puts")}`, `b ${loc(`.Lxae_sayd${sayId}`)}`, `${loc(`.Lxae_sayf${sayId}`)}:`, ...page("x0", ".Lxae_false_text"), `bl ${sym("puts")}`, `${loc(`.Lxae_sayd${sayId}`)}:`);
      }
    } else if (insn.op === "ret") {
      if (insn.dyn) lines.push("asr x10, x0, #54", "cmp x10, #1", "b.eq 1f", ...shield(macho), "1:");
      else if (!insn.proven && !insn.ref && !fn.raw) lines.push("asr x10, x0, #54", "cmp x10, #1", "b.eq 1f", ...shield(macho), "1:");
      lines.push("mov sp, x29", "ldp x29, x30, [sp], #16", "ret");
    }
    else if (insn.op === "label") lines.push(`${loc(insn.name)}:`);
    else if (insn.op === "jmp") lines.push(`b ${loc(insn.name)}`);
    else if (insn.op === "jz") {
      lines.push(`cbz x0, ${loc(insn.name)}`);
      if (!fn.plain) lines.push(...page("x9", ".Lxae_null"), "ldr x10, =18014398509481984", "orr x9, x9, x10", "cmp x0, x9", `b.eq ${loc(insn.name)}`);
    } else if (insn.op === "jfalse") {
      lines.push(...page("x9", ".Lxae_false"), "ldr x10, =18014398509481984", "orr x9, x9, x10", "cmp x0, x9", `b.eq ${loc(insn.name)}`);
      lines.push(...page("x9", ".Lxae_null"), "orr x9, x9, x10", "cmp x0, x9", `b.eq ${loc(insn.name)}`);
    }
    else if (insn.op === "trap") lines.push(`b ${trap}`);
    else if (insn.op === "pcount") {
      const mem = amem(insn.slot);
      const id = insn.slow.replace(/\W/g, "");
      lines.push(
        `ldr x0, ${mem}`,
        "cmp x0, #1",
        `b.gt ${loc(`.Lpa${id}`)}`,
        "mov x0, #0",
        `b ${loc(`.Lpe${id}`)}`,
        `${loc(`.Lpa${id}`)}:`,
        "stp x19, x20, [sp, #-16]!",
        `ldr x0, ${mem}`,
        "mov x20, x0",
        `bl ${sym("malloc")}`,
        `cbz x0, ${loc(`.Lpf${id}`)}`,
        "mov x19, x0",
        "mov x1, #0",
        `${loc(`.Lpz${id}`)}:`,
        "cmp x1, x20",
        `b.ge ${loc(`.Lps${id}`)}`,
        "strb wzr, [x19, x1]",
        "add x1, x1, #1",
        `b ${loc(`.Lpz${id}`)}`,
        `${loc(`.Lps${id}`)}:`,
        "mov x2, #2",
        `${loc(`.Lpp${id}`)}:`,
        "mul x3, x2, x2",
        "cmp x3, x20",
        `b.ge ${loc(`.Lpn${id}`)}`,
        "ldrb w4, [x19, x2]",
        `cbnz w4, ${loc(`.Lpi${id}`)}`,
        "mov x1, x3",
        `${loc(`.Lpm${id}`)}:`,
        "cmp x1, x20",
        `b.ge ${loc(`.Lpi${id}`)}`,
        "mov w4, #1",
        "strb w4, [x19, x1]",
        "add x1, x1, x2",
        `b ${loc(`.Lpm${id}`)}`,
        `${loc(`.Lpi${id}`)}:`,
        "add x2, x2, #1",
        `b ${loc(`.Lpp${id}`)}`,
        `${loc(`.Lpn${id}`)}:`,
        "mov x0, #0",
        "mov x2, #2",
        `${loc(`.Lpk${id}`)}:`,
        "cmp x2, x20",
        `b.ge ${loc(`.Lpq${id}`)}`,
        "ldrb w4, [x19, x2]",
        `cbnz w4, ${loc(`.Lpj${id}`)}`,
        "add x0, x0, #1",
        `${loc(`.Lpj${id}`)}:`,
        "add x2, x2, #1",
        `b ${loc(`.Lpk${id}`)}`,
        `${loc(`.Lpq${id}`)}:`,
        "mov x20, x0",
        "mov x0, x19",
        `bl ${sym("free")}`,
        "mov x0, x20",
        "ldp x19, x20, [sp], #16",
        `b ${loc(`.Lpe${id}`)}`,
        `${loc(`.Lpf${id}`)}:`,
        "ldp x19, x20, [sp], #16",
        `b ${loc(insn.slow)}`,
        `${loc(`.Lpe${id}`)}:`,
      );
    }
    else if (insn.op === "sumto") {
      const zero = loc(`.Lxae_sz${armSum}`);
      const done = loc(`.Lxae_sd${armSum++}`);
      lines.push(
        "cmp x0, #0",
        `b.le ${zero}`,
        "sub x1, x0, #1",
        "umulh x3, x0, x1",
        "mul x2, x0, x1",
        "extr x2, x3, x2, #1",
        "lsr x3, x3, #1",
        `cbnz x3, ${trap}`,
        "ldr x4, =9007199254740991",
        "cmp x2, x4",
        `b.hi ${trap}`,
        "mov x0, x2",
        `b ${done}`,
        `${zero}:`,
        "mov x0, #0",
        `${done}:`,
      );
    }
    else if (insn.op === "trial") {
      const id = armSum++;
      const L = (name: string) => loc(`.Lxae_t${id}${name}`);
      lines.push(
        "cmp x0, #2",
        `b.le ${L("z")}`,
        "mov x8, x0",
        "mov x9, #0",
        "mov x10, #2",
        `${L("o")}:`,
        "cmp x10, x8",
        `b.ge ${L("d")}`,
        "cmp x10, #2",
        `b.le ${L("t")}`,
        "tbnz x10, #0, " + L("t"),
        `b ${L("n")}`,
        `${L("t")}:`,
        "mov x11, #2",
        `${L("i")}:`,
        "mul x0, x11, x11",
        "cmp x0, x10",
        `b.gt ${L("y")}`,
        "sdiv x12, x10, x11",
        "msub x13, x12, x11, x10",
        `cbz x13, ${L("n")}`,
        "cmp x11, #2",
        `b.ne ${L("p")}`,
        "mov x11, #3",
        `b ${L("i")}`,
        `${L("p")}:`,
        "add x11, x11, #2",
        `b ${L("i")}`,
        `${L("y")}:`,
        "add x9, x9, #1",
        `${L("n")}:`,
        "add x10, x10, #1",
        `b ${L("o")}`,
        `${L("d")}:`,
        "mov x0, x9",
        `b ${L("e")}`,
        `${L("z")}:`,
        "mov x0, #0",
        `${L("e")}:`,
      );
    }
    else if (insn.op === "stepsum") {
      lines.push(`${loc(insn.head)}:`, `ldr x11, ${amem(insn.ind)}`, `ldr x12, ${amem(insn.acc)}`, "add x12, x12, x11", `str x12, ${amem(insn.acc)}`, "add x11, x11, #1", `str x11, ${amem(insn.ind)}`, `ldr x13, ${amem(insn.bound)}`, "cmp x11, x13", `b.lt ${loc(insn.head)}`);
    }
    else if (insn.op === "jf" || insn.op === "jfi") {
      const cond = insn.cc === "lt" ? "ge" : insn.cc === "le" ? "gt" : insn.cc === "gt" ? "le" : insn.cc === "ge" ? "lt" : insn.cc === "eq" ? "ne" : "eq";
      if (insn.op === "jf") lines.push(`ldr x11, ${amem(insn.slot)}`, "cmp x0, x11", `b.${cond} ${loc(insn.name)}`);
      else lines.push(`ldr x11, =${insn.value}`, "cmp x0, x11", `b.${cond} ${loc(insn.name)}`);
    } else if (insn.op === "inrange") lines.push(`ldr x0, ${amem(insn.slot)}`, ...shield(macho), `str x0, ${amem(insn.slot)}`);
  }
  const widened: string[] = [];
  for (const line of lines) {
    const hit = line.match(/\[x29, #-(\d+)\]/);
    if (hit && Number(hit[1]) > 255) {
      widened.push(`mov x17, #-${hit[1]}`);
      widened.push(line.replace(hit[0], "[x29, x17]"));
    } else widened.push(line);
  }
  return widened.map((line) => (line.endsWith(":") || line.startsWith(".") ? line : `  ${line}`)).join("\n");
}

export function assembleArm64(image: Image): string {
  return [
    ".section .rodata",
    ".Lxae_fmt:",
    '  .asciz "%ld\\n"',
    ".Lxae_ffmt:",
    '  .asciz "%.16g\\n"',
    ".Lxae_nan:",
    '  .asciz "NaN"',
    ".Lxae_inf:",
    '  .asciz "Infinity"',
    ".Lxae_ninf:",
    '  .asciz "-Infinity"',
    ".Lxae_hi:",
    "  .quad 9007199254740991",
    ".Lxae_lo:",
    "  .quad -9007199254740991",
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
    ...image.names.flatMap((text, i) => [`.Lxae_n${i}:`, `  .asciz "${gasText(text)}"`]),
    ".bss",
    ...Array.from({ length: 64 }, (_, id) => `.Lxae_g${id}:\n  .quad 0`),
    ".text",
    ...image.fns.map((fn) => aprint(fn)),
    ...(image.host ? [aprint(image.main)] : []),
    ".globl xae_overflow",
    "xae_overflow:",
    "  mov w0, #1",
    "  bl exit",
    "",
  ].join("\n");
}

// Apple arm64. x18 is left untouched: the platform reserves it.
// printf is variadic, so the number is stored at [sp], not passed in x1.
// Every global symbol has the Mach-O underscore prefix. libSystem supplies _printf, _exit, _malloc, and _free.
export function assembleMachO(image: Image): string {
  const data = (label: string, body: string[]) => [".p2align 3", `${armLocal(label, true)}:`, ...body];
  return [
    ".section __TEXT,__text,regular,pure_instructions",
    ...image.fns.map((fn) => aprint(fn, true)),
    ...(image.host ? [aprint(image.main, true)] : []),
    ".globl _xae_overflow",
    ".p2align 2",
    "_xae_overflow:",
    "  mov w0, #1",
    "  bl _exit",
    ".section __TEXT,__const",
    ...data(".Lxae_fmt", ['  .asciz "%ld\\n"']),
    ...data(".Lxae_ffmt", ['  .asciz "%.16g\\n"']),
    ...data(".Lxae_nan", ['  .asciz "NaN"']),
    ...data(".Lxae_inf", ['  .asciz "Infinity"']),
    ...data(".Lxae_ninf", ['  .asciz "-Infinity"']),
    ...data(".Lxae_hi", ["  .quad 9007199254740991"]),
    ...data(".Lxae_lo", ["  .quad -9007199254740991"]),
    ...data(".Lxae_null", ["  .quad 5", "  .quad 0"]),
    ...data(".Lxae_false", ["  .quad 7", "  .quad 0"]),
    ...data(".Lxae_true", ["  .quad 8", "  .quad 0"]),
    ...data(".Lxae_true_text", ['  .asciz "true"']),
    ...data(".Lxae_false_text", ['  .asciz "false"']),
    ...Array.from({ length: 64 }, (_, id) => data(`.Lxae_g${id}`, ["  .quad 0"])).flat(),
    ...image.strs.flatMap((text, i) => data(`.Lxae_s${i}`, ["  .quad 1", `  .quad ${textPoints(text)}`, `  .asciz "${gasText(text)}"`])),
    ...image.names.flatMap((text, i) => data(`.Lxae_n${i}`, [`  .asciz "${gasText(text)}"`])),
    "",
  ].join("\n");
}

function pshield(reg: string): string[] {
  return [
    `setp.gt.s64 %p0, ${reg}, 9007199254740991;`,
    "@%p0 trap;",
    `setp.lt.s64 %p0, ${reg}, -9007199254740991;`,
    "@%p0 trap;",
  ];
}

function pprint(fn: FnEmit): string {
  const name = fn.name === "main" ? "xae_main" : `xae_${fn.name}`;
  const params = Array.from({ length: fn.params }, (_, i) => `.reg .b64 %p${i}`).join(", ");
  const lines = [
    `.visible .func (.reg .b64 %ret) ${name}(${params})`,
    "{",
    "  .reg .b64 %a;",
    `  .reg .b64 %s<${Math.max(8, fn.locals + fn.scratch + 8)}>;`,
    "  .reg .pred %p0;",
    "  .reg .pred %p1;",
  ];
  for (let i = 0; i < fn.params; i++) lines.push(`  mov.b64 %s${i}, %p${i};`);
  const slot = (n: number) => `%s${n}`;
  for (const insn of fn.insns) {
    if (insn.op === "imm") lines.push(`  mov.b64 %a, ${insn.value};`);
    else if (insn.op === "load") lines.push(`  mov.b64 %a, ${slot(insn.slot)};`);
    else if (insn.op === "shield") lines.push(...pshield("%a").map((l) => `  ${l}`));
    else if (insn.op === "lit" || insn.op === "sym") lines.push(`  mov.b64 %a, ${insn.id};`);
    else if (insn.op === "nul") lines.push("  mov.b64 %a, 18014398509481984;");
    else if (insn.op === "not") lines.push("  setp.eq.s64 %p0, %a, 0;", "  setp.eq.s64 %p1, %a, 18014398509481984;", "  or.pred %p0, %p0, %p1;", "  selp.b64 %a, 1, 0, %p0;");
    else if (insn.op === "store") {
      if (!insn.proven && !insn.ref) lines.push(...pshield("%a").map((l) => `  ${l}`));
      lines.push(`  mov.b64 ${slot(insn.slot)}, %a;`);
    }
    else if (insn.op === "add") lines.push(`  add.s64 %a, %a, ${slot(insn.slot)};`);
    else if (insn.op === "sub") lines.push(`  sub.s64 %a, %a, ${slot(insn.slot)};`);
    else if (insn.op === "mul") lines.push(`  mul.lo.s64 %a, %a, ${slot(insn.slot)};`);
    else if (insn.op === "addi") lines.push(`  add.s64 %a, %a, ${insn.value};`);
    else if (insn.op === "subi") lines.push(`  sub.s64 %a, %a, ${insn.value};`);
    else if (insn.op === "muli") lines.push(`  mul.lo.s64 %a, %a, ${insn.value};`);
    else if (insn.op === "div" || insn.op === "rem") {
      lines.push(`  setp.eq.s64 %p0, ${slot(insn.slot)}, 0;`, "  @%p0 trap;");
      lines.push(insn.op === "div" ? `  div.s64 %a, %a, ${slot(insn.slot)};` : `  rem.s64 %a, %a, ${slot(insn.slot)};`);
    } else if (insn.op === "divi" || insn.op === "remi") {
      if (insn.value === 0n) lines.push("  trap;");
      else lines.push(insn.op === "divi" ? `  div.s64 %a, %a, ${insn.value};` : `  rem.s64 %a, %a, ${insn.value};`);
    }
    else if (insn.op === "neg") lines.push("  neg.s64 %a, %a;");
    else if (insn.op === "cmp") lines.push(`  setp.${insn.cc === "lt" ? "lt" : insn.cc === "le" ? "le" : insn.cc === "gt" ? "gt" : insn.cc === "ge" ? "ge" : insn.cc === "eq" ? "eq" : "ne"}.s64 %p0, %a, ${slot(insn.slot)};`, "  selp.b64 %a, 1, 0, %p0;");
    else if (insn.op === "cmpi") lines.push(`  setp.${insn.cc === "eq" ? "eq" : insn.cc === "ne" ? "ne" : insn.cc === "lt" ? "lt" : insn.cc === "le" ? "le" : insn.cc === "gt" ? "gt" : "ge"}.s64 %p0, %a, ${insn.value};`, "  selp.b64 %a, 1, 0, %p0;");
    else if (insn.op === "arg") lines.push(`  mov.b64 %s${fn.locals + fn.scratch + insn.i}, %a;`);
    else if (insn.op === "argslot") lines.push(`  mov.b64 %s${fn.locals + fn.scratch + insn.i}, ${slot(insn.slot)};`);
    else if (insn.op === "call") {
      if (insn.direct) lines.push(`  mov.b64 %s${fn.locals + fn.scratch}, %a;`);
      const args = insn.direct
        ? `%s${fn.locals + fn.scratch}`
        : Array.from({ length: insn.n }, (_, i) => `%s${fn.locals + fn.scratch + i}`).join(", ");
      lines.push(`  call (%a), ${insn.foreign ? insn.name : `xae_${insn.name}`}, (${args});`);
    }
    else if (insn.op === "say") lines.push("  // say has no device printf on this target");
    else if (insn.op === "ret") {
      if (!insn.proven) lines.push(...pshield("%a").map((l) => `  ${l}`));
      lines.push("  mov.b64 %ret, %a;", "  ret;");
    }
    else if (insn.op === "label") lines.push(`${insn.name}:`);
    else if (insn.op === "jmp") lines.push(`  bra ${insn.name};`);
    else if (insn.op === "jz") lines.push("  setp.eq.s64 %p0, %a, 0;", `  @%p0 bra ${insn.name};`, "  setp.eq.s64 %p0, %a, 18014398509481984;", `  @%p0 bra ${insn.name};`);
    else if (insn.op === "trap") lines.push("  trap;");
    else if (insn.op === "pcount") lines.push(`  bra ${insn.slow};`);
    else if (insn.op === "trial") {
      const n = fn.locals + fn.scratch + 1;
      lines.push(
        `  mov.b64 %s${n}, %a;`,
        `  mov.b64 %s${n + 1}, 0;`,
        `  mov.b64 %s${n + 2}, 2;`,
        `.Lxae_trial_o:`,
        `  setp.ge.s64 %p0, %s${n + 2}, %s${n};`,
        `  @%p0 bra .Lxae_trial_d;`,
        `  setp.le.s64 %p0, %s${n + 2}, 2;`,
        `  @%p0 bra .Lxae_trial_t;`,
        `  and.b64 %s${n + 3}, %s${n + 2}, 1;`,
        `  setp.eq.s64 %p0, %s${n + 3}, 0;`,
        `  @%p0 bra .Lxae_trial_n;`,
        `.Lxae_trial_t:`,
        `  mov.b64 %s${n + 4}, 2;`,
        `.Lxae_trial_i:`,
        `  mul.lo.s64 %s${n + 3}, %s${n + 4}, %s${n + 4};`,
        `  setp.gt.s64 %p0, %s${n + 3}, %s${n + 2};`,
        `  @%p0 bra .Lxae_trial_y;`,
        `  rem.s64 %s${n + 3}, %s${n + 2}, %s${n + 4};`,
        `  setp.eq.s64 %p0, %s${n + 3}, 0;`,
        `  @%p0 bra .Lxae_trial_n;`,
        `  setp.eq.s64 %p0, %s${n + 4}, 2;`,
        `  @%p0 bra .Lxae_trial_three;`,
        `  add.s64 %s${n + 4}, %s${n + 4}, 2;`,
        `  bra .Lxae_trial_i;`,
        `.Lxae_trial_three:`,
        `  mov.b64 %s${n + 4}, 3;`,
        `  bra .Lxae_trial_i;`,
        `.Lxae_trial_y:`,
        `  add.s64 %s${n + 1}, %s${n + 1}, 1;`,
        `.Lxae_trial_n:`,
        `  add.s64 %s${n + 2}, %s${n + 2}, 1;`,
        `  bra .Lxae_trial_o;`,
        `.Lxae_trial_d:`,
        `  mov.b64 %a, %s${n + 1};`,
      );
    }
    else if (insn.op === "sumto") {
      lines.push(
        "  setp.gt.s64 %p0, %a, 0;",
        "  @!%p0 bra .Lxae_sum0;",
        `  sub.s64 %s${fn.locals + fn.scratch + 1}, %a, 1;`,
        `  mul.lo.u64 %s${fn.locals + fn.scratch + 2}, %a, %s${fn.locals + fn.scratch + 1};`,
        `  mul.hi.u64 %s${fn.locals + fn.scratch + 3}, %a, %s${fn.locals + fn.scratch + 1};`,
        `  shr.u64 %s${fn.locals + fn.scratch + 2}, %s${fn.locals + fn.scratch + 2}, 1;`,
        `  shl.b64 %s${fn.locals + fn.scratch + 4}, %s${fn.locals + fn.scratch + 3}, 63;`,
        `  or.b64 %a, %s${fn.locals + fn.scratch + 2}, %s${fn.locals + fn.scratch + 4};`,
        `  shr.u64 %s${fn.locals + fn.scratch + 3}, %s${fn.locals + fn.scratch + 3}, 1;`,
        `  setp.ne.u64 %p0, %s${fn.locals + fn.scratch + 3}, 0;`,
        "  @%p0 trap;",
        "  setp.gt.u64 %p0, %a, 9007199254740991;",
        "  @%p0 trap;",
        "  bra .Lxae_sum1;",
        ".Lxae_sum0:",
        "  mov.b64 %a, 0;",
        ".Lxae_sum1:",
      );
    }
    else if (insn.op === "stepsum") {
      lines.push(
        `${insn.head}:`,
        `  add.s64 ${slot(insn.acc)}, ${slot(insn.acc)}, ${slot(insn.ind)};`,
        `  add.s64 ${slot(insn.ind)}, ${slot(insn.ind)}, 1;`,
        `  setp.lt.s64 %p0, ${slot(insn.ind)}, ${slot(insn.bound)};`,
        `  @%p0 bra ${insn.head};`,
      );
    }
    else if (insn.op === "jf" || insn.op === "jfi") {
      const cond = insn.cc === "lt" ? "ge" : insn.cc === "le" ? "gt" : insn.cc === "gt" ? "le" : insn.cc === "ge" ? "lt" : insn.cc === "eq" ? "ne" : "eq";
      const right = insn.op === "jf" ? slot(insn.slot) : `${insn.value}`;
      lines.push(`  setp.${cond}.s64 %p0, %a, ${right};`, `  @%p0 bra ${insn.name};`);
    } else if (insn.op === "inrange") {
      lines.push(`  mov.b64 %a, ${slot(insn.slot)};`, ...pshield("%a").map((l) => `  ${l}`), `  mov.b64 ${slot(insn.slot)}, %a;`);
    }
  }
  lines.push("}");
  return lines.join("\n");
}

export function assemblePtx(image: Image): string {
  return [".version 8.5", ".target sm_75", ".address_size 64", ...image.fns.map(pprint), ...(image.host ? [pprint(image.main)] : []), ""].join("\n");
}
