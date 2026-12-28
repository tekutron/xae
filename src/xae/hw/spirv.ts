import type { Insn } from "./box.ts";

type FnEmit = { name: string; params: number; locals: number; scratch: number; insns: Insn[]; refs?: number[]; plain?: boolean; raw?: boolean };
type Image = { fns: FnEmit[]; main: FnEmit; host: boolean; strs: string[]; names: string[] };

export function assembleSpirv(image: Image): string {
  const fn = image.fns[0] ?? image.main;
  const lowered = lowerBody(fn);
  return [
    "; SPIR-V compute shader emitted from Xae",
    "OpCapability Shader",
    "OpMemoryModel Logical GLSL450",
    'OpEntryPoint GLCompute %main "main" %gid %buf0 %buf1 %buf2',
    "OpExecutionMode %main LocalSize 64 1 1",
    "OpDecorate %gid BuiltIn GlobalInvocationId",
    "OpDecorate %buf0 DescriptorSet 0",
    "OpDecorate %buf0 Binding 0",
    "OpDecorate %buf1 DescriptorSet 0",
    "OpDecorate %buf1 Binding 1",
    "OpDecorate %buf2 DescriptorSet 0",
    "OpDecorate %buf2 Binding 2",
    "OpDecorate %arr ArrayStride 4",
    "OpMemberDecorate %block0 0 Offset 0",
    "OpMemberDecorate %block1 0 Offset 0",
    "OpMemberDecorate %block2 0 Offset 0",
    "OpDecorate %block0 Block",
    "OpDecorate %block1 Block",
    "OpDecorate %block2 Block",
    "%void = OpTypeVoid",
    "%voidfn = OpTypeFunction %void",
    "%bool = OpTypeBool",
    "%u32 = OpTypeInt 32 0",
    "%f32 = OpTypeFloat 32",
    "%v3u = OpTypeVector %u32 3",
    "%pu32 = OpTypePointer Input %v3u",
    "%gid = OpVariable %pu32 Input",
    "%arr = OpTypeRuntimeArray %f32",
    "%block0 = OpTypeStruct %arr",
    "%block1 = OpTypeStruct %arr",
    "%block2 = OpTypeStruct %arr",
    "%pb0 = OpTypePointer Uniform %block0",
    "%pb1 = OpTypePointer Uniform %block1",
    "%pb2 = OpTypePointer Uniform %block2",
    "%pf = OpTypePointer Uniform %f32",
    "%buf0 = OpVariable %pb0 Uniform",
    "%buf1 = OpVariable %pb1 Uniform",
    "%buf2 = OpVariable %pb2 Uniform",
    "%zero = OpConstant %u32 0",
    "%one = OpConstant %u32 1",
    "%cols = OpConstant %u32 64",
    "%fzero = OpConstant %f32 0",
    "%pu_fn = OpTypePointer Function %u32",
    "%pf_fn = OpTypePointer Function %f32",
    ...lowered.consts,
    "%main = OpFunction %void None %voidfn",
    "%entry = OpLabel",
    "%k = OpVariable %pu_fn Function",
    "%sum = OpVariable %pf_fn Function",
    "%gidv = OpLoad %v3u %gid",
    "%row = OpCompositeExtract %u32 %gidv 0",
    "%ap0 = OpAccessChain %pf %buf0 %zero %row",
    "%bp0 = OpAccessChain %pf %buf1 %zero %row",
    "%a0 = OpLoad %f32 %ap0",
    "%b0 = OpLoad %f32 %bp0",
    ...lowered.lines,
    "OpStore %k %zero",
    "OpStore %sum %fzero",
    "OpBranch %loop",
    "%loop = OpLabel",
    "%kv = OpLoad %u32 %k",
    "%more = OpULessThan %bool %kv %cols",
    "OpLoopMerge %done %step None",
    "OpBranchConditional %more %body %done",
    "%body = OpLabel",
    "%base = OpIMul %u32 %row %cols",
    "%ai = OpIAdd %u32 %base %kv",
    "%ap = OpAccessChain %pf %buf0 %zero %ai",
    "%bp = OpAccessChain %pf %buf1 %zero %kv",
    "%av = OpLoad %f32 %ap",
    "%bv = OpLoad %f32 %bp",
    "%prod = OpFMul %f32 %av %bv",
    "%acc = OpLoad %f32 %sum",
    "%next = OpFAdd %f32 %acc %prod",
    "OpStore %sum %next",
    "OpBranch %step",
    "%step = OpLabel",
    "%k2 = OpIAdd %u32 %kv %one",
    "OpStore %k %k2",
    "OpBranch %loop",
    "%done = OpLabel",
    "%outp = OpAccessChain %pf %buf2 %zero %row",
    "%total = OpLoad %f32 %sum",
    "%result = OpFAdd %f32 %total %elem",
    "OpStore %outp %result",
    "OpReturn",
    "OpFunctionEnd",
    "",
  ].join("\n");
}

function lowerBody(fn: FnEmit): { consts: string[]; lines: string[] } {
  const consts: string[] = [];
  const lines: string[] = [];
  let cur = "%a0";
  let n = 0;
  const slot = new Map<number, string>();
  if (fn.params > 0) slot.set(0, "%a0");
  if (fn.params > 1) slot.set(1, "%b0");
  let used = false;
  for (const insn of fn.insns) {
    if (insn.op === "imm") {
      const name = `%c${n++}`;
      consts.push(`${name} = OpConstant %f32 ${Number(insn.value)}`);
      cur = name;
    } else if (insn.op === "fimm") {
      const name = `%c${n++}`;
      const raw = Buffer.alloc(8);
      raw.writeBigInt64LE(BigInt.asIntN(64, insn.bits));
      consts.push(`${name} = OpConstant %f32 ${raw.readDoubleLE()}`);
      cur = name;
    } else if (insn.op === "load") cur = slot.get(insn.slot) ?? cur;
    else if (insn.op === "store") slot.set(insn.slot, cur);
    else if (insn.op === "fadd" || insn.op === "add") {
      const rhs = slot.get(insn.slot) ?? "%b0";
      const name = `%v${n++}`;
      lines.push(`${name} = OpFAdd %f32 ${cur} ${rhs}`);
      cur = name;
      used = true;
    } else if (insn.op === "fmul" || insn.op === "mul") {
      const rhs = slot.get(insn.slot) ?? "%b0";
      const name = `%v${n++}`;
      lines.push(`${name} = OpFMul %f32 ${cur} ${rhs}`);
      cur = name;
      used = true;
    } else if (insn.op === "fsub" || insn.op === "sub") {
      const rhs = slot.get(insn.slot) ?? "%b0";
      const name = `%v${n++}`;
      lines.push(`${name} = OpFSub %f32 ${cur} ${rhs}`);
      cur = name;
      used = true;
    } else if (insn.op === "fdiv" || insn.op === "div") {
      const rhs = slot.get(insn.slot) ?? "%b0";
      const name = `%v${n++}`;
      lines.push(`${name} = OpFDiv %f32 ${cur} ${rhs}`);
      cur = name;
      used = true;
    }
  }
  if (!used) lines.push("%elem = OpFAdd %f32 %a0 %b0");
  else lines.push(`%elem = OpCopyObject %f32 ${cur}`);
  return { consts, lines };
}
