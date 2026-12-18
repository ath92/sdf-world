// Per-brick pruned tape interpreter for the brick bake.
// Opcode numbers match `sdf_core::tape::Op`; smooth helpers come from tape_eval.

struct PrunedTapeInfo {
    instr_offset: u32,
    instr_count: u32,
    const_offset: u32,
    output_reg: u32,
    registers: u32,
    material: u32,
};

@group(0) @binding(10) var<storage, read> pruned_instrs: array<u32>;
@group(0) @binding(11) var<storage, read> pruned_consts: array<f32>;
@group(0) @binding(12) var<storage, read> pruned_info: array<PrunedTapeInfo>;

fn range_instruction(index: u32) -> u32 {
    return pruned_instrs[index];
}

fn range_constant(index: u32) -> f32 {
    return pruned_consts[index];
}

fn sample_range_constants(point: vec3<f32>, offset: u32) -> f32 {
    return sample_pruned_consts(point, offset);
}

// One brick's pruned tape (the Phase 4 path).
fn eval_pruned_tape(p: vec3<f32>, index: u32) -> f32 {
    let info = pruned_info[index];
    return eval_tape_range(
        p,
        info.instr_offset,
        info.instr_count,
        info.const_offset,
        info.output_reg,
    );
}

// Evaluate one edit's subtree at its already-mapped coordinate.
fn eval_edit_tape(point: vec3<f32>, info: PrunedTapeInfo) -> f32 {
    if ((info.registers & 255u) <= 16u) {
        return eval_tape_range_small(
            point,
            info.instr_offset,
            info.instr_count,
            info.const_offset,
            info.output_reg,
        );
    }
    return eval_tape_range(
        point,
        info.instr_offset,
        info.instr_count,
        info.const_offset,
        info.output_reg,
    );
}

// A brick's active edit list, folded in authoring order.
//
// `pruned_instrs` starts with the reference region: two words per reference,
// `[edit id, op | blend_index << 8]`. The blend radius lives in the constant
// pool at `blend_index`, which keeps the fold to the three buffers the pruned
// path already uses.
fn eval_active_fold(p: vec3<f32>, slot: u32, slot_count: u32) -> f32 {
    var acc = 1e30;
    let range = pruned_info[slot];
    var mapped = DeformPoint(0u, p);
    for (var i: u32 = 0u; i < range.instr_count; i = i + 1u) {
        let base = (range.instr_offset + i) * 2u;
        let id = pruned_instrs[base];
        let opk = pruned_instrs[base + 1u];
        let op = opk & 0xFFu;
        let k = pruned_consts[opk >> 8u];
        let info = pruned_info[slot_count + id];
        mapped = map_deform_point(p, info.registers, mapped);
        let d = eval_edit_tape(mapped.point, info);
        if (op == 0u) {
            acc = min(acc, d);
        } else if (op == 1u) {
            acc = max(acc, -d);
        } else if (op == 2u) {
            acc = max(acc, d);
        } else if (op == 3u) {
            acc = smooth_min(acc, d, k);
        } else if (op == 4u) {
            acc = smooth_max(acc, -d, k);
        } else {
            acc = smooth_max(acc, d, k);
        }
    }
    return acc;
}
