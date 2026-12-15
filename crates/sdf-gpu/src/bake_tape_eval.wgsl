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

// Runs one tape from `[first, first + count)` and returns its output register.
fn eval_tape_range(
    p: vec3<f32>,
    first: u32,
    count: u32,
    const_offset: u32,
    output_reg: u32,
) -> f32 {
    var regs: array<f32, MAX_REGS>;
    let end = first + count;
    for (var pc: u32 = first; pc < end; pc = pc + 1u) {
        let word = pruned_instrs[pc * 2u];
        let imm = pruned_instrs[pc * 2u + 1u];
        let op = word & 0xFFu;
        let dst = (word >> 8u) & 0xFFu;
        let a = (word >> 16u) & 0xFFu;
        let b = (word >> 24u) & 0xFFu;
        switch op {
            case 0u: { regs[dst] = p.x; }
            case 1u: { regs[dst] = p.y; }
            case 2u: { regs[dst] = p.z; }
            case 3u: { regs[dst] = pruned_consts[const_offset + imm]; }
            case 4u: { regs[dst] = regs[a] + regs[b]; }
            case 5u: { regs[dst] = regs[a] - regs[b]; }
            case 6u: { regs[dst] = regs[a] * regs[b]; }
            case 7u: { regs[dst] = regs[a] / regs[b]; }
            case 8u: { regs[dst] = -regs[a]; }
            case 9u: { regs[dst] = abs(regs[a]); }
            case 10u: { regs[dst] = sqrt(max(regs[a], 0.0)); }
            case 11u: { let v = regs[a]; regs[dst] = v * v; }
            case 12u: { regs[dst] = min(regs[a], regs[b]); }
            case 13u: { regs[dst] = max(regs[a], regs[b]); }
            case 14u: { regs[dst] = smooth_min(regs[a], regs[b], pruned_consts[const_offset + imm]); }
            case 15u: { regs[dst] = smooth_max(regs[a], regs[b], pruned_consts[const_offset + imm]); }
            case 16u: { regs[dst] = regs[a]; }
            case 17u: { regs[dst] = floor(regs[a]); }
            case 18u: {
                let base = imm & 0xFFFFu;
                let z = imm >> 16u;
                regs[dst] = fbm_terrain(
                    vec3<f32>(regs[a], regs[b], regs[z]),
                    pruned_consts[const_offset + base],
                    pruned_consts[const_offset + base + 1u],
                    pruned_consts[const_offset + base + 2u],
                    u32(pruned_consts[const_offset + base + 3u] + 0.5),
                    u32(pruned_consts[const_offset + base + 4u] + 0.5),
                );
            }
            case 19u: {
                regs[dst] = sample_pruned_consts(
                    vec3<f32>(regs[a], regs[b], regs[imm >> 16u]),
                    const_offset + (imm & 0xFFFFu),
                );
            }
            default: {}
        }
    }
    return regs[output_reg];
}

// The same interpreter with a 16-float register file.
//
// Edit tapes are small: the generated world's 1,503 edit tapes need at most 12
// registers. The 128-register interpreter zeroes 512 bytes of local storage on
// every call, and the active-list fold calls it once per sample per active edit,
// so this path exists to keep that cost proportional to the tape.
fn eval_tape_range_small(
    p: vec3<f32>,
    first: u32,
    count: u32,
    const_offset: u32,
    output_reg: u32,
) -> f32 {
    var regs: array<f32, 16>;
    let end = first + count;
    for (var pc: u32 = first; pc < end; pc = pc + 1u) {
        let word = pruned_instrs[pc * 2u];
        let imm = pruned_instrs[pc * 2u + 1u];
        let op = word & 0xFFu;
        let dst = (word >> 8u) & 0xFFu;
        let a = (word >> 16u) & 0xFFu;
        let b = (word >> 24u) & 0xFFu;
        switch op {
            case 0u: { regs[dst] = p.x; }
            case 1u: { regs[dst] = p.y; }
            case 2u: { regs[dst] = p.z; }
            case 3u: { regs[dst] = pruned_consts[const_offset + imm]; }
            case 4u: { regs[dst] = regs[a] + regs[b]; }
            case 5u: { regs[dst] = regs[a] - regs[b]; }
            case 6u: { regs[dst] = regs[a] * regs[b]; }
            case 7u: { regs[dst] = regs[a] / regs[b]; }
            case 8u: { regs[dst] = -regs[a]; }
            case 9u: { regs[dst] = abs(regs[a]); }
            case 10u: { regs[dst] = sqrt(max(regs[a], 0.0)); }
            case 11u: { let v = regs[a]; regs[dst] = v * v; }
            case 12u: { regs[dst] = min(regs[a], regs[b]); }
            case 13u: { regs[dst] = max(regs[a], regs[b]); }
            case 14u: { regs[dst] = smooth_min(regs[a], regs[b], pruned_consts[const_offset + imm]); }
            case 15u: { regs[dst] = smooth_max(regs[a], regs[b], pruned_consts[const_offset + imm]); }
            case 16u: { regs[dst] = regs[a]; }
            case 17u: { regs[dst] = floor(regs[a]); }
            case 18u: {
                let base = imm & 0xFFFFu;
                let z = imm >> 16u;
                regs[dst] = fbm_terrain(
                    vec3<f32>(regs[a], regs[b], regs[z]),
                    pruned_consts[const_offset + base],
                    pruned_consts[const_offset + base + 1u],
                    pruned_consts[const_offset + base + 2u],
                    u32(pruned_consts[const_offset + base + 3u] + 0.5),
                    u32(pruned_consts[const_offset + base + 4u] + 0.5),
                );
            }
            case 19u: {
                regs[dst] = sample_pruned_consts(
                    vec3<f32>(regs[a], regs[b], regs[imm >> 16u]),
                    const_offset + (imm & 0xFFFFu),
                );
            }
            default: {}
        }
    }
    return regs[output_reg];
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

// One edit's subtree tape, from the second region of the info buffer: the
// per-slot list ranges come first, so edit `i`'s record is at `slot_count + i`.
fn eval_edit_tape(p: vec3<f32>, edit: u32, slot_count: u32) -> f32 {
    let info = pruned_info[slot_count + edit];
    if (info.registers <= 16u) {
        return eval_tape_range_small(
            p,
            info.instr_offset,
            info.instr_count,
            info.const_offset,
            info.output_reg,
        );
    }
    return eval_tape_range(
        p,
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
    for (var i: u32 = 0u; i < range.instr_count; i = i + 1u) {
        let base = (range.instr_offset + i) * 2u;
        let id = pruned_instrs[base];
        let opk = pruned_instrs[base + 1u];
        let op = opk & 0xFFu;
        let k = pruned_consts[opk >> 8u];
        let d = eval_edit_tape(p, id, slot_count);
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
