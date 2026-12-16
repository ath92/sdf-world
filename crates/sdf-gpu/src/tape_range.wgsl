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
        let word = range_instruction(pc * 2u);
        let imm = range_instruction(pc * 2u + 1u);
        let op = word & 0xFFu;
        let dst = (word >> 8u) & 0xFFu;
        let a = (word >> 16u) & 0xFFu;
        let b = (word >> 24u) & 0xFFu;
        switch op {
            case 0u: { regs[dst] = p.x; }
            case 1u: { regs[dst] = p.y; }
            case 2u: { regs[dst] = p.z; }
            case 3u: { regs[dst] = range_constant(const_offset + imm); }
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
            case 14u: { regs[dst] = smooth_min(regs[a], regs[b], range_constant(const_offset + imm)); }
            case 15u: { regs[dst] = smooth_max(regs[a], regs[b], range_constant(const_offset + imm)); }
            case 16u: { regs[dst] = regs[a]; }
            case 17u: { regs[dst] = floor(regs[a]); }
            case 18u: {
                let base = imm & 0xFFFFu;
                let z = imm >> 16u;
                regs[dst] = fbm_terrain(
                    vec3<f32>(regs[a], regs[b], regs[z]),
                    range_constant(const_offset + base),
                    range_constant(const_offset + base + 1u),
                    range_constant(const_offset + base + 2u),
                    u32(range_constant(const_offset + base + 3u) + 0.5),
                    u32(range_constant(const_offset + base + 4u) + 0.5),
                );
            }
            case 19u: {
                regs[dst] = sample_range_constants(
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
        let word = range_instruction(pc * 2u);
        let imm = range_instruction(pc * 2u + 1u);
        let op = word & 0xFFu;
        let dst = (word >> 8u) & 0xFFu;
        let a = (word >> 16u) & 0xFFu;
        let b = (word >> 24u) & 0xFFu;
        switch op {
            case 0u: { regs[dst] = p.x; }
            case 1u: { regs[dst] = p.y; }
            case 2u: { regs[dst] = p.z; }
            case 3u: { regs[dst] = range_constant(const_offset + imm); }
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
            case 14u: { regs[dst] = smooth_min(regs[a], regs[b], range_constant(const_offset + imm)); }
            case 15u: { regs[dst] = smooth_max(regs[a], regs[b], range_constant(const_offset + imm)); }
            case 16u: { regs[dst] = regs[a]; }
            case 17u: { regs[dst] = floor(regs[a]); }
            case 18u: {
                let base = imm & 0xFFFFu;
                let z = imm >> 16u;
                regs[dst] = fbm_terrain(
                    vec3<f32>(regs[a], regs[b], regs[z]),
                    range_constant(const_offset + base),
                    range_constant(const_offset + base + 1u),
                    range_constant(const_offset + base + 2u),
                    u32(range_constant(const_offset + base + 3u) + 0.5),
                    u32(range_constant(const_offset + base + 4u) + 0.5),
                );
            }
            case 19u: {
                regs[dst] = sample_range_constants(
                    vec3<f32>(regs[a], regs[b], regs[imm >> 16u]),
                    const_offset + (imm & 0xFFFFu),
                );
            }
            default: {}
        }
    }
    return regs[output_reg];
}
