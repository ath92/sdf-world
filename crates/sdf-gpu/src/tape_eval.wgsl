// Shared scalar tape interpreter.
//
// Opcode numbers must match `sdf_core::tape::Op`:
//   0 InputX, 1 InputY, 2 InputZ, 3 Const,
//   4 Add, 5 Sub, 6 Mul, 7 Div, 8 Neg, 9 Abs, 10 Sqrt, 11 Square,
//   12 Min, 13 Max, 14 SmoothMin, 15 SmoothMax, 16 Copy, 17 Floor,
//   18 FbmTerrain (see fbm_terrain.wgsl).

const MAX_REGS: u32 = 128u;

// Packed instruction stream: two u32 words per instruction.
//   word0 = op | dst << 8 | a << 16 | b << 24
//   word1 = imm (constant index)
@group(0) @binding(1) var<storage, read> instrs: array<u32>;
@group(0) @binding(2) var<storage, read> constants: array<f32>;

fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    if (k <= 0.0) {
        return min(a, b);
    }
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

fn smooth_max(a: f32, b: f32, k: f32) -> f32 {
    if (k <= 0.0) {
        return max(a, b);
    }
    let h = max(k - abs(a - b), 0.0) / k;
    return max(a, b) + h * h * k * 0.25;
}

fn eval_tape(p: vec3<f32>, output_reg: u32) -> f32 {
    var regs: array<f32, MAX_REGS>;

    for (var pc: u32 = 0u; pc < arrayLength(&instrs); pc = pc + 2u) {
        let word = instrs[pc];
        let imm = instrs[pc + 1u];
        let op = word & 0xFFu;
        let dst = (word >> 8u) & 0xFFu;
        let a = (word >> 16u) & 0xFFu;
        let b = (word >> 24u) & 0xFFu;
        switch op {
            case 0u: {
                regs[dst] = p.x;
            }
            case 1u: {
                regs[dst] = p.y;
            }
            case 2u: {
                regs[dst] = p.z;
            }
            case 3u: {
                regs[dst] = constants[imm];
            }
            case 4u: {
                regs[dst] = regs[a] + regs[b];
            }
            case 5u: {
                regs[dst] = regs[a] - regs[b];
            }
            case 6u: {
                regs[dst] = regs[a] * regs[b];
            }
            case 7u: {
                regs[dst] = regs[a] / regs[b];
            }
            case 8u: {
                regs[dst] = -regs[a];
            }
            case 9u: {
                regs[dst] = abs(regs[a]);
            }
            case 10u: {
                regs[dst] = sqrt(max(regs[a], 0.0));
            }
            case 11u: {
                let v = regs[a];
                regs[dst] = v * v;
            }
            case 12u: {
                regs[dst] = min(regs[a], regs[b]);
            }
            case 13u: {
                regs[dst] = max(regs[a], regs[b]);
            }
            case 14u: {
                regs[dst] = smooth_min(regs[a], regs[b], constants[imm]);
            }
            case 15u: {
                regs[dst] = smooth_max(regs[a], regs[b], constants[imm]);
            }
            case 16u: {
                regs[dst] = regs[a];
            }
            case 17u: {
                regs[dst] = floor(regs[a]);
            }
            case 18u: {
                let base = imm & 0xFFFFu;
                let z = imm >> 16u;
                regs[dst] = fbm_terrain(
                    vec3<f32>(regs[a], regs[b], regs[z]),
                    constants[base],
                    constants[base + 1u],
                    constants[base + 2u],
                    u32(constants[base + 3u] + 0.5),
                    u32(constants[base + 4u] + 0.5),
                );
            }
            case 19u: {
                regs[dst] = sample_constants(
                    vec3<f32>(regs[a], regs[b], regs[imm >> 16u]),
                    (imm & 0xFFFFu),
                );
            }
            default: {
            }
        }
    }

    return regs[output_reg];
}
