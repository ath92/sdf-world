// Interval interpreter over the shared SDF tape instruction stream.
//
// Sibling of `tape_eval.wgsl`: the opcodes, the packed two-word instruction
// format, and the `[instrs][consts]` layout are identical. Only the register
// type differs (`vec2<f32>` = `[lo, hi]` instead of a scalar), and every
// operation rounds outward so the result encloses the true field over the query
// box. The classifier uses this to prove an edit inert; a single inward
// rounding would turn "cannot win the fold here" into a hole in the surface.
//
// Bindings 1/2 are the edit corpus the bake already uses. The classifier's host
// prepends `fbm_terrain.wgsl` so `Op::FbmTerrain` gets the same evaluator as the
// value interpreter.
//
// The opcode numbers must match `sdf_core::tape::Op`:
//   0 InputX, 1 InputY, 2 InputZ, 3 Const,
//   4 Add, 5 Sub, 6 Mul, 7 Div, 8 Neg, 9 Abs, 10 Sqrt, 11 Square,
//   12 Min, 13 Max, 14 SmoothMin, 15 SmoothMax, 16 Copy, 17 Floor,
//   18 FbmTerrain.

@group(0) @binding(1) var<storage, read> interval_instrs: array<u32>;
@group(0) @binding(2) var<storage, read> interval_consts: array<f32>;

const IV_MAX_REGS: u32 = 128u;
// WGSL 1.0 has no `bitcast` in const expressions, so the interval identity is
// the largest finite f32 rather than +inf. Every real edit value is many orders
// of magnitude below it, so `min(big, x) == x` for every meaningful interval,
// and the arithmetic that can overflow to +inf is directed-rounded anyway.
const IV_BIG: f32 = 3.4028234663852886e38;
const IV_WHOLE: vec2<f32> = vec2<f32>(-IV_BIG, IV_BIG);
const IV_EMPTY: vec2<f32> = vec2<f32>(IV_BIG, IV_BIG);

fn iv_is_nan(v: f32) -> bool {
    return v != v;
}

/// Next representable f32 above `v`; `+inf` and NaN are fixed points.
fn next_up(v: f32) -> f32 {
    if (iv_is_nan(v) || v == IV_BIG) {
        return v;
    }
    if (v == 0.0) {
        return bitcast<f32>(1u);
    }
    let u = bitcast<u32>(v);
    return bitcast<f32>(select(u - 1u, u + 1u, v > 0.0));
}

/// Next representable f32 below `v`; `-inf` and NaN are fixed points.
fn next_down(v: f32) -> f32 {
    return -next_up(-v);
}

fn iv_down(v: f32) -> f32 {
    return next_down(v);
}

fn iv_up(v: f32) -> f32 {
    return next_up(v);
}

fn iv(lo: f32, hi: f32) -> vec2<f32> {
    return vec2<f32>(lo, hi);
}

/// Collapse a possibly-NaN interval to the whole line.
fn iv_sanitise(v: vec2<f32>) -> vec2<f32> {
    if (iv_is_nan(v.x) || iv_is_nan(v.y)) {
        return IV_WHOLE;
    }
    if (v.x > v.y) {
        return IV_WHOLE;
    }
    return v;
}

fn iv_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return iv(iv_down(a.x + b.x), iv_up(a.y + b.y));
}

fn iv_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return iv(iv_down(a.x - b.y), iv_up(a.y - b.x));
}

fn iv_neg(a: vec2<f32>) -> vec2<f32> {
    return iv(-a.y, -a.x);
}

fn iv_infinite(a: vec2<f32>) -> bool {
    return a.x <= -IV_BIG || a.x >= IV_BIG || a.y <= -IV_BIG || a.y >= IV_BIG;
}

fn iv_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    // An infinite operand makes the four-product rule produce NaN (`0 * inf`)
    // or an unsound bound. The whole line is conservative and only costs
    // tightness in the first steps of a fold.
    if (iv_infinite(a) || iv_infinite(b)) {
        return IV_WHOLE;
    }
    let p0 = a.x * b.x;
    let p1 = a.x * b.y;
    let p2 = a.y * b.x;
    let p3 = a.y * b.y;
    let lo = min(min(p0, p1), min(p2, p3));
    let hi = max(max(p0, p1), max(p2, p3));
    return iv_sanitise(iv(iv_down(lo), iv_up(hi)));
}

fn iv_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    if (b.x <= 0.0 && b.y >= 0.0) {
        return IV_WHOLE;
    }
    if (iv_infinite(a) || iv_infinite(b)) {
        return IV_WHOLE;
    }
    let recip = iv(iv_down(1.0 / b.y), iv_up(1.0 / b.x));
    return iv_mul(a, recip);
}

fn iv_abs(a: vec2<f32>) -> vec2<f32> {
    let hi = iv_up(max(abs(a.x), abs(a.y)));
    if (a.x <= 0.0 && a.y >= 0.0) {
        return iv(0.0, hi);
    }
    return iv(iv_down(min(abs(a.x), abs(a.y))), hi);
}

fn iv_sqrt(a: vec2<f32>) -> vec2<f32> {
    let lo = iv_down(sqrt(max(a.x, 0.0)));
    let hi = iv_up(sqrt(max(a.y, 0.0)));
    return iv_sanitise(iv(lo, hi));
}

fn iv_square(a: vec2<f32>) -> vec2<f32> {
    let hi = iv_up(max(a.x * a.x, a.y * a.y));
    if (a.x <= 0.0 && a.y >= 0.0) {
        return iv(0.0, hi);
    }
    return iv(iv_down(min(a.x * a.x, a.y * a.y)), hi);
}

fn iv_min(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return iv(min(a.x, b.x), min(a.y, b.y));
}

fn iv_max(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return iv(max(a.x, b.x), max(a.y, b.y));
}

fn iv_floor(a: vec2<f32>) -> vec2<f32> {
    return iv(floor(a.x), floor(a.y));
}

/// `smooth_min` is monotone in both arguments for `k >= 0`, so applying it to
/// the endpoints encloses every pair in the operand intervals.
// Same value semantics as `tape_eval.wgsl`, duplicated so the interval module
// does not have to pull in the value interpreter's bindings.
fn iv_smooth_min_value(a: f32, b: f32, k: f32) -> f32 {
    if (k <= 0.0) {
        return min(a, b);
    }
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

fn iv_smooth_max_value(a: f32, b: f32, k: f32) -> f32 {
    if (k <= 0.0) {
        return max(a, b);
    }
    let h = max(k - abs(a - b), 0.0) / k;
    return max(a, b) + h * h * k * 0.25;
}

fn iv_smooth_min(a: vec2<f32>, b: vec2<f32>, k: f32) -> vec2<f32> {
    return iv(
        iv_down(iv_smooth_min_value(a.x, b.x, k)),
        iv_up(iv_smooth_min_value(a.y, b.y, k)),
    );
}

fn iv_smooth_max(a: vec2<f32>, b: vec2<f32>, k: f32) -> vec2<f32> {
    return iv(
        iv_down(iv_smooth_max_value(a.x, b.x, k)),
        iv_up(iv_smooth_max_value(a.y, b.y, k)),
    );
}

// iq's fBM terrain interval: the host box bound intersected with one centre
// probe plus the box radius, using the measured 1-Lipschitz property. This is
// formula-for-formula identical to `FbmTerrain::interval` on the CPU.
fn terrain_interval(
    x: vec2<f32>,
    y: vec2<f32>,
    z: vec2<f32>,
    const_offset: u32,
    base: u32,
) -> vec2<f32> {
    let half_width = interval_consts[const_offset + base];
    let depth = interval_consts[const_offset + base + 1u];
    let cell_size = interval_consts[const_offset + base + 2u];
    let octaves = u32(interval_consts[const_offset + base + 3u] + 0.5);
    let seed = u32(interval_consts[const_offset + base + 4u] + 0.5);

    if (!(x.x <= x.y) || !(y.x <= y.y) || !(z.x <= z.y)) {
        return IV_WHOLE;
    }
    let scale = cell_size;
    let local_min = vec3<f32>(x.x, y.x, z.x) / scale;
    let local_max = vec3<f32>(x.y, y.y, z.y) / scale;
    let half = vec3<f32>(half_width, 0.5 * depth, half_width) / scale;
    let centre = vec3<f32>(0.0, -half.y, 0.0);
    let rel_min = local_min - centre;
    let rel_max = local_max - centre;
    let near = max(vec3<f32>(0.0), max(rel_min, -rel_max));
    let far = max(abs(rel_min), abs(rel_max));
    let near_q = max(near - half, vec3<f32>(0.0));
    let far_q = max(far - half, vec3<f32>(0.0));
    let host_lo = (length(near_q) + min(max(near_q.x, max(near_q.y, near_q.z)), 0.0))
        * scale - 0.30 * scale;
    let host_hi = (length(far_q) + min(max(far_q.x, max(far_q.y, far_q.z)), 0.0)) * scale;

    // The probe is in the tape's frame (world for the product bake), not the
    // cell-size-normalised local frame: `fbm_terrain` divides by `cell_size`
    // itself, exactly like `FbmTerrain::eval`.
    let probe = vec3<f32>(
        (x.x + x.y) * 0.5,
        (y.x + y.y) * 0.5,
        (z.x + z.y) * 0.5,
    );
    let value = fbm_terrain(probe, half_width, depth, cell_size, octaves, seed);
    let reach = 0.5 * length(vec3<f32>(x.y - x.x, y.y - y.x, z.y - z.x));
    let lo = iv_down(max(host_lo, value - reach));
    let hi = iv_up(min(host_hi, value + reach));
    return iv_sanitise(iv(min(lo, hi), hi));
}

fn sampled_field_interval(x: vec2<f32>, y: vec2<f32>, z: vec2<f32>, base: u32) -> vec2<f32> {
    if (iv_infinite(x) || iv_infinite(y) || iv_infinite(z)) {
        return IV_WHOLE;
    }
    let low = vec3<f32>(x.x, y.x, z.x);
    let high = vec3<f32>(x.y, y.y, z.y);
    let centre = low * 0.5 + high * 0.5;
    let radius = 2.0 * length(max(high - centre, centre - low));
    if (interval_consts[base] != 0.0) {
        return sampled_grid_interval(centre, radius, base, false);
    }
    let count = u32(interval_consts[base + 1u]);
    var bound = sampled_grid_interval(centre, radius, base + u32(interval_consts[base + 3u]), true);
    for (var i = 1u; i < count; i++) {
        let level = base + u32(interval_consts[base + 3u + i]);
        let next = sampled_grid_interval(centre, radius, level, true);
        bound = vec2<f32>(min(bound.x, next.x), max(bound.y, next.y));
    }
    return bound;
}

fn sampled_grid_interval(centre: vec3<f32>, radius: f32, base: u32, sparse: bool) -> vec2<f32> {
    let value = sample_grid_interval_consts(centre, base, sparse);
    // Cover interpolation and the distance extension's f32 roundoff.
    let pad = 0.000002 * max(abs(value) + radius + interval_consts[base + 1u], 1.0);
    return iv_sanitise(iv(iv_down(value - radius - pad), iv_up(value + radius + pad)));
}

/// One tape's interval over `box` (per-axis `[lo, hi]`).
///
/// `const_offset` is added to every `Const` index, exactly like
/// `eval_tape_range`. An unknown opcode returns the whole line; the host marks
/// such an edit unsupported, and the transaction fails on the summary instead
/// of silently classifying with a hole.
fn eval_tape_interval(
    box_x: vec2<f32>,
    box_y: vec2<f32>,
    box_z: vec2<f32>,
    first: u32,
    count: u32,
    const_offset: u32,
    output_reg: u32,
) -> vec2<f32> {
    var regs: array<vec2<f32>, IV_MAX_REGS>;
    let end = first + count;
    for (var pc: u32 = first; pc < end; pc = pc + 1u) {
        let word = interval_instrs[pc * 2u];
        let imm = interval_instrs[pc * 2u + 1u];
        let op = word & 0xFFu;
        let dst = (word >> 8u) & 0xFFu;
        let a = (word >> 16u) & 0xFFu;
        let b = (word >> 24u) & 0xFFu;
        switch op {
            case 0u: {
                regs[dst] = box_x;
            }
            case 1u: {
                regs[dst] = box_y;
            }
            case 2u: {
                regs[dst] = box_z;
            }
            case 3u: {
                // The corpus stores f32; the exact f64 constant is gone, so
                // widen by one step on each side.
                let c = interval_consts[const_offset + imm];
                regs[dst] = iv(next_down(c), next_up(c));
            }
            case 4u: {
                regs[dst] = iv_add(regs[a], regs[b]);
            }
            case 5u: {
                regs[dst] = iv_sub(regs[a], regs[b]);
            }
            case 6u: {
                regs[dst] = iv_mul(regs[a], regs[b]);
            }
            case 7u: {
                regs[dst] = iv_div(regs[a], regs[b]);
            }
            case 8u: {
                regs[dst] = iv_neg(regs[a]);
            }
            case 9u: {
                regs[dst] = iv_abs(regs[a]);
            }
            case 10u: {
                regs[dst] = iv_sqrt(regs[a]);
            }
            case 11u: {
                regs[dst] = iv_square(regs[a]);
            }
            case 12u: {
                regs[dst] = iv_min(regs[a], regs[b]);
            }
            case 13u: {
                regs[dst] = iv_max(regs[a], regs[b]);
            }
            case 14u: {
                regs[dst] = iv_smooth_min(regs[a], regs[b], interval_consts[const_offset + imm]);
            }
            case 15u: {
                regs[dst] = iv_smooth_max(regs[a], regs[b], interval_consts[const_offset + imm]);
            }
            case 16u: {
                regs[dst] = regs[a];
            }
            case 17u: {
                regs[dst] = iv_floor(regs[a]);
            }
            case 18u: {
                let base = imm & 0xFFFFu;
                let zreg = imm >> 16u;
                regs[dst] = terrain_interval(
                    regs[a],
                    regs[b],
                    regs[zreg],
                    const_offset,
                    base,
                );
            }
            case 19u: {
                regs[dst] = sampled_field_interval(
                    regs[a], regs[b], regs[imm >> 16u], const_offset + (imm & 0xFFFFu),
                );
            }
            default: {
                regs[dst] = IV_WHOLE;
            }
        }
    }
    return regs[output_reg];
}

/// Small-register variant of [`eval_tape_interval`], mirroring the bake's
/// `eval_tape_range_small` split. Most edit tapes use well under 16 registers;
/// keeping those in a 16-entry array avoids spilling a 128-entry interval file
/// per evaluated edit.
fn eval_tape_interval_small(
    box_x: vec2<f32>,
    box_y: vec2<f32>,
    box_z: vec2<f32>,
    first: u32,
    count: u32,
    const_offset: u32,
    output_reg: u32,
) -> vec2<f32> {
    var regs: array<vec2<f32>, 16>;
    let end = first + count;
    for (var pc: u32 = first; pc < end; pc = pc + 1u) {
        let word = interval_instrs[pc * 2u];
        let imm = interval_instrs[pc * 2u + 1u];
        let op = word & 0xFFu;
        let dst = (word >> 8u) & 0xFFu;
        let a = (word >> 16u) & 0xFFu;
        let b = (word >> 24u) & 0xFFu;
        switch op {
            case 0u: {
                regs[dst] = box_x;
            }
            case 1u: {
                regs[dst] = box_y;
            }
            case 2u: {
                regs[dst] = box_z;
            }
            case 3u: {
                let c = interval_consts[const_offset + imm];
                regs[dst] = iv(next_down(c), next_up(c));
            }
            case 4u: {
                regs[dst] = iv_add(regs[a], regs[b]);
            }
            case 5u: {
                regs[dst] = iv_sub(regs[a], regs[b]);
            }
            case 6u: {
                regs[dst] = iv_mul(regs[a], regs[b]);
            }
            case 7u: {
                regs[dst] = iv_div(regs[a], regs[b]);
            }
            case 8u: {
                regs[dst] = iv_neg(regs[a]);
            }
            case 9u: {
                regs[dst] = iv_abs(regs[a]);
            }
            case 10u: {
                regs[dst] = iv_sqrt(regs[a]);
            }
            case 11u: {
                regs[dst] = iv_square(regs[a]);
            }
            case 12u: {
                regs[dst] = iv_min(regs[a], regs[b]);
            }
            case 13u: {
                regs[dst] = iv_max(regs[a], regs[b]);
            }
            case 14u: {
                regs[dst] = iv_smooth_min(regs[a], regs[b], interval_consts[const_offset + imm]);
            }
            case 15u: {
                regs[dst] = iv_smooth_max(regs[a], regs[b], interval_consts[const_offset + imm]);
            }
            case 16u: {
                regs[dst] = regs[a];
            }
            case 17u: {
                regs[dst] = iv_floor(regs[a]);
            }
            case 18u: {
                let base = imm & 0xFFFFu;
                let zreg = imm >> 16u;
                regs[dst] = terrain_interval(regs[a], regs[b], regs[zreg], const_offset, base);
            }
            case 19u: {
                regs[dst] = sampled_field_interval(
                    regs[a], regs[b], regs[imm >> 16u], const_offset + (imm & 0xFFFFu),
                );
            }
            default: {
                regs[dst] = IV_WHOLE;
            }
        }
    }
    return regs[output_reg];
}
