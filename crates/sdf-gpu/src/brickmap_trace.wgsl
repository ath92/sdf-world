// Sparse brickmap traversal: exact tape refinement (default) or the field-only
// lossy hit path (interpolated R8 values, no tape evaluation).

struct TraceParams {
    eye: vec4<f32>,
    forward: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    // xyz = sun direction, w = camera fill strength.
    light: vec4<f32>,
    // width, height, debug mode, max steps
    resolution: vec4<u32>,
    // tan(fov/2), aspect, epsilon, max distance
    misc: vec4<f32>,
    grid_min: vec4<f32>,
    grid_extent: vec4<f32>,
    // grid, slot count, output register, exact refine flag
    grid_info: vec4<u32>,
    // atlas width, 0, 0, 0
    atlas_info: vec4<u32>,
    // 1 / Lipschitz, trace scan window in voxels, 0, 0
    step_scale: vec4<f32>,
    // pruned tape count, enabled, 0, 0
    tape_info: vec4<u32>,
    pipe: CutPipeUniform,
};

struct BrickMeta {
    aabb_min: vec3<f32>,
    scale: f32,
    aabb_max: vec3<f32>,
    flags: u32,
};

struct BrickNode {
    aabb_min: vec4<f32>,
    aabb_max: vec4<f32>,
    first_child: u32,
    flags: u32,
    mask_lo: u32,
    mask_hi: u32,
};

struct TapeInfo {
    instr_offset: u32,
    instr_count: u32,
    const_offset: u32,
    output_reg: u32,
    registers: u32,
    material: u32,
};

@group(0) @binding(0) var<uniform> params: TraceParams;
@group(0) @binding(3) var brick_map: texture_3d<u32>;
@group(0) @binding(4) var<storage, read> brick_meta: array<BrickMeta>;
@group(0) @binding(5) var<storage, read> tree: array<BrickNode>;
@group(0) @binding(6) var atlas: texture_3d<f32>;
@group(0) @binding(7) var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(8) var depth_hit: texture_storage_2d<rgba32float, write>;
@group(0) @binding(9) var normal_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(10) var<storage, read> tape_instrs: array<u32>;
@group(0) @binding(11) var<storage, read> tape_consts: array<f32>;
@group(0) @binding(12) var<storage, read> tape_info: array<TapeInfo>;
@group(0) @binding(13) var counters_out: texture_storage_2d<rgba32uint, write>;

const LEAF: u32 = 1u;
const EMPTY: u32 = 0xffffffffu;
const STACK: u32 = 256u;

fn cell_coords(cell: u32) -> vec3<u32> {
    let g = params.grid_info.x;
    return vec3<u32>(cell % g, (cell / g) % g, cell / (g * g));
}

fn cell_to_linear(cell: vec3<i32>, grid: u32) -> u32 {
    return u32(cell.x) + grid * (u32(cell.y) + grid * u32(cell.z));
}

fn intersect_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let inv = vec3<f32>(1.0) / rd;
    let t0 = (bmin - ro) * inv;
    let t1 = (bmax - ro) * inv;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    return vec2<f32>(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}

fn load_atlas(c: vec3<i32>) -> f32 {
    let limit = i32(params.atlas_info.x) - 1;
    return textureLoad(atlas, clamp(c, vec3<i32>(0), vec3<i32>(limit)), 0).r;
}

fn sample_brick(p: vec3<f32>, cell: u32, slot: u32, scale: f32) -> f32 {
    let grid = params.grid_info.x;
    let atlas_width = params.atlas_info.x;
    let cell_size = params.grid_extent.x / f32(grid);
    let h = cell_size / 7.0;
    let cc = cell_coords(cell);
    let brick_min = params.grid_min.xyz + vec3<f32>(cc) * cell_size;
    let local = clamp((p - brick_min) / h, vec3<f32>(0.0), vec3<f32>(7.0));
    let base = clamp(vec3<i32>(floor(local)), vec3<i32>(0), vec3<i32>(7));
    let f = clamp(fract(local), vec3<f32>(0.0), vec3<f32>(1.0));
    let slice_x = i32(slot % grid);
    let slice_y = i32((slot / grid) % grid);
    let slice_z = i32(slot / (grid * grid));
    let base_atlas = vec3<i32>(slice_x * 8, slice_y * 8, slice_z * 8);
    let x0 = base.x;
    let y0 = base.y;
    let z0 = base.z;
    let x1 = min(x0 + 1, 7);
    let y1 = min(y0 + 1, 7);
    let z1 = min(z0 + 1, 7);
    let c000 = load_atlas(base_atlas + vec3<i32>(x0, y0, z0));
    let c100 = load_atlas(base_atlas + vec3<i32>(x1, y0, z0));
    let c010 = load_atlas(base_atlas + vec3<i32>(x0, y1, z0));
    let c110 = load_atlas(base_atlas + vec3<i32>(x1, y1, z0));
    let c001 = load_atlas(base_atlas + vec3<i32>(x0, y0, z1));
    let c101 = load_atlas(base_atlas + vec3<i32>(x1, y0, z1));
    let c011 = load_atlas(base_atlas + vec3<i32>(x0, y1, z1));
    let c111 = load_atlas(base_atlas + vec3<i32>(x1, y1, z1));
    let c00 = mix(c000, c100, f.x);
    let c10 = mix(c010, c110, f.x);
    let c01 = mix(c001, c101, f.x);
    let c11 = mix(c011, c111, f.x);
    let q = mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
    return (q - 0.5) * scale;
}

fn eval_pruned_tape(p: vec3<f32>, index: u32) -> f32 {
    var regs: array<f32, MAX_REGS>;
    let info = tape_info[index];
    let first = info.instr_offset;
    let end = first + info.instr_count;
    for (var pc: u32 = first; pc < end; pc = pc + 1u) {
        let word = tape_instrs[pc * 2u];
        let imm = tape_instrs[pc * 2u + 1u];
        let op = word & 0xFFu;
        let dst = (word >> 8u) & 0xFFu;
        let a = (word >> 16u) & 0xFFu;
        let b = (word >> 24u) & 0xFFu;
        switch op {
            case 0u: { regs[dst] = p.x; }
            case 1u: { regs[dst] = p.y; }
            case 2u: { regs[dst] = p.z; }
            case 3u: { regs[dst] = tape_consts[info.const_offset + imm]; }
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
            case 14u: { regs[dst] = smooth_min(regs[a], regs[b], tape_consts[info.const_offset + imm]); }
            case 15u: { regs[dst] = smooth_max(regs[a], regs[b], tape_consts[info.const_offset + imm]); }
            case 16u: { regs[dst] = regs[a]; }
            case 17u: { regs[dst] = floor(regs[a]); }
            case 18u: {
                let base = imm & 0xFFFFu;
                let z = imm >> 16u;
                regs[dst] = fbm_terrain(
                    vec3<f32>(regs[a], regs[b], regs[z]),
                    tape_consts[info.const_offset + base],
                    tape_consts[info.const_offset + base + 1u],
                    tape_consts[info.const_offset + base + 2u],
                    u32(tape_consts[info.const_offset + base + 3u] + 0.5),
                    u32(tape_consts[info.const_offset + base + 4u] + 0.5),
                );
            }
            case 19u: {
                regs[dst] = sample_tape_consts(
                    vec3<f32>(regs[a], regs[b], regs[imm >> 16u]),
                    info.const_offset + (imm & 0xFFFFu),
                );
            }
            default: {}
        }
    }
    return regs[info.output_reg];
}

fn eval_brick_tape(p: vec3<f32>, slot: u32) -> f32 {
    if (params.tape_info.x == 0u) {
        return eval_tape(p, params.grid_info.z);
    }
    return eval_pruned_tape(p, slot);
}

fn normal_tape(p: vec3<f32>, h: f32, slot: u32) -> vec3<f32> {
    let k0 = vec3<f32>(1.0, -1.0, -1.0);
    let k1 = vec3<f32>(-1.0, -1.0, 1.0);
    let k2 = vec3<f32>(-1.0, 1.0, -1.0);
    let k3 = vec3<f32>(1.0, 1.0, 1.0);
    var n = k0 * eval_brick_tape(p + k0 * h, slot);
    n += k1 * eval_brick_tape(p + k1 * h, slot);
    n += k2 * eval_brick_tape(p + k2 * h, slot);
    n += k3 * eval_brick_tape(p + k3 * h, slot);
    return normalize(n);
}

struct Hit {
    hit: bool,
    t: f32,
    p: vec3<f32>,
    normal: vec3<f32>,
    steps: u32,
    d: f32,
};

/// Sub-step placement for the field-only mode.
///
/// The trilinear field is a linear guess between two samples, so the point where
/// it crosses the hit epsilon can be estimated without touching the tape. This is
/// still "brickmap values only"; it just removes the half-voxel stair-stepping
/// that taking the raw sample position would leave in depth and silhouettes.
fn field_crossing(prev_t: f32, prev_d: f32, t: f32, d: f32, epsilon: f32) -> f32 {
    if (prev_d > epsilon && d < epsilon && t > prev_t) {
        let span = max(prev_d - d, 1e-12);
        let f = clamp((prev_d - epsilon) / span, 0.0, 1.0);
        return prev_t + (t - prev_t) * f;
    }
    return t;
}

/// Normal of the trilinear brick field, analytic in the cell containing `p`.
///
/// Taking the gradient of the same trilinear interpolant the ray marched avoids
/// the high-frequency stipple a finite-difference normal leaves on an R8 field.
/// The gradient is discontinuous at voxel boundaries, which is the visible
/// lossy trade; exact mode uses the tape normal instead.
fn normal_brick(p: vec3<f32>, cell: u32, slot: u32) -> vec3<f32> {
    let grid = params.grid_info.x;
    let cell_size = params.grid_extent.x / f32(grid);
    let h = cell_size / 7.0;
    let cc = cell_coords(cell);
    let brick_min = params.grid_min.xyz + vec3<f32>(cc) * cell_size;
    let local = clamp((p - brick_min) / h, vec3<f32>(0.0), vec3<f32>(7.0));
    // Base 6 with f = 1 is the same sample as base 7 with f = 0, but it keeps a
    // full cell for the derivative at the upper brick face.
    let base = clamp(vec3<i32>(floor(local)), vec3<i32>(0), vec3<i32>(6));
    let f = clamp(local - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));
    let slice_x = i32(slot % grid);
    let slice_y = i32((slot / grid) % grid);
    let slice_z = i32(slot / (grid * grid));
    let base_atlas = vec3<i32>(slice_x * 8, slice_y * 8, slice_z * 8);
    let x0 = base.x;
    let y0 = base.y;
    let z0 = base.z;
    let c000 = load_atlas(base_atlas + vec3<i32>(x0, y0, z0));
    let c100 = load_atlas(base_atlas + vec3<i32>(x0 + 1, y0, z0));
    let c010 = load_atlas(base_atlas + vec3<i32>(x0, y0 + 1, z0));
    let c110 = load_atlas(base_atlas + vec3<i32>(x0 + 1, y0 + 1, z0));
    let c001 = load_atlas(base_atlas + vec3<i32>(x0, y0, z0 + 1));
    let c101 = load_atlas(base_atlas + vec3<i32>(x0 + 1, y0, z0 + 1));
    let c011 = load_atlas(base_atlas + vec3<i32>(x0, y0 + 1, z0 + 1));
    let c111 = load_atlas(base_atlas + vec3<i32>(x0 + 1, y0 + 1, z0 + 1));

    // d/dx, d/dy, d/dz of the trilinear interpolant, in world units.
    let dx = mix(
        mix(c100 - c000, c110 - c010, f.y),
        mix(c101 - c001, c111 - c011, f.y),
        f.z,
    ) / h;
    let dy = mix(
        mix(c010 - c000, c110 - c100, f.x),
        mix(c011 - c001, c111 - c101, f.x),
        f.z,
    ) / h;
    let dz = mix(
        mix(c001 - c000, c101 - c100, f.x),
        mix(c011 - c010, c111 - c110, f.x),
        f.y,
    ) / h;

    let n = vec3<f32>(dx, dy, dz);
    let len = length(n);
    if (len > 1e-12) {
        return n / len;
    }
    return vec3<f32>(0.0, 1.0, 0.0);
}

fn lossy_hit(
    ro: vec3<f32>,
    rd: vec3<f32>,
    t: f32,
    steps: u32,
    cell: u32,
    slot: u32,
    m: BrickMeta,
) -> Hit {
    let p = ro + rd * t;
    return Hit(
        true,
        t,
        p,
        normal_brick(p, cell, slot),
        steps,
        sample_brick(p, cell, slot, m.scale),
    );
}

/// Field-only coverage scan for the last fraction of a brick.
///
/// Exact mode falls back to a tape scan for grazing rays that never see a sign
/// change. Lossy mode cannot do that, so it scans the interpolated field over
/// the same bounded interval. This keeps brick-boundary silhouettes closed
/// without reintroducing tape work.
fn scan_field_hit(
    ro: vec3<f32>,
    rd: vec3<f32>,
    lo: f32,
    hi: f32,
    step: f32,
    cell: u32,
    slot: u32,
    scale: f32,
    epsilon: f32,
) -> f32 {
    let span = max(hi - lo, 0.0);
    let count = min(u32(max(ceil(span / max(step, 1e-6)), 1.0)), 64u);
    var prev_t = lo;
    var prev_d = sample_brick(ro + rd * lo, cell, slot, scale);
    if (prev_d < epsilon) {
        return lo;
    }
    for (var i: u32 = 1u; i <= count; i = i + 1u) {
        let t = lo + span * (f32(i) / f32(count));
        let d = sample_brick(ro + rd * t, cell, slot, scale);
        if (d < epsilon) {
            return field_crossing(prev_t, prev_d, t, d, epsilon);
        }
        prev_t = t;
        prev_d = d;
    }
    return -1.0;
}

/// Find an exact tape bracket inside a bounded brick interval.
///
/// Returns `(lo, hi)` with `tape(lo) > 0` and `tape(hi) <= 0`, or
/// `(-1, -1)` if this sampling did not find a sign change. The initial
/// endpoints are tested first; a short scan is only done when they do not
/// already bracket the surface.
fn scan_exact_bracket(
    ro: vec3<f32>,
    rd: vec3<f32>,
    lo_in: f32,
    hi_in: f32,
    step: f32,
    slot: u32,
) -> vec2<f32> {
    var lo = lo_in;
    var hi = hi_in;
    var dlo = eval_brick_tape(ro + rd * lo, slot);
    var dhi = eval_brick_tape(ro + rd * hi, slot);
    // A surface exactly at a brick face is a valid zero, not a failed sign
    // test. Treat it as its own bracket; otherwise boundary rays miss.
    if (dlo == 0.0) {
        return vec2<f32>(lo, lo);
    }
    if (dhi == 0.0) {
        return vec2<f32>(hi, hi);
    }
    if (dlo > 0.0 && dhi <= 0.0) {
        return vec2<f32>(lo, hi);
    }
    if (dlo <= 0.0 && dhi > 0.0) {
        return vec2<f32>(hi, lo);
    }
    let span = max(hi - lo, 0.0);
    let count = min(u32(max(ceil(span / max(step, 1e-6)), 1.0)), 32u);
    var prev_t = lo;
    var prev_d = dlo;
    for (var i: u32 = 1u; i <= count; i = i + 1u) {
        let t = lo + span * (f32(i) / f32(count));
        let d = eval_brick_tape(ro + rd * t, slot);
        if (d == 0.0) {
            return vec2<f32>(t, t);
        }
        if (prev_d > 0.0 && d <= 0.0) {
            return vec2<f32>(prev_t, t);
        }
        if (prev_d <= 0.0 && d > 0.0) {
            return vec2<f32>(t, prev_t);
        }
        prev_t = t;
        prev_d = d;
    }
    return vec2<f32>(-1.0, -1.0);
}

/// Find the closest exact-tape approach to a surface for grazing rays that
/// never produce a sign change. Returns -1 unless a sample is within epsilon.
fn scan_near_hit(
    ro: vec3<f32>,
    rd: vec3<f32>,
    lo: f32,
    hi: f32,
    step: f32,
    slot: u32,
) -> f32 {
    let span = max(hi - lo, 0.0);
    let count = min(u32(max(ceil(span / max(step, 1e-6)), 1.0)), 64u);
    var best_t = -1.0;
    var best_d = params.misc.z;
    for (var i: u32 = 0u; i <= count; i = i + 1u) {
        let t = lo + span * (f32(i) / f32(count));
        let d = abs(eval_brick_tape(ro + rd * t, slot));
        if (d < best_d) {
            best_d = d;
            best_t = t;
        }
    }
    return best_t;
}

fn exact_hit(
    ro: vec3<f32>,
    rd: vec3<f32>,
    t: f32,
    steps: u32,
    normal_h: f32,
    slot: u32,
) -> Hit {
    let p = ro + rd * t;
    return Hit(
        true,
        t,
        p,
        normal_tape(p, normal_h, slot),
        steps,
        eval_brick_tape(p, slot),
    );
}

fn bisect_hit(ro: vec3<f32>, rd: vec3<f32>, lo_in: f32, hi_in: f32, slot: u32) -> f32 {
    var lo = lo_in;
    var hi = hi_in;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let mid = 0.5 * (lo + hi);
        if (eval_brick_tape(ro + rd * mid, slot) > 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn march_brick(
    ro: vec3<f32>,
    rd: vec3<f32>,
    cell: u32,
    slot: u32,
    m: BrickMeta,
    t_entry: f32,
    t_exit: f32,
    steps: ptr<function, u32>,
    counters: ptr<function, vec4<u32>>,
) -> Hit {
    let scan = max(params.step_scale.y, 0.0);
    let exact_refine = params.grid_info.w != 0u;
    var hit = Hit(false, 0.0, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), *steps, 0.0);
    let grid = params.grid_info.x;
    let cell_size = params.grid_extent.x / f32(grid);
    let h = cell_size / 7.0;
    let normal_h = max(params.misc.z * 2.0, 1e-6);
    var t = max(t_entry, 0.0);
    var prev_t = t;
    var prev_d = sample_brick(ro + rd * t, cell, slot, m.scale);
    var min_grid_d = abs(prev_d);
    var searched_exact = false;
    for (var i: u32 = 0u; i < params.resolution.w; i = i + 1u) {
        *steps = *steps + 1u;
        if (t > t_exit) {
            break;
        }
        let p = ro + rd * t;
        let d = sample_brick(p, cell, slot, m.scale);
        min_grid_d = min(min_grid_d, abs(d));
        if (exact_refine) {
            if (abs(d) < params.misc.z || (d < 0.0 && prev_d > 0.0)) {
                // Prefer the cheap narrow bracket around the grid sample.
                let narrow_lo = max(t - 2.0 * h, t_entry);
                let narrow_hi = min(t + 2.0 * h, t_exit);
                (*counters).y = (*counters).y + 1u;
                var bracket = scan_exact_bracket(ro, rd, narrow_lo, narrow_hi, h * 0.5, slot);
                if (bracket.x < 0.0 && !searched_exact) {
                    searched_exact = true;
                    // Brick AABBs are tight. A surface at a shared face can be
                    // just outside the interval, so search a small safety margin
                    // and use a finer sample step for the fallback scan.
                    let search_lo = max(t_entry - scan * h, 0.0);
                    let search_hi = min(t_exit + scan * h, params.misc.w);
                    (*counters).y = (*counters).y + 1u;
                    bracket = scan_exact_bracket(ro, rd, search_lo, search_hi, h * 0.5, slot);
                    if (bracket.x < 0.0) {
                        (*counters).z = (*counters).z + 1u;
                        let near = scan_near_hit(ro, rd, search_lo, search_hi, h * 0.25, slot);
                        if (near >= 0.0) {
                            return exact_hit(ro, rd, near, *steps, normal_h, slot);
                        }
                    }
                }
                if (bracket.x >= 0.0) {
                    let ht = bisect_hit(ro, rd, bracket.x, bracket.y, slot);
                    return exact_hit(ro, rd, ht, *steps, normal_h, slot);
                }
            }
        } else if (d < params.misc.z) {
            // Video-style lossy hit: the interpolated stored distance is the
            // surface. Place the hit between the previous and current samples,
            // then shade the field gradient. No tape call on this path.
            let ht = field_crossing(prev_t, prev_d, t, d, params.misc.z);
            return lossy_hit(ro, rd, ht, *steps, cell, slot, m);
        }
        if (exact_refine) {
            if (d > 0.0) {
                prev_t = t;
                prev_d = d;
            }
        } else {
            prev_t = t;
            prev_d = d;
        }
        let step = max(abs(d) * params.step_scale.x * 0.9, h * 0.25);
        // Always sample the brick exit; otherwise a surface in the last
        // fraction of the brick can be skipped and show as a one-pixel crack.
        let next_t = min(t + step, t_exit);
        if (next_t <= t) {
            break;
        }
        t = next_t;
    }
    // A surface brick can still have grid samples that are all comfortably
    // positive or negative because the R8/trilinear field under-resolves a
    // grazing intersection. Exact mode scans the tape here; lossy mode scans the
    // same brick interval using only the interpolated field.
    if (!exact_refine) {
        if ((m.flags & 1u) != 0u && min_grid_d < h * 2.0) {
            (*counters).w = (*counters).w + 1u;
            let search_lo = max(t_entry, 0.0);
            let search_hi = min(t_exit, params.misc.w);
            let ht = scan_field_hit(
                ro,
                rd,
                search_lo,
                search_hi,
                h * 0.5,
                cell,
                slot,
                m.scale,
                params.misc.z,
            );
            if (ht >= 0.0) {
                return lossy_hit(ro, rd, ht, *steps, cell, slot, m);
            }
        }
        hit.steps = *steps;
        return hit;
    }
    if ((m.flags & 1u) != 0u && min_grid_d < h * 2.0 && !searched_exact) {
        let search_lo = max(t_entry - scan * h, 0.0);
        let search_hi = min(t_exit + scan * h, params.misc.w);
        (*counters).w = (*counters).w + 1u;
        let bracket = scan_exact_bracket(ro, rd, search_lo, search_hi, h, slot);
        if (bracket.x >= 0.0) {
            let ht = bisect_hit(ro, rd, bracket.x, bracket.y, slot);
            return exact_hit(ro, rd, ht, *steps, normal_h, slot);
        }
        (*counters).z = (*counters).z + 1u;
        let near = scan_near_hit(ro, rd, search_lo, search_hi, h * 0.25, slot);
        if (near >= 0.0) {
            return exact_hit(ro, rd, near, *steps, normal_h, slot);
        }
    }
    hit.steps = *steps;
    return hit;
}

fn trace_scene(ro: vec3<f32>, rd: vec3<f32>, counters: ptr<function, vec4<u32>>) -> Hit {
    var miss = Hit(false, 0.0, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0u, 0.0);
    let grid = params.grid_info.x;
    let bmin = params.grid_min.xyz;
    let cell_size = params.grid_extent.x / f32(grid);
    let bmax = bmin + vec3<f32>(cell_size * f32(grid));
    let ab = intersect_aabb(ro, rd, bmin, bmax);
    let t_enter = max(ab.x, 0.0);
    let t_exit = min(ab.y, params.misc.w);
    if (t_enter > t_exit) {
        return miss;
    }

    var cell = clamp(
        vec3<i32>(floor((ro + rd * t_enter - bmin) / cell_size)),
        vec3<i32>(0),
        vec3<i32>(i32(grid) - 1),
    );
    let step = select(vec3<i32>(1), vec3<i32>(-1), rd < vec3<f32>(0.0));
    let safe = abs(rd) < vec3<f32>(1e-8);
    let next_boundary = bmin + vec3<f32>(cell + max(step, vec3<i32>(0))) * cell_size;
    var tmax = select((next_boundary - ro) / rd, vec3<f32>(1e30), safe);
    let tdelta = select(abs(vec3<f32>(cell_size) / rd), vec3<f32>(1e30), safe);
    var t = t_enter;
    var steps: u32 = 0u;

    for (var i: u32 = 0u; i < 256u; i = i + 1u) {
        if (t > t_exit) {
            break;
        }
        if (cell.x < 0 || cell.y < 0 || cell.z < 0 ||
            cell.x >= i32(grid) || cell.y >= i32(grid) || cell.z >= i32(grid)) {
            break;
        }
        let slot = textureLoad(brick_map, cell, 0).r;
        if (slot != EMPTY) {
            let m = brick_meta[slot];
            let bb = intersect_aabb(ro, rd, m.aabb_min.xyz, m.aabb_max.xyz);
            if (bb.x <= bb.y && bb.y >= 0.0) {
                let bt = max(bb.x, 0.0);
                let be = min(bb.y, t_exit);
                if (bt <= be) {
                    (*counters).x = (*counters).x + 1u;
                    let hit = march_brick(ro, rd, cell_to_linear(cell, grid), slot, m, bt, be, &steps, counters);
                    if (hit.hit) {
                        return hit;
                    }
                }
            }
        }

        if (tmax.x < tmax.y && tmax.x < tmax.z) {
            cell.x = cell.x + step.x;
            t = tmax.x;
            tmax.x = tmax.x + tdelta.x;
        } else if (tmax.y < tmax.z) {
            cell.y = cell.y + step.y;
            t = tmax.y;
            tmax.y = tmax.y + tdelta.y;
        } else {
            cell.z = cell.z + step.z;
            t = tmax.z;
            tmax.z = tmax.z + tdelta.z;
        }
    }
    miss.steps = steps;
    return miss;
}

fn trace(ro: vec3<f32>, rd: vec3<f32>, counters: ptr<function, vec4<u32>>) -> Hit {
    if (params.pipe.center.w == 0.0) { return trace_scene(ro, rd, counters); }
    let exit = pipe_interval(ro, rd).y;
    if (exit <= 0.0) { return trace_scene(ro, rd, counters); }
    if (exit >= params.misc.w) {
        return Hit(false, 0.0, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0u, 0.0);
    }
    let p = ro + rd * exit;
    if (all(p >= params.grid_min.xyz) && all(p <= params.grid_min.xyz + params.grid_extent.xyz)) {
        let d = eval_tape(p, params.grid_info.z);
        if (d <= 0.0) { return Hit(true, exit, p, pipe_normal(p), 1u, 0.0); }
    }
    var hit = trace_scene(p, rd, counters);
    hit.t += exit;
    hit.hit = hit.hit && hit.t <= params.misc.w;
    return hit;
}

fn shade(hit: Hit) -> vec3<f32> {
    let ndl = max(dot(hit.normal, params.light.xyz), 0.0);
    let fill = camera_fill(hit.normal, params.eye.xyz - hit.p, params.light.w);
    return shade_surface(hit.p, hit.normal, ndl, fill);
}

fn background(dir: vec3<f32>) -> vec3<f32> {
    let t = clamp(0.5 * (dir.y + 1.0), 0.0, 1.0);
    return mix(vec3<f32>(0.03, 0.04, 0.07), vec3<f32>(0.30, 0.40, 0.55), t);
}

fn gamma(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = params.resolution.xy;
    if (gid.x >= res.x || gid.y >= res.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(res);
    let tan_half = params.misc.x;
    let aspect = params.misc.y;
    let dir = normalize(
        params.forward.xyz
            + params.right.xyz * ((uv.x * 2.0 - 1.0) * tan_half * aspect)
            + params.up.xyz * ((1.0 - uv.y * 2.0) * tan_half),
    );
    var counters = vec4<u32>(0u, 0u, 0u, 0u);
    let hit = trace(params.eye.xyz, dir, &counters);
    let debug = params.resolution.z;
    var color = background(dir);
    if (hit.hit) {
        if (debug == 0u) {
            color = shade(hit);
        } else if (debug == 1u) {
            let x = clamp(hit.t / params.misc.w, 0.0, 1.0);
            color = vec3<f32>(x, x, x);
        } else if (debug == 2u) {
            color = hit.normal * 0.5 + vec3<f32>(0.5);
        } else if (debug == 3u) {
            let x = f32(hit.steps) / max(f32(params.resolution.w), 1.0);
            color = vec3<f32>(x, 1.0 - x, 0.2);
        } else if (debug == 4u) {
            color = vec3<f32>(1.0);
        } else if (debug == 8u) {
            // Sun shadows are clipmap-only; fall back to the shaded view.
            color = shade(hit);
        } else {
            color = vec3<f32>(abs(hit.d) / max(params.misc.z, 1e-8));
        }
    } else if (debug == 4u) {
        color = vec3<f32>(0.0);
    }
    let hit_flag = select(0.0, 1.0, hit.hit);
    textureStore(depth_hit, vec2<i32>(gid.xy), vec4<f32>(select(-1.0, hit.t, hit.hit), hit_flag, f32(hit.steps), hit.d));
    textureStore(normal_out, vec2<i32>(gid.xy), vec4<f32>(hit.normal * hit_flag, 0.0));
    textureStore(counters_out, vec2<i32>(gid.xy), counters);
    textureStore(output, vec2<i32>(gid.xy), vec4<f32>(gamma(color), 1.0));
}
