// Sparse brickmap bake: one workgroup per allocated brick.
// The shared tape interpreter and bindings 1/2 are prepended by the host.

struct BakeParams {
    grid_min: vec4<f32>,
    grid_extent: vec4<f32>,
    // grid, slot count, output register, atlas width
    grid_info: vec4<u32>,
    // bake source: 0 = pruned tapes, 1 = active edit lists, 2 = global tape;
    // then [first slot, end slot) for the dispatch. The end is separate from
    // grid_info.y because a clipmap bakes one level at a time while the active
    // edit ranges stay global.
    bake_info: vec4<u32>,
    // Per-corner normal atlas: enabled, atlas side, material enabled, material side.
    normal_info: vec4<u32>,
};

struct BrickMeta {
    aabb_min: vec3<f32>,
    scale: f32,
    aabb_max: vec3<f32>,
    flags: u32,
};

@group(0) @binding(0) var<uniform> params: BakeParams;
@group(0) @binding(3) var<storage, read> brick_cells: array<u32>;
@group(0) @binding(4) var<storage, read_write> brick_meta: array<BrickMeta>;
@group(0) @binding(5) var<storage, read_write> atlas: array<u32>;
// Optional per-corner normals, written alongside the R8 field. RGB is the
// normal encoded as `n * 0.5 + 0.5`; A is unused. The trace blends these at
// the hit instead of differencing the R8 field.
@group(0) @binding(13) var normal_out: texture_storage_3d<rgba8unorm, write>;

// Material samples are per brick at 4³ corners. `material_a` stores the
// sRGB-encoded, coverage-weighted explicit albedo sum in RGB and coverage in
// A. `material_b` stores the coverage-weighted metalness, roughness, and
// reserved opacity sums. The palette is a uniform because the bake already
// uses the baseline eight storage buffers.
struct GpuMaterial {
    albedo: vec4<f32>,
    surface: vec4<f32>,
};

struct MaterialPalette {
    materials: array<GpuMaterial, 256>,
};

@group(0) @binding(17) var material_a: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(18) var material_b: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(19) var<uniform> material_palette: MaterialPalette;

struct MaterialState {
    coverage: f32,
    albedo: vec3<f32>,
    metalness: f32,
    roughness: f32,
    opacity: f32,
};

fn empty_material() -> MaterialState {
    return MaterialState(0.0, vec3<f32>(0.0), 0.0, 0.0, 0.0);
}

fn edit_material_id(edit: u32, info_base: u32) -> u32 {
    return pruned_info[info_base + edit].material;
}

fn material_for(id: u32) -> GpuMaterial {
    return material_palette.materials[id - 1u];
}

fn replace_material(state: MaterialState, material: GpuMaterial) -> MaterialState {
    return MaterialState(
        1.0,
        material.albedo.rgb,
        material.surface.x,
        material.surface.y,
        material.albedo.a,
    );
}

fn smooth_union_material(
    state: MaterialState,
    material: GpuMaterial,
    acc: f32,
    d: f32,
    k: f32,
) -> MaterialState {
    var w: f32;
    if (k <= 0.0) {
        w = select(0.0, 1.0, d < acc);
    } else {
        w = clamp(0.5 + 0.5 * (acc - d) / k, 0.0, 1.0);
    }
    return MaterialState(
        state.coverage + w * (1.0 - state.coverage),
        mix(state.albedo, material.albedo.rgb, w),
        mix(state.metalness, material.surface.x, w),
        mix(state.roughness, material.surface.y, w),
        mix(state.opacity, material.albedo.a, w),
    );
}

fn linear_to_srgb(value: vec3<f32>) -> vec3<f32> {
    return pow(max(value, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

// One brick's active list from the streaming job/ref buffers. References have
// the same two-word `[edit id, op | k_index << 8]` shape as the full build and
// live in the tail of `pruned_instrs`, past the baked edit tapes.
fn eval_job_fold(p: vec3<f32>, first: u32, count: u32, info_base: u32) -> f32 {
    var acc = 1e30;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let base = (first + i) * 2u;
        let id = pruned_instrs[base];
        let opk = pruned_instrs[base + 1u];
        let op = opk & 0xFFu;
        let k = pruned_consts[opk >> 8u];
        let d = eval_edit_tape(p, id, info_base);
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

// Classifier-written active list (mode 4). The GPU classifier owns its own
// reference arena and a compact job table, so no per-brick list is uploaded.
@group(0) @binding(14) var<storage, read> gpu_refs: array<u32>;
@group(0) @binding(15) var<storage, read> gpu_jobs: array<u32>;

// First word of the job region inside `gpu_jobs`; the level headers occupy the
// words before it.
const GPU_JOB_BASE: u32 = 32u;

fn eval_job_fold_gpu(p: vec3<f32>, first: u32, count: u32) -> f32 {
    var acc = 1e30;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let base = (first + i) * 2u;
        let id = gpu_refs[base];
        let opk = gpu_refs[base + 1u];
        let op = opk & 0xFFu;
        let k = pruned_consts[opk >> 8u];
        let d = eval_edit_tape(p, id, 0u);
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

// Material folds mirror the distance folds. Only union/smooth-union edits with
// a material change the material state; subtract/intersect leave it unchanged.
fn eval_active_fold_material(p: vec3<f32>, slot: u32, slot_count: u32) -> MaterialState {
    var acc = 1e30;
    var state = empty_material();
    let range = pruned_info[slot];
    for (var i: u32 = 0u; i < range.instr_count; i = i + 1u) {
        let base = (range.instr_offset + i) * 2u;
        let id = pruned_instrs[base];
        let opk = pruned_instrs[base + 1u];
        let op = opk & 0xFFu;
        let k = pruned_consts[opk >> 8u];
        let d = eval_edit_tape(p, id, slot_count);
        let mat_id = edit_material_id(id, slot_count);
        if (op == 0u) {
            if (mat_id != 0u && d < acc) {
                state = replace_material(state, material_for(mat_id));
            }
            acc = min(acc, d);
        } else if (op == 1u) {
            acc = max(acc, -d);
        } else if (op == 2u) {
            acc = max(acc, d);
        } else if (op == 3u) {
            if (mat_id != 0u) {
                state = smooth_union_material(state, material_for(mat_id), acc, d, k);
            }
            acc = smooth_min(acc, d, k);
        } else if (op == 4u) {
            acc = smooth_max(acc, -d, k);
        } else {
            acc = smooth_max(acc, d, k);
        }
    }
    return state;
}

fn eval_job_fold_material(p: vec3<f32>, first: u32, count: u32, info_base: u32) -> MaterialState {
    var acc = 1e30;
    var state = empty_material();
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let base = (first + i) * 2u;
        let id = pruned_instrs[base];
        let opk = pruned_instrs[base + 1u];
        let op = opk & 0xFFu;
        let k = pruned_consts[opk >> 8u];
        let d = eval_edit_tape(p, id, info_base);
        let mat_id = edit_material_id(id, info_base);
        if (op == 0u) {
            if (mat_id != 0u && d < acc) {
                state = replace_material(state, material_for(mat_id));
            }
            acc = min(acc, d);
        } else if (op == 1u) {
            acc = max(acc, -d);
        } else if (op == 2u) {
            acc = max(acc, d);
        } else if (op == 3u) {
            if (mat_id != 0u) {
                state = smooth_union_material(state, material_for(mat_id), acc, d, k);
            }
            acc = smooth_min(acc, d, k);
        } else if (op == 4u) {
            acc = smooth_max(acc, -d, k);
        } else {
            acc = smooth_max(acc, d, k);
        }
    }
    return state;
}

fn eval_job_fold_gpu_material(p: vec3<f32>, first: u32, count: u32) -> MaterialState {
    var acc = 1e30;
    var state = empty_material();
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let base = (first + i) * 2u;
        let id = gpu_refs[base];
        let opk = gpu_refs[base + 1u];
        let op = opk & 0xFFu;
        let k = pruned_consts[opk >> 8u];
        let d = eval_edit_tape(p, id, 0u);
        let mat_id = edit_material_id(id, 0u);
        if (op == 0u) {
            if (mat_id != 0u && d < acc) {
                state = replace_material(state, material_for(mat_id));
            }
            acc = min(acc, d);
        } else if (op == 1u) {
            acc = max(acc, -d);
        } else if (op == 2u) {
            acc = max(acc, d);
        } else if (op == 3u) {
            if (mat_id != 0u) {
                state = smooth_union_material(state, material_for(mat_id), acc, d, k);
            }
            acc = smooth_min(acc, d, k);
        } else if (op == 4u) {
            acc = smooth_max(acc, -d, k);
        } else {
            acc = smooth_max(acc, d, k);
        }
    }
    return state;
}

fn eval_brick_tape(p: vec3<f32>, slot: u32) -> f32 {
    if (params.bake_info.x == 2u) {
        return eval_tape(p, params.grid_info.z);
    }
    if (params.bake_info.x == 1u) {
        return eval_active_fold(p, slot, params.grid_info.y);
    }
    return eval_pruned_tape(p, slot);
}

var<workgroup> samples: array<f32, 512>;
var<workgroup> brick_scale: f32;

fn cell_coords(cell: u32, grid: u32) -> vec3<u32> {
    return vec3<u32>(cell % grid, (cell / grid) % grid, cell / (grid * grid));
}

fn lattice(a: i32, b: i32, c: i32) -> f32 {
    let x = u32(clamp(a, 0, 7));
    let y = u32(clamp(b, 0, 7));
    let z = u32(clamp(c, 0, 7));
    return samples[x + 8u * (y + 8u * z)];
}

/// One axis of the field gradient at a lattice point, in units of 1/h.
///
/// Central differences wherever the brick holds both neighbours; a
/// second-order one-sided difference on the six brick faces, which is the only
/// place a neighbour lives in another brick. Using only this brick's 512
/// samples keeps the bake at one field evaluation per sample — the whole point
/// of a corner normal instead of a wider hit-time stencil.
fn axis_gradient(a: i32, b: i32, c: i32, axis: u32) -> f32 {
    if (axis == 0u) {
        if (a > 0 && a < 7) {
            return (lattice(a + 1, b, c) - lattice(a - 1, b, c)) * 0.5;
        }
        if (a == 0) {
            return (-3.0 * lattice(0, b, c) + 4.0 * lattice(1, b, c) - lattice(2, b, c)) * 0.5;
        }
        return (3.0 * lattice(7, b, c) - 4.0 * lattice(6, b, c) + lattice(5, b, c)) * 0.5;
    }
    if (axis == 1u) {
        if (b > 0 && b < 7) {
            return (lattice(a, b + 1, c) - lattice(a, b - 1, c)) * 0.5;
        }
        if (b == 0) {
            return (-3.0 * lattice(a, 0, c) + 4.0 * lattice(a, 1, c) - lattice(a, 2, c)) * 0.5;
        }
        return (3.0 * lattice(a, 7, c) - 4.0 * lattice(a, 6, c) + lattice(a, 5, c)) * 0.5;
    }
    if (c > 0 && c < 7) {
        return (lattice(a, b, c + 1) - lattice(a, b, c - 1)) * 0.5;
    }
    if (c == 0) {
        return (-3.0 * lattice(a, b, 0) + 4.0 * lattice(a, b, 1) - lattice(a, b, 2)) * 0.5;
    }
    return (3.0 * lattice(a, b, 7) - 4.0 * lattice(a, b, 6) + lattice(a, b, 5)) * 0.5;
}

fn brick_normal(a: i32, b: i32, c: i32) -> vec3<f32> {
    let n = vec3<f32>(
        axis_gradient(a, b, c, 0u),
        axis_gradient(a, b, c, 1u),
        axis_gradient(a, b, c, 2u),
    );
    let len = length(n);
    return select(n / len, vec3<f32>(0.0, 1.0, 0.0), len <= 1e-12);
}

@compute @workgroup_size(2, 8, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job_index = wid.x + wid.y * 65535u;
    var slot: u32 = 0u;
    var cell: u32 = 0u;
    var ref_first: u32 = 0u;
    var ref_count: u32 = 0u;
    if (params.bake_info.x == 3u) {
        // Streaming: one workgroup per dirty brick, with its slot, window cell,
        // and private active-list range.
        if (job_index >= params.bake_info.z) {
            return;
        }
        // Four words per job in the level's `brick_cells` buffer.
        let job_base = job_index * 4u;
        slot = brick_cells[job_base];
        cell = brick_cells[job_base + 1u];
        ref_first = brick_cells[job_base + 2u];
        ref_count = brick_cells[job_base + 3u];
    } else {
        slot = params.bake_info.y + job_index;
        if (slot >= params.bake_info.z) {
            return;
        }
        // A clipmap binds only this level's cells and bakes a global slot
        // range, so the local cell index is relative to the dispatch's first
        // slot.
        cell = brick_cells[slot - params.bake_info.y];
    }

    let frame = brick_frame(cell);
    asset_sample_spacing = frame.h;
    let tx = lid.x;
    let ty = lid.y;
    let tz = lid.z;
    let x0 = tx * 4u;
    for (var j: u32 = 0u; j < 4u; j = j + 1u) {
        let lx = x0 + j;
        let p = frame.min + vec3<f32>(f32(lx), f32(ty), f32(tz)) * frame.h;
        if (params.bake_info.x == 3u) {
            samples[lx + 8u * (ty + 8u * tz)] =
                eval_job_fold(p, ref_first, ref_count, params.bake_info.w);
        } else {
            samples[lx + 8u * (ty + 8u * tz)] = eval_brick_tape(p, slot);
        }
    }
    bake_finish(slot, cell, frame, lid);
    if (params.normal_info.z == 1u && lid.x == 0u) {
        var state = empty_material();
        if (params.bake_info.x == 3u) {
            state = eval_job_fold_material(
                material_sample_position(frame, lid),
                ref_first,
                ref_count,
                params.bake_info.w,
            );
        } else if (params.bake_info.x == 1u) {
            state = eval_active_fold_material(
                material_sample_position(frame, lid),
                slot,
                params.grid_info.y,
            );
        }
        write_material_sample(slot, lid, state);
    }
}

/// Cell frame shared by both entry points.
struct BrickFrame {
    min: vec3<f32>,
    h: f32,
    grid: u32,
    cell_size: f32,
}

fn brick_frame(cell: u32) -> BrickFrame {
    let grid = params.grid_info.x;
    let cell_size = params.grid_extent.x / f32(grid);
    let cc = cell_coords(cell, grid);
    return BrickFrame(
        params.grid_min.xyz + vec3<f32>(cc) * cell_size,
        cell_size / 7.0,
        grid,
        cell_size,
    );
}

/// Quantise the workgroup's samples and write the atlas word, metadata, and
/// optional per-corner normals. Shared by the pruned-tape and classifier bakes.
fn bake_finish(slot: u32, cell: u32, frame: BrickFrame, lid: vec3<u32>) {
    let tx = lid.x;
    let ty = lid.y;
    let tz = lid.z;
    let x0 = tx * 4u;
    let atlas_width = params.grid_info.w;
    let atlas_bricks = atlas_width / 8u;
    let brick_min = frame.min;
    let cell_size = frame.cell_size;
    workgroupBarrier();

    if (all(lid == vec3<u32>(0u))) {
        var dmin = 1e30;
        var dmax = -1e30;
        for (var i: u32 = 0u; i < 512u; i = i + 1u) {
            dmin = min(dmin, samples[i]);
            dmax = max(dmax, samples[i]);
        }
        let scale = max(2.0 * max(abs(dmin), abs(dmax)), 1e-4);
        let flags = select(2u, 1u, dmin <= 0.0 && dmax >= 0.0);
        let bmin = brick_min;
        let bmax = brick_min + vec3<f32>(cell_size);
        brick_meta[slot] = BrickMeta(vec3<f32>(bmin), scale, vec3<f32>(bmax), flags);
        brick_scale = scale;
    }
    workgroupBarrier();

    var packed: u32 = 0u;
    for (var j: u32 = 0u; j < 4u; j = j + 1u) {
        let lx = x0 + j;
        let d = samples[lx + 8u * (ty + 8u * tz)];
        let q = clamp(d / brick_scale + 0.5, 0.0, 1.0);
        let b = u32(round(q * 255.0));
        packed = packed | (b << (j * 8u));
    }

    let slice_x = slot % atlas_bricks;
    let slice_y = (slot / atlas_bricks) % atlas_bricks;
    let slice_z = slot / (atlas_bricks * atlas_bricks);
    let atlas_x = slice_x * 8u + x0;
    let atlas_y = slice_y * 8u + ty;
    let atlas_z = slice_z * 8u + tz;
    // WebGPU buffer-to-texture copies require a 256-byte row pitch.
    let words_per_row = ((atlas_width + 255u) / 256u) * 64u;
    let word = (atlas_x / 4u) + words_per_row * (atlas_y + atlas_width * atlas_z);
    atlas[word] = packed;

    // Per-corner normals come from the unquantised samples this workgroup
    // already holds, so enabling them costs no extra field evaluation.
    if (params.normal_info.x == 1u) {
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let lx = i32(x0 + j);
            let n = brick_normal(lx, i32(ty), i32(tz));
            textureStore(
                normal_out,
                vec3<i32>(i32(atlas_x + j), i32(atlas_y), i32(atlas_z)),
                vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0),
            );
        }
    }


}

/// World position of the 4³ material sample assigned to this invocation.
fn material_sample_position(frame: BrickFrame, lid: vec3<u32>) -> vec3<f32> {
    let index = lid.y + lid.z * 8u;
    let mx = index % 4u;
    let my = (index / 4u) % 4u;
    let mz = index / 16u;
    return frame.min
        + vec3<f32>(f32(mx), f32(my), f32(mz)) * (7.0 / 3.0) * frame.h;
}

fn write_material_sample(slot: u32, lid: vec3<u32>, state: MaterialState) {
    let index = lid.y + lid.z * 8u;
    let mx = index % 4u;
    let my = (index / 4u) % 4u;
    let mz = index / 16u;
    let atlas_bricks = params.grid_info.w / 8u;
    let slice_x = slot % atlas_bricks;
    let slice_y = (slot / atlas_bricks) % atlas_bricks;
    let slice_z = slot / (atlas_bricks * atlas_bricks);
    let mat_x = slice_x * 4u + mx;
    let mat_y = slice_y * 4u + my;
    let mat_z = slice_z * 4u + mz;
    textureStore(
        material_a,
        vec3<i32>(i32(mat_x), i32(mat_y), i32(mat_z)),
        vec4<f32>(linear_to_srgb(state.albedo), state.coverage),
    );
    textureStore(
        material_b,
        vec3<i32>(i32(mat_x), i32(mat_y), i32(mat_z)),
        vec4<f32>(state.metalness, state.roughness, state.opacity, 0.0),
    );
}

@compute @workgroup_size(2, 8, 8)
fn gpu_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // One workgroup per classifier job on this level. The upper-bound dispatch
    // is the level's candidate count; jobs beyond `job_count` exit immediately.
    let level = params.bake_info.w;
    let job_index = wid.x + wid.y * 65535u;
    if (job_index >= gpu_jobs[level * 2u + 1u]) {
        return;
    }
    let base = GPU_JOB_BASE + (gpu_jobs[level * 2u] + job_index) * 4u;
    let slot = gpu_jobs[base];
    let cell = gpu_jobs[base + 1u];
    let ref_first = gpu_jobs[base + 2u];
    let ref_count = gpu_jobs[base + 3u];
    let frame = brick_frame(cell);
    asset_sample_spacing = frame.h;
    let tx = lid.x;
    let ty = lid.y;
    let tz = lid.z;
    let x0 = tx * 4u;
    for (var j: u32 = 0u; j < 4u; j = j + 1u) {
        let lx = x0 + j;
        let p = frame.min + vec3<f32>(f32(lx), f32(ty), f32(tz)) * frame.h;
        samples[lx + 8u * (ty + 8u * tz)] = eval_job_fold_gpu(p, ref_first, ref_count);
    }
    bake_finish(slot, cell, frame, lid);
    if (params.normal_info.z == 1u && lid.x == 0u) {
        let state = eval_job_fold_gpu_material(
            material_sample_position(frame, lid),
            ref_first,
            ref_count,
        );
        write_material_sample(slot, lid, state);
    }
}
