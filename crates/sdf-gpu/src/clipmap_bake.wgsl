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
    // Normal atlas enabled, normal atlas side, material samples per brick axis, padding.
    normal_info: vec4<u32>,
};

struct BrickMeta {
    aabb_min: vec3<f32>,
    scale: f32,
    aabb_max: vec3<f32>,
    flags: u32,
    // Exact unquantised interior sample extrema, used for bake parity.
    sample_min: f32,
    sample_max: f32,
    // Includes the six normal-stencil faces when atlas normals are enabled.
    normal_min: f32,
    normal_max: f32,
};

@group(0) @binding(0) var<uniform> params: BakeParams;
@group(0) @binding(3) var<storage, read> brick_cells: array<u32>;
@group(0) @binding(4) var<storage, read_write> brick_meta: array<BrickMeta>;
@group(0) @binding(5) var<storage, read_write> atlas: array<u32>;
// Optional per-corner normals, written alongside the R8 field. RGB is the
// normal encoded as `n * 0.5 + 0.5`; A is unused. The trace blends these at
// the hit instead of differencing the R8 field.
@group(0) @binding(13) var normal_out: texture_storage_3d<rgba8unorm, write>;

// Material samples are per brick. `material_a` stores the
// sRGB-encoded, coverage-weighted explicit albedo sum in RGB and coverage in
// A. `material_b` stores the coverage-weighted metalness, roughness, and
// reserved opacity sums. The palette is a uniform because the bake already
// uses the baseline eight storage buffers.
struct MaterialPalette {
    materials: array<GpuMaterial, 256>,
};

@group(0) @binding(17) var material_a: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(18) var material_b: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(19) var<uniform> material_palette: MaterialPalette;

fn material_for(id: u32) -> GpuMaterial {
    return material_palette.materials[id - 1u];
}

fn linear_to_srgb(value: vec3<f32>) -> vec3<f32> {
    return pow(max(value, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

// One brick's active list from the streaming job/ref buffers. References have
// the same two-word `[edit id, op | k_index << 8]` shape as the full build and
// live in the tail of `pruned_instrs`, past the baked edit tapes.
fn eval_job_fold(p: vec3<f32>, first: u32, count: u32, info_base: u32) -> f32 {
    var acc = 1e30;
    var mapped = DeformPoint(0u, p);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let base = (first + i) * 2u;
        let id = pruned_instrs[base];
        let opk = pruned_instrs[base + 1u];
        let op = opk & 0xFFu;
        let k = pruned_consts[opk >> 8u];
        let info = pruned_info[info_base + id];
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
        let d = eval_edit_tape(p, pruned_info[id]);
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

fn fold_material_sample(
    current: MaterialSample,
    p: vec3<f32>,
    info: PrunedTapeInfo,
    opk: u32,
) -> MaterialSample {
    return fold_material_distance(
        current,
        eval_edit_tape(p, info),
        opk & 0xFFu,
        pruned_consts[opk >> 8u],
        info.material,
    );
}

fn eval_job_fold_material(p: vec3<f32>, first: u32, count: u32, info_base: u32) -> MaterialSample {
    var sample = MaterialSample(1e30, empty_material());
    var mapped = DeformPoint(0u, p);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let base = (first + i) * 2u;
        let info = pruned_info[info_base + pruned_instrs[base]];
        mapped = map_deform_point(p, info.registers, mapped);
        sample = fold_material_sample(sample, mapped.point, info, pruned_instrs[base + 1u]);
    }
    return sample;
}

fn eval_job_fold_gpu_material(p: vec3<f32>, first: u32, count: u32) -> MaterialSample {
    var sample = MaterialSample(1e30, empty_material());
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let base = (first + i) * 2u;
        sample = fold_material_sample(sample, p, pruned_info[gpu_refs[base]], gpu_refs[base + 1u]);
    }
    return sample;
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

fn eval_brick_material(p: vec3<f32>, slot: u32, first: u32, count: u32) -> MaterialSample {
    if (params.bake_info.x == 3u) {
        return eval_job_fold_material(p, first, count, params.bake_info.w);
    }
    if (params.bake_info.x == 1u) {
        let range = pruned_info[slot];
        return eval_job_fold_material(p, range.instr_offset, range.instr_count, params.grid_info.y);
    }
    return MaterialSample(eval_brick_tape(p, slot), empty_material());
}

// The 512 distance samples are followed by six 8×8 face halos. A central
// difference needs just one extra sample along its axis, even at an edge or
// corner. The active-list pruning domain already covers this one-voxel halo.
var<workgroup> samples: array<f32, 896>;
var<workgroup> brick_scale: f32;

fn cell_coords(cell: u32, grid: u32) -> vec3<u32> {
    return vec3<u32>(cell % grid, (cell / grid) % grid, cell / (grid * grid));
}

fn sample_coord(lid: vec3<u32>, round: u32) -> vec3<i32> {
    if (round < 4u) {
        return vec3<i32>(vec3<u32>(lid.x * 4u + round, lid.y, lid.z));
    }
    let index = (round - 4u) * 128u + lid.x + 2u * (lid.y + 8u * lid.z);
    let face = index / 64u;
    let u = i32(index % 8u);
    let v = i32((index / 8u) % 8u);
    let edge = select(-1, 8, face % 2u == 1u);
    if (face < 2u) { return vec3<i32>(edge, u, v); }
    if (face < 4u) { return vec3<i32>(u, edge, v); }
    return vec3<i32>(u, v, edge);
}

fn sample_index(p: vec3<i32>) -> u32 {
    if (p.x < 0 || p.x > 7) {
        return 512u + select(0u, 64u, p.x > 7) + u32(p.y + 8 * p.z);
    }
    if (p.y < 0 || p.y > 7) {
        return 640u + select(0u, 64u, p.y > 7) + u32(p.x + 8 * p.z);
    }
    if (p.z < 0 || p.z > 7) {
        return 768u + select(0u, 64u, p.z > 7) + u32(p.x + 8 * p.y);
    }
    return u32(p.x + 8 * (p.y + 8 * p.z));
}

fn brick_normal(a: i32, b: i32, c: i32) -> vec3<f32> {
    let p = vec3<i32>(a, b, c);
    let dx = vec3<i32>(1, 0, 0);
    let dy = vec3<i32>(0, 1, 0);
    let dz = vec3<i32>(0, 0, 1);
    let n = vec3<f32>(
        samples[sample_index(p + dx)] - samples[sample_index(p - dx)],
        samples[sample_index(p + dy)] - samples[sample_index(p - dy)],
        samples[sample_index(p + dz)] - samples[sample_index(p - dz)],
    );
    let len = length(n);
    return select(n / len, vec3<f32>(0.0, 1.0, 0.0), len <= 2e-12);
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
    let material_samples = params.normal_info.z;
    let rounds = select(4u, 7u, params.normal_info.x == 1u);
    for (var j: u32 = 0u; j < rounds; j = j + 1u) {
        let corner = sample_coord(lid, j);
        let point = frame.min + vec3<f32>(corner) * frame.h;
        let index = sample_index(corner);
        if (material_samples == 8u && j < 4u) {
            let sample = eval_brick_material(point, slot, ref_first, ref_count);
            samples[index] = sample.distance;
            write_material_sample(slot, vec3<u32>(corner), sample.material);
        } else if (params.bake_info.x == 3u) {
            samples[index] = eval_job_fold(point, ref_first, ref_count, params.bake_info.w);
        } else {
            samples[index] = eval_brick_tape(point, slot);
        }
    }
    bake_finish(slot, cell, frame, lid);
    if (material_samples == 4u && lid.x == 0u) {
        let corner = reduced_material_corner(lid);
        let point = frame.min + vec3<f32>(corner) * (7.0 / 3.0) * frame.h;
        let sample = eval_brick_material(point, slot, ref_first, ref_count);
        write_material_sample(slot, corner, sample.material);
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
        var normal_min = dmin;
        var normal_max = dmax;
        if (params.normal_info.x == 1u) {
            for (var i: u32 = 512u; i < 896u; i = i + 1u) {
                normal_min = min(normal_min, samples[i]);
                normal_max = max(normal_max, samples[i]);
            }
        }
        let scale = max(2.0 * max(abs(dmin), abs(dmax)), 1e-4);
        let flags = select(2u, 1u, dmin <= 0.0 && dmax >= 0.0);
        let bmin = brick_min;
        let bmax = brick_min + vec3<f32>(cell_size);
        brick_meta[slot] = BrickMeta(
            vec3<f32>(bmin),
            scale,
            vec3<f32>(bmax),
            flags,
            dmin,
            dmax,
            normal_min,
            normal_max,
        );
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

    // All corners, including shared faces, use the same centered stencil
    // over the unquantised field.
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

/// One invocation per corner of the reduced 4³ material grid.
fn reduced_material_corner(lid: vec3<u32>) -> vec3<u32> {
    let index = lid.y + lid.z * 8u;
    return cell_coords(index, 4u);
}

fn write_material_sample(slot: u32, corner: vec3<u32>, state: MaterialState) {
    let atlas_bricks = params.grid_info.w / 8u;
    let atlas_corner = cell_coords(slot, atlas_bricks) * params.normal_info.z + corner;
    textureStore(
        material_a,
        vec3<i32>(atlas_corner),
        vec4<f32>(linear_to_srgb(state.albedo), state.coverage),
    );
    textureStore(
        material_b,
        vec3<i32>(atlas_corner),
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
    let material_samples = params.normal_info.z;
    let rounds = select(4u, 7u, params.normal_info.x == 1u);
    for (var j: u32 = 0u; j < rounds; j = j + 1u) {
        let corner = sample_coord(lid, j);
        let point = frame.min + vec3<f32>(corner) * frame.h;
        let index = sample_index(corner);
        if (material_samples == 8u && j < 4u) {
            let sample = eval_job_fold_gpu_material(point, ref_first, ref_count);
            samples[index] = sample.distance;
            write_material_sample(slot, vec3<u32>(corner), sample.material);
        } else {
            samples[index] = eval_job_fold_gpu(point, ref_first, ref_count);
        }
    }
    bake_finish(slot, cell, frame, lid);
    if (material_samples == 4u && lid.x == 0u) {
        let corner = reduced_material_corner(lid);
        let point = frame.min + vec3<f32>(corner) * (7.0 / 3.0) * frame.h;
        let sample = eval_job_fold_gpu_material(point, ref_first, ref_count);
        write_material_sample(slot, corner, sample.material);
    }
}
