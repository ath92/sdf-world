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
    // Normal atlas enabled, normal atlas side, material samples per brick axis,
    // maximum sampled deformation spacing (f32 bits).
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
    // Includes the complete normal-stencil halo when atlas normals are enabled.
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

// Keep the full stencil inside the value-exact pruning domain, including
// the one-voxel floating-point slack. Match NORMAL_STENCIL_MAX_H in Rust.
const NORMAL_STENCIL_MAX_H: u32 = 4u;
// The two central-difference taps span approximately one displacement cell.
const NORMAL_STENCIL_SPACING_FRACTION: f32 = 0.5;
var<private> stencil_radius: f32;

fn deformation_stencil(p: vec3<f32>, mapped: DeformPoint) -> f32 {
    if (mapped.field == 0u) { return 1.0; }
    let address = mapped.field * 4u;
    // An analytic preview without sampled displacements needs no filtering.
    if (range_constant(address + 1u) == 0.0) { return 1.0; }
    let spacing = range_constant(address + 8u);
    let radius = clamp(NORMAL_STENCIL_SPACING_FRACTION * spacing / asset_sample_spacing,
        1.0, f32(NORMAL_STENCIL_MAX_H));
    if (radius <= 1.0) { return 1.0; }
    // Fade back to the narrow stencil as a local deformation goes to zero.
    // The map is continuous, including across sparse displacement bricks.
    let weight = smoothstep(0.0, 0.25 * spacing, length(mapped.point - p));
    return mix(1.0, radius, weight);
}

// Follow the same winning operand and smooth-CSG weights as the distance.
// This keeps newly added, undeformed clay at the narrow stencil even when
// the underlying sculpt has accumulated a deformation field.
fn fold_stencil(current: f32, incoming: f32, acc: f32, d: f32, op: u32, k: f32) -> f32 {
    let operand = select(d, -d, op == 1u || op == 4u);
    let advantage = select(operand - acc, acc - operand, op == 0u || op == 3u);
    var weight = select(0.0, 1.0, advantage > 0.0);
    if (op >= 3u && k > 0.0) {
        weight = clamp(0.5 + 0.5 * advantage / k, 0.0, 1.0);
    }
    return mix(current, incoming, weight);
}

// One brick's active list from the streaming job/ref buffers. References have
// the same two-word `[edit id, op | k_index << 8]` shape as the full build and
// live in the tail of `pruned_instrs`, past the baked edit tapes.
fn eval_job_fold(p: vec3<f32>, first: u32, count: u32, info_base: u32, track_stencil: bool) -> f32 {
    var acc = 1e30;
    var mapped = DeformPoint(0u, p);
    var mapped_stencil = 1.0;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let base = (first + i) * 2u;
        let id = pruned_instrs[base];
        let opk = pruned_instrs[base + 1u];
        let op = opk & 0xFFu;
        let k = pruned_consts[opk >> 8u];
        let info = pruned_info[info_base + id];
        let field_changed = (info.registers >> 8u) != mapped.field;
        mapped = map_deform_point(p, info.registers, mapped);
        let d = eval_edit_tape(mapped.point, info);
        if (track_stencil) {
            if (field_changed) {
                mapped_stencil = deformation_stencil(p, mapped);
            }
            stencil_radius = fold_stencil(stencil_radius, mapped_stencil, acc, d, op, k);
        }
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

fn eval_job_fold_material(p: vec3<f32>, first: u32, count: u32, info_base: u32, track_stencil: bool) -> MaterialSample {
    var sample = MaterialSample(1e30, empty_material());
    var mapped = DeformPoint(0u, p);
    var mapped_stencil = 1.0;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let base = (first + i) * 2u;
        let info = pruned_info[info_base + pruned_instrs[base]];
        let field_changed = (info.registers >> 8u) != mapped.field;
        mapped = map_deform_point(p, info.registers, mapped);
        let opk = pruned_instrs[base + 1u];
        let op = opk & 255u;
        let k = pruned_consts[opk >> 8u];
        let d = eval_edit_tape(mapped.point, info);
        if (track_stencil) {
            if (field_changed) {
                mapped_stencil = deformation_stencil(p, mapped);
            }
            stencil_radius = fold_stencil(stencil_radius, mapped_stencil, sample.distance, d, op, k);
        }
        sample = fold_material_distance(sample, d, op, k, info.material);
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

fn eval_brick_tape(p: vec3<f32>, slot: u32, track_stencil: bool) -> f32 {
    if (params.bake_info.x == 2u) {
        return eval_tape(p, params.grid_info.z);
    }
    if (params.bake_info.x == 1u) {
        let range = pruned_info[slot];
        return eval_job_fold(p, range.instr_offset, range.instr_count, params.grid_info.y, track_stencil);
    }
    return eval_pruned_tape(p, slot);
}

fn eval_brick_material(p: vec3<f32>, slot: u32, first: u32, count: u32, track_stencil: bool) -> MaterialSample {
    if (params.bake_info.x == 3u) {
        return eval_job_fold_material(p, first, count, params.bake_info.w, track_stencil);
    }
    if (params.bake_info.x == 1u) {
        let range = pruned_info[slot];
        return eval_job_fold_material(p, range.instr_offset, range.instr_count, params.grid_info.y, track_stencil);
    }
    return MaterialSample(eval_brick_tape(p, slot, track_stencil), empty_material());
}

// Interior distances plus six face halos, up to four layers deep. Halo
// samples are evaluated only for the largest stencil used by this brick.
var<workgroup> samples: array<f32, 2048>;
var<workgroup> stencils: array<f32, 512>;
var<workgroup> shared_halo: u32;
var<workgroup> brick_scale: f32;

fn cell_coords(cell: u32, grid: u32) -> vec3<u32> {
    return vec3<u32>(cell % grid, (cell / grid) % grid, cell / (grid * grid));
}

fn sample_coord(lid: vec3<u32>, round: u32, halo: u32) -> vec3<i32> {
    if (round < 4u) {
        return vec3<i32>(vec3<u32>(lid.x * 4u + round, lid.y, lid.z));
    }
    let index = (round - 4u) * 128u + lid.x + 2u * (lid.y + 8u * lid.z);
    let face = index / (64u * halo);
    let layer = i32((index / 64u) % halo);
    let u = i32(index % 8u);
    let v = i32((index / 8u) % 8u);
    let edge = select(-1 - layer, 8 + layer, face % 2u == 1u);
    if (face < 2u) { return vec3<i32>(edge, u, v); }
    if (face < 4u) { return vec3<i32>(u, edge, v); }
    return vec3<i32>(u, v, edge);
}

fn sample_index(p: vec3<i32>, halo: u32) -> u32 {
    let face_size = 64u * halo;
    if (p.x < 0 || p.x > 7) {
        let layer = select(-p.x - 1, p.x - 8, p.x > 7);
        return 512u + select(0u, face_size, p.x > 7) + u32(layer) * 64u + u32(p.y + 8 * p.z);
    }
    if (p.y < 0 || p.y > 7) {
        let layer = select(-p.y - 1, p.y - 8, p.y > 7);
        return 512u + 2u * face_size + select(0u, face_size, p.y > 7) + u32(layer) * 64u + u32(p.x + 8 * p.z);
    }
    if (p.z < 0 || p.z > 7) {
        let layer = select(-p.z - 1, p.z - 8, p.z > 7);
        return 512u + 4u * face_size + select(0u, face_size, p.z > 7) + u32(layer) * 64u + u32(p.x + 8 * p.y);
    }
    return u32(p.x + 8 * (p.y + 8 * p.z));
}

fn stencil_gradient(p: vec3<i32>, radius: i32, halo: u32) -> vec3<f32> {
    let dx = vec3<i32>(radius, 0, 0);
    let dy = vec3<i32>(0, radius, 0);
    let dz = vec3<i32>(0, 0, radius);
    // Divide by radius so gradients of different widths can be blended.
    return vec3<f32>(
        samples[sample_index(p + dx, halo)] - samples[sample_index(p - dx, halo)],
        samples[sample_index(p + dy, halo)] - samples[sample_index(p - dy, halo)],
        samples[sample_index(p + dz, halo)] - samples[sample_index(p - dz, halo)],
    ) / f32(radius);
}

fn brick_normal(p: vec3<i32>, halo: u32, adaptive: bool) -> vec3<f32> {
    var n: vec3<f32>;
    if (adaptive) {
        let radius = stencils[sample_index(p, halo)];
        let low = i32(floor(radius));
        let high = i32(ceil(radius));
        n = stencil_gradient(p, low, halo);
        if (high > low) {
            n = mix(n, stencil_gradient(p, high, halo), fract(radius));
        }
    } else {
        n = stencil_gradient(p, 1, halo);
    }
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
    let adaptive = params.normal_info.x == 1u &&
        NORMAL_STENCIL_SPACING_FRACTION * bitcast<f32>(params.normal_info.w) > frame.h;
    var halo = select(0u, 1u, params.normal_info.x == 1u);
    var rounds = 4u + 3u * halo;
    var max_radius = 1.0;
    for (var j: u32 = 0u; j < rounds; j = j + 1u) {
        let corner = sample_coord(lid, j, halo);
        let point = frame.min + vec3<f32>(corner) * frame.h;
        let index = sample_index(corner, halo);
        let track_stencil = adaptive && j < 4u;
        stencil_radius = 1.0;
        if (material_samples == 8u && j < 4u) {
            let sample = eval_brick_material(point, slot, ref_first, ref_count, track_stencil);
            samples[index] = sample.distance;
            write_material_sample(slot, vec3<u32>(corner), sample.material);
        } else if (params.bake_info.x == 3u) {
            samples[index] = eval_job_fold(point, ref_first, ref_count, params.bake_info.w, track_stencil);
        } else {
            samples[index] = eval_brick_tape(point, slot, track_stencil);
        }
        if (track_stencil) {
            let radius = clamp(stencil_radius, 1.0, f32(NORMAL_STENCIL_MAX_H));
            stencils[index] = radius;
            max_radius = max(max_radius, radius);
        }
        if (adaptive && j == 3u) {
            // Reduce the 128 per-thread maxima in the not-yet-used face
            // halo. The actual halo samples overwrite this scratch storage.
            let lane = lid.x + 2u * (lid.y + 8u * lid.z);
            samples[512u + lane] = max_radius;
            workgroupBarrier();
            if (all(lid == vec3<u32>(0u))) {
                var radius = 1.0;
                for (var i = 512u; i < 640u; i++) {
                    radius = max(radius, samples[i]);
                }
                shared_halo = u32(ceil(radius));
            }
            halo = workgroupUniformLoad(&shared_halo);
            rounds = 4u + 3u * halo;
        }
    }
    bake_finish(slot, cell, frame, lid, halo, adaptive);
    if (material_samples == 4u && lid.x == 0u) {
        let corner = reduced_material_corner(lid);
        let point = frame.min + vec3<f32>(corner) * (7.0 / 3.0) * frame.h;
        let sample = eval_brick_material(point, slot, ref_first, ref_count, false);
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
fn bake_finish(slot: u32, cell: u32, frame: BrickFrame, lid: vec3<u32>, halo: u32, adaptive: bool) {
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
            let sample_count = 512u + 6u * 64u * halo;
            for (var i: u32 = 512u; i < sample_count; i = i + 1u) {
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

    // A stencil is chosen per corner, so shared faces agree even if the
    // two bricks need different amounts of halo sampling.
    if (params.normal_info.x == 1u) {
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let lx = i32(x0 + j);
            let n = brick_normal(vec3<i32>(lx, i32(ty), i32(tz)), halo, adaptive);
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
    let halo = select(0u, 1u, params.normal_info.x == 1u);
    let rounds = 4u + 3u * halo;
    for (var j: u32 = 0u; j < rounds; j = j + 1u) {
        let corner = sample_coord(lid, j, halo);
        let point = frame.min + vec3<f32>(corner) * frame.h;
        let index = sample_index(corner, halo);
        if (material_samples == 8u && j < 4u) {
            let sample = eval_job_fold_gpu_material(point, ref_first, ref_count);
            samples[index] = sample.distance;
            write_material_sample(slot, vec3<u32>(corner), sample.material);
        } else {
            samples[index] = eval_job_fold_gpu(point, ref_first, ref_count);
        }
    }
    bake_finish(slot, cell, frame, lid, halo, false);
    if (material_samples == 4u && lid.x == 0u) {
        let corner = reduced_material_corner(lid);
        let point = frame.min + vec3<f32>(corner) * (7.0 / 3.0) * frame.h;
        let sample = eval_job_fold_gpu_material(point, ref_first, ref_count);
        write_material_sample(slot, corner, sample.material);
    }
}
