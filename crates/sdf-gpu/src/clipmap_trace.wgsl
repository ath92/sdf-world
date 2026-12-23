// Clipmap traversal: march the stack fine-to-coarse, field-only (lossy) hits.
//
// The offline single-cascade renderer (`brickmap_trace.wgsl`) carries exact
// tape refinement and per-brick pruned tapes. The clipmap path does not: the
// product field-only renderer takes the trilinearly interpolated R8 values as
// the surface (PLAN §5.5), and the bake is active-edit lists rather than
// per-brick tapes. That keeps this shader to sampled textures and storage
// buffers, and keeps a ray's work proportional to the levels it actually
// crosses.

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
    // atlas side in texels, atlas bricks per axis, level count, actor count
    atlas_info: vec4<u32>,
    // 1 / Lipschitz scale factor, atlas normals, skip counter writes, record hit residency
    step_scale: vec4<f32>,
    // xyz = world-space origin, w = first traversed clipmap level.
    focus: vec4<f32>,
    detail: vec4<f32>,
    // Latest brick publication, fade table offset and duration, moving level count.
    debug_info: vec4<u32>,
    // x = shadows enabled, y = max distance, z = bias scale, w = coarse fade voxel.
    shadow: vec4<f32>,
    pipe_grid: vec4<f32>,
    pipe: CutPipeUniform,
    actors: array<vec4<f32>, 16>,
    studio_color: vec4<f32>,
};

struct LevelDesc {
    // origin xyz, extent
    origin_extent: vec4<f32>,
    // cell size, voxel h, brick size, 0
    cell: vec4<f32>,
    // map z offset, level, grid, 0
    info: vec4<u32>,
};

struct BrickMeta {
    aabb_min: vec3<f32>,
    scale: f32,
    aabb_max: vec3<f32>,
    flags: u32,
    // Exact unquantised interior extrema, followed by stencil extrema.
    sample_min: f32,
    sample_max: f32,
    normal_min: f32,
    normal_max: f32,
};

struct Hit {
    hit: bool,
    t: f32,
    p: vec3<f32>,
    normal: vec3<f32>,
    steps: u32,
    d: f32,
    level: u32,
    slot: u32,
    /// Owning level's voxel size (desc.cell.y), for shadow bias and LOD policy.
    voxel: f32,
    actor_weight: f32,
    pinned_detail: bool,
    /// Focus-relative minimum of the brick that produced this hit, and its
    /// field-sample spacing. Used to address the material atlas at the hit.
    /// Zero for analytic surfaces (actors, cut pipe).
    mat_origin: vec3<f32>,
    mat_h: f32,
};

@group(0) @binding(0) var<uniform> params: TraceParams;
@group(0) @binding(1) var<storage, read> levels: array<LevelDesc>;
@group(0) @binding(2) var brick_maps: texture_3d<u32>;
// Shared R8 atlas for ordinary clipmap bricks and pinned detail bricks.
@group(0) @binding(3) var atlas: texture_3d<f32>;
@group(0) @binding(4) var<storage, read> brick_meta: array<BrickMeta>;
@group(0) @binding(5) var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var depth_hit: texture_storage_2d<rgba32float, write>;
@group(0) @binding(7) var normal_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(8) var counters_out: texture_storage_2d<rgba32uint, write>;
// One word per 4³ block of bricks per level; 0 means the block is empty.
@group(0) @binding(9) var occupancy: texture_3d<u32>;

@group(0) @binding(16) var pipe_field: texture_3d<f32>;
// Material samples share the distance atlas's brick slots. A 1³ placeholder
// means the scene has no explicit materials.
@group(0) @binding(17) var material_a: texture_3d<f32>;
@group(0) @binding(18) var material_b: texture_3d<f32>;

struct DetailNode {
    bmin: vec3<f32>, escape: u32,
    bmax: vec3<f32>, map: u32,
    dims: vec4<u32>,
};
@group(0) @binding(10) var<storage, read> detail_tree: array<DetailNode>;
@group(0) @binding(11) var<storage, read> detail_maps: array<u32>;
// Per-corner normals, RGB = n * 0.5 + 0.5. Only sampled when
// params.step_scale.y selects the atlas; the texture is 1^3 otherwise.
@group(0) @binding(12) var normal_atlas: texture_3d<f32>;
@group(0) @binding(13) var<storage, read> brick_updates: array<u32>;
@group(0) @binding(14) var<storage, read_write> page_requests: array<atomic<u32>>;

const EMPTY: u32 = 0xffffffffu;
const UNRESOLVED: u32 = 0xfffffffeu;
override COUNT_TRACE_WORK: bool = false;
override ENABLE_LOD_FADE: bool = false;
override PRESENTATION_ONLY: bool = false;
override ENABLE_SPHERE_ACTORS: bool = false;
const ACTOR_LEVEL_BASE: u32 = 0x80000000u;
override PINNED_MID_START: f32 = 0.0;
override PINNED_FLOOR: bool = false;
override PINNED_BLEND_WIDTH: f32 = 0.0;
override ATLAS_BRICK_SHIFT: u32 = 0u;
override MACRO_OCCUPANCY: bool = false;
// Per-ray counters used only by the diagnostic pipeline.
var<private> trace_work: vec4<u32>;

fn pointer_at(desc: LevelDesc, cell: vec3<i32>) -> u32 {
    return textureLoad(brick_maps, vec3<i32>(cell.xy, i32(desc.info.x) + cell.z), 0).r;
}

fn intersect_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    // A ray parallel to a slab either stays inside it or misses it entirely.
    // In particular, a ray on a brick face must not multiply zero by infinity:
    // an odd trace dimension can put an entire row or column on that face.
    let parallel = rd == vec3<f32>(0.0);
    let inv = vec3<f32>(1.0) / select(rd, vec3<f32>(1.0), parallel);
    let t0 = (bmin - ro) * inv;
    let t1 = (bmax - ro) * inv;
    let inside = (ro >= bmin) & (ro <= bmax);
    let bound = vec3<f32>(1e30);
    let tmin = select(min(t0, t1), select(bound, -bound, inside), parallel);
    let tmax = select(max(t0, t1), select(-bound, bound, inside), parallel);
    return vec2<f32>(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}

// Actor spheres are smooth-unioned into the sampled scene field. The actor
// pipeline fills `ray_actors` once per traced ray (primary or shadow) with
// the spheres whose blend bound the ray crosses, so ordinary `sample_brick`
// calls inside terrain bricks see them. Spheres are in focus-relative space
// and each carries its own blend width, matching the viewer's 80 % of radius
// smooth-union default.
const ACTOR_BLEND: f32 = 0.8;
var<private> ray_actors: array<vec4<f32>, 16>;
var<private> ray_actor_count: u32;

fn actor_smooth_min(a: f32, b: f32, k: f32) -> f32 {
    if (k <= 0.0) { return min(a, b); }
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

fn actor_distance(p: vec3<f32>, actor: vec4<f32>) -> f32 {
    return length(p - actor.xyz) - actor.w;
}

fn blend_actor_distance(p: vec3<f32>, terrain_distance: f32) -> f32 {
    var d = terrain_distance;
    for (var i = 0u; i < ray_actor_count; i = i + 1u) {
        let actor = ray_actors[i];
        d = actor_smooth_min(d, actor_distance(p, actor), ACTOR_BLEND * actor.w);
    }
    return d;
}

fn load_atlas(c: vec3<i32>) -> f32 {
    let limit = i32(params.atlas_info.x) - 1;
    return textureLoad(atlas, clamp(c, vec3<i32>(0), vec3<i32>(limit)), 0).r;
}

fn load_normal_atlas(c: vec3<i32>) -> vec3<f32> {
    let limit = i32(params.atlas_info.x) - 1;
    let e = textureLoad(normal_atlas, clamp(c, vec3<i32>(0), vec3<i32>(limit)), 0).rgb;
    return normalize(e * 2.0 - vec3<f32>(1.0));
}

/// World-space brick minimum for a level-local cell.
fn brick_min(desc: LevelDesc, cell: vec3<u32>) -> vec3<f32> {
    return desc.origin_extent.xyz + vec3<f32>(cell) * desc.cell.x;
}

/// Atlas position of a global slot: slots are level-major and dense.
fn slot_origin(slot: u32) -> vec3<i32> {
    if (ATLAS_BRICK_SHIFT != 0u) {
        let s = ATLAS_BRICK_SHIFT;
        let mask = (1u << s) - 1u;
        let cell = vec3<u32>(slot & mask, (slot >> s) & mask, slot >> (2u * s));
        return vec3<i32>(cell * 8u);
    }
    let per_axis = i32(params.atlas_info.y);
    let s = i32(slot);
    return vec3<i32>(s % per_axis, (s / per_axis) % per_axis, s / (per_axis * per_axis)) * 8;
}

fn sample_brick(p: vec3<f32>, desc: LevelDesc, cell: vec3<u32>, slot: u32, scale: f32) -> f32 {
    let h = desc.cell.y;
    let local = clamp((p - brick_min(desc, cell)) / h, vec3<f32>(0.0), vec3<f32>(7.0));
    let base = clamp(vec3<i32>(floor(local)), vec3<i32>(0), vec3<i32>(7));
    let f = clamp(fract(local), vec3<f32>(0.0), vec3<f32>(1.0));
    let base_atlas = slot_origin(slot);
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
    return blend_actor_distance(p, (q - 0.5) * scale);
}

struct FieldSample {
    d: f32,
    normal: vec3<f32>,
    actor_weight: f32,
};

/// Trilinear value and its analytic gradient from one 2×2×2 corner fetch.
///
/// The hit path used to sample the field and then call a separate normal
/// function, loading the same eight texels twice. This fetches them once and
/// returns both, which is the lossy normal and the signed distance the hit
/// reports.
fn sample_normal_brick(
    p: vec3<f32>,
    desc: LevelDesc,
    cell: vec3<u32>,
    slot: u32,
    scale: f32,
) -> FieldSample {
    let h = desc.cell.y;
    let local = clamp((p - brick_min(desc, cell)) / h, vec3<f32>(0.0), vec3<f32>(7.0));
    // Base 6 with f = 1 is the same sample as base 7 with f = 0, and keeps a
    // full cell for the derivative at the upper brick face.
    let base = clamp(vec3<i32>(floor(local)), vec3<i32>(0), vec3<i32>(6));
    let f = clamp(local - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));
    let base_atlas = slot_origin(slot);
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
    // Shading normal. The default is the analytic gradient of the R8
    // interpolant; the atlas branch blends per-corner normals baked from the
    // *unquantised* field, so it carries neither the forward-difference bias
    // nor the R8 quantisation floor of the gradient path.
    var normal: vec3<f32>;
    if (params.step_scale.y > 0.5) {
        let nb = slot_origin(slot);
        let n000 = load_normal_atlas(nb + vec3<i32>(x0, y0, z0));
        let n100 = load_normal_atlas(nb + vec3<i32>(x0 + 1, y0, z0));
        let n010 = load_normal_atlas(nb + vec3<i32>(x0, y0 + 1, z0));
        let n110 = load_normal_atlas(nb + vec3<i32>(x0 + 1, y0 + 1, z0));
        let n001 = load_normal_atlas(nb + vec3<i32>(x0, y0, z0 + 1));
        let n101 = load_normal_atlas(nb + vec3<i32>(x0 + 1, y0, z0 + 1));
        let n011 = load_normal_atlas(nb + vec3<i32>(x0, y0 + 1, z0 + 1));
        let n111 = load_normal_atlas(nb + vec3<i32>(x0 + 1, y0 + 1, z0 + 1));
        let nx00 = mix(n000, n100, f.x);
        let nx10 = mix(n010, n110, f.x);
        let nx01 = mix(n001, n101, f.x);
        let nx11 = mix(n011, n111, f.x);
        normal = normalize(mix(mix(nx00, nx10, f.y), mix(nx01, nx11, f.y), f.z));
    } else {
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
        normal = select(n / len, vec3<f32>(0.0, 1.0, 0.0), len <= 1e-12);
    }
    // The value uses the same corners; the gradient's base-6 clamp still
    // spans the full cell at the upper face.
    let q = mix(
        mix(mix(c000, c100, f.x), mix(c010, c110, f.x), f.y),
        mix(mix(c001, c101, f.x), mix(c011, c111, f.x), f.y),
        f.z,
    );
    let terrain_d = (q - 0.5) * scale;
    var actor_weight = 0.0;
    if (ray_actor_count > 0u) {
        var nearest = 1e30;
        var nearest_actor = vec4<f32>(0.0);
        for (var i = 0u; i < ray_actor_count; i = i + 1u) {
            let d = actor_distance(p, ray_actors[i]);
            if (d < nearest) {
                nearest = d;
                nearest_actor = ray_actors[i];
            }
        }
        let k = ACTOR_BLEND * nearest_actor.w;
        // The polynomial smooth minimum uses the same contribution for the
        // surface gradient and the material blend.
        actor_weight = clamp(0.5 + 0.5 * (terrain_d - nearest) / k, 0.0, 1.0);
        if (actor_weight > 0.0 && actor_weight < 1.0) {
            let actor_normal = normalize(p - nearest_actor.xyz);
            normal = normalize(mix(normal, actor_normal, actor_weight));
        } else if (actor_weight == 1.0) {
            normal = normalize(p - nearest_actor.xyz);
        }
    }
    return FieldSample(blend_actor_distance(p, terrain_d), normal, actor_weight);
}

struct SurfaceMaterial {
    coverage: f32,
    /// Linear RGB, premultiplied by coverage.
    albedo: vec3<f32>,
    metalness: f32,
    roughness: f32,
    opacity: f32,
};

fn material_enabled() -> bool {
    return textureDimensions(material_a).x > 1u;
}

fn load_material(c: vec3<i32>) -> SurfaceMaterial {
    let limit = vec3<i32>(textureDimensions(material_a)) - vec3<i32>(1);
    let p = clamp(c, vec3<i32>(0), limit);
    let a = textureLoad(material_a, p, 0);
    let b = textureLoad(material_b, p, 0);
    return SurfaceMaterial(
        a.w,
        pow(max(a.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)),
        b.r,
        b.g,
        b.b,
    );
}

fn mix_material(a: SurfaceMaterial, b: SurfaceMaterial, t: vec3<f32>) -> SurfaceMaterial {
    return SurfaceMaterial(
        mix(a.coverage, b.coverage, t.x),
        mix(a.albedo, b.albedo, t.x),
        mix(a.metalness, b.metalness, t.x),
        mix(a.roughness, b.roughness, t.x),
        mix(a.opacity, b.opacity, t.x),
    );
}


fn sample_material(hit: Hit) -> SurfaceMaterial {
    let empty = SurfaceMaterial(0.0, vec3<f32>(0.0), 0.0, 0.0, 0.0);
    if (!material_enabled() || hit.slot == EMPTY || hit.mat_h <= 0.0) {
        return empty;
    }
    let samples_per_axis = i32(textureDimensions(material_a).x / params.atlas_info.y);
    let last = samples_per_axis - 1;
    let local = clamp((hit.p - hit.mat_origin) / hit.mat_h, vec3<f32>(0.0), vec3<f32>(7.0));
    let m = local * (f32(last) / 7.0);
    let base = min(vec3<i32>(floor(m)), vec3<i32>(last - 1));
    let f = clamp(m - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));
    let org = (slot_origin(hit.slot) / 8) * samples_per_axis;
    let x0 = base.x;
    let y0 = base.y;
    let z0 = base.z;
    let c000 = load_material(org + vec3<i32>(x0, y0, z0));
    let c100 = load_material(org + vec3<i32>(x0 + 1, y0, z0));
    let c010 = load_material(org + vec3<i32>(x0, y0 + 1, z0));
    let c110 = load_material(org + vec3<i32>(x0 + 1, y0 + 1, z0));
    let c001 = load_material(org + vec3<i32>(x0, y0, z0 + 1));
    let c101 = load_material(org + vec3<i32>(x0 + 1, y0, z0 + 1));
    let c011 = load_material(org + vec3<i32>(x0, y0 + 1, z0 + 1));
    let c111 = load_material(org + vec3<i32>(x0 + 1, y0 + 1, z0 + 1));
    let x00 = mix_material(c000, c100, vec3<f32>(f.x));
    let x10 = mix_material(c010, c110, vec3<f32>(f.x));
    let x01 = mix_material(c001, c101, vec3<f32>(f.x));
    let x11 = mix_material(c011, c111, vec3<f32>(f.x));
    let y0i = mix_material(x00, x10, vec3<f32>(f.y));
    let y1i = mix_material(x01, x11, vec3<f32>(f.y));
    return mix_material(y0i, y1i, vec3<f32>(f.z));
}

fn field_crossing(prev_t: f32, prev_d: f32, t: f32, d: f32, epsilon: f32) -> f32 {
    if (prev_d > epsilon && d < epsilon && t > prev_t) {
        let span = max(prev_d - d, 1e-12);
        let f = clamp((prev_d - epsilon) / span, 0.0, 1.0);
        return prev_t + (t - prev_t) * f;
    }
    return t;
}

/// Bounded field-only coverage scan for a grazing ray that never sees a sign
/// change. This is the lossy mode's crack safety net (PLAN §5.5).
fn scan_field_hit(
    ro: vec3<f32>,
    rd: vec3<f32>,
    lo: f32,
    hi: f32,
    step: f32,
    desc: LevelDesc,
    cell: vec3<u32>,
    slot: u32,
    scale: f32,
    epsilon: f32,
) -> f32 {
    let span = max(hi - lo, 0.0);
    let count = min(u32(max(ceil(span / max(step, 1e-6)), 1.0)), 64u);
    var prev_t = lo;
    if (COUNT_TRACE_WORK) { trace_work.w++; }
    var prev_d = sample_brick(ro + rd * lo, desc, cell, slot, scale);
    if (prev_d < epsilon) {
        return lo;
    }
    for (var i: u32 = 1u; i <= count; i = i + 1u) {
        let t = lo + span * (f32(i) / f32(count));
        if (COUNT_TRACE_WORK) { trace_work.w++; }
        let d = sample_brick(ro + rd * t, desc, cell, slot, scale);
        if (d < epsilon) {
            return field_crossing(prev_t, prev_d, t, d, epsilon);
        }
        prev_t = t;
        prev_d = d;
    }
    return -1.0;
}

fn lossy_hit(
    ro: vec3<f32>,
    rd: vec3<f32>,
    t: f32,
    steps: u32,
    desc: LevelDesc,
    cell: vec3<u32>,
    slot: u32,
    m: BrickMeta,
) -> Hit {
    let p = ro + rd * t;
    let field = sample_normal_brick(p, desc, cell, slot, m.scale);
    let level = select(desc.info.y, ACTOR_LEVEL_BASE, field.actor_weight == 1.0);
    return Hit(
        true,
        t,
        p,
        field.normal,
        steps,
        field.d,
        level,
        slot,
        desc.cell.y,
        field.actor_weight,
        false,
        brick_min(desc, cell),
        desc.cell.y,
    );
}

fn miss(steps: u32) -> Hit {
    return Hit(
        false,
        0.0,
        vec3<f32>(0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        steps,
        0.0,
        0u,
        EMPTY,
        0.0,
        0.0,
        false,
        vec3<f32>(0.0),
        0.0,
    );
}

fn march_brick(
    ro: vec3<f32>,
    rd: vec3<f32>,
    desc: LevelDesc,
    cell: vec3<u32>,
    slot: u32,
    m: BrickMeta,
    t_entry: f32,
    t_exit: f32,
    steps: ptr<function, u32>,
    counters: ptr<function, vec4<u32>>,
) -> Hit {
    let h = desc.cell.y;
    let epsilon = params.misc.z;
    var t = max(t_entry, 0.0);
    var prev_t = t;
    if (COUNT_TRACE_WORK) { trace_work.z++; }
    var prev_d = sample_brick(ro + rd * t, desc, cell, slot, m.scale);
    var min_grid_d = abs(prev_d);
    for (var i: u32 = 0u; i < params.resolution.w; i = i + 1u) {
        *steps = *steps + 1u;
        if (t > t_exit) {
            break;
        }
        if (COUNT_TRACE_WORK) { trace_work.z++; }
        let d = sample_brick(ro + rd * t, desc, cell, slot, m.scale);
        min_grid_d = min(min_grid_d, abs(d));
        if (d < epsilon) {
            let ht = field_crossing(prev_t, prev_d, t, d, epsilon);
            return lossy_hit(ro, rd, ht, *steps, desc, cell, slot, m);
        }
        prev_t = t;
        prev_d = d;
        let step = max(abs(d) * params.step_scale.x * 0.9, h * 0.25);
        let next_t = min(t + step, t_exit);
        if (next_t <= t) {
            break;
        }
        t = next_t;
    }

    // A surface brick can have all-positive or all-negative grid samples when
    // the R8 field under-resolves a grazing intersection. Scan the field over
    // the same bounded interval before giving up on the brick.
    if ((m.flags & 1u) != 0u && min_grid_d < h * 2.0) {
        (*counters).w = (*counters).w + 1u;
        let ht = scan_field_hit(
            ro,
            rd,
            max(t_entry, 0.0),
            min(t_exit, params.misc.w),
            h * 0.5,
            desc,
            cell,
            slot,
            m.scale,
            epsilon,
        );
        if (ht >= 0.0) {
            return lossy_hit(ro, rd, ht, *steps, desc, cell, slot, m);
        }
    }
    return miss(*steps);
}

/// March one level over the interval `[t_enter, t_exit]` with a DDA over its
/// pointer grid (PLAN §5.6: start with the existing DDA, then measure a tree).
fn trace_level(
    ro: vec3<f32>,
    rd: vec3<f32>,
    level_index: u32,
    t_enter: f32,
    t_exit: f32,
    steps: ptr<function, u32>,
    counters: ptr<function, vec4<u32>>,
) -> Hit {
    let desc = levels[level_index];
    let grid = i32(desc.info.z);
    let cell_size = desc.cell.x;
    let bmin = desc.origin_extent.xyz;
    let start = ro + rd * t_enter;
    var cell = clamp(
        vec3<i32>(floor((start - bmin) / cell_size)),
        vec3<i32>(0),
        vec3<i32>(grid - 1),
    );
    let step = select(vec3<i32>(1), vec3<i32>(-1), rd < vec3<f32>(0.0));
    let safe = abs(rd) < vec3<f32>(1e-8);
    let inv_rd = vec3<f32>(1.0) / select(rd, vec3<f32>(1.0), safe);
    let next_boundary = bmin + vec3<f32>(cell + max(step, vec3<i32>(0))) * cell_size;
    var tmax = select((next_boundary - ro) * inv_rd, vec3<f32>(1e30), safe);
    let tdelta = select(abs(vec3<f32>(cell_size) * inv_rd), vec3<f32>(1e30), safe);
    var t = t_enter;

    for (var i: u32 = 0u; i < 256u; i = i + 1u) {
        if (t > t_exit) {
            break;
        }
        if (cell.x < 0 || cell.y < 0 || cell.z < 0 ||
            cell.x >= grid || cell.y >= grid || cell.z >= grid) {
            break;
        }
        if (COUNT_TRACE_WORK) { trace_work.x++; }

        // Jump only over resolved-empty blocks. Unresolved cells still need
        // ancestor traversal. On levels 0–1 the extra load costs more than
        // the skip saves.
        if (level_index >= 2u) {
            let block = cell / 4;
            let blocks = grid / 4;
            let occ_z = i32(desc.info.y) * blocks + block.z;
            let occupancy_flags = textureLoad(occupancy, vec3<i32>(block.x, block.y, occ_z), 0).r;
            if ((occupancy_flags & 1u) == 0u) {
                let size = select(4, 8, MACRO_OCCUPANCY && (occupancy_flags & 2u) != 0u);
                let block_min = bmin + vec3<f32>(cell / size) * (f32(size) * cell_size);
                let block_max = block_min + vec3<f32>(f32(size) * cell_size);
                let bb = intersect_aabb(ro, rd, block_min, block_max);
                let jump = min(bb.y, t_exit);
                // If the block exit is behind the current parameter (floating
                // point at a boundary), fall through and let the normal DDA take
                // one cell; never break here, or the rest of the ray is lost.
                if (jump > t) {
                    t = min(jump + cell_size * 1e-4, t_exit);
                    if (t >= t_exit) {
                        break;
                    }
                    let start = ro + rd * t;
                    cell = clamp(
                        vec3<i32>(floor((start - bmin) / cell_size)),
                        vec3<i32>(0),
                        vec3<i32>(grid - 1),
                    );
                    let next_boundary = bmin + vec3<f32>(cell + max(step, vec3<i32>(0))) * cell_size;
                    tmax = select((next_boundary - ro) * inv_rd, vec3<f32>(1e30), safe);
                    *steps = *steps + 1u;
                    continue;
                }
            }
        }

        var slot = pointer_at(desc, cell);
        var sample_desc = desc;
        var sample_cell = cell;
        let cell_min = brick_min(desc, vec3<u32>(cell));
        if (slot == UNRESOLVED) {
            // Each finer cell lies inside one brick per ancestor lattice.
            // Keep the original cell's ray interval as the ownership bound.
            let centre = cell_min + vec3<f32>(0.5 * cell_size);
            for (var ancestor = level_index + 1u; ancestor < params.atlas_info.z; ancestor++) {
                sample_desc = levels[ancestor];
                if (PINNED_FLOOR && params.detail.z > 0.0 && sample_desc.cell.y > params.detail.y) {
                    break;
                }
                sample_cell = vec3<i32>(floor(
                    (centre - sample_desc.origin_extent.xyz) / sample_desc.cell.x
                ));
                // The last map can be fixed to the scene instead of following
                // the camera, so it need not contain the moving coarsest cube.
                if (any(sample_cell < vec3<i32>(0)) ||
                    any(sample_cell >= vec3<i32>(i32(sample_desc.info.z)))) {
                    continue;
                }
                slot = pointer_at(sample_desc, sample_cell);
                if (slot != UNRESOLVED) { break; }
            }
        }
        if (PINNED_FLOOR && params.detail.z > 0.0 && slot == UNRESOLVED) {
            let begin = max(t, t_enter);
            let end = min(min(tmax.x, min(tmax.y, tmax.z)), t_exit);
            if (begin < end) {
                var hit = trace_cached_pinned(ro, rd, begin, end, counters);
                *steps += hit.steps;
                if (hit.hit) {
                    hit.steps = *steps;
                    return hit;
                }
            }
        }
        if (slot < UNRESOLVED) {
            let m = brick_meta[slot];
            // The DDA already owns the current cell's ray interval, including
            // rays that run along a shared face. Use that interval directly,
            // as in trace_detail, rather than intersecting the same box again.
            let bt = max(t, t_enter);
            let be = min(min(tmax.x, min(tmax.y, tmax.z)), t_exit);
            if (bt <= be) {
                (*counters).x = (*counters).x + 1u;
                let hit = march_brick(
                    ro,
                    rd,
                    sample_desc,
                    vec3<u32>(sample_cell),
                    slot,
                    m,
                    bt,
                    be,
                    steps,
                    counters,
                );
                if (hit.hit) {
                    return hit;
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
    return miss(*steps);
}
// Fine patches contain the complete CSG result, including known empty cells.
// Never fall back to coarse samples inside their replacement interval.
fn trace_detail(ro: vec3<f32>, rd: vec3<f32>, node: DetailNode, lo: f32, hi: f32, counters: ptr<function, vec4<u32>>) -> Hit {
    let size = params.detail.x;
    let origin = node.bmin - params.focus.xyz;
    let dims = vec3<i32>(node.dims.xyz);
    var desc = LevelDesc(vec4<f32>(origin, 0.0), vec4<f32>(size, params.detail.y, size, 0.0), vec4<u32>(0u));
    var cell = clamp(vec3<i32>(floor((ro + rd * lo - origin) / size)), vec3<i32>(0), dims - vec3<i32>(1));
    let step = select(vec3<i32>(1), vec3<i32>(-1), rd < vec3<f32>(0.0));
    let safe = abs(rd) < vec3<f32>(1e-8);
    let inv_rd = vec3<f32>(1.0) / select(rd, vec3<f32>(1.0), safe);
    var tmax = select((origin + vec3<f32>(cell + max(step, vec3<i32>(0))) * size - ro) * inv_rd, vec3<f32>(1e30), safe);
    let delta = select(abs(vec3<f32>(size) * inv_rd), vec3<f32>(1e30), safe);
    var t = lo;
    var steps = 0u;
    // A patch is at most 64 cells on each axis, hence <= 192 DDA steps.
    for (var i = 0u; i < 196u; i++) {
        if (t >= hi || any(cell < vec3<i32>(0)) || any(cell >= dims)) { break; }
        if (COUNT_TRACE_WORK) { trace_work.y++; }
        if (node.dims.w != 0u) {
            let block = cell / 4;
            let blocks = vec3<u32>((dims + vec3<i32>(3)) / 4);
            let index = u32(block.x) + blocks.x * (u32(block.y) + blocks.y * u32(block.z));
            if (detail_maps[node.dims.w + index] == 0u) {
                let block_min = origin + vec3<f32>(block * 4) * size;
                let block_max = origin + vec3<f32>(min((block + vec3<i32>(1)) * 4, dims)) * size;
                let cross = intersect_aabb(ro, rd, block_min, block_max);
                let jump = min(cross.y, hi);
                if (jump >= hi) { break; }
                if (jump > t) {
                    t = min(jump + size * 1e-4, hi);
                    cell = vec3<i32>(floor((ro + rd * t - origin) / size));
                    let boundary = origin + vec3<f32>(cell + max(step, vec3<i32>(0))) * size;
                    tmax = select((boundary - ro) * inv_rd, vec3<f32>(1e30), safe);
                    steps++;
                    continue;
                }
            }
        }
        let end = min(hi, min(tmax.x, min(tmax.y, tmax.z)));
        let index = u32(cell.x) + node.dims.x * (u32(cell.y) + node.dims.y * u32(cell.z));
        let slot = detail_maps[node.map + index];
        if (slot != EMPTY && end > t) {
            (*counters).x++;
            var hit = march_brick(ro, rd, desc, vec3<u32>(cell), slot, brick_meta[slot], t, end, &steps, counters);
            if (hit.hit) {
                hit.pinned_detail = true;
                if (PINNED_FLOOR || PINNED_MID_START > 0.0) { hit.level = 31u; }
                return hit;
            }
        }
        if (tmax.x < tmax.y && tmax.x < tmax.z) { cell.x += step.x; t = tmax.x; tmax.x += delta.x; }
        else if (tmax.y < tmax.z) { cell.y += step.y; t = tmax.y; tmax.y += delta.y; }
        else { cell.z += step.z; t = tmax.z; tmax.z += delta.z; }
    }
    return miss(steps);
}


fn trace_range_levels(
    ro: vec3<f32>,
    rd: vec3<f32>,
    lo: f32,
    hi: f32,
    level_count: u32,
    counters: ptr<function, vec4<u32>>,
) -> Hit {
    let max_distance = min(params.misc.w, hi);
    var best = miss(0u);
    best.t = max_distance;
    var steps: u32 = 0u;
    let first_level = u32(params.focus.w);
    for (var level = first_level; level < level_count; level = level + 1u) {
        let desc = levels[level];
        let bmin = desc.origin_extent.xyz;
        let bmax = bmin + vec3<f32>(desc.origin_extent.w);
        let ab = intersect_aabb(ro, rd, bmin, bmax);
        let t_enter = max(ab.x, lo);
        let t_exit = min(ab.y, best.t);
        if (t_enter > t_exit) {
            continue;
        }

        // Always clip to the owned shell, even when every level was planned
        // as a full nested grid. A coarse duplicate reached only where the
        // fine level misses is exactly where a coarse false surface shows up
        // (a 64 m brick over a 60 m tower becomes a wall in the sky), so the
        // centre belongs to the fine levels in every mode. Full nested stays a
        // planning/memory experiment, not a different image.
        var inner_enter = t_enter;
        var inner_exit = t_exit;
        var split = false;
        if (level > first_level) {
            let finer = levels[level - 1u];
            let fmin = finer.origin_extent.xyz;
            let fmax = fmin + vec3<f32>(finer.origin_extent.w);
            let ib = intersect_aabb(ro, rd, fmin, fmax);
            if (ib.x <= ib.y && ib.y >= 0.0) {
                inner_enter = max(ib.x, 0.0);
                inner_exit = min(ib.y, max_distance);
                split = inner_exit > t_enter && inner_enter < t_exit;
            }
        }

        (*counters).z = (*counters).z + 1u;
        if (!split) {
            let hit = trace_level(ro, rd, level, t_enter, t_exit, &steps, counters);
            if (hit.hit && hit.t <= best.t) {
                best = hit;
            }
            continue;
        }

        // The ray crosses the fine cube: the shell before it, then the shell
        // after it.
        if (t_enter < inner_enter) {
            let hit = trace_level(ro, rd, level, t_enter, min(inner_enter, t_exit), &steps, counters);
            if (hit.hit && hit.t <= best.t) {
                best = hit;
            }
        }
        if (inner_exit < t_exit) {
            let hit = trace_level(ro, rd, level, max(inner_exit, t_enter), t_exit, &steps, counters);
            if (hit.hit && hit.t <= best.t) {
                best = hit;
            }
        }
    }
    best.steps = steps;
    return best;
}

fn trace_range(ro: vec3<f32>, rd: vec3<f32>, lo: f32, hi: f32, counters: ptr<function, vec4<u32>>) -> Hit {
    return trace_range_levels(ro, rd, lo, hi, params.atlas_info.z, counters);
}

// The pinned map is authoritative within its tiles. This function only
// traverses those tiles, so unresolved moving cells can call it safely.
fn trace_pinned_range(
    ro: vec3<f32>,
    rd: vec3<f32>,
    lo: f32,
    hi: f32,
    counters: ptr<function, vec4<u32>>,
) -> Hit {
    let count = u32(params.detail.z);
    var cursor = lo;
    var steps = 0u;
    for (var segment = 0u; segment < count && cursor < hi; segment++) {
        var nearest = hi;
        var end = cursor;
        var chosen = EMPTY;
        var index = 0u;
        loop {
            if (index >= count) { break; }
            let node = detail_tree[index];
            let ab = intersect_aabb(ro, rd, node.bmin - params.focus.xyz, node.bmax - params.focus.xyz);
            let enter = max(ab.x, cursor);
            let exit = min(ab.y, hi);
            if (exit <= enter || enter > nearest) { index = node.escape; continue; }
            if (node.dims.x == 0u) { index++; continue; }
            if (enter < nearest || (enter == nearest && exit > end)) { nearest = enter; end = exit; chosen = index; }
            index = node.escape;
        }
        if (chosen == EMPTY) { break; }
        var hit = trace_detail(ro, rd, detail_tree[chosen], nearest, end, counters);
        steps += hit.steps;
        if (hit.hit) {
            hit.steps = steps;
            return hit;
        }
        cursor = end;
    }
    return miss(steps);
}

// Cache the next pinned crossing along this ray. A ray typically asks for
// many adjacent unresolved fine cells and only one needs the crossing.
var<private> pinned_scan_start: f32;
var<private> pinned_limit: f32;
var<private> pinned_crossing: Hit;

fn trace_cached_pinned(
    ro: vec3<f32>,
    rd: vec3<f32>,
    lo: f32,
    hi: f32,
    counters: ptr<function, vec4<u32>>,
) -> Hit {
    var work = 0u;
    if (lo < pinned_scan_start || (pinned_crossing.hit && pinned_crossing.t < lo)) {
        pinned_crossing = trace_pinned_range(ro, rd, lo, pinned_limit, counters);
        pinned_scan_start = lo;
        work = pinned_crossing.steps;
    }
    if (pinned_crossing.hit && pinned_crossing.t <= hi) {
        var hit = pinned_crossing;
        hit.steps = work;
        return hit;
    }
    return miss(work);
}

// Query the pinned field outside the finest stack that improves on it.
// Within that stack, finer occupied and empty cells keep ownership.
fn trace_with_floor(
    ro: vec3<f32>,
    rd: vec3<f32>,
    lo: f32,
    limit: f32,
    counters: ptr<function, vec4<u32>>,
) -> Hit {
    pinned_scan_start = limit + 1.0;
    pinned_limit = limit;
    pinned_crossing = miss(0u);
    var fine_count = 0u;
    for (var level = 0u; level < params.atlas_info.z; level++) {
        if (levels[level].cell.y > params.detail.y) { break; }
        fine_count++;
    }
    if (fine_count <= u32(params.focus.w)) {
        return trace_cached_pinned(ro, rd, lo, limit, counters);
    }
    let outer = levels[fine_count - 1u].origin_extent;
    let ab = intersect_aabb(ro, rd, outer.xyz, outer.xyz + vec3<f32>(outer.w));
    let enter = max(ab.x, lo);
    // Limit the fine trace separately from the minimum-detail coverage.
    let fine_limit = select(limit, min(PINNED_MID_START, limit), PINNED_MID_START > 0.0);
    let exit = min(ab.y, fine_limit);
    if (enter >= exit) {
        return trace_cached_pinned(ro, rd, lo, limit, counters);
    }

    var steps = 0u;
    if (enter > lo) {
        let hit = trace_cached_pinned(ro, rd, lo, enter, counters);
        if (hit.hit) { return hit; }
        steps += hit.steps;
    }
    var fine = trace_range_levels(ro, rd, enter, exit, fine_count, counters);
    steps += fine.steps;
    if (fine.hit || exit >= limit) {
        fine.steps = steps;
        if (PINNED_BLEND_WIDTH > 0.0 && fine.hit && fine.level != 31u && all(ro == params.eye.xyz)) {
            let begin_blend = max(enter, exit - PINNED_BLEND_WIDTH);
            if (fine.t > begin_blend && exit > begin_blend) {
                let span = 2.0 * params.detail.y;
                let first = max(lo, fine.t - span);
                let last = min(limit, fine.t + span);
                let parent = trace_pinned_range(ro, rd, first, last, counters);
                // A nearby crossing with a similar normal is the same surface.
                // Reject crossings that merely started inside the parent brick.
                if (parent.hit && parent.t > first + 0.001
                    && dot(parent.normal, fine.normal) > 0.85
                    && abs(dot(fine.normal, rd) * (parent.t - fine.t)) < params.detail.y * 0.5) {
                    let weight = smoothstep(begin_blend, exit, fine.t);
                    fine.t = mix(fine.t, parent.t, weight);
                    fine.p = ro + rd * fine.t;
                    fine.normal = normalize(mix(fine.normal, parent.normal, weight));
                    fine.d = mix(fine.d, parent.d, weight);
                    fine.voxel = mix(fine.voxel, parent.voxel, weight);
                    if ((u32(params.step_scale.w) & 1u) != 0u) { fine.level = 30u; }
                }
            }
        }
        return fine;
    }
    var outer_hit = trace_cached_pinned(ro, rd, exit, limit, counters);
    outer_hit.steps += steps;
    return outer_hit;
}

/// Nearest hit along the ray, capped at `tmax`. Primary rendering passes the
/// camera max distance; secondary shadow/AO rays pass their own cap.
fn trace_scene_range(
    ro: vec3<f32>,
    rd: vec3<f32>,
    lo: f32,
    tmax: f32,
    counters: ptr<function, vec4<u32>>,
) -> Hit {
    let limit = min(params.misc.w, max(tmax, 0.0));
    let count = u32(params.detail.z);
    if (count == 0u) { return trace_range(ro, rd, lo, limit, counters); }
    if (PINNED_FLOOR) { return trace_with_floor(ro, rd, lo, limit, counters); }
    var cursor = lo;
    var steps = 0u;
    // This diagnostic only uses the pinned map for primary camera rays.
    if (PINNED_MID_START > 0.0) {
        if (any(ro != params.eye.xyz)) {
            return trace_range(ro, rd, lo, limit, counters);
        }
        let near_end = min(PINNED_MID_START, limit);
        if (near_end > cursor) {
            let near_hit = trace_range(ro, rd, cursor, near_end, counters);
            if (near_hit.hit || near_end >= limit) { return near_hit; }
            cursor = near_end;
            steps = near_hit.steps;
        }
    }
    // Each iteration consumes a patch exit, even with overlapping patches.
    for (var segment = 0u; segment <= count; segment++) {
        var nearest = limit;
        var end = cursor;
        var chosen = EMPTY;
        var index = 0u;
        loop {
            if (index >= count) { break; }
            let node = detail_tree[index];
            let ab = intersect_aabb(ro, rd, node.bmin - params.focus.xyz, node.bmax - params.focus.xyz);
            let enter = max(ab.x, cursor);
            let exit = min(ab.y, limit);
            if (exit <= enter || enter > nearest) { index = node.escape; continue; }
            if (node.dims.x == 0u) { index++; continue; }
            if (enter < nearest || (enter == nearest && exit > end)) { nearest = enter; end = exit; chosen = index; }
            index = node.escape;
        }
        if (nearest > cursor) {
            let hit = trace_range(ro, rd, cursor, nearest, counters);
            steps += hit.steps;
            if (hit.hit) { return hit; }
        }
        if (chosen == EMPTY) { break; }
        let hit = trace_detail(ro, rd, detail_tree[chosen], nearest, end, counters);
        steps += hit.steps;
        if (hit.hit) { return hit; }
        cursor = end;
        if (cursor >= limit) { break; }
    }
    return miss(steps);
}

// The ordinary atlas omits interior bricks. A small dense sample of the
// underlying scene supplies the sign on the analytic capsule boundary.
fn pipe_scene_distance(p: vec3<f32>) -> f32 {
    let top = vec3<i32>(textureDimensions(pipe_field)) - vec3<i32>(1);
    let g = (p - params.pipe_grid.xyz) / params.pipe_grid.w * vec3<f32>(top);
    let a = clamp(vec3<i32>(floor(g)), vec3<i32>(0), top - vec3<i32>(1));
    let f = clamp(g - vec3<f32>(a), vec3<f32>(0.0), vec3<f32>(1.0));
    let x = vec3<i32>(1, 0, 0);
    let y = vec3<i32>(0, 1, 0);
    let z = vec3<i32>(0, 0, 1);
    let c00 = mix(textureLoad(pipe_field, a, 0).r, textureLoad(pipe_field, a+x, 0).r, f.x);
    let c10 = mix(textureLoad(pipe_field, a+y, 0).r, textureLoad(pipe_field, a+x+y, 0).r, f.x);
    let c01 = mix(textureLoad(pipe_field, a+z, 0).r, textureLoad(pipe_field, a+x+z, 0).r, f.x);
    let c11 = mix(textureLoad(pipe_field, a+y+z, 0).r, textureLoad(pipe_field, a+x+y+z, 0).r, f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

fn trace_terrain_bounded(
    ro: vec3<f32>,
    rd: vec3<f32>,
    limit: f32,
    counters: ptr<function, vec4<u32>>,
) -> Hit {
    var cut = false;
    var exit = 0.0;
    var begin = 0.0;
    var end = limit;
    if (params.pipe.center.w > 0.0) {
        let bounds = pipe_interval(ro, rd);
        cut = bounds.y > max(bounds.x, 0.0) && bounds.x < limit;
        if (cut) {
            exit = bounds.y;
            end = max(bounds.x, 0.0);
        }
    }
    // Secondary rays can start outside the cutter. Check the scene up to
    // their entrance, skip its interior, then continue from the exit.
    for (var segment = 0u; segment < 2u; segment++) {
        if (end > begin) {
            var hit = trace_sculpt_preview(ro + rd * begin, rd, min(end - begin, params.misc.w), counters);
            if (hit.hit) {
                hit.t += begin;
                return hit;
            }
            if (!cut) { return hit; }
        }
        if (!cut || exit >= limit) { return miss(0u); }
        let p = ro + rd * exit;
        if (pipe_scene_distance(p) <= 0.0) {
            return Hit(
                true,
                exit,
                p,
                pipe_normal(p),
                1u,
                0.0,
                0u,
                EMPTY,
                0.0,
                0.0,
                false,
                vec3<f32>(0.0),
                0.0,
            );
        }
        begin = exit;
        end = limit;
        cut = false;
    }
    return miss(0u);
}

fn trace_actors(ro: vec3<f32>, rd: vec3<f32>, limit: f32) -> Hit {
    var nearest = limit;
    var result = miss(0u);
    ray_actor_count = 0u;
    for (var index = 0u; index < params.atlas_info.w; index++) {
        let sphere = params.actors[index];
        // Keep the spheres whose blend bound the ray crosses so terrain
        // brick samples along the same ray include them in the field.
        let reach = sphere.w * (1.0 + ACTOR_BLEND);
        let bounds = intersect_aabb(
            ro,
            rd,
            sphere.xyz - vec3<f32>(reach),
            sphere.xyz + vec3<f32>(reach),
        );
        if (bounds.x <= limit && bounds.y >= max(bounds.x, 0.0)) {
            ray_actors[ray_actor_count] = sphere;
            ray_actor_count = ray_actor_count + 1u;
        }
        let offset = ro - sphere.xyz;
        let along = -dot(offset, rd);
        let radial = offset + along * rd;
        let discriminant = sphere.w * sphere.w - dot(radial, radial);
        if (discriminant < 0.0) { continue; }

        let chord = sqrt(discriminant);
        let enter = along - chord;
        let t = select(along + chord, enter, enter > 1e-4);
        if (t > 1e-4 && t < nearest) {
            nearest = t;
            let p = ro + rd * t;
            result = Hit(true, t, p, normalize(p - sphere.xyz), 1u, 0.0,
                ACTOR_LEVEL_BASE + index, EMPTY, 0.0, 1.0, false,
                vec3<f32>(0.0), 0.0);
        }
    }
    return result;
}

fn trace_bounded(
    ro: vec3<f32>,
    rd: vec3<f32>,
    limit: f32,
    counters: ptr<function, vec4<u32>>,
) -> Hit {
    if (ENABLE_SPHERE_ACTORS) {
        let actor = trace_actors(ro, rd, limit);
        if (actor.hit) {
            // The smooth union surface can sit just behind the analytic sphere
            // where terrain is within the blend width, so give the terrain
            // traversal a little room past the actor hit.
            let terrain = trace_terrain_bounded(ro, rd, min(actor.t + 1.0, limit), counters);
            return select_actor_hit(terrain, actor);
        }
    }
    return trace_terrain_bounded(ro, rd, limit, counters);
}

fn select_actor_hit(terrain: Hit, actor: Hit) -> Hit {
    if (terrain.hit && terrain.t <= actor.t) { return terrain; }
    return actor;
}

fn trace(ro: vec3<f32>, rd: vec3<f32>, counters: ptr<function, vec4<u32>>) -> Hit {
    return trace_bounded(ro, rd, params.misc.w, counters);
}

struct LodHandoff {
    surface: Hit,
    shadow_strength: f32,
};

// Match the ancestor that could have supplied this cell before publication.
// Accept crossings in cells that shared this parent before publication.
// Check normal agreement and separation along the surface normal as well
// as along the ray so shallow views cannot match unrelated surfaces.
fn lod_handoff(ro: vec3<f32>, rd: vec3<f32>, fine: Hit) -> LodHandoff {
    let unchanged = LodHandoff(fine, 1.0);
    let duration = params.debug_info.z;
    if (duration == 0u || fine.level + 1u >= params.atlas_info.z) { return unchanged; }
    let packed = brick_updates[params.debug_info.y + fine.slot / 8u];
    let remaining = (packed >> ((fine.slot % 8u) * 4u)) & 15u;
    let age = 2u * duration - 1u - remaining;
    if (age >= duration - 1u || dot(fine.normal, rd) >= -0.035) { return unchanged; }

    let desc = levels[fine.level];
    let cell = vec3<i32>(floor((fine.p - desc.origin_extent.xyz) / desc.cell.x));
    if (any(cell < vec3<i32>(0)) || any(cell >= vec3<i32>(i32(desc.info.z)))) { return unchanged; }
    // A hit at a shared face may round into the next cell. It must belong
    // to the tagged slot before evaluating the incoming surface's parent.
    if (pointer_at(desc, cell) != fine.slot) { return unchanged; }
    let centre = brick_min(desc, vec3<u32>(cell)) + vec3<f32>(0.5 * desc.cell.x);

    for (var level = fine.level + 1u; level < params.atlas_info.z; level++) {
        let parent = levels[level];
        let parent_cell = vec3<i32>(floor((centre - parent.origin_extent.xyz) / parent.cell.x));
        if (any(parent_cell < vec3<i32>(0)) || any(parent_cell >= vec3<i32>(i32(parent.info.z)))) { continue; }
        let slot = pointer_at(parent, parent_cell);
        if (slot == UNRESOLVED) { continue; }
        if (slot == EMPTY) { return unchanged; }
        // Keep using the ancestor already present when the fine page arrived.
        // Skip a new parent or one that was itself fading at that point.
        let parent_stamp = brick_updates[params.debug_info.y + slot / 8u];
        let parent_remaining = (parent_stamp >> ((slot % 8u) * 4u)) & 15u;
        if (parent_remaining + duration - 1u > remaining) { continue; }

        let parent_min = brick_min(parent, vec3<u32>(parent_cell));
        let cell_ray = intersect_aabb(ro, rd, parent_min, parent_min + vec3<f32>(parent.cell.x));
        let radius = min(2.0 * parent.cell.y, 0.5);
        let lo = max(max(cell_ray.x, fine.t - radius), 0.0);
        let hi = min(min(cell_ray.y, fine.t + radius), params.misc.w);
        if (lo >= hi) { return unchanged; }
        let dims = vec3<u32>(parent_cell);
        let scale = brick_meta[slot].scale;
        let epsilon = params.misc.z;
        var a = lo;
        var b = hi;
        var da = sample_brick(ro + rd * a, parent, dims, slot, scale) - epsilon;
        var db = sample_brick(ro + rd * b, parent, dims, slot, scale) - epsilon;
        if (da <= 0.0 || db > 0.0) { return unchanged; }
        for (var i = 0u; i < 3u; i++) {
            let t = (a + b) * 0.5;
            let d = sample_brick(ro + rd * t, parent, dims, slot, scale) - epsilon;
            if (d > 0.0) {
                a = t;
                da = d;
            } else {
                b = t;
                db = d;
            }
        }
        let parent_t = mix(a, b, da / max(da - db, 1e-12));
        let parent_p = ro + rd * parent_t;
        let owner_cell = vec3<i32>(floor((parent_p - desc.origin_extent.xyz) / desc.cell.x));
        if (any(owner_cell < vec3<i32>(0)) || any(owner_cell >= vec3<i32>(i32(desc.info.z)))) { return unchanged; }
        let owner = pointer_at(desc, owner_cell);
        if (owner == EMPTY) { return unchanged; }
        if (owner < UNRESOLVED && owner != fine.slot) {
            let stamp = brick_updates[params.debug_info.y + owner / 8u];
            if (((stamp >> ((owner % 8u) * 4u)) & 15u) != remaining) { return unchanged; }
        }
        let field = sample_normal_brick(parent_p, parent, dims, slot, scale);
        let normal_separation = abs(dot(field.normal, rd) * (parent_t - fine.t));
        if (abs(field.d - epsilon) > max(epsilon, fine.voxel * 0.25)
            || dot(field.normal, fine.normal) < 0.90
            || normal_separation > min(1.25 * fine.voxel, 0.10)) {
            return unchanged;
        }
        let weight = smoothstep(0.0, f32(duration - 1u), f32(age));
        let parent_unshadowed = parent.cell.y > params.shadow.w;
        var surface = fine;
        surface.t = mix(parent_t, fine.t, weight);
        surface.p = ro + rd * surface.t;
        surface.normal = normalize(mix(field.normal, fine.normal, weight));
        surface.d = mix(field.d, fine.d, weight);
        surface.voxel = select(mix(parent.cell.y, fine.voxel, weight), fine.voxel, parent_unshadowed);
        surface.actor_weight = mix(field.actor_weight, fine.actor_weight, weight);
        return LodHandoff(surface, select(1.0, weight, parent_unshadowed));
    }
    return unchanged;
}


/// Sun visibility for a primary hit: one hard shadow ray.
///
/// The ray starts offset along the normal so the field's own surface cannot
/// occlude it. The offset scales with the hit level's voxel size; a global
/// epsilon is far too small at coarse levels. Coarse hits are treated as lit
/// because their shadow is unreliable and subpixel at distance.
fn sun_visibility(hit: Hit) -> f32 {
    if (params.shadow.x < 0.5) { return 1.0; }
    let n = hit.normal;
    if (dot(n, params.light.xyz) <= 0.0) { return 0.0; }
    if (hit.voxel > params.shadow.w) { return 1.0; }

    let bias = max(
        max(params.shadow.z * hit.voxel, -hit.d + 0.1 * hit.voxel),
        1e-3,
    );
    let origin = hit.p + n * bias;
    var counters = vec4<u32>(0u, 0u, 0u, 0u);
    let blocker = trace_bounded(origin, params.light.xyz, params.shadow.y, &counters);
    return select(1.0, 0.0, blocker.hit && blocker.t < params.shadow.y);
}

fn shade(hit: Hit, shadow_strength: f32) -> vec3<f32> {
    let normal = hit.normal;
    let ndl = max(dot(normal, params.light.xyz), 0.0);
    var visibility = 1.0;
    if (shadow_strength > 0.0) {
        visibility = mix(1.0, sun_visibility(hit), shadow_strength);
    }
    let fill = camera_fill(normal, params.eye.xyz - hit.p, params.light.w);
    let diffuse = ndl * visibility;
    if (ENABLE_SPHERE_ACTORS && hit.actor_weight > 0.0) {
        let actor = vec3<f32>(0.90, 0.35, 0.09) * (0.25 + 0.75 * diffuse + fill);
        if (hit.actor_weight == 1.0) { return actor; }
        let terrain = shade_surface(sculpt_material_point(hit), normal, diffuse, fill);
        return mix(terrain, actor, hit.actor_weight);
    }
    return shade_surface(sculpt_material_point(hit), normal, diffuse, fill);
}

fn daylight_sky(dir: vec3<f32>) -> vec3<f32> {
    let sun = params.light.xyz;
    let elevation = max(dir.y, 0.0);
    let sun_cosine = dot(dir, sun);
    // Broad molecular scattering, with a brighter, less saturated horizon.
    let rayleigh = 0.75 + 0.25 * sun_cosine * sun_cosine;
    let blue = vec3<f32>(0.065, 0.245, 0.565) * rayleigh;
    let haze = exp2(-12.0 * elevation);
    let sky = mix(blue, vec3<f32>(0.82, 0.84, 0.84), haze);

    // Aerosols scatter mostly forward. Use the chord distance to retain
    // precision close to the sun, where the dot product approaches 1.
    let offset = dir - sun;
    let sun_distance_sq = dot(offset, offset);
    let forward_scatter = inverseSqrt(1.0 + 80.0 * sun_distance_sq);
    let halo = 0.17 * forward_scatter * forward_scatter * forward_scatter;
    let glare = 0.34 / (1.0 + 6200.0 * sun_distance_sq);
    let daylight = sky + vec3<f32>(1.0, 0.90, 0.70) * (halo + glare);
    // Let the pale horizon haze warm to golden white below it.
    let below_horizon = vec3<f32>(0.99, 0.91, 0.74);
    let atmosphere = mix(below_horizon, daylight, smoothstep(-0.45, 0.0, dir.y));

    // The solar disc spans about 1.07 degrees. Feather its edge by a pixel
    // at the current trace resolution, including during reduced-scale turns.
    let sun_radius = 0.0093;
    let half_pixel = min(sun_radius, params.misc.x / f32(params.resolution.y));
    let disk = 1.0 - smoothstep(sun_radius - half_pixel, sun_radius + half_pixel, sqrt(sun_distance_sq));
    return mix(atmosphere, vec3<f32>(1.0, 0.985, 0.94), disk);
}

fn debug_background(dir: vec3<f32>) -> vec3<f32> {
    let t = clamp(0.5 * (dir.y + 1.0), 0.0, 1.0);
    return mix(vec3<f32>(0.03, 0.04, 0.07), vec3<f32>(0.30, 0.40, 0.55), t);
}

fn studio_reflection_environment(dir: vec3<f32>) -> vec3<f32> {
    // Neutral studio cove with two broad, soft-edged area lights. Keep enough
    // reflected light in every direction for metals to be readable as we orbit.
    let t = clamp(0.5 * (dir.y + 1.0), 0.0, 1.0);
    let cove = mix(0.20, 0.38, t);
    let key = smoothstep(0.55, 0.92, dot(dir, vec3<f32>(-0.45, 0.55, 0.70)));
    let fill = smoothstep(0.60, 0.90, dot(dir, vec3<f32>(0.78, 0.32, -0.54)));
    return vec3<f32>(cove + 0.90 * key + 0.45 * fill);
}

// Visible studio backdrop. Keep the neutral environment used for
// material reflections so changing the UI doesn't tint authored materials.
fn sculpt_backdrop(dir: vec3<f32>) -> vec3<f32> {
    let t = clamp(0.5 * (dir.y + 1.0), 0.0, 1.0);
    if (params.studio_color.w > 0.5) {
        let rgb = clamp(params.studio_color.rgb + vec3<f32>((t - 0.5) * 0.15), vec3<f32>(0.0), vec3<f32>(1.0));
        return pow(rgb, vec3<f32>(2.2));
    }
    return mix(vec3<f32>(0.35, 0.52, 0.45), vec3<f32>(0.64, 0.77, 0.70), t);
}

const MATERIAL_PI: f32 = 3.14159265;

fn shade_material_surface(
    hit: Hit,
    normal: vec3<f32>,
    visibility: f32,
    ndl: f32,
    fill: f32,
) -> vec3<f32> {
    let p = sculpt_material_point(hit);
    var mat: SurfaceMaterial;
    if (sculpt_requires_material(hit) || (hit.mat_h > 0.0 && ordinary_hit_material_enabled())) {
        mat = evaluate_hit_material(p, abs(hit.mat_h));
    } else {
        mat = sample_material(hit);
    }
    let painted = painted_albedo(p);
    let base = select(vec3<f32>(0.78, 0.73, 0.64), painted.rgb, painted.a > 0.5);
    let albedo = base * (1.0 - mat.coverage) + mat.albedo;
    let metalness = clamp(mat.metalness, 0.0, 1.0);
    let studio = params.detail.w > 0.5;
    let base_roughness = select(1.0, 0.5, studio);
    let roughness = clamp(base_roughness * (1.0 - mat.coverage) + mat.roughness, 0.0, 1.0);
    let diffuse = albedo * (1.0 - metalness) * (0.42 + 0.58 * ndl * visibility + fill);

    let to_eye = normalize(params.eye.xyz - hit.p);
    let ndv = max(dot(normal, to_eye), 1e-4);
    let f0 = mix(vec3<f32>(0.04), albedo, metalness);
    let sun_energy = 0.58 * MATERIAL_PI;

    var direct_specular = vec3<f32>(0.0);
    if (ndl > 0.0) {
        let halfway = normalize(params.light.xyz + to_eye);
        let ndh = max(dot(normal, halfway), 0.0);
        let vdh = max(dot(to_eye, halfway), 0.0);
        let a = max(roughness * roughness, 0.002);
        let a2 = a * a;
        let denom = ndh * ndh * (a2 - 1.0) + 1.0;
        let distribution = a2 / (MATERIAL_PI * denom * denom);
        let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
        let geometry = (ndv / (ndv * (1.0 - k) + k))
            * (ndl / (ndl * (1.0 - k) + k));
        let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdh, 5.0);
        direct_specular = fresnel * distribution * geometry
            / (4.0 * ndv * ndl) * ndl * visibility * sun_energy;
    }

    // Environment specular: blend the directional reflection toward an
    // average radiance as roughness grows. No reflected scene geometry yet.
    let reflected = reflect(-to_eye, normal);
    var env_blurred: vec3<f32>;
    if (studio) {
        // Approximate spherical mean of the cove and both area lights.
        env_blurred = mix(studio_reflection_environment(reflected), vec3<f32>(0.46), roughness);
    } else {
        let upper = vec3<f32>(0.0, 1.0, 0.0);
        env_blurred = mix(daylight_sky(reflected), daylight_sky(upper), roughness);
    }
    let env_fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - ndv, 5.0) * (1.0 - roughness);
    let env_specular = env_blurred * env_fresnel * (1.0 - 0.6 * roughness);

    return diffuse + direct_specular + env_specular;
}

fn shade_material(hit: Hit, shadow_strength: f32) -> vec3<f32> {
    let normal = hit.normal;
    let ndl = max(dot(normal, params.light.xyz), 0.0);
    var visibility = 1.0;
    if (shadow_strength > 0.0) {
        visibility = mix(1.0, sun_visibility(hit), shadow_strength);
    }
    let fill = camera_fill(normal, params.eye.xyz - hit.p, params.light.w);
    if (ENABLE_SPHERE_ACTORS && hit.actor_weight > 0.0) {
        let diffuse = ndl * visibility;
        let actor = vec3<f32>(0.90, 0.35, 0.09) * (0.25 + 0.75 * diffuse + fill);
        if (hit.actor_weight == 1.0) { return actor; }
        let terrain = shade_material_surface(hit, normal, visibility, ndl, fill);
        return mix(terrain, actor, hit.actor_weight);
    }
    return shade_material_surface(hit, normal, visibility, ndl, fill);
}

fn shade_lit(hit: Hit, shadow_strength: f32) -> vec3<f32> {
    // Sculpt's base clay has a slightly smooth finish even without explicit materials.
    if (params.detail.w > 0.5 || material_enabled() || ordinary_hit_material_enabled() || sculpt_requires_material(hit)) {
        return shade_material(hit, shadow_strength);
    }
    return shade(hit, shadow_strength);
}

fn gamma(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

/// Debug colour by level: bit-pattern primaries so neighbouring levels are
/// unmistakable rather than a subtle gradient.
fn level_color(level: u32) -> vec3<f32> {
    if (ENABLE_SPHERE_ACTORS && level >= ACTOR_LEVEL_BASE) {
        return vec3<f32>(1.0, 0.45, 0.15);
    }
    // Eight levels fit the RGB bit pattern; the ninth (4096 m) gets orange so
    // it cannot alias level 0's dark grey.
    if (level == 8u) {
        return vec3<f32>(1.0, 0.5, 0.0);
    }
    let bits = vec3<f32>(
        f32(level & 1u),
        f32((level >> 1u) & 1u),
        f32((level >> 2u) & 1u),
    );
    return 0.15 + 0.85 * bits;
}

fn brick_update_color(hit: Hit) -> vec3<f32> {
    let publication = brick_updates[hit.slot];
    let age = params.debug_info.x - publication;
    let gray = vec3<f32>(0.13);
    var color = gray;
    if (publication != 0u && age < 4u) {
        // Spread successive publication hues around the color wheel.
        let hue = fract(f32(publication % 16u) * 0.618034);
        let rgb = clamp(abs(fract(hue + vec3<f32>(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0,
            vec3<f32>(0.0), vec3<f32>(1.0));
        let tint = mix(vec3<f32>(0.045), vec3<f32>(0.95), rgb);
        color = mix(gray, tint, 1.0 - f32(age) * 0.22);
    }
    return color * (0.55 + 0.45 * max(dot(hit.normal, params.light.xyz), 0.0));
}

fn brick_residency_color(hit: Hit) -> vec3<f32> {
    let fixed_color = vec3<f32>(0.18, 0.26, 0.34);
    let light = 0.72 + 0.28 * max(dot(hit.normal, params.light.xyz), 0.0);
    if (hit.slot == EMPTY) {
        return fixed_color * light;
    }
    var color = fixed_color;
    var origin = -params.focus.xyz;
    var size = params.detail.x;
    if (hit.pinned_detail) {
        color = vec3<f32>(0.04, 0.74, 0.60);
    } else if (hit.level < params.atlas_info.z) {
        origin = levels[hit.level].origin_extent.xyz;
        size = levels[hit.level].cell.x;
        if (hit.level < params.debug_info.w) {
            color = vec3<f32>(1.0, 0.45, 0.065);
        }
    } else {
        return fixed_color * light;
    }

    // Draw the owning lattice at the hit. Ignore the grid plane parallel to
    // a flat surface and fade the pattern before bricks become subpixel.
    let g = (hit.p - origin) / size;
    let f = fract(g);
    let edge = select(vec3<f32>(1.0), min(f, 1.0 - f), abs(hit.normal) < vec3<f32>(0.95));
    let pixel = 2.0 * hit.t * params.misc.x / (f32(params.resolution.y) * size);
    let width = clamp(pixel, 0.008, 0.15);
    let grid = 1.0 - smoothstep(0.35 * width, 1.25 * width, min(edge.x, min(edge.y, edge.z)));
    let checker = fract(dot(floor(g), vec3<f32>(0.5))) * 2.0;
    let pattern = (0.32 * grid + 0.14 * checker) * (1.0 - smoothstep(0.12, 0.5, pixel));
    return color * light * (1.0 - pattern);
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
    var displayed = hit;
    var color: vec3<f32>;
    if (hit.hit) {
        if (debug == 0u) {
            if (ENABLE_LOD_FADE && hit.slot != EMPTY) {
                let handoff = lod_handoff(params.eye.xyz, dir, hit);
                displayed = handoff.surface;
                color = shade_lit(displayed, handoff.shadow_strength);
            } else {
                color = shade_lit(hit, 1.0);
            }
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
        } else if (debug == 5u) {
            color = vec3<f32>(abs(hit.d) / max(params.misc.z, 1e-8));
        } else if (debug == 7u) {
            if (hit.slot != EMPTY) {
                color = brick_update_color(hit);
            } else {
                color = debug_background(dir);
            }
        } else if (debug == 8u) {
            color = vec3<f32>(sun_visibility(hit));
        } else if (debug == 9u) {
            color = brick_residency_color(hit);
        } else {
            color = level_color(hit.level) * (0.35 + 0.65 * max(hit.normal.y, 0.0));
        }
    } else if (debug == 0u) {
        // detail.w selects the modeling studio sweep over the daylight sky.
        color = select(daylight_sky(dir), sculpt_backdrop(dir), params.detail.w > 0.5);
    } else if (debug == 4u || debug == 6u || debug == 7u || debug == 8u || debug == 9u) {
        color = vec3<f32>(0.0);
    } else {
        color = debug_background(dir);
    }
    let hit_flag = select(0.0, 1.0, hit.hit);
    textureStore(
        depth_hit,
        vec2<i32>(gid.xy),
        vec4<f32>(select(-1.0, displayed.t, hit.hit), hit_flag, f32(hit.steps), displayed.d),
    );
    // The normal texture's spare channel records primary-ray residency.
    // Bias the packed bits into the finite normal range of rgba32float.
    var residency = 0.0;
    let diagnostic_flags = u32(params.step_scale.w);
    if ((diagnostic_flags & 1u) != 0u && hit.hit && hit.slot != EMPTY) {
        residency = bitcast<f32>(0x00800000u + (hit.slot << 5u) + hit.level);
    }
    // Sample primary hits only. An empty fine cell is authoritative and
    // therefore never generates a request.
    if ((diagnostic_flags & 2u) != 0u && hit.hit
        && (!ENABLE_SPHERE_ACTORS || hit.level < ACTOR_LEVEL_BASE)
        && gid.x % 8u == 4u && gid.y % 8u == 4u) {
        for (var level = u32(params.focus.w); level < min(2u, hit.level); level++) {
            let desc = levels[level];
            let cell = vec3<i32>(floor((hit.p - desc.origin_extent.xyz) / desc.cell.x));
            if (any(cell < vec3<i32>(0)) || any(cell >= vec3<i32>(64))) { continue; }
            if (pointer_at(desc, cell) == UNRESOLVED) {
                let id = level * 262144u + u32(cell.x + 64 * (cell.y + 64 * cell.z));
                atomicOr(&page_requests[id / 32u], 1u << (id % 32u));
            }
        }
    }
    if (!PRESENTATION_ONLY) {
        textureStore(normal_out, vec2<i32>(gid.xy), vec4<f32>(displayed.normal * hit_flag, residency));
    }
    if (COUNT_TRACE_WORK) {
        textureStore(counters_out, vec2<i32>(gid.xy), trace_work);
    } else if (!PRESENTATION_ONLY && params.step_scale.z == 0.0) {
        textureStore(counters_out, vec2<i32>(gid.xy), counters);
    }
    textureStore(output, vec2<i32>(gid.xy), vec4<f32>(gamma(color), 1.0));
}
