// Field 0 is the moving solid. Field 1 restores the stationary remainder.
// Optional field 2 constrains the moving term or supplies the target of a cut.
// The page carries the slot origin in xyz and a one-based channel in w.
fn selection_distance(base: vec4<f32>, q: vec3<f32>) -> f32 {
    let texel = base.xyz + clamp(q, vec3<f32>(0.0), vec3<f32>(7.0)) + 0.5;
    return textureSampleLevel(sculpt_source, sculpt_sampler,
        texel / vec3<f32>(textureDimensions(sculpt_source)), 0.0)[u32(base.w)-1u];
}

// Distances and ray parameters are in world units, including for a scaled
// selection. A uniform page carries a sign, never a usable step length.
struct OperandRay {
    start: vec3<f32>,
    delta: vec3<f32>,
    inv: vec3<f32>,
    edge: vec3<f32>,
    span: vec2<f32>,
    voxel: f32,
    field: u32,
}

fn operand_ray(field: u32, origin: vec3<f32>, direction: vec3<f32>) -> OperandRay {
    let grid = sculpt_params.regions[field];
    let h = grid.grid.w;
    let delta = direction / h;
    let span = intersect_aabb(origin, direction, grid.grid.xyz+h, grid.grid.xyz+grid.disk.xyz-h);
    let inv = 1.0 / select(delta, vec3<f32>(1.0), abs(delta) < vec3<f32>(1e-10));
    let edge = select(vec3<f32>(0.0), vec3<f32>(7.0), delta >= vec3<f32>(0.0));
    return OperandRay((origin-grid.grid.xyz)/h, delta, inv, edge, span, 1.0/length(delta), field);
}

struct OperandSample {
    base: vec4<f32>,
    q: vec3<f32>,
    d: f32,
    advance: f32,
}

const UNIFORM_DISTANCE: f32 = 1e15;

fn operand_sample(ray: OperandRay, t: f32, bias: f32) -> OperandSample {
    if (t < ray.span.x || t >= ray.span.y) {
        let travel = select(1e30, ray.span.x-t+bias, t < ray.span.x && ray.span.y > ray.span.x);
        return OperandSample(vec4<f32>(0.0), vec3<f32>(0.0), UNIFORM_DISTANCE, travel);
    }
    let v = ray.start + t * ray.delta;
    let cell = vec3<u32>(floor(v / 7.0));
    let key = cell.x + 64u * (cell.y + 64u * (cell.z + 64u * ray.field));
    let page = textureLoad(sculpt_source, vec3<i32>(selection_page(key)), 0);
    let q = v - 7.0 * vec3<f32>(cell);
    let gap = select((ray.edge-q)*ray.inv, vec3<f32>(1e30), abs(ray.delta)<vec3<f32>(1e-10));
    let exit = max(0.0, min(gap.x, min(gap.y, gap.z))) + bias;
    var d = select(UNIFORM_DISTANCE, -UNIFORM_DISTANCE, page.w < 0.0);
    if (page.w > 0.0) { d = selection_distance(page, q) * ray.voxel; }
    return OperandSample(page, q, d, exit);
}

fn operand_gradient(s: OperandSample, p0: vec3<f32>) -> vec3<f32> {
    let p = clamp(p0, vec3<f32>(0.0), vec3<f32>(7.0));
    let x = vec3<f32>(0.5, 0.0, 0.0);
    return vec3<f32>(
        selection_distance(s.base, p+x) - selection_distance(s.base, p-x),
        selection_distance(s.base, p+x.yxz) - selection_distance(s.base, p-x.yxz),
        selection_distance(s.base, p+x.yzx) - selection_distance(s.base, p-x.yzx)
    ) / (min(p + 0.5, vec3<f32>(7.0)) - max(p - 0.5, vec3<f32>(0.0)));
}

fn selection_field(field: u32, ro: vec3<f32>, rd: vec3<f32>, lo: f32, hi: f32) -> Hit {
    let grid = sculpt_params.regions[field];
    let rows = mat3x3<f32>(grid.warp.xyz, grid.motion.xyz, grid.scale.xyz);
    var origin = ro;
    var direction = rd;
    if (field == 0u) {
        origin = ro * rows + vec3<f32>(grid.warp.w, grid.motion.w, grid.scale.w);
        direction = rd * rows;
    }
    let moving = operand_ray(field, origin, direction);
    // 0 = ordinary, 1 = M intersect B, 2 = M minus B, 3 = B minus M.
    let op = select(0u, sculpt_params.flags.z, field == 0u);
    var mask: OperandRay;
    var span = moving.span;
    var voxel = moving.voxel;
    var safety = grid.disk.w;
    if (op != 0u) {
        mask = operand_ray(2u, ro, rd);
        voxel = min(voxel, mask.voxel);
        safety = min(safety, sculpt_params.regions[2].disk.w);
        if (op == 3u) { span = mask.span; }
        if (op == 1u) { span = vec2<f32>(max(span.x,mask.span.x), min(span.y,mask.span.y)); }
    }
    var t = max(span.x, lo);
    let end = min(span.y, hi);
    let epsilon = min(0.06 * voxel, params.misc.z);
    let bias = max(0.001 * voxel, 1e-6);
    var prev_t = t;
    var prev_d = 0.0;
    for (var i = 0u; i < 1024u && t < end; i++) {
        let m = operand_sample(moving, t, bias);
        var sign = select(1.0, -1.0, op == 3u);
        var d = sign * m.d;
        var step = m.advance;
        var b: OperandSample;
        var use_mask = false;
        if (op != 0u) {
            b = operand_sample(mask, t, bias);
            // Never march past a page boundary in either coordinate system.
            step = min(step, b.advance);
            let mask_sign = select(1.0, -1.0, op == 2u);
            if (mask_sign*b.d > d) {
                d = mask_sign*b.d;
                sign = mask_sign;
                use_mask = true;
            }
        }
        if (abs(d) < UNIFORM_DISTANCE) {
            if (d <= epsilon) {
                let ht = field_crossing(prev_t, prev_d, t, d, epsilon);
                var normal: vec3<f32>;
                if (use_mask) {
                    normal = operand_gradient(b, b.q + (ht-t)*mask.delta);
                } else {
                    normal = operand_gradient(m, m.q + (ht-t)*moving.delta);
                    if (field == 0u) { normal = rows * normal; }
                }
                return Hit(true, ht, ro + rd * ht,
                    select(-rd, sign*normalize(normal), dot(normal,normal) > 1e-20),
                    i+1u, d, 0u, EMPTY, voxel, 0.0, false, vec3<f32>(0.0), -voxel);
            }
            prev_t = t;
            prev_d = d;
            step = min(step, max(0.2 * voxel, d * safety));
        } else {
            prev_d = 0.0;
        }
        t += step;
    }
    return miss(0u);
}

fn original_interval(ro: vec3<f32>, rd: vec3<f32>, limit: f32) -> vec2<f32> {
    let original = sculpt_params.regions[1];
    let h = original.grid.w;
    let box = intersect_aabb(ro, rd, original.grid.xyz + h, original.grid.xyz + original.disk.xyz - h);
    let lo = max(box.x, 0.0);
    let hi = min(box.y, limit);
    return select(vec2<f32>(limit), vec2<f32>(lo, hi), hi > lo);
}
