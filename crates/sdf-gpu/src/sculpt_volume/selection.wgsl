// The same atlas contains the part in its own coordinates and a world-space
// patch of the remaining scene. Traverse in units of local samples, keeping
// t in world units so that the closest of the two surfaces wins.
fn selection_distance(base: vec3<f32>, q: vec3<f32>) -> f32 {
    let texel = base + clamp(q, vec3<f32>(0.0), vec3<f32>(7.0)) + 0.5;
    return textureSampleLevel(sculpt_source, sculpt_sampler,
        texel / vec3<f32>(textureDimensions(sculpt_source)), 0.0).r;
}

fn selection_field(field: u32, ro: vec3<f32>, rd: vec3<f32>, lo: f32, hi: f32) -> Hit {
    let grid = sculpt_params.regions[field];
    var origin = ro;
    var direction = rd;
    let rows = mat3x3<f32>(grid.warp.xyz, grid.motion.xyz, grid.scale.xyz);
    if (field == 0u) {
        origin = ro * rows + vec3<f32>(grid.warp.w, grid.motion.w, grid.scale.w);
        direction = rd * rows;
    }
    let h = grid.grid.w;
    let box = intersect_aabb(origin, direction, grid.grid.xyz + h, grid.grid.xyz + grid.disk.xyz - h);
    var t = max(box.x, lo);
    let end = min(box.y, hi);
    if (t >= end) { return miss(0u); }
    let start = (origin - grid.grid.xyz) / h;
    let delta = direction / h;
    let voxel = 1.0 / length(delta);
    let epsilon = min(0.06, params.misc.z / voxel);
    let positive = delta >= vec3<f32>(0.0);
    let inv = 1.0 / select(delta, vec3<f32>(1.0), abs(delta) < vec3<f32>(1e-10));
    var prev_t = t;
    var prev_d = 0.0;
    for (var i = 0u; i < 768u && t < end; i++) {
        let v = start + t * delta;
        let cell = vec3<u32>(floor(v / 7.0));
        let key = cell.x + 64u * (cell.y + 64u * (cell.z + 64u * field));
        let page = textureLoad(sculpt_source, vec3<i32>(selection_page(key)), 0);
        let q = v - 7.0 * vec3<f32>(cell);
        let edge = select(vec3<f32>(0.0), vec3<f32>(7.0), positive);
        let gap = select((edge - q) * inv, vec3<f32>(1e30), abs(delta) < vec3<f32>(1e-10));
        var step = max(0.0, min(gap.x, min(gap.y, gap.z))) + 0.001 * voxel;
        if (page.w != 0.0) {
            let d = selection_distance(page.xyz, q);
            if (d <= epsilon) {
                let ht = field_crossing(prev_t, prev_d, t, d, epsilon);
                let p = clamp(start + ht * delta - 7.0 * vec3<f32>(cell),
                    vec3<f32>(0.0), vec3<f32>(7.0));
                let x = vec3<f32>(0.5, 0.0, 0.0);
                let gradient = vec3<f32>(
                    selection_distance(page.xyz, p+x) - selection_distance(page.xyz, p-x),
                    selection_distance(page.xyz, p+x.yxz) - selection_distance(page.xyz, p-x.yxz),
                    selection_distance(page.xyz, p+x.yzx) - selection_distance(page.xyz, p-x.yzx)
                ) / (min(p + 0.5, vec3<f32>(7.0)) - max(p - 0.5, vec3<f32>(0.0)));
                let normal = select(gradient, rows * gradient, field == 0u);
                return Hit(true, ht, ro + rd * ht,
                    select(-rd, normalize(normal), dot(normal,normal) > 1e-20),
                    i+1u, d*voxel, 0u, EMPTY, voxel, 0.0, false, vec3<f32>(0.0), -voxel);
            }
            prev_t = t;
            prev_d = d;
            step = min(step, max(0.2, d * grid.disk.w) * voxel);
        } else {
            prev_d = 0.0;
            prev_t = t + step;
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
