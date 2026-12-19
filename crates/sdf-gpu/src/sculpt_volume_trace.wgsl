@group(1) @binding(0) var<uniform> sculpt_params: SculptVolumeParams;
@group(1) @binding(1) var sculpt_source: texture_3d<f32>;
@group(1) @binding(2) var sculpt_sampler: sampler;

fn ordinary_hit_material_enabled() -> bool {
    return sculpt_params.flags.y != 0u;
}

fn sculpt_hit(hit: Hit) -> bool {
    return hit.mat_h < 0.0;
}

fn sculpt_requires_material(hit: Hit) -> bool {
    return sculpt_hit(hit) && sculpt_params.flags.x != 0u;
}

// The analytic compact inverse map must match sdf_core::Warp::map.
fn sculpt_map(p: vec3<f32>) -> vec3<f32> {
    let v = p - sculpt_params.warp.xyz;
    let unit = v / abs(sculpt_params.warp.w);
    let t2 = dot(unit, unit);
    if (t2 >= 1.0) { return p; }
    let w = (1.0 - t2) * (1.0 - t2);
    if (sculpt_params.warp.w > 0.0) {
        return p - sculpt_params.motion.xyz * w;
    }
    let n = sculpt_params.motion.xyz;
    return p + (v - n * dot(v, n)) * (sculpt_params.motion.w * w);
}

fn sculpt_material_point(hit: Hit) -> vec3<f32> {
    if (sculpt_hit(hit)) { return sculpt_map(hit.p) + params.focus.xyz; }
    return hit.p + params.focus.xyz;
}

fn sculpt_distance(p: vec3<f32>) -> f32 {
    let source = sculpt_map(p);
    let uv = (source - sculpt_params.grid.xyz) / (2.0 * sculpt_params.grid.w) + 0.5;
    return textureSampleLevel(sculpt_source, sculpt_sampler, uv, 0.0).r * sculpt_params.scale.x;
}

fn sculpt_interval(ro: vec3<f32>, rd: vec3<f32>, limit: f32) -> vec2<f32> {
    let offset = ro - sculpt_params.warp.xyz;
    let along = -dot(offset, rd);
    let radial = offset + rd * along;
    let radius = abs(sculpt_params.warp.w);
    let disc = radius * radius - dot(radial, radial);
    if (disc <= 0.0) { return vec2<f32>(0.0); }
    let chord = sqrt(disc);
    return vec2<f32>(max(along - chord, 0.0), min(along + chord, limit));
}

fn trace_sculpt_sphere(ro: vec3<f32>, rd: vec3<f32>, lo: f32, hi: f32) -> Hit {
    let h = sculpt_params.scale.x;
    let epsilon = min(params.misc.z, 0.25 * h);
    var t = lo;
    var prev_t = t;
    var prev_d = sculpt_distance(ro + rd * t);
    // A conservative field step handles the warped trilinear interpolant;
    // the voxel-sized floor and bounded scan cover near-grazing crossings.
    for (var i = 0u; i < SCULPT_VOLUME_SIDE * 4u; i++) {
        let d = sculpt_distance(ro + rd * t);
        if (d <= epsilon) {
            let ht = field_crossing(prev_t, prev_d, t, d, epsilon);
            let p = ro + rd * ht;
            let dx = vec3<f32>(h, 0.0, 0.0);
            let dy = vec3<f32>(0.0, h, 0.0);
            let dz = vec3<f32>(0.0, 0.0, h);
            let gradient = vec3<f32>(
                sculpt_distance(p + dx) - sculpt_distance(p - dx),
                sculpt_distance(p + dy) - sculpt_distance(p - dy),
                sculpt_distance(p + dz) - sculpt_distance(p - dz),
            );
            let normal = select(-rd, normalize(gradient), dot(gradient, gradient) > 1e-20);
            // Negative material spacing identifies a volume hit without a brick slot.
            return Hit(true, ht, p, normal, i + 1u, sculpt_distance(p),
                0u, EMPTY, h, 0.0, false, vec3<f32>(0.0), -h);
        }
        prev_t = t;
        prev_d = d;
        let next = min(t + max(d * sculpt_params.scale.y, 0.25 * h), hi);
        if (next <= t) { break; }
        t = next;
    }
    return miss(0u);
}

// The original clipmap owns the ray outside the sphere. The dense captured
// field owns the whole affected interval, even cells that previously were empty.
fn trace_sculpt_preview(ro: vec3<f32>, rd: vec3<f32>, limit: f32, counters: ptr<function, vec4<u32>>) -> Hit {
    var interval = sculpt_interval(ro, rd, limit);
    if (interval.y <= interval.x) { interval = vec2<f32>(limit); }
    let ends = vec4<f32>(0.0, interval.x, interval.y, limit);
    var steps = 0u;
    for (var segment = 0u; segment < 3u; segment++) {
        let lo = ends[segment];
        let hi = ends[segment + 1u];
        if (hi <= lo) { continue; }
        var hit: Hit;
        if (segment == 1u) {
            hit = trace_sculpt_sphere(ro, rd, lo, hi);
        } else {
            hit = trace_scene_range(ro, rd, lo, hi, counters);
        }
        steps += hit.steps;
        if (hit.hit && (segment != 0u || interval.x == limit || hit.t < hi)) {
            hit.steps = steps;
            return hit;
        }
    }
    return miss(steps);
}
