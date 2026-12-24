@group(1) @binding(0) var<uniform> sculpt_params: SculptVolumeParams;
@group(1) @binding(1) var sculpt_source: texture_3d<f32>;
@group(1) @binding(2) var sculpt_sampler: sampler;
@group(1) @binding(3) var part_displacement: texture_3d<f32>;

fn ordinary_hit_material_enabled() -> bool {
    return sculpt_params.flags.y != 0u;
}

fn sculpt_hit(hit: Hit) -> bool {
    return hit.mat_h < 0.0;
}

fn sculpt_requires_material(hit: Hit) -> bool {
    return sculpt_hit(hit) && sculpt_params.flags.x != 0u;
}

// Sum displacements from the same input point, matching sdf_core::Warp.
fn sculpt_map(p: vec3<f32>) -> vec3<f32> {
    if (sculpt_params.flags.w != 0u) { return p; }
    var displacement = vec3<f32>(0.0);
    for (var i = 0u; i < sculpt_params.flags.z; i++) {
        let region = sculpt_params.regions[i];
        let v = p - region.warp.xyz;
        let unit = v / abs(region.warp.w);
        let t2 = dot(unit, unit);
        if (t2 >= 1.0) { continue; }
        let w = (1.0 - t2) * (1.0 - t2);
        if (region.warp.w > 0.0) {
            displacement -= region.motion.xyz * w;
        } else {
            let n = region.motion.xyz;
            displacement += (v - n * dot(v, n)) * (region.motion.w * w);
        }
    }
    return p + displacement;
}

fn sculpt_material_point(hit: Hit) -> vec3<f32> {
    if (sculpt_hit(hit)) { return sculpt_map(hit.p) + params.focus.xyz; }
    return hit.p + params.focus.xyz;
}

fn sculpt_sample(region: SculptRegion, index: u32, source: vec3<f32>) -> f32 {
    let extent = textureDimensions(sculpt_source);
    if (sculpt_params.flags.w != 0u) {
        let local = (source - region.grid.xyz) / region.scale.x;
        let texel = clamp(local, vec3<f32>(0.5), region.disk.xyz - 0.5);
        return textureSampleLevel(sculpt_source, sculpt_sampler, texel / vec3<f32>(extent), 0.0).r * region.scale.x;
    }
    let tile = sculpt_tile(index, extent / SCULPT_VOLUME_SIDE);
    let uv = (source - region.grid.xyz) / (2.0 * region.grid.w) + 0.5;
    let texel = clamp(uv * f32(SCULPT_VOLUME_SIDE), vec3<f32>(0.5),
        vec3<f32>(f32(SCULPT_VOLUME_SIDE) - 0.5));
    let atlas_uv = (vec3<f32>(tile * SCULPT_VOLUME_SIDE) + texel) / vec3<f32>(extent);
    return textureSampleLevel(sculpt_source, sculpt_sampler, atlas_uv, 0.0).r * region.scale.x;
}

fn stroke_distance(p: vec3<f32>) -> f32 {
    let a = sculpt_params.stroke;
    let extent = textureDimensions(sculpt_source);
    let lo = vec3<f32>(a.low.xyz) + 0.5;
    let hi = vec3<f32>(a.high.xyz) - 0.5;
    var d = 1e6;
    for (var i = 0u; i < sculpt_params.flags.z; i++) {
        let r = sculpt_params.regions[i];
        let cell = (p - r.grid.xyz) * r.warp.xyz / r.grid.w;
        if (all(cell >= lo) && all(cell <= hi)) {
            let tile = sculpt_tile(i, extent / SCULPT_VOLUME_SIDE);
            let uv = (vec3<f32>(tile * SCULPT_VOLUME_SIDE) + cell) / vec3<f32>(extent);
            d = textureSampleLevel(sculpt_source, sculpt_sampler, uv, 0.0).r * r.grid.w;
            break;
        }
    }
    // A mirrored sphere is one union, blended exactly once. Fold the
    // evaluation point rather than applying a smooth operation per copy.
    let world = p + params.focus.xyz;
    let axes = (vec3<u32>(a.high.w) & vec3<u32>(1u,2u,4u)) != vec3<u32>(0u);
    let q = select(world, a.plane.xyz + abs(world - a.plane.xyz), axes);
    for (var i = 0u; i < a.low.w; i++) {
        let sphere = sculpt_params.dabs[i].sphere;
        let k = sculpt_params.dabs[i].blend.x;
        let b = length(q - sphere.xyz) - abs(sphere.w);
        d = select(smooth_min(d,b,k), smooth_max(d,-b,k), sphere.w < 0.0);
    }
    return d;
}

fn sculpt_distance(p: vec3<f32>) -> f32 {
    if (sculpt_params.flags.w == 3u) { return stroke_distance(p); }
    let source = sculpt_map(p);
    if (sculpt_params.flags.z == 1u) {
        return sculpt_sample(sculpt_params.regions[0], 0u, source);
    }
    // A mapped point stays inside the union of supports. Blend the captures
    // over their filter halos to avoid a visible seam where their grids meet.
    var sum = 0.0;
    var total = 0.0;
    for (var i = 0u; i < sculpt_params.flags.z; i++) {
        let region = sculpt_params.regions[i];
        let distance = sculpt_disk_distance(region, source);
        let weight = clamp((region.scale.z + 2.0 * region.scale.x - distance) / region.scale.x, 0.0, 1.0);
        if (weight > 0.0) {
            sum += weight * sculpt_sample(region, i, source);
            total += weight;
        }
    }
    return sum / max(total, 1e-6);
}

fn sculpt_interval(region: SculptRegion, ro: vec3<f32>, rd: vec3<f32>, limit: f32) -> vec2<f32> {
    if (sculpt_params.flags.w == 3u) {
        let step = region.warp.xyz * region.grid.w;
        let a = region.grid.xyz + (vec3<f32>(sculpt_params.stroke.low.xyz) + 2.0) * step;
        let b = region.grid.xyz + (vec3<f32>(sculpt_params.stroke.high.xyz) - 2.0) * step;
        let span = intersect_aabb(ro, rd, min(a,b), max(a,b));
        let clip = vec2<f32>(max(span.x, 0.0), min(span.y, limit));
        return select(vec2<f32>(limit), clip, clip.y > clip.x);
    }
    if (sculpt_params.flags.w != 0u) {
        let low = region.grid.xyz + 2.0 * region.scale.x;
        let high = region.grid.xyz + (region.disk.xyz - 2.0) * region.scale.x;
        let box = intersect_aabb(ro, rd, low, high);
        let clipped = vec2<f32>(max(box.x, 0.0), min(box.y, limit));
        return select(vec2<f32>(limit), clipped, clipped.y > clipped.x);
    }
    let offset = ro - region.warp.xyz;
    let along = -dot(offset, rd);
    let radial = offset + rd * along;
    let radius = abs(region.warp.w);
    let disc = radius * radius - dot(radial, radial);
    if (disc <= 0.0) { return vec2<f32>(limit); }
    let chord = sqrt(disc);
    let lo = max(along - chord, 0.0);
    let hi = min(along + chord, limit);
    if (hi <= lo) { return vec2<f32>(limit); }
    return vec2<f32>(lo, hi);
}

fn trace_sculpt_sphere(ro: vec3<f32>, rd: vec3<f32>, lo: f32, hi: f32) -> Hit {
    let h = sculpt_params.regions[0].scale.x;
    let epsilon = min(params.misc.z, 0.25 * h);
    var t = lo;
    var prev_t = t;
    var prev_d = sculpt_distance(ro + rd * t);
    // A conservative field step handles the warped trilinear interpolant;
    // the voxel-sized floor and bounded scan cover near-grazing crossings.
    for (var i = 0u; i < SCULPT_VOLUME_SIDE * 4u * sculpt_params.flags.z; i++) {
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
        let next = min(t + max(d * sculpt_params.regions[0].scale.y, 0.25 * h), hi);
        if (next <= t) { break; }
        t = next;
    }
    return miss(0u);
}

// Trace the union of affected intervals in order. The original clipmap owns
// every gap; overlapping supports are sampled as a single deformation.
fn trace_sculpt_preview(ro: vec3<f32>, rd: vec3<f32>, limit: f32, counters: ptr<function, vec4<u32>>) -> Hit {
    var intervals: array<vec2<f32>, 8>;
    var count = sculpt_params.flags.z;
    let selection = sculpt_params.flags.w == 2u;
    let ordered = selection && (sculpt_params.flags.z & 7u) == 5u;
    var moved = miss(0u);
    var end = limit;
    if (ordered) {
        let r = sculpt_params.regions[0];
        let span = intersect_aabb(ro, rd, r.grid.xyz, r.disk.xyz);
        let clipped = vec2<f32>(max(span.x,0.0),min(span.y,limit));
        count = select(0u,1u,clipped.y > clipped.x);
        intervals[0] = clipped;
    } else if (selection) {
        // The moving term includes any mask. Union its nearest hit with
        // the stationary remainder, using the world outside the patch.
        moved = selection_field(0u, ro, rd, 0.0, limit);
        if (moved.hit) { end = moved.t; }
        count = 1u;
        intervals[0] = original_interval(ro, rd, end);
    } else {
        for (var i = 0u; i < count; i++) {
            let interval = sculpt_interval(sculpt_params.regions[i], ro, rd, limit);
            var j = i;
            while (j > 0u) {
                if (intervals[j - 1u].x <= interval.x) { break; }
                intervals[j] = intervals[j - 1u];
                j--;
            }
            intervals[j] = interval;
        }
    }
    var cursor = 0.0;
    var steps = moved.steps;
    var index = 0u;
    // Include the gap after the last interval in the same world trace.
    while (cursor < end) {
        var lo = end;
        var hi = end;
        if (index < count) {
            lo = intervals[index].x;
            hi = intervals[index].y;
            index++;
            while (index < count) {
                if (intervals[index].x > hi) { break; }
                hi = max(hi, intervals[index].y);
                index++;
            }
        }
        if (lo > cursor) {
            var hit = trace_scene_range(ro, rd, cursor, lo, counters);
            steps += hit.steps;
            if (hit.hit && hit.t < lo) {
                hit.steps = steps;
                return hit;
            }
        }
        if (hi <= lo) { break; }
        var hit: Hit;
        if (ordered) {
            hit = trace_ordered(ro, rd, lo, hi);
        } else if (selection) {
            hit = selection_field(1u, ro, rd, lo, hi);
        } else {
            hit = trace_sculpt_sphere(ro, rd, lo, hi);
        }
        steps += hit.steps;
        if (hit.hit) {
            hit.steps = steps;
            return hit;
        }
        cursor = hi;
    }
    moved.steps = steps;
    return moved;
}
