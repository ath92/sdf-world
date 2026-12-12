// Specialised for each tape constant buffer by sampled_field_shader().
fn field_sample_FIELD_DATA(base: u32, index: u32) -> f32 {
    let word = u32(FIELD_DATA[base + 2u + index / 3u]);
    return f32((word >> (8u * (index % 3u))) & 255u) - 127.0;
}

fn sample_FIELD_DATA(p: vec3<f32>, base: u32) -> f32 {
    let side = u32(FIELD_DATA[base]);
    let cell = FIELD_DATA[base + 1u];
    let limit = f32(side - 1u);
    let half = vec3<f32>(limit * cell * 0.5);
    let quantum = cell / 32.0;
    let offset = max(abs(p) - half, vec3<f32>(0.0));
    if (any(offset > vec3<f32>(0.0))) {
        return length(offset) + 127.0 * quantum;
    }

    let local = clamp((p + half) / cell, vec3<f32>(0.0), vec3<f32>(limit));
    let low = min(floor(local), vec3<f32>(limit - 1.0));
    let f = local - low;
    let i = vec3<u32>(low);
    let slice = side * side;
    let a = i.x + side * i.y + slice * i.z;
    let b = a + side;
    let c = a + slice;
    let d = b + slice;
    let ab = vec2<f32>(field_sample_FIELD_DATA(base, a), field_sample_FIELD_DATA(base, b));
    let cd = vec2<f32>(field_sample_FIELD_DATA(base, c), field_sample_FIELD_DATA(base, d));
    let ab_right = vec2<f32>(field_sample_FIELD_DATA(base, a + 1u), field_sample_FIELD_DATA(base, b + 1u));
    let cd_right = vec2<f32>(field_sample_FIELD_DATA(base, c + 1u), field_sample_FIELD_DATA(base, d + 1u));
    let xy_low = mix(ab, ab_right, f.x);
    let xy_high = mix(cd, cd_right, f.x);
    return mix(mix(xy_low.x, xy_low.y, f.y), mix(xy_high.x, xy_high.y, f.y), f.z) * quantum;
}
