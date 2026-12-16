// Specialised for each tape constant buffer by sampled_field_shader().
fn field_sample_FIELD_DATA(base: u32, index: u32) -> f32 {
    let word = u32(load_FIELD_DATA(base + index / 3u));
    return f32((word >> (8u * (index % 3u))) & 255u) - 127.0;
}

fn sample_FIELD_DATA(p: vec3<f32>, base: u32) -> f32 {
    if (load_FIELD_DATA(base) != 0.0) {
        return sample_grid_FIELD_DATA(p, base, false);
    }
    let count = u32(load_FIELD_DATA(base + 1u));
    var level = base + u32(load_FIELD_DATA(base + 3u));
    for (var i = 1u; i < count; i++) {
        let next = base + u32(load_FIELD_DATA(base + 3u + i));
        if (load_FIELD_DATA(next + 1u) > asset_sample_spacing) {
            break;
        }
        level = next;
    }
    return sample_grid_FIELD_DATA(p, level, true);
}

fn sample_grid_FIELD_DATA(p: vec3<f32>, base: u32, sparse: bool) -> f32 {
    let side = u32(load_FIELD_DATA(base));
    let cell = load_FIELD_DATA(base + 1u);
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
    var i = vec3<u32>(low);
    var row = side;
    var data = base + 2u;
    if (sparse) {
        let tiles = (side - 1u) / 4u;
        let tile = i / 4u;
        let page = u32(load_FIELD_DATA(data + tile.x + tiles * (tile.y + tiles * tile.z)));
        if (page < 2u) {
            return select(127.0, -127.0, page == 1u) * quantum;
        }
        data += tiles * tiles * tiles + (page - 2u) * 42u;
        row = 5u;
        i = i % vec3<u32>(4u);
    }

    let slice = row * row;
    let a = i.x + row * i.y + slice * i.z;
    let b = a + row;
    let c = a + slice;
    let d = b + slice;
    let ab = vec2<f32>(field_sample_FIELD_DATA(data, a), field_sample_FIELD_DATA(data, b));
    let cd = vec2<f32>(field_sample_FIELD_DATA(data, c), field_sample_FIELD_DATA(data, d));
    let ab_right = vec2<f32>(field_sample_FIELD_DATA(data, a + 1u), field_sample_FIELD_DATA(data, b + 1u));
    let cd_right = vec2<f32>(field_sample_FIELD_DATA(data, c + 1u), field_sample_FIELD_DATA(data, d + 1u));
    let xy_low = mix(ab, ab_right, f.x);
    let xy_high = mix(cd, cd_right, f.x);
    return mix(mix(xy_low.x, xy_low.y, f.y), mix(xy_high.x, xy_high.y, f.y), f.z) * quantum;
}
