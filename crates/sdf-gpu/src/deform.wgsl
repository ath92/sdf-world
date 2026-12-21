// The field records live in the tape's constant arena; range_constant() selects
// the clipmap bake or hit material buffer. See deform.rs for the packed layout.

fn deform_hash(key: vec3<i32>) -> u32 {
    let unsigned = bitcast<vec3<u32>>(key);
    var value = (unsigned.x * 0x9E3779B1u) ^ (unsigned.y * 0x85EBCA77u) ^ (unsigned.z * 0xC2B2AE3Du);
    value = (value ^ (value >> 16u)) * 0x7FEB352Du;
    return value ^ (value >> 15u);
}

fn deform_vector(offset: u32) -> vec3<f32> {
    return vec3<f32>(range_constant(offset), range_constant(offset + 1u), range_constant(offset + 2u));
}

fn deform_brick(key: vec3<i32>, table: u32, capacity: u32) -> u32 {
    let start = deform_hash(key);
    for (var probe = 0u; probe < 32u; probe++) {
        let entry = table + ((start + probe) & (capacity - 1u)) * 4u;
        let brick = u32(range_constant(entry + 3u));
        if (brick == 0u) {
            break;
        }
        if (all(vec3<i32>(deform_vector(entry)) == key)) {
            return brick;
        }
    }
    return 0u;
}

fn deform_lattice(lattice: vec3<f32>, table: u32, capacity: u32) -> vec3<f32> {
    // Beyond the exactly representable packed key range, there are no samples.
    if (capacity == 0u || any(abs(lattice) >= vec3<f32>(268435456.0))) {
        return vec3<f32>(0.0);
    }
    let low = floor(lattice);
    let fraction = lattice - low;
    let cell = vec3<i32>(low);
    // Arithmetic shift and a low-bit mask implement Euclidean division,
    // including for the negative half of the world.
    let key = cell >> vec3<u32>(4u);
    let local = vec3<u32>(cell & vec3<i32>(15));
    let brick = deform_brick(key, table, capacity);
    let samples = table + capacity * 4u;
    var displacement = vec3<f32>(0.0);
    for (var corner = 0u; corner < 8u; corner++) {
        let offset = vec3<u32>(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
        let adjacent = local + offset;
        var selected = brick;
        if (any(adjacent >= vec3<u32>(16u))) {
            selected = deform_brick(key + vec3<i32>(adjacent >> vec3<u32>(4u)), table, capacity);
        }
        if (selected != 0u) {
            let coord = adjacent & vec3<u32>(15u);
            let sample = samples + (selected - 1u) * 12288u + 3u * (coord.x + 16u * (coord.y + 16u * coord.z));
            let weights = select(1.0 - fraction, fraction, offset != vec3<u32>(0u));
            displacement += deform_vector(sample) * (weights.x * weights.y * weights.z);
        }
    }
    return displacement;
}

fn deform_map(input_point: vec3<f32>, field: u32) -> vec3<f32> {
    let address = field * 4u;
    if (address == 0u) {
        return input_point;
    }
    if (any(input_point < deform_vector(address + 2u)) || any(input_point > deform_vector(address + 5u))) {
        return input_point;
    }
    var point = input_point;
    let recent = u32(range_constant(address));
    for (var index = recent; index > 0u; index--) {
        let base = address + 9u + (index - 1u) * 12u;
        let radius = range_constant(base + 3u);
        let direction = deform_vector(base + 4u);
        let strength = range_constant(base + 7u);
        let origin = deform_vector(base + 8u);
        let axes = u32(range_constant(base + 11u));
        var displacement = vec3<f32>(0.0);
        // All reflected copies operate on the same input point.
        for (var mask = 0u; mask <= axes; mask++) {
            if ((mask & ~axes) != 0u) { continue; }
            let signs = select(vec3<f32>(1.0), vec3<f32>(-1.0),
                (vec3<u32>(mask) & vec3<u32>(1u, 2u, 4u)) != vec3<u32>(0u));
            let center = select(deform_vector(base), origin + (deform_vector(base) - origin) * signs,
                signs < vec3<f32>(0.0));
            let local = point - center;
            let unit = local / abs(radius);
            let t2 = dot(unit, unit);
            if (t2 < 1.0) {
                let weight = (1.0 - t2) * (1.0 - t2);
                let motion = direction * signs;
                if (radius > 0.0) {
                    displacement -= motion * weight;
                } else {
                    displacement += (local - motion * dot(local, motion)) * (strength * weight);
                }
            }
        }
        point += displacement;
    }
    let lattice = point / range_constant(address + 8u);
    return point + deform_lattice(lattice, address + 9u + recent * 12u, u32(range_constant(address + 1u)));
}

// Ordered operands commonly share one field. Keep the last mapped coordinate
// for this sample and remap from the original point only on a field change.
// A field of zero restores identity for newly authored CSG operands.
struct DeformPoint {
    field: u32,
    point: vec3<f32>,
};

fn map_deform_point(p: vec3<f32>, registers: u32, previous: DeformPoint) -> DeformPoint {
    let field = registers >> 8u;
    if (field == previous.field) {
        return previous;
    }
    return DeformPoint(field, deform_map(p, field));
}
