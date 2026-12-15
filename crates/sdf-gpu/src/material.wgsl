struct MaterialRegion {
    // xyz = centre (lower bound for solid paint), w = cos(yaw)
    centre: vec4<f32>,
    // xyz = half extents (upper bound for solid paint), w = sin(yaw)
    half_size: vec4<f32>,
    // shape enumeration, rounding, minimum world y, palette depth
    shape: vec4<f32>,
    outer: vec4<u32>,
    inner: vec4<u32>,
};

struct Materials {
    // x is the number of authored regions. Layout must match MaterialBuffer.
    header: vec4<u32>,
    regions: array<MaterialRegion, 200>,
};

@group(0) @binding(15) var<uniform> materials: Materials;

struct ShellSample {
    field: f32,
    depth: f32,
};

fn sample_shell(shape: vec2<f32>, p: vec3<f32>, half_size: vec3<f32>) -> ShellSample {
    if (shape.x == 1.0) {
        let radius = length(p.xz);
        let q = vec2<f32>(radius, abs(p.y)) - (half_size.xy - shape.y);
        let field = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - shape.y;
        let aspect = vec2<f32>(radius, abs(p.y)) / half_size.xy;
        let squared = aspect * aspect;
        let level = sqrt(length(squared));
        return ShellSample(field, (1.0 - level) * half_size.x);
    }
    if (shape.x == 2.0) {
        let field = length(p) - half_size.x;
        return ShellSample(field, -field);
    }
    if (shape.x == 3.0) {
        let slope = 2.0 * half_size.y / half_size.x;
        let pitched = (abs(p.x) * slope + p.y - half_size.y) * inverseSqrt(1.0 + slope * slope);
        let field = max(pitched, max(-p.y - half_size.y, abs(p.z) - half_size.z));
        return ShellSample(field, -field);
    }

    let q = abs(p) - (half_size - shape.y);
    let field = length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - shape.y;
    return ShellSample(field, -field);
}

fn linear_rgb(rgb: u32) -> vec3<f32> {
    let display = vec3<f32>(vec3<u32>(rgb >> 16u, rgb >> 8u, rgb) & vec3<u32>(255u)) / 255.0;
    return pow(display, vec3<f32>(2.2));
}

/// Point in the region's yawed frame.
fn region_point(region: MaterialRegion, point: vec3<f32>) -> vec3<f32> {
    let local = point - region.centre.xyz;
    let c = region.centre.w;
    let s = region.half_size.w;
    return vec3<f32>(local.x * c - local.z * s, local.y, local.x * s + local.z * c);
}

/// Palette colour for a shell depth inside the region.
fn palette_rgb(region: MaterialRegion, depth: f32) -> vec3<f32> {
    var layer = 0u;
    if (region.shape.w > 0.0) {
        layer = min(u32(clamp(depth / region.shape.w, 0.0, 1.0) * 8.0), 7u);
    }
    let rgb = select(region.outer[layer & 3u], region.inner[layer & 3u], layer >= 4u);
    return linear_rgb(rgb);
}

/// Paint for a point outside every authored volume: the region's outer palette
/// colour, sampled through the same shell formula the volumes use.
fn borrowed_colour(region: MaterialRegion, point: vec3<f32>) -> vec3<f32> {
    if (region.shape.x == 4.0) {
        return linear_rgb(region.outer.x);
    }
    let p = region_point(region, point);
    let sample = sample_shell(region.shape.xy, p, region.half_size.xyz);
    return palette_rgb(region, sample.depth);
}

/// Distance from `point` to the region's bounds: zero inside, metres outside.
/// Only the nearest region matters, so rounding and the palette depth are
/// ignored.
fn bounds_distance(region: MaterialRegion, point: vec3<f32>) -> f32 {
    if (region.shape.x == 4.0) {
        let outside = max(
            max(region.centre.xyz - point, point - region.half_size.xyz),
            vec3<f32>(0.0),
        );
        return length(outside);
    }
    let p = region_point(region, point);
    return length(max(abs(p) - region.half_size.xyz, vec3<f32>(0.0)));
}

fn camera_fill(normal: vec3<f32>, to_eye: vec3<f32>, strength: f32) -> f32 {
    if (strength <= 0.0) {
        return 0.0;
    }
    let distance_sq = dot(to_eye, to_eye);
    let facing = max(dot(normal, to_eye) * inverseSqrt(max(distance_sq, 1e-8)), 0.0);
    // Half strength at twelve world units, with a smooth falloff.
    return strength * facing / (1.0 + distance_sq / 144.0);
}

/// Painted linear albedo at `point`, with alpha 1 when a region or its
/// nearest-volume borrowing supplies the colour. Alpha 0 means the renderer's
/// plain clay base.
fn painted_albedo(point: vec3<f32>) -> vec4<f32> {
    for (var i = materials.header.x; i > 0u; i -= 1u) {
        let region = materials.regions[i - 1u];
        if (region.shape.x == 4.0) {
            if (all(point >= region.centre.xyz) && all(point <= region.half_size.xyz)) {
                return vec4<f32>(linear_rgb(region.outer.x), 1.0);
            }
            continue;
        }
        let local = point - region.centre.xyz;
        let h = region.half_size.xyz;
        let depth = region.shape.w;
        let padding = select(0.0, clamp(0.18 * min(h.x, min(h.y, h.z)), 0.025, 0.18), depth > 0.0);
        if (point.y < region.shape.z || abs(local.y) > h.y + padding) {
            continue;
        }
        let c = region.centre.w;
        let s = region.half_size.w;
        let p = vec3<f32>(local.x * c - local.z * s, local.y, local.x * s + local.z * c);
        if (any(abs(p) > h + padding)) {
            continue;
        }
        let sample = sample_shell(region.shape.xy, p, h);
        if (sample.field > padding) {
            continue;
        }
        return vec4<f32>(palette_rgb(region, sample.depth), 1.0);
    }
    // Nothing authored covers this point, so a brushed blob or a new sphere
    // borrows the paint of the region with the nearest bounds instead of
    // reading as clay. Ties go to the later region, matching paint precedence.
    var nearest = 0xffffffffu;
    var nearest_distance = 1e30;
    for (var i = materials.header.x; i > 0u; i -= 1u) {
        let index = i - 1u;
        let distance = bounds_distance(materials.regions[index], point);
        if (distance < nearest_distance) {
            nearest_distance = distance;
            nearest = index;
        }
    }
    if (nearest != 0xffffffffu) {
        return vec4<f32>(borrowed_colour(materials.regions[nearest], point), 1.0);
    }
    return vec4<f32>(0.0);
}

fn shade_surface(point: vec3<f32>, normal: vec3<f32>, diffuse: f32, fill: f32) -> vec3<f32> {
    let lighting = 0.42 + 0.58 * diffuse + fill;
    let painted = painted_albedo(point);
    if (painted.a > 0.5) {
        return painted.rgb * lighting;
    }
    let base = vec3<f32>(0.78, 0.73, 0.64);
    let ambient = vec3<f32>(0.10, 0.12, 0.16);
    let sky = vec3<f32>(0.16, 0.20, 0.28) * (0.5 + 0.5 * normal.y);
    return base * (0.18 + 0.82 * diffuse + fill) + ambient + sky * 0.35;
}
