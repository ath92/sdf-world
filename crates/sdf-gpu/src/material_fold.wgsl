struct GpuMaterial {
    albedo: vec4<f32>,
    surface: vec4<f32>,
};

struct MaterialState {
    coverage: f32,
    albedo: vec3<f32>,
    metalness: f32,
    roughness: f32,
    opacity: f32,
};

fn empty_material() -> MaterialState {
    return MaterialState(0.0, vec3<f32>(0.0), 0.0, 0.0, 0.0);
}

fn replace_material(material: GpuMaterial) -> MaterialState {
    return MaterialState(
        1.0,
        material.albedo.rgb,
        material.surface.x,
        material.surface.y,
        material.albedo.a,
    );
}

fn smooth_union_material(
    state: MaterialState,
    material: GpuMaterial,
    acc: f32,
    d: f32,
    k: f32,
) -> MaterialState {
    var w: f32;
    if (k <= 0.0) {
        w = select(0.0, 1.0, d < acc);
    } else {
        w = clamp(0.5 + 0.5 * (acc - d) / k, 0.0, 1.0);
    }
    return MaterialState(
        state.coverage + w * (1.0 - state.coverage),
        mix(state.albedo, material.albedo.rgb, w),
        mix(state.metalness, material.surface.x, w),
        mix(state.roughness, material.surface.y, w),
        mix(state.opacity, material.albedo.a, w),
    );
}

// Combine the distance and material folds where they sample the same point.
struct MaterialSample {
    distance: f32,
    material: MaterialState,
};

fn fold_material_distance(
    current: MaterialSample,
    d: f32,
    op: u32,
    k: f32,
    mat_id: u32,
) -> MaterialSample {
    let acc = current.distance;
    var material = current.material;
    var distance: f32;
    if (op == 0u) {
        if (mat_id != 0u && d < acc) {
            material = replace_material(material_for(mat_id));
        }
        distance = min(acc, d);
    } else if (op == 1u) {
        distance = max(acc, -d);
    } else if (op == 2u) {
        distance = max(acc, d);
    } else if (op == 3u) {
        if (mat_id != 0u) {
            material = smooth_union_material(material, material_for(mat_id), acc, d, k);
        }
        distance = smooth_min(acc, d, k);
    } else if (op == 4u) {
        distance = smooth_max(acc, -d, k);
    } else {
        distance = smooth_max(acc, d, k);
    }
    return MaterialSample(distance, material);
}
