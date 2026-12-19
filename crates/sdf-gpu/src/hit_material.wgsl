// Header: edit count, instruction base, constant base, palette base.
@group(0) @binding(20) var<storage, read> hit_materials: array<u32>;

fn hit_material_enabled() -> bool {
    return hit_materials[0] != 0u;
}

fn range_instruction(index: u32) -> u32 {
    return hit_materials[hit_materials[1] + index];
}

fn range_constant(index: u32) -> f32 {
    return bitcast<f32>(hit_materials[hit_materials[2] + index]);
}

fn load_hit_constants(index: u32) -> f32 {
    return range_constant(index);
}

fn sample_range_constants(point: vec3<f32>, offset: u32) -> f32 {
    return sample_hit_constants(point, offset);
}

fn material_for(id: u32) -> GpuMaterial {
    let base = hit_materials[3] + (id - 1u) * 8u;
    return GpuMaterial(
        bitcast<vec4<f32>>(vec4<u32>(
            hit_materials[base], hit_materials[base + 1u],
            hit_materials[base + 2u], hit_materials[base + 3u]
        )),
        bitcast<vec4<f32>>(vec4<u32>(
            hit_materials[base + 4u], hit_materials[base + 5u],
            hit_materials[base + 6u], hit_materials[base + 7u]
        )),
    );
}

// The same dominance test as the brick planner, applied at a single point.
// The max axis gap is a lower bound on box distance, with slack for f32.
fn hit_edit_is_dominated(record: u32, op: u32, k: f32, acc: f32, p: vec3<f32>) -> bool {
    if (hit_materials[record + 7u] == 0u || op == 2u || op == 5u) {
        return false;
    }
    let lo = bitcast<vec3<f32>>(vec3<u32>(
        hit_materials[record + 8u], hit_materials[record + 9u], hit_materials[record + 10u]
    ));
    let hi = bitcast<vec3<f32>>(vec3<u32>(
        hit_materials[record + 12u], hit_materials[record + 13u], hit_materials[record + 14u]
    ));
    let gap = max(lo - p, p - hi);
    let distance = max(gap.x, max(gap.y, gap.z));
    let magnitude = max(abs(p), max(abs(lo), abs(hi)));
    let slack = 1e-5 * (1.0 + max(magnitude.x, max(magnitude.y, magnitude.z)));
    let lower_limit = select(acc + k, k - acc, op == 1u || op == 4u);
    return distance > max(lower_limit, 0.0) + slack;
}

fn evaluate_hit_state(p: vec3<f32>, voxel: f32) -> MaterialSample {
    asset_sample_spacing = voxel;
    var state = MaterialSample(1e30, empty_material());
    var mapped = DeformPoint(0u, p);
    for (var index = 0u; index < hit_materials[0]; index++) {
        let record = 4u + index * 16u;
        let opk = hit_materials[record + 6u];
        let op = opk & 255u;
        let k = range_constant(opk >> 8u);
        if (hit_edit_is_dominated(record, op, k, state.distance, p)) {
            continue;
        }
        let first = hit_materials[record];
        let count = hit_materials[record + 1u];
        let consts = hit_materials[record + 2u];
        let output = hit_materials[record + 3u];
        let registers = hit_materials[record + 4u];
        mapped = map_deform_point(p, registers, mapped);
        var distance: f32;
        if ((registers & 255u) <= 16u) {
            distance = eval_tape_range_small(mapped.point, first, count, consts, output);
        } else {
            distance = eval_tape_range(mapped.point, first, count, consts, output);
        }
        state = fold_material_distance(state, distance, op, k, hit_materials[record + 5u]);
    }
    return state;
}

fn evaluate_hit_material(p: vec3<f32>, voxel: f32) -> SurfaceMaterial {
    let m = evaluate_hit_state(p, voxel).material;
    return SurfaceMaterial(m.coverage, m.albedo, m.metalness, m.roughness, m.opacity);
}
