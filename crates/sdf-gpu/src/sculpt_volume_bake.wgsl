@group(0) @binding(0) var<uniform> sculpt_params: SculptVolumeParams;
@group(0) @binding(1) var sculpt_output: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (sculpt_params.flags.w != 0u) {
        let grid = sculpt_params.regions[0];
        if (any(gid >= vec3<u32>(grid.disk.xyz))) { return; }
        let point = grid.grid.xyz + (vec3<f32>(gid) + 0.5) * grid.scale.x;
        let d = evaluate_hit_state(point, grid.scale.x).distance / grid.scale.x;
        textureStore(sculpt_output, vec3<i32>(gid), vec4<f32>(clamp(d, -96.0, 96.0), 0.0, 0.0, 0.0));
        return;
    }
    let extent = textureDimensions(sculpt_output);
    if (any(gid >= extent)) { return; }
    let tiles = extent / SCULPT_VOLUME_SIDE;
    let tile = gid / SCULPT_VOLUME_SIDE;
    let index = tile.x + tiles.x * (tile.y + tiles.y * tile.z);
    if (index >= sculpt_params.flags.z) { return; }
    let region = sculpt_params.regions[index];
    let uv = (vec3<f32>(gid % SCULPT_VOLUME_SIDE) + 0.5) / f32(SCULPT_VOLUME_SIDE);
    let p = region.grid.xyz + (uv - 0.5) * (2.0 * region.grid.w);
    // Include the normal stencil and trilinear-filtering halo.
    let reach = region.scale.z + 3.0 * region.scale.x;
    if (sculpt_disk_distance(region, p) > reach) { return; }
    let distance = evaluate_hit_state(p, region.scale.x).distance;
    let d = clamp(distance / region.scale.x, -96.0, 96.0);
    textureStore(sculpt_output, vec3<i32>(gid), vec4<f32>(d, 0.0, 0.0, 0.0));
}

// One independent pruned tape per occupied brick. Each slot contains eight
// samples per axis, with the last sample shared by its next neighbor.
@compute @workgroup_size(4,4,4)
fn bake_selection(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = sculpt_params.flags.x + gid.x / 8u;
    let record = 20u + index * 6u;
    let slot = hit_materials[3] + index;
    let key = hit_materials[record];
    let region = sculpt_params.regions[key >> 18u];
    let cell = vec3<u32>(key & 63u, (key >> 6u) & 63u, (key >> 12u) & 63u);
    let sample = vec3<u32>(gid.x % 8u, gid.y, gid.z);
    let base = selection_base(slot);
    if (all(sample == vec3<u32>(0u))) {
        textureStore(sculpt_output, vec3<i32>(selection_page(key)), vec4<f32>(vec3<f32>(base), 1.0));
    }
    let h = region.grid.w;
    let point = region.grid.xyz + vec3<f32>(cell * 7u + sample) * h;
    let first = hit_materials[record + 1u];
    let count = hit_materials[record + 2u];
    let constants = hit_materials[record + 3u];
    let output = hit_materials[record + 4u];
    asset_sample_spacing = h;
    var d: f32;
    if (hit_materials[record + 5u] <= 16u) {
        d = eval_tape_range_small(point, first, count, constants, output);
    } else {
        d = eval_tape_range(point, first, count, constants, output);
    }
    textureStore(sculpt_output, vec3<i32>(base + sample), vec4<f32>(clamp(d / h, -96.0, 96.0), 0.0, 0.0, 0.0));
}
