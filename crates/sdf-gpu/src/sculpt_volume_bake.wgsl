@group(0) @binding(0) var<uniform> sculpt_params: SculptVolumeParams;
@group(0) @binding(1) var sculpt_output: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (sculpt_params.flags.w == 3u) {
        let a = sculpt_params.stroke;
        let depth = a.high.z - a.low.z;
        let i = gid.z / depth;
        let cell = a.low.xyz + vec3<u32>(gid.xy, gid.z % depth);
        if (i >= sculpt_params.flags.z || any(cell >= a.high.xyz)) { return; }
        if (all(cell >= a.old_low.xyz) && all(cell < a.old_high.xyz)) { return; }
        let r = sculpt_params.regions[i];
        let point = r.grid.xyz + (vec3<f32>(cell) + 0.5) * r.grid.w * r.warp.xyz;
        let d = evaluate_hit_state(point, r.grid.w).distance / r.grid.w;
        let tile = sculpt_tile(i, textureDimensions(sculpt_output) / SCULPT_VOLUME_SIDE);
        textureStore(sculpt_output, vec3<i32>(tile * SCULPT_VOLUME_SIDE + cell),
            vec4<f32>(clamp(d, -96.0, 96.0), 0.0, 0.0, 0.0));
        return;
    }
    if (sculpt_params.flags.w != 0u) {
        let grid = sculpt_params.regions[0];
        let cell = gid + vec3<u32>(0u, 0u, u32(grid.disk.w));
        if (any(cell >= vec3<u32>(grid.disk.xyz))) { return; }
        let point = grid.grid.xyz + (vec3<f32>(cell) + 0.5) * grid.scale.x;
        let d = evaluate_hit_state(point, grid.scale.x).distance / grid.scale.x;
        textureStore(sculpt_output, vec3<i32>(cell), vec4<f32>(clamp(d, -96.0, 96.0), 0.0, 0.0, 0.0));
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
fn bake_selection(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    // All interior pages are disjoint from sampled slots. Fill the sparse
    // list once, using the lanes of the first batch without allocating bricks.
    if (sculpt_params.flags.x == 0u) {
        let start = 32u + hit_materials[0] * 6u;
        let lane = gid.x * 64u + gid.y * 8u + gid.z;
        for (var i = lane; i < hit_materials[29]; i += groups.x * 256u) {
            let page = selection_page(hit_materials[start + i]);
            textureStore(sculpt_output, vec3<i32>(page), vec4<f32>(0.0,0.0,0.0,-1.0));
        }
    }
    // One writer per texel. Each channel has its own brick, tape and
    // indirection entry, so hardware filtering still interpolates in 3D.
    let first_index = sculpt_params.flags.x + 4u * (gid.x / 8u);
    let slot = (hit_materials[3] + 3u) / 4u + first_index / 4u;
    let base = selection_base(slot, sculpt_params.flags.y);
    let sample = vec3<u32>(gid.x % 8u, gid.y, gid.z);
    var distances = vec4<f32>(0.0);
    for (var channel = 0u; channel < 4u; channel++) {
        let index = first_index + channel;
        if (index >= hit_materials[0]) { break; }
        let record = 32u + index * 6u;
        let key = hit_materials[record];
        let region = sculpt_params.regions[key >> 18u];
        let cell = vec3<u32>(key & 63u, (key >> 6u) & 63u, (key >> 12u) & 63u);
        if (all(sample == vec3<u32>(0u))) {
            textureStore(sculpt_output, vec3<i32>(selection_page(key)), vec4<f32>(vec3<f32>(base), f32(channel+1u)));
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
        distances[channel] = clamp(d / h, -96.0, 96.0);
    }
    textureStore(sculpt_output, vec3<i32>(base + sample), distances);
}
