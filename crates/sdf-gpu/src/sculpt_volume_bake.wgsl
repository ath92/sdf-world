@group(0) @binding(0) var<uniform> sculpt_params: SculptVolumeParams;
@group(0) @binding(1) var sculpt_output: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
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
