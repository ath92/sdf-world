@group(0) @binding(0) var<uniform> sculpt_params: SculptVolumeParams;
@group(0) @binding(1) var sculpt_output: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid >= vec3<u32>(SCULPT_VOLUME_SIDE))) { return; }
    let uv = (vec3<f32>(gid) + 0.5) / f32(SCULPT_VOLUME_SIDE);
    // Only evaluate voxels within reach of a support sphere centred on the
    // drag disk. Allow one voxel for the normal stencil and sqrt(3) for
    // trilinear filtering. Skipped texels are never sampled by accepted warps.
    let offset = (uv - 0.5) * (2.0 * sculpt_params.grid.w);
    let depth = dot(offset, sculpt_params.disk.xyz);
    let radial = length(offset - depth * sculpt_params.disk.xyz);
    let outside = max(0.0, radial - sculpt_params.disk.w);
    let reach = sculpt_params.scale.z + 3.0 * sculpt_params.scale.x;
    if (depth * depth + outside * outside > reach * reach) { return; }
    let p = sculpt_params.grid.xyz + offset;
    let distance = evaluate_hit_state(p, sculpt_params.scale.x).distance;
    // Store in voxel units for stable f16 precision at all brush sizes.
    let d = clamp(distance / sculpt_params.scale.x, -96.0, 96.0);
    textureStore(sculpt_output, vec3<i32>(gid), vec4<f32>(d, 0.0, 0.0, 0.0));
}
