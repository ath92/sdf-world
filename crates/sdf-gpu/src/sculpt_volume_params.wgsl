struct SculptVolumeParams {
    // Capture centre, half extent. World space for capture, focus-relative for tracing.
    grid: vec4<f32>,
    // Press plane normal and maximum travel of the brush centre.
    disk: vec4<f32>,
    // Warp centre and signed radius (positive Grab, negative Pinch).
    warp: vec4<f32>,
    // Grab displacement, or Pinch normal and strength.
    motion: vec4<f32>,
    // Voxel spacing, conservative inverse Lipschitz bound, maximum support radius.
    scale: vec4<f32>,
    // Explicit materials, ordinary hit-material sampling.
    flags: vec4<u32>,
};
const SCULPT_VOLUME_SIDE: u32 = 96u;
