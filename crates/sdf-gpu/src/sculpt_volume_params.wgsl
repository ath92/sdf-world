struct SculptRegion {
    // Capture centre, half extent. World space for capture, focus-relative for tracing.
    grid: vec4<f32>,
    // Press plane normal and maximum travel of the brush centre.
    disk: vec4<f32>,
    // Warp centre and signed radius (positive Grab, negative Pinch).
    warp: vec4<f32>,
    // Scaled Grab displacement, or Pinch normal and strength.
    motion: vec4<f32>,
    // Voxel spacing, conservative inverse Lipschitz bound, maximum support radius.
    scale: vec4<f32>,
};
struct StrokeHeader {
    low: vec4<u32>, // inclusive xyz, dab count
    high: vec4<u32>, // exclusive xyz, symmetry axes
    old_low: vec4<u32>,
    old_high: vec4<u32>,
    plane: vec4<f32>,
};
struct SphereDab {
    sphere: vec4<f32>, // folded world center and signed radius
    blend: vec4<f32>,
};
struct SculptVolumeParams {
    regions: array<SculptRegion, 8>,
    // Explicit materials, ordinary hit-material sampling, region count, model drag.
    // In a model drag grid.xyz is the tile minimum and disk.xyz is its cell count.
    // For selection tracing flags.w = 2 and flags.z packs mode and instance count minus one.
    flags: vec4<u32>,
    // Mode 3 overlays dabs on the immutable sampled press field.
    stroke: StrokeHeader,
    dabs: array<SphereDab, 256>,
};
const SCULPT_VOLUME_SIDE: u32 = 96u;

fn sculpt_disk_distance(region: SculptRegion, p: vec3<f32>) -> f32 {
    let offset = p - region.grid.xyz;
    let depth = dot(offset, region.disk.xyz);
    let radial = length(offset - depth * region.disk.xyz);
    let outside = max(0.0, radial - region.disk.w);
    return sqrt(depth * depth + outside * outside);
}

fn sculpt_tile(index: u32, tiles: vec3<u32>) -> vec3<u32> {
    return vec3<u32>(index % tiles.x, (index / tiles.x) % tiles.y, index / (tiles.x * tiles.y));
}

// Each 64³ page table uses 16 slices. Alpha 0 means exterior, -1 means
// interior, 1..4 select the RGBA channel of a sampled brick. Unfinished atlases stay unbound.
fn selection_page(key: u32) -> vec3<u32> {
    return vec3<u32>(key & 127u, (key >> 7u) & 127u, key >> 14u);
}
fn selection_base(slot: u32, pages: u32) -> vec3<u32> {
    return 8u * vec3<u32>(slot & 15u, (slot >> 4u) & 15u, pages / 8u + (slot >> 8u));
}
