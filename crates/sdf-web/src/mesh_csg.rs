//! Browser fixture for CSG against a solid baked from a closed triangle mesh.

use sdf_core::examples::mesh_csg;
use sdf_core::{Aabb, CameraPose, MaterialRegion, Vec3};

use crate::scenes::{LoadedScene, WorldInfo};

pub const NAME: &str = "mesh_csg";
pub const LABEL: &str = "Mesh CSG";
const BASE_EXTENT: f64 = 10.0;
const LEVELS: u32 = 5;
// Close views can put both objects and the plinth in the finest level.
// Leave space for replacement bricks while the current revision is visible.
pub const ATLAS_SIDE: u32 = 224;

pub fn load() -> Result<LoadedScene, String> {
    let list = mesh_csg::edits().map_err(|error| error.to_string())?;
    let target = Vec3::new(0.0, 1.32, 0.0);
    let poses = [
        ("near", Vec3::new(0.0, 2.9, 5.2)),
        ("lod1", Vec3::new(0.0, 3.25, 8.0)),
        ("lod2", Vec3::new(0.0, 4.1, 15.0)),
        ("lod3", Vec3::new(0.0, 5.8, 29.0)),
        ("lod4", Vec3::new(0.0, 9.0, 56.0)),
    ]
    .map(|(name, eye)| CameraPose { name, eye, target });
    Ok(LoadedScene {
        node: list.to_node(),
        list,
        world: Some(WorldInfo {
            poses: poses.to_vec(),
            clipmap_base_extent: BASE_EXTENT,
            clipmap_levels: LEVELS,
            stream_region_levels: 1,
            fly_speed: 4.0,
        }),
    })
}

pub fn materials() -> &'static [MaterialRegion] {
    static MATERIALS: std::sync::OnceLock<[MaterialRegion; 3]> = std::sync::OnceLock::new();
    MATERIALS.get_or_init(|| {
        [
            (
                mesh_csg::SHELL + Vec3::new(0.0, 0.03, 0.0),
                Vec3::new(1.51, 1.42, 1.51),
                0x25AB99,
            ),
            (mesh_csg::BLOCK, Vec3::new(1.54, 1.38, 0.67), 0xDE9A50),
            (
                Vec3::new(0.0, -0.18, 0.0),
                Vec3::new(4.1, 0.21, 2.5),
                0x404961,
            ),
        ]
        .map(|(center, half, colour)| {
            MaterialRegion::from_rgb(Aabb::from_center_half(center, half), colour)
        })
    })
}
