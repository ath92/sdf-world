//! Browser fixture for CSG against a solid baked from a closed triangle mesh.

use sdf_core::examples::{CAKE_WORLD_NAME, example_materials, mesh_csg};
use sdf_core::{Aabb, CameraPose, MaterialRegion, Node, Primitive, SceneError, Vec3};

use crate::scenes::{LoadedScene, WorldInfo};

pub const CAKE_MESH_NAME: &str = "cake_world_mesh";
// The housing sits just into the frosting beside the front stepping stones.
const CAKE_MESH_CENTER: Vec3 = Vec3::new(-9.0, 2.61, 28.0);

pub fn cake_mesh() -> Result<Node, SceneError> {
    let finest = mesh_csg::thin_sparse(0..1)?;
    Ok(Node::translate(
        CAKE_MESH_CENTER,
        Node::Primitive(Primitive::SampledField(finest)),
    ))
}

pub fn cake_mesh_pose(name: Option<&str>) -> CameraPose {
    let (name, y, z) = match name {
        Some("lod1") => ("lod1", 5.65, 40.0),
        Some("lod2") => ("lod2", 9.0, 52.0),
        Some("lod3") => ("lod3", 15.0, 70.0),
        _ => ("near", 4.35, 32.8),
    };
    CameraPose {
        name,
        eye: Vec3::new(CAKE_MESH_CENTER.x, y, z),
        target: CAKE_MESH_CENTER + Vec3::Y * 0.22,
    }
}

pub fn cake_mesh_materials() -> &'static [MaterialRegion] {
    static MATERIALS: std::sync::OnceLock<Vec<MaterialRegion>> = std::sync::OnceLock::new();
    MATERIALS.get_or_init(|| {
        let mut materials = example_materials(CAKE_WORLD_NAME).to_vec();
        materials.push(MaterialRegion::from_rgb(
            Aabb::from_center_half(
                CAKE_MESH_CENTER + Vec3::Y * 0.06,
                Vec3::new(1.05, 0.99, 1.05),
            ),
            0x239e90,
        ));
        materials
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fixture {
    HollowShell,
    ThinDense,
    ThinCoarse,
    ThinSparse,
    ThinSparseMatch,
    ThinSparseFine,
}

impl Fixture {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "mesh_csg" => Some(Self::HollowShell),
            "mesh_thin_dense" => Some(Self::ThinDense),
            "mesh_thin_coarse" => Some(Self::ThinCoarse),
            "mesh_thin_sparse" => Some(Self::ThinSparse),
            "mesh_thin_sparse_ab" => Some(Self::ThinSparseMatch),
            "mesh_thin_sparse_fine" => Some(Self::ThinSparseFine),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::HollowShell => "mesh_csg",
            Self::ThinDense => "mesh_thin_dense",
            Self::ThinCoarse => "mesh_thin_coarse",
            Self::ThinSparse => "mesh_thin_sparse",
            Self::ThinSparseMatch => "mesh_thin_sparse_ab",
            Self::ThinSparseFine => "mesh_thin_sparse_fine",
        }
    }
    pub fn atlas_side(self) -> u32 {
        match self {
            // Close views of the finest housing occupy more than 22,000
            // slots, including the coarse variants conservatively planned.
            Self::ThinSparse | Self::ThinSparseFine => 256,
            _ => 224,
        }
    }
}

const BASE_EXTENT: f64 = 10.0;
const LEVELS: u32 = 5;

pub fn load(fixture: Fixture) -> Result<LoadedScene, String> {
    let list = match fixture {
        Fixture::HollowShell => mesh_csg::edits(),
        Fixture::ThinDense | Fixture::ThinCoarse => {
            mesh_csg::thin_dense(fixture == Fixture::ThinCoarse).map(mesh_csg::edits_with)
        }
        Fixture::ThinSparse => mesh_csg::thin_sparse(0..3).map(mesh_csg::edits_with),
        Fixture::ThinSparseMatch => mesh_csg::thin_sparse(1..3).map(mesh_csg::edits_with),
        Fixture::ThinSparseFine => mesh_csg::thin_sparse(0..1).map(mesh_csg::edits_with),
    }
    .map_err(|error| error.to_string())?;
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
