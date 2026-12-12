//! Scene catalog and generated-world metadata for the browser viewer.
//!
//! The native viewer keeps this in its binary crate; the web shell needs the
//! same list without pulling in winit/egui. Worlds are generated once and
//! cached: their ordered edit list is the base the clipmap plans against.

use std::sync::OnceLock;

use sdf_core::examples::{CAKE_WORLD_NAME, three_uprights};
use sdf_core::fbm_world::{
    CLIPMAP_BASE_EXTENT as FBM_BASE_EXTENT, CLIPMAP_LEVELS as FBM_LEVELS, FbmWorld, FbmWorldParams,
};
use sdf_core::large_world::{CameraPose, LargeWorld, LargeWorldParams};
use sdf_core::{EditList, Node, Preset, example_scenes, golden_scenes};

static LARGE_WORLD: OnceLock<LargeWorld> = OnceLock::new();
static FBM_WORLD: OnceLock<FbmWorld> = OnceLock::new();
static CATALOG: OnceLock<Vec<SceneEntry>> = OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneId {
    LargeWorld,
    FbmWorld,
    MeshCsg,
    Preset(Preset),
    Golden(&'static str),
    Example(&'static str),
}

#[derive(Clone, Copy, Debug)]
pub struct SceneEntry {
    pub id: SceneId,
    pub label: &'static str,
}

/// A world's fixed clipmap shape and camera poses.
#[derive(Clone, Debug)]
pub struct WorldInfo {
    pub poses: Vec<CameraPose>,
    pub clipmap_base_extent: f64,
    pub clipmap_levels: u32,
    /// Near levels that stream as world-aligned regions.
    pub stream_region_levels: u32,
    pub fly_speed: f64,
}

/// A loaded scene plus the world metadata the viewer needs.
pub struct LoadedScene {
    pub node: Node,
    pub list: EditList,
    pub world: Option<WorldInfo>,
}

pub fn catalog() -> &'static [SceneEntry] {
    CATALOG.get_or_init(|| {
        let mut entries = vec![
            SceneEntry {
                id: SceneId::LargeWorld,
                label: "large_world_2km",
            },
            SceneEntry {
                id: SceneId::FbmWorld,
                label: "fbm_world_500m",
            },
            SceneEntry {
                id: SceneId::MeshCsg,
                label: crate::mesh_csg::LABEL,
            },
        ];
        entries.extend(Preset::ALL.iter().map(|&preset| SceneEntry {
            id: SceneId::Preset(preset),
            label: preset.label(),
        }));
        for &name in golden_names() {
            entries.push(SceneEntry {
                id: SceneId::Golden(name),
                label: name,
            });
        }
        for &name in example_names() {
            entries.push(SceneEntry {
                id: SceneId::Example(name),
                label: if name == three_uprights::NAME {
                    "Three Uprights"
                } else {
                    name
                },
            });
        }
        entries
    })
}

fn golden_names() -> &'static [&'static str] {
    static NAMES: OnceLock<Vec<&'static str>> = OnceLock::new();
    NAMES.get_or_init(|| golden_scenes().into_iter().map(|(name, _)| name).collect())
}

fn example_names() -> &'static [&'static str] {
    static NAMES: OnceLock<Vec<&'static str>> = OnceLock::new();
    NAMES.get_or_init(|| example_scenes().into_iter().map(|(name, _)| name).collect())
}

impl SceneId {
    pub fn label(self) -> &'static str {
        match self {
            Self::LargeWorld => "large_world_2km",
            Self::FbmWorld => "fbm_world_500m",
            Self::MeshCsg => crate::mesh_csg::NAME,
            Self::Preset(preset) => preset.label(),
            Self::Golden(name) | Self::Example(name) => name,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        if name == crate::mesh_csg::NAME {
            return Some(Self::MeshCsg);
        }
        if matches!(name, "large_world" | "large_world_2km" | "world") {
            return Some(Self::LargeWorld);
        }
        if matches!(
            name,
            "fbm_world" | "fbm_world_500m" | "fbm" | "small_world" | "world_500"
        ) {
            return Some(Self::FbmWorld);
        }
        if let Some(golden) = name.strip_prefix("golden:") {
            return golden_names()
                .iter()
                .copied()
                .find(|candidate| *candidate == golden)
                .map(Self::Golden);
        }
        if let Some(example) = name.strip_prefix("example:") {
            return example_names()
                .iter()
                .copied()
                .find(|candidate| *candidate == example)
                .map(Self::Example);
        }
        if let Some(preset) = Preset::from_name(name) {
            return Some(Self::Preset(preset));
        }
        golden_names()
            .iter()
            .copied()
            .find(|candidate| *candidate == name)
            .map(Self::Golden)
            .or_else(|| {
                example_names()
                    .iter()
                    .copied()
                    .find(|candidate| *candidate == name)
                    .map(Self::Example)
            })
    }

    pub fn index(self) -> usize {
        catalog()
            .iter()
            .position(|entry| entry.id == self)
            .unwrap_or(0)
    }
}

pub fn default_scene() -> SceneId {
    SceneId::Example(CAKE_WORLD_NAME)
}

pub fn load(id: SceneId) -> Result<LoadedScene, String> {
    match id {
        SceneId::MeshCsg => crate::mesh_csg::load(),
        SceneId::LargeWorld => {
            let world =
                LARGE_WORLD.get_or_init(|| LargeWorld::generate(LargeWorldParams::default()));
            Ok(LoadedScene {
                node: world.edits.to_node(),
                list: world.edits.clone(),
                world: Some(WorldInfo {
                    poses: world.poses.clone(),
                    clipmap_base_extent: sdf_core::clipmap::DEFAULT_BASE_EXTENT,
                    clipmap_levels: sdf_core::clipmap::DEFAULT_LEVEL_COUNT,
                    // L0 and L1 can move while L2 supplies complete fallback coverage.
                    stream_region_levels: 2,
                    fly_speed: 8.0,
                }),
            })
        }
        SceneId::FbmWorld => {
            let world = FBM_WORLD.get_or_init(|| FbmWorld::generate(FbmWorldParams::default()));
            Ok(LoadedScene {
                node: world.edits.to_node(),
                list: world.edits.clone(),
                world: Some(WorldInfo {
                    poses: world.poses.clone(),
                    // The 500 m world's fine floor uses a pinned patch set that
                    // needs a 768³ atlas. The browser build keeps the plain
                    // clipmap instead: 16 m base with 0.25 m level-0 bricks.
                    clipmap_base_extent: FBM_BASE_EXTENT,
                    clipmap_levels: FBM_LEVELS,
                    stream_region_levels: 1,
                    fly_speed: 6.0,
                }),
            })
        }
        SceneId::Preset(preset) => {
            let node = preset.build();
            let list = EditList::from_node(&node).map_err(|error| error.to_string())?;
            Ok(LoadedScene {
                node,
                list,
                world: None,
            })
        }
        SceneId::Golden(name) => {
            let node = golden_scenes()
                .into_iter()
                .find(|(candidate, _)| *candidate == name)
                .map(|(_, scene)| scene)
                .ok_or_else(|| format!("unknown golden scene '{name}'"))?;
            let list = EditList::from_node(&node).map_err(|error| error.to_string())?;
            Ok(LoadedScene {
                node,
                list,
                world: None,
            })
        }
        SceneId::Example(name) => {
            let node = example_scenes()
                .into_iter()
                .find(|(candidate, _)| *candidate == name)
                .map(|(_, scene)| scene)
                .ok_or_else(|| format!("unknown example scene '{name}'"))?;
            let list = EditList::from_node(&node).map_err(|error| error.to_string())?;
            Ok(LoadedScene {
                node,
                list,
                world: None,
            })
        }
    }
}
