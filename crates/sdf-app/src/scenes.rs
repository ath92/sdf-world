//! Scene catalog for the viewer: the two generated worlds, the five small
//! presets, all committed golden scenes used by the parity/perf harness, and the
//! small example scenes.

use std::sync::OnceLock;

use sdf_core::fbm_world::{
    CLIPMAP_BASE_EXTENT as FBM_CLIPMAP_BASE_EXTENT, CLIPMAP_LEVELS as FBM_CLIPMAP_LEVELS, FbmWorld,
    FbmWorldParams,
};
use sdf_core::large_world::{CameraPose, LargeWorld, LargeWorldParams};
use sdf_core::{EditList, Node, Preset, example_scenes, golden_scenes};

static WORLD: OnceLock<LargeWorld> = OnceLock::new();
static FBM_WORLD: OnceLock<FbmWorld> = OnceLock::new();

/// The generated benchmark world. It is not a fixed scene: it is rebuilt from a
/// seed, and the viewer renders a *crop* of it because one 64³ brick grid cannot
/// cover 2 km at useful detail.
///
/// Generated once: rebuilding it on every renderer change costs seconds and the
/// ordered edit list is the authoritative base for live editing.
pub fn large_world() -> &'static LargeWorld {
    WORLD.get_or_init(|| LargeWorld::generate(LargeWorldParams::default()))
}

/// The compact 500 m fBM world. Generated once for the same reason as the 2 km
/// world: its ordered edit list is the viewer's editable base.
pub fn fbm_world() -> &'static FbmWorld {
    FBM_WORLD.get_or_init(|| FbmWorld::generate(FbmWorldParams::default()))
}

/// A world scene's shared description, so the viewer does not special-case each
/// generated world when picking poses, clipmap shape, or its edit base.
#[derive(Clone, Copy)]
pub struct WorldScene {
    pub edits: &'static EditList,
    pub poses: &'static [CameraPose],
    pub clipmap_base_extent: f64,
    pub clipmap_levels: u32,
    /// Finest levels that stream as independent world-aligned regions.
    ///
    /// One is enough when level-0 bricks are already large in world space. The
    /// 500 m world's 6.25 cm level-0 bricks make a whole-level L1 fallback move
    /// on every small camera step, so it regionizes L1 too and lets L2 be the
    /// fallback.
    pub stream_region_levels: u32,
    pub fly_speed: f64,
}

/// The editable ordered list for a world scene.
pub fn world_edit_list(id: SceneId) -> &'static EditList {
    world(id)
        .expect("world_edit_list is only called for world scenes")
        .edits
}

pub fn world(id: SceneId) -> Option<WorldScene> {
    match id {
        SceneId::LargeWorld => Some(WorldScene {
            edits: &large_world().edits,
            poses: &large_world().poses,
            clipmap_base_extent: sdf_core::clipmap::DEFAULT_BASE_EXTENT,
            clipmap_levels: sdf_core::clipmap::DEFAULT_LEVEL_COUNT,
            stream_region_levels: 1,
            fly_speed: 8.0,
        }),
        SceneId::FbmWorld => Some(WorldScene {
            edits: &fbm_world().edits,
            poses: &fbm_world().poses,
            clipmap_base_extent: FBM_CLIPMAP_BASE_EXTENT,
            clipmap_levels: FBM_CLIPMAP_LEVELS,
            stream_region_levels: 4,
            fly_speed: 6.0,
        }),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneId {
    Preset(Preset),
    Golden(&'static str),
    Example(&'static str),
    /// `large_world_2km`, generated rather than stored.
    LargeWorld,
    /// `fbm_world_500m`, generated rather than stored.
    FbmWorld,
}

#[derive(Clone, Copy, Debug)]
pub struct SceneEntry {
    pub id: SceneId,
    pub label: &'static str,
}

/// Flat catalog in display order: presets first, then golden scenes.
pub fn catalog() -> Vec<SceneEntry> {
    // The benchmark world goes first: it is the scene the renderer is being
    // built for, and everything else in the list is a small oracle case.
    let mut entries: Vec<SceneEntry> = vec![
        SceneEntry {
            id: SceneId::LargeWorld,
            label: "large_world_2km",
        },
        SceneEntry {
            id: SceneId::FbmWorld,
            label: "fbm_world_500m",
        },
    ];
    entries.extend(Preset::ALL.iter().map(|&preset| SceneEntry {
        id: SceneId::Preset(preset),
        label: preset.label(),
    }));
    for name in golden_names() {
        entries.push(SceneEntry {
            id: SceneId::Golden(name),
            label: name,
        });
    }
    for name in example_names() {
        entries.push(SceneEntry {
            id: SceneId::Example(name),
            label: name,
        });
    }
    entries
}

/// Example scenes (`sdf_core::example_scenes`): not golden, not baselined.
pub fn example_names() -> Vec<&'static str> {
    example_scenes().into_iter().map(|(name, _)| name).collect()
}

/// Golden scene names, without rebuilding the scenes.
pub fn golden_names() -> Vec<&'static str> {
    golden_scenes().into_iter().map(|(name, _)| name).collect()
}

impl SceneId {
    pub fn example_name(self) -> &'static str {
        match self {
            Self::Example(name) => name,
            _ => "",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            SceneId::Preset(preset) => preset.label(),
            SceneId::Golden(name) => name,
            SceneId::Example(name) => name,
            SceneId::LargeWorld => "large_world_2km",
            SceneId::FbmWorld => "fbm_world_500m",
        }
    }

    /// Whether this scene is one of the generated worlds rather than a compact
    /// preset. Worlds use the clipmap path, the committed camera poses, and the
    /// ordered edit list as their editing base.
    pub fn is_world(self) -> bool {
        matches!(self, Self::LargeWorld | Self::FbmWorld)
    }

    pub fn prefers_clipmap(self) -> bool {
        self.is_world() || self.example_name() == sdf_core::examples::CAKE_WORLD_NAME
    }
}

pub fn build(id: SceneId) -> Result<Node, String> {
    match id {
        SceneId::Preset(preset) => Ok(preset.build()),
        SceneId::Golden(name) => golden_scenes()
            .into_iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, scene)| scene)
            .ok_or_else(|| format!("unknown golden scene '{name}'")),
        SceneId::Example(name) => example_scenes()
            .into_iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, scene)| scene)
            .ok_or_else(|| format!("unknown example scene '{name}'")),
        // The product path evaluates the ordered edit list; the folded node is
        // what the current single-cascade planner and tape compiler consume.
        SceneId::LargeWorld => Ok(large_world().edits.to_node()),
        SceneId::FbmWorld => Ok(fbm_world().edits.to_node()),
    }
}

#[cfg(test)]
mod tests {
    use super::{SceneId, build, catalog, golden_names};
    use sdf_core::GOLDEN_COUNT;

    #[test]
    fn catalog_covers_presets_and_goldens() {
        let entries = catalog();
        assert_eq!(
            entries.len(),
            2 + 5 + GOLDEN_COUNT + super::example_names().len()
        );
        assert_eq!(golden_names().len(), GOLDEN_COUNT);
    }

    #[test]
    fn every_entry_builds_a_valid_scene() {
        for entry in catalog() {
            let scene = build(entry.id).unwrap_or_else(|e| panic!("{}: {e}", entry.label));
            scene
                .validate()
                .unwrap_or_else(|e| panic!("{}: {e}", entry.label));
        }
    }

    #[test]
    fn known_ids_round_trip() {
        assert!(build(SceneId::Golden("menger2")).is_ok());
        assert!(build(SceneId::Golden("does_not_exist")).is_err());
        assert!(build(SceneId::FbmWorld).is_ok());
    }

    #[test]
    fn the_fbm_world_regionizes_four_near_levels() {
        // The pinned-floor default runs a 16 m base with eight levels; L0-L3
        // publish as independent regions and L4 is the fallback.
        assert_eq!(
            super::world(SceneId::FbmWorld)
                .expect("fbm world")
                .stream_region_levels,
            4
        );
    }

    #[test]
    fn every_world_has_a_clipmap_shape_and_poses() {
        for entry in catalog() {
            if let Some(world) = super::world(entry.id) {
                assert!(!world.poses.is_empty());
                assert!(world.clipmap_base_extent > 0.0);
                assert!(world.clipmap_levels > 0);
                assert!(world.stream_region_levels > 0);
            }
        }
    }
}
