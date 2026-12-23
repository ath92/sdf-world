//! Portable core for a CSG signed-distance-field renderer.
//!
//! Phase 0 scope:
//! - editable CSG scene graph (primitives, booleans, smooth ops, transforms, finite repeat)
//! - conservative AABBs and Lipschitz bounds
//! - straight-line SSA tape compiler + f64 evaluator
//! - CPU reference sphere tracer to PPM
//!
//! The core deliberately avoids native-only APIs so it can be compiled for
//! `wasm32-unknown-unknown`. See `WEB_PORTABILITY.md` at the workspace root.

#![forbid(unsafe_code)]

pub mod animation_state;
pub mod animation_workload;
pub mod atlas;
pub mod bake;
pub mod bench;
pub mod bounds;
pub mod brickmap;
pub mod classify;
pub mod clipmap;
pub mod clipmap_stream;
pub mod deform;
pub mod detail;
pub mod dirty_region;
pub mod edit;
pub mod edit_index;
pub mod error;
pub mod examples;
pub mod fbm_world;
pub mod gbuffer;
pub mod golden;
pub mod inspection;
pub mod interval;
pub mod large_world;
pub mod material;
pub mod math;
pub mod model;
pub mod ops;
pub mod platform;
pub mod player;
pub mod presets;
pub mod primitive;
pub mod render;
pub mod revision;
pub mod sampled_field;
pub mod scene;
pub mod sculpt_document;
pub mod symmetry;
pub mod tape;
mod world_pages;

pub use atlas::{
    AtlasError, AtlasStats, RunSet, SLOT_BYTES, SlotAllocator, SlotRun, slots_for_atlas_side,
};
pub use bake::{
    ActivePolicy, BRICK_EMPTY, BRICK_SURFACE, BRICK_UNCERTAIN, BrickBake, active_edits,
    active_edits_with, active_interval, all_edits, bake_brick, bake_level, bake_level_with,
    dominance_active_edits,
};
pub use bench::{bench_scenes, ten_thousand_spheres, thousand_spheres};
pub use brickmap::{
    BRICK_CELLS, BRICK_GRID, BRICK_SAMPLES, BrickPlan, BrickProgram, BrickTree, BrickTreeNode,
    BrickmapBuild, BrickmapDomain, BrickmapError, CellPlanner, DeduplicatedPrunedTapes, EMPTY_SLOT,
    NODE_LEAF, PRUNE_MARGIN_H, TRACE_SCAN_H, TREE_BRANCH, TREE_NODE_COUNT, build_brickmap,
    build_brickmap_in_atlas, build_brickmap_in_domain, build_tree, plan_brickmap,
    plan_bricks_in_atlas, plan_bricks_in_domain, plan_bricks_only, plan_cells_in_domain,
    prune_value_exact,
};
pub use classify::{
    BLOCK_BRICKS, BoxFold, CellOut, ClassifiedCells, ClassifyWork, MID_BRICKS, classify_box,
    classify_cell, classify_cells, touches_zero,
};
pub use clipmap::{
    COMPACT_SCENE_EXTENT, Clipmap, ClipmapConfig, ClipmapError, ClipmapLevel, ClipmapPlan,
    Coverage, LevelSegment, MAX_LEVELS, atlas_capacity, fitted, focus_point,
};
pub use clipmap_stream::{
    BrickLattice, ClassifyBatch, ClassifyLevelBatch, ClassifyOutcome, ClipmapStream,
    EditWorkerReport, PublishStats, RecenterStats, StreamJob, StreamStats, StreamView,
    UNRESOLVED_SLOT,
};
pub use deform::{DEFORM_BRICK_SIZE, DEFORM_SPACING, DeformField, Warp, WarpKind};
pub use detail::{
    DetailBakeJob, DetailDelta, DetailPatch, DetailPatchState, DetailPlan, DetailRuntime,
    PendingDetail,
};
pub use edit::{Edit, EditError, EditId, EditList, EditOp};
pub use edit_index::{EditIndex, EditIndexStats, EditNode, EditRefitStats};
pub use error::{CompileError, SceneError, TapeError};
pub use examples::{example_scenes, menger_mod};
pub use fbm_world::{
    CLIPMAP_BASE_EXTENT as FBM_WORLD_CLIPMAP_BASE_EXTENT,
    CLIPMAP_LEVELS as FBM_WORLD_CLIPMAP_LEVELS, FbmWorld, FbmWorldParams,
};
pub use gbuffer::GBuffer;
pub use golden::{GOLDEN_COUNT, golden_scenes, menger_sponge};
pub use interval::Interval;
pub use large_world::{BandCounts, CameraPose, LargeWorld, LargeWorldParams, default_poses};
pub use material::{
    EDITOR_MATERIAL_PRESETS, MAX_MATERIALS, Material, MaterialBlend, MaterialError, MaterialId,
    MaterialRegion, MaterialSurface, material_at, smooth_union_weight,
};
pub use math::{Aabb, Mat4, Quat, Ray, Transform, Vec3};
pub use presets::Preset;
pub use primitive::{FBM_TERRAIN_MAX_OCTAVES, FBM_TERRAIN_RELIEF, FbmTerrain, Primitive};
pub use render::{
    Camera, Hit, Image, RenderFrame, RenderResult, RenderSettings, RenderStats, render,
    render_frame, render_frame_with_edit_list, render_frame_with_materials, trace_ray,
};
pub use revision::{
    ChangeKind, DeformationState, EditChange, EditHandle, EditSession, RevisionPrep, RevisionRef,
    RevisionScope, SceneRevision, influence, scope_for,
};
pub use scene::Node;
pub use symmetry::Symmetry;
pub use tape::{Instr, Op, Tape, compile};
