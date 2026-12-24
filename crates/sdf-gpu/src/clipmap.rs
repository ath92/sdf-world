//! Multi-level clipmap renderer (Phase 6).
//!
//! One shared R8 atlas, one pointer grid per level, one metadata array indexed
//! by global slot, and a fine-to-coarse traversal. The bake is the Phase 5
//! active-edit path: a shared per-edit tape corpus plus a per-brick list, packed
//! across levels by [`ClipmapBake`]. Rendering is field-only (lossy): the
//! trilinear R8 values are the surface, as the product path requires.
//!
//! Coordinates are **focus-relative** on the GPU. The camera and every level
//! origin are uploaded relative to [`Clipmap::focus`], so the f32 shader works
//! with numbers near the camera even when the clipmap covers ±2048 m. Returning
//! `t` (a distance) and the field value is all the caller needs; no hit point is
//! consumed in world coordinates yet.

mod incremental;

use std::collections::{BTreeMap, HashMap};
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use web_time::Instant;

use bytemuck::{Pod, Zeroable};
use sdf_core::UNRESOLVED_SLOT;
use sdf_core::brickmap::{BoxOccupancyProfile, EMPTY_SLOT};
use sdf_core::clipmap::{ClipmapLevel, ClipmapPlan, Coverage};
use sdf_core::clipmap_stream::{
    ClassifyBatch, ClipmapStream, EditWorkerReport, PlanBudget, PlanTimings, PublishStats,
    RecenterStats, StreamJob, StreamStats, StreamView,
};
use sdf_core::detail::{DetailBakeJob, DetailPlan, DetailRuntime, PendingDetail};
use sdf_core::platform::{Clock, Platform};
use sdf_core::revision::{RevisionRef, RevisionScope, SceneRevision};

use crate::gpu_timers::{GpuSpan, GpuSpanKind, GpuTimers};
use crate::hit_material;
use crate::material::{MaterialBuffer, MaterialPaletteBuffer};
use crate::sculpt_volume::selection::Selection;
use sdf_core::{Aabb, Camera, EditIndex, EditList, GBuffer, Image, Node, RenderSettings, Vec3};

use crate::brickmap::BakeParams;
use crate::clipmap_bake::{ClipmapBake, CorpusCache, EditCorpus, StreamingLimits};
use crate::{DebugView, GpuFrame, create_gbuffer_texture, create_texture};

fn default_platform() -> &'static dyn Platform {
    #[cfg(not(target_arch = "wasm32"))]
    return &sdf_platform_native::NATIVE;
    #[cfg(target_arch = "wasm32")]
    return &sdf_core::platform::SERIAL;
}

/// Maximum spacing of the sampled deformation fields in this bake corpus.
fn max_sampled_deformation_spacing(list: &EditList) -> f32 {
    if !list.has_deformation() {
        return 0.0;
    }
    list.edits()
        .iter()
        .filter_map(|edit| match &edit.node {
            Node::Deform { field, .. } if field.bricks().next().is_some() => {
                Some(field.spacing() as f32)
            }
            _ => None,
        })
        .fold(0.0, f32::max)
}

const ATLAS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
const MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
/// Bricks per axis in one occupancy-summary cell.
const OCCUPANCY_BLOCK: usize = 4;
const TRACE_WORKGROUP: (u32, u32) = (8, 8);
// A bit for each cell in the two fine 64³ maps. Multiple rays can request
// the same cell without growing the readback.
const FEEDBACK_WORDS: usize = 2 * 64 * 64 * 64 / 32;
const FEEDBACK_BYTES: u64 = (FEEDBACK_WORDS * size_of::<u32>()) as u64;
/// Bricks a streaming bake submits in one dispatch. The job buffer is sized for
/// this; larger frames split at a level boundary.
const STREAM_JOBS: usize = 8192;
/// Dirty cells a pure edit may plan in one interactive step, before the edit
/// deadline. The camera streaming budget stays at its own smaller value so
/// sculpting does not wait four or more frames for every preview.
const EDIT_PLAN_CELLS: usize = 8192;

/// Dirty cells to offer the planner in one step. A pure foreground edit gets
/// its own cap (still bounded by the cooperative edit deadline); camera work
/// and the between-frame extra step keep the smaller streaming budget.
fn edit_step_cells(
    max_bricks: usize,
    edit_cells: usize,
    interactive: bool,
    between_frames: bool,
    timed_edit: bool,
    camera_work: bool,
) -> usize {
    if interactive && !between_frames && timed_edit && !camera_work {
        max_bricks.max(edit_cells)
    } else {
        max_bricks
    }
}
/// Reference words a streaming bake can hold at once. A brick costs two words
/// per active edit; the worst measured coarse brick has 231 active edits, so a
/// 8192-brick batch needs under 4 Mi words.
const STREAM_REFS: usize = 4 << 20;
/// Fine-patch bakes a streaming frame submits at once.
const STREAM_DETAIL_JOBS: usize = 4096;
/// Bound the scratch space used to copy between slots of one brick atlas.
const ALIAS_COPY_BRICKS: usize = 64;

/// A revision-bound streaming bake corpus and its bindings.
///
/// The atlas, level descriptors, and trace pipeline are untouched: only the
/// instruction/constant/info buffers and the bake bind groups change, so a
/// grown edit corpus does not rebuild the renderer.
struct StreamBake {
    instrs: wgpu::Buffer,
    /// Kept alive with the bind groups that reference them.
    _consts: wgpu::Buffer,
    _info: wgpu::Buffer,
    /// One bind group per clipmap level.
    bind_groups: Vec<wgpu::BindGroup>,
    /// Bind group for fine-patch job batches.
    detail_bind_group: wgpu::BindGroup,
    /// First instruction word of the reference arena.
    ref_base_words: usize,
    /// Per-slot info count before the per-edit records (zero for streaming).
    info_slots: usize,
    /// Per-edit fold words, indexed by edit id.
    opk: Vec<u32>,
    /// CPU-side corpus retained for the GPU classifier's edit table.
    corpus: EditCorpus,
    deformation_spacing: f32,
    revision: u64,
    revision_identity: RevisionRef,
}

struct PendingClassification {
    batch: ClassifyBatch,
    readback: crate::classify::ClassifyReadback,
    submission: ClassifierSubmission,
}

/// A pending readback of exact per-brick sample extrema from the bake.
struct SampleBoundsReadback {
    buffer: wgpu::Buffer,
    entries: Vec<(u32, u64)>,
    ready: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

struct PendingPageFeedback {
    buffer: wgpu::Buffer,
    ready: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    eye: Vec3,
    forward: Vec3,
    origins: [[i64; 3]; 2],
}

const LOD_FADE_FRAMES: u32 = 8;
// Keep promotion ages long enough to tell which ancestor was present when a
// younger fade began, even after that ancestor has finished its own handoff.
const LOD_FADE_TAG_FRAMES: u32 = 2 * LOD_FADE_FRAMES - 1;

struct LodFade {
    remaining: HashMap<u32, u32>,
    /// Eight 4-bit slot weights per word, uploaded only during a handoff.
    packed: Vec<u32>,
}

impl LodFade {
    fn is_active(&self) -> bool {
        self.remaining.values().any(|&left| left >= LOD_FADE_FRAMES)
    }

    fn advance(&mut self) -> bool {
        if self.remaining.is_empty() {
            return false;
        }
        self.packed.fill(0);
        let mut active = false;
        self.remaining.retain(|&slot, left| {
            self.packed[slot as usize / 8] |= *left << ((slot % 8) * 4);
            active |= *left > LOD_FADE_FRAMES;
            *left -= 1;
            *left > 0
        });
        active
    }
}

pub const MAX_SPHERE_ACTORS: usize = 16;

/// An independently rendered sphere, in world coordinates. Slice order is
/// the actor's stable index for the duration of a render.
#[derive(Clone, Copy, Debug)]
pub struct SphereActor {
    pub center: Vec3,
    pub radius: f64,
}

impl SphereActor {
    /// First positive surface hit, including the exit for an inside ray.
    pub fn intersect(self, ray: &sdf_core::Ray) -> Option<f64> {
        let offset = ray.origin - self.center;
        let along = -offset.dot(ray.dir);
        let radial = offset + ray.dir * along;
        let discriminant = self.radius * self.radius - radial.length_squared();
        if discriminant < 0.0 {
            return None;
        }
        let half = discriminant.sqrt();
        [along - half, along + half].into_iter().find(|&t| t > 1e-4)
    }
}

#[derive(Default)]
struct TraceOptions<'a> {
    skip_counter_writes: bool,
    record_primary_hits: bool,
    unblended_capture: bool,
    presentation_extent: Option<(u32, u32)>,
    pipe: Option<(sdf_core::player::CutPipe, Aabb)>,
    actors: &'a [SphereActor],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ClipTraceParams {
    eye: [f32; 4],
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    light: [f32; 4],
    /// `[width, height, debug, max steps]`.
    resolution: [u32; 4],
    /// `[tan(fov/2), aspect, epsilon, max distance]`.
    misc: [f32; 4],
    /// `[atlas side, atlas bricks per axis, level count, 0]`.
    atlas_info: [u32; 4],
    /// `[step scale, 0, 0, 0]`.
    step_scale: [f32; 4],
    /// World-space origin, followed by the first traversed clipmap level.
    focus: [f32; 4],
    detail: [f32; 4],
    /// Latest brick publication, fade table offset and duration, moving level count.
    debug_info: [u32; 4],
    /// `[shadows enabled, max distance, bias scale, coarse fade voxel]`.
    shadow: [f32; 4],
    pipe_grid: [f32; 4],
    pipe: crate::CutPipeUniform,
    actors: [[f32; 4]; MAX_SPHERE_ACTORS],
    studio_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuLevelDesc {
    /// Origin xyz relative to the focus, then the level extent.
    origin_extent: [f32; 4],
    /// Cell size, voxel `h`, brick size, unused.
    cell: [f32; 4],
    /// Map z offset, level index, grid, unused.
    info: [u32; 4],
}

impl GpuLevelDesc {
    fn new(level: &ClipmapLevel, focus: Vec3) -> Self {
        let origin = level.origin() - focus;
        Self {
            origin_extent: [
                origin.x as f32,
                origin.y as f32,
                origin.z as f32,
                level.extent() as f32,
            ],
            cell: [
                level.brick_size() as f32,
                level.cell_size() as f32,
                level.brick_size() as f32,
                0.0,
            ],
            info: [level.level() * level.grid(), level.level(), level.grid(), 0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuBrickMeta {
    aabb_min: [f32; 3],
    scale: f32,
    aabb_max: [f32; 3],
    flags: u32,
    sample_min: f32,
    sample_max: f32,
    normal_min: f32,
    normal_max: f32,
}

/// Stackless BVH: internal nodes have dims.x == 0; escape skips a subtree.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct DetailNode {
    min: [f32; 3],
    escape: u32,
    max: [f32; 3],
    map: u32,
    dims: [u32; 4],
}

fn detail_buffers(
    plan: &DetailPlan,
    retained: Option<&[u32]>,
    slot_base: u32,
) -> (Vec<DetailNode>, Vec<u32>) {
    let mut leaves = Vec::new();
    let mut offset = 0usize;
    for patch in &plan.patches {
        let bounds = patch.bounds(plan.brick_size);
        leaves.push(DetailNode {
            min: bounds.min.as_vec3().to_array(),
            max: bounds.max.as_vec3().to_array(),
            escape: 0,
            map: offset as u32,
            dims: [patch.dims[0], patch.dims[1], patch.dims[2], 0],
        });
        offset += patch.dims[0] as usize * patch.dims[1] as usize * patch.dims[2] as usize;
    }
    let maps: Vec<u32> = match retained {
        Some(map) => map.to_vec(),
        None => plan
            .patches
            .iter()
            .flat_map(|patch| {
                patch.cells.iter().map(|&slot| {
                    if slot == EMPTY_SLOT {
                        slot
                    } else {
                        slot + slot_base
                    }
                })
            })
            .collect(),
    };
    debug_assert_eq!(maps.len(), offset);
    fn emit(leaves: &mut [DetailNode], nodes: &mut Vec<DetailNode>) {
        if leaves.is_empty() {
            return;
        }
        let at = nodes.len();
        let mut node = leaves[0];
        for leaf in leaves.iter().skip(1) {
            for axis in 0..3 {
                node.min[axis] = node.min[axis].min(leaf.min[axis]);
                node.max[axis] = node.max[axis].max(leaf.max[axis]);
            }
        }
        nodes.push(node);
        if leaves.len() > 1 {
            nodes[at].dims = [0; 4];
            let axis = (0..3)
                .max_by(|&a, &b| {
                    (node.max[a] - node.min[a]).total_cmp(&(node.max[b] - node.min[b]))
                })
                .unwrap();
            leaves.sort_by(|a, b| {
                (a.min[axis] + a.max[axis]).total_cmp(&(b.min[axis] + b.max[axis]))
            });
            let mid = leaves.len() / 2;
            let (a, b) = leaves.split_at_mut(mid);
            emit(a, nodes);
            emit(b, nodes);
        }
        nodes[at].escape = nodes.len() as u32;
    }
    let mut nodes = Vec::new();
    emit(&mut leaves, &mut nodes);
    (nodes, maps)
}

/// Sampling policy for a transient model region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelPreviewQuality {
    /// Spend at most this many samples, subject to the minimum tile size.
    Interactive(u32),
    /// Show a bounded first pass, then call advance_model_preview each
    /// available frame to finish the screen-space target in a spare tile.
    Progressive,
}

/// Render configuration for the clipmap backend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipmapRenderConfig {
    pub width: u32,
    pub height: u32,
    /// Cubic R8 atlas side in texels. Must be a multiple of 8, so `side/8` is
    /// the brick count per axis.
    pub atlas_side: u32,
    /// `1 / 1.1 * Lipschitz scale` style safety factor handed to the marcher.
    pub step_scale: f32,
    /// Where the hit normal comes from.
    pub normals: ClipmapNormalSource,
}

/// Spatial sampling density for baked material channels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClipmapMaterialSampling {
    /// Four samples per brick axis.
    #[default]
    Reduced,
    /// Eight samples per brick axis, aligned with the geometry samples.
    Geometry,
    /// Evaluate the published CSG material at the ray hit.
    Hit,
}

impl ClipmapMaterialSampling {
    fn samples(self) -> u32 {
        match self {
            Self::Reduced => 4,
            Self::Geometry => 8,
            Self::Hit => 0,
        }
    }
}

/// World-anchored fine detail kept resident at a minimum quality.
///
/// The renderer plans one fine patch set over the scene's detail regions and
/// treats it as a floor: moving levels draw closer than `start`, the patches
/// take over beyond it, and `blend` metres of handoff mix the two. A `brick` of
/// 5 m stores samples every 0.71 m.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PinnedDetail {
    /// Brick size in metres; the field sample spacing is `brick / 7`.
    pub brick: f64,
    /// Primary-ray distance up to which the moving stack is used, in metres.
    pub start: f64,
    /// Width of the blended handoff into the pinned field, in metres.
    pub blend: f64,
}

impl Default for PinnedDetail {
    fn default() -> Self {
        Self {
            brick: 5.0,
            start: 256.0,
            blend: 24.0,
        }
    }
}

/// Hit-normal reconstruction for the clipmap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClipmapNormalSource {
    /// Analytic gradient of the R8 trilinear field: bilinear blend of the hit
    /// cell's forward differences. The default: no second atlas, so the
    /// footprint stays near 300 MB instead of ~810 MB, and it works on
    /// backends without 3D storage textures. Its forward-difference bias
    /// flattens coarse levels into one quad per voxel; select [`Self::Atlas`]
    /// when smooth coarse shading matters more than the extra memory.
    #[default]
    Field,
    /// Baked per-corner normal atlas, trilinearly blended at the hit. Costs a
    /// second atlas (`4 * atlas_side^3` bytes) and eight texture loads on the
    /// hit, and removes the forward-difference bias that flattens coarse LODs.
    /// Opt in with `SDF_CLIPMAP_NORMALS=atlas`; on the 24 GB reference the
    /// extra 512 MiB still fits the 1.5 GB acceleration budget.
    Atlas,
}

impl ClipmapNormalSource {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "field" | "gradient" => Some(Self::Field),
            "atlas" | "baked" | "corner" => Some(Self::Atlas),
            _ => None,
        }
    }

    pub fn short(self) -> &'static str {
        match self {
            Self::Field => "field",
            Self::Atlas => "atlas",
        }
    }

    /// Extra atlas bytes this source reserves (zero for the field path).
    pub fn atlas_bytes(self, atlas_side: u32) -> u64 {
        match self {
            Self::Field => 0,
            // Rgba8Unorm is the only 3D-storage-capable format this pipeline can
            // write from the bake, so three bytes carry a unit normal and one
            // is padding.
            Self::Atlas => u64::from(atlas_side).pow(3) * 4,
        }
    }
}

impl Default for ClipmapRenderConfig {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            atlas_side: 512,
            step_scale: 1.0,
            normals: ClipmapNormalSource::default(),
        }
    }
}

/// Largest cubic R8 atlas side that fits the adapter's 3D-texture limit.
///
/// The atlas side must stay divisible by 8 so one slot is one brick. Returns
/// `None` when the adapter cannot hold even the smallest valid atlas.
pub fn atlas_side_for_limits(limits: &wgpu::Limits, requested: u32) -> Option<u32> {
    let max = limits.max_texture_dimension_3d.min(requested);
    let side = (max / 8) * 8;
    (side >= 8).then_some(side)
}

fn atlas_row_pitch(side: u32) -> u32 {
    side.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
}

impl ClipmapRenderConfig {
    /// Slots the configured atlas holds.
    pub fn atlas_capacity(&self) -> usize {
        let per_axis = (self.atlas_side / 8) as usize;
        per_axis * per_axis * per_axis
    }
}

/// Opt-in hard sun shadows.
///
/// One visibility ray is cast from each primary hit toward the directional sun.
/// The ray is capped at `distance` and skipped on levels whose voxel is larger
/// than `fade_voxel`, where the field cannot represent a reliable shadow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowSettings {
    pub enabled: bool,
    pub distance: f32,
    pub bias: f32,
    pub fade_voxel: f32,
}

impl Default for ShadowSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            distance: 200.0,
            bias: 0.5,
            fade_voxel: 1.0,
        }
    }
}

impl ShadowSettings {
    /// Read the opt-in switches from the process environment.
    ///
    /// `SDF_SHADOWS=1` enables the pass; the defaults are deliberately
    /// conservative so an unset environment keeps the old image.
    pub fn from_env() -> Self {
        fn f32_env(name: &str, default: f32) -> f32 {
            std::env::var(name)
                .ok()
                .and_then(|value| value.parse::<f32>().ok())
                .filter(|value| value.is_finite())
                .unwrap_or(default)
        }

        let enabled = std::env::var("SDF_SHADOWS")
            .map(|value| matches!(value.as_str(), "1" | "true" | "on" | "yes"))
            .unwrap_or(false);
        Self {
            enabled,
            distance: f32_env("SDF_SHADOW_DISTANCE", 200.0).max(1.0),
            bias: f32_env("SDF_SHADOW_BIAS", 0.5).max(0.0),
            fade_voxel: f32_env("SDF_SHADOW_FADE_H", 1.0).max(0.0),
        }
    }
}

/// Build and frame counters for the clipmap.
#[derive(Clone, Debug, Default)]
pub struct ClipmapStats {
    pub levels: usize,
    pub detail_slots: usize,
    pub detail_patches: usize,
    /// Bricks per level, in level order.
    pub level_slots: Vec<usize>,
    pub total_slots: usize,
    pub atlas_capacity: usize,
    pub atlas_bytes: u64,
    /// The optional per-corner normal atlas (zero when the field gradient
    /// supplies the normal).
    pub normal_atlas_bytes: u64,
    /// The optional per-brick material atlas (zero until materials are present).
    pub material_atlas_bytes: u64,
    /// True when this renderer currently samples a material atlas.
    pub materials: bool,
    /// Which hit-normal source this renderer was built with.
    pub normals: ClipmapNormalSource,
    /// The packed R8 staging buffer used by the bake (transient per build, but
    /// it lives for the renderer's lifetime, so it is counted in memory).
    pub staging_bytes: u64,
    pub plan_ms: f64,
    pub bake_ms: f64,
    /// Startup persistent GPU allocation estimate; excludes transient overlap.
    pub persistent_bytes: u64,
    /// Current revision corpus GPU buffers (additional to startup resources).
    pub stream_corpus_gpu_bytes: u64,
    /// CPU compiled-tape cache allocation estimate, including retained capacity.
    pub corpus_cache_cpu_bytes: u64,
    pub corpus_cache_entries: usize,
    /// Distinct edits packed into the shared bake corpus.
    pub edits: usize,
    /// Edits referenced by at least one brick.
    pub referenced_edits: usize,
    /// Bricks the shadow classifier compared against the CPU plan.
    pub classify_jobs: u64,
    /// CPU-planned bricks the shadow classifier called empty (must stay zero).
    pub classify_false_negatives: u64,
    /// Active edits the CPU kept that the shadow classifier dropped.
    pub classify_lost_edits: u64,
}

impl ClipmapStats {
    pub fn occupancy(&self) -> f64 {
        if self.atlas_capacity == 0 {
            0.0
        } else {
            self.total_slots as f64 / self.atlas_capacity as f64
        }
    }
}

/// Work one [`ClipmapRenderer::stream_step`] performed.
#[derive(Clone, Debug, Default)]
pub struct StreamStep {
    pub started: Option<RecenterStats>,
    pub planned: usize,
    pub baked: usize,
    pub published: Option<PublishStats>,
    pub pending: usize,
    pub atlas_in_use: usize,
    /// Camera coverage still needs work after this step, even after a skip.
    pub camera_pending: bool,
    pub stream: StreamStats,
    pub recenter_ms: f64,
    /// Host planning time before level bake submission.
    pub plan_ms: f64,
    /// Host encoding and submission time for the level bakes.
    pub bake_ms: f64,
    pub plan_timings: Option<PlanTimings>,
    pub plan_budget_ms: f64,
    /// Number of host planner calls and the net decrease in pending cells.
    pub plan_calls: usize,
    pub plan_cells_resolved: usize,
    pub plan_deadline_reached: bool,
    /// Admission corpus preparation.
    pub corpus_ms: f64,
    /// Fine-patch preparation and bake submission.
    pub detail_ms: f64,
    pub detail_prepare_ms: f64,
    pub detail_bake_ms: f64,
    /// Host-side publication: pointer/occupancy uploads, detail deltas, and
    /// descriptor refresh. Excludes the bake and the trace.
    pub publish_ms: f64,
    /// A classifier batch submitted during this step.
    pub classifier_submitted: Option<ClassifierSubmission>,
    /// A classifier readback collected during this step.
    pub classifier_completed: Option<ClassifierCompletion>,
    /// The classifier map was still outstanding after this step.
    pub classifier_waiting: bool,
    /// Distance from the camera eye to the published stack focus after this step.
    pub focus_lag: f64,
    /// Desired focus before the stream applies its recenter limits.
    pub requested_focus: Vec3,
    /// Fine patch bakes submitted by this step and still queued.
    pub detail_baked: usize,
    pub detail_remaining: usize,
    /// Published scene revision after this step.
    pub revision: u64,
    /// Edit revision worked on by this step, including one published in it.
    pub active_edit_revision: Option<u64>,
    /// Revisions waiting behind the in-flight transaction.
    pub queued_revisions: usize,
    /// A transaction is still staged, even if it currently has no visible
    /// bricks or fine-patch jobs left to report.
    pub pending_work: bool,
    /// An edit revision was refused; the published stack is still rendering.
    pub failed: Option<String>,
    /// Bricks baked by this step, split by level for cost attribution.
    pub bake_levels: Vec<LevelBakeStats>,
    /// A CPU edit-planning worker finished during this step.
    pub edit_worker: Option<EditWorkerReport>,
}

/// Host-side timestamp and size for a submitted classifier batch.
#[derive(Clone, Copy, Debug)]
pub struct ClassifierSubmission {
    pub submitted_at: Instant,
    pub candidates: usize,
}

/// A completed classifier batch observed by the streaming thread.
#[derive(Clone, Copy, Debug)]
pub struct ClassifierCompletion {
    pub submission: ClassifierSubmission,
    /// Host observation after mapping and decoding. GPU completion may be earlier.
    pub observed_at: Instant,
}

/// The clipmap level and atlas slot that supplied a primary surface hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrimaryHit {
    pub level: u32,
    pub slot: u32,
}

/// Work this step baked on one level (the fixed fallback is a level too).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LevelBakeStats {
    pub level: u32,
    pub bricks: usize,
    /// References actually evaluated by the shader.
    pub active_refs: usize,
    /// References skipped by resuming an exact cached fold.
    pub reused_refs: usize,
    /// Bricks that only replay references at changed deformation samples.
    pub partial_bricks: usize,
    pub chunks: usize,
    /// Bricks copied from a coincident-lattice slot instead of baked.
    pub copied: usize,
    pub host_submit_us: u64,
}

/// Per-frame clipmap traversal counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClipmapCounters {
    pub pixels: u64,
    /// Bricks whose AABB a ray entered.
    pub bricks: u64,
    /// Level segments a ray entered (one per level, two when a ring shell splits).
    pub segments: u64,
    /// End-of-march field coverage scans.
    pub coverage_scans: u64,
}

impl ClipmapCounters {
    pub fn bricks_per_ray(&self) -> f64 {
        self.bricks as f64 / self.pixels.max(1) as f64
    }

    pub fn segments_per_ray(&self) -> f64 {
        self.segments as f64 / self.pixels.max(1) as f64
    }

    pub fn coverage_scans_per_ray(&self) -> f64 {
        self.coverage_scans as f64 / self.pixels.max(1) as f64
    }
}

/// Logical traversal work captured by a separately specialized profiling pass.
#[derive(Clone, Copy, Debug)]
pub struct ClipmapTraceWork {
    pub level_dda_iterations: u64,
    pub detail_dda_iterations: u64,
    pub march_field_samples: u64,
    pub grazing_field_samples: u64,
}

/// A multi-level clipmap renderer.
/// Whether the streaming path classifies on the GPU, shadows it, or stays on
/// the CPU planner (`docs/gpu-brick-classification.md` §6.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassifyMode {
    /// CPU planner, unchanged. The default until the sprint gate passes.
    Off,
    /// GPU classifier plans, bakes, and publishes.
    On,
    /// Both run: the CPU publishes, the GPU result is compared and counted.
    Shadow,
}

impl ClassifyMode {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "off" | "0" | "false" => Some(Self::Off),
            "on" | "1" | "true" => Some(Self::On),
            "shadow" => Some(Self::Shadow),
            _ => None,
        }
    }

    /// Reads `SDF_GPU_CLASSIFY`, defaulting to `off`.
    pub fn from_env() -> Self {
        std::env::var("SDF_GPU_CLASSIFY")
            .ok()
            .as_deref()
            .and_then(Self::from_name)
            .unwrap_or(Self::Off)
    }
}

/// Display-only snapshot for an accepted model transform. Never used as
/// input to a later gesture or as the source of a new selection bake.
pub struct CommittedPreview {
    cache: Selection,
    rebuilt: bool,
}

// Keep the old world and its restoration map paired while the next
// revision and its selection atlas are being prepared independently.
struct SelectionHandoff {
    target: RevisionRef,
    release: Option<CommittedPreview>,
    skip_wait: bool,
    reuse_all: bool,
    ordered_footprint: Option<Aabb>,
    next: Option<Selection>,
    waiting_since: Option<Instant>,
}

pub struct ClipmapRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bake_pipeline: wgpu::ComputePipeline,
    /// Mode-4 bake: reads the classifier's GPU-written jobs and references.
    bake_gpu_pipeline: wgpu::ComputePipeline,
    bake_gpu_layout: wgpu::BindGroupLayout,
    bake_gpu_bind_groups: Option<Vec<wgpu::BindGroup>>,
    trace_layout: wgpu::BindGroupLayout,
    trace_pipeline: OnceLock<wgpu::ComputePipeline>,
    presentation_pipeline: OnceLock<wgpu::ComputePipeline>,
    actor_presentation_pipeline: OnceLock<wgpu::ComputePipeline>,
    presentation_aspect: f64,
    bake_layout: wgpu::BindGroupLayout,
    bake_bind_groups: Vec<wgpu::BindGroup>,
    trace_bind_group: wgpu::BindGroup,
    surfaces: crate::sculpt_volume::surface::Cache,
    part_warps: Option<crate::sculpt_volume::part_cache::Warps>,
    part_texture: Option<crate::sculpt_volume::part_cache::WarpTexture>,
    part_bricks: Option<crate::sculpt_volume::part_cache::Bricks>,
    pending_part_bricks: Option<crate::sculpt_volume::part_cache::Bricks>,
    sculpt_volume: Option<crate::sculpt_volume::SculptVolume>,
    selection: Option<Selection>,
    committed_preview: Option<CommittedPreview>,
    selection_handoff: Option<SelectionHandoff>,
    bake_params: Vec<wgpu::Buffer>,
    trace_params: wgpu::Buffer,
    pipe_field: crate::dense::CutPipeField,
    materials: MaterialBuffer,
    material_palette: MaterialPaletteBuffer,
    /// True once the material atlas holds this scene's material samples.
    material_enabled: bool,
    material_samples: u32,
    hit_material_sampling: bool,
    hit_materials: wgpu::Buffer,
    /// Per-brick material samples. RGB = sRGB coverage-weighted albedo sum,
    /// A = coverage; the second texture holds metalness/roughness/opacity sums.
    material_a: wgpu::Texture,
    material_a_view: wgpu::TextureView,
    material_b: wgpu::Texture,
    material_b_view: wgpu::TextureView,
    _cells: Vec<wgpu::Buffer>,
    _instrs: wgpu::Buffer,
    _consts: wgpu::Buffer,
    _info: wgpu::Buffer,
    /// First word of the streaming reference arena in `_instrs` (past the
    /// baked edit tapes).
    stream_ref_base: usize,
    _levels: wgpu::Buffer,
    meta: wgpu::Buffer,
    brick_update_buffer: wgpu::Buffer,
    brick_updates: Vec<u32>,
    brick_update_number: u32,
    brick_updates_dirty: AtomicBool,
    lod_fade: Option<Mutex<LodFade>>,
    atlas: wgpu::Texture,
    atlas_staging: wgpu::Buffer,
    alias_copy_scratch: Option<wgpu::Buffer>,
    /// Per-corner normals written by the bake; a 1³ view unless
    /// [`ClipmapNormalSource::Atlas`] is selected.
    normal_atlas: wgpu::Texture,
    normal_atlas_view: wgpu::TextureView,
    /// True when the trace blends the normal atlas instead of the field
    /// gradient. Mirrors `stats.normals`.
    normal_atlas_enabled: bool,
    initial_deformation_spacing: f32,
    _maps: wgpu::Texture,
    /// 4³-block occupancy summary per level, used by the tracer's DDA.
    occupancy: wgpu::Texture,
    macro_occupancy: bool,
    counters_texture: wgpu::Texture,
    output_texture: wgpu::Texture,
    output_view: wgpu::TextureView,
    depth_texture: wgpu::Texture,
    normal_texture: wgpu::Texture,
    plan: ClipmapPlan,
    /// Per-edit fold words for streaming jobs, in edit-id order.
    edit_opk: Vec<u32>,
    /// Offset of the per-edit tape info in `_info` (the full build's slot count).
    info_slots: usize,
    /// Forward focus bias as a fraction of level 0's extent. `0` centres the
    /// stack on the eye.
    focus_bias: f64,
    /// Optional world-space focus supplied by a bounded sculpt workspace.
    stream_focus: Option<Vec3>,
    /// Start traversal at the parent while the finest regional level is held.
    skip_finest_levels: u32,
    /// Render the backdrop as a neutral studio sweep instead of daylight sky.
    studio_background: bool,
    studio_color: [f32; 4],
    /// Soft CPU planning slice; preparation, bake, and publication are separate.
    stream_plan_budget_ms: f64,
    /// Dirty cells a pure edit may plan in one interactive step. Camera
    /// streaming keeps its own, smaller cell budget.
    stream_edit_cells: usize,
    /// Copy coincident-lattice bricks instead of baking them twice.
    edit_alias_coincident: bool,
    /// Threads the edit-planning worker may use; `0` picks from the machine.
    edit_worker_threads: usize,
    measure_plan_timings: bool,
    profile_box_occupancy: bool,
    camera_work_budget_ms: Option<f64>,
    teleport_plan_budget_ms: f64,
    /// Set for a renderer built by [`Self::new_streaming`].
    stream: Option<ClipmapStream>,
    /// Revision-bound corpus and bind groups; `None` for the static build.
    stream_bake: Option<StreamBake>,
    incremental_enabled: bool,
    incremental: Option<incremental::Cache>,
    /// Compiled edit tapes reused across revisions.
    corpus_cache: CorpusCache,
    /// GPU brick classifier, present when [`ClassifyMode`] is not `Off`.
    classifier: Option<crate::classify::Classifier>,
    pending_classification: Option<PendingClassification>,
    /// Exact sample extrema readback for later dominance proofs.
    estimate_geometry: bool,
    initial_estimate_polls: u8,
    sample_bounds_pending: Option<SampleBoundsReadback>,
    sample_bounds_queue: BTreeMap<u32, u64>,
    /// Existing published slots have been queued for sample-bound readback
    /// once a deformation field is present.
    sample_bounds_seeded: bool,
    render_first_streaming: bool,
    deferred_classifier_budget: Option<usize>,
    deferred_classifier_error: Option<String>,
    background_candidate_cap: AtomicUsize,
    page_feedback: wgpu::Buffer,
    pending_page_feedback: Mutex<Option<PendingPageFeedback>>,
    feedback_frame: AtomicUsize,
    previous_stream_view: Option<(Instant, Vec3, Vec3)>,
    classify_mode: ClassifyMode,
    /// Candidate cap per classifier submission (`SDF_GPU_CLASSIFY_CAP`).
    classify_cap: usize,
    /// The revision the published stack bakes against.
    revision: Option<RevisionRef>,
    /// Retained fine-patch layout and map state (streaming refined mode).
    detail: Option<DetailRuntime>,
    /// Retained fine-patch map buffer, grown in place by edits.
    detail_map_buffer: wgpu::Buffer,
    /// Retained fine-patch tree buffer, needed to rebuild the trace bindings.
    detail_tree: wgpu::Buffer,
    detail_cells: wgpu::Buffer,
    detail_params: wgpu::Buffer,
    /// Fine-patch work staged for the in-flight transaction.
    pending_detail: Option<PendingDetail>,
    detail_cursor: usize,
    detail_revision: u64,
    /// When the in-flight recenter started, for latency diagnostics.
    stream_update_started: Option<Instant>,
    /// Opt-in GPU timestamp pool (`SDF_GPU_TIMESTAMPS`).
    timers: Option<Mutex<GpuTimers>>,
    atlas_side: u32,
    width: u32,
    height: u32,
    step_scale: f32,
    camera_fill: f32,
    shadows: ShadowSettings,
    stats: ClipmapStats,
    detail_brick: f64,
    detail_nodes: usize,
    detail_slots: usize,
    /// Floor mode for the fine patches; `None` keeps them purely near-field.
    pinned: Option<PinnedDetail>,
    bake_cells_repurposed: bool,
}

impl ClipmapRenderer {
    /// Build the CPU-side structure and GPU resources; call [`Self::build`] to
    /// bake. Planning is the caller's job (`ClipmapPlan::plan`) so it can be
    /// timed separately and reused by the viewer.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        list: &EditList,
        index: &EditIndex,
        plan: ClipmapPlan,
        config: ClipmapRenderConfig,
    ) -> Result<Self, String> {
        Self::new_inner(
            device,
            queue,
            list,
            index,
            plan,
            config,
            &DetailPlan::default(),
            None,
            None,
            ClipmapMaterialSampling::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        list: &EditList,
        index: &EditIndex,
        plan: ClipmapPlan,
        config: ClipmapRenderConfig,
        detail: &DetailPlan,
        detail_map: Option<&[u32]>,
        pinned: Option<PinnedDetail>,
        material_sampling: ClipmapMaterialSampling,
    ) -> Result<Self, String> {
        if config.width == 0 || config.height == 0 {
            return Err("clipmap output size must be non-zero".to_string());
        }
        if config.atlas_side == 0 || config.atlas_side % 8 != 0 {
            return Err("clipmap atlas side must be a non-zero multiple of 8".to_string());
        }
        if plan.total_slots + detail.slots > config.atlas_capacity() {
            return Err(format!(
                "clipmap plan needs {} slots, the {}^3 atlas holds {}",
                plan.total_slots,
                config.atlas_side,
                config.atlas_capacity()
            ));
        }
        if plan.levels.len() != plan.clipmap.levels().len() {
            return Err("clipmap plan and clipmap level counts disagree".to_string());
        }
        list.validate_materials()
            .map_err(|error| format!("scene materials: {error}"))?;

        let bake = ClipmapBake::build(list, index, &plan)?;
        let binding_limit = u64::from(device.limits().max_storage_buffer_binding_size);
        for (name, bytes) in [
            (
                "instructions",
                (bake.instrs.len() * size_of::<u32>()) as u64,
            ),
            ("constants", (bake.consts.len() * size_of::<f32>()) as u64),
            (
                "tape info",
                (bake.info.len() * size_of::<crate::GpuTapeInfo>()) as u64,
            ),
        ] {
            if bytes > binding_limit {
                return Err(format!(
                    "clipmap {name} buffer needs {bytes} bytes, the device allows {binding_limit}                      per storage binding; reduce the scene or split the corpus"
                ));
            }
        }
        let level_count = plan.levels.len() as u32;
        if level_count == 0 {
            return Err("clipmap must have at least one level".to_string());
        }
        let atlas_width = config.atlas_side;
        let atlas_bytes = u64::from(atlas_width).pow(3);
        let staging_bytes = u64::from(atlas_row_pitch(atlas_width)) * u64::from(atlas_width).pow(2);
        let normal_atlas_enabled = config.normals == ClipmapNormalSource::Atlas;
        let normal_atlas_bytes = config.normals.atlas_bytes(atlas_width);
        let focus = plan.clipmap.focus();

        // --- shaders -----------------------------------------------------
        let bake_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf-clipmap-bake"),
            source: wgpu::ShaderSource::Wgsl(bake_shader_source().into()),
        });
        let bake_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf-clipmap-bake-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(10, true),
                storage_entry(11, true),
                storage_entry(12, true),
                storage_texture_entry_3d(13, wgpu::TextureFormat::Rgba8Unorm),
                storage_texture_entry_3d(17, wgpu::TextureFormat::Rgba8Unorm),
                storage_texture_entry_3d(18, wgpu::TextureFormat::Rgba8Unorm),
                MaterialPaletteBuffer::layout_entry(),
            ],
        });
        let trace_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf-clipmap-trace-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                sampled_texture_entry_3d_uint(2),
                sampled_texture_entry_3d(3, true),
                storage_entry(4, true),
                storage_texture_entry_2d(5, wgpu::TextureFormat::Rgba8Unorm),
                storage_texture_entry_2d(6, wgpu::TextureFormat::Rgba32Float),
                storage_texture_entry_2d(7, wgpu::TextureFormat::Rgba32Float),
                storage_texture_entry_2d(8, wgpu::TextureFormat::Rgba32Uint),
                sampled_texture_entry_3d_uint(9),
                storage_entry(10, true),
                storage_entry(11, true),
                sampled_texture_entry_3d(12, true),
                storage_entry(13, true),
                storage_entry(14, false),
                MaterialBuffer::layout_entry(),
                sampled_texture_entry_3d(16, false),
                sampled_texture_entry_3d(17, true),
                sampled_texture_entry_3d(18, true),
                storage_entry(hit_material::BINDING, true),
            ],
        });
        let bake_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sdf-clipmap-bake-pipeline"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("sdf-clipmap-bake-pipeline-layout"),
                    bind_group_layouts: &[&bake_layout],
                    push_constant_ranges: &[],
                }),
            ),
            module: &bake_module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bake_gpu_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf-clipmap-bake-gpu-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(10, true),
                storage_entry(11, true),
                storage_entry(12, true),
                storage_texture_entry_3d(13, wgpu::TextureFormat::Rgba8Unorm),
                storage_entry(14, true),
                storage_entry(15, true),
                storage_texture_entry_3d(17, wgpu::TextureFormat::Rgba8Unorm),
                storage_texture_entry_3d(18, wgpu::TextureFormat::Rgba8Unorm),
                MaterialPaletteBuffer::layout_entry(),
            ],
        });
        let bake_gpu_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sdf-clipmap-bake-gpu-pipeline"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("sdf-clipmap-bake-gpu-pipeline-layout"),
                    bind_group_layouts: &[&bake_gpu_layout],
                    push_constant_ranges: &[],
                }),
            ),
            module: &bake_module,
            entry_point: Some("gpu_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let grid = plan.clipmap.level(0).expect("level 0").grid();
        // --- atlas, maps, metadata ---------------------------------------
        let atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf-clipmap-atlas"),
            size: wgpu::Extent3d {
                width: atlas_width,
                height: atlas_width,
                depth_or_array_layers: atlas_width,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: ATLAS_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let atlas_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-atlas-staging"),
            size: staging_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let atlas_view = atlas.create_view(&wgpu::TextureViewDescriptor::default());

        // Per-corner normals: same slot layout as the field atlas, one 3D texel
        // per field sample. A 1^3 texture stands in when the field gradient
        // supplies the normal, so the bind group and layout never change shape.
        let normal_atlas_side = if normal_atlas_enabled { atlas_width } else { 1 };
        let normal_atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf-clipmap-normal-atlas"),
            size: wgpu::Extent3d {
                width: normal_atlas_side,
                height: normal_atlas_side,
                depth_or_array_layers: normal_atlas_side,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let normal_atlas_view = normal_atlas.create_view(&wgpu::TextureViewDescriptor::default());

        // A 1³ placeholder keeps the bind group shape fixed until a
        // materialized revision arrives.
        let material_samples = material_sampling.samples();
        let material_enabled = material_samples != 0 && list.has_explicit_materials();
        let hit_material_sampling = material_sampling == ClipmapMaterialSampling::Hit;
        let hit_materials = if hit_material_sampling && list.has_explicit_materials() {
            hit_material::build(device, list, &EditCorpus::pack(list)?)?
        } else {
            hit_material::empty(device)
        };
        let material_atlas_side = if material_enabled {
            (atlas_width / 8) * material_samples
        } else {
            1
        };
        let (material_a, material_a_view, material_b, material_b_view) =
            create_material_atlas(device, material_atlas_side, material_enabled);
        let material_palette = MaterialPaletteBuffer::new(device);
        material_palette
            .write(queue, list.materials())
            .map_err(|error| format!("material palette: {error}"))?;

        // One pointer grid per level, stacked along z. Cell -> global slot.
        let maps = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf-clipmap-maps"),
            size: wgpu::Extent3d {
                width: grid,
                height: grid,
                depth_or_array_layers: grid * level_count,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: MAP_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let cells_per_level = (grid * grid * grid) as usize;
        let mut map_words = vec![EMPTY_SLOT; cells_per_level * plan.levels.len()];
        for (level_index, level_plan) in plan.levels.iter().enumerate() {
            let base = level_index * cells_per_level;
            for (cell, &local_slot) in level_plan.cells.iter().enumerate() {
                map_words[base + cell] = if local_slot >= UNRESOLVED_SLOT {
                    local_slot
                } else {
                    plan.slot_base[level_index] + local_slot
                };
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &maps,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&map_words),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(grid * 4),
                rows_per_image: Some(grid),
            },
            wgpu::Extent3d {
                width: grid,
                height: grid,
                depth_or_array_layers: grid * level_count,
            },
        );

        // A 16³ occupancy summary per level: one word per 4³ block of bricks,
        // set when any cell is occupied or still needs ancestor fallback.
        // The DDA skips a block only when all 64 cells are resolved empty.
        let blocks = grid / OCCUPANCY_BLOCK as u32;
        let macro_occupancy =
            blocks % 2 == 0 && std::env::var("SDF_TRACE_MACRO_OCCUPANCY").as_deref() != Ok("0");
        let mut occupancy_words =
            Vec::with_capacity((blocks * blocks * blocks * level_count) as usize);
        for (level, level_plan) in plan.levels.iter().enumerate() {
            let mut words = occupancy_of(&level_plan.cells, grid as usize);
            if macro_occupancy && level >= 2 {
                mark_empty_occupancy_groups(&mut words, [blocks as usize; 3]);
            }
            occupancy_words.extend(words);
        }
        let occupancy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf-clipmap-occupancy"),
            size: wgpu::Extent3d {
                width: blocks,
                height: blocks,
                depth_or_array_layers: blocks * level_count,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &occupancy,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&occupancy_words),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(blocks * 4),
                rows_per_image: Some(blocks),
            },
            wgpu::Extent3d {
                width: blocks,
                height: blocks,
                depth_or_array_layers: blocks * level_count,
            },
        );

        // Streaming allocates slots past the initial dense range, so the meta
        // array covers the whole atlas, not just this plan.
        let meta_count = config.atlas_capacity().max(1);
        let meta = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-meta"),
            size: (meta_count * size_of::<GpuBrickMeta>()) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let meta_init = vec![
            GpuBrickMeta {
                aabb_min: [0.0; 3],
                scale: 0.0,
                aabb_max: [0.0; 3],
                flags: 0,
                sample_min: 0.0,
                sample_max: 0.0,
                normal_min: 0.0,
                normal_max: 0.0,
            };
            meta_count
        ];
        queue.write_buffer(&meta, 0, bytemuck::cast_slice(&meta_init));

        // --- level descriptors (focus-relative) --------------------------
        let mut level_descs = Vec::with_capacity(plan.levels.len());
        for level in plan.clipmap.levels() {
            level_descs.push(GpuLevelDesc::new(level, focus));
        }
        let levels = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-levels"),
            size: (level_descs.len() * size_of::<GpuLevelDesc>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&levels, 0, bytemuck::cast_slice(&level_descs));

        // --- shared bake corpus -----------------------------------------
        let stream_ref_base = bake.instrs.len();
        let instrs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-instrs"),
            size: ((bake.instrs.len() + STREAM_REFS) * size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&instrs, 0, bytemuck::cast_slice(&bake.instrs));
        let consts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-consts"),
            size: (bake.consts.len() * size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&consts, 0, bytemuck::cast_slice(&bake.consts));
        let info = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-info"),
            size: (bake.info.len() * size_of::<crate::GpuTapeInfo>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&info, 0, bytemuck::cast_slice(&bake.info));

        // --- per-level bake bindings -------------------------------------
        let mut cells_buffers = Vec::with_capacity(plan.levels.len());
        let mut bake_params = Vec::with_capacity(plan.levels.len());
        let mut bake_bind_groups = Vec::with_capacity(plan.levels.len());
        for level_plan in plan.levels.iter() {
            let cells = if level_plan.brick_cells.is_empty() {
                vec![0u32]
            } else {
                level_plan.brick_cells.clone()
            };
            // A streaming bake packs four job words here in place of the cell
            // list, so the buffer has room for whichever is larger.
            let words = cells.len().max(STREAM_JOBS * 4);
            let cells_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdf-clipmap-cells"),
                size: (words * size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&cells_buffer, 0, bytemuck::cast_slice(&cells));
            cells_buffers.push(cells_buffer);

            let params = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdf-clipmap-bake-params"),
                size: size_of::<BakeParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            bake_params.push(params);
            bake_bind_groups.push(
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sdf-clipmap-bake-bindings"),
                    layout: &bake_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: bake_params.last().expect("just pushed").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: instrs.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: consts.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: cells_buffers
                                .last()
                                .expect("just pushed")
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: meta.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: atlas_staging.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: instrs.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 11,
                            resource: consts.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 12,
                            resource: info.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 13,
                            resource: wgpu::BindingResource::TextureView(&normal_atlas_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 17,
                            resource: wgpu::BindingResource::TextureView(&material_a_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 18,
                            resource: wgpu::BindingResource::TextureView(&material_b_view),
                        },
                        material_palette.entry(),
                    ],
                }),
            );
        }

        // --- trace resources ---------------------------------------------
        let trace_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-trace-params"),
            size: size_of::<ClipTraceParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let brick_update_bytes = ((meta_count + meta_count.div_ceil(8)) * size_of::<u32>()) as u64;
        let brick_update_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-brick-updates"),
            size: brick_update_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let output_texture = create_texture(device, config.width, config.height);
        let output_view = output_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_texture =
            create_gbuffer_texture(device, config.width, config.height, "sdf-clipmap-depth");
        let normal_texture =
            create_gbuffer_texture(device, config.width, config.height, "sdf-clipmap-normal");
        let counters_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf-clipmap-counters"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let counters_view = counters_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let maps_view = maps.create_view(&wgpu::TextureViewDescriptor::default());
        let occupancy_view = occupancy.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let normal_view = normal_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let (mut detail_tree, mut detail_maps) = detail_buffers(
            detail,
            detail_map,
            (config.atlas_capacity() - detail.slots) as u32,
        );
        let detail_nodes = detail_tree.len();
        // Bindings cannot be zero-sized, including for ordinary clipmaps.
        if detail_tree.is_empty() {
            detail_tree.push(DetailNode::zeroed());
        }
        if detail_maps.is_empty() {
            detail_maps.push(EMPTY_SLOT);
        }
        let detail_bytes = detail_tree.len() * size_of::<DetailNode>() + detail_maps.len() * 4;
        let detail_tree_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("detail-bvh"),
            size: (detail_tree.len() * size_of::<DetailNode>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let detail_map_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("detail-maps"),
            size: (detail_maps.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Fine-patch jobs reuse the streaming bake shader with their own job
        // buffer and parameters, so they never overwrite a level's batch.
        let detail_cells = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("detail-job-cells"),
            size: (STREAM_DETAIL_JOBS * 4 * size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let detail_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("detail-job-params"),
            size: size_of::<BakeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&detail_tree_buffer, 0, bytemuck::cast_slice(&detail_tree));
        queue.write_buffer(&detail_map_buffer, 0, bytemuck::cast_slice(&detail_maps));
        let page_feedback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-primary-page-requests"),
            size: FEEDBACK_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let materials = MaterialBuffer::new(device);
        let pipe_field = crate::dense::CutPipeField::new(device);
        let trace_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf-clipmap-trace-bindings"),
            layout: &trace_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: detail_tree_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: detail_map_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: trace_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: levels.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&maps_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: meta.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&output_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&counters_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&occupancy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(&normal_atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: brick_update_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: page_feedback.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: wgpu::BindingResource::TextureView(&pipe_field.view),
                },
                materials.entry(),
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: wgpu::BindingResource::TextureView(&material_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 18,
                    resource: wgpu::BindingResource::TextureView(&material_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: hit_material::BINDING,
                    resource: hit_materials.as_entire_binding(),
                },
            ],
        });

        let classify_mode = ClassifyMode::from_env();
        let classify_cap = std::env::var("SDF_GPU_CLASSIFY_CAP")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(crate::classify::MAX_CANDIDATES)
            .min(crate::classify::MAX_CANDIDATES);
        let classifier = if classify_mode == ClassifyMode::Off {
            None
        } else {
            Some(crate::classify::Classifier::new(
                device,
                queue,
                crate::classify::MAX_CANDIDATES,
            )?)
        };
        let level_slots = plan.level_slots();
        let material_atlas_bytes = if material_enabled {
            2 * u64::from(material_atlas_side).pow(3) * 4
        } else {
            0
        };
        let persistent_bytes = detail_bytes as u64
            + atlas_bytes
            + normal_atlas_bytes
            + material_atlas_bytes
            + hit_materials.size()
            + staging_bytes
            + (meta_count * size_of::<GpuBrickMeta>()) as u64
            + brick_update_bytes
            + (bake.instrs.len() * size_of::<u32>()) as u64
            + (STREAM_REFS * size_of::<u32>()) as u64
            + (bake.consts.len() * size_of::<f32>()) as u64
            + (bake.info.len() * size_of::<crate::GpuTapeInfo>()) as u64
            + (level_descs.len() * size_of::<GpuLevelDesc>()) as u64
            + (map_words.len() * size_of::<u32>()) as u64;

        let stats = ClipmapStats {
            levels: plan.levels.len(),
            detail_slots: detail.slots,
            detail_patches: detail.patches.len(),
            level_slots,
            total_slots: plan.total_slots + detail.slots,
            atlas_capacity: config.atlas_capacity(),
            atlas_bytes,
            normal_atlas_bytes,
            material_atlas_bytes,
            materials: material_enabled,
            normals: config.normals,
            staging_bytes,
            plan_ms: 0.0,
            bake_ms: 0.0,
            persistent_bytes,
            stream_corpus_gpu_bytes: 0,
            corpus_cache_cpu_bytes: 0,
            corpus_cache_entries: 0,
            edits: bake.edits,
            referenced_edits: bake.referenced,
            classify_jobs: 0,
            classify_false_negatives: 0,
            classify_lost_edits: 0,
        };

        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            bake_pipeline,
            bake_gpu_pipeline,
            bake_gpu_layout,
            bake_gpu_bind_groups: None,
            trace_layout,
            trace_pipeline: OnceLock::new(),
            presentation_pipeline: OnceLock::new(),
            actor_presentation_pipeline: OnceLock::new(),
            presentation_aspect: f64::from(config.width) / f64::from(config.height),
            bake_layout: bake_layout.clone(),
            bake_bind_groups,
            trace_bind_group,
            surfaces: Default::default(),
            part_warps: None,
            part_texture: None,
            part_bricks: None,
            pending_part_bricks: None,
            sculpt_volume: None,
            selection: None,
            committed_preview: None,
            selection_handoff: None,
            bake_params,
            trace_params,
            pipe_field,
            materials,
            material_palette,
            material_enabled,
            material_samples,
            hit_material_sampling,
            hit_materials,
            material_a,
            material_a_view,
            material_b,
            material_b_view,
            _cells: cells_buffers,
            _instrs: instrs,
            _consts: consts,
            _info: info,
            stream_ref_base,
            _levels: levels,
            meta,
            brick_update_buffer,
            brick_updates: Vec::new(),
            brick_update_number: 0,
            brick_updates_dirty: AtomicBool::new(false),
            lod_fade: None,
            atlas,
            atlas_staging,
            alias_copy_scratch: None,
            normal_atlas,
            normal_atlas_view,
            normal_atlas_enabled,
            initial_deformation_spacing: max_sampled_deformation_spacing(list),
            _maps: maps,
            occupancy,
            macro_occupancy,
            counters_texture,
            output_texture,
            output_view,
            depth_texture,
            normal_texture,
            edit_opk: bake.opk.clone(),
            info_slots: bake.slots,
            stream: None,
            stream_bake: None,
            incremental_enabled: false,
            incremental: None,
            corpus_cache: CorpusCache::default(),
            classifier,
            pending_classification: None,
            estimate_geometry: false,
            initial_estimate_polls: 0,
            sample_bounds_pending: None,
            sample_bounds_queue: BTreeMap::new(),
            sample_bounds_seeded: false,
            render_first_streaming: false,
            deferred_classifier_budget: None,
            deferred_classifier_error: None,
            background_candidate_cap: AtomicUsize::new(4096),
            page_feedback,
            pending_page_feedback: Mutex::new(None),
            feedback_frame: AtomicUsize::new(0),
            previous_stream_view: None,
            classify_mode,
            classify_cap,
            revision: None,
            detail: None,
            detail_map_buffer,
            detail_tree: detail_tree_buffer,
            detail_cells,
            detail_params,
            pending_detail: None,
            detail_cursor: 0,
            detail_revision: 0,
            stream_update_started: None,
            timers: GpuTimers::new(device, queue).map(Mutex::new),
            focus_bias: 0.0,
            stream_focus: None,
            skip_finest_levels: 0,
            studio_background: false,
            studio_color: [0.0; 4],
            stream_plan_budget_ms: 2.0,
            stream_edit_cells: EDIT_PLAN_CELLS,
            edit_alias_coincident: true,
            edit_worker_threads: 0,
            measure_plan_timings: false,
            profile_box_occupancy: false,
            camera_work_budget_ms: None,
            teleport_plan_budget_ms: std::env::var("SDF_STREAM_TELEPORT_PLAN_MS")
                .ok()
                .and_then(|value| value.parse::<f64>().ok())
                .filter(|budget| budget.is_finite())
                .map_or(8.0, |budget| budget.clamp(0.0, 20.0)),
            plan,
            atlas_side: atlas_width,
            width: config.width,
            height: config.height,
            step_scale: config.step_scale,
            camera_fill: 0.0,
            shadows: ShadowSettings::from_env(),
            stats,
            detail_brick: detail.brick_size,
            detail_nodes,
            detail_slots: detail.slots,
            pinned,
            bake_cells_repurposed: false,
        })
    }

    /// Build a renderer whose initial state comes from a full plan, then keep
    /// that stack following the camera with budgeted edge bakes and edits.
    ///
    /// The initial atlas and pointer grids are the proven Phase 6 build; the
    /// stream adopts the plan's slots and only replaces bricks that enter or
    /// leave a window. `B` in the viewer still takes the full path.
    pub fn new_streaming(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Node,
        plan: ClipmapPlan,
        config: ClipmapRenderConfig,
    ) -> Result<Self, String> {
        let list =
            EditList::from_node(scene).map_err(|error| format!("clipmap edit list: {error}"))?;
        Self::new_streaming_list(device, queue, &list, plan, config)
    }

    /// [`Self::new_streaming`] from an already flattened ordered base.
    pub fn new_streaming_list(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        list: &EditList,
        plan: ClipmapPlan,
        config: ClipmapRenderConfig,
    ) -> Result<Self, String> {
        Self::new_streaming_list_with_platform(
            device,
            queue,
            list,
            plan,
            config,
            default_platform(),
        )
    }

    /// Build a streaming renderer using the host's clock and executor.
    pub fn new_streaming_list_with_platform(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        list: &EditList,
        plan: ClipmapPlan,
        config: ClipmapRenderConfig,
        platform: &'static dyn Platform,
    ) -> Result<Self, String> {
        Self::new_baked_list(
            device,
            queue,
            list,
            plan,
            config,
            Some(platform),
            ClipmapMaterialSampling::default(),
        )
    }

    /// Bake an ordered edit list at the selected material density. Passing a
    /// platform keeps the baked clipmap live for camera movement and edits.
    pub fn new_baked_list(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        list: &EditList,
        plan: ClipmapPlan,
        config: ClipmapRenderConfig,
        stream_platform: Option<&'static dyn Platform>,
        material_sampling: ClipmapMaterialSampling,
    ) -> Result<Self, String> {
        Self::new_baked_list_with_refinement(
            device,
            queue,
            list,
            plan,
            config,
            stream_platform,
            material_sampling,
            None,
        )
    }

    /// Optionally estimate interpolation error in the first fallback level
    /// and defer fine regions that are below the requested pixel tolerance.
    #[allow(clippy::too_many_arguments)]
    pub fn new_baked_list_with_refinement(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        list: &EditList,
        plan: ClipmapPlan,
        config: ClipmapRenderConfig,
        stream_platform: Option<&'static dyn Platform>,
        material_sampling: ClipmapMaterialSampling,
        tolerance_px: Option<f64>,
    ) -> Result<Self, String> {
        let index = EditIndex::build(list);
        let mut stream = stream_platform
            .map(|platform| {
                ClipmapStream::from_plan_with_platform(&plan, config.atlas_capacity(), platform)
                    .map_err(|error| format!("clipmap stream: {error}"))
            })
            .transpose()?;
        let mut renderer = Self::new_inner(
            device,
            queue,
            list,
            &index,
            plan,
            config,
            &DetailPlan::default(),
            None,
            None,
            material_sampling,
        )?;
        renderer.estimate_geometry = stream
            .as_mut()
            .zip(tolerance_px)
            .is_some_and(|(stream, px)| stream.enable_geometric_refinement(config.height, px));
        renderer.build()?;
        if let Some(stream) = stream {
            let revision = Arc::new(SceneRevision::from_list(0, list.clone()));
            renderer.install_stream(stream, revision)?;
        }
        if renderer.estimate_geometry {
            let stream = renderer.stream.as_ref().expect("geometric stream");
            for slot in renderer.plan.level_range(1) {
                if let Some(generation) = stream.slot_generation(slot) {
                    renderer.sample_bounds_queue.insert(slot, generation);
                }
            }
            renderer.start_sample_bounds_readback();
            renderer.initial_estimate_polls = 4;
        }
        Ok(renderer)
    }

    /// Adopt a stream and its published revision: bind the revision, pack its
    /// corpus, and seed the edit reuse proof.
    fn install_stream(
        &mut self,
        mut stream: ClipmapStream,
        revision: RevisionRef,
    ) -> Result<(), String> {
        stream.set_revision(revision.clone());
        self.prepare_stream_corpus(&revision)?;
        stream
            .seed_bounds()
            .map_err(|error| format!("clipmap seed bounds: {error}"))?;
        stream.set_edit_alias_coincident(self.edit_alias_coincident);
        stream.set_edit_worker_threads(self.edit_worker_threads);
        stream.set_gpu_classify(self.classify_mode != ClassifyMode::Off);
        let static_bakes = std::env::var("SDF_STREAM_STATIC_BAKES").as_deref() == Ok("1");
        let static_plans = std::env::var("SDF_STREAM_STATIC_CACHE").as_deref() == Ok("1");
        if static_plans || static_bakes {
            if self.classify_mode != ClassifyMode::Off {
                eprintln!("Static clipmap caching requires SDF_GPU_CLASSIFY=off.");
            } else if static_bakes {
                stream.enable_static_camera_bakes();
            } else {
                stream.enable_static_camera_plans();
            }
        }
        self.stream = Some(stream);
        self.revision = Some(revision.clone());
        self.detail_revision = revision.number;
        self.sample_bounds_seeded = false;
        if self
            .stream_bake
            .as_ref()
            .is_some_and(|bake| bake.corpus.has_deformation())
        {
            self.seed_sample_bounds_from_published();
        }
        Ok(())
    }

    /// Attach caller-owned handles and generation to an identical freshly built
    /// streaming scene. This is only valid before admitting further work.
    pub fn adopt_built_revision(&mut self, revision: RevisionRef) -> Result<(), String> {
        let stream = self.stream.as_ref().ok_or("clipmap is not streaming")?;
        if stream.has_pending_update() || stream.queued_revisions() != 0 {
            return Err("cannot adopt a built revision with streaming work in flight".into());
        }
        let built = self.revision.as_ref().ok_or("missing built revision")?;
        if built.list.len() != revision.list.len()
            || built
                .list
                .edits()
                .iter()
                .zip(revision.list.edits())
                .any(|(a, b)| a.op != b.op || a.node != b.node)
        {
            return Err("built revision does not match the baked scene".into());
        }
        let stream = self.stream.take().expect("checked stream");
        self.install_stream(stream, revision)
    }

    /// Build pinned world-space detail and optionally enable clipmap streaming.
    ///
    /// Fine patches share the atlas and the one slot allocator with the levels:
    /// the allocator hands them the dense prefix immediately after the initial
    /// clipmap slots, and runtime edits copy on write from the remaining pool.
    pub fn new_refined(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Node,
        plan: ClipmapPlan,
        config: ClipmapRenderConfig,
        regions: &[Aabb],
        streaming: bool,
    ) -> Result<Self, String> {
        let list = EditList::from_node(scene).map_err(|e| e.to_string())?;
        Self::new_refined_list(
            device, queue, scene, &list, plan, config, regions, streaming,
        )
    }

    /// [`Self::new_refined`] from an already flattened ordered base. `scene` is
    /// the same field as `list`, used to plan the fine patches.
    #[allow(clippy::too_many_arguments)]
    pub fn new_refined_list(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Node,
        list: &EditList,
        plan: ClipmapPlan,
        config: ClipmapRenderConfig,
        regions: &[Aabb],
        streaming: bool,
    ) -> Result<Self, String> {
        Self::new_refined_list_with_platform(
            device,
            queue,
            scene,
            list,
            plan,
            config,
            regions,
            streaming,
            default_platform(),
        )
    }

    /// Build a refined renderer using the host's clock and executor.
    #[allow(clippy::too_many_arguments)]
    pub fn new_refined_list_with_platform(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Node,
        list: &EditList,
        plan: ClipmapPlan,
        config: ClipmapRenderConfig,
        regions: &[Aabb],
        streaming: bool,
        platform: &'static dyn Platform,
    ) -> Result<Self, String> {
        Self::new_refined_list_pinned_with_platform(
            device, queue, scene, list, plan, config, regions, streaming, None, platform,
        )
    }

    /// Build a refined renderer with an optional pinned-detail floor.
    ///
    /// `pinned` plans the fine patches at `PinnedDetail::brick` and keeps them
    /// authoritative beyond `start`; `None` keeps the near-field patch size.
    #[allow(clippy::too_many_arguments)]
    pub fn new_refined_list_pinned_with_platform(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Node,
        list: &EditList,
        plan: ClipmapPlan,
        config: ClipmapRenderConfig,
        regions: &[Aabb],
        streaming: bool,
        pinned: Option<PinnedDetail>,
        platform: &'static dyn Platform,
    ) -> Result<Self, String> {
        let index = EditIndex::build(list);
        // Leave at least 32k slots for entering bands, replacement, and
        // retirement in addition to the current clipmap. No silent partial
        // refinement on overflow.
        let budget = config
            .atlas_capacity()
            .saturating_sub(plan.total_slots + 32768)
            .min(131072);
        let brick = pinned.map_or_else(
            || {
                plan.clipmap
                    .level(0)
                    .map(|level| level.brick_size())
                    .unwrap_or(0.25)
                    .min(0.25)
            },
            |pinned| pinned.brick,
        );
        let detail_plan = DetailPlan::plan(scene, regions, brick, budget)?;
        let bake_started = Instant::now();
        if streaming {
            let revision = Arc::new(SceneRevision::from_list(0, list.clone()));
            let mut stream =
                ClipmapStream::from_plan_with_platform(&plan, config.atlas_capacity(), platform)
                    .map_err(|e| e.to_string())?;
            let clock = stream.clock();
            let detail =
                DetailRuntime::from_plan(&detail_plan, stream.allocator_mut())?.with_clock(clock);
            let mut renderer = Self::new_inner(
                device,
                queue,
                list,
                &index,
                plan,
                config,
                &detail_plan,
                Some(detail.map()),
                pinned,
                ClipmapMaterialSampling::default(),
            )?;
            renderer.build()?;
            renderer.install_stream(stream, revision.clone())?;
            renderer.detail = Some(detail);
            renderer.bake_startup_detail(&revision)?;
            renderer.stats.bake_ms = bake_started.elapsed().as_secs_f64() * 1000.0;
            return Ok(renderer);
        }

        let capacity = config.atlas_capacity() - detail_plan.slots;
        let mut renderer = Self::new_inner(
            device,
            queue,
            list,
            &index,
            plan,
            config,
            &detail_plan,
            None,
            pinned,
            ClipmapMaterialSampling::default(),
        )?;
        renderer.build()?;
        for batch in &detail_plan.batches {
            let jobs: Vec<StreamJob> = batch
                .cells
                .iter()
                .map(|&(cell, slot)| StreamJob {
                    level: 0,
                    cell,
                    slot: capacity as u32 + slot,
                    active: sdf_core::active_edits_with(
                        list,
                        &index,
                        &batch.domain,
                        cell,
                        sdf_core::ActivePolicy::Interval,
                    ),
                    revision: 0,
                    copy_from: None,
                })
                .collect();
            let refs: Vec<_> = jobs.iter().collect();
            renderer.bake_jobs_in_domain(
                0,
                batch.domain.origin(),
                batch.domain.side(),
                64,
                &refs,
            )?;
        }
        renderer.wait()?;
        renderer.stats.bake_ms = bake_started.elapsed().as_secs_f64() * 1000.0;
        Ok(renderer)
    }

    /// Bake the retained fine-patch layout with the revision's active lists.
    fn bake_startup_detail(&mut self, revision: &RevisionRef) -> Result<(), String> {
        let (jobs, tile_side) = {
            let Some(detail) = self.detail.as_ref() else {
                return Ok(());
            };
            (
                detail.startup_jobs(
                    &revision.list,
                    &revision.index,
                    revision.number,
                    revision.lipschitz,
                )?,
                detail.tile_side(),
            )
        };
        if let Some(detail) = self.detail.as_mut() {
            detail.record_bounds(&jobs);
        }
        let mut by_tile: BTreeMap<[i64; 3], Vec<DetailBakeJob>> = BTreeMap::new();
        for job in jobs {
            by_tile.entry(job.tile).or_default().push(job);
        }
        for (tile, jobs) in by_tile {
            for chunk in jobs.chunks(STREAM_DETAIL_JOBS) {
                self.bake_detail_batch(tile, tile_side, chunk)?;
            }
        }
        self.wait()
    }

    /// Shift the stream's focus forward by a fraction of level 0's extent.
    ///
    /// This is the experiment knob for spending more fine-level coverage in the
    /// gaze direction. Keep it small: rotating the camera moves the focus too.
    pub fn set_focus_bias(&mut self, bias: f64) {
        self.focus_bias = bias.clamp(0.0, 0.75);
    }

    /// Override the camera-relative focus with a point on the visible sculpture.
    pub fn set_stream_focus(&mut self, focus: Option<Vec3>) {
        self.stream_focus = focus;
    }

    /// Temporarily trace from L1. Only a regional stack has full parent
    /// coverage inside L0; ring-only stacks cannot safely skip their finest map.
    pub fn set_skip_finest_level(&mut self, skip: bool) {
        self.set_skip_finest_levels(u32::from(skip));
    }

    /// Skip a prefix of regional maps with valid complete parent coverage.
    pub fn set_skip_finest_levels(&mut self, count: u32) {
        self.skip_finest_levels = count.min(self.plan.clipmap.region_levels() as u32);
    }

    /// Coarse-first publication for large local edits in regionized scenes.
    /// See [`ClipmapStream::set_progressive_edit_min_cells`].
    pub fn set_progressive_edit_min_cells(&mut self, min_cells: Option<usize>) {
        if let Some(stream) = self.stream.as_mut() {
            stream.set_progressive_edit_min_cells(min_cells);
        }
    }

    /// Coarse-first publication threshold for deformation-only revisions.
    /// See [`ClipmapStream::set_progressive_deformation_min_cells`].
    pub fn set_progressive_deformation_min_cells(&mut self, min_cells: Option<usize>) {
        if let Some(stream) = self.stream.as_mut() {
            stream.set_progressive_deformation_min_cells(min_cells);
        }
    }

    /// Use a neutral studio sweep behind the scene instead of the daylight sky.
    pub fn set_studio_background(&mut self, enabled: bool) {
        self.studio_background = enabled;
    }

    /// Optional display RGB midpoint. This only changes primary-ray misses.
    pub fn set_studio_color(&mut self, rgb: Option<u32>) {
        self.studio_color = rgb.map_or([0.0; 4], |rgb| {
            let [_, r, g, b] = rgb.to_be_bytes();
            [r, g, b, 255].map(|v| f32::from(v) / 255.0)
        });
    }

    /// Add a soft fill light that follows the render camera.
    pub fn with_camera_fill(mut self) -> Self {
        self.camera_fill = crate::CAMERA_FILL_STRENGTH;
        self
    }

    /// Enable or disable hard sun shadows for subsequent renders.
    pub fn set_shadows(&mut self, enabled: bool) {
        self.shadows.enabled = enabled;
    }

    /// Replace the shadow distance/bias/LOD settings.
    pub fn set_shadow_settings(&mut self, settings: ShadowSettings) {
        self.shadows = ShadowSettings {
            distance: settings.distance.max(1.0),
            bias: settings.bias.max(0.0),
            fade_voxel: settings.fade_voxel.max(0.0),
            ..settings
        };
    }

    pub fn shadow_settings(&self) -> ShadowSettings {
        self.shadows
    }

    /// Largest focus move one streaming recenter may chase, in metres.
    pub fn set_max_focus_step(&mut self, step: f64) {
        if let Some(stream) = self.stream.as_mut() {
            stream.set_max_focus_step(step);
        }
    }

    pub fn stream(&self) -> Option<&ClipmapStream> {
        self.stream.as_ref()
    }

    pub fn stream_mut(&mut self) -> Option<&mut ClipmapStream> {
        self.stream.as_mut()
    }

    /// Discard revisions waiting behind the in-flight transaction.
    pub fn discard_queued_edits(&mut self) -> usize {
        self.stream
            .as_mut()
            .map_or(0, |stream| stream.discard_queued_edits())
    }

    /// Queue a frozen edit revision. The next [`Self::stream_step`] packs its
    /// corpus and starts one combined edit/recenter transaction.
    pub fn queue_revision(&mut self, revision: RevisionRef) -> bool {
        match self.stream.as_mut() {
            Some(stream) => stream.queue_revision(revision),
            None => false,
        }
    }

    /// Warm the GPU capture and presentation paths before a sculpt gesture.
    pub fn prepare_sculpt_volume(&mut self) {
        if self.sculpt_volume.is_some() {
            return;
        }
        // Compile with the other sculpt pipelines. A first-use compile
        // during a stroke can block the browser for several frames.
        self.surfaces.prepare(&self.device);
        let volume = crate::sculpt_volume::SculptVolume::new(&self.device);
        volume
            .presentation_pipeline
            .set(self.create_sculpt_trace_pipeline(&volume, true))
            .ok();
        self.stats.persistent_bytes += crate::sculpt_volume::TEXTURE_BYTES + volume.params.size();
        self.sculpt_volume = Some(volume);
    }

    pub fn prepare_symmetric_sculpt_volume(&mut self, symmetry: sdf_core::Symmetry) {
        self.prepare_sculpt_volume();
        let count = symmetry.reflections().count() as u32;
        // Never replace a live capture's texture when settings change during
        // a gesture. Its next press will reserve the newly selected capacity.
        let volume = self.sculpt_volume.as_mut().expect("prepared sculpt volume");
        if volume.capture.is_none() {
            self.stats.persistent_bytes += volume.reserve(&self.device, count);
        }
    }

    /// Capture enough space for a full-strength Grab in any direction.
    pub fn begin_sculpt_volume(&mut self, centre: Vec3, radius: f64) -> bool {
        self.begin_sculpt_volume_on_plane(centre, Vec3::Z, 0.0, 3.0 * radius)
    }

    /// Restrict capture to the reach of a drag whose centre travels up to
    /// `travel` in the press plane, with radius at most `support`.
    pub fn begin_sculpt_volume_on_plane(
        &mut self,
        centre: Vec3,
        plane_normal: Vec3,
        travel: f64,
        support: f64,
    ) -> bool {
        self.begin_symmetric_sculpt_volume(
            centre,
            plane_normal,
            travel,
            support,
            sdf_core::Symmetry::default(),
        )
    }

    /// Capture the actual field around each reflected drag disk. The regions
    /// share one source revision, texture atlas and material corpus.
    pub fn begin_symmetric_sculpt_volume(
        &mut self,
        centre: Vec3,
        plane_normal: Vec3,
        travel: f64,
        support: f64,
        symmetry: sdf_core::Symmetry,
    ) -> bool {
        self.clear_sculpt_volume();
        let bounds: Option<Vec<_>> = symmetry
            .reflections()
            .map(|mask| {
                crate::sculpt_volume::CaptureBounds::new(
                    symmetry.reflect_point(centre, mask),
                    symmetry.reflect_vector(plane_normal, mask),
                    travel,
                    support,
                )
            })
            .collect();
        let Some(bounds) = bounds else {
            return false;
        };
        let Some(revision) = self.published_revision_ref() else {
            return false;
        };
        let corpus = if let Some(bake) = self
            .stream_bake
            .as_ref()
            .filter(|bake| Arc::ptr_eq(&bake.revision_identity, &revision))
        {
            hit_material::build_full(&self.device, &revision.list, &bake.corpus)
        } else {
            EditCorpus::pack(&revision.list)
                .and_then(|corpus| hit_material::build_full(&self.device, &revision.list, &corpus))
        };
        let Ok(corpus) = corpus else {
            return false;
        };
        self.capture_volume(revision, bounds, None, corpus);
        true
    }

    /// Reuse an unpublished stroke when the next press targets its exact
    /// accepted revision. Each new stroke still picks from its own snapshot.
    pub fn begin_dab_preview(&mut self, base: &RevisionRef, symmetry: sdf_core::Symmetry) -> bool {
        use crate::sculpt_volume::stroke::Stroke;
        if base.list.has_explicit_materials() {
            return false;
        }
        let Some(published) = self.published_revision_ref() else {
            return false;
        };
        if let Some(capture) = self.sculpt_volume.as_mut().and_then(|v| v.capture.as_mut()) {
            if let Some(stroke) = &mut capture.stroke {
                if capture
                    .commit
                    .as_ref()
                    .is_some_and(|c| Arc::ptr_eq(c, base))
                    && stroke.symmetry == symmetry
                {
                    stroke.pending.push(Arc::downgrade(base));
                    stroke
                        .earlier
                        .extend(base.changes.iter().filter_map(|c| c.new_aabb));
                    capture.commit = None;
                    return true;
                }
            }
        }
        let mut stroke = Stroke::new(symmetry);
        if !Arc::ptr_eq(&published, base) {
            // The stroke samples its own immutable press field. It can span
            // pending Grabs as long as every intermediate atlas belongs to
            // this exact chain. Never carry it over an unrelated replacement.
            let Some(stream) = self.stream() else {
                return false;
            };
            let mut latest = &published;
            for next in stream.unpublished_revisions() {
                if next.changes.is_empty()
                    || next
                        .changes
                        .iter()
                        .any(|change| change.kind != sdf_core::ChangeKind::Deform)
                {
                    return false;
                }
                stroke.pending.push(Arc::downgrade(latest));
                latest = next;
            }
            if !Arc::ptr_eq(latest, base) {
                return false;
            }
        }
        // Keep the visible Grab covered while the first dab takes over
        // the shared capture texture, even if the fine refill is unfinished.
        if let Some(warp) = self
            .sculpt_volume
            .as_ref()
            .and_then(|v| v.capture.as_ref())
            .filter(|c| c.commit.is_some() && self.sculpt_volume_active())
            .and_then(|c| c.warp)
        {
            stroke.include_warp(warp);
        }
        let Ok(corpus) = EditCorpus::pack(&base.list)
            .and_then(|corpus| hit_material::build_full(&self.device, &base.list, &corpus))
        else {
            return false;
        };
        self.clear_sculpt_volume();
        self.prepare_symmetric_sculpt_volume(symmetry);
        let scene_bindings = self.create_trace_bind_group_with(&corpus);
        self.stats.persistent_bytes += corpus.size();
        self.sculpt_volume.as_mut().unwrap().capture = Some(crate::sculpt_volume::Capture {
            part_candidate: None,
            surface_edits: 0,
            part_bindings: None,
            refinement: None,
            revision: base.clone(),
            model_grid: None,
            patch: None,
            stroke: Some(stroke),
            commit: None,
            bounds: Vec::new(),
            warp: None,
            has_materials: false,
            corpus,
            scene_bindings,
        });
        true
    }

    pub fn dab_preview_full(&self) -> bool {
        self.dab_preview_count() >= crate::sculpt_volume::stroke::CAPACITY
    }

    /// Keep the original pick revision and display footprint while replacing
    /// the sampled field with the exact prefix of a long, uncommitted stroke.
    pub fn rebase_dab_preview(&mut self, list: &sdf_core::EditList) -> bool {
        let Ok(corpus) = EditCorpus::pack(list)
            .and_then(|packed| hit_material::build_full(&self.device, list, &packed))
        else {
            return false;
        };
        let bindings = self.create_trace_bind_group_with(&corpus);
        let Some(capture) = self.sculpt_volume.as_mut().and_then(|v| v.capture.as_mut()) else {
            return false;
        };
        let Some(stroke) = &mut capture.stroke else {
            return false;
        };
        self.stats.persistent_bytes =
            self.stats.persistent_bytes - capture.corpus.size() + corpus.size();
        capture.corpus = corpus;
        capture.scene_bindings = bindings;
        stroke.rebase();
        true
    }

    pub fn preview_dab(&mut self, center: Vec3, radius: f64, op: sdf_core::EditOp) -> bool {
        self.sculpt_volume
            .as_mut()
            .and_then(|v| v.capture.as_mut())
            .and_then(|capture| capture.stroke.as_mut())
            .is_some_and(|s| s.push(center, radius, op))
    }

    /// Coalesce all outstanding input into one capture per rendered frame.
    pub fn submit_dab_preview(&mut self) {
        let Some(volume) = &mut self.sculpt_volume else {
            return;
        };
        if volume
            .capture
            .as_ref()
            .and_then(|c| c.stroke.as_ref())
            .is_some_and(|s| s.dirty)
        {
            let source = volume.capture.take().unwrap();
            volume.capture(
                &self.device,
                &self.queue,
                source,
                self.hit_material_sampling,
            );
        }
    }

    pub fn dab_preview_count(&self) -> usize {
        self.sculpt_volume
            .as_ref()
            .and_then(|v| v.capture.as_ref())
            .and_then(|c| c.stroke.as_ref())
            .map_or(0, |s| s.len())
    }

    pub fn cancel_selection_handoff(&mut self) {
        if let Some(next) = self.selection_handoff.take().and_then(|h| h.next) {
            self.stats.persistent_bytes -= next.bytes;
        }
    }

    pub fn begin_selection_handoff(&mut self, target: RevisionRef, rigid: bool) {
        self.cancel_selection_handoff();
        let cache = self.selection.as_ref().filter(|_| rigid);
        let ordered_footprint = cache.and_then(Selection::ordered_footprint);
        let release = self
            .selection
            .as_ref()
            .and_then(|s| self.committed_pose(&s.id, s.pose.clone()?, target.clone()));
        self.selection_handoff = Some(SelectionHandoff {
            release,
            skip_wait: false,
            target,
            reuse_all: ordered_footprint.is_some() || cache.is_some_and(Selection::fixed_footprint),
            ordered_footprint,
            next: None,
            waiting_since: None,
        });
    }

    pub fn selection_handoff_request(&self, id: &str) -> Option<(&RevisionRef, u32)> {
        let handoff = self.selection_handoff.as_ref()?;
        let cache = self.selection.as_ref()?;
        (!handoff.skip_wait
            && !handoff.reuse_all
            && handoff.next.is_none()
            && self.selection_ready(id))
        .then_some((&handoff.target, cache.local_count))
    }

    pub fn stage_selection(&mut self, id: &str, number: u64, words: &[u32]) -> bool {
        if self.selection_handoff_request(id).map(|p| p.0.number) != Some(number) {
            return false;
        }
        let handoff = self.selection_handoff.as_mut().unwrap();
        let Some(next) = Selection::new(
            &self.device,
            self.sculpt_volume.as_ref().unwrap(),
            handoff.target.clone(),
            id.to_owned(),
            words,
            self.selection.as_ref().map(|old| (old, &self.queue)),
        ) else {
            // A failed worker request cannot hold the committed scene hostage.
            handoff.skip_wait = true;
            return false;
        };
        self.stats.persistent_bytes += next.bytes;
        handoff.next = Some(next);
        true
    }

    fn selection_allows_publication(&mut self) -> bool {
        let Some(handoff) = &mut self.selection_handoff else {
            return true;
        };
        let pending = self
            .stream
            .as_ref()
            .and_then(ClipmapStream::pending_revision);
        if !pending.is_some_and(|r| Arc::ptr_eq(r, &handoff.target))
            || handoff.skip_wait
            || handoff.reuse_all
            || handoff.next.as_ref().is_some_and(Selection::ready)
        {
            return true;
        }
        // Only delay the final swap, never streaming work. Bound the wait
        // if a worker terminates or the editor stops driving selection jobs.
        handoff
            .waiting_since
            .get_or_insert_with(Instant::now)
            .elapsed()
            .as_secs_f64()
            > 3.
    }

    /// The selection worker may have been cancelled. Its replacement cache
    /// is optional, but the committed pose must still reach publication.
    pub fn stop_waiting_for_selection(&mut self) {
        if let Some(handoff) = &mut self.selection_handoff {
            handoff.skip_wait = true;
        }
    }

    pub fn discard_selection(&mut self) {
        self.cancel_selection_handoff();
        if let Some(cache) = self.selection.take() {
            self.stats.persistent_bytes -= cache.bytes;
        }
    }

    pub fn prepare_selection(&mut self, id: String, words: &[u32]) -> bool {
        let Some(revision) = self.published_revision_ref() else {
            return false;
        };
        self.prepare_sculpt_volume();
        let Some(cache) = Selection::new(
            &self.device,
            self.sculpt_volume.as_ref().unwrap(),
            revision,
            id,
            words,
            None,
        ) else {
            return false;
        };
        self.discard_selection();
        self.stats.persistent_bytes += cache.bytes;
        self.selection = Some(cache);
        true
    }

    /// Bound the amount of selection work submitted ahead of input.
    pub fn bake_selection(&mut self) -> Option<(u32, u32, u64, bool, u32)> {
        let cache = self
            .selection_handoff
            .as_mut()
            .and_then(|h| h.next.as_mut())
            .or(self.selection.as_mut())?;
        if cache.ready() {
            return None;
        }
        let count = cache.bake(&self.device, &self.queue, self.sculpt_volume.as_ref()?);
        Some((
            count,
            cache.count + cache.reused,
            cache.bytes,
            cache.ready(),
            cache.reused,
        ))
    }

    pub fn selection_ready(&self, id: &str) -> bool {
        self.selection.as_ref().is_some_and(|cache| {
            cache.id == id
                && cache.ready()
                && self
                    .published_revision()
                    .is_some_and(|r| Arc::ptr_eq(r, &cache.revision))
        })
    }

    pub fn selection_covers(&self, id: &str, poses: &[sdf_core::Mat4]) -> bool {
        self.selection_ready(id) && self.selection.as_ref().is_some_and(|s| s.covers(poses))
    }

    pub fn set_selection_pose(&mut self, id: &str, pose: Vec<sdf_core::Mat4>) -> bool {
        if !self.selection_covers(id, &pose) || pose.iter().any(|p| !p.inverse().is_finite()) {
            return false;
        }
        self.clear_sculpt_volume();
        self.selection.as_mut().unwrap().pose = Some(pose);
        true
    }

    pub fn committed_pose(
        &self,
        id: &str,
        pose: Vec<sdf_core::Mat4>,
        target: RevisionRef,
    ) -> Option<CommittedPreview> {
        if !self.selection_covers(id, &pose) {
            return None;
        }
        let mut cache = self.selection.clone()?;
        cache.pose = Some(pose);
        cache.revision = target;
        // An ordered program evaluates the whole scene. Extend its trace
        // region to protect a prior move while its fine cells are missing.
        if let (Some(program), Some(bounds)) = (&mut cache.ordered, self.committed_bounds()) {
            program.original = program.original.union(&bounds);
        }
        Some(CommittedPreview {
            cache,
            rebuilt: false,
        })
    }

    pub fn restore_committed_preview(&mut self, mut preview: CommittedPreview) {
        if !self
            .published_revision()
            .is_some_and(|r| Arc::ptr_eq(r, &preview.cache.revision))
            || !self
                .stream()
                .is_some_and(ClipmapStream::has_unresolved_regions_excluding_held)
        {
            return;
        }
        self.prepare_sculpt_volume();
        preview
            .cache
            .rebind(&self.device, self.sculpt_volume.as_ref().unwrap());
        preview.rebuilt = true;
        self.committed_preview = Some(preview);
    }

    fn committed_bounds(&self) -> Option<Aabb> {
        self.committed_preview.as_ref()?.cache.ordered_bounds()
    }

    fn displayed_selection(&self) -> Option<&Selection> {
        if let Some(live) = self
            .selection
            .as_ref()
            .filter(|s| s.pose.is_some() && self.selection_ready(&s.id))
        {
            return Some(live);
        }
        if self.sculpt_volume.as_ref()?.capture.is_some() {
            return None;
        }
        let cache = &self.committed_preview.as_ref()?.cache;
        Arc::ptr_eq(self.published_revision()?, &cache.revision).then_some(cache)
    }

    pub fn selection_active(&self) -> bool {
        self.displayed_selection().is_some()
    }

    /// The stationary image can stay on screen as hidden bricks publish.
    /// A sampled grid swap invalidates the image in advance_model_preview.
    pub fn retained_model_preview(&self) -> bool {
        self.selection_active()
            || self
                .sculpt_volume
                .as_ref()
                .and_then(|v| v.capture.as_ref())
                .is_some_and(|c| {
                    c.patch.is_some() || (c.model_grid.is_some() && c.commit.is_some())
                })
    }

    pub fn prepare_part_bricks(
        &mut self,
        model: &sdf_core::model::Model,
        id: &str,
        words: &[u32],
    ) -> bool {
        let Some(source) = model.part_brick_source(id) else {
            return false;
        };
        if self
            .pending_part_bricks
            .as_ref()
            .is_some_and(|b| *b.source == source)
        {
            return true;
        }
        if let Some(old) = self.pending_part_bricks.take() {
            self.stats.persistent_bytes -= old.atlas.bytes;
        }
        if self
            .part_bricks
            .as_ref()
            .is_some_and(|b| *b.source == source)
        {
            return true;
        }
        let Some(revision) = self.published_revision_ref() else {
            return false;
        };
        if words.get(28) != Some(&1)
            || words.get(3) != Some(&0)
            || words[1] == crate::sculpt_volume::ordered::MAGIC
        {
            return false;
        }
        self.prepare_sculpt_volume();
        let Some(atlas) = Selection::new(
            &self.device,
            self.sculpt_volume.as_ref().unwrap(),
            revision,
            id.into(),
            words,
            None,
        ) else {
            return false;
        };
        self.stats.persistent_bytes += atlas.bytes;
        self.pending_part_bricks = Some(crate::sculpt_volume::part_cache::Bricks {
            source: std::sync::Arc::new(source),
            atlas,
        });
        true
    }

    pub fn bake_part_bricks(&mut self) -> Option<(u32, u64, bool)> {
        let cache = &mut self.pending_part_bricks.as_mut()?.atlas;
        cache.bake_batch(&self.device, &self.queue, self.sculpt_volume.as_ref()?, 512);
        let result = (cache.count, cache.bytes, cache.ready());
        if result.2 {
            if let Some(old) = self.part_bricks.take() {
                self.stats.persistent_bytes -= old.atlas.bytes;
            }
            self.part_bricks = self.pending_part_bricks.take();
            self.stats.persistent_bytes -= self.surfaces.bytes();
            self.surfaces
                .base_changed(self.part_bricks.as_ref().unwrap());
            self.stats.persistent_bytes += self.surfaces.bytes();
        }
        Some(result)
    }

    pub fn request_part_surface(&mut self, model: &sdf_core::model::Model, id: &str) -> bool {
        self.stats.persistent_bytes -= self.surfaces.bytes();
        let covered = self.surfaces.request(model, id);
        self.stats.persistent_bytes += self.surfaces.bytes();
        covered
    }

    pub fn bake_part_surface(&mut self) -> Option<(u32, u32, u64, bool)> {
        let base = self.part_bricks.as_ref()?;
        let volume = self.sculpt_volume.as_ref()?;
        self.stats.persistent_bytes -= self.surfaces.bytes();
        let info = self
            .surfaces
            .advance(base, volume, &self.device, &self.queue);
        self.stats.persistent_bytes += self.surfaces.bytes();
        info
    }

    pub fn part_surface_edits(&self) -> u32 {
        self.sculpt_volume
            .as_ref()
            .and_then(|v| v.capture.as_ref())
            .map_or(0, |c| c.surface_edits)
    }

    pub fn part_bricks_active(&self) -> bool {
        self.sculpt_volume
            .as_ref()
            .and_then(|v| v.capture.as_ref())
            .is_some_and(|c| c.part_bindings.is_some())
    }

    pub fn install_part_warps(
        &mut self,
        model: &sdf_core::model::Model,
        id: &str,
        words: &[u32],
    ) -> bool {
        let Some(cache) = crate::sculpt_volume::part_cache::Warps::from_plan(model, id, words)
        else {
            return false;
        };
        if let Some(old) = self.part_texture.take() {
            self.stats.persistent_bytes -= old.bytes;
        }
        self.part_texture = cache.upload(&self.device, &self.queue, words);
        if let Some(t) = &self.part_texture {
            self.stats.persistent_bytes += t.bytes;
        }
        self.part_warps = Some(cache);
        true
    }

    pub fn model_patch_bounds(&self) -> Option<Aabb> {
        self.sculpt_volume
            .as_ref()?
            .capture
            .as_ref()?
            .patch
            .map(|(b, _)| b)
    }

    /// Include the previous release if its fine bricks are still missing.
    /// A zero side means an ordered program, which may sample a persistent
    /// local operand or displacement field. Other values are temporary grids.
    pub fn preview_part_region(
        &mut self,
        list: &EditList,
        bounds: Aabb,
        camera: Camera,
        quality: ModelPreviewQuality,
    ) -> Result<u32, String> {
        let mut area = bounds;
        if let Some(b) = self.committed_bounds() {
            area = area.union(&b);
        }
        // A held brush can already cover a previous release whose fine
        // bricks are still outstanding. Preserve that coverage on pointer-up.
        if let Some(b) = self.model_patch_bounds() {
            area = area.union(&b);
        }
        if let Some(words) = self.part_program(list, area) {
            self.install_part_program(&words, area)?;
            return Ok(0);
        }
        let side = self.preview_model_region(list, area, camera, quality)?;
        if quality == ModelPreviewQuality::Progressive {
            if let Some(c) = self.sculpt_volume.as_mut().and_then(|v| v.capture.as_mut()) {
                c.part_candidate = Some((list.clone(), area));
            }
        }
        Ok(side)
    }

    /// Upgrade a released grid in place when its matching prefix finishes.
    /// No new gesture or revision is required. Failed matches leave both
    /// the visible image and the existing progressive grid job alone.
    pub fn upgrade_part_preview(&mut self) -> bool {
        let Some(c) = self.sculpt_volume.as_ref().and_then(|v| v.capture.as_ref()) else {
            return false;
        };
        let Some((list, area)) = &c.part_candidate else {
            return false;
        };
        let Some(commit) = c.commit.clone() else {
            return false;
        };
        let Some(words) = self.part_program(list, *area) else {
            return false;
        };
        if self.install_part_program(&words, *area).is_err() {
            return false;
        }
        self.retain_sculpt_volume_for_commit(commit);
        true
    }

    fn part_program(&self, list: &EditList, area: Aabb) -> Option<Vec<u32>> {
        let surface = self
            .surfaces
            .ready
            .as_ref()
            .zip(self.part_bricks.as_ref())
            .and_then(|(surface, base)| {
                crate::sculpt_volume::ordered::surface_patch(
                    list,
                    area,
                    base.atlas.local_grid(),
                    surface,
                )
            });
        surface.or_else(|| {
            let preview = self.part_warps.as_ref().and_then(|w| w.preview(list));
            let input = preview.as_ref().unwrap_or(list);
            let cached = self.part_bricks.as_ref().and_then(|b| {
                crate::sculpt_volume::ordered::patch_with_bricks(
                    input,
                    area,
                    Some((b.source.clone(), b.atlas.local_grid())),
                    self.part_texture
                        .as_ref()
                        .map(|t| (t.field.clone(), t.grid)),
                )
            });
            cached.or_else(|| crate::sculpt_volume::ordered::patch(input, area))
        })
    }

    fn install_part_program(&mut self, words: &[u32], area: Aabb) -> Result<(), String> {
        use wgpu::util::DeviceExt;
        let surface_edits = if words[6] != 0 {
            self.surfaces.ready.as_ref().unwrap().count()
        } else {
            0
        };
        let revision = self.published_revision_ref().ok_or("No published model")?;
        let spacing = self.level_frame(0).ok_or("Missing fine level")?.1 / 7.;
        let corpus = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Part preview field"),
                contents: bytemuck::cast_slice(words),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let scene_bindings = self.create_trace_bind_group_with(&corpus);
        let part_bindings = self
            .part_bricks
            .as_ref()
            .filter(|_| words[3] != 0)
            .map(|b| {
                if surface_edits > 0 {
                    self.surfaces.ready.as_ref().unwrap().bindings.clone()
                } else if words[5] != 0 {
                    b.atlas.with_warp(
                        &self.device,
                        self.sculpt_volume.as_ref().unwrap(),
                        &self.part_texture.as_ref().unwrap().view,
                    )
                } else {
                    b.atlas.bindings.clone()
                }
            });
        self.clear_sculpt_volume();
        self.prepare_sculpt_volume();
        self.stats.persistent_bytes += corpus.size();
        self.sculpt_volume.as_mut().unwrap().capture = Some(crate::sculpt_volume::Capture {
            part_candidate: None,
            surface_edits,
            part_bindings,
            refinement: None,
            revision,
            model_grid: None,
            patch: Some((area, spacing)),
            stroke: None,
            commit: None,
            bounds: Vec::new(),
            warp: None,
            has_materials: false,
            corpus,
            scene_bindings,
        });
        Ok(())
    }

    /// Keep the published clipmap and its edit worker intact. Only rays in the
    /// changed region see the transient model, including cuts and brush work.
    pub fn preview_model_region(
        &mut self,
        list: &EditList,
        bounds: Aabb,
        camera: Camera,
        quality: ModelPreviewQuality,
    ) -> Result<u32, String> {
        let revision = self.published_revision_ref().ok_or("No published model")?;
        let mut scene = list.to_node();
        let depth = (bounds.center() - camera.eye).dot((camera.target - camera.eye).normalize());
        let pixel =
            2.0 * depth.max(1e-4) * (camera.fov_y * 0.5).tan() / f64::from(self.height().max(1));
        let budget = match quality {
            ModelPreviewQuality::Interactive(samples) => samples,
            ModelPreviewQuality::Progressive => u32::MAX,
        };
        let lipschitz = scene.lipschitz();
        let grid = crate::sculpt_volume::ModelGrid::new(bounds, lipschitz, pixel, budget)
            .ok_or("Invalid preview bounds")?;
        let pack = |items: &EditList| {
            let corpus = EditCorpus::pack(items)?;
            hit_material::build_full(&self.device, items, &corpus)
        };
        // Prune distant geometry once per sample. Keep the ordered tapes for
        // painted or deformed lists and for scenes exceeding one tape's limits.
        let local =
            if list.len() <= 256 && !list.has_explicit_materials() && !list.has_deformation() {
                grid.filter_detail(&mut scene);
                sdf_core::brickmap::prune_value_exact(&scene, grid.domain())
                    .ok()
                    .and_then(|node| pack(&EditList::new(node)).ok())
            } else {
                None
            };
        let corpus = match local {
            Some(buffer) => buffer,
            None => pack(list)?,
        };
        // A released sculpt keeps the same target resolution, but sampling
        // every voxel of a complex operand at once can monopolize the GPU.
        let (initial, refine) = if quality == ModelPreviewQuality::Progressive && grid.side() > 44 {
            let quick =
                crate::sculpt_volume::ModelGrid::new(bounds, lipschitz, pixel, 44u32.pow(3))
                    .ok_or("Invalid preview bounds")?;
            if quick.side() < grid.side() {
                (quick, Some(grid))
            } else {
                (grid, None)
            }
        } else {
            (grid, None)
        };
        let side = initial.side();
        self.clear_sculpt_volume();
        self.capture_volume(revision, Vec::new(), Some(initial), corpus);
        if let Some(grid) = refine {
            self.stats.persistent_bytes += self
                .sculpt_volume
                .as_mut()
                .unwrap()
                .refine_model(&self.device, grid);
        }
        Ok(side)
    }

    /// Returns Some(true) once the sharper release has replaced the preview.
    pub fn advance_model_preview(&mut self) -> Option<bool> {
        self.sculpt_volume
            .as_mut()?
            .advance_model(&self.device, &self.queue)
    }

    fn capture_volume(
        &mut self,
        revision: RevisionRef,
        bounds: Vec<crate::sculpt_volume::CaptureBounds>,
        model_grid: Option<crate::sculpt_volume::ModelGrid>,
        corpus: wgpu::Buffer,
    ) {
        self.prepare_sculpt_volume();
        let scene_bindings = self.create_trace_bind_group_with(&corpus);
        self.stats.persistent_bytes += corpus.size();
        self.stats.persistent_bytes += self
            .sculpt_volume
            .as_mut()
            .expect("prepared sculpt volume")
            .reserve(&self.device, bounds.len() as u32);
        self.sculpt_volume
            .as_mut()
            .expect("prepared sculpt volume")
            .capture(
                &self.device,
                &self.queue,
                crate::sculpt_volume::Capture {
                    part_candidate: None,
                    surface_edits: 0,
                    part_bindings: None,
                    refinement: None,
                    model_grid,
                    patch: None,
                    stroke: None,
                    has_materials: revision.list.has_explicit_materials(),
                    revision,
                    commit: None,
                    bounds,
                    warp: None,
                    corpus,
                    scene_bindings,
                },
                self.hit_material_sampling,
            );
    }

    /// Set only the inverse map. The immutable captured field stays resident.
    pub fn set_sculpt_volume_warp(&mut self, warp: Option<sdf_core::Warp>) {
        if let Some(capture) = self
            .sculpt_volume
            .as_mut()
            .and_then(|volume| volume.capture.as_mut())
        {
            capture.warp = warp.filter(|warp| capture.accepts(*warp));
        }
    }

    /// Keep the pre-edit field and material corpus for this exact commit.
    /// The volume shader replaces the affected ray intervals, so it never
    /// warps an already deformed brick a second time.
    pub fn retain_sculpt_volume_for_commit(&mut self, revision: RevisionRef) {
        if let Some(capture) = self.sculpt_volume.as_mut().and_then(|v| v.capture.as_mut()) {
            capture.commit = Some(revision);
        }
    }

    /// Whether a nonempty preview still refers to the published scene.
    pub fn sculpt_volume_active(&self) -> bool {
        self.selection_active()
            || self
                .sculpt_volume
                .as_ref()
                .and_then(|volume| volume.capture.as_ref())
                .is_some_and(|capture| {
                    (capture.patch.is_some()
                        || capture.model_grid.is_some()
                        || capture.warp.is_some()
                        || capture.stroke.as_ref().is_some_and(|s| s.len() > 0))
                        && self.published_revision().is_some_and(|revision| {
                            Arc::ptr_eq(revision, &capture.revision)
                                || capture.stroke.as_ref().is_some_and(|s| {
                                    s.pending
                                        .iter()
                                        .any(|r| r.as_ptr() == Arc::as_ptr(revision))
                                })
                                || capture
                                    .commit
                                    .as_ref()
                                    .is_some_and(|commit| Arc::ptr_eq(revision, commit))
                        })
                })
    }

    /// End the gesture and release its revision corpus, keeping the warmed
    /// pipelines and reusable volume for the next press.
    pub fn clear_sculpt_volume(&mut self) {
        if let Some(cache) = &mut self.selection {
            cache.pose = None;
        }
        if let Some(capture) = self
            .sculpt_volume
            .as_mut()
            .and_then(|volume| volume.capture.take())
        {
            self.stats.persistent_bytes -= capture.corpus.size();
        }
    }

    /// Number of the revision the published stack bakes against.
    pub fn revision_number(&self) -> u64 {
        self.stream
            .as_ref()
            .map(|stream| stream.revision_number())
            .unwrap_or(0)
    }

    pub fn published_revision(&self) -> Option<&RevisionRef> {
        self.stream
            .as_ref()
            .and_then(|stream| stream.published_revision())
    }

    /// Why the last edit revision could not start, if it failed.
    pub fn failed_reason(&self) -> Option<&str> {
        self.stream
            .as_ref()
            .and_then(|stream| stream.failed_reason())
    }

    /// Clear a failed edit after the caller rebased on the published revision.
    pub fn clear_failed_reason(&mut self) {
        if let Some(stream) = self.stream.as_mut() {
            stream.clear_failed_edit();
        }
    }

    /// Published revision, cloned for a caller that wants to restore its state.
    pub fn published_revision_ref(&self) -> Option<RevisionRef> {
        self.published_revision().cloned()
    }

    /// World origin and brick size of one clipmap level, for debug overlays.
    pub fn level_frame(&self, index: usize) -> Option<(Vec3, f64)> {
        let level = self.plan.clipmap.level(index as u32)?;
        Some((level.origin(), level.brick_size()))
    }

    /// Re-queue a failed edit revision after its cause clears.
    pub fn retry_failed_edit(&mut self) -> bool {
        match self.stream.as_mut() {
            Some(stream) => stream.retry_failed_edit(),
            None => false,
        }
    }

    /// Authoritative fine-patch map entries retained on the CPU.
    pub fn detail_map(&self) -> Option<&[u32]> {
        self.detail.as_ref().map(|detail| detail.map())
    }

    /// Largest focus move one streaming recenter may chase, in metres.
    /// Select the CPU or GPU brick classifier at runtime.
    ///
    /// `On` also stops the CPU edit worker, so a transaction has exactly one
    /// planner. `Shadow` keeps the CPU planner and adds a comparison pass.
    pub fn set_classify_mode(&mut self, mode: ClassifyMode) -> Result<(), String> {
        if mode != ClassifyMode::Off && self.classifier.is_none() {
            self.classifier = Some(crate::classify::Classifier::new(
                &self.device,
                &self.queue,
                crate::classify::MAX_CANDIDATES,
            )?);
            self.bake_gpu_bind_groups = None;
        }
        self.classify_mode = mode;
        if let Some(stream) = self.stream.as_mut() {
            stream.set_gpu_classify(mode != ClassifyMode::Off);
        }
        Ok(())
    }

    pub fn classify_mode(&self) -> ClassifyMode {
        self.classify_mode
    }

    /// A submitted classifier batch still needs its result collected.
    pub fn classifier_batch_in_flight(&self) -> bool {
        self.pending_classification.is_some()
    }

    pub fn set_stream_focus_step(&mut self, step: f64) {
        if let Some(stream) = self.stream.as_mut() {
            stream.set_max_focus_step(step);
        }
    }

    /// Largest recenter that may share a transaction with an edit.
    pub fn set_combine_edit_limit(&mut self, limit: usize) {
        if let Some(stream) = self.stream.as_mut() {
            stream.set_combine_edit_limit(limit);
        }
    }

    pub fn set_interleave_camera_edits(&mut self, enabled: bool) {
        if let Some(stream) = self.stream.as_mut() {
            stream.set_interleave_camera_edits(enabled);
        }
    }

    pub fn set_split_recenter(&mut self, enabled: bool) {
        if let Some(stream) = self.stream.as_mut() {
            stream.set_split_recenter(enabled);
        }
    }

    pub fn set_latest_camera(&mut self, enabled: bool) {
        if let Some(stream) = self.stream.as_mut() {
            stream.set_latest_camera(enabled);
        }
    }

    /// Set the per-call edit scheduling cap. Interactivity keeps the default;
    /// a continuous animation raises it to publish a pose in one frame.
    pub fn set_edit_plan_chunk(&mut self, chunk: usize) {
        if let Some(stream) = self.stream.as_mut() {
            stream.set_edit_plan_chunk(chunk);
        }
    }

    /// Copy a coincident-lattice level's bricks instead of baking them twice.
    pub fn set_edit_alias_coincident(&mut self, enabled: bool) {
        self.edit_alias_coincident = enabled;
        if let Some(stream) = self.stream.as_mut() {
            stream.set_edit_alias_coincident(enabled);
        }
    }

    /// Threads the edit-planning worker may use; `0` picks from the machine.
    pub fn set_edit_worker_threads(&mut self, threads: usize) {
        self.edit_worker_threads = threads;
        if let Some(stream) = self.stream.as_mut() {
            stream.set_edit_worker_threads(threads);
        }
    }

    /// Reserve this many free slots after a conservative edit reservation; a
    /// large value makes a deliberate failure testable.
    pub fn set_edit_headroom(&mut self, headroom: usize) {
        if let Some(stream) = self.stream.as_mut() {
            stream.set_edit_headroom(headroom);
        }
    }

    /// Shared slot-pool counters, or `None` for a static renderer.
    pub fn atlas_stats(&self) -> Option<sdf_core::AtlasStats> {
        self.stream.as_ref().map(|stream| stream.atlas_stats())
    }

    /// Debug check of the published pointer grids: every reference is live and
    /// no slot is referenced twice.
    pub fn validate_stream(&self) -> Result<(), String> {
        match self.stream.as_ref() {
            Some(stream) => stream
                .validate_published()
                .map_err(|error| error.to_string()),
            None => Ok(()),
        }
    }

    /// Live slots in the shared atlas pool.
    pub fn atlas_in_use(&self) -> usize {
        self.stream
            .as_ref()
            .map(|stream| stream.atlas_in_use())
            .unwrap_or(self.stats.total_slots)
    }

    pub fn is_streaming(&self) -> bool {
        self.stream.is_some()
    }

    /// Raise or lower the entering-band cap for the live stream.
    pub fn set_stream_max_edge(&mut self, max_edge: usize) {
        if let Some(stream) = self.stream.as_mut() {
            stream.set_max_edge(max_edge);
        }
    }

    /// Radius the published stack can still cover.
    pub fn draw_distance(&self) -> f64 {
        self.stream
            .as_ref()
            .map(|stream| stream.clipmap().draw_distance())
            .unwrap_or_else(|| self.plan.clipmap.draw_distance())
    }

    pub fn has_world_fallback(&self) -> bool {
        self.plan.clipmap.world_fallback().is_some()
    }

    pub fn enable_world_pages(&mut self) -> bool {
        let enabled = self
            .stream
            .as_mut()
            .is_some_and(ClipmapStream::enable_world_pages);
        self.render_first_streaming = enabled;
        if enabled && std::env::var("SDF_STREAM_LOD_FADE").as_deref() == Ok("1") {
            self.enable_lod_fade();
        }
        enabled
    }

    /// Smooth compatible camera-only regional promotions over subsequent traces.
    pub fn enable_lod_fade(&mut self) {
        if self.lod_fade.is_none() {
            self.presentation_pipeline.take();
            self.actor_presentation_pipeline.take();
            self.trace_pipeline.take();
            if let Some(volume) = self.sculpt_volume.as_mut() {
                volume.trace_pipeline.take();
                volume.presentation_pipeline.take();
            }
            self.lod_fade = Some(Mutex::new(LodFade {
                remaining: HashMap::new(),
                packed: vec![0; self.stats.atlas_capacity.div_ceil(8)],
            }));
        }
    }

    /// Advance the camera-following update by at most `max_bricks` edge bricks.
    ///
    /// The published stack keeps rendering until every edge brick of the new
    /// window is baked; only then are the pointer grids and origins swapped.
    /// The revision the next transaction will bake against: the in-flight one,
    /// else the newest queued edit, else the published revision.
    fn target_revision(&self) -> Option<RevisionRef> {
        let stream = self.stream.as_ref()?;
        if stream.has_pending_update() {
            // A recenter-only transaction keeps baking the published revision
            // while the next edit waits in the queue.
            return stream
                .pending_revision()
                .cloned()
                .or_else(|| stream.published_revision().cloned())
                .or_else(|| self.revision.clone());
        }
        stream
            .published_revision()
            .cloned()
            .or_else(|| self.revision.clone())
    }

    /// Cache unquantized samples from the next streamed revision onward.
    /// The initial scene, classifier and detail-patch bakes stay unchanged.
    pub fn enable_incremental_baking(&mut self) {
        self.incremental_enabled = true;
    }

    /// Pack a revision's edit corpus and rebind the bake pipelines.
    ///
    /// Only the instruction/constant/info buffers and the bake bind groups are
    /// recreated; the atlas, level descriptors, and trace pipeline stay put.
    fn prepare_stream_corpus(&mut self, revision: &RevisionRef) -> Result<(), String> {
        if self.stream_bake.as_ref().is_some_and(|bake| {
            bake.revision == revision.number
                && std::sync::Arc::ptr_eq(&bake.revision_identity, revision)
        }) {
            return Ok(());
        }
        revision
            .list
            .validate_materials()
            .map_err(|error| format!("scene materials: {error}"))?;
        let had_materials = self.material_enabled;
        if self.material_samples != 0
            && revision.list.has_explicit_materials()
            && !self.material_enabled
        {
            self.enable_materials();
        }
        self.material_palette
            .write(&self.queue, revision.list.materials())
            .map_err(|error| format!("material palette: {error}"))?;
        let mut corpus = EditCorpus::pack_cached(&revision.list, &mut self.corpus_cache)?;
        let mut opk = corpus.opk.clone();
        if self.incremental_enabled && revision.list.has_deformation() {
            incremental::mapped_spheres(&revision.list, &mut opk, &mut corpus.consts);
        }
        let capacity_words = corpus.instrs.len() + STREAM_REFS;
        let bytes = (capacity_words * size_of::<u32>()) as u64;
        let max_binding = u64::from(self.device.limits().max_storage_buffer_binding_size);
        for (name, size) in [
            ("instructions", bytes),
            ("constants", (corpus.consts.len() * size_of::<f32>()) as u64),
            (
                "tape info",
                (corpus.info.len() * size_of::<crate::GpuTapeInfo>()) as u64,
            ),
        ] {
            if size > max_binding {
                return Err(format!(
                    "revision corpus {name} needs {size} bytes, the device allows {max_binding}                      per storage binding"
                ));
            }
        }
        let limits = StreamingLimits {
            max_jobs: STREAM_JOBS,
            max_ref_words: STREAM_REFS,
            max_instr_words: capacity_words,
        };
        corpus.validate_streaming(0, 0, limits)?;

        let instrs = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-revision-instrs"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&instrs, 0, bytemuck::cast_slice(&corpus.instrs));
        let consts = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-revision-consts"),
            size: (corpus.consts.len() * size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&consts, 0, bytemuck::cast_slice(&corpus.consts));
        let info = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-revision-info"),
            size: (corpus.info.len() * size_of::<crate::GpuTapeInfo>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&info, 0, bytemuck::cast_slice(&corpus.info));

        let deformation_spacing = max_sampled_deformation_spacing(&revision.list);
        if self.incremental_enabled {
            let adaptive = self.normal_atlas_enabled && deformation_spacing > 0.0;
            if self
                .incremental
                .as_ref()
                .is_none_or(|c| c.adaptive != adaptive)
            {
                let mut cache =
                    incremental::Cache::new(&self.device, self.material_samples, adaptive);
                if let Some(old) = self.incremental.take() {
                    self.stats.persistent_bytes -= old.buffer.size();
                    if adaptive {
                        cache.promote(&self.queue, &self.device, old);
                    }
                }
                self.stats.persistent_bytes += cache.buffer.size();
                self.incremental = Some(cache);
            }
            let cache = self.incremental.as_mut().expect("cache initialized");
            if let Some(old) = self.stream_bake.as_ref().filter(|old| {
                had_materials == self.material_enabled
                    && (old.deformation_spacing == deformation_spacing
                        || old.deformation_spacing == 0.0)
            }) {
                cache.advance(&old.revision_identity.list, &revision.list);
            } else {
                cache.clear();
            }
            cache.mapped_end = corpus
                .info
                .iter()
                .rposition(|info| crate::deform::field_address(info.registers) != 0)
                .map_or(0, |index| index as u32 + 1);
        }

        let mut bind_groups = Vec::with_capacity(self.bake_params.len());
        for level in 0..self.bake_params.len() {
            bind_groups.push(
                self.create_bake_bind_group(
                    &instrs,
                    &consts,
                    &info,
                    &self.bake_params[level],
                    self.incremental
                        .as_ref()
                        .map_or(&self._cells[level], |cache| &cache.buffer),
                ),
            );
        }
        let detail_bind_group = self.create_bake_bind_group(
            &instrs,
            &consts,
            &info,
            &self.detail_params,
            &self.detail_cells,
        );
        if std::env::var_os("SDF_STREAM_LOG").is_some() {
            eprintln!(
                "stream: packed corpus revision {} · {} edits · {} tape compiles total",
                revision.number, corpus.edits, self.corpus_cache.compiles
            );
        }
        self.bake_gpu_bind_groups = None;
        self.stream_bake = Some(StreamBake {
            instrs,
            _consts: consts,
            _info: info,
            bind_groups,
            detail_bind_group,
            ref_base_words: corpus.instrs.len(),
            info_slots: 0,
            opk,
            corpus,
            deformation_spacing,
            revision: revision.number,
            revision_identity: revision.clone(),
        });
        self.refresh_gpu_bake_bind_groups()?;
        Ok(())
    }

    /// Build the mode-4 bake bind groups for the current revision corpus and
    /// classifier buffers. Rebuilt whenever either changes.
    fn refresh_gpu_bake_bind_groups(&mut self) -> Result<(), String> {
        let (Some(bake), Some(classifier)) = (self.stream_bake.as_ref(), self.classifier.as_ref())
        else {
            self.bake_gpu_bind_groups = None;
            return Ok(());
        };
        let mut groups = Vec::with_capacity(self.bake_params.len());
        for params in &self.bake_params {
            groups.push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sdf-clipmap-bake-gpu-bg"),
                layout: &self.bake_gpu_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.meta.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.atlas_staging.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: bake.instrs.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: bake._consts.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: classifier.info_buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: wgpu::BindingResource::TextureView(&self.normal_atlas_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: classifier.refs_buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: classifier.job_arena_buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 17,
                        resource: wgpu::BindingResource::TextureView(&self.material_a_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 18,
                        resource: wgpu::BindingResource::TextureView(&self.material_b_view),
                    },
                    self.material_palette.entry(),
                ],
            }));
        }
        self.bake_gpu_bind_groups = Some(groups);
        Ok(())
    }

    fn atlas_staging_copy(&self, origin: wgpu::Origin3d) -> wgpu::TexelCopyBufferInfo<'_> {
        let pitch = atlas_row_pitch(self.atlas_side);
        let row = u64::from(origin.y) + u64::from(self.atlas_side) * u64::from(origin.z);
        wgpu::TexelCopyBufferInfo {
            buffer: &self.atlas_staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: u64::from(origin.x) + u64::from(pitch) * row,
                bytes_per_row: Some(pitch),
                rows_per_image: Some(self.atlas_side),
            },
        }
    }

    /// Row-run atlas copies for a reserved slot run set (§5.2).
    ///
    /// The middle of a run can cover whole rows in one copy per atlas slice.
    /// The CPU knows the runs before classification, so no per-brick slot list
    /// is needed.
    fn copy_slot_runs(&self, encoder: &mut wgpu::CommandEncoder, runs: &[sdf_core::SlotRun]) {
        let per_axis = self.atlas_side / 8;
        let tiles = per_axis * per_axis * per_axis;
        for run in runs {
            let mut slot = run.base;
            let mut left = run.len;
            while left > 0 {
                let tile = slot % tiles;
                let tx = tile % per_axis;
                let ty = (tile / per_axis) % per_axis;
                let tz = tile / (per_axis * per_axis);
                let (width, height) = if tx == 0 && left >= per_axis {
                    (per_axis, (left / per_axis).min(per_axis - ty))
                } else {
                    (left.min(per_axis - tx), 1)
                };
                let x = tx * 8;
                let y = ty * 8;
                let z = tz * 8;
                encoder.copy_buffer_to_texture(
                    self.atlas_staging_copy(wgpu::Origin3d { x, y, z }),
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.atlas,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: width * 8,
                        height: height * 8,
                        depth_or_array_layers: 8,
                    },
                );
                slot += width * height;
                left -= width * height;
            }
        }
    }

    fn create_bake_bind_group(
        &self,
        instrs: &wgpu::Buffer,
        consts: &wgpu::Buffer,
        info: &wgpu::Buffer,
        params: &wgpu::Buffer,
        cells: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf-clipmap-revision-bake-bindings"),
            layout: &self.bake_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: instrs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: consts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cells.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.meta.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.atlas_staging.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: instrs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: consts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: info.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::TextureView(&self.normal_atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: wgpu::BindingResource::TextureView(&self.material_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 18,
                    resource: wgpu::BindingResource::TextureView(&self.material_b_view),
                },
                self.material_palette.entry(),
            ],
        })
    }

    /// Plan the in-flight revision's fine-patch work once. Returns a failure
    /// reason; the caller abandons the whole transaction in that case.
    fn prepare_pending_detail(&mut self) -> Option<String> {
        if self.detail.is_none() || self.pending_detail.is_some() {
            return None;
        }
        let (revision, scope, published) = {
            let stream = self.stream.as_ref()?;
            let revision = stream.pending_revision()?.clone();
            let scope = stream.pending_scope()?;
            (revision, scope, stream.published_revision().cloned())
        };
        if scope == RevisionScope::Unchanged {
            return None;
        }
        let proof_edits =
            sdf_core::revision::proof_edits_for(published.as_deref(), &revision, &revision.changes);
        let runtime = self.detail.as_mut()?;
        let allocator = self.stream.as_mut()?.allocator_mut();
        match runtime.plan_changes(
            &revision.scene,
            &revision.list,
            &revision.index,
            &revision.changes,
            scope,
            revision.lipschitz,
            revision.number,
            &proof_edits,
            allocator,
        ) {
            Ok(pending) => {
                let allocations = pending.allocations.clone();
                if let Some(stream) = self.stream.as_mut() {
                    stream.track_allocations(&allocations);
                }
                self.pending_detail = Some(pending);
                self.detail_cursor = 0;
                None
            }
            Err(error) => Some(error),
        }
    }

    fn detail_ready(&self) -> bool {
        self.pending_detail
            .as_ref()
            .is_none_or(|pending| self.detail_cursor >= pending.jobs.len())
    }

    /// Submit at most `budget` fine-patch bakes from the staged revision.
    fn bake_pending_detail(&mut self, budget: usize) -> Result<usize, String> {
        let Some(pending) = self.pending_detail.as_ref() else {
            return Ok(0);
        };
        let total = pending.jobs.len();
        if self.detail_cursor >= total {
            return Ok(0);
        }
        let end = (self.detail_cursor + budget.clamp(1, STREAM_DETAIL_JOBS)).min(total);
        let jobs: Vec<DetailBakeJob> = pending.jobs[self.detail_cursor..end].to_vec();
        let tile_side = self
            .detail
            .as_ref()
            .ok_or_else(|| "detail jobs without a patch runtime".to_string())?
            .tile_side();
        let mut start = 0usize;
        while start < jobs.len() {
            let tile = jobs[start].tile;
            let mut stop = start + 1;
            while stop < jobs.len() && jobs[stop].tile == tile {
                stop += 1;
            }
            self.bake_detail_batch(tile, tile_side, &jobs[start..stop])?;
            start = stop;
        }
        let baked = end - self.detail_cursor;
        self.detail_cursor = end;
        Ok(baked)
    }

    /// One dispatch and 8³ atlas copy per fine brick.
    fn bake_detail_batch(
        &mut self,
        tile: [i64; 3],
        tile_side: f64,
        jobs: &[DetailBakeJob],
    ) -> Result<(), String> {
        if jobs.is_empty() {
            return Ok(());
        }
        for chunk in jobs.chunks(STREAM_DETAIL_JOBS) {
            let bind_group = self
                .stream_bake
                .as_ref()
                .ok_or_else(|| "detail bake without a revision corpus".to_string())?
                .detail_bind_group
                .clone();
            let instrs = self.stream_bake.as_ref().expect("checked").instrs.clone();
            let ref_base = self.stream_bake.as_ref().expect("checked").ref_base_words / 2;
            let (opk_table, corpus_revision, corpus_edits) = {
                let bake = self
                    .stream_bake
                    .as_ref()
                    .ok_or_else(|| "detail bake without a revision corpus".to_string())?;
                (bake.opk.clone(), bake.revision, bake.opk.len())
            };
            if let Some(job) = chunk.first() {
                if job.revision != corpus_revision {
                    return Err(format!(
                        "detail job revision {} is baked with the revision {} corpus",
                        job.revision, corpus_revision
                    ));
                }
            }
            let mut job_words: Vec<u32> = Vec::with_capacity(chunk.len() * 4);
            let mut refs: Vec<u32> = Vec::new();
            for job in chunk {
                let first = (ref_base + refs.len() / 2) as u32;
                for &id in &job.active {
                    let opk = opk_table
                        .get(id as usize)
                        .copied()
                        .ok_or_else(|| {
                            format!(
                                "edit {id} is outside the revision {corpus_revision} corpus                                  ({corpus_edits} edits)"
                            )
                        })?;
                    refs.push(id);
                    refs.push(opk);
                }
                job_words.push(job.slot);
                job_words.push(job.cell);
                job_words.push(first);
                job_words.push(job.active.len() as u32);
            }
            if refs.len() > STREAM_REFS {
                return Err(format!(
                    "detail bake needs {} reference words, the buffer holds {STREAM_REFS}",
                    refs.len()
                ));
            }
            self.queue
                .write_buffer(&self.detail_cells, 0, bytemuck::cast_slice(&job_words));
            self.queue.write_buffer(
                &instrs,
                (ref_base * 2 * size_of::<u32>()) as u64,
                bytemuck::cast_slice(&refs),
            );
            let origin = sdf_core::Vec3::new(
                tile[0] as f64 * tile_side,
                tile[1] as f64 * tile_side,
                tile[2] as f64 * tile_side,
            );
            let params = BakeParams {
                grid_min: [origin.x as f32, origin.y as f32, origin.z as f32, 1.0],
                grid_extent: [tile_side as f32, tile_side as f32, tile_side as f32, 0.0],
                grid_info: [sdf_core::detail::DETAIL_TILE_CELLS, 0, 0, self.atlas_side],
                bake_info: [3, 0, chunk.len() as u32, 0],
                normal_info: self.normal_bake_info(),
            };
            self.queue
                .write_buffer(&self.detail_params, 0, bytemuck::bytes_of(&params));
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sdf-clipmap-detail-bake"),
                });
            {
                let count = chunk.len() as u32;
                let mut timers = self.timers.as_ref().and_then(|timers| timers.lock().ok());
                let timestamp_writes = timers.as_deref_mut().and_then(|timers| {
                    timers.compute_pass_timestamps(GpuSpanKind::DetailBake, count)
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sdf-clipmap-detail-bake-pass"),
                    timestamp_writes,
                });
                pass.set_pipeline(&self.bake_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(count.min(65535), count.div_ceil(65535), 1);
            }
            self.copy_bricks(&mut encoder, chunk.iter().map(|job| job.slot));
            self.queue.submit(Some(encoder.finish()));
        }
        Ok(())
    }

    /// Copy each baked brick's 8³ staging region into its atlas slot.
    fn copy_bricks(&self, encoder: &mut wgpu::CommandEncoder, slots: impl Iterator<Item = u32>) {
        let per_axis = self.atlas_side / 8;
        for slot in slots {
            let x = (slot % per_axis) * 8;
            let y = ((slot / per_axis) % per_axis) * 8;
            let z = (slot / (per_axis * per_axis)) * 8;
            encoder.copy_buffer_to_texture(
                self.atlas_staging_copy(wgpu::Origin3d { x, y, z }),
                wgpu::TexelCopyTextureInfo {
                    texture: &self.atlas,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: 8,
                    height: 8,
                    depth_or_array_layers: 8,
                },
            );
        }
    }

    /// Advance the camera-following update and any pending edit revision.
    ///
    /// The published stack keeps rendering until every level brick and fine
    /// patch of the frozen revision has been baked and submitted; only then are
    /// the pointer grids and the patch map published together.
    /// Admit the queued revision and start its edit worker before the caller
    /// renders the current published frame. Returns false when there is no
    /// queued edit to start.
    pub fn prefetch_queued_edit(&mut self, eye: Vec3, forward: Vec3, fov_y: f64) -> bool {
        self.prefetch_queued_edit_timed(eye, forward, fov_y).0
    }

    /// The one-ahead prefetch hook, split into its camera and worker halves.
    ///
    /// The animation path calls this immediately after submitting the frame's
    /// trace. It is synchronous: `update_camera` may plan a recenter, then
    /// `start_queued_edit_worker` prepares and spawns the edit worker. Returning
    /// both times keeps that cost visible instead of hiding it in the frame.
    pub fn prefetch_queued_edit_timed(
        &mut self,
        eye: Vec3,
        forward: Vec3,
        fov_y: f64,
    ) -> (bool, f64, f64) {
        if self.pending_classification.is_some() {
            return (false, 0.0, 0.0);
        }
        let Some(stream) = self.stream.as_mut() else {
            return (false, 0.0, 0.0);
        };
        let base_extent = self
            .plan
            .clipmap
            .level(0)
            .map_or(sdf_core::clipmap::DEFAULT_BASE_EXTENT, |level| {
                level.extent()
            });
        let focus = self
            .stream_focus
            .unwrap_or_else(|| eye + forward.normalize_or_zero() * (self.focus_bias * base_extent));
        let view = StreamView::new(eye, forward, fov_y, self.presentation_aspect);
        // Diagnostic switch for the experiment in docs/phase8-implementation-plan.md:
        // the following stream_step calls update_camera anyway, so skipping it
        // here shows whether the early camera plan is useful or just serial.
        let skip_camera = std::env::var("SDF_PREFETCH_CAMERA").as_deref() == Ok("0");
        let camera_started = Instant::now();
        if !skip_camera {
            stream.update_camera(view, focus);
        }
        let camera_ms = camera_started.elapsed().as_secs_f64() * 1000.0;
        let worker_started = Instant::now();
        let started = stream.start_queued_edit_worker();
        let worker_ms = worker_started.elapsed().as_secs_f64() * 1000.0;
        (started, camera_ms, worker_ms)
    }

    pub fn stream_step(
        &mut self,
        _scene: &Node,
        eye: Vec3,
        forward: Vec3,
        fov_y: f64,
        max_bricks: usize,
    ) -> Result<StreamStep, String> {
        self.advance_stream(eye, forward, fov_y, max_bricks, false, None)
    }

    /// Advance streaming in a frame loop. GPU classification submits at most
    /// one budgeted batch and collects it on a later step without a GPU wait.
    pub fn stream_step_interactive(
        &mut self,
        eye: Vec3,
        forward: Vec3,
        fov_y: f64,
        max_bricks: usize,
    ) -> Result<StreamStep, String> {
        self.advance_stream(eye, forward, fov_y, max_bricks, true, None)
    }

    /// Advance the CPU planner and bake its jobs for an admitted transaction.
    /// Admission, detail work, publication, and retirement stay on the frame path.
    pub fn stream_step_between_frames(
        &mut self,
        eye: Vec3,
        forward: Vec3,
        fov_y: f64,
        max_bricks: usize,
        plan_cap: std::time::Duration,
    ) -> Result<StreamStep, String> {
        if self.classify_mode != ClassifyMode::Off {
            return Err("between-frame streaming requires CPU planning".into());
        }
        self.advance_stream(eye, forward, fov_y, max_bricks, true, Some(plan_cap))
    }

    /// Submit the one background classifier batch offered by the last interactive
    /// step. Call after queuing the trace and compositor, or after the headless
    /// trace. Errors are handled by the next stream step's transaction cleanup.
    pub fn submit_background_streaming(&mut self) -> Option<ClassifierSubmission> {
        let budget = self.deferred_classifier_budget.take()?;
        let free = self.stream.as_ref().expect("streaming").atlas_stats().free;
        let result = self.queue_classification(budget.min(free));
        self.finish_background_gpu_frame();
        match result {
            Ok(submission) => submission.map(|(timing, _)| timing),
            Err(error) => {
                self.deferred_classifier_error = Some(error);
                None
            }
        }
    }

    fn advance_stream(
        &mut self,
        eye: Vec3,
        forward: Vec3,
        fov_y: f64,
        max_bricks: usize,
        interactive: bool,
        between_frames: Option<std::time::Duration>,
    ) -> Result<StreamStep, String> {
        if self.stream.is_none() {
            return Err("clipmap renderer is not streaming".to_string());
        }
        // Apply any completed sample-bound readback before this revision's
        // dominance proof. It never blocks; until it arrives the proof uses
        // the conservative field intervals.
        self.poll_sample_bounds();
        let profile = std::env::var_os("SDF_STREAM_PROFILE").is_some();
        let profile_start = Instant::now();
        self.deferred_classifier_budget = None;
        // Build-time bake numbers must not leak into a frame that baked nothing.
        self.stats.bake_ms = 0.0;
        let mut bake_levels = Vec::new();
        let mut classify_baked = 0;
        let (mut classifier_completed, mut failed) =
            match self.poll_classification(&mut bake_levels, &mut classify_baked) {
                Ok(completed) => (completed, None),
                Err(error) => (None, Some(error)),
            };
        failed = failed.or(self.deferred_classifier_error.take());
        let mut classifier_submitted = None;
        // Keep the batch attached to the same clipmap and revision until its
        // results arrive. Camera admission can retarget, park, or replace it.
        let awaiting_classification = self.pending_classification.is_some();
        let forward = forward.normalize_or_zero();
        let level0 = self.plan.clipmap.level(0);
        let base_extent = level0.map_or(sdf_core::clipmap::DEFAULT_BASE_EXTENT, |level| {
            level.extent()
        });
        let mut focus = self
            .stream_focus
            .unwrap_or_else(|| eye + forward * (self.focus_bias * base_extent));
        if between_frames.is_none() && interactive && self.render_first_streaming {
            self.collect_page_feedback(eye, forward, base_extent);
            let now = Instant::now();
            if let Some((last, old_eye, old_forward)) =
                self.previous_stream_view.replace((now, eye, forward))
            {
                let travel = eye - old_eye;
                let distance = travel.length();
                let seconds = now.duration_since(last).as_secs_f64().max(1.0 / 240.0);
                if distance > 2.0 * base_extent || old_forward.dot(forward) < 0.5 {
                    self.stream
                        .as_mut()
                        .expect("streaming")
                        .set_world_page_requests([]);
                } else if distance / seconds >= 8.0 {
                    // Lead the sprint within the fine window's footprint.
                    // Large discontinuities above use the destination directly.
                    let ahead = (distance / seconds * 0.10).min(base_extent * 0.25);
                    focus += travel * (ahead / distance);
                }
            }
        }
        let view = StreamView::new(eye, forward, fov_y, self.presentation_aspect);

        let recenter_started = Instant::now();
        let queued_before = self
            .stream
            .as_ref()
            .expect("checked above")
            .queued_revisions();
        let skipped_before = self.stream.as_ref().expect("checked above").stats().skipped;
        // Present the complete fallback immediately. Give the first metadata
        // map a few frames to arrive before spending a batch on unknowns.
        // Never block the GPU, a queued edit or subsequent camera work.
        let waiting_for_estimates = self.initial_estimate_polls > 0
            && self.sample_bounds_pending.is_some()
            && queued_before == 0;
        self.initial_estimate_polls = if waiting_for_estimates {
            self.initial_estimate_polls - 1
        } else {
            0
        };
        let mut started = if between_frames.is_none()
            && failed.is_none()
            && !awaiting_classification
            && !waiting_for_estimates
        {
            self.stream
                .as_mut()
                .expect("checked above")
                .update_camera(view, focus)
        } else {
            None
        };
        let mut recenter_ms = recenter_started.elapsed().as_secs_f64() * 1000.0;
        let mut published = None;
        let mut publish_ms = 0.0;
        // Let camera admission discard obsolete coverage first. Then publish a
        // completed region before planning so the same redraw can refill the
        // classifier. Keep origin moves and edit revisions on the usual path.
        if between_frames.is_none()
            && interactive
            && classifier_completed.is_some()
            && failed.is_none()
            && self.detail_ready()
            && self
                .stream
                .as_ref()
                .expect("stream")
                .regional_publication_ready()
        {
            let publish_started = Instant::now();
            match self.publish_stream() {
                Ok(publication) => published = Some(publication),
                Err(error) => failed = Some(error),
            }
            publish_ms = publish_started.elapsed().as_secs_f64() * 1000.0;
            if published.is_some() && started.is_none() {
                let recenter_started = Instant::now();
                started = self
                    .stream
                    .as_mut()
                    .expect("stream")
                    .update_camera(view, focus);
                recenter_ms += recenter_started.elapsed().as_secs_f64() * 1000.0;
            }
        }
        if std::env::var_os("SDF_STREAM_LOG").is_some() {
            if started.is_some() {
                self.stream_update_started = Some(Instant::now());
            }
            if let Some(started) = started {
                eprintln!(
                    "stream: transaction at ({:.2}, {:.2}, {:.2}) · {} levels · {} edge · {} \
                     edit changes",
                    focus.x,
                    focus.y,
                    focus.z,
                    started.level_moves,
                    started.edge,
                    started.edit_changes
                );
            } else if self.stream.as_ref().expect("stream").stats().skipped > skipped_before {
                eprintln!(
                    "stream: skipped at ({:.2}, {:.2}, {:.2}) · {} skipped so far",
                    focus.x,
                    focus.y,
                    focus.z,
                    self.stream.as_ref().expect("stream").stats().skipped
                );
            }
        }

        // Admission may reserve this turn for camera progress while an edit
        // waits. Bind the admitted scene, never the merely queued target.
        let corpus_started = Instant::now();
        if failed.is_none() && !awaiting_classification {
            if let Some(target) = self.target_revision() {
                self.prepare_stream_corpus(&target)?;
            }
        }
        let corpus_ms = corpus_started.elapsed().as_secs_f64() * 1000.0;
        let deformed_scene = self
            .stream_bake
            .as_ref()
            .is_some_and(|bake| bake.corpus.has_deformation());
        if deformed_scene {
            self.seed_sample_bounds_from_published();
        } else if self.stream_bake.is_some() {
            // A later deformation may arrive after camera/edits baked new
            // bricks without sample bounds. Seed those on the next field.
            self.sample_bounds_seeded = false;
        }

        let profile_maybe = profile_start.elapsed().as_secs_f64() * 1000.0;
        let stream = self.stream.as_ref().expect("stream");
        if stream.queued_revisions() < queued_before && started.is_none() {
            // The queue was consumed but no transaction started: the stream
            // refused the revision before staging and kept the published stack.
            failed = stream.failed_reason().map(str::to_string);
        }
        let detail_started = Instant::now();
        let can_advance =
            !awaiting_classification && self.stream.as_ref().expect("stream").has_pending_update();
        if between_frames.is_none() && failed.is_none() && can_advance {
            failed = self.prepare_pending_detail();
        }
        let detail_prepare_ms = detail_started.elapsed().as_secs_f64() * 1000.0;
        let detail_bake_started = Instant::now();
        let mut detail_baked = 0usize;
        if between_frames.is_none() && failed.is_none() && can_advance {
            match self.bake_pending_detail(max_bricks.min(STREAM_DETAIL_JOBS)) {
                Ok(count) => detail_baked = count,
                Err(error) => failed = Some(error),
            }
        }
        let detail_ms = detail_started.elapsed().as_secs_f64() * 1000.0;
        let detail_bake_ms = detail_bake_started.elapsed().as_secs_f64() * 1000.0;

        let plan_started = Instant::now();
        let stream = self.stream.as_ref().expect("stream");
        let active_edit_revision = stream.pending_revision().map(|revision| revision.number);
        let clock = stream.clock();
        let deadline_start = clock.map(Clock::now);
        let camera_work_budget_ms = self
            .camera_work_budget_ms
            .filter(|_| stream.can_budget_camera_work());
        let published_clipmap = stream.clipmap();
        // Outside the moving stack, the fixed map is cheap to render and
        // destination boxes are mostly empty. Let the CPU's hierarchical
        // planner skip those boxes while the pinned map covers the view.
        let teleport_catchup = camera_work_budget_ms.is_some()
            && self.teleport_plan_budget_ms > 0.0
            && published_clipmap.world_fallback().is_some()
            && published_clipmap.region_levels() < published_clipmap.config().levels as usize
            && published_clipmap
                .level(published_clipmap.config().levels - 1)
                .is_some_and(|outer| !outer.aabb().contains(eye));
        let plan_budget_ms = camera_work_budget_ms
            .map(|budget| {
                if teleport_catchup {
                    budget.max(self.teleport_plan_budget_ms)
                } else {
                    budget
                }
            })
            .unwrap_or(self.stream_plan_budget_ms);
        let plan_budget_ms = between_frames.map_or(plan_budget_ms, |cap| {
            plan_budget_ms.min(cap.saturating_sub(profile_start.elapsed()).as_secs_f64() * 1000.0)
        });
        let deadline = deadline_start
            .map(|start| start + std::time::Duration::from_secs_f64(plan_budget_ms / 1000.0));
        let can_plan = || {
            plan_budget_ms > 0.0
                && clock
                    .zip(deadline)
                    .is_none_or(|(clock, end)| clock.now() < end)
        };
        let mut jobs: Vec<StreamJob> = Vec::new();
        let mut plan_ms = 0.0;
        let mut plan_calls = 0usize;
        let mut plan_cells_resolved = 0usize;
        let mut plan_deadline_reached = false;
        let mut plan_timings =
            (self.measure_plan_timings || self.profile_box_occupancy).then(|| PlanTimings {
                box_occupancy: self
                    .profile_box_occupancy
                    .then(BoxOccupancyProfile::default),
                ..Default::default()
            });
        let classify_on = self.classify_mode == ClassifyMode::On
            && self.classifier.is_some()
            && !teleport_catchup
            && !stream.has_pending_camera_scan()
            && self
                .stream_bake
                .as_ref()
                .is_some_and(|bake| !bake.corpus.has_deformation());
        if failed.is_none() && classify_on && can_advance {
            let classify_started = Instant::now();
            // Every candidate may become a bake job, so budget candidates
            // before encoding any GPU work for this frame.
            let budget = if interactive {
                max_bricks.min(self.classify_cap)
            } else {
                self.classify_cap
            };
            if interactive && self.render_first_streaming {
                let cap = self.background_candidate_cap.load(Ordering::Relaxed);
                self.deferred_classifier_budget = Some(budget.min(cap));
            } else {
                match self.classify_and_bake(
                    budget,
                    interactive,
                    &mut bake_levels,
                    &mut classify_baked,
                    &mut classifier_completed,
                ) {
                    Ok(submitted) => classifier_submitted = submitted,
                    Err(error) => failed = Some(error),
                }
            }
            plan_ms = classify_started.elapsed().as_secs_f64() * 1000.0;
        }
        if !classify_on && failed.is_none() && can_advance {
            let revision = self
                .stream
                .as_ref()
                .expect("stream")
                .pending_revision()
                .cloned()
                .or_else(|| self.revision.clone())
                .ok_or_else(|| "streaming renderer has no scene revision".to_string())?;
            let budget_camera_work = camera_work_budget_ms.is_some();
            let timed_edit = self
                .stream
                .as_ref()
                .expect("stream")
                .pending_revision()
                .is_some();
            // A pure edit is already bounded by the cooperative edit deadline.
            // Give it enough cells to publish in one frame instead of pacing
            // the deformation preview behind the camera's streaming budget.
            let mut remaining = edit_step_cells(
                max_bricks,
                self.stream_edit_cells,
                interactive,
                between_frames.is_some(),
                timed_edit,
                budget_camera_work,
            );
            let mut plan_call_ms = 0.0_f64;
            let pending_before_loop = self
                .stream
                .as_ref()
                .expect("checked above")
                .pending_bricks();
            while remaining > 0 && can_plan() {
                let cells = remaining.min(4096);
                let budget = if budget_camera_work {
                    PlanBudget::CameraWork {
                        checks: remaining,
                        deadline,
                    }
                } else if timed_edit {
                    PlanBudget::EditWork { cells, deadline }
                } else {
                    PlanBudget::Cells(cells)
                };
                let before = self
                    .stream
                    .as_ref()
                    .expect("checked above")
                    .pending_bricks();
                let call_started = Instant::now();
                let planned = {
                    let stream = self.stream.as_mut().expect("checked above");
                    stream.plan_pending_with_budget(
                        &revision.scene,
                        &revision.list,
                        &revision.index,
                        view,
                        budget,
                        plan_timings.as_mut(),
                    )
                };
                plan_call_ms += call_started.elapsed().as_secs_f64() * 1000.0;
                plan_calls += 1;
                let batch = match planned {
                    Ok(batch) => batch,
                    Err(error) => {
                        failed = Some(format!("clipmap edge plan: {error}"));
                        break;
                    }
                };
                let after = self
                    .stream
                    .as_ref()
                    .expect("checked above")
                    .pending_bricks();
                plan_cells_resolved += before.saturating_sub(after);
                remaining = remaining.saturating_sub(before.saturating_sub(after));
                jobs.extend(batch);
                if budget_camera_work || (timed_edit && deadline.is_none()) || after == before {
                    break;
                }
            }
            plan_deadline_reached = clock
                .zip(deadline)
                .is_some_and(|(clock, end)| clock.now() >= end);
            plan_ms = plan_started.elapsed().as_secs_f64() * 1000.0;
            if profile {
                eprintln!(
                    "profile plan loop: {plan_calls} calls · {plan_cells_resolved}/{pending_before_loop} \
                     cells in {plan_call_ms:.1} ms · loop total {plan_ms:.1} ms · remaining {} · deadline now {}",
                    self.stream.as_ref().expect("stream").pending_bricks(),
                    can_plan(),
                );
            }
            let bake_wall_started = Instant::now();
            if failed.is_none() && !jobs.is_empty() {
                match self.bake_stream_jobs(&jobs) {
                    Ok(levels) => {
                        bake_levels.extend(levels);
                        if let Some(stream) = self.stream.as_mut() {
                            if let Err(error) = stream.acknowledge(&jobs) {
                                failed = Some(format!("clipmap acknowledge: {error}"));
                            }
                        }
                    }
                    Err(error) => failed = Some(error),
                }
            }
            if profile {
                eprintln!(
                    "profile plan bake: {} jobs · wall {:.1} ms · stats {:.1} ms · pending after {}",
                    jobs.len(),
                    bake_wall_started.elapsed().as_secs_f64() * 1000.0,
                    self.stats.bake_ms,
                    self.stream.as_ref().expect("stream").pending_bricks(),
                );
            }
            if (deformed_scene || self.estimate_geometry) && failed.is_none() && !jobs.is_empty() {
                self.queue_sample_bounds(&jobs, deformed_scene);
                self.start_sample_bounds_readback();
            }
        }
        if self.classify_mode == ClassifyMode::Shadow && failed.is_none() && !jobs.is_empty() {
            if let Err(error) = self.shadow_classify(&jobs) {
                if std::env::var_os("SDF_GPU_CLASSIFY_DEBUG").is_some() {
                    eprintln!("classify shadow failed: {error}");
                }
            }
        }
        if let Some(reason) = &failed {
            // A packing error can leave reservations without a submitted bake.
            if let Some(cache) = &mut self.incremental {
                cache.clear();
            }
            // Abandon the staged transaction and keep the current publication.
            self.pending_detail = None;
            self.detail_cursor = 0;
            if let Some(stream) = self.stream.as_mut() {
                stream.abort_pending(reason.clone());
            }
        }

        let pending = self.stream.as_ref().expect("stream").pending_bricks()
            + self
                .pending_classification
                .as_ref()
                .map_or(0, |work| work.batch.cells.len());
        let ready = between_frames.is_none()
            && published.is_none()
            && failed.is_none()
            && self.pending_classification.is_none()
            && self.stream.as_ref().expect("stream").ready_to_publish()
            && self.detail_ready()
            && self.selection_allows_publication();
        if ready {
            let publish_started = Instant::now();
            match self.publish_stream() {
                Ok(publication) => published = Some(publication),
                Err(error) => failed = Some(error),
            }
            publish_ms = publish_started.elapsed().as_secs_f64() * 1000.0;
        }
        if between_frames.is_none() && published.is_none() && failed.is_none() {
            // Reclaim retired slots with frame/submission progress.
            self.stream.as_mut().expect("stream").tick();
        }
        if profile {
            let total = profile_start.elapsed().as_secs_f64() * 1000.0;
            let bake = self.stats.bake_ms;
            if total > 2.0 {
                eprintln!(
                    "profile: corpus {corpus_ms:.1} · maybe {profile_maybe:.1} · detail \
                     {detail_ms:.1} (prepare {detail_prepare_ms:.1}, submit {detail_bake_ms:.1}) · \
                     plan {plan_ms:.1} · bake {bake:.1} · publish {publish_ms:.1} · total {total:.1} ms"
                );
            }
        }
        let detail_remaining = self
            .pending_detail
            .as_ref()
            .map(|pending| pending.jobs.len().saturating_sub(self.detail_cursor))
            .unwrap_or(0);
        let edit_worker = self
            .stream
            .as_mut()
            .and_then(ClipmapStream::take_edit_worker_report);
        let stream = self.stream.as_ref().expect("stream");
        Ok(StreamStep {
            started,
            planned: jobs.len() + classify_baked,
            baked: jobs.len() + detail_baked + classify_baked,
            published,
            pending: pending + stream.parked_camera_bricks(),
            atlas_in_use: stream.atlas_in_use(),
            camera_pending: stream.has_deferred_camera_work(focus),
            stream: stream.stats(),
            recenter_ms,
            plan_ms,
            plan_timings,
            plan_budget_ms,
            plan_calls,
            plan_cells_resolved,
            plan_deadline_reached,
            bake_ms: self.stats.bake_ms,
            corpus_ms,
            detail_ms,
            detail_prepare_ms,
            detail_bake_ms,
            publish_ms,
            classifier_submitted,
            classifier_completed,
            classifier_waiting: self.pending_classification.is_some(),
            focus_lag: (eye - self.plan.clipmap.focus()).length(),
            requested_focus: focus,
            detail_baked,
            detail_remaining,
            revision: stream.revision_number(),
            active_edit_revision,
            queued_revisions: stream.queued_revisions(),
            pending_work: stream.has_pending_work()
                || self
                    .lod_fade
                    .as_ref()
                    .is_some_and(|fade| fade.lock().is_ok_and(|fade| fade.is_active())),
            failed,
            bake_levels,
            edit_worker,
        })
    }

    /// Classify, compact, bake, and copy atlas slots in one submission.
    fn classify_and_bake(
        &mut self,
        max_cells: usize,
        interactive: bool,
        bake_stats: &mut Vec<LevelBakeStats>,
        baked: &mut usize,
        completed: &mut Option<ClassifierCompletion>,
    ) -> Result<Option<ClassifierSubmission>, String> {
        let Some((timing, submission)) = self.queue_classification(max_cells)? else {
            return Ok(None);
        };
        if interactive {
            return Ok(Some(timing));
        }
        // Offline callers can drain the stream without a frame loop.
        let wait_started = Instant::now();
        let wait = self
            .device
            .poll(wgpu::PollType::WaitForSubmissionIndex(submission));
        self.stats.bake_ms += wait_started.elapsed().as_secs_f64() * 1000.0;
        if let Err(error) = wait {
            self.abort_classification();
            return Err(format!("classifier poll failed: {error:?}"));
        }
        *completed = self.poll_classification(bake_stats, baked)?;
        if self.pending_classification.is_some() {
            self.abort_classification();
            return Err(
                "classifier readback was unavailable after its submission completed".into(),
            );
        }
        Ok(Some(timing))
    }

    fn queue_classification(
        &mut self,
        max_cells: usize,
    ) -> Result<Option<(ClassifierSubmission, wgpu::SubmissionIndex)>, String> {
        let stream = self.stream.as_mut().expect("streaming");
        let Some(batch) = stream
            .take_classify_batch(max_cells, crate::classify::MAX_RUNS)
            .map_err(|error| format!("classify batch: {error}"))?
        else {
            return Ok(None);
        };
        if batch.cells.is_empty() {
            // Account for already resident camera cells outside the GPU batch.
            return stream
                .commit_classified(&batch, &[])
                .map(|_| None)
                .map_err(|error| format!("classify commit: {error}"));
        }

        let started = Instant::now();
        let (submission, readback) = match self.submit_classification(&batch) {
            Ok(submitted) => submitted,
            Err(error) => {
                self.stream
                    .as_mut()
                    .expect("streaming")
                    .abort_classify(&batch);
                return Err(error);
            }
        };
        let timing = ClassifierSubmission {
            submitted_at: Instant::now(),
            candidates: batch.cells.len(),
        };
        self.pending_classification = Some(PendingClassification {
            batch,
            readback,
            submission: timing,
        });
        self.stats.bake_ms += started.elapsed().as_secs_f64() * 1000.0;
        Ok(Some((timing, submission)))
    }

    fn submit_classification(
        &mut self,
        batch: &ClassifyBatch,
    ) -> Result<(wgpu::SubmissionIndex, crate::classify::ClassifyReadback), String> {
        if self.bake_gpu_bind_groups.is_none() {
            self.refresh_gpu_bake_bind_groups()?;
        }

        let levels: Vec<crate::classify::ClassifyLevel> = batch
            .levels
            .iter()
            .map(|level| crate::classify::ClassifyLevel {
                origin: [
                    level.origin.x as f32,
                    level.origin.y as f32,
                    level.origin.z as f32,
                ],
                brick_size: level.brick_size as f32,
                cell_start: level.cell_start,
                cell_count: level.cell_count,
                grid: level.grid,
            })
            .collect();
        let candidates: Vec<(u32, u32)> = batch
            .cells
            .iter()
            .map(|(level, cell)| (*cell, *level))
            .collect();

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-classify"),
            });
        {
            let bake = self
                .stream_bake
                .as_ref()
                .ok_or_else(|| "classifier transaction has no revision corpus".to_string())?;
            let classifier = self
                .classifier
                .as_mut()
                .ok_or_else(|| "GPU classifier is not enabled".to_string())?;
            let input = crate::classify::ClassifyInput {
                list: &bake.revision_identity.list,
                corpus: &bake.corpus,
                levels: &levels,
                candidates: &candidates,
                runs: &batch.runs,
            };
            let mut timers = self.timers.as_ref().and_then(|timers| timers.lock().ok());
            classifier.encode(&mut encoder, &self.queue, &input, timers.as_deref_mut())?;
        }

        // One mode-4 dispatch per level; the workgroup count is the level's
        // candidate count (an upper bound on its jobs).
        let groups = self
            .bake_gpu_bind_groups
            .as_ref()
            .ok_or_else(|| "mode-4 bake bind groups were not built".to_string())?;
        for level_batch in &batch.levels {
            let upper = level_batch.cell_count;
            if upper == 0 {
                continue;
            }
            let index = level_batch.level as usize;
            let level = self
                .plan
                .clipmap
                .level(level_batch.level)
                .ok_or_else(|| format!("clipmap has no level {}", level_batch.level))?;
            let params = BakeParams {
                grid_min: [
                    level_batch.origin.x as f32,
                    level_batch.origin.y as f32,
                    level_batch.origin.z as f32,
                    1.0,
                ],
                grid_extent: [
                    level.extent() as f32,
                    level.extent() as f32,
                    level.extent() as f32,
                    0.0,
                ],
                grid_info: [level_batch.grid, 0, 0, self.atlas_side],
                // Mode 4: [4, 0, 0, level index].
                bake_info: [4, 0, 0, level_batch.level],
                normal_info: self.normal_bake_info(),
            };
            self.queue
                .write_buffer(&self.bake_params[index], 0, bytemuck::bytes_of(&params));
            let mut timers = self.timers.as_ref().and_then(|timers| timers.lock().ok());
            let timestamp_writes = timers.as_deref_mut().and_then(|timers| {
                timers.compute_pass_timestamps(
                    GpuSpanKind::ClassifyBake {
                        level: level_batch.level,
                    },
                    upper,
                )
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdf-clipmap-classify-bake"),
                timestamp_writes,
            });
            pass.set_pipeline(&self.bake_gpu_pipeline);
            pass.set_bind_group(0, &groups[index], &[]);
            pass.dispatch_workgroups(upper.min(65535), upper.div_ceil(65535), 1);
        }
        self.gpu_begin_span(
            &mut encoder,
            GpuSpanKind::ClassifyCopies,
            batch.runs.slots(),
        );
        self.copy_slot_runs(&mut encoder, batch.runs.runs());
        self.gpu_end_span(&mut encoder, GpuSpanKind::ClassifyCopies);
        Ok(self
            .classifier
            .as_ref()
            .expect("checked above")
            .submit_with_readback(encoder))
    }

    fn abort_classification(&mut self) {
        if let Some(work) = self.pending_classification.take() {
            self.stream
                .as_mut()
                .expect("streaming")
                .abort_classify(&work.batch);
        }
    }

    fn poll_classification(
        &mut self,
        bake_stats: &mut Vec<LevelBakeStats>,
        baked: &mut usize,
    ) -> Result<Option<ClassifierCompletion>, String> {
        let Some(work) = self.pending_classification.as_ref() else {
            return Ok(None);
        };
        let started = Instant::now();
        let read = self
            .device
            .poll(wgpu::PollType::Poll)
            .map_err(|error| format!("classifier poll failed: {error:?}"))
            .and_then(|_| {
                self.classifier
                    .as_ref()
                    .expect("classifier submitted the batch")
                    .try_read_batch(&work.readback)
            });
        if matches!(read, Ok(None)) {
            return Ok(None);
        }
        let work = self.pending_classification.take().expect("checked above");
        let observed_at = Instant::now();
        let result = read.and_then(|results| {
            self.commit_classification(
                &work.batch,
                &results.expect("readback is ready"),
                started,
                bake_stats,
                baked,
            )
        });
        if result.is_err() {
            self.stream
                .as_mut()
                .expect("streaming")
                .abort_classify(&work.batch);
        }
        self.stats.bake_ms += started.elapsed().as_secs_f64() * 1000.0;
        result.map(|_| {
            Some(ClassifierCompletion {
                submission: work.submission,
                observed_at,
            })
        })
    }

    fn commit_classification(
        &mut self,
        batch: &ClassifyBatch,
        results: &[crate::classify::CandidateResult],
        started: Instant,
        bake_stats: &mut Vec<LevelBakeStats>,
        baked: &mut usize,
    ) -> Result<(), String> {
        let outcomes: Vec<sdf_core::ClassifyOutcome> = results
            .iter()
            .map(|result| sdf_core::ClassifyOutcome {
                occupied: result.occupied,
                slot: result.slot,
                occ_lo: f64::from(result.occ_lo),
                occ_hi: f64::from(result.occ_hi),
            })
            .collect();
        let (jobs, acknowledged) = {
            let stream = self.stream.as_mut().expect("streaming");
            let jobs = stream
                .commit_classified(batch, &outcomes)
                .map_err(|error| format!("classify commit: {error}"))?;
            stream
                .acknowledge(&jobs)
                .map_err(|error| format!("classify acknowledge: {error}"))?;
            let acknowledged = jobs.len();
            (jobs, acknowledged)
        };
        *baked += acknowledged;
        let mut per_level = std::collections::BTreeMap::<u32, usize>::new();
        for job in &jobs {
            *per_level.entry(job.level).or_default() += 1;
        }
        for (level, bricks) in per_level {
            bake_stats.push(LevelBakeStats {
                level,
                bricks,
                active_refs: 0,
                reused_refs: 0,
                partial_bricks: 0,
                chunks: 1,
                copied: 0,
                host_submit_us: started.elapsed().as_micros() as u64,
            });
        }
        Ok(())
    }

    /// Shadow pass: classify the CPU plan's bricks on the GPU and compare.
    ///
    /// The CPU result is published; this only measures the classifier against
    /// a real dirty set. It counts false negatives (a CPU-planned brick the GPU
    /// called empty) and lost active edits, and never changes the frame.
    fn shadow_classify(&mut self, jobs: &[StreamJob]) -> Result<(), String> {
        if jobs.is_empty()
            || self.classifier.is_none()
            || self
                .stream_bake
                .as_ref()
                .is_some_and(|bake| bake.corpus.has_deformation())
        {
            return Ok(());
        }
        let Some(clipmap) = self
            .stream
            .as_ref()
            .and_then(|stream| stream.pending_clipmap())
            .cloned()
        else {
            return Ok(());
        };
        // Level-major, ascending cells: the classifier's candidate contract.
        let mut by_level = std::collections::BTreeMap::<u32, Vec<u32>>::new();
        for job in jobs {
            let cells = by_level.entry(job.level).or_default();
            if !cells.contains(&job.cell) {
                cells.push(job.cell);
            }
        }
        let mut cells = Vec::new();
        let mut levels = Vec::new();
        for (level, mut level_cells) in by_level {
            level_cells.sort_unstable();
            let start = cells.len() as u32;
            for cell in &level_cells {
                cells.push((*cell, level));
            }
            let Some(descriptor) = clipmap.level(level) else {
                continue;
            };
            levels.push(crate::classify::ClassifyLevel {
                origin: [
                    descriptor.origin().x as f32,
                    descriptor.origin().y as f32,
                    descriptor.origin().z as f32,
                ],
                brick_size: descriptor.brick_size() as f32,
                cell_start: start,
                cell_count: level_cells.len() as u32,
                grid: descriptor.grid(),
            });
        }
        if cells.is_empty() {
            return Ok(());
        }
        let mut pool = sdf_core::SlotAllocator::new(cells.len().max(1));
        let runs = pool
            .reserve_runs(cells.len(), crate::classify::MAX_RUNS)
            .ok_or_else(|| "shadow classifier could not reserve slots".to_string())?;
        let started = Instant::now();
        let summary = {
            let bake = self
                .stream_bake
                .as_ref()
                .ok_or_else(|| "shadow classifier has no corpus".to_string())?;
            let classifier = self.classifier.as_mut().expect("checked above");
            let input = crate::classify::ClassifyInput {
                list: &bake.revision_identity.list,
                corpus: &bake.corpus,
                levels: &levels,
                candidates: &cells,
                runs: &runs,
            };
            classifier.run(&self.queue, &input)?
        };
        if !summary.is_ok() {
            if std::env::var_os("SDF_GPU_CLASSIFY_DEBUG").is_some() {
                eprintln!(
                    "classify shadow: failed (overflow {}, bad edit {})",
                    summary.overflow, summary.bad_edit
                );
            }
            return Ok(());
        }
        let classifier = self.classifier.as_ref().expect("checked above");
        let results = classifier.read_candidates(cells.len() as u32, summary.job_count)?;
        let gpu_jobs = classifier.read_jobs(summary.job_count)?;
        let refs = classifier.read_refs(summary.ref_words)?;
        let mut by_cell = std::collections::HashMap::<u32, &crate::classify::ClassifyJob>::new();
        for job in &gpu_jobs {
            by_cell.insert(job.cell, job);
        }
        let mut false_negatives = 0u64;
        let mut lost_edits = 0u64;
        for job in jobs {
            let Some(result) = results.iter().find(|result| result.cell == job.cell) else {
                continue;
            };
            if !result.occupied {
                false_negatives += 1;
                continue;
            }
            let Some(gpu_job) = by_cell.get(&job.cell) else {
                false_negatives += 1;
                continue;
            };
            let first = gpu_job.ref_first as usize * 2;
            let ids: Vec<u32> = refs[first..first + gpu_job.ref_count as usize * 2]
                .chunks_exact(2)
                .map(|pair| pair[0])
                .collect();
            for id in &job.active {
                if !ids.contains(id) {
                    lost_edits += 1;
                }
            }
        }
        self.stats.classify_jobs += jobs.len() as u64;
        self.stats.classify_false_negatives += false_negatives;
        self.stats.classify_lost_edits += lost_edits;
        if std::env::var_os("SDF_GPU_CLASSIFY_DEBUG").is_some() {
            eprintln!(
                "classify shadow: {} bricks, {} false negatives, {} lost edits, {:.2} ms",
                jobs.len(),
                false_negatives,
                lost_edits,
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(())
    }

    /// Queue sample-extrema readback for slots baked by streaming jobs.
    ///
    /// Deformation proofs need all jobs. Refinement alone needs only L1.
    fn queue_sample_bounds(&mut self, jobs: &[StreamJob], deformed_scene: bool) {
        let mut entries = Vec::with_capacity(jobs.len());
        if let Some(stream) = self.stream.as_ref() {
            for job in jobs.iter().filter(|job| deformed_scene || job.level == 1) {
                if let Some(generation) = stream.slot_generation(job.slot) {
                    entries.push((job.slot, generation));
                }
            }
        }
        for (slot, generation) in entries {
            self.sample_bounds_queue.insert(slot, generation);
        }
    }

    /// Queue sample bounds for every currently published slot the first time
    /// a deformation field is present. Camera/initial bakes predate the field
    /// and would otherwise leave the proof with only continuous bounds.
    fn seed_sample_bounds_from_published(&mut self) {
        if self.sample_bounds_seeded {
            return;
        }
        self.sample_bounds_seeded = true;
        let tokens = self
            .stream
            .as_ref()
            .map(ClipmapStream::published_slot_tokens)
            .unwrap_or_default();
        if tokens.is_empty() {
            return;
        }
        let mut entries = Vec::with_capacity(tokens.len());
        if let Some(stream) = self.stream.as_ref() {
            for (slot, generation) in tokens {
                if stream.slot_sample_bounds(slot).is_none() {
                    entries.push((slot, generation));
                }
            }
        }
        for (slot, generation) in entries {
            self.sample_bounds_queue.insert(slot, generation);
        }
        self.start_sample_bounds_readback();
    }

    /// Start one non-blocking readback of the queued slots' metadata.
    ///
    /// The bake workgroup already computed the extrema of all samples,
    /// including the normal stencil halo when enabled. Copying those entries
    /// avoids re-evaluating the field on the CPU. At most 8192 slots are read per request so a burst of
    /// edits cannot create an unbounded staging buffer; the rest stay queued.
    fn start_sample_bounds_readback(&mut self) {
        if self.sample_bounds_pending.is_some() {
            return;
        }
        let mut entries: Vec<(u32, u64)> = Vec::new();
        while entries.len() < STREAM_JOBS {
            let Some((slot, generation)) = self.sample_bounds_queue.pop_first() else {
                break;
            };
            // Preview slots and retired bricks can leave stale tokens behind.
            // Drop them before allocating a staging buffer; a current token
            // may also already have been filled by a seed readback.
            if let Some(stream) = self.stream.as_ref() {
                if stream.slot_generation(slot) != Some(generation) {
                    continue;
                }
                if stream.slot_sample_bounds(slot).is_some() {
                    continue;
                }
            }
            entries.push((slot, generation));
        }
        if entries.is_empty() {
            return;
        }
        let meta_size = size_of::<GpuBrickMeta>() as u64;
        let bytes = entries.len() as u64 * meta_size;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-sample-bounds-readback"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-sample-bounds-copy"),
            });
        let mut start_index = 0usize;
        while start_index < entries.len() {
            let start_slot = entries[start_index].0;
            let mut end_index = start_index + 1;
            while end_index < entries.len() && entries[end_index].0 == entries[end_index - 1].0 + 1
            {
                end_index += 1;
            }
            let count = (end_index - start_index) as u64;
            encoder.copy_buffer_to_buffer(
                &self.meta,
                u64::from(start_slot) * meta_size,
                &buffer,
                start_index as u64 * meta_size,
                count * meta_size,
            );
            start_index = end_index;
        }
        self.queue.submit(Some(encoder.finish()));
        let (tx, ready) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        self.sample_bounds_pending = Some(SampleBoundsReadback {
            buffer,
            entries,
            ready,
        });
    }

    /// Poll the in-flight sample-bounds readback without waiting for the GPU.
    fn poll_sample_bounds(&mut self) {
        if let Some(pending) = self.sample_bounds_pending.as_ref() {
            let _ = self.device.poll(wgpu::PollType::Poll);
            let mapped = match pending.ready.try_recv() {
                Ok(result) => result.is_ok(),
                Err(std::sync::mpsc::TryRecvError::Empty) => return,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => false,
            };
            let pending = self
                .sample_bounds_pending
                .take()
                .expect("checked sample-bounds readback");
            if mapped {
                let meta_size = size_of::<GpuBrickMeta>();
                let mut bounds = Vec::with_capacity(pending.entries.len());
                {
                    let data = pending.buffer.slice(..).get_mapped_range();
                    for (index, &(slot, generation)) in pending.entries.iter().enumerate() {
                        let start = index * meta_size;
                        let meta = bytemuck::pod_read_unaligned::<GpuBrickMeta>(
                            &data[start..start + meta_size],
                        );
                        if meta.flags & 4 != 0 {
                            if let Some(stream) = self.stream.as_mut() {
                                stream.apply_geometric_error(
                                    slot,
                                    generation,
                                    f32::from_bits(meta.flags & !7),
                                );
                            }
                        }
                        bounds.push((slot, generation, meta.normal_min, meta.normal_max));
                    }
                }
                pending.buffer.unmap();
                if let Some(stream) = self.stream.as_mut() {
                    stream.apply_sample_bounds(&bounds);
                }
            }
            // A failed map leaves the conservative bounds in place; drop the
            // staging buffer and let subsequent edits try again.
        }
        self.start_sample_bounds_readback();
    }

    /// Bake dirty edge bricks into their existing atlas slots.
    ///
    /// One dispatch per level batch, then an 8³ buffer-to-texture copy per
    /// brick. The copy is what lets reused bricks stay put: only the entering
    /// band and edited bricks touch the atlas.
    fn bake_stream_jobs(&mut self, jobs: &[StreamJob]) -> Result<Vec<LevelBakeStats>, String> {
        let pending_origins: Vec<Vec3> = {
            let clipmap = self
                .stream
                .as_ref()
                .and_then(|stream| stream.pending_clipmap())
                .ok_or_else(|| "streaming bake without a pending clipmap".to_string())?;
            clipmap
                .levels()
                .iter()
                .map(|level| level.origin())
                .collect()
        };
        let started = Instant::now();
        let mut bake_stats: Vec<LevelBakeStats> = Vec::new();
        let mut by_level: BTreeMap<u32, Vec<&StreamJob>> = BTreeMap::new();
        for job in jobs {
            by_level.entry(job.level).or_default().push(job);
        }
        for (level_index, level_jobs) in by_level {
            let level = self
                .plan
                .clipmap
                .level(level_index)
                .ok_or_else(|| format!("clipmap has no level {level_index}"))?;
            let grid = level.grid();
            let origin = pending_origins
                .get(level_index as usize)
                .copied()
                .ok_or_else(|| format!("clipmap has no pending level {level_index}"))?;
            let stats =
                self.bake_jobs_in_domain(level_index, origin, level.extent(), grid, &level_jobs)?;
            bake_stats.push(stats);
        }
        self.stats.bake_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(bake_stats)
    }

    fn bake_jobs_in_domain(
        &mut self,
        level_index: u32,
        origin: Vec3,
        extent: f64,
        grid: u32,
        level_jobs: &[&StreamJob],
    ) -> Result<LevelBakeStats, String> {
        let level_started = Instant::now();
        let mut level_bricks = 0usize;
        let mut level_refs = 0usize;
        let mut reused_refs = 0usize;
        let mut partial_bricks = 0usize;
        let mut level_chunks = 0usize;
        self.bake_cells_repurposed |= !level_jobs.is_empty();
        // A brick whose world AABB another level baked against the same revision
        // has identical samples, so it is copied instead of evaluated again.
        let mut compute_jobs: Vec<&StreamJob> = Vec::with_capacity(level_jobs.len());
        let mut copy_jobs: Vec<(u32, u32)> = Vec::new();
        for job in level_jobs {
            match job.copy_from {
                Some(from) => copy_jobs.push((from, job.slot)),
                None => compute_jobs.push(job),
            }
        }
        let copied = copy_jobs.len();
        // The revision corpus owns the instruction arena and bind group when the
        // renderer streams; the startup corpus serves the static build.
        let (instrs, ref_base, info_slots, bind_group, opk_table) = match &self.stream_bake {
            Some(bake) => {
                if let Some(job) = level_jobs.first() {
                    if job.revision != bake.revision {
                        return Err(format!(
                            "job revision {} is baked with the revision {} corpus",
                            job.revision, bake.revision
                        ));
                    }
                }
                (
                    bake.instrs.clone(),
                    bake.ref_base_words / 2,
                    bake.info_slots,
                    bake.bind_groups[level_index as usize].clone(),
                    bake.opk.clone(),
                )
            }
            None => (
                self._instrs.clone(),
                self.stream_ref_base / 2,
                self.info_slots,
                self.bake_bind_groups[level_index as usize].clone(),
                self.edit_opk.clone(),
            ),
        };
        for chunk in compute_jobs.chunks(STREAM_JOBS) {
            level_chunks += 1;
            level_bricks += chunk.len();
            let extra = if self.incremental.is_some() {
                incremental::EXTRA_WORDS
            } else {
                0
            };
            let mut job_words: Vec<u32> = Vec::with_capacity(chunk.len() * (4 + extra));
            if let Some(cache) = &mut self.incremental {
                cache.begin_dispatch();
            }
            let mut refs: Vec<u32> = Vec::new();
            for job in chunk {
                let first = (ref_base + refs.len() / 2) as u32;
                let cached = self
                    .incremental
                    .as_mut()
                    .map(|cache| cache.prepare(origin, extent, grid, job))
                    .unwrap_or_default();
                let prefix = cached.prefix;
                partial_bricks += usize::from(cached.partial());
                reused_refs += prefix;
                for &id in &job.active[prefix..] {
                    let opk = opk_table
                        .get(id as usize)
                        .copied()
                        .ok_or_else(|| format!("edit {id} is outside the clipmap corpus"))?;
                    refs.push(id);
                    refs.push(opk);
                }
                job_words.push(job.slot);
                job_words.push(job.cell);
                job_words.push(first);
                job_words.push((job.active.len() - prefix) as u32);
                if self.incremental.is_some() {
                    job_words.extend_from_slice(&cached.words);
                }
            }
            if refs.len() > STREAM_REFS {
                return Err(format!(
                    "streaming bake needs {} reference words, the buffer holds {STREAM_REFS}",
                    refs.len()
                ));
            }
            level_refs += refs.len() / 2;
            self.queue.write_buffer(
                self.incremental
                    .as_ref()
                    .map_or(&self._cells[level_index as usize], |cache| &cache.buffer),
                0,
                bytemuck::cast_slice(&job_words),
            );
            self.queue.write_buffer(
                &instrs,
                (ref_base * 2 * size_of::<u32>()) as u64,
                bytemuck::cast_slice(&refs),
            );

            let params = BakeParams {
                grid_min: [origin.x as f32, origin.y as f32, origin.z as f32, 1.0],
                grid_extent: [
                    extent as f32,
                    extent as f32,
                    extent as f32,
                    f32::from(self.estimate_geometry && level_index == 1),
                ],
                grid_info: [grid, info_slots as u32, 0, self.atlas_side],
                // Mode 3 uses .y for the optional cache job payload length.
                bake_info: [3, extra as u32, chunk.len() as u32, info_slots as u32],
                normal_info: self.normal_bake_info(),
            };
            self.queue.write_buffer(
                &self.bake_params[level_index as usize],
                0,
                bytemuck::bytes_of(&params),
            );

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sdf-clipmap-stream-bake"),
                });
            let jobs_here = chunk.len() as u32;
            {
                let mut timers = self.timers.as_ref().and_then(|timers| timers.lock().ok());
                let timestamp_writes = timers.as_deref_mut().and_then(|timers| {
                    timers.compute_pass_timestamps(
                        GpuSpanKind::Bake { level: level_index },
                        jobs_here,
                    )
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sdf-clipmap-stream-bake-pass"),
                    timestamp_writes,
                });
                pass.set_pipeline(&self.bake_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(jobs_here.min(65535), jobs_here.div_ceil(65535), 1);
            }
            self.gpu_begin_span(
                &mut encoder,
                GpuSpanKind::BakeCopies { level: level_index },
                jobs_here,
            );
            self.copy_bricks(&mut encoder, chunk.iter().map(|job| job.slot));
            self.gpu_end_span(&mut encoder, GpuSpanKind::BakeCopies { level: level_index });
            // One submit per chunk: the job/ref buffers are reused by the next
            // chunk, so the writes and this dispatch must be ordered.
            self.queue.submit(Some(encoder.finish()));
        }
        if !copy_jobs.is_empty() {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sdf-clipmap-stream-copies"),
                });
            self.gpu_begin_span(
                &mut encoder,
                GpuSpanKind::BakeCopies { level: level_index },
                copied as u32,
            );
            self.copy_slot_bricks(&mut encoder, &copy_jobs);
            self.gpu_end_span(&mut encoder, GpuSpanKind::BakeCopies { level: level_index });
            self.queue.submit(Some(encoder.finish()));
        }
        Ok(LevelBakeStats {
            level: level_index,
            bricks: level_bricks,
            active_refs: level_refs,
            reused_refs,
            partial_bricks,
            chunks: level_chunks,
            copied,
            host_submit_us: level_started.elapsed().as_micros() as u64,
        })
    }

    /// Copy the full baked payload before the alias's slot is published.
    /// Distance samples can come straight from the source bake's staging
    /// data. Metadata and normals travel through scratch so the copies never
    /// read and write the same buffer or texture subresource in one command.
    fn copy_slot_bricks(&mut self, encoder: &mut wgpu::CommandEncoder, slots: &[(u32, u32)]) {
        let meta_size = size_of::<GpuBrickMeta>() as u64;
        let row_bytes = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let normal_size = row_bytes * 8 * 8;
        let material_samples = self.material_samples;
        let material_size = row_bytes * u64::from(material_samples).pow(2);
        let align = |value: u64| value.next_multiple_of(row_bytes);
        let mut offset = align(meta_size * ALIAS_COPY_BRICKS as u64);
        let normal_start = if self.normal_atlas_enabled {
            let start = offset;
            offset += normal_size * ALIAS_COPY_BRICKS as u64;
            start
        } else {
            0
        };
        let material_a_start = if self.material_enabled {
            let start = offset;
            offset += material_size * ALIAS_COPY_BRICKS as u64;
            start
        } else {
            0
        };
        let material_b_start = if self.material_enabled {
            let start = offset;
            offset += material_size * ALIAS_COPY_BRICKS as u64;
            start
        } else {
            0
        };
        let required = offset;
        if self
            .alias_copy_scratch
            .as_ref()
            .is_none_or(|buffer| buffer.size() < required)
        {
            let previous = self
                .alias_copy_scratch
                .as_ref()
                .map_or(0, wgpu::Buffer::size);
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdf-clipmap-alias-copy-scratch"),
                size: required,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.stats.persistent_bytes =
                self.stats.persistent_bytes.saturating_sub(previous) + required;
            self.alias_copy_scratch = Some(buffer);
        }
        let scratch = self
            .alias_copy_scratch
            .as_ref()
            .expect("alias scratch was allocated");
        let normal_buffer = |index: usize| wgpu::TexelCopyBufferInfo {
            buffer: scratch,
            layout: wgpu::TexelCopyBufferLayout {
                offset: normal_start + normal_size * index as u64,
                bytes_per_row: Some(row_bytes as u32),
                rows_per_image: Some(8),
            },
        };
        let material_buffer = |start: u64, index: usize| wgpu::TexelCopyBufferInfo {
            buffer: scratch,
            layout: wgpu::TexelCopyBufferLayout {
                offset: start + material_size * index as u64,
                bytes_per_row: Some(row_bytes as u32),
                rows_per_image: Some(material_samples),
            },
        };
        let brick_extent = wgpu::Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 8,
        };
        let material_extent = wgpu::Extent3d {
            width: material_samples,
            height: material_samples,
            depth_or_array_layers: material_samples,
        };
        for chunk in slots.chunks(ALIAS_COPY_BRICKS) {
            for (index, &(source, _)) in chunk.iter().enumerate() {
                encoder.copy_buffer_to_buffer(
                    &self.meta,
                    u64::from(source) * meta_size,
                    scratch,
                    index as u64 * meta_size,
                    meta_size,
                );
                if self.normal_atlas_enabled {
                    encoder.copy_texture_to_buffer(
                        self.brick_texture_copy(&self.normal_atlas, source),
                        normal_buffer(index),
                        brick_extent,
                    );
                }
                if self.material_enabled {
                    encoder.copy_texture_to_buffer(
                        self.material_texture_copy(&self.material_a, source),
                        material_buffer(material_a_start, index),
                        material_extent,
                    );
                    encoder.copy_texture_to_buffer(
                        self.material_texture_copy(&self.material_b, source),
                        material_buffer(material_b_start, index),
                        material_extent,
                    );
                }
            }
            for (index, &(source, target)) in chunk.iter().enumerate() {
                let from = self.brick_texture_copy(&self.atlas, source).origin;
                encoder.copy_buffer_to_texture(
                    self.atlas_staging_copy(from),
                    self.brick_texture_copy(&self.atlas, target),
                    brick_extent,
                );
                encoder.copy_buffer_to_buffer(
                    scratch,
                    index as u64 * meta_size,
                    &self.meta,
                    u64::from(target) * meta_size,
                    meta_size,
                );
                if self.normal_atlas_enabled {
                    encoder.copy_buffer_to_texture(
                        normal_buffer(index),
                        self.brick_texture_copy(&self.normal_atlas, target),
                        brick_extent,
                    );
                }
                if self.material_enabled {
                    encoder.copy_buffer_to_texture(
                        material_buffer(material_a_start, index),
                        self.material_texture_copy(&self.material_a, target),
                        material_extent,
                    );
                    encoder.copy_buffer_to_texture(
                        material_buffer(material_b_start, index),
                        self.material_texture_copy(&self.material_b, target),
                        material_extent,
                    );
                }
            }
        }
    }

    fn brick_texture_copy<'a>(
        &self,
        texture: &'a wgpu::Texture,
        slot: u32,
    ) -> wgpu::TexelCopyTextureInfo<'a> {
        self.slot_texture_copy(texture, slot, 8)
    }

    fn material_texture_copy<'a>(
        &self,
        texture: &'a wgpu::Texture,
        slot: u32,
    ) -> wgpu::TexelCopyTextureInfo<'a> {
        self.slot_texture_copy(texture, slot, self.material_samples)
    }

    fn slot_texture_copy<'a>(
        &self,
        texture: &'a wgpu::Texture,
        slot: u32,
        samples: u32,
    ) -> wgpu::TexelCopyTextureInfo<'a> {
        let per_axis = self.atlas_side / 8;
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: slot % per_axis * samples,
                y: (slot / per_axis) % per_axis * samples,
                z: (slot / (per_axis * per_axis)) * samples,
            },
            aspect: wgpu::TextureAspect::All,
        }
    }

    /// Swap the stream's pending revision in, upload its pointer grids, and
    /// publish the fine-patch deltas in the same queue submission.
    fn publish_stream(&mut self) -> Result<PublishStats, String> {
        let profile = std::env::var_os("SDF_STREAM_PROFILE").is_some();
        // Validate the staged patch spans before committing anything.
        if let Some(pending) = self.pending_detail.as_ref() {
            let map_len = self.detail.as_ref().map_or(0, |detail| detail.map_len());
            for delta in &pending.deltas {
                if delta.map_offset + delta.cells.len() > map_len {
                    return Err(format!(
                        "detail delta [{}, {}) exceeds the {map_len}-entry map",
                        delta.map_offset,
                        delta.map_offset + delta.cells.len()
                    ));
                }
            }
        }
        let hit_materials = self.pending_hit_materials()?;
        let core_started = Instant::now();
        let mut published = self
            .stream
            .as_mut()
            .ok_or_else(|| "clipmap renderer is not streaming".to_string())?
            .publish()
            .map_err(|error| format!("clipmap publish: {error}"))?;
        let core_ms = core_started.elapsed().as_secs_f64() * 1000.0;
        if published.edited {
            self.committed_preview = None;
            let next = self.selection_handoff.take().and_then(|h| {
                if self
                    .published_revision()
                    .is_some_and(|r| Arc::ptr_eq(r, &h.target))
                {
                    self.committed_preview = h.release;
                }
                if !h.reuse_all {
                    return h.next;
                }
                let mut cache = self.selection.take()?;
                if let Some(bounds) = h.ordered_footprint {
                    cache.ordered.as_mut()?.original = bounds;
                }
                cache.revision = h.target;
                cache.pose = None;
                Some(cache)
            });
            self.discard_selection();
            if let Some(cache) = next {
                if cache.ready()
                    && self
                        .published_revision()
                        .is_some_and(|r| Arc::ptr_eq(r, &cache.revision))
                {
                    self.selection = Some(cache);
                } else {
                    self.stats.persistent_bytes -= cache.bytes;
                }
            }
        }
        if let Some(preview) = &self.committed_preview {
            let pending = self.stream.as_ref().is_some_and(|stream| {
                if preview.rebuilt {
                    stream.has_unresolved_regions_excluding_held()
                } else {
                    stream.model_refill_pending_in(preview.cache.ordered_bounds())
                }
            });
            if !pending {
                self.committed_preview = None;
            }
        }
        let overlay_replaced = self
            .sculpt_volume
            .as_ref()
            .and_then(|v| v.capture.as_ref())
            .is_some_and(|c| {
                c.commit
                    .as_ref()
                    .zip(self.published_revision())
                    .is_some_and(|(target, current)| Arc::ptr_eq(target, current))
                    && if let Some(stroke) = &c.stroke {
                        !self
                            .stream()
                            .is_some_and(|s| s.dab_refill_pending(&stroke.earlier))
                    } else {
                        if let Some((area, _)) = c.patch {
                            !self
                                .stream()
                                .is_some_and(|s| s.model_refill_pending_in(Some(area)))
                        } else {
                            c.model_grid.is_some()
                                && !self
                                    .stream()
                                    .is_some_and(ClipmapStream::model_refill_pending)
                        }
                    }
            });
        if overlay_replaced || (published.edited && !self.sculpt_volume_active()) {
            self.clear_sculpt_volume();
        }
        if let Some(hit_materials) = hit_materials.filter(|_| published.edited) {
            let size = hit_materials.size();
            self.stats.persistent_bytes =
                self.stats.persistent_bytes - self.hit_materials.size() + size;
            published.upload_bytes += size;
            self.hit_materials = hit_materials;
            self.trace_bind_group = self.create_trace_bind_group();
        }

        let mut upload_ms = 0.0_f64;
        let mut occupancy_ms = 0.0_f64;
        let grid = self
            .plan
            .clipmap
            .level(0)
            .map(|level| level.grid())
            .unwrap_or(sdf_core::BRICK_GRID);
        {
            let stream = self.stream.as_ref().expect("stream");
            for &level in &published.dirty_levels {
                let Some(cells) = stream.published_cells(level as usize) else {
                    continue;
                };
                let upload_started = Instant::now();
                let edit_patch = published
                    .edit_patches
                    .iter()
                    .find(|patch| patch.level == level);
                if let Some(regions) = published.regions.as_ref().or(edit_patch) {
                    debug_assert_eq!(regions.level, level);
                    let mut words = Vec::new();
                    for &(min, max) in &regions.bounds {
                        self.write_pointer_box(level, grid, min, max, cells, &mut words);
                    }
                    upload_ms += upload_started.elapsed().as_secs_f64() * 1000.0;
                    // The tracer reads occupancy only from L2 and coarser.
                    if level >= 2 {
                        let occupancy_started = Instant::now();
                        let side = OCCUPANCY_BLOCK as u32;
                        let blocks = grid / side;
                        for &(min, max) in &regions.bounds {
                            let mut min = min.map(|coord| coord / side);
                            let mut max = max.map(|coord| coord / side);
                            if self.macro_occupancy {
                                min = min.map(|v| v & !1);
                                max = max.map(|v| v | 1);
                            }
                            words.clear();
                            for z in min[2]..=max[2] {
                                for y in min[1]..=max[1] {
                                    for x in min[0]..=max[0] {
                                        words.push(occupancy_at(cells, grid as usize, [x, y, z]));
                                    }
                                }
                            }
                            if self.macro_occupancy {
                                let dims = std::array::from_fn(|axis| {
                                    (max[axis] - min[axis] + 1) as usize
                                });
                                mark_empty_occupancy_groups(&mut words, dims);
                            }
                            self.write_map_box(&self.occupancy, level * blocks, min, max, &words);
                            published.upload_bytes += (words.len() * size_of::<u32>()) as u64;
                        }
                        occupancy_ms += occupancy_started.elapsed().as_secs_f64() * 1000.0;
                    }
                    continue;
                }
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self._maps,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: level * grid,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice(cells),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(grid * 4),
                        rows_per_image: Some(grid),
                    },
                    wgpu::Extent3d {
                        width: grid,
                        height: grid,
                        depth_or_array_layers: grid,
                    },
                );
                upload_ms += upload_started.elapsed().as_secs_f64() * 1000.0;
                if level < 2 {
                    continue;
                }
                // Refresh this level's 4³-block occupancy summary too.
                let occupancy_started = Instant::now();
                let blocks = grid / OCCUPANCY_BLOCK as u32;
                let mut words = occupancy_of(cells, grid as usize);
                if self.macro_occupancy {
                    mark_empty_occupancy_groups(&mut words, [blocks as usize; 3]);
                }
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.occupancy,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: level * blocks,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice(&words),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(blocks * 4),
                        rows_per_image: Some(blocks),
                    },
                    wgpu::Extent3d {
                        width: blocks,
                        height: blocks,
                        depth_or_array_layers: blocks,
                    },
                );
                published.upload_bytes += (words.len() * size_of::<u32>()) as u64;
                occupancy_ms += occupancy_started.elapsed().as_secs_f64() * 1000.0;
            }
        }

        // Fine-patch map deltas go out before the next trace, so a cut crossing
        // a patch boundary cannot render two scene revisions.
        let detail_started = Instant::now();
        let mut detail_commit_ms = 0.0_f64;
        let mut detail_write_ms = 0.0_f64;
        let mut detail_retire_ms = 0.0_f64;
        let mut detail_leaving = 0usize;
        let mut detail_delta_bytes = 0usize;
        let mut detail_deltas = 0usize;
        if let Some(pending) = self.pending_detail.take() {
            detail_leaving = pending.leaving.len();
            let leaving_started = Instant::now();
            let leaving = pending.leaving.clone();
            let leaving_ms = leaving_started.elapsed().as_secs_f64() * 1000.0;
            let commit_started = Instant::now();
            let deltas = match self.detail.as_mut() {
                Some(detail) => detail.commit(pending),
                None => Vec::new(),
            };
            detail_commit_ms = leaving_ms + commit_started.elapsed().as_secs_f64() * 1000.0;
            detail_deltas = deltas.len();
            let write_started = Instant::now();
            for delta in &deltas {
                detail_delta_bytes += delta.cells.len() * size_of::<u32>();
                self.queue.write_buffer(
                    &self.detail_map_buffer,
                    (delta.map_offset * size_of::<u32>()) as u64,
                    bytemuck::cast_slice(&delta.cells),
                );
                published.upload_bytes += (delta.cells.len() * size_of::<u32>()) as u64;
            }
            detail_write_ms = write_started.elapsed().as_secs_f64() * 1000.0;
            let retire_started = Instant::now();
            if let Some(stream) = self.stream.as_mut() {
                stream.retire_slots(&leaving);
            }
            detail_retire_ms = retire_started.elapsed().as_secs_f64() * 1000.0;
            self.detail_cursor = 0;
        }
        let detail_ms = detail_started.elapsed().as_secs_f64() * 1000.0;
        self.detail_revision = published.revision;
        if std::env::var_os("SDF_STREAM_LOG").is_some() {
            eprintln!(
                "stream: publish revision {} · corpus {} · detail revision {}",
                published.revision,
                self.stream_bake
                    .as_ref()
                    .map(|bake| bake.revision)
                    .unwrap_or(0),
                self.detail_revision
            );
        }

        self.plan.clipmap = self.stream.as_ref().expect("stream").clipmap().clone();
        if let Some(revision) = self.stream.as_ref().expect("stream").published_revision() {
            self.step_scale = (1.0 / revision.lipschitz.max(1.0)) as f32;
            self.stats.edits = revision.list.len();
            if let Some(bake) = self.stream_bake.as_mut() {
                bake.revision = revision.number;
                bake.revision_identity = revision.clone();
            }
            self.revision = Some(revision.clone());
        }
        let descs_started = Instant::now();
        if published.regions.is_none() {
            self.upload_level_descs()?;
        }
        let descs_ms = descs_started.elapsed().as_secs_f64() * 1000.0;
        if !published.baked_slots.is_empty() {
            self.brick_updates.resize(self.stats.atlas_capacity, 0);
            self.brick_update_number = self.brick_update_number.wrapping_add(1).max(1);
            for &slot in &published.baked_slots {
                self.brick_updates[slot as usize] = self.brick_update_number;
            }
            self.brick_updates_dirty.store(true, Ordering::Relaxed);
        }
        if let Some(fade) = self.lod_fade.as_mut().and_then(|fade| fade.get_mut().ok()) {
            if published.edited {
                fade.remaining.clear();
            } else if published.regions.is_some() {
                fade.remaining.extend(
                    published
                        .baked_slots
                        .iter()
                        .map(|&slot| (slot, LOD_FADE_TAG_FRAMES)),
                );
            } else {
                for slot in &published.baked_slots {
                    fade.remaining.remove(slot);
                }
            }
        }
        self.refresh_stream_stats();
        if std::env::var_os("SDF_STREAM_LOG").is_some() {
            let update_ms = self
                .stream_update_started
                .take()
                .map_or(0.0, |started| started.elapsed().as_secs_f64() * 1000.0);
            eprintln!(
                "stream: published revision {} · {} level grids · {} retired · update {:.0} ms",
                published.revision,
                published.dirty_count(),
                published.retired,
                update_ms
            );
        }
        if profile {
            eprintln!(
                "profile publish: core {core_ms:.1} · pointer {upload_ms:.1} · occupancy \
                 {occupancy_ms:.1} · detail {detail_ms:.1} (commit {detail_commit_ms:.1}, write \
                 {detail_write_ms:.1}, retire {detail_retire_ms:.1}) · descs {descs_ms:.1} ms · \
                 detail leaving {detail_leaving} · {detail_deltas} deltas / {detail_delta_bytes} B"
            );
        }
        Ok(published)
    }

    fn write_map_box(
        &self,
        texture: &wgpu::Texture,
        z_offset: u32,
        min: [u32; 3],
        max: [u32; 3],
        words: &[u32],
    ) {
        let [width, height, depth] = std::array::from_fn(|axis| max[axis] - min[axis] + 1);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: min[0],
                    y: min[1],
                    z: z_offset + min[2],
                },
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(words),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: depth,
            },
        );
    }

    fn write_pointer_box(
        &self,
        level: u32,
        grid: u32,
        min: [u32; 3],
        max: [u32; 3],
        cells: &[u32],
        words: &mut Vec<u32>,
    ) {
        words.clear();
        let width = (max[0] - min[0] + 1) as usize;
        for z in min[2]..=max[2] {
            for y in min[1]..=max[1] {
                let start = (min[0] + grid * (y + grid * z)) as usize;
                words.extend_from_slice(&cells[start..start + width]);
            }
        }
        self.write_map_box(&self._maps, level * grid, min, max, words);
    }

    fn upload_level_descs(&mut self) -> Result<(), String> {
        let focus = self.plan.clipmap.focus();
        let mut level_descs = Vec::with_capacity(self.plan.clipmap.levels().len());
        for level in self.plan.clipmap.levels() {
            level_descs.push(GpuLevelDesc::new(level, focus));
        }
        self.queue
            .write_buffer(&self._levels, 0, bytemuck::cast_slice(&level_descs));
        Ok(())
    }

    /// Bake-time normal/material flags and maximum sampled deformation spacing.
    fn normal_bake_info(&self) -> [u32; 4] {
        [
            u32::from(self.normal_atlas_enabled),
            if self.normal_atlas_enabled {
                self.atlas_side
            } else {
                0
            },
            if self.material_enabled {
                self.material_samples
            } else {
                0
            },
            if self.normal_atlas_enabled {
                self.stream_bake
                    .as_ref()
                    .map_or(self.initial_deformation_spacing, |bake| {
                        bake.deformation_spacing
                    })
                    .to_bits()
            } else {
                0
            },
        ]
    }

    /// Allocate the material atlas the first time a revision introduces an
    /// explicit material. Existing bricks were baked into zeroed material
    /// texels, which means coverage 0 (inherit the base), so they need no
    /// rebake. New bricks and the published revision write real samples.
    fn enable_materials(&mut self) {
        let side = (self.atlas_side / 8) * self.material_samples;
        let (a, a_view, b, b_view) = create_material_atlas(&self.device, side, true);
        self.material_a = a;
        self.material_a_view = a_view;
        self.material_b = b;
        self.material_b_view = b_view;
        self.material_enabled = true;
        let bytes = 2 * u64::from(side).pow(3) * 4;
        self.stats.material_atlas_bytes = bytes;
        self.stats.materials = true;
        self.stats.persistent_bytes += bytes;
        self.trace_bind_group = self.create_trace_bind_group();
        if let Some(capture) = self
            .sculpt_volume
            .as_ref()
            .and_then(|volume| volume.capture.as_ref())
        {
            let bindings = self.create_trace_bind_group_with(&capture.corpus);
            self.sculpt_volume
                .as_mut()
                .unwrap()
                .capture
                .as_mut()
                .unwrap()
                .scene_bindings = bindings;
        }
        let mut groups = Vec::with_capacity(self.bake_params.len());
        for index in 0..self.bake_params.len() {
            groups.push(self.create_bake_bind_group(
                &self._instrs,
                &self._consts,
                &self._info,
                &self.bake_params[index],
                &self._cells[index],
            ));
        }
        self.bake_bind_groups = groups;
        self.bake_gpu_bind_groups = None;
    }

    /// Rebuild trace bindings from the renderer's owned resources.
    fn create_trace_bind_group(&self) -> wgpu::BindGroup {
        self.create_trace_bind_group_with(&self.hit_materials)
    }

    fn create_trace_bind_group_with(&self, hit_materials: &wgpu::Buffer) -> wgpu::BindGroup {
        let maps_view = self
            ._maps
            .create_view(&wgpu::TextureViewDescriptor::default());
        let atlas_view = self
            .atlas
            .create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = self
            .depth_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let normal_view = self
            .normal_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let counters_view = self
            .counters_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let occupancy_view = self
            .occupancy
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf-clipmap-trace-bindings"),
            layout: &self.trace_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.trace_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self._levels.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&maps_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.meta.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.output_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&counters_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&occupancy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: self.detail_tree.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: self.detail_map_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(&self.normal_atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: self.brick_update_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: self.page_feedback.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: wgpu::BindingResource::TextureView(&self.pipe_field.view),
                },
                self.materials.entry(),
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: wgpu::BindingResource::TextureView(&self.material_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 18,
                    resource: wgpu::BindingResource::TextureView(&self.material_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: hit_material::BINDING,
                    resource: hit_materials.as_entire_binding(),
                },
            ],
        })
    }

    /// Stage the new shading corpus before committing the geometry, and bind
    /// it only when that edit revision becomes visible.
    fn pending_hit_materials(&self) -> Result<Option<wgpu::Buffer>, String> {
        if !self.hit_material_sampling {
            return Ok(None);
        }
        let Some(target) = self
            .stream
            .as_ref()
            .and_then(ClipmapStream::pending_revision)
        else {
            return Ok(None);
        };
        if self
            .revision
            .as_ref()
            .is_some_and(|revision| Arc::ptr_eq(revision, target))
        {
            return Ok(None);
        }
        if !target.list.has_explicit_materials() {
            return Ok(Some(hit_material::empty(&self.device)));
        }
        let packed = self
            .stream_bake
            .as_ref()
            .filter(|bake| Arc::ptr_eq(&bake.revision_identity, target));
        if let Some(bake) = packed {
            return hit_material::build(&self.device, &target.list, &bake.corpus).map(Some);
        }
        hit_material::build(&self.device, &target.list, &EditCorpus::pack(&target.list)?).map(Some)
    }

    fn refresh_stream_stats(&mut self) {
        let Some(stream) = self.stream.as_ref() else {
            return;
        };
        self.stats.total_slots = stream.resident_total() + self.detail_slots;
        self.stats.level_slots = (0..stream.level_count())
            .map(|level| stream.resident_count(level))
            .collect();
        self.stats.plan_ms = 0.0;
    }

    /// Bake every level into the staging atlas and publish it once.
    ///
    /// This is the static Phase 6 path. A streaming renderer has overwritten its
    /// cell buffers with job words, so a full build from it would address the
    /// wrong bricks; build a new renderer instead.
    pub fn build(&mut self) -> Result<(), String> {
        if self.stream.is_some() || self.bake_cells_repurposed {
            return Err(
                "cannot full-build after incremental/detail baking; create a new renderer"
                    .to_string(),
            );
        }
        let started = Instant::now();
        for (level_index, level_plan) in self.plan.levels.iter().enumerate() {
            let level = self.plan.clipmap.level(level_index as u32).expect("level");
            let domain = level.domain().map_err(|error| error.to_string())?;
            let base = self.plan.slot_base[level_index];
            let count = level_plan.slots() as u32;
            let grid = level.grid();
            let params = BakeParams {
                grid_min: [
                    domain.origin().x as f32,
                    domain.origin().y as f32,
                    domain.origin().z as f32,
                    1.0,
                ],
                grid_extent: [
                    domain.side() as f32,
                    domain.side() as f32,
                    domain.side() as f32,
                    f32::from(self.estimate_geometry && level_index == 1),
                ],
                grid_info: [grid, self.plan.total_slots as u32, 0, self.atlas_side],
                // 1 = active edit lists; [base, base + count) is this level's
                // global slot range.
                bake_info: [1, base, base + count, 0],
                normal_info: self.normal_bake_info(),
            };
            self.queue.write_buffer(
                &self.bake_params[level_index],
                0,
                bytemuck::bytes_of(&params),
            );
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-bake"),
            });
        for (level_index, level_plan) in self.plan.levels.iter().enumerate() {
            let count = level_plan.slots() as u32;
            if count == 0 {
                continue;
            }
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdf-clipmap-bake-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.bake_pipeline);
            pass.set_bind_group(0, &self.bake_bind_groups[level_index], &[]);
            pass.dispatch_workgroups(count.min(65535), count.div_ceil(65535), 1);
        }
        encoder.copy_buffer_to_texture(
            self.atlas_staging_copy(wgpu::Origin3d::ZERO),
            wgpu::TexelCopyTextureInfo {
                texture: &self.atlas,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.atlas_side,
                height: self.atlas_side,
                depth_or_array_layers: self.atlas_side,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        self.wait()?;
        self.stats.bake_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Set the soft CPU planning slice checked between bounded planning calls.
    /// Zero pauses level planning. This does not bound corpus preparation,
    /// transaction setup, fine patches, baking, or publication.
    pub fn set_stream_plan_budget_ms(&mut self, budget_ms: f64) {
        if budget_ms.is_finite() {
            self.stream_plan_budget_ms = budget_ms.clamp(0.0, 60_000.0);
        }
    }

    /// Set dirty cells a pure interactive edit may plan per step. The edit
    /// deadline still bounds CPU time; camera streaming keeps `stream_budget`.
    pub fn set_edit_plan_cells(&mut self, cells: usize) {
        self.stream_edit_cells = cells.max(1);
    }

    /// True when `SDF_GPU_TIMESTAMPS` enabled this renderer's timestamp pool.
    pub fn gpu_timers_enabled(&self) -> bool {
        self.timers.is_some()
    }

    /// Enable compute-pass timestamps on hosts that support them.
    pub fn enable_gpu_pass_timing(&mut self) {
        if self.timers.is_none() {
            self.timers = GpuTimers::for_passes(&self.device, &self.queue).map(Mutex::new);
        }
    }

    /// Start GPU timestamp collection for a redraw. The trace submit resolves
    /// the batch; a later frame reads it back asynchronously.
    pub fn begin_gpu_frame(&self, frame: u64, revision: u64) {
        let Some(timers) = &self.timers else {
            return;
        };
        if let Ok(mut timers) = timers.lock() {
            timers.begin_frame(frame, revision);
        }
    }

    /// Resolved GPU spans since the previous call, in nanoseconds.
    pub fn poll_gpu_spans(&self) -> Vec<GpuSpan> {
        let Some(timers) = &self.timers else {
            return Vec::new();
        };
        let spans = match timers.lock() {
            Ok(mut timers) => timers.poll(),
            Err(_) => Vec::new(),
        };
        if self.render_first_streaming {
            self.adjust_background_budget(&spans);
        }
        spans
    }

    fn adjust_background_budget(&self, spans: &[GpuSpan]) {
        const TARGET_NS: f64 = 2_000_000.0;
        let Some(compaction) = spans.iter().rev().find(|span| {
            matches!(
                span.kind,
                GpuSpanKind::Classify {
                    pass: "sdf-classify-compact"
                }
            )
        }) else {
            return;
        };
        let work = spans.iter().filter(|span| {
            span.frame == compaction.frame
                && matches!(
                    span.kind,
                    GpuSpanKind::Classify { .. }
                        | GpuSpanKind::ClassifyBake { .. }
                        | GpuSpanKind::ClassifyCopies
                )
        });
        let mut elapsed_ns = 0;
        let mut timed_copies = false;
        for span in work {
            elapsed_ns += span.duration_ns;
            timed_copies |= span.kind == GpuSpanKind::ClassifyCopies;
        }
        if !timed_copies {
            // Encoder-level copy markers are not always resolved on Metal.
            // Leave part of the budget for copies when only compute was timed.
            elapsed_ns += 500_000;
        }
        let current = self.background_candidate_cap.load(Ordering::Relaxed);
        // Leave small edits at their current cap. Under full load, damp
        // changes so one noisy timestamp does not swing the next batch.
        if elapsed_ns == 0 || (compaction.jobs as usize) < current / 2 {
            return;
        }
        let target = (f64::from(compaction.jobs) * TARGET_NS / elapsed_ns as f64) as usize;
        let target = target.clamp((current / 2).max(512), (current * 3 / 2).min(8192));
        self.background_candidate_cap
            .store((current + target) / 2, Ordering::Relaxed);
    }

    fn finish_background_gpu_frame(&self) {
        let Some(mut timers) = self.timers.as_ref().and_then(|timers| timers.lock().ok()) else {
            return;
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-resolve-background-frame"),
            });
        timers.finish(&mut encoder);
        self.queue.submit(Some(encoder.finish()));
        timers.after_submit();
    }

    fn collect_page_feedback(&mut self, eye: Vec3, forward: Vec3, base_extent: f64) {
        let Ok(mut pending) = self.pending_page_feedback.lock() else {
            return;
        };
        let Some(work) = pending.as_ref() else { return };
        let _ = self.device.poll(wgpu::PollType::Poll);
        let mapped = match work.ready.try_recv() {
            Ok(result) => result.is_ok(),
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => false,
        };
        let work = pending.take().expect("checked feedback");
        drop(pending);
        if !mapped {
            return;
        }
        let mut requests = Vec::new();
        {
            let data = work.buffer.slice(..).get_mapped_range();
            if forward.dot(work.forward) >= 0.5 && (eye - work.eye).length() <= base_extent {
                for (index, mut word) in bytemuck::cast_slice::<u8, u32>(&data)
                    .iter()
                    .copied()
                    .enumerate()
                {
                    while word != 0 {
                        let id = index * 32 + word.trailing_zeros() as usize;
                        word &= word - 1;
                        let level = id / (64 * 64 * 64);
                        let local = [id % 64, id / 64 % 64, id / (64 * 64) % 64];
                        let cell = std::array::from_fn(|axis| {
                            work.origins[level][axis] + local[axis] as i64
                        });
                        requests.push((level, cell));
                    }
                }
            }
        }
        work.buffer.unmap();
        self.stream
            .as_mut()
            .expect("streaming")
            .set_world_page_requests(requests);
    }

    fn gpu_begin_span(&self, encoder: &mut wgpu::CommandEncoder, kind: GpuSpanKind, jobs: u32) {
        let Some(timers) = &self.timers else {
            return;
        };
        if let Ok(mut timers) = timers.lock() {
            timers.begin_span(encoder, kind, jobs);
        }
    }

    fn gpu_end_span(&self, encoder: &mut wgpu::CommandEncoder, kind: GpuSpanKind) {
        let Some(timers) = &self.timers else {
            return;
        };
        if let Ok(mut timers) = timers.lock() {
            timers.end_span(encoder, kind);
        }
    }

    pub fn set_plan_timing(&mut self, enabled: bool) {
        self.measure_plan_timings = enabled;
    }

    pub fn set_box_occupancy_profile(&mut self, enabled: bool) {
        self.profile_box_occupancy = enabled;
    }

    pub fn set_camera_work_budget(&mut self, budget_ms: Option<f64>) {
        self.camera_work_budget_ms = budget_ms
            .filter(|ms| ms.is_finite())
            .map(|ms| ms.clamp(0.0, 60_000.0));
        if let Some(stream) = self.stream.as_mut() {
            stream.set_camera_work_budget(self.camera_work_budget_ms.is_some());
        }
    }

    /// Record the plan time the caller measured (planning happens before `new`).
    pub fn set_plan_ms(&mut self, plan_ms: f64) {
        self.stats.plan_ms = plan_ms;
    }

    /// Material-atlas size in bytes. Zero until the first materialized
    /// revision allocates it.
    pub fn material_atlas_bytes(&self) -> u64 {
        self.stats.material_atlas_bytes
    }

    pub fn stats(&self) -> ClipmapStats {
        let mut stats = self.stats.clone();
        // A rigid handoff shares storage until the user selects another part.
        if let Some(preview) = &self.committed_preview {
            if !self
                .selection
                .as_ref()
                .is_some_and(|s| s.shares_storage(&preview.cache))
            {
                stats.persistent_bytes += preview.cache.bytes;
            }
        }
        stats.corpus_cache_entries = self.corpus_cache.len();
        stats.corpus_cache_cpu_bytes = self.corpus_cache.estimated_bytes() as u64;
        stats.stream_corpus_gpu_bytes = self.stream_bake.as_ref().map_or(0, |bake| {
            bake.instrs.size() + bake._consts.size() + bake._info.size()
        });
        stats
    }

    pub fn counters(&self) -> Result<ClipmapCounters, String> {
        let [bricks, _, segments, coverage_scans] = self.read_counter_totals()?;
        Ok(ClipmapCounters {
            pixels: u64::from(self.width) * u64::from(self.height),
            bricks,
            segments,
            coverage_scans,
        })
    }

    fn read_counter_totals(&self) -> Result<[u64; 4], String> {
        let bytes_per_row = (self.width * 16 + 255) & !255;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-counters-readback"),
            size: u64::from(bytes_per_row) * u64::from(self.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.copy_texture_to_buffer(&self.counters_texture, &buffer, bytes_per_row)?;
        let data = self.map_buffer(&buffer)?;
        let mut totals = [0; 4];
        for row in 0..self.height {
            let start = (row * bytes_per_row) as usize;
            for x in 0..self.width {
                let i = start + (x * 16) as usize;
                let read = |offset: usize| {
                    u32::from_le_bytes([
                        data[i + offset],
                        data[i + offset + 1],
                        data[i + offset + 2],
                        data[i + offset + 3],
                    ]) as u64
                };
                for (channel, total) in totals.iter_mut().enumerate() {
                    *total += read(channel * 4);
                }
            }
        }
        drop(data);
        buffer.unmap();
        Ok(totals)
    }

    /// Replace the world-space albedo regions used for shading.
    pub fn set_materials(&self, regions: &[sdf_core::MaterialRegion]) -> Result<(), String> {
        self.materials.write(&self.queue, regions)
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn texture_view(&self) -> &wgpu::TextureView {
        &self.output_view
    }

    pub fn coverage(&self) -> Coverage {
        self.plan.clipmap.coverage()
    }

    pub fn focus(&self) -> Vec3 {
        self.plan.clipmap.focus()
    }

    pub fn level_slots(&self) -> &[usize] {
        &self.stats.level_slots
    }

    /// Global atlas slot of a level-local brick, if the brick was planned.
    pub fn slot_of(&self, level: u32, coords: (u32, u32, u32)) -> Option<u32> {
        let clip = self.plan.clipmap.level(level)?;
        let cell = clip.brick_index(coords) as usize;
        if let Some(stream) = &self.stream {
            let slot = *stream.published_cells(level as usize)?.get(cell)?;
            return (slot < UNRESOLVED_SLOT).then_some(slot);
        }
        let plan = self.plan.levels.get(level as usize)?;
        let local = *plan.cells.get(cell)?;
        if local >= UNRESOLVED_SLOT {
            return None;
        }
        Some(self.plan.slot_base[level as usize] + local)
    }

    /// The world position of a brick lattice sample.
    pub fn sample_position(
        &self,
        level: u32,
        coords: (u32, u32, u32),
        sample: (u32, u32, u32),
    ) -> Option<Vec3> {
        let clip = self.plan.clipmap.level(level)?;
        let brick = clip.brick_aabb(coords)?;
        let h = clip.cell_size();
        Some(
            brick.min
                + Vec3::new(
                    f64::from(sample.0),
                    f64::from(sample.1),
                    f64::from(sample.2),
                ) * h,
        )
    }

    /// Read a brick's eight R8 texels per axis and its metadata.
    ///
    /// This is the readback the bake-value oracle uses: decode the atlas bytes,
    /// the metadata scale, and compare against the CPU teacher at
    /// [`Self::sample_position`].
    pub fn read_brick(&self, slot: u32) -> Result<(Vec<u8>, f32), String> {
        let meta = self.read_meta(slot)?;
        Ok((self.read_brick_bytes(&self.atlas, slot, 1)?, meta.1))
    }

    /// Read one brick's 8³ RGBA8 normal texels in x-major order.
    pub fn read_brick_normals(&self, slot: u32) -> Result<Vec<u8>, String> {
        if !self.normal_atlas_enabled {
            return Err("clipmap has no baked normal atlas".into());
        }
        self.read_brick_bytes(&self.normal_atlas, slot, 4)
    }

    /// Read one brick's material samples: `(albedo+coverage, surface sums)`,
    /// each a cube of RGBA8 texels with x varying fastest.
    ///
    /// This is the readback the CPU material-fold oracle compares against.
    pub fn read_material_brick(&self, slot: u32) -> Result<(Vec<u8>, Vec<u8>), String> {
        if !self.material_enabled {
            return Err("clipmap has no material atlas".into());
        }
        Ok((
            self.read_slot_bytes(&self.material_a, slot, self.material_samples, 4)?,
            self.read_slot_bytes(&self.material_b, slot, self.material_samples, 4)?,
        ))
    }

    fn read_brick_bytes(
        &self,
        texture: &wgpu::Texture,
        slot: u32,
        texel_bytes: usize,
    ) -> Result<Vec<u8>, String> {
        self.read_slot_bytes(texture, slot, 8, texel_bytes)
    }

    fn read_slot_bytes(
        &self,
        texture: &wgpu::Texture,
        slot: u32,
        side: u32,
        texel_bytes: usize,
    ) -> Result<Vec<u8>, String> {
        let bytes_per_row = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-brick-readback"),
            size: u64::from(bytes_per_row) * u64::from(side).pow(2),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-brick-copy"),
            });
        encoder.copy_texture_to_buffer(
            self.slot_texture_copy(texture, slot, side),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(side),
                },
            },
            wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: side,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        let data = self.map_buffer(&buffer)?;
        let mut samples = Vec::with_capacity(side.pow(3) as usize * texel_bytes);
        for row in data.chunks_exact(bytes_per_row as usize) {
            samples.extend_from_slice(&row[..side as usize * texel_bytes]);
        }
        drop(data);
        buffer.unmap();
        Ok(samples)
    }

    /// Read the packed pointer grids back to the CPU. Test/diagnostic helper:
    /// this is the cell-to-slot table the tracer actually walks.
    pub fn read_maps(&self) -> Result<Vec<u32>, String> {
        let grid = self.plan.clipmap.level(0).expect("level").grid();
        let levels = self.plan.levels.len() as u32;
        let bytes_per_row = 256u32;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-maps-readback"),
            size: u64::from(bytes_per_row) * u64::from(grid) * u64::from(grid * levels),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-maps-copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self._maps,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(grid),
                },
            },
            wgpu::Extent3d {
                width: grid,
                height: grid,
                depth_or_array_layers: grid * levels,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        let data = self.map_buffer(&buffer)?;
        let mut words = Vec::with_capacity((grid * grid * grid * levels) as usize);
        for z in 0..grid * levels {
            for y in 0..grid {
                let row = ((z * grid + y) * bytes_per_row) as usize;
                for x in 0..grid {
                    let i = row + x as usize * 4;
                    words.push(u32::from_le_bytes([
                        data[i],
                        data[i + 1],
                        data[i + 2],
                        data[i + 3],
                    ]));
                }
            }
        }
        drop(data);
        buffer.unmap();
        Ok(words)
    }

    /// Metadata for one global slot: `(aabb, scale, flags)`.
    pub fn read_meta(&self, slot: u32) -> Result<(Aabb, f32, u32), String> {
        let size = size_of::<GpuBrickMeta>() as u64;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-meta-readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-meta-copy"),
            });
        encoder.copy_buffer_to_buffer(&self.meta, u64::from(slot) * size, &buffer, 0, size);
        self.queue.submit(Some(encoder.finish()));
        let data = self.map_buffer(&buffer)?;
        let min = [
            f32::from_le_bytes([data[0], data[1], data[2], data[3]]) as f64,
            f32::from_le_bytes([data[4], data[5], data[6], data[7]]) as f64,
            f32::from_le_bytes([data[8], data[9], data[10], data[11]]) as f64,
        ];
        let scale = f32::from_le_bytes([data[12], data[13], data[14], data[15]]);
        let max = [
            f32::from_le_bytes([data[16], data[17], data[18], data[19]]) as f64,
            f32::from_le_bytes([data[20], data[21], data[22], data[23]]) as f64,
            f32::from_le_bytes([data[24], data[25], data[26], data[27]]) as f64,
        ];
        let flags = u32::from_le_bytes([data[28], data[29], data[30], data[31]]);
        drop(data);
        buffer.unmap();
        Ok((
            Aabb::new(Vec3::from_array(min), Vec3::from_array(max)),
            scale,
            flags,
        ))
    }

    /// Exact sample extrema written beside one baked brick.
    ///
    /// These are the interior samples used for R8 quantisation, exposed for
    /// bake-parity tests and diagnostics. Reuse proofs also cover normal halo
    /// samples when the normal atlas is enabled.
    pub fn read_sample_bounds(&self, slot: u32) -> Result<(f32, f32), String> {
        let size = size_of::<GpuBrickMeta>() as u64;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-sample-bounds-readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-sample-bounds-copy"),
            });
        encoder.copy_buffer_to_buffer(&self.meta, u64::from(slot) * size, &buffer, 0, size);
        self.queue.submit(Some(encoder.finish()));
        let data = self.map_buffer(&buffer)?;
        let min_offset = std::mem::offset_of!(GpuBrickMeta, sample_min);
        let max_offset = std::mem::offset_of!(GpuBrickMeta, sample_max);
        let min = f32::from_le_bytes([
            data[min_offset],
            data[min_offset + 1],
            data[min_offset + 2],
            data[min_offset + 3],
        ]);
        let max = f32::from_le_bytes([
            data[max_offset],
            data[max_offset + 1],
            data[max_offset + 2],
            data[max_offset + 3],
        ]);
        drop(data);
        buffer.unmap();
        Ok((min, max))
    }

    pub fn render(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
    ) -> Result<(), String> {
        self.render_inner(
            camera,
            settings,
            debug,
            self.trace_pipeline(),
            TraceOptions::default(),
        )
    }

    /// Render a transient camera cutter against the currently displayed scene.
    pub fn render_with_cut_pipe(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
        scene: &Node,
        pipe: sdf_core::player::CutPipe,
    ) -> Result<(), String> {
        let pipe = self.prepare_cut_pipe(scene, pipe)?;
        self.render_inner(
            camera,
            settings,
            debug,
            self.trace_pipeline(),
            TraceOptions {
                pipe: Some(pipe),
                ..TraceOptions::default()
            },
        )
    }

    fn prepare_cut_pipe(
        &self,
        scene: &Node,
        pipe: sdf_core::player::CutPipe,
    ) -> Result<(sdf_core::player::CutPipe, Aabb), String> {
        let scene = self
            .published_revision()
            .map_or(scene, |revision| &revision.scene);
        let bounds = self.pipe_field.prepare(
            &self.device,
            &self.queue,
            scene,
            self.revision_number(),
            pipe,
        )?;
        Ok((pipe, bounds))
    }

    fn pinned_constants(&self) -> Vec<(&'static str, f64)> {
        self.pinned.map_or_else(Vec::new, |pinned| {
            vec![
                ("PINNED_FLOOR", 1.0),
                ("PINNED_MID_START", pinned.start),
                ("PINNED_BLEND_WIDTH", pinned.blend),
            ]
        })
    }

    fn trace_pipeline(&self) -> &wgpu::ComputePipeline {
        self.trace_pipeline.get_or_init(|| {
            let fade = f64::from(u8::from(self.lod_fade.is_some()));
            let mut constants = vec![("ENABLE_LOD_FADE", fade)];
            constants.extend(self.pinned_constants());
            self.create_trace_pipeline("sdf-clipmap-trace", &constants, None)
        })
    }

    /// Trace the viewer's color and picking depth without writing diagnostic
    /// normal or traversal-counter textures.
    pub fn render_for_presentation(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
    ) -> Result<(), String> {
        self.render_for_presentation_extent(camera, settings, debug, (self.width, self.height))
    }

    /// Set the projection shared by presentation and view-prioritized streaming.
    /// The caller can trace into a matching subregion of the existing textures.
    pub fn set_presentation_aspect(&mut self, aspect: f64) {
        debug_assert!(aspect.is_finite() && aspect > 0.0);
        self.presentation_aspect = aspect;
    }

    /// Trace into the top-left portion of the existing color and depth textures,
    /// with the same projection as a full-size render. The presenter must
    /// sample only the written area.
    pub fn render_for_presentation_extent(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
        extent: (u32, u32),
    ) -> Result<(), String> {
        self.render_presentation(
            camera,
            settings,
            debug,
            TraceOptions {
                presentation_extent: Some(extent),
                ..TraceOptions::default()
            },
        )
    }

    pub fn render_presentation_with_cut_pipe(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
        extent: (u32, u32),
        scene: &Node,
        pipe: sdf_core::player::CutPipe,
    ) -> Result<(), String> {
        let pipe = self.prepare_cut_pipe(scene, pipe)?;
        self.render_presentation(
            camera,
            settings,
            debug,
            TraceOptions {
                presentation_extent: Some(extent),
                pipe: Some(pipe),
                ..TraceOptions::default()
            },
        )
    }

    /// Present independent solids with the terrain and optional live cutter.
    /// Poses only update the trace uniforms.
    pub fn render_presentation_with_actors(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
        extent: (u32, u32),
        actors: &[SphereActor],
        pipe: Option<(&Node, sdf_core::player::CutPipe)>,
    ) -> Result<(), String> {
        if actors.len() > MAX_SPHERE_ACTORS
            || actors.iter().any(|actor| {
                !actor.center.is_finite() || !actor.radius.is_finite() || actor.radius <= 0.0
            })
        {
            return Err(format!(
                "expected at most {MAX_SPHERE_ACTORS} valid sphere actors"
            ));
        }
        let pipe = pipe
            .map(|(scene, pipe)| self.prepare_cut_pipe(scene, pipe))
            .transpose()?;
        self.render_presentation(
            camera,
            settings,
            debug,
            TraceOptions {
                presentation_extent: Some(extent),
                pipe,
                actors,
                ..TraceOptions::default()
            },
        )
    }

    fn render_presentation(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
        options: TraceOptions<'_>,
    ) -> Result<(), String> {
        let extent = options.presentation_extent.expect("presentation extent");
        if extent.0 == 0 || extent.1 == 0 || extent.0 > self.width || extent.1 > self.height {
            return Err(format!(
                "presentation extent {}x{} is outside the {}x{} output",
                extent.0, extent.1, self.width, self.height
            ));
        }
        let has_actors = !options.actors.is_empty();
        let pipeline = if has_actors {
            &self.actor_presentation_pipeline
        } else {
            &self.presentation_pipeline
        }
        .get_or_init(|| {
            let fade = f64::from(u8::from(self.lod_fade.is_some()));
            let mut constants = vec![("PRESENTATION_ONLY", 1.0), ("ENABLE_LOD_FADE", fade)];
            if has_actors {
                constants.push(("ENABLE_SPHERE_ACTORS", 1.0));
            }
            constants.extend(self.pinned_constants());
            self.create_trace_pipeline("sdf-clipmap-present", &constants, None)
        });
        self.render_inner(camera, settings, debug, pipeline, options)
    }

    /// Measure trace cost without writing the per-pixel traversal counters.
    ///
    /// Color and all G-buffer outputs are still written. [`Self::counters`]
    /// will still report the most recent render that wrote the counters.
    pub fn render_without_counter_writes(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
    ) -> Result<(), String> {
        self.render_inner(
            camera,
            settings,
            debug,
            self.trace_pipeline(),
            TraceOptions {
                skip_counter_writes: true,
                ..TraceOptions::default()
            },
        )
    }

    /// Count DDA iterations and field samples with a separate trace pipeline.
    ///
    /// This recompiles the diagnostic shader and reads back its counters. Run
    /// outside timing samples. Render normally before calling [`Self::counters`]
    /// again, since this pass reuses the counter texture.
    pub fn measure_trace_work(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
    ) -> Result<ClipmapTraceWork, String> {
        let mut constants = vec![("COUNT_TRACE_WORK", 1.0)];
        constants.extend(self.pinned_constants());
        let pipeline = self.create_trace_pipeline("sdf-clipmap-trace-work", &constants, None);
        self.render_inner(
            camera,
            settings,
            DebugView::Shaded,
            &pipeline,
            TraceOptions::default(),
        )?;
        let [
            level_dda_iterations,
            detail_dda_iterations,
            march_field_samples,
            grazing_field_samples,
        ] = self.read_counter_totals()?;
        Ok(ClipmapTraceWork {
            level_dda_iterations,
            detail_dda_iterations,
            march_field_samples,
            grazing_field_samples,
        })
    }

    fn create_sculpt_trace_pipeline(
        &self,
        volume: &crate::sculpt_volume::SculptVolume,
        presentation: bool,
    ) -> wgpu::ComputePipeline {
        let fade = f64::from(u8::from(self.lod_fade.is_some()));
        let mut constants = vec![
            ("PRESENTATION_ONLY", f64::from(u8::from(presentation))),
            ("ENABLE_LOD_FADE", fade),
        ];
        constants.extend(self.pinned_constants());
        self.create_trace_pipeline(
            "sdf-sculpt-preview-trace",
            &constants,
            Some(&volume.trace_layout),
        )
    }

    fn create_trace_pipeline(
        &self,
        label: &str,
        constants: &[(&str, f64)],
        sculpt_layout: Option<&wgpu::BindGroupLayout>,
    ) -> wgpu::ComputePipeline {
        let mut constants = constants.to_vec();
        let bricks = self.atlas_side / 8;
        if bricks.is_power_of_two()
            && std::env::var("SDF_TRACE_SPECIALIZE_ATLAS").as_deref() != Ok("0")
        {
            constants.push(("ATLAS_BRICK_SHIFT", f64::from(bricks.trailing_zeros())));
        }
        if self.macro_occupancy {
            constants.push(("MACRO_OCCUPANCY", 1.0));
        }
        let source = trace_shader_source(self.hit_material_sampling, sculpt_layout.is_some());
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let mut layouts = vec![&self.trace_layout];
        layouts.extend(sculpt_layout);
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &layouts,
                push_constant_ranges: &[],
            });
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                cache: None,
            })
    }

    fn render_inner(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
        pipeline: &wgpu::ComputePipeline,
        options: TraceOptions<'_>,
    ) -> Result<(), String> {
        if settings.width as u32 != self.width || settings.height as u32 != self.height {
            return Err(format!(
                "clipmap renderer is {}x{}, settings are {}x{}",
                self.width, self.height, settings.width, settings.height
            ));
        }
        let (trace_width, trace_height) = options
            .presentation_extent
            .unwrap_or((self.width, self.height));
        let focus = self.plan.clipmap.focus();
        let active_volume = self.sculpt_volume.as_ref().filter(|_| {
            options.actors.is_empty()
                && options.pipe.is_none()
                && !options.unblended_capture
                && self.sculpt_volume_active()
        });
        let selected = self.displayed_selection();
        // Ordered previews are geometry-only. Reuse the material storage
        // binding so the trace pipeline stays within WebGPU limits.
        let program_bindings = selected
            .and_then(|c| c.ordered.as_ref())
            .map(|p| self.create_trace_bind_group_with(&p.buffer));
        if let Some(volume) = active_volume {
            let params = if let Some(cache) = selected {
                cache.params(focus, self.committed_bounds())
            } else {
                let capture = volume.capture.as_ref().expect("active sculpt capture");
                crate::sculpt_volume::Params::new(capture, focus, self.hit_material_sampling)
            };
            self.queue
                .write_buffer(&volume.params, 0, bytemuck::bytes_of(&params));
        }
        let eye = camera.eye - focus;
        let target = camera.target - focus;
        let forward = (target - eye).normalize_or_zero();
        let right = forward.cross(camera.up).normalize();
        let up = right.cross(forward);
        let tan_half = (camera.fov_y * 0.5).tan();
        let aspect = if options.presentation_extent.is_some() {
            self.presentation_aspect
        } else {
            f64::from(self.width) / f64::from(self.height)
        };
        let light = Vec3::new(-0.35, 0.8, 0.45).normalize();
        // The stack is a radius around the focus, but the eye may sit outside
        // it (compact scenes focus on their own bounds). Let rays reach the far
        // side of the stack from the eye, then cap by the caller's distance.
        let mut reach = (camera.eye - focus).length() + self.plan.clipmap.draw_distance();
        if let Some(fallback) = self.plan.clipmap.world_fallback() {
            let bounds = fallback.aabb();
            let far_corner = (bounds.min - camera.eye)
                .abs()
                .max((bounds.max - camera.eye).abs());
            reach = reach.max(far_corner.length());
        }
        let max_distance = settings.max_distance.min(reach).max(1.0);
        let feedback_origins = if !options.unblended_capture
            && self.render_first_streaming
            && self.feedback_frame.fetch_add(1, Ordering::Relaxed) % 4 == 0
            && self
                .pending_page_feedback
                .lock()
                .is_ok_and(|pending| pending.is_none())
        {
            self.stream
                .as_ref()
                .and_then(|stream| Some([stream.published_origin(0)?, stream.published_origin(1)?]))
        } else {
            None
        };
        let mut fade_frames = 0;
        if let Some(mut fade) = self
            .lod_fade
            .as_ref()
            .filter(|_| !options.unblended_capture)
            .and_then(|fade| fade.lock().ok())
        {
            if fade.advance() && debug == DebugView::Shaded {
                self.queue.write_buffer(
                    &self.brick_update_buffer,
                    (self.stats.atlas_capacity * size_of::<u32>()) as u64,
                    bytemuck::cast_slice(&fade.packed),
                );
                fade_frames = LOD_FADE_FRAMES;
            }
        }
        let mut actors = [[0.0; 4]; MAX_SPHERE_ACTORS];
        for (packed, actor) in actors.iter_mut().zip(options.actors) {
            let center = actor.center - focus;
            *packed = [
                center.x as f32,
                center.y as f32,
                center.z as f32,
                actor.radius as f32,
            ];
        }
        let params = ClipTraceParams {
            actors,
            pipe: crate::CutPipeUniform::new(options.pipe.map(|(pipe, _)| pipe), focus),
            pipe_grid: options.pipe.map_or([0.0; 4], |(_, bounds)| {
                let min = bounds.min - focus;
                [
                    min.x as f32,
                    min.y as f32,
                    min.z as f32,
                    bounds.size().x as f32,
                ]
            }),
            eye: [eye.x as f32, eye.y as f32, eye.z as f32, 1.0],
            forward: [forward.x as f32, forward.y as f32, forward.z as f32, 0.0],
            right: [right.x as f32, right.y as f32, right.z as f32, 0.0],
            up: [up.x as f32, up.y as f32, up.z as f32, 0.0],
            light: [
                light.x as f32,
                light.y as f32,
                light.z as f32,
                self.camera_fill,
            ],
            resolution: [
                trace_width,
                trace_height,
                debug.as_u32(),
                settings.max_steps,
            ],
            misc: [
                tan_half as f32,
                aspect as f32,
                settings.epsilon as f32,
                max_distance as f32,
            ],
            atlas_info: [
                self.atlas_side,
                self.atlas_side / 8,
                self.plan.levels.len() as u32,
                options.actors.len() as u32,
            ],
            // y selects atlas normals. z suppresses counters. w records hit residency.
            step_scale: [
                self.step_scale,
                if self.normal_atlas_enabled { 1.0 } else { 0.0 },
                if options.skip_counter_writes {
                    1.0
                } else {
                    0.0
                },
                (u32::from(options.record_primary_hits)
                    | (u32::from(feedback_origins.is_some()) << 1)) as f32,
            ],
            focus: [
                focus.x as f32,
                focus.y as f32,
                focus.z as f32,
                self.skip_finest_levels as f32,
            ],
            studio_color: self.studio_color,
            detail: [
                self.detail_brick as f32,
                (self.detail_brick / 7.0) as f32,
                self.detail_nodes as f32,
                if self.studio_background { 1.0 } else { 0.0 },
            ],
            debug_info: [
                self.brick_update_number,
                self.stats.atlas_capacity as u32,
                fade_frames,
                self.stream
                    .as_ref()
                    .map_or(0, |stream| stream.clipmap().config().levels),
            ],
            shadow: [
                if self.shadows.enabled { 1.0 } else { 0.0 },
                self.shadows.distance,
                self.shadows.bias,
                self.shadows.fade_voxel,
            ],
        };
        if debug == DebugView::BrickUpdates && self.brick_updates_dirty.load(Ordering::Relaxed) {
            self.queue.write_buffer(
                &self.brick_update_buffer,
                0,
                bytemuck::cast_slice(&self.brick_updates),
            );
            self.brick_updates_dirty.store(false, Ordering::Relaxed);
        }
        self.queue
            .write_buffer(&self.trace_params, 0, bytemuck::bytes_of(&params));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-trace"),
            });
        if feedback_origins.is_some() {
            encoder.clear_buffer(&self.page_feedback, 0, None);
        }
        {
            let mut timers = self
                .timers
                .as_ref()
                .filter(|_| !options.unblended_capture)
                .and_then(|timers| timers.lock().ok());
            let timestamp_writes = timers
                .as_deref_mut()
                .and_then(|timers| timers.compute_pass_timestamps(GpuSpanKind::Trace, 0));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdf-clipmap-trace-pass"),
                timestamp_writes,
            });
            if let Some(volume) = active_volume {
                let presentation = options.presentation_extent.is_some();
                let pipeline = if presentation {
                    &volume.presentation_pipeline
                } else {
                    &volume.trace_pipeline
                }
                .get_or_init(|| self.create_sculpt_trace_pipeline(volume, presentation));
                pass.set_pipeline(pipeline);
                if let Some(cache) = selected {
                    pass.set_bind_group(
                        0,
                        program_bindings.as_ref().unwrap_or(&self.trace_bind_group),
                        &[],
                    );
                    pass.set_bind_group(1, &cache.bindings, &[]);
                } else {
                    let capture = volume.capture.as_ref().expect("active sculpt capture");
                    pass.set_bind_group(0, &capture.scene_bindings, &[]);
                    pass.set_bind_group(
                        1,
                        capture.part_bindings.as_ref().unwrap_or(&volume.bindings),
                        &[],
                    );
                }
            } else {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.trace_bind_group, &[]);
            }
            pass.dispatch_workgroups(
                trace_width.div_ceil(TRACE_WORKGROUP.0),
                trace_height.div_ceil(TRACE_WORKGROUP.1),
                1,
            );
        }
        let feedback_staging = feedback_origins.map(|origins| {
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdf-primary-page-requests-readback"),
                size: FEEDBACK_BYTES,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(&self.page_feedback, 0, &buffer, 0, FEEDBACK_BYTES);
            (buffer, origins)
        });
        let finish_timers = !options.unblended_capture && self.deferred_classifier_budget.is_none();
        if finish_timers {
            if let Some(mut timers) = self.timers.as_ref().and_then(|timers| timers.lock().ok()) {
                timers.finish(&mut encoder);
            }
        }
        self.queue.submit(Some(encoder.finish()));
        if let Some((buffer, origins)) = feedback_staging {
            let (tx, ready) = std::sync::mpsc::channel();
            buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = tx.send(result);
                });
            if let Ok(mut pending) = self.pending_page_feedback.lock() {
                *pending = Some(PendingPageFeedback {
                    buffer,
                    ready,
                    eye: camera.eye,
                    forward,
                    origins,
                });
            }
        }
        if finish_timers {
            if let Some(mut timers) = self.timers.as_ref().and_then(|timers| timers.lock().ok()) {
                timers.after_submit();
            }
        }
        Ok(())
    }

    pub fn read_frame(&self) -> Result<GpuFrame, String> {
        Ok(GpuFrame {
            image: self.read_rgb()?,
            gbuffer: self.read_gbuffer()?,
        })
    }

    /// Capture the same published state without the presentation handoff.
    /// Does not advance the handoff or submit streaming feedback.
    pub fn capture_without_lod_fade(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
    ) -> Result<GpuFrame, String> {
        self.render_inner(
            camera,
            settings,
            DebugView::Shaded,
            self.trace_pipeline(),
            TraceOptions {
                skip_counter_writes: true,
                unblended_capture: true,
                ..TraceOptions::default()
            },
        )?;
        self.read_frame()
    }

    /// Render and read primary surface hits in row-major pixel order.
    /// This synchronous readback is intended for coverage diagnostics.
    pub fn trace_primary_hits(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
    ) -> Result<Vec<Option<PrimaryHit>>, String> {
        if self.stats.atlas_capacity > (1 << 25) || self.plan.clipmap.levels().len() > 32 {
            return Err("clipmap exceeds the primary hit diagnostic's encoding".into());
        }
        self.render_inner(
            camera,
            settings,
            DebugView::Shaded,
            self.trace_pipeline(),
            TraceOptions {
                record_primary_hits: true,
                ..TraceOptions::default()
            },
        )?;
        let normals = self.read_rgba32f(&self.normal_texture, "sdf-clipmap-primary-hits")?;
        Ok(normals
            .into_iter()
            .map(|normal| {
                let bits = normal[3].to_bits().checked_sub(0x0080_0000)?;
                Some(PrimaryHit {
                    level: bits & 31,
                    slot: bits >> 5,
                })
            })
            .collect())
    }

    /// Read the hit and ray distance for one pixel of the last trace.
    pub fn read_depth_at(&self, x: usize, y: usize) -> Result<Option<f32>, String> {
        if x >= self.width as usize || y >= self.height as usize {
            return Ok(None);
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-pick"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-pick"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.depth_texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: x as u32,
                    y: y as u32,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout::default(),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        let data = self.map_buffer(&buffer)?;
        let depth = f32::from_le_bytes(data[0..4].try_into().expect("depth word"));
        let hit = f32::from_le_bytes(data[4..8].try_into().expect("hit word"));
        drop(data);
        buffer.unmap();
        Ok((hit > 0.5 && depth > 0.0).then_some(depth))
    }

    fn read_rgb(&self) -> Result<Image, String> {
        let bytes_per_row = (self.width * 4 + 255) & !255;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-rgb-readback"),
            size: u64::from(bytes_per_row) * u64::from(self.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.copy_texture_to_buffer(&self.output_texture, &buffer, bytes_per_row)?;
        let data = self.map_buffer(&buffer)?;
        let mut pixels = Vec::with_capacity((self.width * self.height * 3) as usize);
        for row in 0..self.height {
            let start = (row * bytes_per_row) as usize;
            for x in 0..self.width {
                let i = start + (x * 4) as usize;
                pixels.push(data[i]);
                pixels.push(data[i + 1]);
                pixels.push(data[i + 2]);
            }
        }
        drop(data);
        buffer.unmap();
        let mut image = Image::new(self.width as usize, self.height as usize);
        image.pixels = pixels;
        Ok(image)
    }

    fn read_gbuffer(&self) -> Result<GBuffer, String> {
        let depth_hit = self.read_rgba32f(&self.depth_texture, "sdf-clipmap-depth")?;
        let normal = self.read_rgba32f(&self.normal_texture, "sdf-clipmap-normal")?;
        let mut gbuffer = GBuffer::new(self.width as usize, self.height as usize);
        for i in 0..gbuffer.pixel_count() {
            let d = depth_hit[i];
            gbuffer.depth[i] = d[0];
            gbuffer.hit[i] = u8::from(d[1] > 0.5);
            gbuffer.steps[i] = d[2].max(0.0) as u32;
            gbuffer.sdf[i] = d[3];
            let n = normal[i];
            gbuffer.normal[i] = [n[0], n[1], n[2]];
        }
        Ok(gbuffer)
    }

    fn read_rgba32f(&self, texture: &wgpu::Texture, label: &str) -> Result<Vec<[f32; 4]>, String> {
        let bytes_per_row = (self.width * 16 + 255) & !255;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: u64::from(bytes_per_row) * u64::from(self.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.copy_texture_to_buffer(texture, &buffer, bytes_per_row)?;
        let data = self.map_buffer(&buffer)?;
        let mut out = Vec::with_capacity((self.width * self.height) as usize);
        for row in 0..self.height {
            let start = (row * bytes_per_row) as usize;
            for x in 0..self.width {
                let i = start + (x * 16) as usize;
                let f = |offset: usize| {
                    f32::from_le_bytes([
                        data[i + offset],
                        data[i + offset + 1],
                        data[i + offset + 2],
                        data[i + offset + 3],
                    ])
                };
                out.push([f(0), f(4), f(8), f(12)]);
            }
        }
        drop(data);
        buffer.unmap();
        Ok(out)
    }

    fn copy_texture_to_buffer(
        &self,
        texture: &wgpu::Texture,
        buffer: &wgpu::Buffer,
        bytes_per_row: u32,
    ) -> Result<(), String> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    fn map_buffer<'a>(&self, buffer: &'a wgpu::Buffer) -> Result<wgpu::BufferView<'a>, String> {
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.wait()?;
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(format!("readback map failed: {e:?}")),
            Err(e) => return Err(format!("readback channel failed: {e}")),
        }
        Ok(slice.get_mapped_range())
    }

    fn wait(&self) -> Result<(), String> {
        self.device
            .poll(wgpu::PollType::Wait)
            .map(|_| ())
            .map_err(|e| format!("clipmap poll failed: {e:?}"))
    }
}

fn occupancy_at(cells: &[u32], grid: usize, block: [u32; 3]) -> u32 {
    let [x, y, z] = block.map(|coord| coord as usize * OCCUPANCY_BLOCK);
    for z in z..z + OCCUPANCY_BLOCK {
        for y in y..y + OCCUPANCY_BLOCK {
            let start = x + grid * (y + grid * z);
            if cells[start..start + OCCUPANCY_BLOCK]
                .iter()
                .any(|&slot| slot != EMPTY_SLOT)
            {
                return 1;
            }
        }
    }
    0
}

/// One word per 4³ block of bricks: 0 only when every cell is resolved empty.
///
/// The tracer uses this to skip an empty block with one texture load instead of
/// walking up to 64 pointer-grid cells.
fn occupancy_of(cells: &[u32], grid: usize) -> Vec<u32> {
    let blocks = (grid / OCCUPANCY_BLOCK) as u32;
    let mut words = Vec::with_capacity(blocks.pow(3) as usize);
    for z in 0..blocks {
        for y in 0..blocks {
            for x in 0..blocks {
                words.push(occupancy_at(cells, grid, [x, y, z]));
            }
        }
    }
    words
}

/// The second bit certifies that all eight 4³ blocks in the enclosing 8³
/// group are resolved empty. Patch uploads round out to whole groups first.
fn mark_empty_occupancy_groups(words: &mut [u32], [width, height, depth]: [usize; 3]) {
    let slice = width * height;
    let children = [
        0,
        1,
        width,
        width + 1,
        slice,
        slice + 1,
        slice + width,
        slice + width + 1,
    ];
    for z in (0..depth).step_by(2) {
        for y in (0..height).step_by(2) {
            for x in (0..width).step_by(2) {
                let base = x + width * y + slice * z;
                if children.iter().all(|offset| words[base + offset] == 0) {
                    for offset in children {
                        words[base + offset] = 2;
                    }
                }
            }
        }
    }
}

fn create_material_atlas(
    device: &wgpu::Device,
    side: u32,
    enabled: bool,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
) {
    let make = |label: &str| {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: side,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    };
    let (a, a_view) = make(if enabled {
        "sdf-clipmap-material-a"
    } else {
        "sdf-clipmap-material-placeholder-a"
    });
    let (b, b_view) = make(if enabled {
        "sdf-clipmap-material-b"
    } else {
        "sdf-clipmap-material-placeholder-b"
    });
    (a, a_view, b, b_view)
}

pub(super) fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(super) fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: if read_only {
                wgpu::BufferBindingType::Storage { read_only: true }
            } else {
                wgpu::BufferBindingType::Storage { read_only: false }
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_texture_entry_2d(
    binding: u32,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

pub(super) fn storage_texture_entry_3d(
    binding: u32,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D3,
        },
        count: None,
    }
}

pub(super) fn sampled_texture_entry_3d(
    binding: u32,
    filterable: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

fn sampled_texture_entry_3d_uint(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

fn bake_shader_source() -> String {
    let source = concat!(
        include_str!("fbm_terrain.wgsl"),
        "\n",
        include_str!("tape_eval.wgsl"),
        "\n",
        include_str!("bake_tape_eval.wgsl"),
        "\n",
        include_str!("deform.wgsl"),
        "\n",
        include_str!("tape_range.wgsl"),
        "\n",
        include_str!("material_fold.wgsl"),
        "\n",
        include_str!("clipmap_bake.wgsl"),
    );
    crate::sampled_field_shader(source, &["constants", "pruned_consts"])
}

fn trace_shader_source(hit_material_sampling: bool, sculpt_volume: bool) -> String {
    let trace_source = concat!(
        include_str!("material.wgsl"),
        "\n",
        include_str!("cut_pipe.wgsl"),
        "\n",
        include_str!("clipmap_trace.wgsl"),
    );
    if sculpt_volume {
        let source = format!(
            "{trace_source}\n{}\n{}\n{}",
            include_str!("sculpt_volume_params.wgsl"),
            concat!(
                include_str!("sculpt_volume/selection.wgsl"),
                "\n",
                include_str!("sculpt_volume/ordered.wgsl")
            ),
            include_str!("sculpt_volume_trace.wgsl")
        );
        return hit_material::append_shader(&source);
    }
    let trace_source = format!("{trace_source}\n
        fn ordinary_hit_material_enabled() -> bool {{ return hit_material_enabled(); }}
        fn sculpt_requires_material(hit: Hit) -> bool {{ return false; }}
        fn sculpt_material_point(hit: Hit) -> vec3<f32> {{ return hit.p + params.focus.xyz; }}
        fn trace_sculpt_preview(ro: vec3<f32>, rd: vec3<f32>, limit: f32, counters: ptr<function, vec4<u32>>) -> Hit {{
            return trace_scene_range(ro, rd, 0.0, limit, counters);
        }}");
    if hit_material_sampling {
        hit_material::append_shader(&trace_source)
    } else {
        format!(
            "{trace_source}\n
                fn hit_material_enabled() -> bool {{ return false; }}
                fn evaluate_hit_material(p: vec3<f32>, voxel: f32) -> SurfaceMaterial {{
                    return SurfaceMaterial(0.0, vec3<f32>(0.0), 0.0, 0.0, 0.0);
                }}"
        )
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod edit_budget_tests {
    use super::{EDIT_PLAN_CELLS, edit_step_cells};

    #[test]
    fn only_a_pure_foreground_edit_gets_the_edit_cell_budget() {
        assert_eq!(
            edit_step_cells(512, EDIT_PLAN_CELLS, true, false, true, false),
            8192
        );
        assert_eq!(
            edit_step_cells(512, EDIT_PLAN_CELLS, true, false, true, true),
            512
        );
        assert_eq!(
            edit_step_cells(512, EDIT_PLAN_CELLS, true, true, true, false),
            512
        );
        assert_eq!(
            edit_step_cells(512, EDIT_PLAN_CELLS, false, false, true, false),
            512
        );
        assert_eq!(
            edit_step_cells(2048, EDIT_PLAN_CELLS, true, false, true, false),
            8192
        );
        assert_eq!(
            edit_step_cells(16384, EDIT_PLAN_CELLS, true, false, true, false),
            16384
        );
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod deform_shader_tests {
    #[test]
    fn clipmap_brick_meta_layout_matches_the_wgsl_struct() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<super::GpuBrickMeta>(), 48);
        assert_eq!(offset_of!(super::GpuBrickMeta, scale), 12);
        assert_eq!(offset_of!(super::GpuBrickMeta, flags), 28);
        assert_eq!(offset_of!(super::GpuBrickMeta, sample_min), 32);
        assert_eq!(offset_of!(super::GpuBrickMeta, sample_max), 36);
        assert_eq!(offset_of!(super::GpuBrickMeta, normal_min), 40);
        assert_eq!(offset_of!(super::GpuBrickMeta, normal_max), 44);
    }

    #[test]
    fn deformation_bake_and_hit_material_shaders_validate() {
        for (name, source) in [
            ("bake", super::bake_shader_source()),
            ("hit", super::trace_shader_source(true, false)),
            ("trace", super::trace_shader_source(false, false)),
            ("sculpt trace", super::trace_shader_source(true, true)),
            ("sculpt capture", crate::sculpt_volume::bake_shader_source()),
            (
                "surface",
                include_str!("sculpt_volume/surface.wgsl").to_owned(),
            ),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("{name} WGSL: {}", error.emit_to_string(&source)));
            let mut validator = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|error| panic!("{name} WGSL: {}", error.emit_to_string(&source)));
        }
    }
}
