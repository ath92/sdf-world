//! Camera-following clipmap streaming with ordered edit revisions (Phase 8).
//!
//! A [`ClipmapStream`] owns the *published* clipmap and one active transaction.
//! An optional scheduler can park a camera transaction between bake batches.
//! Origins and edits publish atomically after the corresponding bricks have
//! been planned, baked and acknowledged. Independent regions can expose
//! unresolved cells backed by a complete ancestor. Each region replaces its
//! fallback as its bakes are acknowledged.
//!
//! The transaction has two independent sources of work:
//!
//! - **Camera work.** The window is a dense 64³ grid, so a recenter is a
//!   strided copy. Entering slabs and ring-ownership changes are planned with a
//!   hierarchical box descent over the scene octree, not a per-cell query.
//! - **Edit work.** A revision names one local change to the trailing authored
//!   edit (see [`crate::revision`]). The change's old and new influence boxes
//!   are projected into the *target* window with the prune margin and closed
//!   faces; an interval-dominance proof then decides which retained bricks
//!   outside that seed can still change. A brick that may change is copied on
//!   write: the published slot stays live and a new slot is baked, so a
//!   pending grid never points a published slot at new samples.
//!
//! Failures never publish. [`ClipmapStream::abort_pending`] retires the
//! transaction's unpublished allocations (after any submissions that could
//! reference them) and leaves the published revision rendering. The stream is
//! deliberately GPU-free: planning, ownership, retirement, budgets, and the
//! reuse proof are unit-testable without an adapter.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

pub mod edit_planning;

use self::edit_planning::KnownOccupancy;
use crate::atlas::{RunSet, SlotAllocator};
use crate::bake::{
    ActivePolicy, active_edits_with, brick_bake_bounds, dominance_active_edits_prefix,
    extend_dominance, prune_domain,
};
use crate::brickmap::{
    BRICK_GRID, BoxCursor, BoxOccupancyProfile, CellPlanner, EMPTY_SLOT, PRUNE_MARGIN_H,
    TargetCursor,
};
use crate::clipmap::{Clipmap, ClipmapError, ClipmapLevel, ClipmapPlan};
use crate::dirty_region::{project_box, project_dirty_regions};
use crate::edit::{EditList, EditOp};
use crate::edit_index::EditIndex;
use crate::interval::Interval;
use crate::math::{Aabb, Vec3};
use crate::platform::{Clock, Executor, Instant, Platform, SERIAL, Task};
use crate::revision::{
    ChangeKind, EditChange, EditProof, PublishedBounds, RevisionRef, RevisionScope, SceneRevision,
    proof_edits_for, scope_for_list,
};
use crate::scene::Node;
use crate::world_pages::{LEVELS as WORLD_PAGE_LEVELS, WorldPageCache};

/// A brick index on its level's world lattice. `i64` keeps the coordinate
/// meaningful well outside the ±2 km world.
pub type BrickLattice = [i64; 3];

/// Bricks per axis in one edit-proof block. Matches the GPU occupancy summary.
pub const PROOF_BLOCK_BRICKS: usize = 4;

/// Largest total edit-invalidated cell count one `plan_pending` call descends.
///
/// A camera entering slab is split by the caller's brick budget because its
/// many bricks are cheap; an edit box is a small, dense region whose descent is
/// expensive per cell. Capping it bounds the CPU cost of one planning call, so
/// the caller's deadline can actually be honoured. This is the first step
/// towards Milestone E's resumable jobs; the publish upload path is still
/// whole-level.
pub const MAX_EDIT_PLAN_CHUNK: usize = 256;

/// Revisions kept while a transaction is in flight. A brush burst can outrun a
/// slow publish; past this depth the stream drops the oldest revision and forces
/// one conservative invalidation, because that revision's incremental change
/// list would otherwise be lost.
const MAX_QUEUED_REVISIONS: usize = 16;

/// The camera used to order edge work. Priority is fine-to-coarse by level,
/// then in-frustum before offscreen, then nearest first.
#[derive(Clone, Copy, Debug)]
pub struct StreamView {
    pub eye: Vec3,
    pub forward: Vec3,
    pub fov_y: f64,
    pub aspect: f64,
}

impl StreamView {
    pub fn new(eye: Vec3, forward: Vec3, fov_y: f64, aspect: f64) -> Self {
        Self {
            eye,
            forward: forward.normalize_or_zero(),
            fov_y,
            aspect: aspect.max(0.01),
        }
    }
}

/// Orthonormal basis and half-angle tangents for the frustum test.
#[derive(Clone, Copy, Debug)]
struct Frustum {
    eye: Vec3,
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    tan_x: f64,
    tan_y: f64,
}

impl Frustum {
    fn new(view: StreamView) -> Self {
        let forward = view.forward.normalize_or_zero();
        let right = forward.cross(Vec3::Y);
        let right = if right.length() < 1e-9 {
            Vec3::X
        } else {
            right.normalize()
        };
        let up = right.cross(forward).normalize_or_zero();
        let tan_y = (view.fov_y * 0.5).tan().max(0.01);
        Self {
            eye: view.eye,
            forward,
            right,
            up,
            tan_x: tan_y * view.aspect,
            tan_y,
        }
    }

    /// Conservative sphere/frustum test; `radius` covers the box's corners.
    fn contains(&self, centre: Vec3, radius: f64) -> bool {
        let to = centre - self.eye;
        let depth = to.dot(self.forward);
        if depth + radius <= 0.0 {
            return false;
        }
        let x = to.dot(self.right).abs();
        let y = to.dot(self.up).abs();
        x <= depth * self.tan_x + radius && y <= depth * self.tan_y + radius
    }
}

/// One brick that still needs baking for the in-flight transaction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamJob {
    pub level: u32,
    /// Window-local cell at the time the job was planned.
    pub cell: u32,
    /// Global atlas slot assigned to this brick.
    pub slot: u32,
    /// Active edit ids in authoring order.
    pub active: Vec<u32>,
    /// Revision the active ids and tapes belong to.
    pub revision: u64,
    /// Copy this brick's samples from another slot instead of baking it.
    ///
    /// Set when another level's brick covers the same world AABB against the
    /// same revision: the R8 samples are identical by construction, so the bake
    /// is a copy. The fixed world fallback shares the coarsest moving level's
    /// lattice whenever it fits the scene at that brick size, which makes this
    /// a third of the coarse bake work in Large World.
    pub copy_from: Option<u32>,
}

impl StreamJob {
    pub fn active_count(&self) -> usize {
        self.active.len()
    }
}

/// A camera entering box fully consumed by a classifier batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassifyRegion {
    pub level: u32,
    /// Inclusive window-local cell bounds.
    pub min: [u32; 3],
    pub max: [u32; 3],
}

/// One level's inputs to the GPU classifier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassifyLevelBatch {
    pub level: u32,
    /// World origin of brick `(0, 0, 0)`.
    pub origin: Vec3,
    /// World side of one brick (`7h`).
    pub brick_size: f64,
    pub grid: u32,
    /// First candidate index in [`ClassifyBatch::cells`] for this level.
    pub cell_start: u32,
    pub cell_count: u32,
}

/// A CPU-planned candidate set handed to the GPU classifier (P0).
///
/// The CPU has already projected the dirty boxes, clipped them to ownership,
/// and marked the cells scheduled; it has made no per-brick decision. The GPU
/// answers occupancy, active lists, slots, and map writes. The reserved run set
/// is the transaction's slot supply, known before classification.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassifyBatch {
    pub levels: Vec<ClassifyLevelBatch>,
    /// `(level, cell)` pairs, level-major.
    pub cells: Vec<(u32, u32)>,
    /// True for a candidate that came from a camera entering box. Baked camera
    /// cells are attributed to the camera work for rebase bookkeeping.
    pub camera: Vec<bool>,
    /// Slots reserved for this batch; ordinal `i` maps to `runs.lookup(i)`.
    pub runs: RunSet,
    /// Camera regions processed by this batch, including partial boxes.
    pub completed_regions: Vec<ClassifyRegion>,
}

/// The GPU's per-candidate answer, in [`ClassifyBatch::cells`] order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassifyOutcome {
    pub occupied: bool,
    /// Atlas slot assigned by the compact ordinal, or `EMPTY_SLOT`.
    pub slot: u32,
    /// Exact-box enclosure from the classifier; the published reuse bound.
    pub occ_lo: f64,
    pub occ_hi: f64,
}

/// Counters for the HUD and perf JSON.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamStats {
    /// Transactions that did any work.
    pub updates: u64,
    /// Transactions that carried an edit revision.
    pub edits: u64,
    /// Edit transactions that proved several handles local instead of falling
    /// back to conservative invalidation.
    pub batched: u64,
    /// Transactions invalidated conservatively (whole published stack).
    pub conservative: u64,
    /// Edits refused before publication because they could not fit.
    pub rejected: u64,
    /// Level origins moved by those transactions, summed.
    pub level_moves: u64,
    /// Bricks reused from the published window, summed.
    pub reused: u64,
    /// Resident slots restored from world pages, summed across recenter admissions.
    pub world_page_reuses: u64,
    /// New edge bricks planned, summed.
    pub edge: u64,
    /// Planned cells that turned out empty and therefore got no slot.
    pub empty: u64,
    /// Bricks baked (planned cells with a surface).
    pub baked: u64,
    /// Completed independent-region publications. Region updates advance the
    /// camera without moving a whole level origin, so they are the camera
    /// progress signal under region coverage.
    pub region_publications: u64,
    /// Retained bricks rebaked because an edit could change their field.
    pub rebaked: u64,
    /// Bricks retired because they left the window, lost ring ownership, or were
    /// replaced by a copy-on-write slot.
    pub retired: u64,
    /// Recenters refused because the entering band was over `max_edge`.
    pub skipped: u64,
    /// Oversized recenters started after a run of skips, to catch up.
    pub forced: u64,
    /// Cells invalidated by edit proofs, summed over transactions.
    pub dirty_edit_cells: u64,
    /// Local edits published coarse-first, without waiting for fine cells.
    pub progressive_edits: u64,
    /// Fine cells deferred to regional refill by those edits, summed.
    pub deferred_edit_cells: u64,
    /// Edit-index leaves refitted in place while preparing revisions.
    pub index_refits: u64,
    /// Edit-index rebuilds while preparing revisions.
    pub index_rebuilds: u64,
    /// Level planners constructed from scratch (cold CSG arena).
    pub planner_builds: u64,
    /// Level planners kept and re-seated to a new window.
    pub planner_reuses: u64,
    /// Level planners re-lowered into their existing arena for an edit revision.
    pub planner_rebinds: u64,
    /// Tapes the planners compiled while re-lowering a scene.
    pub planner_tape_compiles: u64,
    /// Base-active lookups served from the world-brick cache.
    pub base_active_hits: u64,
    /// Base-active lookups that had to scan the static prefix.
    pub base_active_misses: u64,
    /// Cache clears forced by the entry bound.
    pub base_active_evictions: u64,
    /// Resolved camera regions whose occupancy was restored from the static base.
    pub static_plan_hits: u64,
    pub static_plan_cells: u64,
    /// Coarse atlas slots restored on camera-only origin publication.
    pub static_bake_slots: u64,
    /// Times compatible camera work yielded to an edit.
    pub camera_pauses: u64,
    /// Incomplete camera moves dropped to publish an edit on current coverage.
    pub camera_yields_for_edits: u64,
    /// Fine-region batches published ahead of normal streaming for a fresh edit.
    pub edit_region_publications: u64,
    /// Camera publications remapped after one or more compatible edits.
    pub camera_rebases: u64,
    /// Pending camera updates redirected or dropped as the eye moves away.
    pub camera_retargets: u64,
    /// Acknowledged bricks kept across those camera retargets.
    pub camera_retained_bricks: u64,
    /// Times a revision was refused because the queue was full.
    pub queue_full: u64,
    /// High-water mark of the queued revision count.
    pub max_queued_revisions: u64,
}

/// What a started transaction changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecenterStats {
    pub level_moves: u32,
    pub reused: u64,
    pub world_page_reuses: u64,
    pub edge: u64,
    /// Ordered edit changes carried by the transaction.
    pub edit_changes: u32,
    /// Cells invalidated by the edit proof, including the geometric seed.
    pub dirty_edit_cells: u64,
    /// Fine-level cells left unresolved for regional refill by a progressive
    /// edit publication. Zero on the atomic path.
    pub deferred_edit_cells: u64,
    /// True when the revision invalidated the whole published stack.
    pub conservative: bool,
    /// Index leaves the revision preparation refitted in place.
    pub index_refits: u64,
    /// True when revision preparation rebuilt the edit index.
    pub index_rebuilt: bool,
    /// Level planners re-lowered into an existing arena by this transaction.
    pub planner_rebinds: u64,
    /// Tapes compiled while re-lowering the scene.
    pub planner_tape_compiles: u64,
    /// Planners that grew past their bound and rebuilt from scratch.
    pub planner_rebuilds: u64,
}

/// Optional CPU timings inside one or more planning calls.
#[derive(Clone, Copy, Debug, Default)]
pub struct PlanTimings {
    pub occupancy: Duration,
    pub active_edits: Duration,
    pub field_bounds: Duration,
    pub box_occupancy: Option<BoxOccupancyProfile>,
}

pub enum PlanBudget {
    Cells(usize),
    /// Limit dirty cells and, on a single-threaded platform, occupancy checks.
    EditWork {
        cells: usize,
        deadline: Option<Instant>,
    },
    /// Limit camera occupancy checks and optionally stop at a deadline.
    CameraWork {
        checks: usize,
        deadline: Option<Instant>,
    },
}

fn measure_plan_work<T>(
    clock: Option<&dyn Clock>,
    total: Option<&mut Duration>,
    work: impl FnOnce() -> T,
) -> T {
    if let (Some(clock), Some(total)) = (clock, total) {
        let started = clock.now();
        let result = work();
        *total += clock.elapsed_since(started);
        result
    } else {
        work()
    }
}

/// What a publish changed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PublishStats {
    /// Levels whose pointer grid must be re-uploaded.
    pub dirty_levels: Vec<u32>,
    pub retired: u64,
    /// Scene revision now published.
    pub revision: u64,
    /// True when an edit revision was published.
    pub edited: bool,
    /// Pointer-grid bytes staged by the stream. The renderer adds occupancy
    /// and detail-map uploads before reporting the total.
    pub upload_bytes: u64,
    /// A bounded sample of regenerated resident bricks, for the viewer overlay.
    pub dirty_cells: Vec<(u32, [u32; 3])>,
    /// Resident bricks regenerated, including any beyond the sample cap.
    pub dirty_cells_total: u64,
    /// Newly baked slots made visible by this publication, including fine detail.
    pub baked_slots: Vec<u32>,
    /// Regions from one level, if this publication updated part of a map.
    pub regions: Option<RegionPublication>,
    /// Local pointer and occupancy patches published atomically with an edit.
    pub edit_patches: Vec<RegionPublication>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionPublication {
    pub level: u32,
    /// Inclusive local cell bounds.
    pub bounds: Vec<([u32; 3], [u32; 3])>,
}

impl PublishStats {
    pub fn dirty_count(&self) -> usize {
        self.dirty_levels.len()
    }
}

/// At most this many regenerated bricks are retained per publication for the
/// debug overlay. Counts stay exact; the sample only bounds memory.
pub const MAX_DIRTY_CELL_SAMPLE: usize = 4096;

/// World-brick entries retained by the static-base active-list cache.
const MAX_BASE_ACTIVE_ENTRIES: usize = 1 << 16;

/// Active ids plus the interval a static-base fold ended with.
type BaseActiveEntry = (Vec<u32>, Interval);
/// Brick size bits and world brick lattice minimum.
type BaseActiveKey = (u64, [i64; 3]);

/// Per-level cap on the regenerated-brick sample. Counts stay exact.
const PER_LEVEL_DIRTY_SAMPLE: usize = 1024;

/// An unresolved cell samples its parent. EMPTY_SLOT is an authoritative miss.
pub const UNRESOLVED_SLOT: u32 = EMPTY_SLOT - 1;
const REGION_BRICKS: i64 = 8;
const REGION_BATCH: usize = 16;
// Smaller groups keep a sharp edge from pulling a large flat face into L0.
const ADAPTIVE_REGION_BRICKS: i64 = REGION_BRICKS / 2;
const ADAPTIVE_REGION_BATCH: usize = REGION_BATCH * 3;
const MAX_STATIC_CAMERA_REGIONS: usize = 4096;
const MAX_CACHED_EDIT_PROOFS: usize = 8;
const REGION_PLAN_WORDS: usize = (REGION_BRICKS as usize).pow(3).div_ceil(64);
const CAMERA_PLAN_QUANTUM: usize = 64;
const STATIC_BAKE_FIRST_LEVEL: usize = 2;
const STATIC_BAKE_MAX_SLOTS: usize = 4096;
const STATIC_BAKE_RESERVE: usize = 32768;

/// An inclusive box of window-local cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CellBox {
    min: [u32; 3],
    max: [u32; 3],
}

impl CellBox {
    fn new(min: [u32; 3], max: [u32; 3]) -> Option<Self> {
        if min.iter().zip(max.iter()).any(|(lo, hi)| lo > hi) {
            return None;
        }
        Some(Self { min, max })
    }

    fn volume(&self) -> usize {
        (0..3)
            .map(|axis| (self.max[axis] - self.min[axis] + 1) as usize)
            .product()
    }

    fn centre(&self) -> Vec3 {
        Vec3::new(
            (f64::from(self.min[0]) + f64::from(self.max[0]) + 1.0) * 0.5,
            (f64::from(self.min[1]) + f64::from(self.max[1]) + 1.0) * 0.5,
            (f64::from(self.min[2]) + f64::from(self.max[2]) + 1.0) * 0.5,
        )
    }

    fn radius(&self) -> f64 {
        let half = Vec3::new(
            f64::from(self.max[0] - self.min[0] + 1) * 0.5,
            f64::from(self.max[1] - self.min[1] + 1) * 0.5,
            f64::from(self.max[2] - self.min[2] + 1) * 0.5,
        );
        half.length()
    }

    fn intersection(self, other: Self) -> Option<Self> {
        Self::new(
            std::array::from_fn(|axis| self.min[axis].max(other.min[axis])),
            std::array::from_fn(|axis| self.max[axis].min(other.max[axis])),
        )
    }

    fn contains(self, cell: BrickLattice) -> bool {
        (0..3).all(|axis| {
            (i64::from(self.min[axis])..=i64::from(self.max[axis])).contains(&cell[axis])
        })
    }
}

/// An exact world-aligned region, including clipped edge dimensions.
type StaticRegionKey = (u32, BrickLattice, [u32; 3]);

struct StaticRegionPlan {
    occupied: [u64; REGION_PLAN_WORDS],
    bounds: PublishedBounds,
    surfaces: usize,
}

impl StaticRegionPlan {
    fn occupied_cells(&self, region: CellBox, grid: usize) -> Vec<u32> {
        let mut cells = Vec::with_capacity(self.surfaces);
        if self.surfaces == 0 {
            return cells;
        }
        let min = region.min.map(|coordinate| coordinate as usize);
        let width = (region.max[0] - region.min[0] + 1) as usize;
        let height = (region.max[1] - region.min[1] + 1) as usize;
        for (word, mut bits) in self.occupied.into_iter().enumerate() {
            while bits != 0 {
                let offset = word * 64 + bits.trailing_zeros() as usize;
                let x = min[0] + offset % width;
                let y = min[1] + offset / width % height;
                let z = min[2] + offset / (width * height);
                cells.push(grid_index(x, y, z, grid) as u32);
                bits &= bits - 1;
            }
        }
        cells
    }
}

#[derive(Default)]
struct StaticCameraPlans {
    base: Option<RevisionRef>,
    checked: Option<(RevisionRef, bool)>,
    regions: HashMap<StaticRegionKey, StaticRegionPlan>,
    oldest: VecDeque<StaticRegionKey>,
    bakes: Option<StaticBakes>,
}

#[derive(Default)]
struct StaticBakes {
    base: Option<RevisionRef>,
    pages: WorldPageCache,
}

impl StaticBakes {
    fn set_base(&mut self, base: Option<RevisionRef>, leaving: &mut Vec<u32>) {
        let unchanged = self
            .base
            .as_ref()
            .zip(base.as_ref())
            .is_some_and(|(previous, next)| std::sync::Arc::ptr_eq(previous, next));
        if !unchanged {
            self.pages.clear(leaving);
            self.base = base;
        }
    }

    fn trim(&mut self, capacity: usize, free: usize, leaving: &mut Vec<u32>) {
        self.pages.trim_to(
            STATIC_BAKE_MAX_SLOTS.min(capacity / 16),
            STATIC_BAKE_RESERVE.min(capacity / 4),
            free,
            leaving,
        );
    }
}

fn cache_edit_proofs(revision: &SceneRevision) -> Option<Vec<EditProof<'_>>> {
    let suffix = &revision.list.edits()[revision.base_len..];
    if suffix.len() > MAX_CACHED_EDIT_PROOFS {
        return None;
    }
    suffix
        .iter()
        .map(|edit| {
            matches!(
                edit.op,
                EditOp::Union
                    | EditOp::Subtract
                    | EditOp::SmoothUnion { .. }
                    | EditOp::SmoothSubtract { .. }
            )
            .then(|| EditProof::new(edit.op, &edit.node))
        })
        .collect()
}

impl StaticCameraPlans {
    fn compatible_base(&mut self, revision: &RevisionRef) -> bool {
        if let Some((checked, compatible)) = &self.checked {
            if std::sync::Arc::ptr_eq(checked, revision) {
                return *compatible;
            }
        }
        let same_base = self
            .base
            .as_ref()
            .is_some_and(|base| revision.matches_base(&base.list));
        let is_base = revision.authored.is_empty() && revision.base_len == revision.list.len();
        if !same_base && is_base {
            self.regions.clear();
            self.oldest.clear();
            self.base = Some(revision.clone());
        }
        let compatible = same_base || is_base;
        self.checked = Some((revision.clone(), compatible));
        compatible
    }

    fn key(level: &ClipmapLevel, origin: BrickLattice, region: CellBox) -> StaticRegionKey {
        (
            level.level(),
            std::array::from_fn(|axis| origin[axis] + i64::from(region.min[axis])),
            std::array::from_fn(|axis| region.max[axis] - region.min[axis] + 1),
        )
    }

    fn get(
        &self,
        level: &ClipmapLevel,
        origin: BrickLattice,
        region: CellBox,
        proofs: &[EditProof<'_>],
    ) -> Option<&StaticRegionPlan> {
        let cached = self.regions.get(&Self::key(level, origin, region))?;
        if proofs.is_empty() {
            return Some(cached);
        }
        let margin = level.cell_size() * PRUNE_MARGIN_H;
        let min = Vec3::from_array(region.min.map(f64::from));
        let max = Vec3::from_array(region.max.map(|axis| f64::from(axis + 1)));
        let world = Aabb::new(
            level.origin() + min * level.brick_size(),
            level.origin() + max * level.brick_size(),
        )
        .expand(margin);
        proofs
            .iter()
            .all(|proof| proof.leaves_unchanged(&world, cached.bounds))
            .then_some(cached)
    }

    fn remember(&mut self, key: StaticRegionKey, plan: StaticRegionPlan) {
        if self.regions.contains_key(&key) {
            return;
        }
        if self.regions.len() == MAX_STATIC_CAMERA_REGIONS {
            let oldest = self.oldest.pop_front().expect("full region cache");
            self.regions.remove(&oldest);
        }
        self.oldest.push_back(key);
        self.regions.insert(key, plan);
    }
}

#[cfg(test)]
mod static_camera_plan_tests {
    use super::*;
    use crate::clipmap::ClipmapConfig;
    use crate::revision::EditSession;

    #[test]
    fn authored_edits_only_block_cached_regions_they_can_change() {
        let mut session = EditSession::new(Node::sphere(1.0)).unwrap();
        let base = session.freeze();
        let clipmap = Clipmap::around(ClipmapConfig::default(), Vec3::ZERO).unwrap();
        let level = clipmap.level(0).unwrap();
        let origin = origin_lattice(level);
        let region = CellBox::new([31, 31, 31], [32, 32, 32]).unwrap();
        let mut plans = StaticCameraPlans::default();
        assert!(plans.compatible_base(&base));
        plans.remember(
            StaticCameraPlans::key(level, origin, region),
            StaticRegionPlan {
                occupied: [1; REGION_PLAN_WORDS],
                bounds: PublishedBounds::Known(-1.0, 1.0),
                surfaces: 1,
            },
        );
        session.add(
            EditOp::Union,
            Node::translate(Vec3::X * 30.0, Node::sphere(0.5)),
        );
        let far = session.freeze();
        assert!(plans.compatible_base(&far));
        assert!(
            plans
                .get(level, origin, region, &cache_edit_proofs(&far).unwrap())
                .is_some()
        );

        session.add(EditOp::Subtract, Node::sphere(2.0));
        let near = session.freeze();
        assert!(plans.compatible_base(&near));
        assert!(
            plans
                .get(level, origin, region, &cache_edit_proofs(&near).unwrap())
                .is_none()
        );
        assert!(plans.compatible_base(&base));
        assert!(plans.get(level, origin, region, &[]).is_some());
    }
}

struct LevelState {
    /// Published window origin on this level's brick lattice.
    published_origin: BrickLattice,
    /// Published cell -> global slot.
    published_cells: Vec<u32>,
    /// Cached count of resident slots in `published_cells`.
    published_count: usize,
    /// Bounds of the published field over each 4³ block, from resident bricks.
    /// `None` means the block has no resident brick; infinite bounds mean a
    /// resident brick's interval is unknown, which the proof treats as dirty.
    block_bounds: Vec<Option<(f64, f64)>>,
    /// True once [`ClipmapStream::seed_bounds`] filled this level's intervals.
    bounds_seeded: bool,
}

struct PendingLevel {
    /// Window origin of the in-flight transaction.
    origin: BrickLattice,
    /// Next cell -> global slot. `None` when this level's window, ownership and
    /// field are unchanged, in which case the published grid stays valid.
    cells: Option<Vec<u32>>,
    /// Slots that left the window, lost ring ownership, or were replaced by a
    /// copy-on-write bake; retired at publish.
    leaving: Vec<u32>,
    /// Unplanned camera boxes of the new window, in window-local coordinates.
    boxes: Vec<CellBox>,
    camera_scan: Option<(CellBox, BoxCursor)>,
    /// Edit-invalidated boxes. Planned before camera work so a visible edit
    /// does not wait behind a whole entering slab.
    edit_boxes: Vec<CellBox>,
    /// Edit-invalidated bricks whose change is already proven by the per-brick
    /// interval test. These bypass the box planner's occupancy descent: their
    /// new field bounds decide whether they still hold a surface.
    direct_cells: Vec<u32>,
    edit_scan: Option<TargetCursor>,
    /// Which next-window cells have already been scheduled. Present whenever
    /// edit boxes can overlap each other or the entering band.
    planned: Option<Vec<bool>>,
    edit_patch_blocks: Option<Vec<bool>>,
    /// Regenerated resident cells, capped for the overlay.
    dirty_cells: Vec<[u32; 3]>,
    /// Resident cells invalidated on this level, including the capped portion.
    dirty_cells_total: u64,
}

impl PendingLevel {
    fn has_camera_work(&self) -> bool {
        self.camera_scan.is_some() || !self.boxes.is_empty()
    }

    fn has_edit_work(&self) -> bool {
        self.edit_scan.is_some() || !self.direct_cells.is_empty() || !self.edit_boxes.is_empty()
    }

    fn pending_cells(&self) -> usize {
        let unstarted: usize = self
            .boxes
            .iter()
            .chain(&self.edit_boxes)
            .map(CellBox::volume)
            .sum();
        unstarted
            + self.direct_cells.len()
            + self.edit_scan.as_ref().map_or(0, TargetCursor::remaining)
            + self
                .camera_scan
                .as_ref()
                .map_or(0, |(_, cursor)| cursor.remaining())
    }
}

/// A trailing operator that closes whole bricks into a region with no surface.
///
/// For a union or subtraction, every point of a brick may lie strictly inside
/// the new solid: a union leaves the brick fully negative (no zero crossing),
/// and a subtraction leaves it fully positive. For an intersection, a brick
/// outside the new solid becomes fully positive. The interval test is cheap and
/// needs no history; it is conservative because the tested interval used a
/// full voxel of margin.
enum EmptyProof {
    Inside(Node),
    Outside(Node),
}

impl EmptyProof {
    fn empties(&self, aabb: &Aabb, h: f64) -> bool {
        match self {
            Self::Inside(node) => node.interval(aabb).hi < -h,
            Self::Outside(node) => node.interval(aabb).lo > h,
        }
    }
}

struct PendingUpdate {
    /// The scene revision this transaction bakes against. `None` for a
    /// recenter-only stream that has not adopted a revision yet.
    revision: Option<RevisionRef>,
    /// The clipmap the stream is moving to. The renderer does not use it until
    /// [`ClipmapStream::publish`].
    clipmap: Clipmap,
    levels: Vec<PendingLevel>,
    /// Slots allocated by this transaction. Unpublished until commit; retired
    /// on abort.
    allocations: Vec<u32>,
    /// Planned slots whose bake/copy has not been acknowledged yet.
    outstanding: BTreeSet<u32>,
    /// Revision number is published only at commit.
    revision_number: u64,
    /// True when an edit revision is part of this transaction.
    edited: bool,
    /// Effective invalidation scope, including a conservative composite.
    scope: RevisionScope,
    /// A new trailing operator's solid can prove whole target bricks empty
    /// without an occupancy descent.
    empty_proof: Option<EmptyProof>,
    camera: Option<CameraWork>,
    regions: Option<RegionBatch>,
    edit_worker: Option<EditWorker>,
    external_plan_requested: bool,
    prepared_edit: VecDeque<PreparedBrick>,
    /// Slots assigned to this transaction's edit bricks, keyed by world brick,
    /// so a coincident-lattice level can copy instead of baking.
    edit_slots: HashMap<WorldBrick, u32>,
    /// Bounds for reused bricks, committed only on publication. Keeping them
    /// out of `slot_bounds` until then makes an aborted transaction unable to
    /// invalidate the published stack's proofs.
    bound_updates: Vec<(u32, f64, f64)>,
}

/// An occupied edit cell and its bake inputs, before atlas slots are assigned.
pub struct PreparedBrick {
    pub level: usize,
    pub cell: u32,
    pub active: Vec<u32>,
    /// Conservative enclosure of the distance and normal-stencil samples.
    pub bounds: (f64, f64),
    /// World brick this one duplicates, when another level covers the same AABB
    /// at the same brick size.
    pub alias_of: Option<(u64, [i64; 3])>,
}

/// One world brick on a given brick size, independent of the level window.
type WorldBrick = (u64, [i64; 3]);

fn world_brick(domain: &crate::brickmap::BrickmapDomain, cell: u32) -> WorldBrick {
    let brick = domain.brick_size();
    let origin = domain.brick_origin(cell);
    (
        brick.to_bits(),
        [
            (origin.x / brick).round() as i64,
            (origin.y / brick).round() as i64,
            (origin.z / brick).round() as i64,
        ],
    )
}

struct PreparedEdit {
    bricks: VecDeque<PreparedBrick>,
    planner: CellPlanner,
    base_active: HashMap<BaseActiveKey, BaseActiveEntry>,
    stats: StreamStats,
    timings: WorkerTimings,
}

/// Wall-clock breakdown of one edit-planning worker run.
///
/// The worker is the foreground-adjacent cost of an edit, so its phases are
/// reported next to the bake: planner setup, the occupancy descent, the active
/// edit list per brick, and the field bounds that gate later proofs.
#[derive(Clone, Copy, Debug, Default)]
pub struct WorkerTimings {
    pub planner_ms: f64,
    pub occupancy_ms: f64,
    pub active_ms: f64,
    pub bounds_ms: f64,
    /// Parallelism actually used for the per-brick phase.
    pub threads: usize,
}

type EditWorkerResult = Result<Option<PreparedEdit>, ClipmapError>;
type WorkerOutcome = Result<Option<PlannedSlice>, ClipmapError>;

struct EditWorker {
    handle: Option<Box<dyn Task>>,
    /// Filled by the worker body.
    result: Arc<Mutex<Option<EditWorkerResult>>>,
    cancelled: Arc<AtomicBool>,
    /// Revision the worker is classifying bricks for.
    revision: u64,
    /// When the worker was spawned.
    started: Option<Instant>,
}

/// A finished CPU edit-planning worker.
///
/// The viewer times a brush stamp through the off-thread occupancy and
/// active-list pass; the stream reports the worker once so that stage is
/// measurable without polling.
#[derive(Clone, Debug, Default)]
pub struct EditWorkerReport {
    pub revision: u64,
    /// Wall time of the worker thread, from spawn to join.
    pub ms: f64,
    /// Bricks the worker handed to the bake.
    pub bricks: usize,
    /// Distinct levels those bricks belong to, including the fixed fallback.
    pub levels: usize,
    /// Cells the occupancy descent proved empty.
    pub empty: u64,
    /// Active edit references summed over the prepared bricks.
    pub active_refs: u64,
    /// Where the worker spent its time.
    pub timings: WorkerTimings,
}

impl Drop for EditWorker {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

struct RegionBatch {
    level: usize,
    boxes: Vec<CellBox>,
    published_some: bool,
    edit_priority: bool,
}

impl PendingUpdate {
    fn can_offload_edit(&self, min_cells: usize) -> bool {
        // The browser wire format now carries sparse deformation lattices and
        // their recent-map stacks, so deformed revisions can share the same
        // planner pool as ordinary edits. Very small edits stay serial because
        // the worker round trip costs more than planning them on the caller.
        let cells: usize = self
            .levels
            .iter()
            .map(|level| level.direct_cells.len())
            .sum();
        self.edited
            && cells > 0
            && cells >= min_cells
            && self.levels.iter().all(|level| {
                !level.has_camera_work() && level.edit_boxes.is_empty() && level.edit_scan.is_none()
            })
    }

    fn region_ready(&self, index: usize, region: CellBox) -> bool {
        let level = &self.levels[index];
        let untouched = |box_: &CellBox| region.intersection(*box_).is_none();
        level.boxes.iter().all(untouched)
            && level
                .camera_scan
                .as_ref()
                .is_none_or(|(box_, _)| region.intersection(*box_).is_none())
    }
}

/// World data built for entering cells, independent of the retained map.
struct CameraWork {
    planned_regions: Vec<Vec<CellBox>>,
    baked: Vec<(usize, u32, u32)>,
    needs_rebase: bool,
    retargeted: bool,
}

impl CameraWork {
    fn new(levels: usize) -> Self {
        Self {
            planned_regions: vec![Vec::new(); levels],
            baked: Vec::new(),
            needs_rebase: false,
            retargeted: false,
        }
    }
}

/// Move processed world cells into a replacement camera update. Its boxes
/// already exclude cells outside the new window or owned by a finer level.
fn retain_camera_work(next: &mut PendingUpdate, old: PendingUpdate) -> Vec<u32> {
    let mut old_camera = old.camera.expect("camera update");
    debug_assert_eq!(old.allocations.len(), old_camera.baked.len());
    let grid = next.clipmap.levels()[0].grid() as usize;
    let deltas: Vec<BrickLattice> = next
        .levels
        .iter()
        .zip(&old.levels)
        .map(|(new, old)| std::array::from_fn(|axis| new.origin[axis] - old.origin[axis]))
        .collect();
    let mut camera = CameraWork::new(next.levels.len());
    camera.retargeted = true;
    let mut discarded = Vec::new();
    for (index, cell, slot) in old_camera.baked {
        let cell = cell as usize;
        let old_coords = [cell % grid, cell / grid % grid, cell / (grid * grid)];
        let coords = std::array::from_fn(|axis| old_coords[axis] as i64 - deltas[index][axis]);
        let level = &mut next.levels[index];
        if !level.boxes.iter().any(|bounds| bounds.contains(coords)) {
            discarded.push(slot);
            continue;
        }
        let [x, y, z] = coords.map(|value| value as usize);
        let cell = grid_index(x, y, z, grid);
        let cells = level.cells.as_mut().expect("camera work has a grid");
        debug_assert_eq!(cells[cell], EMPTY_SLOT);
        cells[cell] = slot;
        level.dirty_cells_total += 1;
        if level.dirty_cells.len() < PER_LEVEL_DIRTY_SAMPLE {
            level.dirty_cells.push([x as u32, y as u32, z as u32]);
        }
        camera.baked.push((index, cell as u32, slot));
        next.allocations.push(slot);
    }

    // Keep the resolved portion of an unfinished traversal. Its frontier
    // partitions precisely the part of the box we have not resolved yet.
    for (index, level) in old.levels.iter().enumerate() {
        if let Some((box_, cursor)) = &level.camera_scan {
            let mut resolved = vec![*box_];
            for (min, max) in cursor.pending_regions() {
                let cut = CellBox { min, max };
                resolved = resolved
                    .into_iter()
                    .flat_map(|region| subtract_box(region, Some(cut)))
                    .collect();
            }
            old_camera.planned_regions[index].extend(resolved);
        }
    }

    // Carry forward known-empty work as well as the occupied slots. Keep
    // those same regions in the proof for any later compatible edit pause.
    for (index, regions) in old_camera.planned_regions.into_iter().enumerate() {
        let boxes = &mut next.levels[index].boxes;
        let mut remaining = Vec::new();
        for region in regions {
            let bounds = (region.min.map(i64::from), region.max.map(i64::from));
            let Some(shifted) = shift_clamp_box(bounds, deltas[index], grid) else {
                continue;
            };
            for todo in boxes.drain(..) {
                if let Some(overlap) = todo.intersection(shifted) {
                    camera.planned_regions[index].push(overlap);
                    remaining.extend(subtract_box(todo, Some(overlap)));
                } else {
                    remaining.push(todo);
                }
            }
            std::mem::swap(boxes, &mut remaining);
        }
    }
    next.camera = Some(camera);
    discarded
}

/// A composite change set from one or more queued revisions.
struct Mutation {
    revision: RevisionRef,
    changes: Vec<EditChange>,
    scope: RevisionScope,
}

/// A read-only pass over the current atlas for a generated operand change.
/// Keep the revision at the queue front until all levels have been checked.
/// No slots or tentative pointer grids are owned by this pass.
struct ModelProofScan {
    proofs: Vec<(EditOp, Node)>,
    direct: Vec<Vec<u32>>,
    level: usize,
    cell: usize,
}

struct RevisionPlanner {
    revision: Option<RevisionRef>,
    planner: CellPlanner,
}

/// A low-error region stays unresolved in the pointer grid, so tracing still
/// uses its baked parent. Only the scheduler considers it complete.
struct GeometricRefinement {
    pixels_per_tolerance: f64,
    // World-space reconstruction estimates, tagged against atlas reuse.
    errors: Vec<(u64, f32)>,
    deferred: Vec<(CellBox, f64)>,
}

impl GeometricRefinement {
    fn region_error(
        &self,
        region: CellBox,
        levels: &[LevelState],
        generations: &[u64],
        grid: usize,
    ) -> f64 {
        // Work in the absolute brick lattice. Windows snap independently and
        // clipped regions need not start or end at a parent brick boundary.
        let parent = &levels[1];
        let to_parent = |xyz: [u32; 3]| -> Option<[u32; 3]> {
            let mut out = [0; 3];
            for axis in 0..3 {
                let fine = levels[0].published_origin[axis] + i64::from(xyz[axis]);
                let local = fine.div_euclid(2) - parent.published_origin[axis];
                if !(0..grid as i64).contains(&local) {
                    return None;
                }
                out[axis] = local as u32;
            }
            Some(out)
        };
        let (Some(min), Some(max)) = (to_parent(region.min), to_parent(region.max)) else {
            return f64::INFINITY;
        };
        let mut worst = 0.0_f32;
        for row in region_rows(CellBox { min, max }, grid) {
            for &slot in &parent.published_cells[row] {
                if slot == EMPTY_SLOT {
                    continue;
                }
                let Some(&(generation, error)) = self.errors.get(slot as usize) else {
                    return f64::INFINITY;
                };
                if generations[slot as usize] != generation {
                    return f64::INFINITY;
                }
                worst = worst.max(error);
            }
        }
        f64::from(worst)
    }
}

/// A clipmap with an atomic, budgeted recenter and edit transaction.
pub struct ClipmapStream {
    platform: &'static dyn Platform,
    published: Clipmap,
    levels: Vec<LevelState>,
    pending: Option<PendingUpdate>,
    parked_camera: Option<PendingUpdate>,
    interleave_camera_edits: bool,
    /// One interned planner per level, re-seated to the new window on every
    /// recenter. Reset when the scene revision changes, because the CSG arena
    /// belongs to the scene that created it.
    planners: Vec<Option<RevisionPlanner>>,
    edit_planner: Option<CellPlanner>,
    allocator: SlotAllocator,
    /// The revision the published stack bakes against.
    revision: Option<RevisionRef>,
    /// Edits that arrived while a transaction was in flight, oldest first.
    queued: VecDeque<RevisionRef>,
    model_proof_budget: Option<Duration>,
    model_scan: Option<ModelProofScan>,
    /// One queued revision was dropped; the next transaction must invalidate
    /// conservatively so the missing incremental change cannot be missed.
    /// Conservative interval of the published field per global slot.
    slot_bounds: Vec<Option<(f64, f64)>>,
    /// Exact range of the samples currently stored in each slot, when the GPU
    /// bake readback has supplied it. The stored-sample sign/value reuse proof
    /// uses this tighter range. Occupancy, static-page and block proofs keep
    /// the conservative continuous-field intervals.
    sample_bounds: Vec<Option<(f64, f64)>>,
    /// Increments whenever a slot's samples are replaced or retired. A GPU
    /// readback captured for an older generation is ignored.
    slot_generation: Vec<u64>,
    /// Publication epoch stamped into the slot tables below.
    publish_epoch: u32,
    /// Slots referenced by the newly published grids this epoch.
    slot_marks: Vec<u32>,
    /// Slots already retired this epoch.
    retire_marks: Vec<u32>,
    /// Active ids and fold interval of the static base per world brick.
    base_active: HashMap<BaseActiveKey, BaseActiveEntry>,
    /// Base prefix length the cache was built for.
    base_active_len: Option<usize>,
    static_camera_plans: Option<StaticCameraPlans>,
    /// Largest entering band a transaction may plan.
    max_edge: usize,
    /// Consecutive skipped recenters after which one oversized catch-up update
    /// is allowed.
    force_after_skips: u64,
    /// Largest focus move one recenter may chase.
    max_focus_step: f64,
    /// Allow the two finest origins to publish before unrelated outer levels.
    split_recenter: bool,
    prefer_small_regional_recenters: bool,
    latest_camera: bool,
    camera_work_budget: bool,
    missing_regions: Vec<Vec<CellBox>>,
    geometric: Option<GeometricRefinement>,
    prefer_regions: bool,
    next_region_level: usize,
    /// An outer update gets the next turn when both groups need to move.
    prefer_outer_recenter: bool,
    /// Minimum free slots kept in reserve after an edit reservation.
    edit_headroom: usize,
    /// Largest recenter a transaction may combine with an edit. A bigger one is
    /// deferred so the edit publishes at the current focus first.
    combine_edit_limit: usize,
    /// Edit cells one planning call may schedule. Interactive edits keep the
    /// conservative default; a continuous animation raises it so one pose can
    /// publish without a dozen frame-sized chunks.
    edit_plan_chunk: usize,
    /// Copy samples for a brick whose world AABB another level baked in the
    /// same revision instead of evaluating the same fold twice.
    edit_alias_coincident: bool,
    /// Threads the edit-planning worker may use; `0` picks from the machine.
    edit_worker_threads: usize,
    /// Below this many direct edit cells a worker round trip is skipped.
    edit_offload_min_cells: usize,
    external_edit_planning: bool,
    prefer_edits_on_published_stack: bool,
    prioritize_edit_regions: bool,
    /// Publish a local edit at the non-regional levels first and leave its
    /// resolved regional (finest) cells unresolved when at least this many
    /// cells would have to be rebaked. The normal region scheduler refills
    /// them while the coarse levels keep the new edit visible.
    progressive_edit_min_cells: Option<usize>,
    /// Separate threshold for deformation-only revisions. Deformation previews
    /// are repeated for the same support, so a lower threshold avoids rebaking
    /// the fine level for every pointer sample. `None` keeps non-local
    /// deformation batches atomic.
    progressive_deformation_min_cells: Option<usize>,
    /// While set, the ordinary region scheduler does not start batches for
    /// the finest regional level. Deformation gestures set this so repeated
    /// previews leave L0 unresolved until release.
    hold_fine_regions: bool,
    /// A distance gate disables and unloads this prefix of regional levels.
    distance_held_levels: usize,
    edit_region_bounds: Option<Aabb>,
    camera_yielded_for_edit: bool,
    /// An edit deferred camera work; the next oversized combined request gives
    /// the camera its own transaction without consuming the queued edit.
    camera_deferred: bool,
    skipped_run: u64,
    /// Incremental edit revisions the last transaction could not start.
    failed: Option<(RevisionRef, String)>,
    stats: StreamStats,
    /// The last worker report, taken by the renderer once.
    edit_worker_report: Option<EditWorkerReport>,
    /// The renderer classifies dirty bricks on the GPU; the CPU edit worker is
    /// disabled so a transaction uses one path or the other, never both.
    gpu_classify: bool,
    world_pages: Option<WorldPageCache>,
    front_region_requests: BTreeSet<(usize, BrickLattice)>,
}

impl ClipmapStream {
    /// Adopt a freshly planned stack.
    ///
    /// The plan's dense slots become the resident set; the pool starts after
    /// them, and every later brick is allocated from the remaining capacity.
    /// This keeps the proven full build as the initial state instead of paying
    /// a second, subtly different planner at startup.
    pub fn from_plan(plan: &ClipmapPlan, atlas_capacity: usize) -> Result<Self, ClipmapError> {
        Self::from_plan_with_platform(plan, atlas_capacity, &SERIAL)
    }

    /// Adopt a planned stack with clock and execution services from the host.
    pub fn from_plan_with_platform(
        plan: &ClipmapPlan,
        atlas_capacity: usize,
        platform: &'static dyn Platform,
    ) -> Result<Self, ClipmapError> {
        if plan.total_slots > atlas_capacity {
            return Err(ClipmapError::AtlasCapacity {
                needed: plan.total_slots,
                capacity: atlas_capacity,
            });
        }
        let mut allocator = SlotAllocator::new(atlas_capacity);
        allocator
            .allocate_many(plan.total_slots)
            .map_err(|_| ClipmapError::AtlasCapacity {
                needed: plan.total_slots,
                capacity: atlas_capacity,
            })?;

        let grid = plan
            .clipmap
            .level(0)
            .map(ClipmapLevel::grid)
            .unwrap_or(BRICK_GRID) as usize;
        let cells_per_level = grid.pow(3);
        let blocks = grid / PROOF_BLOCK_BRICKS;
        let mut levels = Vec::with_capacity(plan.levels.len());
        for (index, level_plan) in plan.levels.iter().enumerate() {
            let level = plan
                .clipmap
                .level(index as u32)
                .ok_or(ClipmapError::InvalidConfig(
                    "plan has more levels than its clipmap",
                ))?;
            let mut cells = vec![EMPTY_SLOT; cells_per_level];
            let base = plan.slot_base[index];
            let mut count = 0usize;
            for (cell, &local) in level_plan.cells.iter().enumerate() {
                if local >= UNRESOLVED_SLOT {
                    cells[cell] = local;
                } else {
                    cells[cell] = base + local;
                    count += 1;
                }
            }
            levels.push(LevelState {
                published_origin: origin_lattice(level),
                published_cells: cells,
                published_count: count,
                block_bounds: vec![None; blocks * blocks * blocks],
                bounds_seeded: false,
            });
        }

        let missing_regions = levels
            .iter()
            .take(plan.clipmap.region_levels())
            .map(|state| {
                if state.published_cells.contains(&UNRESOLVED_SLOT) {
                    missing_regions(
                        &state.published_cells,
                        state.published_origin,
                        grid,
                        REGION_BRICKS,
                    )
                } else {
                    Vec::new()
                }
            })
            .collect::<Vec<_>>();
        let next_region_level = missing_regions
            .iter()
            .rposition(|regions| !regions.is_empty())
            .unwrap_or(0);
        Ok(Self {
            platform,
            published: plan.clipmap.clone(),
            planners: (0..levels.len()).map(|_| None).collect(),
            edit_planner: None,
            levels,
            pending: None,
            parked_camera: None,
            interleave_camera_edits: false,
            allocator,
            revision: None,
            queued: VecDeque::new(),
            model_proof_budget: None,
            model_scan: None,
            slot_bounds: vec![None; atlas_capacity],
            sample_bounds: vec![None; atlas_capacity],
            slot_generation: vec![0; atlas_capacity],
            publish_epoch: 0,
            slot_marks: Vec::new(),
            retire_marks: Vec::new(),
            base_active: HashMap::new(),
            base_active_len: None,
            static_camera_plans: None,
            max_edge: 60_000,
            force_after_skips: 30,
            max_focus_step: 2.0,
            split_recenter: false,
            prefer_small_regional_recenters: false,
            latest_camera: false,
            camera_work_budget: false,
            missing_regions,
            geometric: None,
            prefer_regions: false,
            next_region_level,
            prefer_outer_recenter: false,
            edit_headroom: 2048,
            combine_edit_limit: 4096,
            edit_plan_chunk: MAX_EDIT_PLAN_CHUNK,
            edit_alias_coincident: true,
            edit_worker_threads: 0,
            edit_offload_min_cells: 0,
            external_edit_planning: false,
            prefer_edits_on_published_stack: false,
            prioritize_edit_regions: false,
            progressive_edit_min_cells: None,
            progressive_deformation_min_cells: None,
            hold_fine_regions: false,
            distance_held_levels: 0,
            edit_region_bounds: None,
            camera_yielded_for_edit: false,
            camera_deferred: false,
            skipped_run: 0,
            failed: None,
            stats: StreamStats::default(),
            edit_worker_report: None,
            gpu_classify: false,
            world_pages: None,
            front_region_requests: BTreeSet::new(),
        })
    }

    /// Clock for constructing deadlines in this stream’s time domain.
    pub fn clock(&self) -> Option<&'static dyn Clock> {
        self.platform.clock()
    }

    pub fn clipmap(&self) -> &Clipmap {
        &self.published
    }

    /// The clipmap the in-flight transaction is moving to, if any. Bake jobs use
    /// its origins; the tracer keeps using [`Self::clipmap`] until publish.
    pub fn pending_clipmap(&self) -> Option<&Clipmap> {
        self.pending.as_ref().map(|update| &update.clipmap)
    }

    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    pub fn published_cells(&self, level: usize) -> Option<&[u32]> {
        self.levels
            .get(level)
            .map(|state| state.published_cells.as_slice())
    }

    pub fn published_origin(&self, level: usize) -> Option<BrickLattice> {
        self.levels.get(level).map(|state| state.published_origin)
    }

    pub fn resident_count(&self, level: usize) -> usize {
        self.levels
            .get(level)
            .map(|state| state.published_count)
            .unwrap_or(0)
    }

    pub fn resident_total(&self) -> usize {
        self.levels.iter().map(|state| state.published_count).sum()
    }

    pub fn stats(&self) -> StreamStats {
        self.stats
    }

    pub fn atlas_in_use(&self) -> usize {
        self.allocator.in_use()
    }

    pub fn atlas_capacity(&self) -> usize {
        self.allocator.capacity()
    }

    /// Slot-pool counters: in use, free, retired, high water, allocations.
    pub fn atlas_stats(&self) -> crate::atlas::AtlasStats {
        self.allocator.stats()
    }

    /// Enable bounded fine-page residency when a fixed coarse fallback exists.
    pub fn enable_world_pages(&mut self) -> bool {
        if self.published.world_fallback().is_none() {
            return false;
        }
        self.world_pages.get_or_insert_with(WorldPageCache::default);
        true
    }

    /// Number of retained surface slots outside the active windows.
    pub fn cached_world_slots(&self) -> usize {
        self.world_pages.as_ref().map_or(0, WorldPageCache::len)
    }

    /// Primary rays report fine cells whose surface was supplied by an ancestor.
    pub fn set_world_page_requests(
        &mut self,
        cells: impl IntoIterator<Item = (usize, BrickLattice)>,
    ) {
        self.front_region_requests.clear();
        if self.world_pages.is_some() {
            self.front_region_requests.extend(
                cells
                    .into_iter()
                    .map(|(level, cell)| (level, cell.map(|axis| axis.div_euclid(REGION_BRICKS)))),
            );
        }
    }

    /// True while a transaction is in flight. The published map stays visible.
    pub fn has_pending_update(&self) -> bool {
        self.pending.is_some()
    }

    /// Includes a parked camera transaction waiting for the next update step.
    pub fn has_pending_work(&self) -> bool {
        self.pending.is_some() || self.parked_camera.is_some()
    }

    /// True while any regional level still has unresolved cells waiting for
    /// the ordinary region scheduler. A progressive edit can leave fine holes
    /// after its revision has already been published.
    pub fn has_unresolved_regions(&self) -> bool {
        self.missing_regions
            .iter()
            .any(|regions| !regions.is_empty())
    }

    /// Like [`Self::has_unresolved_regions`] but ignores levels whose refills
    /// are intentionally held (e.g. L0 during a deformation gesture, where
    /// cells are deferred until pointer release). Prevents the preview
    /// throttle from blocking on cells that are deliberately unresolved.
    pub fn has_unresolved_regions_excluding_held(&self) -> bool {
        self.missing_regions
            .iter()
            .skip(self.held_region_levels())
            .any(|regions| !regions.is_empty())
    }

    /// A progressive deformation can publish before its L0 cells. Only wait
    /// for cells in this revision's influence, never unrelated camera work or
    /// a level the viewer has deliberately suspended.
    pub fn deformation_refill_pending(&self) -> bool {
        self.edit_refill_pending(ChangeKind::Deform, None)
    }

    /// The dab overlay owns this appended suffix until its fine cells return.
    pub fn dab_refill_pending(&self, earlier: &[Aabb]) -> bool {
        self.edit_refill_pending(ChangeKind::Add, earlier.iter().copied())
    }

    /// A transformed model part can also publish before its fine surface.
    pub fn model_refill_pending(&self) -> bool {
        self.model_refill_pending_in(None)
    }

    /// Include the patch of a previous transform still displayed alongside
    /// the current one. The new revision only lists its own changes.
    pub fn model_refill_pending_in(&self, patch: Option<Aabb>) -> bool {
        self.edit_refill_pending(ChangeKind::Base, patch)
    }

    fn edit_refill_pending(&self, kind: ChangeKind, patch: impl IntoIterator<Item = Aabb>) -> bool {
        if self.holds_fine_regions() || self.missing_regions.first().is_none_or(Vec::is_empty) {
            return false;
        }
        let Some(revision) = self.published_revision() else {
            return false;
        };
        let level = &self.published.levels()[0];
        let Ok(domain) = level.domain() else {
            return false;
        };
        let cells = &self.levels[0].published_cells;
        // Match apply_revision's pruning halo without spanning the gaps
        // between reflected supports or allocating a box list per frame.
        revision
            .changes
            .iter()
            .filter(|change| change.kind == kind)
            // Moving a part can expose detail at its departure point too.
            .flat_map(|change| {
                [
                    change.new_aabb,
                    change.old_aabb.filter(|_| kind == ChangeKind::Base),
                ]
            })
            .flatten()
            .chain(patch)
            .filter_map(|bounds| project_box(&domain, &bounds))
            .any(|b| {
                let footprint = CellBox {
                    min: b.min,
                    max: b.max,
                };
                self.missing_regions[0]
                    .iter()
                    .filter_map(|region| region.intersection(footprint))
                    .any(|patch| {
                        region_rows(patch, level.grid() as usize)
                            .any(|row| cells[row].contains(&UNRESOLVED_SLOT))
                    })
            })
    }

    /// Entering cells still unplanned in a parked camera transaction.
    pub fn parked_camera_bricks(&self) -> usize {
        self.parked_camera
            .iter()
            .flat_map(|update| &update.levels)
            .flat_map(|level| &level.boxes)
            .map(CellBox::volume)
            .sum()
    }

    /// Edge cells still waiting for planning, summed over the pending boxes.
    pub fn pending_bricks(&self) -> usize {
        self.pending.as_ref().map_or(0, |update| {
            update
                .levels
                .iter()
                .map(PendingLevel::pending_cells)
                .sum::<usize>()
                + update.prepared_edit.len()
        })
    }

    /// A camera cursor keeps pruned arena indices across frames. Parkable
    /// camera work uses the cell budget, because an edit may rebind that arena.
    pub fn can_budget_camera_work(&self) -> bool {
        !self.interleave_camera_edits
            && self
                .pending
                .as_ref()
                .is_some_and(|update| update.revision.is_none())
    }

    /// A partially consumed CPU cursor must finish before switching planners.
    pub fn has_pending_camera_scan(&self) -> bool {
        self.pending.as_ref().is_some_and(|update| {
            update
                .levels
                .iter()
                .any(|level| level.camera_scan.is_some())
        })
    }

    pub fn set_camera_work_budget(&mut self, enabled: bool) {
        self.camera_work_budget = enabled;
    }

    pub fn enable_static_camera_plans(&mut self) {
        self.static_camera_plans
            .get_or_insert_with(StaticCameraPlans::default);
    }

    pub fn enable_static_camera_bakes(&mut self) {
        self.static_camera_plans
            .get_or_insert_with(StaticCameraPlans::default)
            .bakes
            .get_or_insert_with(StaticBakes::default);
    }

    /// Published scene revision number.
    pub fn revision_number(&self) -> u64 {
        self.revision
            .as_ref()
            .map(|revision| revision.number)
            .unwrap_or(0)
    }

    pub fn published_revision(&self) -> Option<&RevisionRef> {
        self.revision.as_ref()
    }

    /// Bind the revision the published stack bakes against. Ignored while a
    /// transaction is in flight: the in-flight revision stays frozen.
    pub fn set_revision(&mut self, revision: RevisionRef) {
        if self.pending.is_none() && self.parked_camera.is_none() {
            self.model_scan = None;
            self.revision = Some(revision);
        }
    }

    /// Queue a revision prepared by [`crate::revision::EditSession::freeze`].
    /// Returns false when it is already published.
    pub fn queue_revision(&mut self, revision: RevisionRef) -> bool {
        if self.pending.is_none() {
            if let Some(published) = &self.revision {
                if published.number == revision.number {
                    return false;
                }
            }
        }
        if self
            .queued
            .back()
            .is_some_and(|queued| queued.number == revision.number)
        {
            return false;
        }
        if !self.can_queue_revision() {
            // Backpressure: keep every authored revision and let the caller
            // coalesce or retry. Dropping intermediate revisions would lose
            // their incremental changes and force a whole-resident rebuild.
            self.stats.queue_full += 1;
            return false;
        }
        self.restore_deferred_regions();
        self.queued.push_back(revision);
        self.stats.max_queued_revisions = self
            .stats
            .max_queued_revisions
            .max(self.queued.len() as u64);
        true
    }

    /// Start the off-thread edit worker for an already-queued revision without
    /// planning cells, baking, or publishing. Used to overlap the next
    /// revision's preparation with the current frame's render.
    pub fn start_queued_edit_worker(&mut self) -> bool {
        if self.gpu_classify {
            // The GPU classifier is the planner for this stream; running the
            // CPU worker as well would plan the same cells twice.
            return false;
        }
        let Some(executor) = self.platform.executor() else {
            return false;
        };
        let Some(update) = self.pending.as_ref() else {
            return false;
        };
        if update.edit_worker.is_some() || !update.prepared_edit.is_empty() {
            return false;
        }
        matches!(
            self.plan_local_edit(executor, true, self.edit_plan_chunk),
            Ok(Some(_))
        )
    }

    /// Drop revisions waiting behind the in-flight transaction. Used when a
    /// viewer abandons its prepared-ahead target after a failure.
    pub fn discard_queued_edits(&mut self) -> usize {
        let count = self.queued.len();
        self.queued.clear();
        self.model_scan = None;
        count
    }

    pub fn queued_revisions(&self) -> usize {
        self.queued.len()
    }

    /// Whether the ordered queue can accept one more frozen revision.
    pub fn can_queue_revision(&self) -> bool {
        self.queued.len() < MAX_QUEUED_REVISIONS
    }

    /// Take the last finished CPU edit-planning worker report, if any.
    pub fn take_edit_worker_report(&mut self) -> Option<EditWorkerReport> {
        self.edit_worker_report.take()
    }

    /// The next queued revision. A transaction applies exactly this one.
    pub fn next_queued_revision(&self) -> Option<&RevisionRef> {
        self.queued.front()
    }

    /// The revision the next transaction will apply. An overflowing queue keeps
    /// only its newest revision and rebuilds conservatively from it.
    pub fn next_transaction_revision(&self) -> Option<&RevisionRef> {
        self.queued.front()
    }

    /// The newest queued revision.
    pub fn last_queued_revision(&self) -> Option<&RevisionRef> {
        self.queued.back()
    }

    /// Revisions that can become visible before the newest accepted edit.
    /// A camera-only transaction may already reference the published revision.
    pub fn unpublished_revisions(&self) -> impl Iterator<Item = &RevisionRef> {
        self.pending_revision()
            .into_iter()
            .filter(|r| {
                self.revision
                    .as_ref()
                    .is_none_or(|current| !std::sync::Arc::ptr_eq(r, current))
            })
            .chain(&self.queued)
    }

    /// The revision the in-flight transaction bakes against, if any.
    pub fn pending_revision(&self) -> Option<&RevisionRef> {
        self.pending
            .as_ref()
            .and_then(|update| update.revision.as_ref())
    }

    /// Effective invalidation scope of the in-flight transaction.
    pub fn pending_scope(&self) -> Option<RevisionScope> {
        self.pending.as_ref().map(|update| update.scope)
    }

    /// Shared atlas allocator, so fine patches draw from the same pool.
    pub fn allocator_mut(&mut self) -> &mut SlotAllocator {
        &mut self.allocator
    }

    /// Record slots allocated by a companion (the fine patches) so aborting the
    /// transaction retires them too.
    pub fn track_allocations(&mut self, slots: &[u32]) {
        if let Some(update) = self.pending.as_mut() {
            update.allocations.extend_from_slice(slots);
        }
    }

    /// Retire slots owned exclusively by the fine-detail map being replaced
    /// or by a discarded camera update, without scanning the level grids.
    pub fn retire_slots(&mut self, slots: &[u32]) -> usize {
        let mut retired = 0;
        let mut seen = BTreeSet::new();
        for &slot in slots {
            if !seen.insert(slot) {
                continue;
            }
            if self.allocator.is_in_use(slot) && self.allocator.retire(slot).is_ok() {
                retired += 1;
                self.stats.retired += 1;
            }
            self.slot_bounds[slot as usize] = None;
            self.reset_sample_bounds(slot);
        }
        retired
    }

    /// Why the last edit revision could not start, if it failed.
    pub fn failed_reason(&self) -> Option<&str> {
        self.failed.as_ref().map(|(_, reason)| reason.as_str())
    }

    /// Move a failed revision back to the queue.
    pub fn retry_failed_edit(&mut self) -> bool {
        let Some((revision, _)) = self.failed.take() else {
            return false;
        };
        self.restore_deferred_regions();
        self.queued.push_back(revision);
        true
    }

    pub fn clear_failed_edit(&mut self) {
        self.failed = None;
    }

    /// Conservative interval of the published field for one slot, if known.
    pub fn slot_interval(&self, slot: u32) -> Option<(f64, f64)> {
        self.slot_bounds.get(slot as usize).copied().flatten()
    }

    /// Sample extrema read back for one slot, including any normal halo, if available.
    pub fn slot_sample_bounds(&self, slot: u32) -> Option<(f64, f64)> {
        self.sample_bounds.get(slot as usize).copied().flatten()
    }

    /// Number of currently resident slots with sample-tight proof bounds.
    pub fn sample_bounds_count(&self) -> usize {
        self.sample_bounds
            .iter()
            .filter(|bound| bound.is_some())
            .count()
    }

    /// `(slot, generation)` for every slot referenced by the published grids.
    /// Used once when a scene first acquires a deformation field so the
    /// proof can seed sample-tight bounds for existing bricks.
    pub fn published_slot_tokens(&self) -> Vec<(u32, u64)> {
        let mut slots = BTreeSet::new();
        for level in &self.levels {
            for &slot in &level.published_cells {
                if slot < UNRESOLVED_SLOT {
                    slots.insert(slot);
                }
            }
        }
        slots
            .into_iter()
            .filter_map(|slot| {
                self.slot_generation(slot)
                    .map(|generation| (slot, generation))
            })
            .collect()
    }

    /// Generation token for a slot's current samples. Bumped on replacement
    /// or retirement so stale GPU readbacks cannot publish bounds.
    pub fn slot_generation(&self, slot: u32) -> Option<u64> {
        self.slot_generation.get(slot as usize).copied()
    }

    /// Install sample extrema from a GPU readback.
    ///
    /// Entries carry the generation captured when the bake was requested. A
    /// slot whose generation has moved on is silently skipped. Bounds are
    /// widened very slightly to cover f32 evaluation/rounding at the sample
    /// positions; the range is exact enough for the reuse proof but still
    /// conservative against the GPU arithmetic that produced the samples.
    pub fn apply_sample_bounds(&mut self, entries: &[(u32, u64, f32, f32)]) -> usize {
        let mut applied = 0usize;
        for &(slot, generation, lo, hi) in entries {
            let index = slot as usize;
            if self.slot_generation.get(index).copied() != Some(generation) {
                continue;
            }
            // A slot with no continuous field bound is not in a usable state
            // for a dominance proof; wait for its planning pass.
            if self.slot_bounds.get(index).copied().flatten().is_none() {
                continue;
            }
            let lo = f64::from(lo);
            let hi = f64::from(hi);
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                continue;
            }
            // The samples themselves are f32. Cover the rounding of the new
            // f32 edit value against the f64 interval bound without materially
            // loosening the proof.
            const SLACK: f64 = 1e-4;
            if let Some(bound) = self.sample_bounds.get_mut(index) {
                *bound = Some((lo - SLACK, hi + SLACK));
                applied += 1;
            }
        }
        applied
    }

    /// Clear a slot's sample readback and advance its generation.
    fn reset_sample_bounds(&mut self, slot: u32) {
        reset_slot_samples(&mut self.slot_generation, &mut self.sample_bounds, slot);
    }

    /// True when at least one region of a camera-only batch can publish.
    pub fn regional_publication_ready(&self) -> bool {
        self.pending
            .as_ref()
            .is_some_and(|update| update.regions.is_some())
            && self.ready_to_publish()
    }

    /// True when every required bake of the in-flight transaction has been
    /// planned and acknowledged.
    pub fn ready_to_publish(&self) -> bool {
        self.pending.as_ref().is_some_and(|update| {
            if let Some(batch) = &update.regions {
                let ready = |&region| update.region_ready(batch.level, region);
                return update.outstanding.is_empty()
                    && if batch.edit_priority {
                        batch.boxes.iter().all(ready)
                    } else {
                        batch.boxes.iter().any(ready)
                    };
            }
            update.edit_worker.is_none()
                && update.prepared_edit.is_empty()
                && update
                    .levels
                    .iter()
                    .all(|level| !level.has_camera_work() && !level.has_edit_work())
                && update.outstanding.is_empty()
        })
    }

    /// Override the entering-band cap (mostly for tests and tuning).
    pub fn with_max_edge(mut self, max_edge: usize) -> Self {
        self.max_edge = max_edge.max(1);
        self
    }

    pub fn set_max_edge(&mut self, max_edge: usize) {
        self.max_edge = max_edge.max(1);
    }

    pub fn set_force_after_skips(&mut self, skips: u64) {
        self.force_after_skips = skips.max(1);
    }

    pub fn set_max_focus_step(&mut self, step: f64) {
        self.max_focus_step = step.max(0.05);
    }

    pub fn with_max_focus_step(mut self, step: f64) -> Self {
        self.set_max_focus_step(step);
        self
    }

    /// Stage near and outer camera moves as separate coherent publications.
    pub fn set_split_recenter(&mut self, enabled: bool) {
        self.split_recenter = enabled;
        self.prefer_outer_recenter = false;
    }

    /// Retain the L1 fallback when it can cover the new L0 window.
    pub fn set_prefer_small_regional_recenters(&mut self, enabled: bool) {
        self.prefer_small_regional_recenters = enabled;
    }

    /// Let obsolete camera-only work yield to the current eye.
    pub fn set_latest_camera(&mut self, enabled: bool) {
        self.latest_camera = enabled;
    }

    /// Whether this focus still needs a camera update, including after an
    /// edge-cap skip or while the outer origins of a split catch up.
    pub fn has_deferred_camera_work(&self, focus: Vec3) -> bool {
        if self.needs_distance_unload()
            || self
                .missing_regions
                .iter()
                .skip(self.distance_held_levels)
                .any(|regions| !regions.is_empty())
        {
            return true;
        }
        let Some(target) = self.recenter_focus(focus) else {
            return false;
        };
        self.published.needs_recenter(target)
            || (self.latest_camera
                && self
                    .camera_target(focus, self.prefer_outer_recenter)
                    .is_some())
    }

    /// Slots kept free after an edit reservation.
    pub fn set_edit_headroom(&mut self, headroom: usize) {
        self.edit_headroom = headroom;
    }

    /// Largest recenter that may share a transaction with an edit.
    pub fn set_combine_edit_limit(&mut self, limit: usize) {
        self.combine_edit_limit = limit.max(1);
    }

    /// Allow a compatible trailing hard subtraction to publish while a
    /// camera update is paused between batches.
    pub fn set_interleave_camera_edits(&mut self, enabled: bool) {
        self.interleave_camera_edits = enabled;
    }

    /// Let a bounded edit update the resident stack before a camera move.
    pub fn set_prefer_edits_on_published_stack(&mut self, enabled: bool) {
        self.prefer_edits_on_published_stack = enabled;
    }

    /// Give a newly appended edit one turn to resolve its nearby fine bricks.
    pub fn set_prioritize_edit_regions(&mut self, enabled: bool) {
        self.prioritize_edit_regions = enabled;
        if !enabled {
            self.edit_region_bounds = None;
        }
    }

    /// Coarse-first publication for large local edits in regionized scenes.
    ///
    /// When a local edit or an append batch would rebake at least `min_cells` resolved cells of
    /// the finest regional level, the transaction updates all other levels,
    /// leaves those fine cells unresolved, and publishes. The published coarse
    /// ancestor keeps the new edit visible while the normal region scheduler
    /// refills the fine cells. `None` keeps the fully atomic path.
    pub fn set_progressive_edit_min_cells(&mut self, min_cells: Option<usize>) {
        self.progressive_edit_min_cells = min_cells.map(|cells| cells.max(1));
    }

    /// Lower-detail preview threshold for revisions whose changes are all
    /// deformations. Such revisions can span several regions (a preview
    /// replacing the previous preview) and would otherwise rebake the finest
    /// level for every pointer sample. When set, both local and batch
    /// deformation revisions may publish coarse-first using this threshold.
    /// Without it, batch deformation revisions stay atomic.
    pub fn set_progressive_deformation_min_cells(&mut self, min_cells: Option<usize>) {
        self.progressive_deformation_min_cells = min_cells.map(|cells| cells.max(1));
    }

    /// Pause ordinary region refills for the finest regional level. Coarse
    /// levels stay published and progressive edits can continue to leave fine
    /// cells unresolved; clearing this lets the region scheduler fill them.
    pub fn set_hold_fine_regions(&mut self, hold: bool) {
        self.hold_fine_regions = hold;
    }

    /// Whether the finest regional level is currently held.
    pub fn holds_fine_regions(&self) -> bool {
        self.held_region_levels() > 0
    }

    /// Suspend a prefix of regional levels at a distance. Resident bricks are
    /// retired by the next publication, and edits use the active parent maps.
    pub fn set_distance_held_levels(&mut self, count: usize) {
        self.distance_held_levels = count.min(self.region_levels());
    }

    fn held_region_levels(&self) -> usize {
        self.distance_held_levels
            .max(usize::from(self.hold_fine_regions))
    }

    fn needs_distance_unload(&self) -> bool {
        self.levels[..self.distance_held_levels]
            .iter()
            .any(|level| level.published_count > 0)
    }

    /// Spread generated-operand distance checks over interactive frames.
    /// Hosts without a clock keep the synchronous path.
    pub fn set_model_proof_budget(&mut self, budget: Option<Duration>) {
        self.model_proof_budget = budget;
    }

    /// Begin the oldest covered edit after a camera publication has freed
    /// the transaction slot, without admitting another camera move.
    pub fn admit_queued_edit_on_published_stack(&mut self) -> Option<u64> {
        if !self.prefer_edits_on_published_stack
            || self.model_scan.is_some()
            || self.pending.is_some()
            || self.parked_camera.is_some()
            || self
                .edit_region_bounds
                .is_some_and(|bounds| self.edit_regions(bounds).is_some())
            || !self.next_edit_fits_published_stack()
        {
            return None;
        }
        let mutation = self.take_mutation()?;
        let revision = mutation.revision.number;
        self.start_update(self.published.clone(), Some(mutation), false)?;
        Some(revision)
    }

    /// Set how many edit cells one planning call may schedule.
    ///
    /// The default keeps a single interactive edit bounded. A 60 Hz animation
    /// raises it to the frame's planning budget, because one pose that needs
    /// several chunks otherwise publishes too late to be useful.
    pub fn set_edit_plan_chunk(&mut self, chunk: usize) {
        self.edit_plan_chunk = chunk.max(1);
    }

    /// Reuse a coincident-lattice level's brick instead of baking it twice.
    ///
    /// Large World's fixed fallback is planned on the coarsest moving level's
    /// brick size, so an edit dirties the same world bricks at both. Their R8
    /// samples are identical for the same revision, so the fallback brick can
    /// be copied. `false` restores the duplicate bake, for A/B runs.
    pub fn set_edit_alias_coincident(&mut self, enabled: bool) {
        self.edit_alias_coincident = enabled;
    }

    /// Threads the edit-planning worker may use; `0` picks from the machine
    /// (at most eight). `1` restores the single-threaded worker, for A/B runs.
    pub fn set_edit_worker_threads(&mut self, threads: usize) {
        self.edit_worker_threads = threads;
    }

    /// Skip worker offload for transactions with fewer than `cells` direct
    /// edit targets. Zero keeps the historical behavior (offload any edit).
    pub fn set_edit_offload_min_cells(&mut self, cells: usize) {
        self.edit_offload_min_cells = cells;
    }

    pub fn max_edge(&self) -> usize {
        self.max_edge
    }

    pub fn recenter_threshold(&self) -> f64 {
        self.published
            .level(0)
            .map(ClipmapLevel::brick_size)
            .unwrap_or(0.25)
    }

    /// Fill the published slots' interval bounds from the current revision.
    ///
    /// The edit reuse proof needs a conservative bound of the *published* field
    /// over each retained brick. A freshly planned stack has the geometry but no
    /// intervals, so the owner (the renderer, which has the list) seeds them
    /// once after adopting the plan.
    pub fn seed_bounds(&mut self) -> Result<(), ClipmapError> {
        let Some(revision) = self.revision.clone() else {
            return Ok(());
        };
        for index in 0..self.levels.len() {
            let level = self
                .published
                .level(index as u32)
                .ok_or(ClipmapError::InvalidConfig("bad level index"))?;
            let domain = level.domain()?;
            let cells = self.levels[index].published_cells.clone();
            for (cell, &slot) in cells.iter().enumerate() {
                if slot >= UNRESOLVED_SLOT {
                    continue;
                }
                let active = active_edits_with(
                    &revision.list,
                    &revision.index,
                    &domain,
                    cell as u32,
                    ActivePolicy::Interval,
                );
                let (lo, hi) = brick_bake_bounds(
                    &revision.list,
                    &active,
                    &domain,
                    cell as u32,
                    revision.lipschitz,
                );
                self.slot_bounds[slot as usize] = Some((lo, hi));
            }
            self.levels[index].bounds_seeded = true;
            self.rebuild_block_bounds(index);
        }
        Ok(())
    }

    /// Advance the allocator epoch so retired slots reclaim with frame progress.
    /// Call once per submitted frame that did not publish.
    pub fn tick(&mut self) -> usize {
        self.allocator.advance_epoch()
    }

    fn recenter_focus(&self, focus: Vec3) -> Option<Vec3> {
        let current = self.published.focus();
        let delta = focus - current;
        let distance = delta.length();
        let threshold = if self.region_levels() > 0 {
            self.published.levels()[self.distance_held_levels].brick_size() * REGION_BRICKS as f64
        } else {
            self.recenter_threshold()
        };
        if distance >= threshold {
            // Bound the work from a camera that has outrun the current stack.
            Some(if distance > self.max_focus_step {
                current + delta * (self.max_focus_step / distance)
            } else {
                focus
            })
        } else {
            if self.region_levels() > 0 {
                return None;
            }
            // Preserve near-field hysteresis while settling coarse levels.
            (self.split_recenter || self.latest_camera)
                .then_some(current)
                .filter(|target| self.published.needs_recenter(*target))
        }
    }

    fn camera_candidate(
        &self,
        target: Vec3,
        prefer_outer: bool,
        split: bool,
    ) -> Option<(Clipmap, bool)> {
        const NEAR_LEVELS: usize = 2;
        let current = &self.published;
        let mut full = current.clone();
        if !full.recenter(target) {
            return None;
        }
        if !split
            || full.levels().len() <= NEAR_LEVELS
            || full.levels()[..NEAR_LEVELS] == current.levels()[..NEAR_LEVELS]
            || full.levels()[NEAR_LEVELS..] == current.levels()[NEAR_LEVELS..]
        {
            return Some((full, false));
        }
        let mixed = if prefer_outer {
            current.with_outer_levels(&full, NEAR_LEVELS)
        } else {
            full.with_outer_levels(current, NEAR_LEVELS)
        };
        Some(match mixed {
            Some(next) => (next, !prefer_outer),
            // Retain the legacy full move when the hybrid would break nesting.
            None => (full, false),
        })
    }

    fn camera_target(&self, focus: Vec3, prefer_outer: bool) -> Option<(Clipmap, bool)> {
        let base = self.recenter_focus(focus)?;
        if self.region_levels() > 0 {
            let mut near = self.published.clone();
            if !near.recenter(focus) {
                return None;
            }
            // A coarser parent can stay put as long as it contains its child.
            let fine_levels = if self.prefer_small_regional_recenters {
                1
            } else {
                self.region_levels().min(2)
            };
            let fine_levels = fine_levels.max(self.distance_held_levels + 1);
            let mixed = (fine_levels..near.config().levels as usize)
                .find_map(|split| near.with_outer_levels(&self.published, split));
            return Some((mixed.unwrap_or(near), false));
        }
        if self.camera_needs_new_anchor(focus) {
            let mut near = self.published.clone();
            near.recenter(focus);
            // Move only as many levels as are needed to keep the new fine
            // windows nested. The outer levels can stay resident and draw.
            let mixed = (2..near.levels().len())
                .find_map(|split| near.with_outer_levels(&self.published, split));
            return Some(match mixed {
                Some(near) => (near, true),
                None => (near, false),
            });
        }
        let current = self.published.focus();
        let delta = focus - current;
        let distance = delta.length();
        if self.latest_camera && distance >= 2.0 * self.max_focus_step {
            let near_extent = self.published.levels()[0].extent();
            let direction = delta / distance;
            let base_distance = (base - current).length();
            // Catch up faster when there is room in the edge budget. Bound
            // the candidates by the near window's size and fall back to the
            // ordinary step when a diagonal or shell change costs too much.
            let mut extra = distance.min(near_extent * 0.25) - base_distance;
            while extra >= self.recenter_threshold() {
                let target = current + direction * (base_distance + extra);
                if let Some(candidate) = self.bounded_camera_split(target, prefer_outer) {
                    return Some(candidate);
                }
                extra *= 0.5;
            }
        }
        let candidate = self.camera_candidate(base, prefer_outer, self.split_recenter)?;
        if !self.latest_camera || self.edge_estimate(&candidate.0) <= self.max_edge {
            return Some(candidate);
        }

        // A diagonal move can exceed the cap even at the regular step.
        // Try a near split, then shorter steps, before the skip/recovery path.
        let offset = base - current;
        let mut scale = 1.0;
        let brick = self.recenter_threshold();
        while (offset * scale).length() >= brick * 0.5 {
            let target = current + offset * scale;
            if let Some(split) = self.bounded_camera_split(target, prefer_outer) {
                return Some(split);
            }
            scale *= 0.5;
        }
        Some(candidate)
    }

    fn camera_needs_new_anchor(&self, focus: Vec3) -> bool {
        let near = self.region_levels().saturating_sub(1);
        self.camera_work_budget
            && self.latest_camera
            && !self.interleave_camera_edits
            && !self.published.levels()[near].aabb().contains(focus)
    }

    fn region_levels(&self) -> usize {
        self.missing_regions.len()
    }

    fn bounded_camera_split(&self, target: Vec3, prefer_outer: bool) -> Option<(Clipmap, bool)> {
        let fits = |candidate: &(Clipmap, bool)| self.edge_estimate(&candidate.0) <= self.max_edge;
        self.camera_candidate(target, prefer_outer, true)
            .filter(fits)
            .or_else(|| {
                // An outer turn is a preference. If the outer band is too
                // large, take a safe near turn instead of idling at the cap.
                prefer_outer
                    .then(|| self.camera_candidate(target, false, true).filter(fits))
                    .flatten()
            })
    }

    fn retarget_camera(&mut self, focus: Vec3) -> Option<RecenterStats> {
        let pending = self.pending.as_ref()?;
        let camera = pending.camera.as_ref()?;
        if !self.latest_camera
            || camera.needs_rebase
            || pending.revision.is_some()
            || !pending.outstanding.is_empty()
            || !self.queued.is_empty()
            || self.ready_to_publish()
        {
            return None;
        }

        let published_distance = (focus - self.published.focus()).length();
        let pending_distance = (focus - pending.clipmap.focus()).length();
        let margin = self.recenter_threshold();
        let reversed = pending_distance >= published_distance + margin;
        let outran_target = pending_distance >= (2.0 * self.max_focus_step).max(4.0 * margin);
        let needs_anchor = self.camera_needs_new_anchor(focus);
        let near = self.region_levels().saturating_sub(1);
        let pending_covers_eye = pending.clipmap.levels()[near].aabb().contains(focus);
        let pending_is_anchor = self.camera_needs_new_anchor(pending.clipmap.focus());
        // An ordinary update gets one restart. A direct recenter can be
        // replaced again once its entire fine window is behind the eye.
        if camera.retargeted && (!pending_is_anchor || pending_covers_eye) {
            return None;
        }
        let target_is_stale = if needs_anchor {
            !pending_covers_eye || !pending_is_anchor
        } else {
            outran_target
        };
        if !reversed && !target_is_stale {
            return None;
        }

        let Some((next, prefer_outer)) = self.camera_target(focus, false) else {
            if reversed && published_distance < margin {
                let pending = self.pending.take().expect("camera is pending");
                self.retire_slots(&pending.allocations);
                self.prefer_outer_recenter = false;
                self.stats.camera_retargets += 1;
            }
            return None;
        };
        if pending.clipmap.levels() == next.levels()
            || (focus - next.focus()).length() + margin > pending_distance
            || (!needs_anchor && self.edge_estimate(&next) > self.max_edge)
        {
            return None;
        }
        // Build against the last published grids first. If moving the target
        // fails, the existing transaction can still finish.
        let (mut next, mut stats) = self.build_update(next, None).ok()?;
        let pending = self.pending.take().expect("camera is pending");
        let discarded = retain_camera_work(&mut next, pending);
        self.retire_slots(&discarded);
        stats.edge = next
            .levels
            .iter()
            .flat_map(|level| &level.boxes)
            .map(CellBox::volume)
            .sum::<usize>() as u64;
        self.stats.camera_retargets += 1;
        self.stats.camera_retained_bricks += next.allocations.len() as u64;
        self.record_update(&stats);
        self.prefer_outer_recenter = prefer_outer;
        self.pending = Some(next);
        Some(stats)
    }

    fn record_update(&mut self, stats: &RecenterStats) {
        self.stats.updates += 1;
        self.stats.level_moves += u64::from(stats.level_moves);
        self.stats.reused += stats.reused;
        self.stats.world_page_reuses += stats.world_page_reuses;
        self.stats.edge += stats.edge;
        self.stats.dirty_edit_cells += stats.dirty_edit_cells;
        if stats.deferred_edit_cells > 0 {
            self.stats.progressive_edits += 1;
            self.stats.deferred_edit_cells += stats.deferred_edit_cells;
        }
        self.stats.planner_tape_compiles += stats.planner_tape_compiles;
    }

    fn next_edit_fits_published_stack(&self) -> bool {
        let Some(target) = self
            .queued
            .front()
            .filter(|target| target.scope.is_local_like())
        else {
            return false;
        };
        let Some(outer) = self
            .published
            .world_fallback()
            .or_else(|| self.published.levels().last())
        else {
            return false;
        };
        let covered = outer.aabb();
        target
            .changes
            .iter()
            .flat_map(|change| [change.old_aabb, change.new_aabb])
            .flatten()
            .all(|bounds| covered.contains(bounds.min) && covered.contains(bounds.max))
    }

    /// Start a transaction if the focus moved far enough or an edit revision is
    /// queued. Returns the work the transaction will need.
    ///
    /// The experimental scheduler can pause a recenter when the next edit is
    /// proven invisible to its staged entering cells. Returning to the camera
    /// first after an edit guarantees the parked recenter another planning turn.
    pub fn maybe_recenter(&mut self, focus: Vec3) -> Option<RecenterStats> {
        self.update_camera(StreamView::new(focus, Vec3::Z, 1.0, 1.0), focus)
    }

    /// Admit an origin move, edit, or a fine region using the current view.
    pub fn update_camera(&mut self, view: StreamView, focus: Vec3) -> Option<RecenterStats> {
        // A scan is tied to the published grid. Finish it before admitting
        // another camera or refill transaction against a different origin.
        if self.model_scan.is_some() {
            let mutation = self.take_mutation();
            return self.start_update(self.published.clone(), mutation, false);
        }
        let profile = std::env::var_os("SDF_STREAM_PHASE_PROFILE").is_some();
        let clock = self.clock();
        let total_started = clock.map(Clock::now);
        let mut mark = total_started;
        // A region borrows only a published origin and scene revision. Yield
        // if the eye leaves its window. Only one brush-priority batch may
        // finish ahead of the next queued edit.
        if self
            .pending
            .as_ref()
            .and_then(|update| update.regions.as_ref())
            .is_some_and(|batch| {
                batch.level < self.distance_held_levels
                    || !self.published.levels()[batch.level].aabb().contains(focus)
                    || (!batch.edit_priority && !self.queued.is_empty())
                    || (batch.published_some
                        && (self
                            .camera_target(focus, self.prefer_outer_recenter)
                            .is_some()
                            || self.missing_regions[..batch.level]
                                .iter()
                                .skip(self.held_region_levels())
                                .any(|regions| !regions.is_empty())))
            })
        {
            let region = self.pending.take().expect("region is pending");
            self.retire_slots(&region.allocations);
        }
        if self.pending.is_some() {
            if self
                .pending
                .as_ref()
                .and_then(|update| update.regions.as_ref())
                .is_some_and(|batch| batch.edit_priority)
            {
                return None;
            }
            if self.prefer_edits_on_published_stack
                && !self.camera_yielded_for_edit
                && self.pending.as_ref().is_some_and(|update| {
                    update.revision.is_none() && update.outstanding.is_empty()
                })
                && self.next_edit_fits_published_stack()
                && !self.ready_to_publish()
            {
                let camera = self.pending.take().expect("camera move is staged");
                self.retire_slots(&camera.allocations);
                self.stats.camera_yields_for_edits += 1;
                self.camera_yielded_for_edit = true;
                self.camera_deferred = true;
                let mutation = self.take_mutation();
                return self.start_update(self.published.clone(), mutation, false);
            }
            if !self.interleave_camera_edits || !self.can_park_camera() {
                return self.retarget_camera(focus);
            }
            self.parked_camera = self.pending.take();
            let camera = self
                .parked_camera
                .as_mut()
                .unwrap()
                .camera
                .as_mut()
                .unwrap();
            camera.needs_rebase = true;
            self.stats.camera_pauses += 1;
            let mutation = self.take_mutation();
            return self.start_update(self.published.clone(), mutation, false);
        }
        if let Some(mut camera) = self.parked_camera.take() {
            camera.revision_number = self.revision_number();
            self.pending = Some(camera);
            return None;
        }
        // Publish an unload even when neither the camera nor the scene moved.
        if self.needs_distance_unload() && self.queued.is_empty() {
            return self.start_update(self.published.clone(), None, false);
        }
        if let Some(bounds) = self.edit_region_bounds {
            let fine_window = self.published.levels()[0].aabb();
            if fine_window.contains(focus) {
                if let Some(regions) = self.edit_regions(bounds) {
                    if let Some(stats) = self.start_region_batch(0, regions, true) {
                        return Some(stats);
                    }
                } else if fine_window.contains(bounds.center()) {
                    self.edit_region_bounds = None;
                }
            }
        }
        let has_mutation = !self.queued.is_empty();
        let target = self.camera_target(focus, self.prefer_outer_recenter);
        let target_ms = if profile {
            lap_ms(clock, &mut mark)
        } else {
            0.0
        };
        let mut recentered = target.is_some();
        if !has_mutation
            && (!recentered
                || (self.prefer_regions && self.published.levels()[0].aabb().contains(focus)))
        {
            if let Some(stats) = self.start_regions(view) {
                self.prefer_regions = false;
                return Some(stats);
            }
        }
        if !recentered && !has_mutation {
            return None;
        }
        let (mut next, prefer_outer) =
            target.unwrap_or_else(|| (self.published.clone(), self.prefer_outer_recenter));

        // A fast flight can make the entering band larger than the whole stack.
        // When an edit is waiting, prefer publishing it at the current focus and
        // catching up with a recenter afterwards.
        let estimate = self.edge_estimate(&next);
        let edge_ms = if profile {
            lap_ms(clock, &mut mark)
        } else {
            0.0
        };
        let interleave = self.interleave_camera_edits && self.interleavable_edit();
        let separate = interleave
            || estimate > self.combine_edit_limit
            || (self.prefer_edits_on_published_stack && self.next_edit_fits_published_stack());
        let camera_turn = recentered
            && has_mutation
            && self.camera_deferred
            && (separate || estimate > self.max_edge);
        let mutation = if camera_turn {
            None
        } else {
            self.take_mutation()
        };
        let mutation_ms = if profile {
            lap_ms(clock, &mut mark)
        } else {
            0.0
        };
        if recentered && mutation.is_some() && separate {
            self.camera_deferred = true;
            // Publish the edit at the current focus and catch up with a later
            // recenter: an edit must not wait for a whole entering slab.
            next = self.published.clone();
            recentered = false;
        }
        if recentered
            && estimate > self.max_edge
            && !self.camera_needs_new_anchor(focus)
            && self.region_levels() == 0
        {
            if mutation.is_some() {
                self.camera_deferred = true;
                next = self.published.clone();
                recentered = false;
            } else {
                self.stats.skipped += 1;
                self.skipped_run += 1;
                if self.skipped_run < self.force_after_skips {
                    return None;
                }
                // A long skip run means the camera has left the published
                // window behind. Allow one oversized update rather than
                // staying stuck.
                self.stats.forced += 1;
                self.skipped_run = 0;
            }
        }
        let started = self.start_update(next, mutation, recentered);
        let update_ms = if profile {
            lap_ms(clock, &mut mark)
        } else {
            0.0
        };
        if profile {
            eprintln!(
                "camera-profile total={:.2} target={:.2} edge={:.2} mutation={:.2} \
                 start_update={:.2} recentered={} estimate={} levels={}",
                elapsed_ms(clock, total_started),
                target_ms,
                edge_ms,
                mutation_ms,
                update_ms,
                recentered,
                estimate,
                self.levels.len()
            );
        }
        if recentered && started.is_some() {
            self.prefer_outer_recenter = prefer_outer;
            self.prefer_regions = true;
        }
        started
    }

    fn edit_regions(&self, bounds: Aabb) -> Option<Vec<CellBox>> {
        if self.holds_fine_regions() {
            return None;
        }
        let regions = self.missing_regions.first()?;
        if regions.is_empty() {
            return None;
        }
        let level = &self.published.levels()[0];
        let (x, y, z) = level.brick_coords(bounds.center())?;
        let center = [x, y, z];
        let half = REGION_BRICKS as u32 / 2;
        // Cover the brush center across region boundaries, without spending
        // more work than a single ordinary region on a large brush.
        let near_center = CellBox::new(
            center.map(|coord| coord.saturating_sub(half)),
            center.map(|coord| (coord + half - 1).min(level.grid() - 1)),
        )?;
        let domain = level.domain().ok()?;
        let affected = project_dirty_regions(&domain, &[bounds]).ok()?;
        let footprint = affected.first()?;
        let footprint = CellBox::new(footprint.min, footprint.max)?.intersection(near_center)?;
        let cells = &self.levels[0].published_cells;
        let patches: Vec<_> = regions
            .iter()
            .filter_map(|region| region.intersection(footprint))
            .filter(|&patch| {
                region_rows(patch, level.grid() as usize)
                    .any(|row| cells[row].contains(&UNRESOLVED_SLOT))
            })
            .collect();
        (!patches.is_empty()).then_some(patches)
    }

    /// Enable screen-space admission for the fine window above one fully
    /// resolved fallback. Multi-stage stacks keep their normal fill order.
    pub fn enable_geometric_refinement(&mut self, height: u32, tolerance_px: f64) -> bool {
        if self.region_levels() != 1
            || self.pending.is_some()
            || self.parked_camera.is_some()
            || self.static_camera_plans.is_some()
            || self.world_pages.is_some()
            || height == 0
            || !tolerance_px.is_finite()
            || tolerance_px <= 0.0
        {
            return false;
        }
        let state = &self.levels[0];
        self.missing_regions[0] = missing_regions(
            &state.published_cells,
            state.published_origin,
            self.published.levels()[0].grid() as usize,
            ADAPTIVE_REGION_BRICKS,
        );
        self.geometric = Some(GeometricRefinement {
            pixels_per_tolerance: f64::from(height) / tolerance_px,
            errors: vec![(0, f32::INFINITY); self.slot_generation.len()],
            deferred: Vec::new(),
        });
        true
    }

    /// Ignore stale readbacks. Missing or invalid estimates always refine.
    pub fn apply_geometric_error(&mut self, slot: u32, generation: u64, error: f32) {
        if let Some(policy) = &mut self.geometric {
            if self.slot_generation.get(slot as usize) == Some(&generation)
                && error.is_finite()
                && error >= 0.0
            {
                policy.errors[slot as usize] = (generation, error);
            }
        }
    }

    pub fn deferred_geometric_regions(&self) -> Option<usize> {
        self.geometric.as_ref().map(|policy| policy.deferred.len())
    }

    /// Opportunistically refill at most one batch of deferred fine regions
    /// nearest the brush and its reflections. The batch is ordinary camera
    /// work, so an arriving edit can preempt it without delaying the stroke.
    pub fn pre_refine_brush(&mut self, centres: &[Vec3], radius: f64) -> usize {
        let Some(policy) = &self.geometric else {
            return 0;
        };
        if self.has_pending_work()
            || !self.queued.is_empty()
            || self.holds_fine_regions()
            || !self.missing_regions[0].is_empty()
            || centres.is_empty()
            || !radius.is_finite()
            || radius <= 0.0
            || centres.iter().any(|p| !p.is_finite())
        {
            return 0;
        }
        let level = &self.published.levels()[0];
        let size = level.brick_size();
        let mut candidates = Vec::new();
        for (index, &(region, _)) in policy.deferred.iter().enumerate() {
            let centre = level.origin() + region.centre() * size;
            let nearest = centres
                .iter()
                .map(|&point| {
                    let delta = (centre - point).abs();
                    delta.x.max(delta.y).max(delta.z)
                })
                .fold(f64::INFINITY, f64::min);
            if nearest <= radius + size * ADAPTIVE_REGION_BRICKS as f64 * 0.5 {
                candidates.push((index, nearest));
            }
        }
        // Preserve the edit reserve even if every candidate cell needs a slot.
        let spare = self
            .allocator
            .available()
            .saturating_sub(self.edit_headroom);
        let budget = spare / (ADAPTIVE_REGION_BRICKS as usize).pow(3);
        if candidates.is_empty() || budget == 0 {
            return 0;
        }
        candidates.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        candidates.truncate(ADAPTIVE_REGION_BATCH.min(budget));
        let regions: Vec<_> = candidates
            .iter()
            .map(|&(i, _)| policy.deferred[i].0)
            .collect();
        if self.start_region_batch(0, regions, false).is_none() {
            return 0;
        }
        // Transfer ownership only after staging succeeds. Descending indices
        // keep unprocessed entries valid across swap_remove.
        candidates.sort_unstable_by_key(|&(i, _)| std::cmp::Reverse(i));
        let policy = self.geometric.as_mut().expect("adaptive batch");
        for &(i, _) in &candidates {
            self.missing_regions[0].push(policy.deferred.swap_remove(i).0);
        }
        candidates.len()
    }

    fn restore_deferred_regions(&mut self) {
        if let Some(policy) = &mut self.geometric {
            self.missing_regions[0].extend(policy.deferred.drain(..).map(|(region, _)| region));
        }
    }

    fn select_geometric_regions(&mut self, view: StreamView) {
        let Some(policy) = &mut self.geometric else {
            return;
        };
        let level = &self.published.levels()[0];
        // A Grab preview hands off only once its footprint is fine. Keep
        // reflected supports separate, just like deformation_refill_pending.
        let mut brush = Vec::new();
        if let (Some(revision), Ok(domain)) = (&self.revision, level.domain()) {
            brush.extend(
                revision
                    .changes
                    .iter()
                    .filter(|change| change.kind == ChangeKind::Deform)
                    .filter_map(|change| project_box(&domain, change.new_aabb.as_ref()?))
                    .map(|b| CellBox {
                        min: b.min,
                        max: b.max,
                    }),
            );
        }
        let scale = policy.pixels_per_tolerance / (2.0 * (view.fov_y * 0.5).tan().max(0.01));
        let needs_detail = |region: CellBox, error: f64| {
            if error == 0.0 {
                return false;
            }
            let centre = level.origin() + region.centre() * level.brick_size();
            let depth =
                (centre - view.eye).dot(view.forward) - region.radius() * level.brick_size();
            error * scale >= depth.max(1e-6)
        };
        let active = &mut self.missing_regions[0];
        active.retain(|&region| {
            if brush
                .iter()
                .any(|patch| patch.intersection(region).is_some())
            {
                return true;
            }
            let error = policy.region_error(
                region,
                &self.levels,
                &self.slot_generation,
                level.grid() as usize,
            );
            if needs_detail(region, error) {
                true
            } else {
                policy.deferred.push((region, error));
                false
            }
        });
        // Approaching the surface wakes the relevant regions even at a fixed
        // clipmap origin. Moving away never evicts an already published brick.
        policy.deferred.retain(|&(region, error)| {
            if needs_detail(region, error) {
                active.push(region);
                false
            } else {
                true
            }
        });
    }

    fn start_regions(&mut self, view: StreamView) -> Option<RecenterStats> {
        // Start with the coarsest level affected by the move. Then descend
        // toward L0 and cycle back to fill the remaining fallback regions.
        let held = self.held_region_levels();
        if held == 0 && self.front_region_requests.is_empty() {
            self.select_geometric_regions(view);
        } else if !self.front_region_requests.is_empty() {
            self.restore_deferred_regions();
        }
        let mut candidates = (0..=self.next_region_level)
            .rev()
            .chain((self.next_region_level + 1..self.region_levels()).rev())
            .take(self.region_levels())
            .filter(|&index| !self.missing_regions[index].is_empty())
            .filter(|&index| index >= held);
        let first = candidates.next()?;
        let requested = |index: usize, region: &CellBox| {
            if self.front_region_requests.is_empty() {
                return false;
            }
            let origin = self.levels[index].published_origin;
            let key = std::array::from_fn(|axis| {
                (origin[axis] + i64::from(region.min[axis])).div_euclid(REGION_BRICKS)
            });
            self.front_region_requests.contains(&(index, key))
        };
        let needs_feedback = |index: usize| {
            self.missing_regions[index]
                .iter()
                .any(|region| requested(index, region))
        };
        let index = if !self.front_region_requests.is_empty() && !needs_feedback(first) {
            candidates
                .find(|&index| needs_feedback(index))
                .unwrap_or(first)
        } else {
            first
        };
        let level = &self.published.levels()[index];
        let frustum = Frustum::new(view);
        let origin = level.origin();
        let size = level.brick_size();
        let mut regions: Vec<_> = self.missing_regions[index]
            .iter()
            .copied()
            .map(|region| {
                (
                    region,
                    !requested(index, &region),
                    box_priority(&region, origin, size, frustum),
                )
            })
            .collect();
        regions.sort_unstable_by(|(_, a_miss, a), (_, b_miss, b)| {
            a_miss
                .cmp(b_miss)
                .then(a.0.cmp(&b.0))
                .then(a.1.total_cmp(&b.1))
        });
        let regions: Vec<_> = regions
            .into_iter()
            .take(if self.geometric.is_some() {
                ADAPTIVE_REGION_BATCH
            } else {
                REGION_BATCH
            })
            .map(|(region, _, _)| region)
            .collect();
        self.start_region_batch(index, regions, false)
    }

    fn start_region_batch(
        &mut self,
        index: usize,
        regions: Vec<CellBox>,
        edit_priority: bool,
    ) -> Option<RecenterStats> {
        let grid = self.published.levels()[index].grid() as usize;
        let (mut update, mut stats) = self.build_update(self.published.clone(), None).ok()?;
        let mut cells = self.levels[index].published_cells.clone();
        let mut planned = vec![true; cells.len()];
        for &region in &regions {
            for row in region_rows(region, grid) {
                for (slot, done) in cells[row.clone()].iter_mut().zip(&mut planned[row]) {
                    if *slot == UNRESOLVED_SLOT {
                        *slot = EMPTY_SLOT;
                        *done = false;
                    }
                }
            }
        }
        update.levels[index].cells = Some(cells);
        update.levels[index].planned = Some(planned);
        update.levels[index].boxes = if self.world_pages.is_some() {
            regions.iter().rev().copied().collect()
        } else {
            regions.clone()
        };
        stats.edge = regions.iter().map(|region| region.volume() as u64).sum();
        update.regions = Some(RegionBatch {
            level: index,
            boxes: regions,
            published_some: false,
            edit_priority,
        });
        if !edit_priority {
            self.next_region_level = index.checked_sub(1).unwrap_or(self.region_levels() - 1);
        }
        self.record_update(&stats);
        self.pending = Some(update);
        Some(stats)
    }

    fn advance_model_scan(
        &mut self,
        mutation: &Mutation,
        clock: &dyn Clock,
        budget: Duration,
    ) -> bool {
        let deadline = clock.now() + budget;
        let mut scan = self.model_scan.take().unwrap_or_else(|| ModelProofScan {
            proofs: proof_edits_for(
                self.revision.as_deref(),
                &mutation.revision,
                &mutation.changes,
            ),
            direct: vec![Vec::new(); self.levels.len()],
            level: 0,
            cell: 0,
        });
        let proofs: Vec<_> = scan
            .proofs
            .iter()
            .map(|(op, node)| EditProof::new(*op, node))
            .collect();
        let influences = influence_boxes(&mutation.changes[0]);
        while scan.level < self.levels.len() {
            let Ok(domain) = self.published.levels()[scan.level].domain() else {
                // Let the ordinary transaction report invalid input.
                return true;
            };
            let cells = &self.levels[scan.level].published_cells;
            let mut occupied = 0;
            while scan.cell < cells.len() {
                let cell = scan.cell;
                let slot = cells[cell];
                scan.cell += 1;
                if slot < UNRESOLVED_SLOT {
                    occupied += 1;
                    let world = domain
                        .brick_aabb(cell as u32)
                        .expand(domain.h() * PRUNE_MARGIN_H);
                    // The ordinary seed pass always invalidates these cells.
                    if !influences.iter().any(|b| b.intersects(&world))
                        && self.model_samples_changed(&proofs, slot, &world)
                    {
                        scan.direct[scan.level].push(cell as u32);
                    }
                }
                if occupied >= 16 || scan.cell % 4096 == 0 {
                    occupied = 0;
                    if clock.now() >= deadline {
                        self.model_scan = Some(scan);
                        return false;
                    }
                }
            }
            scan.cell = 0;
            scan.level += 1;
        }
        self.model_scan = Some(scan);
        true
    }

    fn model_samples_changed(&self, proofs: &[EditProof<'_>], slot: u32, world: &Aabb) -> bool {
        let published = match self.slot_bounds[slot as usize] {
            Some((lo, hi)) => PublishedBounds::Known(lo, hi),
            None => PublishedBounds::Unknown,
        };
        let samples = self.sample_bounds[slot as usize];
        !proofs
            .iter()
            .all(|proof| proof.leaves_unchanged_with_samples(world, published, samples))
    }

    fn start_update(
        &mut self,
        next: Clipmap,
        mutation: Option<Mutation>,
        recentered: bool,
    ) -> Option<RecenterStats> {
        let generated = mutation.as_ref().filter(|edit| {
            !recentered
                && self.parked_camera.is_none()
                && edit.scope == RevisionScope::Local
                && matches!(edit.changes.as_slice(), [c] if c.kind == ChangeKind::Base)
        });
        if let (Some(edit), Some(clock), Some(budget)) =
            (generated, self.clock(), self.model_proof_budget)
        {
            if !self.advance_model_scan(edit, clock, budget) {
                self.queued.push_front(edit.revision.clone());
                return None;
            }
        } else {
            self.model_scan = None;
        }
        let track_camera = (self.interleave_camera_edits || self.latest_camera)
            && mutation.is_none()
            && recentered;
        let mutation_revision = mutation.as_ref().map(|m| m.revision.clone());
        let result = self.build_update(next, mutation);
        self.model_scan = None;
        match result {
            Ok((mut update, mut stats)) => {
                if track_camera {
                    update.camera = Some(CameraWork::new(update.levels.len()));
                }
                self.skipped_run = 0;
                if recentered {
                    self.camera_deferred = false;
                }
                self.record_update(&stats);
                if let Some(revision) = update.revision.as_ref() {
                    stats.index_refits = revision.prep.index_refit_edits as u64;
                    stats.index_rebuilt = revision.prep.index_rebuilt;
                    self.stats.index_refits += stats.index_refits;
                    self.stats.index_rebuilds += u64::from(stats.index_rebuilt);
                }
                if update.edited {
                    self.stats.edits += 1;
                    if update.scope == RevisionScope::Batch {
                        self.stats.batched += 1;
                    }
                    if stats.conservative {
                        self.stats.conservative += 1;
                    }
                }
                self.pending = Some(update);
                Some(stats)
            }
            Err(error) => {
                // Setup may have rebound live arenas before admission failed.
                // They cannot serve a later published-revision camera update.
                self.planners.iter_mut().for_each(|planner| *planner = None);
                let reason = error.to_string();
                if matches!(error, ClipmapError::EditRejected { .. }) {
                    self.stats.rejected += 1;
                }
                if let Some(revision) = mutation_revision {
                    self.failed = Some((revision, reason));
                }
                None
            }
        }
    }

    fn can_park_camera(&self) -> bool {
        let (Some(pending), Some(published), Some(target)) =
            (&self.pending, &self.revision, self.queued.front())
        else {
            return false;
        };
        let Some(camera) = &pending.camera else {
            return false;
        };
        if !self.interleavable_edit()
            || !pending.outstanding.is_empty()
            || pending
                .levels
                .iter()
                .any(|level| level.camera_scan.is_some())
            || self.ready_to_publish()
            || target.lipschitz != published.lipschitz
        {
            return false;
        }
        let proof_edits = proof_edits_for(Some(published), target, &target.changes);
        if proof_edits.len() != 2 {
            return false;
        }
        let proofs: Vec<_> = proof_edits
            .iter()
            .map(|(op, node)| EditProof::new(*op, node))
            .collect();
        let mut bounds = vec![(0.0_f64, 0.0_f64); pending.levels.len()];
        for &(level, _, slot) in &camera.baked {
            let Some((lo, hi)) = self.slot_interval(slot) else {
                return false;
            };
            bounds[level].0 = bounds[level].0.min(lo);
            bounds[level].1 = bounds[level].1.max(hi);
        }
        camera
            .planned_regions
            .iter()
            .enumerate()
            .all(|(index, regions)| {
                let level = &pending.clipmap.levels()[index];
                // Include a positive occupancy tolerance for entered cells that
                // were inspected but required no bake.
                let margin = level.cell_size() * PRUNE_MARGIN_H;
                let (lo, hi) = bounds[index];
                let published = PublishedBounds::Known(lo.min(-margin), hi.max(margin));
                regions.iter().all(|region| {
                    let size = level.brick_size();
                    let min = Vec3::from_array(region.min.map(f64::from));
                    let max = Vec3::from_array(region.max.map(|value| f64::from(value + 1)));
                    let region =
                        Aabb::new(level.origin() + min * size, level.origin() + max * size)
                            .expand(margin);
                    proofs
                        .iter()
                        .all(|proof| proof.leaves_unchanged(&region, published))
                })
            })
    }

    fn interleavable_edit(&self) -> bool {
        self.queued.front().is_some_and(|target| {
            target.scope == RevisionScope::Local
                && matches!(
                    target.changes.as_slice(),
                    [EditChange {
                        kind: ChangeKind::Replace,
                        op: EditOp::Subtract,
                        old_op: Some(EditOp::Subtract),
                        last: true,
                        ..
                    }]
                )
        })
    }

    /// Take exactly the next command revision.
    ///
    /// Frozen batches are applied in order, one per transaction: the plan keeps
    /// commands that arrive during a frozen batch for the next revision instead
    /// of composing them. Composition would turn a mixed add/replace/remove
    /// batch conservative and stall the queue.
    fn take_mutation(&mut self) -> Option<Mutation> {
        let revision = self.queued.pop_front()?;
        if revision
            .changes
            .iter()
            .any(|change| change.kind == ChangeKind::Base)
        {
            // The prefix length alone no longer identifies cached active sets.
            self.base_active.clear();
            self.base_active_len = None;
        }
        Some(Mutation {
            changes: revision.changes.clone(),
            scope: revision.scope,
            revision,
        })
    }

    fn edge_estimate(&self, next: &Clipmap) -> usize {
        let grid = self
            .published
            .level(0)
            .map(ClipmapLevel::grid)
            .unwrap_or(BRICK_GRID) as usize;
        let cells_per_level = grid.pow(3);
        let mut estimate = 0usize;
        for index in 0..self.levels.len() {
            let Some(level) = next.level(index as u32) else {
                continue;
            };
            let origin = origin_lattice(level);
            let published = self.levels[index].published_origin;
            let delta = [
                origin[0] - published[0],
                origin[1] - published[1],
                origin[2] - published[2],
            ];
            if self.latest_camera {
                estimate += self
                    .camera_boxes(next, index, delta, grid)
                    .iter()
                    .map(CellBox::volume)
                    .sum::<usize>();
                continue;
            }
            let overlap = delta
                .iter()
                .map(|d| (grid as i64 - d.unsigned_abs().min(grid as u64) as i64).max(0) as usize)
                .product::<usize>();
            estimate += cells_per_level - overlap;
        }
        estimate
    }

    fn camera_boxes(
        &self,
        next: &Clipmap,
        index: usize,
        delta: BrickLattice,
        grid: usize,
    ) -> Vec<CellBox> {
        if index < self.region_levels() {
            return Vec::new();
        }
        let mut boxes = entering_boxes(delta, grid);
        if !next.culls_inner(index) {
            return boxes;
        }
        let level = &next.levels()[index];
        let unowned = unowned_box(level, index, next).and_then(|bounds| clamp_box(bounds, grid));
        if next.levels()[index - 1] != self.published.levels()[index - 1] {
            let old_level = &self.published.levels()[index];
            // Refill cells exposed by the moving finer cube. They are
            // inside the old window and disjoint from the entering slabs.
            let old_unowned = unowned_box(old_level, index, &self.published)
                .and_then(|bounds| shift_clamp_box(bounds, delta, grid));
            boxes.extend(old_unowned);
        }
        boxes
            .into_iter()
            .flat_map(|box_| subtract_box(box_, unowned))
            .collect()
    }

    /// Remap the retained window and layer the edit invalidation on it.
    fn build_update(
        &mut self,
        next: Clipmap,
        mutation: Option<Mutation>,
    ) -> Result<(PendingUpdate, RecenterStats), ClipmapError> {
        let profile = std::env::var_os("SDF_STREAM_PHASE_PROFILE").is_some();
        let clock = self.clock();
        let total_started = clock.map(Clock::now);
        let mut boxes_ms = 0.0;
        if next.world_fallback().is_some()
            && mutation.as_ref().is_some_and(|mutation| {
                mutation.scope != RevisionScope::Unchanged
                    && !next.world_fallback_covers(mutation.revision.scene.aabb())
            })
        {
            return Err(ClipmapError::EditRejected {
                reason: "scene bounds grew beyond the fixed world fallback; rebuild the clipmap"
                    .into(),
            });
        }
        let grid = self
            .published
            .level(0)
            .ok_or(ClipmapError::InvalidConfig("clipmap has no level 0"))?
            .grid() as usize;
        let origins: Vec<BrickLattice> = (0..self.levels.len())
            .map(|index| {
                next.level(index as u32)
                    .map(origin_lattice)
                    .unwrap_or([0, 0, 0])
            })
            .collect();
        let deltas: Vec<BrickLattice> = (0..self.levels.len())
            .map(|index| {
                [
                    origins[index][0] - self.levels[index].published_origin[0],
                    origins[index][1] - self.levels[index].published_origin[1],
                    origins[index][2] - self.levels[index].published_origin[2],
                ]
            })
            .collect();
        let moved_any = deltas.iter().any(|delta| *delta != [0, 0, 0]);

        let mut levels = Vec::with_capacity(self.levels.len());
        let mut stats = RecenterStats::default();

        for index in 0..self.levels.len() {
            let level = next
                .level(index as u32)
                .ok_or(ClipmapError::InvalidConfig("bad level index"))?;
            let origin = origins[index];
            let delta = deltas[index];
            let state = &self.levels[index];
            let moved = delta != [0, 0, 0];
            let culls_inner = next.culls_inner(index);
            let finer_moved = culls_inner && deltas[index - 1] != [0, 0, 0];

            let distance_disabled = index < self.distance_held_levels;
            let unload = distance_disabled
                && (state.published_count > 0
                    || (mutation
                        .as_ref()
                        .is_some_and(|mutation| mutation.scope != RevisionScope::Unchanged)
                        && state
                            .published_cells
                            .iter()
                            .any(|&slot| slot != UNRESOLVED_SLOT)));

            if !moved && !finer_moved && !unload {
                stats.reused += state.published_count as u64;
                levels.push(PendingLevel {
                    origin,
                    cells: None,
                    leaving: Vec::new(),
                    boxes: Vec::new(),
                    camera_scan: None,
                    edit_boxes: Vec::new(),
                    direct_cells: Vec::new(),
                    edit_scan: None,
                    planned: None,
                    edit_patch_blocks: None,
                    dirty_cells: Vec::new(),
                    dirty_cells_total: 0,
                });
                continue;
            }

            if moved {
                stats.level_moves += 1;
            }

            let unowned = culls_inner
                .then(|| unowned_box(level, index, &next))
                .flatten();

            // Reuse every brick whose world lattice is still in the new window
            // and still owned. This is the strided shift; anything that falls
            // outside is collected for retirement at publish.
            let partial_level = index < self.region_levels();
            let absent = if partial_level {
                UNRESOLVED_SLOT
            } else {
                EMPTY_SLOT
            };
            let (mut cells, mut leaving) = if distance_disabled {
                // Discard the whole disabled map. Its parent supplies the
                // field until these cells are streamed against a later revision.
                let leaving = state
                    .published_cells
                    .iter()
                    .copied()
                    .filter(|&slot| slot < UNRESOLVED_SLOT)
                    .collect();
                (vec![UNRESOLVED_SLOT; state.published_cells.len()], leaving)
            } else {
                remap_cells(&state.published_cells, delta, grid, absent)
            };
            if let Some(unowned) = unowned.and_then(|bounds| clamp_box(bounds, grid)) {
                for row in region_rows(unowned, grid) {
                    for slot in &mut cells[row] {
                        if *slot < UNRESOLVED_SLOT {
                            leaving.push(*slot);
                        }
                        *slot = EMPTY_SLOT;
                    }
                }
            }
            debug_assert!(leaving.len() <= state.published_count);
            let mut reused = (state.published_count - leaving.len()) as u64;
            if mutation.is_none()
                && partial_level
                && !distance_disabled
                && index < WORLD_PAGE_LEVELS
            {
                if let Some(cache) = &self.world_pages {
                    let restored = cache.overlay(index, origin, grid, &mut cells);
                    stats.world_page_reuses += restored;
                    reused += restored;
                }
            }

            let boxes_started = clock.map(Clock::now);
            let boxes = self.camera_boxes(&next, index, delta, grid);
            if profile {
                boxes_ms += elapsed_ms(clock, boxes_started);
            }

            let edge: u64 = boxes.iter().map(|b| b.volume() as u64).sum();
            stats.reused += reused;
            stats.edge += edge;
            levels.push(PendingLevel {
                origin,
                cells: Some(cells),
                leaving,
                boxes,
                camera_scan: None,
                edit_boxes: Vec::new(),
                direct_cells: Vec::new(),
                edit_scan: None,
                planned: None,
                edit_patch_blocks: None,
                dirty_cells: Vec::new(),
                dirty_cells_total: 0,
            });
        }

        let mut update = PendingUpdate {
            revision: None,
            clipmap: next.clone(),
            levels,
            allocations: Vec::new(),
            outstanding: BTreeSet::new(),
            revision_number: self.revision_number(),
            edited: false,
            scope: RevisionScope::Unchanged,
            empty_proof: None,
            camera: None,
            regions: None,
            edit_worker: None,
            external_plan_requested: false,
            prepared_edit: VecDeque::new(),
            edit_slots: HashMap::new(),
            bound_updates: Vec::new(),
        };

        let mut apply_ms = 0.0;
        if let Some(mutation) = mutation {
            let apply_started = clock.map(Clock::now);
            update.revision_number = mutation.revision.number;
            update.edited = mutation.scope != RevisionScope::Unchanged;
            update.scope = mutation.scope;
            if update.scope == RevisionScope::Local {
                if let [change] = mutation.changes.as_slice() {
                    let position = mutation.revision.base_len + change.position;
                    if change.kind == ChangeKind::Add
                        && position + 1 == mutation.revision.list.len()
                    {
                        let proof = match change.op {
                            EditOp::Union
                            | EditOp::SmoothUnion { .. }
                            | EditOp::Subtract
                            | EditOp::SmoothSubtract { .. } => {
                                Some(EmptyProof::Inside as fn(Node) -> EmptyProof)
                            }
                            EditOp::Intersect | EditOp::SmoothIntersect { .. } => {
                                Some(EmptyProof::Outside as fn(Node) -> EmptyProof)
                            }
                        };
                        if let (Some(proof), Some(edit)) =
                            (proof, mutation.revision.list.edits().get(position))
                        {
                            update.empty_proof = Some(proof(edit.node.clone()));
                        }
                    }
                }
            }
            if update.edited {
                let proof_edits = proof_edits_for(
                    self.revision.as_ref().map(|revision| revision.as_ref()),
                    &mutation.revision,
                    &mutation.changes,
                );
                let fine_before = update.levels[0].leaving.len();
                let leaving_before: usize =
                    update.levels.iter().map(|level| level.leaving.len()).sum();
                let dirty = self.apply_revision(
                    &mut update.levels,
                    &mut update.bound_updates,
                    &next,
                    grid,
                    &mutation.revision,
                    &mutation.changes,
                    &proof_edits,
                    mutation.scope,
                )?;
                let dirty_resident: usize = update
                    .levels
                    .iter()
                    .map(|level| level.leaving.len())
                    .sum::<usize>()
                    .saturating_sub(leaving_before);
                stats.edit_changes = mutation.changes.len() as u32;
                stats.dirty_edit_cells = dirty;
                stats.conservative = mutation.scope == RevisionScope::Conservative;
                let mut skipped_fine_cells = 0usize;
                let all_deform = !mutation.changes.is_empty()
                    && mutation
                        .changes
                        .iter()
                        .all(|change| change.kind == ChangeKind::Deform);
                // A released brush stroke is an ordered suffix. Its entire
                // footprint is invalidated together, just like a single dab.
                // Keep mixed batches and changes to existing edits atomic.
                let dab_batch = update.scope == RevisionScope::Batch
                    && !mutation.changes.is_empty()
                    && mutation
                        .changes
                        .iter()
                        .all(|change| change.kind == ChangeKind::Add);
                let progressive_scope = update.scope == RevisionScope::Local
                    || dab_batch
                    || (all_deform && update.scope == RevisionScope::Batch);
                let progressive_min = if all_deform {
                    if self.hold_fine_regions {
                        // Even a stationary support (e.g. Pinch) must drop
                        // its fine boxes when every cell is already unresolved.
                        // Public thresholds are always at least one.
                        Some(0)
                    } else {
                        self.progressive_deformation_min_cells.or_else(|| {
                            (update.scope == RevisionScope::Local)
                                .then_some(self.progressive_edit_min_cells)
                                .flatten()
                        })
                    }
                } else if update.scope == RevisionScope::Local || dab_batch {
                    self.progressive_edit_min_cells
                } else {
                    None
                };
                if let (Some(min_cells), true) = (progressive_min, progressive_scope) {
                    let camera_idle = deltas.iter().all(|delta| *delta == [0, 0, 0]);
                    let coarse_updated = update.levels.len() > 1
                        && (!update.levels[1].direct_cells.is_empty()
                            || !update.levels[1].edit_boxes.is_empty());
                    if self.region_levels() > 0
                        && update.levels.len() > 1
                        && camera_idle
                        && update.levels[0].camera_scan.is_none()
                        && update.levels[0].boxes.is_empty()
                        && coarse_updated
                    {
                        let (skipped, newly_deferred) =
                            Self::defer_regional_edit_cells(&mut update.levels[0], grid, min_cells);
                        // Only newly unresolved cells count toward the refill
                        // stats, but none of the skipped cells needs a slot.
                        skipped_fine_cells = skipped;
                        stats.deferred_edit_cells = newly_deferred as u64;
                    }
                }
                // Conservative is verification-driven now. Replacement slots
                // are needed for dirty resident bricks; empty dirty cells only
                // consume a slot if their bake finds a surface. The fine cells
                // a progressive edit deferred need no coarse-stage slots; the
                // region refill admits them in bounded batches later.
                // A moved generated group can span mostly empty cells, including
                // the hollow interior. Reserve the actual retiring resident slots
                // just as for conservative changes. The planner still checks
                // every new allocation before publishing the transaction.
                let model_edit = mutation.changes.iter().any(|c| c.kind == ChangeKind::Base);
                // Deferred fine bricks stay readable until the swap, but no
                // replacements are allocated for them in this transaction.
                // Their retirement restores the reserve after the normal fence.
                // Never count them as free for actual coarse allocations.
                let retiring_fine = if (model_edit || dab_batch) && skipped_fine_cells > 0 {
                    update.levels[0].leaving.len().saturating_sub(fine_before)
                } else {
                    0
                };
                let needed =
                    if mutation.scope == RevisionScope::Conservative || model_edit || dab_batch {
                        dirty_resident.saturating_sub(retiring_fine)
                    } else {
                        (dirty as usize).saturating_sub(skipped_fine_cells)
                    };
                let reserve = self.edit_headroom.saturating_sub(retiring_fine);
                if self.allocator.available() < needed.saturating_add(reserve) {
                    return Err(ClipmapError::EditRejected {
                        reason: format!(
                            "edit dirties up to {needed} bricks, only {} slots are free",
                            self.allocator.available()
                        ),
                    });
                }
            }
            update.revision = Some(mutation.revision);
            if profile {
                apply_ms = elapsed_ms(clock, apply_started);
            }
        }

        let _ = moved_any;
        if profile {
            eprintln!(
                "build-update total={:.2} camera_boxes={:.2} apply={:.2} level_moves={} \
                 reused={} edge={} dirty_cells={}",
                elapsed_ms(clock, total_started),
                boxes_ms,
                apply_ms,
                stats.level_moves,
                stats.reused,
                stats.edge,
                stats.dirty_edit_cells
            );
        }
        Ok((update, stats))
    }

    /// Turn the finest level's edit work into unresolved cells.
    ///
    /// The coarse levels already carry the new revision, so the tracer can
    /// fall back to them immediately. The cells are picked up by the ordinary
    /// missing-region scheduler after publication. Returns (work removed,
    /// newly unresolved cells). A zero threshold forces deferral during a hold.
    fn defer_regional_edit_cells(
        level: &mut PendingLevel,
        grid: usize,
        min_cells: usize,
    ) -> (usize, usize) {
        let Some(cells) = level.cells.as_mut() else {
            return (0, 0);
        };
        let mut seen = vec![false; grid * grid * grid];
        let mut skipped = 0;
        let mut deferred = Vec::new();
        let mut visit = |cell: usize| {
            if !seen[cell] {
                seen[cell] = true;
                skipped += 1;
                if cells[cell] != UNRESOLVED_SLOT {
                    deferred.push(cell as u32);
                }
            }
        };
        for &cell in &level.direct_cells {
            visit(cell as usize);
        }
        for box_ in &level.edit_boxes {
            for z in box_.min[2]..=box_.max[2] {
                for y in box_.min[1]..=box_.max[1] {
                    for x in box_.min[0]..=box_.max[0] {
                        visit(grid_index(x as usize, y as usize, z as usize, grid));
                    }
                }
            }
        }
        // The threshold limits synchronous planning work. A follow-up
        // stroke can revisit thousands of still-unresolved cells without
        // adding a single new hole. Count the whole job here and only
        // charge newly invalidated cells to the refill statistics.
        if skipped < min_cells {
            return (0, 0);
        }
        for cell in &deferred {
            cells[*cell as usize] = UNRESOLVED_SLOT;
        }
        level.direct_cells.clear();
        level.edit_boxes.clear();
        level.edit_scan = None;
        level.planned = None;
        (skipped, deferred.len())
    }

    /// Mark every retained brick an edit may change, and turn those cells into
    /// unplanned copy-on-write work.
    #[allow(clippy::needless_range_loop)]
    #[allow(clippy::too_many_arguments)]
    fn apply_revision(
        &self,
        levels: &mut [PendingLevel],
        bound_updates: &mut Vec<(u32, f64, f64)>,
        next: &Clipmap,
        grid: usize,
        revision: &RevisionRef,
        changes: &[EditChange],
        proof_edits: &[(EditOp, Node)],
        scope: RevisionScope,
    ) -> Result<u64, ClipmapError> {
        let profile = std::env::var_os("SDF_STREAM_PHASE_PROFILE").is_some();
        let clock = self.clock();
        let total_started = clock.map(Clock::now);
        let mut proof_ms = 0.0;
        let mut mark_ms = 0.0;
        let mut bounds_ms = 0.0;
        let cells_per_level = grid.pow(3);
        let blocks = grid / PROOF_BLOCK_BRICKS;
        if blocks == 0 || grid % PROOF_BLOCK_BRICKS != 0 {
            return Err(ClipmapError::InvalidConfig(
                "clipmap grid must be a multiple of the proof block size",
            ));
        }
        let edit_proofs: Vec<_> = proof_edits
            .iter()
            .map(|(op, node)| EditProof::new(*op, node))
            .collect();
        let mut dirty_total = 0u64;

        for index in self.distance_held_levels..levels.len() {
            let level = next
                .level(index as u32)
                .ok_or(ClipmapError::InvalidConfig("bad level index"))?;
            let domain = level.domain()?;
            let unowned = if next.culls_inner(index) {
                unowned_box(level, index, next).and_then(|b| clamp_box(b, grid))
            } else {
                None
            };
            // Bounds of the *published* field per 4³ block in target
            // coordinates. A moved level needs them recomputed from its remapped
            // cells; an unchanged one already has them.
            let moved = levels[index].origin != self.levels[index].published_origin;
            let bounds_known = moved || self.levels[index].bounds_seeded;
            let block_bounds: Vec<Option<(f64, f64)>> = if moved {
                let bounds_started = clock.map(Clock::now);
                let bounds = compute_block_bounds(
                    levels[index].cells.as_deref().unwrap_or(&[]),
                    &self.slot_bounds,
                    grid,
                    blocks,
                );
                if profile {
                    bounds_ms += elapsed_ms(clock, bounds_started);
                }
                bounds
            } else {
                self.levels[index].block_bounds.clone()
            };

            // A level that did not move and had no ownership change has no
            // pending grid yet; copy the published one before clearing cells.
            let had_pending_grid = levels[index].cells.is_some();
            if !had_pending_grid {
                levels[index].cells = Some(self.levels[index].published_cells.clone());
            }
            if levels[index].planned.is_some() {
                // A transaction only seeds a revision once.
                continue;
            }

            let mut boxes: Vec<CellBox> = Vec::new();
            let mut direct_cells: Vec<u32> = Vec::new();
            let generated = matches!(changes, [c] if c.kind == ChangeKind::Base);
            if scope == RevisionScope::Conservative {
                if edit_proofs.is_empty() {
                    let full = CellBox::new([0, 0, 0], [grid as u32 - 1; 3])
                        .ok_or(ClipmapError::InvalidConfig("empty window"))?;
                    boxes.extend(subtract_box(full, unowned));
                } else {
                    // The fallback still verifies every resident brick. Only
                    // bricks that fail the unchanged proof are dirtied, so a
                    // Conservative revision no longer reserves a replacement
                    // slot for the whole published stack.
                    let cells = levels[index].cells.as_deref().unwrap_or(&[]);
                    let proof_started = clock.map(Clock::now);
                    let proven = proof_blocks(
                        level,
                        &domain,
                        grid,
                        blocks,
                        &block_bounds,
                        bounds_known,
                        &edit_proofs,
                        unowned,
                        cells,
                        &self.slot_bounds,
                        &self.sample_bounds,
                        bound_updates,
                    );
                    if profile {
                        proof_ms += elapsed_ms(clock, proof_started);
                    }
                    direct_cells.extend(proven);
                }
            } else {
                // Local or batch: project every changed edit's old/new box into
                // this window and prove dominance outside the seed.
                if changes.is_empty() {
                    return Err(ClipmapError::InvalidConfig("local revision has no changes"));
                }
                if changes.len() > 1
                    && scope_for_list(changes, &revision.list, revision.authored.len())
                        != RevisionScope::Batch
                {
                    return Err(ClipmapError::InvalidConfig(
                        "local batch has unsupported changes",
                    ));
                }
                let influences: Vec<Aabb> = changes.iter().flat_map(influence_boxes).collect();
                if influences.is_empty() {
                    return Err(ClipmapError::InvalidConfig(
                        "local revision has no influence box",
                    ));
                }
                if proof_edits.is_empty() || generated {
                    // A removed prefix operand can expose a hidden surface
                    // even where the published field was uniformly solid.
                    let projected = project_dirty_regions(&domain, &influences).map_err(|_| {
                        ClipmapError::InvalidConfig("invalid edit influence bounds")
                    })?;
                    for region in projected {
                        if let Some(box_) = CellBox::new(region.min, region.max) {
                            boxes.extend(subtract_box(box_, unowned));
                        }
                    }
                } else {
                    let bounds_for_op = {
                        let cells = levels[index].cells.as_deref().unwrap_or(&[]);
                        let proof_started = clock.map(Clock::now);
                        let proven = proof_blocks(
                            level,
                            &domain,
                            grid,
                            blocks,
                            &block_bounds,
                            bounds_known,
                            &edit_proofs,
                            unowned,
                            cells,
                            &self.slot_bounds,
                            &self.sample_bounds,
                            bound_updates,
                        );
                        if profile {
                            proof_ms += elapsed_ms(clock, proof_started);
                        }
                        proven
                    };
                    direct_cells.extend(bounds_for_op);
                }
            }

            let cells = levels[index]
                .cells
                .as_mut()
                .ok_or(ClipmapError::InvalidConfig("missing pending grid"))?;
            // Missing cells continue to use the updated ancestor until their
            // region can be resolved against this same authored revision.
            direct_cells.retain(|&cell| cells[cell as usize] != UNRESOLVED_SLOT);
            let mark_started = clock.map(Clock::now);
            let mut marked = vec![false; cells_per_level];
            let mut patch_blocks = (!had_pending_grid).then(|| vec![false; blocks.pow(3)]);
            let mut dirty_here = 0u64;
            for box_ in &boxes {
                for z in box_.min[2]..=box_.max[2] {
                    for y in box_.min[1]..=box_.max[1] {
                        for x in box_.min[0]..=box_.max[0] {
                            let cell = grid_index(x as usize, y as usize, z as usize, grid);
                            if marked[cell] {
                                continue;
                            }
                            marked[cell] = true;
                            if let Some(blocks_to_patch) = &mut patch_blocks {
                                blocks_to_patch[proof_block_index(cell, grid, blocks)] = true;
                            }
                            dirty_here += 1;
                            let slot = cells[cell];
                            if slot < UNRESOLVED_SLOT {
                                levels[index].leaving.push(slot);
                                cells[cell] = EMPTY_SLOT;
                                levels[index].dirty_cells_total += 1;
                                if levels[index].dirty_cells.len() < PER_LEVEL_DIRTY_SAMPLE {
                                    levels[index].dirty_cells.push([x, y, z]);
                                }
                            }
                        }
                    }
                }
            }
            if generated && scope == RevisionScope::Local {
                // Outside the old and new zero sets, only occupied bricks
                // store distances that can change.
                if let Some(scan) = &self.model_scan {
                    direct_cells.extend_from_slice(&scan.direct[index]);
                } else {
                    for (cell, &slot) in cells.iter().enumerate() {
                        if slot >= UNRESOLVED_SLOT || marked[cell] {
                            continue;
                        }
                        let world = domain
                            .brick_aabb(cell as u32)
                            .expand(domain.h() * PRUNE_MARGIN_H);
                        if self.model_samples_changed(&edit_proofs, slot, &world) {
                            direct_cells.push(cell as u32);
                        }
                    }
                }
            }
            for &cell in &direct_cells {
                if marked[cell as usize] {
                    continue;
                }
                marked[cell as usize] = true;
                if let Some(blocks_to_patch) = &mut patch_blocks {
                    blocks_to_patch[proof_block_index(cell as usize, grid, blocks)] = true;
                }
                dirty_here += 1;
                let slot = cells[cell as usize];
                if slot != EMPTY_SLOT {
                    levels[index].leaving.push(slot);
                    cells[cell as usize] = EMPTY_SLOT;
                    levels[index].dirty_cells_total += 1;
                    if levels[index].dirty_cells.len() < PER_LEVEL_DIRTY_SAMPLE {
                        let x = (cell as usize % grid) as u32;
                        let y = ((cell as usize / grid) % grid) as u32;
                        let z = (cell as usize / (grid * grid)) as u32;
                        levels[index].dirty_cells.push([x, y, z]);
                    }
                }
            }
            if profile {
                mark_ms += elapsed_ms(clock, mark_started);
            }
            if dirty_here == 0 {
                // No retained brick can change; leave the published grid alone
                // unless a recenter already built one for this level.
                if !had_pending_grid {
                    levels[index].cells = None;
                }
                continue;
            }
            dirty_total += dirty_here;
            if std::env::var_os("SDF_STREAM_DIRT_LOG").is_some() {
                eprintln!(
                    "stream: edit dirt level {index} · {dirty_here} cells · {} boxes · {} direct",
                    boxes.len(),
                    direct_cells.len()
                );
            }
            levels[index].planned = Some(vec![false; cells_per_level]);
            levels[index].edit_patch_blocks = patch_blocks;
            levels[index].edit_boxes.extend(boxes);
            levels[index].direct_cells.extend(direct_cells);
        }
        if profile {
            eprintln!(
                "apply-revision total={:.2} proof={:.2} mark={:.2} bounds={:.2} levels={} \
                 dirty={}",
                elapsed_ms(clock, total_started),
                proof_ms,
                mark_ms,
                bounds_ms,
                levels.len(),
                dirty_total
            );
        }
        Ok(dirty_total)
    }

    /// Plan at most `budget` dirty cells, finest level first.
    ///
    /// Occupied cells get a slot and become bake jobs; empty cells consume
    /// budget but never allocate. Slot reservation is all-or-nothing per box.
    /// Callers must bake and [`Self::acknowledge`] every returned job before
    /// [`Self::publish`].
    pub fn plan_pending(
        &mut self,
        scene: &Node,
        list: &EditList,
        index: &EditIndex,
        view: StreamView,
        budget: usize,
    ) -> Result<Vec<StreamJob>, ClipmapError> {
        self.plan_pending_with_timings(scene, list, index, view, budget, None)
    }

    /// Like `plan_pending`, optionally accumulating CPU time for each stage.
    pub fn plan_pending_with_timings(
        &mut self,
        scene: &Node,
        list: &EditList,
        index: &EditIndex,
        view: StreamView,
        budget: usize,
        timings: Option<&mut PlanTimings>,
    ) -> Result<Vec<StreamJob>, ClipmapError> {
        self.plan_pending_with_budget(scene, list, index, view, PlanBudget::Cells(budget), timings)
    }

    /// Prepare local edits away from the redraw thread. Only the caller owns
    /// the atlas, queue, and published maps.
    fn plan_local_edit(
        &mut self,
        executor: &'static dyn Executor,
        start_worker: bool,
        budget: usize,
    ) -> Result<Option<Vec<StreamJob>>, ClipmapError> {
        let clock = self.clock();
        let Some(update) = self.pending.as_mut() else {
            return Ok(None);
        };
        if let Some(worker) = &update.edit_worker {
            if worker
                .handle
                .as_ref()
                .is_some_and(|handle| !handle.is_finished())
            {
                return Ok(Some(Vec::new()));
            }
            let mut worker = update.edit_worker.take().expect("finished worker");
            let worker_revision = worker.revision;
            let worker_ms = elapsed_ms(clock, worker.started);
            if let Some(handle) = worker.handle.take() {
                handle.join().map_err(|_| ClipmapError::EditRejected {
                    reason: "edit planning worker stopped".into(),
                })?;
            }
            let result = worker
                .result
                .lock()
                .expect("edit worker result")
                .take()
                .ok_or_else(|| ClipmapError::EditRejected {
                    reason: "edit planning worker returned no result".into(),
                })??
                .expect("an active edit was not cancelled");
            self.edit_worker_report = Some(EditWorkerReport {
                revision: worker_revision,
                ms: worker_ms,
                bricks: result.bricks.len(),
                levels: result
                    .bricks
                    .iter()
                    .map(|brick| brick.level)
                    .collect::<BTreeSet<_>>()
                    .len(),
                empty: result.stats.empty,
                active_refs: result
                    .bricks
                    .iter()
                    .filter(|brick| brick.alias_of.is_none())
                    .map(|brick| brick.active.len() as u64)
                    .sum(),
                timings: result.timings,
            });
            update.prepared_edit = result.bricks;
            for level in &mut update.levels {
                level.direct_cells.clear();
            }
            self.edit_planner = Some(result.planner);
            self.base_active = result.base_active;
            self.stats.empty += result.stats.empty;
            self.stats.planner_builds += result.stats.planner_builds;
            self.stats.planner_reuses += result.stats.planner_reuses;
            self.stats.planner_rebinds += result.stats.planner_rebinds;
            self.stats.planner_tape_compiles += result.stats.planner_tape_compiles;
            self.stats.base_active_hits += result.stats.base_active_hits;
            self.stats.base_active_misses += result.stats.base_active_misses;
            self.stats.base_active_evictions += result.stats.base_active_evictions;
        } else if start_worker && update.can_offload_edit(self.edit_offload_min_cells) {
            let revision = update.revision.clone().expect("edit has a revision");
            let revision_number = revision.number;
            let base_len = revision.base_len.min(revision.list.len());
            if self.base_active_len != Some(base_len) {
                self.base_active.clear();
                self.base_active_len = Some(base_len);
            }
            let mut targets = Vec::new();
            for (index, level) in update.levels.iter().enumerate() {
                if !level.direct_cells.is_empty() {
                    let domain = update
                        .clipmap
                        .level(index as u32)
                        .expect("edit level")
                        .domain()?;
                    targets.push(edit_planning::EditPlanTarget {
                        level: index,
                        domain,
                        cells: level.direct_cells.clone(),
                        known: Vec::new(),
                    });
                }
            }
            let planner = self.edit_planner.take();
            let base_active = std::mem::take(&mut self.base_active);
            let alias_duplicates = self.edit_alias_coincident;
            let worker_threads = self.edit_worker_threads;
            let cancelled = Arc::new(AtomicBool::new(false));
            let worker_cancelled = cancelled.clone();
            let result: Arc<Mutex<Option<EditWorkerResult>>> = Arc::new(Mutex::new(None));
            let worker_result = Arc::clone(&result);
            let started = clock.map(Clock::now);
            let handle = executor
                .spawn(
                    "sdf-edit-plan",
                    Box::new(move || {
                        let planned = prepare_local_edit(
                            planner,
                            base_active,
                            revision,
                            targets,
                            &worker_cancelled,
                            alias_duplicates,
                            KnownOccupancy::Unknown,
                            worker_threads,
                            executor,
                            clock,
                        );
                        *worker_result.lock().expect("edit worker result") = Some(planned);
                    }),
                )
                .map_err(|reason| ClipmapError::EditRejected { reason })?;
            update.edit_worker = Some(EditWorker {
                handle: Some(handle),
                result,
                cancelled,
                revision: revision_number,
                started,
            });
            return Ok(Some(Vec::new()));
        } else if update.prepared_edit.is_empty() {
            return Ok(None);
        }
        self.plan_prepared_edit(budget).map(Some)
    }

    fn plan_prepared_edit(&mut self, budget: usize) -> Result<Vec<StreamJob>, ClipmapError> {
        let update = self
            .pending
            .as_mut()
            .expect("prepared edit has a transaction");
        let count = budget
            .min(self.edit_plan_chunk)
            .min(update.prepared_edit.len());
        let slots =
            self.allocator
                .allocate_many(count)
                .map_err(|_| ClipmapError::AtlasCapacity {
                    needed: self.allocator.in_use() + count,
                    capacity: self.allocator.capacity(),
                })?;
        let mut jobs = Vec::with_capacity(count);
        for (brick, slot) in update.prepared_edit.drain(..count).zip(slots) {
            let cells = update.levels[brick.level]
                .cells
                .as_mut()
                .expect("edit grid");
            cells[brick.cell as usize] = slot;
            self.slot_bounds[slot as usize] = Some(brick.bounds);
            reset_slot_samples(&mut self.slot_generation, &mut self.sample_bounds, slot);
            update.allocations.push(slot);
            update.outstanding.insert(slot);
            let key = update
                .clipmap
                .level(brick.level as u32)
                .and_then(|level| level.domain().ok())
                .map(|domain| world_brick(&domain, brick.cell));
            let copy_from = brick
                .alias_of
                .as_ref()
                .and_then(|alias| update.edit_slots.get(alias).copied());
            if let Some(key) = key.filter(|_| brick.alias_of.is_none()) {
                // Only a baked brick has samples in its own staging slot.
                update.edit_slots.insert(key, slot);
            }
            jobs.push(StreamJob {
                level: brick.level as u32,
                cell: brick.cell,
                slot,
                active: brick.active,
                revision: update.revision_number,
                copy_from,
            });
        }
        self.stats.baked += count as u64;
        self.stats.rebaked += count as u64;
        Ok(jobs)
    }

    #[allow(clippy::needless_range_loop)]
    pub fn plan_pending_with_budget(
        &mut self,
        scene: &Node,
        list: &EditList,
        index: &EditIndex,
        view: StreamView,
        budget: PlanBudget,
        mut timings: Option<&mut PlanTimings>,
    ) -> Result<Vec<StreamJob>, ClipmapError> {
        let executor = self.platform.executor();
        let clock = self.clock();
        let edit_work = matches!(budget, PlanBudget::EditWork { .. });
        let cooperative_edit = edit_work && executor.is_none();
        let (budget, deadline, camera_checks) = match budget {
            PlanBudget::Cells(cells) => (cells, None, false),
            PlanBudget::EditWork { cells, deadline } => (cells, deadline, false),
            PlanBudget::CameraWork { checks, deadline } => {
                let camera_checks = self.can_budget_camera_work();
                (checks, deadline.filter(|_| camera_checks), camera_checks)
            }
        };
        let deadline = clock.zip(deadline);
        let deadline_reached = || deadline.is_some_and(|(clock, end)| clock.now() >= end);
        if budget == 0 || deadline_reached() {
            return Ok(Vec::new());
        }
        if let Some(update) = self.pending.as_ref() {
            if !update.prepared_edit.is_empty() {
                return self.plan_prepared_edit(budget);
            }
            if self.external_edit_planning
                && edit_work
                && update.can_offload_edit(self.edit_offload_min_cells)
            {
                return Ok(Vec::new());
            }
        }
        if let Some(executor) = executor {
            if let Some(jobs) = self.plan_local_edit(executor, edit_work, budget)? {
                return Ok(jobs);
            }
        }
        let frustum = Frustum::new(view);
        let Self {
            pending,
            revision: published_revision,
            planners,
            allocator,
            slot_bounds,
            sample_bounds,
            slot_generation,
            base_active,
            base_active_len,
            static_camera_plans,
            stats,
            ..
        } = self;
        let Some(update) = pending.as_mut() else {
            return Ok(Vec::new());
        };
        let revision = update
            .revision
            .clone()
            .or_else(|| published_revision.clone());
        let (scene, list, _index) = match &revision {
            Some(rev) => (&rev.scene, &rev.list, &rev.index),
            None => (scene, list, index),
        };
        let base_len = revision
            .as_ref()
            .map_or(list.len(), |revision| revision.base_len)
            .min(list.len());
        if *base_active_len != Some(base_len) {
            base_active.clear();
            *base_active_len = Some(base_len);
        }
        let camera_plans = if camera_checks && update.regions.is_some() {
            static_camera_plans
                .as_mut()
                .zip(revision.as_ref())
                .and_then(|(cache, revision)| {
                    let proofs = cache_edit_proofs(revision)?;
                    cache.compatible_base(revision).then_some((&*cache, proofs))
                })
        } else {
            None
        };

        // Bound the edit work in one callable unit, including overlapping
        // pieces and multiple levels. Camera entering work keeps the caller's
        // larger budget: throttling it to the edit cap would make a combined
        // transaction take dozens of frames.
        let mut remaining = budget;
        let mut edit_remaining = self.edit_plan_chunk;
        // A serial edit spends this budget on cursor advances even when an
        // advance only descends the tree and resolves no dirty cells.
        let mut edit_checks = if cooperative_edit {
            budget.min(edit_remaining)
        } else {
            usize::MAX
        };
        let mut jobs = Vec::new();
        for level_index in 0..update.levels.len() {
            if remaining == 0 || deadline_reached() {
                break;
            }
            if !update.levels[level_index].has_camera_work()
                && !update.levels[level_index].has_edit_work()
            {
                continue;
            }
            let level = update
                .clipmap
                .level(level_index as u32)
                .ok_or(ClipmapError::InvalidConfig("bad level index"))?;
            let domain = level.domain()?;
            let grid = level.grid() as usize;
            let shifted = update.levels[level_index].origin != origin_lattice(level);
            debug_assert!(!shifted, "pending level origin disagrees with clipmap");
            let lipschitz = revision
                .as_ref()
                .map(|revision| revision.lipschitz)
                .unwrap_or(1.0);

            let planner_slot = &mut planners[level_index];
            match planner_slot {
                Some(bound) => {
                    let same_revision = match (&bound.revision, &revision) {
                        (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
                        (None, None) => true,
                        _ => false,
                    };
                    if !same_revision {
                        let rebind = bound.planner.rebind_scene(scene)?;
                        bound.revision = revision.clone();
                        if rebind.rebuilt {
                            stats.planner_builds += 1;
                        } else {
                            stats.planner_rebinds += 1;
                        }
                        stats.planner_tape_compiles += rebind.tape_compiles;
                    }
                    bound.planner.reseat(domain)?;
                    stats.planner_reuses += 1;
                }
                None => {
                    *planner_slot = Some(RevisionPlanner {
                        revision: revision.clone(),
                        planner: CellPlanner::new(scene, domain)?.with_clock(clock),
                    });
                    stats.planner_builds += 1;
                }
            }
            let planner = &mut planner_slot
                .as_mut()
                .expect("planner was just installed")
                .planner;

            // A proven-dirty cell that already held a surface still needs the
            // planner's exact occupancy test: a cut can leave it empty, and
            // `field_bounds` is conservative. Splitting resident cells out of
            // this batch was measured on 2026-11-19 and disagreed with a fresh
            // plan, so keep every proven cell in the occupancy batch.
            while remaining > 0 && edit_remaining > 0 && edit_checks > 0 && !deadline_reached() {
                let pending = &mut update.levels[level_index];
                let take = remaining
                    .min(edit_remaining)
                    .min(pending.direct_cells.len());
                if pending.edit_scan.is_none() && take == 0 {
                    break;
                }
                let resolved = measure_plan_work(
                    clock,
                    timings.as_deref_mut().map(|time| &mut time.occupancy),
                    || {
                        if pending.edit_scan.is_none() {
                            let cells: Vec<_> = pending.direct_cells.drain(..take).collect();
                            pending.edit_scan = Some(planner.start_target_cursor(&cells)?);
                        }
                        let cursor = pending.edit_scan.as_mut().expect("edit cursor started");
                        let checks = if cooperative_edit || deadline.is_some() {
                            1
                        } else {
                            usize::MAX
                        };
                        if cooperative_edit {
                            edit_checks -= 1;
                        }
                        let resolved = planner.advance_target_cursor(cursor, checks)?;
                        if cursor.remaining() == 0 {
                            pending.edit_scan = None;
                        }
                        Ok::<_, crate::brickmap::BrickmapError>(resolved)
                    },
                )?;
                remaining = remaining.saturating_sub(resolved.len());
                edit_remaining = edit_remaining.saturating_sub(resolved.len());
                for (cell, is_occupied) in resolved {
                    if update.levels[level_index]
                        .planned
                        .as_ref()
                        .is_some_and(|planned| planned[cell as usize])
                    {
                        continue;
                    }
                    if let Some(planned) = update.levels[level_index].planned.as_mut() {
                        planned[cell as usize] = true;
                    }
                    if !is_occupied {
                        stats.empty += 1;
                        continue;
                    }
                    let active = measure_plan_work(
                        clock,
                        timings.as_deref_mut().map(|time| &mut time.active_edits),
                        || base_active_for(base_active, list, &domain, cell, base_len, stats),
                    );
                    let (lo, hi) = measure_plan_work(
                        clock,
                        timings.as_deref_mut().map(|time| &mut time.field_bounds),
                        || brick_bake_bounds(list, &active, &domain, cell, lipschitz),
                    );
                    let slot =
                        allocator
                            .allocate_many(1)
                            .map_err(|_| ClipmapError::AtlasCapacity {
                                needed: allocator.in_use() + 1,
                                capacity: allocator.capacity(),
                            })?[0];
                    if let Some(next_cells) = update.levels[level_index].cells.as_mut() {
                        next_cells[cell as usize] = slot;
                    }
                    slot_bounds[slot as usize] = Some((lo, hi));
                    reset_slot_samples(slot_generation, sample_bounds, slot);
                    update.allocations.push(slot);
                    update.outstanding.insert(slot);
                    stats.baked += 1;
                    if update.edited {
                        stats.rebaked += 1;
                    }
                    jobs.push(StreamJob {
                        level: level_index as u32,
                        cell,
                        slot,
                        active,
                        revision: update.revision_number,
                        copy_from: None,
                    });
                }
            }
            if !update.levels[level_index].has_camera_work()
                && update.levels[level_index].edit_boxes.is_empty()
            {
                continue;
            }

            let size = level.brick_size();
            let level_origin = level.origin();
            let by_priority = |a: &CellBox, b: &CellBox| {
                let a = box_priority(a, level_origin, size, frustum);
                let b = box_priority(b, level_origin, size, frustum);
                b.0.cmp(&a.0).then(b.1.total_cmp(&a.1))
            };
            update.levels[level_index]
                .edit_boxes
                .sort_unstable_by(by_priority);
            update.levels[level_index]
                .boxes
                .sort_unstable_by(by_priority);

            while remaining > 0 && !deadline_reached() {
                let pending = &mut update.levels[level_index];
                let cached = camera_plans.as_ref().and_then(|(cache, proofs)| {
                    if pending.camera_scan.is_some() {
                        return None;
                    }
                    let region = *pending.boxes.last()?;
                    cache
                        .get(level, pending.origin, region, proofs)
                        .filter(|plan| plan.surfaces <= remaining.min(CAMERA_PLAN_QUANTUM))
                        .map(|plan| (region, plan))
                });
                let (volume, occupied, completed_region) = if let Some((region, cached)) = cached {
                    pending.boxes.pop();
                    let volume = region.volume();
                    // The cache skips classification. Preparing the surviving
                    // leaves still spends the normal per-call work quantum.
                    remaining -= cached.surfaces.max(1);
                    stats.static_plan_hits += 1;
                    stats.static_plan_cells += volume as u64;
                    (volume, cached.occupied_cells(region, grid), Some(region))
                } else if camera_checks || update.levels[level_index].camera_scan.is_some() {
                    let level = &mut update.levels[level_index];
                    if level.camera_scan.is_none() {
                        let Some(box_) = level.boxes.pop() else {
                            break;
                        };
                        level.camera_scan =
                            Some((box_, planner.start_box_cursor(box_.min, box_.max)));
                    }
                    let (_, cursor) = level.camera_scan.as_mut().expect("camera scan");
                    let before = cursor.remaining();
                    // Bound the amount of leaf preparation before rechecking the clock.
                    let quantum = remaining.min(CAMERA_PLAN_QUANTUM);
                    let mut checks = quantum;
                    let (elapsed, profile) = timings.as_deref_mut().map_or((None, None), |time| {
                        (Some(&mut time.occupancy), time.box_occupancy.as_mut())
                    });
                    let occupied = measure_plan_work(clock, elapsed, || {
                        planner.advance_box_cursor(cursor, &mut checks, profile)
                    })?;
                    remaining -= quantum - checks;
                    let unresolved = cursor.remaining();
                    let completed = if unresolved == 0 {
                        level.camera_scan.take().map(|(box_, _)| box_)
                    } else {
                        None
                    };
                    (before - unresolved, occupied, completed)
                } else {
                    let from_edit =
                        !update.levels[level_index].edit_boxes.is_empty() && edit_remaining > 0;
                    let queued = if from_edit {
                        update.levels[level_index]
                            .edit_boxes
                            .pop()
                            .expect("checked non-empty")
                    } else {
                        let Some(queued) = update.levels[level_index].boxes.pop() else {
                            break;
                        };
                        queued
                    };
                    let mut limit = if from_edit {
                        remaining.min(edit_remaining)
                    } else {
                        remaining
                    };
                    if deadline.is_some() {
                        limit = limit.min(8);
                    }
                    let Some((piece, rest)) = take_prefix(queued, limit) else {
                        break;
                    };
                    if from_edit {
                        update.levels[level_index].edit_boxes.extend(rest);
                    } else {
                        update.levels[level_index].boxes.extend(rest);
                    }
                    let volume = piece.volume();
                    remaining = remaining.saturating_sub(volume);
                    if from_edit {
                        edit_remaining = edit_remaining.saturating_sub(volume);
                    }
                    let (elapsed, profile) = timings.as_deref_mut().map_or((None, None), |time| {
                        (Some(&mut time.occupancy), time.box_occupancy.as_mut())
                    });
                    let occupied = measure_plan_work(clock, elapsed, || {
                        planner.occupied_in_box_with_profile(piece.min, piece.max, profile)
                    })?;
                    (volume, occupied, Some(piece))
                };

                let PendingLevel { cells, planned, .. } = &mut update.levels[level_index];
                let Some(next_cells) = cells.as_mut() else {
                    stats.empty += volume as u64;
                    continue;
                };
                let scheduled = |cell: u32, planned: &Option<Vec<bool>>| {
                    planned
                        .as_ref()
                        .is_some_and(|planned| planned[cell as usize])
                };

                // Reserve every slot this piece needs before mutating anything.
                let needed_cells: Vec<u32> = occupied
                    .into_iter()
                    .filter(|cell| {
                        !scheduled(*cell, planned) && next_cells[*cell as usize] == EMPTY_SLOT
                    })
                    .collect();
                let needed = needed_cells.len();
                if allocator.available() < needed {
                    return Err(ClipmapError::AtlasCapacity {
                        needed: allocator.in_use() + needed,
                        capacity: allocator.capacity(),
                    });
                }
                let slots =
                    allocator
                        .allocate_many(needed)
                        .map_err(|_| ClipmapError::AtlasCapacity {
                            needed: allocator.in_use() + needed,
                            capacity: allocator.capacity(),
                        })?;

                for (cell, slot) in needed_cells.into_iter().zip(slots) {
                    next_cells[cell as usize] = slot;
                    let active = measure_plan_work(
                        clock,
                        timings.as_deref_mut().map(|time| &mut time.active_edits),
                        || base_active_for(base_active, list, &domain, cell, base_len, stats),
                    );
                    let lipschitz = revision
                        .as_ref()
                        .map(|revision| revision.lipschitz)
                        .unwrap_or(1.0);
                    let (lo, hi) = measure_plan_work(
                        clock,
                        timings.as_deref_mut().map(|time| &mut time.field_bounds),
                        || brick_bake_bounds(list, &active, &domain, cell, lipschitz),
                    );
                    slot_bounds[slot as usize] = Some((lo, hi));
                    reset_slot_samples(slot_generation, sample_bounds, slot);
                    update.allocations.push(slot);
                    update.outstanding.insert(slot);
                    if let Some(camera) = &mut update.camera {
                        camera.baked.push((level_index, cell, slot));
                    }
                    stats.baked += 1;
                    if update.edited {
                        stats.rebaked += 1;
                    }
                    jobs.push(StreamJob {
                        level: level_index as u32,
                        cell,
                        slot,
                        active,
                        revision: update.revision_number,
                        copy_from: None,
                    });
                }
                if let (Some(camera), Some(piece)) = (&mut update.camera, completed_region) {
                    camera.planned_regions[level_index].push(piece);
                }

                // An empty cell is still scheduled: a later overlapping box must
                // not plan it again.
                if let (Some(planned), Some(piece)) = (planned, completed_region) {
                    for z in piece.min[2]..=piece.max[2] {
                        for y in piece.min[1]..=piece.max[1] {
                            for x in piece.min[0]..=piece.max[0] {
                                let cell = grid_index(x as usize, y as usize, z as usize, grid);
                                if !planned[cell] {
                                    planned[cell] = true;
                                }
                            }
                        }
                    }
                }
                stats.empty += volume.saturating_sub(needed) as u64;
            }
        }
        Ok(jobs)
    }

    /// Mark baked jobs as submitted and ordered ahead of publication.
    ///
    /// The GPU renderer calls this after the dispatches and brick copies for
    /// `jobs` have been submitted on the stream's queue. An unacknowledged job
    /// keeps [`Self::ready_to_publish`] false, so the pointer grids cannot go
    /// live before their samples do.
    /// Select the GPU classifier as this stream's planner.
    ///
    /// The CPU keeps dirty-box projection, revision policy, publication, and
    /// retirement; the per-brick decisions move to the classifier. This also
    /// stops the CPU edit worker from planning the same transaction.
    pub fn set_gpu_classify(&mut self, enabled: bool) {
        self.gpu_classify = enabled;
    }

    pub fn gpu_classify(&self) -> bool {
        self.gpu_classify
    }

    /// Drain pending dirty cells into a level-major classifier candidate set.
    ///
    /// This is P0: the CPU projects dirty boxes, enumerates their cells, and
    /// reserves the transaction's slot runs. No occupancy, active list, or slot
    /// decision is made here. Returns `None` when the transaction has no
    /// unplanned work left.
    pub fn take_classify_batch(
        &mut self,
        max_cells: usize,
        max_runs: usize,
    ) -> Result<Option<ClassifyBatch>, ClipmapError> {
        if max_cells == 0 {
            return Ok(None);
        }
        let Self {
            pending, allocator, ..
        } = self;
        let Some(update) = pending.as_mut() else {
            return Ok(None);
        };
        let mut levels: Vec<ClassifyLevelBatch> = Vec::new();
        let mut cells: Vec<(u32, u32)> = Vec::new();
        let mut camera_flags: Vec<bool> = Vec::new();
        let mut completed_regions: Vec<ClassifyRegion> = Vec::new();
        let mut consumed = false;

        for index in 0..update.levels.len() {
            if cells.len() >= max_cells {
                break;
            }
            let level = update
                .clipmap
                .level(index as u32)
                .ok_or(ClipmapError::InvalidConfig("bad level index"))?;
            let domain = level.domain()?;
            let grid = level.grid() as usize;
            let capacity = domain.capacity();
            let level_start = cells.len() as u32;
            let pending = &mut update.levels[index];
            if pending.cells.is_none() {
                if pending.has_camera_work() || pending.has_edit_work() {
                    return Err(ClipmapError::InvalidConfig(
                        "classifier batch on a level without a pending grid",
                    ));
                }
                // Keep the level table indexed by level number: the shader
                // looks a candidate's level up directly in this array.
                levels.push(ClassifyLevelBatch {
                    level: index as u32,
                    origin: level.origin(),
                    brick_size: level.brick_size(),
                    grid: level.grid(),
                    cell_start: level_start,
                    cell_count: 0,
                });
                continue;
            }
            let planned = pending.planned.get_or_insert_with(|| vec![false; capacity]);

            // Edit-proof cells first: they are the edits that must publish this
            // frame. `direct_cells` is already ownership-clipped and deduped.
            let take = pending
                .direct_cells
                .len()
                .min(max_cells.saturating_sub(cells.len()));
            for _ in 0..take {
                let cell = pending.direct_cells.pop().expect("counted above");
                if planned[cell as usize] {
                    continue;
                }
                planned[cell as usize] = true;
                consumed = true;
                if pending.cells.as_ref().expect("checked").get(cell as usize) == Some(&EMPTY_SLOT)
                {
                    cells.push((index as u32, cell));
                    camera_flags.push(false);
                }
            }
            // Popping reverses the order; keep the candidate order stable by
            // sorting this level's slice back to ascending cell order.
            if cells.len() > level_start as usize {
                let slice = &mut cells[level_start as usize..];
                slice.sort_unstable_by_key(|(_, cell)| *cell);
                let flags = &mut camera_flags[level_start as usize..];
                flags.fill(false);
            }

            // Dirty edit boxes, then camera entering boxes.
            while cells.len() < max_cells {
                let from_camera = pending.edit_boxes.is_empty();
                let Some(box_) = (if from_camera {
                    pending.boxes.pop()
                } else {
                    pending.edit_boxes.pop()
                }) else {
                    break;
                };
                let remaining = max_cells - cells.len();
                let Some((piece, rest)) = take_prefix(box_, remaining) else {
                    break;
                };
                consumed = true;
                if from_camera {
                    pending.boxes.extend(rest);
                } else {
                    pending.edit_boxes.extend(rest);
                }
                let before = cells.len();
                for z in piece.min[2]..=piece.max[2] {
                    for y in piece.min[1]..=piece.max[1] {
                        for x in piece.min[0]..=piece.max[0] {
                            let cell = grid_index(x as usize, y as usize, z as usize, grid);
                            let was_planned = planned[cell];
                            if !was_planned {
                                planned[cell] = true;
                            }
                            if was_planned {
                                continue;
                            }
                            if pending.cells.as_ref().expect("checked")[cell] == EMPTY_SLOT {
                                cells.push((index as u32, cell as u32));
                                camera_flags.push(from_camera);
                            }
                        }
                    }
                }
                if cells.len() > before {
                    let slice = &mut cells[before..];
                    slice.sort_unstable_by_key(|(_, cell)| *cell);
                }
                if from_camera {
                    completed_regions.push(ClassifyRegion {
                        level: index as u32,
                        min: piece.min,
                        max: piece.max,
                    });
                }
            }

            // Always push a descriptor, even for an empty level: candidate
            // levels index this array directly in the shader.
            levels.push(ClassifyLevelBatch {
                level: index as u32,
                origin: level.origin(),
                brick_size: level.brick_size(),
                grid: level.grid(),
                cell_start: level_start,
                cell_count: cells.len() as u32 - level_start,
            });
        }

        if !consumed {
            return Ok(None);
        }
        let runs = allocator.reserve_runs(cells.len(), max_runs).ok_or_else(|| {
            if std::env::var_os("SDF_GPU_CLASSIFY_TRACE").is_some() {
                eprintln!(
                    "classify: run reserve failed for {} candidates · {} available · {} retired · {} in use · {} capacity",
                    cells.len(),
                    allocator.available(),
                    allocator.retired(),
                    allocator.in_use(),
                    allocator.capacity()
                );
            }
            ClipmapError::AtlasCapacity {
                needed: allocator.in_use() + cells.len(),
                capacity: allocator.capacity(),
            }
        })?;
        Ok(Some(ClassifyBatch {
            levels,
            cells,
            camera: camera_flags,
            runs,
            completed_regions,
        }))
    }

    /// Apply the GPU's answer to the transaction and return the jobs the
    /// renderer must bake.
    ///
    /// Committing the run set turns the occupied prefix live and returns the
    /// unused tail to the pool. Maps, bounds, the allocator ledger, camera
    /// attribution, and statistics are updated here, on the CPU, from the
    /// deferred result table; no per-brick decision is made.
    pub fn commit_classified(
        &mut self,
        batch: &ClassifyBatch,
        results: &[ClassifyOutcome],
    ) -> Result<Vec<StreamJob>, ClipmapError> {
        if results.len() != batch.cells.len() {
            return Err(ClipmapError::InvalidConfig(
                "classifier result count disagrees with the candidate set",
            ));
        }
        let Self {
            pending,
            allocator,
            slot_bounds,
            sample_bounds,
            slot_generation,
            stats,
            ..
        } = self;
        let Some(update) = pending.as_mut() else {
            return Err(ClipmapError::InvalidConfig(
                "classifier commit without a pending transaction",
            ));
        };
        // Validate before claiming the run set: a level without a pending grid
        // must fail the commit, not leak committed slots.
        for level in batch.levels.iter().filter(|level| level.cell_count != 0) {
            if update.levels[level.level as usize].cells.is_none() {
                return Err(ClipmapError::InvalidConfig(
                    "classifier commit on a level without a pending grid",
                ));
            }
        }
        let used = results.iter().filter(|result| result.occupied).count() as u32;
        allocator
            .commit_runs(&batch.runs, used)
            .map_err(|error| ClipmapError::EditRejected {
                reason: format!("classifier run commit: {error}"),
            })?;

        let mut jobs = Vec::with_capacity(used as usize);
        for (i, (level, cell)) in batch.cells.iter().enumerate() {
            let result = results[i];
            let level = *level as usize;
            let cell = *cell;
            if !result.occupied {
                stats.empty += 1;
                continue;
            }
            let Some(next_cells) = update.levels[level].cells.as_mut() else {
                return Err(ClipmapError::InvalidConfig(
                    "classifier commit on a level without a pending grid",
                ));
            };
            next_cells[cell as usize] = result.slot;
            if let Some(bound) = slot_bounds.get_mut(result.slot as usize) {
                *bound = Some((result.occ_lo, result.occ_hi));
            }
            reset_slot_samples(slot_generation, sample_bounds, result.slot);
            update.allocations.push(result.slot);
            update.outstanding.insert(result.slot);
            stats.baked += 1;
            if update.edited {
                stats.rebaked += 1;
            }
            if batch.camera[i] {
                if let Some(camera) = &mut update.camera {
                    camera.baked.push((level, cell, result.slot));
                }
            }
            jobs.push(StreamJob {
                level: level as u32,
                cell,
                slot: result.slot,
                // Mode-4 baking reads the GPU-written references, so the
                // per-job list is not part of the stream record.
                active: Vec::new(),
                revision: update.revision_number,
                copy_from: None,
            });
        }
        for region in &batch.completed_regions {
            if let Some(camera) = &mut update.camera {
                if let Some(planned) = camera.planned_regions.get_mut(region.level as usize) {
                    if let Some(region) = CellBox::new(region.min, region.max) {
                        planned.push(region);
                    }
                }
            }
        }
        Ok(jobs)
    }

    /// Release a batch's reserved runs after a failed classification.
    pub fn abort_classify(&mut self, batch: &ClassifyBatch) {
        let _ = self.allocator.abort_runs(&batch.runs);
    }

    /// Acknowledge classifier jobs without an actual bake submission.
    ///
    /// Shadow mode classifies for comparison only; it must still retire the
    /// run set and leave the transaction publishable.
    pub fn acknowledge_shadow(&mut self, batch: &ClassifyBatch) {
        let _ = self.allocator.abort_runs(&batch.runs);
    }

    pub fn acknowledge(&mut self, jobs: &[StreamJob]) -> Result<(), ClipmapError> {
        let Some(update) = self.pending.as_mut() else {
            return Ok(());
        };
        for job in jobs {
            if update.outstanding.remove(&job.slot) {
                continue;
            }
            // A duplicated acknowledgement is harmless; an unknown slot is not.
            if update.allocations.contains(&job.slot) {
                return Err(ClipmapError::InvalidConfig(
                    "job acknowledged twice for the same slot",
                ));
            }
        }
        Ok(())
    }

    /// Publish the ready transaction or acknowledged regions and return
    /// the corresponding pointer grid upload ranges.
    pub fn publish(&mut self) -> Result<PublishStats, ClipmapError> {
        let Some(update) = self.pending.as_ref() else {
            return Ok(PublishStats::default());
        };
        if update.regions.is_some() {
            if !self.ready_to_publish() {
                return Err(ClipmapError::InvalidConfig(
                    "no acknowledged region is ready",
                ));
            }
            return Ok(self.publish_regions());
        }
        if update.edit_worker.is_some()
            || !update.prepared_edit.is_empty()
            || update
                .levels
                .iter()
                .any(|level| level.has_camera_work() || level.has_edit_work())
        {
            return Err(ClipmapError::InvalidConfig(
                "publishing a transaction with edge cells unplanned",
            ));
        }
        if !update.outstanding.is_empty() {
            return Err(ClipmapError::InvalidConfig(
                "publishing before every bake was acknowledged",
            ));
        }
        if let Some(camera) = &update.camera {
            if camera.needs_rebase {
                // The camera's previous retained map borrowed slots from an
                // older publication. Never read or retire those pointers.
                // Remap today's published lattice, then attach the entering
                // slots whose fields were proven compatible at every pause.
                let next = update.clipmap.clone();
                let (mut rebased, _) = self.build_update(next, None)?;
                let update = self.pending.as_mut().expect("camera is pending");
                let camera = update.camera.take().expect("camera has staged work");
                for (level, cell, slot) in camera.baked {
                    let map = rebased.levels[level].cells.as_mut().expect("moved level");
                    debug_assert_eq!(map[cell as usize], EMPTY_SLOT);
                    map[cell as usize] = slot;
                }
                for level in &mut rebased.levels {
                    level.boxes.clear();
                }
                update.levels = rebased.levels;
                self.stats.camera_rebases += 1;
            }
        }
        let Some(update) = self.pending.take() else {
            return Ok(PublishStats::default());
        };
        // A new origin or parent map invalidates all window-local estimates.
        self.restore_deferred_regions();
        let PendingUpdate {
            revision,
            clipmap: next_clipmap,
            levels: next_levels,
            allocations: baked_slots,
            outstanding: _,
            revision_number,
            edited,
            scope: _,
            empty_proof: _,
            camera: _,
            regions: _,
            edit_worker: _,
            external_plan_requested: _,
            prepared_edit: _,
            edit_slots: _,
            bound_updates,
        } = update;
        for (slot, lo, hi) in bound_updates {
            if let Some(bound) = self.slot_bounds.get_mut(slot as usize) {
                *bound = Some((lo, hi));
            }
        }
        let grid = next_clipmap
            .level(0)
            .ok_or(ClipmapError::InvalidConfig("clipmap has no level 0"))?
            .grid() as usize;
        let blocks = grid / PROOF_BLOCK_BRICKS;
        let mut stats = PublishStats {
            revision: revision_number,
            edited,
            baked_slots,
            ..Default::default()
        };
        let mut dirty = Vec::new();
        let mut leaving = Vec::new();
        let region_levels = self.region_levels();
        let region_side = if self.geometric.is_some() {
            ADAPTIVE_REGION_BRICKS
        } else {
            REGION_BRICKS
        };
        if edited {
            self.front_region_requests.clear();
            if let Some(cache) = &mut self.world_pages {
                // Old fine SDF data and known-empty results belong to the old
                // scene. Even an edit outside the current windows can affect them.
                cache.clear(&mut leaving);
            }
        }
        let leaving_base = !edited
            && self.revision.as_ref().is_some_and(|revision| {
                revision.authored.is_empty() && revision.base_len == revision.list.len()
            });
        let static_revision = revision.as_ref().or(self.revision.as_ref());
        let mut static_bakes = self
            .static_camera_plans
            .as_mut()
            .filter(|cache| cache.bakes.is_some())
            .map(|cache| {
                let compatible =
                    static_revision.is_some_and(|revision| cache.compatible_base(revision));
                let base = cache.base.clone().filter(|_| compatible);
                let bakes = cache.bakes.as_mut().expect("bake cache enabled");
                bakes.set_base(base, &mut leaving);
                let proofs = if compatible && !edited {
                    static_revision.and_then(|revision| cache_edit_proofs(revision))
                } else {
                    None
                };
                (bakes, proofs)
            });
        // Generation-stamped slot tables avoid rebuilding two BTreeSets on
        // every publication; a camera recenter publishes ~100k slots.
        let slot_capacity = self.allocator.capacity();
        if self.slot_marks.len() < slot_capacity {
            self.slot_marks.resize(slot_capacity, 0);
            self.retire_marks.resize(slot_capacity, 0);
        }
        self.publish_epoch = self.publish_epoch.wrapping_add(1);
        if self.publish_epoch == 0 {
            self.slot_marks.fill(0);
            self.retire_marks.fill(0);
            self.publish_epoch = 1;
        }
        let publish_epoch = self.publish_epoch;
        let mut dirty_cells: Vec<(u32, [u32; 3])> = Vec::new();
        let mut dirty_cells_total = 0u64;
        let mut upload_bytes = 0u64;

        for (index, pending) in next_levels.into_iter().enumerate() {
            let state = &mut self.levels[index];
            let moved = state.published_origin != pending.origin;
            dirty_cells_total += pending.dirty_cells_total;
            for cell in pending.dirty_cells {
                if dirty_cells.len() < MAX_DIRTY_CELL_SAMPLE {
                    dirty_cells.push((index as u32, cell));
                }
            }
            if let Some(mut next_cells) = pending.cells {
                if !edited && moved && index < region_levels.min(WORLD_PAGE_LEVELS) {
                    if let Some(cache) = &mut self.world_pages {
                        cache.retain_departing(
                            index,
                            state.published_origin,
                            pending.origin,
                            grid,
                            &state.published_cells,
                            &mut leaving,
                        );
                    }
                }
                if moved && (STATIC_BAKE_FIRST_LEVEL..region_levels).contains(&index) {
                    if let Some((bakes, Some(proofs))) = &mut static_bakes {
                        if leaving_base {
                            let reverse = std::array::from_fn(|axis| {
                                state.published_origin[axis] - pending.origin[axis]
                            });
                            let departing = entering_boxes(reverse, grid)
                                .into_iter()
                                .flat_map(|box_| region_rows(box_, grid))
                                .flatten();
                            bakes.pages.retain_departing_cells(
                                index,
                                state.published_origin,
                                pending.origin,
                                grid,
                                &state.published_cells,
                                departing,
                                false,
                                &mut leaving,
                            );
                        }
                        let level = &next_clipmap.levels()[index];
                        let h = level.cell_size();
                        let size = level.brick_size();
                        let margin = h * PRUNE_MARGIN_H;
                        let slack =
                            bakes.base.as_ref().expect("compatible base").lipschitz * margin;
                        self.stats.static_bake_slots += bakes.pages.overlay_filtered(
                            index,
                            pending.origin,
                            grid,
                            &mut next_cells,
                            |cell, slot| {
                                if proofs.is_empty() {
                                    return true;
                                }
                                let Some((lo, hi)) = self.slot_bounds[slot as usize] else {
                                    return false;
                                };
                                let corner =
                                    Vec3::new(cell[0] as f64, cell[1] as f64, cell[2] as f64)
                                        * size;
                                let world =
                                    Aabb::new(corner, corner + Vec3::splat(size)).expand(margin);
                                let bounds = PublishedBounds::Known(
                                    lo.min(0.0) - slack,
                                    hi.max(0.0) + slack,
                                );
                                proofs
                                    .iter()
                                    .all(|proof| proof.leaves_unchanged(&world, bounds))
                            },
                        );
                    }
                }
                if let Some(patch_blocks) = pending.edit_patch_blocks.as_deref() {
                    // A broad edit is cheaper as one upload than hundreds of
                    // texture writes. This path never includes a moved map.
                    if patch_blocks.iter().filter(|&&dirty| dirty).count() <= blocks.pow(3) / 8 {
                        debug_assert!(!moved);
                        let patches = apply_edit_patch_blocks(
                            state,
                            &next_cells,
                            &self.slot_bounds,
                            grid,
                            blocks,
                            patch_blocks,
                        );
                        state.published_cells = next_cells;
                        if index < region_levels {
                            // A progressive edit can leave fresh fine holes even
                            // though this map did not move.
                            self.missing_regions[index] = missing_regions(
                                &state.published_cells,
                                pending.origin,
                                grid,
                                region_side,
                            );
                            if index > 0 && !self.missing_regions[index].is_empty() {
                                self.next_region_level = index;
                            }
                        }
                        if !patches.is_empty() {
                            let words = patches.iter().map(CellBox::volume).sum::<usize>();
                            upload_bytes += (words * size_of::<u32>()) as u64;
                            dirty.push(index as u32);
                            stats.edit_patches.push(RegionPublication {
                                level: index as u32,
                                bounds: patches
                                    .into_iter()
                                    .map(|patch| (patch.min, patch.max))
                                    .collect(),
                            });
                        }
                        leaving.extend(pending.leaving);
                        continue;
                    }
                }
                let mut count = 0usize;
                for &slot in &next_cells {
                    if slot < UNRESOLVED_SLOT {
                        count += 1;
                        self.slot_marks[slot as usize] = publish_epoch;
                    }
                }
                if index < region_levels {
                    self.missing_regions[index] =
                        missing_regions(&next_cells, pending.origin, grid, region_side);
                    if index > 0 && !self.missing_regions[index].is_empty() {
                        self.next_region_level = index;
                    }
                }
                state.published_cells = next_cells;
                state.published_count = count;
                state.block_bounds =
                    compute_block_bounds(&state.published_cells, &self.slot_bounds, grid, blocks);
                state.bounds_seeded = true;
                dirty.push(index as u32);
                upload_bytes += (state.published_cells.len() * size_of::<u32>()) as u64;
                leaving.extend(pending.leaving);
            } else if moved {
                return Err(ClipmapError::InvalidConfig(
                    "a recentered level has no pointer grid",
                ));
            }
            state.published_origin = pending.origin;
        }

        if let Some(cache) = &mut self.world_pages {
            cache.adopt(|slot| self.slot_marks[slot as usize] == publish_epoch);
            cache.trim(
                self.allocator.capacity(),
                self.allocator.available(),
                &mut leaving,
            );
        }
        if let Some((cache, _)) = &mut static_bakes {
            cache
                .pages
                .adopt(|slot| self.slot_marks[slot as usize] == publish_epoch);
            cache.trim(
                self.allocator.capacity(),
                self.allocator.available(),
                &mut leaving,
            );
        }

        // Retire each slot exactly once, and only when the new published grids
        // no longer reference it. A slot can appear in `leaving` once per cell,
        // but a defensive skip keeps a shared reference from being reclaimed.
        for slot in leaving {
            let slot_index = slot as usize;
            if self.slot_marks[slot_index] == publish_epoch
                || self.retire_marks[slot_index] == publish_epoch
                || self
                    .world_pages
                    .as_ref()
                    .is_some_and(|cache| cache.contains_slot(slot))
                || static_bakes
                    .as_ref()
                    .is_some_and(|(cache, _)| cache.pages.contains_slot(slot))
            {
                continue;
            }
            self.retire_marks[slot_index] = publish_epoch;
            self.slot_bounds[slot_index] = None;
            reset_slot_samples(&mut self.slot_generation, &mut self.sample_bounds, slot);
            if self.allocator.is_in_use(slot) {
                self.allocator
                    .retire(slot)
                    .map_err(|_| ClipmapError::InvalidConfig("retired an unknown slot"))?;
                stats.retired += 1;
                self.stats.retired += 1;
            }
        }
        self.allocator.advance_epoch();
        if self.camera_yielded_for_edit && self.published.levels() != next_clipmap.levels() {
            self.camera_yielded_for_edit = false;
        }
        self.published = next_clipmap;
        if let Some(revision) = revision {
            if self.prioritize_edit_regions && self.region_levels() > 0 {
                self.edit_region_bounds = revision
                    .changes
                    .last()
                    .filter(|change| edited && change.kind == ChangeKind::Add)
                    .and_then(|change| change.new_aabb);
            }
            self.revision = Some(revision);
        }
        stats.dirty_levels = dirty;
        stats.dirty_cells = dirty_cells;
        stats.dirty_cells_total = dirty_cells_total;
        stats.upload_bytes = upload_bytes;
        Ok(stats)
    }

    fn publish_regions(&mut self) -> PublishStats {
        let update = self.pending.as_mut().expect("regions are pending");
        let batch = update.regions.as_ref().expect("region batch is pending");
        let index = batch.level;
        let completed: Vec<_> = batch
            .boxes
            .iter()
            .copied()
            .filter(|&region| update.region_ready(index, region))
            .collect();
        let next_cells = update.levels[index]
            .cells
            .as_ref()
            .expect("region map is staged");
        let state = &mut self.levels[index];
        let level = &self.published.levels()[index];
        let grid = level.grid() as usize;
        let blocks = grid / PROOF_BLOCK_BRICKS;
        let static_cache = self
            .static_camera_plans
            .as_mut()
            .zip(self.revision.as_ref())
            .filter(|(_, revision)| {
                revision.authored.is_empty() && revision.base_len == revision.list.len()
            })
            .and_then(|(cache, revision)| {
                cache
                    .compatible_base(revision)
                    .then_some((cache, revision.lipschitz))
            });
        let mut static_cache = static_cache;
        let mut baked_slots = BTreeSet::new();
        let mut upload_bytes = 0;
        for &region in &completed {
            for row in region_rows(region, grid) {
                for cell in row.clone() {
                    let slot = next_cells[cell];
                    if slot >= UNRESOLVED_SLOT || state.published_cells[cell] != UNRESOLVED_SLOT {
                        continue;
                    }
                    let block = grid_index(
                        cell % grid / PROOF_BLOCK_BRICKS,
                        cell / grid % grid / PROOF_BLOCK_BRICKS,
                        cell / (grid * grid) / PROOF_BLOCK_BRICKS,
                        blocks,
                    );
                    extend_block_bounds(&mut state.block_bounds[block], &self.slot_bounds, slot);
                    baked_slots.insert(slot);
                }
                state.published_cells[row.clone()].copy_from_slice(&next_cells[row]);
            }
            if let Some((cache, lipschitz)) = &mut static_cache {
                let key = StaticCameraPlans::key(level, state.published_origin, region);
                if !cache.regions.contains_key(&key) {
                    let mut occupied = [0; REGION_PLAN_WORDS];
                    let mut bounds = Some((0.0_f64, 0.0_f64));
                    let mut surfaces = 0;
                    for (offset, cell) in region_rows(region, grid).flatten().enumerate() {
                        let slot = state.published_cells[cell];
                        if slot < UNRESOLVED_SLOT {
                            surfaces += 1;
                            if surfaces > CAMERA_PLAN_QUANTUM {
                                break;
                            }
                            occupied[offset / 64] |= 1 << (offset % 64);
                            bounds = bounds.zip(self.slot_bounds[slot as usize]).map(
                                |((lo, hi), (brick_lo, brick_hi))| {
                                    (lo.min(brick_lo), hi.max(brick_hi))
                                },
                            );
                        }
                    }
                    let bounds = if surfaces == 0 {
                        PublishedBounds::SurfaceFree
                    } else if let Some((lo, hi)) = bounds {
                        let margin = *lipschitz * level.cell_size() * PRUNE_MARGIN_H;
                        PublishedBounds::Known(lo - margin, hi + margin)
                    } else {
                        PublishedBounds::Unknown
                    };
                    if surfaces <= CAMERA_PLAN_QUANTUM {
                        cache.remember(
                            key,
                            StaticRegionPlan {
                                occupied,
                                bounds,
                                surfaces,
                            },
                        );
                    }
                }
            }
            upload_bytes += (region.volume() * size_of::<u32>()) as u64;
        }
        state.published_count += baked_slots.len();
        update
            .allocations
            .retain(|slot| !baked_slots.contains(slot));
        let batch = update.regions.as_mut().expect("region batch is pending");
        if batch.edit_priority && !completed.is_empty() {
            self.edit_region_bounds = None;
            self.stats.edit_region_publications += 1;
        }
        batch.published_some = true;
        batch
            .boxes
            .retain(|candidate| !completed.contains(candidate));
        self.missing_regions[index].retain(|candidate| {
            if !batch.edit_priority {
                return !completed.contains(candidate);
            }
            // A brush batch can fill only part of an ordinary region.
            !completed
                .iter()
                .any(|patch| candidate.intersection(*patch).is_some())
                || region_rows(*candidate, grid)
                    .any(|row| state.published_cells[row].contains(&UNRESOLVED_SLOT))
        });
        for (slot, lo, hi) in std::mem::take(&mut update.bound_updates) {
            if let Some(bound) = self.slot_bounds.get_mut(slot as usize) {
                *bound = Some((lo, hi));
            }
        }
        if batch.boxes.is_empty() {
            debug_assert!(update.allocations.is_empty());
            self.pending = None;
        }
        let mut evicted = Vec::new();
        if let Some(cache) = &mut self.world_pages {
            cache.trim(
                self.allocator.capacity(),
                self.allocator.available(),
                &mut evicted,
            );
        }
        if let Some(cache) = self
            .static_camera_plans
            .as_mut()
            .and_then(|cache| cache.bakes.as_mut())
        {
            cache.trim(
                self.allocator.capacity(),
                self.allocator.available(),
                &mut evicted,
            );
        }
        let retired = self.retire_slots(&evicted);
        self.allocator.advance_epoch();
        if !completed.is_empty() {
            self.stats.region_publications += 1;
        }
        PublishStats {
            dirty_levels: vec![index as u32],
            revision: self.revision_number(),
            retired: retired as u64,
            upload_bytes,
            baked_slots: baked_slots.into_iter().collect(),
            regions: Some(RegionPublication {
                level: index as u32,
                bounds: completed
                    .into_iter()
                    .map(|region| (region.min, region.max))
                    .collect(),
            }),
            ..Default::default()
        }
    }

    /// Abandon the in-flight transaction and reclaim its unpublished slots.
    ///
    /// Retired slots are parked rather than freed: a queued bake may still
    /// sample them, so reclamation waits for the allocator's normal delay.
    /// Returns the number of reclaimed slots. The published stack is unchanged
    /// and still valid; an edit revision that failed is retryable through
    /// [`Self::retry_failed_edit`].
    pub fn abort_pending(&mut self, reason: impl Into<String>) -> usize {
        let Some(update) = self.pending.take() else {
            return 0;
        };
        if update
            .regions
            .as_ref()
            .is_some_and(|batch| batch.edit_priority)
        {
            self.edit_region_bounds = None;
        }
        let mut reclaimed = 0;
        for slot in update.allocations {
            if self.allocator.is_in_use(slot) && self.allocator.retire(slot).is_ok() {
                reclaimed += 1;
            }
            self.slot_bounds[slot as usize] = None;
            self.reset_sample_bounds(slot);
        }
        if update
            .revision
            .as_ref()
            .is_some_and(|r| r.changes.iter().any(|c| c.kind == ChangeKind::Base))
        {
            self.base_active.clear();
        }
        // The planners' arenas belong to the abandoned revision.
        for planner in &mut self.planners {
            *planner = None;
        }
        if let Some(revision) = update.revision {
            self.failed = Some((revision, reason.into()));
        }
        self.allocator.advance_epoch();
        reclaimed
    }

    /// Debug check: every published pointer references a live slot exactly once.
    pub fn validate_published(&self) -> Result<(), ClipmapError> {
        let mut seen = BTreeSet::new();
        for (level, state) in self.levels.iter().enumerate() {
            let mut count = 0usize;
            for (cell, &slot) in state.published_cells.iter().enumerate() {
                if slot >= UNRESOLVED_SLOT {
                    continue;
                }
                if !self.allocator.is_in_use(slot) {
                    return Err(ClipmapError::InvalidConfig(
                        "published grid references a retired slot",
                    ));
                }
                if !seen.insert(slot) {
                    return Err(ClipmapError::InvalidConfig(
                        "published grid references one slot twice",
                    ));
                }
                count += 1;
                let _ = (level, cell);
            }
            if count != state.published_count {
                return Err(ClipmapError::InvalidConfig(
                    "published occupancy count disagrees with its grid",
                ));
            }
        }
        Ok(())
    }

    fn rebuild_block_bounds(&mut self, level_index: usize) {
        let grid = self
            .published
            .level(0)
            .map(ClipmapLevel::grid)
            .unwrap_or(BRICK_GRID) as usize;
        let blocks = grid / PROOF_BLOCK_BRICKS;
        let bounds = compute_block_bounds(
            &self.levels[level_index].published_cells,
            &self.slot_bounds,
            grid,
            blocks,
        );
        self.levels[level_index].block_bounds = bounds;
    }
}

fn influence_boxes(change: &EditChange) -> Vec<Aabb> {
    let mut boxes = Vec::with_capacity(2);
    if let Some(old) = change.old_aabb {
        boxes.push(old);
    }
    if let Some(new) = change.new_aabb {
        boxes.push(new);
    }
    boxes
}

/// The interval-dominance proof: bricks outside the geometric seed whose field
/// cannot change.
///
/// The 4³ block pass uses the same proof as the per-brick pass. The
/// dominance threshold includes zero so it covers unallocated cells too.
///
/// For a thin rotated cutter the world AABB is many times the capsule's volume,
/// so the per-brick interval is the difference between a whole-block shell and
/// the few hundred bricks the capsule can actually touch.
#[allow(clippy::too_many_arguments)]
fn proof_blocks(
    level: &ClipmapLevel,
    domain: &crate::brickmap::BrickmapDomain,
    grid: usize,
    blocks: usize,
    block_bounds: &[Option<(f64, f64)>],
    bounds_known: bool,
    proof_edits: &[EditProof<'_>],
    unowned: Option<CellBox>,
    cells: &[u32],
    slot_bounds: &[Option<(f64, f64)>],
    slot_sample_bounds: &[Option<(f64, f64)>],
    bound_updates: &mut Vec<(u32, f64, f64)>,
) -> Vec<u32> {
    if proof_edits.is_empty() {
        return Vec::new();
    }
    let brick = level.brick_size();
    let origin = level.origin();
    let margin = domain.h() * PRUNE_MARGIN_H;
    let mut out = Vec::new();
    let inside_unowned = |coord: [u32; 3]| {
        unowned.is_some_and(|unowned| {
            (0..3).all(|axis| coord[axis] >= unowned.min[axis] && coord[axis] <= unowned.max[axis])
        })
    };
    // A level without seeded block bounds still has per-cell slot bounds for
    // resident bricks and implicitly surface-free empty bricks. Fall through to
    // the cell checks instead of dirtying every owned cell.
    let block_bounds_usable = bounds_known && !block_bounds.is_empty();
    let block_cells = PROOF_BLOCK_BRICKS as u32;
    for bz in 0..blocks {
        for by in 0..blocks {
            for bx in 0..blocks {
                let cell_min = [
                    (bx * PROOF_BLOCK_BRICKS) as u32,
                    (by * PROOF_BLOCK_BRICKS) as u32,
                    (bz * PROOF_BLOCK_BRICKS) as u32,
                ];
                let cell_max = [
                    cell_min[0] + block_cells - 1,
                    cell_min[1] + block_cells - 1,
                    cell_min[2] + block_cells - 1,
                ];
                let whole_unowned = unowned.is_some_and(|unowned| {
                    (0..3).all(|axis| {
                        cell_min[axis] >= unowned.min[axis] && cell_max[axis] <= unowned.max[axis]
                    })
                });
                if whole_unowned {
                    continue;
                }
                let block_world = Aabb::new(
                    origin
                        + Vec3::new(
                            f64::from(cell_min[0]),
                            f64::from(cell_min[1]),
                            f64::from(cell_min[2]),
                        ) * brick,
                    origin
                        + Vec3::new(
                            f64::from(cell_max[0] + 1),
                            f64::from(cell_max[1] + 1),
                            f64::from(cell_max[2] + 1),
                        ) * brick,
                );
                let block_index = bx + blocks * (by + blocks * bz);
                let block_published = block_bounds.get(block_index).copied().flatten();
                let block_test = block_world.expand(margin);
                // A block with no recorded bounds has no resident brick on a
                // seeded level: it is surface-free. Test it once instead of
                // running the per-cell proof over its 64 bricks. Unresolved
                // cells are marked unknown by `compute_block_bounds` and do
                // not take this path.
                let block_clean = block_bounds_usable
                    && proof_edits.iter().all(|proof| {
                        let published = match block_published {
                            Some((lo, hi)) => PublishedBounds::Known(lo.min(0.0), hi.max(0.0)),
                            None => PublishedBounds::SurfaceFree,
                        };
                        proof.leaves_unchanged(&block_test, published)
                    });
                if block_clean {
                    continue;
                }

                for z in 0..block_cells {
                    for y in 0..block_cells {
                        for x in 0..block_cells {
                            let coord = [cell_min[0] + x, cell_min[1] + y, cell_min[2] + z];
                            if inside_unowned(coord) {
                                continue;
                            }
                            let brick_test = Aabb::new(
                                origin
                                    + Vec3::new(
                                        f64::from(coord[0]),
                                        f64::from(coord[1]),
                                        f64::from(coord[2]),
                                    ) * brick,
                                origin
                                    + Vec3::new(
                                        f64::from(coord[0] + 1),
                                        f64::from(coord[1] + 1),
                                        f64::from(coord[2] + 1),
                                    ) * brick,
                            )
                            .expand(margin);
                            let cell = grid_index(
                                coord[0] as usize,
                                coord[1] as usize,
                                coord[2] as usize,
                                grid,
                            );
                            let slot = cells.get(cell).copied().unwrap_or(EMPTY_SLOT);
                            let published = if slot == EMPTY_SLOT {
                                PublishedBounds::SurfaceFree
                            } else {
                                match slot_bounds.get(slot as usize).copied().flatten() {
                                    Some((lo, hi)) => PublishedBounds::Known(lo, hi),
                                    None => PublishedBounds::Unknown,
                                }
                            };
                            let sample = if slot < EMPTY_SLOT {
                                slot_sample_bounds.get(slot as usize).copied().flatten()
                            } else {
                                None
                            };
                            let clean = proof_edits.iter().all(|proof| {
                                proof.leaves_unchanged_with_samples(&brick_test, published, sample)
                            });
                            if clean {
                                // Reused samples keep their old bytes, but the
                                // edit may have changed the field while leaving
                                // the surface-free sign intact. Fold its
                                // interval into the published bounds so later
                                // edits still have a conservative enclosure.
                                // A batch's proofs are individually inert, so
                                // its field (and bounds) are unchanged.
                                if slot != EMPTY_SLOT && proof_edits.len() == 1 {
                                    if let (
                                        PublishedBounds::Known(published_lo, published_hi),
                                        Some(_),
                                    ) = (published, slot_bounds[slot as usize])
                                    {
                                        let (lo, hi) = proof_edits[0]
                                            .fold_bounds((published_lo, published_hi), &brick_test);
                                        if (lo, hi) != (published_lo, published_hi) {
                                            bound_updates.push((slot, lo, hi));
                                        }
                                    }
                                }
                            } else {
                                out.push(cell as u32);
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Active ids for one brick: a cached static-base prefix extended by the
/// authored suffix.
///
/// The base fold cannot change when an authored edit moves, so only the suffix
/// has to be evaluated. The cache key is the world brick and brick size, not
/// the window cell, so it survives recenters.
fn base_active_for(
    cache: &mut HashMap<BaseActiveKey, BaseActiveEntry>,
    list: &EditList,
    domain: &crate::brickmap::BrickmapDomain,
    cell: u32,
    base_len: usize,
    stats: &mut StreamStats,
) -> Vec<u32> {
    // The static prefix is only immutable in the absence of a map. Its
    // dominance interval changes even if the operand IDs and bounds match.
    // Leave the original cache intact for undo back to the unwarped base.
    if list.has_deformation() {
        return dominance_active_edits_prefix(list, domain, cell, list.len()).0;
    }
    let brick_size = domain.brick_size();
    let origin = domain.brick_origin(cell);
    let key = (
        brick_size.to_bits(),
        [
            (origin.x / brick_size).round() as i64,
            (origin.y / brick_size).round() as i64,
            (origin.z / brick_size).round() as i64,
        ],
    );
    let brick = prune_domain(domain, cell);
    let (mut active, acc) = match cache.get(&key) {
        Some(entry) => {
            stats.base_active_hits += 1;
            (entry.0.clone(), entry.1)
        }
        None => {
            stats.base_active_misses += 1;
            if cache.len() >= MAX_BASE_ACTIVE_ENTRIES {
                cache.clear();
                stats.base_active_evictions += 1;
            }
            let entry = dominance_active_edits_prefix(list, domain, cell, base_len);
            cache.insert(key, entry.clone());
            entry
        }
    };
    if base_len < list.len() {
        extend_dominance(list, &brick, base_len, acc, &mut active);
    }
    active
}

/// One dirty cell that no earlier level has claimed.
struct PrimaryCell {
    level: usize,
    domain: crate::brickmap::BrickmapDomain,
    cell: u32,
    known: KnownOccupancy,
}

/// A dirty cell whose world brick another level already plans.
struct AliasCell {
    level: usize,
    cell: u32,
    /// Position in the primary list whose brick this one reuses.
    source: usize,
    key: WorldBrick,
}

/// One thread's accumulated results.
struct PlannedSlice {
    /// Planned bricks with their position in the primary list.
    bricks: Vec<(usize, PreparedBrick)>,
    stats: StreamStats,
    planner: CellPlanner,
    base_active: HashMap<BaseActiveKey, BaseActiveEntry>,
    timings: WorkerTimings,
}

/// A unit of occupancy work: one level's dirty cells, at most
/// [`EDIT_WORK_TASK_CELLS`] at a time.
struct PlannerTask {
    level: usize,
    domain: crate::brickmap::BrickmapDomain,
    cells: Vec<TaskCell>,
}

/// One primary cell to plan. `known == Occupied` skips the occupancy descent;
/// `known == Empty` skips the cell entirely. `Unknown` uses the normal path.
struct TaskCell {
    position: usize,
    cell: u32,
    known: KnownOccupancy,
}

/// Cells per work task. Small enough that the newest coarse level cannot leave
/// most threads idle, large enough that a cursor descent stays batched.
const EDIT_WORK_TASK_CELLS: usize = 32;

fn elapsed_ms(clock: Option<&dyn Clock>, started: Option<Instant>) -> f64 {
    clock.zip(started).map_or(0.0, |(clock, started)| {
        clock.elapsed_since(started).as_secs_f64() * 1000.0
    })
}

/// Advance `mark` and return milliseconds since the previous mark.
fn lap_ms(clock: Option<&dyn Clock>, mark: &mut Option<Instant>) -> f64 {
    let now = clock.map(Clock::now);
    let ms = elapsed_ms(clock, *mark);
    *mark = now;
    ms
}

/// Plan one task on the thread's planner, returning bricks by primary position.
///
/// Split out of the worker so a thread can pull tasks from the shared queue
/// while keeping one planner (and one base-active cache) for its own use.
#[allow(clippy::too_many_arguments)]
fn plan_task(
    revision: &RevisionRef,
    planner: &mut CellPlanner,
    base_active: &mut HashMap<BaseActiveKey, BaseActiveEntry>,
    task: &PlannerTask,
    stats: &mut StreamStats,
    timings: &mut WorkerTimings,
    cancelled: &AtomicBool,
    bricks: &mut Vec<(usize, PreparedBrick)>,
    clock: Option<&dyn Clock>,
) -> Result<Option<()>, ClipmapError> {
    let reseat_started = clock.map(Clock::now);
    planner.reseat(task.domain)?;
    stats.planner_reuses += 1;
    timings.planner_ms += elapsed_ms(clock, reseat_started);
    let base_len = revision.base_len.min(revision.list.len());
    let mut position: HashMap<u32, usize> = HashMap::with_capacity(task.cells.len());
    let mut unknown: Vec<u32> = Vec::with_capacity(task.cells.len());
    for cell in &task.cells {
        if cell.known == KnownOccupancy::Unknown {
            position.insert(cell.cell, cell.position);
            unknown.push(cell.cell);
        }
    }
    if unknown.is_empty() {
        return Ok(Some(()));
    }
    let mut cursor = planner.start_target_cursor(&unknown)?;
    while cursor.remaining() > 0 {
        if cancelled.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let occupancy_started = clock.map(Clock::now);
        let resolved = planner.advance_target_cursor(&mut cursor, 8)?;
        timings.occupancy_ms += elapsed_ms(clock, occupancy_started);
        for (cell, occupied) in resolved {
            let slot = position
                .get(&cell)
                .copied()
                .ok_or_else(|| ClipmapError::EditRejected {
                    reason: "occupancy descent returned an unknown cell".into(),
                })?;
            if !occupied {
                stats.empty += 1;
                continue;
            }
            plan_occupied_brick(
                revision,
                base_active,
                &task.domain,
                task.level,
                cell,
                slot,
                base_len,
                stats,
                timings,
                bricks,
                clock,
            );
        }
    }
    Ok(Some(()))
}

/// Prepare one known-occupied prepared brick: its active edit list and bounds.
#[allow(clippy::too_many_arguments)]
fn plan_occupied_brick(
    revision: &RevisionRef,
    base_active: &mut HashMap<BaseActiveKey, BaseActiveEntry>,
    domain: &crate::brickmap::BrickmapDomain,
    level: usize,
    cell: u32,
    position: usize,
    base_len: usize,
    stats: &mut StreamStats,
    timings: &mut WorkerTimings,
    bricks: &mut Vec<(usize, PreparedBrick)>,
    clock: Option<&dyn Clock>,
) {
    let active_started = clock.map(Clock::now);
    let active = base_active_for(base_active, &revision.list, domain, cell, base_len, stats);
    timings.active_ms += elapsed_ms(clock, active_started);
    let bounds_started = clock.map(Clock::now);
    let bounds = brick_bake_bounds(&revision.list, &active, domain, cell, revision.lipschitz);
    timings.bounds_ms += elapsed_ms(clock, bounds_started);
    bricks.push((
        position,
        PreparedBrick {
            level,
            cell,
            active,
            bounds,
            alias_of: None,
        },
    ));
}

#[allow(clippy::too_many_arguments)]
fn prepare_local_edit(
    planner: Option<CellPlanner>,
    base_active: HashMap<BaseActiveKey, BaseActiveEntry>,
    revision: RevisionRef,
    targets: Vec<edit_planning::EditPlanTarget>,
    cancelled: &AtomicBool,
    alias_duplicates: bool,
    known: KnownOccupancy,
    threads: usize,
    executor: &dyn Executor,
    clock: Option<&dyn Clock>,
) -> Result<Option<PreparedEdit>, ClipmapError> {
    // Group dirty cells by world brick first: the fixed world fallback repeats
    // the coarsest moving level's lattice whenever it fits the scene at that
    // brick size, and those cells share one descent, one active list, and one
    // bake. The first level to claim a world brick plans it.
    let mut primaries: Vec<PrimaryCell> = Vec::new();
    let mut aliases: Vec<AliasCell> = Vec::new();
    let mut claimed: HashMap<WorldBrick, usize> = HashMap::new();
    // A caller-known cell covers its whole world brick, including duplicates
    // on other levels. Build that set up front so aliases inherit the same
    // assumption regardless of target order.
    let mut forced_worlds: std::collections::HashSet<WorldBrick> = std::collections::HashSet::new();
    if known != KnownOccupancy::Unknown {
        for target in &targets {
            for &cell in &target.known {
                forced_worlds.insert(world_brick(&target.domain, cell));
            }
        }
    }
    for target in &targets {
        for &cell in &target.cells {
            let key = world_brick(&target.domain, cell);
            match alias_duplicates
                .then(|| claimed.get(&key).copied())
                .flatten()
            {
                Some(source) => aliases.push(AliasCell {
                    level: target.level,
                    cell,
                    source,
                    key,
                }),
                None => {
                    claimed.insert(key, primaries.len());
                    primaries.push(PrimaryCell {
                        level: target.level,
                        domain: target.domain,
                        cell,
                        known: if forced_worlds.contains(&key) {
                            known
                        } else {
                            KnownOccupancy::Unknown
                        },
                    });
                }
            }
        }
    }
    // Split the work into level-aligned tasks so a thread reseats its planner
    // once per task and the coarse levels cannot leave most threads idle.
    let mut tasks: Vec<PlannerTask> = Vec::new();
    let mut index = 0;
    while index < primaries.len() {
        let level = primaries[index].level;
        let domain = primaries[index].domain;
        let mut end = index + 1;
        while end < primaries.len() && primaries[end].level == level {
            end += 1;
        }
        let mut base = index;
        for run in primaries[index..end].chunks(EDIT_WORK_TASK_CELLS) {
            tasks.push(PlannerTask {
                level,
                domain,
                cells: run
                    .iter()
                    .enumerate()
                    .map(|(offset, primary)| TaskCell {
                        position: base + offset,
                        cell: primary.cell,
                        known: primary.known,
                    })
                    .collect(),
            });
            base += run.len();
        }
        index = end;
    }
    let available = if threads == 0 {
        // Each additional worker builds its own CellPlanner, which lowers the
        // scene (about 5 ms per thread). Below roughly 64 32-cell tasks that
        // setup costs more than the parallel work saves: one worker was
        // measured faster on the 550-brick cutter edit (11 ms vs 23 ms with
        // eight). Large edits still use the machine.
        if tasks.len() < 64 {
            1
        } else {
            executor.available_parallelism().clamp(1, 8)
        }
    } else {
        threads
    };
    let thread_count = available.min(tasks.len()).max(1);
    // Worker zero also supplies the planner saved for the next edit.
    let warm = Mutex::new(Some((planner, base_active)));
    let outcome_slots: Mutex<Vec<Option<WorkerOutcome>>> =
        Mutex::new((0..thread_count).map(|_| None).collect());
    let next_task = std::sync::atomic::AtomicUsize::new(0);
    executor
        .run_workers(thread_count, &|worker| {
            let (planner, cache) = if worker == 0 {
                warm.lock()
                    .expect("warm planner")
                    .take()
                    .expect("worker zero")
            } else {
                (None, HashMap::new())
            };
            let outcome = (|| -> WorkerOutcome {
                let mut stats = StreamStats::default();
                let mut timings = WorkerTimings::default();
                let mut base_active = cache;
                let planner_started = clock.map(Clock::now);
                let mut planner = match planner {
                    Some(mut planner) => {
                        let rebind = planner.rebind_scene(&revision.scene)?;
                        stats.planner_builds += u64::from(rebind.rebuilt);
                        stats.planner_rebinds += u64::from(!rebind.rebuilt);
                        stats.planner_tape_compiles += rebind.tape_compiles;
                        planner
                    }
                    None => {
                        let domain = tasks.first().map(|task| task.domain).ok_or_else(|| {
                            ClipmapError::EditRejected {
                                reason: "edit planning has no tasks".into(),
                            }
                        })?;
                        stats.planner_builds += 1;
                        CellPlanner::new(&revision.scene, domain)?
                    }
                };
                timings.planner_ms += elapsed_ms(clock, planner_started);
                let mut bricks: Vec<(usize, PreparedBrick)> = Vec::new();
                loop {
                    let task_index = next_task.fetch_add(1, Ordering::Relaxed);
                    let Some(task) = tasks.get(task_index) else {
                        break;
                    };
                    let planned = plan_task(
                        &revision,
                        &mut planner,
                        &mut base_active,
                        task,
                        &mut stats,
                        &mut timings,
                        cancelled,
                        &mut bricks,
                        clock,
                    )?;
                    if planned.is_none() {
                        return Ok(None);
                    }
                }
                Ok(Some(PlannedSlice {
                    bricks,
                    stats,
                    planner,
                    base_active,
                    timings,
                }))
            })();
            outcome_slots.lock().expect("worker outcomes")[worker] = Some(outcome);
        })
        .map_err(|_| ClipmapError::EditRejected {
            reason: "edit planning worker stopped".into(),
        })?;
    let outcomes: Vec<Option<PlannedSlice>> = outcome_slots
        .into_inner()
        .expect("worker outcomes")
        .into_iter()
        .map(|outcome| outcome.expect("worker outcome"))
        .collect::<Result<Vec<_>, ClipmapError>>()?;

    let mut stats = StreamStats::default();
    let mut timings = WorkerTimings {
        threads: outcomes.len(),
        ..Default::default()
    };
    let mut planner = None;
    let mut cache: HashMap<BaseActiveKey, BaseActiveEntry> = HashMap::new();
    let mut planned: Vec<Option<PreparedBrick>> = (0..primaries.len()).map(|_| None).collect();
    for (index, outcome) in outcomes.into_iter().enumerate() {
        let Some(slice) = outcome else {
            // A thread observed the transaction being cancelled.
            return Ok(None);
        };
        stats.empty += slice.stats.empty;
        stats.planner_builds += slice.stats.planner_builds;
        stats.planner_reuses += slice.stats.planner_reuses;
        stats.planner_rebinds += slice.stats.planner_rebinds;
        stats.planner_tape_compiles += slice.stats.planner_tape_compiles;
        stats.base_active_hits += slice.stats.base_active_hits;
        stats.base_active_misses += slice.stats.base_active_misses;
        stats.base_active_evictions += slice.stats.base_active_evictions;
        timings.planner_ms += slice.timings.planner_ms;
        timings.occupancy_ms += slice.timings.occupancy_ms;
        timings.active_ms += slice.timings.active_ms;
        timings.bounds_ms += slice.timings.bounds_ms;
        if index == 0 {
            planner = Some(slice.planner);
        }
        if cache.is_empty() {
            cache = slice.base_active;
        } else {
            cache.extend(slice.base_active);
        }
        for (position, brick) in slice.bricks {
            planned[position] = Some(brick);
        }
    }
    if cache.len() > MAX_BASE_ACTIVE_ENTRIES {
        cache.clear();
    }

    // Alias bricks copy the planned brick's samples, so they take its published
    // bounds (they gate later proofs) and go after every primary brick: the
    // conversion assigns the source slot before the copy needs it.
    let alias_bricks: Vec<PreparedBrick> = aliases
        .iter()
        .filter_map(|alias| {
            planned[alias.source].as_ref().map(|source| PreparedBrick {
                level: alias.level,
                cell: alias.cell,
                active: Vec::new(),
                bounds: source.bounds,
                alias_of: Some(alias.key),
            })
        })
        .collect();
    let mut bricks = VecDeque::with_capacity(primaries.len() + alias_bricks.len());
    bricks.extend(planned.into_iter().flatten());
    bricks.extend(alias_bricks);
    let planner = planner.ok_or_else(|| ClipmapError::EditRejected {
        reason: "edit planning produced no planner".into(),
    })?;
    Ok(Some(PreparedEdit {
        bricks,
        planner,
        base_active: cache,
        stats,
        timings,
    }))
}

/// A slot replacement invalidates any in-flight sample readback. The
/// generation is the token captured by the renderer when it requested the
/// GPU readback, so stale responses cannot install bounds for new samples.
fn reset_slot_samples(
    slot_generation: &mut [u64],
    sample_bounds: &mut [Option<(f64, f64)>],
    slot: u32,
) {
    if let Some(generation) = slot_generation.get_mut(slot as usize) {
        *generation = generation.wrapping_add(1);
    }
    if let Some(bound) = sample_bounds.get_mut(slot as usize) {
        *bound = None;
    }
}

fn compute_block_bounds(
    cells: &[u32],
    slot_bounds: &[Option<(f64, f64)>],
    grid: usize,
    blocks: usize,
) -> Vec<Option<(f64, f64)>> {
    let mut out = vec![None; blocks * blocks * blocks];
    if cells.len() != grid * grid * grid {
        return out;
    }
    // An unresolved cell inherits its parent, so its block cannot prove an
    // edit is inert. Stop scanning the block as soon as we find one.
    let side = PROOF_BLOCK_BRICKS;
    let range = |block| {
        let min = block * side;
        let max = if block + 1 == blocks {
            grid
        } else {
            min + side
        };
        min..max
    };
    for (index, bounds) in out.iter_mut().enumerate() {
        let xs = range(index % blocks);
        let ys = range(index / blocks % blocks);
        let zs = range(index / (blocks * blocks));
        'block: for z in zs {
            for y in ys.clone() {
                let start = grid_index(xs.start, y, z, grid);
                for &slot in &cells[start..start + xs.len()] {
                    if slot == UNRESOLVED_SLOT {
                        *bounds = Some((f64::NEG_INFINITY, f64::INFINITY));
                        break 'block;
                    }
                    if slot < UNRESOLVED_SLOT {
                        extend_block_bounds(bounds, slot_bounds, slot);
                    }
                }
            }
        }
    }
    out
}

fn extend_block_bounds(
    bounds: &mut Option<(f64, f64)>,
    slot_bounds: &[Option<(f64, f64)>],
    slot: u32,
) {
    let (lo, hi) = slot_bounds
        .get(slot as usize)
        .copied()
        .flatten()
        .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
    *bounds = Some(match *bounds {
        Some((prev_lo, prev_hi)) => (prev_lo.min(lo), prev_hi.max(hi)),
        None => (lo, hi),
    });
}

fn proof_block_index(cell: usize, grid: usize, blocks: usize) -> usize {
    grid_index(
        cell % grid / PROOF_BLOCK_BRICKS,
        cell / grid % grid / PROOF_BLOCK_BRICKS,
        cell / (grid * grid) / PROOF_BLOCK_BRICKS,
        blocks,
    )
}

fn apply_edit_patch_blocks(
    state: &mut LevelState,
    next: &[u32],
    slot_bounds: &[Option<(f64, f64)>],
    grid: usize,
    blocks: usize,
    patch_blocks: &[bool],
) -> Vec<CellBox> {
    let side = PROOF_BLOCK_BRICKS as u32;
    let mut patches: Vec<CellBox> = Vec::new();
    for (block, _) in patch_blocks.iter().enumerate().filter(|&(_, dirty)| *dirty) {
        let min = [
            (block % blocks) as u32 * side,
            (block / blocks % blocks) as u32 * side,
            (block / (blocks * blocks)) as u32 * side,
        ];
        let region = CellBox {
            min,
            max: min.map(|coord| coord + side - 1),
        };
        let mut changed = false;
        let mut bounds = None;
        for row in region_rows(region, grid) {
            for (&old, &new) in state.published_cells[row.clone()].iter().zip(&next[row]) {
                if new < UNRESOLVED_SLOT {
                    extend_block_bounds(&mut bounds, slot_bounds, new);
                }
                if old != new {
                    changed = true;
                    state.published_count -= usize::from(old < UNRESOLVED_SLOT);
                    state.published_count += usize::from(new < UNRESOLVED_SLOT);
                }
            }
        }
        if changed {
            state.block_bounds[block] = bounds;
            if let Some(previous) = patches.last_mut() {
                if previous.min[1..] == region.min[1..] && previous.max[0] + 1 == region.min[0] {
                    previous.max[0] = region.max[0];
                    continue;
                }
            }
            patches.push(region);
        }
    }
    patches
}

fn region_rows(region: CellBox, grid: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    (region.min[2]..=region.max[2]).flat_map(move |z| {
        (region.min[1]..=region.max[1]).map(move |y| {
            let start = grid_index(region.min[0] as usize, y as usize, z as usize, grid);
            start..start + (region.max[0] - region.min[0] + 1) as usize
        })
    })
}

fn remap_cells(old: &[u32], delta: BrickLattice, grid: usize, absent: u32) -> (Vec<u32>, Vec<u32>) {
    let g = grid as i64;
    let lo = delta.map(|d| d.clamp(0, g));
    let hi = delta.map(|d| d.saturating_add(g).clamp(0, g));
    let mut cells = vec![absent; old.len()];
    if (0..3).all(|axis| lo[axis] < hi[axis]) {
        let width = (hi[0] - lo[0]) as usize;
        for z in lo[2]..hi[2] {
            for y in lo[1]..hi[1] {
                let src = grid_index(lo[0] as usize, y as usize, z as usize, grid);
                let dst = grid_index(
                    (lo[0] - delta[0]) as usize,
                    (y - delta[1]) as usize,
                    (z - delta[2]) as usize,
                    grid,
                );
                cells[dst..dst + width].copy_from_slice(&old[src..src + width]);
            }
        }
    }
    let leaving = entering_boxes(delta.map(i64::saturating_neg), grid)
        .into_iter()
        .flat_map(|region| region_rows(region, grid))
        .flat_map(|row| old[row].iter().copied())
        .filter(|&slot| slot < UNRESOLVED_SLOT)
        .collect();
    (cells, leaving)
}

fn missing_regions(cells: &[u32], origin: BrickLattice, grid: usize, side: i64) -> Vec<CellBox> {
    let spans = origin.map(|start| {
        let first = start.div_euclid(side);
        let end = start + grid as i64;
        let last = (end - 1).div_euclid(side);
        (first..=last)
            .map(|region| {
                let lo = region * side;
                [
                    (lo.max(start) - start) as u32,
                    ((lo + side).min(end) - start - 1) as u32,
                ]
            })
            .collect::<Vec<_>>()
    });
    let [xs, ys, zs] = spans;
    let mut regions = Vec::new();
    for [z0, z1] in zs {
        for &[y0, y1] in &ys {
            for &[x0, x1] in &xs {
                let region = CellBox {
                    min: [x0, y0, z0],
                    max: [x1, y1, z1],
                };
                if region_rows(region, grid).any(|row| cells[row].contains(&UNRESOLVED_SLOT)) {
                    regions.push(region);
                }
            }
        }
    }
    regions
}

/// The raw slabs of the new window that were not in the published window.
fn entering_boxes(delta: BrickLattice, grid: usize) -> Vec<CellBox> {
    let g = grid as i64;
    let lo = |d: i64| d.saturating_neg().clamp(0, g) as u32;
    let hi = |d: i64| g.saturating_sub(d).clamp(0, g) as u32;
    let (xl, xh) = (lo(delta[0]), hi(delta[0]));
    let (yl, yh) = (lo(delta[1]), hi(delta[1]));
    let (zl, zh) = (lo(delta[2]), hi(delta[2]));
    let high = grid as u32 - 1;
    let mut out = Vec::new();
    let mut push = |min: [u32; 3], max: [u32; 3]| {
        if let Some(b) = CellBox::new(min, max) {
            out.push(b);
        }
    };
    for (from, to) in [(0, xl), (xh, grid as u32)] {
        if from < to {
            push([from, 0, 0], [to - 1, high, high]);
        }
    }
    for (from, to) in [(0, yl), (yh, grid as u32)] {
        if from < to && xl < xh {
            push([xl, from, 0], [xh - 1, to - 1, high]);
        }
    }
    for (from, to) in [(0, zl), (zh, grid as u32)] {
        if from < to && xl < xh && yl < yh {
            push([xl, yl, from], [xh - 1, yh - 1, to - 1]);
        }
    }
    out
}

/// Remove `cut` from `b`, returning up to six disjoint boxes.
fn subtract_box(b: CellBox, cut: Option<CellBox>) -> Vec<CellBox> {
    let Some(cut) = cut else {
        return vec![b];
    };
    let inter_min = [
        b.min[0].max(cut.min[0]),
        b.min[1].max(cut.min[1]),
        b.min[2].max(cut.min[2]),
    ];
    let inter_max = [
        b.max[0].min(cut.max[0]),
        b.max[1].min(cut.max[1]),
        b.max[2].min(cut.max[2]),
    ];
    if inter_min
        .iter()
        .zip(inter_max.iter())
        .any(|(lo, hi)| lo > hi)
    {
        return vec![b];
    }
    let mut out = Vec::new();
    let mut push = |min: [u32; 3], max: [u32; 3]| {
        if let Some(b) = CellBox::new(min, max) {
            out.push(b);
        }
    };
    if b.min[0] < inter_min[0] {
        push(
            [b.min[0], b.min[1], b.min[2]],
            [inter_min[0] - 1, b.max[1], b.max[2]],
        );
    }
    if inter_max[0] < b.max[0] {
        push(
            [inter_max[0] + 1, b.min[1], b.min[2]],
            [b.max[0], b.max[1], b.max[2]],
        );
    }
    if b.min[1] < inter_min[1] {
        push(
            [inter_min[0], b.min[1], b.min[2]],
            [inter_max[0], inter_min[1] - 1, b.max[2]],
        );
    }
    if inter_max[1] < b.max[1] {
        push(
            [inter_min[0], inter_max[1] + 1, b.min[2]],
            [inter_max[0], b.max[1], b.max[2]],
        );
    }
    if b.min[2] < inter_min[2] {
        push(
            [inter_min[0], inter_min[1], b.min[2]],
            [inter_max[0], inter_max[1], inter_min[2] - 1],
        );
    }
    if inter_max[2] < b.max[2] {
        push(
            [inter_min[0], inter_min[1], inter_max[2] + 1],
            [inter_max[0], inter_max[1], b.max[2]],
        );
    }
    out
}

/// Clamp an inclusive lattice box to the window, or `None` if it misses.
fn clamp_box(bounds: ([i64; 3], [i64; 3]), grid: usize) -> Option<CellBox> {
    let high = grid as i64 - 1;
    let min = [
        bounds.0[0].max(0).min(high),
        bounds.0[1].max(0).min(high),
        bounds.0[2].max(0).min(high),
    ];
    let max = [
        bounds.1[0].max(0).min(high),
        bounds.1[1].max(0).min(high),
        bounds.1[2].max(0).min(high),
    ];
    if bounds.1[0] < 0
        || bounds.1[1] < 0
        || bounds.1[2] < 0
        || bounds.0[0] > high
        || bounds.0[1] > high
        || bounds.0[2] > high
    {
        return None;
    }
    CellBox::new(
        [min[0] as u32, min[1] as u32, min[2] as u32],
        [max[0] as u32, max[1] as u32, max[2] as u32],
    )
}

/// Shift a cell box from old-window coordinates to new-window coordinates by
/// `−delta`, intersect with the window, and clamp.
fn shift_clamp_box(
    bounds: ([i64; 3], [i64; 3]),
    delta: BrickLattice,
    grid: usize,
) -> Option<CellBox> {
    clamp_box(
        (
            [
                bounds.0[0] - delta[0],
                bounds.0[1] - delta[1],
                bounds.0[2] - delta[2],
            ],
            [
                bounds.1[0] - delta[0],
                bounds.1[1] - delta[1],
                bounds.1[2] - delta[2],
            ],
        ),
        grid,
    )
}

/// Split `b` into a prefix of at most `max_cells` cells and the remainder.
fn take_prefix(b: CellBox, max_cells: usize) -> Option<(CellBox, Vec<CellBox>)> {
    if max_cells == 0 {
        return None;
    }
    if b.volume() <= max_cells {
        return Some((b, Vec::new()));
    }
    let axis = (0..3)
        .max_by_key(|axis| b.max[*axis] - b.min[*axis])
        .unwrap_or(0);
    let len = b.max[axis] - b.min[axis] + 1;
    debug_assert!(
        len > 1,
        "a box larger than the budget needs a splittable axis"
    );
    let mid = b.min[axis] + len / 2;
    let mut first = b;
    first.max[axis] = mid - 1;
    let mut second = b;
    second.min[axis] = mid;
    let (piece, mut rest) = take_prefix(first, max_cells)?;
    rest.push(second);
    Some((piece, rest))
}

fn grid_index(x: usize, y: usize, z: usize, grid: usize) -> usize {
    x + grid * (y + grid * z)
}

fn box_priority(b: &CellBox, level_origin: Vec3, brick_size: f64, frustum: Frustum) -> (bool, f64) {
    let centre = level_origin + b.centre() * brick_size;
    let distance = (centre - frustum.eye).length();
    (!frustum.contains(centre, b.radius() * brick_size), distance)
}

fn origin_lattice(level: &ClipmapLevel) -> BrickLattice {
    let size = level.brick_size();
    let origin = level.origin();
    [
        (origin.x / size).round() as i64,
        (origin.y / size).round() as i64,
        (origin.z / size).round() as i64,
    ]
}

/// The inclusive cell box on `level` whose bricks are wholly inside the next
/// finer level's cube. Those bricks are not owned by this level under ring
/// coverage; every other cell is.
fn unowned_box(
    level: &ClipmapLevel,
    index: usize,
    clipmap: &Clipmap,
) -> Option<([i64; 3], [i64; 3])> {
    if index == 0 {
        return None;
    }
    let inner = clipmap.level(index as u32 - 1)?.aabb();
    let size = level.brick_size();
    let origin = level.origin();
    let axis = |min: f64, max: f64, origin: f64| {
        let lo = ((min - origin) / size - 1e-9).ceil() as i64;
        let hi = (((max - origin) / size) - 1.0 + 1e-9).floor() as i64;
        (lo, hi)
    };
    let (lx, hx) = axis(inner.min.x, inner.max.x, origin.x);
    let (ly, hy) = axis(inner.min.y, inner.max.y, origin.y);
    let (lz, hz) = axis(inner.min.z, inner.max.z, origin.z);
    if hx < lx || hy < ly || hz < lz {
        return None;
    }
    Some(([lx, ly, lz], [hx, hy, hz]))
}
