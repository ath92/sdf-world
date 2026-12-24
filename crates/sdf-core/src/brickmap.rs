//! CPU-side brickmap planning for the Phase 4 sparse renderer.
//!
//! This module deliberately has no GPU types. It owns conservative brick
//! selection, compact slot allocation, per-brick pruned tapes, and the fixed 4³
//! AABB tree that the WGSL bake/trace shaders consume.
//!
//! # The pruning contract
//!
//! A brick stores an 8³ R8 field, but the tracer does not stay inside the brick:
//! when the stored field under-resolves a grazing surface it scans the exact tape
//! up to [`TRACE_SCAN_H`] voxels outside the brick on either side. Every pruned
//! tape must therefore be **value-exact over the brick's pruning domain**
//!
//! ```text
//! E = brick_aabb.expand(PRUNE_MARGIN_H * h)
//! ```
//!
//! which is the trace scan window plus a voxel of slack for f32 drift. Value
//! exactness is stronger than the sign preservation the tracer strictly needs,
//! and it is what lets the same tape drive the **bake**: the 8³ lattice samples
//! are then bit-identical to the global tape's, so pruned bake is not a
//! different field.
//!
//! Pruning only ever removes a `min`/`max` operand that can never be selected
//! over `E` (interval dominance). It never removes an operand merely because it
//! is positive, which was the mistake that broke smooth blends and hard
//! differences in earlier attempts.

use std::collections::HashMap;

use std::time::Duration;

use crate::platform::Clock;

use crate::atlas::SlotAllocator;
use crate::error::CompileError;
use crate::interval::Interval;
use crate::math::{Aabb, Transform, Vec3};
use crate::ops::{smooth_max, smooth_min};
use crate::scene::Node;
use crate::tape::{Tape, compile};

/// Marker used by the GPU brick map for an empty top-level cell.
pub const EMPTY_SLOT: u32 = u32::MAX;
/// Phase 4 supports a single 64³ brick grid / 448³ effective cascade.
pub const BRICK_GRID: u32 = 64;
/// A brick stores 8³ samples.
pub const BRICK_SAMPLES: u32 = 8;
/// A brick covers 7³ cells; boundary samples are duplicated.
pub const BRICK_CELLS: u32 = 7;
/// Fixed tree branching: 4³ children per node.
pub const TREE_BRANCH: u32 = 4;
/// Number of internal nodes in the fixed tree (root + 64 + 4096).
pub const TREE_NODE_COUNT: usize = 1 + 64 + 4096;
/// Leaf flag used by the GPU tree traversal.
pub const NODE_LEAF: u32 = 1;

/// How far the tracer scans outside a brick for a surface the R8 field missed,
/// in voxel (`h`) units.
///
/// [`crate::brickmap_trace`]-style WGSL uses this value through
/// `TraceParams::step_scale.y`; changing it here without changing the shader
/// would break the pruning contract. `tests/brickmap_contract.rs` pins the two
/// together.
pub const TRACE_SCAN_H: f64 = 4.0;

/// Pruning margin in `h` units: the trace scan window plus one voxel of slack so
/// f32 shader evaluation cannot leave the proven domain.
pub const PRUNE_MARGIN_H: f64 = TRACE_SCAN_H + 1.0;

/// Slack on the planner's zero test, in voxels.
///
/// A surface that lies exactly on a brick face must keep the brick on the solid
/// side. Interval arithmetic can put that brick's upper bound a few ULPs below
/// zero, which drops it; the brick on the air side then stores an all-positive
/// R8 field and the tracer sees a one-brick hole. A thousandth of a voxel is
/// far larger than the rounding error and only ever adds bricks that touch a
/// surface within that slack.
const ZERO_MARGIN_H: f64 = 1e-3;

/// Cap on the deduplicated pruned-tape corpus, in instructions.
///
/// Each instruction is 20 bytes on the GPU, so this is a ~120 MiB ceiling on the
/// per-brick tape buffers. Scenes whose bricks each need a *different* long tape
/// (long smooth-blend chains, where every brick keeps a different operand
/// window) would otherwise grow the corpus without bound. When a scene exceeds
/// the budget the whole scene falls back to one global tape: correct, just less
/// pruned. `BrickPlan::tape_budget_exceeded` records that this happened.
pub const MAX_TAPE_INSTRUCTIONS: usize = 6 * 1024 * 1024;

/// Where one brickmap grid lives in the world.
///
/// The grid is cubic: `cells`³ bricks, each `brick_size` metres on a side, with
/// brick `(0, 0, 0)`'s minimum corner at `origin`. The single-cascade planner
/// used to carry these three numbers as loose fields seeded from the scene AABB;
/// naming them makes the grid an argument rather than an ambient constant, which
/// is what a clipmap level needs.
///
/// `cells` is still restricted to [`BRICK_GRID`]: the fixed 4³ tree layout, the
/// atlas slicing, and the WGSL traversal all assume 64³. Lifting that is Phase 6
/// work (generic tree build plus a level-count-aware shader).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrickmapDomain {
    origin: Vec3,
    cells: u32,
    brick_size: f64,
}

impl BrickmapDomain {
    /// A domain of `cells`³ bricks of `brick_size` metres.
    pub fn new(origin: Vec3, cells: u32, brick_size: f64) -> Result<Self, BrickmapError> {
        if cells != BRICK_GRID {
            return Err(BrickmapError::UnsupportedGrid(cells));
        }
        if !origin.is_finite() {
            return Err(BrickmapError::InvalidDomain("origin is not finite"));
        }
        if !(brick_size.is_finite() && brick_size > 0.0) {
            return Err(BrickmapError::InvalidDomain("brick size is not finite"));
        }
        Ok(Self {
            origin,
            cells,
            brick_size,
        })
    }

    /// Fit a cubic domain around `bounds`, the way the single-cascade planner
    /// always has: 5% padding on the largest axis, centred on the bounds.
    pub fn from_bounds(bounds: &Aabb, cells: u32) -> Result<Self, BrickmapError> {
        if bounds.is_empty() {
            return Err(BrickmapError::EmptySceneBounds);
        }
        if !bounds.is_finite() {
            return Err(BrickmapError::InfiniteSceneBounds);
        }
        let side = bounds.size().max_element() * 1.05;
        if !(side.is_finite() && side > 0.0) {
            return Err(BrickmapError::EmptySceneBounds);
        }
        Self::new(
            bounds.center() - Vec3::splat(side * 0.5),
            cells,
            side / f64::from(cells),
        )
    }

    pub fn origin(&self) -> Vec3 {
        self.origin
    }

    pub fn cells(&self) -> u32 {
        self.cells
    }

    pub fn brick_size(&self) -> f64 {
        self.brick_size
    }

    /// World-space side of the whole domain (`cells * brick_size`).
    pub fn side(&self) -> f64 {
        f64::from(self.cells) * self.brick_size
    }

    /// Voxel size inside a brick.
    pub fn h(&self) -> f64 {
        self.brick_size / f64::from(BRICK_CELLS)
    }

    /// Number of bricks in the domain.
    pub fn capacity(&self) -> usize {
        (self.cells as usize).pow(3)
    }

    /// The whole domain box.
    pub fn aabb(&self) -> Aabb {
        Aabb::new(self.origin, self.origin + Vec3::splat(self.side()))
    }

    pub fn contains_point(&self, point: Vec3) -> bool {
        self.aabb().contains(point)
    }

    /// Brick coordinates of a linear cell index.
    pub fn coords(&self, cell: u32) -> (u32, u32, u32) {
        let g = self.cells;
        (cell % g, (cell / g) % g, cell / (g * g))
    }

    /// Linear cell index of brick coordinates.
    pub fn index(&self, x: u32, y: u32, z: u32) -> u32 {
        x + self.cells * (y + self.cells * z)
    }

    pub fn brick_origin(&self, cell: u32) -> Vec3 {
        let (x, y, z) = self.coords(cell);
        self.origin + Vec3::new(x as f64, y as f64, z as f64) * self.brick_size
    }

    pub fn brick_aabb(&self, cell: u32) -> Aabb {
        let origin = self.brick_origin(cell);
        Aabb::new(origin, origin + Vec3::splat(self.brick_size))
    }

    /// Snap a world position to the nearest domain origin, keeping the grid
    /// axis-aligned. Camera-following levels move their origin in whole bricks
    /// so that bricks already baked stay valid.
    pub fn snap_origin(&self, focus: Vec3) -> Vec3 {
        let half = Vec3::splat(self.side() * 0.5);
        let min = focus - half;
        Vec3::new(
            (min.x / self.brick_size).round() * self.brick_size,
            (min.y / self.brick_size).round() * self.brick_size,
            (min.z / self.brick_size).round() * self.brick_size,
        )
    }
}

/// A conservative brickmap plan with compact slot allocation.
#[derive(Clone, Debug)]
pub struct BrickPlan {
    pub domain: BrickmapDomain,
    /// Cell index -> slot, EMPTY_SLOT, or UNRESOLVED_SLOT for a deferred clipmap level.
    pub cells: Vec<u32>,
    /// slot -> cell index.
    pub brick_cells: Vec<u32>,
    /// Number of cells whose interval encloses zero (equal to `slots()`).
    pub candidate_count: usize,
    /// True when the per-brick tape corpus exceeded [`MAX_TAPE_INSTRUCTIONS`] and
    /// the scene fell back to a single global tape.
    pub tape_budget_exceeded: bool,
}

impl BrickPlan {
    pub fn capacity(&self) -> usize {
        self.domain.capacity()
    }

    pub fn slots(&self) -> usize {
        self.brick_cells.len()
    }

    /// Number of bricks per axis (== `domain.cells()`).
    pub fn grid(&self) -> u32 {
        self.domain.cells()
    }

    /// Minimum corner of brick `(0, 0, 0)`.
    pub fn grid_min(&self) -> Vec3 {
        self.domain.origin()
    }

    /// World-space side of the whole grid.
    pub fn side(&self) -> f64 {
        self.domain.side()
    }

    /// World-space size of one top-level cell (7h).
    pub fn brick_size(&self) -> f64 {
        self.domain.brick_size()
    }

    pub fn h(&self) -> f64 {
        self.domain.h()
    }

    pub fn cell_coords(&self, cell: u32) -> (u32, u32, u32) {
        self.domain.coords(cell)
    }

    pub fn cell_origin(&self, cell: u32) -> Vec3 {
        self.domain.brick_origin(cell)
    }

    pub fn brick_aabb(&self, cell: u32) -> Aabb {
        self.domain.brick_aabb(cell)
    }

    /// World-space pruning margin (`PRUNE_MARGIN_H` voxels).
    pub fn margin(&self) -> f64 {
        self.h() * PRUNE_MARGIN_H
    }

    /// The domain over which a brick's pruned tape must equal the global tape.
    pub fn prune_domain(&self, cell: u32) -> Aabb {
        self.brick_aabb(cell).expand(self.margin())
    }
}

/// One node in the fixed 4³ tree.
#[derive(Clone, Copy, Debug)]
pub struct BrickTreeNode {
    pub aabb: Aabb,
    /// First child node index for internal nodes; base cell index for leaves.
    pub first_child: u32,
    pub flags: u32,
    /// 64-bit leaf occupancy mask, bit = lx + 4*ly + 16*lz.
    pub cell_mask: u64,
}

/// Fixed 4³ tree over the 64³ brick grid.
#[derive(Clone, Debug)]
pub struct BrickTree {
    pub nodes: Vec<BrickTreeNode>,
}

impl BrickTree {
    pub fn root(&self) -> &BrickTreeNode {
        &self.nodes[0]
    }
}

/// Errors that can stop a brickmap build before GPU work starts.
#[derive(Clone, Debug, PartialEq)]
pub enum BrickmapError {
    UnsupportedGrid(u32),
    InvalidDomain(&'static str),
    /// The atlas cannot hold the bricks this build needs. Nothing is claimed
    /// when this is returned, so the caller can free something and retry.
    AtlasFull {
        bricks: usize,
        capacity: usize,
    },
    /// A full build assigns slots densely from zero. The pool was holding
    /// other bricks, so it could not; nothing was claimed and the pool is
    /// unchanged. Shared, sparse placement arrives with the clipmap.
    AtlasNotFresh,
    EmptySceneBounds,
    InfiniteSceneBounds,
    CapacityExceeded {
        candidates: usize,
        capacity: usize,
    },
    Compile(CompileError),
}

impl std::fmt::Display for BrickmapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedGrid(grid) => {
                write!(
                    f,
                    "brickmap cells must be {BRICK_GRID}, got {grid}; other grid sizes need the \
                     generic tree that Phase 6 adds with the clipmap stack"
                )
            }
            Self::InvalidDomain(reason) => write!(f, "invalid brickmap domain: {reason}"),
            Self::AtlasFull { bricks, capacity } => write!(
                f,
                "atlas is full: the build needs {bricks} brick slots, the atlas has {capacity}"
            ),
            Self::AtlasNotFresh => write!(
                f,
                "atlas pool could not provide a dense slot range: a full build assigns slots \
                 from zero, so retire and reclaim every slot first"
            ),
            Self::EmptySceneBounds => write!(f, "scene has empty bake bounds"),
            Self::InfiniteSceneBounds => write!(f, "scene has infinite bake bounds"),
            Self::CapacityExceeded {
                candidates,
                capacity,
            } => write!(
                f,
                "brick candidate count {candidates} exceeds atlas capacity {capacity}"
            ),
            Self::Compile(e) => write!(f, "tape compilation failed: {e}"),
        }
    }
}

impl std::error::Error for BrickmapError {}

impl From<CompileError> for BrickmapError {
    fn from(error: CompileError) -> Self {
        Self::Compile(error)
    }
}

/// Deduplicated per-brick pruned tapes.
///
/// The tape is stored once per unique pruned CSG tree; `brick_tapes` maps a brick
/// slot to that tape index.
#[derive(Clone, Debug, Default)]
pub struct DeduplicatedPrunedTapes {
    pub tapes: Vec<Tape>,
    pub brick_tapes: Vec<u32>,
    pub total_instructions: usize,
}

impl DeduplicatedPrunedTapes {
    pub fn unique_tapes(&self) -> usize {
        self.tapes.len()
    }

    pub fn tape_for_slot(&self, slot: u32) -> Option<&Tape> {
        let index = *self.brick_tapes.get(slot as usize)?;
        self.tapes.get(index as usize)
    }
}

/// Everything the GPU brickmap needs from the CPU side.
#[derive(Clone, Debug)]
pub struct BrickmapBuild {
    pub plan: BrickPlan,
    pub tree: BrickTree,
    pub tapes: DeduplicatedPrunedTapes,
}

/// Plan a brickmap and compile its per-brick pruned tapes.
///
/// The domain is fitted around the scene AABB with [`BRICK_GRID`]³ bricks, which
/// is what every existing caller wants. Use [`build_brickmap_in_domain`] to plan
/// a grid at a chosen origin and extent instead.
pub fn build_brickmap(scene: &Node, grid: u32) -> Result<BrickmapBuild, BrickmapError> {
    if grid != BRICK_GRID || !grid.is_power_of_two() {
        return Err(BrickmapError::UnsupportedGrid(grid));
    }
    let domain = BrickmapDomain::from_bounds(&scene.aabb(), grid)?;
    build_brickmap_in_domain(scene, domain)
}

/// Plan a brickmap inside an explicit domain and compile its pruned tapes.
///
/// Bricks whose interval does not enclose zero stay empty, so a domain much
/// larger than the geometry costs memory but no bake work.
pub fn build_brickmap_in_domain(
    scene: &Node,
    domain: BrickmapDomain,
) -> Result<BrickmapBuild, BrickmapError> {
    let mut planner = Planner::new(domain);
    let root = planner.intern_scene(scene)?;
    let mut cell_tapes = vec![EMPTY_SLOT; domain.capacity()];
    planner.descend(root, [0, 0, 0], domain.cells(), &mut cell_tapes)?;
    planner.finish(scene, domain, cell_tapes)
}

/// Build a brickmap together with the program that produced it.
///
/// Same result as [`build_brickmap_in_domain`], but the returned [`BrickProgram`]
/// has every ancestor prune cached, so dirty-brick updates start warm.
pub fn build_brickmap_with_program(
    scene: &Node,
    domain: BrickmapDomain,
) -> Result<(BrickmapBuild, BrickProgram<'_>), BrickmapError> {
    let mut program = BrickProgram::new(scene, domain)?;
    let build = program.plan()?;
    Ok((build, program))
}

/// [`build_brickmap_in_domain`] into an explicit atlas pool.
///
/// The pool gates capacity and records occupancy; the plan's slot indices stay
/// dense from zero, which is what the GPU buffers are sized from. On
/// [`BrickmapError::AtlasFull`] nothing is claimed, and on
/// [`BrickmapError::AtlasNotFresh`] the claim is handed back.
pub fn build_brickmap_in_atlas(
    scene: &Node,
    domain: BrickmapDomain,
    atlas: &mut SlotAllocator,
) -> Result<BrickmapBuild, BrickmapError> {
    let build = build_brickmap_in_domain(scene, domain)?;
    claim_slots(atlas, build.plan.slots())?;
    Ok(build)
}

/// [`plan_bricks_in_atlas`]'s building counterpart without tape compilation.
pub fn plan_bricks_in_atlas(
    scene: &Node,
    domain: BrickmapDomain,
    atlas: &mut SlotAllocator,
) -> Result<(BrickPlan, BrickTree, usize), BrickmapError> {
    let (plan, tree, unique) = plan_bricks_in_domain(scene, domain)?;
    claim_slots(atlas, plan.slots())?;
    Ok((plan, tree, unique))
}

fn claim_slots(atlas: &mut SlotAllocator, bricks: usize) -> Result<(), BrickmapError> {
    let capacity = atlas.capacity();
    let slots = atlas
        .allocate_many(bricks)
        .map_err(|_| BrickmapError::AtlasFull { bricks, capacity })?;
    // The plan's slots index GPU buffers, so they must be `0..bricks`. A pool
    // holding other levels' bricks cannot provide that; hand the claim back
    // rather than returning a plan the renderer would mis-address.
    if slots
        .iter()
        .enumerate()
        .any(|(index, slot)| *slot as usize != index)
    {
        for slot in slots {
            let _ = atlas.free(slot);
        }
        return Err(BrickmapError::AtlasNotFresh);
    }
    Ok(())
}

impl Planner {
    /// Assemble the plan, tree, and deduplicated pruned tapes.
    fn finish(
        self,
        scene: &Node,
        domain: BrickmapDomain,
        cell_tapes: Vec<u32>,
    ) -> Result<BrickmapBuild, BrickmapError> {
        let candidate_count = cell_tapes
            .iter()
            .filter(|index| **index != EMPTY_SLOT)
            .count();
        let capacity = domain.capacity();
        if candidate_count > capacity {
            return Err(BrickmapError::CapacityExceeded {
                candidates: candidate_count,
                capacity,
            });
        }

        let mut cells = vec![EMPTY_SLOT; capacity];
        let mut brick_cells = Vec::with_capacity(candidate_count);
        let mut brick_tapes = Vec::with_capacity(candidate_count);
        for (cell, tape_index) in cell_tapes.iter().enumerate() {
            if *tape_index == EMPTY_SLOT {
                continue;
            }
            let slot = brick_cells.len() as u32;
            cells[cell] = slot;
            brick_cells.push(cell as u32);
            brick_tapes.push(*tape_index);
        }

        let total_instructions: usize = self.tapes.iter().map(Tape::instruction_count).sum();
        let tape_budget_exceeded = total_instructions > MAX_TAPE_INSTRUCTIONS;
        let mut plan = BrickPlan {
            domain,
            cells,
            brick_cells,
            candidate_count,
            tape_budget_exceeded,
        };
        let mut tapes = DeduplicatedPrunedTapes {
            tapes: self.tapes,
            brick_tapes,
            total_instructions,
        };
        if tape_budget_exceeded {
            // One global tape for every brick. Correct by construction (nothing is
            // pruned), and bounded in memory.
            let global = compile(scene)?;
            plan.tape_budget_exceeded = true;
            tapes.total_instructions = global.instruction_count();
            tapes.tapes = vec![global];
            tapes.brick_tapes = vec![0; plan.slots()];
        }
        let tree = build_tree(&plan);
        Ok(BrickmapBuild { plan, tree, tapes })
    }
}

/// Plan only the brick layout and the pruned *nodes*, skipping tape compilation.
///
/// Returns the number of distinct pruned nodes; the tapes are not built.
pub fn plan_bricks_only(
    scene: &Node,
    grid: u32,
) -> Result<(BrickPlan, BrickTree, usize), BrickmapError> {
    if grid != BRICK_GRID || !grid.is_power_of_two() {
        return Err(BrickmapError::UnsupportedGrid(grid));
    }
    let domain = BrickmapDomain::from_bounds(&scene.aabb(), grid)?;
    plan_bricks_in_domain(scene, domain)
}

/// [`plan_bricks_only`] inside an explicit domain.
pub fn plan_bricks_in_domain(
    scene: &Node,
    domain: BrickmapDomain,
) -> Result<(BrickPlan, BrickTree, usize), BrickmapError> {
    let mut planner = Planner::new(domain);
    planner.compile_tapes = false;
    let root = planner.intern_scene(scene)?;
    let mut cell_tapes = vec![EMPTY_SLOT; domain.capacity()];
    planner.descend(root, [0, 0, 0], domain.cells(), &mut cell_tapes)?;

    // Distinct pruned nodes are what would each need a tape.
    let mut pruned: Vec<u32> = cell_tapes
        .iter()
        .copied()
        .filter(|index| *index != EMPTY_SLOT)
        .collect();
    pruned.sort_unstable();
    pruned.dedup();
    let unique = pruned.len();

    let build = planner.finish(scene, domain, cell_tapes)?;
    Ok((build.plan, build.tree, unique))
}

/// Which of `cells` contain a surface, using the same interval descent as a
/// full plan.
///
/// A full plan walks every cell of the domain. This walks only the octant path
/// for each requested cell and stops as soon as an ancestor block cannot touch
/// zero, so a streaming update can plan one edge band instead of a whole level.
/// The answer is identical to reading the same cells out of
/// [`plan_bricks_in_domain`]'s plan, which is what the clipmap streamer relies
/// on when it reuses baked bricks across a recenter.
pub fn plan_cells_in_domain(
    scene: &Node,
    domain: BrickmapDomain,
    cells: &[u32],
) -> Result<Vec<bool>, BrickmapError> {
    let mut planner = CellPlanner::new(scene, domain)?;
    planner.occupied(cells)
}

/// A lowered scene that answers per-cell occupancy queries.
///
/// Interning the scene is the expensive part of planning; a streaming update
/// asks the same level about a few hundred edge cells per frame. Keeping the
/// interned arena alive makes each cell one octant path instead of one full
/// scene lowering.
pub struct CellPlanner {
    // Opt in only for signed selection operands. The world planner skips both signs.
    interiors: Option<Vec<u32>>,
    band: [f64; 2],
    clock: Option<&'static dyn Clock>,
    planner: Planner,
    root: usize,
    domain: BrickmapDomain,
    /// World bounds of the lowered scene, for an empty-level early-out.
    scene_bounds: Aabb,
    /// Pruned subtree per `(node, block)`, keyed in **world** brick units so an
    /// entry survives the window shift that a recenter applies. Window-local
    /// keys would be invalidated by every 0.25 m move even though the world
    /// block and its prune are unchanged.
    cache: HashMap<WorldBlockKey, usize>,
    /// Leaves after the initial lowering, the baseline for arena compaction.
    base_leaves: usize,
    /// Scene rebinds since the last full rebuild.
    rebinds: u32,
}

/// Breakdown of box occupancy descent. A large rejection clears at least
/// 64 candidate cells inside the requested box, after clipping to its edges.
#[derive(Clone, Copy, Debug, Default)]
pub struct BoxOccupancyProfile {
    pub candidate_cells: u64,
    pub surviving_cells: u64,
    pub rejected_blocks: u64,
    pub large_rejected_blocks: u64,
    pub large_rejected_cells: u64,
    pub rejected_time: Duration,
    pub large_rejected_time: Duration,
    pub surviving_interval_time: Duration,
    pub prune_time: Duration,
}

/// An unfinished depth-first scan of one camera box, on one planner lattice.
pub(crate) struct BoxCursor {
    min: [u32; 3],
    max: [u32; 3],
    frontier: Vec<BoxNode>,
    remaining: usize,
}

struct BoxNode {
    parent: usize,
    min: [u32; 3],
    size: u32,
}

pub(crate) struct TargetCursor {
    targets: Vec<(u32, u32)>,
    frontier: Vec<(BoxNode, std::ops::Range<usize>)>,
    remaining: usize,
}

impl TargetCursor {
    pub(crate) fn remaining(&self) -> usize {
        self.remaining
    }

    fn push_children(
        &mut self,
        parent: usize,
        min: [u32; 3],
        size: u32,
        mut targets: std::ops::Range<usize>,
    ) {
        let half = size / 2;
        let base = morton_cell(min);
        for octant in (0..8).rev() {
            let start = base + octant * half.pow(3);
            let split = targets.start
                + self.targets[targets.clone()].partition_point(|&(key, _)| key < start);
            if split < targets.end {
                let child = std::array::from_fn(|axis| min[axis] + ((octant >> axis) & 1) * half);
                self.frontier.push((
                    BoxNode {
                        parent,
                        min: child,
                        size: half,
                    },
                    split..targets.end,
                ));
            }
            targets.end = split;
        }
    }
}

fn morton_cell(coord: [u32; 3]) -> u32 {
    let spread = |v: u32| {
        let v = (v | (v << 8)) & 0x0000_f00f;
        let v = (v | (v << 4)) & 0x000c_30c3;
        (v | (v << 2)) & 0x0024_9249
    };
    spread(coord[0]) | (spread(coord[1]) << 1) | (spread(coord[2]) << 2)
}

impl BoxCursor {
    pub(crate) fn remaining(&self) -> usize {
        self.remaining
    }

    pub(crate) fn pending_regions(&self) -> impl Iterator<Item = ([u32; 3], [u32; 3])> + '_ {
        self.frontier.iter().map(|node| {
            (
                std::array::from_fn(|axis| node.min[axis].max(self.min[axis])),
                std::array::from_fn(|axis| (node.min[axis] + node.size - 1).min(self.max[axis])),
            )
        })
    }

    fn push_children(&mut self, parent: usize, min: [u32; 3], size: u32) {
        let half = size / 2;
        // Reverse insertion to visit children in the same order as descend_box.
        for z in (0..2).rev() {
            for y in (0..2).rev() {
                for x in (0..2).rev() {
                    let child = [min[0] + x * half, min[1] + y * half, min[2] + z * half];
                    if (0..3).all(|axis| {
                        child[axis] <= self.max[axis] && child[axis] + half > self.min[axis]
                    }) {
                        self.frontier.push(BoxNode {
                            parent,
                            min: child,
                            size: half,
                        });
                    }
                }
            }
        }
    }
}

impl std::ops::AddAssign for BoxOccupancyProfile {
    fn add_assign(&mut self, rhs: Self) {
        self.candidate_cells += rhs.candidate_cells;
        self.surviving_cells += rhs.surviving_cells;
        self.rejected_blocks += rhs.rejected_blocks;
        self.large_rejected_blocks += rhs.large_rejected_blocks;
        self.large_rejected_cells += rhs.large_rejected_cells;
        self.rejected_time += rhs.rejected_time;
        self.large_rejected_time += rhs.large_rejected_time;
        self.surviving_interval_time += rhs.surviving_interval_time;
        self.prune_time += rhs.prune_time;
    }
}

/// What a scene rebind did, for the planner-reuse counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RebindStats {
    /// True when the arena grew past its bound and was rebuilt from scratch.
    pub rebuilt: bool,
    /// Tapes compiled during this rebind.
    pub tape_compiles: u64,
    /// Leaves interned after the rebind.
    pub leaves: usize,
}

/// Arena growth allowed before a rebind rebuilds the planner from scratch.
const MAX_ARENA_GROWTH: usize = 4096;
/// Rebinds allowed before a rebuild, even if the arena stayed small.
const MAX_PLANNER_REBINDS: u32 = 2048;

/// World-space identity of a pruned block, including its pruning margin.
///
/// A clipmap level's origin is snapped to whole bricks, so the same world block
/// has the same key in every window; only its window-local cell index changes.
/// Exact bounds also distinguish domains with origins off the brick lattice.
type WorldBlockKey = (usize, u64, IntervalBoxKey);

impl CellPlanner {
    pub fn new(scene: &Node, domain: BrickmapDomain) -> Result<Self, BrickmapError> {
        if domain.cells() != BRICK_GRID {
            return Err(BrickmapError::UnsupportedGrid(domain.cells()));
        }
        let mut planner = Planner::new(domain);
        let root = planner.intern_scene(scene)?;
        let base_leaves = planner.leaves.len();
        Ok(Self {
            clock: None,
            planner,
            root,
            domain,
            scene_bounds: scene.aabb(),
            interiors: None,
            band: [0.; 2],
            cache: HashMap::new(),
            base_leaves,
            rebinds: 0,
        })
    }

    /// Provide a host clock for occupancy profiling.
    pub fn with_clock(mut self, clock: Option<&'static dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Re-lower a revised scene into the existing arena.
    ///
    /// Interning is hash-consed and ids are append-only, so every unchanged
    /// subtree keeps its node id and its world-keyed prune entry. Only the
    /// changed leaves and their ancestors are new. The arena grows by a few
    /// nodes per revision, so [`MAX_ARENA_GROWTH`] and [`MAX_PLANNER_REBINDS`]
    /// bound it; a rebuild starts from a clean arena and cache.
    ///
    /// This is the Milestone C planner reuse path: a parameter-only movement
    /// does not recompile the static world's tapes or descend it again.
    pub fn rebind_scene(&mut self, scene: &Node) -> Result<RebindStats, BrickmapError> {
        // Preview fields share potentially large lattice snapshots. Keep
        // their lifetime tied to the bound revision, not the arena's LRU.
        if self.planner.has_deformation
            || self.planner.leaves.len() > self.base_leaves + MAX_ARENA_GROWTH
            || self.rebinds >= MAX_PLANNER_REBINDS
        {
            let domain = self.domain;
            *self = Self::new(scene, domain)?.with_clock(self.clock);
            return Ok(RebindStats {
                rebuilt: true,
                tape_compiles: 0,
                leaves: self.planner.leaves.len(),
            });
        }
        let before = self.planner.tape_compiles;
        self.root = self.planner.intern_scene(scene)?;
        self.scene_bounds = scene.aabb();
        self.rebinds += 1;
        Ok(RebindStats {
            rebuilt: false,
            tape_compiles: self.planner.tape_compiles - before,
            leaves: self.planner.leaves.len(),
        })
    }

    /// Leaves in the interned arena, for memory reporting and tests.
    pub fn arena_leaves(&self) -> usize {
        self.planner.leaves.len()
    }

    /// Tapes compiled over the planner's lifetime.
    pub fn tape_compiles(&self) -> u64 {
        self.planner.tape_compiles
    }

    /// Move this planner to a new window without re-lowering the scene.
    ///
    /// The interned CSG arena is independent of the grid origin; only the
    /// block coordinates change. The prune cache is world-keyed, so it stays
    /// valid across the move. This is what makes a recenter cost one box
    /// descent instead of a full `CellPlanner::new` (4.2 ms on the 2 km world).
    pub fn reseat(&mut self, domain: BrickmapDomain) -> Result<(), BrickmapError> {
        if domain.cells() != BRICK_GRID {
            return Err(BrickmapError::UnsupportedGrid(domain.cells()));
        }
        if self.domain == domain {
            return Ok(());
        }
        self.planner.grid_domain = domain;
        self.domain = domain;
        // The interval memo is keyed by node and invalidated by its own domain
        // check, so it needs no reset here.
        if self.cache.len() > 1 << 20 {
            // A long flight can visit far more world blocks than a static build.
            // Drop the oldest-by-insertion entries wholesale rather than grow
            // without bound; the arena itself deduplicates pruned structures.
            self.cache.clear();
        }
        Ok(())
    }

    pub fn domain(&self) -> BrickmapDomain {
        self.domain
    }

    /// Plan every occupied brick of the current window, without building the
    /// fixed `BrickTree` or the deduplicated-tape table that only the
    /// single-cascade renderer consumes.
    ///
    /// This is the clipmap's full-build path: one interned scene serves every
    /// level (each level only re-seats the grid), and the box descent prunes
    /// empty blocks exactly as the incremental path does.
    pub fn plan_all(&mut self) -> Result<BrickPlan, BrickmapError> {
        let capacity = self.domain.capacity();
        if !self.scene_bounds.intersects(&self.domain.aabb()) {
            return Ok(BrickPlan {
                domain: self.domain,
                cells: vec![EMPTY_SLOT; capacity],
                brick_cells: Vec::new(),
                candidate_count: 0,
                tape_budget_exceeded: false,
            });
        }
        let high = self.domain.cells() - 1;
        let occupied = self.occupied_in_box([0, 0, 0], [high, high, high])?;
        let mut cells = vec![EMPTY_SLOT; capacity];
        let mut brick_cells = Vec::with_capacity(occupied.len());
        for cell in occupied {
            let slot = brick_cells.len() as u32;
            cells[cell as usize] = slot;
            brick_cells.push(cell);
        }
        let candidate_count = brick_cells.len();
        Ok(BrickPlan {
            domain: self.domain,
            cells,
            brick_cells,
            candidate_count,
            tape_budget_exceeded: false,
        })
    }

    /// Which of `cells` contain a surface, in the same order.
    pub fn occupied(&mut self, cells: &[u32]) -> Result<Vec<bool>, BrickmapError> {
        let mut cursor = self.start_target_cursor(cells)?;
        let occupied: std::collections::HashSet<_> = self
            .advance_target_cursor(&mut cursor, usize::MAX)?
            .into_iter()
            .filter_map(|(cell, occupied)| occupied.then_some(cell))
            .collect();
        Ok(cells.iter().map(|cell| occupied.contains(cell)).collect())
    }

    pub(crate) fn start_target_cursor(&self, cells: &[u32]) -> Result<TargetCursor, BrickmapError> {
        if cells
            .iter()
            .any(|cell| *cell as usize >= self.domain.capacity())
        {
            return Err(BrickmapError::InvalidDomain(
                "cell index is outside the domain",
            ));
        }
        // Morton order makes every octant a contiguous range of targets.
        // Keep the ranges in a frontier so a deadline can pause the shared
        // descent without repeating any ancestor work.
        let mut targets: Vec<_> = cells
            .iter()
            .map(|&cell| {
                let (x, y, z) = self.domain.coords(cell);
                (morton_cell([x, y, z]), cell)
            })
            .collect();
        targets.sort_unstable();
        let mut cursor = TargetCursor {
            targets,
            frontier: Vec::new(),
            remaining: cells.len(),
        };
        cursor.push_children(self.root, [0; 3], self.domain.cells(), 0..cells.len());
        Ok(cursor)
    }

    pub(crate) fn advance_target_cursor(
        &mut self,
        cursor: &mut TargetCursor,
        checks: usize,
    ) -> Result<Vec<(u32, bool)>, BrickmapError> {
        self.planner.cache_leaf_intervals = self.planner.leaves.len() <= 4096;
        let result = self.advance_target_cursor_inner(cursor, checks);
        self.planner.cache_leaf_intervals = false;
        result
    }

    fn advance_target_cursor_inner(
        &mut self,
        cursor: &mut TargetCursor,
        checks: usize,
    ) -> Result<Vec<(u32, bool)>, BrickmapError> {
        let mut resolved = Vec::new();
        for _ in 0..checks {
            let Some((node, targets)) = cursor.frontier.pop() else {
                break;
            };
            match self.classify_box_child::<false>(
                node.parent,
                node.min,
                node.size,
                node.min,
                node.min,
                &mut BoxOccupancyProfile::default(),
            )? {
                Some(root) if node.size > 1 => {
                    cursor.push_children(root, node.min, node.size, targets)
                }
                result => {
                    cursor.remaining -= targets.len();
                    resolved.extend(
                        cursor.targets[targets]
                            .iter()
                            .map(|&(_, cell)| (cell, result.is_some())),
                    );
                }
            }
        }
        debug_assert_eq!(cursor.frontier.is_empty(), cursor.remaining == 0);
        Ok(resolved)
    }

    /// Every occupied cell in the inclusive cell box `[min, max]`, found by
    /// descending the scene octree over the box instead of querying each cell.
    ///
    /// This is the band-shaped counterpart to [`Self::occupied`]. A clipmap
    /// window shift enters through one to three thin slabs; a hierarchical
    /// descent prunes an empty part of a slab with one interval test, while the
    /// per-cell path has to visit every cell in it. The returned cell indices
    /// are in the planner's current window coordinates.
    pub fn occupied_in_box(
        &mut self,
        min: [u32; 3],
        max: [u32; 3],
    ) -> Result<Vec<u32>, BrickmapError> {
        self.occupied_in_box_with_profile(min, max, None)
    }

    /// Return the surface candidates and the proven solid cells. Exterior
    /// blocks cost nothing and negative blocks require no per-cell SDF test.
    pub fn signed_cells_in_box(
        &mut self,
        min: [u32; 3],
        max: [u32; 3],
    ) -> Result<(Vec<u32>, Vec<u32>), BrickmapError> {
        self.signed_band_in_box(min, max, [0.; 2])
    }

    /// Retain the requested distance interval, plus signs on either side.
    /// A zero-width interval gives the usual surface-only occupancy.
    pub fn signed_band_in_box(
        &mut self,
        min: [u32; 3],
        max: [u32; 3],
        band: [f64; 2],
    ) -> Result<(Vec<u32>, Vec<u32>), BrickmapError> {
        if !band.iter().all(|v| v.is_finite()) || band[0] > 0. || band[1] < 0. {
            return Err(BrickmapError::InvalidDomain(
                "distance band must contain zero",
            ));
        }
        self.interiors = Some(Vec::new());
        self.band = band;
        let surface = self.occupied_in_box(min, max);
        self.band = [0.; 2];
        let interior = self.interiors.take().unwrap();
        Ok((surface?, interior))
    }

    pub fn occupied_in_box_with_profile(
        &mut self,
        min: [u32; 3],
        max: [u32; 3],
        profile: Option<&mut BoxOccupancyProfile>,
    ) -> Result<Vec<u32>, BrickmapError> {
        if min.iter().zip(max.iter()).any(|(lo, hi)| lo > hi) {
            return Err(BrickmapError::InvalidDomain("empty cell box"));
        }
        if min
            .iter()
            .chain(max.iter())
            .any(|value| *value >= self.domain.cells())
        {
            return Err(BrickmapError::InvalidDomain(
                "cell box is outside the domain",
            ));
        }
        let mut out = Vec::new();
        let size = self.domain.cells();
        if let Some(profile) = profile {
            self.descend_box::<true>(self.root, [0, 0, 0], size, min, max, &mut out, profile)?;
            profile.candidate_cells += (0..3)
                .map(|axis| u64::from(max[axis] - min[axis] + 1))
                .product::<u64>();
            profile.surviving_cells += out.len() as u64;
        } else {
            self.descend_box::<false>(
                self.root,
                [0, 0, 0],
                size,
                min,
                max,
                &mut out,
                &mut BoxOccupancyProfile::default(),
            )?;
        }
        Ok(out)
    }

    pub(crate) fn start_box_cursor(&self, min: [u32; 3], max: [u32; 3]) -> BoxCursor {
        let mut cursor = BoxCursor {
            min,
            max,
            frontier: Vec::new(),
            remaining: (0..3)
                .map(|axis| (max[axis] - min[axis] + 1) as usize)
                .product(),
        };
        cursor.push_children(self.root, [0; 3], self.domain.cells());
        cursor
    }

    pub(crate) fn advance_box_cursor(
        &mut self,
        cursor: &mut BoxCursor,
        work: &mut usize,
        profile: Option<&mut BoxOccupancyProfile>,
    ) -> Result<Vec<u32>, BrickmapError> {
        if let Some(profile) = profile {
            self.advance_box_cursor_inner::<true>(cursor, work, profile)
        } else {
            self.advance_box_cursor_inner::<false>(
                cursor,
                work,
                &mut BoxOccupancyProfile::default(),
            )
        }
    }

    fn advance_box_cursor_inner<const PROFILE: bool>(
        &mut self,
        cursor: &mut BoxCursor,
        work: &mut usize,
        profile: &mut BoxOccupancyProfile,
    ) -> Result<Vec<u32>, BrickmapError> {
        let before = cursor.remaining;
        let mut occupied = Vec::new();
        while *work > 0 {
            let Some(node) = cursor.frontier.pop() else {
                break;
            };
            *work -= 1;
            let pruned = self.classify_box_child::<PROFILE>(
                node.parent,
                node.min,
                node.size,
                cursor.min,
                cursor.max,
                profile,
            )?;
            match pruned {
                Some(root) if node.size > 1 => cursor.push_children(root, node.min, node.size),
                Some(_) => {
                    occupied.push(self.domain.index(node.min[0], node.min[1], node.min[2]));
                    cursor.remaining -= 1;
                }
                None => {
                    cursor.remaining -= (0..3)
                        .map(|axis| {
                            let lo = node.min[axis].max(cursor.min[axis]);
                            let hi = (node.min[axis] + node.size).min(cursor.max[axis] + 1);
                            (hi - lo) as usize
                        })
                        .product::<usize>();
                }
            }
        }
        if PROFILE {
            profile.candidate_cells += (before - cursor.remaining) as u64;
            profile.surviving_cells += occupied.len() as u64;
        }
        debug_assert_eq!(cursor.frontier.is_empty(), cursor.remaining == 0);
        Ok(occupied)
    }

    #[allow(clippy::too_many_arguments)]
    fn descend_box<const PROFILE: bool>(
        &mut self,
        index: usize,
        block_min: [u32; 3],
        size: u32,
        target_min: [u32; 3],
        target_max: [u32; 3],
        out: &mut Vec<u32>,
        profile: &mut BoxOccupancyProfile,
    ) -> Result<(), BrickmapError> {
        for axis in 0..3 {
            if block_min[axis] > target_max[axis] || block_min[axis] + size <= target_min[axis] {
                return Ok(());
            }
        }
        if size == 1 {
            out.push(self.domain.index(block_min[0], block_min[1], block_min[2]));
            return Ok(());
        }

        let half = size / 2;
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let child = [
                        block_min[0] + dx * half,
                        block_min[1] + dy * half,
                        block_min[2] + dz * half,
                    ];
                    if (0..3).any(|axis| {
                        child[axis] > target_max[axis] || child[axis] + half <= target_min[axis]
                    }) {
                        continue;
                    }
                    if let Some(pruned) = self.classify_box_child::<PROFILE>(
                        index, child, half, target_min, target_max, profile,
                    )? {
                        self.descend_box::<PROFILE>(
                            pruned, child, half, target_min, target_max, out, profile,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    fn classify_box_child<const PROFILE: bool>(
        &mut self,
        index: usize,
        child: [u32; 3],
        half: u32,
        target_min: [u32; 3],
        target_max: [u32; 3],
        profile: &mut BoxOccupancyProfile,
    ) -> Result<Option<usize>, BrickmapError> {
        let h = self.domain.h();
        let margin = h * PRUNE_MARGIN_H;
        let brick_size = self.domain.brick_size();
        let clock = if PROFILE { self.clock } else { None };
        let started = clock.map(Clock::now);
        let block = self.planner.block_aabb(child, half);
        let key = (index, brick_size.to_bits(), interval_box_key(&block));
        if !PROFILE {
            if let Some(&pruned) = self.cache.get(&key) {
                return Ok(Some(pruned));
            }
        }
        let interval = self.planner.interval(index, &block)?;
        let survives = interval.lo <= self.band[1] + h * ZERO_MARGIN_H
            && interval.hi >= self.band[0] - h * ZERO_MARGIN_H;
        if PROFILE {
            let elapsed = clock
                .zip(started)
                .map_or(Duration::ZERO, |(clock, started)| {
                    clock.elapsed_since(started)
                });
            if survives {
                profile.surviving_interval_time += elapsed;
            } else {
                profile.rejected_blocks += 1;
                profile.rejected_time += elapsed;
                let cells = (0..3)
                    .map(|axis| {
                        let lo = child[axis].max(target_min[axis]);
                        let hi = (child[axis] + half).min(target_max[axis] + 1);
                        u64::from(hi - lo)
                    })
                    .product::<u64>();
                if cells >= 64 {
                    profile.large_rejected_blocks += 1;
                    profile.large_rejected_cells += cells;
                    profile.large_rejected_time += elapsed;
                }
            }
        }
        if !survives && interval.hi < 0. {
            if let Some(interior) = &mut self.interiors {
                let span = |i: usize| {
                    child[i].max(target_min[i])..(child[i] + half).min(target_max[i] + 1)
                };
                for z in span(2) {
                    for y in span(1) {
                        for x in span(0) {
                            interior.push(self.domain.index(x, y, z));
                        }
                    }
                }
            }
        }
        if !survives {
            return Ok(None);
        }
        // Occupancy callers only descend with the returned node for blocks
        // larger than one brick. At a leaf the interval already answered
        // their question. Avoid a second walk and interning an unused tree.
        if half == 1 {
            return Ok(Some(index));
        }
        let prune_started = clock.map(Clock::now);
        let pruned = match self.cache.get(&key) {
            Some(&pruned) => pruned,
            None => {
                let pruned = self.planner.prune(index, &block.expand(margin))?;
                // A cached block is assumed to touch zero by surface queries.
                // Never promote a band-only block to the shared cache.
                if self.band == [0.; 2] {
                    self.cache.insert(key, pruned);
                }
                pruned
            }
        };
        if let Some((clock, started)) = clock.zip(prune_started) {
            profile.prune_time += clock.elapsed_since(started);
        }
        Ok(Some(pruned))
    }
}

/// Plan a brickmap without keeping the pruned tapes.
///
/// This runs the same work as [`build_brickmap`]; it exists for structural tests
/// and callers that only need the slot layout.
pub fn plan_brickmap(scene: &Node, grid: u32) -> Result<(BrickPlan, BrickTree), BrickmapError> {
    build_brickmap(scene, grid).map(|build| (build.plan, build.tree))
}

/// A scene lowered once, pruned per brick on demand.
///
/// [`plan_bricks_in_domain`] lowers the scene and then walks every cell, which is
/// the right shape for a full build. A dirty-brick update wants the opposite:
/// pay the lowering cost once, then compile only the bricks that changed. This
/// keeps the lowered arena (and the leaf tapes interned with it) alive between
/// calls, so a cell costs one prune plus one tape compile.
///
/// [`tapes`](Self::tapes) also reports the corpus built so far, which is what a
/// renderer needs to upload.
pub struct BrickProgram<'a> {
    planner: Planner,
    root: usize,
    /// Pruned subtree per `(node, block)`, so an update reuses the ancestors a
    /// full build already computed. Without it, every brick re-prunes the whole
    /// scene at the top level: ~300 us instead of ~5 us.
    cache: HashMap<(u64, u64), usize>,
    _scene: &'a Node,
}

impl<'a> BrickProgram<'a> {
    /// Lower `scene` for bricks in `domain`. This is the fixed cost of an
    /// update, paid once.
    pub fn new(scene: &'a Node, domain: BrickmapDomain) -> Result<Self, BrickmapError> {
        let mut planner = Planner::new(domain);
        let root = planner.intern_scene(scene)?;
        Ok(Self {
            planner,
            root,
            cache: HashMap::new(),
            _scene: scene,
        })
    }

    /// Plan every brick, leaving the cache warm for later updates.
    ///
    /// [`plan_bricks_in_domain`] does the same work with a planner it then drops,
    /// so the first dirty update has to re-derive every ancestor prune. Keeping
    /// the program around means a subsequent update costs its own bricks and
    /// nothing else.
    pub fn plan(&mut self) -> Result<BrickmapBuild, BrickmapError> {
        let domain = self.planner.grid_domain;
        let mut cell_tapes = vec![EMPTY_SLOT; domain.capacity()];
        self.descend(self.root, [0, 0, 0], domain.cells(), &mut cell_tapes)?;
        self.assemble(domain, cell_tapes)
    }

    /// Assemble a build from a per-cell tape table, borrowing the corpus so the
    /// program stays usable.
    fn assemble(
        &mut self,
        domain: BrickmapDomain,
        cell_tapes: Vec<u32>,
    ) -> Result<BrickmapBuild, BrickmapError> {
        let candidate_count = cell_tapes
            .iter()
            .filter(|index| **index != EMPTY_SLOT)
            .count();
        let capacity = domain.capacity();
        if candidate_count > capacity {
            return Err(BrickmapError::CapacityExceeded {
                candidates: candidate_count,
                capacity,
            });
        }

        let mut cells = vec![EMPTY_SLOT; capacity];
        let mut brick_cells = Vec::with_capacity(candidate_count);
        let mut brick_tapes = Vec::with_capacity(candidate_count);
        for (cell, tape_index) in cell_tapes.iter().enumerate() {
            if *tape_index == EMPTY_SLOT {
                continue;
            }
            let slot = brick_cells.len() as u32;
            cells[cell] = slot;
            brick_cells.push(cell as u32);
            brick_tapes.push(*tape_index);
        }

        let total_instructions: usize =
            self.planner.tapes.iter().map(Tape::instruction_count).sum();
        let tape_budget_exceeded = total_instructions > MAX_TAPE_INSTRUCTIONS;
        let mut plan = BrickPlan {
            domain,
            cells,
            brick_cells,
            candidate_count,
            tape_budget_exceeded,
        };
        let mut tapes = DeduplicatedPrunedTapes {
            tapes: self.planner.tapes.clone(),
            brick_tapes,
            total_instructions,
        };
        if tape_budget_exceeded {
            let global = compile(self._scene)?;
            plan.tape_budget_exceeded = true;
            tapes.total_instructions = global.instruction_count();
            tapes.tapes = vec![global];
            tapes.brick_tapes = vec![0; plan.slots()];
        }
        let tree = build_tree(&plan);
        Ok(BrickmapBuild { plan, tree, tapes })
    }

    /// The domain the bricks are planned in.
    pub fn domain(&self) -> BrickmapDomain {
        self.planner.grid_domain
    }

    /// Compile the pruned tape for one brick.
    ///
    /// The tape is value-exact over the brick plus [`PRUNE_MARGIN_H`] voxels,
    /// the same window [`plan_bricks_in_domain`] gives every brick.
    ///
    /// This follows the octant path from the root, pruning one level at a time,
    /// rather than pruning the full tree at brick size. That is the difference
    /// between a few microseconds and a few hundred: pruning the whole tree per
    /// brick re-evaluates intervals for every edit.
    pub fn prune_cell(&mut self, cell: u32) -> Result<Tape, CompileError> {
        let index = self.prune_path(cell)?;
        let tape = self.planner.tape_of(index)?;
        Ok(self.planner.tapes[tape].clone())
    }

    /// `Planner::descend`, but every prune goes through the cache.
    fn descend(
        &mut self,
        index: usize,
        min: [u32; 3],
        size: u32,
        cell_tapes: &mut [u32],
    ) -> Result<(), CompileError> {
        let margin = self.planner.grid_domain.h() * PRUNE_MARGIN_H;
        if size == 1 {
            let domain = self.planner.block_aabb(min, 1).expand(margin);
            let pruned = self.prune_block(index, min, 1, &domain)?;
            let tape = self.planner.tape_of(pruned)?;
            let linear = self.planner.linear(min);
            cell_tapes[linear] = tape as u32;
            return Ok(());
        }

        let half = size / 2;
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let child = [min[0] + dx * half, min[1] + dy * half, min[2] + dz * half];
                    let block = self.planner.block_aabb(child, half);
                    let interval = self.planner.interval(index, &block)?;
                    if !interval_touches_zero(&interval, self.planner.grid_domain.h()) {
                        continue;
                    }
                    let domain = block.expand(margin);
                    let pruned = self.prune_block(index, child, half, &domain)?;
                    self.descend(pruned, child, half, cell_tapes)?;
                }
            }
        }
        Ok(())
    }

    /// Prune one block, reusing a previous answer for the same `(node, block)`.
    fn prune_block(
        &mut self,
        index: usize,
        min: [u32; 3],
        size: u32,
        domain: &Aabb,
    ) -> Result<usize, CompileError> {
        let key = (index as u64, block_key(size, min));
        if let Some(&pruned) = self.cache.get(&key) {
            return Ok(pruned);
        }
        let pruned = self.planner.prune(index, domain)?;
        self.cache.insert(key, pruned);
        Ok(pruned)
    }

    /// Walk the octant path for `cell`, pruning as it descends, and return the
    /// pruned node for that brick.
    fn prune_path(&mut self, cell: u32) -> Result<usize, CompileError> {
        let (x, y, z) = self.planner.grid_domain.coords(cell);
        let margin = self.planner.grid_domain.h() * PRUNE_MARGIN_H;
        let mut index = self.root;
        let mut min = [0u32; 3];
        let mut size = self.planner.grid_domain.cells();

        while size > 1 {
            let half = size / 2;
            let child = [
                if x >= min[0] + half {
                    min[0] + half
                } else {
                    min[0]
                },
                if y >= min[1] + half {
                    min[1] + half
                } else {
                    min[1]
                },
                if z >= min[2] + half {
                    min[2] + half
                } else {
                    min[2]
                },
            ];
            let domain = self.planner.block_aabb(child, half).expand(margin);
            let key = (index as u64, block_key(size, child));
            index = match self.cache.get(&key) {
                Some(&pruned) => pruned,
                None => {
                    let pruned = self.planner.prune(index, &domain)?;
                    self.cache.insert(key, pruned);
                    pruned
                }
            };
            min = child;
            size = half;
        }

        let domain = self.planner.block_aabb(min, 1).expand(margin);
        self.prune_block(index, min, 1, &domain)
    }

    /// Number of cached pruned subtrees.
    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    /// The deduplicated tapes compiled so far.
    pub fn tapes(&self) -> &[Tape] {
        &self.planner.tapes
    }

    /// Tape indices for `cells`, in the same order, deduplicated against the
    /// corpus built so far.
    pub fn prune_cells(&mut self, cells: &[u32]) -> Result<Vec<u32>, CompileError> {
        let mut indices = Vec::with_capacity(cells.len());
        for &cell in cells {
            let pruned = self.prune_path(cell)?;
            indices.push(self.planner.tape_of(pruned)? as u32);
        }
        Ok(indices)
    }
}

/// Pack a block's level and coordinates into a cache key.
fn block_key(level: u32, min: [u32; 3]) -> u64 {
    u64::from(level) << 48 | u64::from(min[0]) << 32 | u64::from(min[1]) << 16 | u64::from(min[2])
}

/// World-space key for a pruned block: the node, the block size in cells, and
/// the block minimum in brick units.
///
/// Clipmap origins are snapped to whole bricks, so a world block has the same
/// key before and after a recenter even though its window-local coordinates
/// change. `block.min / brick_size` is an exact integer for a snapped origin.
/// Rewrite `scene` into a value-exact form over `domain`.
///
/// The returned node evaluates to exactly the same distance as the input for
/// every point in `domain`. Equivalently: every `min`/`max` operand that was
/// removed could never have been selected in that box.
pub fn prune_value_exact(scene: &Node, domain: Aabb) -> Result<Node, CompileError> {
    // This path only interns and prunes; it never descends into a grid, so the
    // domain is a placeholder that only has to be valid.
    let grid_domain = BrickmapDomain::new(Vec3::ZERO, BRICK_GRID, 1.0)
        .expect("a unit brick grid is always a valid domain");
    let mut planner = Planner::new(grid_domain);
    let root = planner.intern_scene(scene)?;
    let idx = planner.prune(root, &domain)?;
    Ok(planner.to_node(idx))
}

/// Grow `domain` by a safety margin and return its interval bounds.
/// Whether an interval reaches zero within [`ZERO_MARGIN_H`] of a block.
fn interval_touches_zero(interval: &Interval, h: f64) -> bool {
    let margin = h * ZERO_MARGIN_H;
    interval.lo <= margin && interval.hi >= -margin
}

fn interval_bounds(domain: &Aabb) -> [Interval; 3] {
    [
        Interval::new(domain.min.x, domain.max.x),
        Interval::new(domain.min.y, domain.max.y),
        Interval::new(domain.min.z, domain.max.z),
    ]
}

/// Wrap `node` in a chain of its ancestor transforms.
fn wrap(stack: &[Transform], node: &Node) -> Node {
    let mut wrapped = node.clone();
    for transform in stack.iter().rev() {
        wrapped = Node::transform(*transform, wrapped);
    }
    wrapped
}

/// Structural identity of an interned CSG node.
///
/// Leaves are interned by the exact bytes of their compiled tape, so two leaves
/// are the same node iff they compute the same field. Every other variant is
/// keyed by its already-interned children, so identity is exact and cheap: no
/// subtree hashing and no tape-byte comparison above the leaves.
#[derive(Clone, PartialEq, Eq, Hash)]
enum CsgKey {
    Leaf(u32),
    Union(Vec<usize>),
    Intersection(Vec<usize>),
    Difference(usize, usize),
    SmoothUnion(usize, usize, u64),
    SmoothIntersection(usize, usize, u64),
    SmoothDifference(usize, usize, u64),
    Offset(usize, u64),
    Shell(usize, u64),
}

struct CsgNode {
    key: CsgKey,
    /// Index into `Planner::tapes`, compiled on demand.
    tape: Option<usize>,
    /// Gradient of the continuous shape inside a placed warp chain.
    mapped_gradient: Option<f64>,
}

#[derive(Clone, Copy)]
struct Memo {
    generation: u32,
    interval: Interval,
}

// Brush stamps revisit the same coarse boxes with a new CSG root. A leaf
// keeps its ID on rebind, so its exact interval for a given box is reusable.
// The bounded box cache lives with the arena and is dropped when it is rebuilt.
type IntervalBoxKey = [u64; 6];
fn interval_box_key(bounds: &Aabb) -> IntervalBoxKey {
    [
        bounds.min.x,
        bounds.min.y,
        bounds.min.z,
        bounds.max.x,
        bounds.max.y,
        bounds.max.z,
    ]
    .map(f64::to_bits)
}

const EDIT_INTERVAL_BOXES: usize = 64;

#[derive(Default)]
struct LeafIntervals {
    index: HashMap<IntervalBoxKey, usize>,
    boxes: Vec<(IntervalBoxKey, Vec<Option<Interval>>)>,
    next: usize,
    active: Option<usize>,
}

impl LeafIntervals {
    fn select(&mut self, bounds: &Aabb) {
        let key = interval_box_key(bounds);
        let slot = match self.index.get(&key) {
            Some(&slot) => slot,
            None => {
                let slot = self.next;
                if slot == self.boxes.len() {
                    self.boxes.push((key, Vec::new()));
                } else {
                    let (old_key, values) = &mut self.boxes[slot];
                    self.index.remove(old_key);
                    *old_key = key;
                    values.clear();
                }
                self.index.insert(key, slot);
                self.next = (slot + 1) % EDIT_INTERVAL_BOXES;
                slot
            }
        };
        self.active = Some(slot);
    }
}

/// The planner: an interned, transform-free CSG arena plus a per-brick pruner.
struct Planner {
    nodes: Vec<CsgNode>,
    keys: HashMap<CsgKey, usize>,
    /// Leaf bodies (a primitive or a repeat subtree, with ancestor transforms).
    leaves: Vec<Node>,
    has_deformation: bool,
    mapped_bounds: crate::bounds::MappedBounds,
    /// Leaf identity: exact tape bytes -> leaf index.
    leaf_keys: HashMap<Vec<u8>, u32>,
    tapes: Vec<Tape>,
    memo: Vec<Memo>,
    generation: u32,
    domain: Option<Aabb>,
    cache_leaf_intervals: bool,
    leaf_intervals: LeafIntervals,
    regs: Vec<Interval>,
    /// When false, `tape_of` records the node index instead of compiling a tape.
    /// Used by [`plan_bricks_only`] to measure the descent on its own.
    compile_tapes: bool,
    /// Where the brick grid lives. Distinct from `domain`, which is the pruning
    /// box of the subtree currently being interned.
    grid_domain: BrickmapDomain,
    /// Leaf body content hash -> leaf id, so re-lowering an unchanged scene
    /// does not recompile its tapes.
    leaf_hashes: HashMap<(u64, u64), u32>,
    /// Tapes actually compiled, for the reuse counters.
    tape_compiles: u64,
}

impl Planner {
    fn new(grid_domain: BrickmapDomain) -> Self {
        Self {
            nodes: Vec::new(),
            keys: HashMap::new(),
            leaves: Vec::new(),
            has_deformation: false,
            mapped_bounds: Default::default(),
            leaf_keys: HashMap::new(),
            tapes: Vec::new(),
            memo: Vec::new(),
            generation: 0,
            domain: None,
            cache_leaf_intervals: false,
            leaf_intervals: LeafIntervals::default(),
            regs: Vec::new(),
            compile_tapes: true,
            grid_domain,
            leaf_hashes: HashMap::new(),
            tape_compiles: 0,
        }
    }

    // --- arena construction ------------------------------------------------

    /// Intern a leaf body (already carrying its ancestor transforms).
    fn leaf(&mut self, body: &Node) -> Result<usize, CompileError> {
        // Re-lowering a mostly unchanged scene must not recompile every leaf.
        // The tape bytes are still the identity: a content-hash hit is verified
        // by `leaf_keys` when the tape is first compiled.
        let hash = body.content_hash();
        if let Some(&id) = self.leaf_hashes.get(&hash) {
            return Ok(self.intern(CsgKey::Leaf(id)));
        }
        // A displacement field is shared between edit tapes. Planning only
        // needs its inverse bounds and must not allocate a lattice per leaf.
        if matches!(body, Node::Deform { .. }) {
            self.has_deformation = true;
            let id = self.leaves.len() as u32;
            self.leaves.push(body.clone());
            self.leaf_hashes.insert(hash, id);
            return Ok(self.intern(CsgKey::Leaf(id)));
        }
        let tape = compile(body)?;
        self.tape_compiles += 1;
        let key = tape_key(&tape);
        if let Some(&id) = self.leaf_keys.get(&key) {
            self.leaf_hashes.insert(hash, id);
            return Ok(self.intern(CsgKey::Leaf(id)));
        }
        let id = self.leaves.len() as u32;
        self.leaves.push(body.clone());
        self.tapes.push(tape);
        let tape_index = self.tapes.len() - 1;
        self.leaf_keys.insert(key, id);
        self.leaf_hashes.insert(hash, id);
        let index = self.intern(CsgKey::Leaf(id));
        self.nodes[index].tape = Some(tape_index);
        let mut inner = body;
        while let Node::Transform { child, .. } = inner {
            inner = child;
        }
        if matches!(inner, Node::Deform { .. }) {
            while let Node::Deform { child, .. } = inner {
                inner = child;
            }
            if !crate::bake::requires_interval_only(inner) {
                self.nodes[index].mapped_gradient = Some(inner.lipschitz());
            }
        }
        Ok(index)
    }

    fn intern(&mut self, key: CsgKey) -> usize {
        if let Some(&index) = self.keys.get(&key) {
            return index;
        }
        let index = self.nodes.len();
        self.nodes.push(CsgNode {
            key: key.clone(),
            tape: None,
            mapped_gradient: None,
        });
        self.memo.push(Memo {
            generation: 0,
            interval: Interval::point(0.0),
        });
        self.keys.insert(key, index);
        index
    }

    /// Lower the scene into the arena, pushing transforms down to the leaves.
    fn intern_scene(&mut self, scene: &Node) -> Result<usize, CompileError> {
        let mut stack = Vec::new();
        self.lower(scene, &mut stack)
    }

    fn lower(&mut self, node: &Node, stack: &mut Vec<Transform>) -> Result<usize, CompileError> {
        match node {
            Node::Primitive(_) | Node::Deform { .. } => self.leaf(&wrap(stack, node)),
            Node::Transform { transform, child } => {
                stack.push(*transform);
                let index = self.lower(child, stack);
                stack.pop();
                index
            }
            // A repeated body is a single tape; the pruner cannot split it.
            Node::Mirror { .. } | Node::Repeat { .. } | Node::RepeatMod { .. } => {
                self.leaf(&wrap(stack, node))
            }
            // Keeping the scale in the arena would let the pruner see inside,
            // but the monotone rewrite is not worth a key of its own yet.
            Node::ScaleExact { .. } => self.leaf(&wrap(stack, node)),
            Node::Union(children) => {
                let mut ids = Vec::with_capacity(children.len());
                for child in children {
                    let index = self.lower(child, stack)?;
                    // Hard union is exact and associative: flatten nested
                    // unions so dominance pruning can see every sibling.
                    match &self.nodes[index].key {
                        CsgKey::Union(nested) => ids.extend_from_slice(&nested.clone()),
                        _ => ids.push(index),
                    }
                }
                Ok(self.intern(CsgKey::Union(ids)))
            }
            Node::Intersection(children) => {
                let mut ids = Vec::with_capacity(children.len());
                for child in children {
                    let index = self.lower(child, stack)?;
                    match &self.nodes[index].key {
                        CsgKey::Intersection(nested) => ids.extend_from_slice(&nested.clone()),
                        _ => ids.push(index),
                    }
                }
                Ok(self.intern(CsgKey::Intersection(ids)))
            }
            Node::Difference { a, b } => {
                let a = self.lower(a, stack)?;
                let b = self.lower(b, stack)?;
                Ok(self.intern(CsgKey::Difference(a, b)))
            }
            Node::SmoothUnion { a, b, k } => {
                let a = self.lower(a, stack)?;
                let b = self.lower(b, stack)?;
                Ok(self.intern(CsgKey::SmoothUnion(a, b, k.to_bits())))
            }
            Node::SmoothIntersection { a, b, k } => {
                let a = self.lower(a, stack)?;
                let b = self.lower(b, stack)?;
                Ok(self.intern(CsgKey::SmoothIntersection(a, b, k.to_bits())))
            }
            Node::SmoothDifference { a, b, k } => {
                let a = self.lower(a, stack)?;
                let b = self.lower(b, stack)?;
                Ok(self.intern(CsgKey::SmoothDifference(a, b, k.to_bits())))
            }
            Node::Offset { child, distance } => {
                let child = self.lower(child, stack)?;
                Ok(self.intern(CsgKey::Offset(child, distance.to_bits())))
            }
            Node::Shell { child, thickness } => {
                let child = self.lower(child, stack)?;
                Ok(self.intern(CsgKey::Shell(child, thickness.to_bits())))
            }
        }
    }

    // --- compilation -------------------------------------------------------

    fn to_node(&self, index: usize) -> Node {
        match &self.nodes[index].key {
            CsgKey::Leaf(id) => self.leaves[*id as usize].clone(),
            CsgKey::Union(children) => {
                Node::union(children.iter().map(|&child| self.to_node(child)))
            }
            CsgKey::Intersection(children) => {
                Node::intersection(children.iter().map(|&child| self.to_node(child)))
            }
            CsgKey::Difference(a, b) => Node::difference(self.to_node(*a), self.to_node(*b)),
            CsgKey::SmoothUnion(a, b, k) => {
                Node::smooth_union(self.to_node(*a), self.to_node(*b), f64::from_bits(*k))
            }
            CsgKey::SmoothIntersection(a, b, k) => {
                Node::smooth_intersection(self.to_node(*a), self.to_node(*b), f64::from_bits(*k))
            }
            CsgKey::SmoothDifference(a, b, k) => {
                Node::smooth_difference(self.to_node(*a), self.to_node(*b), f64::from_bits(*k))
            }
            CsgKey::Offset(child, distance) => {
                Node::offset(self.to_node(*child), f64::from_bits(*distance))
            }
            CsgKey::Shell(child, thickness) => {
                Node::shell(self.to_node(*child), f64::from_bits(*thickness))
            }
        }
    }

    fn tape_of(&mut self, index: usize) -> Result<usize, CompileError> {
        if let Some(tape) = self.nodes[index].tape {
            return Ok(tape);
        }
        if !self.compile_tapes {
            return Ok(index);
        }
        let node = self.to_node(index);
        let tape = compile(&node)?;
        let tape_index = self.tapes.len();
        self.tapes.push(tape);
        self.nodes[index].tape = Some(tape_index);
        Ok(tape_index)
    }

    // --- intervals ---------------------------------------------------------

    /// Switch the memo to a new query box. The memo is keyed by node only, so it
    /// is only valid within a single box.
    fn set_domain(&mut self, domain: &Aabb) {
        if self.domain.as_ref() != Some(domain) {
            self.generation = self.generation.wrapping_add(1);
            self.domain = Some(*domain);
            self.leaf_intervals.active = None;
        }
        if self.cache_leaf_intervals && self.leaf_intervals.active.is_none() {
            self.leaf_intervals.select(domain);
        }
    }

    /// Conservative interval of an interned node over `domain`.
    ///
    /// This walks the arena rather than compiling a tape per query. The
    /// composition rules mirror what [`crate::tape::compile`] emits for the same
    /// node (min/max folds, `Neg` before `Max` for differences, offset/shell as
    /// a constant subtraction), so the result is the same enclosure the compiled
    /// tape would produce - without materialising hundreds of thousands of
    /// intermediate tapes.
    fn interval(&mut self, index: usize, domain: &Aabb) -> Result<Interval, CompileError> {
        self.set_domain(domain);
        if self.memo[index].generation == self.generation {
            return Ok(self.memo[index].interval);
        }
        let key = self.nodes[index].key.clone();
        let interval = match key {
            CsgKey::Leaf(id) => self.cached_leaf_interval(id as usize, index, domain)?,
            CsgKey::Union(children) => {
                let mut acc: Option<Interval> = None;
                for child in children {
                    let child = self.interval(child, domain)?;
                    acc = Some(match acc {
                        None => child,
                        Some(a) => Interval::new(a.lo.min(child.lo), a.hi.min(child.hi)),
                    });
                }
                acc.unwrap_or(Interval::point(0.0))
            }
            CsgKey::Intersection(children) => {
                let mut acc: Option<Interval> = None;
                for child in children {
                    let child = self.interval(child, domain)?;
                    acc = Some(match acc {
                        None => child,
                        Some(a) => Interval::new(a.lo.max(child.lo), a.hi.max(child.hi)),
                    });
                }
                acc.unwrap_or(Interval::point(0.0))
            }
            CsgKey::Difference(a, b) => {
                let (a, b) = (self.interval(a, domain)?, self.interval(b, domain)?);
                Interval::new(a.lo.max(-b.hi), a.hi.max(-b.lo))
            }
            CsgKey::SmoothUnion(a, b, k) => {
                let k = f64::from_bits(k);
                let (a, b) = (self.interval(a, domain)?, self.interval(b, domain)?);
                Interval::new(smooth_min(a.lo, b.lo, k), smooth_min(a.hi, b.hi, k))
            }
            CsgKey::SmoothIntersection(a, b, k) => {
                let k = f64::from_bits(k);
                let (a, b) = (self.interval(a, domain)?, self.interval(b, domain)?);
                Interval::new(smooth_max(a.lo, b.lo, k), smooth_max(a.hi, b.hi, k))
            }
            CsgKey::SmoothDifference(a, b, k) => {
                let k = f64::from_bits(k);
                let (a, b) = (self.interval(a, domain)?, self.interval(b, domain)?);
                Interval::new(smooth_max(a.lo, -b.hi, k), smooth_max(a.hi, -b.lo, k))
            }
            CsgKey::Offset(child, distance) => {
                let d = f64::from_bits(distance);
                let child = self.interval(child, domain)?;
                Interval::new(child.lo - d, child.hi - d)
            }
            CsgKey::Shell(child, thickness) => {
                let t = f64::from_bits(thickness);
                let child = self.interval(child, domain)?.abs();
                Interval::new(child.lo - t, child.hi - t)
            }
        };
        self.memo[index] = Memo {
            generation: self.generation,
            interval,
        };
        Ok(interval)
    }

    fn leaf_interval(&mut self, index: usize, domain: &Aabb) -> Result<Interval, CompileError> {
        if let CsgKey::Leaf(id) = self.nodes[index].key {
            let node = &self.leaves[id as usize];
            if let Some(interval) = node.sphere_interval(domain) {
                return Ok(interval);
            }
            // Part warps are nested underneath placement. Bound the
            // preimage first, then use one field sample inside it. Avoid
            // interval arithmetic through the full warp and operand tapes.
            if let Some(gradient) = self.nodes[index].mapped_gradient {
                let mut area = *domain;
                let mut body = node;
                while let Node::Transform { transform, child } = body {
                    area = area.transform(&transform.to_mat4().inverse());
                    body = child;
                }
                while let Node::Deform { field, child } = body {
                    area = field.source_bounds(&area);
                    body = child;
                }
                let center = area.center();
                let radius = (area.max - center).max(center - area.min).length();
                let d = body.eval(center);
                let reach = gradient * radius + 1e-8 * (1. + d.abs() + radius);
                if reach.is_finite() {
                    return Ok(Interval::new(d - reach, d + reach));
                }
            }
            if matches!(node, Node::Deform { .. }) {
                return Ok(self.mapped_bounds.interval(node, domain));
            }
        }
        let tape_index = self.tape_of(index)?;
        let registers = self.tapes[tape_index].register_count() as usize;
        if self.regs.len() < registers {
            self.regs.resize(registers, Interval::point(0.0));
        }
        let bounds = interval_bounds(domain);
        Ok(self.tapes[tape_index].eval_interval_into(bounds, &mut self.regs))
    }

    fn cached_leaf_interval(
        &mut self,
        leaf: usize,
        index: usize,
        domain: &Aabb,
    ) -> Result<Interval, CompileError> {
        if let Some(slot) = self
            .leaf_intervals
            .active
            .filter(|_| self.cache_leaf_intervals)
        {
            let values = &self.leaf_intervals.boxes[slot].1;
            if let Some(Some(interval)) = values.get(leaf) {
                return Ok(*interval);
            }
            let interval = self.leaf_interval(index, domain)?;
            let values = &mut self.leaf_intervals.boxes[slot].1;
            if values.len() <= leaf {
                values.resize(leaf + 1, None);
            }
            values[leaf] = Some(interval);
            Ok(interval)
        } else {
            self.leaf_interval(index, domain)
        }
    }

    // --- pruning -----------------------------------------------------------

    /// Value-exact rewrite of `index` over `domain`.
    fn prune(&mut self, index: usize, domain: &Aabb) -> Result<usize, CompileError> {
        let key = self.nodes[index].key.clone();
        match key {
            CsgKey::Leaf(_) => Ok(index),
            // Offset/shell are monotone maps of their child, so pruning the
            // child value-exactly is value-exact for the parent. (Pruning them
            // by sign would be wrong: `offset(f, d)` has a surface wherever
            // `f == d`, not only where `f == 0`.)
            CsgKey::Offset(child, distance) => {
                let child = self.prune(child, domain)?;
                Ok(self.intern(CsgKey::Offset(child, distance)))
            }
            CsgKey::Shell(child, thickness) => {
                let child = self.prune(child, domain)?;
                Ok(self.intern(CsgKey::Shell(child, thickness)))
            }
            CsgKey::Union(children) => {
                let mut intervals = Vec::with_capacity(children.len());
                for &child in &children {
                    intervals.push(self.interval(child, domain)?);
                }
                let min_hi = intervals.iter().map(|i| i.hi).fold(f64::INFINITY, f64::min);
                let mut kept = Vec::with_capacity(children.len());
                for (&child, interval) in children.iter().zip(&intervals) {
                    if interval.lo <= min_hi {
                        kept.push(self.prune(child, domain)?);
                    }
                }
                if kept.is_empty() {
                    return Ok(index);
                }
                Ok(self.intern(CsgKey::Union(kept)))
            }
            CsgKey::Intersection(children) => {
                let mut intervals = Vec::with_capacity(children.len());
                for &child in &children {
                    intervals.push(self.interval(child, domain)?);
                }
                let max_lo = intervals
                    .iter()
                    .map(|i| i.lo)
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut kept = Vec::with_capacity(children.len());
                for (&child, interval) in children.iter().zip(&intervals) {
                    if interval.hi >= max_lo {
                        kept.push(self.prune(child, domain)?);
                    }
                }
                if kept.is_empty() {
                    return Ok(index);
                }
                Ok(self.intern(CsgKey::Intersection(kept)))
            }
            CsgKey::Difference(a, b) => {
                let (ai, bi) = (self.interval(a, domain)?, self.interval(b, domain)?);
                // max(a, -b) == a wherever a >= -b, i.e. where a + b >= 0.
                if ai.lo + bi.lo >= 0.0 {
                    return self.prune(a, domain);
                }
                let a = self.prune(a, domain)?;
                let b = self.prune(b, domain)?;
                Ok(self.intern(CsgKey::Difference(a, b)))
            }
            CsgKey::SmoothUnion(a, b, k) => {
                let k = f64::from_bits(k);
                let (ai, bi) = (self.interval(a, domain)?, self.interval(b, domain)?);
                // smooth_min(a, b, k) == b once a - b >= k, because the blend
                // term is exactly zero outside the blend band.
                if ai.lo - bi.hi >= k {
                    return self.prune(b, domain);
                }
                if bi.lo - ai.hi >= k {
                    return self.prune(a, domain);
                }
                let a = self.prune(a, domain)?;
                let b = self.prune(b, domain)?;
                Ok(self.intern(CsgKey::SmoothUnion(a, b, k.to_bits())))
            }
            CsgKey::SmoothIntersection(a, b, k) => {
                let k = f64::from_bits(k);
                let (ai, bi) = (self.interval(a, domain)?, self.interval(b, domain)?);
                if bi.lo - ai.hi >= k {
                    return self.prune(b, domain);
                }
                if ai.lo - bi.hi >= k {
                    return self.prune(a, domain);
                }
                let a = self.prune(a, domain)?;
                let b = self.prune(b, domain)?;
                Ok(self.intern(CsgKey::SmoothIntersection(a, b, k.to_bits())))
            }
            CsgKey::SmoothDifference(a, b, k) => {
                let k = f64::from_bits(k);
                let (ai, bi) = (self.interval(a, domain)?, self.interval(b, domain)?);
                // smooth_max(a, -b, k) == a once a + b >= k.
                if ai.lo + bi.lo >= k {
                    return self.prune(a, domain);
                }
                let a = self.prune(a, domain)?;
                let b = self.prune(b, domain)?;
                Ok(self.intern(CsgKey::SmoothDifference(a, b, k.to_bits())))
            }
        }
    }

    // --- hierarchical brick selection --------------------------------------

    /// Descend the grid, keeping only cells whose interval can contain a surface.
    ///
    /// `index` is already a value-exact form of the scene over the current
    /// block's block-plus-margin domain, so children are classified and pruned
    /// from an ever smaller tree: the cost per cell stays proportional to the
    /// brick's own tape rather than to the whole scene.
    fn descend(
        &mut self,
        index: usize,
        min: [u32; 3],
        size: u32,
        cell_tapes: &mut [u32],
    ) -> Result<(), CompileError> {
        let margin = self.grid_domain.brick_size() / f64::from(BRICK_CELLS) * PRUNE_MARGIN_H;
        if size == 1 {
            let domain = self.block_aabb(min, 1).expand(margin);
            let pruned = self.prune(index, &domain)?;
            let tape = self.tape_of(pruned)?;
            cell_tapes[self.linear(min)] = tape as u32;
            return Ok(());
        }

        let half = size / 2;
        // Deterministic child order: z outer, then y, then x.
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let child_min = [min[0] + dx * half, min[1] + dy * half, min[2] + dz * half];
                    let block = self.block_aabb(child_min, half);
                    // A cell can only need a brick if the field reaches zero
                    // somewhere inside it; a positive or negative interval
                    // proves there is no surface there. The zero test carries a
                    // small slack so a surface exactly on a brick face keeps the
                    // solid-side brick (see `ZERO_MARGIN_H`).
                    let interval = self.interval(index, &block)?;
                    if !interval_touches_zero(&interval, self.grid_domain.h()) {
                        continue;
                    }
                    let domain = block.expand(margin);
                    let pruned = self.prune(index, &domain)?;
                    self.descend(pruned, child_min, half, cell_tapes)?;
                }
            }
        }
        Ok(())
    }

    fn linear(&self, min: [u32; 3]) -> usize {
        self.grid_domain.index(min[0], min[1], min[2]) as usize
    }

    fn block_aabb(&self, min: [u32; 3], size: u32) -> Aabb {
        let origin = self.grid_domain.origin()
            + Vec3::new(min[0] as f64, min[1] as f64, min[2] as f64)
                * self.grid_domain.brick_size();
        Aabb::new(
            origin,
            origin + Vec3::splat(size as f64 * self.grid_domain.brick_size()),
        )
    }
}

/// Build the fixed tree from a plan. Full brick AABBs are used for internal
/// nodes; tight leaf AABBs are added by the GPU bake metadata.
pub fn build_tree(plan: &BrickPlan) -> BrickTree {
    let g = plan.grid() as usize;
    let mut nodes = vec![
        BrickTreeNode {
            aabb: Aabb::empty(),
            first_child: 0,
            flags: 0,
            cell_mask: 0,
        };
        TREE_NODE_COUNT
    ];

    let level1_base = 1usize;
    let level2_base = 1 + 64usize;

    // Level 2: 16³ nodes, each covering a 4³ block of cells. Nodes are stored
    // block-major so a level-1 node's 64 children are contiguous in memory.
    for nz in 0..16usize {
        for ny in 0..16usize {
            for nx in 0..16usize {
                let bx = nx / 4;
                let lx = nx % 4;
                let by = ny / 4;
                let ly = ny % 4;
                let bz = nz / 4;
                let lz = nz % 4;
                let block = bx + 4 * (by + 4 * bz);
                let within = lx + 4 * (ly + 4 * lz);
                let node_index = level2_base + block * 64 + within;
                let base_x = bx * 16 + lx * 4;
                let base_y = by * 16 + ly * 4;
                let base_z = bz * 16 + lz * 4;
                let base_cell = base_x + g * (base_y + g * base_z);
                let mut mask = 0u64;
                let mut aabb = Aabb::empty();
                for lz in 0..4usize {
                    for ly in 0..4usize {
                        for lx in 0..4usize {
                            let cell = base_cell + lx + g * (ly + g * lz);
                            if plan.cells[cell] != EMPTY_SLOT {
                                let bit = lx as u32 + 4 * (ly as u32 + 4 * lz as u32);
                                mask |= 1u64 << bit;
                                aabb = aabb.union(&plan.brick_aabb(cell as u32));
                            }
                        }
                    }
                }
                nodes[node_index] = BrickTreeNode {
                    aabb,
                    first_child: base_cell as u32,
                    flags: NODE_LEAF,
                    cell_mask: mask,
                };
            }
        }
    }

    // Level 1: 4³ nodes over the 16³ level-2 nodes.
    for nz in 0..4usize {
        for ny in 0..4usize {
            for nx in 0..4usize {
                let node_index = level1_base + nx + 4 * (ny + 4 * nz);
                let block = nx + 4 * (ny + 4 * nz);
                let first_child = level2_base + block * 64;
                let mut aabb = Aabb::empty();
                for i in 0..64usize {
                    let child = &nodes[first_child + i];
                    if !child.aabb.is_empty() {
                        aabb = aabb.union(&child.aabb);
                    }
                }
                nodes[node_index] = BrickTreeNode {
                    aabb,
                    first_child: first_child as u32,
                    flags: 0,
                    cell_mask: 0,
                };
            }
        }
    }

    // Root.
    let mut root_aabb = Aabb::empty();
    for i in 0..64usize {
        let child = &nodes[level1_base + i];
        if !child.aabb.is_empty() {
            root_aabb = root_aabb.union(&child.aabb);
        }
    }
    nodes[0] = BrickTreeNode {
        aabb: root_aabb,
        first_child: level1_base as u32,
        flags: 0,
        cell_mask: 0,
    };

    BrickTree { nodes }
}

/// Exact byte key for a compiled tape, used to deduplicate leaf bodies.
fn tape_key(tape: &Tape) -> Vec<u8> {
    let mut key = Vec::with_capacity(tape.instrs().len() * 18 + tape.constants().len() * 8);
    for instruction in tape.instrs() {
        key.extend_from_slice(&(instruction.op as u16).to_le_bytes());
        key.extend_from_slice(&instruction.dst.to_le_bytes());
        key.extend_from_slice(&instruction.a.to_le_bytes());
        key.extend_from_slice(&instruction.b.to_le_bytes());
        key.extend_from_slice(&instruction.imm.to_le_bytes());
    }
    key.push(0xff);
    for constant in tape.constants() {
        key.extend_from_slice(&constant.to_bits().to_le_bytes());
    }
    key
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeformField, Warp};

    #[test]
    fn placed_warp_bounds_enclose_samples_across_support_edges() {
        let p = Vec3::new(0.24, 0.1, 0.);
        let mut node = Node::smooth_union(
            Node::sphere(0.32),
            Node::translate(p, Node::sphere(0.16)),
            0.06,
        );
        for warp in [
            Warp::grab(p, 0.45, Vec3::Y * 0.15).unwrap(),
            Warp::pinch(p, 0.34, Vec3::Z, 0.25).unwrap(),
        ] {
            node = Node::Deform {
                field: DeformField::default().preview(warp).into(),
                child: Box::new(node),
            };
        }
        let placed = Node::translate(Vec3::X * 0.3, Node::rotate_z(0.7, node));
        let mut planner = Planner::new(BrickmapDomain::new(Vec3::splat(-1.), 64, 0.04).unwrap());
        let leaf = planner.leaf(&placed).unwrap();
        assert!(planner.nodes[leaf].mapped_gradient.is_some());
        for i in -5..=12 {
            for j in -8..=10 {
                let center = Vec3::new(i as f64 * 0.09, j as f64 * 0.09, 0.03);
                let half = Vec3::new(0.055, 0.04, 0.065);
                let domain = Aabb::from_center_half(center, half);
                let range = planner.leaf_interval(leaf, &domain).unwrap();
                for x in [-1., 0., 1.] {
                    for y in [-1., 0., 1.] {
                        for z in [-1., 0., 1.] {
                            let q = center + half * Vec3::new(x, y, z);
                            assert!(range.contains(placed.eval(q)), "{q:?} outside {range:?}");
                        }
                    }
                }
            }
        }
    }
}
