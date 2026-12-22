//! Multi-level clipmap LOD: level geometry, ownership, and ray shells.
//!
//! A clipmap is a stack of nested cubic brickmap grids. Level `L` covers
//! `base_extent * 2^L` metres with the same `64³` brick grid, so its cells are
//! twice as coarse as level `L - 1`'s. The stack is centred on a focus point and
//! follows it in whole bricks, which is what makes a 2 km draw distance cost
//! ~30 % of one 512³ atlas instead of a single grid fine enough for the ground
//! under the camera (PLAN §6, `docs/large-world-scene.md` §6).
//!
//! This module is deliberately CPU-only and renderer-agnostic. It owns:
//!
//! - **Level geometry** — extent, cell size, brick size, snapped origin.
//! - **Ownership** — [`Coverage::FullNested`] (prototype, every level covers its
//!   full cube) or [`Coverage::Ring`] (production, level `L` owns only the shell
//!   outside level `L - 1`'s cube).
//! - **Ray shells** — the ordered `[t_enter, t_exit]` intervals a primary ray
//!   spends in each level, clipped to the level's owned region. This is PLAN
//!   Appendix B.2's `clip_to_owned_shell` without the GPU.
//! - **Planning** — one [`BrickPlan`] per level with dense slots packed into a
//!   contiguous global slot range, plus the atlas capacity gate.
//!
//! The renderer is a consumer: it uploads the level descriptors, the per-level
//! pointer grids, and the global slot metadata, then loops the shells
//! fine-to-coarse. Nothing here bakes or evaluates a field.

use crate::atlas::slots_for_atlas_side;
use crate::brickmap::{
    BRICK_GRID, BrickPlan, BrickmapDomain, BrickmapError, CellPlanner, EMPTY_SLOT,
};
use crate::clipmap_stream::UNRESOLVED_SLOT;
use crate::math::{Aabb, Vec3};
use crate::scene::Node;

/// Extent of level 0, in metres.
///
/// 16 m with a `64³` grid gives 3.6 cm cells and 25 cm bricks. That is the near
/// field the game's thinnest features need; the settled 9-level table in PLAN §6
/// starts here and reaches ±2048 m.
pub const DEFAULT_BASE_EXTENT: f64 = 16.0;

/// Settled level count for the 2 km target (16 m base doubled nine times).
pub const DEFAULT_LEVEL_COUNT: u32 = 9;

/// Moving levels in the world-page prototype. A pinned overview fills the
/// distance beyond these near and intermediate windows.
pub const WORLD_PAGE_MOVING_LEVELS: u32 = 5;

/// Upper bound on the level count. The atlas, not this constant, is the real
/// limit; it only keeps a typo from allocating an absurd descriptor table.
pub const MAX_LEVELS: u32 = 12;

/// Which part of its cube a level owns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Coverage {
    /// Every level covers its full cube. Fine levels are tested first; coarse
    /// levels duplicate the centre and are only reached if finer levels miss.
    /// This is the prototype mode PLAN §6.3 asks for, and it is what makes the
    /// first multi-level render easy to debug.
    #[default]
    FullNested,
    /// Level 0 owns the centre cube; level `L > 0` owns its cube minus level
    /// `L - 1`'s cube. Fine levels are authoritative in the centre, so coarse
    /// bricks there are never planned or baked. This is the memory-efficient
    /// geometry-clipmap form.
    Ring,
    /// Stream this many finest levels independently. The next level keeps
    /// complete fallback coverage, and coarser levels use ring ownership.
    /// A bounded scene can use a fixed world map as the fallback for every
    /// camera-following level.
    RingRegions(u32),
}

impl Coverage {
    pub const ALL: [Self; 4] = [
        Self::FullNested,
        Self::Ring,
        Self::RingRegions(1),
        Self::RingRegions(2),
    ];

    pub fn short(self) -> std::borrow::Cow<'static, str> {
        match self {
            Self::FullNested => "full".into(),
            Self::Ring => "ring".into(),
            Self::RingRegions(1) => "ring-l0-regions".into(),
            Self::RingRegions(2) => "ring-l1-regions".into(),
            Self::RingRegions(count) => format!("ring-regions-{count}").into(),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::FullNested => "Full nested grids",
            Self::Ring => "Ring ownership",
            Self::RingRegions(_) => "Ring with independent near regions",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "full" | "nested" => Some(Self::FullNested),
            "ring" | "annulus" | "shell" => Some(Self::Ring),
            "ring-l0-regions" => Some(Self::RingRegions(1)),
            "ring-l1-regions" => Some(Self::RingRegions(2)),
            _ => name
                .strip_prefix("ring-regions-")?
                .parse()
                .ok()
                .map(Self::RingRegions),
        }
    }

    /// Whether the planner can omit cells covered by the next finer level.
    pub(crate) fn culls_inner(self, index: usize) -> bool {
        match self {
            Self::FullNested => false,
            Self::Ring => index > 0,
            Self::RingRegions(count) => index > count as usize,
        }
    }

    pub(crate) fn region_levels(self, levels: usize) -> usize {
        let requested = match self {
            Self::RingRegions(count) => count as usize,
            _ => 0,
        };
        requested.min(levels.saturating_sub(1))
    }
}

/// Clipmap shape and behaviour knobs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipmapConfig {
    /// Level 0 extent in metres (doubles per level).
    pub base_extent: f64,
    /// Number of levels; the draw distance is `base_extent * 2^(levels - 1) / 2`.
    pub levels: u32,
    /// Bricks per axis. Restricted to [`BRICK_GRID`] until the generic tree
    /// lands; the atlas layout and shaders share the assumption.
    pub grid: u32,
    /// Forward focus bias as a fraction of `base_extent`. `0` centres the stack
    /// on the eye. A small value spends detail where the player looks without
    /// rotating or invalidating the grid.
    pub focus_bias: f64,
    /// Ownership mode.
    pub coverage: Coverage,
}

impl Default for ClipmapConfig {
    fn default() -> Self {
        Self {
            base_extent: DEFAULT_BASE_EXTENT,
            levels: DEFAULT_LEVEL_COUNT,
            grid: BRICK_GRID,
            focus_bias: 0.0,
            coverage: Coverage::FullNested,
        }
    }
}

/// One level of the stack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipmapLevel {
    level: u32,
    origin: Vec3,
    extent: f64,
    grid: u32,
}

impl ClipmapLevel {
    pub fn level(&self) -> u32 {
        self.level
    }

    /// Minimum corner of brick `(0, 0, 0)`, snapped to a whole brick.
    pub fn origin(&self) -> Vec3 {
        self.origin
    }

    /// World-space side of the cube.
    pub fn extent(&self) -> f64 {
        self.extent
    }

    pub fn grid(&self) -> u32 {
        self.grid
    }

    /// Voxel size: `extent / (7 * grid)`.
    pub fn cell_size(&self) -> f64 {
        self.extent / (f64::from(self.grid) * f64::from(crate::brickmap::BRICK_CELLS))
    }

    /// World-space brick side: seven cells.
    pub fn brick_size(&self) -> f64 {
        self.cell_size() * f64::from(crate::brickmap::BRICK_CELLS)
    }

    /// The level's full cube.
    pub fn aabb(&self) -> Aabb {
        Aabb::new(self.origin, self.origin + Vec3::splat(self.extent))
    }

    /// The level's planning domain (same cube, as a [`BrickmapDomain`]).
    pub fn domain(&self) -> Result<BrickmapDomain, BrickmapError> {
        BrickmapDomain::new(self.origin, self.grid, self.brick_size())
    }

    /// Brick coordinates containing `p`, or `None` outside the cube.
    pub fn brick_coords(&self, p: Vec3) -> Option<(u32, u32, u32)> {
        if !self.aabb().contains(p) {
            return None;
        }
        let local = (p - self.origin) / self.brick_size();
        // The cube's far face belongs to the last brick; `floor` would index
        // one past the end there.
        let clamp = |v: f64| (v.floor() as u32).min(self.grid - 1);
        Some((clamp(local.x), clamp(local.y), clamp(local.z)))
    }

    /// The brick's AABB, or `None` for coordinates outside the grid.
    pub fn brick_aabb(&self, coords: (u32, u32, u32)) -> Option<Aabb> {
        let (x, y, z) = coords;
        if x >= self.grid || y >= self.grid || z >= self.grid {
            return None;
        }
        let min =
            self.origin + Vec3::new(f64::from(x), f64::from(y), f64::from(z)) * self.brick_size();
        Some(Aabb::new(min, min + Vec3::splat(self.brick_size())))
    }

    /// Linear brick index of coordinates.
    pub fn brick_index(&self, coords: (u32, u32, u32)) -> u32 {
        let grid = self.grid;
        coords.0 + grid * (coords.1 + grid * coords.2)
    }

    /// Snap an origin for this level around `focus`: the cube is centred on the
    /// focus and its minimum corner moves in whole bricks.
    fn snap_origin(focus: Vec3, extent: f64, brick_size: f64) -> Vec3 {
        let min = focus - Vec3::splat(extent * 0.5);
        Vec3::new(
            (min.x / brick_size).round() * brick_size,
            (min.y / brick_size).round() * brick_size,
            (min.z / brick_size).round() * brick_size,
        )
    }
}

/// One contiguous stretch of a ray inside a level's owned region.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelSegment {
    /// Level index.
    pub level: u32,
    pub t_enter: f64,
    pub t_exit: f64,
}

impl LevelSegment {
    pub fn is_empty(&self) -> bool {
        self.t_exit <= self.t_enter
    }
}

/// Errors from the clipmap shape or its plan.
#[derive(Clone, Debug, PartialEq)]
pub enum ClipmapError {
    InvalidConfig(&'static str),
    /// The stacked plans need more atlas slots than the atlas has. Nothing is
    /// dropped: PLAN §5.2 requires a diagnostic instead of silent holes.
    AtlasCapacity {
        needed: usize,
        capacity: usize,
    },
    Brickmap(BrickmapError),
    /// An edit transaction was refused. The published stack is untouched.
    EditRejected {
        reason: String,
    },
}

impl std::fmt::Display for ClipmapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(reason) => write!(f, "invalid clipmap config: {reason}"),
            Self::AtlasCapacity { needed, capacity } => write!(
                f,
                "clipmap needs {needed} atlas slots, the atlas holds {capacity}"
            ),
            Self::Brickmap(error) => write!(f, "clipmap brickmap plan failed: {error}"),
            Self::EditRejected { reason } => write!(f, "edit rejected: {reason}"),
        }
    }
}

impl std::error::Error for ClipmapError {}

impl From<BrickmapError> for ClipmapError {
    fn from(error: BrickmapError) -> Self {
        Self::Brickmap(error)
    }
}

/// A stack of nested levels around a focus point.
#[derive(Clone, Debug, PartialEq)]
pub struct Clipmap {
    config: ClipmapConfig,
    focus: Vec3,
    levels: Vec<ClipmapLevel>,
}

impl Clipmap {
    /// A stack centred on the origin.
    pub fn new(config: ClipmapConfig) -> Result<Self, ClipmapError> {
        Self::around(config, Vec3::ZERO)
    }

    /// A stack centred on `focus`, with every origin snapped to its brick grid.
    pub fn around(config: ClipmapConfig, focus: Vec3) -> Result<Self, ClipmapError> {
        if !(config.base_extent.is_finite() && config.base_extent > 0.0) {
            return Err(ClipmapError::InvalidConfig(
                "base extent must be finite and positive",
            ));
        }
        if config.levels == 0 || config.levels > MAX_LEVELS {
            return Err(ClipmapError::InvalidConfig(
                "level count must be in 1..=MAX_LEVELS",
            ));
        }
        if config.grid != BRICK_GRID {
            return Err(ClipmapError::InvalidConfig(
                "clipmap levels use the 64 brick grid",
            ));
        }
        if !(config.focus_bias.is_finite() && (0.0..=1.0).contains(&config.focus_bias)) {
            return Err(ClipmapError::InvalidConfig(
                "focus bias must be a fraction in 0..=1",
            ));
        }
        if !focus.is_finite() {
            return Err(ClipmapError::InvalidConfig("focus is not finite"));
        }

        let mut levels = Vec::with_capacity(config.levels as usize);
        for level in 0..config.levels {
            let extent = config.base_extent * 2f64.powi(level as i32);
            // `extent / grid` would put 8 cells in a brick; a brick is 7 cells
            // covering 8 samples, so the brick side is `extent / grid` and the
            // cell is 7× smaller. This matches `BrickmapDomain::from_bounds`,
            // which sizes a domain as `side / cells` bricks.
            let brick_size = extent / f64::from(config.grid);
            levels.push(ClipmapLevel {
                level,
                origin: ClipmapLevel::snap_origin(focus, extent, brick_size),
                extent,
                grid: config.grid,
            });
        }

        Ok(Self {
            config,
            focus,
            levels,
        })
    }

    /// The stack around `eye`, biased forward by `config.focus_bias`.
    pub fn for_camera(
        config: ClipmapConfig,
        eye: Vec3,
        forward: Vec3,
    ) -> Result<Self, ClipmapError> {
        let focus = focus_point(config, eye, forward);
        Self::around(config, focus)
    }

    pub fn config(&self) -> ClipmapConfig {
        self.config
    }

    pub fn coverage(&self) -> Coverage {
        self.config.coverage
    }

    /// Number of independently streamed levels, leaving one complete fallback.
    pub fn region_levels(&self) -> usize {
        self.config.coverage.region_levels(self.levels.len())
    }

    /// Coarse grid fixed to the scene.
    pub fn world_fallback(&self) -> Option<&ClipmapLevel> {
        self.level(self.config.levels)
    }

    /// Keep a complete coarse copy of a finite scene behind the moving stack.
    pub fn with_world_fallback(mut self, bounds: Aabb) -> Result<Self, ClipmapError> {
        self.fit_world_fallback(bounds)?;
        Ok(self)
    }

    pub(crate) fn culls_inner(&self, index: usize) -> bool {
        // The pinned grid must contain the whole scene. Cells hidden by a
        // moving level at build time can be exposed after a recenter.
        index < self.config.levels as usize && self.coverage().culls_inner(index)
    }

    /// Add a fixed grid on the same world lattice as the moving levels.
    /// Its brick size starts at the coarsest moving brick size and grows by
    /// powers of two until the full scene and a one-brick margin fit.
    fn fit_world_fallback(&mut self, bounds: Aabb) -> Result<(), ClipmapError> {
        if !bounds.is_finite() && !bounds.is_empty() {
            self.levels.truncate(self.config.levels as usize);
            return Ok(());
        }
        if self
            .world_fallback()
            .is_some_and(|fallback| fallback_covers(fallback, bounds))
        {
            return Ok(());
        }
        let coarsest = &self.levels[self.config.levels as usize - 1];
        let mut extent = coarsest.extent();
        let centre = if bounds.is_empty() {
            Vec3::ZERO
        } else {
            bounds.center()
        };
        while extent.is_finite() {
            let fallback = ClipmapLevel {
                level: self.config.levels,
                origin: ClipmapLevel::snap_origin(
                    centre,
                    extent,
                    extent / f64::from(coarsest.grid()),
                ),
                extent,
                grid: coarsest.grid(),
            };
            if fallback.origin().is_finite() && fallback_covers(&fallback, bounds) {
                self.levels.truncate(self.config.levels as usize);
                self.levels.push(fallback);
                return Ok(());
            }
            extent *= 2.0;
        }
        Err(ClipmapError::InvalidConfig(
            "fixed fallback could not fit the scene bounds",
        ))
    }

    pub(crate) fn world_fallback_covers(&self, bounds: Aabb) -> bool {
        self.world_fallback()
            .is_none_or(|fallback| fallback_covers(fallback, bounds))
    }

    pub fn focus(&self) -> Vec3 {
        self.focus
    }

    pub fn levels(&self) -> &[ClipmapLevel] {
        &self.levels
    }

    pub fn level(&self, level: u32) -> Option<&ClipmapLevel> {
        self.levels.get(level as usize)
    }

    pub fn level_count(&self) -> u32 {
        self.levels.len() as u32
    }

    /// Ray distance the stack covers: half the coarsest level's extent.
    pub fn draw_distance(&self) -> f64 {
        self.levels
            .get(self.config.levels as usize - 1)
            .map(|level| level.extent * 0.5)
            .unwrap_or(0.0)
    }

    /// The union of every level's cube.
    pub fn aabb(&self) -> Aabb {
        self.levels
            .iter()
            .map(ClipmapLevel::aabb)
            .reduce(|a, b| a.union(&b))
            .unwrap_or_else(Aabb::empty)
    }

    /// Re-centre the stack on `focus`, re-snapping every origin. Returns true
    /// when at least one level moved.
    ///
    /// Movement is in whole bricks, so bricks already baked stay valid; Phase 7
    /// reuses them, while this phase rebuilds the stack.
    pub fn recenter(&mut self, focus: Vec3) -> bool {
        let mut moved = false;
        for level in &mut self.levels[..self.config.levels as usize] {
            let origin = ClipmapLevel::snap_origin(
                focus,
                level.extent,
                level.extent / f64::from(level.grid),
            );
            if origin != level.origin {
                level.origin = origin;
                moved = true;
            }
        }
        self.focus = focus;
        moved
    }

    /// True when `focus` would move at least one level to a different origin.
    pub fn needs_recenter(&self, focus: Vec3) -> bool {
        self.levels[..self.config.levels as usize]
            .iter()
            .any(|level| {
                ClipmapLevel::snap_origin(focus, level.extent, level.extent / f64::from(level.grid))
                    != level.origin
            })
    }

    /// Combine this stack's finer levels and focus with another recenter's
    /// coarser levels, provided their shared ring boundary is still nested.
    pub(crate) fn with_outer_levels(&self, outer: &Self, split: usize) -> Option<Self> {
        let child = self.levels[split - 1].aabb();
        let parent = outer.levels[split].aabb();
        if !parent.contains(child.min) || !parent.contains(child.max) {
            return None;
        }
        let mut mixed = self.clone();
        mixed.levels[split..].copy_from_slice(&outer.levels[split..]);
        Some(mixed)
    }

    /// Finest level whose cube contains `p`.
    pub fn level_for_point(&self, p: Vec3) -> Option<&ClipmapLevel> {
        self.levels.iter().find(|level| level.aabb().contains(p))
    }

    /// Whether `level` owns `p` under the configured coverage.
    ///
    /// Full nested grids own everything in their cube, so a point in the centre
    /// is "owned" by every level — the renderer tests fine levels first and
    /// stops at the first hit. Ring mode gives the finest containing level
    /// exclusive ownership; that is the predicate the planner uses to drop
    /// duplicated bricks.
    pub fn owns(&self, level: u32, p: Vec3) -> bool {
        match self.config.coverage {
            Coverage::FullNested => self
                .level(level)
                .is_some_and(|level| level.aabb().contains(p)),
            Coverage::Ring | Coverage::RingRegions(_) => self
                .level_for_point(p)
                .is_some_and(|owner| owner.level == level),
        }
    }

    /// Ray intervals to march, grouped fine-to-coarse.
    ///
    /// Full nested coverage returns one interval per level. Ring coverage
    /// subtracts level `L - 1`'s cube from level `L`, which can split an
    /// interval in two when the ray crosses the near shell face. The result is
    /// still ordered by level, and within a level by `t_enter`.
    pub fn ray_segments(&self, origin: Vec3, direction: Vec3, t_max: f64) -> Vec<LevelSegment> {
        let mut segments = Vec::new();
        if !(t_max.is_finite() && t_max > 0.0) || direction.length_squared() == 0.0 {
            return segments;
        }
        for (index, level) in self.levels.iter().enumerate() {
            let Some((t0, t1)) = slab(origin, direction, level.aabb()) else {
                continue;
            };
            let t_enter = t0.max(0.0);
            let t_exit = t1.min(t_max);
            if t_exit <= t_enter {
                continue;
            }
            if self.config.coverage == Coverage::FullNested || index == 0 {
                segments.push(LevelSegment {
                    level: level.level,
                    t_enter,
                    t_exit,
                });
                continue;
            }
            // Ring: own the shell outside the next finer level's actual cube.
            // Snapping moves each level by less than half a brick, but the
            // finer cube is still strictly inside the coarser one because each
            // level doubles, so subtracting the immediate neighbour is exact.
            let inner = self.levels[index - 1].aabb();
            let Some((a, b)) = slab(origin, direction, inner) else {
                segments.push(LevelSegment {
                    level: level.level,
                    t_enter,
                    t_exit,
                });
                continue;
            };
            if b <= t_enter || a >= t_exit {
                segments.push(LevelSegment {
                    level: level.level,
                    t_enter,
                    t_exit,
                });
                continue;
            }
            if t_enter < a {
                segments.push(LevelSegment {
                    level: level.level,
                    t_enter,
                    t_exit: a.min(t_exit),
                });
            }
            if b < t_exit {
                segments.push(LevelSegment {
                    level: level.level,
                    t_enter: b.max(t_enter),
                    t_exit,
                });
            }
        }
        segments.retain(|segment| !segment.is_empty());
        segments
    }
}

fn fallback_covers(fallback: &ClipmapLevel, bounds: Aabb) -> bool {
    let domain = fallback.aabb();
    let bounds = bounds.expand(fallback.brick_size());
    bounds.is_empty() || (domain.contains(bounds.min) && domain.contains(bounds.max))
}

/// Scenes no larger than this get a scene-fitted stack instead of the 32 m
/// world stack. Two metres of geometry on a 32 m base would be 0.5 m bricks,
/// while the single-cascade brickmap fits the same scene at 3 cm; the clipmap
/// must not be an accidental resolution regression on compact scenes.
pub const COMPACT_SCENE_EXTENT: f64 = 64.0;

/// The focus and shape a clipmap should use for `bounds`.
///
/// Large scenes keep the world stack (32 m base) centred on the eye. Compact
/// scenes are centred on their own bounds with a base extent a little larger
/// than the scene, so level 0 has comparable detail to a 64³ fit and the
/// camera sits inside a coarse level rather than above the whole stack.
pub fn fitted(bounds: &Aabb, eye: Vec3, levels: u32, coverage: Coverage) -> (ClipmapConfig, Vec3) {
    let extent = bounds.size().max_element();
    let config = ClipmapConfig {
        levels,
        coverage,
        ..ClipmapConfig::default()
    };
    if extent.is_finite() && extent > 0.0 && extent <= COMPACT_SCENE_EXTENT {
        let base_extent = (extent * 1.25).clamp(0.5, DEFAULT_BASE_EXTENT);
        (
            ClipmapConfig {
                base_extent,
                ..config
            },
            bounds.center(),
        )
    } else {
        (config, eye)
    }
}

/// Focus point for a camera: the eye plus a small forward bias.
pub fn focus_point(config: ClipmapConfig, eye: Vec3, forward: Vec3) -> Vec3 {
    if config.focus_bias <= 0.0 {
        return eye;
    }
    let direction = forward.normalize_or_zero();
    eye + direction * (config.focus_bias * config.base_extent)
}

/// Slab test for a ray against an AABB.
///
/// Returns `(t_enter, t_exit)` including negative hits, or `None` on a miss.
fn slab(origin: Vec3, direction: Vec3, aabb: Aabb) -> Option<(f64, f64)> {
    let mut t_enter = f64::NEG_INFINITY;
    let mut t_exit = f64::INFINITY;
    for axis in 0..3 {
        let o = origin[axis];
        let d = direction[axis];
        if d.abs() < 1e-12 {
            if o < aabb.min[axis] || o > aabb.max[axis] {
                return None;
            }
            continue;
        }
        let inv = 1.0 / d;
        let mut near = (aabb.min[axis] - o) * inv;
        let mut far = (aabb.max[axis] - o) * inv;
        if near > far {
            std::mem::swap(&mut near, &mut far);
        }
        t_enter = t_enter.max(near);
        t_exit = t_exit.min(far);
        if t_enter > t_exit {
            return None;
        }
    }
    Some((t_enter, t_exit))
}

/// The plans for one clipmap stack, with slots packed into one global range.
///
/// Level `L`'s slot `i` is global slot `slot_base[L] + i`. Slots are dense and
/// level-major, which is what lets the bake buffers, the metadata array, and the
/// shader's `slot` indices agree without an indirection table.
#[derive(Clone, Debug)]
pub struct ClipmapPlan {
    pub clipmap: Clipmap,
    /// One plan per level, slots local to the level.
    pub levels: Vec<BrickPlan>,
    /// Global slot of each level's slot 0.
    pub slot_base: Vec<u32>,
    /// Total slots across levels.
    pub total_slots: usize,
}

impl ClipmapPlan {
    /// Plan every level of `clipmap` for `scene`.
    ///
    /// Ring coverage filters out bricks that are wholly inside the next finer
    /// level's cube: the finer level is authoritative there, so baking them
    /// would only duplicate memory and work. Bricks straddling the shell
    /// boundary stay in both levels, which is the one-brick overlap PLAN §6.3
    /// uses against cracks.
    ///
    /// `atlas_capacity` is a slot count (use [`atlas_capacity`] for a cubic
    /// atlas side). Exceeding it is an error, never a silent drop.
    pub fn plan(
        scene: &Node,
        clipmap: Clipmap,
        atlas_capacity: usize,
    ) -> Result<Self, ClipmapError> {
        Self::plan_with_deferred_levels(scene, clipmap, atlas_capacity, 0)
    }

    /// Plan only the initially active levels. Deferred regional levels start
    /// unresolved and can be populated by the stream when higher detail is needed.
    pub fn plan_with_deferred_levels(
        scene: &Node,
        mut clipmap: Clipmap,
        atlas_capacity: usize,
        deferred_levels: usize,
    ) -> Result<Self, ClipmapError> {
        if deferred_levels > clipmap.region_levels() {
            return Err(ClipmapError::InvalidConfig(
                "deferred levels require regional fallback coverage",
            ));
        }
        if clipmap.world_fallback().is_some()
            || matches!(clipmap.coverage(), Coverage::RingRegions(count) if count >= clipmap.config.levels)
        {
            clipmap.fit_world_fallback(scene.aabb())?;
        }
        let mut levels = Vec::with_capacity(clipmap.levels.len());
        let mut slot_base = Vec::with_capacity(clipmap.levels.len());
        let mut total = 0usize;

        // One interned scene serves every level. Re-lowering per level used to
        // cost 4.2 ms each and the old `plan_bricks_in_domain` also built a
        // `BrickTree` and a deduplicated-tape table this renderer never uses.
        let first = clipmap
            .level(0)
            .ok_or(ClipmapError::InvalidConfig("clipmap has no level 0"))?
            .domain()?;
        let mut planner = CellPlanner::new(scene, first)?;

        for (index, level) in clipmap.levels.iter().enumerate() {
            let domain = level.domain()?;
            let plan = if index < deferred_levels {
                BrickPlan {
                    domain,
                    cells: vec![UNRESOLVED_SLOT; domain.capacity()],
                    brick_cells: Vec::new(),
                    candidate_count: 0,
                    tape_budget_exceeded: false,
                }
            } else {
                planner.reseat(domain)?;
                planner.plan_all()?
            };
            let plan = if clipmap.culls_inner(index) {
                let inner = clipmap.levels[index - 1].aabb();
                restrict_to_shell(plan, &inner)
            } else {
                plan
            };

            if total + plan.slots() > atlas_capacity {
                return Err(ClipmapError::AtlasCapacity {
                    needed: total + plan.slots(),
                    capacity: atlas_capacity,
                });
            }
            slot_base.push(total as u32);
            total += plan.slots();
            levels.push(plan);
        }

        Ok(Self {
            clipmap,
            levels,
            slot_base,
            total_slots: total,
        })
    }

    /// Bricks per level.
    pub fn level_slots(&self) -> Vec<usize> {
        self.levels.iter().map(BrickPlan::slots).collect()
    }

    /// Global slot range of one level.
    pub fn level_range(&self, level: u32) -> std::ops::Range<u32> {
        let index = level as usize;
        let base = self.slot_base[index];
        base..base + self.levels[index].slots() as u32
    }

    /// Atlas slots a cubic atlas of `side` texels per axis holds.
    pub fn atlas_capacity(side: u32) -> usize {
        atlas_capacity(side)
    }
}

/// Slots in a cubic R8 atlas with `side` texels per axis.
pub fn atlas_capacity(side: u32) -> usize {
    slots_for_atlas_side(side)
}

/// Drop bricks that lie wholly inside `inner`, keeping any that straddle the
/// boundary, and re-pack slots densely from zero.
fn restrict_to_shell(plan: BrickPlan, inner: &Aabb) -> BrickPlan {
    let mut cells = vec![EMPTY_SLOT; plan.cells.len()];
    let mut brick_cells = Vec::with_capacity(plan.brick_cells.len());
    for &cell in &plan.brick_cells {
        let brick = plan.brick_aabb(cell);
        let inside = brick.min.x >= inner.min.x
            && brick.min.y >= inner.min.y
            && brick.min.z >= inner.min.z
            && brick.max.x <= inner.max.x
            && brick.max.y <= inner.max.y
            && brick.max.z <= inner.max.z;
        if inside {
            continue;
        }
        let slot = brick_cells.len() as u32;
        cells[cell as usize] = slot;
        brick_cells.push(cell);
    }
    let slots = brick_cells.len();
    BrickPlan {
        domain: plan.domain,
        cells,
        brick_cells,
        candidate_count: slots,
        tape_budget_exceeded: false,
    }
}
