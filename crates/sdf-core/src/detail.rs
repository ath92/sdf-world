//! World-anchored fine patches and their runtime state (Phase 8).
//!
//! Patches replace the complete local field, not individual edits, and remain
//! resident independently of clipmap recenters. [`DetailPlan`] is the immutable
//! startup layout; [`DetailRuntime`] retains it together with the authoritative
//! per-patch map entries (including entries that are currently empty) and the
//! world-cell -> alias mapping that an edit revision needs.
//!
//! A changed fine lattice cell is planned and baked once per world cell; every
//! overlapping patch entry is then updated with the same global slot (or
//! `EMPTY_SLOT`) at commit. The patch BVH layout and map offsets never change
//! during field edits, so the renderer only uploads the touched map spans.

use crate::atlas::SlotAllocator;
use crate::bake::{ActivePolicy, active_edits_with, field_bounds};
use crate::brickmap::{BrickmapDomain, CellPlanner, EMPTY_SLOT};
use crate::dirty_region::project_dirty_regions;
use crate::edit::{EditList, EditOp};
use crate::edit_index::EditIndex;
use crate::math::{Aabb, Vec3};
use crate::platform::Clock;
use crate::revision::{EditChange, EditProof, PublishedBounds, RevisionScope};
use crate::scene::Node;
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub mod detection;

/// Bricks per axis in one fine patch tile.
pub const DETAIL_TILE_CELLS: u32 = 64;

#[derive(Clone, Debug)]
pub struct DetailPatch {
    pub origin: Vec3,
    pub dims: [u32; 3],
    /// Local fine slots, or EMPTY_SLOT (known empty, not coarse fallback).
    pub cells: Vec<u32>,
}
impl DetailPatch {
    pub fn bounds(&self, brick: f64) -> Aabb {
        Aabb::new(
            self.origin,
            self.origin
                + Vec3::new(
                    self.dims[0] as f64,
                    self.dims[1] as f64,
                    self.dims[2] as f64,
                ) * brick,
        )
    }
}

#[derive(Clone, Debug)]
pub struct DetailBatch {
    pub domain: BrickmapDomain,
    /// (domain-local cell, detail-local slot). Shared bricks are baked once.
    pub cells: Vec<(u32, u32)>,
}

#[derive(Clone, Debug, Default)]
pub struct DetailPlan {
    pub brick_size: f64,
    pub patches: Vec<DetailPatch>,
    pub batches: Vec<DetailBatch>,
    pub slots: usize,
}

impl DetailPlan {
    /// `max_slots` is a hard reservation limit. Fail before allocating GPU
    /// resources rather than silently dropping visible features under pressure.
    pub fn plan(
        scene: &Node,
        regions: &[Aabb],
        brick: f64,
        max_slots: usize,
    ) -> Result<Self, String> {
        if !brick.is_finite() || brick <= 0.0 {
            return Err("invalid detail brick size".into());
        }
        let mut result = Self {
            brick_size: brick,
            ..Self::default()
        };
        if regions.is_empty() {
            return Ok(result);
        }
        let tile = brick * f64::from(DETAIL_TILE_CELLS);
        let mut planner = CellPlannerCache::new();
        let mut slots = HashMap::<[i64; 3], u32>::new();
        for region in regions {
            if region.is_empty() || !region.min.is_finite() || !region.max.is_finite() {
                return Err("invalid detail region".into());
            }
            // One brick of padding keeps the feature away from replacement seams.
            let bounds = region.expand(brick);
            let lo = (bounds.min / tile).floor().as_i64vec3().to_array();
            let hi = (bounds.max / tile).floor().as_i64vec3().to_array();
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        let origin = Vec3::new(x as f64, y as f64, z as f64) * tile;
                        let domain = BrickmapDomain::new(origin, DETAIL_TILE_CELLS, brick)
                            .map_err(|e| e.to_string())?;
                        let planner = planner.get(scene, domain)?;
                        let min = ((bounds.min - origin) / brick)
                            .floor()
                            .clamp(Vec3::ZERO, Vec3::splat(f64::from(DETAIL_TILE_CELLS - 1)))
                            .as_uvec3()
                            .to_array();
                        let max = ((bounds.max - origin) / brick)
                            .floor()
                            .clamp(Vec3::ZERO, Vec3::splat(f64::from(DETAIL_TILE_CELLS - 1)))
                            .as_uvec3()
                            .to_array();
                        let dims = [
                            max[0] - min[0] + 1,
                            max[1] - min[1] + 1,
                            max[2] - min[2] + 1,
                        ];
                        let mut patch = DetailPatch {
                            origin: origin
                                + Vec3::new(min[0] as f64, min[1] as f64, min[2] as f64) * brick,
                            dims,
                            cells: vec![EMPTY_SLOT; (dims[0] * dims[1] * dims[2]) as usize],
                        };
                        let mut batch = DetailBatch {
                            domain,
                            cells: Vec::new(),
                        };
                        for cell in planner
                            .occupied_in_box(min, max)
                            .map_err(|e| e.to_string())?
                        {
                            let c = [cell % 64, (cell / 64) % 64, cell / 4096];
                            let key = [
                                x * 64 + c[0] as i64,
                                y * 64 + c[1] as i64,
                                z * 64 + c[2] as i64,
                            ];
                            let slot = if let Some(&slot) = slots.get(&key) {
                                slot
                            } else {
                                if slots.len() >= max_slots {
                                    return Err(format!(
                                        "detail needs more than {max_slots} reserved bricks"
                                    ));
                                }
                                let slot = slots.len() as u32;
                                slots.insert(key, slot);
                                batch.cells.push((cell, slot));
                                slot
                            };
                            let local = (c[0] - min[0])
                                + dims[0] * ((c[1] - min[1]) + dims[1] * (c[2] - min[2]));
                            patch.cells[local as usize] = slot;
                        }
                        result.patches.push(patch);
                        if !batch.cells.is_empty() {
                            result.batches.push(batch);
                        }
                    }
                }
            }
        }
        result.slots = slots.len();
        Ok(result)
    }
}

/// One patch's retained layout. `map_offset` is the entry's index in the flat
/// map that the GPU detail BVH leaves address.
#[derive(Clone, Debug)]
pub struct DetailPatchState {
    /// World fine-cell coordinate of the patch's first entry.
    pub origin_cell: [i64; 3],
    pub dims: [u32; 3],
    pub map_offset: usize,
}

impl DetailPatchState {
    pub fn bounds(&self, brick: f64) -> Aabb {
        let min = Vec3::from_array(self.origin_cell.map(|cell| cell as f64)) * brick;
        Aabb::new(
            min,
            min + Vec3::from_array(self.dims.map(f64::from)) * brick,
        )
    }

    /// Flat-map index of a patch entry, including entries that are empty.
    pub fn local_entry(&self, world: [i64; 3]) -> Option<usize> {
        self.contains(world)
    }

    /// Map-buffer index of a patch entry, including entries that are empty.
    pub fn entry(&self, world: [i64; 3]) -> Option<usize> {
        self.contains(world).map(|local| self.map_offset + local)
    }

    fn contains(&self, world: [i64; 3]) -> Option<usize> {
        let local = [
            world[0] - self.origin_cell[0],
            world[1] - self.origin_cell[1],
            world[2] - self.origin_cell[2],
        ];
        if (0..3).any(|axis| local[axis] < 0 || local[axis] >= self.dims[axis] as i64) {
            return None;
        }
        Some(
            (local[0] as usize)
                + self.dims[0] as usize
                    * ((local[1] as usize) + self.dims[1] as usize * local[2] as usize),
        )
    }
}

/// One fine brick that a revision needs baked.
#[derive(Clone, Debug, PartialEq)]
pub struct DetailBakeJob {
    /// Tile origin in fine cells, `world / 64`.
    pub tile: [i64; 3],
    /// Tile-local brick cell.
    pub cell: u32,
    /// Global atlas slot.
    pub slot: u32,
    /// Active edit ids in authoring order.
    pub active: Vec<u32>,
    /// Scene revision the active ids index.
    pub revision: u64,
    /// Conservative field interval over the baked brick, used by the
    /// outside-seed reuse proof on later revisions.
    pub bounds: (f64, f64),
}

/// A contiguous span of changed map entries, ready for a buffer upload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetailDelta {
    pub map_offset: usize,
    pub cells: Vec<u32>,
}

/// Planned edit work for the fine patches. The published map is untouched
/// until [`DetailRuntime::commit`].
#[derive(Clone, Debug, Default)]
pub struct PendingDetail {
    pub jobs: Vec<DetailBakeJob>,
    /// Next map state (published map with this revision's entries applied).
    pub map: Vec<u32>,
    pub deltas: Vec<DetailDelta>,
    /// Slots reserved from the shared allocator by this transaction.
    pub allocations: Vec<u32>,
    /// Slots this transaction replaces and retires at commit.
    pub leaving: Vec<u32>,
    /// Field intervals for the slots this transaction bakes.
    pub bounds: Vec<(u32, (f64, f64))>,
    dirty_tiles: Vec<[i64; 3]>,
}

struct DetailTile {
    cells: Vec<([i64; 3], usize)>,
    bounds: PublishedBounds,
}

impl DetailTile {
    fn refresh_bounds(&mut self, map: &[u32], slot_bounds: &HashMap<u32, (f64, f64)>) {
        // Include zero so one tile interval also protects unallocated cells.
        let (mut lo, mut hi) = (0.0_f64, 0.0_f64);
        self.bounds = PublishedBounds::SurfaceFree;
        for &(_, entry) in &self.cells {
            let slot = map[entry];
            if slot == EMPTY_SLOT {
                continue;
            }
            let Some(&(slot_lo, slot_hi)) = slot_bounds.get(&slot) else {
                self.bounds = PublishedBounds::Unknown;
                return;
            };
            lo = lo.min(slot_lo);
            hi = hi.max(slot_hi);
            self.bounds = PublishedBounds::Known(lo, hi);
        }
    }
}

/// Retained fine-patch layout plus its authoritative map state.
pub struct DetailRuntime {
    clock: Option<&'static dyn Clock>,
    brick_size: f64,
    tile_side: f64,
    patches: Vec<DetailPatchState>,
    /// Tile -> patches that cover it.
    tiles: HashMap<[i64; 3], Vec<usize>>,
    map: Vec<u32>,
    /// Slots the runtime owns at startup (the dense fine prefix).
    slots: usize,
    /// Startup bake work: (tile, cell, global slot) per distinct fine brick.
    initial: Vec<([i64; 3], u32, u32)>,
    /// Conservative field interval per baked fine slot.
    slot_bounds: HashMap<u32, (f64, f64)>,
    /// Fine lattice cells and published field intervals, grouped by 64³ tile.
    cells_by_tile: HashMap<[i64; 3], DetailTile>,
    /// Lowered scene reused across revisions and tiles. Building this from
    /// scratch per edit cost several milliseconds on the 1 500-edit world.
    planner: Option<CellPlanner>,
}

impl DetailRuntime {
    /// Adopt a planned layout and reserve its fine slots from the shared pool.
    ///
    /// At startup the clipmap allocates its dense slots first, so the fine
    /// slots form a contiguous prefix. Later patches may use arbitrary slots.
    pub fn from_plan(plan: &DetailPlan, allocator: &mut SlotAllocator) -> Result<Self, String> {
        let base = allocator
            .allocate_many(plan.slots)
            .map_err(|error| format!("detail slots: {error}"))?;
        let tile_side = plan.brick_size * f64::from(DETAIL_TILE_CELLS);
        let mut patches = Vec::with_capacity(plan.patches.len());
        let mut tiles: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        let mut map = Vec::new();
        for patch in &plan.patches {
            let origin_cell = [
                (patch.origin.x / plan.brick_size).round() as i64,
                (patch.origin.y / plan.brick_size).round() as i64,
                (patch.origin.z / plan.brick_size).round() as i64,
            ];
            let state = DetailPatchState {
                origin_cell,
                dims: patch.dims,
                map_offset: map.len(),
            };
            let tile = [
                origin_cell[0].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                origin_cell[1].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                origin_cell[2].div_euclid(i64::from(DETAIL_TILE_CELLS)),
            ];
            for &local in &patch.cells {
                map.push(if local == EMPTY_SLOT {
                    EMPTY_SLOT
                } else {
                    base[local as usize]
                });
            }
            tiles.entry(tile).or_default().push(patches.len());
            patches.push(state);
        }
        // A patch can start inside a tile; also index every tile it spans.
        for (index, patch) in patches.iter().enumerate() {
            let lo = [
                patch.origin_cell[0].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                patch.origin_cell[1].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                patch.origin_cell[2].div_euclid(i64::from(DETAIL_TILE_CELLS)),
            ];
            let hi = [
                (patch.origin_cell[0] + patch.dims[0] as i64 - 1)
                    .div_euclid(i64::from(DETAIL_TILE_CELLS)),
                (patch.origin_cell[1] + patch.dims[1] as i64 - 1)
                    .div_euclid(i64::from(DETAIL_TILE_CELLS)),
                (patch.origin_cell[2] + patch.dims[2] as i64 - 1)
                    .div_euclid(i64::from(DETAIL_TILE_CELLS)),
            ];
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        let entry = tiles.entry([x, y, z]).or_default();
                        if !entry.contains(&index) {
                            entry.push(index);
                        }
                    }
                }
            }
        }
        let mut initial = Vec::new();
        for batch in &plan.batches {
            let origin = batch.domain.origin();
            let tile = [
                (origin.x / tile_side).round() as i64,
                (origin.y / tile_side).round() as i64,
                (origin.z / tile_side).round() as i64,
            ];
            for &(cell, local) in &batch.cells {
                initial.push((tile, cell, base[local as usize]));
            }
        }
        let mut unique = BTreeMap::<[i64; 3], usize>::new();
        for (patch_index, patch) in patches.iter().enumerate() {
            let _ = patch_index;
            for z in 0..patch.dims[2] as i64 {
                for y in 0..patch.dims[1] as i64 {
                    for x in 0..patch.dims[0] as i64 {
                        let world = [
                            patch.origin_cell[0] + x,
                            patch.origin_cell[1] + y,
                            patch.origin_cell[2] + z,
                        ];
                        if let Some(entry) = patch.entry(world) {
                            unique.entry(world).or_insert(entry);
                        }
                    }
                }
            }
        }
        let mut cells_by_tile = HashMap::new();
        for (world, entry) in unique {
            let tile = [
                world[0].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                world[1].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                world[2].div_euclid(i64::from(DETAIL_TILE_CELLS)),
            ];
            cells_by_tile
                .entry(tile)
                .or_insert_with(|| DetailTile {
                    cells: Vec::new(),
                    bounds: PublishedBounds::Unknown,
                })
                .cells
                .push((world, entry));
        }
        Ok(Self {
            clock: None,
            brick_size: plan.brick_size,
            tile_side,
            patches,
            tiles,
            map,
            slots: plan.slots,
            initial,
            slot_bounds: HashMap::new(),
            cells_by_tile,
            planner: None,
        })
    }

    /// Provide a host clock for detail planning diagnostics.
    pub fn with_clock(mut self, clock: Option<&'static dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    pub fn brick_size(&self) -> f64 {
        self.brick_size
    }

    pub fn tile_side(&self) -> f64 {
        self.tile_side
    }

    pub fn patch_count(&self) -> usize {
        self.patches.len()
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn map(&self) -> &[u32] {
        &self.map
    }

    pub fn map_len(&self) -> usize {
        self.map.len()
    }

    pub fn patch_layout(&self) -> &[DetailPatchState] {
        &self.patches
    }

    /// Whether the union of the published patch layouts covers the box.
    pub fn covers(&self, region: Aabb) -> bool {
        if !region.is_finite() || region.is_empty() {
            return false;
        }
        if self.patches.iter().any(|patch| {
            let bounds = patch.bounds(self.brick_size);
            bounds.contains(region.min) && bounds.contains(region.max)
        }) {
            return true;
        }
        let lo = (region.min / self.brick_size).floor().as_i64vec3();
        let hi = ((region.max / self.brick_size).ceil().as_i64vec3() - glam::I64Vec3::ONE).max(lo);
        let tile_cells = i64::from(DETAIL_TILE_CELLS);
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let tile = [x, y, z].map(|cell| cell.div_euclid(tile_cells));
                    if self.tiles.get(&tile).is_none_or(|patches| {
                        patches
                            .iter()
                            .all(|&patch| self.patches[patch].entry([x, y, z]).is_none())
                    }) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Startup bake jobs, one per distinct fine brick.
    pub fn startup_jobs(
        &self,
        list: &EditList,
        index: &EditIndex,
        revision: u64,
        lipschitz: f64,
    ) -> Result<Vec<DetailBakeJob>, String> {
        self.initial_jobs(list, index, revision, lipschitz, 0, self.initial.len())
    }

    /// Build a bounded slice of the startup work in its original tile order.
    pub fn initial_jobs(
        &self,
        list: &EditList,
        index: &EditIndex,
        revision: u64,
        lipschitz: f64,
        start: usize,
        count: usize,
    ) -> Result<Vec<DetailBakeJob>, String> {
        let end = start.saturating_add(count).min(self.initial.len());
        let mut jobs = Vec::with_capacity(end.saturating_sub(start));
        for &(tile, cell, slot) in self.initial.get(start..end).unwrap_or_default() {
            let domain = self.tile_domain(tile)?;
            let active = active_edits_with(list, index, &domain, cell, ActivePolicy::Interval);
            let bounds = field_bounds(list, &active, &domain.brick_aabb(cell), lipschitz);
            jobs.push(DetailBakeJob {
                tile,
                cell,
                slot,
                active,
                revision,
                bounds,
            });
        }
        Ok(jobs)
    }

    /// The new slots have never appeared in a published map.
    pub fn release_unpublished(&self, allocator: &mut SlotAllocator) {
        for &(_, _, slot) in &self.initial {
            debug_assert!(allocator.is_in_use(slot));
            let _ = allocator.free(slot);
        }
    }

    /// Publish an independently prepared set of patches from the same
    /// revision and lattice. Overlaps agree in world space; future edits
    /// replace all aliases together.
    pub fn append_baked(&mut self, other: Self) {
        assert_eq!(self.brick_size, other.brick_size);
        let patch_base = self.patches.len();
        let map_base = self.map.len();
        self.patches
            .extend(other.patches.into_iter().map(|mut patch| {
                patch.map_offset += map_base;
                patch
            }));
        self.map.extend(other.map);
        self.slots += other.slots;
        self.slot_bounds.extend(other.slot_bounds);
        for (tile, patches) in other.tiles {
            self.tiles
                .entry(tile)
                .or_default()
                .extend(patches.into_iter().map(|patch| patch_base + patch));
        }
        for (tile, added) in other.cells_by_tile {
            let state = self
                .cells_by_tile
                .entry(tile)
                .or_insert_with(|| DetailTile {
                    cells: Vec::new(),
                    bounds: PublishedBounds::Unknown,
                });
            state.cells.extend(
                added
                    .cells
                    .into_iter()
                    .map(|(world, entry)| (world, entry + map_base)),
            );
            state.cells.sort_by_key(|&(world, _)| world);
            state.cells.dedup_by_key(|(world, _)| *world);
            state.refresh_bounds(&self.map, &self.slot_bounds);
        }
    }

    /// Record the intervals of baked fine slots so later revisions can prove a
    /// retained cell unchanged outside the edit's influence box.
    pub fn record_bounds(&mut self, jobs: &[DetailBakeJob]) {
        for job in jobs {
            self.slot_bounds.insert(job.slot, job.bounds);
        }
        for tile in self.cells_by_tile.values_mut() {
            tile.refresh_bounds(&self.map, &self.slot_bounds);
        }
    }

    /// Baked fine slots and their retained intervals, for tests and diagnostics.
    pub fn tracked_bounds(&self) -> usize {
        self.slot_bounds.len()
    }

    /// Add one world cell to the per-tile dirty set.
    fn mark_world(world: [i64; 3], cells: &mut BTreeMap<[i64; 3], BTreeSet<u32>>) {
        let tile = [
            world[0].div_euclid(i64::from(DETAIL_TILE_CELLS)),
            world[1].div_euclid(i64::from(DETAIL_TILE_CELLS)),
            world[2].div_euclid(i64::from(DETAIL_TILE_CELLS)),
        ];
        let local = [
            world[0] - tile[0] * i64::from(DETAIL_TILE_CELLS),
            world[1] - tile[1] * i64::from(DETAIL_TILE_CELLS),
            world[2] - tile[2] * i64::from(DETAIL_TILE_CELLS),
        ];
        let cell = local[0] as u32
            + DETAIL_TILE_CELLS * (local[1] as u32 + DETAIL_TILE_CELLS * local[2] as u32);
        cells.entry(tile).or_default().insert(cell);
    }

    /// Resolve which patch entries an edit revision changes, bake each changed
    /// world cell once, and stage every alias update.
    ///
    /// A conservative scope invalidates every patch cell. A local or batch
    /// scope seeds from the changes' old/new influence boxes and then proves
    /// every other resident fine cell unchanged with the same interval
    /// dominance the clipmap levels use: a union operand farther than the
    /// stored maximum or a subtraction operand below the stored minimum is
    /// inert when the gap exceeds its blend radius. Cells without a recorded
    /// interval are conservatively rebound.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_changes(
        &mut self,
        scene: &Node,
        list: &EditList,
        index: &EditIndex,
        changes: &[EditChange],
        scope: RevisionScope,
        lipschitz: f64,
        revision: u64,
        proof_edits: &[(EditOp, Node)],
        allocator: &mut SlotAllocator,
    ) -> Result<PendingDetail, String> {
        let profile = std::env::var_os("SDF_DETAIL_PROFILE").is_some();
        let clock = self.clock.filter(|_| profile);
        let started = clock.map(Clock::now);
        let profile_elapsed_ms = || {
            clock.zip(started).map_or(0.0, |(clock, start)| {
                clock.elapsed_since(start).as_secs_f64() * 1000.0
            })
        };
        let next_map = self.map.clone();
        let profile_map = profile_elapsed_ms();
        let mut cells: BTreeMap<[i64; 3], BTreeSet<u32>> = BTreeMap::new();
        if scope == RevisionScope::Unchanged {
            return Ok(PendingDetail {
                map: next_map,
                ..Default::default()
            });
        }
        let conservative = scope == RevisionScope::Conservative || changes.is_empty();

        if conservative {
            for patch in &self.patches {
                for z in 0..patch.dims[2] {
                    for y in 0..patch.dims[1] {
                        for x in 0..patch.dims[0] {
                            let world = [
                                patch.origin_cell[0] + x as i64,
                                patch.origin_cell[1] + y as i64,
                                patch.origin_cell[2] + z as i64,
                            ];
                            let tile = [
                                world[0].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                                world[1].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                                world[2].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                            ];
                            let local = [
                                world[0] - tile[0] * i64::from(DETAIL_TILE_CELLS),
                                world[1] - tile[1] * i64::from(DETAIL_TILE_CELLS),
                                world[2] - tile[2] * i64::from(DETAIL_TILE_CELLS),
                            ];
                            let cell = local[0] as u32
                                + DETAIL_TILE_CELLS
                                    * (local[1] as u32 + DETAIL_TILE_CELLS * local[2] as u32);
                            cells.entry(tile).or_default().insert(cell);
                        }
                    }
                }
            }
        } else {
            let influences: Vec<Aabb> = changes
                .iter()
                .flat_map(|change| change.old_aabb.into_iter().chain(change.new_aabb))
                .collect();
            if influences.is_empty() {
                return Ok(PendingDetail {
                    map: next_map,
                    ..Default::default()
                });
            }
            for &tile in self.tiles.keys() {
                let domain = self.tile_domain(tile)?;
                let projected = project_dirty_regions(&domain, &influences)
                    .map_err(|error| error.to_string())?;
                for region in projected {
                    for z in region.min[2]..=region.max[2] {
                        for y in region.min[1]..=region.max[1] {
                            for x in region.min[0]..=region.max[0] {
                                let cell = x + DETAIL_TILE_CELLS * (y + DETAIL_TILE_CELLS * z);
                                cells.entry(tile).or_default().insert(cell);
                            }
                        }
                    }
                }
            }
        }

        if !conservative && !proof_edits.is_empty() {
            let edit_proofs: Vec<_> = proof_edits
                .iter()
                .map(|(op, node)| EditProof::new(*op, node))
                .collect();
            for (&tile, detail) in &self.cells_by_tile {
                let domain = self.tile_domain(tile)?;
                let origin = domain.origin();
                let world_tile = Aabb::new(origin, origin + Vec3::splat(self.tile_side));
                let clean = edit_proofs
                    .iter()
                    .all(|proof| proof.leaves_unchanged(&world_tile, detail.bounds));
                if clean {
                    continue;
                }
                for &(world, entry) in &detail.cells {
                    let origin = Vec3::new(world[0] as f64, world[1] as f64, world[2] as f64)
                        * self.brick_size;
                    let brick = Aabb::new(origin, origin + Vec3::splat(self.brick_size));
                    let slot = next_map[entry];
                    let published = if slot == EMPTY_SLOT {
                        PublishedBounds::SurfaceFree
                    } else {
                        match self.slot_bounds.get(&slot).copied() {
                            Some((lo, hi)) => PublishedBounds::Known(lo, hi),
                            None => PublishedBounds::Unknown,
                        }
                    };
                    let clean = edit_proofs
                        .iter()
                        .all(|proof| proof.leaves_unchanged(&brick, published));
                    if !clean {
                        Self::mark_world(world, &mut cells);
                    }
                }
            }
        }

        let profile_seed = profile_elapsed_ms();
        // Drop cells that no patch covers; they belong to the coarse clipmap.
        for (tile, set) in &mut cells {
            let patches = match self.tiles.get(tile) {
                Some(patches) => patches,
                None => {
                    set.clear();
                    continue;
                }
            };
            set.retain(|cell| {
                let local = [
                    (cell % DETAIL_TILE_CELLS) as i64,
                    ((cell / DETAIL_TILE_CELLS) % DETAIL_TILE_CELLS) as i64,
                    (cell / (DETAIL_TILE_CELLS * DETAIL_TILE_CELLS)) as i64,
                ];
                let world = [
                    tile[0] * i64::from(DETAIL_TILE_CELLS) + local[0],
                    tile[1] * i64::from(DETAIL_TILE_CELLS) + local[1],
                    tile[2] * i64::from(DETAIL_TILE_CELLS) + local[2],
                ];
                patches
                    .iter()
                    .any(|&patch| self.patches[patch].contains(world).is_some())
            });
        }
        cells.retain(|_, set| !set.is_empty());
        let profile_filter = profile_elapsed_ms();

        let mut pending = PendingDetail {
            map: next_map,
            ..Default::default()
        };
        if let Some(planner) = self.planner.as_mut() {
            planner
                .rebind_scene(scene)
                .map_err(|error| error.to_string())?;
        }
        let mut tile_plans = Vec::with_capacity(cells.len());
        let mut needed = 0;
        for (tile, set) in cells {
            let domain = self.tile_domain(tile)?;
            if let Some(planner) = self.planner.as_mut() {
                planner.reseat(domain).map_err(|error| error.to_string())?;
            } else {
                self.planner =
                    Some(CellPlanner::new(scene, domain).map_err(|error| error.to_string())?);
            }
            let planner = self.planner.as_mut().expect("planner installed");
            let min = [
                set.iter().map(|c| c % DETAIL_TILE_CELLS).min().unwrap_or(0),
                set.iter()
                    .map(|c| (c / DETAIL_TILE_CELLS) % DETAIL_TILE_CELLS)
                    .min()
                    .unwrap_or(0),
                set.iter()
                    .map(|c| c / (DETAIL_TILE_CELLS * DETAIL_TILE_CELLS))
                    .min()
                    .unwrap_or(0),
            ];
            let max = [
                set.iter().map(|c| c % DETAIL_TILE_CELLS).max().unwrap_or(0),
                set.iter()
                    .map(|c| (c / DETAIL_TILE_CELLS) % DETAIL_TILE_CELLS)
                    .max()
                    .unwrap_or(0),
                set.iter()
                    .map(|c| c / (DETAIL_TILE_CELLS * DETAIL_TILE_CELLS))
                    .max()
                    .unwrap_or(0),
            ];
            // A batched `CellPlanner::occupied` over `set` was tried on
            // 2026-11-19; the projected candidate set is large, so the batch
            // descent did not beat this box descent. Shrink the set with a
            // finer proof before retrying.
            let mut occupied: Vec<u32> = planner
                .occupied_in_box(min, max)
                .map_err(|error| error.to_string())?
                .into_iter()
                .filter(|cell| set.contains(cell))
                .collect();
            occupied.sort_unstable();
            needed += occupied.len();
            tile_plans.push((tile, set, domain, occupied));
        }

        // Reserve the complete revision once all fallible tile planning has
        // finished. A rejected revision cannot strand any unpublished slots.
        pending.allocations = allocator
            .allocate_many(needed)
            .map_err(|error| format!("detail edit slots: {error}"))?;
        let mut slots = pending.allocations.iter().copied();
        let mut dirty_spans: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        for (tile, set, domain, occupied) in tile_plans {
            pending.dirty_tiles.push(tile);
            let mut slot_for = HashMap::new();
            for (cell, slot) in occupied.into_iter().zip(&mut slots) {
                slot_for.insert(cell, slot);
                let active = active_edits_with(list, index, &domain, cell, ActivePolicy::Interval);
                let bounds = field_bounds(list, &active, &domain.brick_aabb(cell), lipschitz);
                pending.bounds.push((slot, bounds));
                pending.jobs.push(DetailBakeJob {
                    tile,
                    cell,
                    slot,
                    active,
                    revision,
                    bounds,
                });
            }

            for &cell in &set {
                let local = [
                    (cell % DETAIL_TILE_CELLS) as i64,
                    ((cell / DETAIL_TILE_CELLS) % DETAIL_TILE_CELLS) as i64,
                    (cell / (DETAIL_TILE_CELLS * DETAIL_TILE_CELLS)) as i64,
                ];
                let world = [
                    tile[0] * i64::from(DETAIL_TILE_CELLS) + local[0],
                    tile[1] * i64::from(DETAIL_TILE_CELLS) + local[1],
                    tile[2] * i64::from(DETAIL_TILE_CELLS) + local[2],
                ];
                let new_slot = slot_for.get(&cell).copied().unwrap_or(EMPTY_SLOT);
                let patches = self.tiles.get(&tile).cloned().unwrap_or_default();
                for patch_index in patches {
                    let patch = &self.patches[patch_index];
                    let Some(local_index) = patch.contains(world) else {
                        continue;
                    };
                    let entry = patch.map_offset + local_index;
                    let old = pending.map[entry];
                    if old == new_slot {
                        continue;
                    }
                    if old != EMPTY_SLOT {
                        pending.leaving.push(old);
                    }
                    pending.map[entry] = new_slot;
                    let span = dirty_spans.entry(patch_index).or_insert((usize::MAX, 0));
                    span.0 = span.0.min(local_index);
                    span.1 = span.1.max(local_index);
                }
            }
        }
        debug_assert!(slots.next().is_none());
        pending.leaving.sort_unstable();
        pending.leaving.dedup();
        // The changed entries are known from the loop above, so publication
        // does not need to scan every patch's whole map to find them. This is
        // the difference between a few microseconds and several milliseconds
        // per animated edit on a world with thousands of fine bricks.
        let profile_plan = profile_elapsed_ms();
        pending.deltas = dirty_spans
            .into_iter()
            .map(|(patch_index, (first, last))| {
                let start = self.patches[patch_index].map_offset;
                let offset = start + first;
                let count = last - first + 1;
                DetailDelta {
                    map_offset: offset,
                    cells: pending.map[offset..offset + count].to_vec(),
                }
            })
            .collect();
        if profile {
            eprintln!(
                "detail profile: map {profile_map:.1} · seed {profile_seed:.1} · filter                  {profile_filter:.1} · plan+bake {profile_plan:.1} · total {:.1} ms · {} cells",
                profile_elapsed_ms(),
                pending.jobs.len(),
            );
        }
        Ok(pending)
    }

    /// Apply a pending revision and return the map spans the GPU must upload.
    pub fn commit(&mut self, pending: PendingDetail) -> Vec<DetailDelta> {
        for slot in &pending.leaving {
            self.slot_bounds.remove(slot);
        }
        for (slot, bounds) in &pending.bounds {
            self.slot_bounds.insert(*slot, *bounds);
        }
        self.map = pending.map;
        for tile in pending.dirty_tiles {
            if let Some(tile) = self.cells_by_tile.get_mut(&tile) {
                tile.refresh_bounds(&self.map, &self.slot_bounds);
            }
        }
        pending.deltas
    }

    /// Retire every slot a failed transaction reserved.
    pub fn abort(&self, pending: PendingDetail, allocator: &mut SlotAllocator) -> usize {
        let mut reclaimed = 0;
        for slot in pending.allocations {
            if allocator.is_in_use(slot) && allocator.retire(slot).is_ok() {
                reclaimed += 1;
            }
        }
        reclaimed
    }

    fn tile_domain(&self, tile: [i64; 3]) -> Result<BrickmapDomain, String> {
        BrickmapDomain::new(
            Vec3::new(tile[0] as f64, tile[1] as f64, tile[2] as f64) * self.tile_side,
            DETAIL_TILE_CELLS,
            self.brick_size,
        )
        .map_err(|error| error.to_string())
    }
}

/// One planner re-seated per tile, used only by the immutable startup plan.
struct CellPlannerCache {
    planner: Option<CellPlanner>,
}

impl CellPlannerCache {
    fn new() -> Self {
        Self { planner: None }
    }

    fn get(&mut self, scene: &Node, domain: BrickmapDomain) -> Result<&mut CellPlanner, String> {
        if let Some(planner) = self.planner.as_mut() {
            planner.reseat(domain).map_err(|error| error.to_string())?;
        } else {
            self.planner =
                Some(CellPlanner::new(scene, domain).map_err(|error| error.to_string())?);
        }
        Ok(self.planner.as_mut().expect("planner installed"))
    }
}
