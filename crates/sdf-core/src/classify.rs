//! Conservative brick classification over the ordered edit list.
//!
//! This is the CPU reference for the GPU classifier in
//! [`docs/gpu-brick-classification.md`]. It answers the two questions the
//! streaming planner asks about a candidate brick, with the same predicate the
//! bake's active-list pruner uses:
//!
//! 1. **Does the brick contain a surface?** Fold the edit list over the brick's
//!    *exact* AABB and test whether the resulting interval reaches zero.
//! 2. **Which edits can change its samples?** Fold over `prune_domain` (the
//!    exact box plus [`PRUNE_MARGIN_H`] voxels) and keep every edit the
//!    interval-dominance rule cannot prove inert.
//!
//! The two boxes are deliberately different. The exact box keeps the
//! conservative occupancy set small; the expanded box mirrors the CPU's
//! active-list policy so the two paths can be compared directly. Using the
//! expanded box for occupancy would keep a five-voxel shell of extra bricks
//! around every surface, and using the exact box for the active list would make
//! a policy difference indistinguishable from a bug.
//!
//! ### The hierarchy
//!
//! Folding the whole list per brick is `cells × edits`; the classifier instead
//! refines aligned blocks, exactly as the CPU octree does:
//!
//! ```text
//! 8³-brick block   fold full list
//!   └─ 2³-brick block   fold the parent's occupancy/active lists
//!       └─ 1³ brick      fold the parent's lists
//! ```
//!
//! A block's lists are a sound superset for every descendant (the
//! parent-superset lemma in §2.4): an edit dropped at the parent was proven
//! inert over a box that contains the child, so the child cannot need it. That
//! is what keeps the refinement cost in the single digits of edits per brick
//! instead of the full list.
//!
//! The records returned here (`CellOut`) are the CPU analogue of the GPU's
//! `CellOut` scratch: the active list a bake consumes, the exact-box enclosure
//! the next revision's reuse proof publishes, and the occupied flag. The shader
//! uses the same ordered fold, with wider conservative bounds for smooth
//! operators (up to k/4 per step) than the CPU's monotone endpoint bounds.

use std::collections::BTreeMap;

use crate::bake::{fold_interval, undominated_interval};
use crate::brickmap::{BRICK_GRID, BrickmapDomain, PRUNE_MARGIN_H};
use crate::edit::{EditId, EditList};
use crate::interval::Interval;
use crate::math::{Aabb, Vec3};

/// Bricks per axis in a coarse block: 512 bricks per block at the 64³ grid.
pub const BLOCK_BRICKS: u32 = 8;
/// Bricks per axis in a refinement block: 8 bricks, folded under its parent.
pub const MID_BRICKS: u32 = 2;

/// Slack on the zero test, in voxels. Mirrors the planner's `ZERO_MARGIN_H`.
pub const ZERO_MARGIN_H: f64 = 1e-3;

/// The result of folding one block or cell over its two boxes.
#[derive(Clone, Debug, PartialEq)]
pub struct BoxFold {
    /// Exact-box enclosure of the field over the query box.
    pub occ_acc: Interval,
    /// True when `occ_acc` reaches zero within the planner's slack.
    pub occupied: bool,
    /// Occupancy list kept for the children's occupancy fold.
    ///
    /// Only populated for diagnostics and tests; the GPU writes it to the
    /// block record. A cell keeps only its active list.
    pub occ_ids: Vec<EditId>,
    /// Enclosure produced by the active fold over the expanded box. It is the
    /// identity (`+inf`) when the box does not occupy.
    pub active_acc: Interval,
    /// Active edits, strictly ascending, for the bake.
    pub active_ids: Vec<EditId>,
}

impl BoxFold {
    fn empty() -> Self {
        Self {
            occ_acc: Interval::new(f64::INFINITY, f64::INFINITY),
            occupied: false,
            occ_ids: Vec::new(),
            active_acc: Interval::new(f64::INFINITY, f64::INFINITY),
            active_ids: Vec::new(),
        }
    }
}

/// One classified candidate brick.
#[derive(Clone, Debug, PartialEq)]
pub struct CellOut {
    /// Window-local cell index on the level.
    pub cell: u32,
    /// Exact-box enclosure. Also the published conservative bound for the
    /// reuse proof when the cell is occupied.
    pub occ_acc: Interval,
    /// Whether the cell contains a surface.
    pub occupied: bool,
    /// Active edits for the bake, ascending.
    pub active: Vec<EditId>,
}

/// Work counts, for the cost model in §10 and for shadow-mode diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassifyWork {
    /// Coarse blocks folded (P1 invocations).
    pub blocks: u64,
    /// Refinement blocks folded (P2 invocations).
    pub mids: u64,
    /// Candidate cells folded (P3 invocations).
    pub cells: u64,
    /// Refs examined by the coarse folds, both lists.
    pub block_edit_touches: u64,
    /// Refs examined by the refinement folds.
    pub mid_edit_touches: u64,
    /// Refs examined by the cell folds.
    pub cell_edit_touches: u64,
}

impl ClassifyWork {
    /// Every ref examined across the three levels.
    pub fn edit_touches(&self) -> u64 {
        self.block_edit_touches + self.mid_edit_touches + self.cell_edit_touches
    }
}

/// A classified candidate set, in the input candidate order.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassifiedCells {
    pub cells: Vec<CellOut>,
    pub work: ClassifyWork,
}

/// Fold `occ_refs` over the exact box and, if it occupies, `act_refs` over the
/// expanded box.
///
/// This is the shader's `classify_box` with the two parent lists passed
/// explicitly. The top of the hierarchy passes the full list through both
/// arguments.
pub fn classify_box(
    list: &EditList,
    occ_box: &Aabb,
    act_box: &Aabb,
    occ_refs: &[EditId],
    act_refs: &[EditId],
    h: f64,
) -> BoxFold {
    let mut result = BoxFold::empty();
    let edits = list.edits();
    let mut acc = result.occ_acc;
    let mut mapped = crate::bounds::MappedBounds::default();
    for &id in occ_refs {
        let edit = &edits[id as usize];
        let Some(interval) = undominated_interval(
            edit,
            acc,
            occ_box,
            list.has_distance_bound(id as usize),
            &mut mapped,
        ) else {
            continue;
        };
        result.occ_ids.push(id);
        acc = fold_interval(acc, edit.op, interval);
    }
    result.occ_acc = acc;
    result.occupied = touches_zero(acc, h);
    if !result.occupied {
        // Nothing below the block can contain a surface, so the active fold is
        // skipped entirely. Most blocks of a level take this path.
        return result;
    }

    let mut active_acc = result.active_acc;
    for &id in act_refs {
        let edit = &edits[id as usize];
        let Some(interval) = undominated_interval(
            edit,
            active_acc,
            act_box,
            list.has_distance_bound(id as usize),
            &mut mapped,
        ) else {
            continue;
        };
        result.active_ids.push(id);
        active_acc = fold_interval(active_acc, edit.op, interval);
    }
    result.active_acc = active_acc;
    result
}

/// Classify one brick directly, without the block hierarchy.
///
/// This is the reference the hierarchical path is tested against (§7.1 test 4).
pub fn classify_cell(list: &EditList, domain: &BrickmapDomain, cell: u32) -> CellOut {
    let h = domain.h();
    let box_ = domain.brick_aabb(cell);
    let act_box = box_.expand(h * PRUNE_MARGIN_H);
    let all: Vec<EditId> = (0..list.len() as EditId).collect();
    let fold = classify_box(list, &box_, &act_box, &all, &all, h);
    CellOut {
        cell,
        occ_acc: fold.occ_acc,
        occupied: fold.occupied,
        active: fold.active_ids,
    }
}

/// Classify a candidate set through the `8³ → 2³ → 1³` hierarchy.
///
/// `candidates` are window-local cell indices; duplicates are collapsed, and
/// the result preserves first-occurrence order. The returned records are the
/// GPU path's `CellOut` plus its job inputs: occupied cells carry the active
/// list a bake needs and the exact-box enclosure to publish.
pub fn classify_cells(
    list: &EditList,
    domain: &BrickmapDomain,
    candidates: &[u32],
) -> ClassifiedCells {
    let mut work = ClassifyWork::default();
    let capacity = domain.capacity() as u32;
    let mut seen = vec![false; capacity as usize];
    // Unique candidates in first-occurrence order: the output has one record
    // per candidate brick, and the GPU's compact ordinal is that order.
    let mut unique: Vec<u32> = Vec::with_capacity(candidates.len());
    // Coarse block -> (output index, cell) pairs for the candidates it holds.
    let mut blocks: BTreeMap<[u32; 3], Vec<(usize, u32)>> = BTreeMap::new();
    for &cell in candidates {
        if cell >= capacity || seen[cell as usize] {
            continue;
        }
        seen[cell as usize] = true;
        let slot = unique.len();
        unique.push(cell);
        let (x, y, z) = domain.coords(cell);
        let key = [x / BLOCK_BRICKS, y / BLOCK_BRICKS, z / BLOCK_BRICKS];
        blocks.entry(key).or_default().push((slot, cell));
    }
    let mut cells: Vec<Option<CellOut>> = vec![None; unique.len()];

    let h = domain.h();
    let margin = h * PRUNE_MARGIN_H;
    let all: Vec<EditId> = (0..list.len() as EditId).collect();
    for (key, members) in blocks {
        let min = [
            key[0] * BLOCK_BRICKS,
            key[1] * BLOCK_BRICKS,
            key[2] * BLOCK_BRICKS,
        ];
        let occ_box = aligned_box(domain, min, BLOCK_BRICKS);
        let act_box = occ_box.expand(margin);
        let block = classify_box(list, &occ_box, &act_box, &all, &all, h);
        work.blocks += 1;
        work.block_edit_touches += (all.len() * if block.occupied { 2 } else { 1 }) as u64;
        if !block.occupied {
            for &(slot, cell) in &members {
                cells[slot] = Some(CellOut {
                    cell,
                    occ_acc: block.occ_acc,
                    occupied: false,
                    active: Vec::new(),
                });
            }
            continue;
        }

        // P2: only the 2³ blocks that actually hold a candidate are refined.
        // The GPU additionally rejects children whose box misses the dirty
        // box; here the candidate list already did that work.
        let mut mids: BTreeMap<[u32; 3], Vec<(usize, u32)>> = BTreeMap::new();
        for &(slot, cell) in &members {
            let (x, y, z) = domain.coords(cell);
            let mid = [x / MID_BRICKS, y / MID_BRICKS, z / MID_BRICKS];
            mids.entry(mid).or_default().push((slot, cell));
        }
        for (mid_key, mid_members) in mids {
            let mid_min = [
                mid_key[0] * MID_BRICKS,
                mid_key[1] * MID_BRICKS,
                mid_key[2] * MID_BRICKS,
            ];
            let mid_box = aligned_box(domain, mid_min, MID_BRICKS);
            let mid_act_box = mid_box.expand(margin);
            let mid = classify_box(
                list,
                &mid_box,
                &mid_act_box,
                &block.occ_ids,
                &block.active_ids,
                h,
            );
            work.mids += 1;
            work.mid_edit_touches += (block.occ_ids.len() + block.active_ids.len()) as u64;
            if !mid.occupied {
                for &(slot, cell) in &mid_members {
                    cells[slot] = Some(CellOut {
                        cell,
                        occ_acc: mid.occ_acc,
                        occupied: false,
                        active: Vec::new(),
                    });
                }
                continue;
            }

            for &(slot, cell) in &mid_members {
                let cell_box = domain.brick_aabb(cell);
                let cell_act_box = cell_box.expand(margin);
                let fold = classify_box(
                    list,
                    &cell_box,
                    &cell_act_box,
                    &mid.occ_ids,
                    &mid.active_ids,
                    h,
                );
                work.cells += 1;
                work.cell_edit_touches += (mid.occ_ids.len() + mid.active_ids.len()) as u64;
                cells[slot] = Some(CellOut {
                    cell,
                    occ_acc: fold.occ_acc,
                    occupied: fold.occupied,
                    active: fold.active_ids,
                });
            }
        }
    }

    ClassifiedCells {
        cells: cells
            .into_iter()
            .enumerate()
            .map(|(slot, cell)| {
                cell.unwrap_or(CellOut {
                    // Every unique candidate is visited by exactly one block, so
                    // this only fires if the block partition lost a member.
                    cell: unique[slot],
                    occ_acc: Interval::new(f64::INFINITY, f64::INFINITY),
                    occupied: false,
                    active: Vec::new(),
                })
            })
            .collect(),
        work,
    }
}

/// Whether an interval reaches zero within the planner's `h`-relative slack.
pub fn touches_zero(acc: Interval, h: f64) -> bool {
    let margin = h * ZERO_MARGIN_H;
    acc.lo <= margin && acc.hi >= -margin
}

/// World AABB of an aligned `size³` brick block whose minimum cell is `min`.
///
/// Blocks are always complete inside the 64³ grid, so this does not clip.
fn aligned_box(domain: &BrickmapDomain, min: [u32; 3], size: u32) -> Aabb {
    debug_assert_eq!(BRICK_GRID % size, 0, "blocks must tile the grid");
    let lo = domain.brick_origin(domain.index(min[0], min[1], min[2]));
    let last = [min[0] + size - 1, min[1] + size - 1, min[2] + size - 1];
    let hi = domain.brick_origin(domain.index(last[0], last[1], last[2]))
        + Vec3::splat(domain.brick_size());
    Aabb::new(lo, hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bake::active_edits_with;
    use crate::brickmap::CellPlanner;
    use crate::edit::EditOp;
    use crate::golden::golden_scenes;
    use crate::scene::Node;

    fn domain_for(scene: &Node) -> BrickmapDomain {
        BrickmapDomain::from_bounds(&scene.aabb(), BRICK_GRID).expect("domain")
    }

    fn all_cells() -> Vec<u32> {
        (0..BRICK_GRID * BRICK_GRID * BRICK_GRID).collect()
    }

    #[test]
    fn golden_occupancy_is_a_superset_of_the_planner() {
        for (name, scene) in golden_scenes() {
            let Ok(list) = EditList::from_node(&scene) else {
                continue;
            };
            let domain = domain_for(&scene);
            let cells = all_cells();
            let classified = classify_cells(&list, &domain, &cells);
            let mut planner = CellPlanner::new(&scene, domain).expect("planner");
            let planned = planner.occupied(&cells).expect("occupancy");
            let mut occupied = 0;
            for (cell, (planned, classified)) in
                planned.iter().zip(classified.cells.iter()).enumerate()
            {
                assert_eq!(classified.cell, cell as u32);
                if classified.occupied {
                    occupied += 1;
                }
                assert!(
                    !*planned || classified.occupied,
                    "'{name}' cell {cell}: planner occupied but classifier empty"
                );
            }
            assert!(
                occupied > 0,
                "'{name}': classified nothing, so the comparison proves nothing"
            );
        }
    }

    #[test]
    fn hierarchical_occupancy_matches_the_direct_fold() {
        for (name, scene) in golden_scenes() {
            let Ok(list) = EditList::from_node(&scene) else {
                continue;
            };
            let domain = domain_for(&scene);
            let cells = all_cells();
            let classified = classify_cells(&list, &domain, &cells);
            for (index, cell) in classified.cells.iter().enumerate() {
                let direct = classify_cell(&list, &domain, index as u32);
                assert_eq!(
                    cell.occupied, direct.occupied,
                    "'{name}' cell {index}: hierarchy and direct fold disagree"
                );
                if cell.occupied {
                    assert!(
                        direct.active.iter().all(|id| cell.active.contains(id)),
                        "'{name}' cell {index}: hierarchical list lost an active edit"
                    );
                }
            }
        }
    }

    #[test]
    fn the_active_list_is_a_superset_of_the_cpu_policy() {
        // Sample every 67th cell to keep the golden sweep quick while still
        // crossing all block and refinement boundaries.
        for (name, scene) in golden_scenes() {
            let Ok(list) = EditList::from_node(&scene) else {
                continue;
            };
            let index = crate::edit_index::EditIndex::build(&list);
            let domain = domain_for(&scene);
            let cells: Vec<u32> = all_cells().into_iter().step_by(67).collect();
            let classified = classify_cells(&list, &domain, &cells);
            for (cell, result) in cells.iter().zip(classified.cells.iter()) {
                if !result.occupied {
                    // An empty cell has no bake and therefore no list; the GPU
                    // writes EMPTY_SLOT and skips the fold by construction.
                    continue;
                }
                let cpu = active_edits_with(
                    &list,
                    &index,
                    &domain,
                    *cell,
                    crate::bake::ActivePolicy::Interval,
                );
                for id in cpu {
                    assert!(
                        result.active.contains(&id),
                        "'{name}' cell {cell}: classifier lost edit {id}"
                    );
                }
                assert!(
                    !result.active.is_empty(),
                    "'{name}' cell {cell}: occupied with no edits"
                );
                assert!(
                    result.active.windows(2).all(|pair| pair[0] < pair[1]),
                    "'{name}' cell {cell}: active list is not ascending"
                );
            }
        }
    }

    #[test]
    fn the_two_boxes_select_different_edit_sets() {
        // A brick at the origin of a level whose surface is a large sphere; a
        // second sphere sits just outside the brick but inside the expanded
        // prune box. The exact fold must drop it from occupancy, the expanded
        // fold must keep it active.
        let b = 1.0;
        let domain = BrickmapDomain::new(Vec3::ZERO, BRICK_GRID, b).expect("domain");
        let h = domain.h();
        let base = Node::translate(
            Vec3::new(0.5 * b, -9.5 * b, 0.5 * b),
            Node::sphere(10.0 * b),
        );
        let near = Node::translate(Vec3::new(1.7 * b, 0.5 * b, 0.5 * b), Node::sphere(0.1 * b));
        let mut list = EditList::new(base);
        let near_id = list.push(EditOp::Union, near);

        let occ_box = domain.brick_aabb(0);
        let act_box = occ_box.expand(h * PRUNE_MARGIN_H);
        let all: Vec<EditId> = (0..list.len() as EditId).collect();
        let fold = classify_box(&list, &occ_box, &act_box, &all, &all, h);

        assert!(fold.occupied, "the base sphere must cross the brick");
        assert!(
            !fold.occ_ids.contains(&near_id),
            "the exact-box occupancy fold should drop the off-box edit"
        );
        assert!(
            fold.active_ids.contains(&near_id),
            "the expanded active fold must keep the off-box edit"
        );
    }

    #[test]
    fn classification_is_deterministic() {
        let scene = golden_scenes()
            .into_iter()
            .find(|(name, _)| *name == "smooth_gear")
            .expect("golden scene")
            .1;
        let list = EditList::from_node(&scene).expect("flatten");
        let domain = domain_for(&scene);
        let cells: Vec<u32> = all_cells().into_iter().step_by(257).collect();
        let first = classify_cells(&list, &domain, &cells);
        let second = classify_cells(&list, &domain, &cells);
        assert_eq!(first, second);
    }

    #[test]
    fn a_coarse_level_folds_the_full_list_once_per_block() {
        // §8.1 model check: a full 64³ level is 8³ = 512 coarse blocks, and each
        // one examines the whole list once for occupancy.
        let mut list = EditList::new(Node::translate(
            Vec3::new(1.0e4, 0.0, 0.0),
            Node::sphere(1.0),
        ));
        for i in 0..1502 {
            let x = 2.0e4 + i as f64 * 4.0;
            list.push(
                EditOp::Union,
                Node::translate(Vec3::new(x, 0.0, 0.0), Node::sphere(1.0)),
            );
        }
        let domain = BrickmapDomain::new(Vec3::splat(-64.0), BRICK_GRID, 2.0).expect("domain");
        let cells = all_cells();
        let classified = classify_cells(&list, &domain, &cells);
        assert_eq!(classified.work.blocks, 512);
        assert_eq!(
            classified.work.block_edit_touches,
            512 * list.len() as u64,
            "the top level must fold the full list per block"
        );
        assert_eq!(
            classified.work.mids + classified.work.cells,
            0,
            "an empty level must not refine"
        );
        assert!(classified.cells.iter().all(|cell| !cell.occupied));
    }
}
