//! Compare two R8 clipmap lattices in a bounded world-space region.

use std::collections::HashMap;

use crate::bake::{ActivePolicy, BRICK_SURFACE, BrickBake, active_edits_with, bake_brick};
use crate::brickmap::{BRICK_CELLS, BRICK_SAMPLES};
use crate::{Aabb, EditIndex, EditList, Node, Vec3};

use super::DetailPlan;

const SIDE: usize = BRICK_SAMPLES as usize;
const MIN_UNMATCHED_EDGES: usize = 4;

#[derive(Clone, Copy, Debug, Default)]
pub struct DetailComparison {
    pub fine_bricks: usize,
    pub parent_bricks: usize,
    /// Fine bricks with repeated crossings absent from the parent.
    pub lost_bricks: usize,
    /// Parent bricks with repeated crossings absent from the fine field.
    pub added_bricks: usize,
}

impl DetailComparison {
    pub fn needs_detail(self) -> bool {
        self.lost_bricks > 0 || self.added_bricks > 0
    }
}

/// Check adjacent world LODs on a fixed lattice using the ordered CSG field.
/// One parent-voxel overlap supports probes at the candidate region's edge.
pub fn compare_detail(
    scene: &Node,
    list: &EditList,
    region: Aabb,
    fine_brick: f64,
    max_slots: usize,
) -> Result<DetailComparison, String> {
    let index = EditIndex::build(list);
    compare_detail_regions(scene, list, &index, &[region], fine_brick, max_slots)
        .map(|mut comparisons| comparisons.pop().expect("one input region"))
}

/// Compare a set of regions, sharing overlapping scratch bricks and the
/// scene's edit index.
pub fn compare_detail_regions(
    scene: &Node,
    list: &EditList,
    index: &EditIndex,
    regions: &[Aabb],
    fine_brick: f64,
    max_slots: usize,
) -> Result<Vec<DetailComparison>, String> {
    let parent_brick = 2.0 * fine_brick;
    let reach = parent_brick / f64::from(BRICK_CELLS);
    let coverage: Vec<_> = regions.iter().map(|region| region.expand(reach)).collect();
    let fine = Volume::bake(scene, list, index, &coverage, fine_brick, max_slots)?;
    let parent = Volume::bake(scene, list, index, &coverage, parent_brick, max_slots)?;
    Ok(regions
        .iter()
        .map(|&region| {
            let (fine_bricks, lost_bricks) = fine.unmatched_bricks(&parent, region, reach);
            let (parent_bricks, added_bricks) = parent.unmatched_bricks(&fine, region, reach);
            DetailComparison {
                fine_bricks,
                parent_bricks,
                lost_bricks,
                added_bricks,
            }
        })
        .collect())
}

struct Volume {
    brick_size: f64,
    h: f64,
    bricks: HashMap<[i32; 3], BrickBake>,
}

impl Volume {
    fn bake(
        scene: &Node,
        list: &EditList,
        index: &EditIndex,
        coverage: &[Aabb],
        brick_size: f64,
        max_slots: usize,
    ) -> Result<Self, String> {
        let plan = DetailPlan::plan(scene, coverage, brick_size, max_slots)?;
        let mut bricks = HashMap::with_capacity(plan.slots);
        for batch in plan.batches {
            for (cell, _) in batch.cells {
                let active =
                    active_edits_with(list, index, &batch.domain, cell, ActivePolicy::Interval);
                let brick = bake_brick(list, &active, &batch.domain, cell);
                if !brick.is_empty() {
                    let origin = batch.domain.brick_origin(cell);
                    bricks.insert((origin / brick_size).round().as_ivec3().to_array(), brick);
                }
            }
        }
        Ok(Self {
            brick_size,
            h: brick_size / f64::from(BRICK_CELLS),
            bricks,
        })
    }

    fn unmatched_bricks(&self, other: &Self, region: Aabb, reach: f64) -> (usize, usize) {
        let lo = (region.min / self.brick_size).floor().as_ivec3();
        let hi = (region.max / self.brick_size).floor().as_ivec3();
        let mut tested = 0;
        let mut unmatched = 0;
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let Some(brick) = self.bricks.get(&[x, y, z]) else {
                        continue;
                    };
                    tested += 1;
                    if brick.flags & BRICK_SURFACE != 0 {
                        let origin =
                            Vec3::new(f64::from(x), f64::from(y), f64::from(z)) * self.brick_size;
                        unmatched += usize::from(
                            self.brick_has_unmatched_edges(brick, origin, other, region, reach),
                        );
                    }
                }
            }
        }
        (tested, unmatched)
    }

    fn brick_has_unmatched_edges(
        &self,
        brick: &BrickBake,
        origin: Vec3,
        other: &Self,
        region: Aabb,
        reach: f64,
    ) -> bool {
        let mut unmatched = 0;
        for axis in 0..3 {
            let stride = [1, SIDE, SIDE * SIDE][axis];
            for index in 0..SIDE.pow(3) {
                let coord = [index % SIDE, index / SIDE % SIDE, index / (SIDE * SIDE)];
                if coord[axis] == SIDE - 1 {
                    continue;
                }
                let a = brick.decode(index);
                let b = brick.decode(index + stride);
                if (a < 0.0) == (b < 0.0) || a.abs().max(b.abs()) <= brick.step() {
                    continue;
                }
                let mut crossing = origin + Vec3::from_array(coord.map(|n| n as f64)) * self.h;
                crossing[axis] += self.h * a / (a - b);
                if region.contains(crossing) && !other.has_crossing(crossing, axis, b > a, reach) {
                    unmatched += 1;
                    if unmatched == MIN_UNMATCHED_EDGES {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn has_crossing(&self, point: Vec3, axis: usize, rising: bool, reach: f64) -> bool {
        let first = ((point[axis] - reach) / self.h).floor() as i32;
        let last = ((point[axis] + reach) / self.h).floor() as i32;
        // An axis-aligned probe is linear inside each voxel, so its two
        // endpoints describe the entire crossing in that voxel.
        (first..=last).any(|cell| {
            let start = f64::from(cell) * self.h;
            let mut middle = point;
            middle[axis] = start + 0.5 * self.h;
            let coord = (middle / self.brick_size).floor();
            let Some(brick) = self.bricks.get(&coord.as_ivec3().to_array()) else {
                return false;
            };
            let mut local = (middle - coord * self.brick_size) / self.h;
            local[axis] = local[axis].floor();
            let a = trilinear(brick, local);
            local[axis] += 1.0;
            let b = trilinear(brick, local);
            let oriented = if rising {
                a <= 0.0 && b > 0.0
            } else {
                a >= 0.0 && b < 0.0
            };
            oriented && (start + self.h * a / (a - b) - point[axis]).abs() <= reach
        })
    }
}

fn trilinear(brick: &BrickBake, position: Vec3) -> f64 {
    let position = position.clamp(Vec3::ZERO, Vec3::splat((SIDE - 1) as f64));
    let base = position.floor();
    let [x, y, z] = base.as_uvec3().to_array().map(|n| n as usize);
    let f = position - base;
    let x1 = (x + 1).min(SIDE - 1);
    let y1 = (y + 1).min(SIDE - 1);
    let z1 = (z + 1).min(SIDE - 1);
    let row = |y, z| {
        let offset = SIDE * (y + SIDE * z);
        let a = brick.decode(offset + x);
        let b = brick.decode(offset + x1);
        a + f.x * (b - a)
    };
    let layer = |z| {
        let a = row(y, z);
        let b = row(y1, z);
        a + f.y * (b - a)
    };
    let a = layer(z);
    let b = layer(z1);
    a + f.z * (b - a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_a_wall_between_parent_samples() {
        let scene = Node::translate(
            Vec3::new(1.0 / 14.0, 0.0, 0.0),
            Node::cuboid(Vec3::new(0.04, 0.75, 0.75)),
        );
        let list = EditList::from_node(&scene).unwrap();
        let region = Aabb::from_center_half(Vec3::ZERO, Vec3::new(0.25, 0.5, 0.5));
        let result = compare_detail(&scene, &list, region, 0.5, 512).unwrap();
        assert!(result.lost_bricks > 0, "{result:?}");
        assert_eq!(result.added_bricks, 0, "{result:?}");
    }

    #[test]
    fn keeps_an_agreeing_flat_surface_coarse() {
        let scene = Node::cuboid(Vec3::new(0.33, 1.0, 1.0));
        let list = EditList::from_node(&scene).unwrap();
        let region = Aabb::from_center_half(Vec3::new(0.33, 0.0, 0.0), Vec3::splat(0.25));
        let result = compare_detail(&scene, &list, region, 0.5, 512).unwrap();
        assert!(result.fine_bricks > 0, "{result:?}");
        assert!(!result.needs_detail(), "{result:?}");
    }
}
