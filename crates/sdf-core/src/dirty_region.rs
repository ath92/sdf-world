//! Projects geometric edit influence into a brick grid.
//!
//! The result seeds invalidation. Callers still need to account for clipmap
//! ownership and changes to sampled distances outside the supplied bounds.

use crate::bake::prune_domain;
use crate::brickmap::{BrickmapDomain, PRUNE_MARGIN_H};
use crate::math::Aabb;

/// An inclusive range of window-local brick coordinates along each axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyCellBox {
    pub min: [u32; 3],
    pub max: [u32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirtyRegionError {
    /// The expanded grid bounds cannot be represented as finite coordinates.
    InvalidDomain,
    /// The supplied influence box is empty or contains non-finite bounds.
    InvalidInfluence { index: usize },
}

impl std::fmt::Display for DirtyRegionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidDomain => write!(f, "dirty region grid has non-finite expanded bounds"),
            Self::InvalidInfluence { index } => {
                write!(f, "edit influence box {index} must be finite and nonempty")
            }
        }
    }
}

impl std::error::Error for DirtyRegionError {}

/// Return disjoint boxes covering every brick whose pruning domain intersects
/// any supplied influence box. Shared faces and zero-width bounds are included.
/// Supply existing old and new bounds separately to preserve gaps between them.
pub fn project_dirty_regions(
    domain: &BrickmapDomain,
    influences: &[Aabb],
) -> Result<Vec<DirtyCellBox>, DirtyRegionError> {
    let last_cell = (domain.capacity() - 1) as u32;
    let window = Aabb::new(
        prune_domain(domain, 0).min,
        prune_domain(domain, last_cell).max,
    );
    if !window.is_finite() {
        return Err(DirtyRegionError::InvalidDomain);
    }

    let mut projected = Vec::new();
    for (index, influence) in influences.iter().enumerate() {
        if !influence.is_finite() || influence.is_empty() {
            return Err(DirtyRegionError::InvalidInfluence { index });
        }
        if !window.intersects(influence) {
            continue;
        }
        let Some(region) = project_box(domain, influence) else {
            continue;
        };
        let mut uncovered = vec![region];
        for existing in &projected {
            let mut remainder = Vec::new();
            for piece in uncovered {
                subtract(piece, *existing, &mut remainder);
            }
            uncovered = remainder;
            if uncovered.is_empty() {
                break;
            }
        }
        projected.extend(uncovered);
    }
    Ok(projected)
}

/// Project a single validated influence without building a disjoint box list.
pub(crate) fn project_box(domain: &BrickmapDomain, influence: &Aabb) -> Option<DirtyCellBox> {
    let margin = domain.h() * PRUNE_MARGIN_H;
    let brick = domain.brick_size();
    let origin = domain.origin();
    let cells = domain.cells();
    let mut min = [0; 3];
    let mut max = [0; 3];
    for axis in 0..3 {
        // Compare world coordinates in the same arithmetic order as
        // prune_domain. Normalizing before rounding can lose shared faces.
        let brick_min = |cell| origin[axis] + f64::from(cell) * brick;
        min[axis] = first_cell(cells, |cell| {
            brick_min(cell) + brick + margin >= influence.min[axis]
        });
        let past_last = first_cell(cells, |cell| brick_min(cell) - margin > influence.max[axis]);
        if min[axis] >= past_last {
            return None;
        }
        max[axis] = past_last - 1;
    }
    Some(DirtyCellBox { min, max })
}

/// First cell satisfying a monotone predicate, or the grid length.
fn first_cell(cells: u32, matches: impl Fn(u32) -> bool) -> u32 {
    let mut start = 0;
    let mut end = cells;
    while start < end {
        let mid = start + (end - start) / 2;
        if matches(mid) {
            end = mid;
        } else {
            start = mid + 1;
        }
    }
    start
}

fn subtract(mut region: DirtyCellBox, cut: DirtyCellBox, out: &mut Vec<DirtyCellBox>) {
    let min: [u32; 3] = std::array::from_fn(|axis| region.min[axis].max(cut.min[axis]));
    let max: [u32; 3] = std::array::from_fn(|axis| region.max[axis].min(cut.max[axis]));
    if (0..3).any(|axis| min[axis] > max[axis]) {
        out.push(region);
        return;
    }

    // Peel off two slabs per axis and shrink the remaining box to the overlap.
    for axis in 0..3 {
        if region.min[axis] < min[axis] {
            let mut slab = region;
            slab.max[axis] = min[axis] - 1;
            out.push(slab);
            region.min[axis] = min[axis];
        }
        if region.max[axis] > max[axis] {
            let mut slab = region;
            slab.min[axis] = max[axis] + 1;
            out.push(slab);
            region.max[axis] = max[axis];
        }
    }
}
