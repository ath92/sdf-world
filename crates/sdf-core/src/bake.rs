//! CPU brick baking from active edit lists.
//!
//! This is the reference implementation of the product bake path (PLAN §4.3,
//! §5.4): for one brick, fold only the edits that can reach it, in authoring
//! order, quantize the 8³ result to R8 with a per-brick scale, and record the
//! flags the renderer keys on.
//!
//! It exists for three reasons:
//!
//! - **It is the oracle for the shader port.** The WGSL bake must produce the
//!   same bytes; this version is small enough to reason about and runs in tests
//!   without a GPU.
//! - **It makes the bake-value test possible.** PLAN §9.5 compares decoded atlas
//!   samples against the teacher at the same coordinates, and both sides of that
//!   comparison live here.
//! - **It prices the active-list path.** Baking a level from active lists is
//!   `bricks × 512 × active`, which is a very different number from
//!   `bricks × 512 × scene`.
//!
//! ### What "active" costs in fidelity
//!
//! Dropping an edit whose expanded box misses the brick treats it as the
//! operator's identity, not as its real (positive) distance. Away from the
//! surface that difference is invisible: the value is clamped, positive, and the
//! renderer only steps on `|d|` inside the brick. Near the surface — which is
//! the only place a candidate brick exists — the dropped edit's own box is what
//! excluded it, so its distance is at least the distance to that box, and the
//! acceptance rules in §9.5 (quantization near zero, sign-only agreement far
//! away) are what the tests enforce. The margin is the same `PRUNE_MARGIN_H`
//! window the pruned-tape path uses, so both paths cover the same geometry.

use crate::bounds::MappedBounds;
use crate::brickmap::{BRICK_SAMPLES, BrickmapDomain, EMPTY_SLOT};
use crate::edit::{Edit, EditId, EditList, EditOp};
use crate::interval::Interval;
use crate::math::{Aabb, Vec3};
use crate::scene::Node;

/// Samples per brick, per axis.
const SIDE: usize = BRICK_SAMPLES as usize;
/// Samples in one brick.
pub const BRICK_SAMPLES_3: usize = SIDE * SIDE * SIDE;

/// Brick metadata flags, matching `brickmap_bake.wgsl` and the trace shader.
pub const BRICK_SURFACE: u32 = 1;
/// All samples share one sign; the brick is allocated but has no crossing.
pub const BRICK_UNCERTAIN: u32 = 2;
/// No active edit reached the brick, so the fold was infinite everywhere. Such a
/// brick must not be allocated: there is nothing to draw and its samples would
/// decode to a false surface. The GPU flags only test bit 0, so this is safe to
/// pass through for diagnostics.
pub const BRICK_EMPTY: u32 = 4;

/// One baked brick: R8 samples plus the scale that decodes them.
#[derive(Clone, Debug, PartialEq)]
pub struct BrickBake {
    /// 8³ samples, indexed `x + 8 * (y + 8 * z)` like the shader.
    pub bytes: [u8; BRICK_SAMPLES_3],
    /// Decoding range: `d = (byte / 255 - 0.5) * scale`.
    pub scale: f32,
    pub flags: u32,
}

impl BrickBake {
    /// Decode one sample back to a world distance.
    pub fn decode(&self, index: usize) -> f64 {
        (f64::from(self.bytes[index]) / 255.0 - 0.5) * f64::from(self.scale)
    }

    /// Quantization step in world units: the resolution the R8 form can hold.
    pub fn step(&self) -> f64 {
        f64::from(self.scale) / 255.0
    }

    /// True when every sample has the same sign.
    pub fn is_uncertain(&self) -> bool {
        self.flags & BRICK_SURFACE == 0 && self.flags & BRICK_EMPTY == 0
    }

    /// True when no active edit reached this brick, so it must not be allocated.
    pub fn is_empty(&self) -> bool {
        self.flags & BRICK_EMPTY != 0
    }
}

/// Fold a subset of the list at `p`, in ascending edit order.
///
/// The empty accumulator is `+∞`, which is the identity of the fold only for a
/// leading `Union`; [`EditList`] guarantees its first edit is one.
pub fn fold_active(list: &EditList, active: &[EditId], p: Vec3) -> f64 {
    let edits = list.edits();
    let mut acc = f64::INFINITY;
    for &id in active {
        let edit = &edits[id as usize];
        acc = edit.op.fold(acc, edit.node.eval(p));
    }
    acc
}

/// Bake one brick of `domain` from the given active edits.
pub fn bake_brick(
    list: &EditList,
    active: &[EditId],
    domain: &BrickmapDomain,
    cell: u32,
) -> BrickBake {
    debug_assert!(
        active.windows(2).all(|pair| pair[0] < pair[1]),
        "active edits must be ascending: the fold is order-sensitive"
    );
    let h = domain.h();
    let origin = domain.brick_origin(cell);

    let mut dmin = f64::INFINITY;
    let mut dmax = f64::NEG_INFINITY;
    let mut samples = [0.0f64; BRICK_SAMPLES_3];
    for z in 0..SIDE {
        for y in 0..SIDE {
            for x in 0..SIDE {
                let p = origin + Vec3::new(x as f64, y as f64, z as f64) * h;
                let d = fold_active(list, active, p);
                samples[x + SIDE * (y + SIDE * z)] = d;
                dmin = dmin.min(d);
                dmax = dmax.max(d);
            }
        }
    }

    // An empty active list folds to +inf: nothing can reach the brick, so mark
    // it uncertain and saturate high (the maximum representable distance).
    if !dmin.is_finite() || !dmax.is_finite() {
        return BrickBake {
            bytes: [255u8; BRICK_SAMPLES_3],
            scale: 1e-4,
            flags: BRICK_EMPTY,
        };
    }

    // Same rule as the shader: the range covers the brick's own extremes, with a
    // floor so a constant brick does not divide by zero.
    let scale = (2.0 * dmin.abs().max(dmax.abs())).max(1e-4) as f32;
    let mut bytes = [0u8; BRICK_SAMPLES_3];
    for (byte, d) in bytes.iter_mut().zip(samples.iter()) {
        let q = (d / f64::from(scale) + 0.5).clamp(0.0, 1.0);
        *byte = (q * 255.0).round() as u8;
    }

    BrickBake {
        bytes,
        scale,
        flags: if dmin <= 0.0 && dmax >= 0.0 {
            BRICK_SURFACE
        } else {
            BRICK_UNCERTAIN
        },
    }
}

/// How aggressively to drop edits from a brick's fold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivePolicy {
    /// Value-based dominance: drop an edit only when its interval over the brick
    /// proves it can never win the fold. Sound for hard *and* smooth operators,
    /// and the default.
    Interval,
    /// Tight margin for every edit. Fast, and **approximate where smooth
    /// operators are involved**: a dropped smooth edit shifts the field by up to
    /// `k/4` wherever the blend is live (see [`active_edits`]).
    Box,
    /// Box selection for hard operators, but every smooth edit stays active.
    /// Exact for hard edits and for smooth ones, because nothing smooth is ever
    /// dropped — at the cost of a fold as wide as the list's smooth edits.
    AllSmooth,
}

/// Active edits for one brick: the ones that can actually change its samples.
///
/// A box test alone is not sound for a **smooth** operator: `smooth_min(a, b, k)`
/// differs from `min(a, b)` wherever `|a - b| < k`, which can happen far outside
/// `b`'s box — two shapes 10 m apart with a 20 m blend still pull on each other
/// in the gap between them. A dropped smooth edit therefore shifts the field by
/// up to `k/4` wherever the blend is live, which is visible geometry, not
/// rounding.
///
/// So smooth edits are selected with a wider box: a smooth edit is only safe to
/// drop when its distance exceeds anything the accumulator can hold in the brick.
/// For a candidate brick the surface passes through it, so every point is within
/// one brick diagonal of that surface, and the blend cannot be live if the edit
/// is more than `diagonal + k` away. Hard edits keep the tight pruning margin;
/// they are exact wherever they are retained and their omission is confined to
/// convex corners.
pub fn active_edits(
    list: &EditList,
    index: &crate::edit_index::EditIndex,
    domain: &BrickmapDomain,
    cell: u32,
) -> Vec<EditId> {
    active_edits_with(list, index, domain, cell, ActivePolicy::Interval)
}

/// [`active_edits`] with an explicit policy.
pub fn active_edits_with(
    list: &EditList,
    index: &crate::edit_index::EditIndex,
    domain: &BrickmapDomain,
    cell: u32,
    policy: ActivePolicy,
) -> Vec<EditId> {
    let tight = prune_domain(domain, cell);
    let edits = list.edits();

    match policy {
        ActivePolicy::Interval => dominance_active_edits(list, domain, cell),
        ActivePolicy::Box => {
            // The widening below is a heuristic, not a proof: it assumes the
            // surface passes through the brick, which a conservative candidate
            // test does not guarantee. `AllSmooth` is the exact variant.
            let max_blend = list.max_blend_radius();
            let wide = tight.expand(domain.brick_size() * 3f64.sqrt() + max_blend);
            let mut ids = Vec::new();
            index.candidates_into(&wide, &mut ids);
            ids.retain(|id| {
                let edit = &edits[*id as usize];
                edit.op.blend() > 0.0 || edit.aabb.intersects(&tight)
            });
            ids
        }
        ActivePolicy::AllSmooth => {
            // Hard edits: tight box. Smooth edits: every one of them, so no
            // blend is ever dropped.
            let mut ids: Vec<EditId> = (0..edits.len() as EditId)
                .filter(|id| edits[*id as usize].op.blend() > 0.0)
                .collect();
            let mut hard = Vec::new();
            index.candidates_into(&tight, &mut hard);
            ids.extend(
                hard.into_iter()
                    .filter(|id| edits[*id as usize].op.blend() == 0.0),
            );
            ids.sort_unstable();
            ids
        }
    }
}

/// Sound active list: walk the list in order and drop an edit only when the
/// accumulated interval proves it cannot be selected over the brick.
///
/// This is the mechanism the Phase 4 tape pruner uses, applied to the ordered
/// list instead of a tree. It is what makes smooth operators safe: the blend is
/// live wherever `|acc - b| < k`, and an interval says exactly that, while a box
/// test says nothing about it.
///
/// Cost is linear in the list per brick. The box policies exist for callers that
/// have measured that they can afford the approximation instead.
///
/// The bounds are deliberately the plain interval fold. Seeding them with a
/// single evaluation at the brick centre would be much tighter (measured: 13.6
/// -> 2.2 active edits at a 4 m brick), but it needs a Lipschitz constant for the
/// accumulated field, and smooth operators push that above 1: `smooth_min`
/// subtracts `h^2 k/4`, whose gradient can add another unit. That tightening
/// needs an `L`-aware bound per fold step, so it is left for a follow-up rather
/// than assumed sound.
pub fn dominance_active_edits(list: &EditList, domain: &BrickmapDomain, cell: u32) -> Vec<EditId> {
    dominance_active_edits_prefix(list, domain, cell, list.len()).0
}

/// [`dominance_active_edits`] over the first `end` edits, returning the
/// accumulator interval so a caller can extend it with a later suffix.
///
/// A static base can be cached per world brick: a later authored suffix cannot
/// change which base edits were dominated at their own fold position, so the
/// cached prefix and interval remain exact.
pub fn dominance_active_edits_prefix(
    list: &EditList,
    domain: &BrickmapDomain,
    cell: u32,
    end: usize,
) -> (Vec<EditId>, Interval) {
    let brick = prune_domain(domain, cell);
    let edits = list.edits();
    let mut out = Vec::with_capacity(8);
    // The empty accumulator is `+inf`, the identity of the fold for a leading
    // union; the list guarantees its first edit is one. Seeding with the whole
    // line would leave `-inf` in the lower bound after every union, which keeps
    // every later `subtract` active (its threshold is `blend - acc.lo`). That is
    // sound but needlessly wide, and it would make the GPU classifier's
    // `+inf` seed disagree with the CPU policy.
    let mut acc = Interval::new(f64::INFINITY, f64::INFINITY);
    let mut mapped = MappedBounds::default();
    for (index, edit) in edits.iter().take(end).enumerate() {
        let Some(interval) = undominated_interval(
            edit,
            acc,
            &brick,
            list.has_distance_bound(index),
            &mut mapped,
        ) else {
            continue;
        };
        out.push(index as EditId);
        acc = fold_interval(acc, edit.op, interval);
    }
    (out, acc)
}

/// Continue a dominance fold from `start`, appending surviving ids to `out`.
///
/// `acc` is the interval the prefix fold ended with; `brick` must be the same
/// pruning box that produced it.
pub fn extend_dominance(
    list: &EditList,
    brick: &Aabb,
    start: usize,
    mut acc: Interval,
    out: &mut Vec<EditId>,
) -> Interval {
    let edits = list.edits();
    let mut mapped = MappedBounds::default();
    for (index, edit) in edits.iter().enumerate().skip(start) {
        let Some(interval) = undominated_interval(
            edit,
            acc,
            brick,
            list.has_distance_bound(index),
            &mut mapped,
        ) else {
            continue;
        };
        out.push(index as EditId);
        acc = fold_interval(acc, edit.op, interval);
    }
    acc
}

/// The operand's interval, or `None` if it cannot change the ordered fold.
pub(crate) fn undominated_interval(
    edit: &Edit,
    acc: Interval,
    brick: &Aabb,
    has_distance_bound: bool,
    mapped: &mut MappedBounds,
) -> Option<Interval> {
    let blend = edit.op.blend();
    let lower_limit = match edit.op {
        EditOp::Union | EditOp::SmoothUnion { .. } => acc.hi + blend,
        EditOp::Subtract | EditOp::SmoothSubtract { .. } => blend - acc.lo,
        EditOp::Intersect | EditOp::SmoothIntersect { .. } => {
            let interval = mapped.interval(&edit.node, brick);
            return (interval.hi > acc.lo - blend).then_some(interval);
        }
    };

    let distance = brick.distance_to(&edit.aabb);
    if distance > 0.0 && distance >= lower_limit && has_distance_bound {
        return None;
    }
    let interval = mapped.interval(&edit.node, brick);
    (interval.lo < lower_limit).then_some(interval)
}

pub(crate) fn fold_interval(acc: Interval, op: EditOp, b: Interval) -> Interval {
    // Even the polynomial smooth min/max are monotone in both inputs.
    // Applying the worst-case k/4 widening at every dab compounds across
    // long strokes and leaves unrelated edits active. Subtraction reverses b.
    let (lo, hi) = if op.is_subtract() {
        (b.hi, b.lo)
    } else {
        (b.lo, b.hi)
    };
    Interval::new(op.fold(acc.lo, lo), op.fold(acc.hi, hi))
}

/// Every edit id in the list, in order: the unpruned bake.
pub fn all_edits(list: &EditList) -> Vec<EditId> {
    (0..list.len() as EditId).collect()
}

/// Conservative interval of a brick's active fold over `bounds`.
///
/// Used by the Phase 8 edit proof: a retained brick can be reused when a
/// changed hard edit's box distance dominates this interval over the brick's
/// own sample box. The active list was selected by interval dominance over the
/// wider prune domain, so dropping its edits leaves this sub-box unchanged.
pub fn active_interval(list: &EditList, active: &[EditId], bounds: &Aabb) -> Interval {
    let edits = list.edits();
    // The identity of the union fold is `+inf`, not the whole line. Seeding
    // with `Interval::infinite()` leaves `-inf` in every union's lower bound
    // (a terrain-only brick used to seed as `[-inf, +inf]`), which makes every
    // published brick bound useless to the edit-reuse proof.
    let mut acc = Interval::new(f64::INFINITY, f64::INFINITY);
    let mut mapped = MappedBounds::default();
    for &id in active {
        let edit = &edits[id as usize];
        acc = fold_interval(acc, edit.op, mapped.interval(&edit.node, bounds));
    }
    acc
}

/// Sound field bounds over `bounds` from samples and the ordered interval fold.
///
/// The interval fold is conservative but can be very loose for a brick that
/// sits inside a large primitive: a 60 m ground slab gives a `-30` lower bound
/// even for a brick one cell below its top face, which makes an edit-reuse
/// proof useless. The 3³ probe grid includes the box endpoints and midpoint
/// on each axis. Every point is within half the largest probe gap per axis of
/// some probe. With exact midpoints this is one quarter of the box diagonal.
/// Intersect the two enclosures so either can rule out a change to the brick.
pub fn field_bounds(
    list: &EditList,
    active: &[EditId],
    bounds: &Aabb,
    lipschitz: f64,
) -> (f64, f64) {
    let interval = active_interval(list, active, bounds);
    let folded = if interval.lo.is_finite() && interval.hi.is_finite() && interval.lo <= interval.hi
    {
        pad_field_bounds(interval.lo, interval.hi)
    } else {
        (f64::NEG_INFINITY, f64::INFINITY)
    };
    if active
        .iter()
        .any(|&id| requires_interval_only(&list.edits()[id as usize].node))
    {
        // Wrapped fields can jump at cell boundaries. Asset LODs can differ
        // from the canonical field sampled by fold_active.
        return folded;
    }

    // With exact sphere ranges and monotone operators, the enclosure is
    // already at most one box diagonal wide. Avoid 27 extra history walks
    // per brick. A looser reuse proof can only cause an extra rebake.
    if active
        .iter()
        .all(|&id| list.edits()[id as usize].node.is_sphere_dab())
    {
        return folded;
    }

    // The fBM terrain's interval is already a tight 1-Lipschitz enclosure
    // (one centre evaluation plus the box radius). The 27-probe grid exists to
    // tighten loose primitive bounds; for a terrain-only brick it costs 27 full
    // octave-stack evaluations and can only shave a fraction of a cell. Skipping
    // it can make the result more conservative, never unsound.
    if active.len() == 1 && is_fbm_terrain(&list.edits()[active[0] as usize].node) {
        return folded;
    }

    let centre = bounds.min * 0.5 + bounds.max * 0.5;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for x in [bounds.min.x, centre.x, bounds.max.x] {
        for y in [bounds.min.y, centre.y, bounds.max.y] {
            for z in [bounds.min.z, centre.z, bounds.max.z] {
                let value = fold_active(list, active, Vec3::new(x, y, z));
                lo = lo.min(value);
                hi = hi.max(value);
            }
        }
    }
    // Use the actual gap on either side of the rounded midpoint. Pad the
    // finite radius outward for rounding in the distance and bound arithmetic.
    let gap = (centre - bounds.min).max(bounds.max - centre);
    let radius = gap.x.hypot(gap.y).hypot(gap.z) * (0.5 * lipschitz.max(1.0));
    if !radius.is_finite() || !lo.is_finite() || !hi.is_finite() {
        return folded;
    }
    let sampled = pad_field_bounds(lo - radius, hi + radius);
    let combined = (sampled.0.max(folded.0), sampled.1.min(folded.1));
    if combined.0 > combined.1 {
        // A disagreement cannot prove reuse safely.
        (f64::NEG_INFINITY, f64::INFINITY)
    } else {
        combined
    }
}

/// Maximum normal-stencil radius in clipmap voxels. Keep the stencil inside
/// the five-voxel pruning domain with one voxel of floating-point slack.
/// Match the constant in `clipmap_bake.wgsl`.
pub(crate) const NORMAL_STENCIL_MAX_H: f64 = 4.0;
const NORMAL_STENCIL_SPACING_FRACTION: f64 = 0.5;

/// Conservative reuse bounds for all distances consumed by a clipmap bake.
/// The normal atlas can widen its stencil to span one displacement cell.
/// Cover the maximum stencil of any active field, including before the GPU's
/// (usually tighter) exact sample extrema have been read back.
pub(crate) fn brick_bake_bounds(
    list: &EditList,
    active: &[EditId],
    domain: &BrickmapDomain,
    cell: u32,
    lipschitz: f64,
) -> (f64, f64) {
    let h = domain.h();
    let mut halo = 1.0_f64;
    if list.has_deformation() {
        for &id in active {
            if let Node::Deform { field, .. } = &list.edits()[id as usize].node {
                // Leave slack for f32 rounding of the voxel size and spacing.
                let radius = (NORMAL_STENCIL_SPACING_FRACTION * field.spacing() / h + 1e-5)
                    .ceil()
                    .clamp(1.0, NORMAL_STENCIL_MAX_H);
                halo = halo.max(radius);
            }
        }
    }
    field_bounds(
        list,
        active,
        &domain.brick_aabb(cell).expand(halo * h),
        lipschitz,
    )
}

/// True when `node` is the fBMSDF terrain primitive, possibly wrapped.
fn is_fbm_terrain(node: &Node) -> bool {
    match node {
        Node::Primitive(crate::primitive::Primitive::FbmTerrain(_)) => true,
        Node::Transform { child, .. }
        | Node::ScaleExact { child, .. }
        | Node::Offset { child, .. }
        | Node::Shell { child, .. } => is_fbm_terrain(child),
        _ => false,
    }
}

pub(crate) fn requires_interval_only(node: &Node) -> bool {
    match node {
        Node::Primitive(crate::Primitive::SampledField(field)) => field.has_multiple_levels(),
        Node::Primitive(_) => false,
        Node::Deform { .. } | Node::Repeat { .. } | Node::RepeatMod { .. } => true,
        Node::Mirror { child, .. } => requires_interval_only(child),
        Node::Transform { child, .. }
        | Node::ScaleExact { child, .. }
        | Node::Offset { child, .. }
        | Node::Shell { child, .. } => requires_interval_only(child),
        Node::Union(children) | Node::Intersection(children) => {
            children.iter().any(requires_interval_only)
        }
        Node::Difference { a, b }
        | Node::SmoothUnion { a, b, .. }
        | Node::SmoothIntersection { a, b, .. }
        | Node::SmoothDifference { a, b, .. } => {
            requires_interval_only(a) || requires_interval_only(b)
        }
    }
}

fn pad_field_bounds(lo: f64, hi: f64) -> (f64, f64) {
    let padding = (8.0 * f64::EPSILON * lo.abs().max(hi.abs())).max(f64::from_bits(1));
    (lo - padding, hi + padding)
}

/// Bake a whole level from active lists, for timing and for level-wide tests.
///
/// Uses [`ActivePolicy::Box`]; see [`active_edits_with`] for the exact variant.
///
/// Returns one entry per allocated slot, in slot order, or an empty vector when
/// the plan has no bricks.
pub fn bake_level(
    list: &EditList,
    index: &crate::edit_index::EditIndex,
    domain: &BrickmapDomain,
    cells: &[u32],
) -> Vec<BrickBake> {
    bake_level_with(list, index, domain, cells, ActivePolicy::Interval)
}

/// [`bake_level`] with an explicit policy.
pub fn bake_level_with(
    list: &EditList,
    index: &crate::edit_index::EditIndex,
    domain: &BrickmapDomain,
    cells: &[u32],
    policy: ActivePolicy,
) -> Vec<BrickBake> {
    let mut out = Vec::with_capacity(cells.len());
    for &cell in cells {
        if cell == EMPTY_SLOT {
            continue;
        }
        let active = active_edits_with(list, index, domain, cell, policy);
        out.push(bake_brick(list, &active, domain, cell));
    }
    out
}

/// Brick box expanded by the pruning margin used by the tape path.
pub fn prune_domain(domain: &BrickmapDomain, cell: u32) -> crate::math::Aabb {
    domain
        .brick_aabb(cell)
        .expand(domain.h() * crate::brickmap::PRUNE_MARGIN_H)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EditList, Node};

    #[test]
    fn smooth_interval_extrema_follow_the_ordered_fold() {
        let a = Interval::new(-0.2, 0.3);
        let b = Interval::new(-0.1, 0.45);
        for op in [
            EditOp::SmoothUnion { k: 0.4 },
            EditOp::SmoothSubtract { k: 0.4 },
            EditOp::SmoothIntersect { k: 0.4 },
        ] {
            let range = fold_interval(a, op, b);
            let corners = [a.lo, a.hi]
                .into_iter()
                .flat_map(|x| [b.lo, b.hi].map(|y| op.fold(x, y)));
            assert_eq!(range.lo, corners.clone().fold(f64::INFINITY, f64::min));
            assert_eq!(range.hi, corners.fold(f64::NEG_INFINITY, f64::max));
        }
    }

    #[test]
    fn long_smooth_strokes_preserve_brick_samples_and_bounds() {
        let domain = BrickmapDomain::new(Vec3::new(0.9, -0.1, -0.1), 64, 0.2).unwrap();
        let mut list = EditList::new(Node::sphere(1.0));
        for i in 0..320 {
            let op = if i % 40 < 20 {
                EditOp::SmoothUnion { k: 0.2 }
            } else {
                EditOp::SmoothSubtract { k: 0.2 }
            };
            let centre = Vec3::new(1.0, (i % 20) as f64 * 0.1 - 1.0, 0.1);
            list.push(op, Node::translate(centre, Node::sphere(0.3)));
        }
        let active = dominance_active_edits(&list, &domain, 0);
        assert!(active.len() < list.len());
        assert_eq!(
            bake_brick(&list, &active, &domain, 0),
            bake_brick(&list, &all_edits(&list), &domain, 0)
        );
        let bounds = domain.brick_aabb(0);
        let (lo, hi) = field_bounds(&list, &active, &bounds, 1.0);
        assert!(hi - lo <= bounds.size().length() + 1e-6);
        for i in 0..=32 {
            let p = bounds.min + bounds.size() * (f64::from(i) / 32.0);
            assert!((lo..=hi).contains(&list.eval(p)));
        }
    }

    #[test]
    fn field_bounds_cover_a_scaled_sphere_between_probes() {
        let bounds = Aabb::new(Vec3::ZERO, Vec3::new(8.0, 4.0, 2.0));
        let sphere = Node::translate(
            bounds.max * 0.25,
            Node::scale(Vec3::splat(0.5), Node::sphere(1.0)),
        );
        let lipschitz = sphere.lipschitz();
        let list = EditList::new(sphere);
        let (lo, hi) = field_bounds(&list, &all_edits(&list), &bounds, lipschitz);

        // The centre is farther from the nearest probe than any other point
        // in the box. Applying the correct radius and L recovers its minimum.
        assert!((-1.0 - 1e-12..=-1.0).contains(&lo));
        for x in 0..=8 {
            for y in 0..=8 {
                for z in 0..=8 {
                    let p = Vec3::new(f64::from(x), f64::from(y), f64::from(z)) * bounds.max / 8.0;
                    let distance = list.eval(p);
                    assert!((lo..=hi).contains(&distance), "{distance} at {p:?}");
                }
            }
        }
    }

    #[test]
    fn field_bounds_cover_jumps_at_asymmetric_repeat_seams() {
        let repeat = Node::repeat_mod(
            Vec3::splat(10.0),
            Node::translate(Vec3::new(4.0, 0.0, 0.0), Node::sphere(0.25)),
        );
        let lipschitz = repeat.lipschitz();
        let list = EditList::new(repeat);
        let bounds = Aabb::new(Vec3::new(4.9, 0.0, 0.0), Vec3::new(5.4, 0.0, 0.0));
        let (lo, hi) = field_bounds(&list, &all_edits(&list), &bounds, lipschitz);
        let just_after_wrap = list.eval(Vec3::new(5.0, 0.0, 0.0));
        assert!((lo..=hi).contains(&just_after_wrap));
    }

    #[test]
    fn a_flat_field_quantises_symmetrically() {
        // A thin slab through z = 0: the brick containing the origin straddles
        // its surface, which is the case that has to survive quantization.
        let list = EditList::new(Node::cuboid(Vec3::new(100.0, 100.0, 0.0625)));
        let domain = BrickmapDomain::new(Vec3::splat(-4.0), 64, 8.0 / 64.0).unwrap();
        let cell = domain.index(32, 32, 32);
        let active = all_edits(&list);
        let bake = bake_brick(&list, &active, &domain, cell);

        assert!(bake.flags & BRICK_SURFACE != 0);
        // Every sample decodes to within one quantization step of the truth.
        for z in 0..SIDE {
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let index = x + SIDE * (y + SIDE * z);
                    let p = domain.brick_origin(cell)
                        + Vec3::new(x as f64, y as f64, z as f64) * domain.h();
                    let truth = list.eval(p);
                    assert!(
                        (bake.decode(index) - truth).abs() <= bake.step() * 0.5 + 1e-9,
                        "sample {index}: {} vs {truth}",
                        bake.decode(index)
                    );
                }
            }
        }
    }

    #[test]
    fn an_empty_active_list_leaves_the_world_empty() {
        let list = EditList::new(Node::sphere(1.0));
        let domain = BrickmapDomain::new(Vec3::splat(-4.0), 64, 8.0 / 64.0).unwrap();
        let bake = bake_brick(&list, &[], &domain, 0);
        // No edits folds to +inf everywhere: nothing to draw, so the brick is
        // flagged empty rather than given a decodable value.
        assert!(bake.is_empty());
        assert!(!bake.is_uncertain());
        assert!(bake.bytes.iter().all(|byte| *byte == 255));
    }
}
