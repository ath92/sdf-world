//! Compact inverse sculpt maps and a sparse, immutable displacement lattice.
//!
//! Samples are located at integer multiples of the field's sample spacing in world
//! space. Only the recent analytic maps need to be replayed at a query point.
//! Consolidating those maps replaces the affected bricks while previous field
//! snapshots retain their original samples through shared ownership.

use crate::Symmetry;
use crate::math::{Aabb, Vec3};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub const DEFORM_SPACING: f64 = 0.025;
pub const DEFORM_BRICK_SIZE: usize = 16;
const SAMPLE_COUNT: usize = DEFORM_BRICK_SIZE * DEFORM_BRICK_SIZE * DEFORM_BRICK_SIZE;
const RECENT_LIMIT: usize = 10;
// Keep both displacement gradients strictly below one, even at full strength.
// Grab's maximum gradient is 0.5 * 8/(3 sqrt(3)) ≈ 0.77.
pub const MAX_GRAB_FRACTION: f64 = 0.5;
pub const MAX_PINCH_STRENGTH: f64 = 0.7;
const FALLOFF_GRADIENT: f64 = 1.539600717839002; // 8/(3 sqrt(3))
const PINCH_DISPLACEMENT: f64 = 0.2862167011199731; // 16/(25 sqrt(5))
type Key = [i32; 3];
type Sample = [f32; 3];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WarpKind {
    /// Forward translation of the brush centre, used negatively in the inverse map.
    Grab { delta: Vec3 },
    /// Positive strength pinches the surface, and negative strength expands it.
    Pinch { normal: Vec3, strength: f64 },
}

#[derive(Clone, Copy, Debug)]
pub struct Warp {
    center: Vec3,
    radius: f64,
    /// Precomputed 1/radius to replace per-call division in displacement().
    inv_radius: f64,
    kind: WarpKind,
    symmetry: Symmetry,
    overlap_scale: f64,
}

impl PartialEq for Warp {
    fn eq(&self, other: &Self) -> bool {
        // inv_radius is derived from radius; exclude it from equality.
        self.center == other.center
            && self.radius == other.radius
            && self.kind == other.kind
            && self.symmetry == other.symmetry
    }
}

impl Warp {
    pub fn grab(center: Vec3, radius: f64, delta: Vec3) -> Option<Self> {
        if !valid_support(center, radius) || !delta.is_finite() || delta == Vec3::ZERO {
            return None;
        }
        // Scale robustly even for exceptionally large finite pointer jumps.
        let max_component = delta.abs().max_element();
        let direction = delta / max_component;
        let max_length = radius * MAX_GRAB_FRACTION;
        let delta = if max_component > max_length / direction.length() {
            direction.normalize() * max_length
        } else {
            delta
        };
        Some(Self {
            center,
            radius,
            inv_radius: 1.0 / radius,
            kind: WarpKind::Grab { delta },
            symmetry: Symmetry::default(),
            overlap_scale: 1.0,
        })
    }

    pub fn pinch(center: Vec3, radius: f64, normal: Vec3, strength: f64) -> Option<Self> {
        if !valid_support(center, radius) || !strength.is_finite() || strength == 0.0 {
            return None;
        }
        let normal = normal.try_normalize()?;
        let strength = strength.clamp(-MAX_PINCH_STRENGTH, MAX_PINCH_STRENGTH);
        Some(Self {
            center,
            radius,
            inv_radius: 1.0 / radius,
            kind: WarpKind::Pinch { normal, strength },
            symmetry: Symmetry::default(),
            overlap_scale: 1.0,
        })
    }

    /// One simultaneous, reflection-equivariant inverse map. The overlap
    /// factor bounds the sum of the displacement gradients by the original
    /// brush gradient, even when supports coincide at a plane.
    pub fn with_symmetry(mut self, symmetry: Symmetry) -> Option<Self> {
        if !symmetry.enabled() {
            self.symmetry = Symmetry::default();
            self.overlap_scale = 1.0;
            return Some(self);
        }
        if symmetry
            .reflections()
            .any(|mask| !valid_support(symmetry.reflect_point(self.center, mask), self.radius))
        {
            return None;
        }
        let offset = (self.center - symmetry.origin()).abs() / self.radius;
        let mut bound = 0.0;
        for mask in symmetry.reflections() {
            // At any point choose its nearest reflected centre. Every other
            // centre is at least this far away along each differing axis.
            let mut distance2 = 0.0;
            for axis in 0..3 {
                if mask & (1 << axis) != 0 {
                    distance2 += offset[axis] * offset[axis];
                }
            }
            // Both the normalized compact falloff gradient and weight are
            // bounded by min(1, 4 * (1 - t²)). This bound tends continuously
            // to zero as supports cease overlapping.
            bound += (4.0 * (1.0 - distance2)).clamp(0.0, 1.0);
        }
        self.symmetry = symmetry;
        self.overlap_scale = 1.0 / bound;
        Some(self)
    }

    pub fn symmetry(&self) -> Symmetry {
        self.symmetry
    }

    /// The individual supports and scaled motions of the simultaneous map.
    pub fn lobes(&self) -> impl Iterator<Item = Self> + '_ {
        self.symmetry.reflections().map(|mask| {
            let kind = match self.kind {
                WarpKind::Grab { delta } => WarpKind::Grab {
                    delta: self.symmetry.reflect_vector(delta, mask) * self.overlap_scale,
                },
                WarpKind::Pinch { normal, strength } => WarpKind::Pinch {
                    normal: self.symmetry.reflect_vector(normal, mask),
                    strength: strength * self.overlap_scale,
                },
            };
            Self {
                center: self.symmetry.reflect_point(self.center, mask),
                radius: self.radius,
                inv_radius: self.inv_radius,
                kind,
                symmetry: Symmetry::default(),
                overlap_scale: 1.0,
            }
        })
    }

    pub fn support_regions(&self) -> impl Iterator<Item = Aabb> + '_ {
        self.lobes()
            .map(|lobe| Aabb::from_center_half(lobe.center, Vec3::splat(lobe.radius)))
    }

    pub fn center(&self) -> Vec3 {
        self.center
    }
    pub fn radius(&self) -> f64 {
        self.radius
    }
    pub fn kind(&self) -> WarpKind {
        self.kind
    }

    pub fn support(&self) -> Aabb {
        self.symmetry.mirrored_bounds(Aabb::from_center_half(
            self.center,
            Vec3::splat(self.radius),
        ))
    }

    fn displacement(&self, p: Vec3) -> Vec3 {
        if self.symmetry.enabled() {
            self.lobes().map(|lobe| lobe.local_displacement(p)).sum()
        } else {
            self.local_displacement(p)
        }
    }

    fn local_displacement(&self, p: Vec3) -> Vec3 {
        let v = p - self.center;
        let t2 = (v * self.inv_radius).length_squared();
        if t2 >= 1.0 {
            return Vec3::ZERO;
        }
        let w = 1.0 - t2;
        let weight = w * w;
        match self.kind {
            WarpKind::Grab { delta } => -delta * weight,
            WarpKind::Pinch { normal, strength } => {
                (v - normal * v.dot(normal)) * (strength * weight)
            }
        }
    }

    pub fn map(&self, p: Vec3) -> Vec3 {
        p + self.displacement(p)
    }

    pub fn max_displacement(&self) -> f64 {
        match self.kind {
            WarpKind::Grab { delta } => stable_length(delta),
            WarpKind::Pinch { strength, .. } => self.radius * strength.abs() * PINCH_DISPLACEMENT,
        }
    }

    /// Bound on the displacement gradient, in the Euclidean operator norm.
    fn gradient_bound(&self) -> f64 {
        match self.kind {
            // Max derivative of (1 - t²)² on [0, 1].
            WarpKind::Grab { delta } => FALLOFF_GRADIENT * stable_length(delta) / self.radius,
            // Write the displacement Jacobian as s P (w I - 4 (1-t²) u uᵀ),
            // where P is the tangential projection and u = v / radius.
            // The symmetric factor has eigenvalues w and (1-t²)(1-5t²),
            // all in [-0.8, 1]; P has operator norm one.
            WarpKind::Pinch { strength, .. } => strength.abs(),
        }
    }

    fn source_bounds(&self, domain: Aabb) -> Aabb {
        if !self
            .support_regions()
            .any(|region| region.intersects(&domain))
        {
            return domain;
        }
        // A Grab's displacement gradient has norm < 1, including
        // overlapping symmetry lobes. Each mapped coordinate therefore
        // increases along its own axis. Bound its minimum on the low
        // face and maximum on the high face, using the monotone radial
        // falloff to choose the other two coordinates. This avoids
        // magnifying the width of a ray box on every successive Grab.
        if matches!(self.kind, WarpKind::Grab { .. }) {
            let mut mapped = domain;
            for lobe in self.lobes() {
                let WarpKind::Grab { delta } = lobe.kind else {
                    unreachable!()
                };
                let lo = domain.min - lobe.center;
                let hi = domain.max - lobe.center;
                let near = lo.max(-hi).max(Vec3::ZERO);
                let far = lo.abs().max(hi.abs());
                let weight = |v: Vec3| {
                    (1. - (v * lobe.inv_radius).length_squared())
                        .max(0.)
                        .powi(2)
                };
                for i in 0..3 {
                    if delta[i] == 0. {
                        continue;
                    }
                    let (mut lower, mut upper) = if delta[i] > 0. {
                        (near, far)
                    } else {
                        (far, near)
                    };
                    lower[i] = lo[i];
                    upper[i] = hi[i];
                    mapped.min[i] -= delta[i] * weight(lower);
                    mapped.max[i] -= delta[i] * weight(upper);
                }
            }
            return mapped;
        }
        let mut displacement_bounds =
            Aabb::from_center_half(Vec3::ZERO, Vec3::splat(self.max_displacement()));
        let reach = domain.size().length() * 0.5;
        let center_disp = self.displacement(domain.center());
        displacement_bounds = displacement_bounds.intersection(&Aabb::from_center_half(
            center_disp,
            Vec3::splat(self.gradient_bound() * reach),
        ));
        Aabb::new(
            domain.min + displacement_bounds.min,
            domain.max + displacement_bounds.max,
        )
    }

    fn hash_into(&self, hash: &mut u64) {
        for value in self.center.to_array().into_iter().chain([self.radius]) {
            hash_f64(hash, value);
        }
        if self.symmetry.enabled() {
            hash_f64(hash, f64::from(self.symmetry.axes()));
            for value in self.symmetry.origin().to_array() {
                hash_f64(hash, value);
            }
        }
        match self.kind {
            WarpKind::Grab { delta } => {
                hash_f64(hash, 0.0);
                for value in delta.to_array() {
                    hash_f64(hash, value);
                }
            }
            WarpKind::Pinch { normal, strength } => {
                hash_f64(hash, 1.0);
                for value in normal.to_array().into_iter().chain([strength]) {
                    hash_f64(hash, value);
                }
            }
        }
    }
}

fn valid_support(center: Vec3, radius: f64) -> bool {
    // Brick coordinates must be exactly representable in the GPU's numeric
    // f32 metadata. Leave room for the halo and neighbouring samples.
    let lattice_limit = f64::from((1 << 24) - 2) * DEFORM_BRICK_SIZE as f64 * DEFORM_SPACING;
    center.is_finite()
        && radius.is_finite()
        && radius >= f64::from(f32::MIN_POSITIVE)
        && (center.abs().max_element() + radius) < lattice_limit
}

fn stable_length(value: Vec3) -> f64 {
    let scale = value.abs().max_element();
    if scale == 0.0 {
        0.0
    } else {
        (value / scale).length() * scale
    }
}

fn hash_f64(hash: &mut u64, value: f64) {
    // Canonicalize signed zero so equal warp parameters hash identically.
    let bits = if value == 0.0 { 0 } else { value.to_bits() };
    *hash = (*hash ^ bits).wrapping_mul(0x100000001b3);
}

#[derive(Clone, Debug, PartialEq)]
struct Brick {
    samples: Arc<[Sample]>,
    support: Aabb,
    displacement_bounds: Aabb,
    max_displacement: f64,
    internal_gradient: Vec3,
    gradient: Vec3,
}

impl Brick {
    fn new(key: Key, samples: Vec<Sample>, spacing: f64) -> Option<Self> {
        let mut support = Aabb::empty();
        let mut displacement_bounds = Aabb::new(Vec3::ZERO, Vec3::ZERO);
        let mut max_displacement: f64 = 0.0;
        let mut internal_gradient = Vec3::ZERO;
        for z in 0..DEFORM_BRICK_SIZE {
            for y in 0..DEFORM_BRICK_SIZE {
                for x in 0..DEFORM_BRICK_SIZE {
                    let index = sample_index(x, y, z);
                    let d = sample_vec(samples[index]);
                    if d != Vec3::ZERO {
                        let p = sample_position(key, x, y, z, spacing);
                        support = support.union(&Aabb::new(p, p));
                        displacement_bounds = displacement_bounds.union(&Aabb::new(d, d));
                        max_displacement = max_displacement.max(d.length());
                    }
                    if x + 1 < DEFORM_BRICK_SIZE {
                        internal_gradient.x = internal_gradient
                            .x
                            .max((d - sample_vec(samples[index + 1])).length());
                    }
                    if y + 1 < DEFORM_BRICK_SIZE {
                        internal_gradient.y = internal_gradient
                            .y
                            .max((d - sample_vec(samples[index + DEFORM_BRICK_SIZE])).length());
                    }
                    if z + 1 < DEFORM_BRICK_SIZE {
                        internal_gradient.z = internal_gradient.z.max(
                            (d - sample_vec(
                                samples[index + DEFORM_BRICK_SIZE * DEFORM_BRICK_SIZE],
                            ))
                            .length(),
                        );
                    }
                }
            }
        }
        if support.is_empty() {
            return None;
        }
        Some(Self {
            samples: Arc::from(samples),
            support: support.expand(spacing),
            displacement_bounds,
            max_displacement,
            internal_gradient,
            gradient: internal_gradient,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Lattice {
    spacing: f64,
    bricks: BTreeMap<Key, Brick>,
    support: Aabb,
    displacement_bounds: Aabb,
    max_displacement: f64,
    gradient_bound: f64,
}

/// Direct-mapped cache of brick references for repeated lookups during
/// lattice consolidation. Consecutive resampling queries are spatially
/// coherent, so a small cache avoids most BTreeMap traversals.
struct BrickCache<'a> {
    entries: [Option<(Key, &'a Brick)>; 16],
}

impl<'a> BrickCache<'a> {
    fn new() -> Self {
        Self {
            entries: Default::default(),
        }
    }

    fn get(&mut self, lattice: &'a Lattice, key: Key) -> Option<&'a Brick> {
        let slot = {
            let mut h = (key[0] as u32).wrapping_mul(0x9E37_79B1)
                ^ (key[1] as u32).wrapping_mul(0x85EB_CA77)
                ^ (key[2] as u32).wrapping_mul(0xC2B2_AE3D);
            h ^= h >> 16;
            (h as usize) & 15
        };
        if let Some((cached_key, brick)) = self.entries[slot] {
            if cached_key == key {
                return Some(brick);
            }
        }
        let brick = lattice.bricks.get(&key)?;
        self.entries[slot] = Some((key, brick));
        Some(brick)
    }
}

impl Default for Lattice {
    fn default() -> Self {
        Self {
            spacing: DEFORM_SPACING,
            bricks: BTreeMap::new(),
            support: Aabb::empty(),
            displacement_bounds: Aabb::new(Vec3::ZERO, Vec3::ZERO),
            max_displacement: 0.0,
            gradient_bound: 0.0,
        }
    }
}

impl Lattice {
    fn sample(&self, cell: Key) -> Vec3 {
        let (key, local) = split_cell(cell);
        self.bricks.get(&key).map_or(Vec3::ZERO, |brick| {
            sample_vec(brick.samples[sample_index(local[0], local[1], local[2])])
        })
    }

    fn displacement(&self, p: Vec3) -> Vec3 {
        if !self.support.contains(p) {
            return Vec3::ZERO;
        }
        let lattice_p = p / self.spacing;
        let base = lattice_p.floor();
        let cell = base.as_ivec3().to_array();
        let t = lattice_p - base;
        let (key, local) = split_cell(cell);
        let mut corners = [Vec3::ZERO; 8];
        if local.iter().all(|&coord| coord + 1 < DEFORM_BRICK_SIZE) {
            // Most queries need only one brick lookup.
            let Some(brick) = self.bricks.get(&key) else {
                return Vec3::ZERO;
            };
            let base_index = sample_index(local[0], local[1], local[2]);
            for z in 0..2 {
                for y in 0..2 {
                    for x in 0..2 {
                        corners[x + 2 * y + 4 * z] =
                            sample_vec(brick.samples[base_index + sample_index(x, y, z)]);
                    }
                }
            }
        } else {
            for z in 0..2 {
                for y in 0..2 {
                    for x in 0..2 {
                        corners[x + 2 * y + 4 * z] = self.sample([
                            cell[0] + x as i32,
                            cell[1] + y as i32,
                            cell[2] + z as i32,
                        ]);
                    }
                }
            }
        }
        let low = corners[0]
            .lerp(corners[1], t.x)
            .lerp(corners[2].lerp(corners[3], t.x), t.y);
        let high = corners[4]
            .lerp(corners[5], t.x)
            .lerp(corners[6].lerp(corners[7], t.x), t.y);
        low.lerp(high, t.z)
    }

    /// Like [`Self::displacement`] but uses a brick cache to avoid repeated
    /// BTreeMap lookups during consolidation resampling.
    fn displacement_cached<'a>(&'a self, p: Vec3, cache: &mut BrickCache<'a>) -> Vec3 {
        if !self.support.contains(p) {
            return Vec3::ZERO;
        }
        let lattice_p = p / self.spacing;
        let base = lattice_p.floor();
        let cell = base.as_ivec3().to_array();
        let t = lattice_p - base;
        let (key, local) = split_cell(cell);
        let mut corners = [Vec3::ZERO; 8];
        if local.iter().all(|&coord| coord + 1 < DEFORM_BRICK_SIZE) {
            // Fast path: single brick lookup via cache.
            let Some(brick) = cache.get(self, key) else {
                return Vec3::ZERO;
            };
            let base_index = sample_index(local[0], local[1], local[2]);
            for z in 0..2 {
                for y in 0..2 {
                    for x in 0..2 {
                        corners[x + 2 * y + 4 * z] =
                            sample_vec(brick.samples[base_index + sample_index(x, y, z)]);
                    }
                }
            }
        } else {
            // Boundary path: up to 8 brick lookups, all through the cache.
            for z in 0..2 {
                for y in 0..2 {
                    for x in 0..2 {
                        let corner_cell =
                            [cell[0] + x as i32, cell[1] + y as i32, cell[2] + z as i32];
                        let (corner_key, corner_local) = split_cell(corner_cell);
                        corners[x + 2 * y + 4 * z] =
                            cache.get(self, corner_key).map_or(Vec3::ZERO, |brick| {
                                sample_vec(
                                    brick.samples[sample_index(
                                        corner_local[0],
                                        corner_local[1],
                                        corner_local[2],
                                    )],
                                )
                            });
                    }
                }
            }
        }
        let low = corners[0]
            .lerp(corners[1], t.x)
            .lerp(corners[2].lerp(corners[3], t.x), t.y);
        let high = corners[4]
            .lerp(corners[5], t.x)
            .lerp(corners[6].lerp(corners[7], t.x), t.y);
        low.lerp(high, t.z)
    }

    fn source_bounds(&self, domain: Aabb) -> Aabb {
        if !self.support.intersects(&domain) {
            return domain;
        }
        // All contributing samples lie between these inclusive lattice indices.
        // For small planner domains, use nearby bricks' displacement bounds.
        let clipped = domain.intersection(&self.support);
        let first = split_cell((clipped.min / self.spacing).floor().as_ivec3().to_array()).0;
        let last = split_cell((clipped.max / self.spacing).ceil().as_ivec3().to_array()).0;
        let mut bounds = self.displacement_bounds;
        if (0..3).all(|axis| last[axis] - first[axis] <= 1) {
            bounds = Aabb::new(Vec3::ZERO, Vec3::ZERO);
            for z in first[2]..=last[2] {
                for y in first[1]..=last[1] {
                    for x in first[0]..=last[0] {
                        if let Some(brick) = self.bricks.get(&[x, y, z]) {
                            bounds = bounds.union(&brick.displacement_bounds);
                        }
                    }
                }
            }
        }
        // A whole brick can straddle the surface even for a tiny ray
        // segment. Tighten the displacement around the actual centre sample
        // when the gradient gives a smaller bound than the brick range.
        let reach = self.gradient_bound * domain.size().length() * 0.5;
        if 2.0 * reach < bounds.size().max_element() {
            bounds = bounds.intersection(&Aabb::from_center_half(
                self.displacement(domain.center()),
                Vec3::splat(reach),
            ));
        }
        Aabb::new(domain.min + bounds.min, domain.max + bounds.max)
    }

    fn consolidated(&self, recent: &[Warp]) -> Self {
        self.resample(recent, |v| v)
    }

    fn resample(&self, recent: &[Warp], quantize: impl Fn(f32) -> f32 + Copy) -> Self {
        // A sample outside all supports stays unchanged. Restrict work to
        // the union of each brush's integer bounds within a brick, rather
        // than resampling whole halo bricks for a small brush.
        let mut affected = BTreeMap::<Key, Aabb>::new();
        for bounds in recent.iter().flat_map(Warp::support_regions) {
            let first = split_cell((bounds.min / self.spacing).floor().as_ivec3().to_array()).0;
            let last = split_cell((bounds.max / self.spacing).ceil().as_ivec3().to_array()).0;
            for z in first[2]..=last[2] {
                for y in first[1]..=last[1] {
                    for x in first[0]..=last[0] {
                        affected
                            .entry([x, y, z])
                            .and_modify(|region| *region = region.union(&bounds))
                            .or_insert(bounds);
                    }
                }
            }
        }
        let mut next = self.clone();
        let mut changed = BTreeSet::new();
        let mut cache = BrickCache::new();
        for (key, region) in affected {
            let origin = sample_position(key, 0, 0, 0, self.spacing);
            let low = ((region.min - origin) / self.spacing)
                .floor()
                .max(Vec3::ZERO)
                .as_uvec3();
            let high = ((region.max - origin) / self.spacing)
                .ceil()
                .min(Vec3::splat((DEFORM_BRICK_SIZE - 1) as f64))
                .as_uvec3();
            let mut samples = self.bricks.get(&key).map_or_else(
                || vec![[0.0; 3]; SAMPLE_COUNT],
                |brick| brick.samples.to_vec(),
            );
            let mut differs = false;
            for z in low.z as usize..=high.z as usize {
                for y in low.y as usize..=high.y as usize {
                    for x in low.x as usize..=high.x as usize {
                        let p = sample_position(key, x, y, z, self.spacing);
                        let q = map_recent(recent, p);
                        if p == q {
                            continue;
                        }
                        let sample = (q - p + self.displacement_cached(q, &mut cache))
                            .as_vec3()
                            .to_array()
                            .map(quantize);
                        let entry = &mut samples[sample_index(x, y, z)];
                        differs |= *entry != sample;
                        *entry = sample;
                    }
                }
            }
            if !differs {
                continue;
            }
            if let Some(brick) = Brick::new(key, samples, self.spacing) {
                next.bricks.insert(key, brick);
            } else {
                next.bricks.remove(&key);
            }
            // The edited samples can also change the gradient across a seam.
            changed.insert(key);
            for axis in 0..3 {
                for step in [-1, 1] {
                    let mut neighbor = key;
                    neighbor[axis] += step;
                    changed.insert(neighbor);
                }
            }
        }
        for key in changed {
            if next.bricks.contains_key(&key) {
                let gradient = next.brick_gradient(key);
                next.bricks.get_mut(&key).unwrap().gradient = gradient;
            }
        }
        next.update_bounds();
        next
    }

    fn brick_gradient(&self, key: Key) -> Vec3 {
        let brick = &self.bricks[&key];
        let mut gradient = brick.internal_gradient;
        for axis in 0..3 {
            let u = (axis + 1) % 3;
            let v = (axis + 2) % 3;
            for step in [-1, 1] {
                let mut neighbor = key;
                neighbor[axis] += step;
                let neighbor = self.bricks.get(&neighbor);
                for i in 0..DEFORM_BRICK_SIZE {
                    for j in 0..DEFORM_BRICK_SIZE {
                        let mut local = [0; 3];
                        local[u] = i;
                        local[v] = j;
                        local[axis] = if step == 1 { DEFORM_BRICK_SIZE - 1 } else { 0 };
                        let d =
                            sample_vec(brick.samples[sample_index(local[0], local[1], local[2])]);
                        local[axis] = DEFORM_BRICK_SIZE - 1 - local[axis];
                        let other = neighbor.map_or(Vec3::ZERO, |brick| {
                            sample_vec(brick.samples[sample_index(local[0], local[1], local[2])])
                        });
                        gradient[axis] = gradient[axis].max((d - other).length());
                    }
                }
            }
        }
        gradient
    }

    fn fingerprint(&self) -> u64 {
        let mut hash = 0xcbf29ce484222325u64;
        let mut mix = |value: u64| {
            hash = (hash ^ value).wrapping_mul(0x100000001b3);
        };
        mix(self.spacing.to_bits());
        mix(self.bricks.len() as u64);
        for (key, brick) in &self.bricks {
            for component in key {
                mix(u64::from(*component as u32));
            }
            for sample in brick.samples.iter() {
                for component in sample {
                    mix(u64::from(component.to_bits()));
                }
            }
        }
        hash
    }

    fn update_bounds(&mut self) {
        self.support = Aabb::empty();
        self.displacement_bounds = Aabb::new(Vec3::ZERO, Vec3::ZERO);
        self.max_displacement = 0.0;
        let mut axis_gradient = Vec3::ZERO;
        for brick in self.bricks.values() {
            self.support = self.support.union(&brick.support);
            self.displacement_bounds = self.displacement_bounds.union(&brick.displacement_bounds);
            self.max_displacement = self.max_displacement.max(brick.max_displacement);
            axis_gradient = axis_gradient.max(brick.gradient);
        }
        // Each partial derivative of a trilinear interpolant is a convex
        // combination of lattice edges parallel to that axis. Bound the operator
        // norm by the Frobenius norm from these three column bounds.
        self.gradient_bound = axis_gradient.length() / self.spacing;
    }
}

fn sample_position(key: Key, x: usize, y: usize, z: usize, spacing: f64) -> Vec3 {
    let cell = [x, y, z];
    Vec3::from_array(std::array::from_fn(|axis| {
        f64::from(key[axis] * DEFORM_BRICK_SIZE as i32 + cell[axis] as i32) * spacing
    }))
}

fn split_cell(cell: Key) -> (Key, [usize; 3]) {
    let size = DEFORM_BRICK_SIZE as i32;
    (
        cell.map(|v| v.div_euclid(size)),
        cell.map(|v| v.rem_euclid(size) as usize),
    )
}

fn sample_index(x: usize, y: usize, z: usize) -> usize {
    x + DEFORM_BRICK_SIZE * (y + DEFORM_BRICK_SIZE * z)
}

fn sample_vec(sample: Sample) -> Vec3 {
    Vec3::from_array(sample.map(f64::from))
}

fn map_recent(recent: &[Warp], mut p: Vec3) -> Vec3 {
    for warp in recent.iter().rev() {
        p = warp.map(p);
    }
    p
}

/// One immutable snapshot of the inverse sculpt displacement field.
#[derive(Clone, Debug, PartialEq)]
pub struct DeformField {
    fingerprint: u64,
    /// Content identity of the sampled lattice (independent of recent maps).
    lattice_fingerprint: u64,
    lattice: Arc<Lattice>,
    recent: Vec<Warp>,
    pending_support: Aabb,
    support: Aabb,
    max_displacement: f64,
    lipschitz: f64,
}

impl Default for DeformField {
    fn default() -> Self {
        let lattice = Lattice::default();
        let lattice_fingerprint = lattice.fingerprint();
        Self {
            fingerprint: 0xcbf29ce484222325,
            lattice_fingerprint,
            lattice: Arc::new(lattice),
            recent: Vec::new(),
            pending_support: Aabb::empty(),
            support: Aabb::empty(),
            max_displacement: 0.0,
            lipschitz: 1.0,
        }
    }
}

impl DeformField {
    /// Use a coarser displacement grid for proportionally larger sculptures.
    /// The grid stays fixed across all strokes and consolidation batches.
    pub fn with_lattice_scale(scale: u32) -> Self {
        let mut field = Self::default();
        let spacing = DEFORM_SPACING * f64::from(scale.max(1));
        Arc::make_mut(&mut field.lattice).spacing = spacing;
        field.lattice_fingerprint = field.lattice.fingerprint();
        if spacing != DEFORM_SPACING {
            hash_f64(&mut field.fingerprint, spacing);
        }
        field
    }

    /// Worker-only preview. Sample the authored composition once, without
    /// compounding interpolation errors from earlier preview generations.
    /// The caller checks the measured error before using this approximation.
    pub fn sampled_preview(
        warps: &[Warp],
        spacing: f64,
        quantize: impl Fn(f32) -> f32 + Copy,
    ) -> Option<Self> {
        if !(2..=64).contains(&warps.len()) || !(0.001..=1.).contains(&spacing) {
            return None;
        }
        let bounds = warps
            .iter()
            .fold(Aabb::empty(), |a, w| a.union(&w.support()));
        let extent = bounds.size() / spacing;
        if !bounds.is_finite()
            || extent.max_element() > 96.
            || (extent + Vec3::splat(3.)).element_product() > 650_000.
            || bounds.min.abs().max(bounds.max.abs()).max_element() / spacing > 1e6
        {
            return None;
        }
        let lattice = Lattice {
            spacing,
            ..Default::default()
        }
        .resample(warps, quantize);
        let fingerprint = lattice.fingerprint();
        Some(Self::from_decoded_lattice(lattice, fingerprint))
    }

    pub fn spacing(&self) -> f64 {
        self.lattice.spacing
    }

    pub fn appended(&self, warp: Warp) -> Self {
        self.append_impl(warp, true)
    }

    /// Append an active preview analytically, deferring consolidation until
    /// commit when this is the tenth map. If the caller previews an already
    /// full queue, consolidate to keep the number of maps strictly bounded.
    pub fn preview(&self, warp: Warp) -> Self {
        self.append_impl(warp, false)
    }

    pub fn needs_consolidation(&self) -> bool {
        self.recent.len() >= RECENT_LIMIT
    }

    /// Fold every recent analytic map into the sampled lattice. The result
    /// evaluates the same map (up to lattice interpolation) with no recent
    /// maps, which keeps `lipschitz()` small enough for interactive picking.
    pub fn consolidated(&self) -> Self {
        if self.recent.is_empty() {
            return self.clone();
        }
        let mut next = self.clone();
        next.lattice = Arc::new(next.lattice.consolidated(&next.recent));
        next.lattice_fingerprint = next.lattice.fingerprint();
        next.recent.clear();
        next.pending_support = Aabb::empty();
        next.update_bounds();
        next
    }

    fn append_impl(&self, warp: Warp, consolidate: bool) -> Self {
        let mut next = self.clone();
        if next.needs_consolidation() {
            next.lattice = Arc::new(next.lattice.consolidated(&next.recent));
            next.lattice_fingerprint = next.lattice.fingerprint();
            next.recent.clear();
            next.pending_support = Aabb::empty();
        }
        next.recent.push(warp);
        warp.hash_into(&mut next.fingerprint);
        next.pending_support = next
            .pending_support
            .union(&warp.support().expand(self.spacing()));
        if consolidate && next.needs_consolidation() {
            next.lattice = Arc::new(next.lattice.consolidated(&next.recent));
            next.lattice_fingerprint = next.lattice.fingerprint();
            next.recent.clear();
            next.pending_support = Aabb::empty();
        }
        next.support = next.lattice.support.union(&next.pending_support);
        next.update_bounds();
        next
    }

    fn update_bounds(&mut self) {
        let lattice_displacement = self.lattice.max_displacement;
        let lattice_lipschitz = 1.0 + self.lattice.gradient_bound;
        self.max_displacement = lattice_displacement;
        self.lipschitz = lattice_lipschitz;
        let mut displacement = [0.0; RECENT_LIMIT];
        let mut lipschitz = [1.0; RECENT_LIMIT];
        // Each analytic map is identity on and outside its support, and has
        // displacement gradient < 1. It is injective, so an input inside the
        // support also maps inside it. A trajectory of active maps therefore
        // follows a chain of overlapping supports, from newest to oldest.
        // Bound each chain instead of multiplying the gradients of distant
        // gestures that cannot both affect the same point.
        for (i, warp) in self.recent.iter().enumerate() {
            let support = warp.support();
            if support.intersects(&self.lattice.support) {
                displacement[i] = lattice_displacement;
                lipschitz[i] = lattice_lipschitz;
            }
            for (j, older) in self.recent[..i].iter().enumerate() {
                if support.intersects(&older.support()) {
                    displacement[i] = displacement[i].max(displacement[j]);
                    lipschitz[i] = lipschitz[i].max(lipschitz[j]);
                }
            }
            displacement[i] += warp.max_displacement();
            lipschitz[i] *= 1.0 + warp.gradient_bound();
            self.max_displacement = self.max_displacement.max(displacement[i]);
            self.lipschitz = self.lipschitz.max(lipschitz[i]);
        }
    }

    pub fn map(&self, p: Vec3) -> Vec3 {
        if !self.support.contains(p) {
            return p;
        }
        let q = map_recent(&self.recent, p);
        q + self.lattice.displacement(q)
    }

    /// An enclosing domain for inverse-mapped points, used by interval planners.
    pub fn source_bounds(&self, domain: &Aabb) -> Aabb {
        if domain.is_empty() || !self.support.intersects(domain) {
            return *domain;
        }
        if !domain.is_finite() {
            return domain.expand(self.max_displacement);
        }
        let mut mapped = *domain;
        for warp in self.recent.iter().rev() {
            mapped = warp.source_bounds(mapped);
        }
        self.lattice.source_bounds(mapped)
    }

    /// Conservative world-space dirty regions between two snapshots. Shared
    /// brick allocations and common analytic prefixes need no invalidation.
    pub fn changed_regions(&self, other: &Self) -> Vec<Aabb> {
        let mut regions = Vec::new();
        let same_lattice = Arc::ptr_eq(&self.lattice, &other.lattice);
        let common = if same_lattice {
            self.recent
                .iter()
                .zip(&other.recent)
                .take_while(|(a, b)| a == b)
                .count()
        } else {
            // Analytic maps can transport a changed lattice sample into their
            // support, even when the map itself was shared by both snapshots.
            0
        };
        regions.extend(
            self.recent[common..]
                .iter()
                .chain(&other.recent[common..])
                .flat_map(Warp::support_regions),
        );
        if !same_lattice {
            // Nonzero sample bounds already include the trilinear halo.
            // A whole 16³ brick can be much larger than the brush.
            for (key, brick) in &self.lattice.bricks {
                match other.lattice.bricks.get(key) {
                    Some(next) if Arc::ptr_eq(&brick.samples, &next.samples) => {}
                    Some(next) if self.spacing() == other.spacing() => {
                        // Only changed lattice vertices and their trilinear
                        // neighborhoods can affect the inverse map. A small
                        // Grab may share a brick with a much older deformation.
                        let mut changed = Aabb::empty();
                        for (i, (a, b)) in brick.samples.iter().zip(next.samples.iter()).enumerate()
                        {
                            if a != b {
                                let n = DEFORM_BRICK_SIZE;
                                let p = sample_position(
                                    *key,
                                    i % n,
                                    i / n % n,
                                    i / (n * n),
                                    self.spacing(),
                                );
                                changed = changed.union(&Aabb::new(p, p));
                            }
                        }
                        if !changed.is_empty() {
                            regions.push(changed.expand(self.spacing()));
                        }
                    }
                    Some(next) => regions.push(brick.support.union(&next.support)),
                    None => regions.push(brick.support),
                }
            }
            for (key, brick) in &other.lattice.bricks {
                if !self.lattice.bricks.contains_key(key) {
                    regions.push(brick.support);
                }
            }
        }
        regions
    }

    pub fn max_displacement(&self) -> f64 {
        self.max_displacement
    }
    /// Upper bound for the inverse map in this box. A radial Grab's
    /// displacement derivative peaks at r/sqrt(3), falling to zero at
    /// both ends. Simultaneous reflected lobes add, successive maps compose.
    pub fn lipschitz_in(&self, domain: Aabb) -> f64 {
        if !self.support.intersects(&domain) {
            return 1.;
        }
        if !domain.is_finite() || !self.lattice.bricks.is_empty() {
            return self.lipschitz;
        }
        let mut area = domain;
        let mut lip = 1.;
        for warp in self.recent.iter().rev() {
            let mut slope = 0.;
            for lobe in warp.lobes() {
                let lo = (area.min - lobe.center) * lobe.inv_radius;
                let hi = (area.max - lobe.center) * lobe.inv_radius;
                let near = lo.max(-hi).max(Vec3::ZERO).length();
                if near >= 1. {
                    continue;
                }
                let far = lo.abs().max(hi.abs()).length();
                slope += match lobe.kind {
                    WarpKind::Grab { delta } => {
                        let t = (1. / 3.0_f64.sqrt()).clamp(near, far);
                        4. * t * (1. - t * t) * delta.length() * lobe.inv_radius
                    }
                    WarpKind::Pinch { .. } => lobe.gradient_bound(),
                };
            }
            lip *= 1. + slope.min(warp.gradient_bound());
            if self.recent.len() > 1 {
                area = warp.source_bounds(area);
            }
        }
        lip.min(self.lipschitz)
    }

    pub fn lipschitz(&self) -> f64 {
        self.lipschitz
    }

    pub fn fingerprint(&self) -> u64 {
        // A preview and a consolidated commit of the same gesture history have
        // different numeric representations and must invalidate packed caches.
        (self.fingerprint ^ self.recent.len() as u64).wrapping_mul(0x100000001b3)
    }

    /// Content identity of the sampled lattice, excluding recent analytic maps.
    ///
    /// Preview revisions share this across pointer samples, so a worker can
    /// cache the sparse lattice while receiving only the small recent-map list.
    pub fn lattice_fingerprint(&self) -> u64 {
        self.lattice_fingerprint
    }
    pub fn support(&self) -> Aabb {
        self.support
    }
    /// Support of unconsolidated maps, plus the interpolation halo a future
    /// consolidation can affect.
    pub fn pending_support(&self) -> Aabb {
        self.pending_support
    }
    /// Analytic maps in chronological order. Evaluate from newest to oldest.
    pub fn recent(&self) -> &[Warp] {
        &self.recent
    }
    /// Sorted signed brick coordinates and x-fastest displacement samples, for GPU packing.
    pub fn bricks(&self) -> impl Iterator<Item = (Key, &[Sample])> {
        self.lattice
            .bricks
            .iter()
            .map(|(key, brick)| (*key, brick.samples.as_ref()))
    }

    /// Encode this field's sparse sampled lattice as a bit-exact word list.
    ///
    /// Recent analytic maps are encoded separately by
    /// [`Self::encode_recent_words`] so previews that share a lattice can reuse
    /// one worker-side decode.
    pub fn encode_lattice_words(&self) -> Vec<u32> {
        let bricks = &self.lattice.bricks;
        let mut out = Vec::with_capacity(6 + bricks.len() * (3 + SAMPLE_COUNT * 3));
        out.push(LATTICE_WIRE_MAGIC);
        push_f64_words(&mut out, self.lattice.spacing);
        push_u64_words(&mut out, self.lattice_fingerprint);
        out.push(bricks.len() as u32);
        for (key, brick) in bricks {
            for component in key {
                out.push(*component as u32);
            }
            for sample in brick.samples.iter() {
                for component in sample {
                    out.push(component.to_bits());
                }
            }
        }
        out
    }

    /// Files cross a trust boundary that the in-process worker protocol does
    /// not. Check keys before doing signed neighbor arithmetic and reject
    /// pathological supports before a future Grab can resample them.
    pub(crate) fn from_document_words(lattice: &[u32], recent: &[u32]) -> Result<Self, String> {
        let data = lattice.get(6..).ok_or("Missing lattice header")?;
        for brick in data.chunks_exact(3 + SAMPLE_COUNT * 3) {
            if brick[..3]
                .iter()
                .any(|&v| (v as i32).unsigned_abs() >= 1 << 24)
                || brick[3..]
                    .iter()
                    .any(|&v| !(0.0..=100_000.0).contains(&f32::from_bits(v).abs()))
            {
                return Err("Invalid displacement samples".into());
            }
        }
        let base = Self::decode_lattice_words(lattice)?;
        if !(DEFORM_SPACING..=1.0).contains(&base.spacing())
            || base.lattice.fingerprint() != base.lattice_fingerprint
        {
            return Err("Invalid sculpt lattice".into());
        }
        let field = base.with_recent_words(recent)?;
        for warp in field.recent() {
            if !(0.001..=32.0).contains(&warp.radius)
                || warp.radius > field.spacing() * 256.0
                || warp.symmetry.origin().abs().max_element() > 1000.0
                || match warp.kind {
                    WarpKind::Grab { delta } => {
                        delta.length() > warp.radius * MAX_GRAB_FRACTION + 1e-10
                    }
                    WarpKind::Pinch { normal, strength } => {
                        !normal.is_normalized() || strength.abs() > MAX_PINCH_STRENGTH
                    }
                }
            {
                return Err("Invalid sculpt deformation".into());
            }
        }
        Ok(field)
    }

    /// Decode a [`Self::encode_lattice_words`] payload into a field whose
    /// recent-map stack is empty.
    ///
    /// Rebuild the derived brick gradients and lattice bounds exactly, as a
    /// worker needs the same `source_bounds` intervals as the main thread.
    pub fn decode_lattice_words(words: &[u32]) -> Result<Self, String> {
        let mut cursor = WireWords::new(words);
        if cursor.take()? != LATTICE_WIRE_MAGIC {
            return Err("invalid deformation lattice payload magic".into());
        }
        let spacing = cursor.f64()?;
        let lattice_fingerprint = cursor.u64()?;
        let count = cursor.take()? as usize;
        if !spacing.is_finite() || spacing <= 0.0 {
            return Err("invalid deformation lattice spacing".into());
        }
        let per_brick = 3 + SAMPLE_COUNT * 3;
        if cursor.remaining()
            != count
                .checked_mul(per_brick)
                .ok_or_else(|| "deformation lattice payload overflow".to_string())?
        {
            return Err("deformation lattice payload has the wrong length".into());
        }
        let mut lattice = Lattice {
            spacing,
            ..Lattice::default()
        };
        for _ in 0..count {
            let key = [
                cursor.take()? as i32,
                cursor.take()? as i32,
                cursor.take()? as i32,
            ];
            let mut samples = Vec::with_capacity(SAMPLE_COUNT);
            for _ in 0..SAMPLE_COUNT {
                samples.push([
                    f32::from_bits(cursor.take()?),
                    f32::from_bits(cursor.take()?),
                    f32::from_bits(cursor.take()?),
                ]);
            }
            let brick = Brick::new(key, samples, spacing)
                .ok_or_else(|| "deformation lattice contained an empty brick".to_string())?;
            lattice.bricks.insert(key, brick);
        }
        if cursor.remaining() != 0 {
            return Err("deformation lattice payload has trailing words".into());
        }
        let keys: Vec<Key> = lattice.bricks.keys().copied().collect();
        for key in keys {
            let gradient = lattice.brick_gradient(key);
            if let Some(brick) = lattice.bricks.get_mut(&key) {
                brick.gradient = gradient;
            }
        }
        lattice.update_bounds();
        Ok(Self::from_decoded_lattice(lattice, lattice_fingerprint))
    }

    /// Encode the raw field fingerprint and recent analytic-map stack.
    ///
    /// The raw fingerprint is kept so a reconstructed worker field has the
    /// same `Node::content_hash` identity as the main-thread field, not just
    /// the same mapping.
    pub fn encode_recent_words(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(3 + self.recent.len() * WARP_WORDS);
        push_u64_words(&mut out, self.fingerprint);
        out.push(self.recent.len() as u32);
        for warp in &self.recent {
            encode_warp_words(&mut out, warp);
        }
        out
    }

    /// Rebuild this field's lattice with a recent-map stack decoded from
    /// [`Self::encode_recent_words`], including the original raw fingerprint.
    pub fn with_recent_words(&self, words: &[u32]) -> Result<Self, String> {
        let mut cursor = WireWords::new(words);
        let fingerprint = cursor.u64()?;
        let count = cursor.take()? as usize;
        if count > RECENT_LIMIT {
            return Err("deformation field has too many recent maps".into());
        }
        let has_symmetry = cursor.remaining() == count * WARP_WORDS;
        if !has_symmetry && cursor.remaining() != count * LEGACY_WARP_WORDS {
            return Err("deformation recent-map payload has the wrong length".into());
        }
        let mut recent = Vec::with_capacity(count);
        for _ in 0..count {
            recent.push(decode_warp_words(&mut cursor, has_symmetry)?);
        }
        if cursor.remaining() != 0 {
            return Err("deformation recent-map payload has trailing words".into());
        }
        let spacing = self.lattice.spacing;
        let mut pending_support = Aabb::empty();
        for warp in &recent {
            pending_support = pending_support.union(&warp.support().expand(spacing));
        }
        let mut field = Self {
            fingerprint,
            lattice_fingerprint: self.lattice_fingerprint,
            lattice: self.lattice.clone(),
            recent,
            pending_support,
            support: self.lattice.support.union(&pending_support),
            max_displacement: 0.0,
            lipschitz: 1.0,
        };
        field.update_bounds();
        Ok(field)
    }

    fn from_decoded_lattice(lattice: Lattice, lattice_fingerprint: u64) -> Self {
        let mut field = Self {
            // This placeholder is replaced by `with_recent_words`; a decoded
            // lattice is only a worker cache entry.
            fingerprint: lattice_fingerprint,
            lattice_fingerprint,
            lattice: Arc::new(lattice),
            recent: Vec::new(),
            pending_support: Aabb::empty(),
            support: Aabb::empty(),
            max_displacement: 0.0,
            lipschitz: 1.0,
        };
        field.support = field.lattice.support;
        field.update_bounds();
        field
    }
}

const LATTICE_WIRE_MAGIC: u32 = 0x5344_464C;
const LEGACY_WARP_WORDS: usize = 17;
const WARP_WORDS: usize = 24;

struct WireWords<'a> {
    words: &'a [u32],
}

impl<'a> WireWords<'a> {
    fn new(words: &'a [u32]) -> Self {
        Self { words }
    }

    fn remaining(&self) -> usize {
        self.words.len()
    }

    fn take(&mut self) -> Result<u32, String> {
        let (value, rest) = self
            .words
            .split_first()
            .ok_or_else(|| "truncated deformation field payload".to_string())?;
        self.words = rest;
        Ok(*value)
    }

    fn f64(&mut self) -> Result<f64, String> {
        let low = self.take()?;
        let high = self.take()?;
        Ok(f64::from_bits(u64::from(low) | (u64::from(high) << 32)))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let low = self.take()?;
        let high = self.take()?;
        Ok(u64::from(low) | (u64::from(high) << 32))
    }
}

fn push_f64_words(out: &mut Vec<u32>, value: f64) {
    push_u64_words(out, value.to_bits());
}

fn push_u64_words(out: &mut Vec<u32>, value: u64) {
    out.push(value as u32);
    out.push((value >> 32) as u32);
}

fn encode_warp_words(out: &mut Vec<u32>, warp: &Warp) {
    for component in warp.center.to_array() {
        push_f64_words(out, component);
    }
    push_f64_words(out, warp.radius);
    out.push(u32::from(warp.symmetry.axes()));
    for component in warp.symmetry.origin().to_array() {
        push_f64_words(out, component);
    }
    match warp.kind {
        WarpKind::Grab { delta } => {
            out.push(0);
            for component in delta.to_array() {
                push_f64_words(out, component);
            }
            push_f64_words(out, 0.0);
        }
        WarpKind::Pinch { normal, strength } => {
            out.push(1);
            for component in normal.to_array() {
                push_f64_words(out, component);
            }
            push_f64_words(out, strength);
        }
    }
}

fn decode_warp_words(cursor: &mut WireWords<'_>, has_symmetry: bool) -> Result<Warp, String> {
    let center = Vec3::new(cursor.f64()?, cursor.f64()?, cursor.f64()?);
    let radius = cursor.f64()?;
    let symmetry = if has_symmetry {
        let axes = u8::try_from(cursor.take()?).map_err(|_| "invalid symmetry axes")?;
        let origin = Vec3::new(cursor.f64()?, cursor.f64()?, cursor.f64()?);
        Symmetry::new(axes, origin).ok_or("invalid symmetry")?
    } else {
        Symmetry::default()
    };
    let kind = cursor.take()?;
    let vector = Vec3::new(cursor.f64()?, cursor.f64()?, cursor.f64()?);
    let strength = cursor.f64()?;
    if !center.is_finite()
        || !radius.is_finite()
        || radius <= 0.0
        || !vector.is_finite()
        || !strength.is_finite()
    {
        return Err("invalid deformation warp payload".into());
    }
    Warp {
        center,
        radius,
        inv_radius: 1.0 / radius,
        kind: match kind {
            0 => WarpKind::Grab { delta: vector },
            1 => WarpKind::Pinch {
                normal: vector,
                strength,
            },
            _ => return Err("unknown deformation warp kind".into()),
        },
        symmetry: Symmetry::default(),
        overlap_scale: 1.0,
    }
    .with_symmetry(symmetry)
    .ok_or_else(|| "invalid reflected warp support".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn warp(center: Vec3) -> Warp {
        Warp::grab(center, 0.18, Vec3::new(0.01, 0.02, -0.01)).unwrap()
    }

    fn append_batch(field: &DeformField, warp: Warp) -> DeformField {
        (0..RECENT_LIMIT).fold(field.clone(), |field, _| field.appended(warp))
    }

    #[test]
    fn local_stretch_bounds_reflected_chains_and_is_identity_away_from_brush() {
        let w = Warp::grab(Vec3::new(0.33, 0., 0.), 1., Vec3::X * 0.45)
            .unwrap()
            .with_symmetry(crate::Symmetry::new(1, Vec3::ZERO).unwrap())
            .unwrap();
        let other = Warp::pinch(Vec3::Y * 0.4, 0.45, Vec3::Z, -0.6).unwrap();
        let field = DeformField::default().preview(w).preview(other);
        for x in -18_i32..=18 {
            for y in -12..=12 {
                let p = Vec3::new(x as f64, y as f64, 0.) * 0.08;
                let b = Aabb::from_center_half(p, Vec3::splat(0.045));
                let l = field.lipschitz_in(b);
                assert!(l >= 1. && l <= field.lipschitz());
                if x.abs() == 18 {
                    assert_eq!(l, 1.);
                }
                for v in [
                    Vec3::X,
                    Vec3::Y,
                    Vec3::Z,
                    Vec3::ONE,
                    Vec3::new(-1., 1., 0.5),
                ] {
                    let d = v * 0.043;
                    assert!(field.map(p).distance(field.map(p + d)) <= l * d.length() + 1e-10);
                }
            }
        }
    }

    #[test]
    fn identity_falloff_and_bounded_gestures() {
        let empty = DeformField::default();
        let p = Vec3::new(-100.0, 20.0, 2.0);
        assert_eq!(empty.map(p), p);
        assert_eq!(empty.source_bounds(&Aabb::new(p, p)), Aabb::new(p, p));
        assert_eq!(empty.max_displacement(), 0.0);
        assert_eq!(empty.lipschitz(), 1.0);
        assert!(empty.support().is_empty());
        assert!(empty.pending_support().is_empty());
        assert!(Warp::grab(Vec3::ZERO, 1.0, Vec3::ZERO).is_none());
        assert!(Warp::pinch(Vec3::ZERO, 1.0, Vec3::Y, 0.0).is_none());
        assert!(Warp::pinch(Vec3::ZERO, 1.0, Vec3::ZERO, 0.1).is_none());
        let grab = Warp::grab(Vec3::ZERO, 1.0, Vec3::X * 100.0).unwrap();
        assert_eq!(grab.map(Vec3::ZERO), Vec3::X * -MAX_GRAB_FRACTION);
        assert_eq!(grab.map(Vec3::X), Vec3::X);
        assert_eq!(grab.map(Vec3::Y * 2.0), Vec3::Y * 2.0);
        let pinch = Warp::pinch(Vec3::ZERO, 1.0, Vec3::Y, 1e6).unwrap();
        let expand = Warp::pinch(Vec3::ZERO, 1.0, Vec3::Y, -1e6).unwrap();
        let p = Vec3::new(0.3, 0.1, 0.2);
        assert!(pinch.map(p).x > p.x);
        assert!(expand.map(p).x < p.x);
        assert_eq!(pinch.map(p).y, p.y);
        assert_eq!(pinch.map(Vec3::Y * 0.5), Vec3::Y * 0.5);
        assert!(pinch.gradient_bound() < 1.0 && grab.gradient_bound() < 1.0);
    }

    #[test]
    fn deformation_transport_roundtrips_the_exact_field() {
        let grab = warp(Vec3::new(0.2, 0.1, 0.0));
        let pinch = Warp::pinch(Vec3::new(-0.1, 0.2, 0.0), 0.2, Vec3::Y, 0.3).unwrap();
        let field = (0..RECENT_LIMIT + 3).fold(DeformField::with_lattice_scale(2), |field, _| {
            field.appended(grab)
        });
        let field = field.preview(pinch).preview(pinch);
        assert!(!field.recent().is_empty());
        assert!(field.bricks().count() > 0);

        let lattice_words = field.encode_lattice_words();
        let recent_words = field.encode_recent_words();
        let base = DeformField::decode_lattice_words(&lattice_words).unwrap();
        assert!(base.recent().is_empty());
        assert_eq!(base.lattice_fingerprint(), field.lattice_fingerprint());
        let rebuilt = base.with_recent_words(&recent_words).unwrap();
        assert_eq!(rebuilt.fingerprint(), field.fingerprint());
        assert_eq!(rebuilt, field);

        for p in [
            Vec3::new(0.1, 0.2, 0.0),
            Vec3::new(-0.15, 0.25, 0.01),
            Vec3::new(0.6, 0.0, 0.0),
        ] {
            assert_eq!(rebuilt.map(p), field.map(p));
        }
        for domain in [
            Aabb::new(Vec3::new(-0.2, 0.0, -0.1), Vec3::new(0.3, 0.4, 0.1)),
            Aabb::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.02, 0.02, 0.02)),
        ] {
            assert_eq!(rebuilt.source_bounds(&domain), field.source_bounds(&domain));
        }

        let mut truncated_lattice = lattice_words.clone();
        truncated_lattice.pop();
        assert!(DeformField::decode_lattice_words(&truncated_lattice).is_err());
        assert!(DeformField::decode_lattice_words(&[]).is_err());
        let mut truncated_recent = recent_words.clone();
        truncated_recent.pop();
        assert!(base.with_recent_words(&truncated_recent).is_err());
    }

    #[test]
    fn lattice_fingerprint_is_stable_until_a_map_is_consolidated() {
        let first = DeformField::default().appended(warp(Vec3::X * 0.2));
        let preview = first.preview(warp(Vec3::Y * 0.2));
        assert_eq!(first.lattice_fingerprint(), preview.lattice_fingerprint());
        assert_ne!(preview.fingerprint(), first.fingerprint());
        let consolidated = preview.consolidated();
        assert_ne!(
            preview.lattice_fingerprint(),
            consolidated.lattice_fingerprint()
        );
    }

    #[test]
    fn seam_and_absent_samples_across_signed_keys() {
        let mut lattice = Lattice::default();
        let mut a = vec![[0.0; 3]; SAMPLE_COUNT];
        let mut b = a.clone();
        a[sample_index(15, 0, 0)] = [1.0, 0.0, 0.0];
        b[sample_index(0, 0, 0)] = [3.0, 0.0, 0.0];
        lattice.bricks.insert(
            [-1, 0, 0],
            Brick::new([-1, 0, 0], a, DEFORM_SPACING).unwrap(),
        );
        lattice
            .bricks
            .insert([0, 0, 0], Brick::new([0, 0, 0], b, DEFORM_SPACING).unwrap());
        for key in [[-1, 0, 0], [0, 0, 0]] {
            let gradient = lattice.brick_gradient(key);
            lattice.bricks.get_mut(&key).unwrap().gradient = gradient;
        }
        lattice.update_bounds();
        let d = lattice.displacement(Vec3::new(-0.5 * DEFORM_SPACING, 0.0, 0.0));
        assert!((d.x - 2.0).abs() < 1e-12);
        let d = lattice.displacement(Vec3::new(0.0, -0.5 * DEFORM_SPACING, 0.0));
        assert!((d.x - 1.5).abs() < 1e-12);
        let d = lattice.displacement(Vec3::new(0.0, DEFORM_SPACING * 0.5, 0.0));
        assert!((d.x - 1.5).abs() < 1e-12);
        assert_eq!(
            lattice.displacement(Vec3::new(0.0, DEFORM_SPACING, 0.0)),
            Vec3::ZERO
        );
        assert!(lattice.gradient_bound >= 3.0 / DEFORM_SPACING);
        assert_eq!(split_cell([-1, -16, -17]), ([-1, -1, -2], [15, 0, 15]));
    }

    #[test]
    fn newest_first_and_resampling_composes_prior_lattice() {
        let first = warp(Vec3::new(-0.1, 0.0, 0.0));
        let second = Warp::pinch(Vec3::ZERO, 0.18, Vec3::Y, 0.2).unwrap();
        let field = DeformField::default().appended(first).appended(second);
        let p = Vec3::new(-0.025, 0.025, 0.025);
        assert_eq!(field.map(p), first.map(second.map(p)));
        let mut field = DeformField::default();
        for i in 0..(2 * RECENT_LIMIT) {
            let gesture = if i % 2 == 0 { first } else { second };
            let expected = field.map(gesture.map(p));
            field = field.appended(gesture);
            assert!(field.recent().len() < RECENT_LIMIT);
            assert!((field.map(p) - expected).length() < 1e-8);
        }
        assert_eq!(field.recent().len(), 0);
        assert!(field.bricks().count() > 0);
        assert!(field.pending_support().is_empty());
        assert_eq!(field.map(Vec3::X), Vec3::X);
    }

    #[test]
    fn preview_defers_consolidation_and_has_distinct_fingerprint() {
        let gesture = warp(Vec3::new(-0.02, 0.0, 0.0));
        let before =
            (0..RECENT_LIMIT - 1).fold(DeformField::default(), |field, _| field.appended(gesture));
        let preview = before.preview(gesture);
        let commit = before.appended(gesture);
        assert!(preview.needs_consolidation());
        assert!(!commit.needs_consolidation());
        assert_eq!(preview.bricks().count(), 0);
        assert_ne!(preview.fingerprint(), commit.fingerprint());
        let p = Vec3::new(-0.025, 0.0, 0.0);
        assert!((preview.map(p) - commit.map(p)).length() < 1e-8);
        let next_preview = preview.preview(gesture);
        assert_eq!(next_preview, commit.preview(gesture));
    }

    #[test]
    fn explicit_consolidation_removes_recent_maps() {
        let first = warp(Vec3::new(-0.1, 0.0, 0.0));
        let second = Warp::pinch(Vec3::ZERO, 0.18, Vec3::Y, 0.2).unwrap();
        let field = DeformField::default().appended(first).appended(second);
        assert_eq!(field.recent().len(), 2);
        let consolidated = field.consolidated();
        assert!(consolidated.recent().is_empty());
        assert!(consolidated.pending_support().is_empty());
        assert!(consolidated.bricks().count() > 0);
        let mut worst = 0.0_f64;
        for x in -8..=8 {
            for y in -8..=8 {
                for z in -8..=8 {
                    let p = Vec3::new(x as f64, y as f64, z as f64) * 0.021;
                    worst = worst.max((field.map(p) - consolidated.map(p)).length());
                }
            }
        }
        assert!(worst < 1e-3, "resampled map error {worst}");
        assert_eq!(consolidated.consolidated(), consolidated);
        assert_ne!(field.fingerprint(), consolidated.fingerprint());
    }

    #[test]
    fn distant_edits_share_bricks_and_bounds() {
        let a = warp(Vec3::new(-0.4, 0.0, 0.0));
        let b = warp(Vec3::new(2.0, 0.0, 0.0));
        let original = append_batch(&DeformField::default(), a);
        let preview = original.appended(b);
        let regions = original.changed_regions(&preview);
        assert_eq!(regions, vec![b.support()]);
        assert!(
            preview
                .pending_support()
                .contains(b.center() + Vec3::X * (b.radius() + DEFORM_SPACING * 0.5))
        );
        let next = append_batch(&original, b);
        for (key, brick) in &original.lattice.bricks {
            assert!(Arc::ptr_eq(
                &brick.samples,
                &next.lattice.bricks[key].samples
            ));
        }
        assert!(
            original
                .changed_regions(&next)
                .iter()
                .all(|region| !region.contains(a.center()))
        );
        assert_eq!(original.map(a.center()), next.map(a.center()));
        assert_eq!(original.map(b.center()), b.center());
        assert_ne!(next.map(b.center()), b.center());
        assert!(original.changed_regions(&original.clone()).is_empty());
        let sparse = (0..RECENT_LIMIT - 1).fold(DeformField::default(), |field, i| {
            field.appended(warp(Vec3::X * i as f64))
        });
        assert!((sparse.lipschitz() - (1.0 + a.gradient_bound())).abs() < 1e-12);
        assert!((sparse.max_displacement() - a.max_displacement()).abs() < 1e-12);
    }

    #[test]
    fn symmetric_grab_intervals_bound_overlapping_lobes_without_transverse_growth() {
        let grab = Warp::grab(Vec3::new(0.2, 0.1, 0.), 1., Vec3::X * 0.45)
            .unwrap()
            .with_symmetry(Symmetry::new(3, Vec3::ZERO).unwrap())
            .unwrap();
        for i in -12..=12 {
            let domain =
                Aabb::from_center_half(Vec3::X * (i as f64 * 0.1), Vec3::new(0.06, 0.2, 0.04));
            let bounds = grab.source_bounds(domain);
            assert_eq!(bounds.size().y, domain.size().y);
            assert_eq!(bounds.size().z, domain.size().z);
            for x in 0..=4 {
                for y in 0..=4 {
                    for z in 0..=4 {
                        let p = domain.min
                            + domain.size() * Vec3::new(x as f64, y as f64, z as f64) / 4.;
                        assert!(bounds.expand(1e-12).contains(grab.map(p)));
                    }
                }
            }
        }
    }

    #[test]
    fn conservative_bounds_across_repeated_consolidation() {
        let grab = Warp::grab(
            Vec3::new(-0.03, 0.0, 0.0),
            0.13,
            Vec3::new(0.008, 0.002, 0.0),
        )
        .unwrap();
        let pinch = Warp::pinch(
            Vec3::new(0.02, 0.0, 0.0),
            0.13,
            Vec3::new(0.2, 1.0, 0.3),
            0.2,
        )
        .unwrap();
        let field = (0..64).fold(DeformField::default(), |field, i| {
            field.appended(if i % 2 == 0 { grab } else { pinch })
        });
        assert!(field.lipschitz() < 100.0);
        assert!(field.max_displacement() < 0.35);
        for x in -9..=9 {
            for y in -9..=9 {
                for z in -9..=9 {
                    let p = Vec3::new(x as f64, y as f64, z as f64) * 0.021;
                    let q = field.map(p);
                    let neighbor = p + Vec3::new(0.002, -0.004, 0.003);
                    let domain = Aabb::from_center_half(p, Vec3::splat(0.01));
                    let mapped_bounds = field.source_bounds(&domain).expand(1e-12);
                    assert!(mapped_bounds.contains(q));
                    assert!(mapped_bounds.contains(field.map(neighbor)));
                    assert!((q - p).length() <= field.max_displacement() + 1e-12);
                    assert!(
                        (q - field.map(neighbor)).length()
                            <= field.lipschitz() * (p - neighbor).length() + 1e-12
                    );
                }
            }
        }
    }

    #[test]
    fn dirty_regions_cover_consolidation_changes() {
        let gesture = warp(Vec3::new(-0.05, 0.0, 0.0));
        let before =
            (0..RECENT_LIMIT - 1).fold(DeformField::default(), |field, _| field.appended(gesture));
        let after = before.appended(gesture);
        let regions = before.changed_regions(&after);
        for x in -10..=10 {
            for y in -10..=10 {
                for z in -10..=10 {
                    let p = Vec3::new(x as f64, y as f64, z as f64) * 0.022;
                    if (before.map(p) - after.map(p)).length() > 1e-12 {
                        assert!(regions.iter().any(|region| region.contains(p)));
                    }
                }
            }
        }
    }
}
