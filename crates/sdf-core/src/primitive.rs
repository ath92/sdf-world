//! Primitive signed distance functions and their local bounds.

use crate::error::SceneError;
use crate::interval::Interval;
use crate::math::{Aabb, Vec3};
use crate::ops::{smooth_max, smooth_min};

/// Upper bound on the octave count of an [`FbmTerrain`].
///
/// Ten octaves on a 250 m base cell reach a 0.49 m lattice cell, which is still
/// far coarser than the 0.89 cm level-0 cells of the 500 m world's clipmap. The
/// cap only stops a typo from turning one tape instruction into seconds of GPU
/// work.
pub const FBM_TERRAIN_MAX_OCTAVES: u8 = 16;

/// The fraction of the base cell the additive fBM can lift the host surface.
///
/// Each octave's layer is clamped to `host - 0.1*s` and then smooth-unioned with
/// blend `0.3*s`, so one octave can raise the surface by at most
/// `0.1*s + 0.3*s/4 = 0.175*s`. Octave scales are `1, 0.4, 0.16, ...`, whose sum
/// is `1/0.6 = 1.667`, so `0.292` of the base cell is a rigorous upper bound.
/// The committed `0.30` has 3 % headroom; the measured maximum on the 500 m
/// world is 0.185 of the base cell.
pub const FBM_TERRAIN_RELIEF: f64 = 0.30;

/// Amplitude/frequency ratio between octaves.
///
/// iq uses 0.5. The committed world uses 0.4: the broad landforms are unchanged
/// but the smallest octaves contribute 20% less relief, which reads as rock
/// texture instead of a foam of equal-sized spheres.
const OCTAVE_GAIN: f64 = 0.40;

/// iq's fBM SDF terrain: a finite host box displaced by additive fractal detail.
///
/// This implements the construction from <https://iquilezles.org/articles/fbmsdf/>
/// rather than adding a noise term to a distance. Each octave is itself an SDF
/// (the minimum of eight random-radius spheres on a unit lattice), clamped to an
/// inflated copy of the host with `smooth_max`, and combined with the host with a
/// `smooth_min`. The result is a field that stays close to a true distance — the
/// measured gradient on the 500 m world peaks just below 1 — so sphere tracing
/// and interval pruning stay valid.
///
/// The primitive is defined in its own local space: the host box is centred on
/// x = z = 0 with its top at y = 0 and extends `depth` metres down. Translate it
/// like any other node to place it in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FbmTerrain {
    /// Half width of the square host box, in metres.
    pub half_width: f64,
    /// Total depth of the host box below y = 0, in metres.
    pub depth: f64,
    /// World size of one base fBM cell, in metres. Larger means broader, taller
    /// landforms; the detail octaves scale with it.
    pub cell_size: f64,
    /// Number of additive octaves. Each one halves the feature size.
    pub octaves: u8,
    /// Hash seed. The lattice hash is integer-based, so it is identical on CPU
    /// and GPU and stable across platforms.
    pub seed: u32,
}

impl FbmTerrain {
    pub fn new(half_width: f64, depth: f64, cell_size: f64, octaves: u8, seed: u32) -> Self {
        Self {
            half_width,
            depth,
            cell_size,
            octaves,
            seed,
        }
    }

    /// Rigorous bound on how far the fractal detail can lift the host surface.
    pub fn max_relief(&self) -> f64 {
        FBM_TERRAIN_RELIEF * self.cell_size
    }

    /// The parameter block a tape stores for `Op::FbmTerrain`.
    pub fn constants(&self) -> [f64; 6] {
        [
            self.half_width,
            self.depth,
            self.cell_size,
            f64::from(self.octaves),
            f64::from(self.seed),
            0.0,
        ]
    }

    /// Rebuild from a tape parameter block. The block is validated at compile
    /// time, so this only decodes.
    pub fn from_constants(values: &[f64]) -> Self {
        debug_assert!(values.len() >= 6);
        Self {
            half_width: values[0],
            depth: values[1],
            cell_size: values[2],
            octaves: values[3] as u8,
            seed: values[4] as u32,
        }
    }

    /// The fBM field in world units at `p` (local space, before any transform).
    pub fn eval(&self, p: Vec3) -> f64 {
        let scale = self.cell_size;
        let q = p / scale;
        let half = Vec3::new(
            self.half_width / scale,
            0.5 * self.depth / scale,
            self.half_width / scale,
        );
        let centre = Vec3::new(0.0, -half.y, 0.0);
        let mut d = box_distance(q - centre, half);

        let mut r = q;
        let mut s = 1.0;
        for _ in 0..self.octaves {
            let n = s * sd_base(r, self.seed);
            // The modified "addition": clamp the layer to the inflated host,
            // then union it. Both operators keep the field a conservative
            // distance while growing detail only on the host surface.
            let n = smooth_max(n, d - 0.1 * s, 0.3 * s);
            d = smooth_min(n, d, 0.3 * s);
            r = rotate_scale(r);
            s *= OCTAVE_GAIN;
        }
        d * scale
    }

    /// Conservative field interval for `domain` in the primitive's local space.
    ///
    /// The additive construction can only add material, so the field is never
    /// above the host's own box distance. That gives a tight upper bound; the
    /// lower bound is the host distance minus [`Self::max_relief`].
    pub fn interval(&self, domain: &Aabb) -> Interval {
        if !domain.is_finite() {
            return Interval::infinite();
        }
        let scale = self.cell_size;
        let local = Aabb::new(domain.min / scale, domain.max / scale);
        let half = Vec3::new(
            self.half_width / scale,
            0.5 * self.depth / scale,
            self.half_width / scale,
        );
        let centre = Vec3::new(0.0, -half.y, 0.0);
        let (low, high) = box_interval(&local, centre, half);
        let host_lo = low * scale - self.max_relief();
        let host_hi = high * scale;

        // The host-box bound alone is too loose to prune: it keeps an entire
        // `max_relief` band above the island active at every level, which fills
        // the finest levels with candidates. The field is also 1-Lipschitz (the
        // committed worlds measure a peak gradient just below 1), so one
        // evaluation at the domain centre bounds it tightly. Intersecting the two
        // bounds is sound and makes small bricks prune on their actual height.
        let probe = domain.center();
        let value = self.eval(probe);
        let reach = 0.5 * (domain.max - domain.min).length();
        Interval::new(host_lo.max(value - reach), host_hi.min(value + reach))
    }

    /// The highest terrain surface above local `(x, z)`, by bisection.
    ///
    /// Used by the world generator to seat cameras, rocks, and structures. It is
    /// CPU-only and never appears in a tape; a vertical ray can cross a flyover,
    /// so the returned height is the last crossing found between the host bottom
    /// and the maximum relief, which is what a camera should stand on.
    pub fn surface_height(&self, x: f64, z: f64) -> f64 {
        let mut lo = -self.depth;
        let mut hi = self.max_relief() + 1e-3;
        if self.eval(Vec3::new(x, hi, z)) < 0.0 {
            return hi;
        }
        if self.eval(Vec3::new(x, lo, z)) > 0.0 {
            return lo;
        }
        for _ in 0..52 {
            let mid = 0.5 * (lo + hi);
            if self.eval(Vec3::new(x, mid, z)) > 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

/// The base function of the fBM: an infinite lattice of random-radius spheres.
///
/// Restricting the radius to [0, 0.5) keeps each point influenced by only the
/// eight spheres at its cell's corners.
fn sd_base(p: Vec3, seed: u32) -> f64 {
    let i = Vec3::new(p.x.floor(), p.y.floor(), p.z.floor());
    let f = p - i;
    let ix = i.x as i32;
    let iy = i.y as i32;
    let iz = i.z as i32;

    let mut best = f64::INFINITY;
    for cz in 0..2 {
        for cy in 0..2 {
            for cx in 0..2 {
                let radius = 0.5 * hash_unit(ix + cx, iy + cy, iz + cz, seed);
                let dx = f.x - f64::from(cx);
                let dy = f.y - f64::from(cy);
                let dz = f.z - f64::from(cz);
                best = best.min((dx * dx + dy * dy + dz * dz).sqrt() - radius);
            }
        }
    }
    best
}

/// Integer lattice hash in [0, 1). Shared with the WGSL implementation.
fn hash_unit(ix: i32, iy: i32, iz: i32, seed: u32) -> f64 {
    let mut h = (ix as u32).wrapping_mul(0x9E37_79B1)
        ^ (iy as u32).wrapping_mul(0x85EB_CA77)
        ^ (iz as u32).wrapping_mul(0xC2B2_AE3D)
        ^ seed;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    f64::from(h >> 8) / 16_777_216.0
}

/// iq's octave rotation/scaling. Each column has length two, so the lattice
/// frequency doubles while the field stays in the same metric space.
fn rotate_scale(p: Vec3) -> Vec3 {
    Vec3::new(
        -1.60 * p.y - 1.20 * p.z,
        1.60 * p.x + 0.72 * p.y - 0.96 * p.z,
        1.20 * p.x - 0.96 * p.y + 1.28 * p.z,
    )
}

fn box_distance(p: Vec3, half: Vec3) -> f64 {
    let q = p.abs() - half;
    q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
}

/// Exact box-SDF range over an axis-aligned local box. The box field is
/// nondecreasing in each `|q_i - centre_i|`, so the nearest and farthest corners
/// independently reach the minimum and maximum.
fn box_interval(domain: &Aabb, centre: Vec3, half: Vec3) -> (f64, f64) {
    let mut near = [0.0f64; 3];
    let mut far = [0.0f64; 3];
    for axis in 0..3 {
        let lo = domain.min[axis] - centre[axis];
        let hi = domain.max[axis] - centre[axis];
        near[axis] = if lo <= 0.0 && hi >= 0.0 {
            0.0
        } else {
            lo.abs().min(hi.abs())
        };
        far[axis] = lo.abs().max(hi.abs());
    }
    let nearest = |r: [f64; 3]| {
        let a = Vec3::new(r[0], r[1], r[2]) - half;
        a.max(Vec3::ZERO).length() + a.max_element().min(0.0)
    };
    (nearest(near), nearest(far))
}

/// An SDF primitive in its own local space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Primitive {
    Sphere {
        radius: f64,
    },
    /// A sphere of radius `radius` swept along the segment from `a` to `b`.
    ///
    /// A stroke built from joined capsules is a constant-radius tube. The
    /// distance is exact, so segments can share endpoints without gaps or
    /// overlap requirements; `a == b` is a sphere at that point.
    Capsule {
        a: Vec3,
        b: Vec3,
        radius: f64,
    },
    RoundedBox {
        half_extents: Vec3,
        rounding: f64,
    },
    Cylinder {
        radius: f64,
        half_height: f64,
    },
    Torus {
        major: f64,
        minor: f64,
    },
    Plane {
        normal: Vec3,
        offset: f64,
    },
    /// An axis-aligned slab `|p[axis]| <= half_width`, unbounded on the other
    /// two axes. Two intersecting slabs form an infinite beam, which is how the
    /// Menger cross is built without six boxes.
    Slab {
        axis: u8,
        half_width: f64,
    },
    /// A finite host box displaced by iq's additive fBM SDF construction.
    ///
    /// This is a single primitive rather than a tree of thousands of spheres:
    /// tapes store it as one instruction with a six-constant parameter block, so
    /// the CPU evaluator and every WGSL interpreter agree on the field.
    FbmTerrain(FbmTerrain),
    SampledField(crate::sampled_field::SampledField),
}

impl Primitive {
    pub fn sphere(radius: f64) -> Self {
        Self::Sphere { radius }
    }

    /// A sphere of `radius` swept from `a` to `b` (a sphere when they coincide).
    pub fn capsule(a: Vec3, b: Vec3, radius: f64) -> Self {
        Self::Capsule { a, b, radius }
    }

    pub fn rounded_box(half_extents: Vec3, rounding: f64) -> Self {
        Self::RoundedBox {
            half_extents,
            rounding,
        }
    }

    pub fn cuboid(half_extents: Vec3) -> Self {
        Self::rounded_box(half_extents, 0.0)
    }

    pub fn cylinder(radius: f64, half_height: f64) -> Self {
        Self::Cylinder {
            radius,
            half_height,
        }
    }

    pub fn torus(major: f64, minor: f64) -> Self {
        Self::Torus { major, minor }
    }

    /// A plane whose normal is normalized. A zero normal is kept as-is so
    /// validation can report it instead of silently producing a different scene.
    pub fn plane(normal: Vec3, offset: f64) -> Self {
        let normal = normal.try_normalize().unwrap_or(Vec3::ZERO);
        Self::Plane { normal, offset }
    }

    /// An axis-aligned slab: `axis` 0/1/2 selects x/y/z.
    pub fn slab(axis: u8, half_width: f64) -> Self {
        Self::Slab { axis, half_width }
    }

    /// A finite fBM-displaced terrain island, with its top at local y = 0.
    pub fn fbm_terrain(terrain: FbmTerrain) -> Self {
        Self::FbmTerrain(terrain)
    }

    pub fn eval(&self, p: Vec3) -> f64 {
        match *self {
            Self::Sphere { radius } => p.length() - radius,
            Self::Capsule { a, b, radius } => {
                let ba = b - a;
                let denom = ba.length_squared();
                let h = if denom > 0.0 {
                    ((p - a).dot(ba) / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (p - (a + ba * h)).length() - radius
            }
            Self::RoundedBox {
                half_extents,
                rounding,
            } => {
                let q = p.abs() - (half_extents - Vec3::splat(rounding));
                q.max(Vec3::ZERO).length() + q.max_element().min(0.0) - rounding
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let dx = (p.x * p.x + p.z * p.z).sqrt() - radius;
                let dy = p.y.abs() - half_height;
                let ox = dx.max(0.0);
                let oy = dy.max(0.0);
                (ox * ox + oy * oy).sqrt() + dx.max(dy).min(0.0)
            }
            Self::Torus { major, minor } => {
                let q = (p.x * p.x + p.z * p.z).sqrt() - major;
                (q * q + p.y * p.y).sqrt() - minor
            }
            Self::Plane { normal, offset } => p.dot(normal) - offset,
            Self::Slab { axis, half_width } => p[axis as usize].abs() - half_width,
            Self::FbmTerrain(terrain) => terrain.eval(p),
            Self::SampledField(field) => field.eval(p),
        }
    }

    pub fn aabb(&self) -> Aabb {
        match *self {
            Self::Sphere { radius } => Aabb::from_center_half(Vec3::ZERO, Vec3::splat(radius)),
            Self::Capsule { a, b, radius } => Aabb::new(a.min(b), a.max(b)).expand(radius),
            Self::RoundedBox { half_extents, .. } => {
                Aabb::from_center_half(Vec3::ZERO, half_extents)
            }
            Self::Cylinder {
                radius,
                half_height,
            } => Aabb::from_center_half(Vec3::ZERO, Vec3::new(radius, half_height, radius)),
            Self::Torus { major, minor } => {
                let r = major + minor;
                Aabb::from_center_half(Vec3::ZERO, Vec3::new(r, minor, r))
            }
            Self::Plane { .. } => Aabb::infinite(),
            Self::SampledField(field) => field.aabb(),
            Self::Slab { axis, half_width } => {
                let mut half = Vec3::splat(f64::INFINITY);
                half[axis as usize] = half_width;
                Aabb::from_center_half(Vec3::ZERO, half)
            }
            Self::FbmTerrain(terrain) => {
                // The detail only adds material, and it can lift the host
                // surface by at most `max_relief`; expanding the host box by
                // that much is conservative in every direction.
                Aabb::from_center_half(
                    Vec3::new(0.0, -0.5 * terrain.depth, 0.0),
                    Vec3::new(terrain.half_width, 0.5 * terrain.depth, terrain.half_width),
                )
                .expand(terrain.max_relief())
            }
        }
    }

    /// Bound on the rate at which the field changes per unit of distance.
    ///
    /// The fBM construction is not a closed-form distance, but its measured
    /// gradient on the committed worlds peaks just below 1 (the smooth operators
    /// and the clamped layers keep it conservative enough for sphere tracing).
    pub fn lipschitz(&self) -> f64 {
        match self {
            Self::SampledField(_) => crate::sampled_field::LIPSCHITZ,
            _ => 1.0,
        }
    }

    pub fn validate(&self) -> Result<(), SceneError> {
        match *self {
            Self::Sphere { radius } => {
                if !radius.is_finite() {
                    return Err(SceneError::NonFinite("sphere radius"));
                }
                if radius <= 0.0 {
                    return Err(SceneError::SphereRadius(radius));
                }
            }
            Self::Capsule { a, b, radius } => {
                if !a.is_finite() || !b.is_finite() || !radius.is_finite() {
                    return Err(SceneError::NonFinite("capsule endpoints or radius"));
                }
                if radius <= 0.0 {
                    return Err(SceneError::CapsuleRadius(radius));
                }
            }
            Self::RoundedBox {
                half_extents,
                rounding,
            } => {
                if !half_extents.is_finite() {
                    return Err(SceneError::NonFinite("box half-extents"));
                }
                if half_extents.min_element() <= 0.0 {
                    return Err(SceneError::BoxExtents(half_extents));
                }
                if !rounding.is_finite() {
                    return Err(SceneError::NonFinite("box rounding"));
                }
                if rounding < 0.0 || rounding > half_extents.min_element() {
                    return Err(SceneError::BoxRounding(rounding));
                }
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                if !radius.is_finite() || !half_height.is_finite() {
                    return Err(SceneError::NonFinite("cylinder radius/half-height"));
                }
                if radius <= 0.0 || half_height <= 0.0 {
                    return Err(SceneError::Cylinder(radius, half_height));
                }
            }
            Self::Torus { major, minor } => {
                if !major.is_finite() || !minor.is_finite() {
                    return Err(SceneError::NonFinite("torus radii"));
                }
                if major <= 0.0 || minor <= 0.0 {
                    return Err(SceneError::Torus(major, minor));
                }
            }
            Self::Plane { normal, offset } => {
                if !normal.is_finite() || !offset.is_finite() {
                    return Err(SceneError::NonFinite("plane normal/offset"));
                }
                if normal.length_squared() < 1e-24 {
                    return Err(SceneError::PlaneNormal(normal));
                }
            }
            Self::Slab { axis, half_width } => {
                if axis > 2 {
                    return Err(SceneError::SlabAxis(axis));
                }
                if !half_width.is_finite() {
                    return Err(SceneError::NonFinite("slab half-width"));
                }
                if half_width <= 0.0 {
                    return Err(SceneError::SlabWidth(half_width));
                }
            }
            Self::SampledField(_) => {}
            Self::FbmTerrain(terrain) => {
                if !terrain.half_width.is_finite() || !terrain.depth.is_finite() {
                    return Err(SceneError::NonFinite("fBM terrain host extents"));
                }
                if terrain.half_width <= 0.0 || terrain.depth <= 0.0 {
                    return Err(SceneError::FbmTerrain(
                        "host half-width and depth must be > 0",
                    ));
                }
                if !terrain.cell_size.is_finite() || terrain.cell_size <= 0.0 {
                    return Err(SceneError::FbmTerrain(
                        "base cell size must be finite and > 0",
                    ));
                }
                if terrain.octaves == 0 || terrain.octaves > FBM_TERRAIN_MAX_OCTAVES {
                    return Err(SceneError::FbmTerrain(
                        "octave count must be in 1..=FBM_TERRAIN_MAX_OCTAVES",
                    ));
                }
                // The seed travels through the tape as an f32 constant, so only
                // 24 bits survive. Reject larger values instead of silently
                // baking a different world on the GPU.
                if terrain.seed > 0x00FF_FFFF {
                    return Err(SceneError::FbmTerrain(
                        "seed must fit in 24 bits so the f32 tape constant is exact",
                    ));
                }
            }
        }
        Ok(())
    }
}
