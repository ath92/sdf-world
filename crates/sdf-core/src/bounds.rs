//! Conservative interval bounds of a scene graph over a box.
//!
//! [`Node::interval`] answers "what range can this field take inside this box?",
//! which is what separates a *sound* active list from a lucky one. A box test
//! can only say an edit is somewhere else; an interval can say the edit can
//! never win the fold, which is the real condition ([`crate::bake`]).
//!
//! Every branch is conservative: the returned interval contains the true field
//! for every point of the box. Tighter is better (it culls more), so primitives
//! use their own geometry where it is cheap and fall back to their bounding box
//! where it is not. Unbounded nodes (`Repeat`, `RepeatMod`) return the infinite
//! interval, which is sound and simply keeps those edits active.

use crate::interval::Interval;
use crate::math::{Aabb, Quat, Vec3};
use crate::primitive::Primitive;
use crate::scene::Node;

/// Distance between two boxes; zero when they touch.
fn box_distance(a: &Aabb, b: &Aabb) -> f64 {
    let dx = (b.min.x - a.max.x).max(a.min.x - b.max.x).max(0.0);
    let dy = (b.min.y - a.max.y).max(a.min.y - b.max.y).max(0.0);
    let dz = (b.min.z - a.max.z).max(a.min.z - b.max.z).max(0.0);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Largest distance from any corner of `domain` to `point`.
fn farthest_corner(domain: &Aabb, point: Vec3) -> f64 {
    // Each axis can independently choose its more distant endpoint.
    (domain.min - point)
        .abs()
        .max((domain.max - point).abs())
        .length()
}

/// The largest box contained in the primitive's shape, as a radius around its
/// centre: used for a cheap upper bound.
fn inradius(primitive: &Primitive) -> f64 {
    match *primitive {
        Primitive::Sphere { radius } => radius,
        Primitive::Capsule { radius, .. } => radius,
        Primitive::RoundedBox { half_extents, .. } => half_extents.min_element(),
        Primitive::Cylinder {
            radius,
            half_height,
        } => radius.min(half_height),
        Primitive::Torus { major, minor } => (major - minor).max(0.0),
        Primitive::Plane { .. } => 0.0,
        Primitive::Slab { .. } => 0.0,
        // The terrain has its own exact host-box interval plus the relief
        // margin; the generic inradius path would be looser.
        Primitive::FbmTerrain(_) | Primitive::SampledField(_) => 0.0,
    }
}

fn primitive_interval(primitive: &Primitive, domain: &Aabb, centre: Vec3) -> Interval {
    match primitive {
        Primitive::Plane { .. } | Primitive::Slab { .. } => Interval::infinite(),
        Primitive::FbmTerrain(terrain) => terrain.interval(domain),
        Primitive::SampledField(field) => field.interval(domain),
        Primitive::Sphere { radius } => {
            // Exact: distance to the centre minus the radius.
            let low = box_distance(domain, &Aabb::from_center_half(centre, Vec3::ZERO)) - radius;
            Interval::new(low, farthest_corner(domain, centre) - radius)
        }
        Primitive::Capsule { a, b, radius } => {
            if !domain.is_finite() {
                return Interval::infinite();
            }
            // The capsule is contained in its own AABB, so distance to that box
            // is a lower bound. A centre probe plus 1-Lipschitzness tightens it
            // when the query box is near or inside the shape. The field is
            // convex, so its maximum over the box is at a corner.
            let field = |p: Vec3| {
                let ba = *b - *a;
                let denom = ba.length_squared();
                let h = if denom > 0.0 {
                    ((p - *a).dot(ba) / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (p - (*a + ba * h)).length() - *radius
            };
            let aabb = Aabb::new(a.min(*b), a.max(*b)).expand(*radius);
            // The capsule's largest inscribed ball has radius `radius`, so
            // distance to the box minus that radius is a lower bound everywhere,
            // including when the query box overlaps the capsule's own box.
            let box_low = box_distance(domain, &aabb) - *radius;
            let probe = domain.center();
            let value = field(probe);
            let reach = farthest_corner(domain, probe);
            let mut high = f64::NEG_INFINITY;
            for x in [domain.min.x, domain.max.x] {
                for y in [domain.min.y, domain.max.y] {
                    for z in [domain.min.z, domain.max.z] {
                        high = high.max(field(Vec3::new(x, y, z)));
                    }
                }
            }
            let low = box_low.max(value - reach);
            Interval::new(low.min(high), high)
        }
        Primitive::RoundedBox { .. } => {
            // The field is nondecreasing in each absolute coordinate, even
            // inside the inner box. Each axis can reach its nearest and
            // farthest values independently over an axis-aligned query.
            let nearest = Vec3::ZERO.max(domain.min).min(domain.max);
            let farthest = domain.min.abs().max(domain.max.abs());
            Interval::new(primitive.eval(nearest), primitive.eval(farthest))
        }
        Primitive::Torus { major, minor } => {
            // A torus is not convex: its hole has a positive field while the
            // generic box bound below would call it negative. That unsound
            // interval let the active-list fold drop edits inside the hole and
            // produced holes in `scaled_rings`.
            //
            // In the torus's own (axis-aligned) frame the field is
            // `sqrt((rho - major)^2 + y^2) - minor`, where `rho` is the distance
            // from the y axis and the two terms are independent over a box.
            let dx = (domain.min.x.max(0.0)).max((-domain.max.x).max(0.0));
            let dz = (domain.min.z.max(0.0)).max((-domain.max.z).max(0.0));
            let rho_min = (dx * dx + dz * dz).sqrt();
            let mut rho_max = 0.0f64;
            for x in [domain.min.x, domain.max.x] {
                for z in [domain.min.z, domain.max.z] {
                    rho_max = rho_max.max((x * x + z * z).sqrt());
                }
            }
            let y_min = if domain.min.y <= 0.0 && domain.max.y >= 0.0 {
                0.0
            } else {
                domain.min.y.abs().min(domain.max.y.abs())
            };
            let y_max = domain.min.y.abs().max(domain.max.y.abs());
            let rho_closest = major.clamp(rho_min, rho_max);
            let low = ((rho_closest - major).powi(2) + y_min * y_min).sqrt() - minor;
            let rho_far = (rho_min - major).abs().max((rho_max - major).abs());
            let high = (rho_far * rho_far + y_max * y_max).sqrt() - minor;
            Interval::new(low, high.max(low))
        }
        _ => {
            // The shape sits inside its own box, so the field is at least the
            // distance to that box minus how deep the shape reaches inside it.
            // That is sound for the convex primitives handled here.
            let box_to_shape = box_distance(domain, &primitive.aabb());
            let inradius_low = box_to_shape - inradius(primitive);
            // Both bounds use 1-Lipschitzness from the primitive's own value at
            // the domain centre. The inradius bound is tight far outside a
            // small shape; the centre bound is tight when the domain sits
            // inside a large primitive (a brick just below a 60 m ground slab
            // is 0.8 m below its top face, not 30 m below its centre).
            let probe = domain.center();
            let centre_value = primitive.eval(probe);
            let reach = farthest_corner(domain, probe);
            let low = inradius_low.max(centre_value - reach);
            let high = centre_value + reach;
            Interval::new(low, high.max(low))
        }
    }
}

/// Consecutive sculpt operands often share the same inverse map. Map a
/// query box once for the group, just as the bake shader maps each point.
#[derive(Default)]
pub(crate) struct MappedBounds {
    last: Option<(std::sync::Arc<crate::DeformField>, Aabb, Aabb)>,
}

impl MappedBounds {
    pub fn interval(&mut self, node: &Node, domain: &Aabb) -> Interval {
        let Node::Deform { field, child } = node else {
            return node.interval(domain);
        };
        if let Some((prev, bounds, mapped)) = &self.last {
            if std::sync::Arc::ptr_eq(prev, field) && bounds == domain {
                return child.interval(mapped);
            }
        }
        let mapped = field.source_bounds(domain);
        self.last = Some((field.clone(), *domain, mapped));
        child.interval(&mapped)
    }
}

impl Node {
    /// Sculpt dabs are spheres with at most a translation. Their exact range
    /// needs neither an eight-corner inverse transform nor an interval tape.
    pub fn translated_sphere(&self) -> Option<(Vec3, f64)> {
        let (centre, node) = match self {
            Self::Transform { transform, child }
                if transform.rotation == Quat::IDENTITY && transform.scale == Vec3::ONE =>
            {
                (transform.translation, child.as_ref())
            }
            _ => (Vec3::ZERO, self),
        };
        match node {
            Self::Primitive(Primitive::Sphere { radius }) => Some((centre, *radius)),
            _ => None,
        }
    }

    pub(crate) fn is_sphere_dab(&self) -> bool {
        match self {
            Self::Mirror { child, .. } => child.is_sphere_dab(),
            _ => self.translated_sphere().is_some(),
        }
    }

    pub(crate) fn sphere_interval(&self, domain: &Aabb) -> Option<Interval> {
        if let Self::Mirror { symmetry, child } = self {
            return child.sphere_interval(&symmetry.fold_bounds(*domain));
        }
        let (centre, radius) = self.translated_sphere()?;
        Some(primitive_interval(
            &Primitive::Sphere { radius },
            domain,
            centre,
        ))
    }

    /// Whether distance to the finite node AABB bounds the field from below
    /// at points strictly outside the box.
    ///
    /// A transform that stretches coordinates can make the field grow more
    /// slowly than world-space distance. Compound fields whose envelope is
    /// harder to establish use their intervals instead.
    pub(crate) fn has_aabb_distance_bound(&self) -> bool {
        match self {
            Self::Primitive(
                Primitive::Plane { .. } | Primitive::Slab { .. } | Primitive::FbmTerrain(_),
            ) => false,
            Self::Primitive(_) => true,
            // Within support, clipping the displacement margin to the hull of
            // support and the child box cannot increase distance to the box.
            // Outside support the map is identity and the hull contains the child.
            Self::Deform { child, .. } | Self::Mirror { child, .. } => {
                child.has_aabb_distance_bound()
            }
            Self::Transform { transform, child } => {
                transform.scale.abs().max_element() <= 1.0 && child.has_aabb_distance_bound()
            }
            Self::ScaleExact { child, .. }
            | Self::Offset { child, .. }
            | Self::Shell { child, .. } => child.has_aabb_distance_bound(),
            Self::Union(children) => children.iter().all(Self::has_aabb_distance_bound),
            Self::Difference { a, .. } => a.has_aabb_distance_bound(),
            _ => false,
        }
    }

    /// Conservative range of the field over `domain`.
    pub fn interval(&self, domain: &Aabb) -> Interval {
        if domain.is_empty() {
            // No points, no constraint. `Interval::point(0.0)` keeps callers'
            // arithmetic finite without claiming anything about the field.
            return Interval::point(0.0);
        }
        match self {
            Self::Primitive(primitive) => primitive_interval(primitive, domain, Vec3::ZERO),
            Self::Mirror { symmetry, child } => child.interval(&symmetry.fold_bounds(*domain)),
            Self::Deform { field, child } => child.interval(&field.source_bounds(domain)),
            Self::Transform { transform, child } => {
                if let Some(interval) = self.sphere_interval(domain) {
                    return interval;
                }
                // Pure translations, axis scales and mirror copies occur
                // throughout a model layer. Two opposite corners suffice.
                if transform.rotation == Quat::IDENTITY {
                    let a = (domain.min - transform.translation) / transform.scale;
                    let b = (domain.max - transform.translation) / transform.scale;
                    return child.interval(&Aabb::new(a.min(b), a.max(b)));
                }
                // Transform the box and bound the child over the enclosing box:
                // a superset of the true region is still sound.
                let mut local = Aabb::empty();
                for x in [domain.min.x, domain.max.x] {
                    for y in [domain.min.y, domain.max.y] {
                        for z in [domain.min.z, domain.max.z] {
                            let p = transform.world_to_local_point(Vec3::new(x, y, z));
                            local = local.union(&Aabb::new(p, p));
                        }
                    }
                }
                child.interval(&local)
            }
            Self::ScaleExact { scale, child } => {
                let s = scale.abs();
                let local = Aabb::new(domain.min / *scale, domain.max / *scale);
                child.interval(&local).mul(Interval::point(s))
            }
            Self::Offset { child, distance } => {
                child.interval(domain).sub(Interval::point(*distance))
            }
            Self::Shell { child, thickness } => child
                .interval(domain)
                .abs()
                .sub(Interval::point(*thickness)),
            // The identity of `min` is `+inf`, not the whole line: starting the
            // fold at `Interval::infinite()` would leave every union with a
            // `-inf` lower bound and defeat active-list dominance entirely.
            Self::Union(children) => {
                children
                    .iter()
                    .fold(Interval::new(f64::INFINITY, f64::INFINITY), |acc, child| {
                        let child = child.interval(domain);
                        Interval::new(acc.lo.min(child.lo), acc.hi.min(child.hi))
                    })
            }
            Self::Intersection(children) => children.iter().fold(
                Interval::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
                |acc, child| {
                    let child = child.interval(domain);
                    Interval::new(acc.lo.max(child.lo), acc.hi.max(child.hi))
                },
            ),
            Self::Difference { a, b } => {
                let a = a.interval(domain);
                let b = b.interval(domain).neg();
                Interval::new(a.lo.max(b.lo), a.hi.max(b.hi))
            }
            Self::SmoothUnion { a, b, k } => {
                let a = a.interval(domain);
                let b = b.interval(domain);
                // `smooth_min` can subtract up to k/4 and never exceeds `min`.
                Interval::new(a.lo.min(b.lo) - k * 0.25, a.hi.min(b.hi))
            }
            Self::SmoothIntersection { a, b, k } => {
                let a = a.interval(domain);
                let b = b.interval(domain);
                Interval::new(a.lo.max(b.lo), a.hi.max(b.hi) + k * 0.25)
            }
            Self::SmoothDifference { a, b, k } => {
                let a = a.interval(domain);
                let b = b.interval(domain).neg();
                Interval::new(a.lo.max(b.lo), a.hi.max(b.hi) + k * 0.25)
            }
            // Unbounded in extent: the field repeats everywhere, so the only
            // sound answer is the whole line.
            Self::Repeat { .. } | Self::RepeatMod { .. } => Interval::infinite(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;

    fn assert_contains(node: &Node, domain: &Aabb) {
        let interval = node.interval(domain);
        let mut state = 0x1234_5678u64;
        for _ in 0..64 {
            let mut next = |lo: f64, hi: f64| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let t = (state >> 11) as f64 / (1u64 << 53) as f64;
                lo + (hi - lo) * t
            };
            let p = Vec3::new(
                next(domain.min.x, domain.max.x),
                next(domain.min.y, domain.max.y),
                next(domain.min.z, domain.max.z),
            );
            let value = node.eval(p);
            assert!(
                interval.contains(value) || value.is_infinite(),
                "interval {interval:?} missed {value} at {p:?}"
            );
        }
    }

    #[test]
    fn torus_hole_interval_is_positive() {
        // A box around the hole centre of a torus. The generic box bound used
        // to return a negative interval here, which is what let the active list
        // drop the sphere and upright ring in `scaled_rings`.
        let torus = Node::torus(0.8, 0.14);
        let hole = Aabb::from_center_half(Vec3::ZERO, Vec3::splat(0.15));
        let interval = torus.interval(&hole);
        assert!(
            interval.lo > 0.0,
            "hole interval {interval:?} should be strictly positive"
        );
        assert_contains(&torus, &hole);

        // The same torus over a box that crosses the tube still straddles zero.
        let tube = Aabb::from_center_half(Vec3::new(0.8, 0.0, 0.0), Vec3::splat(0.15));
        let interval = torus.interval(&tube);
        assert!(interval.lo <= 0.0 && interval.hi >= 0.0, "{interval:?}");
        assert_contains(&torus, &tube);
    }

    #[test]
    fn primitives_bound_their_own_field() {
        let domain = Aabb::from_center_half(Vec3::new(0.6, 0.1, -0.2), Vec3::splat(0.4));
        for node in [
            Node::sphere(0.7),
            Node::cuboid(Vec3::splat(0.5)),
            Node::rounded_box(Vec3::splat(0.4), 0.1),
            Node::cylinder(0.3, 0.6),
            Node::torus(0.5, 0.15),
        ] {
            assert_contains(&node, &domain);
        }
    }

    #[test]
    fn a_sphere_interval_is_exact() {
        let node = Node::sphere(1.0);
        let domain = Aabb::from_center_half(Vec3::new(3.0, 0.0, 0.0), Vec3::splat(0.5));
        let interval = node.interval(&domain);
        // Nearest corner is 2.5 from the centre; the sphere has radius 1.
        assert!((interval.lo - 1.5).abs() < 1e-12, "lo {}", interval.lo);
        // The farthest point of the box is a corner, not the far face centre.
        let far_corner = (Vec3::new(3.5, 0.5, 0.5)).length();
        assert!(
            (interval.hi - (far_corner - 1.0)).abs() < 1e-12,
            "hi {}",
            interval.hi
        );
    }

    #[test]
    fn translated_sphere_extrema_can_lie_on_a_face_and_an_opposite_corner() {
        let sphere = Node::translate(Vec3::new(1.0, -2.0, 3.0), Node::sphere(0.75));
        let domain = Aabb::new(Vec3::new(-1.0, -2.5, 4.0), Vec3::new(2.0, 0.0, 5.0));
        let expected = Interval::new(
            sphere.eval(Vec3::new(1.0, -2.0, 4.0)),
            sphere.eval(Vec3::new(-1.0, 0.0, 5.0)),
        );
        assert_eq!(sphere.interval(&domain), expected);
        assert_eq!(sphere.sphere_interval(&domain), Some(expected));
        let scaled = Node::scale(Vec3::new(1.0, 0.5, 1.0), Node::sphere(1.0));
        assert_eq!(scaled.sphere_interval(&domain), None);
    }

    #[test]
    fn a_rounded_box_interval_is_exact_even_inside_the_inner_box() {
        let node = Node::rounded_box(Vec3::new(1.0, 2.0, 1.5), 0.25);
        let inside = Aabb::new(Vec3::new(-0.1, 0.2, -0.3), Vec3::new(0.2, 0.4, 0.1));
        let bounds = node.interval(&inside);
        assert_eq!(bounds.lo, node.eval(Vec3::new(0.0, 0.2, 0.0)));
        assert_eq!(bounds.hi, node.eval(Vec3::new(0.2, 0.4, -0.3)));

        let crossing = Aabb::new(Vec3::new(-1.2, 1.9, -0.2), Vec3::new(1.1, 2.1, 0.4));
        let bounds = node.interval(&crossing);
        assert_eq!(bounds.lo, node.eval(Vec3::new(0.0, 1.9, 0.0)));
        assert_eq!(bounds.hi, node.eval(Vec3::new(-1.2, 2.1, 0.4)));
    }

    #[test]
    fn operators_combine_soundly() {
        let domain = Aabb::from_center_half(Vec3::new(0.2, -0.3, 0.4), Vec3::splat(0.6));
        let cases = vec![
            Node::union(vec![
                Node::sphere(0.8),
                Node::translate(Vec3::splat(0.5), Node::sphere(0.4)),
            ]),
            Node::intersection(vec![Node::sphere(0.9), Node::cuboid(Vec3::splat(0.6))]),
            Node::difference(
                Node::sphere(0.9),
                Node::translate(Vec3::splat(0.3), Node::sphere(0.5)),
            ),
            Node::smooth_union(Node::sphere(0.7), Node::sphere(0.6), 0.25),
            Node::smooth_difference(Node::sphere(0.9), Node::sphere(0.5), 0.2),
            Node::shell(Node::sphere(0.8), 0.1),
            Node::offset(Node::sphere(0.6), 0.1),
            Node::scale_exact(0.5, Node::sphere(0.9)),
            Node::translate(
                Vec3::splat(0.3),
                Node::rotate_y(0.6, Node::cuboid(Vec3::splat(0.5))),
            ),
        ];
        for node in cases {
            assert_contains(&node, &domain);
        }
    }

    #[test]
    fn a_box_far_from_the_shape_has_a_positive_lower_bound() {
        let node = Node::sphere(0.5);
        let domain = Aabb::from_center_half(Vec3::new(4.0, 0.0, 0.0), Vec3::splat(0.5));
        let interval = node.interval(&domain);
        assert!(
            interval.lo > 2.9,
            "lower bound {} should be positive",
            interval.lo
        );
        assert!(interval.hi > interval.lo);
    }

    #[test]
    fn empty_domains_are_harmless() {
        let node = Node::sphere(1.0);
        let interval = node.interval(&Aabb::empty());
        assert!(interval.lo.is_finite() && interval.hi.is_finite());
    }

    #[test]
    fn unbounded_nodes_report_the_whole_line() {
        let node = Node::repeat_mod(Vec3::splat(1.0), Node::sphere(0.3));
        let interval = node.interval(&Aabb::from_center_half(Vec3::ZERO, Vec3::splat(1.0)));
        assert!(!interval.is_finite());
        assert!(
            node.interval(&Aabb::from_center_half(Vec3::ZERO, Vec3::splat(1.0)))
                .contains(0.0)
        );
    }
}
