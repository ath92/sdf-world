//! Axis-aligned reflection planes shared by sculpt brushes and deformations.
use crate::{Aabb, Vec3};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Symmetry {
    axes: u8,
    origin: Vec3,
}

impl Symmetry {
    pub fn new(axes: u8, origin: Vec3) -> Option<Self> {
        (axes <= 7 && origin.is_finite()).then_some(Self { axes, origin })
    }

    pub fn axes(self) -> u8 {
        self.axes
    }

    pub fn origin(self) -> Vec3 {
        self.origin
    }

    pub fn enabled(self) -> bool {
        self.axes != 0
    }

    /// The identity followed by every combination of enabled reflections.
    pub fn reflections(self) -> impl Iterator<Item = u8> {
        (0..8).filter(move |&mask| mask & !self.axes == 0)
    }

    pub fn reflect_vector(self, mut vector: Vec3, mask: u8) -> Vec3 {
        for axis in 0..3 {
            if mask & (1 << axis) != 0 {
                vector[axis] = -vector[axis];
            }
        }
        vector
    }

    pub fn reflect_point(self, mut point: Vec3, mask: u8) -> Vec3 {
        for axis in 0..3 {
            if mask & (1 << axis) != 0 {
                point[axis] = 2.0 * self.origin[axis] - point[axis];
            }
        }
        point
    }

    /// Fold into the positive half-space of every enabled plane.
    pub fn fold_point(self, mut point: Vec3) -> Vec3 {
        for axis in 0..3 {
            if self.axes & (1 << axis) != 0 {
                point[axis] = self.origin[axis] + (point[axis] - self.origin[axis]).abs();
            }
        }
        point
    }

    /// The exact image of an axis-aligned box under the coordinate fold.
    pub fn fold_bounds(self, mut bounds: Aabb) -> Aabb {
        if bounds.is_empty() || !bounds.is_finite() {
            return bounds;
        }
        for axis in 0..3 {
            if self.axes & (1 << axis) != 0 {
                let origin = self.origin[axis];
                let lo = bounds.min[axis] - origin;
                let hi = bounds.max[axis] - origin;
                bounds.min[axis] = origin
                    + if lo <= 0.0 && hi >= 0.0 {
                        0.0
                    } else {
                        lo.abs().min(hi.abs())
                    };
                bounds.max[axis] = origin + lo.abs().max(hi.abs());
            }
        }
        bounds
    }

    /// Conservative enclosure of the reflected copies of a child.
    pub fn mirrored_bounds(self, bounds: Aabb) -> Aabb {
        if bounds.is_empty() || !bounds.is_finite() {
            return bounds;
        }
        let mut result = bounds;
        for mask in self.reflections().skip(1) {
            let a = self.reflect_point(bounds.min, mask);
            let b = self.reflect_point(bounds.max, mask);
            result = result.union(&Aabb::new(a.min(b), a.max(b)));
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeformField, Node, Warp, tape::compile};

    #[test]
    fn symmetry_fold_matches_the_union_of_reflected_spheres() {
        let centre = Vec3::new(-0.2, 0.6, 0.35);
        let radius = 0.4;
        for (axes, origin) in (0..8).flat_map(|axes| {
            [Vec3::ZERO, Vec3::new(0.13, -0.07, 0.25)].map(|origin| (axes, origin))
        }) {
            let symmetry = Symmetry::new(axes, origin).unwrap();
            let brush = Node::mirrored_sphere(symmetry, centre, radius);
            let explicit = Node::union(symmetry.reflections().map(|mask| {
                Node::translate(symmetry.reflect_point(centre, mask), Node::sphere(radius))
            }));
            // Force the compiler to preserve transformed registers across
            // the folded child and a sibling operand.
            let combined = Node::translate(
                Vec3::splat(0.1),
                Node::union([brush.clone(), Node::sphere(0.03)]),
            );
            let tape = compile(&combined).unwrap();
            for x in -5..=5 {
                for y in -5..=5 {
                    for z in -5..=5 {
                        let p = Vec3::new(x as f64, y as f64, z as f64) * 0.19;
                        assert!((brush.eval(p) - explicit.eval(p)).abs() < 1e-12);
                        assert!((tape.eval(p) - combined.eval(p)).abs() < 1e-10);
                        let domain = Aabb::from_center_half(p, Vec3::splat(0.1));
                        let interval = brush.interval(&domain);
                        for q in [domain.min, domain.max, p] {
                            let d = brush.eval(q);
                            assert!(d >= interval.lo - 1e-12 && d <= interval.hi + 1e-12);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn distant_reflected_grabs_consolidate_locally() {
        let symmetry = Symmetry::new(7, Vec3::splat(0.13)).unwrap();
        let centre = Vec3::new(2.0, 3.0, -4.0);
        let delta = Vec3::new(0.08, -0.02, 0.03);
        let warp = Warp::grab(centre, 0.25, delta).unwrap();
        let original = DeformField::default().preview(warp);
        let mut legacy = original.encode_recent_words();
        legacy.drain(11..18); // Old wire records omit the mask and origin.
        assert_eq!(
            original.recent(),
            DeformField::default()
                .with_recent_words(&legacy)
                .unwrap()
                .recent()
        );
        let warp = warp.with_symmetry(symmetry).unwrap();
        let preview = DeformField::default().preview(warp);
        let committed = preview.consolidated();
        assert!(committed.bricks().count() < 200);
        assert!(committed.map(Vec3::splat(0.13)).distance(Vec3::splat(0.13)) < 1e-12);
        for mask in symmetry.reflections() {
            let p = symmetry.reflect_point(centre, mask);
            assert!(
                preview
                    .map(p)
                    .distance(p - symmetry.reflect_vector(delta, mask))
                    < 1e-12
            );
            assert!(committed.map(p).distance(preview.map(p)) < 0.003);
        }
    }

    #[test]
    fn symmetry_grab_is_equivariant_and_bounded_even_at_plane() {
        let origin = Vec3::new(0.1, -0.2, 0.3);
        let delta = Vec3::new(0.12, -0.15, 0.1);
        for axes in 1..8 {
            let symmetry = Symmetry::new(axes, origin).unwrap();
            let warp = Warp::grab(origin + Vec3::new(0.03, 0.2, 0.7), 0.6, delta)
                .unwrap()
                .with_symmetry(symmetry)
                .unwrap();
            for x in -5..=5 {
                for y in -5..=5 {
                    for z in -5..=5 {
                        let p = origin + Vec3::new(x as f64, y as f64, z as f64) * 0.13;
                        for mask in symmetry.reflections() {
                            let mirrored = symmetry.reflect_point(p, mask);
                            assert!(
                                warp.map(mirrored)
                                    .distance(symmetry.reflect_point(warp.map(p), mask))
                                    < 1e-12
                            );
                        }
                        let q = p + Vec3::new(0.001, -0.001, 0.002);
                        assert!(((warp.map(p) - p) - (warp.map(q) - q)).length() < p.distance(q));
                        assert!((warp.map(p) - p).length() <= warp.max_displacement() + 1e-12);
                    }
                }
            }
            let field = DeformField::default().preview(warp);
            let decoded = DeformField::default()
                .with_recent_words(&field.encode_recent_words())
                .unwrap();
            assert_eq!(field.recent(), decoded.recent());
        }
        let symmetry = Symmetry::new(1, origin).unwrap();
        let warp = Warp::grab(origin, 0.6, Vec3::new(0.1, 0.2, 0.0))
            .unwrap()
            .with_symmetry(symmetry)
            .unwrap();
        assert!(warp.map(origin).distance(origin - Vec3::new(0.0, 0.2, 0.0)) < 1e-12);
    }
}
