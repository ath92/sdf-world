//! Editable CSG scene graph.
//!
//! This is the authoring representation. The tape compiler lowers this graph to
//! straight-line SSA code; both the tree evaluator and the tape evaluator are
//! kept in lockstep by the parity tests.

use crate::error::SceneError;
use crate::math::{Aabb, Transform, Vec3};
use crate::ops::{smooth_max, smooth_min};
use crate::primitive::Primitive;

pub const MAX_DEPTH: usize = 1024;

#[derive(Clone, Debug, PartialEq)]
pub enum Node {
    Primitive(Primitive),
    /// Inverse world-space map shared by operands sculpted together. The
    /// clipmap keeps it separate from the child's scalar instruction tape.
    Deform {
        field: std::sync::Arc<crate::DeformField>,
        child: Box<Node>,
    },
    Transform {
        transform: Transform,
        child: Box<Node>,
    },
    Union(Vec<Node>),
    Intersection(Vec<Node>),
    Difference {
        a: Box<Node>,
        b: Box<Node>,
    },
    SmoothUnion {
        a: Box<Node>,
        b: Box<Node>,
        k: f64,
    },
    SmoothIntersection {
        a: Box<Node>,
        b: Box<Node>,
        k: f64,
    },
    SmoothDifference {
        a: Box<Node>,
        b: Box<Node>,
        k: f64,
    },
    Offset {
        child: Box<Node>,
        distance: f64,
    },
    Shell {
        child: Box<Node>,
        thickness: f64,
    },
    /// Uniform scale that keeps distances in world units.
    ///
    /// A [`Node::Transform`] with a scale divides the point by the scale
    /// without compensating, so shrinking a subtree multiplies its Lipschitz
    /// bound by `1/|s|`. This node evaluates `|s| * child(p / s)` instead: the
    /// exact SDF of the scaled shape, with the child's Lipschitz bound
    /// unchanged. That matters when scaled fields are combined with
    /// unscaled ones (a periodic tiling of a shrunken sponge, say): a
    /// `1/|s|` bound would force `1/|s|`-sized steps through the whole scene.
    ScaleExact {
        scale: f64,
        child: Box<Node>,
    },
    /// Fold coordinates into the positive sides of the enabled reflection
    /// planes. A sphere whose centre is in that domain evaluates the exact
    /// minimum distance to all its reflected copies.
    Mirror {
        symmetry: crate::Symmetry,
        child: Box<Node>,
    },
    /// A finite grid of copies, centered on the origin.
    ///
    /// The child must fit inside `±cell/2` on every axis when any count is
    /// greater than one, so the nearest-copy lookup is exact.
    Repeat {
        cell: Vec3,
        count: [u32; 3],
        child: Box<Node>,
    },
    /// An unbounded periodic tiling of the child, centered on the origin.
    ///
    /// Unlike [`Node::Repeat`] there is no count: every coordinate is wrapped
    /// with `mod` into one cell and the child is evaluated there, so the child
    /// repeats over all space and this node's AABB is infinite. Intersect it
    /// with a finite shape to bake it or to give a scene finite bounds.
    ///
    /// The child must fit inside `±cell/2` on every axis, which is what makes
    /// the nearest-copy lookup exact; overlapping copies still tile correctly
    /// (the menger example relies on copies meeting at the cell faces).
    RepeatMod {
        cell: Vec3,
        child: Box<Node>,
    },
}

pub(crate) const BASE_TRACE_STEPS: usize = 256;

/// The graph and revision pickers share the same step policy. `clear` must
/// prove the proposed segment contains no zero of the field.
pub(crate) fn trace_field(
    ray: &crate::Ray,
    lipschitz: f64,
    eval: impl Fn(Vec3) -> f64,
    clear: impl Fn(Vec3, f64, &Aabb, usize) -> bool,
) -> Option<(f64, Vec3)> {
    let lipschitz = lipschitz.max(1.0);
    let speed = ray.dir.length();
    if !speed.is_finite() || speed == 0.0 || !lipschitz.is_finite() {
        return None;
    }
    let mut t = 0.0;
    let steps = (BASE_TRACE_STEPS as f64 * lipschitz).min(8192.0) as usize;
    for iteration in 0..steps {
        let p = ray.at(t);
        let d = eval(p).abs();
        if !d.is_finite() {
            return None;
        }
        if d < 1e-3 {
            return Some((t, p));
        }
        let mut step = d / lipschitz;
        if lipschitz > 2.0 {
            // Strong, overlapping gestures can make the global bound
            // very loose. Shorten the proposed segment until its interval
            // proves it safe or the ordinary Lipschitz step wins.
            let mut candidate = 0.9 * d;
            while candidate > step {
                let q = ray.at(t + candidate / speed);
                if clear(p, d, &Aabb::new(p.min(q), p.max(q)), iteration) {
                    step = candidate;
                    break;
                }
                candidate *= 0.5;
            }
        }
        t += step / speed;
        if t * speed > 5000.0 {
            break;
        }
    }
    None
}

impl Node {
    /// Stable structural hash of this subtree's geometry and operators.
    ///
    /// Unlike [`crate::edit::EditList::fingerprint`] this hashes primitive
    /// parameters and transforms, so two edits with the same AABB but different
    /// geometry hash differently. The GPU corpus cache uses it to reuse a
    /// compiled tape across revisions.
    pub fn content_hash(&self) -> (u64, u64) {
        fn eat(hash: &mut u64, bytes: &[u8]) {
            for byte in bytes {
                *hash ^= u64::from(*byte);
                *hash = hash.wrapping_mul(0x100000001b3);
            }
        }
        fn f(hash: &mut [u64; 2], value: f64) {
            eat(&mut hash[0], &value.to_bits().to_le_bytes());
            eat(&mut hash[1], &(!value.to_bits()).to_le_bytes());
        }
        fn v3(hash: &mut [u64; 2], value: Vec3) {
            f(hash, value.x);
            f(hash, value.y);
            f(hash, value.z);
        }
        fn tag(hash: &mut [u64; 2], value: u64) {
            eat(&mut hash[0], &value.to_le_bytes());
            eat(&mut hash[1], &value.to_be_bytes());
        }
        fn walk(hash: &mut [u64; 2], node: &Node) {
            match node {
                Node::Primitive(primitive) => match *primitive {
                    Primitive::Sphere { radius } => {
                        tag(hash, 1);
                        f(hash, radius);
                    }
                    Primitive::Capsule { a, b, radius } => {
                        tag(hash, 20);
                        v3(hash, a);
                        v3(hash, b);
                        f(hash, radius);
                    }
                    Primitive::RoundedBox {
                        half_extents,
                        rounding,
                    } => {
                        tag(hash, 2);
                        v3(hash, half_extents);
                        f(hash, rounding);
                    }
                    Primitive::Cylinder {
                        radius,
                        half_height,
                    } => {
                        tag(hash, 3);
                        f(hash, radius);
                        f(hash, half_height);
                    }
                    Primitive::Torus { major, minor } => {
                        tag(hash, 4);
                        f(hash, major);
                        f(hash, minor);
                    }
                    Primitive::Plane { normal, offset } => {
                        tag(hash, 5);
                        v3(hash, normal);
                        f(hash, offset);
                    }
                    Primitive::Slab { axis, half_width } => {
                        tag(hash, 6);
                        tag(hash, u64::from(axis));
                        f(hash, half_width);
                    }
                    Primitive::SampledField(field) => {
                        tag(hash, 19);
                        for part in field.identity() {
                            tag(hash, part);
                        }
                    }
                    Primitive::FbmTerrain(terrain) => {
                        tag(hash, 7);
                        f(hash, terrain.half_width);
                        f(hash, terrain.depth);
                        f(hash, terrain.cell_size);
                        tag(hash, u64::from(terrain.octaves));
                        tag(hash, u64::from(terrain.seed));
                    }
                },
                Node::Deform { field, child } => {
                    tag(hash, 21);
                    tag(hash, field.fingerprint());
                    walk(hash, child);
                }
                Node::Transform { transform, child } => {
                    tag(hash, 7);
                    v3(hash, transform.translation);
                    for value in transform.rotation.to_array() {
                        f(hash, value);
                    }
                    v3(hash, transform.scale);
                    walk(hash, child);
                }
                Node::Union(children) => {
                    tag(hash, 8);
                    tag(hash, children.len() as u64);
                    for child in children {
                        walk(hash, child);
                    }
                }
                Node::Intersection(children) => {
                    tag(hash, 9);
                    tag(hash, children.len() as u64);
                    for child in children {
                        walk(hash, child);
                    }
                }
                Node::Difference { a, b } => {
                    tag(hash, 10);
                    walk(hash, a);
                    walk(hash, b);
                }
                Node::SmoothUnion { a, b, k } => {
                    tag(hash, 11);
                    f(hash, *k);
                    walk(hash, a);
                    walk(hash, b);
                }
                Node::SmoothIntersection { a, b, k } => {
                    tag(hash, 12);
                    f(hash, *k);
                    walk(hash, a);
                    walk(hash, b);
                }
                Node::SmoothDifference { a, b, k } => {
                    tag(hash, 13);
                    f(hash, *k);
                    walk(hash, a);
                    walk(hash, b);
                }
                Node::Offset { child, distance } => {
                    tag(hash, 14);
                    f(hash, *distance);
                    walk(hash, child);
                }
                Node::Shell { child, thickness } => {
                    tag(hash, 15);
                    f(hash, *thickness);
                    walk(hash, child);
                }
                Node::ScaleExact { scale, child } => {
                    tag(hash, 16);
                    f(hash, *scale);
                    walk(hash, child);
                }
                Node::Mirror { symmetry, child } => {
                    tag(hash, 22);
                    tag(hash, u64::from(symmetry.axes()));
                    v3(hash, symmetry.origin());
                    walk(hash, child);
                }
                Node::Repeat { cell, count, child } => {
                    tag(hash, 17);
                    v3(hash, *cell);
                    for value in count {
                        tag(hash, u64::from(*value));
                    }
                    walk(hash, child);
                }
                Node::RepeatMod { cell, child } => {
                    tag(hash, 18);
                    v3(hash, *cell);
                    walk(hash, child);
                }
            }
        }
        let mut hash = [0xcbf29ce484222325u64, 0x9e3779b97f4a7c15u64];
        walk(&mut hash, self);
        (hash[0], hash[1])
    }

    pub fn sphere(radius: f64) -> Self {
        Self::Primitive(Primitive::sphere(radius))
    }

    /// A sphere of `radius` swept along the segment from `a` to `b`.
    pub fn capsule(a: Vec3, b: Vec3, radius: f64) -> Self {
        Self::Primitive(Primitive::capsule(a, b, radius))
    }

    pub fn rounded_box(half_extents: Vec3, rounding: f64) -> Self {
        Self::Primitive(Primitive::rounded_box(half_extents, rounding))
    }

    pub fn cuboid(half_extents: Vec3) -> Self {
        Self::Primitive(Primitive::cuboid(half_extents))
    }

    pub fn cylinder(radius: f64, half_height: f64) -> Self {
        Self::Primitive(Primitive::cylinder(radius, half_height))
    }

    pub fn torus(major: f64, minor: f64) -> Self {
        Self::Primitive(Primitive::torus(major, minor))
    }

    pub fn plane(normal: Vec3, offset: f64) -> Self {
        Self::Primitive(Primitive::plane(normal, offset))
    }

    /// An axis-aligned slab `|p[axis]| <= half_width` (0/1/2 = x/y/z).
    pub fn slab(axis: u8, half_width: f64) -> Self {
        Self::Primitive(Primitive::slab(axis, half_width))
    }

    /// iq-style fBM SDF terrain, a finite island with its top at local y = 0.
    pub fn fbm_terrain(terrain: crate::primitive::FbmTerrain) -> Self {
        Self::Primitive(Primitive::fbm_terrain(terrain))
    }

    pub fn union(children: impl IntoIterator<Item = Node>) -> Self {
        Self::Union(children.into_iter().collect())
    }

    pub fn intersection(children: impl IntoIterator<Item = Node>) -> Self {
        Self::Intersection(children.into_iter().collect())
    }

    pub fn difference(a: Node, b: Node) -> Self {
        Self::Difference {
            a: Box::new(a),
            b: Box::new(b),
        }
    }

    pub fn smooth_union(a: Node, b: Node, k: f64) -> Self {
        Self::SmoothUnion {
            a: Box::new(a),
            b: Box::new(b),
            k,
        }
    }

    pub fn smooth_intersection(a: Node, b: Node, k: f64) -> Self {
        Self::SmoothIntersection {
            a: Box::new(a),
            b: Box::new(b),
            k,
        }
    }

    pub fn smooth_difference(a: Node, b: Node, k: f64) -> Self {
        Self::SmoothDifference {
            a: Box::new(a),
            b: Box::new(b),
            k,
        }
    }

    pub fn transform(transform: Transform, child: Node) -> Self {
        Self::Transform {
            transform,
            child: Box::new(child),
        }
    }

    pub fn translate(offset: Vec3, child: Node) -> Self {
        Self::transform(Transform::from_translation(offset), child)
    }

    pub fn rotate(rotation: crate::math::Quat, child: Node) -> Self {
        Self::transform(Transform::from_rotation(rotation), child)
    }

    pub fn rotate_x(angle: f64, child: Node) -> Self {
        Self::rotate(crate::math::Quat::from_rotation_x(angle), child)
    }

    pub fn rotate_y(angle: f64, child: Node) -> Self {
        Self::rotate(crate::math::Quat::from_rotation_y(angle), child)
    }

    pub fn rotate_z(angle: f64, child: Node) -> Self {
        Self::rotate(crate::math::Quat::from_rotation_z(angle), child)
    }

    pub fn scale(scale: Vec3, child: Node) -> Self {
        Self::transform(Transform::from_scale(scale), child)
    }

    /// Uniformly scale `child` about the origin, keeping world-space distances.
    pub fn scale_exact(scale: f64, child: Node) -> Self {
        Self::ScaleExact {
            scale,
            child: Box::new(child),
        }
    }

    pub fn offset(child: Node, distance: f64) -> Self {
        Self::Offset {
            child: Box::new(child),
            distance,
        }
    }

    pub fn shell(child: Node, thickness: f64) -> Self {
        Self::Shell {
            child: Box::new(child),
            thickness,
        }
    }

    pub fn repeat(cell: Vec3, count: [u32; 3], child: Node) -> Self {
        Self::Repeat {
            cell,
            count,
            child: Box::new(child),
        }
    }

    /// Tile `child` periodically over all space, with period `cell`.
    pub fn repeat_mod(cell: Vec3, child: Node) -> Self {
        Self::RepeatMod {
            cell,
            child: Box::new(child),
        }
    }

    pub fn mirror(symmetry: crate::Symmetry, child: Node) -> Self {
        if symmetry.enabled() {
            Self::Mirror {
                symmetry,
                child: Box::new(child),
            }
        } else {
            child
        }
    }

    pub fn mirrored_sphere(symmetry: crate::Symmetry, centre: Vec3, radius: f64) -> Self {
        Self::mirror(
            symmetry,
            Self::translate(symmetry.fold_point(centre), Self::sphere(radius)),
        )
    }

    pub fn eval(&self, p: Vec3) -> f64 {
        match self {
            Self::Primitive(primitive) => primitive.eval(p),
            Self::Deform { field, child } => child.eval(field.map(p)),
            Self::Transform { transform, child } => child.eval(transform.world_to_local_point(p)),
            Self::ScaleExact { scale, child } => child.eval(p / *scale) * scale.abs(),
            Self::Union(children) => children
                .iter()
                .map(|n| n.eval(p))
                .fold(f64::INFINITY, f64::min),
            Self::Intersection(children) => children
                .iter()
                .map(|n| n.eval(p))
                .fold(f64::NEG_INFINITY, f64::max),
            Self::Difference { a, b } => a.eval(p).max(-b.eval(p)),
            Self::SmoothUnion { a, b, k } => smooth_min(a.eval(p), b.eval(p), *k),
            Self::SmoothIntersection { a, b, k } => smooth_max(a.eval(p), b.eval(p), *k),
            Self::SmoothDifference { a, b, k } => smooth_max(a.eval(p), -b.eval(p), *k),
            Self::Offset { child, distance } => child.eval(p) - distance,
            Self::Shell { child, thickness } => child.eval(p).abs() - thickness,
            Self::Mirror { symmetry, child } => child.eval(symmetry.fold_point(p)),
            Self::Repeat { cell, count, child } => child.eval(Vec3::new(
                repeat_coordinate(p.x, cell.x, count[0]),
                repeat_coordinate(p.y, cell.y, count[1]),
                repeat_coordinate(p.z, cell.z, count[2]),
            )),
            Self::RepeatMod { cell, child } => child.eval(Vec3::new(
                repeat_mod_coordinate(p.x, cell.x),
                repeat_mod_coordinate(p.y, cell.y),
                repeat_mod_coordinate(p.z, cell.z),
            )),
        }
    }

    /// Pick a sculpted surface in world space. Away from the brush a global
    /// gradient bound can be much larger than the local one. Advance across
    /// a longer segment only after its field interval excludes the surface.
    pub fn trace_deformed(&self, ray: &crate::Ray) -> Option<(f64, Vec3)> {
        trace_field(
            ray,
            self.lipschitz(),
            |p| self.eval(p),
            |_, _, domain, _| {
                let bound = self.interval(domain);
                bound.lo > 0.0 || bound.hi < 0.0
            },
        )
    }

    pub fn aabb(&self) -> Aabb {
        // Expand once by the largest blend radius in the subtree. Expanding at
        // every nested smooth-union level accumulates O(number of children * k)
        // and makes bounds useless for baking.
        self.aabb_no_smooth().expand(self.max_blend_radius())
    }

    fn max_blend_radius(&self) -> f64 {
        match self {
            Self::Primitive(_) => 0.0,
            Self::ScaleExact { scale, child } => child.max_blend_radius() * scale.abs(),
            Self::Transform { child, .. }
            | Self::Deform { child, .. }
            | Self::Offset { child, .. }
            | Self::Shell { child, .. }
            | Self::Repeat { child, .. }
            | Self::Mirror { child, .. }
            | Self::RepeatMod { child, .. } => child.max_blend_radius(),
            Self::Union(children) | Self::Intersection(children) => children
                .iter()
                .map(Node::max_blend_radius)
                .fold(0.0, f64::max),
            Self::Difference { a, b } => a.max_blend_radius().max(b.max_blend_radius()),
            Self::SmoothUnion { a, b, k }
            | Self::SmoothIntersection { a, b, k }
            | Self::SmoothDifference { a, b, k } => {
                k.max(a.max_blend_radius()).max(b.max_blend_radius())
            }
        }
    }

    fn aabb_no_smooth(&self) -> Aabb {
        match self {
            Self::Primitive(primitive) => primitive.aabb(),
            Self::Deform { field, child } => {
                // Outside the support the inverse map is identity. Repeated
                // local Grabs must not grow the entire model without bound.
                let base = child.aabb_no_smooth();
                base.expand(field.max_displacement())
                    .intersection(&base.union(&field.support()))
            }
            Self::Transform { transform, child } => {
                child.aabb_no_smooth().transform(&transform.to_mat4())
            }
            Self::ScaleExact { scale, child } => {
                let s = *scale;
                let bounds = child.aabb_no_smooth();
                if !bounds.is_finite() {
                    return bounds;
                }
                let lo = bounds.min * s;
                let hi = bounds.max * s;
                Aabb {
                    min: lo.min(hi),
                    max: lo.max(hi),
                }
            }
            Self::Union(children) => children
                .iter()
                .map(Node::aabb_no_smooth)
                .fold(Aabb::empty(), |acc, b| acc.union(&b)),
            Self::Intersection(children) => children
                .iter()
                .map(Node::aabb_no_smooth)
                .fold(Aabb::infinite(), |acc, b| acc.intersection(&b)),
            Self::Difference { a, .. } => a.aabb_no_smooth(),
            Self::SmoothUnion { a, b, .. }
            | Self::SmoothIntersection { a, b, .. }
            | Self::SmoothDifference { a, b, .. } => a.aabb_no_smooth().union(&b.aabb_no_smooth()),
            Self::Offset { child, distance } => {
                if *distance > 0.0 {
                    child.aabb_no_smooth().expand(*distance)
                } else {
                    child.aabb_no_smooth()
                }
            }
            Self::Shell { child, thickness } => child.aabb_no_smooth().expand(*thickness),
            Self::Mirror { symmetry, child } => symmetry.mirrored_bounds(child.aabb_no_smooth()),
            // A periodic tiling has no finite extent; clip it with an
            // intersection to get usable bounds.
            Self::RepeatMod { .. } => Aabb::infinite(),
            Self::Repeat { cell, count, child } => {
                let child = child.aabb_no_smooth();
                let half = Vec3::new(
                    (count[0] as f64 - 1.0) * 0.5,
                    (count[1] as f64 - 1.0) * 0.5,
                    (count[2] as f64 - 1.0) * 0.5,
                );
                let offset = Vec3::new(half.x * cell.x, half.y * cell.y, half.z * cell.z);
                Aabb {
                    min: child.min - offset,
                    max: child.max + offset,
                }
            }
        }
    }

    /// Conservative bound on `|grad f|` for the world-space field.
    ///
    /// Transforms evaluate the child at `world_to_local_point`, which divides
    /// by the scale, so a scale `(sx, sy, sz)` can grow the world-space
    /// gradient by `1 / min(|sx|, |sy|, |sz|)`. Scaling *down* therefore
    /// raises the bound; scaling up lowers it.
    pub fn lipschitz(&self) -> f64 {
        match self {
            Self::Primitive(primitive) => primitive.lipschitz(),
            Self::Deform { field, child } => child.lipschitz() * field.lipschitz(),
            Self::Transform { transform, child } => {
                child.lipschitz() / transform.scale.abs().min_element()
            }
            Self::Union(children) | Self::Intersection(children) => {
                children.iter().map(Node::lipschitz).fold(1.0, f64::max)
            }
            Self::Difference { a, b } => a.lipschitz().max(b.lipschitz()),
            Self::SmoothUnion { a, b, .. }
            | Self::SmoothIntersection { a, b, .. }
            | Self::SmoothDifference { a, b, .. } => a.lipschitz().max(b.lipschitz()),
            Self::ScaleExact { child, .. } => child.lipschitz(),
            Self::Offset { child, .. } | Self::Shell { child, .. } => child.lipschitz(),
            Self::Mirror { child, .. }
            | Self::Repeat { child, .. }
            | Self::RepeatMod { child, .. } => child.lipschitz(),
        }
    }

    pub fn validate(&self) -> Result<(), SceneError> {
        self.validate_depth(0)
    }

    fn validate_depth(&self, depth: usize) -> Result<(), SceneError> {
        if depth > MAX_DEPTH {
            return Err(SceneError::TooDeep(MAX_DEPTH));
        }
        match self {
            Self::Primitive(primitive) => primitive.validate(),
            Self::Deform { child, .. } => child.validate_depth(depth + 1),
            Self::Transform { transform, child } => {
                if !transform.is_finite() {
                    return Err(SceneError::NonFinite("transform"));
                }
                let abs_scale = transform.scale.abs();
                if abs_scale.min_element() <= 1e-12 {
                    return Err(SceneError::TransformScale(transform.scale));
                }
                let rotation_len_sq: f64 =
                    transform.rotation.to_array().iter().map(|v| v * v).sum();
                if (rotation_len_sq - 1.0).abs() > 1e-8 {
                    return Err(SceneError::TransformRotation);
                }
                child.validate_depth(depth + 1)
            }
            Self::Union(children) | Self::Intersection(children) => {
                if children.is_empty() {
                    return Err(SceneError::EmptyCsg(match self {
                        Self::Union(_) => "union",
                        Self::Intersection(_) => "intersection",
                        _ => "csg",
                    }));
                }
                for child in children {
                    child.validate_depth(depth + 1)?;
                }
                Ok(())
            }
            Self::Difference { a, b } => {
                a.validate_depth(depth + 1)?;
                b.validate_depth(depth + 1)
            }
            Self::SmoothUnion { a, b, k }
            | Self::SmoothIntersection { a, b, k }
            | Self::SmoothDifference { a, b, k } => {
                if !k.is_finite() || *k <= 0.0 {
                    return Err(SceneError::BlendRadius(*k));
                }
                a.validate_depth(depth + 1)?;
                b.validate_depth(depth + 1)
            }
            Self::ScaleExact { scale, child } => {
                if !scale.is_finite() || *scale <= 0.0 {
                    return Err(SceneError::ScaleExact(*scale));
                }
                child.validate_depth(depth + 1)
            }
            Self::Offset { child, distance } => {
                if !distance.is_finite() {
                    return Err(SceneError::Offset(*distance));
                }
                child.validate_depth(depth + 1)
            }
            Self::Shell { child, thickness } => {
                if !thickness.is_finite() || *thickness <= 0.0 {
                    return Err(SceneError::ShellThickness(*thickness));
                }
                child.validate_depth(depth + 1)
            }
            Self::Mirror { child, .. } => child.validate_depth(depth + 1),
            Self::Repeat { cell, count, child } => {
                if !cell.is_finite() || cell.min_element() <= 0.0 {
                    return Err(SceneError::RepeatCell(*cell));
                }
                if count.contains(&0) {
                    return Err(SceneError::RepeatCount(*count));
                }
                child.validate_depth(depth + 1)?;

                // The nearest-copy lookup is exact only when a copy cannot
                // cross into a neighboring cell.
                if count.iter().any(|&n| n > 1) && !fits_cell(child, *cell) {
                    return Err(SceneError::RepeatBounds(*cell));
                }
                Ok(())
            }
            Self::RepeatMod { cell, child } => {
                if !cell.is_finite() || cell.min_element() <= 0.0 {
                    return Err(SceneError::RepeatCell(*cell));
                }
                child.validate_depth(depth + 1)?;
                if !fits_cell(child, *cell) {
                    return Err(SceneError::RepeatBounds(*cell));
                }
                Ok(())
            }
        }
    }

    /// True when this subtree contains an inverse deformation wrapper,
    /// including one below a transform or an opaque operator.
    pub fn has_deformation(&self) -> bool {
        match self {
            Self::Primitive(_) => false,
            Self::Deform { .. } => true,
            Self::Transform { child, .. }
            | Self::ScaleExact { child, .. }
            | Self::Offset { child, .. }
            | Self::Shell { child, .. }
            | Self::Repeat { child, .. }
            | Self::Mirror { child, .. }
            | Self::RepeatMod { child, .. } => child.has_deformation(),
            Self::Union(children) | Self::Intersection(children) => {
                children.iter().any(Node::has_deformation)
            }
            Self::Difference { a, b }
            | Self::SmoothUnion { a, b, .. }
            | Self::SmoothIntersection { a, b, .. }
            | Self::SmoothDifference { a, b, .. } => a.has_deformation() || b.has_deformation(),
        }
    }

    pub fn node_count(&self) -> usize {
        match self {
            Self::Primitive(_) => 1,
            Self::Deform { child, .. } | Self::Transform { child, .. } => 1 + child.node_count(),
            Self::Union(children) | Self::Intersection(children) => {
                1 + children.iter().map(Node::node_count).sum::<usize>()
            }
            Self::Difference { a, b }
            | Self::SmoothUnion { a, b, .. }
            | Self::SmoothIntersection { a, b, .. }
            | Self::SmoothDifference { a, b, .. } => 1 + a.node_count() + b.node_count(),
            Self::ScaleExact { child, .. }
            | Self::Offset { child, .. }
            | Self::Shell { child, .. }
            | Self::Repeat { child, .. }
            | Self::Mirror { child, .. }
            | Self::RepeatMod { child, .. } => 1 + child.node_count(),
        }
    }

    pub fn primitive_count(&self) -> usize {
        match self {
            Self::Primitive(_) => 1,
            Self::Deform { child, .. } | Self::Transform { child, .. } => child.primitive_count(),
            Self::Union(children) | Self::Intersection(children) => {
                children.iter().map(Node::primitive_count).sum()
            }
            Self::Difference { a, b }
            | Self::SmoothUnion { a, b, .. }
            | Self::SmoothIntersection { a, b, .. }
            | Self::SmoothDifference { a, b, .. } => a.primitive_count() + b.primitive_count(),
            Self::ScaleExact { child, .. }
            | Self::Offset { child, .. }
            | Self::Shell { child, .. } => child.primitive_count(),
            // There is no count to multiply by: this is the tape body.
            Self::Mirror { child, .. } | Self::RepeatMod { child, .. } => child.primitive_count(),
            Self::Repeat { count, child, .. } => {
                let copies = count
                    .iter()
                    .fold(1usize, |acc, &n| acc.saturating_mul(n as usize));
                child.primitive_count().saturating_mul(copies)
            }
        }
    }
}

/// True when a copy cannot cross into a neighboring cell.
fn fits_cell(child: &Node, cell: Vec3) -> bool {
    let half = cell * 0.5;
    let bounds = child.aabb();
    bounds.is_finite()
        && bounds.min.x >= -half.x - 1e-9
        && bounds.min.y >= -half.y - 1e-9
        && bounds.min.z >= -half.z - 1e-9
        && bounds.max.x <= half.x + 1e-9
        && bounds.max.y <= half.y + 1e-9
        && bounds.max.z <= half.z + 1e-9
}

/// Map a world coordinate onto the nearest copy of a finite repeat.
fn repeat_coordinate(value: f64, cell: f64, count: u32) -> f64 {
    if count <= 1 {
        return value;
    }
    let half = (count as f64 - 1.0) * 0.5;
    let nearest = ((value / cell) + 0.5).floor().clamp(-half, half);
    value - nearest * cell
}

/// Map a world coordinate onto the nearest copy of a periodic repeat.
fn repeat_mod_coordinate(value: f64, cell: f64) -> f64 {
    value - ((value / cell) + 0.5).floor() * cell
}
