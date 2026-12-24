//! Editable shape programs. The JSON is the source of truth, never the
//! unrolled CSG, tape registers or a particular renderer's parameter layout.
//! Root parts map to ordered edits. A group folds its children locally, then
//! applies its own pose, reflections and operation against its siblings.
use crate::{EditList, EditOp, Mat4, Node, Quat, Symmetry, Transform, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

// Also fits canonical output. At most 256 records (IDs ≤64 bytes), with
// ≤17 scalar slots each, plus four per extra sweep knot. Every span spends
// at least one of the 512 primitive slots. JSON f64s fit within 25 bytes.
pub const MAX_JSON_BYTES: usize = 256 * 1024;
const MAX_PARTS: usize = 256;
const MAX_PRIMITIVES: usize = 512;
const MAX_GROUP_DEPTH: usize = 8;
const WORLD_LIMIT: f64 = 12.0;
const MIN_SIZE: f64 = 0.001;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    version: u32,
    parts: Vec<Part>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Part {
    id: String,
    #[serde(default)]
    center: [f64; 3],
    /// Fixed parent axes, X then Y then Z, in degrees.
    #[serde(default)]
    rotate: [f64; 3],
    #[serde(default)]
    op: Operation,
    #[serde(default)]
    blend: f64,
    #[serde(default)]
    mirror: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    grid: Option<Grid>,
    #[serde(flatten)]
    shape: Shape,
}

/// Finite array in primitive-local coordinates. Repeated features share a
/// single evaluator and one set of parameters, including their spacing.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Grid {
    count: [u32; 3],
    pitch: [f64; 3],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Operation {
    #[default]
    Add,
    Cut,
    Intersect,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "lowercase", deny_unknown_fields)]
enum Shape {
    Sphere {
        radius: f64,
    },
    Ellipsoid {
        radii: [f64; 3],
    },
    Box {
        half: [f64; 3],
        #[serde(default)]
        round: f64,
    },
    Cylinder {
        radius: f64,
        half_height: f64,
    },
    Torus {
        major: f64,
        minor: f64,
    },
    Capsule {
        a: [f64; 3],
        b: [f64; 3],
        radius: f64,
    },
    Sweep {
        points: Vec<[f64; 4]>,
    },
    Group {
        parts: Vec<Part>,
    },
}

/// SSA- and renderer-independent input for an optimizer. Parts are in
/// preorder. Each reads a contiguous region of `values` and uses its parent
/// index to recover local coordinates and CSG order. No numerical field selects
/// the topology, even when a blend is zero or a sweep happens to be uniform.
#[derive(Debug, Serialize)]
pub struct ParameterLayout {
    pub version: u32,
    pub parts: Vec<PartLayout>,
    pub names: Vec<String>,
    pub values: Vec<f64>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct PartLayout {
    pub id: String,
    pub shape: &'static str,
    pub parent: Option<usize>,
    pub op: Operation,
    pub mirror: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grid_count: Option<[u32; 3]>,
    pub start: usize,
    pub count: usize,
}

// Reject deep inputs before Serde buffers a flattened tagged enum. Legal JSON
// for this grammar needs two containers per group plus the root and a sweep.
// Quoted delimiters cannot affect the nesting count, even in malformed input.
fn limit_nesting(json: &str) -> Result<(), String> {
    let (mut depth, mut quoted, mut escaped) = (0usize, false, false);
    for byte in json.bytes() {
        match byte {
            _ if escaped => escaped = false,
            b'\\' if quoted => escaped = true,
            b'"' => quoted = !quoted,
            _ if quoted => (),
            b'{' | b'[' => {
                depth += 1;
                if depth > MAX_GROUP_DEPTH * 2 + 5 {
                    return Err("Model JSON exceeds nesting limit".into());
                }
            }
            b'}' | b']' => depth = depth.saturating_sub(1),
            _ => (),
        }
    }
    Ok(())
}

impl Model {
    /// Factor an independently movable hard union out of the ordered CSG.
    /// The subtree keeps all of its internal operations. A later cut or blend
    /// at any ancestor would also act on the moved solid, so reject that path.
    pub fn split_union(&self, id: &str) -> Option<(Node, Option<Node>, Mat4)> {
        fn take(parts: &mut Vec<Part>, id: &str, parent: Mat4) -> Option<(Part, Mat4)> {
            for i in (0..parts.len()).rev() {
                let part = &mut parts[i];
                if part.op != Operation::Add || part.blend != 0.0 {
                    break;
                }
                if !part.mirror.is_empty() {
                    continue;
                }
                let pose = parent * part.pose().to_mat4();
                if part.id == id {
                    return Some((parts.remove(i), pose));
                }
                if let Shape::Group { parts: children } = &mut part.shape {
                    if let Some(result) = take(children, id, pose) {
                        if children.is_empty() {
                            parts.remove(i);
                        }
                        return Some(result);
                    }
                }
            }
            None
        }
        let mut rest = self.clone();
        let (mut part, pose) = take(&mut rest.parts, id, Mat4::IDENTITY)?;
        part.center = [0.; 3];
        part.rotate = [0.; 3];
        let local = Self {
            version: self.version,
            parts: vec![part],
        }
        .compile()
        .ok()?
        .to_node();
        let remaining = if rest.parts.is_empty() {
            None
        } else {
            Some(rest.compile().ok()?.to_node())
        };
        Some((local, remaining, pose))
    }

    /// World placement of an unmirrored part with an optional parent-space
    /// gizmo override. Uniform scale is about the part's own origin.
    pub fn part_pose(
        &self,
        id: &str,
        axis: usize,
        translation: Option<f64>,
        rotation: Option<f64>,
        scale: f64,
    ) -> Option<Mat4> {
        fn find<'a>(parts: &'a [Part], id: &str) -> Option<(Mat4, &'a Part)> {
            for part in parts {
                if !part.mirror.is_empty() {
                    continue;
                }
                if part.id == id {
                    return Some((Mat4::IDENTITY, part));
                }
                if let Shape::Group { parts } = &part.shape {
                    if let Some((parent, local)) = find(parts, id) {
                        return Some((part.pose().to_mat4() * parent, local));
                    }
                }
            }
            None
        }
        if axis >= 3 || !scale.is_finite() || scale <= 0. {
            return None;
        }
        let (parent, part) = find(&self.parts, id)?;
        let mut pose = part.pose();
        if let Some(v) = translation {
            pose.translation[axis] = v;
        }
        if let Some(v) = rotation {
            let mut r = part.rotate;
            r[axis] = v;
            pose.rotation = Part::rotation(r);
        }
        pose.scale = Vec3::splat(scale);
        pose.is_finite().then(|| parent * pose.to_mat4())
    }

    pub fn from_json(json: &str) -> Result<Self, String> {
        if json.len() > MAX_JSON_BYTES {
            return Err("Model JSON exceeds 256 KiB".into());
        }
        limit_nesting(json)?;
        let model: Self = serde_json::from_str(json).map_err(|e| e.to_string())?;
        model.compile()?;
        Ok(model)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("a model has only string keys and finite parameters")
    }

    /// The order matches the compiled list, including cuts and intersections.
    pub fn part_ids(&self) -> impl Iterator<Item = &str> {
        self.parts.iter().map(|p| p.id.as_str())
    }

    pub fn compile(&self) -> Result<EditList, String> {
        if self.version != 1 {
            return Err(format!("Unsupported model version {}", self.version));
        }
        let list = Builder::default().list(&self.parts, 0, 1, 0)?;
        for (id, edit) in self.part_ids().zip(list.edits()) {
            edit.node.validate().map_err(|e| format!("{id}: {e}"))?;
            let b = edit.aabb;
            if !b.is_finite()
                || b.is_empty()
                || b.min.min_element() < -WORLD_LIMIT
                || b.max.max_element() > WORLD_LIMIT
            {
                return Err(format!(
                    "{id}: empty bounds or outside ±{WORLD_LIMIT} world units"
                ));
            }
        }
        Ok(list)
    }

    /// Includes implicit defaults and binds reflected instances to their
    /// source parameters. Names survive reparenting and sibling reordering.
    pub fn layout(&self) -> ParameterLayout {
        let mut layout = ParameterLayout {
            version: self.version,
            parts: Vec::new(),
            names: Vec::new(),
            values: Vec::new(),
        };
        walk(&mut self.parts.clone(), &mut |part, parent| {
            let start = layout.values.len();
            let id = part.id.clone();
            let shape = part.fields(|key, vals| {
                for (i, &value) in vals.iter().enumerate() {
                    let name = if key == "points" {
                        format!("{id}.points.{}.{}", i / 4, i % 4)
                    } else if vals.len() == 1 {
                        format!("{id}.{key}")
                    } else {
                        format!("{id}.{key}.{i}")
                    };
                    layout.names.push(name);
                    layout.values.push(value);
                }
            });
            layout.parts.push(PartLayout {
                id,
                shape,
                parent,
                op: part.op,
                mirror: part.mirror.clone(),
                grid_count: part.grid.as_ref().map(|grid| grid.count),
                start,
                count: layout.values.len() - start,
            });
        });
        layout
    }

    pub fn layout_json(&self) -> String {
        serde_json::to_string(&self.layout()).expect("validated model layout")
    }

    pub fn parameters(&self) -> Vec<(String, f64)> {
        let layout = self.layout();
        layout.names.into_iter().zip(layout.values).collect()
    }

    /// Rebind in the exact order of `layout().values`, without comparing or
    /// allocating parameter names. Use `patch` across topology revisions.
    pub fn bind_values(&self, values: &[f64]) -> Result<Self, String> {
        if values.iter().any(|v| !v.is_finite()) {
            return Err("All model parameters must be finite".into());
        }
        let mut next = self.clone();
        let mut cursor = 0;
        walk(&mut next.parts, &mut |part, _| {
            part.fields(|_, dest| {
                let end = cursor + dest.len();
                if let Some(source) = values.get(cursor..end) {
                    dest.copy_from_slice(source);
                }
                cursor = end;
            });
        });
        if cursor != values.len() {
            return Err(format!(
                "Expected {cursor} parameters, got {}",
                values.len()
            ));
        }
        next.compile()?;
        Ok(next)
    }

    /// Atomic replacement. Validate the final shape, not intermediate edits.
    pub fn patch(&self, changes: &[(String, f64)]) -> Result<Self, String> {
        let mut pending = BTreeMap::new();
        for (name, value) in changes {
            if !value.is_finite() || pending.insert(name.as_str(), *value).is_some() {
                return Err(format!("Duplicate or non-finite parameter {name}"));
            }
        }
        let mut layout = self.layout();
        for (key, value) in layout.names.iter().zip(&mut layout.values) {
            if let Some(v) = pending.remove(key.as_str()) {
                *value = v;
            }
        }
        if let Some(name) = pending.keys().next() {
            return Err(format!("Unknown parameter {name}"));
        }
        self.bind_values(&layout.values)
    }

    /// Show a single solid or cutter in place, retaining ancestor poses.
    pub fn isolate(&self, id: &str) -> Result<Self, String> {
        fn select(parts: &mut Vec<Part>, id: &str) -> bool {
            parts.retain_mut(|p| {
                let found = p.id == id
                    || match &mut p.shape {
                        Shape::Group { parts } => select(parts, id),
                        _ => false,
                    };
                if found {
                    p.op = Operation::Add;
                    p.blend = 0.0;
                }
                found
            });
            !parts.is_empty()
        }
        let mut next = self.clone();
        if !select(&mut next.parts, id) {
            return Err(format!("Unknown part {id}"));
        }
        next.compile()?;
        Ok(next)
    }
}

fn walk(parts: &mut [Part], f: &mut impl FnMut(&mut Part, Option<usize>)) {
    fn recurse(
        parts: &mut [Part],
        f: &mut impl FnMut(&mut Part, Option<usize>),
        parent: Option<usize>,
        cursor: &mut usize,
    ) {
        for p in parts {
            let index = *cursor;
            *cursor += 1;
            f(p, parent);
            if let Shape::Group { parts } = &mut p.shape {
                recurse(parts, f, Some(index), cursor);
            }
        }
    }
    recurse(parts, f, None, &mut 0);
}

impl Part {
    fn rotation(angles: [f64; 3]) -> Quat {
        let [x, y, z] = angles.map(f64::to_radians);
        Quat::from_rotation_z(z) * Quat::from_rotation_y(y) * Quat::from_rotation_x(x)
    }

    fn pose(&self) -> Transform {
        Transform::from_trs(self.center.into(), Self::rotation(self.rotate), Vec3::ONE)
    }
    // One schema for both the dense export and the inverse mapping.
    fn fields(&mut self, mut f: impl FnMut(&str, &mut [f64])) -> &'static str {
        use std::slice::from_mut;
        f("center", &mut self.center);
        f("rotate", &mut self.rotate);
        f("blend", from_mut(&mut self.blend));
        if let Some(grid) = &mut self.grid {
            f("grid.pitch", &mut grid.pitch);
        }
        match &mut self.shape {
            Shape::Sphere { radius } => {
                f("radius", from_mut(radius));
                "sphere"
            }
            Shape::Ellipsoid { radii } => {
                f("radii", radii);
                "ellipsoid"
            }
            Shape::Box { half, round } => {
                f("half", half);
                f("round", from_mut(round));
                "box"
            }
            Shape::Cylinder {
                radius,
                half_height,
            } => {
                f("radius", from_mut(radius));
                f("half_height", from_mut(half_height));
                "cylinder"
            }
            Shape::Torus { major, minor } => {
                f("major", from_mut(major));
                f("minor", from_mut(minor));
                "torus"
            }
            Shape::Capsule { a, b, radius } => {
                f("a", a);
                f("b", b);
                f("radius", from_mut(radius));
                "capsule"
            }
            Shape::Sweep { points } => {
                f("points", points.as_flattened_mut());
                "sweep"
            }
            Shape::Group { .. } => "group",
        }
    }
}

#[derive(Default)]
struct Builder<'a> {
    ids: HashSet<&'a str>,
    primitives: usize,
}

impl<'a> Builder<'a> {
    fn list(
        &mut self,
        parts: &'a [Part],
        depth: usize,
        copies: usize,
        chain: usize,
    ) -> Result<EditList, String> {
        if depth > MAX_GROUP_DEPTH || chain > 64 {
            return Err("Too many nested groups or local CSG operations".into());
        }
        if parts.is_empty() || parts[0].op != Operation::Add {
            return Err("Each model or group must start with an additive part".into());
        }
        let mut list = EditList::default();
        for p in parts {
            let id = p.id.as_str();
            if id.is_empty()
                || id.len() > 64
                || !id
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
            {
                return Err("Part IDs require 1–64 letters, digits, underscores or hyphens".into());
            }
            if !self.ids.insert(id) {
                return Err(format!("Duplicate part ID {id}"));
            }
            if self.ids.len() > MAX_PARTS {
                return Err(format!("Model exceeds {MAX_PARTS} parts"));
            }
            let k = p.blend;
            if k != 0.0 && !(0.00001..=WORLD_LIMIT).contains(&k) {
                return Err(format!("{id}: invalid blend"));
            }
            let op = match (p.op, k == 0.0 || list.is_empty()) {
                (Operation::Add, true) => EditOp::Union,
                (Operation::Cut, true) => EditOp::Subtract,
                (Operation::Intersect, true) => EditOp::Intersect,
                (Operation::Add, false) => EditOp::SmoothUnion { k },
                (Operation::Cut, false) => EditOp::SmoothSubtract { k },
                (Operation::Intersect, false) => EditOp::SmoothIntersect { k },
            };
            let symmetry = reflections(&p.mirror).map_err(|e| format!("{id}: {e}"))?;
            let instances = copies * symmetry.reflections().count();
            if instances > MAX_PRIMITIVES {
                return Err("Too many mirrored instances".into());
            }
            let mut node = match &p.shape {
                Shape::Group { parts } => {
                    let child = self.list(parts, depth + 1, instances, chain + parts.len())?;
                    child.to_node()
                }
                shape => {
                    let node = solid(shape).map_err(|e| format!("{id}: {e}"))?;
                    self.primitives += instances * node.primitive_count();
                    if self.primitives > MAX_PRIMITIVES {
                        return Err(format!(
                            "Model exceeds {MAX_PRIMITIVES} expanded primitives"
                        ));
                    }
                    node
                }
            };
            if let Some(grid) = &p.grid {
                // Nearest-cell folding in Node::repeat is exact for centered
                // odd counts. Keep repeats finite and disallow nested arrays.
                if matches!(p.shape, Shape::Group { .. })
                    || grid.count.iter().any(|n| n % 2 == 0 || *n > 255)
                    || grid.count.iter().product::<u32>() > 65536
                    || !grid.pitch.iter().all(|v| (MIN_SIZE..=48.).contains(v))
                {
                    return Err(format!(
                        "{id}: expected a primitive grid with odd counts 1–255, up to 65536 cells and pitch 0.001–48"
                    ));
                }
                node = Node::repeat(grid.pitch.into(), grid.count, node);
            }
            if !p.rotate.iter().all(|x| x.abs() <= 36000.0) || !valid_point(p.center) {
                return Err(format!("{id}: invalid pose"));
            }
            if p.rotate != [0.0; 3] || p.center != [0.0; 3] {
                node = Node::transform(p.pose(), node);
            }
            if symmetry.enabled() {
                // A folded coordinate only reproduces a positive half-space.
                // Reflect the full solid instead, including crossing curves.
                node = Node::union(symmetry.reflections().map(|mask| {
                    let signs = symmetry.reflect_vector(Vec3::ONE, mask);
                    Node::scale(signs, node.clone())
                }));
            }
            list.push(op, node);
        }
        Ok(list)
    }
}

fn reflections(axes: &str) -> Result<Symmetry, &'static str> {
    let mut mask = 0;
    for axis in axes.bytes() {
        let bit = match axis {
            b'x' => 1,
            b'y' => 2,
            b'z' => 4,
            _ => return Err("Mirror axes must be x, y or z"),
        };
        if mask & bit != 0 {
            return Err("Duplicate mirror axis");
        }
        mask |= bit;
    }
    Symmetry::new(mask, Vec3::ZERO).ok_or("Invalid mirror")
}

fn valid_point(v: [f64; 3]) -> bool {
    v.iter().all(|x| x.abs() <= 2.0 * WORLD_LIMIT)
}

fn solid(shape: &Shape) -> Result<Node, &'static str> {
    let size = |v: f64| {
        if (MIN_SIZE..=2.0 * WORLD_LIMIT).contains(&v) {
            Ok(v)
        } else {
            Err("Size must be between 0.001 and 24")
        }
    };
    Ok(match *shape {
        Shape::Sphere { radius } => Node::sphere(size(radius)?),
        Shape::Ellipsoid { radii } => {
            // Keep min scale at one so picking retains a conservative step.
            let r = Vec3::from(radii);
            let base = size(r.min_element())?;
            size(r.max_element())?;
            Node::scale(r / base, Node::sphere(base))
        }
        Shape::Box { half, round } => {
            let h = Vec3::from(half);
            size(h.min_element())?;
            size(h.max_element())?;
            if !(0.0..=h.min_element()).contains(&round) {
                return Err("Rounding must be between zero and the shortest half extent");
            }
            Node::rounded_box(h, round)
        }
        Shape::Cylinder {
            radius,
            half_height,
        } => Node::cylinder(size(radius)?, size(half_height)?),
        Shape::Torus { major, minor } => Node::torus(size(major)?, size(minor)?),
        Shape::Capsule { a, b, radius } if valid_point(a) && valid_point(b) => {
            Node::capsule(a.into(), b.into(), size(radius)?)
        }
        Shape::Capsule { .. } => return Err("Invalid capsule endpoint"),
        Shape::Sweep { ref points } => {
            if !(2..=32).contains(&points.len()) {
                return Err("Sweep needs 2–32 [x,y,z,radius] points");
            }
            for &[x, y, z, r] in points {
                if !valid_point([x, y, z]) {
                    return Err("Invalid sweep endpoint");
                }
                size(r)?;
            }
            sweep(points)
        }
        Shape::Group { .. } => unreachable!("groups compile recursively"),
    })
}

// Piecewise-linear centerline. Equal-radius spans are exact. Approximate
// tapered spans with four midpoint-radius capsules and a larger endpoint cap.
fn sweep(points: &[[f64; 4]]) -> Node {
    let mut nodes = Vec::new();
    for pair in points.windows(2) {
        let [[x, y, z, r], [u, v, w, s]] = [pair[0], pair[1]];
        let (a, b) = (Vec3::new(x, y, z), Vec3::new(u, v, w));
        if r == s {
            nodes.push(Node::capsule(a, b, r));
        } else {
            for i in 0..4 {
                let t = f64::from(i) / 4.0;
                nodes.push(Node::capsule(
                    a.lerp(b, t),
                    a.lerp(b, t + 0.25),
                    r + (s - r) * (t + 0.125),
                ));
            }
            nodes.push(Node::translate(
                if r > s { a } else { b },
                Node::sphere(r.max(s)),
            ));
        }
    }
    Node::union(nodes)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROGRAM: &str = r#"{"version":1,"parts":[
        {"id":"body","shape":"ellipsoid","radii":[2,1,1]},
        {"id":"arm","shape":"group","center":[-3,0,0],"rotate":[0,0,90],"mirror":"x","parts":[
            {"id":"joint","shape":"box","half":[1,0.5,0.5],"round":0.1},
            {"id":"bore","shape":"cylinder","radius":0.25,"half_height":1,"op":"cut"}
        ]},
        {"id":"line","shape":"sweep","points":[[0,2,0,0.4],[2,2,0,0.2],[2,3,0,0.2]]}
    ]}"#;

    #[test]
    fn local_operations_and_parent_reflections() {
        let model = Model::from_json(PROGRAM).unwrap();
        let list = model.compile().unwrap();
        assert_eq!(
            model.part_ids().collect::<Vec<_>>(),
            ["body", "arm", "line"]
        );
        assert_eq!(list.len(), 3);
        assert!(list.eval(Vec3::ZERO) < 0.);
        for x in [-3., 3.] {
            assert!(list.eval(Vec3::new(x, 0., 0.)) > 0.);
            assert!(list.eval(Vec3::new(x, 0.7, 0.)) < 0.);
            assert!(list.eval(Vec3::new(x + 0.7, 0., 0.)) > 0.);
        }
        let bore = model.isolate("bore").unwrap().compile().unwrap();
        assert!(bore.eval(Vec3::new(3.75, 0., 0.)) < 0.);
        assert!(bore.eval(Vec3::new(-3., 0.4, 0.)) > 0.);
        assert!(model.isolate("missing").is_err());
        let tape = crate::compile(&list.to_node()).unwrap();
        for p in [Vec3::ZERO, Vec3::new(3.1, 0.3, 0.), Vec3::new(1.7, 2.2, 0.)] {
            assert!((list.eval(p) - tape.eval(p)).abs() < 1e-5);
        }
    }

    #[test]
    fn union_selection_preserves_nested_transforms_and_internal_cuts() {
        let model = Model::from_json(
            r#"{"version":1,"parts":[
          {"id":"base","shape":"sphere","radius":1},
          {"id":"mount","shape":"group","center":[3,0,0],"rotate":[0,0,90],"parts":[
            {"id":"knob","shape":"group","center":[1,0,0],"rotate":[0,90,0],"parts":[
              {"id":"body","shape":"box","half":[1,0.5,0.5]},
              {"id":"dish","shape":"sphere","radius":0.25,"op":"cut"}
            ]}
          ]}
        ]}"#,
        )
        .unwrap();
        let (solid, rest, pose) = model.split_union("knob").unwrap();
        let local = crate::compile(&solid).unwrap();
        let remaining = crate::compile(&rest.unwrap()).unwrap();
        let original = model.compile().unwrap();
        assert!(local.eval(Vec3::ZERO) > 0.);
        assert!(local.eval(Vec3::X * 0.6) < 0.);
        assert!(
            pose.transform_point3(Vec3::ZERO)
                .distance(Vec3::new(3., 1., 0.))
                < 1e-8
        );
        for p in [
            Vec3::ZERO,
            Vec3::new(3., 1., 0.),
            Vec3::new(3., 1., 0.6),
            Vec3::new(3., 1.8, 0.),
        ] {
            let d = remaining
                .eval(p)
                .min(local.eval(pose.inverse().transform_point3(p)));
            assert!((d - original.eval(p)).abs() < 1e-5);
        }
        let moved = model.part_pose("knob", 0, Some(2.), None, 2.).unwrap();
        assert!(
            moved
                .transform_point3(Vec3::ZERO)
                .distance(Vec3::new(3., 2., 0.))
                < 1e-8
        );
        assert!(moved.transform_vector3(Vec3::X).distance(-2. * Vec3::Z) < 1e-8);
        let rotated = model.part_pose("knob", 1, None, Some(0.), 1.).unwrap();
        assert!(rotated.transform_vector3(Vec3::X).distance(Vec3::Y) < 1e-8);
        assert!(model.split_union("body").is_none());
        assert!(model.split_union("dish").is_none());
        assert!(model.split_union("base").unwrap().1.is_some());
    }

    #[test]
    fn union_selection_rejects_mirrors_and_later_non_union_operations() {
        let mirrored = Model::from_json(PROGRAM).unwrap();
        assert!(mirrored.split_union("arm").is_none());
        assert!(mirrored.split_union("joint").is_none());
        for op in [r#""op":"cut""#, r#""op":"intersect""#, r#""blend":0.2"#] {
            let json = format!(
                r#"{{"version":1,"parts":[
                {{"id":"a","shape":"group","parts":[{{"id":"b","shape":"sphere","radius":1}}]}},
                {{"id":"c","shape":"sphere","radius":0.5,{op}}}
            ]}}"#
            );
            let m = Model::from_json(&json).unwrap();
            for id in ["a", "b", "c"] {
                assert!(m.split_union(id).is_none());
            }
        }
    }

    #[test]
    fn stable_parameter_layout_and_atomic_patches() {
        let m = Model::from_json(PROGRAM).unwrap();
        let saved = m.to_json();
        let p = m.parameters();
        assert_eq!(Model::from_json(&saved).unwrap().parameters(), p);
        assert_eq!(m.patch(&p).unwrap().to_json(), saved);
        let next = m
            .patch(&[
                ("line.points.1.3".into(), 0.4),
                ("arm.rotate.2".into(), 45.),
                ("body.center.0".into(), 1.),
                ("joint.half.0".into(), 0.08),
                ("joint.round".into(), 0.05),
            ])
            .unwrap()
            .parameters();
        assert!(p.iter().map(|x| &x.0).eq(next.iter().map(|x| &x.0)));
        assert!(next.contains(&("line.points.1.3".into(), 0.4)));
        assert!(next.contains(&("joint.half.0".into(), 0.08)));
        for (k, v) in [
            ("body.radius", 1.),
            ("joint.half.0", 0.01),
            ("body.radii.2", f64::NAN),
            ("arm.center.0", 15.),
        ] {
            assert!(
                m.patch(&[("line.points.1.3".into(), 1.), (k.into(), v)])
                    .is_err()
            );
        }
        assert!(
            m.patch(&[("joint.round".into(), 0.2), ("joint.round".into(), 0.1)])
                .is_err()
        );
        assert_eq!(m.to_json(), saved);
    }

    #[test]
    fn operations_compile_in_order() {
        let m = Model::from_json(
            r#"{"version":1,"parts":[
            {"id":"s","shape":"sphere","radius":1,"blend":0.4},
            {"id":"c","shape":"capsule","a":[-1,0,0],"b":[1,0,0],"radius":0.5,"blend":0.1},
            {"id":"t","shape":"torus","major":0.75,"minor":0.2,"op":"cut","blend":0.05},
            {"id":"top","shape":"box","half":[2,1,2],"center":[0,1,0],"op":"intersect"}
        ]}"#,
        )
        .unwrap();
        let list = m.compile().unwrap();
        assert_eq!(list.edits()[0].op, EditOp::Union);
        assert_eq!(list.edits()[1].op, EditOp::SmoothUnion { k: 0.1 });
        assert_eq!(list.edits()[2].op, EditOp::SmoothSubtract { k: 0.05 });
        assert_eq!(list.edits()[3].op, EditOp::Intersect);
        assert!(list.eval(Vec3::Y * 0.5) < 0.);
        assert!(list.eval(-Vec3::Y * 0.5) > 0.);
    }

    #[test]
    fn dense_buffer_round_trips_independently_of_lowering() {
        let m = Model::from_json(PROGRAM).unwrap();
        let before = m.layout();
        let mut values = before.values.clone();
        let slot = |name| before.names.iter().position(|k| k == name).unwrap();
        values[slot("line.points.0.3")] = 0.2; // collapse taper into a capsule
        values[slot("arm.blend")] = 0.15; // switch hard union to smooth union
        values[slot("arm.rotate.2")] = 0.0; // remove rotation
        let next = m.bind_values(&values).unwrap();
        let after = next.layout();
        assert_eq!(before.parts, after.parts);
        assert_eq!(before.names, after.names);
        assert_eq!(values, after.values);
        assert_eq!(
            m.bind_values(&before.values).unwrap().to_json(),
            m.to_json()
        );
        assert_eq!(
            next.parameters(),
            before
                .names
                .iter()
                .cloned()
                .zip(values.iter().copied())
                .collect::<Vec<_>>()
        );
        assert_eq!(before.parts[0].parent, None);
        assert_eq!(before.parts[2].parent, Some(1));
        assert_eq!(before.parts[3].parent, Some(1));
        assert_eq!(before.parts[4].parent, None);
        let mut cursor = 0;
        for part in &before.parts {
            assert_eq!(part.start, cursor);
            assert_eq!(before.names[part.start], format!("{}.center.0", part.id));
            cursor += part.count;
        }
        assert_eq!(cursor, values.len());
        let json: serde_json::Value = serde_json::from_str(&next.layout_json()).unwrap();
        assert_eq!(json["parts"][3]["op"], "cut");
        assert_eq!(json["parts"][4]["count"], 19);
        assert!(m.bind_values(&values[1..]).is_err());
        assert!(m.bind_values(&[0.; 1024]).is_err());
        for v in [f64::INFINITY, f64::NAN, -1.0, 100.] {
            values[slot("body.radii.0")] = v;
            assert!(m.bind_values(&values).is_err());
        }
    }

    #[test]
    fn full_budget_program_round_trips_after_default_expansion() {
        let mut model = Model::from_json(PROGRAM).unwrap();
        let mut line = model.parts.pop().unwrap();
        let v = -0.00010000000000000002;
        line.shape = Shape::Sweep {
            points: vec![[v, v, v, 0.10000000000000002]; 3],
        };
        line.center = [v; 3];
        line.rotate = [v; 3];
        model.parts = (0..MAX_PARTS)
            .map(|i| Part {
                id: format!("{i:064}"),
                ..line.clone()
            })
            .collect();
        let saved = model.to_json();
        assert!(saved.len() <= MAX_JSON_BYTES);
        let loaded = Model::from_json(&saved).unwrap();
        assert_eq!(loaded.to_json(), saved);
        assert!(
            model
                .patch(&[(format!("{:064}.points.1.3", 0), 0.2)])
                .is_err()
        );
        line.id = "extra".into();
        model.parts.push(line);
        assert!(Model::from_json(&model.to_json()).is_err());
    }

    #[test]
    fn array_uses_one_parameter_block_and_matches_the_tape() {
        let json = r#"{"version":1,"parts":[{"shape":"sphere","id":"dots","radius":0.04,"grid":{"count":[51,51,1],"pitch":[0.1,0.1,1]}}]}"#;
        let model = Model::from_json(json).unwrap();
        let layout = model.layout();
        assert_eq!(layout.parts[0].grid_count, Some([51, 51, 1]));
        assert_eq!(layout.values.len(), 11);
        let changed = model.patch(&[("dots.grid.pitch.0".into(), 0.12)]).unwrap();
        let node = changed.compile().unwrap().to_node();
        let tape = crate::compile(&node).unwrap();
        for x in [0., 0.06, 0.12, 3., 3.12] {
            let p = Vec3::X * x;
            assert!((node.eval(p) - tape.eval(p)).abs() < 1e-5);
            assert_eq!(node.eval(p) < 0., x == 0. || x == 0.12 || x == 3.);
        }
        assert!(Model::from_json(&json.replace("51,51", "50,51")).is_err());
        assert!(model.patch(&[("dots.radius".into(), 0.07)]).is_err());
    }

    #[test]
    fn malformed_or_oversized_models_are_rejected() {
        for bad in [
            PROGRAM.replace("joint", "arm"),
            PROGRAM.replace("joint", "a.b"),
            PROGRAM.replace("radii", "radius"),
            PROGRAM.replace("\"round\"", "\"rnd\""),
            PROGRAM.replace("\"x\"", "\"xx\""),
            PROGRAM.replace("0.25", "0"),
            PROGRAM.replace("0.25", "1e500"),
            PROGRAM.replace("0.25", "1e-90"),
            PROGRAM.replace("[2,1,1]", "[25,1,1]"),
            PROGRAM.replace("\"body\"", "\"body\",\"op\":\"cut\""),
            PROGRAM.replace("\"version\":1", "\"version\":2"),
            r#"{"version":1,"parts":[]}"#.to_owned(),
        ] {
            assert!(Model::from_json(&bad).is_err(), "{bad}");
        }
        let nested = |n, axes: &str| {
            let mut item = r#"{"id":"s","shape":"sphere","radius":1}"#.to_owned();
            for i in 0..n {
                item = format!(
                    r#"{{"id":"g{i}","shape":"group","mirror":"{axes}","parts":[{item}]}}"#
                );
            }
            format!(r#"{{"version":1,"parts":[{item}]}}"#)
        };
        assert!(Model::from_json(&nested(8, "")).is_ok());
        assert!(Model::from_json(&nested(9, "")).is_err());
        assert!(Model::from_json(&nested(90, "")).is_err());
        assert!(Model::from_json(&nested(4, "xyz")).is_err());
        assert!(Model::from_json(&" ".repeat(MAX_JSON_BYTES + 1)).is_err());
    }
}
