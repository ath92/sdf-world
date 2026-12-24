//! Ordered SDF edits: the product world representation.
//!
//! The game path does not evaluate the authoring CSG graph directly. It folds a
//! *list* of edits, in order, into one scalar field:
//!
//! ```text
//! world = edit[0] op[1] edit[1] op[2] edit[2] ... op[n-1] edit[n-1]
//! ```
//!
//! Two things make the list the right representation for the renderer:
//!
//! - every edit carries a conservative world AABB, so a brick only needs the
//!   edits whose boxes overlap it (the active list, PLAN §4.3); and
//! - edits are additive: adding, moving, or removing one touches only the bricks
//!   near its old and new boxes.
//!
//! [`EditList::eval`] is the f64 oracle for the list. It folds with the *same*
//! operator functions the tape uses ([`crate::ops`]), so a bake-value test can
//! compare a decoded atlas sample against `EditList::eval` at the same point and
//! get an answer that is independent of the tape compiler, the pruner, and the
//! renderer.
//!
//! [`EditList::from_node`] flattens an authoring graph into a list where that is
//! exact, and otherwise keeps the offending subtree as one edit. It never
//! approximates: a scene either flattens to an equal field or the unflattenable
//! part stays whole.

use crate::error::SceneError;
use crate::material::{
    MAX_MATERIALS, Material, MaterialBlend, MaterialError, MaterialId, smooth_union_weight,
};
use crate::math::{Aabb, Vec3};
use crate::ops::{smooth_max, smooth_min};
use crate::scene::{MAX_DEPTH, Node};

/// Stable identity of an edit inside its list.
pub type EditId = u32;

/// How an edit combines with the field accumulated so far.
///
/// This mirrors [`Node`]'s operators one-for-one. `Smooth*` variants carry their
/// own blend radius so a non-smooth edit cannot also carry a radius; the GPU
/// layout in PLAN §A.3 flattens this to `(kind: u8, blend: f32)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EditOp {
    Union,
    Subtract,
    Intersect,
    SmoothUnion { k: f64 },
    SmoothSubtract { k: f64 },
    SmoothIntersect { k: f64 },
}

impl EditOp {
    /// Magnitude of the new operand's contribution at a query point.
    /// Hard ties preserve the earlier operand, just like surface inspection.
    pub(crate) fn operand_weight(self, field: f64, d: f64) -> f64 {
        let sign = if self.is_subtract() { -1. } else { 1. };
        let delta = if matches!(self, EditOp::Union | EditOp::SmoothUnion { .. }) {
            field - d
        } else {
            sign * d - field
        };
        let k = self.blend();
        if k > 0. {
            (0.5 + 0.5 * delta / k).clamp(0., 1.)
        } else {
            f64::from(delta > 0.)
        }
    }

    /// Tag byte for a packed GPU edit record.
    pub fn kind(self) -> u8 {
        match self {
            Self::Union => 0,
            Self::Subtract => 1,
            Self::Intersect => 2,
            Self::SmoothUnion { .. } => 3,
            Self::SmoothSubtract { .. } => 4,
            Self::SmoothIntersect { .. } => 5,
        }
    }

    /// Blend radius, zero for the hard operators.
    pub fn blend(self) -> f64 {
        match self {
            Self::Union | Self::Subtract | Self::Intersect => 0.0,
            Self::SmoothUnion { k } | Self::SmoothSubtract { k } | Self::SmoothIntersect { k } => k,
        }
    }

    pub fn is_subtract(self) -> bool {
        matches!(self, Self::Subtract | Self::SmoothSubtract { .. })
    }

    /// One fold step: `acc` is the field so far, `d` is this edit's distance.
    ///
    /// This is the single definition of list semantics. The CPU oracle, the
    /// active-list bake, and (later) the WGSL evaluator must all reduce to it.
    pub fn fold(self, acc: f64, d: f64) -> f64 {
        match self {
            Self::Union => acc.min(d),
            Self::Subtract => acc.max(-d),
            Self::Intersect => acc.max(d),
            Self::SmoothUnion { k } => smooth_min(acc, d, k),
            Self::SmoothSubtract { k } => smooth_max(acc, -d, k),
            Self::SmoothIntersect { k } => smooth_max(acc, d, k),
        }
    }
}

/// One edit: an operator plus a world-space primitive or CSG subtree.
#[derive(Clone, Debug)]
pub struct Edit {
    pub id: EditId,
    pub op: EditOp,
    /// World-space subtree. Local CSG stays inside the edit, so the global list
    /// stays a sequence of operators rather than a deep graph.
    pub node: Node,
    /// Conservative world bounds of this edit's influence, blend radius already
    /// included (`Node::aabb` expands by the subtree's blend radius).
    pub aabb: Aabb,
    /// Optional material this edit contributes on a union. `None` inherits the
    /// material already accumulated by the fold.
    pub material: Option<MaterialId>,
}

impl Edit {
    pub fn new(op: EditOp, node: Node) -> Self {
        // `Node::aabb` already expands by the largest blend radius *inside* the
        // subtree; the operator's own radius is not in there, and a smooth
        // operator can pull a surface outward by up to its radius.
        let aabb = node.aabb().expand(op.blend());
        Self {
            id: 0,
            op,
            node,
            aabb,
            material: None,
        }
    }

    /// Whether the world-space AABB distance bounds the field from below
    /// outside the box. The GPU classifier uses this for its distance fast
    /// path; when false it must evaluate the tape interval every time.
    pub fn has_distance_bound(&self) -> bool {
        self.node.has_aabb_distance_bound()
    }

    /// Domain over which pruned geometry for this edit must remain value-exact.
    ///
    /// The bounds are already blend-expanded, so this is just the edit box; the
    /// margin a brick planner adds on top is its own pruning slack.
    pub fn domain(&self) -> Aabb {
        self.aabb
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum EditError {
    /// A subtree has no finite bounds. An edit whose field may be non-zero
    /// anywhere cannot be placed in an active list, so the list is rejected
    /// rather than silently clipped.
    UnboundedEdit {
        index: usize,
        op: EditOp,
    },
    /// The authoring graph is deeper than [`MAX_DEPTH`].
    TooDeep,
    /// The graph produced no editable geometry.
    Empty,
    Scene(SceneError),
}

impl std::fmt::Display for EditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnboundedEdit { index, op } => write!(
                f,
                "edit {index} ({op:?}) has infinite bounds; unbounded geometry cannot be an \
                 ordered edit. Intersect it with a finite shape first."
            ),
            Self::TooDeep => write!(f, "scene graph is deeper than {MAX_DEPTH}"),
            Self::Empty => write!(f, "scene has no editable geometry"),
            Self::Scene(e) => write!(f, "scene error: {e}"),
        }
    }
}

impl std::error::Error for EditError {}

/// An ordered edit list. Always starts with a `Union` edit, which is what gives
/// the empty world (`+∞`) a base to accumulate against.
#[derive(Clone, Debug, Default)]
pub struct EditList {
    edits: Vec<Edit>,
    // Determined from the final world-space nodes. The brick planner uses
    // this certificate repeatedly during ordered dominance folds.
    distance_bounds: Vec<bool>,
    /// Any mapped operand invalidates the immutable-base cache assumption.
    deformed_count: usize,
    /// Immutable material palette for this list.
    materials: Vec<Material>,
}

impl EditList {
    /// Start a list with its base edit.
    pub fn new(base: Node) -> Self {
        let mut list = Self::default();
        list.push(EditOp::Union, base);
        list
    }

    /// Append an edit and return its id.
    pub fn push(&mut self, op: EditOp, node: Node) -> EditId {
        self.push_with_material(op, node, None)
    }

    /// Append an edit with an optional palette material.
    ///
    /// The caller is responsible for adding the id through [`Self::add_material`]
    /// or reusing an existing entry. Lists with invalid ids are rejected when
    /// packed for the GPU.
    pub fn push_with_material(
        &mut self,
        op: EditOp,
        node: Node,
        material: Option<MaterialId>,
    ) -> EditId {
        let id = self.edits.len() as EditId;
        let mut edit = Edit::new(op, node);
        edit.id = id;
        edit.material = material;
        self.deformed_count += usize::from(edit.node.has_deformation());
        self.distance_bounds.push(edit.has_distance_bound());
        self.edits.push(edit);
        id
    }

    /// Add an immutable material to the list's palette.
    pub fn add_material(&mut self, material: Material) -> Result<MaterialId, MaterialError> {
        material.validate()?;
        if self.materials.len() >= MAX_MATERIALS {
            return Err(MaterialError::Full);
        }
        let id = self.materials.len() as MaterialId;
        self.materials.push(material);
        Ok(id)
    }

    /// The palette shared by this list's edits.
    pub fn materials(&self) -> &[Material] {
        &self.materials
    }

    /// Replace the palette. Used by the revision session when it owns the
    /// scene-level material table.
    pub(crate) fn set_materials(&mut self, materials: Vec<Material>) {
        self.materials = materials;
    }

    /// True when at least one edit introduces an explicit material.
    pub fn has_explicit_materials(&self) -> bool {
        self.edits.iter().any(|edit| edit.material.is_some())
    }

    /// Remove every edit material and clear the palette, keeping geometry.
    /// Used by the browser's `perf_no_materials` comparison mode.
    pub fn clear_materials(&mut self) {
        self.materials.clear();
        for edit in &mut self.edits {
            edit.material = None;
        }
    }

    /// Validate every edit's material id against the palette.
    pub fn validate_materials(&self) -> Result<(), MaterialError> {
        for edit in &self.edits {
            if let Some(id) = edit.material {
                if self.materials.get(id as usize).is_none() {
                    return Err(MaterialError::Unknown(id));
                }
            }
        }
        Ok(())
    }

    pub fn edits(&self) -> &[Edit] {
        &self.edits
    }

    /// Replace one edit's node in place, updating cached bounds and
    /// deformation flags. Used when a transport worker rebuilds wrappers.
    pub fn replace_node(&mut self, index: usize, node: Node) {
        let edit = &mut self.edits[index];
        self.deformed_count -= usize::from(edit.node.has_deformation());
        self.deformed_count += usize::from(node.has_deformation());
        edit.aabb = node.aabb().expand(edit.op.blend());
        edit.node = node;
        self.distance_bounds[index] = edit.has_distance_bound();
    }

    pub fn has_deformation(&self) -> bool {
        self.deformed_count != 0
    }

    pub(crate) fn has_distance_bound(&self, index: usize) -> bool {
        self.distance_bounds[index]
    }

    pub fn len(&self) -> usize {
        self.edits.len()
    }

    pub fn is_empty(&self) -> bool {
        self.edits.is_empty()
    }

    /// Conservative bounds of everything the list can make non-empty.
    pub fn aabb(&self) -> Aabb {
        self.edits
            .iter()
            .fold(Aabb::empty(), |acc, edit| acc.union(&edit.aabb))
    }

    /// Largest blend radius in the list.
    ///
    /// Smooth selection needs it: the blend can be live up to `k` away from a
    /// shape, so the active-list query for smooth edits is `k` wider.
    pub fn max_blend_radius(&self) -> f64 {
        self.edits
            .iter()
            .map(|edit| edit.op.blend())
            .fold(0.0, f64::max)
    }

    /// Number of edits with a finite box, i.e. the active-list candidates.
    pub fn finite_edits(&self) -> usize {
        self.edits
            .iter()
            .filter(|edit| edit.aabb.is_finite())
            .count()
    }

    /// The world distance at `p`: the oracle for the whole list.
    pub fn eval(&self, p: Vec3) -> f64 {
        let mut acc = f64::INFINITY;
        for edit in &self.edits {
            acc = edit.op.fold(acc, edit.node.eval(p));
        }
        acc
    }

    /// The material accumulator at `p`: the oracle for the material fold.
    ///
    /// It follows the same ordered operators as [`Self::eval`]. Hard unions
    /// replace the material where the edit's surface wins; smooth unions blend
    /// with the field-difference weight; subtract and intersect leave material
    /// unchanged. An edit without a material inherits the accumulated one.
    pub fn eval_material(&self, p: Vec3) -> MaterialBlend {
        let mut acc = f64::INFINITY;
        let mut state = MaterialBlend::default();
        for edit in &self.edits {
            let d = edit.node.eval(p);
            let material = edit
                .material
                .and_then(|id| self.materials.get(id as usize).copied());
            match edit.op {
                EditOp::Union => {
                    if d < acc {
                        if let Some(material) = material {
                            state.replace(&material);
                        }
                    }
                    acc = acc.min(d);
                }
                EditOp::SmoothUnion { k } => {
                    if let Some(material) = material {
                        let w = smooth_union_weight(acc, d, k);
                        state.blend(&material, w);
                    }
                    acc = smooth_min(acc, d, k);
                }
                EditOp::Subtract => acc = acc.max(-d),
                EditOp::SmoothSubtract { k } => acc = smooth_max(acc, -d, k),
                EditOp::Intersect => acc = acc.max(d),
                EditOp::SmoothIntersect { k } => acc = smooth_max(acc, d, k),
            }
        }
        state
    }

    /// The palette material contributing most strongly at a picked surface.
    /// Use the material fold's weights so a new solid can borrow a material
    /// from a smooth seam without adding a new palette entry for every dab.
    pub fn dominant_material_at(&self, p: Vec3) -> Option<Material> {
        if self.materials.is_empty() {
            return None;
        }
        let mut acc = f64::INFINITY;
        let mut weights = vec![0.0; self.materials.len()];
        for edit in &self.edits {
            let d = edit.node.eval(p);
            if let Some(id) = edit.material.filter(|&id| (id as usize) < weights.len()) {
                let weight = match edit.op {
                    EditOp::Union if d < acc => 1.0,
                    EditOp::SmoothUnion { k } => smooth_union_weight(acc, d, k),
                    _ => 0.0,
                };
                if weight > 0.0 {
                    for previous in &mut weights {
                        *previous *= 1.0 - weight;
                    }
                    weights[id as usize] += weight;
                }
            }
            acc = edit.op.fold(acc, d);
        }
        weights
            .into_iter()
            .zip(self.materials.iter().copied())
            .filter(|(weight, _)| *weight > 0.0)
            .max_by(|(a, _), (b, _)| a.total_cmp(b))
            .map(|(_, material)| material)
    }

    /// Fold the list back into an authoring graph.
    ///
    /// Plain unions are batched into one n-ary node to keep the graph shallow.
    /// Smooth operators chain pairwise, exactly as they fold, so the result is
    /// equal to [`Self::eval`] everywhere. Depth grows with the number of
    /// smooth edits; use [`Self::eval`] when a scene has thousands of them.
    pub fn to_node(&self) -> Node {
        assert!(
            !self.edits.is_empty(),
            "an empty edit list has no field; start it with EditList::new"
        );
        let mut acc: Option<Node> = None;
        let mut pending: Vec<Node> = Vec::new();

        for edit in &self.edits {
            match edit.op {
                EditOp::Union => pending.push(edit.node.clone()),
                op => {
                    acc = Some(flush_unions(acc, &mut pending));
                    let left = acc.take().expect("a list starts with an edit");
                    acc = Some(match op {
                        EditOp::Subtract => Node::difference(left, edit.node.clone()),
                        EditOp::Intersect => Node::intersection(vec![left, edit.node.clone()]),
                        EditOp::SmoothUnion { k } => Node::smooth_union(left, edit.node.clone(), k),
                        EditOp::SmoothSubtract { k } => {
                            Node::smooth_difference(left, edit.node.clone(), k)
                        }
                        EditOp::SmoothIntersect { k } => {
                            Node::smooth_intersection(left, edit.node.clone(), k)
                        }
                        EditOp::Union => unreachable!("handled above"),
                    });
                }
            }
        }
        flush_unions(acc, &mut pending)
    }

    /// Flatten an authoring graph into an ordered list.
    ///
    /// The decomposition follows the operator spine: a union of unions flattens
    /// completely, a top-level difference becomes `base, subtract`, and so on.
    /// Anything that cannot be decomposed without changing the field — a
    /// difference nested inside a union, or any smooth operator below the top
    /// level — is kept as a single subtree edit, which is exact but opaque to
    /// per-edit culling.
    pub fn from_node(node: &Node) -> Result<Self, EditError> {
        let mut list = Self::default();
        list.flatten(node, Slot::Base, 0)?;
        if list.edits.is_empty() {
            return Err(EditError::Empty);
        }
        list.deformed_count = list
            .edits
            .iter()
            .filter(|e| e.node.has_deformation())
            .count();
        list.distance_bounds = list.edits.iter().map(Edit::has_distance_bound).collect();
        Ok(list)
    }

    fn flatten(&mut self, node: &Node, slot: Slot, depth: usize) -> Result<(), EditError> {
        if depth > MAX_DEPTH {
            return Err(EditError::TooDeep);
        }
        match node {
            // Wrapping after the fact keeps nested transforms nested, so the
            // flattened field stays bit-comparable with the original tree.
            Node::Transform { transform, child } => {
                let start = self.edits.len();
                self.flatten(child, slot, depth + 1)?;
                for edit in &mut self.edits[start..] {
                    edit.node = Node::transform(*transform, edit.node.clone());
                    edit.aabb = edit.node.aabb();
                }
                Ok(())
            }
            Node::Union(children) => match slot {
                // `min` is associative, so unions always decompose; `max` with a
                // complement distributes too, which is what makes `a - (b ∪ c)`
                // equal to `((a - b) - c)`.
                Slot::Base | Slot::Op(EditOp::Union) => {
                    for (index, child) in children.iter().enumerate() {
                        // Only the first child starts the list; the rest are
                        // unions onto an existing field, so a nested difference
                        // must stay whole rather than becoming a new base.
                        let child_slot = if index == 0 {
                            slot
                        } else {
                            match slot {
                                Slot::Base => Slot::Op(EditOp::Union),
                                other => other,
                            }
                        };
                        self.flatten(child, child_slot, depth + 1)?;
                    }
                    Ok(())
                }
                Slot::Op(EditOp::Intersect) | Slot::Op(EditOp::Subtract) => {
                    for child in children {
                        self.flatten(child, slot, depth + 1)?;
                    }
                    Ok(())
                }
                // Smooth blends do not distribute, so the union stays whole.
                Slot::Op(op) => self.emit(node, op, depth),
            },
            Node::Intersection(children) => match slot {
                Slot::Base | Slot::Op(EditOp::Intersect) => {
                    let mut iter = children.iter();
                    if let Some(first) = iter.next() {
                        self.flatten(first, slot, depth + 1)?;
                    }
                    for child in iter {
                        self.flatten(child, Slot::Op(EditOp::Intersect), depth + 1)?;
                    }
                    Ok(())
                }
                Slot::Op(op) => self.emit(node, op, depth),
            },
            Node::Difference { a, b } => match slot {
                Slot::Base => {
                    self.flatten(a, Slot::Base, depth + 1)?;
                    self.flatten(b, Slot::Op(EditOp::Subtract), depth + 1)
                }
                Slot::Op(op) => self.emit(node, op, depth),
            },
            Node::SmoothUnion { a, b, k } => match slot {
                Slot::Base => {
                    self.flatten(a, Slot::Base, depth + 1)?;
                    self.flatten(b, Slot::Op(EditOp::SmoothUnion { k: *k }), depth + 1)
                }
                Slot::Op(op) => self.emit(node, op, depth),
            },
            Node::SmoothIntersection { a, b, k } => match slot {
                Slot::Base => {
                    self.flatten(a, Slot::Base, depth + 1)?;
                    self.flatten(b, Slot::Op(EditOp::SmoothIntersect { k: *k }), depth + 1)
                }
                Slot::Op(op) => self.emit(node, op, depth),
            },
            Node::SmoothDifference { a, b, k } => match slot {
                Slot::Base => {
                    self.flatten(a, Slot::Base, depth + 1)?;
                    self.flatten(b, Slot::Op(EditOp::SmoothSubtract { k: *k }), depth + 1)
                }
                Slot::Op(op) => self.emit(node, op, depth),
            },
            leaf => match slot {
                Slot::Base => self.emit(leaf, EditOp::Union, depth),
                Slot::Op(op) => self.emit(leaf, op, depth),
            },
        }
    }

    fn emit(&mut self, node: &Node, op: EditOp, depth: usize) -> Result<(), EditError> {
        if depth > MAX_DEPTH {
            return Err(EditError::TooDeep);
        }
        // `Node::aabb` expands by the largest blend radius inside the subtree;
        // the operator's own radius is not in there.
        let mut aabb = node.aabb().expand(op.blend());
        if !aabb.is_finite() {
            // A cut or an intersection by unbounded geometry cannot reach
            // outside what the list has already produced, so the accumulated
            // bounds are a sound clip. A union could reach anywhere, so it is
            // rejected instead of clipped.
            let floor = self.aabb();
            match op {
                EditOp::Subtract
                | EditOp::Intersect
                | EditOp::SmoothSubtract { .. }
                | EditOp::SmoothIntersect { .. } => {
                    if !floor.is_finite() {
                        return Err(EditError::UnboundedEdit {
                            index: self.edits.len(),
                            op,
                        });
                    }
                    aabb = floor.expand(op.blend());
                }
                _ => {
                    return Err(EditError::UnboundedEdit {
                        index: self.edits.len(),
                        op,
                    });
                }
            }
        }
        let id = self.edits.len() as EditId;
        self.edits.push(Edit {
            id,
            op,
            node: node.clone(),
            aabb,
            material: None,
        });
        Ok(())
    }

    /// Stable fingerprint of the list's structure, for generator determinism
    /// tests. Hashes operators, blend radii, and bounds; not the geometry itself.
    pub fn fingerprint(&self) -> u64 {
        let mut hash = 0xcbf29ce484222325u64;
        let mut eat = |bytes: &[u8]| {
            for byte in bytes {
                hash ^= u64::from(*byte);
                hash = hash.wrapping_mul(0x100000001b3);
            }
        };
        eat(&(self.edits.len() as u64).to_le_bytes());
        eat(&(self.materials.len() as u64).to_le_bytes());
        for material in &self.materials {
            eat(&material.albedo);
            eat(&material.metalness.to_bits().to_le_bytes());
            eat(&material.roughness.to_bits().to_le_bytes());
            eat(&material.opacity.to_bits().to_le_bytes());
        }
        for edit in &self.edits {
            eat(&[edit.op.kind()]);
            eat(&edit.op.blend().to_bits().to_le_bytes());
            eat(&edit.material.unwrap_or(u16::MAX).to_le_bytes());
            for value in [
                edit.aabb.min.x,
                edit.aabb.min.y,
                edit.aabb.min.z,
                edit.aabb.max.x,
                edit.aabb.max.y,
                edit.aabb.max.z,
            ] {
                eat(&value.to_bits().to_le_bytes());
            }
        }
        hash
    }
}

/// Which operator a subtree contributes to.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Slot {
    /// The list's first contribution: emitted as a `Union`.
    Base,
    Op(EditOp),
}

fn flush_unions(acc: Option<Node>, pending: &mut Vec<Node>) -> Node {
    let mut merged: Vec<Node> = Vec::with_capacity(pending.len() + 1);
    if let Some(acc) = acc {
        merged.push(acc);
    }
    merged.append(pending);
    match merged.len() {
        0 => unreachable!("flush_unions needs at least one node"),
        1 => merged.pop().expect("length checked"),
        _ => Node::union(merged),
    }
}
