//! Factor the single path from a selected subtree to the root. All siblings
//! remain static, including any blends, arrays and reflections inside them.
use super::*;

pub struct ModelSelection {
    pub solid: Node,
    pub poses: Vec<Mat4>,
    pub rest: Option<Node>,
    pub mask: SelectionMask,
}

/// The scene is rest ∪ dynamic. The variants describe the dynamic term
/// with M the moving operand and B the stationary mask.
pub enum SelectionMask {
    None,            // M
    Intersect(Node), // M ∩ B
    Exclude(Node),   // M - B
    Carve(Node),     // B - M
    Smooth {
        op: EditOp,
        stationary: Node,
        moving_first: bool,
        // Scale edits multiply the selected part's own blend radius.
        scales: bool,
    },
}

impl ModelSelection {
    /// Brush dabs follow the entire model, outside every part transform and
    /// mirror. A mask that cannot represent the suffix needs ordered replay.
    pub fn with_world_edits(mut self, edits: &[crate::Edit]) -> Option<Self> {
        for edit in edits {
            self.apply_static(edit.op, edit.node.clone(), true, false)?;
        }
        Some(self)
    }

    fn transform(&mut self, pose: Transform) {
        self.rest = self.rest.take().map(|n| Node::transform(pose, n));
        match &mut self.mask {
            SelectionMask::None => (),
            SelectionMask::Intersect(n)
            | SelectionMask::Exclude(n)
            | SelectionMask::Carve(n)
            | SelectionMask::Smooth { stationary: n, .. } => {
                *n = Node::transform(pose, n.clone());
            }
        }
    }

    fn add(&mut self, node: Node) {
        match &mut self.rest {
            None => self.rest = Some(node),
            Some(Node::Union(nodes)) => nodes.push(node),
            Some(_) => self.rest = Some(Node::union([self.rest.take().unwrap(), node])),
        }
    }

    // A single smooth operation consumes the moving solid directly. A
    // preceding mask or union would need a separate ordered evaluation step.
    fn apply_static(
        &mut self,
        op: EditOp,
        stationary: Node,
        moving_first: bool,
        scales: bool,
    ) -> Option<()> {
        match op {
            EditOp::Union => self.add(stationary),
            _ if matches!(self.mask, SelectionMask::Smooth { .. }) => return None,
            EditOp::Subtract if !moving_first => self.subtract_from(stationary),
            EditOp::Subtract => self.constrain(stationary, true),
            EditOp::Intersect => self.constrain(stationary, false),
            EditOp::SmoothUnion { .. }
            | EditOp::SmoothSubtract { .. }
            | EditOp::SmoothIntersect { .. }
                if self.rest.is_none() && matches!(self.mask, SelectionMask::None) =>
            {
                self.mask = SelectionMask::Smooth {
                    op,
                    stationary,
                    moving_first,
                    scales,
                };
            }
            _ => return None,
        }
        Some(())
    }

    // Distribute intersection with a fixed set (or its complement) over
    // both branches. A complement is always represented by a bounded solid.
    fn constrain(&mut self, node: Node, cut: bool) {
        use SelectionMask::*;
        let apply = |n| {
            if cut {
                Node::difference(n, node.clone())
            } else {
                Node::intersection([n, node.clone()])
            }
        };
        self.rest = self.rest.take().map(apply);
        self.mask = match std::mem::replace(&mut self.mask, None) {
            None if cut => Exclude(node),
            None => Intersect(node),
            Intersect(b) => Intersect(apply(b)),
            Carve(b) => Carve(apply(b)),
            Exclude(b) if cut => Exclude(Node::union([b, node])),
            Exclude(b) => Intersect(Node::difference(node, b)),
            Smooth { .. } => unreachable!("ordered blend cannot distribute"),
        };
    }

    // A group containing the selection is itself subtracted from a prefix.
    // For P = prefix - rest, P - (B ∩ X) = (P - B) ∪ (P - X).
    fn subtract_from(&mut self, prefix: Node) {
        use SelectionMask::*;
        let p = match self.rest.take() {
            Some(a) => Node::difference(prefix, a),
            Option::None => prefix,
        };
        let old = std::mem::replace(&mut self.mask, None);
        let inverted = matches!(old, Carve(_));
        self.rest = match old {
            None => Option::None,
            Exclude(b) => Some(Node::intersection([p.clone(), b])),
            Intersect(b) | Carve(b) => Some(Node::difference(p.clone(), b)),
            Smooth { .. } => unreachable!("ordered blend cannot distribute"),
        };
        self.mask = if inverted { Intersect(p) } else { Carve(p) };
    }
}

impl Part {
    // Drop exactly this node's placement and copies. Internal reflections
    // are part of the selected solid and must still be baked.
    pub(super) fn local_solid(&self) -> Option<Node> {
        let mut local = self.clone();
        local.op = Operation::Add;
        local.center = [0.; 3];
        local.rotate = [0.; 3];
        local.mirror.clear();
        Builder::default()
            .list(&[local], 0, 1, 0)
            .ok()
            .map(|list| list.to_node())
    }
}

impl Model {
    /// Each frame maps the selected part's parent coordinates to the world.
    /// Reflect after placement in the parent, including at every ancestor.
    pub(super) fn frames(&self, id: &str) -> Option<(&Part, Vec<Mat4>)> {
        fn find<'a>(parts: &'a [Part], id: &str) -> Option<(&'a Part, Vec<Mat4>)> {
            for part in parts {
                let (selected, child) = if part.id == id {
                    (part, vec![Mat4::IDENTITY])
                } else if let Shape::Group { parts } = &part.shape {
                    let Some((selected, mut child)) = find(parts, id) else {
                        continue;
                    };
                    let pose = part.pose().to_mat4();
                    for c in &mut child {
                        *c = pose * *c;
                    }
                    (selected, child)
                } else {
                    continue;
                };
                if part.mirror.is_empty() {
                    return Some((selected, child));
                }
                let symmetry = reflections(&part.mirror).ok()?;
                let mut copies = Vec::new();
                for mask in symmetry.reflections() {
                    let r = Mat4::from_scale(symmetry.reflect_vector(Vec3::ONE, mask));
                    copies.extend(child.iter().map(|&p| r * p));
                }
                return Some((selected, copies));
            }
            None
        }
        find(&self.parts, id)
    }

    pub fn part_poses(
        &self,
        id: &str,
        axis: usize,
        translation: Option<f64>,
        rotation: Option<f64>,
        scale: f64,
    ) -> Option<Vec<Mat4>> {
        if axis >= 3 || !scale.is_finite() || scale <= 0. {
            return None;
        }
        let (part, mut frames) = self.frames(id)?;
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
        if !pose.is_finite() {
            return None;
        }
        let local = pose.to_mat4();
        for f in &mut frames {
            *f *= local;
        }
        Some(frames)
    }

    /// Keep a stable order for hit attribution, controls and preview poses.
    pub fn part_handles(&self, id: &str) -> Option<Vec<(crate::Aabb, Mat4)>> {
        let (part, frames) = self.frames(id)?;
        let bounds = part.local_solid()?.aabb();
        let pose = part.pose().to_mat4();
        Some(
            frames
                .into_iter()
                .map(|frame| (bounds.transform(&(frame * pose)), frame))
                .collect(),
        )
    }

    pub fn hit_instance(&self, id: &str, point: Vec3) -> Option<usize> {
        let (part, frames) = self.frames(id)?;
        if frames.len() == 1 {
            return Some(0);
        }
        let solid = part.local_solid()?;
        let pose = part.pose().to_mat4();
        frames
            .iter()
            .map(|frame| solid.eval((*frame * pose).inverse().transform_point3(point)))
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }

    pub fn split_selection(&self, id: &str) -> Option<ModelSelection> {
        fn contains(p: &Part, id: &str) -> bool {
            p.id == id
                || matches!(&p.shape, Shape::Group { parts } if parts.iter().any(|c| contains(c,id)))
        }
        fn split(parts: &[Part], id: &str) -> Option<ModelSelection> {
            let i = parts.iter().position(|p| contains(p, id))?;
            let part = &parts[i];
            let mut result = if part.id == id {
                ModelSelection {
                    solid: part.local_solid()?,
                    poses: Vec::new(),
                    rest: None,
                    mask: SelectionMask::None,
                }
            } else {
                let Shape::Group { parts } = &part.shape else {
                    return None;
                };
                // A sculpted ancestor must be evaluated after its children.
                if !part.sculpt.is_empty() {
                    return None;
                }
                let mut child = split(parts, id)?;
                child.transform(part.pose());
                if !part.mirror.is_empty() {
                    // Reflecting (rest ∪ moving) distributes over union.
                    // An internal mask has to stay scoped to its own branch.
                    if !matches!(child.mask, SelectionMask::None) {
                        return None;
                    }
                    let symmetry = reflections(&part.mirror).ok()?;
                    child.rest = child.rest.take().map(|rest| {
                        Node::union(symmetry.reflections().map(|m| {
                            Node::scale(symmetry.reflect_vector(Vec3::ONE, m), rest.clone())
                        }))
                    });
                }
                child
            };
            let list = Builder::default().list(parts, 0, 1, 0).ok()?;
            if i > 0 {
                let mut prefix = EditList::default();
                for edit in &list.edits()[..i] {
                    prefix.push(edit.op, edit.node.clone());
                }
                result.apply_static(list.edits()[i].op, prefix.to_node(), false, part.id == id)?;
            }
            for edit in &list.edits()[i + 1..] {
                result.apply_static(edit.op, edit.node.clone(), true, false)?;
            }
            Some(result)
        }
        let mut selection = split(&self.parts, id)?;
        selection.poses = self.part_poses(id, 0, None, None, 1.)?;
        Some(selection)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare(model: &Model, id: &str, x: f64) {
        let selection = model.split_selection(id).unwrap();
        let candidate = model
            .patch(&[
                (format!("{id}.center.0"), x),
                (format!("{id}.rotate.1"), 27.),
            ])
            .unwrap();
        let expected = candidate.compile().unwrap();
        let inverses: Vec<_> = candidate
            .part_poses(id, 0, None, None, 1.)
            .unwrap()
            .into_iter()
            .map(|p| p.inverse())
            .collect();
        for i in -12..=12 {
            for j in -8..=8 {
                for k in -4..=4 {
                    let p = Vec3::new(i as f64 * 0.19, j as f64 * 0.22, k as f64 * 0.28);
                    let m = inverses
                        .iter()
                        .map(|inv| selection.solid.eval(inv.transform_point3(p)))
                        .fold(f64::INFINITY, f64::min);
                    let live = match &selection.mask {
                        SelectionMask::None => m,
                        SelectionMask::Intersect(b) => m.max(b.eval(p)),
                        SelectionMask::Exclude(b) => m.max(-b.eval(p)),
                        SelectionMask::Carve(b) => (-m).max(b.eval(p)),
                        SelectionMask::Smooth {
                            op,
                            stationary,
                            moving_first,
                            ..
                        } => {
                            let b = stationary.eval(p);
                            if *moving_first {
                                op.fold(m, b)
                            } else {
                                op.fold(b, m)
                            }
                        }
                    };
                    let d = selection
                        .rest
                        .as_ref()
                        .map_or(live, |a| live.min(a.eval(p)));
                    assert!(
                        (d - expected.eval(p)).abs() < 1e-8,
                        "{id} at {p:?}: {d} vs {}",
                        expected.eval(p)
                    );
                }
            }
        }
    }

    #[test]
    fn factored_fields_match_ordered_csg_after_motion_and_nested_inversion() {
        let m = Model::from_json(
            r#"{"version":1,"parts":[
          {"id":"base","shape":"box","half":[1.9,1,1]},
          {"id":"tool","shape":"group","op":"cut","center":[0.2,0,0],"rotate":[0,0,23],"parts":[
            {"id":"a","shape":"box","half":[0.6,1,1]},
            {"id":"b","shape":"sphere","radius":0.55,"center":[0.7,0,0]},
            {"id":"c","shape":"cylinder","radius":0.32,"half_height":1.2,"op":"cut"},
            {"id":"d","shape":"sphere","radius":1,"op":"intersect"},
            {"id":"e","shape":"sphere","radius":0.45,"center":[-0.7,0,0]}
          ]},
          {"id":"tab","shape":"sphere","radius":0.22},
          {"id":"bore","shape":"sphere","radius":0.13,"op":"cut"}
        ]}"#,
        )
        .unwrap();
        for id in ["base", "tool", "a", "b", "c", "d", "e", "tab", "bore"] {
            compare(&m, id, -0.39);
        }
    }

    #[test]
    fn cut_after_a_dynamic_blend_still_requires_ordered_evaluation() {
        let m = Model::from_json(
            r#"{"version":1,"parts":[
            {"id":"box","shape":"box","half":[1,1,1]},
            {"id":"smooth","shape":"sphere","radius":0.4,"blend":0.2},
            {"id":"mirrored","shape":"sphere","radius":0.3,"mirror":"x","op":"cut"},
            {"id":"plain","shape":"sphere","radius":0.6,"op":"cut"}
        ]}"#,
        )
        .unwrap();
        for id in ["box", "smooth", "missing"] {
            assert!(m.split_selection(id).is_none());
        }
        compare(&m, "mirrored", 0.12);
        compare(&m, "plain", 0.2);
    }

    #[test]
    fn reflections_compose_in_parent_space_before_the_boolean() {
        let m = Model::from_json(r#"{"version":1,"parts":[
          {"id":"base","shape":"sphere","radius":2},
          {"id":"tools","shape":"group","center":[0.6,0,0],"rotate":[0,0,35],"mirror":"x","op":"cut","parts":[
            {"id":"a","shape":"box","half":[0.4,0.2,0.3],"center":[0.4,0.2,0],"mirror":"yz"},
            {"id":"b","shape":"sphere","radius":0.3,"center":[-0.1,0,0]}
          ]}]}"#).unwrap();
        assert_eq!(m.split_selection("a").unwrap().poses.len(), 8);
        for id in ["a", "b", "tools"] {
            compare(&m, id, -0.23);
        }
        let poses = m.part_poses("a", 0, Some(0.7), Some(25.), 1.4).unwrap();
        assert_eq!(poses.len(), 8);
        assert!(poses[0].transform_point3(Vec3::ZERO).x > 0.);
        assert!(poses[4].transform_point3(Vec3::ZERO).x < 0.);
        assert!(poses[0].determinant() * poses[4].determinant() < 0.);
        let handles = m.part_handles("tools").unwrap();
        assert_eq!(handles.len(), 2);
        assert_eq!(m.hit_instance("tools", Vec3::new(-0.9, 0.4, 0.)), Some(1));
    }

    #[test]
    fn do_not_combine_a_mirrored_groups_internal_cuts() {
        let m = Model::from_json(
            r#"{"version":1,"parts":[{"id":"pair","shape":"group","mirror":"x","parts":[
            {"id":"body","shape":"sphere","radius":1},
            {"id":"hole","shape":"sphere","radius":0.2,"op":"cut"}
        ]}]}"#,
        )
        .unwrap();
        assert!(m.split_selection("pair").is_some());
        assert!(m.split_selection("hole").is_none());
        assert!(m.split_selection("body").is_none());
    }

    #[test]
    fn one_smooth_operation_preserves_order_for_either_operand() {
        for op in ["add", "cut", "intersect"] {
            let json = r#"{"version":1,"parts":[
             {"id":"floor","shape":"sphere","radius":0.2},
             {"id":"pair","shape":"group","rotate":[0,0,21],"parts":[
                {"id":"left","shape":"box","half":[0.8,1,1]},
                {"id":"right","shape":"sphere","mirror":"x","center":[0.9,0,0],"radius":0.5,"op":"OP","blend":0.26}
             ]},
             {"id":"tab","shape":"sphere","radius":0.22}]}"#.replace("OP",op);
            let m = Model::from_json(&json).unwrap();
            for id in ["left", "right"] {
                compare(&m, id, 0.42);
                let SelectionMask::Smooth { scales, .. } = m.split_selection(id).unwrap().mask
                else {
                    panic!()
                };
                assert_eq!(scales, id == "right");
            }
        }
    }
}
