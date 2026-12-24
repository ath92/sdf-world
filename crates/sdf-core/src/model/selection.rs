//! Factor the single path from a selected subtree to the root. All siblings
//! remain static, including any blends, arrays and reflections inside them.
use super::*;

pub struct ModelSelection {
    pub solid: Node,
    pub pose: Mat4,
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
}

impl ModelSelection {
    fn transform(&mut self, pose: Transform) {
        self.pose = pose.to_mat4() * self.pose;
        self.rest = self.rest.take().map(|n| Node::transform(pose, n));
        match &mut self.mask {
            SelectionMask::None => (),
            SelectionMask::Intersect(n) | SelectionMask::Exclude(n) | SelectionMask::Carve(n) => {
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
        };
        self.mask = if inverted { Intersect(p) } else { Carve(p) };
    }
}

impl Model {
    pub fn split_selection(&self, id: &str) -> Option<ModelSelection> {
        fn contains(p: &Part, id: &str) -> bool {
            p.id == id
                || matches!(&p.shape, Shape::Group { parts } if parts.iter().any(|c| contains(c,id)))
        }
        fn split(parts: &[Part], id: &str) -> Option<ModelSelection> {
            let i = parts.iter().position(|p| contains(p, id))?;
            let part = &parts[i];
            if !part.mirror.is_empty() || parts[i..].iter().any(|p| p.blend != 0.) {
                return None;
            }
            let mut result = if part.id == id {
                let mut local = part.clone();
                local.op = Operation::Add;
                local.center = [0.; 3];
                local.rotate = [0.; 3];
                ModelSelection {
                    solid: Builder::default().list(&[local], 0, 1, 0).ok()?.to_node(),
                    pose: part.pose().to_mat4(),
                    rest: None,
                    mask: SelectionMask::None,
                }
            } else {
                let Shape::Group { parts } = &part.shape else {
                    return None;
                };
                let mut child = split(parts, id)?;
                child.transform(part.pose());
                child
            };
            let list = Builder::default().list(parts, 0, 1, 0).ok()?;
            if i > 0 {
                let mut prefix = EditList::default();
                for edit in &list.edits()[..i] {
                    prefix.push(edit.op, edit.node.clone());
                }
                match part.op {
                    Operation::Add => result.add(prefix.to_node()),
                    Operation::Cut => result.subtract_from(prefix.to_node()),
                    Operation::Intersect => result.constrain(prefix.to_node(), false),
                }
            }
            for edit in &list.edits()[i + 1..] {
                match edit.op {
                    EditOp::Union => result.add(edit.node.clone()),
                    EditOp::Subtract => result.constrain(edit.node.clone(), true),
                    EditOp::Intersect => result.constrain(edit.node.clone(), false),
                    _ => return None,
                }
            }
            Some(result)
        }
        split(&self.parts, id)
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
        let inverse = candidate
            .part_pose(id, 0, None, None, 1.)
            .unwrap()
            .inverse();
        for i in -12..=12 {
            for j in -8..=8 {
                for k in -4..=4 {
                    let p = Vec3::new(i as f64 * 0.19, j as f64 * 0.22, k as f64 * 0.28);
                    let m = selection.solid.eval(inverse.transform_point3(p));
                    let live = match &selection.mask {
                        SelectionMask::None => m,
                        SelectionMask::Intersect(b) => m.max(b.eval(p)),
                        SelectionMask::Exclude(b) => m.max(-b.eval(p)),
                        SelectionMask::Carve(b) => (-m).max(b.eval(p)),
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
    fn only_dependencies_across_a_blend_or_reflection_require_fallback() {
        let m = Model::from_json(
            r#"{"version":1,"parts":[
            {"id":"box","shape":"box","half":[1,1,1]},
            {"id":"smooth","shape":"sphere","radius":0.4,"blend":0.2},
            {"id":"mirrored","shape":"sphere","radius":0.3,"mirror":"x","op":"cut"},
            {"id":"plain","shape":"sphere","radius":0.6,"op":"cut"}
        ]}"#,
        )
        .unwrap();
        for id in ["box", "smooth", "mirrored", "missing"] {
            assert!(m.split_selection(id).is_none());
        }
        compare(&m, "plain", 0.2);
    }
}
