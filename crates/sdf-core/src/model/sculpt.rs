//! Part-owned edits use the same local coordinates as a part's dimensions.
//! Rigid transforms and mirror instances never rewrite these records.
use super::*;
use crate::{Aabb, DeformField, Warp, WarpKind};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalEdit {
    center: [f64; 3],
    radius: f64,
    #[serde(default)]
    axes: u8,
    #[serde(default)]
    origin: [f64; 3],
    action: Action,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase", deny_unknown_fields)]
enum Action {
    Add { blend: f64 },
    Cut { blend: f64 },
    Grab { delta: [f64; 3] },
    Pinch { normal: [f64; 3], strength: f64 },
}

impl LocalEdit {
    pub fn dab(center: Vec3, radius: f64, op: EditOp, symmetry: Symmetry) -> Self {
        let blend = op.blend();
        Self {
            center: center.into(),
            radius,
            axes: symmetry.axes(),
            origin: symmetry.origin().into(),
            action: if op.is_subtract() {
                Action::Cut { blend }
            } else {
                Action::Add { blend }
            },
        }
    }

    pub fn warp(warp: Warp) -> Self {
        let action = match warp.kind() {
            WarpKind::Grab { delta } => Action::Grab {
                delta: delta.into(),
            },
            WarpKind::Pinch { normal, strength } => Action::Pinch {
                normal: normal.into(),
                strength,
            },
        };
        Self {
            center: warp.center().into(),
            radius: warp.radius(),
            axes: warp.symmetry().axes(),
            origin: warp.symmetry().origin().into(),
            action,
        }
    }

    /// Number of simultaneously evaluated brush copies, including the original.
    pub fn lobes(&self) -> usize {
        1 << self.axes.count_ones()
    }

    fn symmetry(&self) -> Option<Symmetry> {
        Symmetry::new(self.axes, self.origin.into())
    }

    pub fn bounds(&self) -> Aabb {
        let blend = match self.action {
            Action::Cut { blend } | Action::Add { blend } => blend,
            _ => 0.,
        };
        self.symmetry()
            .unwrap_or_default()
            .mirrored_bounds(Aabb::from_center_half(
                self.center.into(),
                Vec3::splat(self.radius + blend),
            ))
    }

    pub(super) fn dab_node(&self) -> Option<(EditOp, Node)> {
        let (_, _, op, symmetry) = self.as_dab()?;
        let sphere = |mask| {
            Node::translate(
                symmetry.reflect_point(self.center.into(), mask),
                Node::sphere(self.radius),
            )
        };
        // Keep a single smooth operation even when the copies overlap.
        let node = if self.axes == 0 {
            sphere(0)
        } else {
            Node::union(symmetry.reflections().map(sphere))
        };
        Some((op, node))
    }

    /// A signed sphere operation, before any symmetry copies are combined.
    pub fn as_dab(&self) -> Option<(Vec3, f64, EditOp, Symmetry)> {
        let op = match self.action {
            Action::Add { blend: 0. } => EditOp::Union,
            Action::Cut { blend: 0. } => EditOp::Subtract,
            Action::Add { blend: k } => EditOp::SmoothUnion { k },
            Action::Cut { blend: k } => EditOp::SmoothSubtract { k },
            _ => return None,
        };
        Some((self.center.into(), self.radius, op, self.symmetry()?))
    }

    pub fn as_warp(&self) -> Option<Warp> {
        let p = self.center.into();
        match self.action {
            Action::Grab { delta } => Warp::grab(p, self.radius, delta.into()),
            Action::Pinch { normal, strength } => {
                Warp::pinch(p, self.radius, normal.into(), strength)
            }
            _ => None,
        }?
        .with_symmetry(self.symmetry()?)
    }
}

pub(super) fn apply(mut solid: Node, edits: &[LocalEdit]) -> Result<Node, &'static str> {
    // Limit recursion before constructing a chain from untrusted JSON.
    if edits.len() > crate::scene::MAX_DEPTH {
        return Err("Local layer exceeds scene depth");
    }
    for edit in edits {
        if !(edit.radius > 0. && edit.radius <= 2. * WORLD_LIMIT)
            || !edit.bounds().is_finite()
            || edit.symmetry().is_none()
        {
            return Err("Invalid local brush");
        }
        if let Some((op, dab)) = edit.dab_node() {
            if !(0. ..=WORLD_LIMIT).contains(&op.blend()) {
                return Err("Invalid local blend");
            }
            solid = match op {
                EditOp::Union => Node::union([solid, dab]),
                EditOp::Subtract => Node::difference(solid, dab),
                EditOp::SmoothUnion { k } => Node::smooth_union(solid, dab, k),
                EditOp::SmoothSubtract { k } => Node::smooth_difference(solid, dab, k),
                _ => unreachable!(),
            };
        } else {
            let warp = edit.as_warp().ok_or("Invalid local warp")?;
            solid = Node::Deform {
                field: Arc::new(DeformField::default().preview(warp)),
                child: Box::new(solid),
            };
        }
    }
    Ok(solid)
}

/// Reused throughout a gesture so the brush never climbs its own new clay.
pub struct SculptTarget {
    pub solid: Node,
    pub poses: Vec<Mat4>,
    pub blend: f64,
    root: usize,
    ancestors: Vec<Parent>,
    copies: Vec<Mat4>,
    displacement: f64,
}

struct Parent {
    copies: Vec<Mat4>,
    solid: Node,
    children: EditList,
    child: usize,
    layer: Vec<LocalEdit>,
}

fn copies(part: &Part) -> Option<Vec<Mat4>> {
    let symmetry = reflections(&part.mirror).ok()?;
    Some(
        symmetry
            .reflections()
            .map(|mask| {
                let reflection = Mat4::from_scale(symmetry.reflect_vector(Vec3::ONE, mask));
                (reflection * part.pose().to_mat4()).inverse()
            })
            .collect(),
    )
}

fn closest(copies: &[Mat4], solid: &Node, point: Vec3) -> Mat4 {
    copies
        .iter()
        .copied()
        .min_by(|a, b| {
            solid
                .eval(a.transform_point3(point))
                .total_cmp(&solid.eval(b.transform_point3(point)))
        })
        .expect("Every part has at least one instance")
}

// Follow the actual CSG contribution, including smooth transitions and
// cutter walls. Proximity alone lets a brush paint a thin, occluded part.
fn contribution(list: &EditList, selected: usize, p: Vec3) -> Option<f64> {
    let mut field = f64::INFINITY;
    for (i, edit) in list.edits().iter().enumerate() {
        let d = edit.node.eval(p);
        if i >= selected {
            let weight = edit.op.operand_weight(field, d);
            if (i == selected && weight == 0.) || (i > selected && weight == 1.) {
                return None;
            }
        }
        field = edit.op.fold(field, d);
    }
    Some(field)
}

impl SculptTarget {
    /// Map an already traced surface point through its contributing instance.
    /// Return the rigid inverse for directions and the unwarped local point.
    pub fn pick(&self, list: &EditList, mut point: Vec3) -> Option<(Mat4, Vec3)> {
        contribution(list, self.root, point)?;
        if let Node::Deform { field, .. } = &list.edits().get(self.root)?.node {
            point = field.map(point);
        }
        let mut inverse = Mat4::IDENTITY;
        for parent in &self.ancestors {
            let frame = closest(&parent.copies, &parent.solid, point);
            inverse = frame * inverse;
            point = frame.transform_point3(point);
            // Undo later warps before testing earlier parent-owned dabs.
            let mut dabs = Vec::new();
            for edit in parent.layer.iter().rev() {
                if let Some(warp) = edit.as_warp() {
                    point = warp.map(point);
                } else {
                    let (op, dab) = edit.dab_node()?;
                    dabs.push((op, dab.eval(point)));
                }
            }
            let mut d = contribution(&parent.children, parent.child, point)?;
            for (op, v) in dabs.into_iter().rev() {
                if op.operand_weight(d, v) == 1. {
                    return None;
                }
                d = op.fold(d, v);
            }
        }
        let frame = closest(&self.copies, &self.solid, point);
        Some((frame * inverse, frame.transform_point3(point)))
    }

    pub fn bounds(&self, edit: &LocalEdit) -> Aabb {
        let support = edit.bounds();
        self.poses
            .iter()
            .fold(Aabb::empty(), |bounds, pose| {
                bounds.union(&support.transform(pose))
            })
            .expand(self.displacement)
    }
}

impl Model {
    /// Exactly the subtree before its local brush layer, pose and copies.
    /// Existing descendants keep their own placement and sculpt records.
    pub fn part_brick_source(&self, id: &str) -> Option<Node> {
        let (part, _) = self.frames(id)?;
        let mut clean = part.clone();
        clean.sculpt.clear();
        clean.local_solid()
    }

    pub fn part_layer(&self, id: &str) -> Option<&[LocalEdit]> {
        Some(&self.frames(id)?.0.sculpt)
    }

    /// Compiled subtree before placement, including the first n operations.
    /// Previews can match this against the live tree after more edits or a move.
    pub fn part_prefix(&self, id: &str, n: usize) -> Option<Node> {
        apply(self.part_brick_source(id)?, self.part_layer(id)?.get(..n)?).ok()
    }

    /// Consecutive part-space inverse maps, in authored order. A Boolean
    /// starts a new run even if a later stroke has identical coordinates.
    pub fn part_warp_runs(&self, id: &str) -> Vec<Vec<Warp>> {
        let Some((part, _)) = self.frames(id) else {
            return Vec::new();
        };
        part.sculpt
            .split(|edit| !matches!(edit.action, Action::Grab { .. } | Action::Pinch { .. }))
            .filter(|run| run.len() >= 2)
            .map(|run| run.iter().filter_map(LocalEdit::as_warp).collect())
            .collect()
    }

    pub fn has_local_sculpt(&self) -> bool {
        fn any(parts: &[Part]) -> bool {
            parts.iter().any(|p| {
                !p.sculpt.is_empty() || matches!(&p.shape, Shape::Group { parts } if any(parts))
            })
        }
        any(&self.parts)
    }

    pub fn sculpt_target(&self, id: &str) -> Option<SculptTarget> {
        fn path<'a>(parts: &'a [Part], id: &str, result: &mut Vec<(usize, &'a Part)>) -> bool {
            for (i, p) in parts.iter().enumerate() {
                result.push((i, p));
                if p.id == id
                    || matches!(&p.shape, Shape::Group { parts } if path(parts, id, result))
                {
                    return true;
                }
                result.pop();
            }
            false
        }
        let mut parts = Vec::new();
        if !path(&self.parts, id, &mut parts) {
            return None;
        }
        let mut ancestors = Vec::new();
        let mut displacement = 0.;
        let mut blend: f64 = 0.;
        for pair in parts.windows(2) {
            let parent = pair[0].1;
            let Shape::Group { parts: children } = &parent.shape else {
                return None;
            };
            displacement += parent
                .sculpt
                .iter()
                .filter_map(LocalEdit::as_warp)
                .map(|w| w.max_displacement())
                .sum::<f64>();
            blend += parent.blend;
            ancestors.push(Parent {
                copies: copies(parent)?,
                solid: parent.local_solid()?,
                children: Builder::default().list(children, 0, 1, 0).ok()?,
                child: pair[1].0,
                layer: parent.sculpt.clone(),
            });
        }
        let part = parts.last()?.1;
        Some(SculptTarget {
            solid: part.local_solid()?,
            poses: self.part_poses(id, 0, None, None, 1.)?,
            blend: blend + part.blend,
            root: parts[0].0,
            ancestors,
            copies: copies(part)?,
            displacement,
        })
    }

    pub fn pop_local(&mut self, id: &str) -> Option<LocalEdit> {
        let mut edit = None;
        walk(&mut self.parts, &mut |part, _| {
            if part.id == id {
                edit = part.sculpt.pop();
            }
        });
        edit
    }

    pub fn sculpted(&self, id: &str, edits: &[LocalEdit]) -> Result<Self, String> {
        let mut next = self.clone();
        let mut found = false;
        walk(&mut next.parts, &mut |part, _| {
            if part.id == id {
                part.sculpt.extend_from_slice(edits);
                found = true;
            }
        });
        if !found {
            return Err(format!("Unknown sculpt target {id}"));
        }
        if next.to_json().len() > MAX_JSON_BYTES {
            return Err("Local sculpt exceeds model size budget".into());
        }
        next.compile()?;
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{sculpt_document, tape};

    const PAIR: &str = r#"{"version":1,"parts":[
      {"id":"pair","shape":"group","center":[2,0,0],"rotate":[0,0,27],"mirror":"x","parts":[
        {"id":"ball","shape":"sphere","radius":1,"rotate":[0,30,0]},
        {"id":"hole","shape":"sphere","center":[0,0,1],"radius":0.3,"op":"cut","blend":0.04}
      ]}]}"#;

    #[test]
    fn repeated_local_grabs_stay_bounded_and_leave_room_for_dabs() {
        let model = Model::from_json(PAIR).unwrap();
        let edits: Vec<_> = (0..48)
            .map(|i| {
                let delta = if i % 2 == 0 { 0.45 } else { -0.45 };
                LocalEdit::warp(Warp::grab(Vec3::Y, 1., Vec3::X * delta).unwrap())
            })
            .collect();
        let grabbed = model.sculpted("ball", &edits).unwrap();
        let dab = LocalEdit::dab(Vec3::Y, 0.25, EditOp::Union, Symmetry::default());
        let next = grabbed.sculpted("ball", &[dab]).unwrap();
        let target = next.sculpt_target("ball").unwrap();
        let tape = tape::compile(&target.solid).unwrap();
        assert!(tape.register_count() < 128);
        assert!(target.solid.aabb().max.max_element() < 2.1);
        for i in -10..=10 {
            let point = Vec3::new(i as f64 * 0.04, 1.15, 0.);
            assert!((target.solid.eval(point) - tape.eval(point)).abs() < 1e-8);
        }
        assert!(target.solid.eval(Vec3::Y * 1.15) < -0.09);
    }

    #[test]
    fn nested_warp_picks_match_the_first_surface_on_both_instances() {
        use crate::{EditSession, Ray};
        let model = Model::from_json(PAIR).unwrap();
        let edits: Vec<_> = (0..9)
            .map(|i| {
                let delta = if i % 2 == 0 { 0.4 } else { -0.4 };
                LocalEdit::warp(Warp::grab(Vec3::Z, 1., Vec3::X * delta).unwrap())
            })
            .collect();
        let next = model.sculpted("ball", &edits).unwrap();
        let mut session = EditSession::from_edit_list(next.compile().unwrap());
        let world = Warp::grab(Vec3::new(2., 0., 1.), 0.55, Vec3::Y * 0.16).unwrap();
        session.set_deformation(session.deformation().appended(world));
        let revision = session.freeze();
        for x in -16..=16 {
            let ray = Ray::new(Vec3::new(x as f64 * 0.21, 0.13, 4.), -Vec3::Z);
            let expected = revision.scene.trace_deformed(&ray);
            let actual = revision.trace_sculpt(&ray);
            assert_eq!(expected.is_some(), actual.is_some(), "ray {x}");
            if let (Some((t, _)), Some((u, p))) = (expected, actual) {
                assert!((t - u).abs() < 0.005, "ray {x}: {t} vs {u}");
                assert!(revision.scene.eval(p).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn both_copies_share_the_layer_before_the_parent_cut() {
        let model = Model::from_json(PAIR).unwrap();
        let dab = LocalEdit::dab(Vec3::Y, 0.25, EditOp::Union, Symmetry::default());
        let next = model.sculpted("ball", &[dab]).unwrap();
        let moved = next
            .patch(&[("pair.center.0".into(), 3.), ("pair.rotate.2".into(), 60.)])
            .unwrap();
        for m in [&next, &moved] {
            let target = m.sculpt_target("ball").unwrap();
            let solid = m.compile().unwrap().to_node();
            assert_eq!(target.poses.len(), 2);
            for pose in &target.poses {
                let p = pose.transform_point3(Vec3::Y * 1.15);
                assert!((solid.eval(p) + 0.1).abs() < 1e-8);
                assert!(
                    target
                        .pick(&m.compile().unwrap(), p)
                        .unwrap()
                        .1
                        .distance(Vec3::Y * 1.15)
                        < 1e-8
                );
            }
            for pose in m.sculpt_target("pair").unwrap().poses {
                assert!(solid.eval(pose.transform_point3(Vec3::Z)) > 0.29);
            }
        }
        let mut undo = moved.clone();
        let record = undo.pop_local("ball").unwrap();
        assert_eq!(
            undo.sculpted("ball", &[record]).unwrap().to_json(),
            moved.to_json()
        );
    }

    #[test]
    fn picking_respects_occlusion_cuts_and_warped_parents() {
        let model = Model::from_json(PAIR).unwrap();
        let list = model.compile().unwrap();
        let ball = model.sculpt_target("ball").unwrap();
        let hole = model.sculpt_target("hole").unwrap();
        for pose in model.sculpt_target("pair").unwrap().poses {
            let wall = pose.transform_point3(Vec3::Z * 0.7);
            assert!(hole.pick(&list, wall).is_some());
            assert!(ball.pick(&list, wall).is_none());
        }
        let warp = Warp::grab(Vec3::Y * 1.1, 0.5, Vec3::Y * 0.1).unwrap();
        let warped = model.sculpted("pair", &[LocalEdit::warp(warp)]).unwrap();
        let ball = warped.sculpt_target("ball").unwrap();
        let mut list = warped.compile().unwrap();
        let p = ball.poses[1].transform_point3(Vec3::Y * 1.1);
        assert!(ball.pick(&list, p).unwrap().1.distance(Vec3::Y) < 1e-8);
        // Even a thin covering of newer world clay occludes the part.
        list.push(EditOp::Union, Node::translate(p, Node::sphere(0.005)));
        assert!(ball.pick(&list, p).is_none());
    }

    #[test]
    fn invalid_layer_is_rejected_without_changing_the_source() {
        let model = Model::from_json(PAIR).unwrap();
        let saved = model.to_json();
        let mut edit = LocalEdit::dab(Vec3::Y, 0.2, EditOp::Union, Symmetry::default());
        assert!(model.sculpted("unknown", &[edit.clone()]).is_err());
        edit.axes = 8;
        assert!(model.sculpted("ball", &[edit.clone()]).is_err());
        edit.axes = 0;
        edit.radius = -1.;
        assert!(model.sculpted("ball", &[edit]).is_err());
        assert_eq!(model.to_json(), saved);
    }

    #[test]
    fn reflected_warp_tape_matches_recursive_evaluation() {
        let sym = Symmetry::new(1, Vec3::X * 0.12).unwrap();
        let grab = Warp::grab(Vec3::new(0.2, 1., 0.), 0.7, Vec3::new(0.07, 0.12, 0.)).unwrap();
        let pinch = Warp::pinch(Vec3::Y, 0.6, Vec3::new(1., 2., 3.), -0.23).unwrap();
        let model = Model::from_json(PAIR)
            .unwrap()
            .sculpted(
                "ball",
                &[
                    LocalEdit::dab(Vec3::Y, 0.18, EditOp::SmoothSubtract { k: 0.1 }, sym),
                    LocalEdit::warp(grab.with_symmetry(sym).unwrap()),
                    LocalEdit::warp(pinch.with_symmetry(sym).unwrap()),
                ],
            )
            .unwrap();
        let solid = model.compile().unwrap().to_node();
        let tape = tape::compile(&solid).unwrap();
        for pose in model.sculpt_target("ball").unwrap().poses {
            for i in -10..=10 {
                for j in -5..=5 {
                    let p = pose.transform_point3(Vec3::new(
                        i as f64 * 0.05,
                        1. + j as f64 * 0.05,
                        0.08,
                    ));
                    assert!((solid.eval(p) - tape.eval(p)).abs() < 1e-8, "{p:?}");
                }
            }
        }
    }

    #[test]
    fn identity_pose_keeps_local_grab_separate_from_world_history() {
        let original = Model::from_json(
            r#"{"version":1,"parts":[{"id":"ball","shape":"sphere","radius":1}]}"#,
        )
        .unwrap();
        let grab = Warp::grab(Vec3::Y, 0.5, Vec3::Y * 0.1).unwrap();
        let local = original.sculpted("ball", &[LocalEdit::warp(grab)]).unwrap();
        let mut list = local.compile().unwrap();
        assert!(!matches!(list.edits()[0].node, Node::Deform { .. }));
        list.push(EditOp::Union, Node::translate(Vec3::X, Node::sphere(0.2)));
        let bytes = sculpt_document::encode_project("sculpt", &list, Some(&local)).unwrap();
        let doc = sculpt_document::decode(&bytes).unwrap();
        let model = doc.model.unwrap();
        assert_eq!(model.to_json(), local.to_json());
        let moved = model.patch(&[("ball.center.0".into(), -2.)]).unwrap();
        let scene = sculpt_document::rebase(&model, &doc.list, &moved)
            .unwrap()
            .to_node();
        assert!(scene.eval(Vec3::X) < -0.19);
        assert!(scene.eval(Vec3::Y - 2. * Vec3::X) < -0.09);
        assert!(scene.eval(Vec3::Y) > 0.);
    }
}
