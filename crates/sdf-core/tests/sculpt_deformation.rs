//! Integration coverage for the ordered CSG and displacement snapshot boundary.
use sdf_core::{
    Aabb, DeformField, EditList, EditOp, EditSession, Material, Node, Ray, RevisionScope, Vec3,
    Warp,
};
use std::sync::Arc;

#[test]
fn mixed_history_moves_paint_and_leaves_new_clay_in_world_space() {
    let mut list = EditList::new(Node::sphere(1.0));
    let copper = list
        .add_material(Material::new([184, 115, 51], 1.0, 0.3))
        .unwrap();
    let mut session = EditSession::from_edit_list(list);
    let red = Vec3::new(0.0, 0.0, 1.03);
    session.add_with_material(
        EditOp::Union,
        Node::translate(red, Node::sphere(0.035)),
        Some(copper),
    );
    let start = session.freeze();
    let before = session.deformation();
    let delta = Vec3::X * 0.10;
    let warp = Warp::grab(red + delta, 0.4, delta).unwrap();
    let after = before.appended(warp);
    session.set_deformation(after.clone());
    let moved = session.freeze();
    assert_eq!(moved.scope, RevisionScope::Local);
    assert_eq!(moved.list.len(), 2);
    assert_eq!(moved.list.eval_material(red + delta).metalness, 1.0);
    assert_eq!(moved.list.eval_material(red).metalness, 0.0);
    assert!((moved.scene.eval(red + delta) - start.scene.eval(red)).abs() < 1e-10);
    assert_eq!(start.list.eval_material(red).metalness, 1.0);
    let Node::Deform { field: a, .. } = &moved.list.edits()[0].node else {
        panic!()
    };
    let Node::Deform { field: b, .. } = &moved.list.edits()[1].node else {
        panic!()
    };
    assert!(Arc::ptr_eq(a, b));

    // The next operand has no map. A subsequent warp affects both groups.
    let cut = Node::translate(red + delta, Node::sphere(0.02));
    session.add(EditOp::Subtract, cut.clone());
    let carved = session.freeze();
    assert_eq!(carved.list.edits()[2].node, cut);
    assert!(carved.list.eval(red + delta) > 0.0);
    let before_second = session.deformation();
    let second = Warp::grab(red + delta + Vec3::Y * 0.05, 0.25, Vec3::Y * 0.05).unwrap();
    let after_second = before_second.appended(second);
    session.set_deformation(after_second.clone());
    let both = session.freeze();
    for i in -12..=12 {
        let p = red + delta + Vec3::Y * (i as f64 * 0.01);
        assert!((both.list.eval(p) - carved.list.eval(second.map(p))).abs() < 1e-10);
        assert_eq!(
            both.list.eval_material(p),
            carved.list.eval_material(second.map(p))
        );
    }
    session.set_deformation(before_second);
    assert_eq!(session.freeze().scene, carved.scene);
    assert!(session.undo());
    assert_eq!(session.freeze().scene, moved.scene);
    session.set_deformation(before);
    assert_eq!(session.freeze().scene, start.scene);
    session.set_deformation(after);
    session.add(EditOp::Subtract, cut);
    session.set_deformation(after_second);
    assert_eq!(session.freeze().scene, both.scene);
    assert!(session.restore_from_revision(&start));
    assert_eq!(session.composed_list().to_node(), start.scene);
}

#[test]
fn snapshots_across_consolidation_pick_and_restore_exactly() {
    let mut session = EditSession::new(Node::sphere(1.0)).unwrap();
    let mut state = session.deformation();
    let center = Vec3::Z;
    for _ in 0..9 {
        state = state.appended(Warp::grab(center, 0.25, Vec3::Z * 0.005).unwrap());
    }
    session.set_deformation(state.clone());
    let before = session.freeze();
    let tenth = state.appended(Warp::grab(center, 0.25, Vec3::Z * 0.005).unwrap());
    session.set_deformation(tenth.clone());
    let after = session.freeze();
    assert!(after.scope.is_local_like());
    let Node::Deform { field, child } = &after.scene else {
        panic!()
    };
    assert!(matches!(**child, Node::Primitive(_)));
    assert!(field.recent().is_empty());
    assert!(field.bricks().count() > 0);
    let ray = Ray::new(Vec3::Z * 4.0, -Vec3::Z);
    let (_, point) = after.scene.trace_deformed(&ray).unwrap();
    assert!(point.z > 1.04 && after.scene.eval(point).abs() < 1e-3);
    for x in -12..=12 {
        let p = center + Vec3::X * (x as f64 * 0.025);
        let bounds = Aabb::from_center_half(p, Vec3::splat(0.013));
        let interval = after.scene.interval(&bounds);
        for q in [bounds.min, p, bounds.max] {
            let d = after.list.eval(q);
            assert!(d >= interval.lo && d <= interval.hi);
            if d != before.scene.eval(q) {
                assert!(
                    after
                        .changes
                        .iter()
                        .any(|change| change.new_aabb.unwrap().contains(q))
                );
            }
        }
    }
    session.set_deformation(state);
    assert_eq!(session.freeze().scene, before.scene);
    session.set_deformation(tenth);
    assert_eq!(session.freeze().scene, after.scene);
}

#[test]
fn consolidated_deformation_state_keeps_the_lattice_scale() {
    let mut session = EditSession::new(Node::sphere(1.0)).unwrap();
    let warp = Warp::grab(Vec3::Z, 0.25, Vec3::Z * 0.01).unwrap();
    let state = session
        .deformation()
        .with_lattice_scale(4)
        .appended(warp)
        .consolidated();
    assert!(session.set_deformation(state));
    let revision = session.freeze();
    let Node::Deform { field, .. } = &revision.scene else {
        panic!()
    };
    assert!(field.recent().is_empty());
    assert_eq!(field.spacing(), 0.1);
}

#[test]
fn stale_deformation_snapshot_is_rejected() {
    let mut session = EditSession::new(Node::sphere(1.0)).unwrap();
    let before = session.deformation();
    session.add(
        EditOp::Union,
        Node::translate(Vec3::X * 2.0, Node::sphere(0.1)),
    );
    let with_edit = session.freeze();
    assert!(!session.set_deformation(before));
    assert_eq!(session.freeze().scene, with_edit.scene);
    let current = session.deformation();
    assert!(session.set_deformation(current));
}

#[test]
fn transformation_does_not_hide_a_deformation() {
    let field = Arc::new(
        DeformField::default().appended(Warp::grab(Vec3::Z, 0.25, Vec3::Z * 0.01).unwrap()),
    );
    let nested = Node::translate(
        Vec3::X,
        Node::Deform {
            field,
            child: Box::new(Node::sphere(1.0)),
        },
    );
    assert!(nested.has_deformation());
    assert!(!Node::translate(Vec3::X, Node::sphere(1.0)).has_deformation());
    let list = EditList::from_node(&nested).unwrap();
    assert!(list.has_deformation());
}

#[test]
fn strongly_composed_warps_still_pick_the_surface() {
    let mut field = DeformField::default();
    for _ in 0..39 {
        field = field.appended(Warp::grab(Vec3::Z, 0.25, Vec3::Z * 0.125).unwrap());
    }
    let scene = Node::Deform {
        field: Arc::new(field),
        child: Box::new(Node::sphere(1.0)),
    };
    for x in [-0.4, -0.2, 0.0, 0.2, 0.4] {
        for y in [-0.4, -0.2, 0.0, 0.2, 0.4] {
            let ray = Ray::new(Vec3::new(x, y, 4.0), -Vec3::Z);
            let (_, point) = scene
                .trace_deformed(&ray)
                .unwrap_or_else(|| panic!("no hit at {x},{y}"));
            assert!(scene.eval(point).abs() < 1e-2);
        }
    }
}
