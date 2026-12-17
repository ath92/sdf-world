//! A capsule is a sphere swept along a segment. Its field must be conservative
//! and the tape must agree with the tree evaluator so the GPU bake can use it.

use sdf_core::math::Aabb;
use sdf_core::{Interval, Node, Primitive, Vec3, compile};

fn segment_distance(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let ba = b - a;
    let h = if ba.length_squared() > 0.0 {
        ((p - a).dot(ba) / ba.length_squared()).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p - (a + ba * h)).length()
}

fn sample_points() -> Vec<Vec3> {
    let mut points = Vec::new();
    for x in -3..=3 {
        for y in -2..=2 {
            for z in -2..=2 {
                points.push(Vec3::new(x as f64 * 0.37, y as f64 * 0.41, z as f64 * 0.29));
            }
        }
    }
    points
}

#[test]
fn capsule_field_is_the_segment_distance_minus_radius() {
    let a = Vec3::new(-0.8, 0.25, 0.1);
    let b = Vec3::new(0.9, -0.35, 0.4);
    let radius = 0.3;
    let primitive = Primitive::capsule(a, b, radius);
    for p in sample_points() {
        let expected = segment_distance(p, a, b) - radius;
        assert!(
            (primitive.eval(p) - expected).abs() < 1e-12,
            "capsule mismatch at {p:?}"
        );
    }
}

#[test]
fn coincident_capsule_endpoints_are_a_sphere() {
    let centre = Vec3::new(0.2, -0.1, 0.4);
    let radius = 0.35;
    let capsule = Primitive::capsule(centre, centre, radius);
    let sphere = Node::translate(centre, Node::sphere(radius));
    for p in sample_points() {
        assert!((capsule.eval(p) - sphere.eval(p)).abs() < 1e-12);
    }
}

#[test]
fn capsule_tree_and_tape_agree() {
    let a = Vec3::new(-0.6, 0.1, -0.2);
    let b = Vec3::new(0.4, 0.55, 0.3);
    let c = Vec3::new(1.1, -0.2, 0.65);
    let node = Node::union([
        Node::capsule(a, b, 0.2),
        Node::capsule(b, c, 0.2),
        Node::translate(Vec3::new(0.0, -0.5, 0.0), Node::sphere(0.15)),
    ]);
    let tape = compile(&node).expect("capsule scene compiles");
    for p in sample_points() {
        assert!(
            (tape.eval(p) - node.eval(p)).abs() < 1e-9,
            "tape drifted at {p:?}: {} vs {}",
            tape.eval(p),
            node.eval(p)
        );
    }
}

#[test]
fn capsule_aabb_and_interval_enclose_the_field() {
    let a = Vec3::new(-0.7, 0.2, 0.1);
    let b = Vec3::new(0.8, 0.6, 0.5);
    let node = Node::capsule(a, b, 0.25);
    let bounds = node.aabb();
    assert!(bounds.contains(a));
    assert!(bounds.contains(b));
    let domain = Aabb::new(Vec3::new(-1.2, -0.4, -0.3), Vec3::new(1.2, 1.0, 0.9));
    let interval = node.interval(&domain);
    let mut state = 0x1234_5678u64;
    for _ in 0..256 {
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
            interval.contains(value),
            "interval {interval:?} missed {value} at {p:?}"
        );
    }
}

#[test]
fn unbounded_capsule_queries_are_conservative() {
    let node = Node::capsule(Vec3::new(-0.5, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0), 0.25);
    assert_eq!(node.interval(&Aabb::infinite()), Interval::infinite());
}

#[test]
fn invalid_capsules_are_rejected() {
    assert!(compile(&Node::capsule(Vec3::ZERO, Vec3::ZERO, 0.0)).is_err());
    assert!(compile(&Node::capsule(Vec3::ZERO, Vec3::X, f64::NAN)).is_err());
}

#[test]
fn joined_capsules_have_no_gap_at_a_joint() {
    // A chain is continuous by construction: at the shared endpoint both
    // capsules are zero on the joint sphere, and every point between the
    // spheres is inside the sweep.
    let a = Vec3::new(-0.3, 0.0, 0.0);
    let b = Vec3::ZERO;
    let c = Vec3::new(0.4, 0.15, 0.0);
    let radius = 0.1;
    let chain = Node::union([Node::capsule(a, b, radius), Node::capsule(b, c, radius)]);
    for t in 0..=20 {
        let s = f64::from(t) / 20.0;
        let center = b.lerp(c, s);
        assert!(chain.eval(center) < 0.0, "gap at {center:?}");
    }
    assert!((chain.eval(b) + radius).abs() < 1e-12);
}

#[test]
fn a_tube_is_one_edit_and_one_undo_step_while_growing() {
    use sdf_core::EditList;
    use sdf_core::revision::EditSession;
    use sdf_core::{EditOp, Vec3};

    let base = EditList::new(Node::sphere(1.0));
    let mut session = EditSession::from_edit_list(base.clone());
    let op = EditOp::SmoothUnion { k: 0.15 };
    let first = Node::union([Node::capsule(
        Vec3::new(-0.4, 0.9, 0.0),
        Vec3::new(-0.4, 0.9, 0.0),
        0.2,
    )]);
    let handle = session.add(op, first);
    let _ = session.freeze();
    let grown = Node::union([
        Node::capsule(Vec3::new(-0.4, 0.9, 0.0), Vec3::new(-0.4, 0.9, 0.0), 0.2),
        Node::capsule(Vec3::new(-0.4, 0.9, 0.0), Vec3::new(0.2, 0.9, 0.1), 0.2),
    ]);
    assert!(session.replace_transient(handle, op, grown));
    let grown_revision = session.freeze();
    assert_eq!(
        grown_revision.list.len(),
        2,
        "base plus the single stroke edit"
    );
    assert_eq!(grown_revision.changes.len(), 1);
    assert_eq!(
        grown_revision.changes[0].kind,
        sdf_core::revision::ChangeKind::Replace
    );
    assert_eq!(session.history_len(), 1, "growth adds no undo entries");

    assert!(session.undo());
    let undone = session.freeze();
    assert_eq!(undone.list.len(), 1, "undo removes the whole tube");
    assert_eq!(undone.list.fingerprint(), base.fingerprint());
}
