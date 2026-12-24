// The web viewer is Wasm-only. Exercise the dab placement math on the host,
// the same way tests/orbit.rs includes camera.rs.
#[allow(dead_code)]
#[path = "../src/dab.rs"]
mod dab;

use dab::{strength_dab_centre, surface_normal};
use sdf_core::{EditOp, Node, Vec3};

/// The field after folding one spherical dab into the base scene, exactly
/// like `EditOp::fold` does for the edit list.
fn folded(base: &Node, op: EditOp, centre: Vec3, radius: f64) -> impl Fn(Vec3) -> f64 {
    let dab = Node::translate(centre, Node::sphere(radius));
    move |p| op.fold(base.eval(p), dab.eval(p))
}

/// A solid ball of radius 10 at the origin; its surface point at the north
/// pole and the outward normal there.
fn ball() -> (Node, Vec3, Vec3) {
    let base = Node::sphere(10.0);
    let point = Vec3::new(0.0, 10.0, 0.0);
    let normal = surface_normal(&base, point);
    (base, point, normal)
}

#[test]
fn normal_points_outward_on_a_sphere() {
    let base = Node::sphere(10.0);
    for (point, expected) in [
        (Vec3::new(0.0, 10.0, 0.0), Vec3::new(0.0, 1.0, 0.0)),
        (Vec3::new(10.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)),
        (Vec3::new(0.0, 0.0, -10.0), Vec3::new(0.0, 0.0, -1.0)),
    ] {
        let normal = surface_normal(&base, point);
        assert!(
            (normal.length() - 1.0).abs() < 1e-9,
            "unit normal: {normal:?}"
        );
        assert!(
            normal.distance(expected) < 1e-6,
            "normal at {point:?}: {normal:?} vs {expected:?}"
        );
    }
}

#[test]
fn full_strength_and_degenerate_normals_leave_the_centre() {
    let centre = Vec3::new(1.0, 2.0, 3.0);
    let normal = Vec3::new(0.0, 1.0, 0.0);
    assert_eq!(strength_dab_centre(centre, normal, 2.0, 1.0, false), centre);
    assert_eq!(strength_dab_centre(centre, normal, 2.0, 1.0, true), centre);
    assert_eq!(
        strength_dab_centre(centre, Vec3::ZERO, 2.0, 0.5, false),
        centre
    );
}

#[test]
fn add_at_half_strength_raises_a_half_radius_hill() {
    let (base, point, normal) = ball();
    let radius = 2.0;
    let strength = 0.5;
    let centre = strength_dab_centre(point, normal, radius, strength, false);
    // The sphere sinks (1 - strength) * radius into the surface.
    assert!(centre.distance(Vec3::new(0.0, 9.0, 0.0)) < 1e-9);
    let field = folded(&base, EditOp::Union, centre, radius);
    // The hill tops out at strength * radius above the original surface.
    let top = point + normal * (strength * radius);
    assert!(field(top).abs() < 1e-9, "hill top must lie on the surface");
    assert!(field(top + normal * 0.01) > 0.0, "above the hill is empty");
    assert!(field(top - normal * 0.01) < 0.0, "inside the hill is solid");
}

#[test]
fn add_at_full_strength_keeps_the_full_hemisphere() {
    let (base, point, normal) = ball();
    let radius = 2.0;
    let centre = strength_dab_centre(point, normal, radius, 1.0, false);
    assert_eq!(centre, point);
    let field = folded(&base, EditOp::Union, centre, radius);
    let top = point + normal * radius;
    assert!(field(top).abs() < 1e-9);
    assert!(field(top + normal * 0.01) > 0.0);
}

#[test]
fn cut_at_half_strength_dents_a_half_radius_deep() {
    let (base, point, normal) = ball();
    let radius = 2.0;
    let strength = 0.5;
    let centre = strength_dab_centre(point, normal, radius, strength, true);
    // The sphere pulls (1 - strength) * radius out of the surface.
    assert!(centre.distance(Vec3::new(0.0, 11.0, 0.0)) < 1e-9);
    let field = folded(&base, EditOp::Subtract, centre, radius);
    // The dent bottoms out at strength * radius below the original surface.
    let bottom = point - normal * (strength * radius);
    assert!(
        field(bottom).abs() < 1e-9,
        "dent bottom must lie on the surface"
    );
    assert!(field(bottom + normal * 0.01) > 0.0, "the cap is removed");
    assert!(
        field(bottom - normal * 0.01) < 0.0,
        "below the dent stays solid"
    );
}

#[test]
fn cut_at_full_strength_keeps_the_full_hemisphere() {
    let (base, point, normal) = ball();
    let radius = 2.0;
    let centre = strength_dab_centre(point, normal, radius, 1.0, true);
    assert_eq!(centre, point);
    let field = folded(&base, EditOp::Subtract, centre, radius);
    let bottom = point - normal * radius;
    assert!(field(bottom).abs() < 1e-9);
    assert!(field(bottom + normal * 0.01) > 0.0);
    assert!(field(bottom - normal * 0.01) < 0.0);
}

#[test]
fn continuous_spacing_survives_turns_and_duplicate_release() {
    let mut path = dab::StrokePath::new((0., 0.));
    assert!(path.advance((3., 0.), 4.).is_empty());
    assert_eq!(path.advance((3., 9.), 4.), [(3., 1.), (3., 5.), (3., 9.)]);
    assert!(path.advance((3., 9.), 4.).is_empty());
    assert_eq!(path.advance((7., 9.), 4.), [(7., 9.)]);
}

#[test]
fn sparse_and_dense_events_place_the_same_dabs() {
    let mut path = dab::StrokePath::new((0., 0.));
    let sparse = path.advance((30., 40.), 5.);
    let mut path = dab::StrokePath::new((0., 0.));
    assert!(path.advance((f64::NAN, 1.), 5.).is_empty());
    let dense: Vec<_> = (1..=10)
        .flat_map(|i| path.advance((3. * i as f64, 4. * i as f64), 5.))
        .collect();
    assert_eq!(sparse, dense);
    assert!(path.advance((1e12, 0.), 2.).len() <= 4097);
}
