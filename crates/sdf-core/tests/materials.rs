//! Material fold and edit-session semantics.

use sdf_core::examples::material_showcase;
use sdf_core::revision::EditSession;
use sdf_core::{Camera, RenderSettings, render_frame, render_frame_with_edit_list};
use sdf_core::{
    EditList, EditOp, Material, MaterialBlend, Node, RevisionScope, Vec3, material::MaterialId,
};

fn red() -> Material {
    Material::new([255, 0, 0], 1.0, 0.2)
}

fn blue() -> Material {
    Material::new([0, 0, 255], 0.0, 0.9)
}

#[test]
fn smooth_union_blends_material_with_the_geometric_weight() {
    // Base sphere r=2 at origin, materialized sphere r=1 at x=3, k=2.
    let mut list = EditList::new(Node::sphere(2.0));
    let id = list.add_material(red()).unwrap();
    list.push_with_material(
        EditOp::SmoothUnion { k: 2.0 },
        Node::translate(Vec3::new(3.0, 0.0, 0.0), Node::sphere(1.0)),
        Some(id),
    );
    // At (1.5,0,0): a=-0.5, d=0.5, w = 0.5 + 0.5*(-1)/2 = 0.25.
    let state = list.eval_material(Vec3::new(1.5, 0.0, 0.0));
    assert!((state.coverage - 0.25).abs() < 1e-12, "{state:?}");
    assert!((state.metalness - 0.25).abs() < 1e-12);
    assert!((state.roughness - 0.05).abs() < 1e-6);
    let expected = red().albedo_linear() * 0.25;
    assert!((state.albedo.x - expected.x).abs() < 1e-12);
    assert!(state.albedo.y.abs() < 1e-12);

    // Well inside the accumulated base the edit has no material weight.
    let far = list.eval_material(Vec3::new(-1.5, 0.0, 0.0));
    assert_eq!(far.coverage, 0.0);
    // Inside the materialized sphere the new material wins fully.
    let inside = list.eval_material(Vec3::new(3.0, 0.0, 0.0));
    assert!((inside.coverage - 1.0).abs() < 1e-12);
    assert!((inside.metalness - 1.0).abs() < 1e-12);
}

#[test]
fn hard_union_selects_and_subtract_intersect_preserve_material() {
    let mut list = EditList::new(Node::sphere(2.0));
    let id = list.add_material(blue()).unwrap();
    // Hard union: the materialized sphere replaces the material where it wins.
    list.push_with_material(
        EditOp::Union,
        Node::translate(Vec3::new(3.0, 0.0, 0.0), Node::sphere(1.0)),
        Some(id),
    );
    assert_eq!(list.eval_material(Vec3::new(3.0, 0.0, 0.0)).coverage, 1.0);
    assert_eq!(list.eval_material(Vec3::new(-1.5, 0.0, 0.0)).coverage, 0.0);

    // Subtract a materialized cutter: the exposed surface stays the base's.
    let cutter = list.add_material(red()).unwrap();
    let mut cut = list.clone();
    cut.push_with_material(
        EditOp::Subtract,
        Node::translate(Vec3::new(0.0, 0.0, 3.0), Node::sphere(0.5)),
        Some(cutter),
    );
    let state = cut.eval_material(Vec3::new(0.0, 2.0, 0.0));
    assert_eq!(state.coverage, 0.0);

    // A smooth subtract of a materialized cutter also leaves the base material.
    let mut smooth_cut = list.clone();
    smooth_cut.push_with_material(
        EditOp::SmoothSubtract { k: 0.5 },
        Node::translate(Vec3::new(0.0, 0.0, 3.0), Node::sphere(0.5)),
        Some(cutter),
    );
    let state = smooth_cut.eval_material(Vec3::new(0.0, 2.0, 0.0));
    assert_eq!(state.coverage, 0.0);

    // Intersection preserves the accumulated material even where the clip wins.
    let mut clipped = list.clone();
    clipped.push_with_material(
        EditOp::Intersect,
        Node::translate(Vec3::new(0.0, 0.0, 3.0), Node::sphere(0.5)),
        Some(cutter),
    );
    assert_eq!(
        clipped.eval_material(Vec3::new(0.0, 0.0, 0.0)).coverage,
        0.0
    );
}

#[test]
fn unmaterialed_edits_inherit_and_explicit_materials_blend_convexly() {
    // Base has a material; an unmaterialed smooth union must not erase it.
    let mut list = EditList::default();
    let id = list.add_material(red()).unwrap();
    list.push_with_material(EditOp::Union, Node::sphere(2.0), Some(id));
    list.push_with_material(
        EditOp::SmoothUnion { k: 1.0 },
        Node::translate(Vec3::new(3.0, 0.0, 0.0), Node::sphere(1.0)),
        None,
    );
    let inherited = list.eval_material(Vec3::new(1.5, 0.0, 0.0));
    assert!((inherited.coverage - 1.0).abs() < 1e-12);
    assert!((inherited.metalness - 1.0).abs() < 1e-12);

    // Two explicit materials: at equal fields the sums are the average.
    let mut pair = EditList::default();
    let red_id = pair.add_material(red()).unwrap();
    let blue_id = pair.add_material(blue()).unwrap();
    pair.push_with_material(EditOp::Union, Node::sphere(2.0), Some(red_id));
    pair.push_with_material(
        EditOp::SmoothUnion { k: 2.0 },
        Node::translate(Vec3::new(3.0, 0.0, 0.0), Node::sphere(1.0)),
        Some(blue_id),
    );
    // Fields are equal at x = 2, so the explicit materials blend 50/50.
    let state = pair.eval_material(Vec3::new(2.0, 0.0, 0.0));
    assert!((state.coverage - 1.0).abs() < 1e-12);
    assert!((state.metalness - 0.5).abs() < 1e-6);
    assert!((state.roughness - 0.55).abs() < 1e-6);
    let expected = (red().albedo_linear() + blue().albedo_linear()) * 0.5;
    assert!((state.albedo.x - expected.x).abs() < 1e-12);
    assert!((state.albedo.z - expected.z).abs() < 1e-12);
    assert_eq!(
        pair.dominant_material_at(Vec3::new(1.9, 0.0, 0.0)),
        Some(red())
    );
    assert_eq!(
        pair.dominant_material_at(Vec3::new(2.1, 0.0, 0.0)),
        Some(blue())
    );
}

#[test]
fn a_dab_can_keep_the_picked_material_past_the_neighboring_part() {
    let mut list = EditList::default();
    let red_id = list.add_material(red()).unwrap();
    let blue_id = list.add_material(blue()).unwrap();
    list.push_with_material(
        EditOp::Union,
        Node::translate(Vec3::NEG_X, Node::sphere(1.0)),
        Some(red_id),
    );
    list.push_with_material(
        EditOp::Union,
        Node::translate(Vec3::X, Node::sphere(1.0)),
        Some(blue_id),
    );
    let pick = Vec3::new(-0.4, 0.8, 0.0);
    let tip = Vec3::new(0.44, 1.92, 0.0);
    assert!(list.eval(pick).abs() < 1e-12);
    assert_eq!(list.dominant_material_at(pick), Some(red()));
    assert_eq!(list.dominant_material_at(tip), Some(blue()));

    let mut session = EditSession::from_edit_list(list);
    let inherited = session.add_material(red()).unwrap();
    assert_eq!(inherited, red_id);
    session.add_with_material(
        EditOp::SmoothUnion { k: 0.2 },
        Node::translate(pick, Node::sphere(1.4)),
        Some(inherited),
    );
    let revision = session.freeze();
    assert!(revision.list.eval(tip).abs() < 1e-12);
    assert_eq!(revision.list.dominant_material_at(tip), Some(red()));
    assert_eq!(revision.list.eval_material(tip), MaterialBlend::of(&red()));
    assert!(session.undo());
    assert_eq!(
        session.freeze().list.dominant_material_at(tip),
        Some(blue())
    );
}

#[test]
fn surface_mixes_base_albedo_with_coverage() {
    let mut state = MaterialBlend::default();
    state.blend(&red(), 0.25);
    let base = Vec3::new(0.5, 0.5, 0.5);
    let surface = state.surface(base);
    let expected = base * 0.75 + red().albedo_linear() * 0.25;
    assert!((surface.albedo.x - expected.x).abs() < 1e-12);
    assert!((surface.metalness - 0.25).abs() < 1e-12);
    assert!((surface.roughness - 0.8).abs() < 1e-6);
    assert_eq!(surface.opacity, 1.0);
}

#[test]
fn material_fingerprint_and_session_assignment_round_trip() {
    let mut plain = EditList::new(Node::sphere(1.0));
    plain.push(EditOp::Union, Node::translate(Vec3::X, Node::sphere(0.5)));
    let mut materialized = plain.clone();
    let id = materialized.add_material(red()).unwrap();
    materialized.push_with_material(
        EditOp::Union,
        Node::translate(Vec3::new(0.0, 1.0, 0.0), Node::sphere(0.5)),
        Some(id),
    );
    assert_ne!(plain.fingerprint(), materialized.fingerprint());

    let mut session = EditSession::from_edit_list(plain.clone());
    let id = session.add_material(red()).unwrap();
    let handle = session.add_with_material(
        EditOp::SmoothUnion { k: 0.4 },
        Node::translate(Vec3::new(0.0, 1.0, 0.0), Node::sphere(0.5)),
        Some(id),
    );
    let revision = session.freeze();
    let edit = revision.list.edits().last().unwrap();
    assert_eq!(edit.material, Some(id));
    assert_eq!(revision.list.materials(), &[red()]);

    // A material-only replacement is flagged so planning takes the
    // conservative path instead of reusing geometry-unchanged bricks.
    assert!(session.replace_material(handle, None));
    let revision = session.freeze();
    assert!(
        revision
            .changes
            .iter()
            .any(|change| change.material_changed)
    );
    assert_eq!(revision.scope, RevisionScope::Conservative);
    assert_eq!(revision.list.edits().last().unwrap().material, None);

    // Undo restores the material and the palette id remains valid.
    assert!(session.undo());
    let revision = session.freeze();
    assert_eq!(revision.list.edits().last().unwrap().material, Some(id));
    let _: Option<MaterialId> = Some(id);
}

#[test]
fn cpu_reference_renders_edit_list_materials() {
    let camera = Camera::default();
    let settings = RenderSettings {
        width: 96,
        height: 72,
        ..RenderSettings::default()
    };
    let make = |material: bool| {
        let mut list = EditList::new(Node::sphere(1.0));
        let id = if material {
            Some(list.add_material(red()).unwrap())
        } else {
            None
        };
        list.push_with_material(
            EditOp::SmoothUnion { k: 0.3 },
            Node::translate(Vec3::new(0.7, 0.0, 0.0), Node::sphere(0.5)),
            id,
        );
        list
    };
    let plain = render_frame_with_edit_list(&make(false), &[], &camera, &settings).unwrap();
    let painted = render_frame_with_edit_list(&make(true), &[], &camera, &settings).unwrap();
    assert!(plain.stats.hits > 0);
    assert_ne!(plain.image.pixels, painted.image.pixels);
    // A list without explicit materials must match the direct Node reference.
    let plain_list = make(false);
    let legacy = render_frame(&plain_list.to_node(), &camera, &settings).unwrap();
    assert_eq!(plain.image.pixels, legacy.image.pixels);
}

#[test]
fn material_showcase_is_materialized_and_bounded() {
    let list = material_showcase();
    list.validate_materials().expect("valid palette");
    assert!(list.has_explicit_materials());
    assert!(list.materials().len() >= 4);
    let bounds = list.aabb();
    assert!(bounds.is_finite() && !bounds.is_empty());
}
