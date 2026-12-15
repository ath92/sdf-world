//! A small material showcase: hard and smooth unions of metal, plastic, and
//! clay, used by the browser scene catalog and material tests.

use crate::edit::EditList;
use crate::large_world::CameraPose;
use crate::material::Material;
use crate::math::Vec3;
use crate::scene::Node;

pub const NAME: &str = "materials";
pub const POSE: CameraPose = CameraPose {
    name: "materials",
    eye: Vec3::new(0.6, 2.0, 6.2),
    target: Vec3::new(0.0, 0.8, -0.3),
};

/// Build the material showcase as an already-flattened edit list, because
/// per-edit materials are not part of the authoring `Node` graph yet.
pub fn material_showcase() -> EditList {
    // Base clay floor. It has no explicit material, so every materialized
    // union blends toward the renderer's base appearance (coverage 0).
    let mut list = EditList::new(Node::translate(
        Vec3::new(0.0, -0.35, 0.0),
        Node::rounded_box(Vec3::new(4.2, 0.25, 2.6), 0.14),
    ));
    // A low back wall gives the metals something to contrast against.
    list.push(
        crate::edit::EditOp::Union,
        Node::translate(
            Vec3::new(0.0, 0.95, -2.25),
            Node::rounded_box(Vec3::new(4.2, 1.05, 0.22), 0.18),
        ),
    );

    let brushed = list
        .add_material(Material::new([184, 190, 202], 1.0, 0.30))
        .expect("preset palette has room");
    list.push_with_material(
        crate::edit::EditOp::SmoothUnion { k: 0.55 },
        Node::translate(Vec3::new(-1.85, 0.42, 0.15), Node::sphere(0.9)),
        Some(brushed),
    );

    let polished = list
        .add_material(Material::new([226, 196, 124], 1.0, 0.06))
        .expect("preset palette has room");
    // Hard union: the material boundary stays crisp at the floor contact.
    list.push_with_material(
        crate::edit::EditOp::Union,
        Node::translate(Vec3::new(0.05, 0.42, 0.55), Node::sphere(0.68)),
        Some(polished),
    );

    let plastic = list
        .add_material(Material::new([210, 74, 38], 0.0, 0.86))
        .expect("preset palette has room");
    list.push_with_material(
        crate::edit::EditOp::SmoothUnion { k: 0.6 },
        Node::translate(Vec3::new(1.95, 0.38, -0.15), Node::sphere(0.78)),
        Some(plastic),
    );

    // Two explicit materials smooth-unioned together: the seam blends metal
    // into a second material rather than into the clay base.
    let copper = list
        .add_material(Material::new([196, 104, 56], 1.0, 0.26))
        .expect("preset palette has room");
    list.push_with_material(
        crate::edit::EditOp::Union,
        Node::translate(Vec3::new(0.1, 1.55, -1.25), Node::sphere(0.5)),
        Some(copper),
    );
    let ceramic = list
        .add_material(Material::new([214, 222, 224], 0.0, 0.18))
        .expect("preset palette has room");
    list.push_with_material(
        crate::edit::EditOp::SmoothUnion { k: 0.4 },
        Node::translate(Vec3::new(0.62, 1.85, -1.15), Node::sphere(0.38)),
        Some(ceramic),
    );
    list
}
