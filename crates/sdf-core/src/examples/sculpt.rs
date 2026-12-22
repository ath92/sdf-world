//! A ZBrush-inspired sculpting start: one large sphere of matte clay.
//!
//! The scene is intentionally just the sphere. The browser shell supplies the
//! brush, and every edit is a smooth union or smooth subtraction of spheres,
//! so the starting solid is also the material source new clay borrows.

use crate::{Aabb, CameraPose, MaterialRegion, Node, Vec3};

pub const NAME: &str = "sculpt";
/// World scale of the opening sphere, camera, streaming extents and material
/// region relative to the original study. Brush sizes are independent of this
/// scale, so dabs cover proportionally finer detail on the larger clay.
pub const SCALE: f64 = 2.0;
pub const RADIUS: f64 = 2.4 * SCALE;
// Level 0 spans the front of the sphere while the camera's focus bias points
// the fine levels at the visible surface. The outer level still covers the
// whole sculpture from the opening pose.
pub const STREAM_BASE_EXTENT: f64 = 4.0 * SCALE;
pub const STREAM_LEVELS: u32 = 4;
pub const FOCUS_BIAS: f64 = 0.75;
pub const CLAY: u32 = 0xc6a588;

pub const POSE: CameraPose = CameraPose {
    name: "sculpt_overview",
    // Front view along -Z at the original camera distance, scaled with the
    // sphere so the opening framing is unchanged.
    eye: Vec3::new(0.0, 0.0, 6.80588 * SCALE),
    target: Vec3::ZERO,
};

/// The authored opening view and the clay scene itself.
pub fn sculpt() -> (Node, Vec<MaterialRegion>) {
    let sphere = Node::sphere(RADIUS);
    // One solid volume gives every dab the same warm clay colour. Geometry
    // that grows past the box still borrows the region's outer colour.
    let clay = MaterialRegion::from_rgb(
        Aabb::new(Vec3::splat(-6.0 * SCALE), Vec3::splat(6.0 * SCALE)),
        CLAY,
    );
    (sphere, vec![clay])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_starting_scene_is_one_sphere_painted_clay() {
        let (node, materials) = sculpt();
        assert_eq!(node.eval(Vec3::ZERO), -RADIUS);
        assert!(node.eval(Vec3::splat(RADIUS + 0.01)) > 0.0);
        assert_eq!(materials.len(), 1);
        let point = Vec3::splat(0.5);
        assert!(materials[0].colours.iter().all(|&colour| colour == CLAY));
        let bounds = node.aabb();
        assert!(bounds.contains(point));
        assert_eq!(bounds.center(), Vec3::ZERO);
    }

    #[test]
    fn the_example_catalog_exposes_the_clay_mode() {
        assert!(
            crate::examples::example_scenes()
                .iter()
                .any(|(name, node)| *name == NAME && node.aabb().contains(Vec3::ZERO))
        );
        assert_eq!(crate::examples::example_materials(NAME).len(), 1);
        assert_eq!(POSE.eye.x, 0.0);
        assert_eq!((POSE.target - POSE.eye).normalize(), Vec3::NEG_Z);
        assert_eq!(
            crate::examples::example_pose(NAME)
                .expect("sculpt pose")
                .eye,
            POSE.eye
        );
    }
}
