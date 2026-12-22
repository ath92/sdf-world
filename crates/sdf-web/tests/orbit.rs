// The web viewer is Wasm-only. Exercise the same camera math on the host.
#[allow(dead_code)]
#[path = "../src/camera.rs"]
mod camera;

use camera::OrbitCamera;
use sdf_core::{Quat, Vec3};

#[test]
fn off_center_pick_stays_at_the_press_pixel_and_depth() {
    let mut camera = OrbitCamera {
        target: Vec3::new(1.0, -2.0, 0.3),
        orientation: Quat::from_rotation_z(0.4),
        ..Default::default()
    };
    let ray = |c: OrbitCamera| c.to_camera().ray(0.68, 0.33, 1.6);
    let pivot = ray(camera).at(3.1);
    let eye = camera.eye();
    for (dx, dy) in [(0.0, 0.0), (160.0, 36.0), (-22.0, 500.0), (45.0, -65.0)] {
        camera.orbit(dx, dy, Some(pivot));
        assert!(ray(camera).at(3.1).distance(pivot) < 1e-10);
        if dx == 0.0 {
            assert!(camera.eye().distance(eye) < 1e-10);
        }
    }
    assert!(camera.eye().distance(eye) > 0.1);
    let target = camera.target;
    camera.orbit(75.0, -20.0, None);
    assert_eq!(camera.target, target);
}

#[test]
fn sculpt_zoom_keeps_the_visible_surface_in_the_finest_window() {
    use sdf_core::clipmap::{Clipmap, ClipmapConfig};
    use sdf_core::examples::{
        SCULPT_FOCUS_BIAS, SCULPT_RADIUS, SCULPT_SCALE, SCULPT_STREAM_BASE_EXTENT,
    };
    use sdf_core::{Node, Ray};

    let scene = Node::sphere(SCULPT_RADIUS);
    let mut camera = OrbitCamera::default();
    let config = ClipmapConfig {
        base_extent: SCULPT_STREAM_BASE_EXTENT,
        levels: 4,
        ..ClipmapConfig::default()
    };
    // Surface distances from the original study, scaled with the scene; the
    // first is the opening pose's surface distance.
    for distance in [4.40588, 1.63, 0.67, 0.13, 0.01].map(|d| d * SCULPT_SCALE) {
        camera.look_from(Vec3::Z * (SCULPT_RADIUS + distance), Vec3::ZERO);
        let ray = Ray::new(camera.eye(), camera.forward());
        let (hit_depth, hit) = scene.trace_deformed(&ray).unwrap();
        let focus = camera.sculpt_focus(config.base_extent, Some(hit_depth), false);
        let stack = Clipmap::around(config, focus).unwrap();
        assert!(
            stack.level(0).unwrap().aabb().contains(hit),
            "surface outside L0 at {distance} m"
        );
        if distance >= config.base_extent * SCULPT_FOCUS_BIAS {
            // Keep the overview's existing focus and residency footprint.
            assert!(focus.distance(ray.at(config.base_extent * SCULPT_FOCUS_BIAS)) < 1e-10);
        } else {
            assert!(focus.distance(hit) < 1e-10);
        }
        let experimental = camera.sculpt_focus(config.base_extent, Some(hit_depth), true);
        assert!(experimental.distance(hit) < 1e-10);
    }

    // Without a center-ray hit, don't push the focus behind a close orbit target.
    camera.look_from(Vec3::Z * (0.1 * SCULPT_SCALE), Vec3::ZERO);
    assert!(
        camera
            .sculpt_focus(config.base_extent, None, false)
            .distance(camera.target)
            < 1e-10
    );
}
