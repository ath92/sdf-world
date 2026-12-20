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
