//! Orbit + fly camera for the browser viewer.
//!
//! This is the native viewer's turntable camera, without its egui input adapter:
//! the eye direction comes from `yaw`/`pitch` and sits `distance` from `target`.
//! WASD/QE translate the pivot so flying keeps the view direction.

use sdf_core::examples::SCULPT_FOCUS_BIAS;
use sdf_core::{Aabb, Camera, Quat, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw: f64,
    pub pitch: f64,
    pub distance: f64,
    pub fov_y: f64,
    pub orientation: Quat,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: 0.62,
            pitch: 0.32,
            distance: 4.6,
            fov_y: 45.0_f64.to_radians(),
            orientation: Quat::IDENTITY,
        }
    }
}

impl OrbitCamera {
    pub fn eye(&self) -> Vec3 {
        let pitch = self.pitch;
        let yaw = self.yaw;
        self.target
            + self.orientation
                * Vec3::new(
                    self.distance * pitch.cos() * yaw.sin(),
                    self.distance * pitch.sin(),
                    self.distance * pitch.cos() * yaw.cos(),
                )
    }

    pub fn to_camera(self) -> Camera {
        Camera::new(self.eye(), self.target, self.up(), self.fov_y)
    }

    pub fn up(&self) -> Vec3 {
        self.orientation * Vec3::Y
    }

    /// Unit vector from the eye toward the target.
    pub fn forward(&self) -> Vec3 {
        (self.target - self.eye()).normalize()
    }

    /// Anchor the sculpt clipmap in front of the camera without moving its
    /// finest window past the visible surface as the user zooms in.
    /// Experimental fine windows stay centered on the surface at any distance.
    pub fn sculpt_focus(
        &self,
        base_extent: f64,
        surface_distance: Option<f64>,
        surface_centered: bool,
    ) -> Vec3 {
        let surface_depth = surface_distance.unwrap_or(self.distance);
        let depth = if surface_centered {
            surface_depth
        } else {
            surface_depth.min(base_extent * SCULPT_FOCUS_BIAS)
        };
        self.eye() + self.forward() * depth
    }

    /// Camera right/up basis vectors in world space.
    pub fn basis(&self) -> (Vec3, Vec3) {
        let forward = self.forward();
        let right = forward.cross(self.up()).normalize();
        let up = right.cross(forward);
        (right, up)
    }

    /// Drag orbit: `dx`/`dy` are pixel deltas.
    ///
    /// With a `pivot`, the whole rig swings rigidly around that world point, so
    /// a surface point picked at the press keeps its pixel and depth for the
    /// whole drag: the scene feels grabbed at the cursor. Without one, the
    /// turntable orbits `target` as before.
    pub fn orbit(&mut self, dx: f64, dy: f64, pivot: Option<Vec3>) {
        let sensitivity = 0.006;
        let Some(pivot) = pivot else {
            self.yaw = (self.yaw - dx * sensitivity).rem_euclid(std::f64::consts::TAU);
            self.pitch = (self.pitch + dy * sensitivity).clamp(-1.5533, 1.5533);
            return;
        };
        if dx == 0.0 && dy == 0.0 {
            return;
        }
        // Same axes, signs, and order as the turntable: pitch about the camera
        // right first, then yaw about the up hint. Rotating `target` and
        // `orientation` along with the eye keeps eye() exact, which makes the
        // pivot's camera-space position invariant under the swing.
        let up = self.up();
        let right = self.forward().cross(up).normalize();
        let rotation = Quat::from_axis_angle(up, -dx * sensitivity)
            * Quat::from_axis_angle(right, -dy * sensitivity);
        self.orientation = rotation * self.orientation;
        self.target = pivot + rotation * (self.target - pivot);
    }

    /// First-person look: `dx`/`dy` are movement deltas in CSS pixels.
    ///
    /// The eye stays put and the pivot swings around it, so mouse motion turns
    /// the view in place.
    pub fn look(&mut self, dx: f64, dy: f64) {
        let sensitivity = 0.0032;
        let eye = self.eye();
        self.yaw = (self.yaw - dx * sensitivity).rem_euclid(std::f64::consts::TAU);
        self.pitch = (self.pitch + dy * sensitivity).clamp(-1.5533, 1.5533);
        self.target += eye - self.eye();
    }

    /// Drag pan: `dx`/`dy` are CSS-pixel deltas within `viewport_height` pixels.
    pub fn pan(&mut self, dx: f64, dy: f64, viewport_height: f64) {
        if viewport_height <= 0.0 {
            return;
        }
        let (right, up) = self.basis();
        let world_per_pixel = 2.0 * self.distance * (self.fov_y * 0.5).tan() / viewport_height;
        self.target += -right * (dx * world_per_pixel) + up * (dy * world_per_pixel);
    }

    /// Wheel zoom (positive scroll = closer).
    pub fn zoom(&mut self, scroll: f64) {
        self.distance = (self.distance * (-scroll * 0.0015).exp()).clamp(0.02, 2000.0);
    }

    /// Fly in camera-local direction; amounts are in world units.
    ///
    /// Q/E move along the landing's up axis, independent of look pitch.
    pub fn translate(&mut self, forward: f64, right: f64, up: f64) {
        let (right_axis, _) = self.basis();
        self.target += self.forward() * forward + right_axis * right + self.up() * up;
    }

    /// Frame an AABB: center the target and back off until it fits.
    pub fn frame(&mut self, bounds: Aabb) {
        if bounds.is_empty() || !bounds.is_finite() {
            return;
        }
        let center = bounds.center();
        let radius = (bounds.size().length() * 0.5).max(1e-3);
        self.target = center;
        self.distance = (radius / (self.fov_y * 0.5).sin() * 1.1).clamp(0.02, 2000.0);
    }

    /// Place the eye at `eye`, looking at `target`.
    pub fn look_from(&mut self, eye: Vec3, target: Vec3) {
        self.target = target;
        let offset = self.orientation.conjugate() * (eye - target);
        self.distance = offset.length().max(0.02);
        let direction = offset / self.distance;
        self.pitch = direction.y.clamp(-1.0, 1.0).asin();
        self.yaw = direction.x.atan2(direction.z);
    }
}
