//! Dab placement math for the sculpt brushes.
//!
//! Kept free of web dependencies so the host tests can exercise it directly,
//! the same way `tests/orbit.rs` includes `camera.rs`.

use sdf_core::{Node, Vec3};

/// Surface normal at `point` by central differences on the field's distance.
pub fn surface_normal(field: &Node, point: Vec3) -> Vec3 {
    let e = 0.001;
    Vec3::new(
        field.eval(point + Vec3::new(e, 0.0, 0.0)) - field.eval(point - Vec3::new(e, 0.0, 0.0)),
        field.eval(point + Vec3::new(0.0, e, 0.0)) - field.eval(point - Vec3::new(0.0, e, 0.0)),
        field.eval(point + Vec3::new(0.0, 0.0, e)) - field.eval(point - Vec3::new(0.0, 0.0, e)),
    )
    .normalize_or_zero()
}

/// Dab sphere centre for a brush `strength` in 0..=1.
///
/// A dab is a sphere of `radius` centred on the picked surface point, which
/// displaces the surface by a full radius along the normal — that is 100%
/// strength. Below that, sink an add sphere into the surface or pull a cut
/// sphere out of it along the normal, so the operation displaces the surface
/// by `strength * radius`: a lower hill or a shallower indentation. The cap
/// footprint narrows with the depth, like pressing a ball tool in lighter.
///
/// A zero normal (degenerate field) or full strength leaves the centre
/// untouched, which also keeps non-sculpt dabs at full strength.
pub fn strength_dab_centre(
    centre: Vec3,
    normal: Vec3,
    radius: f64,
    strength: f64,
    subtract: bool,
) -> Vec3 {
    if strength >= 1.0 || normal == Vec3::ZERO {
        return centre;
    }
    let offset = (1.0 - strength) * radius;
    if subtract {
        centre + normal * offset
    } else {
        centre - normal * offset
    }
}

/// Keep the unsampled tail of each input segment, including turns. Spacing
/// depends on screen-space brush size, never callback or publication rate.
pub struct StrokePath {
    cursor: (f64, f64),
    travel: f64,
}

impl StrokePath {
    pub fn new(cursor: (f64, f64)) -> Self {
        Self { cursor, travel: 0. }
    }

    pub fn advance(&mut self, to: (f64, f64), spacing: f64) -> Vec<(f64, f64)> {
        let from = self.cursor;

        let delta = (to.0 - from.0, to.1 - from.1);
        let distance = delta.0.hypot(delta.1);
        if distance == 0. || !distance.is_finite() || !spacing.is_finite() || spacing <= 0. {
            return Vec::new();
        }
        self.cursor = to;
        // Bound allocation even for synthetic or off-canvas pointer events.
        let spacing = spacing.max(distance / 4096.);
        let mut next = (spacing - self.travel).max(0.);
        let mut points = Vec::new();
        while next <= distance {
            let t = next / distance;
            points.push((from.0 + t * delta.0, from.1 + t * delta.1));
            next += spacing;
        }
        self.travel = (distance + spacing - next).max(0.);
        points
    }
}
