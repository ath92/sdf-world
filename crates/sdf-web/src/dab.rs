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
