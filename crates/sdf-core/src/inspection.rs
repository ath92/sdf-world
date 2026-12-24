//! Orthographic inspection of the authored field, independent of atlas
//! residency, lighting and the editor's camera. The frame is fixed across
//! candidate revisions, including their depth origin.
use crate::{Edit, EditList, EditOp, GBuffer, Vec3, model::Model};

const CAMERA: f64 = 32.;

fn basis(view: &str) -> Result<(Vec3, Vec3, Vec3), String> {
    let toward_eye = match view {
        "front" => Vec3::Z,
        "side" => Vec3::X,
        "left" => -Vec3::X,
        "back" => -Vec3::Z,
        "top" => return Ok((Vec3::X, -Vec3::Z, Vec3::Y)),
        "bottom" => return Ok((Vec3::X, Vec3::Z, -Vec3::Y)),
        "three-quarter" => Vec3::new(1., 0.6, 1.).normalize(),
        "rear-quarter" => Vec3::new(-1., 0.6, -1.).normalize(),
        _ => return Err(format!("Unknown view '{view}'")),
    };
    let right = Vec3::Y.cross(toward_eye).normalize();
    Ok((right, toward_eye.cross(right), toward_eye))
}

fn gradient(field: impl Fn(Vec3) -> f64, p: Vec3, h: f64) -> Vec3 {
    let diff = |v| field(p + v * h) - field(p - v * h);
    Vec3::new(diff(Vec3::X), diff(Vec3::Y), diff(Vec3::Z)).normalize_or_zero()
}

#[derive(Debug, serde::Serialize)]
pub struct Surface {
    pub position: [f64; 3],
    pub normal: [f64; 3],
    /// Local derivatives of the final field with respect to root operand
    /// fields. Negative for a cutter. Hard ties choose the earlier operand.
    pub contributions: Vec<(String, f64)>,
}

/// Probe a normalized image position (top left = 0,0) in an inspection
/// view. The ray is independent of viewport resolution and GPU residency.
pub fn probe(
    model: &Model,
    view: &str,
    x: f64,
    y: f64,
    span: f64,
) -> Result<Option<Surface>, String> {
    if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) || !(0.001..=128.).contains(&span) {
        return Err("Expected normalized image coordinates and span 0.001..128".into());
    }
    let (u, v, w) = basis(view)?;
    let list = model.compile()?;
    let origin = u * ((x - 0.5) * span) + v * ((0.5 - y) * span) + w * CAMERA;
    let ray = crate::Ray::new(origin, -w);
    probe_ray(model, &list, &ray)
}

/// Attribute a hit from an arbitrary editor camera to a generated root.
/// A surface contributed entirely by a brush dab has no parametric owner.
pub fn probe_ray(
    model: &Model,
    list: &EditList,
    ray: &crate::Ray,
) -> Result<Option<Surface>, String> {
    let Some((_, p)) = list.to_node().trace_deformed(ray) else {
        return Ok(None);
    };
    let mut field = f64::INFINITY;
    let mut weights = Vec::new();
    for (id, edit) in model
        .part_ids()
        .map(Some)
        .chain(std::iter::repeat(None))
        .zip(list.edits())
    {
        let d = edit.node.eval(p);
        let sign = if edit.op.is_subtract() { -1. } else { 1. };
        let delta = if matches!(edit.op, EditOp::Union | EditOp::SmoothUnion { .. }) {
            field - d
        } else {
            sign * d - field
        };
        let k = edit.op.blend();
        let weight = if k > 0. {
            (0.5 + 0.5 * delta / k).clamp(0., 1.)
        } else {
            f64::from(delta > 0.)
        };
        weights.push((id, weight, sign));
        field = edit.op.fold(field, d);
    }
    let mut contributions = Vec::new();
    let mut adjoint = 1.;
    for (id, weight, sign) in weights.into_iter().rev() {
        if let Some(id) = id.filter(|_| weight > 0.) {
            contributions.push((id.to_owned(), adjoint * weight * sign));
        }
        adjoint *= 1. - weight;
        if adjoint == 0. {
            break;
        }
    }
    contributions.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    Ok(Some(Surface {
        position: p.to_array(),
        normal: gradient(|point| list.eval(point), p, 0.0005).to_array(),
        contributions,
    }))
}

/// Geometry-only capture. Depth is world-space ray distance from a plane
/// 32 units in front of the origin. A section tests occupancy on the central
/// plane directly, without projecting foreground surfaces.
pub fn capture(
    list: &EditList,
    view: &str,
    size: usize,
    span: f64,
    normals: bool,
    section: bool,
) -> Result<GBuffer, String> {
    let (u, v, w) = basis(view)?;
    if !(1..=1024).contains(&size) || !(0.001..=128.).contains(&span) {
        return Err("Expected size 1..1024 and span 0.001..128".into());
    }
    let mut buffer = GBuffer::new(size, size);
    let bounds = list.aabb();
    if list.is_empty() || bounds.is_empty() {
        return Ok(buffer);
    }
    if !bounds.is_finite() || bounds.min.abs().max(bounds.max.abs()).dot(w.abs()) >= CAMERA {
        return Err("Inspection expects bounded geometry inside the camera planes".into());
    }
    let step = span / size as f64;
    let eps = (step * 0.01).min(0.001);
    let lipschitz = list
        .edits()
        .iter()
        .map(|e| e.node.lipschitz())
        .fold(1., f64::max);
    // For hard unions each ray only needs the parts whose projected AABB
    // contains it. Cuts, intersections and blends retain their full fold.
    let prune = list.edits().iter().all(|edit| edit.op == EditOp::Union);
    let projected: Vec<_> = list
        .edits()
        .iter()
        .map(|edit| {
            let b = if prune { edit.aabb } else { bounds };
            let project = |axis: Vec3| {
                let center = b.center().dot(axis);
                let half = 0.5 * b.size().dot(axis.abs()) + 2. * eps;
                (center - half, center + half)
            };
            (edit, project(u), project(v), project(w))
        })
        .collect();
    let mut active: Vec<&Edit> = Vec::new();
    for y in 0..size {
        let py = span * 0.5 - (y as f64 + 0.5) * step;
        let row: Vec<_> = projected
            .iter()
            .filter(|(_, _, fy, _)| py >= fy.0 && py <= fy.1)
            .collect();
        if row.is_empty() {
            continue;
        }
        for x in 0..size {
            let px = (x as f64 + 0.5) * step - span * 0.5;
            let plane = u * px + v * py;
            let i = y * size + x;
            if section {
                if list.eval(plane) <= 0. {
                    buffer.hit[i] = 1;
                    buffer.depth[i] = CAMERA as f32;
                }
                continue;
            }
            active.clear();
            let (mut near, mut far) = (-CAMERA, CAMERA);
            for (edit, fx, _, fz) in &row {
                if px >= fx.0 && px <= fx.1 {
                    active.push(*edit);
                    near = near.max(fz.1);
                    far = far.min(fz.0);
                }
            }
            if active.is_empty() {
                continue;
            }
            let field = |p| {
                active
                    .iter()
                    .fold(f64::INFINITY, |d, edit| edit.op.fold(d, edit.node.eval(p)))
            };
            let mut z = near;
            for iteration in 1..=256 {
                if z < far {
                    break;
                }
                let p = plane + w * z;
                let d = field(p);
                if d <= eps {
                    buffer.hit[i] = 1;
                    buffer.depth[i] = (CAMERA - z) as f32;
                    buffer.steps[i] = iteration;
                    buffer.sdf[i] = d as f32;
                    if normals {
                        buffer.normal[i] = gradient(field, p, 2. * eps).as_vec3().to_array();
                    }
                    break;
                }
                z -= d / lipschitz;
            }
        }
    }
    Ok(buffer)
}

/// Row-major opaque RGBA8. Masks and sections have a white foreground on black.
pub fn render(
    list: &EditList,
    view: &str,
    mode: &str,
    size: usize,
    span: f64,
) -> Result<Vec<u8>, String> {
    let (_, _, w) = basis(view)?;
    let normals = match mode {
        "clay" | "normal" => true,
        "mask" | "section" | "depth" => false,
        _ => return Err(format!("Unknown mode '{mode}'")),
    };
    let g = capture(list, view, size, span, normals, mode == "section")?;
    let light = (w + Vec3::Y * 1.4 - Vec3::X * 0.75).normalize_or_zero();
    let mut out = Vec::with_capacity(4 * size * size);
    for i in 0..g.hit.len() {
        let n = Vec3::from_array(g.normal[i].map(f64::from));
        let color = match (mode, g.hit[i]) {
            ("clay", 0) => [235, 239, 242],
            (_, 0) => [0; 3],
            ("clay", _) => {
                let value = 0.28 + 0.56 * n.dot(light).max(0.) + 0.12 * n.dot(w).max(0.);
                [235., 211., 187.].map(|c| (c * value) as u8)
            }
            ("normal", _) => n.to_array().map(|v| ((v + 1.) * 127.5).round() as u8),
            ("depth", _) => {
                [((0.5 + (CAMERA - g.depth[i] as f64) / span) * 255.).clamp(1., 255.) as u8; 3]
            }
            _ => [255; 3],
        };
        out.extend_from_slice(&[color[0], color[1], color[2], 255]);
    }
    Ok(out)
}

/// A pre-aligned, square orthographic reference. Hit values are 0 or 1.
/// Each view contributes equally regardless of pixel count or object area.
pub struct MaskTarget {
    pub view: String,
    pub size: usize,
    pub hit: Vec<u8>,
}

impl MaskTarget {
    fn validate(&self) -> Result<(), String> {
        basis(&self.view)?;
        if !(1..=1024).contains(&self.size)
            || self.hit.len() != self.size * self.size
            || self.hit.iter().any(|&v| v > 1)
            || !self.hit.contains(&1)
        {
            return Err(format!(
                "{} needs a nonempty binary mask of size 1..1024",
                self.view
            ));
        }
        Ok(())
    }

    /// Silhouette intersection over union, and optionally an overlay.
    /// Reference-only pixels are cyan, candidate-only pixels are orange.
    pub fn compare(
        &self,
        list: &EditList,
        span: f64,
        overlay: bool,
    ) -> Result<(f64, Vec<u8>), String> {
        self.validate()?;
        let image = capture(list, &self.view, self.size, span, false, false)?;
        let mut both = 0;
        let mut union = 0;
        let mut pixels = Vec::new();
        for (&a, b) in self.hit.iter().zip(image.hit) {
            both += usize::from(a & b);
            union += usize::from(a | b);
            if overlay {
                let rgb = match (a, b) {
                    (0, 0) => [246, 247, 249],
                    (1, 1) => [103, 111, 125],
                    (1, 0) => [0, 179, 214],
                    _ => [235, 132, 34],
                };
                pixels.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
        Ok((both as f64 / union as f64, pixels))
    }
}

/// A bounded continuous degree of freedom on a fixed shape program.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Variable {
    pub path: String,
    pub min: f64,
    pub max: f64,
}

pub struct Fit {
    pub model: Model,
    pub before: f64,
    pub after: f64,
}

/// Deterministic bounded coordinate search. The objective and editable
/// parameter addresses stay separate from the search strategy. Nothing
/// mutates the caller's document or changes its part topology.
pub fn fit(
    input: &Model,
    targets: &[MaskTarget],
    variables: &[Variable],
    span: f64,
    rounds: usize,
) -> Result<Fit, String> {
    if !(1..=16).contains(&rounds)
        || !(1..=8).contains(&targets.len())
        || !(1..=64).contains(&variables.len())
    {
        return Err("Expected 1..16 rounds, 1..8 masks and 1..64 variables".into());
    }
    // Resolve names once. Each trial only changes a scalar in the dense
    // vector. A future gradient backend can consume the same layout.
    let mut layout = input.layout();
    let mut slots = Vec::new();
    for (i, v) in variables.iter().enumerate() {
        let index = layout
            .names
            .iter()
            .position(|path| path == &v.path)
            .ok_or_else(|| format!("Unknown parameter {}", v.path))?;
        let value = layout.values[index];
        if !(v.min < v.max && (v.max - v.min).is_finite() && (v.min..=v.max).contains(&value)) {
            return Err(format!(
                "{} must start within finite, increasing bounds",
                v.path
            ));
        }
        if variables[..i].iter().any(|a| a.path == v.path) {
            return Err(format!("Repeated parameter {}", v.path));
        }
        slots.push(index);
    }
    let score = |model: &Model| -> Result<f64, String> {
        let list = model.compile()?;
        let mut sum = 0.;
        for target in targets {
            sum += target.compare(&list, span, false)?.0;
        }
        Ok(sum / targets.len() as f64)
    };
    let before = score(input)?;
    let mut best = Fit {
        model: input.clone(),
        before,
        after: before,
    };
    for pass in 0..rounds {
        for (v, &slot) in variables.iter().zip(&slots) {
            if best.after == 1. {
                return Ok(best);
            }
            let step = (v.max - v.min) / (2u32 << pass) as f64;
            let start = layout.values[slot];
            let mut selected = start;
            for x in [start - step, start + step] {
                let x = x.clamp(v.min, v.max);
                if x == start {
                    continue;
                }
                // Reject geometric violations (e.g. a bevel wider than the box).
                layout.values[slot] = x;
                let Ok(candidate) = input.bind_values(&layout.values) else {
                    continue;
                };
                let result = score(&candidate)?;
                if result > best.after {
                    selected = x;
                    best.model = candidate;
                    best.after = result;
                }
            }
            layout.values[slot] = selected;
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Node;

    #[test]
    fn probe_attributes_blends_and_cuts() {
        let m = Model::from_json(
            r#"{"version":1,"parts":[
          {"id":"left","shape":"sphere","radius":1,"center":[-0.4,0,0]},
          {"id":"right","shape":"sphere","radius":1,"center":[0.4,0,0],"blend":0.2},
          {"id":"bore","shape":"sphere","center":[0,0,1],"radius":0.4,"op":"cut"}]}"#,
        )
        .unwrap();
        let front = probe(&m, "front", 0.5, 0.5, 4.).unwrap().unwrap();
        assert_eq!(front.contributions, [("bore".into(), -1.)]);
        assert!((front.position[2] - 0.6).abs() < 0.002);
        let back = probe(&m, "back", 0.5, 0.5, 4.).unwrap().unwrap();
        assert_eq!(back.contributions.len(), 2);
        assert!(back.contributions.iter().all(|(_, d)| *d == 0.5));
        assert!(probe(&m, "side", 0., 0., 4.).unwrap().is_none());
    }

    #[test]
    fn a_side_mask_constrains_a_depth_parameter_that_the_front_cannot_see() {
        let model = Model::from_json(
            r#"{"version":1,"parts":[{"shape":"ellipsoid","id":"head","radii":[1,1,0.5]}]}"#,
        )
        .unwrap();
        let target = EditList::new(Node::sphere(1.));
        let masks = ["front", "side"].map(|view| MaskTarget {
            view: view.into(),
            size: 64,
            hit: capture(&target, view, 64, 4., false, false).unwrap().hit,
        });
        let mut variables = [Variable {
            path: "head.radii.2".into(),
            min: 0.5,
            max: 1.5,
        }];
        let result = fit(&model, &masks, &variables, 4., 5).unwrap();
        assert!(result.before < 0.8);
        assert_eq!(result.after, 1.);
        let candidate = result.model.compile().unwrap();
        assert_eq!(
            masks[1].compare(&candidate, 4., true).unwrap().1.len(),
            64 * 64 * 4
        );
        assert!(
            masks[1]
                .compare(&model.compile().unwrap(), 4., false)
                .unwrap()
                .0
                < 0.6
        );
        variables[0].min = 0.7;
        assert!(fit(&model, &masks, &variables, 4., 5).is_err());
        assert!(fit(&model, &[], &variables, 4., 5).is_err());
    }

    #[test]
    fn projections_share_scale_and_depth_origin() {
        let list = EditList::new(Node::translate(Vec3::Z, Node::sphere(0.5)));
        let front = capture(&list, "front", 41, 4.1, true, false).unwrap();
        let mid = front.index(20, 20);
        assert!((front.depth[mid] - 30.5).abs() < 0.002);
        assert_eq!(front.normal[mid], [0., 0., 1.]);
        let side = capture(&list, "side", 41, 4.1, false, false).unwrap();
        assert_eq!(side.hit[side.index(10, 20)], 1);
        assert_eq!(side.hit[mid], 0);
        let section = capture(&list, "front", 41, 4.1, false, true).unwrap();
        assert_eq!(section.hit_fraction(), 0.);
    }

    #[test]
    fn slices_and_cuts_are_not_projections_of_uncut_solids() {
        let mut list = EditList::new(Node::sphere(1.));
        list.push(EditOp::Subtract, Node::sphere(0.75));
        let center = (33 * 33 / 2) * 4;
        for (mode, expected) in [("section", 0), ("mask", 255)] {
            let rgba = render(&list, "front", mode, 33, 3.).unwrap();
            assert_eq!(rgba[center], expected);
        }
        assert!(render(&list, "front", "mask", usize::MAX, 3.).is_err());
    }
}
