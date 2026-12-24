//! Derived data only. Don't feed approximations into picking, persistence,
//! undo, the reference evaluator or the published world.
use sdf_core::{Aabb, DeformField, EditList, Node, Vec3, Warp, model::Model};
use std::sync::Arc;

const MAX_WORDS: usize = 2 * 1024 * 1024;
const MAX_RUN: usize = 32;

#[derive(Clone)]
pub(crate) struct Warps {
    sequence: Vec<Warp>,
    field: Arc<DeformField>,
}

fn error(warps: &[Warp], candidate: &DeformField, tolerance: f64) -> Option<f64> {
    // Stratified probes away from lattice vertices, with extra samples
    // through each lobe. This is a measured error, not a proof of a maximum.
    let mut worst = 0.0_f64;
    let mut probe = |p: Vec3| {
        let q = warps.iter().rev().fold(p, |q, w| w.map(q));
        worst = worst.max(candidate.map(p).distance(q));
        (worst <= tolerance).then_some(())
    };
    let area = warps
        .iter()
        .fold(Aabb::empty(), |a, w| a.union(&w.support()));
    for z in 0..15 {
        for y in 0..15 {
            for x in 0..15 {
                let t =
                    (Vec3::new(x as f64, y as f64, z as f64) + Vec3::new(0.31, 0.57, 0.79)) / 15.;
                probe(area.min + area.size() * t)?;
            }
        }
    }
    for w in warps.iter().flat_map(Warp::lobes) {
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            for i in -10..=10 {
                probe(w.center() + axis * (i as f64 * w.radius() / 10.))?;
            }
        }
    }
    Some(worst)
}

/// Run in a geometry worker. Keep the most recent uninterrupted span of
/// pulls and test a finer displacement lattice if the coarse one misses.
pub fn plan_part_warps(model: &Model, id: &str, h: f64) -> Vec<u32> {
    let Some(run) = model.part_warp_runs(id).pop() else {
        return vec![];
    };
    if !h.is_finite() || h <= 0. || run.len() > MAX_RUN {
        return vec![];
    }
    let tolerance = (h * 0.65).min(0.012);
    let extent = run
        .iter()
        .fold(Aabb::empty(), |a, w| a.union(&w.support()))
        .size()
        .max_element();
    for cells in [40., 76.] {
        let spacing = (extent / cells).clamp(0.001, 1.);
        let Some(field) =
            DeformField::sampled_preview(&run, spacing, |v| half::f16::from_f32(v).to_f32())
        else {
            continue;
        };
        if field.lipschitz() >= 8. || field.bricks().count() > 160 {
            continue;
        }
        let Some(err) = error(&run, &field, tolerance) else {
            continue;
        };
        let mut words = vec![run.len() as u32, (err as f32).to_bits()];
        let lattice = field.encode_lattice_words();
        words.push(lattice.len() as u32);
        words.extend(lattice);
        // Keep texture packing in the worker. Error probes, bounds and
        // texture filtering all use the same half-precision samples.
        if let Some((origin, size)) = dense_grid(&field) {
            let start = words.len();
            words.resize(start + 2 * size.iter().product::<usize>(), 0);
            for (key, samples) in field.bricks() {
                for (i, d) in samples.iter().enumerate() {
                    if *d == [0.; 3] {
                        continue;
                    }
                    let [x, y, z] = std::array::from_fn(|axis| {
                        (16 * key[axis] + ((i >> (4 * axis)) & 15) as i32 - origin[axis]) as usize
                    });
                    let j = start + 2 * (x + size[0] * (y + size[1] * z));
                    let [a, b, c] = d.map(|v| u32::from(half::f16::from_f32(v).to_bits()));
                    words[j] = a | (b << 16);
                    words[j + 1] = c;
                }
            }
        }
        if words.len() <= MAX_WORDS + 2 * 650_000 {
            return words;
        }
    }
    vec![]
}

// A zero halo makes clamped hardware interpolation identical to a
// sparse array with zero displacement outside the occupied samples.
fn dense_grid(field: &DeformField) -> Option<([i32; 3], [usize; 3])> {
    let a = field.support();
    if !a.is_finite() || a.is_empty() {
        return None;
    }
    let low = (a.min / field.spacing()).floor().as_ivec3();
    let size = (a.max / field.spacing()).ceil().as_ivec3() - low;
    if size.min_element() < 1 || size.max_element() > 100 {
        return None;
    }
    let size = size.to_array().map(|n| n as usize + 1);
    (size.iter().product::<usize>() <= 650_000).then_some((low.to_array(), size))
}

pub(crate) struct WarpTexture {
    pub field: Arc<DeformField>,
    pub grid: [f32; 4],
    pub view: wgpu::TextureView,
    pub bytes: u64,
}

impl Warps {
    pub fn upload(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        words: &[u32],
    ) -> Option<WarpTexture> {
        let (origin, size) = dense_grid(&self.field)?;
        let data = words.get(3 + words[2] as usize..)?;
        if data.len() != 2 * size.iter().product::<usize>() {
            return None;
        }
        let [width, height, depth_or_array_layers] = size.map(|n| n as u32);
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("part displacement"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: super::FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8 * width),
                rows_per_image: Some(height),
            },
            extent,
        );
        let [x, y, z] = origin.map(|i| i as f32);
        Some(WarpTexture {
            field: self.field.clone(),
            grid: [x, y, z, self.field.spacing() as f32],
            view: texture.create_view(&Default::default()),
            bytes: (data.len() * 4) as u64,
        })
    }
}

impl Warps {
    pub fn from_plan(model: &Model, id: &str, words: &[u32]) -> Option<Self> {
        let sequence = model.part_warp_runs(id).pop()?;
        if words.len() > MAX_WORDS + 2 * 650_000 || sequence.len() != *words.first()? as usize {
            return None;
        }
        let end = 3usize.checked_add(*words.get(2)? as usize)?;
        if end > MAX_WORDS {
            return None;
        }
        let field = DeformField::decode_lattice_words(words.get(3..end)?).ok()?;
        Some(Self {
            sequence,
            field: Arc::new(field),
        })
    }

    fn matches<'a>(&self, mut n: &'a Node) -> Option<&'a Node> {
        for w in self.sequence.iter().rev() {
            let Node::Deform { field, child } = n else {
                return None;
            };
            if field.recent() != [*w] || field.bricks().next().is_some() {
                return None;
            }
            n = child;
        }
        Some(n)
    }

    // Only fold contiguous nested maps. An intervening Boolean always
    // terminates matching, even for an identical sequence on both sides.
    pub fn apply(&self, n: &mut Node) -> bool {
        if let Some(inner) = self.matches(n) {
            *n = Node::Deform {
                field: self.field.clone(),
                child: Box::new(inner.clone()),
            };
            return true;
        }
        match n {
            Node::Deform { child, .. }
            | Node::Transform { child, .. }
            | Node::Mirror { child, .. } => self.apply(child),
            Node::Union(nodes) | Node::Intersection(nodes) => {
                let mut changed = false;
                for child in nodes {
                    changed |= self.apply(child);
                }
                changed
            }
            Node::Difference { a, b }
            | Node::SmoothUnion { a, b, .. }
            | Node::SmoothDifference { a, b, .. }
            | Node::SmoothIntersection { a, b, .. } => self.apply(a) | self.apply(b),
            _ => false,
        }
    }

    pub fn preview(&self, list: &EditList) -> Option<EditList> {
        let mut next = None;
        for (i, e) in list.edits().iter().enumerate() {
            if !e.node.has_deformation() {
                continue;
            }
            let mut node = e.node.clone();
            // The outermost wrapper belongs to World.
            let n = match &mut node {
                Node::Deform { child, .. } => child.as_mut(),
                n => n,
            };
            if self.apply(n) {
                next.get_or_insert_with(|| list.clone())
                    .replace_node(i, node);
            }
        }
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdf_core::{EditOp, model::LocalEdit};
    #[test]
    fn consolidated_prefix_preserves_cuts_and_newer_pulls() {
        let model = Model::from_json(
            r#"{"version":1,"parts":[{"id":"cheek","shape":"sphere","radius":0.8}]}"#,
        )
        .unwrap();
        let p = Vec3::Z * 0.8;
        let w = LocalEdit::warp(Warp::grab(p, 0.65, Vec3::Y * 0.21).unwrap());
        let cut = LocalEdit::dab(
            p,
            0.16,
            EditOp::SmoothSubtract { k: 0.03 },
            Default::default(),
        );
        let first = model.sculpted("cheek", &[w.clone(), w.clone()]).unwrap();
        let words = plan_part_warps(&first, "cheek", 0.018);
        let cache = Warps::from_plan(&first, "cheek", &words).unwrap();
        let split = model
            .sculpted("cheek", &[w.clone(), cut.clone(), w.clone()])
            .unwrap();
        assert!(cache.preview(&split.compile().unwrap()).is_none());
        let next = first.sculpted("cheek", &[cut, w]).unwrap();
        let list = next.compile().unwrap();
        let preview = cache.preview(&list).unwrap();
        assert!(cache.preview(&model.compile().unwrap()).is_none());
        for i in -10..=10 {
            for j in -10..=10 {
                let q = p + Vec3::new(i as f64 * 0.04, j as f64 * 0.05, 0.02);
                assert!((preview.eval(q) - list.eval(q)).abs() < 0.012);
            }
        }
        let area = Aabb::from_center_half(p, Vec3::splat(0.5));
        assert!(super::super::ordered::patch(&preview, area).is_some());
        assert!(plan_part_warps(&first, "cheek", 1e-12).is_empty());
    }
}

/// Groups, including their mirrored occurrences, share this local geometry.
/// A new plan is staged separately. Live captures pin the old bind group.
pub(crate) struct Bricks {
    pub source: Arc<Node>,
    pub atlas: super::selection::Selection,
}
