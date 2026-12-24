//! A generation is a crop of the immutable part lattice. It is written in
//! batches of 8³ bricks, never used as the input for a subsequent bake.
use super::{SculptVolume, part_cache::Bricks, selection::PART_BAND};
use sdf_core::{
    Aabb, Node, Vec3, WarpKind,
    model::{LocalEdit, Model},
};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const MAX_BRICKS: u32 = 8192; // 32 MiB at 8 bytes per sample
const MAX_EDITS: usize = 96;
const MAX_DABS: usize = 16;
const BRICK: u32 = 8;

struct Request {
    base: Arc<Node>,
    prefix: Arc<Node>,
    edits: Vec<LocalEdit>,
    area: Aabb,
    band: f64,
}

impl Request {
    fn new(model: &Model, id: &str) -> Option<Self> {
        let edits = model.part_layer(id)?;
        // Leave the trailing dabs live. Only refresh on a deformation,
        // never in the middle of a stream of individual brush stamps.
        let end = edits.iter().rposition(|e| e.as_warp().is_some())? + 1;
        if end > MAX_EDITS {
            return None;
        }
        let edits = &edits[..end];
        let mut band = PART_BAND;
        let mut area = Aabb::empty();
        let mut dabs = 0;
        for edit in edits {
            if let Some((_, _, op, _)) = edit.as_dab() {
                dabs += 1;
                // Outside this expanded sphere, the dab cannot affect a
                // distance in the output band, even through later blends.
                area = area.union(&edit.bounds().expand(PART_BAND));
                band -= op.blend();
            } else {
                area = area.union(&edit.bounds());
            }
        }
        if end - dabs < 3 || dabs > MAX_DABS || band < 0.12 || !area.is_finite() {
            return None;
        }
        let base = model.part_brick_source(id)?;
        if base.has_deformation() || base.primitive_count() < 4 {
            return None;
        }
        Some(Self {
            base: Arc::new(base),
            prefix: Arc::new(model.part_prefix(id, end)?),
            edits: edits.to_vec(),
            area,
            band,
        })
    }

    fn extends(&self, other: &Self) -> bool {
        self.base == other.base && self.edits.starts_with(&other.edits)
    }

    fn layout(&self, grid: [f32; 4]) -> Option<([f32; 3], [u32; 3])> {
        let h = f64::from(grid[3]);
        let origin = Vec3::new(grid[0] as f64, grid[1] as f64, grid[2] as f64);
        // Keep two identity samples on both sides for the transition back
        // to the base atlas, even for negative local lattice coordinates.
        let low = ((self.area.min - origin) / h).floor() - Vec3::splat(3.);
        let high = ((self.area.max - origin) / h).ceil() + Vec3::splat(4.);
        let extent = high - low;
        if !low.is_finite() || low.abs().max_element() > 1e6 || extent.max_element() > 512. {
            return None;
        }
        let tiles = extent.as_uvec3().to_array().map(|n| n.div_ceil(BRICK));
        if tiles.iter().product::<u32>() > MAX_BRICKS {
            return None;
        }
        Some(((origin + low * h).as_vec3().to_array(), tiles))
    }

    fn records(&self) -> Vec<[f32; 4]> {
        let mut data = Vec::new();
        for edit in self.edits.iter().rev() {
            let (p, r, v, k, s, kind) = if let Some(w) = edit.as_warp() {
                // Mirrored lobes act simultaneously. The identity lobe
                // already contains the overlap compensation applied by Warp.
                let (v, k, kind) = match w.lobes().next().expect("identity lobe").kind() {
                    WarpKind::Grab { delta } => (delta, 0., 0u32),
                    WarpKind::Pinch { normal, strength } => (normal, strength, 1),
                };
                (w.center(), w.radius(), v, k, w.symmetry(), kind)
            } else {
                let (p, r, op, s) = edit.as_dab().unwrap();
                (
                    p,
                    r,
                    Vec3::ZERO,
                    op.blend(),
                    s,
                    if op.is_subtract() { 3 } else { 2 },
                )
            };
            data.push(p.extend(r).as_vec4().to_array());
            data.push(v.extend(k).as_vec4().to_array());
            data.push(
                s.origin()
                    .extend(f64::from(kind * 8 + u32::from(s.axes())))
                    .as_vec4()
                    .to_array(),
            );
        }
        data
    }
}

pub(crate) struct Surface {
    request: Request,
    pub origin: [f32; 3],
    pub bindings: wgpu::BindGroup,
    bytes: u64,
}

impl Surface {
    pub fn prefix(&self) -> Arc<Node> {
        self.request.prefix.clone()
    }
    pub fn band(&self) -> f64 {
        self.request.band
    }
    pub fn count(&self) -> u32 {
        self.request.edits.len() as u32
    }
}

struct Pending {
    surface: Surface,
    group: wgpu::BindGroup,
    params: wgpu::Buffer,
    total: u32,
    next: u32,
    batch: u32,
}

impl Pending {
    fn new(
        request: Request,
        base: &Bricks,
        volume: &SculptVolume,
        device: &wgpu::Device,
        pipeline: &wgpu::ComputePipeline,
    ) -> Option<Self> {
        let grid = base.atlas.local_grid();
        let (origin, tiles) = request.layout(grid)?;
        let [width, height, depth_or_array_layers] = tiles.map(|n| n * BRICK);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("deformed part bricks"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers,
            },
            dimension: wgpu::TextureDimension::D3,
            mip_level_count: 1,
            sample_count: 1,
            format: super::FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let src = base
            .atlas
            .texture
            .as_ref()?
            .create_view(&Default::default());
        let mut data = vec![
            grid,
            [origin[0], origin[1], origin[2], PART_BAND as f32],
            [
                0.,
                request.edits.len() as f32,
                tiles[0] as f32,
                tiles[1] as f32,
            ],
        ];
        data.extend(request.records());
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("local surface operations"),
            contents: bytemuck::cast_slice(&data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("local surface bake"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&src),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&volume.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        let bindings = base.atlas.with_warp(device, volume, &view);
        let total = tiles.iter().product::<u32>();
        // Limit both tile count and the number of brush lobes evaluated.
        // Mirrored gestures can cost up to eight times a single brush.
        let lobes = request.edits.iter().map(LocalEdit::lobes).sum::<usize>() as u32;
        let batch = (12288 / lobes).clamp(16, 512);
        let surface = Surface {
            request,
            origin,
            bindings,
            bytes: u64::from(total) * 4096,
        };
        Some(Self {
            surface,
            params,
            group,
            total,
            next: 0,
            batch,
        })
    }
}

#[derive(Default)]
pub(crate) struct Cache {
    pub ready: Option<Surface>,
    pending: Option<Pending>,
    queued: Option<Request>,
    pipeline: Option<wgpu::ComputePipeline>,
}

impl Cache {
    pub fn prepare(&mut self, device: &wgpu::Device) {
        self.pipeline.get_or_insert_with(|| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("local deformed surface"),
                source: wgpu::ShaderSource::Wgsl(include_str!("surface.wgsl").into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("local deformed surface"),
                layout: None,
                module: &module,
                entry_point: Some("bake_surface"),
                compilation_options: Default::default(),
                cache: None,
            })
        });
    }

    /// Return whether the renderer already has a usable prefix, so the
    /// displacement worker can skip superseded multi-megabyte transfers.
    pub fn request(&mut self, model: &Model, id: &str) -> bool {
        let Some(next) = Request::new(model, id) else {
            self.queued = None;
            self.pending = None;
            return false;
        };
        // Finish a usable older prefix even when requests arrive faster
        // than the GPU. A divergent edit or undo cancels an obsolete bake.
        if self
            .pending
            .as_ref()
            .is_some_and(|p| !next.extends(&p.surface.request))
        {
            self.pending = None;
        }
        let covered = self.ready.as_ref().is_some_and(|s| {
            next.extends(&s.request) && next.edits.len() - s.request.edits.len() <= 3
        });
        self.queued = if self
            .ready
            .as_ref()
            .is_some_and(|s| s.request.prefix == next.prefix)
            || self
                .pending
                .as_ref()
                .is_some_and(|p| p.surface.request.prefix == next.prefix)
        {
            None
        } else {
            Some(next)
        };
        covered
    }

    pub fn bytes(&self) -> u64 {
        self.ready.as_ref().map_or(0, |s| s.bytes)
            + self.pending.as_ref().map_or(0, |p| p.surface.bytes)
    }

    pub fn base_changed(&mut self, base: &Bricks) {
        self.pending = None;
        self.ready = None;
        self.queued = self.queued.take().filter(|q| q.base == base.source);
    }

    pub fn advance(
        &mut self,
        base: &Bricks,
        volume: &SculptVolume,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<(u32, u32, u64, bool)> {
        if self.pending.is_none() {
            if self.queued.as_ref()?.base != base.source {
                return None;
            }
            let pipeline = self.pipeline.as_ref()?;
            self.pending = Pending::new(self.queued.take()?, base, volume, device, pipeline);
        }
        let job = self.pending.as_mut()?;
        let count = (job.total - job.next).min(job.batch);
        queue.write_buffer(&job.params, 32, bytemuck::bytes_of(&(job.next as f32)));
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(self.pipeline.as_ref()?);
            pass.set_bind_group(0, &job.group, &[]);
            pass.dispatch_workgroups(count, 1, 1);
        }
        queue.submit(Some(encoder.finish()));
        job.next += count;
        let done = job.next == job.total;
        let info = (job.surface.count(), job.total, job.surface.bytes, done);
        if done {
            self.ready = Some(self.pending.take()?.surface);
        }
        Some(info)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdf_core::{EditOp, Symmetry, Warp};

    fn base() -> Model {
        Model::from_json(r#"{"version":1,"parts":[
            {"id":"face","shape":"group","parts":[
                {"id":"base","shape":"sphere","radius":1},
                {"id":"eye","shape":"sphere","center":[0.3,0.2,0.8],"mirror":"x","op":"cut","radius":0.16},
                {"id":"nose","shape":"sphere","center":[0,0,0.9],"radius":0.2}
            ]}
        ]}"#).unwrap()
    }

    fn grab() -> LocalEdit {
        LocalEdit::warp(Warp::grab(-Vec3::X, 0.35, Vec3::Y * 0.1).unwrap())
    }

    #[test]
    fn crop_covers_negative_coordinates_and_respects_texture_budgets() {
        let model = base().sculpted("face", &vec![grab(); 3]).unwrap();
        let request = Request::new(&model, "face").unwrap();
        let grid = [0.125, 0., 0., 0.03125];
        let (origin, tiles) = request.layout(grid).unwrap();
        let low = Vec3::from_array(origin.map(f64::from));
        let high = low + Vec3::from_array(tiles.map(|n| f64::from(n * BRICK - 1))) * 0.03125;
        assert!((request.area.min - low).min_element() >= 3. * 0.03125);
        assert!((high - request.area.max).min_element() >= 3. * 0.03125);
        assert!(request.layout([0., 0., 0., 0.003]).is_none()); // within 512³, over 32 MiB
        assert!(request.layout([0., 0., 0., 0.001]).is_none());
    }

    #[test]
    fn trailing_dabs_stay_live_and_interleaved_dabs_must_fit_the_band_and_shader() {
        let dab = LocalEdit::dab(
            Vec3::Z,
            0.2,
            EditOp::SmoothUnion { k: 0.01 },
            Symmetry::default(),
        );
        let model = base().sculpted("face", &vec![grab(); 3]).unwrap();
        let before = Request::new(&model, "face").unwrap();
        let stamped = model
            .sculpted("face", &vec![dab.clone(); MAX_DABS])
            .unwrap();
        let after = Request::new(&stamped, "face").unwrap();
        assert_eq!(before.prefix, after.prefix);
        let full = stamped.sculpted("face", &[grab()]).unwrap();
        let next = Request::new(&full, "face").unwrap();
        assert!(next.extends(&before));
        assert!(!before.extends(&next));
        assert_eq!(next.edits.len(), MAX_DABS + 4);
        let overflow = full.sculpted("face", &[dab, grab()]).unwrap();
        assert!(Request::new(&overflow, "face").is_none());
        let wide = LocalEdit::dab(
            Vec3::Z,
            0.8,
            EditOp::SmoothSubtract { k: 0.55 },
            Symmetry::default(),
        );
        let oversmoothed = model.sculpted("face", &[wide, grab()]).unwrap();
        assert!(Request::new(&oversmoothed, "face").is_none());
    }
}
