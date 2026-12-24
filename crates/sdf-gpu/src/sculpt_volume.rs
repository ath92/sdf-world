//! A per-gesture captured scene field, evaluated on the GPU and then sampled
//! using the latest analytic inverse warp. No streaming atlas slots change.

pub(crate) mod ordered;
pub(crate) mod part_cache;
pub(crate) mod selection;
pub(crate) mod stroke;
pub(crate) mod surface;
use bytemuck::{Pod, Zeroable};
use sdf_core::{Aabb, Node, Vec3, Warp, WarpKind, revision::RevisionRef};

pub(super) const SIDE: u32 = 96;
pub(super) const TEXTURE_BYTES: u64 = 8 * (SIDE as u64).pow(3);
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RegionParams {
    grid: [f32; 4],
    disk: [f32; 4],
    warp: [f32; 4],
    motion: [f32; 4],
    scale: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Params {
    regions: [RegionParams; 8],
    flags: [u32; 4],
    stroke: stroke::Header,
}

impl Params {
    pub fn new(source: &Capture, focus: Vec3, hit_material_sampling: bool) -> Self {
        if let Some((area, h)) = source.patch {
            let mut params = Self::zeroed();
            params.flags = [0, 0, ordered::MODE, 2];
            params.regions[0].grid = (area.min - focus).as_vec3().extend(1.).to_array();
            params.regions[0].disk = (area.max - focus).as_vec3().extend(h as f32).to_array();
            return params;
        }
        if let Some(stroke) = &source.stroke {
            return stroke.params(focus, source.revision.lipschitz);
        }
        if let Some(grid) = &source.model_grid {
            return grid.params(focus, source.has_materials, hit_material_sampling);
        }
        let mut regions = [RegionParams::zeroed(); 8];
        let lobes: Vec<_> = source.warp.iter().flat_map(Warp::lobes).collect();
        for (index, bounds) in source.bounds.iter().enumerate() {
            let centre = bounds.centre - focus;
            let (warp, motion) = lobes.get(index).map_or(([0.0; 4], [0.0; 4]), |warp| {
                let p = warp.center() - focus;
                let r = warp.radius() as f32;
                match warp.kind() {
                    WarpKind::Grab { delta } => (
                        p.as_vec3().extend(r).to_array(),
                        delta.as_vec3().extend(0.0).to_array(),
                    ),
                    WarpKind::Pinch { normal, strength } => (
                        p.as_vec3().extend(-r).to_array(),
                        normal.as_vec3().extend(strength as f32).to_array(),
                    ),
                }
            });
            regions[index] = RegionParams {
                grid: centre
                    .as_vec3()
                    .extend(bounds.half_extent as f32)
                    .to_array(),
                disk: bounds
                    .normal
                    .as_vec3()
                    .extend(bounds.travel as f32)
                    .to_array(),
                warp,
                motion,
                // Both single and reflected warps have displacement gradient
                // below 0.77. Use the same conservative trilinear step bound.
                scale: [
                    bounds.spacing() as f32,
                    (0.30 / source.revision.lipschitz.max(1.0)) as f32,
                    bounds.support as f32,
                    0.0,
                ],
            };
        }
        Self {
            stroke: stroke::Header::zeroed(),
            regions,
            flags: [
                u32::from(source.has_materials),
                u32::from(source.has_materials && hit_material_sampling),
                source.bounds.len() as u32,
                0,
            ],
        }
    }
}

/// An isotropic grid over the union of the old and new operand bounds.
/// A texel halo covers the normal stencil plus trilinear filtering on both ends.
pub(super) struct ModelGrid {
    min: Vec3,
    cells: Vec3,
    spacing: f64,
    step: f32,
}

impl ModelGrid {
    pub fn new(bounds: Aabb, lipschitz: f64, pixel: f64, budget: u32) -> Option<Self> {
        let span = bounds.size().max_element();
        if !bounds.is_finite() || bounds.is_empty() || span <= 0.0 {
            return None;
        }
        // Aim for one sample per 2.5 screen pixels. Spend the budget on
        // actual dispatched workgroups, allowing longer grids on thin parts.
        let target = ((span / (pixel * 2.5)).ceil() as u32).clamp(34, SIDE - 6);
        let mut side = (target + 6).next_multiple_of(4).min(SIDE);
        let (spacing, cells) = loop {
            let spacing = span / f64::from(side - 6);
            let cells = ((bounds.size() / spacing).ceil() + 6.0).min(Vec3::splat(f64::from(side)));
            let work = (cells / 4.0).ceil() * 4.0;
            if side <= 36 || work.x * work.y * work.z <= f64::from(budget) {
                break (spacing, cells);
            }
            side -= 4;
        };
        Some(Self {
            min: bounds.center() - cells * (0.5 * spacing),
            cells,
            spacing,
            step: (0.55 / lipschitz.max(1.0)) as f32,
        })
    }

    fn params(&self, focus: Vec3, materials: bool, sampling: bool) -> Params {
        let mut params = Params::zeroed();
        let tile = &mut params.regions[0];
        tile.grid = (self.min - focus).as_vec3().extend(0.).to_array();
        tile.disk = self.cells.as_vec3().extend(0.).to_array();
        tile.scale = [self.spacing as f32, self.step, 0., 0.];
        params.flags = [u32::from(materials), u32::from(materials && sampling), 1, 1];
        params
    }

    pub fn side(&self) -> u32 {
        self.cells.max_element() as u32
    }

    /// Sub-voxel perforations otherwise flicker in and out of the sampled
    /// field as the drag grid moves. Suppress only unresolved repeated cuts
    /// in this temporary copy. The published revision retains every cutter.
    pub fn filter_detail(&self, node: &mut Node) {
        fn fine_array(node: &Node, h: f64) -> bool {
            match node {
                Node::Transform { child, .. } => fine_array(child, h),
                Node::Union(children) => children.iter().all(|n| fine_array(n, h)),
                Node::Repeat { cell, count, .. } => {
                    (0..3).any(|i| count[i] > 1 && cell[i] < 2.0 * h)
                }
                _ => false,
            }
        }
        match node {
            Node::Transform { child, .. } | Node::Deform { child, .. } => self.filter_detail(child),
            Node::Union(nodes) | Node::Intersection(nodes) => {
                for n in nodes {
                    self.filter_detail(n);
                }
            }
            Node::Difference { a, b } if fine_array(b, self.spacing) => {
                *node = *std::mem::replace(a, Box::new(Node::sphere(1.0)));
                self.filter_detail(node);
            }
            Node::Difference { a, b }
            | Node::SmoothUnion { a, b, .. }
            | Node::SmoothDifference { a, b, .. }
            | Node::SmoothIntersection { a, b, .. } => {
                self.filter_detail(a);
                self.filter_detail(b);
            }
            _ => {}
        }
    }

    pub fn domain(&self) -> Aabb {
        Aabb::new(self.min, self.min + self.cells * self.spacing)
    }

    fn extent(&self) -> wgpu::Extent3d {
        wgpu::Extent3d {
            width: self.cells.x as u32,
            height: self.cells.y as u32,
            depth_or_array_layers: self.cells.z as u32,
        }
    }
}

/// Owned by a single release. Replacing the capture automatically cancels
/// its remaining slices, even when the new gesture uses the same revision.
pub(super) struct ModelRefinement {
    grid: ModelGrid,
    next_z: u32,
    bindings: wgpu::BindGroup,
}

pub(super) struct Capture {
    pub surface_edits: u32,
    // Keep the accepted candidate itself. Its publication fence may refer
    // to an older revision while multiple releases are being coalesced.
    pub part_candidate: Option<(sdf_core::EditList, Aabb)>,
    pub part_bindings: Option<wgpu::BindGroup>,
    pub refinement: Option<ModelRefinement>,
    pub model_grid: Option<ModelGrid>,
    pub patch: Option<(Aabb, f64)>,
    pub stroke: Option<stroke::Stroke>,
    pub revision: RevisionRef,
    /// The one authored revision allowed to display this frozen source
    /// through its final warp while the clipmap refills.
    pub commit: Option<RevisionRef>,
    pub bounds: Vec<CaptureBounds>,
    pub warp: Option<Warp>,
    pub has_materials: bool,
    pub corpus: wgpu::Buffer,
    pub scene_bindings: wgpu::BindGroup,
}

impl Capture {
    pub fn accepts(&self, warp: Warp) -> bool {
        warp.lobes().count() == self.bounds.len()
            && self
                .bounds
                .iter()
                .zip(warp.lobes())
                .all(|(bounds, lobe)| bounds.accepts(lobe))
    }
}

/// Union of all possible support spheres over the disk of drag centres.
pub(super) struct CaptureBounds {
    centre: Vec3,
    normal: Vec3,
    travel: f64,
    support: f64,
    half_extent: f64,
}

impl CaptureBounds {
    pub fn new(centre: Vec3, normal: Vec3, travel: f64, support: f64) -> Option<Self> {
        // Two extra voxels on each face for centred normals and filtering.
        let half_extent = (travel + support) * f64::from(SIDE) / f64::from(SIDE - 4);
        if !centre.is_finite()
            || travel < 0.0
            || support <= 0.0
            || !(half_extent as f32).is_finite()
            || half_extent as f32 <= 0.0
        {
            return None;
        }
        Some(Self {
            centre,
            normal: normal.try_normalize()?,
            travel,
            support,
            half_extent,
        })
    }

    fn spacing(&self) -> f64 {
        2.0 * self.half_extent / f64::from(SIDE)
    }

    pub fn accepts(&self, warp: Warp) -> bool {
        // Match the disk distance in sculpt_volume_bake.wgsl. The inverse
        // map stays inside its support. Allow a little roundoff for a centre
        // computed by adding a full-strength drag to the pick.
        let offset = warp.center() - self.centre;
        let depth = offset.dot(self.normal);
        let radial = (offset - self.normal * depth).length();
        let distance = depth.hypot((radial - self.travel).max(0.0));
        distance + warp.radius() <= self.support + self.spacing() * 0.01
    }
}

pub(super) struct SculptVolume {
    pub trace_layout: wgpu::BindGroupLayout,
    pub bindings: wgpu::BindGroup,
    pub trace_pipeline: std::sync::OnceLock<wgpu::ComputePipeline>,
    pub presentation_pipeline: std::sync::OnceLock<wgpu::ComputePipeline>,
    pub capture: Option<Capture>,
    pub params: wgpu::Buffer,
    // Store the view so a new capture can bind the reusable texture for writing.
    view: wgpu::TextureView,
    bake_layout: wgpu::BindGroupLayout,
    bake_pipeline: wgpu::ComputePipeline,
    selection_pipeline: wgpu::ComputePipeline,
    texture: wgpu::Texture,
    staging: Option<wgpu::Texture>,
    sampler: wgpu::Sampler,
    capacity: u32,
}

impl SculptVolume {
    pub fn new(device: &wgpu::Device) -> Self {
        use super::clipmap::{
            sampled_texture_entry_3d, storage_entry, storage_texture_entry_3d, uniform_entry,
        };
        let texture = source_texture(device, 1);
        let view = texture.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sculpt-source-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sculpt-volume-params"),
            size: (size_of::<Params>() + stroke::CAPACITY * 32) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let trace_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sculpt-volume-trace-layout"),
            entries: &[
                uniform_entry(0),
                sampled_texture_entry_3d(1, true),
                sampled_texture_entry_3d(3, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bindings = trace_bindings(device, &trace_layout, &params, &view, &sampler);
        let bake_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sculpt-volume-capture-layout"),
            entries: &[
                uniform_entry(0),
                storage_texture_entry_3d(1, FORMAT),
                storage_entry(crate::hit_material::BINDING, true),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sculpt-volume-capture"),
            source: wgpu::ShaderSource::Wgsl(bake_shader_source().into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sculpt-volume-capture-layout"),
            bind_group_layouts: &[&bake_layout],
            push_constant_ranges: &[],
        });
        let bake_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sculpt-volume-capture"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let selection_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("selected-part-bake"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("bake_selection"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            trace_layout,
            bindings,
            params,
            view,
            bake_layout,
            bake_pipeline,
            selection_pipeline,
            trace_pipeline: Default::default(),
            presentation_pipeline: Default::default(),
            capture: None,
            texture,
            staging: None,
            sampler,
            capacity: 1,
        }
    }

    /// Allocate only as many 96³ tiles as the largest enabled combination.
    /// The pipelines and sampler remain warmed when the atlas grows.
    pub fn reserve(&mut self, device: &wgpu::Device, count: u32) -> u64 {
        if count <= self.capacity {
            return 0;
        }
        let bytes = u64::from(count - self.capacity) * TEXTURE_BYTES;
        self.texture = source_texture(device, count);
        self.view = self.texture.create_view(&Default::default());
        self.bindings = trace_bindings(
            device,
            &self.trace_layout,
            &self.params,
            &self.view,
            &self.sampler,
        );
        self.capacity = count;
        bytes
    }

    fn bake_bindings(
        &self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        corpus: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sculpt-volume-capture-bindings"),
            layout: &self.bake_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: crate::hit_material::BINDING,
                    resource: corpus.as_entire_binding(),
                },
            ],
        })
    }

    fn dispatch(
        &self,
        device: &wgpu::Device,
        bindings: &wgpu::BindGroup,
        extent: wgpu::Extent3d,
    ) -> wgpu::CommandEncoder {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sculpt-volume-capture"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sculpt-volume-capture"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.bake_pipeline);
            pass.set_bind_group(0, bindings, &[]);
            pass.dispatch_workgroups(
                extent.width.div_ceil(4),
                extent.height.div_ceil(4),
                extent.depth_or_array_layers.div_ceil(4),
            );
        }
        encoder
    }

    /// Keep the fast preview intact while filling a single spare 96³ tile.
    /// The caller accounts for the spare only on its first use.
    pub fn refine_model(&mut self, device: &wgpu::Device, grid: ModelGrid) -> u64 {
        let allocated = self.staging.is_none();
        let view = self
            .staging
            .get_or_insert_with(|| source_texture(device, 1))
            .create_view(&Default::default());
        let bindings = self.bake_bindings(device, &view, &self.capture.as_ref().unwrap().corpus);
        self.capture.as_mut().unwrap().refinement = Some(ModelRefinement {
            grid,
            next_z: 0,
            bindings,
        });
        if allocated { TEXTURE_BYTES } else { 0 }
    }

    /// Submit one slab. Queue ordering guarantees all its writes precede
    /// the final copy and the first trace using the new spacing.
    pub fn advance_model(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<bool> {
        let source = self.capture.as_ref()?;
        let job = source.refinement.as_ref()?;
        let extent = job.grid.extent();
        let mut params = job.grid.params(Vec3::ZERO, source.has_materials, false);
        params.regions[0].disk[3] = job.next_z as f32;
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        let depth = (extent.depth_or_array_layers - job.next_z).min(4);
        let mut encoder = self.dispatch(
            device,
            &job.bindings,
            wgpu::Extent3d {
                depth_or_array_layers: depth,
                ..extent
            },
        );
        let done = job.next_z + depth == extent.depth_or_array_layers;
        if done {
            encoder.copy_texture_to_texture(
                self.staging.as_ref()?.as_image_copy(),
                self.texture.as_image_copy(),
                extent,
            );
        }
        queue.submit(Some(encoder.finish()));
        let source = self.capture.as_mut().unwrap();
        if done {
            source.model_grid = source.refinement.take().map(|job| job.grid);
        } else {
            source.refinement.as_mut().unwrap().next_z += depth;
        }
        Some(done)
    }

    pub fn capture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut source: Capture,
        hit_material_sampling: bool,
    ) {
        if let Some(stroke) = &source.stroke {
            queue.write_buffer(
                &self.params,
                size_of::<Params>() as u64,
                bytemuck::cast_slice(&stroke.dabs),
            );
            if !stroke.needs_capture() {
                source.stroke.as_mut().unwrap().submitted();
                self.capture = Some(source);
                return;
            }
        }
        queue.write_buffer(
            &self.params,
            0,
            bytemuck::bytes_of(&Params::new(&source, Vec3::ZERO, hit_material_sampling)),
        );
        let bindings = self.bake_bindings(device, &self.view, &source.corpus);
        let extent = if let Some(stroke) = &source.stroke {
            stroke.extent()
        } else {
            source.model_grid.as_ref().map_or_else(
                || source_extent(source.bounds.len() as u32),
                ModelGrid::extent,
            )
        };
        let encoder = self.dispatch(device, &bindings, extent);
        queue.submit(Some(encoder.finish()));
        if let Some(stroke) = &mut source.stroke {
            stroke.submitted();
        }
        self.capture = Some(source);
    }
}

fn source_extent(count: u32) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: SIDE * if count > 1 { 2 } else { 1 },
        height: SIDE * if count > 2 { 2 } else { 1 },
        depth_or_array_layers: SIDE * if count > 4 { 2 } else { 1 },
    }
}

fn source_texture(device: &wgpu::Device, count: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sculpt-source-volume"),
        size: source_extent(count),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn trace_bindings(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    trace_with_warp(device, layout, params, view, sampler, view)
}

fn trace_with_warp(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    warp: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sculpt-volume-trace-bindings"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(warp),
            },
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

pub(super) fn bake_shader_source() -> String {
    let source = concat!(
        "struct SurfaceMaterial { coverage: f32, albedo: vec3<f32>, metalness: f32, roughness: f32, opacity: f32, };\n",
        include_str!("sculpt_volume_params.wgsl"),
        "\n",
        include_str!("sculpt_volume_bake.wgsl"),
        "\n",
    );
    crate::hit_material::append_shader(source)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_grid_obeys_screen_size_and_dispatch_budget() {
        let b = Aabb::from_center_half(Vec3::ZERO, Vec3::ONE);
        let far = ModelGrid::new(b, 1., 0.1, 120_000).unwrap();
        let near = ModelGrid::new(b, 1., 0.005, 120_000).unwrap();
        let busy = ModelGrid::new(b, 1., 0.005, 48_000).unwrap();
        assert!(near.spacing < far.spacing && near.spacing < busy.spacing);
        for (grid, budget) in [(near, 120_000), (busy, 48_000)] {
            let size = grid.extent();
            let work = [size.width, size.height, size.depth_or_array_layers]
                .map(|n| n.next_multiple_of(4));
            assert!(work.iter().product::<u32>() <= budget);
            assert!(work.iter().all(|n| *n <= SIDE));
        }
    }

    #[test]
    fn model_grid_keeps_a_halo_and_limits_work_on_thin_parts() {
        let bounds = Aabb::new(Vec3::new(-10.0, 0.0, 1.0), Vec3::new(13.0, 1.0, 1.25));
        let grid = ModelGrid::new(bounds, 1.0, 0.2, 100_000).unwrap();
        assert_eq!(grid.cells, Vec3::new(52.0, 8.0, 7.0));
        let padded = bounds.expand(3.0 * grid.spacing);
        assert!(grid.domain().min.cmple(padded.min).all());
        assert!(grid.domain().max.cmpge(padded.max).all());
        assert!(ModelGrid::new(Aabb::empty(), 1.0, 0.2, 100_000).is_none());
    }

    #[test]
    fn full_pull_fits_a_tilted_drag_disk_but_off_plane_motion_does_not() {
        let centre = Vec3::new(1.0, -4.0, 3.0);
        let normal = Vec3::new(1.0, 2.0, 3.0).normalize();
        let right = normal.cross(Vec3::Y).normalize();
        let up = right.cross(normal);
        let bounds = CaptureBounds::new(centre, normal, 0.8, 1.6).unwrap();
        for direction in [right, -up, (right + up).normalize()] {
            let delta = direction * 0.8;
            assert!(bounds.accepts(Warp::grab(centre + delta, 1.6, delta).unwrap()));
        }
        for delta in [normal * 0.1, right * 0.81] {
            assert!(!bounds.accepts(Warp::grab(centre + delta, 1.6, delta).unwrap()));
        }
    }

    #[test]
    fn stationary_support_has_a_filter_and_normal_halo() {
        let bounds = CaptureBounds::new(Vec3::ZERO, Vec3::Z, 0.0, 0.5).unwrap();
        let pinch = Warp::pinch(Vec3::ZERO, 0.5, Vec3::Y, 0.7).unwrap();
        assert!(bounds.accepts(pinch));
        assert!((bounds.half_extent - 0.5 - 2.0 * bounds.spacing()).abs() < 1e-12);
        assert!(CaptureBounds::new(Vec3::ZERO, Vec3::ZERO, 0.0, 0.5).is_none());
    }
}
