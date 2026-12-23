//! A per-gesture captured scene field, evaluated on the GPU and then sampled
//! using the latest analytic inverse warp. No streaming atlas slots change.

use bytemuck::{Pod, Zeroable};
use sdf_core::{Vec3, Warp, WarpKind, revision::RevisionRef};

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
}

impl Params {
    pub fn new(source: &Capture, focus: Vec3, hit_material_sampling: bool) -> Self {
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

pub(super) struct Capture {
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
    texture: wgpu::Texture,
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
            size: size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let trace_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sculpt-volume-trace-layout"),
            entries: &[
                uniform_entry(0),
                sampled_texture_entry_3d(1, true),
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
        Self {
            trace_layout,
            bindings,
            params,
            view,
            bake_layout,
            bake_pipeline,
            trace_pipeline: Default::default(),
            presentation_pipeline: Default::default(),
            capture: None,
            texture,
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

    pub fn capture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: Capture,
        hit_material_sampling: bool,
    ) {
        queue.write_buffer(
            &self.params,
            0,
            bytemuck::bytes_of(&Params::new(&source, Vec3::ZERO, hit_material_sampling)),
        );
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sculpt-volume-capture-bindings"),
            layout: &self.bake_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.view),
                },
                wgpu::BindGroupEntry {
                    binding: crate::hit_material::BINDING,
                    resource: source.corpus.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sculpt-volume-capture"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sculpt-volume-capture"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.bake_pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            let extent = source_extent(source.bounds.len() as u32);
            pass.dispatch_workgroups(
                extent.width.div_ceil(4),
                extent.height.div_ceil(4),
                extent.depth_or_array_layers.div_ceil(4),
            );
        }
        queue.submit(Some(encoder.finish()));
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
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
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
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sculpt-volume-trace-bindings"),
        layout,
        entries: &[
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
