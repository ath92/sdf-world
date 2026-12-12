//! Dense-grid v0: GPU bake into a 3D R32F texture, trilinear traversal, and
//! optional exact tape refinement.

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use sdf_core::{Aabb, Camera, GBuffer, Image, Node, RenderSettings, Tape, Vec3, compile};

use crate::material::MaterialBuffer;
use crate::{
    DebugView, GpuContext, GpuFrame, create_const_buffer, create_gbuffer_texture,
    create_instr_buffer, create_texture,
};

const BAKE_WORKGROUP: (u32, u32, u32) = (4, 4, 4);
const TRACE_WORKGROUP: (u32, u32) = (8, 8);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct BakeParams {
    grid_min: [f32; 4],
    grid_extent: [f32; 4],
    resolution: [u32; 4],
    info: [u32; 4],
}

/// A cached dense sample of the scene around the cutter, including solid
/// interiors that the sparse clipmap does not store.
pub(crate) struct CutPipeField {
    pub view: wgpu::TextureView,
    bake: std::sync::OnceLock<wgpu::ComputePipeline>,
    cached: std::sync::Mutex<Option<(u64, Aabb)>>,
}

impl CutPipeField {
    const RESOLUTION: u32 = 80;

    pub fn new(device: &wgpu::Device) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf-cut-pipe-field"),
            size: wgpu::Extent3d {
                width: Self::RESOLUTION,
                height: Self::RESOLUTION,
                depth_or_array_layers: Self::RESOLUTION,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Self {
            view: texture.create_view(&Default::default()),
            bake: Default::default(),
            cached: Default::default(),
        }
    }

    pub fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Node,
        revision: u64,
        pipe: sdf_core::player::CutPipe,
    ) -> Result<Aabb, String> {
        use sdf_core::{brickmap::prune_value_exact, player::CutPipe};
        use wgpu::util::DeviceExt;

        let extent = pipe.axis.abs() * CutPipe::HALF_SPINE + Vec3::splat(CutPipe::RADIUS);
        let cutter = Aabb::from_center_half(pipe.center, extent).expand(0.05);
        let mut cached = self.cached.lock().map_err(|e| e.to_string())?;
        if let Some((number, bounds)) = *cached {
            if number == revision && bounds.contains(cutter.min) && bounds.contains(cutter.max) {
                return Ok(bounds);
            }
        }

        // Retain the bake across camera frames until the capsule leaves it.
        let bounds = Aabb::from_center_half(pipe.center, Vec3::splat(7.0));
        let scene = prune_value_exact(scene, bounds).map_err(|e| e.to_string())?;
        let tape = compile(&scene).map_err(|e| e.to_string())?;
        let instructions = create_instr_buffer(device, queue, &tape)?;
        let constants = create_const_buffer(device, queue, &tape);
        let min = bounds.min;
        let side = bounds.size().x as f32;
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sdf-cut-pipe-bake-params"),
            contents: bytemuck::bytes_of(&BakeParams {
                grid_min: [min.x as f32, min.y as f32, min.z as f32, 0.0],
                grid_extent: [side, side, side, 0.0],
                resolution: [Self::RESOLUTION, Self::RESOLUTION, Self::RESOLUTION, 0],
                info: [tape.output() as u32, 0, 0, 0],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bake = self.bake.get_or_init(|| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("sdf-cut-pipe-bake"),
                source: wgpu::ShaderSource::Wgsl(
                    crate::sampled_field_shader(
                        concat!(
                            include_str!("fbm_terrain.wgsl"),
                            "\n",
                            include_str!("tape_eval.wgsl"),
                            "\n",
                            include_str!("dense_bake.wgsl"),
                        ),
                        &["constants"],
                    )
                    .into(),
                ),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("sdf-cut-pipe-bake"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf-cut-pipe-bake"),
            layout: &bake.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: instructions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: constants.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.view),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sdf-cut-pipe-bake"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let groups = Self::RESOLUTION.div_ceil(BAKE_WORKGROUP.0);
            pass.set_pipeline(bake);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(groups, groups, groups);
        }
        queue.submit(Some(encoder.finish()));
        *cached = Some((revision, bounds));
        Ok(bounds)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct TraceParams {
    eye: [f32; 4],
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    light: [f32; 4],
    resolution: [u32; 4],
    misc: [f32; 4],
    grid_min: [f32; 4],
    grid_extent: [f32; 4],
    grid_res: [u32; 4],
    info: [u32; 4],
    step_scale: [f32; 4],
    pipe: crate::CutPipeUniform,
}

/// A dense-grid renderer bound to one tape, grid resolution, and output size.
pub struct DenseRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bake_pipeline: wgpu::ComputePipeline,
    trace_pipeline: wgpu::ComputePipeline,
    bake_bind_group: wgpu::BindGroup,
    trace_bind_group: wgpu::BindGroup,
    bake_params: wgpu::Buffer,
    trace_params: wgpu::Buffer,
    materials: MaterialBuffer,
    _grid_texture: wgpu::Texture,
    output_texture: wgpu::Texture,
    output_view: wgpu::TextureView,
    depth_texture: wgpu::Texture,
    normal_texture: wgpu::Texture,
    width: u32,
    height: u32,
    resolution: u32,
    grid_min: Vec3,
    grid_extent: Vec3,
    output_reg: u32,
    exact_refine: bool,
    step_scale: f32,
    camera_fill: f32,
}

impl DenseRenderer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tape: &Tape,
        aabb: Aabb,
        resolution: u32,
        width: u32,
        height: u32,
        exact_refine: bool,
        step_scale: f32,
    ) -> Result<Self, String> {
        if resolution < 2 || width == 0 || height == 0 {
            return Err(
                "dense grid needs at least 2 samples per axis and non-zero output".to_string(),
            );
        }
        if !aabb.is_finite() {
            return Err("dense grid requires a finite scene AABB".to_string());
        }

        let size = aabb.size();
        let side = size.max_element().max(1e-6) * 1.05;
        let center = aabb.center();
        let grid_min = center - Vec3::splat(side * 0.5);
        let grid_extent = Vec3::splat(side);

        let bake_source = format!(
            "{}\n{}\n{}",
            include_str!("fbm_terrain.wgsl"),
            include_str!("tape_eval.wgsl"),
            include_str!("dense_bake.wgsl")
        );
        let trace_source = format!(
            "{}\n{}\n{}\n{}\n{}",
            include_str!("fbm_terrain.wgsl"),
            include_str!("tape_eval.wgsl"),
            include_str!("material.wgsl"),
            include_str!("cut_pipe.wgsl"),
            include_str!("dense_trace.wgsl")
        );
        let bake_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf-dense-bake"),
            source: wgpu::ShaderSource::Wgsl(
                crate::sampled_field_shader(&bake_source, &["constants"]).into(),
            ),
        });
        let trace_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf-dense-trace"),
            source: wgpu::ShaderSource::Wgsl(
                crate::sampled_field_shader(&trace_source, &["constants"]).into(),
            ),
        });

        let bake_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf-dense-bake-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_texture_entry_3d(3),
            ],
        });
        let trace_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf-dense-trace-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                sampled_texture_entry_3d(3),
                storage_texture_entry_2d(4, wgpu::TextureFormat::Rgba8Unorm),
                storage_texture_entry_2d(5, wgpu::TextureFormat::Rgba32Float),
                storage_texture_entry_2d(6, wgpu::TextureFormat::Rgba32Float),
                MaterialBuffer::layout_entry(),
            ],
        });

        let bake_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sdf-dense-bake-pipeline"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("sdf-dense-bake-pipeline-layout"),
                    bind_group_layouts: &[&bake_layout],
                    push_constant_ranges: &[],
                }),
            ),
            module: &bake_module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let trace_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sdf-dense-trace-pipeline"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("sdf-dense-trace-pipeline-layout"),
                    bind_group_layouts: &[&trace_layout],
                    push_constant_ranges: &[],
                }),
            ),
            module: &trace_module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let bake_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-dense-bake-params"),
            size: size_of::<BakeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let trace_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-dense-trace-params"),
            size: size_of::<TraceParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let instr_buffer = create_instr_buffer(device, queue, tape)?;
        let const_buffer = create_const_buffer(device, queue, tape);

        let grid_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf-dense-grid"),
            size: wgpu::Extent3d {
                width: resolution,
                height: resolution,
                depth_or_array_layers: resolution,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let grid_view = grid_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let output_texture = create_texture(device, width, height);
        let output_view = output_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_texture = create_gbuffer_texture(device, width, height, "sdf-dense-depth");
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let normal_texture = create_gbuffer_texture(device, width, height, "sdf-dense-normal");
        let normal_view = normal_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let bake_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf-dense-bake-bindings"),
            layout: &bake_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bake_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: instr_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: const_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&grid_view),
                },
            ],
        });
        let materials = MaterialBuffer::new(device);
        let trace_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf-dense-trace-bindings"),
            layout: &trace_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: trace_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: instr_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: const_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&grid_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&output_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&normal_view),
                },
                materials.entry(),
            ],
        });

        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            bake_pipeline,
            trace_pipeline,
            bake_bind_group,
            trace_bind_group,
            bake_params,
            trace_params,
            materials,
            _grid_texture: grid_texture,
            output_texture,
            output_view,
            depth_texture,
            normal_texture,
            width,
            height,
            resolution,
            grid_min,
            grid_extent,
            output_reg: tape.output() as u32,
            exact_refine,
            step_scale,
            camera_fill: 0.0,
        })
    }

    /// Add a soft fill light that follows the render camera.
    pub fn with_camera_fill(mut self) -> Self {
        self.camera_fill = crate::CAMERA_FILL_STRENGTH;
        self
    }

    pub fn resolution(&self) -> u32 {
        self.resolution
    }

    /// Replace the world-space albedo regions used for shading.
    pub fn set_materials(&self, regions: &[sdf_core::MaterialRegion]) -> Result<(), String> {
        self.materials.write(&self.queue, regions)
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// The rendered image, for direct display (e.g. an `egui` texture).
    pub fn texture_view(&self) -> &wgpu::TextureView {
        &self.output_view
    }

    pub fn grid_min(&self) -> Vec3 {
        self.grid_min
    }

    pub fn grid_extent(&self) -> Vec3 {
        self.grid_extent
    }

    pub fn exact_refine(&self) -> bool {
        self.exact_refine
    }

    pub fn bake(&self) -> Result<(), String> {
        let params = BakeParams {
            grid_min: [
                self.grid_min.x as f32,
                self.grid_min.y as f32,
                self.grid_min.z as f32,
                1.0,
            ],
            grid_extent: [
                self.grid_extent.x as f32,
                self.grid_extent.y as f32,
                self.grid_extent.z as f32,
                0.0,
            ],
            resolution: [self.resolution, self.resolution, self.resolution, 0],
            info: [self.output_reg, 0, 0, 0],
        };
        self.queue
            .write_buffer(&self.bake_params, 0, bytemuck::bytes_of(&params));

        let groups = self.resolution.div_ceil(BAKE_WORKGROUP.0);
        let groups_y = self.resolution.div_ceil(BAKE_WORKGROUP.1);
        let groups_z = self.resolution.div_ceil(BAKE_WORKGROUP.2);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-dense-bake"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdf-dense-bake-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.bake_pipeline);
            pass.set_bind_group(0, &self.bake_bind_group, &[]);
            pass.dispatch_workgroups(groups, groups_y, groups_z);
        }
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    pub fn render(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
    ) -> Result<(), String> {
        self.render_with_cut_pipe(camera, settings, debug, None)
    }

    pub fn render_with_cut_pipe(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
        pipe: Option<sdf_core::player::CutPipe>,
    ) -> Result<(), String> {
        if settings.width as u32 != self.width || settings.height as u32 != self.height {
            return Err(format!(
                "dense renderer is {}x{}, settings are {}x{}",
                self.width, self.height, settings.width, settings.height
            ));
        }
        let forward = (camera.target - camera.eye).normalize();
        let right = forward.cross(camera.up).normalize();
        let up = right.cross(forward);
        let tan_half = (camera.fov_y * 0.5).tan();
        let aspect = self.width as f64 / self.height as f64;
        let light = Vec3::new(-0.35, 0.8, 0.45).normalize();

        let params = TraceParams {
            pipe: crate::CutPipeUniform::new(pipe, Vec3::ZERO),
            eye: [
                camera.eye.x as f32,
                camera.eye.y as f32,
                camera.eye.z as f32,
                1.0,
            ],
            forward: [forward.x as f32, forward.y as f32, forward.z as f32, 0.0],
            right: [right.x as f32, right.y as f32, right.z as f32, 0.0],
            up: [up.x as f32, up.y as f32, up.z as f32, 0.0],
            light: [
                light.x as f32,
                light.y as f32,
                light.z as f32,
                self.camera_fill,
            ],
            resolution: [self.width, self.height, debug.as_u32(), settings.max_steps],
            misc: [
                tan_half as f32,
                aspect as f32,
                settings.epsilon as f32,
                settings.max_distance as f32,
            ],
            grid_min: [
                self.grid_min.x as f32,
                self.grid_min.y as f32,
                self.grid_min.z as f32,
                1.0,
            ],
            grid_extent: [
                self.grid_extent.x as f32,
                self.grid_extent.y as f32,
                self.grid_extent.z as f32,
                0.0,
            ],
            grid_res: [
                self.resolution,
                self.resolution,
                self.resolution,
                u32::from(self.exact_refine),
            ],
            info: [self.output_reg, 0, 0, 0],
            step_scale: [self.step_scale, 0.0, 0.0, 0.0],
        };
        self.queue
            .write_buffer(&self.trace_params, 0, bytemuck::bytes_of(&params));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-dense-trace"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdf-dense-trace-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.trace_pipeline);
            pass.set_bind_group(0, &self.trace_bind_group, &[]);
            pass.dispatch_workgroups(
                self.width.div_ceil(TRACE_WORKGROUP.0),
                self.height.div_ceil(TRACE_WORKGROUP.1),
                1,
            );
        }
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    pub fn read_frame(&self) -> Result<GpuFrame, String> {
        Ok(GpuFrame {
            image: self.read_rgb()?,
            gbuffer: self.read_gbuffer()?,
        })
    }

    fn read_rgb(&self) -> Result<Image, String> {
        let bytes_per_row = (self.width * 4 + 255) & !255;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-dense-rgb-readback"),
            size: u64::from(bytes_per_row) * u64::from(self.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.copy_texture_to_buffer(&self.output_texture, &buffer, bytes_per_row)?;

        let data = self.map_buffer(&buffer)?;
        let mut pixels = Vec::with_capacity((self.width * self.height * 3) as usize);
        for row in 0..self.height {
            let start = (row * bytes_per_row) as usize;
            for x in 0..self.width {
                let i = start + (x * 4) as usize;
                pixels.push(data[i]);
                pixels.push(data[i + 1]);
                pixels.push(data[i + 2]);
            }
        }
        drop(data);
        buffer.unmap();

        let mut image = Image::new(self.width as usize, self.height as usize);
        image.pixels = pixels;
        Ok(image)
    }

    fn read_gbuffer(&self) -> Result<GBuffer, String> {
        let depth_hit = self.read_rgba32f(&self.depth_texture, "dense-depth")?;
        let normal = self.read_rgba32f(&self.normal_texture, "dense-normal")?;
        let mut gbuffer = GBuffer::new(self.width as usize, self.height as usize);
        for i in 0..gbuffer.pixel_count() {
            let d = depth_hit[i];
            gbuffer.depth[i] = d[0];
            gbuffer.hit[i] = u8::from(d[1] > 0.5);
            gbuffer.steps[i] = d[2].max(0.0) as u32;
            gbuffer.sdf[i] = d[3];
            let n = normal[i];
            gbuffer.normal[i] = [n[0], n[1], n[2]];
        }
        Ok(gbuffer)
    }

    fn read_rgba32f(&self, texture: &wgpu::Texture, label: &str) -> Result<Vec<[f32; 4]>, String> {
        let bytes_per_row = (self.width * 16 + 255) & !255;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: u64::from(bytes_per_row) * u64::from(self.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.copy_texture_to_buffer(texture, &buffer, bytes_per_row)?;
        let data = self.map_buffer(&buffer)?;

        let mut out = Vec::with_capacity((self.width * self.height) as usize);
        for row in 0..self.height {
            let start = (row * bytes_per_row) as usize;
            for x in 0..self.width {
                let i = start + (x * 16) as usize;
                let f = |offset: usize| {
                    f32::from_le_bytes([
                        data[i + offset],
                        data[i + offset + 1],
                        data[i + offset + 2],
                        data[i + offset + 3],
                    ])
                };
                out.push([f(0), f(4), f(8), f(12)]);
            }
        }
        drop(data);
        buffer.unmap();
        Ok(out)
    }

    fn copy_texture_to_buffer(
        &self,
        texture: &wgpu::Texture,
        buffer: &wgpu::Buffer,
        bytes_per_row: u32,
    ) -> Result<(), String> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-dense-copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    fn map_buffer<'a>(&self, buffer: &'a wgpu::Buffer) -> Result<wgpu::BufferView<'a>, String> {
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| format!("readback poll failed: {e:?}"))?;
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(format!("readback map failed: {e:?}")),
            Err(e) => return Err(format!("readback channel failed: {e}")),
        }
        Ok::<_, String>(slice.get_mapped_range())
    }
}

impl GpuContext {
    pub fn dense_renderer(
        &self,
        scene: &Node,
        resolution: u32,
        width: u32,
        height: u32,
        exact_refine: bool,
    ) -> Result<DenseRenderer, String> {
        let tape = compile(scene).map_err(|e| format!("compile: {e}"))?;
        DenseRenderer::new(
            &self.device,
            &self.queue,
            &tape,
            scene.aabb(),
            resolution,
            width,
            height,
            exact_refine,
            1.0 / scene.lipschitz().max(1.0) as f32,
        )
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: if read_only {
                wgpu::BufferBindingType::Storage { read_only: true }
            } else {
                wgpu::BufferBindingType::Storage { read_only: false }
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_texture_entry_3d(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::R32Float,
            view_dimension: wgpu::TextureViewDimension::D3,
        },
        count: None,
    }
}

fn storage_texture_entry_2d(
    binding: u32,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn sampled_texture_entry_3d(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}
