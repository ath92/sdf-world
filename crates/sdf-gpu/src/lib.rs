//! Phase 1 GPU teacher: WGSL tape interpreter + compute-shader sphere tracer.
//!
//! This is a native/WebGPU-ready GPU path, but the headless helpers here use
//! blocking readback (native-only). The shader itself is portable WGSL.

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use sdf_core::{Camera, GBuffer, Image, MaterialRegion, Node, RenderSettings, Tape, Vec3, compile};

pub const MAX_REGS: u32 = 128;

mod brickmap;
mod classify;
mod clipmap;
pub(crate) mod clipmap_bake;
mod deform;
mod dense;
pub(crate) mod edit_bake;
mod gpu_timers;
mod hit_material;
mod material;
mod sculpt_volume;
pub use brickmap::{
    BakeSource, BrickmapConfig, BrickmapRenderMode, BrickmapRenderer, BrickmapStats, RebakeStats,
    TraceCounters,
};
pub use clipmap::{
    ClassifierCompletion, ClassifierSubmission, ClassifyMode, ClipmapCounters,
    ClipmapMaterialSampling, ClipmapNormalSource, ClipmapRenderConfig, ClipmapRenderer,
    ClipmapStats, ClipmapTraceWork, CommittedPreview, LevelBakeStats, MAX_SPHERE_ACTORS,
    ModelPreviewQuality, PinnedDetail, PrimaryHit, ShadowSettings, SphereActor, StreamStep,
    atlas_side_for_limits,
};
pub use dense::DenseRenderer;
pub use gpu_timers::{GpuSpan, GpuSpanKind, GpuTimers};
pub use sculpt_volume::part_cache::plan_part_warps;
pub use sculpt_volume::selection::{plan_part_bricks, plan_project_selection, plan_selection};

// WGSL storage arrays cannot be passed to ordinary functions in portable WebGPU.
fn sampled_field_shader(source: &str, constant_buffers: &[&str]) -> String {
    let mut result = String::from(include_str!("tape_ops.wgsl"));
    result.push_str(source);
    // Clipmap entry points set this to their world voxel spacing. The other
    // interpreters evaluate the finest available asset level.
    result.push_str("\nvar<private> asset_sample_spacing: f32;\n");
    for buffer in constant_buffers {
        result.push_str(&format!(
            "\nfn load_{buffer}(index: u32) -> f32 {{ return {buffer}[index]; }}\n"
        ));
        result.push_str(&include_str!("sampled_field.wgsl").replace("FIELD_DATA", buffer));
    }
    result
}

const CAMERA_FILL_STRENGTH: f32 = 0.45;
use material::MaterialBuffer;

/// Pack one tape instruction into two `u32` words for the GPU.
///
/// `word0 = op | dst << 8 | a << 16 | b << 24`, `word1 = imm`. The interpreter
/// decodes with bit operations, so the tape traffic is 8 bytes per instruction
/// instead of the 20 bytes of the host struct.
pub(crate) use brickmap::GpuTapeInfo;

pub(crate) fn pack_instr(instr: &sdf_core::Instr) -> [u32; 2] {
    [
        instr.op as u32
            | ((instr.dst as u32) << 8)
            | ((instr.a as u32) << 16)
            | ((instr.b as u32) << 24),
        instr.imm,
    ]
}

/// Pack a whole tape into the flat word array the shaders read.
pub(crate) fn pack_tape(tape: &Tape) -> Vec<u32> {
    let mut words = Vec::with_capacity(tape.instruction_count() * 2);
    for instr in tape.instrs() {
        words.extend_from_slice(&pack_instr(instr));
    }
    words
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CutPipeUniform {
    center: [f32; 4],
    axis: [f32; 4],
}

impl CutPipeUniform {
    fn new(pipe: Option<sdf_core::player::CutPipe>, origin: Vec3) -> Self {
        use sdf_core::player::CutPipe;

        pipe.map_or_else(Self::zeroed, |pipe| {
            let center = pipe.center - origin;
            Self {
                center: [
                    center.x as f32,
                    center.y as f32,
                    center.z as f32,
                    CutPipe::RADIUS as f32,
                ],
                axis: [
                    pipe.axis.x as f32,
                    pipe.axis.y as f32,
                    pipe.axis.z as f32,
                    CutPipe::HALF_SPINE as f32,
                ],
            }
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Params {
    eye: [f32; 4],
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    light: [f32; 4],
    // width, height, debug, max_steps
    resolution: [u32; 4],
    // tan(fov/2), aspect, epsilon, max_distance
    misc: [f32; 4],
    // step_scale, 0, 0, 0
    misc2: [f32; 4],
    // output_register, register_count, 0, 0
    misc3: [u32; 4],
    pipe: crate::CutPipeUniform,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DebugView {
    Shaded = 0,
    Depth = 1,
    Normal = 2,
    Steps = 3,
    HitMask = 4,
    Sdf = 5,
    /// Clipmap-only: colour the hit by owning level. Other backends fall back
    /// to the SDF view.
    Level = 6,
    /// Clipmap-only: colour bricks by the stream publication that baked them.
    BrickUpdates = 7,
    /// Clipmap-only: sun visibility from the single shadow ray.
    Shadow = 8,
    /// Clipmap-only: draw brick boundaries and distinguish pinned detail,
    /// camera-streamed levels, and fixed geometry.
    BrickResidency = 9,
}

impl DebugView {
    pub const ALL: [Self; 10] = [
        Self::Shaded,
        Self::Depth,
        Self::Normal,
        Self::Steps,
        Self::HitMask,
        Self::Sdf,
        Self::Level,
        Self::BrickUpdates,
        Self::Shadow,
        Self::BrickResidency,
    ];

    pub fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "shaded" => Some(Self::Shaded),
            "depth" => Some(Self::Depth),
            "normal" => Some(Self::Normal),
            "steps" => Some(Self::Steps),
            "hit" | "hitmask" => Some(Self::HitMask),
            "sdf" => Some(Self::Sdf),
            "level" | "levels" => Some(Self::Level),
            "updates" | "brick-updates" => Some(Self::BrickUpdates),
            "shadow" | "shadows" => Some(Self::Shadow),
            "bricks" => Some(Self::BrickResidency),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Shaded => "Shaded",
            Self::Depth => "Depth",
            Self::Normal => "Normal",
            Self::Steps => "Steps",
            Self::HitMask => "Hit / miss",
            Self::Sdf => "SDF at hit",
            Self::Level => "Clipmap level",
            Self::BrickUpdates => "Brick updates",
            Self::Shadow => "Sun shadow",
            Self::BrickResidency => "Brick residency",
        }
    }
}

/// A GPU teacher bound to one tape and one output size.
pub struct GpuTeacher {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    params_buffer: wgpu::Buffer,
    materials: MaterialBuffer,
    instr_buffer: wgpu::Buffer,
    const_buffer: wgpu::Buffer,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    normal_texture: wgpu::Texture,
    normal_view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
    step_scale: f32,
    camera_fill: f32,
    output_reg: u32,
    registers: u32,
}

impl GpuTeacher {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tape: &Tape,
        width: u32,
        height: u32,
        step_scale: f32,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("GPU teacher size must be non-zero".to_string());
        }
        let source = concat!(
            include_str!("fbm_terrain.wgsl"),
            "\n",
            include_str!("tape_eval.wgsl"),
            "\n",
            include_str!("material.wgsl"),
            "\n",
            include_str!("cut_pipe.wgsl"),
            include_str!("teacher.wgsl"),
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf-teacher"),
            source: wgpu::ShaderSource::Wgsl(sampled_field_shader(source, &["constants"]).into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf-teacher-bindings"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                MaterialBuffer::layout_entry(),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sdf-teacher-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sdf-teacher-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-teacher-params"),
            size: size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let texture = create_texture(device, width, height);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_texture = create_gbuffer_texture(device, width, height, "sdf-teacher-depth");
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let normal_texture = create_gbuffer_texture(device, width, height, "sdf-teacher-normal");
        let normal_view = normal_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let instr_buffer = create_instr_buffer(device, queue, tape)?;
        let const_buffer = create_const_buffer(device, queue, tape);
        let output_reg = tape.output() as u32;
        let registers = tape.register_count() as u32;
        let materials = MaterialBuffer::new(device);
        let bind_group = create_bind_group(
            device,
            &bind_group_layout,
            &params_buffer,
            &materials,
            &instr_buffer,
            &const_buffer,
            [&view, &depth_view, &normal_view],
        );

        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            pipeline,
            bind_group_layout,
            params_buffer,
            materials,
            instr_buffer,
            const_buffer,
            texture,
            view,
            depth_texture,
            depth_view,
            normal_texture,
            normal_view,
            bind_group,
            width,
            height,
            step_scale,
            camera_fill: 0.0,
            output_reg,
            registers,
        })
    }

    /// Add a soft fill light that follows the render camera.
    pub fn with_camera_fill(mut self) -> Self {
        self.camera_fill = crate::CAMERA_FILL_STRENGTH;
        self
    }

    /// Replace the world-space albedo regions used for shading.
    pub fn set_materials(&self, regions: &[MaterialRegion]) -> Result<(), String> {
        self.materials.write(&self.queue, regions)
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn texture_view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Replace the tape without recreating the pipeline.
    pub fn set_tape(&mut self, tape: &Tape, step_scale: f32) -> Result<(), String> {
        let instr_buffer = create_instr_buffer(&self.device, &self.queue, tape)?;
        let const_buffer = create_const_buffer(&self.device, &self.queue, tape);
        self.instr_buffer = instr_buffer;
        self.const_buffer = const_buffer;
        self.step_scale = step_scale;
        self.output_reg = tape.output() as u32;
        self.registers = tape.register_count() as u32;
        self.bind_group = create_bind_group(
            &self.device,
            &self.bind_group_layout,
            &self.params_buffer,
            &self.materials,
            &self.instr_buffer,
            &self.const_buffer,
            [&self.view, &self.depth_view, &self.normal_view],
        );
        Ok(())
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 || (width == self.width && height == self.height) {
            return;
        }
        self.texture = create_texture(&self.device, width, height);
        self.view = self
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.depth_texture =
            create_gbuffer_texture(&self.device, width, height, "sdf-teacher-depth");
        self.depth_view = self
            .depth_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.normal_texture =
            create_gbuffer_texture(&self.device, width, height, "sdf-teacher-normal");
        self.normal_view = self
            .normal_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.width = width;
        self.height = height;
        self.bind_group = create_bind_group(
            &self.device,
            &self.bind_group_layout,
            &self.params_buffer,
            &self.materials,
            &self.instr_buffer,
            &self.const_buffer,
            [&self.view, &self.depth_view, &self.normal_view],
        );
    }

    /// Encode and submit one teacher frame. The output is left in the texture;
    /// call [`read_rgb`](Self::read_rgb) for a CPU copy.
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
        let forward = (camera.target - camera.eye).normalize();
        let right = forward.cross(camera.up).normalize();
        let up = right.cross(forward);
        let tan_half = (camera.fov_y * 0.5).tan();
        let aspect = self.width as f64 / self.height as f64;
        let light = Vec3::new(-0.35, 0.8, 0.45).normalize();

        let params = Params {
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
            misc2: [self.step_scale, 0.0, 0.0, 0.0],
            misc3: [self.output_reg, self.registers, 0, 0],
        };
        self.queue
            .write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&params));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-teacher"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdf-teacher"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(
                (self.width.div_ceil(8)).max(1),
                (self.height.div_ceil(8)).max(1),
                1,
            );
        }
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Copy the output texture back and return a tightly packed RGB image.
    pub fn read_rgb(&self) -> Result<Image, String> {
        let bytes_per_row = (self.width * 4 + 255) & !255;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-teacher-readback"),
            size: u64::from(bytes_per_row) * u64::from(self.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-teacher-copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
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

        let data = slice.get_mapped_range();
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

    /// Copy the one-pass hit/depth/normal buffers back to the CPU.
    pub fn read_gbuffer(&self) -> Result<GBuffer, String> {
        let depth_hit = self.read_rgba32f(&self.depth_texture, "depth")?;
        let normal = self.read_rgba32f(&self.normal_texture, "normal")?;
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

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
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

        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| format!("{label} readback poll failed: {e:?}"))?;
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(format!("{label} readback map failed: {e:?}")),
            Err(e) => return Err(format!("{label} readback channel failed: {e}")),
        }

        let data = slice.get_mapped_range();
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
}

pub(crate) fn create_gbuffer_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    label: &str,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

pub(crate) fn create_texture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sdf-teacher-output"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn create_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    materials: &MaterialBuffer,
    instrs: &wgpu::Buffer,
    constants: &wgpu::Buffer,
    views: [&wgpu::TextureView; 3],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sdf-teacher"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: instrs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: constants.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(views[0]),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(views[1]),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(views[2]),
            },
            materials.entry(),
        ],
    })
}

pub(crate) fn create_instr_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tape: &Tape,
) -> Result<wgpu::Buffer, String> {
    if tape.register_count() as u32 > MAX_REGS {
        return Err(format!(
            "tape uses {} registers, GPU teacher supports {MAX_REGS}",
            tape.register_count()
        ));
    }
    let mut words = pack_tape(tape);
    if words.is_empty() {
        words.push(0);
    }
    let contents = bytemuck::cast_slice(&words);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sdf-teacher-instrs"),
        size: contents.len().max(4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, contents);
    Ok(buffer)
}

pub(crate) fn create_const_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tape: &Tape,
) -> wgpu::Buffer {
    let mut constants: Vec<f32> = tape.constants().iter().map(|&v| v as f32).collect();
    if constants.is_empty() {
        constants.push(0.0);
    }
    let contents = bytemuck::cast_slice(&constants);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sdf-teacher-constants"),
        size: contents.len() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, contents);
    buffer
}

/// A rendered RGB image plus its one-pass G-buffer.
#[derive(Clone, Debug)]
pub struct GpuFrame {
    pub image: Image,
    pub gbuffer: GBuffer,
}

/// Headless GPU context for tests and the CLI.
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
}

/// Device features that let the renderer record GPU timestamps.
///
/// Enabled for profiling or the world-page streaming budget, limited to what the adapter
/// actually offers, so a device request never fails because profiling was asked
/// for on hardware without timestamp support.
pub fn timestamp_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    if !gpu_timing_requested() {
        return wgpu::Features::empty();
    }
    let needed = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    adapter.features() & needed
}

pub(crate) fn gpu_timing_requested() -> bool {
    std::env::var_os("SDF_GPU_TIMESTAMPS").is_some()
        || std::env::var("SDF_STREAM_WORLD_PAGES").as_deref() == Ok("1")
}

impl GpuContext {
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        Self::from_instance(&instance)
    }

    /// Create a context backed specifically by Metal.
    ///
    /// Metal verification has no CPU or software-rasterizer fallback: if no
    /// Metal adapter is available this returns an error instead of degrading.
    pub fn new_metal() -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..Default::default()
        });
        let ctx = Self::from_instance(&instance)?;
        if ctx.adapter_info.backend != wgpu::Backend::Metal {
            return Err(format!(
                "Metal adapter required, got {:?} ({})",
                ctx.adapter_info.backend, ctx.adapter_info.name
            ));
        }
        Ok(ctx)
    }

    fn from_instance(instance: &wgpu::Instance) -> Result<Self, String> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .map_err(|e| format!("no GPU adapter: {e:?}"))?;
        let adapter_info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdf-gpu"),
            required_features: timestamp_features(&adapter),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("GPU device: {e:?}"))?;
        Ok(Self {
            device,
            queue,
            adapter_info,
        })
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    /// Block until submitted GPU work finishes.
    pub fn wait(&self) -> Result<(), String> {
        self.device
            .poll(wgpu::PollType::Wait)
            .map(|_| ())
            .map_err(|e| format!("GPU poll failed: {e:?}"))
    }

    pub fn render_scene(
        &self,
        scene: &Node,
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
    ) -> Result<Image, String> {
        self.render_scene_with_materials(scene, &[], camera, settings, debug)
    }

    /// Render once using world-space albedo regions.
    pub fn render_scene_with_materials(
        &self,
        scene: &Node,
        materials: &[MaterialRegion],
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
    ) -> Result<Image, String> {
        let teacher = self.teacher_for(scene, settings)?;
        if !materials.is_empty() {
            teacher.set_materials(materials)?;
        }
        teacher.render(camera, settings, debug)?;
        teacher.read_rgb()
    }

    /// Render once and return both the RGB image and the G-buffer.
    pub fn render_scene_gbuffer(
        &self,
        scene: &Node,
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
    ) -> Result<GpuFrame, String> {
        let teacher = self.teacher_for(scene, settings)?;
        teacher.render(camera, settings, debug)?;
        let image = teacher.read_rgb()?;
        let gbuffer = teacher.read_gbuffer()?;
        Ok(GpuFrame { image, gbuffer })
    }

    fn teacher_for(&self, scene: &Node, settings: &RenderSettings) -> Result<GpuTeacher, String> {
        let tape = compile(scene).map_err(|e| format!("compile: {e}"))?;
        let step_scale = 1.0 / scene.lipschitz().max(1.0);
        GpuTeacher::new(
            &self.device,
            &self.queue,
            &tape,
            settings.width as u32,
            settings.height as u32,
            step_scale as f32,
        )
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn opcode_numbers_match_core() {
        use sdf_core::Op::*;
        let expected = [
            (InputX, 0u32),
            (InputY, 1),
            (InputZ, 2),
            (Const, 3),
            (Add, 4),
            (Sub, 5),
            (Mul, 6),
            (Div, 7),
            (Neg, 8),
            (Abs, 9),
            (Sqrt, 10),
            (Square, 11),
            (Min, 12),
            (Max, 13),
            (SmoothMin, 14),
            (SmoothMax, 15),
            (Copy, 16),
            (Floor, 17),
        ];
        for (op, value) in expected {
            assert_eq!(op as u32, value);
        }
    }
}
