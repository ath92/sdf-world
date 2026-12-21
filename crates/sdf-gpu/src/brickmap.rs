//! Sparse brickmap renderer (Phase 4).
//!
//! CPU planning lives in `sdf-core::brickmap`; this module owns the R8 atlas,
//! the GPU bake, and the fixed-tree traversal.

use std::mem::size_of;
use web_time::Instant;

use bytemuck::{Pod, Zeroable};
use sdf_core::SlotAllocator;
use sdf_core::brickmap::TRACE_SCAN_H;
use sdf_core::brickmap::{
    BrickPlan, BrickTree, BrickTreeNode, BrickmapBuild, DeduplicatedPrunedTapes, TREE_NODE_COUNT,
    build_brickmap,
};
use sdf_core::{Aabb, Camera, GBuffer, Image, Node, RenderSettings, Tape, Vec3, compile};

use crate::material::MaterialBuffer;
use crate::{
    DebugView, GpuContext, GpuFrame, create_const_buffer, create_gbuffer_texture,
    create_instr_buffer, create_texture, pack_instr,
};

const TRACE_WORKGROUP: (u32, u32) = (8, 8);
const ATLAS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
const BRICK_MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct BakeParams {
    pub(crate) grid_min: [f32; 4],
    pub(crate) grid_extent: [f32; 4],
    pub(crate) grid_info: [u32; 4],
    /// `[source, first slot, end slot, 0]`; see [`BakeSource`].
    pub(crate) bake_info: [u32; 4],
    /// `[write normals, normal atlas side, material samples per axis, max
    /// sampled deformation spacing (f32 bits)]`. The single-cascade brickmap
    /// bake leaves this at zero.
    pub(crate) normal_info: [u32; 4],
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
    grid_info: [u32; 4],
    atlas_info: [u32; 4],
    step_scale: [f32; 4],
    // pruned tape count, enabled, 0, 0
    tape_info: [u32; 4],
    pipe: crate::CutPipeUniform,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuBrickMeta {
    aabb_min: [f32; 3],
    scale: f32,
    aabb_max: [f32; 3],
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuBrickNode {
    aabb_min: [f32; 4],
    aabb_max: [f32; 4],
    first_child: u32,
    flags: u32,
    mask_lo: u32,
    mask_hi: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub(crate) struct GpuTapeInfo {
    pub(crate) instr_offset: u32,
    pub(crate) instr_count: u32,
    pub(crate) const_offset: u32,
    pub(crate) output_reg: u32,
    /// Count in low 8 bits, clipmap deformation address in high 24 bits.
    pub(crate) registers: u32,
    /// Palette material id + 1 for a per-edit record; zero for per-brick ranges.
    pub(crate) material: u32,
}

/// How a brickmap hit is resolved.
///
/// `Exact` is the Phase 4 quality path: the stored field only finds a candidate
/// hit, then the per-brick pruned tape supplies the hit point and normal. `Lossy`
/// is the field-only path from the Turitzin video: the trilinearly interpolated
/// R8 values are the surface, so there is no tape evaluation at a hit. It is
/// faster and visibly wobblier, which is the point of having it as a mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BrickmapRenderMode {
    /// Stored field bracket + exact pruned-tape bisection and tape normal.
    #[default]
    Exact,
    /// Trilinear brickmap field only; hit point, depth and normal come from the
    /// interpolated distances. No exact-tape scans or refinement.
    Lossy,
}

impl BrickmapRenderMode {
    pub const ALL: [Self; 2] = [Self::Exact, Self::Lossy];

    pub fn exact_refine(self) -> bool {
        matches!(self, Self::Exact)
    }

    pub fn short(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Lossy => "lossy",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Exact => "Exact (tape refine)",
            Self::Lossy => "Lossy (brickmap field)",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "exact" | "refine" | "tape" => Some(Self::Exact),
            "lossy" | "field" | "fast" => Some(Self::Lossy),
            _ => None,
        }
    }
}

/// Counters for an incremental rebake.
#[derive(Clone, Copy, Debug, Default)]
pub struct RebakeStats {
    pub cells: usize,
    pub new_tapes: u32,
    pub new_instructions: u64,
    pub gpu_ms: f64,
}

/// What the bake evaluates per brick.
///
/// `PrunedTapes` is the Phase 4 path: one tape per brick, pruned on the CPU.
/// `ActiveEdits` is the Phase 5 product path: a shared per-edit tape corpus plus
/// a per-brick list of edit references, folded in the shader. Exact refinement
/// needs the pruned tapes, so [`BakeSource::ActiveEdits`] renders field-only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BakeSource {
    #[default]
    PrunedTapes,
    ActiveEdits,
}

/// Configuration for one single-cascade brickmap.
#[derive(Clone, Copy, Debug)]
pub struct BrickmapConfig {
    pub brick_grid: u32,
    pub width: u32,
    pub height: u32,
    pub render_mode: BrickmapRenderMode,
    pub bake_source: BakeSource,
}

impl Default for BrickmapConfig {
    fn default() -> Self {
        Self {
            brick_grid: sdf_core::brickmap::BRICK_GRID,
            width: 640,
            height: 480,
            render_mode: BrickmapRenderMode::Exact,
            bake_source: BakeSource::PrunedTapes,
        }
    }
}

/// Build/frame counters exposed to the CLI and benchmark harness.
#[derive(Clone, Copy, Debug, Default)]
pub struct BrickmapStats {
    pub candidates: usize,
    pub slots: usize,
    pub capacity: usize,
    pub plan_ms: f64,
    pub bake_ms: f64,
    pub tape_count: usize,
    pub tape_bytes: u64,
    pub tape_budget_exceeded: bool,
    pub atlas_bytes: u64,
    /// Slots in the atlas the renderer allocated.
    pub atlas_capacity: usize,
    /// Slots holding live bricks (occupancy is `used / capacity`).
    pub atlas_used: usize,
    pub persistent_bytes: u64,
    pub peak_bytes: u64,
}

/// Per-frame trace counters, summed over all pixels.
///
/// `steps` is not duplicated here: the G-buffer already carries per-pixel DDA
/// steps, and hit counts come from the G-buffer hit mask.
#[derive(Clone, Copy, Debug, Default)]
pub struct TraceCounters {
    pub pixels: u64,
    /// Bricks whose AABB a ray entered.
    pub bricks: u64,
    /// Exact-tape bracket scans (narrow plus widened). Always zero in lossy mode.
    pub brackets: u64,
    /// Near-hit scans for grazing rays with no sign change. Always zero in lossy mode.
    pub near_scans: u64,
    /// End-of-march surface-brick scans: exact-tape coverage in exact mode, a
    /// bounded field-only coverage scan in lossy mode.
    pub coverage_scans: u64,
}

impl TraceCounters {
    pub fn bricks_per_ray(&self) -> f64 {
        self.bricks as f64 / self.pixels.max(1) as f64
    }

    pub fn brackets_per_ray(&self) -> f64 {
        self.brackets as f64 / self.pixels.max(1) as f64
    }

    pub fn near_scans_per_ray(&self) -> f64 {
        self.near_scans as f64 / self.pixels.max(1) as f64
    }

    pub fn coverage_scans_per_ray(&self) -> f64 {
        self.coverage_scans as f64 / self.pixels.max(1) as f64
    }

    /// Upper bound on exact-tape evaluations per ray from the scan nets alone.
    ///
    /// This is meaningful in exact mode. In lossy mode the coverage counter
    /// counts field samples, not tape evaluations, so do not compare this value
    /// across modes.
    pub fn scan_samples_per_ray(&self) -> f64 {
        (self.brackets * 32 + self.near_scans * 64 + self.coverage_scans * 96) as f64
            / self.pixels.max(1) as f64
    }
}

/// A single-cascade brickmap renderer.
pub struct BrickmapRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bake_pipeline: wgpu::ComputePipeline,
    trace_pipeline: wgpu::ComputePipeline,
    bake_bind_group: wgpu::BindGroup,
    trace_bind_group: wgpu::BindGroup,
    bake_params: wgpu::Buffer,
    trace_params: wgpu::Buffer,
    materials: MaterialBuffer,
    brick_map: wgpu::Texture,
    brick_atlas: wgpu::Texture,
    atlas_staging: wgpu::Buffer,
    _brick_cells: wgpu::Buffer,
    brick_meta: wgpu::Buffer,
    _brick_tree: wgpu::Buffer,
    tape_instrs: wgpu::Buffer,
    tape_consts: wgpu::Buffer,
    tape_info: wgpu::Buffer,
    /// Words of `tape_instrs` and floats of `tape_consts` in use. Buffers are
    /// allocated with headroom so an update appends instead of rebuilding.
    tape_instrs_used: u32,
    tape_consts_used: u32,
    tape_count: u32,
    counters_texture: wgpu::Texture,
    output_texture: wgpu::Texture,
    output_view: wgpu::TextureView,
    depth_texture: wgpu::Texture,
    normal_texture: wgpu::Texture,
    plan: BrickPlan,
    /// The pool the bricks' slots were claimed from. Nothing frees yet: the
    /// update path (Phase 8) retires slots here instead of rebuilding.
    _atlas: SlotAllocator,
    _tree: BrickTree,
    width: u32,
    height: u32,
    grid: u32,
    atlas_width: u32,
    output_reg: u32,
    render_mode: BrickmapRenderMode,
    step_scale: f32,
    camera_fill: f32,
    /// 0 = pruned tapes, 1 = active edit lists, 2 = one global tape.
    bake_source: u32,
    stats: BrickmapStats,
}

impl BrickmapRenderer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tape: &Tape,
        build: BrickmapBuild,
        plan_ms: f64,
        config: BrickmapConfig,
        edits: Option<(&sdf_core::EditList, &sdf_core::EditIndex)>,
    ) -> Result<Self, String> {
        let BrickmapBuild {
            plan,
            tree,
            tapes: pruned,
        } = build;
        let pruned = Some(pruned);
        if config.width == 0 || config.height == 0 {
            return Err("brickmap output size must be non-zero".to_string());
        }
        if config.brick_grid != sdf_core::brickmap::BRICK_GRID {
            return Err(format!(
                "brickmap brick_grid must be {}, got {}",
                sdf_core::brickmap::BRICK_GRID,
                config.brick_grid
            ));
        }
        if plan.grid() != config.brick_grid {
            return Err("brick plan grid does not match config".to_string());
        }
        if tree.nodes.len() != TREE_NODE_COUNT {
            return Err("brick tree has the wrong node count".to_string());
        }

        let grid = plan.grid();
        let atlas_width = grid * 8;
        let atlas_bytes = u64::from(atlas_width).pow(3);

        let bake_source = format!(
            "{}\n{}\n{}\n{}\n{}\n{}",
            include_str!("fbm_terrain.wgsl"),
            include_str!("tape_eval.wgsl"),
            include_str!("bake_tape_eval.wgsl"),
            r#"struct DeformPoint { field: u32, point: vec3<f32> };
                fn map_deform_point(p: vec3<f32>, registers: u32, previous: DeformPoint) -> DeformPoint {
                    return previous;
                }"#,
            include_str!("tape_range.wgsl"),
            include_str!("brickmap_bake.wgsl")
        );
        let trace_source = format!(
            "{}\n{}\n{}\n{}\n{}",
            include_str!("fbm_terrain.wgsl"),
            include_str!("tape_eval.wgsl"),
            include_str!("material.wgsl"),
            include_str!("cut_pipe.wgsl"),
            include_str!("brickmap_trace.wgsl")
        );
        let bake_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf-brickmap-bake"),
            source: wgpu::ShaderSource::Wgsl(
                crate::sampled_field_shader(&bake_source, &["constants", "pruned_consts"]).into(),
            ),
        });
        let trace_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf-brickmap-trace"),
            source: wgpu::ShaderSource::Wgsl(
                crate::sampled_field_shader(&trace_source, &["constants", "tape_consts"]).into(),
            ),
        });

        let bake_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf-brickmap-bake-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(10, true),
                storage_entry(11, true),
                storage_entry(12, true),
            ],
        });
        let trace_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf-brickmap-trace-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                sampled_texture_entry_3d_uint(3),
                storage_entry(4, true),
                storage_entry(5, true),
                sampled_texture_entry_3d(6),
                storage_texture_entry_2d(7, wgpu::TextureFormat::Rgba8Unorm),
                storage_texture_entry_2d(8, wgpu::TextureFormat::Rgba32Float),
                storage_texture_entry_2d(9, wgpu::TextureFormat::Rgba32Float),
                storage_texture_entry_2d(13, wgpu::TextureFormat::Rgba32Uint),
                storage_entry(10, true),
                storage_entry(11, true),
                storage_entry(12, true),
                MaterialBuffer::layout_entry(),
            ],
        });

        let bake_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sdf-brickmap-bake-pipeline"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("sdf-brickmap-bake-pipeline-layout"),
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
            label: Some("sdf-brickmap-trace-pipeline"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("sdf-brickmap-trace-pipeline-layout"),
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
            label: Some("sdf-brickmap-bake-params"),
            size: size_of::<BakeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let trace_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-brickmap-trace-params"),
            size: size_of::<TraceParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let instr_buffer = create_instr_buffer(device, queue, tape)?;
        let const_buffer = create_const_buffer(device, queue, tape);

        let unique_tapes = pruned
            .as_ref()
            .map_or(0, DeduplicatedPrunedTapes::unique_tapes);
        // Three buffers serve both bake sources: instructions, constants, and a
        // per-slot info table. `ActiveEdits` appends per-edit tape records after
        // the per-slot entries, so the buffer count stays at the WebGPU baseline.
        let (mut gpu_tape_instrs, mut gpu_tape_consts, mut gpu_tape_info, source) = match &pruned {
            None => (Vec::new(), Vec::new(), Vec::new(), 2u32),
            Some(_) if config.bake_source == BakeSource::ActiveEdits => {
                let (list, index) = edits
                    .ok_or_else(|| "bake source ActiveEdits requires an edit list".to_string())?;
                let data = crate::edit_bake::EditBake::build(list, index, &plan.domain, &plan)?;
                (data.instrs, data.consts, data.info, 1u32)
            }
            Some(pruned) => {
                let mut instrs: Vec<u32> = Vec::new();
                let mut consts: Vec<f32> = Vec::new();
                let mut infos = Vec::with_capacity(pruned.tapes.len());
                for tape in &pruned.tapes {
                    let instr_offset = (instrs.len() / 2) as u32;
                    let const_offset = consts.len() as u32;
                    for instruction in tape.instrs() {
                        instrs.extend_from_slice(&pack_instr(instruction));
                    }
                    for &constant in tape.constants() {
                        consts.push(constant as f32);
                    }
                    infos.push(GpuTapeInfo {
                        instr_offset,
                        instr_count: tape.instruction_count() as u32,
                        const_offset,
                        output_reg: tape.output() as u32,
                        registers: tape.register_count() as u32,
                        material: 0,
                    });
                }
                let mut slot_infos = Vec::with_capacity(plan.slots().max(1));
                for &index in &pruned.brick_tapes {
                    if let Some(info) = infos.get(index as usize) {
                        slot_infos.push(*info);
                    }
                }
                (instrs, consts, slot_infos, 0u32)
            }
        };
        if gpu_tape_instrs.is_empty() {
            gpu_tape_instrs.extend_from_slice(&[0, 0]);
        }
        if gpu_tape_consts.is_empty() {
            gpu_tape_consts.push(0.0);
        }
        if gpu_tape_info.is_empty() {
            gpu_tape_info.push(GpuTapeInfo {
                instr_offset: 0,
                instr_count: 0,
                const_offset: 0,
                output_reg: 0,
                registers: 1,
                material: 0,
            });
        }
        // Exact refinement reads the pruned tapes, so it is off for edit lists:
        // the baked field is the surface (lossy) rather than a bracket.
        let tape_count = if source == 0 { plan.slots() as u32 } else { 0 };
        // Headroom (a quarter, at least 64 KiB) so dirty-brick updates append
        // tapes instead of rebuilding the buffers and bind group.
        let instr_headroom = ((gpu_tape_instrs.len() / 4).max(16 * 1024)) as u64 * 4;
        let const_headroom = ((gpu_tape_consts.len() / 4).max(16 * 1024)) as u64 * 4;
        let tape_instrs_used = gpu_tape_instrs.len() as u32;
        let tape_consts_used = gpu_tape_consts.len() as u32;
        let tape_instrs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-brickmap-pruned-instrs"),
            size: tape_instrs_used as u64 * 4 + instr_headroom,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&tape_instrs, 0, bytemuck::cast_slice(&gpu_tape_instrs));
        let tape_consts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-brickmap-pruned-consts"),
            size: tape_consts_used as u64 * 4 + const_headroom,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&tape_consts, 0, bytemuck::cast_slice(&gpu_tape_consts));
        let tape_info = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-brickmap-pruned-info"),
            size: (gpu_tape_info.len() * size_of::<GpuTapeInfo>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&tape_info, 0, bytemuck::cast_slice(&gpu_tape_info));

        let brick_map = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf-brickmap-map"),
            size: wgpu::Extent3d {
                width: plan.grid(),
                height: plan.grid(),
                depth_or_array_layers: plan.grid(),
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: BRICK_MAP_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let map_bytes: Vec<u8> = bytemuck::cast_slice(&plan.cells).to_vec();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &brick_map,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &map_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(plan.grid() * 4),
                rows_per_image: Some(plan.grid()),
            },
            wgpu::Extent3d {
                width: plan.grid(),
                height: plan.grid(),
                depth_or_array_layers: plan.grid(),
            },
        );

        let brick_atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf-brickmap-atlas"),
            size: wgpu::Extent3d {
                width: atlas_width,
                height: atlas_width,
                depth_or_array_layers: atlas_width,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: ATLAS_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let atlas_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-brickmap-atlas-staging"),
            size: atlas_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let meta_size = (plan.slots().max(1) * size_of::<GpuBrickMeta>()) as u64;
        let brick_meta = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-brickmap-meta"),
            size: meta_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let meta_init = vec![
            GpuBrickMeta {
                aabb_min: [0.0; 3],
                scale: 0.0,
                aabb_max: [0.0; 3],
                flags: 0,
            };
            plan.slots().max(1)
        ];
        queue.write_buffer(&brick_meta, 0, bytemuck::cast_slice(&meta_init));
        let cells = if plan.brick_cells.is_empty() {
            vec![0u32; 1]
        } else {
            plan.brick_cells.clone()
        };
        let brick_cells = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-brickmap-cells"),
            size: (cells.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&brick_cells, 0, bytemuck::cast_slice(&cells));

        let mut gpu_nodes = Vec::with_capacity(tree.nodes.len());
        for node in &tree.nodes {
            gpu_nodes.push(gpu_node(node));
        }
        let brick_tree = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-brickmap-tree"),
            size: (gpu_nodes.len() * size_of::<GpuBrickNode>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&brick_tree, 0, bytemuck::cast_slice(&gpu_nodes));

        let output_texture = create_texture(device, config.width, config.height);
        let output_view = output_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_texture =
            create_gbuffer_texture(device, config.width, config.height, "sdf-brickmap-depth");
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let normal_texture =
            create_gbuffer_texture(device, config.width, config.height, "sdf-brickmap-normal");
        let normal_view = normal_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let counters_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf-brickmap-counters"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let counters_view = counters_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let map_view = brick_map.create_view(&wgpu::TextureViewDescriptor::default());
        let atlas_view = brick_atlas.create_view(&wgpu::TextureViewDescriptor::default());

        let bake_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf-brickmap-bake-bindings"),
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
                    resource: brick_cells.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: brick_meta.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: atlas_staging.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: tape_instrs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: tape_consts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: tape_info.as_entire_binding(),
                },
            ],
        });
        let materials = MaterialBuffer::new(device);
        let trace_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf-brickmap-trace-bindings"),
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
                    resource: wgpu::BindingResource::TextureView(&map_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: brick_meta.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: brick_tree.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&output_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::TextureView(&counters_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: tape_instrs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: tape_consts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: tape_info.as_entire_binding(),
                },
                materials.entry(),
            ],
        });

        let capacity = plan.capacity();
        let tape_bytes = (gpu_tape_instrs.len() * size_of::<u32>()
            + gpu_tape_consts.len() * 4
            + gpu_tape_info.len() * size_of::<GpuTapeInfo>()) as u64;
        let persistent_bytes = atlas_bytes
            + meta_size
            + (cells.len() * 4) as u64
            + (gpu_nodes.len() * size_of::<GpuBrickNode>()) as u64
            + (gpu_tape_instrs.len() * size_of::<u32>()) as u64
            + (gpu_tape_consts.len() * 4) as u64
            + (gpu_tape_info.len() * size_of::<GpuTapeInfo>()) as u64
            + u64::from(plan.grid()).pow(3) * 4
            + u64::from(config.width) * u64::from(config.height) * 16;
        // Claim the plan's slots from the pool the atlas actually represents.
        // Today the atlas is exactly one grid's worth of bricks, so this cannot
        // fail; it becomes the capacity gate once levels share the atlas.
        let mut atlas = SlotAllocator::for_atlas_side(atlas_width);
        atlas
            .allocate_many(plan.slots())
            .map_err(|e| format!("brickmap atlas: {e}"))?;

        let stats = BrickmapStats {
            candidates: plan.candidate_count,
            slots: plan.slots(),
            atlas_capacity: atlas.capacity(),
            atlas_used: atlas.in_use(),
            capacity,
            plan_ms,
            tape_count: unique_tapes,
            tape_bytes,
            tape_budget_exceeded: plan.tape_budget_exceeded,
            atlas_bytes,
            persistent_bytes,
            peak_bytes: persistent_bytes + atlas_bytes,
            ..Default::default()
        };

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
            brick_map,
            brick_atlas,
            atlas_staging,
            _brick_cells: brick_cells,
            brick_meta,
            _brick_tree: brick_tree,
            tape_instrs,
            tape_consts,
            tape_info,
            tape_instrs_used,
            tape_consts_used,
            tape_count,
            counters_texture,
            output_texture,
            output_view,
            depth_texture,
            normal_texture,
            plan,
            _atlas: atlas,
            _tree: tree,
            width: config.width,
            height: config.height,
            grid,
            atlas_width,
            output_reg: tape.output() as u32,
            render_mode: config.render_mode,
            step_scale: 1.0,
            camera_fill: 0.0,
            bake_source: source,
            stats,
        })
    }

    pub fn with_step_scale(mut self, step_scale: f32) -> Self {
        self.step_scale = step_scale;
        self
    }

    /// Add a soft fill light that follows the render camera.
    pub fn with_camera_fill(mut self) -> Self {
        self.camera_fill = crate::CAMERA_FILL_STRENGTH;
        self
    }

    pub fn grid(&self) -> u32 {
        self.grid
    }

    /// Where this brickmap's grid lives: origin, brick size, and cell count.
    ///
    /// The renderer does not choose the domain — the caller plans the bricks —
    /// but exposing it keeps callers from re-deriving origin/extent from loose
    /// fields, which is exactly the drift the domain type exists to prevent.
    pub fn domain(&self) -> sdf_core::BrickmapDomain {
        self.plan.domain
    }

    pub fn render_mode(&self) -> BrickmapRenderMode {
        self.render_mode
    }

    /// Switch hit-resolution mode without rebuilding the brickmap.
    ///
    /// Only the trace uniform changes; the atlas, map, tree and tapes are mode
    /// independent. This is what lets the viewer A/B exact vs lossy cheaply.
    pub fn set_render_mode(&mut self, mode: BrickmapRenderMode) {
        self.render_mode = mode;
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

    /// Re-bake a set of dirty bricks from a warm [`sdf_core::BrickProgram`].
    ///
    /// Prunes and compiles only the given bricks, appends their tapes to the
    /// corpus the shader reads, points each brick's slot at the new tape, and
    /// bakes just those slots. Publishing is left to the caller
    /// ([`Self::copy_atlas`] for now; a partial publish only pays off at atlas
    /// sizes where the full copy does not).
    ///
    /// Only the pruned-tape source can do this: the active-list path re-derives
    /// lists rather than tapes.
    pub fn rebake_cells(
        &mut self,
        program: &mut sdf_core::BrickProgram<'_>,
        cells: &[u32],
        stats: &mut RebakeStats,
    ) -> Result<(), String> {
        if self.bake_source != 0 {
            return Err("rebake_cells needs the pruned-tape bake source".to_string());
        }
        stats.cells = cells.len();
        let mut slots: Vec<u32> = Vec::with_capacity(cells.len());
        let mut instrs: Vec<u32> = Vec::new();
        let mut consts: Vec<f32> = Vec::new();
        let mut writes: Vec<(u32, GpuTapeInfo)> = Vec::with_capacity(cells.len());

        for &cell in cells {
            let Some(&slot) = self.plan.cells.get(cell as usize) else {
                return Err(format!("cell {cell} is outside the plan"));
            };
            if slot == sdf_core::EMPTY_SLOT {
                continue;
            }
            let tape = program
                .prune_cell(cell)
                .map_err(|error| format!("prune cell {cell}: {error}"))?;
            let instr_offset = self.tape_instrs_used + (instrs.len() / 2) as u32;
            let const_offset = self.tape_consts_used + consts.len() as u32;
            for instruction in tape.instrs() {
                instrs.extend_from_slice(&pack_instr(instruction));
            }
            for &constant in tape.constants() {
                consts.push(constant as f32);
            }
            writes.push((
                slot,
                GpuTapeInfo {
                    instr_offset,
                    instr_count: tape.instruction_count() as u32,
                    const_offset,
                    output_reg: tape.output() as u32,
                    registers: tape.register_count() as u32,
                    material: 0,
                },
            ));
            slots.push(slot);
            stats.new_instructions += tape.instruction_count() as u64;
        }

        if !instrs.is_empty() {
            let (instr_free, const_free) = self.tape_headroom();
            if instr_free < instrs.len() as u64 || const_free < consts.len() as u64 {
                return Err(format!(
                    "tape buffers are full ({instr_free} words, {const_free} constants free); \
                     rebuild the chart instead"
                ));
            }
            self.queue.write_buffer(
                &self.tape_instrs,
                u64::from(self.tape_instrs_used) * 4,
                bytemuck::cast_slice(&instrs),
            );
            self.queue.write_buffer(
                &self.tape_consts,
                u64::from(self.tape_consts_used) * 4,
                bytemuck::cast_slice(&consts),
            );
            self.tape_instrs_used += instrs.len() as u32;
            self.tape_consts_used += consts.len() as u32;
        }

        for (slot, info) in &writes {
            self.queue.write_buffer(
                &self.tape_info,
                u64::from(*slot) * size_of::<GpuTapeInfo>() as u64,
                bytemuck::bytes_of(info),
            );
            stats.new_tapes += 1;
        }

        // The indirection turns a cell into its slot, so the bake needs runs of
        // consecutive slots: dirty sets are contiguous along a row far more
        // often than they are a single block.
        slots.sort_unstable();
        slots.dedup();
        let started = Instant::now();
        let mut index = 0;
        while index < slots.len() {
            let base = slots[index];
            let mut count = 1u32;
            while (index + count as usize) < slots.len()
                && slots[index + count as usize] == base + count
            {
                count += 1;
            }
            self.bake_slots(base, count)?;
            index += count as usize;
        }
        stats.gpu_ms = started.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    /// Words of tape instructions the buffers can still accept before an
    /// update would need to rebuild them.
    pub fn tape_headroom(&self) -> (u64, u64) {
        let instr = self.tape_instrs.size() / 4 - u64::from(self.tape_instrs_used);
        let consts = self.tape_consts.size() / 4 - u64::from(self.tape_consts_used);
        (instr, consts)
    }

    /// The rendered image, for direct display (e.g. an `egui` texture).
    pub fn texture_view(&self) -> &wgpu::TextureView {
        &self.output_view
    }

    pub fn stats(&self) -> BrickmapStats {
        self.stats
    }

    /// Debug helper: the baked domain `(grid_min, side)`.
    pub fn debug_domain(&self) -> (Vec3, f64) {
        (self.plan.grid_min(), self.plan.side())
    }

    /// Debug helper: the slot a cell was assigned, if it was allocated.
    pub fn debug_slot_for_cell(&self, cell: u32) -> Option<u32> {
        self.plan
            .cells
            .get(cell as usize)
            .copied()
            .filter(|slot| *slot != sdf_core::EMPTY_SLOT)
    }

    /// Debug helper: the cell assigned to an atlas slot.
    pub fn debug_slot_cell(&self, slot: u32) -> u32 {
        self.plan.brick_cells[slot as usize]
    }

    /// Debug helper: read one brick's metadata.
    pub fn debug_meta(&self, slot: u32) -> Result<(Aabb, f32, u32), String> {
        let bytes_per_row = 256u32;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-brickmap-meta-readback"),
            size: u64::from(bytes_per_row),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let size = size_of::<GpuBrickMeta>() as u64;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-brickmap-meta-copy"),
            });
        encoder.copy_buffer_to_buffer(&self.brick_meta, u64::from(slot) * size, &buffer, 0, size);
        self.queue.submit(Some(encoder.finish()));
        let data = self.map_buffer(&buffer)?;
        let meta = bytemuck::pod_read_unaligned::<GpuBrickMeta>(&data[..size as usize]);
        drop(data);
        buffer.unmap();
        let aabb = Aabb::new(
            Vec3::new(
                meta.aabb_min[0] as f64,
                meta.aabb_min[1] as f64,
                meta.aabb_min[2] as f64,
            ),
            Vec3::new(
                meta.aabb_max[0] as f64,
                meta.aabb_max[1] as f64,
                meta.aabb_max[2] as f64,
            ),
        );
        Ok((aabb, meta.scale, meta.flags))
    }

    /// Debug helper: read one brick-map cell.
    pub fn debug_map_cell(&self, cell: u32) -> Result<u32, String> {
        let g = self.grid;
        let bytes_per_row = 256u32;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-brickmap-map-readback"),
            size: u64::from(bytes_per_row),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-brickmap-map-copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.brick_map,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: cell % g,
                    y: (cell / g) % g,
                    z: cell / (g * g),
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        let data = self.map_buffer(&buffer)?;
        let value = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        drop(data);
        buffer.unmap();
        Ok(value)
    }

    /// Debug helper: read one R8 atlas texel.
    pub fn debug_atlas_texel(&self, slot: u32, x: u32, y: u32, z: u32) -> Result<u8, String> {
        let slice_x = slot % self.grid;
        let slice_y = (slot / self.grid) % self.grid;
        let slice_z = slot / (self.grid * self.grid);
        let bytes_per_row = 256u32;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-brickmap-atlas-readback"),
            size: u64::from(bytes_per_row),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-brickmap-atlas-copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.brick_atlas,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: slice_x * 8 + x,
                    y: slice_y * 8 + y,
                    z: slice_z * 8 + z,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        let data = self.map_buffer(&buffer)?;
        let value = data[0];
        drop(data);
        buffer.unmap();
        Ok(value)
    }

    /// Debug helper: read all 8³ atlas bytes for one slot.
    ///
    /// The returned layout is `(z, y, x)` with x contiguous, matching the
    /// sample order used by the bake and the tracing helpers.
    pub fn debug_atlas_brick(&self, slot: u32) -> Result<Vec<u8>, String> {
        let slice_x = slot % self.grid;
        let slice_y = (slot / self.grid) % self.grid;
        let slice_z = slot / (self.grid * self.grid);
        let bytes_per_row = 256u32;
        let rows_per_image = 8u32;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-brickmap-atlas-brick-readback"),
            size: u64::from(bytes_per_row) * u64::from(rows_per_image) * 8,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-brickmap-atlas-brick-copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.brick_atlas,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: slice_x * 8,
                    y: slice_y * 8,
                    z: slice_z * 8,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(rows_per_image),
                },
            },
            wgpu::Extent3d {
                width: 8,
                height: 8,
                depth_or_array_layers: 8,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        let data = self.map_buffer(&buffer)?;
        let mut out = Vec::with_capacity(512);
        for z in 0..8u32 {
            for y in 0..8u32 {
                let row = ((z * rows_per_image + y) * bytes_per_row) as usize;
                for x in 0..8usize {
                    out.push(data[row + x]);
                }
            }
        }
        drop(data);
        buffer.unmap();
        Ok(out)
    }

    pub fn build(&mut self) -> Result<(), String> {
        let start = Instant::now();
        self.bake_slots(0, self.plan.slots() as u32)?;
        self.copy_atlas()?;
        self.stats.bake_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Re-bake slots `[base, base + count)` without copying the atlas.
    ///
    /// Dirty-region updates need this: the work is a handful of bricks, and the
    /// full 128 MiB staging copy would dominate it (PLAN §5.3). The caller
    /// decides when to publish (`copy_atlas`).
    pub fn bake_slots(&mut self, base: u32, count: u32) -> Result<(), String> {
        if count == 0 || base >= self.plan.slots() as u32 {
            return Ok(());
        }
        let count = count.min(self.plan.slots() as u32 - base);
        let params = BakeParams {
            grid_min: [
                self.plan.grid_min().x as f32,
                self.plan.grid_min().y as f32,
                self.plan.grid_min().z as f32,
                1.0,
            ],
            grid_extent: [
                self.plan.side() as f32,
                self.plan.side() as f32,
                self.plan.side() as f32,
                self.tape_count as f32,
            ],
            grid_info: [
                self.grid,
                self.plan.slots() as u32,
                self.output_reg,
                self.atlas_width,
            ],
            bake_info: [self.bake_source, base, base + count, 0],
            normal_info: [0; 4],
        };
        self.queue
            .write_buffer(&self.bake_params, 0, bytemuck::bytes_of(&params));

        if count > 0 {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sdf-brickmap-bake"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sdf-brickmap-bake-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.bake_pipeline);
                pass.set_bind_group(0, &self.bake_bind_group, &[]);
                let groups_x = count.min(65535);
                let groups_y = count.div_ceil(65535);
                pass.dispatch_workgroups(groups_x, groups_y, 1);
            }
            self.queue.submit(Some(encoder.finish()));
            self.wait()?;
        }
        Ok(())
    }

    /// Publish only these bricks from staging to the sampled atlas.
    ///
    /// Each brick is an 8³ region, but `copy_buffer_to_texture` addresses one
    /// image at a time, so a brick costs eight copies (one per z slice). Past a
    /// few thousand bricks the single full-buffer copy wins, and it is also the
    /// safer default for a bulk rebuild: this falls back to it.
    pub fn publish_slots(&mut self, slots: &[u32]) -> Result<(), String> {
        /// Above this many copy commands, one buffer copy is cheaper.
        const MAX_PARTIAL_COPIES: usize = 8_192;
        if slots.len() * 8 > MAX_PARTIAL_COPIES {
            return self.copy_atlas();
        }
        if slots.is_empty() {
            return Ok(());
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-brickmap-atlas-publish"),
            });
        let bricks_per_row = self.atlas_width / 8;
        let atlas = f64::from(self.atlas_width);
        for &slot in slots {
            let slice_x = slot % bricks_per_row;
            let slice_y = (slot / bricks_per_row) % bricks_per_row;
            let slice_z = slot / (bricks_per_row * bricks_per_row);
            let x0 = slice_x * 8;
            let y0 = slice_y * 8;
            for z in 0..8u32 {
                let offset = (f64::from(slice_z * 8 + z) * atlas * atlas
                    + f64::from(y0) * atlas
                    + f64::from(x0)) as u64;
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: &self.atlas_staging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset,
                            bytes_per_row: Some(self.atlas_width),
                            rows_per_image: Some(self.atlas_width),
                        },
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.brick_atlas,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: x0,
                            y: y0,
                            z: slice_z * 8 + z,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: 8,
                        height: 8,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
        self.queue.submit(Some(encoder.finish()));
        self.wait()?;
        Ok(())
    }

    /// Publish the staging buffer to the sampled atlas texture.
    pub fn copy_atlas(&mut self) -> Result<(), String> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-brickmap-atlas-copy"),
            });
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.atlas_staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.atlas_width),
                    rows_per_image: Some(self.atlas_width),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.brick_atlas,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.atlas_width,
                height: self.atlas_width,
                depth_or_array_layers: self.atlas_width,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        self.wait()?;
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
                "brickmap renderer is {}x{}, settings are {}x{}",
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
                self.plan.grid_min().x as f32,
                self.plan.grid_min().y as f32,
                self.plan.grid_min().z as f32,
                1.0,
            ],
            grid_extent: [
                self.plan.side() as f32,
                self.plan.side() as f32,
                self.plan.side() as f32,
                0.0,
            ],
            grid_info: [
                self.grid,
                self.plan.slots() as u32,
                self.output_reg,
                u32::from(self.render_mode.exact_refine()),
            ],
            atlas_info: [self.atlas_width, 0, 0, 0],
            step_scale: [self.step_scale, TRACE_SCAN_H as f32, 0.0, 0.0],
            tape_info: [self.tape_count, u32::from(self.tape_count > 0), 0, 0],
        };
        self.queue
            .write_buffer(&self.trace_params, 0, bytemuck::bytes_of(&params));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-brickmap-trace"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdf-brickmap-trace-pass"),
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

    /// Read the trace counters from the most recent [`Self::render`].
    ///
    /// The counters are per-pixel `u32`s, so a frame with extreme scans per ray
    /// saturates rather than wrapping (a saturated pixel is reported as
    /// `u32::MAX`, which is still "very large" and never "small").
    pub fn read_counters(&self) -> Result<TraceCounters, String> {
        let bytes_per_row = (self.width * 16 + 255) & !255;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-brickmap-counters-readback"),
            size: u64::from(bytes_per_row) * u64::from(self.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-brickmap-counters-copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.counters_texture,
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
        let data = self.map_buffer(&buffer)?;
        let mut counters = TraceCounters {
            pixels: u64::from(self.width) * u64::from(self.height),
            ..Default::default()
        };
        for row in 0..self.height {
            let start = (row * bytes_per_row) as usize;
            for x in 0..self.width {
                let i = start + (x * 16) as usize;
                let read = |offset: usize| {
                    u32::from_le_bytes([
                        data[i + offset],
                        data[i + offset + 1],
                        data[i + offset + 2],
                        data[i + offset + 3],
                    ]) as u64
                };
                counters.bricks += read(0);
                counters.brackets += read(4);
                counters.near_scans += read(8);
                counters.coverage_scans += read(12);
            }
        }
        drop(data);
        buffer.unmap();
        Ok(counters)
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
            label: Some("sdf-brickmap-rgb-readback"),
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
        let depth_hit = self.read_rgba32f(&self.depth_texture, "brickmap-depth")?;
        let normal = self.read_rgba32f(&self.normal_texture, "brickmap-normal")?;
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
                label: Some("sdf-brickmap-copy"),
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
        self.wait()?;
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(format!("readback map failed: {e:?}")),
            Err(e) => return Err(format!("readback channel failed: {e}")),
        }
        Ok(slice.get_mapped_range())
    }

    fn wait(&self) -> Result<(), String> {
        self.device
            .poll(wgpu::PollType::Wait)
            .map(|_| ())
            .map_err(|e| format!("brickmap poll failed: {e:?}"))
    }
}

fn gpu_node(node: &BrickTreeNode) -> GpuBrickNode {
    GpuBrickNode {
        aabb_min: [
            node.aabb.min.x as f32,
            node.aabb.min.y as f32,
            node.aabb.min.z as f32,
            0.0,
        ],
        aabb_max: [
            node.aabb.max.x as f32,
            node.aabb.max.y as f32,
            node.aabb.max.z as f32,
            0.0,
        ],
        first_child: node.first_child,
        flags: node.flags,
        mask_lo: node.cell_mask as u32,
        mask_hi: (node.cell_mask >> 32) as u32,
    }
}

impl GpuContext {
    pub fn brickmap_renderer(
        &self,
        scene: &Node,
        config: BrickmapConfig,
    ) -> Result<BrickmapRenderer, String> {
        let tape = compile(scene).map_err(|e| format!("compile: {e}"))?;
        let plan_started = Instant::now();
        let build = build_brickmap(scene, config.brick_grid).map_err(|e| e.to_string())?;
        let plan_ms = plan_started.elapsed().as_secs_f64() * 1000.0;
        BrickmapRenderer::new(
            &self.device,
            &self.queue,
            &tape,
            build,
            plan_ms,
            config,
            None,
        )
        .map(|renderer| renderer.with_step_scale(1.0 / scene.lipschitz().max(1.0) as f32))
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
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

fn sampled_texture_entry_3d_uint(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::BrickmapRenderMode;

    #[test]
    fn brick_meta_layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<super::GpuBrickMeta>(), 32);
    }

    #[test]
    fn render_mode_names_round_trip() {
        for mode in BrickmapRenderMode::ALL {
            assert_eq!(BrickmapRenderMode::from_name(mode.short()), Some(mode));
            assert_eq!(mode.exact_refine(), mode == BrickmapRenderMode::Exact);
        }
        assert_eq!(
            BrickmapRenderMode::from_name("fast"),
            Some(BrickmapRenderMode::Lossy)
        );
        assert_eq!(BrickmapRenderMode::from_name("bogus"), None);
    }
}
