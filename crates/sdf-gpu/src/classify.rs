//! GPU brick classification: the host half of `docs/gpu-brick-classification.md`.
//!
//! The CPU projects dirty boxes into candidate cells (P0), reserves a run set of
//! atlas slots, and uploads the ordered edit table plus the candidates. The GPU
//! then refines `8³ → 2³ → 1³` blocks with the interval-dominance fold, compacts
//! the occupied cells into a global ordinal, maps the ordinal to a slot through
//! the run table, and writes the bake jobs, the map patch, and the published
//! exact-box bounds.
//!
//! Determinism is structural: everything is driven by candidate order and
//! exclusive scans, never by atomics. The only GPU-side atomics are the loud
//! failure flags (`overflow`, `bad_edit`).
//!
//! ### Passes encoded per transaction
//!
//! ```text
//! clear coarse counts
//! P1 count   coarse blocks: fold full list, record list lengths + survival
//! scan       exclusive scan of coarse counts -> absolute arena offsets
//! P1 write   re-run the fold, store occupancy/active refs at those offsets
//! clear mid counts
//! P2 count   refinement blocks: fold parent lists
//! scan
//! P2 write
//! clear cell counts
//! P3 count   candidates: fold parent lists, record occ_acc/occupancy
//! scan       ordinals (occupied prefix) and cell ref offsets
//! P3 write   store the active lists the bake reads
//! P4 compact jobs, run-table slot, map patch
//! level headers
//! ```
//!
//! All uploads target buffers owned by this object, so the whole thing can be
//! encoded into the same command buffer as the bake. The result tables are read
//! back *after* the fence, never on the encode path.

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use sdf_core::EditList;
use sdf_core::atlas::RunSet;
use sdf_core::brickmap::{BRICK_GRID, EMPTY_SLOT};
use sdf_core::classify::{BLOCK_BRICKS, MID_BRICKS};

use crate::clipmap_bake::EditCorpus;

/// Candidate cap per transaction (§4.5): 65,536 jobs = 1 MiB.
pub const MAX_CANDIDATES: usize = 65_536;
/// Largest supported clipmap level count.
pub const MAX_LEVELS: usize = 12;
/// Reference-arena capacity in words (8 M words = 32 MiB).
pub const REF_WORDS: usize = 8 << 20;
/// Coarse-block records: `level * 512 + index`.
const COARSE_TABLE: u32 = 6144; // MAX_LEVELS * 512
/// Refinement-block records follow the coarse table.
const BLOCK_RECORDS: usize = COARSE_TABLE as usize + MAX_LEVELS * 32_768;
const MAX_EDITS: usize = 16_384;
const MAX_INSTR_WORDS: usize = 4 << 20;
const MAX_CONST_WORDS: usize = 1 << 20;
const MAX_ENTRIES: usize = MAX_CANDIDATES + COARSE_TABLE as usize;
/// Word offset of the cell-record region inside the shared record buffer.
const CELL_RECORD_BASE: usize = BLOCK_RECORDS * 5;
const RECORD_WORDS: usize = CELL_RECORD_BASE + MAX_CANDIDATES * 6;
pub(crate) const MAX_RUNS: usize = 32;
/// Level headers occupy the first words of the job arena; jobs follow.
const JOB_BASE: usize = 32;

const FLAG_HAS_DISTANCE: u32 = 0x100;
const FLAG_INTERVAL_SUPPORTED: u32 = 0x200;

/// One clipmap level's classifier inputs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClassifyLevel {
    /// World-space origin of brick `(0, 0, 0)` on the level.
    pub origin: [f32; 3],
    /// World-space side of one brick (`7h`).
    pub brick_size: f32,
    /// First candidate index belonging to this level.
    pub cell_start: u32,
    /// Candidates belonging to this level.
    pub cell_count: u32,
    /// Bricks per axis (currently 64).
    pub grid: u32,
}

/// Everything one transaction needs. The candidate array is level-major, and
/// each level's `[cell_start, cell_start + cell_count)` range must tile it.
pub struct ClassifyInput<'a> {
    pub list: &'a EditList,
    pub corpus: &'a EditCorpus,
    pub levels: &'a [ClassifyLevel],
    /// `(cell, level)` pairs, level-major.
    pub candidates: &'a [(u32, u32)],
    /// Slot supply reserved before classification.
    pub runs: &'a RunSet,
}

/// The deferred scalar result (§4.6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassifySummary {
    pub job_count: u32,
    pub used_slots: u32,
    /// Reference-arena words the active lists occupy (two per reference).
    pub ref_words: u32,
    /// Arena, run-set, or internal overflow failed the transaction.
    pub overflow: u32,
    /// Edit id with no interval rule, or [`u32::MAX`].
    pub bad_edit: u32,
    /// Tape intervals evaluated (diagnostic for the hierarchy's pruning).
    pub tape_evals: u32,
    /// Edits dropped by the AABB distance fast path.
    pub distance_drops: u32,
}

impl ClassifySummary {
    fn from_header(header: &Header) -> Self {
        Self {
            job_count: header.job_count,
            used_slots: header.used_slots,
            ref_words: header.total_cell_act * 2,
            overflow: header.overflow,
            bad_edit: header.bad_edit,
            tape_evals: header.tape_evals,
            distance_drops: header.distance_drops,
        }
    }

    pub fn is_ok(&self) -> bool {
        self.overflow == 0 && self.bad_edit == u32::MAX
    }
}

pub(crate) struct ClassifyReadback {
    buffer: wgpu::Buffer,
    records_end: usize,
    ready: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

/// One compact bake job, exactly as the mode-4 bake reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassifyJob {
    pub slot: u32,
    pub cell: u32,
    pub ref_first: u32,
    pub ref_count: u32,
}

/// One candidate's deferred result: occupancy, slot, bound, and refs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CandidateResult {
    pub level: u32,
    pub cell: u32,
    pub occupied: bool,
    /// Assigned atlas slot, or [`EMPTY_SLOT`].
    pub slot: u32,
    /// Exact-box enclosure (f32; widen to f64 for the reuse proof).
    pub occ_lo: f32,
    pub occ_hi: f32,
    pub ref_first: u32,
    pub ref_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuEdit {
    aabb_min: [f32; 3],
    flags: u32,
    aabb_max: [f32; 3],
    blend: f32,
    instr_offset: u32,
    instr_count: u32,
    const_offset: u32,
    output_reg: u32,
    registers: u32,
    opk: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct LevelDesc {
    origin: [f32; 3],
    brick_size: f32,
    cell_start: u32,
    cell_count: u32,
    grid: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct Run {
    base: u32,
    len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct Header {
    job_count: u32,
    overflow: u32,
    used_slots: u32,
    bad_edit: u32,
    total_coarse_occ: u32,
    total_coarse_act: u32,
    total_mid_occ: u32,
    total_mid_act: u32,
    total_cell_occ: u32,
    total_cell_act: u32,
    ref_capacity: u32,
    _pad: u32,
    tape_evals: u32,
    distance_drops: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct BlockParams {
    first: u32,
    count: u32,
    edit_count: u32,
    write: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ScanParams {
    offset: u32,
    count: u32,
    stage: u32,
    ref_capacity: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct CompactParams {
    candidate_count: u32,
    run_count: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct LevelParams {
    level_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

fn storage_buffer(device: &wgpu::Device, label: &str, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(4),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn uniform_buffer(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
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
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bind_entry(binding: u32, buffer: &wgpu::Buffer, size: u64) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: 0,
            size: Some(std::num::NonZeroU64::new(size).expect("non-zero binding size")),
        }),
    }
}

/// The GPU classifier and its persistent scratch.
pub struct Classifier {
    device: wgpu::Device,
    queue: wgpu::Queue,
    // Pipelines.
    block_pipeline: wgpu::ComputePipeline,
    cell_pipeline: wgpu::ComputePipeline,
    #[allow(dead_code)]
    debug_pipeline: wgpu::ComputePipeline,
    scan_pipeline: wgpu::ComputePipeline,
    compact_pipeline: wgpu::ComputePipeline,
    levels_pipeline: wgpu::ComputePipeline,
    // Data buffers.
    edits: wgpu::Buffer,
    instrs: wgpu::Buffer,
    consts: wgpu::Buffer,
    levels: wgpu::Buffer,
    entries: wgpu::Buffer,
    records: wgpu::Buffer,
    refs: wgpu::Buffer,
    /// Candidate ordinals + sentinel; bound by compact and the level pass.
    #[allow(dead_code)]
    prefix: wgpu::Buffer,
    jobs: wgpu::Buffer,
    /// Per-edit tape ranges, indexed by edit id, for the mode-4 bake.
    #[allow(dead_code)]
    info: wgpu::Buffer,
    map_patch: wgpu::Buffer,
    runs: wgpu::Buffer,
    header: wgpu::Buffer,
    candidates: wgpu::Buffer,
    // Per-pass uniform buffers (distinct, so all writes can happen before submit).
    u_block: [wgpu::Buffer; 4],
    u_cell: [wgpu::Buffer; 2],
    u_scan: [wgpu::Buffer; 3],
    u_compact: wgpu::Buffer,
    u_levels: wgpu::Buffer,
    // Bind groups: block(4), cell(2), clear(3), scan(3), compact, levels.
    bg_block: [wgpu::BindGroup; 4],
    bg_cell: [wgpu::BindGroup; 2],
    bg_scan: [wgpu::BindGroup; 3],
    bg_compact: wgpu::BindGroup,
    bg_levels: wgpu::BindGroup,
    // The last request's shape, for the readback helpers.
    coarse_count: usize,
    last_candidates: Vec<(u32, u32)>,
    last_levels: Vec<ClassifyLevel>,
    last_entries: usize,
}

impl Classifier {
    /// Create the pipelines and persistent buffers.
    ///
    /// `max_candidates` may not exceed [`MAX_CANDIDATES`]; a larger transaction
    /// is chunked by the caller, exactly as the plan specifies.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        max_candidates: usize,
    ) -> Result<Self, String> {
        if max_candidates == 0 || max_candidates > MAX_CANDIDATES {
            return Err(format!(
                "classifier candidate cap {max_candidates} is outside 1..={MAX_CANDIDATES}"
            ));
        }
        let block_source = format!(
            "{}\n{}\n{}",
            include_str!("fbm_terrain.wgsl"),
            include_str!("tape_interval.wgsl"),
            include_str!("classify.wgsl")
        );
        let block_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf-classify"),
            source: wgpu::ShaderSource::Wgsl(
                crate::sampled_field_shader(&block_source, &["interval_consts"]).into(),
            ),
        });
        let scan_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf-classify-scan"),
            source: wgpu::ShaderSource::Wgsl(include_str!("classify_scan.wgsl").into()),
        });
        let compact_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf-classify-compact"),
            source: wgpu::ShaderSource::Wgsl(include_str!("classify_compact.wgsl").into()),
        });
        let levels_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf-classify-levels"),
            source: wgpu::ShaderSource::Wgsl(include_str!("classify_levels.wgsl").into()),
        });

        let classify_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf-classify-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        });
        let scan_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf-classify-scan-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        });
        let compact_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf-classify-compact-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, true),
            ],
        });
        let levels_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf-classify-levels-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        });

        let pipeline = |module: &wgpu::ShaderModule,
                        layout: &wgpu::BindGroupLayout,
                        entry: &str,
                        label: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(
                    &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some(label),
                        bind_group_layouts: &[layout],
                        push_constant_ranges: &[],
                    }),
                ),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let block_pipeline = pipeline(
            &block_module,
            &classify_layout,
            "main",
            "sdf-classify-blocks",
        );
        let cell_pipeline = pipeline(
            &block_module,
            &classify_layout,
            "cell_main",
            "sdf-classify-cells",
        );
        let debug_pipeline = pipeline(
            &block_module,
            &classify_layout,
            "debug_interval",
            "sdf-classify-debug",
        );
        let scan_pipeline = pipeline(&scan_module, &scan_layout, "main", "sdf-classify-scan");
        let compact_pipeline = pipeline(
            &compact_module,
            &compact_layout,
            "main",
            "sdf-classify-compact",
        );
        let levels_pipeline = pipeline(
            &levels_module,
            &levels_layout,
            "main",
            "sdf-classify-levels",
        );

        let record_bytes = (RECORD_WORDS * size_of::<u32>()) as u64;
        let prefix_bytes = ((max_candidates + 1) * size_of::<u32>()) as u64;

        let edits = storage_buffer(
            device,
            "sdf-classify-edits",
            (MAX_EDITS * size_of::<GpuEdit>()) as u64,
        );
        let instrs = storage_buffer(
            device,
            "sdf-classify-instrs",
            (MAX_INSTR_WORDS * size_of::<u32>()) as u64,
        );
        let consts = storage_buffer(
            device,
            "sdf-classify-consts",
            (MAX_CONST_WORDS * size_of::<f32>()) as u64,
        );
        let levels = storage_buffer(
            device,
            "sdf-classify-levels",
            (MAX_LEVELS * size_of::<LevelDesc>()) as u64,
        );
        let entries = storage_buffer(
            device,
            "sdf-classify-entries",
            (MAX_ENTRIES * size_of::<u32>()) as u64,
        );
        let records = storage_buffer(device, "sdf-classify-records", record_bytes);
        let refs = storage_buffer(
            device,
            "sdf-classify-refs",
            (REF_WORDS * size_of::<u32>()) as u64,
        );
        let prefix = storage_buffer(device, "sdf-classify-prefix", prefix_bytes);
        let jobs = storage_buffer(
            device,
            "sdf-classify-jobs",
            ((JOB_BASE + max_candidates * 4) * size_of::<u32>()) as u64,
        );
        let info = storage_buffer(device, "sdf-classify-info", (MAX_EDITS * 20) as u64);
        let map_patch = storage_buffer(
            device,
            "sdf-classify-map",
            (max_candidates * size_of::<u32>()) as u64,
        );
        let runs = storage_buffer(
            device,
            "sdf-classify-runs",
            (MAX_RUNS * size_of::<Run>()) as u64,
        );
        let header = storage_buffer(device, "sdf-classify-header", size_of::<Header>() as u64);
        let candidates = storage_buffer(
            device,
            "sdf-classify-candidates",
            (max_candidates * 4 * size_of::<u32>()) as u64,
        );

        let u_block = [
            uniform_buffer(device, "sdf-classify-block-coarse-count"),
            uniform_buffer(device, "sdf-classify-block-coarse-write"),
            uniform_buffer(device, "sdf-classify-block-mid-count"),
            uniform_buffer(device, "sdf-classify-block-mid-write"),
        ];
        let u_cell = [
            uniform_buffer(device, "sdf-classify-cell-count"),
            uniform_buffer(device, "sdf-classify-cell-write"),
        ];
        let u_scan = [
            uniform_buffer(device, "sdf-classify-scan-coarse"),
            uniform_buffer(device, "sdf-classify-scan-mid"),
            uniform_buffer(device, "sdf-classify-scan-cells"),
        ];
        let u_compact = uniform_buffer(device, "sdf-classify-compact");
        let u_levels = uniform_buffer(device, "sdf-classify-levels-params");

        let classify_bg = |u: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sdf-classify-bg"),
                layout: &classify_layout,
                entries: &[
                    bind_entry(0, u, 16),
                    bind_entry(1, &instrs, (MAX_INSTR_WORDS * 4) as u64),
                    bind_entry(2, &consts, (MAX_CONST_WORDS * 4) as u64),
                    bind_entry(3, &edits, (MAX_EDITS * size_of::<GpuEdit>()) as u64),
                    bind_entry(4, &levels, (MAX_LEVELS * size_of::<LevelDesc>()) as u64),
                    bind_entry(5, &entries, (MAX_ENTRIES * 4) as u64),
                    bind_entry(6, &records, record_bytes),
                    bind_entry(7, &refs, (REF_WORDS * 4) as u64),
                    bind_entry(8, &header, size_of::<Header>() as u64),
                ],
            })
        };
        // The cell pass reads the same layout but binds candidates/cell records
        // at 5/6.
        let cell_bg = |u: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sdf-classify-cell-bg"),
                layout: &classify_layout,
                entries: &[
                    bind_entry(0, u, 16),
                    bind_entry(1, &instrs, (MAX_INSTR_WORDS * 4) as u64),
                    bind_entry(2, &consts, (MAX_CONST_WORDS * 4) as u64),
                    bind_entry(3, &edits, (MAX_EDITS * size_of::<GpuEdit>()) as u64),
                    bind_entry(4, &levels, (MAX_LEVELS * size_of::<LevelDesc>()) as u64),
                    bind_entry(5, &candidates, (max_candidates * 4 * 4) as u64),
                    bind_entry(6, &records, record_bytes),
                    bind_entry(7, &refs, (REF_WORDS * 4) as u64),
                    bind_entry(8, &header, size_of::<Header>() as u64),
                ],
            })
        };
        let scan_bg = |u: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sdf-classify-scan-bg"),
                layout: &scan_layout,
                entries: &[
                    bind_entry(0, u, 16),
                    bind_entry(1, &entries, (MAX_ENTRIES * 4) as u64),
                    bind_entry(2, &records, record_bytes),
                    bind_entry(3, &prefix, prefix_bytes),
                    bind_entry(4, &header, size_of::<Header>() as u64),
                ],
            })
        };

        let bg_block = [
            classify_bg(&u_block[0]),
            classify_bg(&u_block[1]),
            classify_bg(&u_block[2]),
            classify_bg(&u_block[3]),
        ];
        let bg_cell = [cell_bg(&u_cell[0]), cell_bg(&u_cell[1])];
        let bg_scan = [
            scan_bg(&u_scan[0]),
            scan_bg(&u_scan[1]),
            scan_bg(&u_scan[2]),
        ];
        let bg_compact = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf-classify-compact-bg"),
            layout: &compact_layout,
            entries: &[
                bind_entry(0, &u_compact, 16),
                bind_entry(1, &candidates, (max_candidates * 4 * 4) as u64),
                bind_entry(2, &records, record_bytes),
                bind_entry(3, &prefix, prefix_bytes),
                bind_entry(4, &jobs, (max_candidates * 4 * 4) as u64),
                bind_entry(5, &map_patch, (max_candidates * 4) as u64),
                bind_entry(6, &header, size_of::<Header>() as u64),
                bind_entry(7, &runs, (MAX_RUNS * size_of::<Run>()) as u64),
            ],
        });
        let bg_levels = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf-classify-levels-bg"),
            layout: &levels_layout,
            entries: &[
                bind_entry(0, &u_levels, 16),
                bind_entry(1, &levels, (MAX_LEVELS * size_of::<LevelDesc>()) as u64),
                bind_entry(2, &prefix, prefix_bytes),
                bind_entry(3, &jobs, ((JOB_BASE + max_candidates * 4) * 4) as u64),
                bind_entry(4, &header, size_of::<Header>() as u64),
            ],
        });

        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            block_pipeline,
            cell_pipeline,
            debug_pipeline,
            scan_pipeline,
            compact_pipeline,
            levels_pipeline,
            edits,
            instrs,
            consts,
            levels,
            entries,
            records,
            refs,
            prefix,
            jobs,
            info,
            map_patch,
            runs,
            header,
            candidates,
            u_block,
            u_cell,
            u_scan,
            u_compact,
            u_levels,
            bg_block,
            bg_cell,
            bg_scan,
            bg_compact,
            bg_levels,
            coarse_count: 0,
            last_candidates: Vec::new(),
            last_levels: Vec::new(),
            last_entries: 0,
        })
    }

    /// Evaluate one edit's interval over one cell on the GPU. Diagnostic only.
    #[allow(dead_code)]
    pub fn debug_interval(
        &mut self,
        queue: &wgpu::Queue,
        edit_id: u32,
        level: u32,
        cell: u32,
    ) -> Result<(f32, f32), String> {
        let params = BlockParams {
            first: edit_id,
            count: level,
            edit_count: cell,
            write: 0,
        };
        queue.write_buffer(&self.u_block[0], 0, bytemuck::bytes_of(&params));
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-classify-debug"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdf-classify-debug-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.debug_pipeline);
            pass.set_bind_group(0, &self.bg_block[0], &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit(Some(encoder.finish()));
        self.wait()?;
        let data = self.read_buffer(&self.refs, 8)?;
        let words: &[u32] = bytemuck::cast_slice(&data[..8]);
        Ok((f32::from_bits(words[0]), f32::from_bits(words[1])))
    }

    /// The persistent reference arena, for the mode-4 bake bind group.
    pub fn refs_buffer(&self) -> &wgpu::Buffer {
        &self.refs
    }

    /// The job table, for the mode-4 bake bind group.
    #[allow(dead_code)]
    pub fn jobs_buffer(&self) -> &wgpu::Buffer {
        &self.jobs
    }

    /// The job arena (level headers then compact jobs), for the mode-4 bake.
    pub fn job_arena_buffer(&self) -> &wgpu::Buffer {
        &self.jobs
    }

    /// Per-edit tape ranges, for the mode-4 bake's `eval_edit_tape`.
    pub fn info_buffer(&self) -> &wgpu::Buffer {
        &self.info
    }

    /// The edit table, for diagnostics and reuse by a future GPU proof.
    #[allow(dead_code)]
    pub fn edits_buffer(&self) -> &wgpu::Buffer {
        &self.edits
    }

    /// Upload inputs and encode every classifier pass into `encoder`.
    ///
    /// The caller submits the encoder; the bake and the row-run copies can be
    /// part of the same submission. Results are read back only after the fence.
    pub fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        input: &ClassifyInput<'_>,
        mut timers: Option<&mut crate::GpuTimers>,
    ) -> Result<(), String> {
        self.validate(input)?;
        self.upload(queue, input)?;

        let candidate_count = input.candidates.len() as u32;
        let coarse_count = self.coarse_count as u32;
        let mid_count = (self.last_entries as u32) - coarse_count;

        let mut pass = |encoder: &mut wgpu::CommandEncoder,
                        label: &'static str,
                        pipeline: &wgpu::ComputePipeline,
                        bg: &wgpu::BindGroup,
                        count: u32,
                        workgroup: u32| {
            if count == 0 {
                return;
            }
            let timestamp_writes = timers.as_deref_mut().and_then(|timers| {
                timers.compute_pass_timestamps(crate::GpuSpanKind::Classify { pass: label }, count)
            });
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes,
            });
            cpass.set_pipeline(pipeline);
            cpass.set_bind_group(0, bg, &[]);
            cpass.dispatch_workgroups(count.div_ceil(workgroup), 1, 1);
        };

        // Count, scan, write for each level of the hierarchy.
        pass(
            encoder,
            "sdf-classify-coarse-count",
            &self.block_pipeline,
            &self.bg_block[0],
            coarse_count,
            64,
        );
        pass(
            encoder,
            "sdf-classify-scan-coarse",
            &self.scan_pipeline,
            &self.bg_scan[0],
            1,
            1,
        );
        pass(
            encoder,
            "sdf-classify-coarse-write",
            &self.block_pipeline,
            &self.bg_block[1],
            coarse_count,
            64,
        );

        pass(
            encoder,
            "sdf-classify-mid-count",
            &self.block_pipeline,
            &self.bg_block[2],
            mid_count,
            64,
        );
        pass(
            encoder,
            "sdf-classify-scan-mid",
            &self.scan_pipeline,
            &self.bg_scan[1],
            1,
            1,
        );
        pass(
            encoder,
            "sdf-classify-mid-write",
            &self.block_pipeline,
            &self.bg_block[3],
            mid_count,
            64,
        );

        pass(
            encoder,
            "sdf-classify-cell-count",
            &self.cell_pipeline,
            &self.bg_cell[0],
            candidate_count,
            64,
        );
        pass(
            encoder,
            "sdf-classify-scan-cells",
            &self.scan_pipeline,
            &self.bg_scan[2],
            1,
            1,
        );
        pass(
            encoder,
            "sdf-classify-cell-write",
            &self.cell_pipeline,
            &self.bg_cell[1],
            candidate_count,
            64,
        );
        pass(
            encoder,
            "sdf-classify-compact",
            &self.compact_pipeline,
            &self.bg_compact,
            candidate_count,
            64,
        );
        pass(
            encoder,
            "sdf-classify-levels",
            &self.levels_pipeline,
            &self.bg_levels,
            input.levels.len() as u32,
            64,
        );
        Ok(())
    }

    /// Encode, submit, and wait for the classifier alone. Tests and shadow mode
    /// use this; the streaming path encodes into its bake submission instead.
    pub fn run(
        &mut self,
        queue: &wgpu::Queue,
        input: &ClassifyInput<'_>,
    ) -> Result<ClassifySummary, String> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-classify-run"),
            });
        self.encode(&mut encoder, queue, input, None)?;
        queue.submit(Some(encoder.finish()));
        self.wait()?;
        self.read_summary()
    }

    fn validate(&mut self, input: &ClassifyInput<'_>) -> Result<(), String> {
        if input.corpus.has_deformation() {
            return Err("GPU classifier requires CPU planning for deformed operands".into());
        }
        if input.list.len() > MAX_EDITS {
            return Err(format!(
                "classifier edit table holds {MAX_EDITS} edits, the revision has {}",
                input.list.len()
            ));
        }
        if input.corpus.edits != input.list.len() {
            return Err(format!(
                "classifier corpus has {} edits, the list has {}",
                input.corpus.edits,
                input.list.len()
            ));
        }
        if input.candidates.len() > MAX_CANDIDATES {
            return Err(format!(
                "classifier candidate cap is {MAX_CANDIDATES}, the transaction has {}",
                input.candidates.len()
            ));
        }
        if input.levels.len() > MAX_LEVELS {
            return Err(format!(
                "classifier supports {MAX_LEVELS} levels, the transaction has {}",
                input.levels.len()
            ));
        }
        if input.runs.runs().len() > MAX_RUNS {
            return Err(format!(
                "classifier run table holds {MAX_RUNS} runs, the run set has {}",
                input.runs.runs().len()
            ));
        }
        let mut expected = 0u32;
        for level in input.levels {
            if level.cell_start != expected {
                return Err(format!(
                    "level candidate ranges are not contiguous at {} (expected {expected})",
                    level.cell_start
                ));
            }
            if level.grid != BRICK_GRID {
                return Err(format!("classifier requires a {BRICK_GRID}³ grid"));
            }
            expected += level.cell_count;
        }
        if expected != input.candidates.len() as u32 {
            return Err(format!(
                "level ranges cover {expected} candidates, the array has {}",
                input.candidates.len()
            ));
        }
        if !input.corpus.instrs.len() <= MAX_INSTR_WORDS {
            return Err(format!(
                "corpus instruction arena has {} words, the classifier holds {MAX_INSTR_WORDS}",
                input.corpus.instrs.len()
            ));
        }
        if input.corpus.consts.len() > MAX_CONST_WORDS {
            return Err(format!(
                "corpus constant pool has {} values, the classifier holds {MAX_CONST_WORDS}",
                input.corpus.consts.len()
            ));
        }
        if input.corpus.instrs.len() > MAX_INSTR_WORDS {
            return Err(format!(
                "corpus instruction arena has {} words, the classifier holds {MAX_INSTR_WORDS}",
                input.corpus.instrs.len()
            ));
        }
        Ok(())
    }

    fn upload(&mut self, queue: &wgpu::Queue, input: &ClassifyInput<'_>) -> Result<(), String> {
        // Edits: outward-converted AABBs, blend rounded up, packed tape range.
        let mut edits = vec![GpuEdit::default(); input.list.len()];
        for (id, edit) in input.list.edits().iter().enumerate() {
            let info = input.corpus.info[id];
            let supported =
                tape_supported(&input.corpus.instrs, info.instr_offset, info.instr_count);
            let mut flags = u32::from(edit.op.kind());
            if edit.has_distance_bound() {
                flags |= FLAG_HAS_DISTANCE;
            }
            if supported {
                flags |= FLAG_INTERVAL_SUPPORTED;
            }
            let aabb_min = outward_min(edit.aabb.min);
            let aabb_max = outward_max(edit.aabb.max);
            let blend = outward_max_scalar(edit.op.blend());
            edits[id] = GpuEdit {
                aabb_min: [aabb_min.x as f32, aabb_min.y as f32, aabb_min.z as f32],
                flags,
                aabb_max: [aabb_max.x as f32, aabb_max.y as f32, aabb_max.z as f32],
                blend: blend as f32,
                instr_offset: info.instr_offset,
                instr_count: info.instr_count,
                const_offset: info.const_offset,
                output_reg: info.output_reg,
                registers: info.registers,
                opk: input.corpus.opk[id],
                pad0: 0,
                pad1: 0,
            };
        }
        queue.write_buffer(&self.edits, 0, bytemuck::cast_slice(&edits));
        queue.write_buffer(&self.instrs, 0, bytemuck::cast_slice(&input.corpus.instrs));
        queue.write_buffer(&self.consts, 0, bytemuck::cast_slice(&input.corpus.consts));
        queue.write_buffer(
            &self.info,
            0,
            bytemuck::cast_slice(&input.corpus.info[..input.list.len()]),
        );

        // Candidate array, padded to the four-word record.
        let mut candidates = vec![0u32; input.candidates.len() * 4];
        for (i, &(cell, level)) in input.candidates.iter().enumerate() {
            candidates[i * 4] = cell;
            candidates[i * 4 + 1] = level;
        }
        queue.write_buffer(&self.candidates, 0, bytemuck::cast_slice(&candidates));

        // Level descriptors.
        let mut levels = vec![LevelDesc::default(); input.levels.len().max(1)];
        for (i, level) in input.levels.iter().enumerate() {
            levels[i] = LevelDesc {
                origin: level.origin,
                brick_size: level.brick_size,
                cell_start: level.cell_start,
                cell_count: level.cell_count,
                grid: level.grid,
                pad: 0,
            };
        }
        queue.write_buffer(&self.levels, 0, bytemuck::cast_slice(&levels));

        // Unique aligned block lists, coarse then refinement.
        let mut coarse: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        let mut mids: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        for &(cell, level) in input.candidates {
            if cell >= BRICK_GRID * BRICK_GRID * BRICK_GRID {
                return Err(format!("candidate cell {cell} is outside the level grid"));
            }
            if level as usize >= input.levels.len() {
                return Err(format!(
                    "candidate level {level} is outside the level table"
                ));
            }
            let (x, y, z) = cell_coords(cell);
            let coarse_index =
                (x / BLOCK_BRICKS) + 8 * ((y / BLOCK_BRICKS) + 8 * (z / BLOCK_BRICKS));
            coarse.insert(level * 512 + coarse_index);
            let mid_index = (x / MID_BRICKS) + 32 * ((y / MID_BRICKS) + 32 * (z / MID_BRICKS));
            mids.insert(COARSE_TABLE + level * 32_768 + mid_index);
        }
        let coarse_count = coarse.len();
        let mut entries: Vec<u32> = Vec::with_capacity(coarse.len() + mids.len());
        entries.extend(coarse);
        entries.extend(mids);
        if entries.len() > MAX_ENTRIES {
            return Err(format!(
                "classifier entry list needs {} blocks, the buffer holds {MAX_ENTRIES}",
                entries.len()
            ));
        }
        queue.write_buffer(&self.entries, 0, bytemuck::cast_slice(&entries));

        // Run table.
        let mut runs = vec![Run::default(); MAX_RUNS];
        for (i, run) in input.runs.runs().iter().enumerate() {
            runs[i] = Run {
                base: run.base,
                len: run.len,
            };
        }
        queue.write_buffer(&self.runs, 0, bytemuck::cast_slice(&runs));

        let header = Header {
            job_count: 0,
            overflow: 0,
            used_slots: 0,
            bad_edit: u32::MAX,
            ..Default::default()
        };
        queue.write_buffer(&self.header, 0, bytemuck::bytes_of(&header));

        let candidate_count = input.candidates.len() as u32;
        let balls = [
            BlockParams {
                first: 0,
                count: coarse_count as u32,
                edit_count: input.list.len() as u32,
                write: 0,
            },
            BlockParams {
                first: 0,
                count: coarse_count as u32,
                edit_count: input.list.len() as u32,
                write: 1,
            },
            BlockParams {
                first: coarse_count as u32,
                count: (entries.len() - coarse_count) as u32,
                edit_count: input.list.len() as u32,
                write: 0,
            },
            BlockParams {
                first: coarse_count as u32,
                count: (entries.len() - coarse_count) as u32,
                edit_count: input.list.len() as u32,
                write: 1,
            },
        ];
        for (buffer, params) in self.u_block.iter().zip(balls) {
            queue.write_buffer(buffer, 0, bytemuck::bytes_of(&params));
        }
        for (i, write) in [0u32, 1u32].into_iter().enumerate() {
            let params = BlockParams {
                first: 0,
                count: candidate_count,
                edit_count: input.list.len() as u32,
                write,
            };
            queue.write_buffer(&self.u_cell[i], 0, bytemuck::bytes_of(&params));
        }
        let scans = [
            ScanParams {
                offset: 0,
                count: coarse_count as u32,
                stage: 0,
                ref_capacity: (REF_WORDS / 2) as u32,
            },
            ScanParams {
                offset: coarse_count as u32,
                count: (entries.len() - coarse_count) as u32,
                stage: 1,
                ref_capacity: (REF_WORDS / 2) as u32,
            },
            ScanParams {
                offset: 0,
                count: candidate_count,
                stage: 2,
                ref_capacity: (REF_WORDS / 2) as u32,
            },
        ];
        for (buffer, params) in self.u_scan.iter().zip(scans) {
            queue.write_buffer(buffer, 0, bytemuck::bytes_of(&params));
        }
        let compact = CompactParams {
            candidate_count,
            run_count: input.runs.runs().len() as u32,
            _pad0: 0,
            _pad1: 0,
        };
        queue.write_buffer(&self.u_compact, 0, bytemuck::bytes_of(&compact));
        let levels_params = LevelParams {
            level_count: input.levels.len() as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        queue.write_buffer(&self.u_levels, 0, bytemuck::bytes_of(&levels_params));

        self.coarse_count = coarse_count;
        self.last_entries = entries.len();
        self.last_candidates = input.candidates.to_vec();
        self.last_levels = input.levels.to_vec();
        Ok(())
    }

    /// Read the deferred scalar summary (§4.6).
    pub fn read_summary(&self) -> Result<ClassifySummary, String> {
        let data = self.read_buffer(&self.header, size_of::<Header>())?;
        Ok(ClassifySummary::from_header(bytemuck::from_bytes(&data)))
    }

    /// Append the result transfers to the bake submission so one mapping
    /// signals that both the results and the atlas writes are ready.
    pub(crate) fn submit_with_readback(
        &self,
        mut encoder: wgpu::CommandEncoder,
    ) -> (wgpu::SubmissionIndex, ClassifyReadback) {
        let header_bytes = size_of::<Header>();
        let record_bytes = self.last_candidates.len() * 6 * size_of::<u32>();
        let map_bytes = self.last_candidates.len() * size_of::<u32>();
        let records_end = header_bytes + record_bytes;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-classify-stream-readback"),
            size: (records_end + map_bytes) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&self.header, 0, &buffer, 0, header_bytes as u64);
        encoder.copy_buffer_to_buffer(
            &self.records,
            (CELL_RECORD_BASE * size_of::<u32>()) as u64,
            &buffer,
            header_bytes as u64,
            record_bytes as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.map_patch,
            0,
            &buffer,
            records_end as u64,
            map_bytes as u64,
        );
        let submission = self.queue.submit(Some(encoder.finish()));
        let (tx, ready) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        (
            submission,
            ClassifyReadback {
                buffer,
                records_end,
                ready,
            },
        )
    }

    pub(crate) fn try_read_batch(
        &self,
        readback: &ClassifyReadback,
    ) -> Result<Option<Vec<CandidateResult>>, String> {
        match readback.ready.try_recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => return Err(format!("classifier readback map failed: {error:?}")),
            Err(std::sync::mpsc::TryRecvError::Empty) => return Ok(None),
            Err(error) => return Err(format!("classifier readback channel failed: {error}")),
        }
        let data = readback.buffer.slice(..).get_mapped_range();
        let header_bytes = size_of::<Header>();
        let summary = ClassifySummary::from_header(bytemuck::from_bytes(&data[..header_bytes]));
        if std::env::var_os("SDF_GPU_CLASSIFY_TRACE").is_some() {
            eprintln!(
                "classify trace: {} cells, {} levels, summary {:?}",
                self.last_candidates.len(),
                self.last_levels.len(),
                summary,
            );
        }
        let results = if summary.is_ok() {
            self.decode_candidates(
                &data[header_bytes..readback.records_end],
                &data[readback.records_end..],
                summary.job_count,
            )
            .map(Some)
        } else {
            Err(format!(
                "GPU classifier failed: overflow {}, bad edit {}",
                summary.overflow, summary.bad_edit
            ))
        };
        drop(data);
        readback.buffer.unmap();
        results
    }

    /// Read the compact job table (`job_count` records).
    pub fn read_jobs(&self, job_count: u32) -> Result<Vec<ClassifyJob>, String> {
        let count = job_count as usize;
        if count > MAX_CANDIDATES {
            return Err(format!("job count {count} exceeds {MAX_CANDIDATES}"));
        }
        let bytes = count * 4 * size_of::<u32>();
        let data = self.read_buffer_at(&self.jobs, (JOB_BASE * 4) as u64, bytes)?;
        let words: &[u32] = bytemuck::cast_slice(&data[..bytes]);
        Ok(words
            .chunks_exact(4)
            .map(|job| ClassifyJob {
                slot: job[0],
                cell: job[1],
                ref_first: job[2],
                ref_count: job[3],
            })
            .collect())
    }

    /// Read the deferred per-candidate result table: occupancy, slot, bounds,
    /// and the ref range. This is the residency + published-bounds readback.
    pub fn read_candidates(
        &self,
        candidate_count: u32,
        job_count: u32,
    ) -> Result<Vec<CandidateResult>, String> {
        let count = candidate_count as usize;
        if count > MAX_CANDIDATES {
            return Err(format!("candidate count {count} exceeds {MAX_CANDIDATES}"));
        }
        let cells = self.read_buffer_at(
            &self.records,
            (CELL_RECORD_BASE * size_of::<u32>()) as u64,
            count * 6 * size_of::<u32>(),
        )?;
        let maps = self.read_buffer(&self.map_patch, count * size_of::<u32>())?;
        self.decode_candidates(&cells[..count * 6 * 4], &maps[..count * 4], job_count)
    }

    fn decode_candidates(
        &self,
        cells: &[u8],
        maps: &[u8],
        job_count: u32,
    ) -> Result<Vec<CandidateResult>, String> {
        let cells: &[u32] = bytemuck::cast_slice(cells);
        let maps: &[u32] = bytemuck::cast_slice(maps);
        let mut out = Vec::with_capacity(maps.len());
        let mut seen_jobs = 0u32;
        for (i, slot) in maps.iter().enumerate() {
            let (cell, level) = self.last_candidates[i];
            let base = i * 6;
            let occupied = cells[base + 4] != 0;
            if occupied {
                seen_jobs += 1;
            }
            out.push(CandidateResult {
                level,
                cell,
                occupied,
                slot: *slot,
                occ_lo: f32::from_bits(cells[base]),
                occ_hi: f32::from_bits(cells[base + 1]),
                ref_first: cells[base + 2],
                ref_count: cells[base + 3],
            });
        }
        if seen_jobs != job_count {
            return Err(format!(
                "classifier map records {seen_jobs} occupied cells but the job count is {job_count}"
            ));
        }
        Ok(out)
    }

    /// Read the active edit ids of one job's reference range.
    #[allow(dead_code)]
    pub fn read_job_refs(&self, job: &ClassifyJob) -> Result<Vec<u32>, String> {
        let bytes = job.ref_count as usize * 2 * size_of::<u32>();
        let first = job.ref_first as usize * 2 * size_of::<u32>();
        let data = self.read_buffer(&self.refs, first + bytes)?;
        let words: &[u32] = bytemuck::cast_slice(&data[first..]);
        Ok(words.chunks_exact(2).map(|pair| pair[0]).collect())
    }

    /// Read the whole active-reference region in one transfer. Tests and the
    /// deferred readback path use this instead of per-job round trips.
    pub fn read_refs(&self, ref_words: u32) -> Result<Vec<u32>, String> {
        let words = ref_words as usize;
        if words > REF_WORDS {
            return Err(format!("ref word count {words} exceeds {REF_WORDS}"));
        }
        let bytes = words * size_of::<u32>();
        let data = self.read_buffer(&self.refs, bytes)?;
        Ok(bytemuck::cast_slice(&data[..bytes]).to_vec())
    }

    fn read_buffer(&self, buffer: &wgpu::Buffer, bytes: usize) -> Result<Vec<u8>, String> {
        self.read_buffer_at(buffer, 0, bytes)
    }

    fn read_buffer_at(
        &self,
        buffer: &wgpu::Buffer,
        offset: u64,
        bytes: usize,
    ) -> Result<Vec<u8>, String> {
        let size = bytes.max(4) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-classify-readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-classify-readback-copy"),
            });
        encoder.copy_buffer_to_buffer(buffer, offset, &staging, 0, size);
        self.queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.wait()?;
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => return Err(format!("classifier readback map failed: {error:?}")),
            Err(error) => return Err(format!("classifier readback channel failed: {error}")),
        }
        let data = slice.get_mapped_range().to_vec();
        staging.unmap();
        Ok(data)
    }

    fn wait(&self) -> Result<(), String> {
        self.device
            .poll(wgpu::PollType::Wait)
            .map(|_| ())
            .map_err(|error| format!("classifier poll failed: {error:?}"))
    }
}

fn cell_coords(cell: u32) -> (u32, u32, u32) {
    let g = BRICK_GRID;
    (cell % g, (cell / g) % g, cell / (g * g))
}

/// True when every opcode in `[first, first + count)` has an interval rule.
fn tape_supported(instrs: &[u32], first: u32, count: u32) -> bool {
    let start = first as usize * 2;
    let end = start + count as usize * 2;
    instrs.get(start..end).is_some_and(|window| {
        window
            .iter()
            .step_by(2)
            .all(|word| (word & 0xFF) <= sdf_core::Op::SampledField as u32)
    })
}

/// Round an f64 down to f32 and then one f32 step further down, so the cast can
/// never make a box smaller than the f64 original.
fn outward_min(value: sdf_core::Vec3) -> sdf_core::Vec3 {
    sdf_core::Vec3::new(lower_f32(value.x), lower_f32(value.y), lower_f32(value.z))
}

fn outward_max(value: sdf_core::Vec3) -> sdf_core::Vec3 {
    sdf_core::Vec3::new(upper_f32(value.x), upper_f32(value.y), upper_f32(value.z))
}

fn outward_max_scalar(value: f64) -> f64 {
    upper_f32(value)
}

fn lower_f32(value: f64) -> f64 {
    let cast = value as f32;
    let widened = f64::from(cast);
    let adjusted = if widened > value {
        next_down_f32(cast)
    } else {
        cast
    };
    // One extra step: f64 -> f32 is not the only rounding in the chain.
    f64::from(next_down_f32(adjusted))
}

fn upper_f32(value: f64) -> f64 {
    let cast = value as f32;
    let widened = f64::from(cast);
    let adjusted = if widened < value {
        next_up_f32(cast)
    } else {
        cast
    };
    f64::from(next_up_f32(adjusted))
}

fn next_up_f32(value: f32) -> f32 {
    if value.is_nan() || value == f32::INFINITY {
        return value;
    }
    if value == 0.0 {
        return f32::from_bits(1);
    }
    let bits = value.to_bits();
    f32::from_bits(if value > 0.0 { bits + 1 } else { bits - 1 })
}

fn next_down_f32(value: f32) -> f32 {
    -next_up_f32(-value)
}

// The exact-box bound is a pair of f32s; the public result widens it when the
// reuse proof consumes it.
const _: () = assert!(size_of::<GpuEdit>() == 64);
const _: () = assert!(size_of::<LevelDesc>() == 32);
const _: () = assert!(size_of::<Header>() == 56);
const _: () = assert!(size_of::<Run>() == 8);
const _: () = assert!(EMPTY_SLOT == u32::MAX);

#[cfg(test)]
mod tests {
    use super::*;
    use sdf_core::atlas::SlotAllocator;
    use sdf_core::bake::fold_active;
    use sdf_core::brickmap::BrickmapDomain;
    use sdf_core::classify::{classify_cell, classify_cells};
    use sdf_core::{CellPlanner, Interval, Node, Vec3};

    fn context() -> crate::GpuContext {
        crate::GpuContext::new().expect("GPU context")
    }

    fn scene() -> Node {
        let blob = Node::smooth_union(
            Node::sphere(0.9),
            Node::translate(Vec3::new(0.6, 0.1, -0.2), Node::cuboid(Vec3::splat(0.4))),
            0.15,
        );
        Node::difference(
            blob,
            Node::translate(Vec3::new(0.0, -0.8, 0.0), Node::sphere(0.3)),
        )
    }

    fn terrain_scene() -> Node {
        Node::translate(
            Vec3::ZERO,
            Node::fbm_terrain(sdf_core::FbmTerrain::new(8.0, 4.0, 4.0, 3, 7)),
        )
    }

    /// Candidates around the surface: the CPU reference's occupied cells plus
    /// their one-brick ring, which is what a conservative dirty projection
    /// produces. Two far cells exercise the empty path and the map write.
    fn candidates(list: &EditList, domain: &BrickmapDomain) -> Vec<(u32, u32)> {
        let all: Vec<u32> = (0..BRICK_GRID * BRICK_GRID * BRICK_GRID).collect();
        let reference = classify_cells(list, domain, &all);
        let mut set = std::collections::BTreeSet::new();
        for cell in reference.cells.iter().filter(|cell| cell.occupied) {
            let (x, y, z) = cell_coords(cell.cell);
            for dz in -1i32..=1 {
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let nx = x as i32 + dx;
                        let ny = y as i32 + dy;
                        let nz = z as i32 + dz;
                        if (0..BRICK_GRID as i32).contains(&nx)
                            && (0..BRICK_GRID as i32).contains(&ny)
                            && (0..BRICK_GRID as i32).contains(&nz)
                        {
                            set.insert(domain.index(nx as u32, ny as u32, nz as u32));
                        }
                    }
                }
            }
        }
        set.insert(domain.index(1, 1, 1));
        set.insert(domain.index(62, 62, 62));
        set.into_iter().map(|cell| (cell, 0u32)).collect()
    }

    fn level(domain: &BrickmapDomain, cells: usize) -> ClassifyLevel {
        ClassifyLevel {
            origin: [
                domain.origin().x as f32,
                domain.origin().y as f32,
                domain.origin().z as f32,
            ],
            brick_size: domain.brick_size() as f32,
            cell_start: 0,
            cell_count: cells as u32,
            grid: BRICK_GRID,
        }
    }

    struct Outcome {
        summary: ClassifySummary,
        results: Vec<CandidateResult>,
        jobs: Vec<ClassifyJob>,
        refs: Vec<u32>,
    }

    fn classify(
        ctx: &crate::GpuContext,
        list: &EditList,
        domain: &BrickmapDomain,
        candidates: &[(u32, u32)],
    ) -> Outcome {
        let corpus = EditCorpus::pack(list).expect("pack");
        let mut allocator = SlotAllocator::new(MAX_CANDIDATES);
        let runs = allocator
            .reserve_runs(candidates.len(), MAX_RUNS)
            .expect("run set");
        let levels = [level(domain, candidates.len())];
        let mut classifier =
            Classifier::new(ctx.device(), ctx.queue(), MAX_CANDIDATES).expect("classifier");
        let input = ClassifyInput {
            list,
            corpus: &corpus,
            levels: &levels,
            candidates,
            runs: &runs,
        };
        let summary = classifier.run(ctx.queue(), &input).expect("classify");
        assert!(summary.is_ok(), "classifier failed: {summary:?}");
        let results = classifier
            .read_candidates(candidates.len() as u32, summary.job_count)
            .expect("results");
        let jobs = classifier.read_jobs(summary.job_count).expect("jobs");
        let refs = classifier.read_refs(summary.ref_words).expect("refs");
        Outcome {
            summary,
            results,
            jobs,
            refs,
        }
    }

    /// Field samples over a 3³ grid inside the brick, including the corners.
    fn samples(list: &EditList, domain: &BrickmapDomain, cell: u32) -> Vec<f64> {
        let b = domain.brick_aabb(cell);
        let mut out = Vec::with_capacity(27);
        for x in [b.min.x, (b.min.x + b.max.x) * 0.5, b.max.x] {
            for y in [b.min.y, (b.min.y + b.max.y) * 0.5, b.max.y] {
                for z in [b.min.z, (b.min.z + b.max.z) * 0.5, b.max.z] {
                    out.push(list.eval(Vec3::new(x, y, z)));
                }
            }
        }
        out
    }

    fn reference_occupied(scene: &Node, domain: &BrickmapDomain, cells: &[u32]) -> Vec<bool> {
        let mut planner = CellPlanner::new(scene, *domain).expect("planner");
        planner.occupied(cells).expect("occupancy")
    }

    #[test]
    fn gpu_classification_is_sound_and_deterministic() {
        let ctx = context();
        let scene = scene();
        let list = EditList::from_node(&scene).expect("flatten");
        let domain = BrickmapDomain::from_bounds(&scene.aabb(), BRICK_GRID).expect("domain");
        let candidates = candidates(&list, &domain);
        let outcome = classify(&ctx, &list, &domain, &candidates);
        assert_eq!(outcome.jobs.len(), outcome.summary.job_count as usize);

        let cells: Vec<u32> = candidates.iter().map(|c| c.0).collect();
        let planned = reference_occupied(&scene, &domain, &cells);
        let mut occupied = 0usize;
        let mut refs_by_cell = std::collections::HashMap::new();
        let mut ordinal = 0u32;
        for (i, result) in outcome.results.iter().enumerate() {
            let cell = candidates[i].0;
            assert_eq!(result.cell, cell);
            assert!(
                !planned[i] || result.occupied,
                "cell {cell}: GPU dropped a brick the CPU planner kept"
            );
            let values = samples(&list, &domain, cell);
            let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if lo <= 0.0 && hi >= 0.0 {
                assert!(
                    result.occupied,
                    "cell {cell}: true surface [{lo}, {hi}] was classified empty"
                );
            }
            if result.occupied {
                occupied += 1;
                assert!(
                    result.occ_lo as f64 <= lo + 1e-6 && result.occ_hi as f64 >= hi - 1e-6,
                    "cell {cell}: bound ({}, {}) misses samples [{lo}, {hi}]",
                    result.occ_lo,
                    result.occ_hi
                );
                assert_eq!(outcome.jobs[ordinal as usize].cell, cell);
                assert_eq!(outcome.jobs[ordinal as usize].slot, result.slot);
                let job = outcome.jobs[ordinal as usize];
                let first = job.ref_first as usize * 2;
                let ids: Vec<u32> = outcome.refs[first..first + job.ref_count as usize * 2]
                    .chunks_exact(2)
                    .map(|pair| pair[0])
                    .collect();
                assert!(!ids.is_empty(), "cell {cell}: occupied with no active list");
                assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
                refs_by_cell.insert(cell, ids);
                ordinal += 1;
            } else {
                assert_eq!(result.slot, EMPTY_SLOT);
            }
        }
        assert!(occupied > 0, "fixture classified nothing");
        assert_eq!(occupied, outcome.summary.job_count as usize);

        // The active list must reproduce the exact field at the sampled points:
        // a dropped edit proven inert changes nothing, a missed live edit does.
        for (cell, ids) in &refs_by_cell {
            let b = domain.brick_aabb(*cell);
            for x in [b.min.x, (b.min.x + b.max.x) * 0.5, b.max.x] {
                for y in [b.min.y, (b.min.y + b.max.y) * 0.5, b.max.y] {
                    for z in [b.min.z, (b.min.z + b.max.z) * 0.5, b.max.z] {
                        let p = Vec3::new(x, y, z);
                        let folded = fold_active(&list, ids, p);
                        let truth = list.eval(p);
                        assert!(
                            (folded - truth).abs() <= 1e-6 * (1.0 + truth.abs()),
                            "cell {cell} at {p:?}: active fold {folded} != field {truth}"
                        );
                    }
                }
            }
        }

        let second = classify(&ctx, &list, &domain, &candidates);
        assert_eq!(outcome.jobs, second.jobs);
        assert_eq!(outcome.results, second.results);
        assert_eq!(outcome.refs, second.refs);
    }

    #[test]
    fn gpu_classification_is_sound_at_far_world_coordinates() {
        // Level 0 brick sizes at a 2 km world offset are the worst case for f32
        // box arithmetic: the world ulp is comparable to the zero-test slack.
        let ctx = context();
        let scene = Node::translate(Vec3::splat(2000.0), scene());
        let list = EditList::from_node(&scene).expect("flatten");
        let domain = BrickmapDomain::from_bounds(&scene.aabb(), BRICK_GRID).expect("domain");
        let candidates = candidates(&list, &domain);
        let outcome = classify(&ctx, &list, &domain, &candidates);
        let cells: Vec<u32> = candidates.iter().map(|c| c.0).collect();
        let planned = reference_occupied(&scene, &domain, &cells);
        for (i, result) in outcome.results.iter().enumerate() {
            assert!(
                !planned[i] || result.occupied,
                "cell {} at world +2 km was dropped: {:?}",
                result.cell,
                domain.brick_aabb(result.cell)
            );
            let values = samples(&list, &domain, result.cell);
            let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if lo <= 0.0 && hi >= 0.0 {
                assert!(
                    result.occupied,
                    "cell {} at world +2 km: true surface [{lo}, {hi}] dropped",
                    result.cell
                );
            }
        }
    }

    #[test]
    fn gpu_two_boxes_keep_an_edit_the_exact_box_drops() {
        let ctx = context();
        // A brick at the origin, a large sphere whose surface crosses it, and a
        // second sphere just outside the brick but inside the 5h prune box.
        let b = 1.0;
        let domain = BrickmapDomain::new(Vec3::ZERO, BRICK_GRID, b).expect("domain");
        let base = Node::translate(
            Vec3::new(0.5 * b, -9.5 * b, 0.5 * b),
            Node::sphere(10.0 * b),
        );
        let near = Node::translate(Vec3::new(1.7 * b, 0.5 * b, 0.5 * b), Node::sphere(0.1 * b));
        let mut list = EditList::new(base);
        let near_id = list.push(sdf_core::EditOp::Union, near);
        let candidates = [(0u32, 0u32)];
        let outcome = classify(&ctx, &list, &domain, &candidates);
        let result = outcome.results[0];
        assert!(result.occupied, "the base sphere must cross the brick");
        let job = outcome.jobs[0];
        let first = job.ref_first as usize * 2;
        let ids: Vec<u32> = outcome.refs[first..first + job.ref_count as usize * 2]
            .chunks_exact(2)
            .map(|pair| pair[0])
            .collect();
        assert!(
            ids.contains(&near_id),
            "the expanded active fold dropped an off-box edit: {ids:?}"
        );
        // The CPU reference agrees on the two-box split.
        let reference = classify_cell(&list, &domain, 0);
        assert!(reference.occupied);
        assert!(reference.active.contains(&near_id));
    }

    #[test]
    fn gpu_interval_interpreter_matches_the_cpu_tape() {
        let ctx = context();
        let mut scenes = sdf_core::golden_scenes();
        scenes.push(("terrain", terrain_scene()));
        scenes.push((
            "mesh_csg",
            sdf_core::examples::mesh_csg::edits().unwrap().to_node(),
        ));
        let sparse = sdf_core::examples::mesh_csg::thin_sparse(0..3).unwrap();
        scenes.push((
            "mesh_sparse",
            sdf_core::examples::mesh_csg::edits_with(sparse).to_node(),
        ));
        for (name, scene) in scenes {
            let Ok(list) = EditList::from_node(&scene) else {
                continue;
            };
            let domain = BrickmapDomain::from_bounds(&scene.aabb(), BRICK_GRID).expect("domain");
            let all: Vec<u32> = (0..BRICK_GRID * BRICK_GRID * BRICK_GRID).collect();
            let reference = classify_cells(&list, &domain, &all);
            let cells: Vec<u32> = reference
                .cells
                .iter()
                .filter(|cell| cell.occupied)
                .map(|cell| cell.cell)
                .step_by(97)
                .take(4)
                .collect();
            if cells.is_empty() {
                continue;
            }
            let corpus = EditCorpus::pack(&list).expect("pack");
            let mut allocator = SlotAllocator::new(64);
            let runs = allocator.reserve_runs(0, 1).expect("empty run set");
            let levels = [level(&domain, 0)];
            let input = ClassifyInput {
                list: &list,
                corpus: &corpus,
                levels: &levels,
                candidates: &[],
                runs: &runs,
            };
            let mut classifier =
                Classifier::new(ctx.device(), ctx.queue(), MAX_CANDIDATES).expect("classifier");
            classifier.run(ctx.queue(), &input).expect("upload");
            for (id, edit) in list.edits().iter().enumerate() {
                let tape = sdf_core::compile(&edit.node).expect("tape");
                for &cell in &cells {
                    let b = domain.brick_aabb(cell);
                    let cpu = tape.eval_interval([
                        Interval::new(b.min.x, b.max.x),
                        Interval::new(b.min.y, b.max.y),
                        Interval::new(b.min.z, b.max.z),
                    ]);
                    let (lo, hi) = classifier
                        .debug_interval(ctx.queue(), id as u32, 0, cell)
                        .expect("gpu interval");
                    // f32 directed rounding may widen, never shrink.
                    let tol = 1e-2 * (1.0 + cpu.lo.abs().max(cpu.hi.abs())) as f32;
                    assert!(
                        lo <= cpu.lo as f32 + tol && hi >= cpu.hi as f32 - tol,
                        "'{name}' edit {id} cell {cell}: GPU [{lo}, {hi}] does not enclose CPU {cpu:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_classifier_fails_loudly_when_the_run_set_is_short() {
        let ctx = context();
        let scene = scene();
        let list = EditList::from_node(&scene).expect("flatten");
        let corpus = EditCorpus::pack(&list).expect("pack");
        let domain = BrickmapDomain::from_bounds(&scene.aabb(), BRICK_GRID).expect("domain");
        let candidates = candidates(&list, &domain);
        let mut allocator = SlotAllocator::new(MAX_CANDIDATES);
        let runs = allocator.reserve_runs(1, MAX_RUNS).expect("one slot");
        let levels = [level(&domain, candidates.len())];
        let mut classifier =
            Classifier::new(ctx.device(), ctx.queue(), MAX_CANDIDATES).expect("classifier");
        let input = ClassifyInput {
            list: &list,
            corpus: &corpus,
            levels: &levels,
            candidates: &candidates,
            runs: &runs,
        };
        let summary = classifier.run(ctx.queue(), &input).expect("classify");
        assert_ne!(summary.overflow, 0, "a short run set must set overflow");
    }

    /// §7.3 timing gate. Ignored by default because GPU timings are
    /// machine-specific; run with `--ignored --nocapture` to record numbers.
    #[test]
    #[ignore = "GPU timing gate: run explicitly with --ignored"]
    fn classifier_gate_timings() {
        let ctx = context();
        let world = sdf_core::LargeWorld::generate(sdf_core::LargeWorldParams::default());
        let list = world.edits;
        let domain = BrickmapDomain::new(Vec3::splat(-32.0), BRICK_GRID, 1.0).expect("domain");
        let candidate = |x: u32, y: u32, z: u32| domain.index(x, y, z);

        let mut edit_cells = Vec::new();
        'outer: for z in 28..36u32 {
            for y in 28..36u32 {
                for x in 16..40u32 {
                    edit_cells.push((candidate(x, y, z), 0u32));
                    if edit_cells.len() == 847 {
                        break 'outer;
                    }
                }
            }
        }
        let mut camera_cells = Vec::new();
        'camera: for z in 32..41u32 {
            for y in 0..64u32 {
                for x in 0..64u32 {
                    camera_cells.push((candidate(x, y, z), 0u32));
                    if camera_cells.len() == 35_000 {
                        break 'camera;
                    }
                }
            }
        }
        let levels = [level(&domain, 35_000)];
        for (name, candidates, gate_ms) in [
            ("847-cell edit", &edit_cells, 0.5f64),
            ("35k-cell camera step", &camera_cells, 3.0f64),
        ] {
            let corpus = EditCorpus::pack(&list).expect("pack");
            let mut allocator = SlotAllocator::new(MAX_CANDIDATES);
            let runs = allocator
                .reserve_runs(candidates.len(), MAX_RUNS)
                .expect("run set");
            let levels = [ClassifyLevel {
                cell_count: candidates.len() as u32,
                ..levels[0]
            }];
            let mut classifier =
                Classifier::new(ctx.device(), ctx.queue(), MAX_CANDIDATES).expect("classifier");
            let input = ClassifyInput {
                list: &list,
                corpus: &corpus,
                levels: &levels,
                candidates,
                runs: &runs,
            };
            // Warm the pipelines and buffers.
            classifier.run(ctx.queue(), &input).expect("warmup");
            let mut samples = Vec::new();
            for _ in 0..7 {
                let started = std::time::Instant::now();
                let mut encoder =
                    ctx.device()
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("timed-classify"),
                        });
                classifier
                    .encode(&mut encoder, ctx.queue(), &input, None)
                    .expect("encode");
                let encoded = started.elapsed().as_secs_f64() * 1000.0;
                ctx.queue().submit(Some(encoder.finish()));
                let submitted = started.elapsed().as_secs_f64() * 1000.0;
                ctx.device().poll(wgpu::PollType::Wait).expect("poll");
                let waited = started.elapsed().as_secs_f64() * 1000.0;
                let summary = classifier.read_summary().expect("summary");
                assert!(summary.is_ok());
                let total = started.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "  timing: encode {encoded:.3} · submit {submitted:.3} · fence {waited:.3} · summary {total:.3}"
                );
                samples.push(total);
            }
            samples.sort_by(f64::total_cmp);
            let median = samples[samples.len() / 2];
            eprintln!(
                "classify gate: {name} · {} candidates · {:.3} ms median (wall, includes submit/fence; gate {gate_ms} ms)",
                candidates.len(),
                median
            );
            // Wall-clock measurement includes command-buffer submission and the
            // fence, so it is an upper bound on the kernel's GPU time. The
            // documented gate is GPU time; compare against these numbers with
            // that caveat.
            eprintln!(
                "  gate: {gate_ms} ms GPU-time target; wall median {median:.3} ms (upper bound)"
            );
        }
    }

    #[test]
    fn gpu_golden_scenes_have_no_false_negatives() {
        let ctx = context();
        for (name, scene) in sdf_core::golden_scenes().into_iter().take(8) {
            let Ok(list) = EditList::from_node(&scene) else {
                continue;
            };
            let domain = BrickmapDomain::from_bounds(&scene.aabb(), BRICK_GRID).expect("domain");
            let all: Vec<u32> = (0..BRICK_GRID * BRICK_GRID * BRICK_GRID).collect();
            let reference = classify_cells(&list, &domain, &all);
            let cells: Vec<u32> = reference
                .cells
                .iter()
                .filter(|cell| cell.occupied)
                .map(|cell| cell.cell)
                .collect();
            if cells.is_empty() {
                continue;
            }
            let candidates: Vec<(u32, u32)> = cells.iter().map(|cell| (*cell, 0u32)).collect();
            let outcome = classify(&ctx, &list, &domain, &candidates);
            let planned = reference_occupied(&scene, &domain, &cells);
            for (i, result) in outcome.results.iter().enumerate() {
                assert!(
                    !planned[i] || result.occupied,
                    "'{name}' cell {}: GPU dropped a brick the planner kept",
                    result.cell
                );
                let values = samples(&list, &domain, result.cell);
                let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if lo <= 0.0 && hi >= 0.0 {
                    assert!(
                        result.occupied,
                        "'{name}' cell {}: true surface was classified empty",
                        result.cell
                    );
                }
            }
        }
    }
}
