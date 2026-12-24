//! Selection-time sparse fields. The first map is in part-local coordinates,
//! the second replaces only the part's old footprint in the world clipmap.
//! Hard and smooth operations add a signed mask. Each 64³ page table uses
//! 16 atlas slices. Blends retain a band of distances around each surface.
use super::{FORMAT, Params, RegionParams, SculptVolume, trace_bindings};
use bytemuck::Zeroable;
use sdf_core::{
    Aabb, Edit, EditOp, Mat4, Node, Vec3,
    brickmap::{BRICK_GRID, BrickmapDomain, CellPlanner},
    model::{Model, SelectionMask},
    revision::RevisionRef,
};
use wgpu::util::DeviceExt;

// One inverse transform per region. The first three regions also carry grid metadata.
pub(crate) const MAX_INSTANCES: usize = 8;

// Four scalar fields share an RGBA16Float slot, with independent page
// references. Copy a partial last slot intact when reusing local geometry.
const CHANNELS: u32 = 4;
const BRICKS_PER_SLAB: u32 = CHANNELS * 256;
const MAX_BRICKS: usize = 64 * BRICKS_PER_SLAB as usize;
const MAX_WORDS: usize = 4 * 1024 * 1024;
// Four tape offsets, up to three grids, mode, interior count, blend radius and its scale policy.
// Keep in sync with bake_selection in sculpt_volume_bake.wgsl.
const HEADER: usize = 32;
const UNION: u32 = 0;
const INTERSECT: u32 = 1;
const EXCLUDE: u32 = 2;
const CARVE: u32 = 3;
const JOIN: u32 = 4;
const SCALE_RESERVE: f64 = 2.;
const RECORD: usize = 6;

#[derive(Clone, Copy, Default)]
struct Blend {
    radius: f64,
    scales: bool,
}

impl Blend {
    // At a smooth minimum's zero crossing, contributing operands are
    // in [0,k]. Max uses [-k,0]. Subtraction reverses the tool's sign.
    // The part owning k scales it along with its own geometry. Reserve
    // extra coverage on the opposite field for interactive scaling.
    fn band(self, mode: u32, field: usize) -> [f64; 2] {
        if self.radius == 0. || field == 1 {
            return [0.; 2];
        }
        let local = field == 0;
        let width = self.radius
            * if self.scales == local {
                1.
            } else {
                SCALE_RESERVE
            };
        if mode == JOIN || (mode == CARVE && local) || (mode == EXCLUDE && !local) {
            [0., width]
        } else {
            [-width, 0.]
        }
    }

    fn covers(self, scale: f64) -> bool {
        self.radius == 0.
            || if self.scales {
                scale <= SCALE_RESERVE + 1e-8
            } else {
                scale >= 1. / SCALE_RESERVE - 1e-8
            }
    }
}

// Bound a sublevel set of the model evaluator. Inflating just the world
// AABB by k can truncate an ellipsoid's band along its stretched axes.
pub(super) fn band_bounds(node: &Node, k: f64) -> Aabb {
    if k == 0. {
        return node.aabb();
    }
    match node {
        Node::Primitive(p) => p.aabb().expand(k),
        Node::Transform { child, transform } => {
            band_bounds(child, k).transform(&transform.to_mat4())
        }
        Node::Deform { field, child } => {
            let base = band_bounds(child, k);
            base.expand(field.max_displacement())
                .intersection(&base.union(&field.support()))
        }
        Node::Mirror { symmetry, child } => symmetry.mirrored_bounds(band_bounds(child, k)),
        Node::Union(children) => children
            .iter()
            .fold(Aabb::empty(), |b, c| b.union(&band_bounds(c, k))),
        Node::Intersection(children) => children
            .iter()
            .fold(Aabb::infinite(), |b, c| b.intersection(&band_bounds(c, k))),
        Node::Difference { a, .. } | Node::SmoothDifference { a, .. } => band_bounds(a, k),
        Node::SmoothUnion { a, b, k: radius } => {
            let limit = k + 0.25 * radius;
            band_bounds(a, limit).union(&band_bounds(b, limit))
        }
        Node::SmoothIntersection { a, b, .. } => band_bounds(a, k).intersection(&band_bounds(b, k)),
        Node::Repeat { cell, count, child } => {
            let size = Vec3::from_array(count.map(|n| f64::from(n - 1) * 0.5)) * *cell;
            let bounds = band_bounds(child, k);
            Aabb {
                min: bounds.min - size,
                max: bounds.max + size,
            }
        }
        // Unsupported operators must never silently clip the influence region.
        _ => Aabb::infinite(),
    }
}

/// Expensive interval descent and tape compilation run in the geometry worker.
/// The first four words share the range interpreter's header convention.
pub fn plan_selection(
    model: &Model,
    id: &str,
    spacing: f64,
    reuse: u32,
) -> Result<Vec<u32>, String> {
    plan_with_edits(model, id, spacing, reuse, &[])
}

/// Keep the authoritative model separate from world-space brush history.
/// A selection cache must represent the entire revision or decline it.
pub fn plan_project_selection(
    project: &sdf_core::sculpt_document::SculptDocument,
    id: &str,
    spacing: f64,
    reuse: u32,
) -> Result<Vec<u32>, String> {
    let model = project.model.as_ref().ok_or("Selection needs a model")?;
    let list = &project.list;
    let edits = list
        .edits()
        .get(model.part_ids().count()..)
        .ok_or("Missing model base")?;
    if list.has_explicit_materials() {
        return Ok(Vec::new());
    }
    if list
        .edits()
        .iter()
        .any(|e| matches!(e.node, Node::Deform { .. }))
    {
        validate_request(spacing, reuse)?;
        // The entire model predates the first stroke. All of its roots
        // must therefore share a single inverse map. Dabs can have later maps.
        let roots = &list.edits()[..model.part_ids().count()];
        let Some(Node::Deform { field, .. }) = roots.first().map(|root| &root.node) else {
            return Ok(Vec::new());
        };
        if !roots.iter().all(|edit| {
            matches!(&edit.node, Node::Deform { field: f, .. }
            if std::sync::Arc::ptr_eq(f, field))
        }) {
            return Ok(Vec::new());
        }
        return Ok(
            super::ordered::plan_deformed(model, id, spacing, edits, Some(field))
                .unwrap_or_default(),
        );
    }
    plan_with_edits(model, id, spacing, reuse, edits)
}

fn validate_request(spacing: f64, reuse: u32) -> Result<(), String> {
    if reuse as usize > MAX_BRICKS {
        return Err("Invalid local brick count".into());
    }
    if !(spacing > 0. && spacing.is_finite()) {
        return Err("Invalid selection spacing".into());
    }
    Ok(())
}

fn plan_with_edits(
    model: &Model,
    id: &str,
    spacing: f64,
    reuse: u32,
    edits: &[Edit],
) -> Result<Vec<u32>, String> {
    validate_request(spacing, reuse)?;
    if model.has_local_sculpt() {
        return Ok(super::ordered::plan(model, id, spacing, edits).unwrap_or_default());
    }
    // The static path distributes constraints into recursive mask trees.
    // Send complex masks to the iterative spatial compiler before building
    // those trees. Simple additions append to a flat union.
    const MAX_MASK_DEPTH: usize = 64;
    let Some(selection) = model
        .split_selection(id)
        .filter(|_| {
            edits
                .iter()
                .filter(|e| e.op != EditOp::Union)
                .nth(MAX_MASK_DEPTH)
                .is_none()
        })
        .and_then(|s| s.with_world_edits(edits))
    else {
        return Ok(super::ordered::plan(model, id, spacing, edits).unwrap_or_default());
    };
    if selection.poses.len() > MAX_INSTANCES {
        return Ok(Vec::new());
    }
    let mut blend = Blend::default();
    let (mode, mask) = match &selection.mask {
        SelectionMask::None => (UNION, None),
        SelectionMask::Intersect(n) => (INTERSECT, Some(n)),
        SelectionMask::Exclude(n) => (EXCLUDE, Some(n)),
        SelectionMask::Carve(n) => (CARVE, Some(n)),
        SelectionMask::Smooth {
            op,
            stationary,
            moving_first,
            scales,
        } => {
            blend = Blend {
                radius: op.blend(),
                scales: *scales,
            };
            let mode = match op {
                EditOp::SmoothUnion { .. } => JOIN,
                EditOp::SmoothIntersect { .. } => INTERSECT,
                EditOp::SmoothSubtract { .. } if *moving_first => EXCLUDE,
                EditOp::SmoothSubtract { .. } => CARVE,
                _ => return Ok(Vec::new()),
            };
            (mode, Some(stationary))
        }
    };
    // Avoid coarsening large smooth subtrees to fit a wide distance band.
    if blend.radius > 0.
        && selection.solid.primitive_count() + mask.map_or(0, Node::primitive_count) > 64
    {
        if let Some(words) = super::ordered::plan(model, id, spacing, edits) {
            return Ok(words);
        }
    }
    let local = band_bounds(&selection.solid, blend.band(mode, 0)[1]);
    let mask_bounds = mask.map(|n| band_bounds(n, blend.band(mode, 2)[1]));
    // For B - M the moving operand can reveal any part of B. The world
    // must be replaced across B, even when M is dragged completely away.
    let world = if mode == CARVE {
        mask_bounds.unwrap()
    } else {
        selection.poses.iter().fold(Aabb::empty(), |bounds, pose| {
            bounds.union(&local.transform(pose))
        })
    };
    let mut h = spacing;
    for bounds in [Some(local), Some(world), mask_bounds]
        .into_iter()
        .flatten()
    {
        if bounds.is_empty() || !bounds.is_finite() {
            return Ok(Vec::new());
        }
        h = h.max(bounds.size().max_element() / 420.);
    }
    for _ in 0..5 {
        // Rigid changes keep the local samples and their page table. Only
        // the scene underneath the new footprint needs fresh tapes.
        let mut plan = Plan {
            reuse,
            mode,
            blend,
            ..Default::default()
        };
        if plan.field((reuse == 0).then_some(&selection.solid), local, h, 0, None)?
            && plan.field(selection.rest.as_ref(), world, h, 1, None)?
            && (mask.is_none() || plan.field(mask, mask_bounds.unwrap(), h, 2, None)?)
        {
            return Ok(plan.finish());
        }
        // Thin walls and repeated details can occupy most of the domain.
        // Replan at a coarser spacing instead of dropping surface bricks.
        h *= 1.3;
    }
    Ok(Vec::new())
}

// A persistent, placement-independent signed field. Analytic local
// operations are evaluated above this immutable prefix, so changing one
// brush never invalidates the other bricks. Keep a wide band for CSG.
pub(crate) const PART_BAND: f64 = 0.62;

// Delay transforming boxes until the leaves. Enclosing a rotated group at
// each ancestor can waste most of the finite page table on empty space.
fn local_band(node: &Node, k: f64, frame: Mat4) -> Aabb {
    match node {
        Node::Transform { child, transform } => local_band(child, k, frame * transform.to_mat4()),
        Node::Primitive(sdf_core::Primitive::Sphere { radius }) => {
            let r = Vec3::from_array(std::array::from_fn(|i| frame.row(i).truncate().length()));
            Aabb::from_center_half(frame.w_axis.truncate(), r * (*radius + k))
        }
        Node::Union(children) => children
            .iter()
            .fold(Aabb::empty(), |b, c| b.union(&local_band(c, k, frame))),
        Node::SmoothUnion { a, b, k: radius } => {
            let width = k + radius * 0.25;
            local_band(a, width, frame).union(&local_band(b, width, frame))
        }
        Node::Difference { a, .. } | Node::SmoothDifference { a, .. } => local_band(a, k, frame),
        _ => band_bounds(node, k).transform(&frame),
    }
}

pub fn plan_part_bricks(model: &Model, id: &str, spacing: f64) -> Result<Vec<u32>, String> {
    validate_request(spacing, 0)?;
    let Some(node) = model.part_brick_source(id) else {
        return Ok(vec![]);
    };
    if node.has_deformation() || node.lipschitz() > 1.00001 || node.primitive_count() < 4 {
        return Ok(vec![]);
    }
    let area = local_band(&node, PART_BAND, Mat4::IDENTITY);
    if !area.is_finite() || area.is_empty() {
        return Ok(vec![]);
    }
    let mut h = spacing
        .max(area.size().max_element() / 438.)
        .max(PART_BAND / 94.);
    for _ in 0..3 {
        let mut plan = Plan {
            mode: INTERSECT,
            ..Default::default()
        };
        if plan.field(Some(&node), area, h, 0, Some(PART_BAND))? {
            // The one-field bake shares the validated selection layout.
            plan.grids[1] = plan.grids[0];
            plan.grids[2] = plan.grids[0];
            return Ok(plan.finish());
        }
        h *= 1.2;
    }
    Ok(vec![])
}

#[derive(Default)]
struct Plan {
    reuse: u32,
    mode: u32,
    blend: Blend,
    grids: [[u32; 8]; 3],
    interiors: Vec<u32>,
    records: Vec<[u32; RECORD]>,
    instructions: Vec<u32>,
    constants: Vec<u32>,
}

impl Plan {
    fn field(
        &mut self,
        scene: Option<&Node>,
        bounds: Aabb,
        h: f64,
        field: usize,
        part_band: Option<f64>,
    ) -> Result<bool, String> {
        let size = 7. * h;
        let origin = bounds.min - Vec3::splat(4. * h);
        let extent = bounds.size() + Vec3::splat(8. * h);
        let mut info = [0; 8];
        info[..4].copy_from_slice(
            &origin
                .as_vec3()
                .extend(h as f32)
                .to_array()
                .map(f32::to_bits),
        );
        let step = 0.55 / scene.map_or(1., Node::lipschitz).max(1.);
        info[4..].copy_from_slice(
            &extent
                .as_vec3()
                .extend(step as f32)
                .to_array()
                .map(f32::to_bits),
        );
        self.grids[field] = info;
        let Some(scene) = scene else { return Ok(true) };
        let domain = BrickmapDomain::new(origin, BRICK_GRID, size).map_err(|e| e.to_string())?;
        let hi = ((extent / size).ceil().as_uvec3() - 1).to_array();
        let mut planner = CellPlanner::new(scene, domain).map_err(|e| e.to_string())?;
        let cells = if self.mode != UNION && field != 1 {
            let mut band = self.blend.band(self.mode, field);
            if let Some(width) = part_band {
                band = [-width - 2. * h, width + 2. * h];
            } else if self.blend.radius > 0. {
                // Leave room for interpolation, gradient samples and hit tolerance.
                band[0] -= 2. * h;
                band[1] += 2. * h;
                if band[1].max(-band[0]) > 94. * h {
                    return Ok(false);
                }
            }
            let (cells, interior) = planner
                .signed_band_in_box([0; 3], hi, band)
                .map_err(|e| e.to_string())?;
            self.interiors
                .extend(interior.into_iter().map(|k| k | ((field as u32) << 18)));
            cells
        } else {
            planner
                .occupied_in_box([0; 3], hi)
                .map_err(|e| e.to_string())?
        };
        if self.reuse.next_multiple_of(CHANNELS) as usize + self.records.len() + cells.len()
            > MAX_BRICKS
        {
            return Ok(false);
        }
        drop(planner);
        // Prune once for a block of 4³ bricks when baking a wide band.
        // Each tape is exact throughout its block, including shared faces.
        // Grouping bounds the worker transfer without reducing sample density.
        let mut grouped = Vec::new();
        let (program_domain, keys) = if part_band.is_some() {
            grouped.extend(
                cells
                    .iter()
                    .map(|&c| (c >> 2) & (15 | (15 << 6) | (15 << 12))),
            );
            (
                BrickmapDomain::new(origin, BRICK_GRID, 4. * size).map_err(|e| e.to_string())?,
                &grouped,
            )
        } else {
            (domain, &cells)
        };
        let mut planner = sdf_core::brickmap::BrickProgram::new(scene, program_domain)
            .map_err(|e| e.to_string())?;
        let indices = planner.prune_cells(keys).map_err(|e| e.to_string())?;
        let mut ranges = Vec::new();
        for tape in planner.tapes() {
            if tape.register_count() > 128 {
                return Ok(false);
            }
            ranges.push([
                (self.instructions.len() / 2) as u32,
                tape.instruction_count() as u32,
                self.constants.len() as u32,
                tape.output() as u32,
                u32::from(tape.register_count()),
            ]);
            self.instructions
                .extend(tape.instrs().iter().flat_map(crate::pack_instr));
            self.constants
                .extend(tape.constants().iter().map(|&c| (c as f32).to_bits()));
            if self.instructions.len()
                + self.constants.len()
                + (self.records.len() + cells.len()) * RECORD
                + self.interiors.len()
                + HEADER
                > MAX_WORDS
            {
                return Ok(false);
            }
        }
        for (cell, index) in cells.into_iter().zip(indices) {
            let [first, count, constants, output, registers] = ranges[index as usize];
            self.records.push([
                cell | ((field as u32) << 18),
                first,
                count,
                constants,
                output,
                registers,
            ]);
        }
        Ok(true)
    }

    fn finish(self) -> Vec<u32> {
        let start = HEADER + self.records.len() * RECORD + self.interiors.len();
        if start + self.instructions.len() + self.constants.len() > MAX_WORDS {
            return Vec::new();
        }
        let mut words = vec![
            self.records.len() as u32,
            start as u32,
            (start + self.instructions.len()) as u32,
            self.reuse,
        ];
        words.extend(self.grids.into_iter().flatten());
        words.extend([
            self.mode,
            self.interiors.len() as u32,
            (self.blend.radius as f32).to_bits(),
            u32::from(self.blend.scales),
        ]);
        words.extend(self.records.into_iter().flatten());
        words.extend(self.interiors);
        words.extend(self.instructions);
        words.extend(self.constants);
        words
    }
}

// Cloning a ready cache shares GPU handles. Pose and bounds are independent.
#[derive(Clone)]
pub(crate) struct Selection {
    pub id: String,
    pub revision: RevisionRef,
    pub bindings: wgpu::BindGroup,
    pub bytes: u64,
    pub count: u32,
    pub local_count: u32,
    pub reused: u32,
    pub(super) texture: Option<wgpu::Texture>,
    pub ordered: Option<super::ordered::Program>,
    pub pose: Option<Vec<Mat4>>,
    grids: [RegionParams; 3],
    mode: u32,
    blend: Blend,
    pending: Option<wgpu::BindGroup>,
    baked: u32,
}

// Check the worker transfer before using its offsets as GPU loop bounds.
fn validate_plan(words: &[u32]) -> Option<u32> {
    let count = *words.first()?;
    let total = count.checked_add(words.get(3)?.checked_next_multiple_of(CHANNELS)?)?;
    if total == 0 || total as usize > MAX_BRICKS || words.len() > MAX_WORDS {
        return None;
    }
    let end = HEADER + count as usize * RECORD;
    let records = words.get(HEADER..end)?;
    let mode = words[28];
    let maps = if mode == UNION { 2 } else { 3 };
    let start = end.checked_add(words[29] as usize)?;
    let k = f32::from_bits(words[30]);
    if mode > JOIN
        || !k.is_finite()
        || k < 0.
        || words[31] > 1
        || (mode == JOIN && k == 0.)
        || (mode == UNION && k != 0.)
        || (words[29] > 0 && (mode == UNION || count == 0))
        || words
            .get(end..start)?
            .iter()
            .any(|k| !matches!(k >> 18, 0 | 2))
    {
        return None;
    }
    let constants = words[2] as usize;
    if words[1] as usize != start
        || constants < start
        || constants > words.len()
        || (constants - start) % 2 != 0
    {
        return None;
    }
    for r in records.chunks_exact(RECORD) {
        if r[0] >= maps << 18
            || r[2] == 0
            || r[1].checked_add(r[2])? as usize > (constants - start) / 2
            || r[3] as usize > words.len() - constants
            || r[4] >= r[5]
            || r[5] > 128
        {
            return None;
        }
    }
    Some(count)
}

impl Selection {
    pub fn with_warp(
        &self,
        device: &wgpu::Device,
        volume: &SculptVolume,
        warp: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let view = self
            .texture
            .as_ref()
            .unwrap()
            .create_view(&Default::default());
        super::trace_with_warp(
            device,
            &volume.trace_layout,
            &volume.params,
            &view,
            &volume.sampler,
            warp,
        )
    }

    pub fn local_grid(&self) -> [f32; 4] {
        self.grids[0].grid
    }

    pub fn shares_storage(&self, other: &Self) -> bool {
        self.bindings == other.bindings
            && self.ordered.as_ref().map(|p| &p.buffer) == other.ordered.as_ref().map(|p| &p.buffer)
    }

    /// The geometry storage survives a same-device renderer rebuild. Only
    /// the sampler and trace uniforms belong to the replacement renderer.
    pub fn rebind(&mut self, device: &wgpu::Device, volume: &SculptVolume) {
        self.bindings = if let Some(texture) = &self.texture {
            trace_bindings(
                device,
                &volume.trace_layout,
                &volume.params,
                &texture.create_view(&Default::default()),
                &volume.sampler,
            )
        } else {
            volume.bindings.clone()
        };
    }

    pub fn ordered_bounds(&self) -> Option<Aabb> {
        Some(
            self.ordered
                .as_ref()?
                .original
                .union(&self.ordered_footprint()?),
        )
    }

    /// A carving mask covers the entire stationary target. Moving the tool
    /// changes neither that footprint nor any of the three cached fields.
    pub fn fixed_footprint(&self) -> bool {
        self.mode == CARVE
    }

    // Snapshot the release, before another gesture replaces the live pose.
    // The two program tables remain valid for every rigid pose.
    pub fn ordered_footprint(&self) -> Option<Aabb> {
        Some(self.ordered.as_ref()?.posed_bounds(self.pose.as_ref()?))
    }

    pub fn new(
        device: &wgpu::Device,
        volume: &SculptVolume,
        revision: RevisionRef,
        id: String,
        words: &[u32],
        previous: Option<(&Self, &wgpu::Queue)>,
    ) -> Option<Self> {
        if words.get(1) == Some(&super::ordered::MAGIC) {
            let program = super::ordered::Program::new(device, words)?;
            return Some(Self {
                id,
                revision,
                grids: [RegionParams::zeroed(); 3],
                mode: super::ordered::MODE,
                bindings: volume.bindings.clone(),
                blend: Blend::default(),
                count: 0,
                local_count: 0,
                reused: 0,
                texture: None,
                pending: None,
                bytes: program.buffer.size(),
                ordered: Some(program),
                baked: 0,
                pose: None,
            });
        }
        let count = validate_plan(words)?;
        let mode = words[28];
        let maps = if mode == UNION { 2 } else { 3 };
        let mut grids = [RegionParams::zeroed(); 3];
        for (i, grid) in grids[..maps].iter_mut().enumerate() {
            let offset = 4 + 8 * i;
            grid.grid = std::array::from_fn(|j| f32::from_bits(words[offset + j]));
            grid.disk = std::array::from_fn(|j| f32::from_bits(words[offset + 4 + j]));
            if !grid.grid.iter().chain(&grid.disk).all(|n| n.is_finite())
                || grid.grid[3] <= 0.
                || grid.disk.iter().any(|&v| v <= 0.)
            {
                return None;
            }
        }
        let reused = words[3];
        let records = &words[HEADER..HEADER + count as usize * RECORD];
        let local_count = reused
            + records
                .chunks_exact(RECORD)
                .take_while(|r| r[0] < 1 << 18)
                .count() as u32;
        if local_count == 0
            || (reused > 0 && reused != local_count)
            || records
                .chunks_exact(RECORD)
                .skip((local_count - reused) as usize)
                .any(|r| r[0] < 1 << 18)
        {
            return None;
        }
        let pages = maps as u32 * 16;
        let depth =
            pages + 8 * (count + reused.next_multiple_of(CHANNELS)).div_ceil(BRICKS_PER_SLAB);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("selected-part-bricks"),
            size: wgpu::Extent3d {
                width: 128,
                height: 128,
                depth_or_array_layers: depth,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        if reused > 0 {
            let (old, queue) = previous?;
            if !old.ready() || old.id != id || old.local_count != reused || old.mode != mode {
                return None;
            }
            grids[0] = old.grids[0];
            // Local slots are a contiguous prefix. The unused end of the
            // last slab is unreachable until its new world pages are written.
            let mut encoder = device.create_command_encoder(&Default::default());
            for (z, depth) in [(0, 16), (pages, 8 * reused.div_ceil(BRICKS_PER_SLAB))] {
                let origin = wgpu::Origin3d { x: 0, y: 0, z };
                let mut src = old.texture.as_ref()?.as_image_copy();
                let mut dst = texture.as_image_copy();
                src.origin = origin;
                dst.origin = origin;
                encoder.copy_texture_to_texture(
                    src,
                    dst,
                    wgpu::Extent3d {
                        width: 128,
                        height: 128,
                        depth_or_array_layers: depth,
                    },
                );
            }
            queue.submit(Some(encoder.finish()));
        }
        let view = texture.create_view(&Default::default());
        let bindings = trace_bindings(
            device,
            &volume.trace_layout,
            &volume.params,
            &view,
            &volume.sampler,
        );
        let corpus = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("selected-part-tapes"),
            contents: bytemuck::cast_slice(words),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let pending = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("selected-part-bake"),
            layout: &volume.bake_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: volume.params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: crate::hit_material::BINDING,
                    resource: corpus.as_entire_binding(),
                },
            ],
        });
        Some(Self {
            id,
            revision,
            grids,
            mode,
            blend: Blend {
                radius: f32::from_bits(words[30]) as f64,
                scales: words[31] != 0,
            },
            bindings,
            count,
            local_count,
            reused,
            texture: Some(texture),
            ordered: None,
            pending: (count > 0).then_some(pending),
            baked: 0,
            bytes: u64::from(depth) * 128 * 128 * 8,
            pose: None,
        })
    }

    pub fn covers(&self, poses: &[Mat4]) -> bool {
        if let Some(program) = &self.ordered {
            return poses.len() == program.copies
                && (0.5 - 1e-8..=2. + 1e-8).contains(&poses[0].x_axis.truncate().length());
        }
        (1..=MAX_INSTANCES).contains(&poses.len())
            && self.blend.covers(poses[0].x_axis.truncate().length())
    }

    pub fn ready(&self) -> bool {
        self.pending.is_none() && (self.ordered.is_none() || self.baked > 0)
    }

    pub fn bake(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        volume: &SculptVolume,
    ) -> u32 {
        self.bake_batch(device, queue, volume, BRICKS_PER_SLAB)
    }

    pub fn bake_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        volume: &SculptVolume,
        limit: u32,
    ) -> u32 {
        debug_assert!(limit > 0 && limit % CHANNELS == 0);
        if self.ordered.is_some() {
            // Uploaded directly. Notify the editor on its usual bake tick.
            self.baked = 1;
            return 0;
        }
        let Some(bindings) = &self.pending else {
            return 0;
        };
        // Full batches must end on a channel boundary.
        let count = (self.count - self.baked).min(limit);
        let mut params = Params::zeroed();
        params.regions[..3].copy_from_slice(&self.grids);
        params.flags[0] = self.baked;
        params.flags[1] = if self.mode == UNION { 32 } else { 48 };
        queue.write_buffer(&volume.params, 0, bytemuck::bytes_of(&params));
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&volume.selection_pipeline);
            pass.set_bind_group(0, bindings, &[]);
            pass.dispatch_workgroups(2 * count.div_ceil(CHANNELS), 2, 2);
        }
        queue.submit(Some(encoder.finish()));
        self.baked += count;
        if self.baked == self.count {
            self.pending = None;
        }
        count
    }

    pub fn params(&self, focus: Vec3, previous: Option<Aabb>) -> Params {
        let mut params = Params::zeroed();
        let poses = self.pose.as_ref().unwrap();
        // Keep x/y free for the common hit material flags.
        params.flags = [0, 0, self.mode | ((poses.len() as u32 - 1) << 3), 2];
        params.regions[..3].copy_from_slice(&self.grids);
        let scale = if self.blend.scales {
            poses[0].x_axis.truncate().length()
        } else {
            1.
        };
        params.regions[3].grid[0] = (self.blend.radius * scale) as f32;
        for (region, pose) in params.regions.iter_mut().zip(poses) {
            let inverse = pose.inverse() * Mat4::from_translation(focus);
            region.warp = inverse.row(0).as_vec4().to_array();
            region.motion = inverse.row(1).as_vec4().to_array();
            region.scale = inverse.row(2).as_vec4().to_array();
        }
        for grid in &mut params.regions[1..3] {
            for (axis, d) in focus.to_array().into_iter().enumerate() {
                grid.grid[axis] -= d as f32;
            }
        }
        if let Some(program) = &self.ordered {
            if let Some(area) = program.warp_bounds(poses) {
                params.regions[1].grid = (area.min - focus).as_vec3().extend(1.).to_array();
                params.regions[1].disk = (area.max - focus).as_vec3().extend(0.).to_array();
            }
            let bounds = program
                .original
                .union(&program.posed_bounds(poses))
                .union(&previous.unwrap_or_else(Aabb::empty));
            let region = &mut params.regions[0];
            region.grid = (bounds.min - focus)
                .extend(poses[0].x_axis.truncate().length())
                .as_vec4()
                .to_array();
            region.disk = (bounds.max - focus)
                .extend(program.spacing)
                .as_vec4()
                .to_array();
        }
        params
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn head_bricks_fit_one_signed_atlas() {
        let model = Model::from_json(include_str!("../../../../web/models/elephant.json")).unwrap();
        let words = plan_part_bricks(&model, "head", 0.125 / 7.).unwrap();
        let count = validate_plan(&words).unwrap();
        assert!(count > 0 && words[28] == INTERSECT);
        assert!(
            f32::from_bits(words[7]) < 0.04,
            "spacing {}",
            f32::from_bits(words[7])
        );
        assert!(
            words[HEADER..HEADER + count as usize * RECORD]
                .chunks_exact(RECORD)
                .all(|r| r[0] >> 18 == 0)
        );
        eprintln!("{count} bricks at {}", f32::from_bits(words[7]));
    }

    #[test]
    fn sculpted_microphone_keeps_local_pages_and_replans_the_world() {
        use sdf_core::{Symmetry, sculpt_document};
        let model =
            Model::from_json(include_str!("../../../../web/models/microphone.json")).unwrap();
        let mut list = model.compile().unwrap();
        let h = 0.125 / 7.;
        let base = plan_selection(&model, "gain_control", h, 0).unwrap();
        let count = validate_plan(&base).unwrap();
        let local = base[HEADER..HEADER + count as usize * RECORD]
            .chunks_exact(RECORD)
            .filter(|r| r[0] >> 18 == 0)
            .count() as u32;
        let symmetry = Symmetry::new(1, Vec3::new(0.1, 0., 0.)).unwrap();
        let center = Vec3::new(0.32, 0., 2.);
        list.push(EditOp::Union, Node::mirrored_sphere(symmetry, center, 0.2));
        list.push(
            EditOp::Subtract,
            Node::mirrored_sphere(symmetry, center, 0.13),
        );
        let mut doc = sculpt_document::SculptDocument {
            scene: "sculpt",
            model: Some(model),
            list,
        };
        let plan = plan_project_selection(&doc, "gain_control", h, local).unwrap();
        assert!(validate_plan(&plan).is_some());
        assert_eq!(plan[3], local);
        assert_eq!(plan[28], EXCLUDE);
        assert_eq!(plan[7], base[7]);
        assert!(local > 0);
        // The same 129-dab document that used to be refused can still
        // share the local atlas. All additions live in a flat union.
        for _ in 2..129 {
            doc.list
                .push(EditOp::Union, Node::translate(center, Node::sphere(0.2)));
        }
        let plan = plan_project_selection(&doc, "gain_control", h, local).unwrap();
        assert!(validate_plan(&plan).is_some());
        assert_eq!(plan[3], local);
    }

    #[test]
    fn microphone_plan_has_distinct_local_and_restoration_pages() {
        let model =
            Model::from_json(include_str!("../../../../web/models/microphone.json")).unwrap();
        let mut words = plan_selection(&model, "gain_control", 0.125 / 7., 0).unwrap();
        let count = validate_plan(&words).unwrap();
        let keys: HashSet<_> = words[HEADER..words[1] as usize]
            .chunks_exact(RECORD)
            .map(|r| r[0])
            .collect();
        assert_eq!(keys.len(), count as usize);
        assert!(keys.iter().any(|k| k >> 18 == 0));
        assert!(keys.iter().any(|k| k >> 18 == 1));
        let local = keys.iter().filter(|&&k| k >> 18 == 0).count() as u32;
        let patch = plan_selection(&model, "gain_control", 0.125 / 7., local).unwrap();
        assert_eq!(patch[3], local);
        assert_eq!(validate_plan(&patch), Some(count - local));
        assert_eq!(&patch[12..20], &words[12..20]);
        assert_eq!(
            patch[HEADER..patch[1] as usize]
                .chunks_exact(RECORD)
                .map(|r| r[0])
                .collect::<HashSet<_>>(),
            keys.into_iter().filter(|&k| k >> 18 == 1).collect()
        );
        assert_eq!(words[7], (0.125_f32 / 7.).to_bits());
        assert_eq!(words[7], words[15]);
        let dial = plan_selection(&model, "dial", 0.125 / 7., 0).unwrap();
        assert_eq!(dial[28], EXCLUDE);
        assert!(validate_plan(&dial).is_some());
        assert!(validate_plan(&words[..HEADER]).is_none());
        words[HEADER + 2] = u32::MAX;
        assert!(validate_plan(&words).is_none());
    }

    #[test]
    fn microphone_booleans_fit_the_finest_grid() {
        let model =
            Model::from_json(include_str!("../../../../web/models/microphone.json")).unwrap();
        for (id, mode) in [
            ("front_and_back_even", CARVE),
            ("wrap_left_0_even", CARVE),
            ("metal_screen_trim", INTERSECT),
            ("thumb_dish", CARVE),
            ("dial", EXCLUDE),
        ] {
            let words = plan_selection(&model, id, 0.125 / 7., 0).unwrap();
            let n = validate_plan(&words).unwrap();
            assert_eq!(words[28], mode);
            assert!(words[29] > 0);
            assert_eq!(words[7], (0.125_f32 / 7.).to_bits(), "{id}");
            let end = HEADER + n as usize * RECORD;
            let surface: HashSet<_> = words[HEADER..end]
                .chunks_exact(RECORD)
                .map(|r| r[0])
                .collect();
            assert_eq!(surface.len(), n as usize);
            let inside = &words[end..words[1] as usize];
            assert!(inside.iter().all(|key| !surface.contains(key)));
            let local = surface.iter().filter(|&&key| key >> 18 == 0).count() as u32;
            assert!(local > 0 && local < n);
            let fresh = plan_selection(&model, id, 0.125 / 7., local).unwrap();
            assert_eq!(validate_plan(&fresh), Some(n - local));
            assert_eq!(fresh[3], local);
            assert_eq!(fresh[28], mode);
        }
    }

    #[test]
    fn smooth_model_uses_signed_bands_for_each_operand() {
        let model = Model::from_json(include_str!("../../../../web/models/blends.json")).unwrap();
        for (id, mode, scales) in [
            ("join", JOIN, true),
            ("base", JOIN, false),
            ("scoop", CARVE, true),
            ("block", EXCLUDE, false),
            ("column", INTERSECT, false),
            ("trim", INTERSECT, true),
        ] {
            let mut words = plan_selection(&model, id, 0.125 / 7., 0).unwrap();
            let n = validate_plan(&words).unwrap();
            assert!(n > 0);
            assert_eq!(words[28], mode);
            assert_eq!(words[31], u32::from(scales));
            assert_eq!(words[7], (0.125_f32 / 7.).to_bits(), "{id}");
            let blend = Blend {
                radius: f32::from_bits(words[30]) as f64,
                scales,
            };
            assert!(blend.radius > 0.);
            assert!(blend.covers(1.));
            assert_eq!(blend.covers(0.45), scales);
            assert_eq!(blend.covers(2.2), !scales);
            assert_eq!(blend.band(mode, 0)[1] > 0., matches!(mode, JOIN | CARVE));
            assert_eq!(blend.band(mode, 2)[1] > 0., matches!(mode, JOIN | EXCLUDE));
            words[30] = f32::NAN.to_bits();
            assert!(validate_plan(&words).is_none());
        }
    }

    #[test]
    fn band_of_a_stretched_sphere_reaches_past_its_original_bounds() {
        let solid = Node::scale(Vec3::new(4., 1., 1.), Node::sphere(1.));
        let p = Vec3::new(4.6, 0., 0.);
        assert!(solid.eval(p) < 0.2 && solid.aabb().expand(0.2).max.x < p.x);
        assert!(band_bounds(&solid, 0.2).max.x > p.x);
    }

    #[test]
    fn empty_footprint_can_reuse_all_local_slots_without_a_dispatch() {
        let model = Model::from_json(
            r#"{"version":1,"parts":[{"id":"ball","shape":"sphere","radius":1}]}"#,
        )
        .unwrap();
        let original = plan_selection(&model, "ball", 0.05, 0).unwrap();
        let local = validate_plan(&original).unwrap();
        let mut patch = plan_selection(&model, "ball", 0.05, local).unwrap();
        assert_eq!(validate_plan(&patch), Some(0));
        assert_eq!(patch.len(), HEADER);
        patch[3] = u32::MAX;
        assert!(validate_plan(&patch).is_none());
    }
}
