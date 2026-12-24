//! Selection-time sparse fields. The first map is in part-local coordinates,
//! the second replaces only the part's old footprint in the world clipmap.
//! Both share one atlas, with two 64³ page tables packed in the first 32 slices.
use super::{FORMAT, Params, RegionParams, SculptVolume, trace_bindings};
use bytemuck::Zeroable;
use sdf_core::{
    Aabb, Mat4, Node, Vec3,
    brickmap::{BRICK_GRID, BrickmapDomain, CellPlanner},
    model::Model,
    revision::RevisionRef,
};
use wgpu::util::DeviceExt;

const MAX_BRICKS: usize = 16_384;
const MAX_WORDS: usize = 4 * 1024 * 1024;
const HEADER: usize = 20;
const RECORD: usize = 6;

/// Expensive interval descent and tape compilation run in the geometry worker.
/// The first four words share the range interpreter's header convention.
pub fn plan_selection(
    model: &Model,
    id: &str,
    spacing: f64,
    reuse: u32,
) -> Result<Vec<u32>, String> {
    if reuse as usize > MAX_BRICKS {
        return Err("Invalid local brick count".into());
    }
    if !(spacing > 0. && spacing.is_finite()) {
        return Err("Invalid selection spacing".into());
    }
    let Some((solid, rest, pose)) = model.split_union(id) else {
        return Ok(Vec::new());
    };
    let local = solid.aabb();
    let world = local.transform(&pose);
    let mut h = spacing
        .max(local.size().max_element() / 420.)
        .max(world.size().max_element() / 420.);
    for _ in 0..5 {
        // Rigid changes keep the local samples and their page table. Only
        // the scene underneath the new footprint needs fresh tapes.
        let mut plan = Plan {
            reuse,
            ..Default::default()
        };
        if plan.field((reuse == 0).then_some(&solid), local, h, 0)?
            && plan.field(rest.as_ref(), world, h, 1)?
        {
            return Ok(plan.finish());
        }
        // Thin walls and repeated details can occupy most of the domain.
        // Replan at a coarser spacing instead of dropping surface bricks.
        h *= 1.3;
    }
    Ok(Vec::new())
}

#[derive(Default)]
struct Plan {
    reuse: u32,
    grids: [[u32; 8]; 2],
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
        let cells = planner
            .occupied_in_box([0; 3], hi)
            .map_err(|e| e.to_string())?;
        if self.reuse as usize + self.records.len() + cells.len() > MAX_BRICKS {
            return Ok(false);
        }
        drop(planner);
        let mut planner =
            sdf_core::brickmap::BrickProgram::new(scene, domain).map_err(|e| e.to_string())?;
        let indices = planner.prune_cells(&cells).map_err(|e| e.to_string())?;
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
            if self.instructions.len() + self.constants.len() + MAX_BRICKS * RECORD + HEADER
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
        let start = HEADER + self.records.len() * RECORD;
        let mut words = vec![
            self.records.len() as u32,
            start as u32,
            (start + self.instructions.len()) as u32,
            self.reuse,
        ];
        words.extend(self.grids.into_iter().flatten());
        words.extend(self.records.into_iter().flatten());
        words.extend(self.instructions);
        words.extend(self.constants);
        words
    }
}

pub(crate) struct Selection {
    pub id: String,
    pub revision: RevisionRef,
    pub bindings: wgpu::BindGroup,
    pub bytes: u64,
    pub count: u32,
    pub local_count: u32,
    pub reused: u32,
    texture: wgpu::Texture,
    pub pose: Option<Mat4>,
    /// Keep the committed surface visible during a progressive L0 refill.
    pub refill_pose: Option<Mat4>,
    grids: [RegionParams; 2],
    pending: Option<wgpu::BindGroup>,
    baked: u32,
}

// Check the worker transfer before using its offsets as GPU loop bounds.
fn validate_plan(words: &[u32]) -> Option<u32> {
    let count = *words.first()?;
    let total = count.checked_add(*words.get(3)?)?;
    if total == 0 || total as usize > MAX_BRICKS || words.len() > MAX_WORDS {
        return None;
    }
    let start = HEADER + count as usize * RECORD;
    let records = words.get(HEADER..start)?;
    let constants = words[2] as usize;
    if words[1] as usize != start
        || constants < start
        || constants > words.len()
        || (constants - start) % 2 != 0
    {
        return None;
    }
    for r in records.chunks_exact(RECORD) {
        if r[0] >= 2 << 18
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
    pub fn new(
        device: &wgpu::Device,
        volume: &SculptVolume,
        revision: RevisionRef,
        id: String,
        words: &[u32],
        previous: Option<(&Self, &wgpu::Queue)>,
    ) -> Option<Self> {
        let count = validate_plan(words)?;
        let mut grids = [RegionParams::zeroed(); 2];
        for (i, grid) in grids.iter_mut().enumerate() {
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
        let records = &words[HEADER..words[1] as usize];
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
        let depth = 32 + 8 * (count + reused).div_ceil(256);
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
            if !old.ready() || old.id != id || old.local_count != reused {
                return None;
            }
            grids[0] = old.grids[0];
            // Local slots are a contiguous prefix. The unused end of the
            // last slab is unreachable until its new world pages are written.
            let mut encoder = device.create_command_encoder(&Default::default());
            for (z, depth) in [(0, 16), (32, 8 * reused.div_ceil(256))] {
                let origin = wgpu::Origin3d { x: 0, y: 0, z };
                let mut src = old.texture.as_image_copy();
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
            bindings,
            count,
            local_count,
            reused,
            texture,
            pending: (count > 0).then_some(pending),
            baked: 0,
            bytes: u64::from(depth) * 128 * 128 * 8,
            pose: None,
            refill_pose: None,
        })
    }

    pub fn ready(&self) -> bool {
        self.pending.is_none()
    }

    pub fn bake(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        volume: &SculptVolume,
    ) -> u32 {
        let Some(bindings) = &self.pending else {
            return 0;
        };
        let count = (self.count - self.baked).min(512);
        let mut params = Params::zeroed();
        params.regions[..2].copy_from_slice(&self.grids);
        params.flags[0] = self.baked;
        queue.write_buffer(&volume.params, 0, bytemuck::bytes_of(&params));
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&volume.selection_pipeline);
            pass.set_bind_group(0, bindings, &[]);
            pass.dispatch_workgroups(2 * count, 2, 2);
        }
        queue.submit(Some(encoder.finish()));
        self.baked += count;
        if self.baked == self.count {
            self.pending = None;
        }
        count
    }

    pub fn params(&self, focus: Vec3) -> Params {
        let mut params = Params::zeroed();
        params.flags = [0, 0, 2, 2];
        params.regions[..2].copy_from_slice(&self.grids);
        let inverse =
            self.pose.or(self.refill_pose).unwrap().inverse() * Mat4::from_translation(focus);
        let object = &mut params.regions[0];
        object.warp = inverse.row(0).as_vec4().to_array();
        object.motion = inverse.row(1).as_vec4().to_array();
        object.scale = inverse.row(2).as_vec4().to_array();
        for (axis, d) in focus.to_array().into_iter().enumerate() {
            params.regions[1].grid[axis] -= d as f32;
        }
        params
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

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
        assert!(
            plan_selection(&model, "dial", 0.125 / 7., 0)
                .unwrap()
                .is_empty()
        );
        assert!(validate_plan(&words[..HEADER]).is_none());
        words[HEADER + 2] = u32::MAX;
        assert!(validate_plan(&words).is_none());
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
