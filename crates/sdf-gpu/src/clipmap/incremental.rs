//! Exact prefix reuse for CPU-planned sculpt bakes. A cache entry describes
//! samples, not an atlas slot: slot recycling and unpublished transactions
//! cannot change its meaning. Queue order serializes successive dispatches.
use super::{EditList, STREAM_JOBS, StreamJob, Vec3};
use sdf_core::{Aabb, DeformField, Node};
use std::collections::HashMap;
use std::sync::Arc;

// The shader shares binding 3 with the job table (WebGPU's eight-buffer limit).
// Two cache addresses and a world-space dirty box follow each job.
pub(super) const EXTRA_WORDS: usize = 8;
const HEADER_WORDS: usize = STREAM_JOBS * (4 + EXTRA_WORDS);
const MAX_BRICKS: usize = 4096;
const MAX_BYTES: usize = 24 * 1024 * 1024;
const REUSE: u32 = 1 << 31;
const PARTIAL: u32 = 1 << 30;
// Match clipmap_bake.wgsl. All modes share the interior, first layer of
// each face, and material samples. Extra layers, raw stencil radii and
// the previous halo width live in a separate tail allocated on first Grab.
const NARROW_WORDS: usize = 512 + 6 * 64;
const EXTRA_SAMPLES: usize = 6 * 64 * 3 + 512 + 1;

fn split(node: &Node) -> (&Node, Option<&Arc<DeformField>>) {
    match node {
        Node::Deform { field, child } => (child, Some(field)),
        _ => (node, None),
    }
}

/// Moved samples must be evaluated at their exact inverse coordinates.
/// Keep a compact analytic record for mapped sphere dabs so those samples
/// can bypass the scalar tape interpreter. Other shapes use their tapes.
/// Only the streaming bake's private fold words get the bit-7 tag.
pub(super) fn mapped_spheres(list: &EditList, opk: &mut [u32], constants: &mut Vec<f32>) {
    for (edit, word) in list.edits().iter().zip(opk) {
        let Node::Deform { child, .. } = &edit.node else {
            continue;
        };
        let Some((center, radius)) = child.translated_sphere() else {
            continue;
        };
        let offset = constants.len();
        if offset > 0x00ff_ffff {
            break;
        }
        constants.push(edit.op.blend() as f32);
        constants.extend(center.as_vec3().to_array());
        constants.push(radius as f32);
        *word = (offset as u32) << 8 | 0x80 | (*word & 0x7f);
    }
}

/// Compare the two actual snapshots, even across canceled transactions,
/// undo and redo. None means a non-spatial change invalidated the prefix.
fn changes(old: &EditList, new: &EditList) -> Option<Vec<Aabb>> {
    if new.len() < old.len() || !new.materials().starts_with(old.materials()) {
        return None;
    }
    let mut dirty = Vec::new();
    let mut previous = None;
    for (a, b) in old.edits().iter().zip(new.edits()) {
        let (x, f) = split(&a.node);
        let (y, g) = split(&b.node);
        if a.op != b.op || a.material != b.material || x != y {
            return None;
        }
        // Many consecutive operands share one immutable inverse map.
        let pair = (f.map(Arc::as_ptr), g.map(Arc::as_ptr));
        if pair.0 == pair.1 || previous == Some(pair) {
            continue;
        }
        previous = Some(pair);
        let identity = DeformField::default();
        let before = f.map_or(&identity, Arc::as_ref);
        let after = g.map_or(&identity, Arc::as_ref);
        if before.spacing() != after.spacing() && f.is_some() && g.is_some() {
            return None;
        }
        // A field gaining its first sampled lattice also enables adaptive
        // filtering of any analytic maps that are still present.
        if before.bricks().next().is_some() != after.bricks().next().is_some() {
            dirty.extend(
                before
                    .recent()
                    .iter()
                    .chain(after.recent())
                    .flat_map(|w| w.support_regions()),
            );
        }
        dirty.extend(before.changed_regions(after));
    }
    Some(dirty)
}

// Level fixes grid and extent for the lifetime of a renderer. Match the
// uploaded grid origin too: algebraically equivalent recenters can round
// differently when the shader reconstructs the sample coordinates.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    level: u32,
    cell: u32,
    origin: [u32; 3],
}

#[derive(Default)]
struct Entry {
    key: Option<Key>,
    active: Vec<u32>,
    // Accumulate across revisions even if this brick is off screen or
    // unpublished. Consume only when its samples are actually updated.
    bounds: Option<Aabb>,
    dirty: Option<Aabb>,
    dispatch: u64,
}

struct Directory {
    by_key: HashMap<Key, usize>,
    slots: Vec<Entry>,
    next: usize,
    dispatch: u64,
    available: usize,
}

impl Directory {
    fn new(capacity: usize) -> Self {
        Self {
            by_key: HashMap::with_capacity(capacity),
            slots: (0..capacity).map(|_| Entry::default()).collect(),
            next: 0,
            dispatch: 0,
            available: 0,
        }
    }

    fn begin_dispatch(&mut self) {
        self.dispatch += 1;
        self.available = self.slots.len();
    }

    fn reserve(&mut self, key: Key, active: &[u32]) -> Option<(usize, usize)> {
        let index = if let Some(&index) = self.by_key.get(&key) {
            // Never let two workgroups access the same samples in one pass.
            if self.slots[index].dispatch == self.dispatch {
                return None;
            }
            index
        } else {
            // FIFO replacement. Skip entries already used by this dispatch.
            if self.available == 0 {
                return None;
            }
            while self.slots[self.next].dispatch == self.dispatch {
                self.next = (self.next + 1) % self.slots.len();
            }
            let index = self.next;
            self.next = (index + 1) % self.slots.len();
            if let Some(old) = self.slots[index].key {
                self.by_key.remove(&old);
            }
            self.slots[index].key = Some(key);
            self.slots[index].active.clear();
            self.slots[index].dirty = None;
            self.slots[index].bounds = None;
            self.by_key.insert(key, index);
            index
        };
        let entry = &mut self.slots[index];
        self.available -= 1;
        entry.dispatch = self.dispatch;
        let prefix = if active.starts_with(&entry.active) {
            entry.active.len()
        } else {
            entry.active.clear();
            0
        };
        entry.active.extend_from_slice(&active[prefix..]);
        Some((index, prefix))
    }
}

pub(super) struct Cache {
    pub buffer: wgpu::Buffer,
    directory: Directory,
    stride: usize,
    pub adaptive: bool,
    /// First edit after the last mapped operand, in authoring order.
    pub mapped_end: u32,
}

impl Cache {
    pub fn new(device: &wgpu::Device, material_samples: u32, adaptive: bool) -> Self {
        let stride = NARROW_WORDS + 8 * (material_samples as usize).pow(3);
        let words = stride + if adaptive { EXTRA_SAMPLES } else { 0 };
        let capacity = MAX_BRICKS.min((MAX_BYTES / 4 - HEADER_WORDS) / words);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-sculpt-incremental-bake"),
            size: ((HEADER_WORDS + capacity * words) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            directory: Directory::new(capacity),
            stride,
            adaptive,
            mapped_end: 0,
        }
    }

    /// Keep the newest narrow entries when the first sampled warp needs
    /// wider normals. Two contiguous GPU copies handle FIFO wraparound.
    pub fn promote(&mut self, queue: &wgpu::Queue, device: &wgpu::Device, old: Self) {
        debug_assert!(self.adaptive && !old.adaptive && self.stride == old.stride);
        let mut encoder = device.create_command_encoder(&Default::default());
        let n = old.directory.slots.len();
        let count = self.directory.slots.len().min(old.directory.by_key.len());
        let start = (old.directory.next + n - count) % n;
        let first = count.min(n - start);
        for (src, dst, len) in [(start, 0, first), (0, first, count - first)] {
            if len > 0 {
                encoder.copy_buffer_to_buffer(
                    &old.buffer,
                    ((HEADER_WORDS + src * self.stride) * 4) as u64,
                    &self.buffer,
                    ((HEADER_WORDS + dst * self.stride) * 4) as u64,
                    (len * self.stride * 4) as u64,
                );
            }
        }
        queue.submit(Some(encoder.finish()));
        let mut slots = old.directory.slots;
        for i in 0..count {
            let mut entry = std::mem::take(&mut slots[(start + i) % n]);
            entry.dispatch = 0;
            if let Some(key) = entry.key {
                self.directory.by_key.insert(key, i);
            }
            self.directory.slots[i] = entry;
        }
        self.directory.next = count % self.directory.slots.len();
    }

    pub fn advance(&mut self, old: &EditList, new: &EditList) {
        let Some(regions) = changes(old, new) else {
            self.clear();
            return;
        };
        for region in regions {
            // Cover f32 coordinate reconstruction and the shader support slack.
            let scale = region.min.abs().max(region.max.abs()).max_element();
            let region = region.expand(8e-6 * (1.0 + scale));
            for entry in &mut self.directory.slots {
                if let Some(bounds) = entry.bounds.filter(|b| b.intersects(&region)) {
                    let part = bounds.intersection(&region);
                    entry.dirty = Some(entry.dirty.map_or(part, |d| d.union(&part)));
                }
            }
        }
    }

    pub fn clear(&mut self) {
        self.directory.by_key.clear();
        self.directory.next = 0;
        for entry in &mut self.directory.slots {
            entry.key = None;
            entry.dirty = None;
            entry.bounds = None;
            entry.active.clear();
        }
    }

    pub fn begin_dispatch(&mut self) {
        self.directory.begin_dispatch();
    }

    pub fn prepare(&mut self, origin: Vec3, extent: f64, grid: u32, job: &StreamJob) -> CachedJob {
        let key = Key {
            level: job.level,
            cell: job.cell,
            origin: [origin.x, origin.y, origin.z].map(|v| (v as f32).to_bits()),
        };
        let Some((index, prefix)) = self.directory.reserve(key, &job.active) else {
            return CachedJob::default();
        };
        let capacity = self.directory.slots.len();
        let entry = &mut self.directory.slots[index];
        let bounds = *entry.bounds.get_or_insert_with(|| {
            let cell = job.cell;
            let xyz = [cell % grid, cell / grid % grid, cell / grid / grid];
            let side = extent as f32 / grid as f32;
            let min = Vec3::from_array(std::array::from_fn(|i| {
                f64::from(f32::from_bits(key.origin[i]) + xyz[i] as f32 * side)
            }));
            // Include the widest possible normal stencil, even before promotion.
            let slack = 8e-6 * (1.0 + min.abs().max_element() + side as f64 + extent);
            Aabb::new(min, min + Vec3::splat(side as f64)).expand(side as f64 * 4.0 / 7.0 + slack)
        });
        let dirty = entry.dirty.take();
        let mut result = CachedJob::default();
        result.words[0] = (HEADER_WORDS + index * self.stride) as u32;
        if self.adaptive {
            result.words[1] =
                (HEADER_WORDS + capacity * self.stride + index * EXTRA_SAMPLES) as u32;
        }
        if prefix == 0 || job.active[prefix..].iter().any(|&id| id < self.mapped_end) {
            return result;
        }
        if let Some(region) = dirty {
            // Inside the changed region evaluate the original operands at
            // the new coordinates. Never interpolate a previously baked SDF.
            if prefix == job.active.len() && region != bounds {
                result.words[0] |= PARTIAL;
                result.words[2..5]
                    .copy_from_slice(&region.min.as_vec3().to_array().map(f32::to_bits));
                result.words[5..8]
                    .copy_from_slice(&region.max.as_vec3().to_array().map(f32::to_bits));
            }
        } else {
            result.words[0] |= REUSE;
            result.prefix = prefix;
        }
        result
    }
}

#[derive(Default)]
pub(super) struct CachedJob {
    pub words: [u32; EXTRA_WORDS],
    pub prefix: usize,
}

impl CachedJob {
    pub fn partial(&self) -> bool {
        self.words[0] & PARTIAL != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdf_core::{EditOp, Material, Warp};

    #[test]
    fn mapped_prefix_tracks_changed_samples_and_rejects_replaced_geometry() {
        let warp = Warp::grab(Vec3::ZERO, 0.18, Vec3::new(0.01, 0.02, -0.01)).unwrap();
        let field = Arc::new(DeformField::default().appended(warp).consolidated());
        let mapped = |field, radius| Node::Deform {
            field,
            child: Box::new(Node::sphere(radius)),
        };
        let old = EditList::new(mapped(field.clone(), 1.0));
        assert!(changes(&old, &old.clone()).unwrap().is_empty());
        assert!(changes(&old, &EditList::new(mapped(field.clone(), 0.9))).is_none());
        let preview = field.preview(warp);
        for next in [preview.clone(), preview.consolidated()] {
            let new = EditList::new(mapped(Arc::new(next), 1.0));
            assert!(
                changes(&old, &new)
                    .unwrap()
                    .iter()
                    .any(|b| b.contains(Vec3::ZERO))
            );
        }
    }

    #[test]
    fn only_identical_operands_and_materials_can_extend_a_fold() {
        let mut old = EditList::new(Node::sphere(1.0));
        let id = old
            .add_material(Material::new([90, 40, 15], 0.9, 0.2))
            .unwrap();
        old.push_with_material(EditOp::Union, Node::sphere(1.2), Some(id));
        let mut new = old.clone();
        new.push(EditOp::Subtract, Node::sphere(0.5));
        assert!(changes(&old, &new).unwrap().is_empty());
        assert!(changes(&new, &old).is_none());
        new.replace_node(1, Node::sphere(1.1));
        assert!(changes(&old, &new).is_none());
        let mut recolored = old.clone();
        recolored.clear_materials();
        assert!(changes(&old, &recolored).is_none());
    }

    #[test]
    fn exact_ordered_prefix_and_grid_origin_are_required() {
        let mut d = Directory::new(4);
        let a = Key {
            level: 1,
            cell: 2,
            origin: [0; 3],
        };
        d.begin_dispatch();
        assert_eq!(d.reserve(a, &[0, 3]), Some((0, 0)));
        d.begin_dispatch();
        assert_eq!(d.reserve(a, &[0, 3, 5]), Some((0, 2)));
        d.begin_dispatch();
        assert_eq!(d.reserve(a, &[0, 2, 5]), Some((0, 0)));
        let shifted = Key {
            origin: [1; 3],
            ..a
        };
        assert_eq!(d.reserve(shifted, &[0, 2, 5]), Some((1, 0)));
    }

    #[test]
    fn eviction_never_aliases_workgroups_in_a_dispatch() {
        let mut d = Directory::new(2);
        let key = |cell| Key {
            level: 0,
            cell,
            origin: [0; 3],
        };
        d.begin_dispatch();
        assert_eq!(d.reserve(key(0), &[0]), Some((0, 0)));
        assert_eq!(d.reserve(key(1), &[0]), Some((1, 0)));
        assert_eq!(d.reserve(key(2), &[0]), None);
        d.begin_dispatch();
        assert_eq!(d.reserve(key(0), &[0, 1]), Some((0, 1)));
        assert_eq!(d.reserve(key(0), &[0, 1]), None);
        assert_eq!(d.reserve(key(2), &[0]), Some((1, 0)));
        d.begin_dispatch();
        assert_eq!(d.reserve(key(1), &[0]), Some((0, 0)));
    }
}
