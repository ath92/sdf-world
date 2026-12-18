//! Packed bake data for the multi-level clipmap.
//!
//! One compile of the ordered edit list serves every level: the bake shader
//! folds a brick's active edit list from a shared per-edit tape corpus, exactly
//! as the single-cascade active-list path does (PLAN §4.3). The difference is
//! scope: slots are global across the whole stack, so the per-slot range table
//! is level-major and the shader's `slot` indexes it directly.
//!
//! Layout, matching `bake_tape_eval.wgsl`:
//!
//! ```text
//! instrs = [refs][every edit's tape]
//! consts = [every edit's constants][that edit's k][shared deformation fields]
//! info   = [one range per global slot][per-edit tape info]
//! ```
//!
//! A reference is `[edit id, op | k_index << 8]`. [`ClipmapBake::eval`] is a CPU
//! interpreter over this layout, used as the oracle in tests.

use std::collections::{HashMap, HashSet};

use sdf_core::bake::{ActivePolicy, active_edits_with};
use sdf_core::clipmap::ClipmapPlan;
use sdf_core::{EditIndex, EditList, Node, Tape, compile};
use std::sync::Arc;

use crate::deform::{self, REGISTER_MASK};

use crate::GpuTapeInfo;
use crate::pack_instr;

/// Words per reference: `[edit id, op | k_index << 8]`.
const REF_WORDS: usize = 2;

/// Per-edit tape, constants, info, and fold-word packing.
///
/// This is the immutable part of a bake corpus: one compiled tape per ordered
/// edit, laid out so the shader's `[refs][tapes]` instruction arena addresses it
/// at a revision-dependent base. It carries no per-brick reference range, so an
/// edit revision can repack it without touching the atlas or trace pipeline.
#[derive(Clone, Debug, Default)]
pub struct EditCorpus {
    /// Two words per instruction; no reference region.
    pub instrs: Vec<u32>,
    pub consts: Vec<f32>,
    /// Per-edit tape info, indexed by edit id. High register bits address shared fields.
    pub info: Vec<GpuTapeInfo>,
    /// Per-edit fold word `op | k_index << 8`.
    pub opk: Vec<u32>,
    pub edits: usize,
}

/// One compiled edit tape, reusable while its edit content is unchanged.
#[derive(Clone, Debug)]
struct CachedTape {
    instrs: Vec<u32>,
    consts: Vec<f32>,
    info: GpuTapeInfo,
}

/// Per-node compiled-tape cache for revision corpora.
///
/// A brush appends one edit to a base with thousands; recompiling every tape on
/// each revision costs milliseconds. The key is the node's structural content
/// hash (not the edit-list fingerprint, which omits geometry). Only tapes in
/// the latest requested corpus are retained; packed GPU corpora own their data.
#[derive(Default)]
pub struct CorpusCache {
    tapes: HashMap<(u64, u64), CachedTape>,
    /// Tapes compiled since the cache was created.
    pub compiles: u64,
}

impl CorpusCache {
    pub fn len(&self) -> usize {
        self.tapes.len()
    }

    /// Heap allocation estimate, including map and vector retained capacity.
    /// Allocator metadata and alignment overhead are not included.
    pub fn estimated_bytes(&self) -> usize {
        self.tapes.capacity() * (std::mem::size_of::<((u64, u64), CachedTape)>() + 1)
            + self
                .tapes
                .values()
                .map(|tape| {
                    tape.instrs.capacity() * std::mem::size_of::<u32>()
                        + tape.consts.capacity() * std::mem::size_of::<f32>()
                })
                .sum::<usize>()
    }
}

/// A job's reference range, relative to the reference arena the caller binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefRange {
    /// First reference index (not word) in the arena.
    pub first: u32,
    pub count: u32,
}

/// Buffer limits a streaming corpus and its jobs must fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamingLimits {
    pub max_jobs: usize,
    pub max_ref_words: usize,
    pub max_instr_words: usize,
}

impl EditCorpus {
    /// Whether this corpus contains a deformation that requires CPU planning.
    pub(crate) fn has_deformation(&self) -> bool {
        self.info
            .iter()
            .any(|info| deform::field_address(info.registers) != 0)
    }

    /// Compile every edit's subtree once, in ordered-edit order.
    pub fn pack(list: &EditList) -> Result<Self, String> {
        let mut cache = CorpusCache::default();
        Self::pack_cached(list, &mut cache)
    }

    /// [`Self::pack`] reusing tapes whose edit content did not change.
    pub fn pack_cached(list: &EditList, cache: &mut CorpusCache) -> Result<Self, String> {
        let live: HashSet<_> = list
            .edits()
            .iter()
            .map(|edit| operand(&edit.node).0.content_hash())
            .collect();
        cache.tapes.retain(|key, _| live.contains(key));
        if cache.tapes.capacity() > live.len().saturating_mul(4).max(16) {
            cache.tapes.shrink_to(live.len());
        }
        let mut instrs: Vec<u32> = Vec::new();
        let mut consts: Vec<f32> = Vec::new();
        let mut info: Vec<GpuTapeInfo> = Vec::with_capacity(list.len());
        let mut opk: Vec<u32> = Vec::with_capacity(list.len());
        for edit in list.edits() {
            let (node, _) = operand(&edit.node);
            let key = node.content_hash();
            if let std::collections::hash_map::Entry::Vacant(entry) = cache.tapes.entry(key) {
                let tape: Tape =
                    compile(node).map_err(|error| format!("edit {}: {error}", edit.id))?;
                if tape.register_count() as u32 > crate::MAX_REGS {
                    return Err(format!(
                        "edit {}: tape exceeds {} GPU registers",
                        edit.id,
                        crate::MAX_REGS
                    ));
                }
                let mut tape_instrs = Vec::with_capacity(tape.instrs().len() * REF_WORDS);
                for instruction in tape.instrs() {
                    tape_instrs.extend_from_slice(&pack_instr(instruction));
                }
                let tape_consts: Vec<f32> = tape
                    .constants()
                    .iter()
                    .map(|constant| *constant as f32)
                    .collect();
                let info = GpuTapeInfo {
                    instr_offset: 0,
                    instr_count: tape.instruction_count() as u32,
                    const_offset: 0,
                    output_reg: tape.output() as u32,
                    registers: tape.register_count() as u32,
                    material: 0,
                };
                cache.compiles += 1;
                entry.insert(CachedTape {
                    instrs: tape_instrs,
                    consts: tape_consts,
                    info,
                });
            }
            let cached = cache
                .tapes
                .get(&key)
                .ok_or_else(|| format!("edit {} vanished from the tape cache", edit.id))?;
            let instr_offset = (instrs.len() / REF_WORDS) as u32;
            let const_offset = consts.len() as u32;
            instrs.extend_from_slice(&cached.instrs);
            consts.extend_from_slice(&cached.consts);
            let k = consts.len() as u32;
            if k > 0xFFFFFF {
                return Err("clipmap tape constants exceed the fold address space".into());
            }
            opk.push(u32::from(edit.op.kind()) | (k << 8));
            consts.push(edit.op.blend() as f32);
            info.push(GpuTapeInfo {
                instr_offset,
                instr_count: cached.info.instr_count,
                const_offset,
                output_reg: cached.info.output_reg,
                registers: cached.info.registers,
                material: edit.material.map_or(0, |id| u32::from(id) + 1),
            });
        }
        // Pack each immutable field once, after all blend indices and tape constants.
        let mut fields = HashMap::new();
        for (edit, info) in list.edits().iter().zip(&mut info) {
            if let Some(field) = operand(&edit.node).1 {
                let address = match fields.entry(Arc::as_ptr(field)) {
                    std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        *entry.insert(deform::pack(field, &mut consts)?)
                    }
                };
                info.registers |= address;
            }
        }
        // Core objects have no zero-sized GPU buffers, and the reference arena
        // must start on a two-word boundary.
        if instrs.is_empty() {
            instrs.push(0);
        }
        if instrs.len() % REF_WORDS != 0 {
            instrs.push(0);
        }
        if consts.is_empty() {
            consts.push(0.0);
        }
        if info.is_empty() {
            info.push(GpuTapeInfo {
                instr_offset: 0,
                instr_count: 0,
                const_offset: 0,
                output_reg: 0,
                registers: 1,
                material: 0,
            });
        }
        let corpus = Self {
            instrs,
            consts,
            info,
            opk,
            edits: list.len(),
        };
        corpus.validate()?;
        Ok(corpus)
    }

    /// Check every tape's instruction and constant ranges against the buffers.
    pub fn validate(&self) -> Result<(), String> {
        if self.info.len() < self.edits {
            return Err(format!(
                "corpus has {} edit infos for {} edits",
                self.info.len(),
                self.edits
            ));
        }
        for (id, info) in self.info.iter().take(self.edits).enumerate() {
            let start = info.instr_offset as usize * REF_WORDS;
            let end = start + info.instr_count as usize * REF_WORDS;
            if end > self.instrs.len() {
                return Err(format!(
                    "edit {id} tape [{start}, {end}) exceeds {} instruction words",
                    self.instrs.len()
                ));
            }
            if info.const_offset as usize >= self.consts.len() {
                return Err(format!(
                    "edit {id} constant offset {} exceeds {} constants",
                    info.const_offset,
                    self.consts.len()
                ));
            }
            let registers = info.registers & REGISTER_MASK;
            if info.output_reg >= registers {
                return Err(format!(
                    "edit {id} output register {} is outside {} registers",
                    info.output_reg, registers
                ));
            }
            let field = deform::field_address(info.registers);
            if field != 0 && field + 8 > self.consts.len() {
                return Err(format!("edit {id} deformation header exceeds constants"));
            }
            if self.opk.get(id).is_none() {
                return Err(format!("edit {id} has no fold word"));
            }
        }
        Ok(())
    }

    /// Append one job's references and return its range.
    ///
    /// `first` is relative to the reference arena; the caller adds the arena's
    /// base index. An id outside the corpus is an error rather than a stale
    /// read: a job must never fold a tape from another revision.
    pub fn append_refs(&self, active: &[u32], refs: &mut Vec<u32>) -> Result<RefRange, String> {
        if refs.len() % REF_WORDS != 0 {
            return Err("reference arena is not two-word aligned".into());
        }
        let first = (refs.len() / REF_WORDS) as u32;
        for &id in active {
            let opk = *self
                .opk
                .get(id as usize)
                .ok_or_else(|| format!("edit {id} is outside this corpus"))?;
            refs.push(id);
            refs.push(opk);
        }
        Ok(RefRange {
            first,
            count: active.len() as u32,
        })
    }

    /// Check a submission against buffer and dispatch limits before staging.
    pub fn validate_streaming(
        &self,
        jobs: usize,
        ref_words: usize,
        limits: StreamingLimits,
    ) -> Result<(), String> {
        if jobs > limits.max_jobs {
            return Err(format!(
                "streaming bake has {jobs} jobs, the buffer holds {}",
                limits.max_jobs
            ));
        }
        if refs_not_aligned(ref_words) {
            return Err("streaming references are not two-word aligned".into());
        }
        if ref_words > limits.max_ref_words {
            return Err(format!(
                "streaming bake needs {ref_words} reference words, the buffer holds {}",
                limits.max_ref_words
            ));
        }
        let total = self.instrs.len() + ref_words;
        if total > limits.max_instr_words {
            return Err(format!(
                "streaming corpus needs {total} instruction words, the buffer holds {}",
                limits.max_instr_words
            ));
        }
        Ok(())
    }

    /// CPU interpreter for one edit tape, used by packing tests.
    #[allow(dead_code)]
    pub fn eval_edit(&self, id: usize, p: sdf_core::Vec3) -> Result<f32, String> {
        let info = *self
            .info
            .get(id)
            .ok_or_else(|| format!("edit {id} is outside this corpus"))?;
        let p = deform::map(&self.consts, info.registers, p);
        let mut regs = [0.0f32; 128];
        let first = info.instr_offset as usize;
        for i in first..first + info.instr_count as usize {
            let word = self.instrs[i * 2];
            let imm = self.instrs[i * 2 + 1] as usize;
            let op = (word & 0xFF) as u8;
            let dst = ((word >> 8) & 0xFF) as usize;
            let a = ((word >> 16) & 0xFF) as usize;
            let b = ((word >> 24) & 0xFF) as usize;
            regs[dst] = match op {
                0 => p.x as f32,
                1 => p.y as f32,
                2 => p.z as f32,
                3 => self.consts[info.const_offset as usize + imm],
                4 => regs[a] + regs[b],
                5 => regs[a] - regs[b],
                6 => regs[a] * regs[b],
                7 => regs[a] / regs[b],
                8 => -regs[a],
                9 => regs[a].abs(),
                10 => regs[a].max(0.0).sqrt(),
                11 => regs[a] * regs[a],
                12 => regs[a].min(regs[b]),
                13 => regs[a].max(regs[b]),
                14 => smooth_min(
                    regs[a],
                    regs[b],
                    self.consts[info.const_offset as usize + imm],
                ),
                15 => smooth_max(
                    regs[a],
                    regs[b],
                    self.consts[info.const_offset as usize + imm],
                ),
                16 => regs[a],
                17 => regs[a].floor(),
                19 => {
                    let base = info.const_offset as usize + (imm & 0xFFFF);
                    let point =
                        sdf_core::Vec3::new(regs[a] as f64, regs[b] as f64, regs[imm >> 16] as f64);
                    sdf_core::sampled_field::eval_packed(point, |i| self.consts[base + i] as f64)
                        as f32
                }
                _ => 0.0,
            };
        }
        Ok(regs[info.output_reg as usize])
    }
}

fn operand(node: &Node) -> (&Node, Option<&Arc<sdf_core::DeformField>>) {
    match node {
        Node::Deform { child, field } => (child, Some(field)),
        _ => (node, None),
    }
}

fn refs_not_aligned(ref_words: usize) -> bool {
    ref_words % REF_WORDS != 0
}

/// The clipmap's whole bake input.
#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
// Fields marked dead are read by the CPU oracle in tests and by the perf report.
pub struct ClipmapBake {
    /// `[refs][tapes]`, two words per instruction and two per reference.
    pub instrs: Vec<u32>,
    pub consts: Vec<f32>,
    /// `[per-slot range][per-edit tape info]`.
    pub info: Vec<GpuTapeInfo>,
    /// Global slots, i.e. where the per-edit region starts in `info`.
    pub slots: usize,
    /// Distinct edits packed.
    pub edits: usize,
    /// Words of the reference region at the front of `instrs`.
    pub ref_words: usize,
    /// Edits referenced by at least one brick.
    pub referenced: usize,
    /// Per-edit fold word `op | k_index << 8`, reused by streaming jobs.
    pub opk: Vec<u32>,
}

impl ClipmapBake {
    /// Pack every level of `plan` against one shared edit corpus.
    pub fn build(list: &EditList, index: &EditIndex, plan: &ClipmapPlan) -> Result<Self, String> {
        let edits = list.edits();
        let corpus = EditCorpus::pack(list)?;

        // 1. Per-brick active lists, level-major, so global slot = range index.
        let mut refs: Vec<u32> = Vec::new();
        let mut ranges: Vec<GpuTapeInfo> = Vec::with_capacity(plan.total_slots);
        let mut referenced = vec![false; edits.len()];
        for (level_index, level_plan) in plan.levels.iter().enumerate() {
            let domain = plan
                .clipmap
                .level(level_index as u32)
                .ok_or_else(|| "plan has more levels than its clipmap".to_string())?
                .domain()
                .map_err(|error| error.to_string())?;
            for &cell in &level_plan.brick_cells {
                let active = active_edits_with(list, index, &domain, cell, ActivePolicy::Interval);
                let range = corpus.append_refs(&active, &mut refs)?;
                for id in &active {
                    referenced[*id as usize] = true;
                }
                ranges.push(GpuTapeInfo {
                    instr_offset: range.first,
                    instr_count: range.count,
                    const_offset: 0,
                    output_reg: 0,
                    registers: 0,
                    material: 0,
                });
            }
        }
        debug_assert_eq!(ranges.len(), plan.total_slots);

        // 2. Lay the reference region in front of the tape corpus and shift the
        // per-edit instruction offsets by the reference region's size.
        let ref_words = refs.len();
        let mut instrs = refs;
        instrs.extend_from_slice(&corpus.instrs);
        let shift = (ref_words / REF_WORDS) as u32;
        let mut edit_info = corpus.info.clone();
        for info in &mut edit_info {
            info.instr_offset += shift;
        }
        let mut info = ranges;
        info.extend_from_slice(&edit_info);

        Ok(Self {
            instrs,
            consts: corpus.consts.clone(),
            info,
            slots: plan.total_slots,
            edits: edits.len(),
            ref_words,
            referenced: referenced.iter().filter(|used| **used).count(),
            opk: corpus.opk.clone(),
        })
    }

    /// CPU interpreter over the packed layout: the reference the WGSL must match.
    #[allow(dead_code)]
    pub fn eval(&self, slot: usize, p: sdf_core::Vec3) -> f32 {
        let range = self.info[slot];
        let mut acc = 1e30f32;
        for i in 0..range.instr_count as usize {
            let base = (range.instr_offset as usize + i) * REF_WORDS;
            let id = self.instrs[base] as usize;
            let opk = self.instrs[base + 1];
            let op = (opk & 0xFF) as u8;
            let k = self.consts[(opk >> 8) as usize];
            let d = self.eval_edit(id, p);
            acc = fold(acc, d, op, k);
        }
        acc
    }

    #[allow(dead_code)]
    fn eval_edit(&self, id: usize, p: sdf_core::Vec3) -> f32 {
        let info = self.info[self.slots + id];
        let p = deform::map(&self.consts, info.registers, p);
        let mut regs = [0.0f32; 128];
        let first = info.instr_offset as usize;
        for i in first..first + info.instr_count as usize {
            let word = self.instrs[i * 2];
            let imm = self.instrs[i * 2 + 1] as usize;
            let op = (word & 0xFF) as u8;
            let dst = ((word >> 8) & 0xFF) as usize;
            let a = ((word >> 16) & 0xFF) as usize;
            let b = ((word >> 24) & 0xFF) as usize;
            regs[dst] = match op {
                0 => p.x as f32,
                1 => p.y as f32,
                2 => p.z as f32,
                3 => self.consts[info.const_offset as usize + imm],
                4 => regs[a] + regs[b],
                5 => regs[a] - regs[b],
                6 => regs[a] * regs[b],
                7 => regs[a] / regs[b],
                8 => -regs[a],
                9 => regs[a].abs(),
                10 => regs[a].max(0.0).sqrt(),
                11 => regs[a] * regs[a],
                12 => regs[a].min(regs[b]),
                13 => regs[a].max(regs[b]),
                14 => smooth_min(
                    regs[a],
                    regs[b],
                    self.consts[info.const_offset as usize + imm],
                ),
                15 => smooth_max(
                    regs[a],
                    regs[b],
                    self.consts[info.const_offset as usize + imm],
                ),
                16 => regs[a],
                17 => regs[a].floor(),
                19 => {
                    let base = info.const_offset as usize + (imm & 0xFFFF);
                    let point =
                        sdf_core::Vec3::new(regs[a] as f64, regs[b] as f64, regs[imm >> 16] as f64);
                    sdf_core::sampled_field::eval_packed(point, |i| self.consts[base + i] as f64)
                        as f32
                }
                _ => 0.0,
            };
        }
        regs[info.output_reg as usize]
    }
}

#[allow(dead_code)]
fn fold(acc: f32, d: f32, op: u8, k: f32) -> f32 {
    match op {
        0 => acc.min(d),
        1 => acc.max(-d),
        2 => acc.max(d),
        3 => smooth_min(acc, d, k),
        4 => smooth_max(acc, -d, k),
        _ => smooth_max(acc, d, k),
    }
}

#[allow(dead_code)]
fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[allow(dead_code)]
fn smooth_max(a: f32, b: f32, k: f32) -> f32 {
    if k <= 0.0 {
        return a.max(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.max(b) + h * h * k * 0.25
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdf_core::brickmap::BRICK_GRID;
    use sdf_core::clipmap::{Clipmap, ClipmapConfig, atlas_capacity};
    use sdf_core::{EditList, Node, Vec3};

    fn fixture() -> (EditList, EditIndex, ClipmapPlan) {
        let scene = Node::smooth_union(
            Node::sphere(0.9),
            Node::translate(Vec3::new(0.6, 0.1, -0.2), Node::cuboid(Vec3::splat(0.4))),
            0.15,
        );
        let scene = Node::difference(
            scene,
            Node::translate(Vec3::new(0.0, -0.8, 0.0), Node::sphere(0.3)),
        );
        let list = EditList::from_node(&scene).expect("flatten");
        let index = EditIndex::build(&list);
        let clipmap = Clipmap::around(
            ClipmapConfig {
                base_extent: 4.0,
                levels: 2,
                grid: BRICK_GRID,
                ..ClipmapConfig::default()
            },
            Vec3::ZERO,
        )
        .expect("clipmap");
        let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(512)).expect("plan");
        (list, index, plan)
    }

    #[test]
    fn packed_clipmap_bake_matches_the_edit_list_oracle() {
        let (list, index, plan) = fixture();
        let bake = ClipmapBake::build(&list, &index, &plan).expect("pack");
        assert_eq!(bake.slots, plan.total_slots);
        assert_eq!(bake.info.len(), bake.slots + bake.edits);

        let mut state = 0x5EEDu64;
        let mut next = |lo: f64, hi: f64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            lo + (hi - lo) * ((state >> 11) as f64 / (1u64 << 53) as f64)
        };

        let mut checked = 0usize;
        for (level, level_plan) in plan.levels.iter().enumerate() {
            let domain = plan.clipmap.level(level as u32).expect("level").domain();
            let domain = domain.expect("domain");
            for (local, &cell) in level_plan
                .brick_cells
                .iter()
                .take(level_plan.slots().min(16))
                .enumerate()
            {
                let active =
                    active_edits_with(&list, &index, &domain, cell, ActivePolicy::Interval);
                let slot = plan.slot_base[level] as usize + local;
                for _ in 0..16 {
                    let p = Vec3::new(next(-2.0, 2.0), next(-2.0, 2.0), next(-2.0, 2.0));
                    let expected = sdf_core::bake::fold_active(&list, &active, p) as f32;
                    let actual = bake.eval(slot, p);
                    assert!(
                        (actual - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                        "level {level} slot {slot} at {p:?}: packed {actual} vs oracle {expected}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 0);
    }

    #[test]
    fn refs_and_offsets_cover_every_slot() {
        let (list, index, plan) = fixture();
        let bake = ClipmapBake::build(&list, &index, &plan).expect("pack");
        assert_eq!(bake.ref_words % REF_WORDS, 0);
        let mut total = 0usize;
        for slot in 0..bake.slots {
            let range = bake.info[slot];
            total += range.instr_count as usize;
            if range.instr_count > 0 {
                assert!((range.instr_offset as usize) * REF_WORDS < bake.ref_words);
            }
        }
        assert_eq!(total * REF_WORDS, bake.ref_words);
        assert!(bake.referenced > 0 && bake.referenced <= bake.edits);
    }
}

#[cfg(test)]
mod corpus_tests {
    use super::*;
    use sdf_core::{EditOp, Node, Vec3};

    fn sphere(at: Vec3, r: f64) -> Node {
        Node::translate(at, Node::sphere(r))
    }

    fn check_against_oracle(corpus: &EditCorpus, list: &EditList) {
        corpus.validate().expect("corpus offsets");
        assert_eq!(corpus.edits, list.len());
        let mut state = 0x1234u64;
        let mut next = |lo: f64, hi: f64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            lo + (hi - lo) * ((state >> 11) as f64 / (1u64 << 53) as f64)
        };
        for (id, edit) in list.edits().iter().enumerate() {
            for _ in 0..8 {
                let p = Vec3::new(next(-3.0, 3.0), next(-3.0, 3.0), next(-3.0, 3.0));
                let expected = edit.node.eval(p) as f32;
                let actual = corpus.eval_edit(id, p).expect("eval edit");
                assert!(
                    (actual - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                    "edit {id} at {p:?}: packed {actual} vs oracle {expected}"
                );
            }
        }
    }

    #[test]
    fn corpus_repacks_after_add_delete_reorder_and_parameter_change() {
        let base = EditList::new(sphere(Vec3::ZERO, 1.0));
        let mut added = base.clone();
        added.push(EditOp::Union, sphere(Vec3::new(2.0, 0.0, 0.0), 0.4));
        added.push(EditOp::Subtract, sphere(Vec3::new(2.0, 0.0, 0.0), 0.15));
        let first = EditCorpus::pack(&added).expect("pack added");
        check_against_oracle(&first, &added);

        // Append: the existing ids' packed info stays at the same offsets.
        let mut appended = added.clone();
        appended.push(EditOp::Union, sphere(Vec3::new(-2.0, 0.0, 0.0), 0.3));
        let grown = EditCorpus::pack(&appended).expect("pack appended");
        check_against_oracle(&grown, &appended);
        for id in 0..first.edits {
            assert_eq!(first.info[id], grown.info[id], "edit {id} moved on append");
            assert_eq!(first.opk[id], grown.opk[id]);
        }

        // Delete the middle edit: ids shift, so the corpus must be rebuilt
        // rather than reusing the stale tape table.
        let mut deleted = base.clone();
        deleted.push(EditOp::Subtract, sphere(Vec3::new(2.0, 0.0, 0.0), 0.15));
        let shortened = EditCorpus::pack(&deleted).expect("pack deleted");
        check_against_oracle(&shortened, &deleted);
        assert_eq!(shortened.edits, 2);

        // Reorder: the same two edits folded in the other order.
        let mut reordered = base.clone();
        reordered.push(EditOp::Subtract, sphere(Vec3::new(2.0, 0.0, 0.0), 0.15));
        reordered.push(EditOp::Union, sphere(Vec3::new(2.0, 0.0, 0.0), 0.4));
        let swapped = EditCorpus::pack(&reordered).expect("pack reordered");
        check_against_oracle(&swapped, &reordered);
        assert_eq!(swapped.opk[1] & 0xFF, u32::from(EditOp::Subtract.kind()));
        assert_eq!(swapped.opk[2] & 0xFF, u32::from(EditOp::Union.kind()));

        // Parameter change: same AABB, different geometry.
        let mut changed = base.clone();
        changed.push(
            EditOp::Union,
            Node::translate(Vec3::new(2.0, 0.0, 0.0), Node::cuboid(Vec3::splat(0.4))),
        );
        changed.push(EditOp::Subtract, sphere(Vec3::new(2.0, 0.0, 0.0), 0.15));
        let replaced = EditCorpus::pack(&changed).expect("pack replaced");
        check_against_oracle(&replaced, &changed);
    }

    #[test]
    fn cached_packing_reuses_unchanged_tapes() {
        let mut list = EditList::new(sphere(Vec3::ZERO, 1.0));
        list.push(EditOp::Union, sphere(Vec3::new(2.0, 0.0, 0.0), 0.4));
        let mut cache = CorpusCache::default();
        let first = EditCorpus::pack_cached(&list, &mut cache).expect("first pack");
        assert_eq!(cache.compiles, 2);
        let again = EditCorpus::pack_cached(&list, &mut cache).expect("repack");
        assert_eq!(cache.compiles, 2, "unchanged edits must not recompile");
        assert_eq!(first.instrs, again.instrs);
        assert_eq!(first.consts, again.consts);
        assert_eq!(first.info, again.info);
        assert_eq!(first.opk, again.opk);

        let mut grown = list.clone();
        grown.push(EditOp::Subtract, sphere(Vec3::new(2.0, 0.0, 0.0), 0.15));
        let cached = EditCorpus::pack_cached(&grown, &mut cache).expect("grown pack");
        assert_eq!(cache.compiles, 3, "only the new edit compiles");
        let reference = EditCorpus::pack(&grown).expect("reference pack");
        assert_eq!(cached.instrs, reference.instrs);
        assert_eq!(cached.consts, reference.consts);
        assert_eq!(cached.info, reference.info);
        assert_eq!(cached.opk, reference.opk);

        // A parameter change with the same AABB is a different content hash and
        // must compile again rather than reuse a stale tape.
        let mut changed = list.clone();
        changed.push(
            EditOp::Union,
            Node::translate(Vec3::new(2.0, 0.0, 0.0), Node::cuboid(Vec3::splat(0.4))),
        );
        let packed = EditCorpus::pack_cached(&changed, &mut cache).expect("changed pack");
        assert_eq!(cache.compiles, 4);
        let reference = EditCorpus::pack(&changed).expect("reference changed");
        assert_eq!(packed.instrs, reference.instrs);
    }

    #[test]
    fn shared_deformations_pack_recent_and_consolidated_fields() {
        use sdf_core::{DeformField, Warp};
        let center = Vec3::new(-0.4, 0.02, -0.02);
        let mut field = DeformField::with_lattice_scale(2);
        for index in 0..12 {
            let warp = if index % 2 == 0 {
                Warp::grab(center, 0.3, Vec3::new(0.01, -0.02, 0.005)).unwrap()
            } else {
                Warp::pinch(center, 0.3, Vec3::Y, 0.12).unwrap()
            };
            field = field.appended(warp);
        }
        assert!(field.bricks().count() > 0);
        assert!(!field.recent().is_empty());
        let field = Arc::new(field);
        let wrap = |child| Node::Deform {
            field: field.clone(),
            child: Box::new(child),
        };
        let mut list = EditList::new(wrap(sphere(center, 0.2)));
        list.push(
            EditOp::Subtract,
            wrap(sphere(Vec3::new(-0.45, 0.0, 0.0), 0.10)),
        );
        list.push(EditOp::Union, sphere(Vec3::new(0.1, 0.0, 0.0), 0.12));
        let mut cache = CorpusCache::default();
        let corpus = EditCorpus::pack_cached(&list, &mut cache).expect("pack shared deformation");
        let address = deform::field_address(corpus.info[0].registers);
        assert_ne!(address, 0);
        assert_eq!(address, deform::field_address(corpus.info[1].registers));
        assert_eq!(deform::field_address(corpus.info[2].registers), 0);
        assert_eq!(cache.compiles, 3);
        for x in -36..=4 {
            for y in -12..=12 {
                let point = Vec3::new(x as f64 * 0.025 + 0.003, y as f64 * 0.025 - 0.005, -0.01);
                let packed = deform::map(&corpus.consts, corpus.info[0].registers, point);
                assert!(
                    packed.distance(field.map(point)) < 2e-6,
                    "map at {point:?}: {packed:?} vs {:?}",
                    field.map(point)
                );
                for (id, edit) in list.edits().iter().enumerate() {
                    let expected = edit.node.eval(point) as f32;
                    let actual = corpus.eval_edit(id, point).unwrap();
                    assert!(
                        (actual - expected).abs() < 2e-6,
                        "edit {id} at {point:?}: {actual} vs {expected}"
                    );
                }
            }
        }
        let mut unwrapped = EditList::new(sphere(center, 0.2));
        unwrapped.push(EditOp::Subtract, sphere(Vec3::new(-0.45, 0.0, 0.0), 0.10));
        unwrapped.push(EditOp::Union, sphere(Vec3::new(0.1, 0.0, 0.0), 0.12));
        let identity = EditCorpus::pack_cached(&unwrapped, &mut cache).unwrap();
        assert!(!identity.has_deformation());
        assert_eq!(
            cache.compiles, 3,
            "deformation must reuse compiled operand tapes"
        );
        assert!(corpus.consts.len() - identity.consts.len() < field.bricks().count() * 12288 + 512);
    }

    #[test]
    fn streaming_reference_limits_and_offsets_are_checked() {
        let mut list = EditList::new(sphere(Vec3::ZERO, 1.0));
        for i in 0..8 {
            list.push(
                EditOp::Union,
                sphere(Vec3::new(i as f64 * 0.5, 0.0, 0.0), 0.2),
            );
        }
        let corpus = EditCorpus::pack(&list).expect("pack");
        let mut refs = Vec::new();
        let range = corpus.append_refs(&[0, 3, 7], &mut refs).expect("refs");
        assert_eq!(range, RefRange { first: 0, count: 3 });
        assert_eq!(refs.len(), 6);
        assert_eq!(refs[0], 0);
        assert_eq!(refs[2], 3);
        assert_eq!(
            corpus.append_refs(&[3, 9], &mut refs),
            Err("edit 9 is outside this corpus".to_string())
        );
        // A failed append leaves the arena aligned for a retry.
        assert_eq!(refs.len() % REF_WORDS, 0);
        assert!(corpus.append_refs(&[1; 100], &mut refs).is_ok());

        let limits = StreamingLimits {
            max_jobs: 4,
            max_ref_words: 8,
            max_instr_words: corpus.instrs.len() + 8,
        };
        corpus
            .validate_streaming(4, 8, limits)
            .expect("exactly at the limits");
        assert!(corpus.validate_streaming(5, 8, limits).is_err());
        assert!(corpus.validate_streaming(4, 10, limits).is_err());
        let tight = StreamingLimits {
            max_instr_words: corpus.instrs.len(),
            ..limits
        };
        assert!(
            corpus.validate_streaming(1, 2, tight).is_err(),
            "the reference arena must fit after the tapes"
        );
    }
}
