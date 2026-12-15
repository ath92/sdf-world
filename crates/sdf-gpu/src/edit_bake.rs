//! Packing for the active-list bake: per-edit tapes plus per-brick edit lists.
//!
//! The bake evaluator (WGSL) folds a brick's active edits instead of running one
//! pruned tape. That needs three things in the GPU buffers the bake already has:
//!
//! | Buffer | Layout |
//! |---|---|
//! | instructions | `[active refs][every edit's tape]` |
//! | constants | `[every edit's constants][that edit's k]` |
//! | info | `[per-slot list range][per-edit tape info]` |
//!
//! Reusing the pruned-tape buffers keeps the bake at eight storage buffers,
//! which is the WebGPU baseline limit; the two paths are mutually exclusive per
//! build, so one layout is never interpreted as the other. A reference is
//! `[edit id, op | k_index << 8]`, so the fold reads its blend radius from the
//! constant pool instead of a fourth buffer.
//!
//! [`EditBake::eval`] is a CPU interpreter over exactly this layout. It exists to
//! prove the packing against the edit-list oracle without a GPU, and it is the
//! reference the WGSL must match.

use sdf_core::bake::{ActivePolicy, active_edits_with};
use sdf_core::brickmap::{BrickPlan, BrickmapDomain};
use sdf_core::{EditIndex, EditList, Tape, compile};

use crate::GpuTapeInfo;
use crate::pack_instr;

/// Words per reference: `[edit id, op | k_index << 8]`.
const REF_WORDS: usize = 2;

/// Packed bake data for the active-list path.
///
/// The count fields are reporting metadata: they feed statistics and the tests,
/// not the shader.
#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
pub struct EditBake {
    /// `[refs][tapes]`, two words per instruction and two per reference.
    pub instrs: Vec<u32>,
    pub consts: Vec<f32>,
    /// `[per-slot range][per-edit tape info]`.
    pub info: Vec<GpuTapeInfo>,
    /// Number of slots, i.e. where the per-edit region starts.
    pub slots: usize,
    /// Number of distinct edits packed.
    pub edits: usize,
    /// Words of the reference region at the front of `instrs`.
    pub ref_words: usize,
    /// Edits referenced by at least one brick.
    pub referenced: usize,
}

impl EditBake {
    /// Build the packed form for every brick in `plan`.
    pub fn build(
        list: &EditList,
        index: &EditIndex,
        domain: &BrickmapDomain,
        plan: &BrickPlan,
    ) -> Result<Self, String> {
        let edits = list.edits();

        // 1. Compile every edit's subtree. Unreferenced edits are cheap to skip
        //    later, but compiling them all keeps ids and offsets trivial.
        let mut tape_instrs: Vec<u32> = Vec::new();
        let mut consts: Vec<f32> = Vec::new();
        let mut edit_info: Vec<GpuTapeInfo> = Vec::with_capacity(edits.len());
        let mut k_index: Vec<u32> = Vec::with_capacity(edits.len());

        for edit in edits {
            let tape: Tape =
                compile(&edit.node).map_err(|error| format!("edit {}: {error}", edit.id))?;
            let instr_offset = (tape_instrs.len() / 2) as u32;
            let const_offset = consts.len() as u32;
            for instruction in tape.instrs() {
                tape_instrs.extend_from_slice(&pack_instr(instruction));
            }
            for &constant in tape.constants() {
                consts.push(constant as f32);
            }
            // The blend radius rides in the constant pool right after the tape's
            // own constants, so a reference only has to carry its index.
            k_index.push(consts.len() as u32);
            consts.push(edit.op.blend() as f32);
            edit_info.push(GpuTapeInfo {
                instr_offset,
                instr_count: tape.instruction_count() as u32,
                const_offset,
                output_reg: tape.output() as u32,
                registers: tape.register_count() as u32,
                material: edit.material.map_or(0, |id| u32::from(id) + 1),
            });
        }

        // 2. Per-brick active lists, straight from the interval-dominance policy.
        let slots = plan.slots();
        let mut refs: Vec<u32> = Vec::new();
        let mut ranges: Vec<GpuTapeInfo> = Vec::with_capacity(slots);
        let mut referenced = vec![false; edits.len()];
        for &cell in &plan.brick_cells {
            let active = active_edits_with(list, index, domain, cell, ActivePolicy::Interval);
            let first = (refs.len() / REF_WORDS) as u32;
            for id in &active {
                let edit = &edits[*id as usize];
                refs.push(*id);
                refs.push(u32::from(edit.op.kind()) | (k_index[*id as usize] << 8));
                referenced[*id as usize] = true;
            }
            ranges.push(GpuTapeInfo {
                instr_offset: first,
                instr_count: active.len() as u32,
                const_offset: 0,
                output_reg: 0,
                registers: 0,
                material: 0,
            });
        }

        // 3. Lay refs in front of the tapes and shift every instruction offset.
        let ref_words = refs.len();
        let mut instrs = refs;
        instrs.extend_from_slice(&tape_instrs);
        // References occupy `ref_words` words, i.e. `ref_words / 2` instruction
        // slots, so every tape's instruction index shifts by that much.
        let shift = (ref_words / REF_WORDS) as u32;
        for info in &mut edit_info {
            info.instr_offset += shift;
        }
        let mut info = ranges;
        info.extend_from_slice(&edit_info);

        // wgpu refuses zero-sized bindings; a world with no bricks still needs
        // one word of each buffer.
        if instrs.is_empty() {
            instrs.push(0);
        }
        if consts.is_empty() {
            consts.push(0.0);
        }

        Ok(Self {
            instrs,
            consts,
            info,
            slots,
            edits: edits.len(),
            ref_words,
            referenced: referenced.iter().filter(|used| **used).count(),
        })
    }

    /// Interpreter over the packed layout: the reference the WGSL must match.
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

    fn eval_edit(&self, id: usize, p: sdf_core::Vec3) -> f32 {
        let info = self.info[self.slots + id];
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
    use sdf_core::Vec3;
    use sdf_core::brickmap::plan_bricks_in_domain;
    use sdf_core::brickmap::{BRICK_GRID, BrickmapDomain};

    fn fixture() -> (EditList, EditIndex, BrickmapDomain, BrickPlan) {
        let scene = sdf_core::Node::smooth_union(
            sdf_core::Node::sphere(0.9),
            sdf_core::Node::translate(
                Vec3::new(0.6, 0.1, -0.2),
                sdf_core::Node::cuboid(Vec3::splat(0.4)),
            ),
            0.15,
        );
        let scene = sdf_core::Node::difference(
            scene,
            sdf_core::Node::translate(Vec3::new(0.0, -0.8, 0.0), sdf_core::Node::sphere(0.3)),
        );
        let list = EditList::from_node(&scene).expect("flatten");
        let index = EditIndex::build(&list);
        let domain = BrickmapDomain::from_bounds(&scene.aabb(), BRICK_GRID).expect("domain");
        let (plan, _, _) = plan_bricks_in_domain(&scene, domain).expect("plan");
        (list, index, domain, plan)
    }

    #[test]
    fn packed_bake_matches_the_edit_list_oracle() {
        let (list, index, domain, plan) = fixture();
        let bake = EditBake::build(&list, &index, &domain, &plan).expect("pack");
        assert_eq!(bake.info.len(), bake.slots + bake.edits);
        assert!(bake.ref_words > 0);

        let mut state = 0x5EEDu64;
        let mut next = |lo: f64, hi: f64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            lo + (hi - lo) * ((state >> 11) as f64 / (1u64 << 53) as f64)
        };

        for (slot, &cell) in plan.brick_cells.iter().take(bake.slots.min(64)).enumerate() {
            let active = active_edits_with(&list, &index, &domain, cell, ActivePolicy::Interval);
            for _ in 0..32 {
                let p = Vec3::new(next(-1.4, 1.4), next(-1.4, 1.4), next(-1.4, 1.4));
                let expected = sdf_core::bake::fold_active(&list, &active, p) as f32;
                let actual = bake.eval(slot, p);
                assert!(
                    (actual - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                    "slot {slot} at {p:?}: packed {actual} vs oracle {expected}"
                );
            }
        }
    }

    #[test]
    fn every_active_edit_is_referenced_and_offsets_are_sane() {
        let (list, index, domain, plan) = fixture();
        let bake = EditBake::build(&list, &index, &domain, &plan).expect("pack");

        assert_eq!(bake.ref_words % REF_WORDS, 0);
        let mut total = 0usize;
        for slot in 0..bake.slots {
            let range = bake.info[slot];
            total += range.instr_count as usize;
            assert!(
                (range.instr_offset as usize) * REF_WORDS < bake.ref_words,
                "slot {slot} points past the reference region"
            );
        }
        assert_eq!(total * REF_WORDS, bake.ref_words);
        assert!(bake.referenced > 0 && bake.referenced <= bake.edits);
    }
}
