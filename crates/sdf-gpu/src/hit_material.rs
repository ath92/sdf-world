//! Immutable input for evaluating the published revision's materials at a hit.

use sdf_core::{EditList, EditOp};
use wgpu::util::DeviceExt;

use crate::clipmap_bake::EditCorpus;
use crate::material::GpuMaterial;

/// Keep the trace below WebGPU's storage binding limit by packing the ordered
/// edit records, tapes, constants and palette into a single array of words.
pub(crate) const BINDING: u32 = 20;
const HEADER_WORDS: usize = 4;
const EDIT_WORDS: usize = 16;

pub(crate) fn empty(device: &wgpu::Device) -> wgpu::Buffer {
    upload(device, &[0; HEADER_WORDS])
}

pub(crate) fn build(
    device: &wgpu::Device,
    list: &EditList,
    corpus: &EditCorpus,
) -> Result<wgpu::Buffer, String> {
    // Operations after the last material-bearing union affect the surface but
    // cannot change the material at a given point.
    let Some(last) = list.edits().iter().rposition(|edit| {
        edit.material.is_some() && matches!(edit.op, EditOp::Union | EditOp::SmoothUnion { .. })
    }) else {
        return Ok(empty(device));
    };
    build_count(device, list, corpus, last + 1)
}

/// The complete ordered scene, including operands after the last material.
pub(crate) fn build_full(
    device: &wgpu::Device,
    list: &EditList,
    corpus: &EditCorpus,
) -> Result<wgpu::Buffer, String> {
    build_count(device, list, corpus, list.len())
}

fn build_count(
    device: &wgpu::Device,
    list: &EditList,
    corpus: &EditCorpus,
    count: usize,
) -> Result<wgpu::Buffer, String> {
    if count == 0 {
        return Ok(empty(device));
    }
    let last = count - 1;
    let last_info = corpus.info[last];
    let instrs = &corpus.instrs[..(last_info.instr_offset + last_info.instr_count) as usize * 2];
    let constants = if corpus.info[..count]
        .iter()
        .any(|info| crate::deform::field_address(info.registers) != 0)
    {
        // Shared deformation records are after the tape constants and blends.
        &corpus.consts[..]
    } else {
        &corpus.consts[..=(corpus.opk[last] >> 8) as usize]
    };
    let palette: Vec<_> = list.materials().iter().map(GpuMaterial::from).collect();
    let palette_words: &[u32] = bytemuck::cast_slice(&palette);

    let instruction_start = HEADER_WORDS + count * EDIT_WORDS;
    let constant_start = instruction_start + instrs.len();
    let palette_start = constant_start + constants.len();
    let total_words = palette_start + palette_words.len();
    let total_bytes = (total_words * size_of::<u32>()) as u64;
    let limit = u64::from(device.limits().max_storage_buffer_binding_size);
    if total_bytes > limit {
        return Err(format!(
            "hit material corpus needs {total_bytes} bytes, the device allows {limit}"
        ));
    }
    let mut words = Vec::with_capacity(total_words);
    words.extend([
        count as u32,
        instruction_start as u32,
        constant_start as u32,
        palette_start as u32,
    ]);
    for (index, edit) in list.edits()[..count].iter().enumerate() {
        let info = corpus.info[index];
        let bounded = edit.aabb.is_finite() && edit.has_distance_bound();
        words.extend([
            info.instr_offset,
            info.instr_count,
            info.const_offset,
            info.output_reg,
            info.registers,
            info.material,
            corpus.opk[index],
            u32::from(bounded),
        ]);
        words.extend(edit.aabb.min.as_vec3().to_array().map(f32::to_bits));
        words.push(0);
        words.extend(edit.aabb.max.as_vec3().to_array().map(f32::to_bits));
        words.push(0);
    }
    words.extend_from_slice(instrs);
    words.extend_from_slice(bytemuck::cast_slice(constants));
    words.extend_from_slice(palette_words);
    Ok(upload(device, &words))
}

fn upload(device: &wgpu::Device, words: &[u32]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sdf-clipmap-hit-materials"),
        contents: bytemuck::cast_slice(words),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// Shared ordered tape, deformation, and material evaluator for tracing and capture.
pub(crate) fn append_shader(source: &str) -> String {
    crate::sampled_field_shader(
        &format!(
            "{source}\n{}\n{}\n{}\n{}\n{}\n{}",
            include_str!("fbm_terrain.wgsl"),
            include_str!("tape_range.wgsl"),
            include_str!("material_fold.wgsl"),
            include_str!("hit_material.wgsl"),
            include_str!("deform.wgsl"),
            include_str!("sampled_field.wgsl").replace("FIELD_DATA", "hit_constants"),
        ),
        &[],
    )
}
