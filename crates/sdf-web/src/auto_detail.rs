//! Bounded automatic detail selection for Cake World's compact features.

use std::collections::HashSet;

use js_sys::{Float64Array, Promise};
use sdf_core::detail::DetailPlan;
use sdf_core::detail::detection::{DetailComparison, compare_detail_regions};
use sdf_core::examples::{CAKE_WORLD_NAME, CAKE_WORLD_STREAM_BASE_EXTENT};
use sdf_core::{Aabb, EditIndex, Vec3};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

use crate::mesh_csg;
use crate::scenes::{self, SceneId};

const MAX_FEATURE_SIDE: f64 = 5.0;
const PATCH_MARGIN: f64 = 0.375;
const MAX_SCRATCH_SLOTS: usize = 131_072;
const MAX_PINNED_SLOTS: usize = 16_384;
const MAX_REGIONS: usize = 12;
const CANDIDATE_WORDS: usize = 9;

#[derive(Clone, Debug)]
pub struct Candidate {
    bounds: Aabb,
    lost: usize,
    added: usize,
    slots: usize,
}

pub fn supports(scene: SceneId) -> bool {
    matches!(scene, SceneId::CakeMesh | SceneId::Example(CAKE_WORLD_NAME))
}

#[wasm_bindgen(inline_js = "
export function loadDetailCandidates(scene, edits) {
  return new Promise((resolve, reject) => {
    const worker = new Worker('detail_worker.js', {type: 'module'});
    const finish = (callback, value) => {
      clearTimeout(timer);
      worker.terminate();
      callback(value);
    };
    const timer = setTimeout(() => finish(reject, 'Detail discovery timed out'), 10000);
    worker.onmessage = ({data}) => {
      if (data instanceof Float64Array) finish(resolve, data);
      else finish(reject, data);
    };
    worker.onerror = (error) => finish(reject, error.message);
    worker.postMessage({scene, edits});
  });
}
")]
extern "C" {
    #[wasm_bindgen(js_name = loadDetailCandidates)]
    fn load_detail_candidates(scene: &str, edits: &JsValue) -> Promise;
}

pub async fn discover(scene: SceneId) -> Result<Vec<Candidate>, JsValue> {
    let reply = JsFuture::from(load_detail_candidates(scene.label(), &JsValue::UNDEFINED)).await?;
    let words = Float64Array::new(&reply).to_vec();
    if words.len() % CANDIDATE_WORDS != 0 {
        return Err(JsValue::from_str("incomplete detail candidates"));
    }
    Ok(words
        .chunks_exact(CANDIDATE_WORDS)
        .map(|w| Candidate {
            bounds: Aabb::new(Vec3::new(w[0], w[1], w[2]), Vec3::new(w[3], w[4], w[5])),
            lost: w[6] as usize,
            added: w[7] as usize,
            slots: w[8] as usize,
        })
        .collect())
}

/// Check a single edit against the same ordered field that was published.
pub async fn discover_edit(scene: SceneId, words: &[f64]) -> Result<bool, JsValue> {
    let input = Float64Array::from(words);
    let reply = JsFuture::from(load_detail_candidates(scene.label(), input.as_ref())).await?;
    let result = Float64Array::new(&reply);
    Ok(result.length() == 1 && result.get_index(0) == 1.0)
}

#[wasm_bindgen]
pub fn scan_edited_detail(scene_name: &str, words: &[f64]) -> Result<Float64Array, JsValue> {
    let scene = SceneId::from_name(scene_name)
        .filter(|&scene| scene == SceneId::CakeMesh)
        .ok_or_else(|| JsValue::from_str("unsupported live detail scene"))?;
    let Some((coords, edits)) = words.split_at_checked(6) else {
        return Err(JsValue::from_str("missing live detail bounds"));
    };
    let region = Aabb::new(
        Vec3::from_slice(&coords[..3]),
        Vec3::from_slice(&coords[3..]),
    );
    let loaded = scenes::load(scene).map_err(|error| JsValue::from_str(&error))?;
    let list =
        crate::edit_worker::replay_brush_suffix(&loaded.list, edits).map_err(JsValue::from_str)?;
    let node = list.to_node();
    let index = EditIndex::build(&list);
    let l0_brick = CAKE_WORLD_STREAM_BASE_EXTENT / 64.0;
    for fine_brick in [l0_brick * 2.0, l0_brick * 4.0] {
        let result = compare_detail_regions(&node, &list, &index, &[region], fine_brick, 4096)
            .map_err(|error| JsValue::from_str(&error))?;
        if result[0].needs_detail() {
            return Ok(Float64Array::from(&[1.0][..]));
        }
    }
    Ok(Float64Array::new_with_length(0))
}

/// Called by the dedicated worker. Compare the full ordered scene in each
/// candidate, including the surrounding frosting, so buried decorations do
/// not get detail just because their isolated geometry is thin.
#[wasm_bindgen]
pub fn scan_cake_detail(scene_name: &str) -> Result<Float64Array, JsValue> {
    let scene = SceneId::from_name(scene_name)
        .filter(|&scene| supports(scene))
        .ok_or_else(|| JsValue::from_str("unsupported automatic detail scene"))?;
    let loaded = scenes::load(scene).map_err(|error| JsValue::from_str(&error))?;
    let index = EditIndex::build(&loaded.list);
    let l0_brick = CAKE_WORLD_STREAM_BASE_EXTENT / 64.0;
    let mesh = if scene == SceneId::CakeMesh {
        Some(
            mesh_csg::cake_mesh()
                .map_err(|error| JsValue::from_str(&error.to_string()))?
                .aabb(),
        )
    } else {
        None
    };

    let bounds = loaded.list.edits().iter().map(|edit| edit.aabb);
    let regions = feature_regions(bounds.filter(|bounds| Some(*bounds) != mesh));
    let mut candidates =
        compare_candidates(&loaded, &index, &regions, l0_brick * 4.0, PATCH_MARGIN)?;
    if let Some(mesh) = mesh {
        // The housing can lose walls at L2. Compare the next finer pair.
        candidates.extend(compare_candidates(
            &loaded,
            &index,
            &[mesh],
            l0_brick * 2.0,
            1.0,
        )?);
    }

    let mut output = Vec::new();
    for candidate in estimate_slots(&loaded.node, candidates, l0_brick)? {
        output.extend(candidate.bounds.min.to_array());
        output.extend(candidate.bounds.max.to_array());
        output.extend([
            candidate.lost as f64,
            candidate.added as f64,
            candidate.slots as f64,
        ]);
    }
    Ok(Float64Array::from(output.as_slice()))
}

/// Keep the original housing-only comparison available when workers fail.
pub fn discover_housing() -> Result<Vec<Candidate>, JsValue> {
    let loaded = scenes::load(SceneId::CakeMesh).map_err(|error| JsValue::from_str(&error))?;
    let mesh = mesh_csg::cake_mesh()
        .map_err(|error| JsValue::from_str(&error.to_string()))?
        .aabb();
    let brick = CAKE_WORLD_STREAM_BASE_EXTENT / 64.0;
    let index = EditIndex::build(&loaded.list);
    let regions = compare_candidates(&loaded, &index, &[mesh], brick * 2.0, 1.0)?;
    estimate_slots(&loaded.node, regions, brick)
}

fn estimate_slots(
    scene: &sdf_core::Node,
    candidates: Vec<(Aabb, DetailComparison)>,
    l0_brick: f64,
) -> Result<Vec<Candidate>, JsValue> {
    let regions: Vec<_> = candidates.iter().map(|(bounds, _)| *bounds).collect();
    let plan = DetailPlan::plan(scene, &regions, l0_brick, MAX_SCRATCH_SLOTS)
        .map_err(|error| JsValue::from_str(&error))?;
    let occupied: HashSet<_> = plan
        .batches
        .iter()
        .flat_map(|batch| {
            batch.cells.iter().map(|&(cell, _)| {
                (batch.domain.brick_origin(cell) / l0_brick)
                    .round()
                    .as_ivec3()
                    .to_array()
            })
        })
        .collect();

    let mut estimates = Vec::new();
    for (bounds, comparison) in candidates {
        // Match DetailPlan's padded, closed cell ranges. Charge overlapping
        // regions individually, which keeps admission below the real cap.
        let padded = bounds.expand(l0_brick);
        let lo = (padded.min / l0_brick).floor().as_ivec3();
        let hi = (padded.max / l0_brick).floor().as_ivec3();
        let mut slots = 0;
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    slots += usize::from(occupied.contains(&[x, y, z]));
                }
            }
        }
        if slots > 0 {
            estimates.push(Candidate {
                bounds,
                lost: comparison.lost_bricks,
                added: comparison.added_bricks,
                slots,
            });
        }
    }
    Ok(estimates)
}

fn compare_candidates(
    loaded: &scenes::LoadedScene,
    index: &EditIndex,
    regions: &[Aabb],
    fine_brick: f64,
    margin: f64,
) -> Result<Vec<(Aabb, DetailComparison)>, JsValue> {
    let comparisons = compare_detail_regions(
        &loaded.node,
        &loaded.list,
        index,
        regions,
        fine_brick,
        MAX_SCRATCH_SLOTS,
    )
    .map_err(|error| JsValue::from_str(&error))?;
    Ok(regions
        .iter()
        .zip(comparisons)
        .filter(|(_, comparison)| comparison.needs_detail())
        .map(|(region, comparison)| (region.expand(margin), comparison))
        .collect())
}

fn feature_regions(bounds: impl Iterator<Item = Aabb>) -> Vec<Aabb> {
    let mut regions: Vec<Aabb> = Vec::new();
    for mut feature in bounds.filter(|aabb| {
        !aabb.is_empty()
            && aabb.is_finite()
            && (aabb.max - aabb.min).max_element() <= MAX_FEATURE_SIDE
    }) {
        let mut i = 0;
        while i < regions.len() {
            let neighbor = regions[i];
            let joined = feature.union(&neighbor);
            if feature.expand(PATCH_MARGIN).intersects(&neighbor)
                && (joined.max - joined.min).max_element() <= MAX_FEATURE_SIDE
            {
                feature = joined;
                regions.swap_remove(i);
                i = 0;
            } else {
                i += 1;
            }
        }
        regions.push(feature);
    }
    regions
}

pub fn select(candidates: &[Candidate], eye: Vec3, available: usize) -> Vec<Aabb> {
    let mut budget = available.min(MAX_PINNED_SLOTS);
    let score = |candidate: &Candidate| {
        // Count missing surfaces as more important than excess detail. A
        // distance floor keeps a candidate at the eye from monopolizing slots.
        let distance = candidate.bounds.distance_to(&Aabb::new(eye, eye)).max(4.0);
        let crossings = (candidate.lost * 2 + candidate.added) as f64;
        crossings / distance.sqrt()
    };
    let mut ranked: Vec<_> = candidates.iter().collect();
    ranked.sort_by(|a, b| score(b).total_cmp(&score(a)));
    let mut selected = Vec::new();
    for candidate in ranked {
        // Deliberately charge the full individual slot count even if patches
        // overlap. The shared atlas can only use fewer slots than this sum.
        if candidate.slots <= budget {
            budget -= candidate.slots;
            selected.push(candidate.bounds);
            if selected.len() == MAX_REGIONS {
                break;
            }
        }
    }
    selected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_keeps_headroom_and_prioritizes_visible_losses() {
        let candidate = |x: f64, lost, slots| Candidate {
            bounds: Aabb::from_center_half(Vec3::X * x, Vec3::ONE),
            lost,
            added: 0,
            slots,
        };
        let large = candidate(3.0, 100, 8);
        let near = candidate(5.0, 10, 4);
        let far = candidate(45.0, 10, 4);
        let selected = select(&[far, large, near.clone()], Vec3::ZERO, 6);
        assert_eq!(selected, [near.bounds]);
    }
}
